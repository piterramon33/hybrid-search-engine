"""The search engine: keyword, vector, fused and reranked retrieval behind one call."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from . import config
from .bm25 import BM25Index
from .corpus import Passage, load_passages
from .fusion import weighted_rrf
from .rerank import Reranker
from .vector import Embedder, VectorIndex

Mode = Literal["vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank"]
MODES: tuple[str, ...] = get_args(Mode)


@dataclass
class Hit:
    passage: Passage
    rank: int
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None
    exact_match: bool = False


@dataclass
class SearchResult:
    query: str
    mode: str
    hits: list[Hit]
    timings_ms: dict[str, float]
    bm25_matches: int | None = None
    # Passage ids in the order they stood before reranking (or before the final cut,
    # for modes without a reranker). Used to measure what the reranker had to work with.
    candidate_ids: list[str] = field(default_factory=list)
    reranked_pairs: int = 0


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class SearchEngine:
    """Both indexes are built from the same passages, addressed by the same position."""

    def __init__(
        self,
        passages: Sequence[Passage],
        embedder: Embedder,
        reranker: Reranker | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        if not passages:
            raise ValueError("the corpus is empty")
        self.passages = list(passages)
        texts = [passage.indexed_text for passage in self.passages]
        self.bm25 = BM25Index(texts)
        self.vectors = VectorIndex(embedder, texts, cache_dir)
        self.reranker = reranker
        self._texts = texts

    @classmethod
    def from_config(cls) -> SearchEngine:
        """Engine over the configured corpus with the real local models."""
        from .rerank import CrossEncoderReranker
        from .vector import SentenceTransformerEmbedder

        return cls(
            load_passages(config.CORPUS_PATH),
            SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT),
            CrossEncoderReranker(config.RERANK_MODEL),
            cache_dir=config.CACHE_DIR,
        )

    def search(
        self,
        query: str,
        mode: Mode = "hybrid_rerank",
        top_k: int = config.TOP_K,
        *,
        candidates: int = config.CANDIDATES,
        vector_weight: float = config.VECTOR_WEIGHT,
        rrf_k: int = config.RRF_K,
        rerank_depth: int = config.RERANK_DEPTH,
        exact_match: bool = False,
        exact_max_passages: int = config.EXACT_MAX_PASSAGES,
    ) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        if not 0.0 <= vector_weight <= 1.0:
            raise ValueError("vector_weight must be between 0 and 1")
        rerank = mode.endswith("_rerank")
        if rerank and self.reranker is None:
            raise ValueError(f"mode {mode!r} needs a reranker")
        use_vector = mode != "bm25"
        use_bm25 = mode in ("bm25", "hybrid", "hybrid_rerank")
        depth = max(candidates, rerank_depth if rerank else 0, top_k)

        started = time.perf_counter()
        timings: dict[str, float] = {}
        vector_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []
        if not query.strip():
            return SearchResult(query, mode, [], {"total": 0.0}, 0 if use_bm25 else None)

        if use_vector:
            t = time.perf_counter()
            query_vector = self.vectors.embed_query(query)
            timings["embed"] = _ms(t)
            t = time.perf_counter()
            vector_hits = self.vectors.search(query_vector, depth)
            timings["vector_search"] = _ms(t)
        if use_bm25:
            t = time.perf_counter()
            bm25_hits = self.bm25.search(query, depth)
            timings["bm25_search"] = _ms(t)

        vector_rank = {position: rank for rank, (position, _) in enumerate(vector_hits, start=1)}
        bm25_rank = {position: rank for rank, (position, _) in enumerate(bm25_hits, start=1)}

        if use_vector and use_bm25:
            t = time.perf_counter()
            ordered = weighted_rrf(
                [list(vector_rank), list(bm25_rank)],
                [vector_weight, 1.0 - vector_weight],
                k=rrf_k,
            )
            timings["fusion"] = _ms(t)
        else:
            ordered = vector_hits if use_vector else bm25_hits

        # Exact-match routing: passages that contain a rare identifier from the query
        # go first, ahead of fusion and reranking, which only order the rest.
        pinned: list[int] = []
        if exact_match and use_bm25:
            t = time.perf_counter()
            pinned = self.bm25.exact_matches(query, exact_max_passages)
            fused_score = dict(ordered)
            ordered = [(position, fused_score.get(position, 0.0)) for position in pinned] + [
                pair for pair in ordered if pair[0] not in set(pinned)
            ]
            timings["exact_match"] = _ms(t)

        candidate_ids = [self.passages[position].id for position, _ in ordered]
        rerank_scores: dict[int, float] = {}
        reranked_pairs = 0
        if rerank:
            head, ordered = ordered[:len(pinned)], ordered[len(pinned):]
            pool = ordered[:max(0, rerank_depth - len(pinned))]
            t = time.perf_counter()
            scores = self.reranker.score(query, [self._texts[position] for position, _ in pool])
            timings["rerank"] = _ms(t)
            reranked_pairs = len(pool)
            rerank_scores = {position: score for (position, _), score in zip(pool, scores)}
            # Stable sort: equal scores keep their fused order.
            ordered = head + sorted(
                ((position, rerank_scores[position]) for position, _ in pool),
                key=lambda pair: -pair[1],
            )
            candidate_ids = candidate_ids[:rerank_depth]

        hits = [
            Hit(
                passage=self.passages[position],
                rank=rank,
                score=score,
                bm25_rank=bm25_rank.get(position),
                vector_rank=vector_rank.get(position),
                rerank_score=rerank_scores.get(position),
                exact_match=position in pinned,
            )
            for rank, (position, score) in enumerate(ordered[:top_k], start=1)
        ]
        timings["total"] = _ms(started)
        return SearchResult(
            query=query,
            mode=mode,
            hits=hits,
            timings_ms=timings,
            bm25_matches=len(bm25_hits) if use_bm25 else None,
            candidate_ids=candidate_ids,
            reranked_pairs=reranked_pairs,
        )
