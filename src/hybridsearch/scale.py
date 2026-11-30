"""Scale test: the same 50 test questions against a growing catalogue.

The main evaluation uses 325 passages. This run adds look-alike catalogue entries
(data/distractors.jsonl) and asks the frozen test questions again at each corpus size.
Nothing is retuned: fusion settings are the ones chosen on the dev set at 325 passages.

Accuracy is the point here. Latency is recorded as a single timed pass per question, so
read it as a trend, not a benchmark.

Run:  python scripts/build_distractors.py && python -m hybridsearch.scale
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np

from . import config
from .corpus import load_passages, load_questions
from .engine import SearchEngine
from .evaluate import build_setups, run_setup
from .rerank import CrossEncoderReranker
from .vector import SentenceTransformerEmbedder

EXTRA = [0, 675, None]  # distractors added at each level; None means all of them
SETUPS = ["vector", "bm25", "hybrid", "hybrid_tuned", "hybrid_rerank20"]


class CachingEmbedder:
    """Embeds each passage once, however many corpus sizes it appears in."""

    def __init__(self, inner: SentenceTransformerEmbedder) -> None:
        self.inner = inner
        self.name = inner.name
        self._vectors: dict[str, np.ndarray] = {}

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if missing:
            for text, vector in zip(missing, self.inner.embed_documents(missing)):
                self._vectors[text] = vector
        return np.stack([self._vectors[text] for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)


def main() -> None:
    base = load_passages(config.CORPUS_PATH)
    extra = load_passages(config.ROOT / "data" / "distractors.jsonl")
    questions = load_questions(config.ROOT / "data" / "eval" / "test.jsonl")
    tuned = json.loads((config.RESULTS_DIR / "tuning_dev.json").read_text(encoding="utf-8"))["best"]
    setups = [setup for setup in build_setups(tuned) if setup["key"] in SETUPS]
    embedder = CachingEmbedder(SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT))
    reranker = CrossEncoderReranker(config.RERANK_MODEL)

    out = Path(config.RESULTS_DIR) / "scale_test.json"
    report = {
        "meta": {
            "date": date.today().isoformat(),
            "questions": len(questions),
            "base_passages": len(base),
            "extra_available": len(extra),
            "top_k": config.TOP_K,
            "embedding_model": config.EMBED_MODEL,
            "query_prompt": config.QUERY_PROMPT,
            "rerank_model": config.RERANK_MODEL,
            "tuned_fusion": {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]},
            "latency": "one timed pass per question after a 5-query warm-up",
        },
        "levels": [],
    }
    for added in EXTRA:
        passages = base + (extra if added is None else extra[:added])
        engine = SearchEngine(passages, embedder, reranker)
        level = {"passages": len(passages), "extra": len(passages) - len(base), "setups": {}}
        report["levels"].append(level)
        for setup in setups:
            measured = run_setup(engine, questions, setup, repeats=1)
            level["setups"][setup["key"]] = measured
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"{len(passages):>5} passages  {measured['label']:<24} recall@5 {measured['hits']:>2}/{measured['n']}"
                f"  MRR@5 {measured['mrr_at_5']:.3f}  p50 {measured['latency_ms']['p50']:7.1f} ms",
                flush=True,
            )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
