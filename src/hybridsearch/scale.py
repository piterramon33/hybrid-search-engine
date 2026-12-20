"""Scale test: the same 50 test questions against a growing catalogue.

The main evaluation uses 325 passages. This run adds look-alike catalogue entries
(data/distractors.jsonl) and asks the frozen test questions again at each corpus size.
Nothing is retuned: fusion settings are the ones chosen on the dev set at 325 passages.

This measures accuracy only. Passages and questions are embedded once and reused at
every corpus size, so there is no meaningful latency to report.

There are two conditions:

* ``products`` (default): extra catalogue entries from data/distractors.jsonl, at 325,
  1,000 and 2,507 passages. Written to results/scale_test.json.
* ``faults``: extra fault codes from data/fault_distractors.jsonl, alone and together
  with the extra products. Written to results/scale_faults.json. It was designed after
  the products result was known; see scripts/build_fault_distractors.py.

Run:  python scripts/build_distractors.py && python -m hybridsearch.scale
      python scripts/build_fault_distractors.py && python -m hybridsearch.scale --condition faults
"""

from __future__ import annotations

import argparse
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

SETUPS = ["vector", "bm25", "hybrid", "hybrid_tuned", "hybrid_rerank20"]


def condition_levels(condition: str) -> tuple[list[list], str]:
    """The extra passages added at each level, and the results file name."""
    products = load_passages(config.ROOT / "data" / "distractors.jsonl")
    if condition == "products":
        return [[], products[:675], products], "scale_test.json"
    faults = load_passages(config.ROOT / "data" / "fault_distractors.jsonl")
    return [[], faults, faults + products], "scale_faults.json"


class CachingEmbedder:
    """Embeds each passage and question once, however many runs they appear in."""

    def __init__(self, inner: SentenceTransformerEmbedder) -> None:
        self.inner = inner
        self.name = inner.name
        self._vectors: dict[str, np.ndarray] = {}
        self._queries: dict[str, np.ndarray] = {}

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if missing:
            for text, vector in zip(missing, self.inner.embed_documents(missing)):
                self._vectors[text] = vector
        return np.stack([self._vectors[text] for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        if text not in self._queries:
            self._queries[text] = self.inner.embed_query(text)
        return self._queries[text]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--condition", choices=["products", "faults"], default="products")
    args = parser.parse_args()
    base = load_passages(config.CORPUS_PATH)
    levels, file_name = condition_levels(args.condition)
    questions = load_questions(config.ROOT / "data" / "eval" / "test.jsonl")
    tuned = json.loads((config.RESULTS_DIR / "tuning_dev.json").read_text(encoding="utf-8"))["best"]
    setups = [setup for setup in build_setups(tuned) if setup["key"] in SETUPS]
    embedder = CachingEmbedder(SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT))
    reranker = CrossEncoderReranker(config.RERANK_MODEL)

    out = Path(config.RESULTS_DIR) / file_name
    report = {
        "meta": {
            "date": date.today().isoformat(),
            "condition": args.condition,
            "questions": len(questions),
            "base_passages": len(base),
            "extra_available": len(levels[-1]),
            "top_k": config.TOP_K,
            "embedding_model": config.EMBED_MODEL,
            "query_prompt": config.QUERY_PROMPT,
            "rerank_model": config.RERANK_MODEL,
            "tuned_fusion": {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]},
            "latency": "not measured: embeddings are reused across runs",
        },
        "levels": [],
    }
    for extra in levels:
        passages = base + extra
        engine = SearchEngine(passages, embedder, reranker)
        level = {"passages": len(passages), "extra": len(passages) - len(base), "setups": {}}
        report["levels"].append(level)
        for setup in setups:
            measured = run_setup(engine, questions, setup, repeats=0)
            for field in ("latency_ms", "stage_ms_mean", "rerank"):
                measured.pop(field)
            level["setups"][setup["key"]] = measured
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"{len(passages):>5} passages  {measured['label']:<24} recall@5 {measured['hits']:>2}/{measured['n']}"
                f"  MRR@5 {measured['mrr_at_5']:.3f}",
                flush=True,
            )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
