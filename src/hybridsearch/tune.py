"""Tune the fusion weight and the RRF constant on the dev questions.

The dev set is separate from the 50 test questions, so the numbers reported by
``evaluate`` are not the numbers the parameters were chosen on.

Run:  python -m hybridsearch.tune
"""

from __future__ import annotations

import json
from pathlib import Path

from . import config
from .corpus import load_questions
from .engine import SearchEngine
from .fusion import weighted_rrf
from .metrics import first_hit_rank, mrr, recall_at_k

VECTOR_WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
RRF_KS = [1, 5, 10, 20, 40, 60, 100]
DEFAULT = (0.5, 60)


def grid_search(engine: SearchEngine, questions, top_k: int = config.TOP_K) -> dict:
    # Each retriever runs once per question; the grid only re-fuses the two rankings.
    legs = []
    for question in questions:
        vector_hits = engine.vectors.search(
            engine.vectors.embed_query(question.question), config.CANDIDATES
        )
        bm25_hits = engine.bm25.search(question.question, config.CANDIDATES)
        legs.append(([p for p, _ in vector_hits], [p for p, _ in bm25_hits]))

    cells = []
    for weight in VECTOR_WEIGHTS:
        for k in RRF_KS:
            ranks = []
            for question, (vector_ids, bm25_ids) in zip(questions, legs):
                fused = weighted_rrf([vector_ids, bm25_ids], [weight, 1.0 - weight], k=k)
                ids = [engine.passages[position].id for position, _ in fused]
                ranks.append(first_hit_rank(ids, question.gold, top_k))
            cells.append({
                "vector_weight": weight,
                "rrf_k": k,
                "recall_at_5": recall_at_k(ranks),
                "hits": sum(rank is not None for rank in ranks),
                "mrr_at_5": mrr(ranks),
            })

    # Best MRR, then best recall. Among exact ties, stay as close to plain RRF as
    # possible, so a setting is only moved away from the default when it measurably helps.
    def preference(cell: dict) -> tuple:
        distance = abs(cell["vector_weight"] - DEFAULT[0]) + abs(cell["rrf_k"] - DEFAULT[1]) / 1000
        return (-round(cell["mrr_at_5"], 6), -cell["hits"], distance)

    best = min(cells, key=preference)
    default = next(c for c in cells if (c["vector_weight"], c["rrf_k"]) == DEFAULT)
    tied = sum(
        1 for c in cells
        if round(c["mrr_at_5"], 6) == round(best["mrr_at_5"], 6) and c["hits"] == best["hits"]
    )
    return {
        "questions": len(questions),
        "objective": "MRR@5, then recall@5, then distance from plain RRF",
        "best": best,
        "default": default,
        "cells_tied_with_best": tied,
        "grid": cells,
    }


def compare_query_prompts(engine: SearchEngine, questions, top_k: int = config.TOP_K) -> dict:
    """Vector-only accuracy on the dev set with and without the BGE query instruction."""
    embedder = engine.vectors.embedder
    original = embedder.query_prompt
    outcome = {}
    for label, prompt in (("none", ""), ("bge_instruction", config.BGE_QUERY_INSTRUCTION)):
        embedder.query_prompt = prompt
        ranks = []
        for question in questions:
            hits = engine.vectors.search(engine.vectors.embed_query(question.question), top_k)
            ids = [engine.passages[position].id for position, _ in hits]
            ranks.append(first_hit_rank(ids, question.gold, top_k))
        outcome[label] = {
            "prompt": prompt,
            "hits": sum(rank is not None for rank in ranks),
            "mrr_at_5": mrr(ranks),
        }
    embedder.query_prompt = original
    return outcome


def main() -> None:
    engine = SearchEngine.from_config()
    questions = load_questions(config.ROOT / "data" / "eval" / "dev.jsonl")
    prompts = compare_query_prompts(engine, questions)
    for label, cell in prompts.items():
        print(f"vector only, query prompt {label:<16} recall@5 {cell['hits']}/{len(questions)}, MRR@5 {cell['mrr_at_5']:.3f}")
    result = grid_search(engine, questions)
    result["query_prompt"] = {"used_for_grid": config.QUERY_PROMPT, "vector_only_comparison": prompts}
    out = Path(config.RESULTS_DIR) / "tuning_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    best, default = result["best"], result["default"]
    print(f"dev questions: {result['questions']}")
    print(f"plain RRF  (w=0.5, k=60): recall@5 {default['hits']}/{result['questions']}, MRR@5 {default['mrr_at_5']:.3f}")
    print(f"best       (w={best['vector_weight']}, k={best['rrf_k']}): recall@5 {best['hits']}/{result['questions']}, MRR@5 {best['mrr_at_5']:.3f}")
    print(f"grid cells tied with best: {result['cells_tied_with_best']} of {len(result['grid'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
