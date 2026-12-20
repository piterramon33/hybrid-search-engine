"""Compare the retrieval setups on the 50 test questions.

Accuracy and latency are measured in separate passes. Accuracy needs one run per
question. Latency repeats every question several times after a warm-up, so a p95 is
taken over a few hundred samples instead of fifty, and model loading is never timed.

Results are written to results/eval_test.json after each setup finishes, so an
interrupted run keeps what it has measured.

Run:  python -m hybridsearch.evaluate
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
from collections.abc import Callable
from datetime import date
from importlib.metadata import version
from pathlib import Path

from . import config
from .corpus import Question, load_questions
from .engine import SearchEngine
from .metrics import first_hit_rank, mrr, percentile, recall_at_k

CATEGORIES = ["code", "rare", "paraphrase", "mixed"]


def build_setups(tuned: dict) -> list[dict]:
    fusion = {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]}
    return [
        {"key": "vector", "label": "Vector only (baseline)", "params": {"mode": "vector"}},
        {"key": "bm25", "label": "BM25 only", "params": {"mode": "bm25"}},
        {"key": "hybrid", "label": "Hybrid, plain RRF",
         "params": {"mode": "hybrid", "vector_weight": 0.5, "rrf_k": 60}},
        {"key": "hybrid_tuned", "label": "Hybrid, tuned RRF",
         "params": {"mode": "hybrid", **fusion}},
        {"key": "vector_rerank50", "label": "Vector + rerank top 50",
         "params": {"mode": "vector_rerank", "rerank_depth": 50}},
        {"key": "hybrid_rerank20", "label": "Hybrid + rerank top 20",
         "params": {"mode": "hybrid_rerank", "rerank_depth": 20, **fusion}},
        {"key": "hybrid_rerank50", "label": "Hybrid + rerank top 50",
         "params": {"mode": "hybrid_rerank", "rerank_depth": 50, **fusion}},
    ]


def run_setup(
    engine: SearchEngine,
    questions: list[Question],
    setup: dict,
    repeats: int,
    pause: Callable[[], None] | None = None,
) -> dict:
    """Score one setup.

    ``repeats`` is how many timed passes follow the accuracy pass. With 0 there is no
    separate latency pass: latency comes from the accuracy pass itself, which is how
    the rate-limited hosted reranker is measured. ``pause``, when given, runs before
    every search and is not timed.
    """
    params = setup["params"]
    top_k = config.TOP_K
    pool_depth = params.get("rerank_depth")

    ranks: list[int | None] = []
    pool_ranks: list[int | None] = []
    per_question = []
    zero_results = 0
    keyword_leg_empty = 0
    pairs = []
    first_pass_timings = []
    for question in questions:
        if pause:
            pause()
        result = engine.search(question.question, top_k=top_k, **params)
        first_pass_timings.append(result.timings_ms)
        ids = [hit.passage.id for hit in result.hits]
        rank = first_hit_rank(ids, question.gold, top_k)
        ranks.append(rank)
        zero_results += not ids
        keyword_leg_empty += result.bm25_matches == 0
        pairs.append(result.reranked_pairs)
        if pool_depth:
            pool_ranks.append(first_hit_rank(result.candidate_ids, question.gold, pool_depth))
        per_question.append({"id": question.id, "category": question.category, "rank": rank, "top": ids})

    # Latency pass.
    totals: list[float] = []
    stages: dict[str, list[float]] = {}

    def record(timings: dict[str, float]) -> None:
        totals.append(timings["total"])
        for stage, value in timings.items():
            if stage != "total":
                stages.setdefault(stage, []).append(value)

    if repeats == 0:
        for timings in first_pass_timings:
            record(timings)
    else:
        for question in questions[:5]:
            engine.search(question.question, top_k=top_k, **params)
        for _ in range(repeats):
            for question in questions:
                if pause:
                    pause()
                record(engine.search(question.question, top_k=top_k, **params).timings_ms)

    by_category = {}
    for category in CATEGORIES:
        subset = [r for r, q in zip(ranks, questions) if q.category == category]
        if subset:
            by_category[category] = {
                "n": len(subset),
                "hits": sum(r is not None for r in subset),
                "recall_at_5": recall_at_k(subset),
                "mrr_at_5": mrr(subset),
            }

    return {
        "label": setup["label"],
        "params": params,
        "n": len(questions),
        "hits": sum(r is not None for r in ranks),
        "recall_at_5": recall_at_k(ranks),
        "mrr_at_5": mrr(ranks),
        "rank_1": sum(r == 1 for r in ranks),
        "zero_result_queries": zero_results,
        "keyword_leg_empty": keyword_leg_empty if "bm25" in params["mode"] or "hybrid" in params["mode"] else None,
        "candidate_recall": (
            {"depth": pool_depth, "hits": sum(r is not None for r in pool_ranks),
             "rate": recall_at_k(pool_ranks)}
            if pool_depth else None
        ),
        "latency_ms": {
            "samples": len(totals),
            "p50": percentile(totals, 50),
            "p95": percentile(totals, 95),
            "mean": statistics.fmean(totals),
        },
        "stage_ms_mean": {stage: statistics.fmean(values) for stage, values in stages.items()},
        "rerank": (
            {"pairs_per_query": statistics.fmean(pairs),
             "ms_per_query": statistics.fmean(stages.get("rerank", [0.0]))}
            if pool_depth else None
        ),
        "by_category": by_category,
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=str(config.ROOT / "data" / "eval" / "test.jsonl"))
    parser.add_argument("--out", default=str(config.RESULTS_DIR / "eval_test.json"))
    parser.add_argument("--repeats", type=int, default=5, help="latency repetitions per question")
    args = parser.parse_args()

    tuning_path = config.RESULTS_DIR / "tuning_dev.json"
    if tuning_path.exists():
        tuned = json.loads(tuning_path.read_text(encoding="utf-8"))["best"]
    else:
        print("no results/tuning_dev.json; 'tuned' setups fall back to plain RRF")
        tuned = {"vector_weight": 0.5, "rrf_k": 60}

    engine = SearchEngine.from_config()
    questions = load_questions(args.questions)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "meta": {
            "date": date.today().isoformat(),
            "questions": len(questions),
            "question_file": Path(args.questions).name,
            "passages": len(engine.passages),
            "top_k": config.TOP_K,
            "candidates_per_retriever": config.CANDIDATES,
            "latency_repeats": args.repeats,
            "embedding_model": config.EMBED_MODEL,
            "query_prompt": config.QUERY_PROMPT,
            "rerank_model": config.RERANK_MODEL,
            "tuned_fusion": {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]},
            "vector_store": f"qdrant-client {version('qdrant-client')} (local in-memory mode)",
            "sentence_transformers": version("sentence-transformers"),
            "torch": version("torch"),
            "python": platform.python_version(),
            "machine": f"{platform.system()} {platform.machine()}, {platform.processor()}",
            "device": "cpu",
        },
        "setups": {},
    }
    for setup in build_setups(tuned):
        measured = run_setup(engine, questions, setup, args.repeats)
        report["setups"][setup["key"]] = measured
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        latency = measured["latency_ms"]
        print(
            f"{measured['label']:<26} recall@5 {measured['hits']:>2}/{measured['n']}"
            f"  MRR@5 {measured['mrr_at_5']:.3f}"
            f"  p50 {latency['p50']:7.1f} ms  p95 {latency['p95']:7.1f} ms"
            f"  zero-result {measured['zero_result_queries']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
