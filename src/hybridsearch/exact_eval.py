"""Exact-match routing against plain fusion, on the 50 test questions at three sizes.

The corpus sizes are those of the fault-code test (325, 830 and 3,012 passages), where
plain RRF lost the identifier questions that BM25 alone ranked first. Each hybrid setup
runs twice, without and with exact-match routing; nothing else changes. The routing
rule and its one setting (an identifier occurs in at most 3 passages) were fixed before
this was run. This measures accuracy only.

The run can be resumed: setups already in results/exact_match.json are kept and skipped.

With --questions dev it runs the 30 dev questions instead, at 325 and 830 passages, and
writes results/exact_match_dev.json. The dev questions played no part in designing the
rule, so they are a check that it is not fitted to the test questions it was built for.

Run:  python -m hybridsearch.exact_eval
      python -m hybridsearch.exact_eval --questions dev
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from . import config
from .corpus import load_passages, load_questions
from .engine import SearchEngine
from .evaluate import build_setups, run_setup
from .rerank import CrossEncoderReranker
from .scale import CachingEmbedder, condition_levels
from .vector import SentenceTransformerEmbedder

BASE_SETUPS = ["vector", "hybrid", "hybrid_tuned", "hybrid_rerank20"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", choices=["test", "dev"], default="test")
    args = parser.parse_args()
    base = load_passages(config.CORPUS_PATH)
    levels, _ = condition_levels("faults")
    if args.questions == "dev":
        levels = levels[:2]
    questions = load_questions(config.ROOT / "data" / "eval" / f"{args.questions}.jsonl")
    tuned = json.loads((config.RESULTS_DIR / "tuning_dev.json").read_text(encoding="utf-8"))["best"]
    setups = []
    for setup in build_setups(tuned):
        if setup["key"] not in BASE_SETUPS:
            continue
        setups.append(setup)
        if setup["key"] != "vector":
            setups.append({
                "key": setup["key"] + "_exact",
                "label": setup["label"] + " + exact match",
                "params": {**setup["params"], "exact_match": True},
            })
    embedder = CachingEmbedder(SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT))
    reranker = CrossEncoderReranker(config.RERANK_MODEL)

    name = "exact_match.json" if args.questions == "test" else "exact_match_dev.json"
    out = Path(config.RESULTS_DIR) / name
    report = {
        "meta": {
            "date": date.today().isoformat(),
            "questions": len(questions),
            "question_file": f"{args.questions}.jsonl",
            "top_k": config.TOP_K,
            "exact_max_passages": config.EXACT_MAX_PASSAGES,
            "embedding_model": config.EMBED_MODEL,
            "query_prompt": config.QUERY_PROMPT,
            "rerank_model": config.RERANK_MODEL,
            "tuned_fusion": {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]},
            "levels": "325 base; 830 with 505 extra fault codes; 3,012 with those and 2,182 extra products",
            "latency": "not measured",
        },
        "levels": [],
    }
    done: dict[int, dict] = {}
    if out.exists():
        previous = json.loads(out.read_text(encoding="utf-8"))
        if previous.get("meta", {}).get("exact_max_passages") == config.EXACT_MAX_PASSAGES:
            done = {level["passages"]: level["setups"] for level in previous["levels"]}
    print("models loaded", flush=True)
    for extra in levels:
        passages = base + extra
        print(f"building indexes for {len(base) + len(extra)} passages", flush=True)
        engine = SearchEngine(passages, embedder, reranker,
                              cache_dir=config.CACHE_DIR / f"legs-{len(passages)}")
        level = {"passages": len(passages), "setups": {}}
        report["levels"].append(level)
        for setup in setups:
            if setup["key"] in done.get(len(passages), {}):
                level["setups"][setup["key"]] = done[len(passages)][setup["key"]]
                print(f"{len(passages):>5} passages  {setup['label']:<42} (kept from the earlier run)", flush=True)
                continue
            measured = run_setup(engine, questions, setup, repeats=0)
            for field in ("latency_ms", "stage_ms_mean", "rerank"):
                measured.pop(field)
            level["setups"][setup["key"]] = measured
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{len(passages):>5} passages  {measured['label']:<42} recall@5 "
                  f"{measured['hits']:>2}/{measured['n']}  MRR@5 {measured['mrr_at_5']:.3f}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
