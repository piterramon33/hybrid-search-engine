"""Compare the local cross-encoder with Cohere's hosted Rerank on the 50 test questions.

The retrieval side is unchanged: the same hybrid candidates (tuned fusion) go to the
reranker, so the only difference is which model reorders them. Each question is asked
once per setup and latency is taken from that same pass, because a trial key allows
10 rerank calls a minute and 1,000 a month. With the defaults below the run makes 150
calls.

The API key is read from the COHERE_API_KEY environment variable, or from the file
named by HYBRID_COHERE_KEY_FILE (default: ~/.secrets/cohere_key.txt). It is never
printed or written anywhere. Calls are spaced by HYBRID_COHERE_PAUSE seconds (default
6.5, to stay under the trial limit); the pause is not counted in latency.

Run:  python -m hybridsearch.cohere_eval
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

from . import config
from .corpus import load_passages, load_questions
from .engine import SearchEngine
from .evaluate import run_setup
from .rerank import CohereReranker
from .vector import SentenceTransformerEmbedder

SETUPS = [  # (key, label, model, rerank depth)
    ("cohere_pro20", "Hybrid + Cohere Rerank 5 Pro, top 20", "rerank-v5.0-pro", 20),
    ("cohere_pro50", "Hybrid + Cohere Rerank 5 Pro, top 50", "rerank-v5.0-pro", 50),
    ("cohere_fast20", "Hybrid + Cohere Rerank 5 Fast, top 20", "rerank-v5.0-fast", 20),
]


def load_key() -> str:
    key = os.environ.get("COHERE_API_KEY", "").strip()
    if key:
        return key
    path = Path(os.environ.get("HYBRID_COHERE_KEY_FILE", Path.home() / ".secrets" / "cohere_key.txt"))
    if not path.exists():
        raise SystemExit(f"no Cohere key: set COHERE_API_KEY or put the key in {path}")
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"{path} is empty")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-calls", type=int, default=160,
                        help="refuse to start if the run would make more API calls than this")
    args = parser.parse_args()

    questions = load_questions(config.ROOT / "data" / "eval" / "test.jsonl")
    planned = len(questions) * len(SETUPS)
    if planned > args.max_calls:
        raise SystemExit(f"the run needs {planned} calls, more than --max-calls {args.max_calls}")
    key = load_key()
    pause_s = float(os.environ.get("HYBRID_COHERE_PAUSE", "6.5"))
    last_call = [0.0]

    def pause() -> None:
        wait = last_call[0] + pause_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        last_call[0] = time.monotonic()

    tuned = json.loads((config.RESULTS_DIR / "tuning_dev.json").read_text(encoding="utf-8"))["best"]
    passages = load_passages(config.CORPUS_PATH)
    embedder = SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT)

    out = Path(config.RESULTS_DIR) / "eval_cohere.json"
    report = {
        "meta": {
            "date": date.today().isoformat(),
            "questions": len(questions),
            "passages": len(passages),
            "top_k": config.TOP_K,
            "embedding_model": config.EMBED_MODEL,
            "tuned_fusion": {"vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"]},
            "cohere_sdk": version("cohere"),
            "latency": "one pass per question, measured around the API call from this laptop; "
                       "includes the network round trip",
            "pause_between_calls_s": pause_s,
        },
        "setups": {},
    }
    for key_name, label, model, depth in SETUPS:
        reranker = CohereReranker(model, key)
        engine = SearchEngine(passages, embedder, reranker, cache_dir=config.CACHE_DIR)
        setup = {"key": key_name, "label": label, "params": {
            "mode": "hybrid_rerank", "rerank_depth": depth,
            "vector_weight": tuned["vector_weight"], "rrf_k": tuned["rrf_k"],
        }}
        measured = run_setup(engine, questions, setup, repeats=0, pause=pause)
        measured["model"] = model
        measured["api_calls"] = reranker.calls
        measured["billed_units"] = reranker.billed
        report["setups"][key_name] = measured
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        latency = measured["latency_ms"]
        print(
            f"{label:<40} recall@5 {measured['hits']:>2}/{measured['n']}  MRR@5 {measured['mrr_at_5']:.3f}"
            f"  p50 {latency['p50']:7.1f} ms  p95 {latency['p95']:7.1f} ms  calls {reranker.calls}"
            f"  billed {reranker.billed}",
            flush=True,
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
