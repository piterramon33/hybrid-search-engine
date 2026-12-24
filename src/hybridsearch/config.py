"""Defaults, each overridable by an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = Path(os.environ.get("HYBRID_CORPUS", ROOT / "data" / "corpus.jsonl"))
CACHE_DIR = Path(os.environ.get("HYBRID_CACHE", ROOT / ".cache"))
RESULTS_DIR = ROOT / "results"

EMBED_MODEL = os.environ.get("HYBRID_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("HYBRID_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

# The instruction the BGE model card documents for short queries. It is on by default for
# BGE models because it raised vector-only MRR@5 on the dev questions from 0.842 to 0.923
# (results/tuning_dev.json, "query_prompt"). Set HYBRID_QUERY_PROMPT="" to turn it off.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_PROMPT = os.environ.get(
    "HYBRID_QUERY_PROMPT",
    BGE_QUERY_INSTRUCTION if EMBED_MODEL.startswith("BAAI/bge-") else "",
)

# Fusion defaults. 0.5 and 60 are plain, unweighted RRF with the constant from the
# original RRF paper. See results/tuning_dev.json for what tuning on the dev set found.
VECTOR_WEIGHT = float(os.environ.get("HYBRID_VECTOR_WEIGHT", "0.5"))
RRF_K = int(os.environ.get("HYBRID_RRF_K", "60"))

# How deep each retriever goes before fusion, and how many fused results are reranked.
CANDIDATES = 50

# Exact-match routing (off by default): an identifier from the query that occurs in at
# most this many passages puts those passages first. Fixed at 3 before it was measured.
EXACT_MAX_PASSAGES = 3
RERANK_DEPTH = 50
TOP_K = 5
