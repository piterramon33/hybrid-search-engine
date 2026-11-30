"""Hybrid search: BM25 and vector retrieval fused by reciprocal rank, then reranked."""

from .corpus import Passage, Question, load_passages, load_questions
from .engine import MODES, Hit, SearchEngine, SearchResult
from .fusion import weighted_rrf

__all__ = [
    "MODES",
    "Hit",
    "Passage",
    "Question",
    "SearchEngine",
    "SearchResult",
    "load_passages",
    "load_questions",
    "weighted_rrf",
]
__version__ = "0.1.0"
