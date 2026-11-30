"""Keyword leg: Okapi BM25 (rank_bm25) over code-preserving tokens."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .text import tokenize


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._bm25 = BM25Okapi([tokenize(text) for text in texts], k1=k1, b=b)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Best ``limit`` passages as ``(position, score)``, best first.

        Only passages that share at least one term with the query are returned, so the
        list can be shorter than ``limit`` and is empty when nothing matches. That is
        how a keyword index produces a zero-result query; a vector index never does.
        """
        terms = [term for term in dict.fromkeys(tokenize(query)) if term in self._bm25.idf]
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
