"""Keyword leg: Okapi BM25 (rank_bm25) over code-preserving tokens."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .text import tokenize

# A compound token: letters or digits joined by "-", "." or "/", as the tokenizer
# keeps them (hx-65s, e-2042, 2.4.1, dv/dt).
_COMPOUND = re.compile(r"[-./]")


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        token_lists = [tokenize(text) for text in texts]
        self._bm25 = BM25Okapi(token_lists, k1=k1, b=b)
        # Which passages contain each compound token, for exact identifier lookups.
        self._compound: dict[str, list[int]] = defaultdict(list)
        for position, tokens in enumerate(token_lists):
            for token in dict.fromkeys(tokens):
                if _COMPOUND.search(token):
                    self._compound[token].append(position)

    def exact_matches(self, query: str, max_passages: int) -> list[int]:
        """Passages containing a rare identifier from the query, best BM25 score first.

        An identifier is a compound token of the query (``F-021``, ``2.4.1``,
        ``dV/dt``) found in at least one and at most ``max_passages`` passages. A
        compound that many passages share, such as ``m3/h``, is not an identifier.
        """
        positions: set[int] = set()
        for token in dict.fromkeys(tokenize(query)):
            found = self._compound.get(token, ())
            if _COMPOUND.search(token) and 0 < len(found) <= max_passages:
                positions.update(found)
        if not positions:
            return []
        terms = [term for term in dict.fromkeys(tokenize(query)) if term in self._bm25.idf]
        scores = self._bm25.get_scores(terms)
        return sorted(positions, key=lambda position: (-scores[position], position))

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
