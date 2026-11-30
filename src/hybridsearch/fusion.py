"""Weighted reciprocal rank fusion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)


def weighted_rrf(
    rankings: Sequence[Sequence[T]],
    weights: Sequence[float],
    k: int = 60,
) -> list[tuple[T, float]]:
    """Merge ranked lists into one.

    An item at 1-based rank ``r`` in list ``i`` contributes ``weights[i] / (k + r)``.
    Only ranks are used, so the scores of the two retrievers never need to be put on a
    common scale. A small ``k`` rewards the very top of each list; a large ``k`` flattens
    the difference between rank 1 and rank 10.

    Ties are broken by the order in which items were first seen, which makes the result
    deterministic.
    """
    if len(rankings) != len(weights):
        raise ValueError("one weight per ranking is required")
    if k < 0:
        raise ValueError("k must not be negative")
    scores: dict[T, float] = defaultdict(float)
    first_seen: dict[T, int] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            first_seen.setdefault(item, len(first_seen))
            if weight:
                scores[item] += weight / (k + rank)
    fused = [(item, score) for item, score in scores.items() if score > 0]
    fused.sort(key=lambda pair: (-pair[1], first_seen[pair[0]]))
    return fused
