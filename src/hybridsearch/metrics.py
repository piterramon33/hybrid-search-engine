"""Retrieval metrics. Every setup is scored at the same cutoff so numbers are comparable."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence


def first_hit_rank(ranked_ids: Sequence[str], gold: Collection[str], k: int) -> int | None:
    """1-based rank of the first gold passage within the top ``k``, or ``None``."""
    for rank, passage_id in enumerate(ranked_ids[:k], start=1):
        if passage_id in gold:
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None]) -> float:
    """Share of questions whose gold passage was found within the cutoff.

    Each question has one right passage (a few accept alternatives), so this is the
    hit rate: found or not found.
    """
    return sum(rank is not None for rank in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    """Mean reciprocal rank. A miss within the cutoff counts as zero."""
    return sum(1.0 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
