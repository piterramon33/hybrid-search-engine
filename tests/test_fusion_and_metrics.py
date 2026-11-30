import math

import pytest

from hybridsearch.fusion import weighted_rrf
from hybridsearch.metrics import first_hit_rank, mrr, percentile, recall_at_k


def test_rrf_scores_match_hand_calculation():
    # a: rank 1 in both lists.  b: rank 2 and rank 3.  c: rank 3 and rank 2.
    fused = dict(weighted_rrf([["a", "b", "c"], ["a", "c", "b"]], [0.5, 0.5], k=60))
    assert fused["a"] == pytest.approx(0.5 / 61 + 0.5 / 61)
    assert fused["b"] == pytest.approx(0.5 / 62 + 0.5 / 63)
    assert fused["c"] == pytest.approx(0.5 / 63 + 0.5 / 62)


def test_rrf_rewards_agreement_over_a_single_first_place():
    # "both" is second in each list; "solo" is first in one list and absent from the other.
    fused = weighted_rrf([["solo", "both"], ["other", "both"]], [0.5, 0.5], k=60)
    assert fused[0][0] == "both"
    assert fused[0][1] == pytest.approx(1 / 62)


def test_rrf_weights_shift_the_order():
    vector, keyword = ["v1", "shared"], ["k1", "shared"]
    assert weighted_rrf([vector, keyword], [0.9, 0.1], k=1)[0][0] == "v1"
    assert weighted_rrf([vector, keyword], [0.1, 0.9], k=1)[0][0] == "k1"


def test_rrf_zero_weight_removes_a_list():
    fused = weighted_rrf([["a", "b"], ["c", "d"]], [1.0, 0.0], k=60)
    assert [item for item, _ in fused] == ["a", "b"]


def test_rrf_ties_keep_first_seen_order():
    fused = weighted_rrf([["a"], ["b"]], [0.5, 0.5], k=60)
    assert [item for item, _ in fused] == ["a", "b"]


def test_rrf_handles_an_empty_list_and_bad_input():
    assert [i for i, _ in weighted_rrf([["a", "b"], []], [0.5, 0.5])] == ["a", "b"]
    with pytest.raises(ValueError):
        weighted_rrf([["a"]], [0.5, 0.5])


def test_first_hit_rank_respects_the_cutoff():
    ranked = ["x", "y", "gold", "z"]
    assert first_hit_rank(ranked, {"gold"}, k=5) == 3
    assert first_hit_rank(ranked, {"gold"}, k=2) is None
    assert first_hit_rank(ranked, {"gold", "y"}, k=5) == 2
    assert first_hit_rank([], {"gold"}, k=5) is None


def test_recall_and_mrr_match_hand_calculation():
    ranks = [1, 2, None, 5]
    assert recall_at_k(ranks) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 2 + 0 + 1 / 5) / 4)
    assert recall_at_k([]) == 0.0
    assert mrr([]) == 0.0


def test_percentile_interpolates():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == pytest.approx(48.0)
    assert percentile(values, 100) == 50.0
    assert math.isnan(percentile([], 95))
