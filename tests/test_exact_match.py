"""Exact-match routing: a rare identifier in the query puts its passages first."""

from hybridsearch.bm25 import BM25Index
from hybridsearch.corpus import Passage
from hybridsearch.engine import SearchEngine

from .conftest import FakeEmbedder, FakeReranker


def ids(passages, positions):
    return [passages[i].id for i in positions]


def test_identifier_in_the_query_finds_its_passage(passages):
    index = BM25Index([p.indexed_text for p in passages])
    assert ids(passages, index.exact_matches("flow of the HX-40S?", 3)) == ["prod:HX-40S"]
    assert ids(passages, index.exact_matches("what is F-021", 3)) == ["err:F-021"]


def test_no_identifier_means_no_exact_match(passages):
    index = BM25Index([p.indexed_text for p in passages])
    assert index.exact_matches("stainless steel pump", 3) == []
    assert index.exact_matches("HX-99Z", 3) == [], "an identifier the corpus lacks matches nothing"


def test_a_compound_many_passages_share_is_not_an_identifier():
    texts = [f"Pump {n} delivers 10 m3/h." for n in range(4)] + ["Valve V-7 is closed."]
    index = BM25Index(texts)
    assert index.exact_matches("which pump does 10 m3/h", 3) == []
    assert index.exact_matches("which pump does 10 m3/h", 4) == [0, 1, 2, 3]
    assert index.exact_matches("is V-7 closed", 3) == [4]


def test_hybrid_puts_the_exact_match_first(engine):
    query = "deceleration ramp F-021"
    result = engine.search(query, mode="hybrid", top_k=3, exact_match=True)
    assert result.hits[0].passage.id == "err:F-021"
    assert result.hits[0].exact_match
    assert not any(hit.exact_match for hit in result.hits[1:])
    assert "exact_match" in result.timings_ms


def test_without_an_identifier_the_result_is_plain_hybrid(engine):
    query = "unused items sent back within 30 days"
    plain = engine.search(query, mode="hybrid", top_k=5)
    routed = engine.search(query, mode="hybrid", top_k=5, exact_match=True)
    assert [h.passage.id for h in routed.hits] == [h.passage.id for h in plain.hits]
    assert not any(h.exact_match for h in routed.hits)


def test_exact_match_is_off_by_default(engine):
    result = engine.search("HX-65S casing", mode="hybrid", top_k=3)
    assert not any(hit.exact_match for hit in result.hits)


def test_reranker_orders_only_what_comes_after_the_exact_match():
    passages = [
        Passage("prod:HX-65S", "product", "HX-65S pump", "The HX-65S has a stainless casing."),
        Passage("kb:warranty", "article", "Warranty", "Warranty period: cover length is 24 months from delivery."),
        Passage("kb:returns", "article", "Returns", "Returns within 30 days."),
    ]
    engine = SearchEngine(passages, FakeEmbedder(), FakeReranker())
    query = "HX-65S warranty period cover length months delivery"
    without = engine.search(query, mode="hybrid_rerank", top_k=3, rerank_depth=3)
    assert without.hits[0].passage.id == "kb:warranty", "the stand-in reranker prefers more shared words"
    routed = engine.search(query, mode="hybrid_rerank", top_k=3, rerank_depth=3, exact_match=True)
    assert routed.hits[0].passage.id == "prod:HX-65S"
    assert routed.hits[0].rerank_score is None and routed.hits[0].exact_match
    assert routed.reranked_pairs == 2, "the pool keeps its size: the pinned passage takes one slot"


def test_api_exposes_exact_match(engine):
    from fastapi.testclient import TestClient

    from hybridsearch.api import create_app

    with TestClient(create_app(engine)) as client:
        body = client.post("/search", json={"query": "F-021 ramp", "mode": "hybrid", "exact_match": True}).json()
        assert body["hits"][0]["id"] == "err:F-021"
        assert body["hits"][0]["exact_match"] is True
        plain = client.post("/search", json={"query": "F-021 ramp", "mode": "hybrid"}).json()
        assert all(hit["exact_match"] is False for hit in plain["hits"])
