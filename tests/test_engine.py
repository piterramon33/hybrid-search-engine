import pytest

from hybridsearch.engine import MODES, SearchEngine

from .conftest import FakeEmbedder, FakeReranker


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_ranked_hits(engine, mode):
    result = engine.search("HX-40S stainless pump", mode=mode, top_k=3)
    assert 1 <= len(result.hits) <= 3
    assert [hit.rank for hit in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.timings_ms["total"] >= 0


def test_hybrid_finds_the_exact_code(engine):
    result = engine.search("HX-40S", mode="hybrid", top_k=1)
    assert result.hits[0].passage.id == "prod:HX-40S"
    assert result.hits[0].bm25_rank == 1


def test_bm25_mode_can_return_nothing_but_hybrid_cannot(engine):
    assert engine.search("zeppelin", mode="bm25").hits == []
    hybrid = engine.search("zeppelin", mode="hybrid")
    assert hybrid.bm25_matches == 0
    assert hybrid.hits, "the vector leg still answers"
    assert all(hit.bm25_rank is None for hit in hybrid.hits)


def test_vector_mode_does_not_touch_bm25(engine):
    result = engine.search("warranty", mode="vector")
    assert result.bm25_matches is None
    assert "bm25_search" not in result.timings_ms
    assert all(hit.bm25_rank is None for hit in result.hits)


def test_vector_weight_extremes_reduce_to_one_leg(engine):
    query = "sent back within 30 days"
    only_vector = engine.search(query, mode="hybrid", vector_weight=1.0, top_k=3)
    only_bm25 = engine.search(query, mode="hybrid", vector_weight=0.0, top_k=3)
    assert [h.passage.id for h in only_vector.hits] == [
        h.passage.id for h in engine.search(query, mode="vector", top_k=3).hits
    ]
    assert [h.passage.id for h in only_bm25.hits] == [
        h.passage.id for h in engine.search(query, mode="bm25", top_k=3).hits
    ]


def test_rerank_reorders_only_the_pool(engine):
    result = engine.search("braking resistor deceleration", mode="hybrid_rerank", top_k=2, rerank_depth=3)
    assert result.reranked_pairs <= 3
    assert len(result.candidate_ids) <= 3
    assert {hit.passage.id for hit in result.hits} <= set(result.candidate_ids)
    assert result.hits[0].passage.id == "err:F-021"
    scores = [hit.rerank_score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert "rerank" in result.timings_ms


def test_rerank_mode_without_a_reranker_is_rejected(passages):
    engine = SearchEngine(passages, FakeEmbedder())
    with pytest.raises(ValueError, match="needs a reranker"):
        engine.search("pump", mode="hybrid_rerank")


def test_bad_arguments_are_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("pump", mode="telepathy")
    with pytest.raises(ValueError):
        engine.search("pump", mode="hybrid", vector_weight=1.5)
    with pytest.raises(ValueError):
        SearchEngine([], FakeEmbedder())


def test_blank_query_returns_nothing(engine):
    assert engine.search("   ", mode="hybrid").hits == []


def test_embeddings_are_cached_on_disk(passages, tmp_path):
    first = FakeEmbedder()
    SearchEngine(passages, first, FakeReranker(), cache_dir=tmp_path)
    assert first.document_calls == 1
    second = FakeEmbedder()
    SearchEngine(passages, second, FakeReranker(), cache_dir=tmp_path)
    assert second.document_calls == 0, "unchanged corpus is read from the cache"
    third = FakeEmbedder()
    SearchEngine(passages[:-1], third, FakeReranker(), cache_dir=tmp_path)
    assert third.document_calls == 1, "a changed corpus is embedded again"
