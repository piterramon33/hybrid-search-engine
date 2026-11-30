import pytest
from fastapi.testclient import TestClient

from hybridsearch.api import create_app
from hybridsearch.engine import SearchEngine

from .conftest import FakeEmbedder


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["passages"] == 6
    assert "hybrid_rerank" in body["modes"]


def test_search_returns_hits_with_provenance(client):
    response = client.post("/search", json={"query": "HX-40S", "mode": "hybrid", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert len(body["hits"]) == 2
    top = body["hits"][0]
    assert top["id"] == "prod:HX-40S"
    assert top["rank"] == 1 and top["bm25_rank"] == 1
    assert top["title"] and top["text"]
    assert "total" in body["timings_ms"]


def test_default_mode_reranks(client):
    body = client.post("/search", json={"query": "braking resistor"}).json()
    assert body["mode"] == "hybrid_rerank"
    assert body["hits"][0]["rerank_score"] is not None


def test_bm25_zero_results_is_a_valid_empty_answer(client):
    body = client.post("/search", json={"query": "zeppelin", "mode": "bm25"}).json()
    assert body["hits"] == []
    assert body["bm25_matches"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "pump", "mode": "telepathy"},
        {"query": "pump", "top_k": 0},
        {"query": "pump", "vector_weight": 1.5},
        {"query": "x" * 501},
        {},
    ],
)
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_rerank_mode_without_a_reranker_is_a_400(passages):
    with TestClient(create_app(SearchEngine(passages, FakeEmbedder()))) as client:
        response = client.post("/search", json={"query": "pump", "mode": "hybrid_rerank"})
        assert response.status_code == 400
        assert client.post("/search", json={"query": "pump", "mode": "hybrid"}).status_code == 200
