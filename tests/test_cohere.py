"""CohereReranker against a stand-in client: no network, no key."""

from types import SimpleNamespace

from hybridsearch.engine import SearchEngine
from hybridsearch.rerank import CohereReranker

from .conftest import FakeEmbedder


class FakeCohereClient:
    """Returns results best-first, the way the API does, and reports billed units."""

    def __init__(self) -> None:
        self.requests = []

    def rerank(self, *, model, query, documents):
        self.requests.append({"model": model, "query": query, "documents": documents})
        scored = sorted(
            ((index, float(len(set(query.lower().split()) & set(doc.lower().split()))))
             for index, doc in enumerate(documents)),
            key=lambda pair: -pair[1],
        )
        results = [SimpleNamespace(index=i, relevance_score=s) for i, s in scored]
        billed = SimpleNamespace(model_dump=lambda: {"search_units": 1, "input_tokens": 10 * len(documents)})
        return SimpleNamespace(results=results, meta=SimpleNamespace(billed_units=billed))


def test_scores_come_back_in_input_order():
    client = FakeCohereClient()
    reranker = CohereReranker("rerank-v5.0-pro", "unused", client=client)
    scores = reranker.score("warranty months", ["returns policy", "warranty is 24 months", "pump"])
    assert scores == [0.0, 2.0, 0.0]
    assert client.requests[0]["model"] == "rerank-v5.0-pro"
    assert reranker.calls == 1
    assert reranker.billed == {"search_units": 1, "input_tokens": 30}


def test_empty_candidate_list_makes_no_call():
    client = FakeCohereClient()
    reranker = CohereReranker("rerank-v5.0-pro", "unused", client=client)
    assert reranker.score("anything", []) == []
    assert client.requests == []


def test_engine_reranks_with_the_hosted_model(passages):
    reranker = CohereReranker("rerank-v5.0-fast", "unused", client=FakeCohereClient())
    engine = SearchEngine(passages, FakeEmbedder(), reranker)
    result = engine.search("braking resistor deceleration", mode="hybrid_rerank", top_k=2, rerank_depth=4)
    assert result.hits[0].passage.id == "err:F-021"
    assert reranker.calls == 1
    assert result.reranked_pairs == 4
