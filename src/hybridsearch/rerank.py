"""Reranking: a cross-encoder reads the query and each candidate passage together."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Local cross-encoder. Slower than either retriever, because it runs the model once
    per candidate, so it is only ever applied to a short list."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict([(query, text) for text in texts], batch_size=32)
        return [float(score) for score in scores]


class CohereReranker:
    """Cohere's hosted Rerank API (``pip install cohere``).

    The query and the candidate passages are sent to Cohere, so use it only for data
    you are allowed to send there. Each call is one billed search; the tokens Cohere
    reports as billed are added up in ``billed``.
    """

    def __init__(self, model_name: str, api_key: str, client=None) -> None:
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=api_key, timeout=60, max_retries=4)
        self.name = model_name
        self._client = client
        self.calls = 0
        self.billed: dict[str, float] = {}

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        response = self._client.rerank(model=self.name, query=query, documents=list(texts))
        self.calls += 1
        units = getattr(getattr(response, "meta", None), "billed_units", None)
        for field, value in (units.model_dump() if units is not None else {}).items():
            if isinstance(value, (int, float)):
                self.billed[field] = self.billed.get(field, 0) + value
        scores = [float("-inf")] * len(texts)
        for result in response.results:
            scores[result.index] = float(result.relevance_score)
        return scores
