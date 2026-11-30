"""Stand-in models, so the suite runs offline in a couple of seconds.

The fake embedder hashes words into a small vector: passages that share words end up
close together. The fake reranker counts shared words. Neither is a good model; they
are deterministic, which is what the tests need to check the plumbing.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from hybridsearch.corpus import Passage
from hybridsearch.engine import SearchEngine
from hybridsearch.text import tokenize

DIM = 64


def _vector(text: str) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    for token in tokenize(text):
        bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % DIM
        vector[bucket] += 1.0
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


class FakeEmbedder:
    name = "fake-hash-embedder"

    def __init__(self) -> None:
        self.document_calls = 0

    def embed_documents(self, texts):
        self.document_calls += 1
        return np.stack([_vector(text) for text in texts])

    def embed_query(self, text):
        return _vector(text)


class FakeReranker:
    name = "fake-overlap-reranker"

    def score(self, query, texts):
        wanted = set(tokenize(query))
        return [float(len(wanted & set(tokenize(text)))) for text in texts]


PASSAGES = [
    Passage("prod:HX-40C", "product", "HX-40C centrifugal pump",
            "The HX-40C delivers 15 cubic metres per hour with a cast iron casing."),
    Passage("prod:HX-40S", "product", "HX-40S centrifugal pump",
            "The HX-40S delivers 15 cubic metres per hour with a stainless steel casing."),
    Passage("prod:HX-65S", "product", "HX-65S centrifugal pump",
            "The HX-65S delivers 38 cubic metres per hour with a stainless steel casing."),
    Passage("err:F-021", "fault", "F-021: DC bus overvoltage",
            "Code F-021 on drives. Lengthen the deceleration ramp or fit a braking resistor."),
    Passage("kb:returns", "article", "Returns policy",
            "Unused items can be sent back within 30 days of delivery for a credit."),
    Passage("kb:warranty", "article", "Warranty period",
            "Products are warranted against defects for 24 months from shipment."),
]


@pytest.fixture
def passages() -> list[Passage]:
    return list(PASSAGES)


@pytest.fixture
def engine(passages) -> SearchEngine:
    return SearchEngine(passages, FakeEmbedder(), FakeReranker())
