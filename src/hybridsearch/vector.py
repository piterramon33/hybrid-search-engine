"""Vector leg: sentence-transformers embeddings stored in Qdrant."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "passages"


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local embeddings.

    ``query_prompt`` is text placed in front of every query before it is embedded. Some
    models are trained with one (the BGE family documents an instruction for short
    queries); passages are always embedded as they are.
    """

    def __init__(self, model_name: str, query_prompt: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_prompt = query_prompt
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode_document(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, batch_size=32
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(
            self.query_prompt + text, normalize_embeddings=True, convert_to_numpy=True
        )


class VectorIndex:
    """Passage vectors in a Qdrant collection, searched by cosine similarity.

    Qdrant runs in local in-memory mode, so nothing has to be installed or started. The
    same client code talks to a Qdrant server if you pass one in. Passage embeddings are
    cached on disk, keyed by model name and passage text, because computing them is the
    slow part of start-up.
    """

    def __init__(
        self,
        embedder: Embedder,
        texts: Sequence[str],
        cache_dir: Path | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.embedder = embedder
        vectors = self._load_or_embed(texts, cache_dir)
        self.client = client or QdrantClient(":memory:")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=int(vectors.shape[1]), distance=Distance.COSINE),
        )
        self.client.upsert(
            COLLECTION,
            points=[PointStruct(id=i, vector=vector.tolist()) for i, vector in enumerate(vectors)],
        )

    def _load_or_embed(self, texts: Sequence[str], cache_dir: Path | None) -> np.ndarray:
        if cache_dir is None:
            return np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)
        digest = hashlib.sha256(self.embedder.name.encode("utf-8"))
        for text in texts:
            digest.update(b"\x00" + text.encode("utf-8"))
        fingerprint = digest.hexdigest()
        vectors_path = cache_dir / "embeddings.npy"
        meta_path = cache_dir / "embeddings.json"
        if vectors_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fingerprint:
                return np.load(vectors_path)
        vectors = np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, vectors)
        meta_path.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embedder.embed_query(query), dtype=np.float32)

    def search(self, query_vector: np.ndarray, limit: int) -> list[tuple[int, float]]:
        """Nearest ``limit`` passages as ``(position, cosine similarity)``, best first."""
        response = self.client.query_points(
            COLLECTION, query=query_vector.tolist(), limit=limit, with_payload=False
        )
        return [(int(point.id), float(point.score)) for point in response.points]
