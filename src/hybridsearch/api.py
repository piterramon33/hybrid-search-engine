"""HTTP API.

Run:  uvicorn hybridsearch.api:app
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import config
from .engine import MODES, SearchEngine


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)
    vector_weight: float = Field(
        default=config.VECTOR_WEIGHT, ge=0.0, le=1.0,
        description="Share of the fusion weight given to vector search; BM25 gets the rest.",
    )
    rrf_k: int = Field(default=config.RRF_K, ge=1, le=1000)
    exact_match: bool = Field(
        default=False,
        description="Put passages that contain a rare identifier from the query (such as F-021) first.",
    )
    rerank_depth: int = Field(
        default=config.RERANK_DEPTH, ge=5, le=100,
        description="How many fused candidates the reranker reads.",
    )


class HitOut(BaseModel):
    rank: int
    id: str
    kind: str
    title: str
    text: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    rerank_score: float | None
    exact_match: bool


class SearchResponse(BaseModel):
    query: str
    mode: str
    hits: list[HitOut]
    bm25_matches: int | None
    timings_ms: dict[str, float]


def create_app(engine: SearchEngine | None = None) -> FastAPI:
    """Build the app. Pass an engine to skip model loading (the tests do)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or SearchEngine.from_config()
        yield

    app = FastAPI(
        title="Hybrid search engine",
        description="BM25 and vector retrieval fused by reciprocal rank, then reranked.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        current: SearchEngine = request.app.state.engine
        return {
            "status": "ok",
            "passages": len(current.passages),
            "embedding_model": current.vectors.embedder.name,
            "rerank_model": current.reranker.name if current.reranker else None,
            "modes": list(MODES),
        }

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        current: SearchEngine = request.app.state.engine
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="query must not be blank")
        if body.mode.endswith("_rerank") and current.reranker is None:
            raise HTTPException(status_code=400, detail=f"mode {body.mode!r} needs a reranker")
        result = current.search(
            body.query,
            mode=body.mode,
            top_k=body.top_k,
            vector_weight=body.vector_weight,
            rrf_k=body.rrf_k,
            rerank_depth=body.rerank_depth,
            exact_match=body.exact_match,
        )
        return SearchResponse(
            query=result.query,
            mode=result.mode,
            bm25_matches=result.bm25_matches,
            timings_ms={stage: round(value, 2) for stage, value in result.timings_ms.items()},
            hits=[
                HitOut(
                    rank=hit.rank,
                    id=hit.passage.id,
                    kind=hit.passage.kind,
                    title=hit.passage.title,
                    text=hit.passage.text,
                    score=hit.score,
                    bm25_rank=hit.bm25_rank,
                    vector_rank=hit.vector_rank,
                    rerank_score=hit.rerank_score,
                    exact_match=hit.exact_match,
                )
                for hit in result.hits
            ],
        )

    return app


app = create_app()
