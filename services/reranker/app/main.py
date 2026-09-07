"""Cross-encoder reranking microservice. CPU by default, CUDA auto-detected."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base")

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import CrossEncoder

    _state["model"] = CrossEncoder(RERANKER_MODEL)
    yield
    _state.clear()


app = FastAPI(title="reranker", lifespan=lifespan)


class RerankItem(BaseModel):
    chunk_id: str
    text: str


class RerankRequest(BaseModel):
    query: str
    items: list[RerankItem]
    top_k: int | None = None


class RerankedItem(BaseModel):
    chunk_id: str
    score: float


class RerankResponse(BaseModel):
    ranked: list[RerankedItem]
    model: str


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    model = _state["model"]
    pairs = [(req.query, item.text) for item in req.items]
    scores = model.predict(pairs) if pairs else []
    items_scores = zip(req.items, scores, strict=False)
    ranked = sorted(
        (RerankedItem(chunk_id=item.chunk_id, score=float(score)) for item, score in items_scores),
        key=lambda r: r.score,
        reverse=True,
    )
    if req.top_k is not None:
        ranked = ranked[: req.top_k]
    return RerankResponse(ranked=ranked, model=RERANKER_MODEL)
