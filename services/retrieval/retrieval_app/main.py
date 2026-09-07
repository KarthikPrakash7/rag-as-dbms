"""Retrieval service: executes physical operators against Qdrant.

The gateway's optimizer picks a PhysicalPlan; this service is the "worker
node" that actually runs it. Horizontally replicable -- stateless aside from
the Qdrant client connection.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from rag_common.metrics import instrument_metrics
from rag_common.otel_setup import instrument_fastapi
from rag_common.schemas import RetrievedChunk

from retrieval_app import operators

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["qdrant"] = QdrantClient(url=QDRANT_URL)
    yield
    _state.clear()


app = FastAPI(title="retrieval", lifespan=lifespan)
instrument_metrics(app)
instrument_fastapi(app, "retrieval", os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))


class SparseVectorIn(BaseModel):
    indices: list[int]
    values: list[float]


class RetrieveRequest(BaseModel):
    collection: str
    top_k: int = 8
    filters: dict[str, Any] = {}
    dense_vector: list[float] | None = None
    sparse_vector: SparseVectorIn | None = None


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/retrieve/dense", response_model=RetrieveResponse)
def retrieve_dense(req: RetrieveRequest) -> RetrieveResponse:
    assert req.dense_vector is not None, "dense_vector required"
    chunks = operators.dense_search(
        _state["qdrant"], req.collection, req.dense_vector, req.top_k, req.filters
    )
    return RetrieveResponse(chunks=chunks)


@app.post("/retrieve/sparse", response_model=RetrieveResponse)
def retrieve_sparse(req: RetrieveRequest) -> RetrieveResponse:
    assert req.sparse_vector is not None, "sparse_vector required"
    chunks = operators.sparse_search(
        _state["qdrant"],
        req.collection,
        req.sparse_vector.indices,
        req.sparse_vector.values,
        req.top_k,
        req.filters,
    )
    return RetrieveResponse(chunks=chunks)


@app.post("/retrieve/hybrid", response_model=RetrieveResponse)
def retrieve_hybrid(req: RetrieveRequest) -> RetrieveResponse:
    assert req.dense_vector is not None and req.sparse_vector is not None, "both vectors required"
    chunks = operators.hybrid_search(
        _state["qdrant"],
        req.collection,
        req.dense_vector,
        req.sparse_vector.indices,
        req.sparse_vector.values,
        req.top_k,
        req.filters,
    )
    return RetrieveResponse(chunks=chunks)
