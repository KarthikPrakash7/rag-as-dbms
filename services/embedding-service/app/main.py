"""Shared embedding microservice: dense (BGE) + sparse (BM25) embeddings.

Used at both ingestion time and query time so the embedding model is a single
shared, independently scalable component -- never duplicated in-process.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

DENSE_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
SPARSE_MODEL_NAME = os.environ.get("SPARSE_EMBEDDING_MODEL", "Qdrant/bm25")

# BGE models require this instruction prefix on QUERIES ONLY for correct
# asymmetric retrieval; documents are embedded with no prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_models: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from fastembed import SparseTextEmbedding, TextEmbedding

    _models["dense"] = TextEmbedding(model_name=DENSE_MODEL_NAME)
    _models["sparse"] = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    yield
    _models.clear()


app = FastAPI(title="embedding-service", lifespan=lifespan)


class DenseEmbedRequest(BaseModel):
    texts: list[str]
    is_query: bool = False


class DenseEmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dim: int


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class SparseEmbedRequest(BaseModel):
    texts: list[str]


class SparseEmbedResponse(BaseModel):
    vectors: list[SparseVector]
    model: str


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    return {"ready": "dense" in _models and "sparse" in _models}


@app.get("/info")
def info() -> dict:
    return {"dense_model": DENSE_MODEL_NAME, "sparse_model": SPARSE_MODEL_NAME}


@app.post("/embed/dense", response_model=DenseEmbedResponse)
def embed_dense(req: DenseEmbedRequest) -> DenseEmbedResponse:
    texts = [BGE_QUERY_PREFIX + t for t in req.texts] if req.is_query else req.texts
    model = _models["dense"]
    vectors = [v.tolist() for v in model.embed(texts)]
    dim = len(vectors[0]) if vectors else 0
    return DenseEmbedResponse(embeddings=vectors, model=DENSE_MODEL_NAME, dim=dim)


@app.post("/embed/sparse", response_model=SparseEmbedResponse)
def embed_sparse(req: SparseEmbedRequest) -> SparseEmbedResponse:
    model = _models["sparse"]
    results = list(model.embed(req.texts))
    vectors = [
        SparseVector(indices=r.indices.tolist(), values=r.values.tolist()) for r in results
    ]
    return SparseEmbedResponse(vectors=vectors, model=SPARSE_MODEL_NAME)
