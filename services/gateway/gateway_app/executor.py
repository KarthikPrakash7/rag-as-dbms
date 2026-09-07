"""Executes a chosen PhysicalPlan by dispatching to embedding-service,
retrieval-service, and (for rerank plans) the reranker -- the gateway-side
counterpart to the "worker nodes" in services/retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from rag_common.fusion import reciprocal_rank_fusion
from rag_common.schemas import PhysicalPlan, PlanKind, RetrievedChunk

from gateway_app.generation.decomposition import decompose


@dataclass
class ExecutorConfig:
    embedding_service_url: str
    retrieval_service_url: str
    reranker_service_url: str
    ollama_url: str
    ollama_model_fast: str
    collection: str


async def _embed_dense(http: httpx.AsyncClient, cfg: ExecutorConfig, texts: list[str]) -> list[list[float]]:
    resp = await http.post(
        f"{cfg.embedding_service_url}/embed/dense", json={"texts": texts, "is_query": True}, timeout=30
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


async def _embed_sparse(http: httpx.AsyncClient, cfg: ExecutorConfig, texts: list[str]) -> list[dict]:
    resp = await http.post(f"{cfg.embedding_service_url}/embed/sparse", json={"texts": texts}, timeout=30)
    resp.raise_for_status()
    return resp.json()["vectors"]


async def _retrieve(
    http: httpx.AsyncClient,
    cfg: ExecutorConfig,
    mode: str,
    top_k: int,
    filters: dict,
    dense_vector: list[float] | None = None,
    sparse_vector: dict | None = None,
) -> list[RetrievedChunk]:
    payload = {"collection": cfg.collection, "top_k": top_k, "filters": filters}
    if dense_vector is not None:
        payload["dense_vector"] = dense_vector
    if sparse_vector is not None:
        payload["sparse_vector"] = sparse_vector
    resp = await http.post(f"{cfg.retrieval_service_url}/retrieve/{mode}", json=payload, timeout=30)
    resp.raise_for_status()
    return [RetrievedChunk(**c) for c in resp.json()["chunks"]]


async def _rerank(
    http: httpx.AsyncClient, cfg: ExecutorConfig, query: str, chunks: list[RetrievedChunk], top_k: int
) -> list[RetrievedChunk]:
    if not chunks:
        return []
    resp = await http.post(
        f"{cfg.reranker_service_url}/rerank",
        json={
            "query": query,
            "items": [{"chunk_id": c.chunk_id, "text": c.text} for c in chunks],
            "top_k": top_k,
        },
        timeout=30,
    )
    resp.raise_for_status()
    ranked = resp.json()["ranked"]
    by_id = {c.chunk_id: c for c in chunks}
    out = []
    for item in ranked:
        chunk = by_id[item["chunk_id"]].model_copy()
        chunk.score = item["score"]
        chunk.operator = "rerank"
        out.append(chunk)
    return out


async def execute_plan(
    http: httpx.AsyncClient, cfg: ExecutorConfig, query: str, plan: PhysicalPlan
) -> tuple[list[RetrievedChunk], list[str]]:
    """Returns (retrieved_chunks, sub_queries_used)."""

    if plan.kind == PlanKind.DENSE_ONLY:
        [dense] = await _embed_dense(http, cfg, [query])
        chunks = await _retrieve(http, cfg, "dense", plan.top_k, {}, dense_vector=dense)
        return chunks, []

    if plan.kind in (PlanKind.HYBRID_DENSE_BM25, PlanKind.HYBRID_WITH_METADATA_FILTER):
        [dense] = await _embed_dense(http, cfg, [query])
        [sparse] = await _embed_sparse(http, cfg, [query])
        filters = plan.metadata_filters if plan.kind == PlanKind.HYBRID_WITH_METADATA_FILTER else {}
        chunks = await _retrieve(
            http, cfg, "hybrid", plan.top_k, filters, dense_vector=dense, sparse_vector=sparse
        )
        return chunks, []

    if plan.kind in (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, PlanKind.DECOMPOSITION_HYBRID_RERANK):
        sub_queries = await decompose(http, cfg.ollama_url, cfg.ollama_model_fast, query)
        dense_vecs = await _embed_dense(http, cfg, sub_queries)
        sparse_vecs = await _embed_sparse(http, cfg, sub_queries)

        ranked_lists: list[list[RetrievedChunk]] = []
        for dense, sparse in zip(dense_vecs, sparse_vecs, strict=False):
            chunks = await _retrieve(
                http, cfg, "hybrid", plan.top_k, {}, dense_vector=dense, sparse_vector=sparse
            )
            ranked_lists.append(chunks)

        fused = reciprocal_rank_fusion(ranked_lists, top_k=plan.top_k)

        if plan.kind == PlanKind.DECOMPOSITION_HYBRID_RERANK:
            reranked = await _rerank(http, cfg, query, fused, plan.rerank_top_k or len(fused))
            return reranked, sub_queries

        return fused, sub_queries

    raise ValueError(f"Unhandled plan kind: {plan.kind}")
