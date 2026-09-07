"""Physical retrieval operators executed against Qdrant.

Each function is a "physical operator" in the DBMS sense: a single access
method the optimizer's chosen PhysicalPlan composes. Dense and sparse both
read from the same collection's named vectors; hybrid fusion is delegated to
Qdrant's server-side prefetch + RRF so we don't ship vectors back and forth
twice.
"""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rag_common.schemas import RetrievedChunk


def _to_chunk(point: Any, operator: str) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=payload.get("chunk_id", str(point.id)),
        text=payload.get("text", ""),
        score=point.score if point.score is not None else 0.0,
        source=payload.get("source", ""),
        doc_type=payload.get("doc_type"),
        published_date=payload.get("published_date"),
        version_tag=payload.get("version_tag"),
        section_path=payload.get("section_path"),
        operator=operator,
    )


def _build_filter(filters: dict[str, Any]) -> qm.Filter | None:
    if not filters:
        return None
    conditions = []
    for key, value in filters.items():
        if isinstance(value, dict) and ("gte" in value or "lte" in value):
            conditions.append(qm.FieldCondition(key=key, range=qm.Range(**value)))
        elif isinstance(value, list):
            conditions.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=value)))
        else:
            conditions.append(qm.FieldCondition(key=key, match=qm.MatchValue(value=value)))
    return qm.Filter(must=conditions)


def dense_search(
    client: QdrantClient,
    collection: str,
    query_vector: list[float],
    top_k: int,
    filters: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    result = client.query_points(
        collection_name=collection,
        query=query_vector,
        using="dense",
        limit=top_k,
        query_filter=_build_filter(filters or {}),
        with_payload=True,
    )
    return [_to_chunk(p, "dense") for p in result.points]


def sparse_search(
    client: QdrantClient,
    collection: str,
    sparse_indices: list[int],
    sparse_values: list[float],
    top_k: int,
    filters: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    result = client.query_points(
        collection_name=collection,
        query=qm.SparseVector(indices=sparse_indices, values=sparse_values),
        using="sparse",
        limit=top_k,
        query_filter=_build_filter(filters or {}),
        with_payload=True,
    )
    return [_to_chunk(p, "sparse") for p in result.points]


def hybrid_search(
    client: QdrantClient,
    collection: str,
    dense_vector: list[float],
    sparse_indices: list[int],
    sparse_values: list[float],
    top_k: int,
    filters: dict[str, Any] | None = None,
    fusion: qm.Fusion = qm.Fusion.RRF,
) -> list[RetrievedChunk]:
    """Server-side hybrid: Qdrant prefetches both named vectors, fuses via RRF/DBSF."""
    qfilter = _build_filter(filters or {})
    result = client.query_points(
        collection_name=collection,
        prefetch=[
            qm.Prefetch(query=dense_vector, using="dense", limit=top_k * 2, filter=qfilter),
            qm.Prefetch(
                query=qm.SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                limit=top_k * 2,
                filter=qfilter,
            ),
        ],
        query=qm.FusionQuery(fusion=fusion),
        limit=top_k,
        with_payload=True,
    )
    return [_to_chunk(p, "hybrid") for p in result.points]
