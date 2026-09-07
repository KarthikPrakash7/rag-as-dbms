"""Reciprocal Rank Fusion for combining ranked lists from multiple retrieval operators."""

from __future__ import annotations

from rag_common.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists via RRF: score = sum(1 / (k + rank)).

    Chunks are deduped by chunk_id; the highest-scoring source occurrence's
    text/metadata is kept, but the score becomes the fused RRF score.
    """
    fused_scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            existing = best_chunk.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                best_chunk[chunk.chunk_id] = chunk

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        chunk = best_chunk[cid].model_copy()
        chunk.score = fused_scores[cid]
        chunk.operator = "rrf_fusion"
        fused.append(chunk)
    return fused
