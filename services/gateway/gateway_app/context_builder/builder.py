"""Dedupe + token-budget-aware context assembly with [1][2]-style citations.

Pure logic (no I/O) so it's directly unit-testable: given ranked chunks and a
budget, produce the exact prompt-context string plus the citation list the
generation stage cites against.
"""

from __future__ import annotations

from rag_common.schemas import Citation, RetrievedChunk

CHARS_PER_TOKEN_ESTIMATE = 4  # rough heuristic, avoids a tokenizer dependency in the gateway


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN_ESTIMATE)


def dedupe_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        out.append(chunk)
    return out


def build_context(
    chunks: list[RetrievedChunk],
    token_budget: int = 2000,
) -> tuple[str, list[Citation], list[RetrievedChunk]]:
    """Returns (context_text, citations, included_chunks).

    Chunks are already rank-ordered (best first). If the budget is
    exceeded, lowest-ranked chunks are dropped first (i.e. we truncate the
    tail of the ranked list, not the middle).
    """
    deduped = dedupe_chunks(chunks)

    included: list[RetrievedChunk] = []
    used_tokens = 0
    for chunk in deduped:
        cost = _estimate_tokens(chunk.text)
        if used_tokens + cost > token_budget and included:
            break
        included.append(chunk)
        used_tokens += cost

    citations: list[Citation] = []
    blocks: list[str] = []
    for i, chunk in enumerate(included, start=1):
        marker = f"[{i}]"
        citations.append(Citation(marker=marker, chunk_id=chunk.chunk_id, source=chunk.source))
        blocks.append(f"{marker} (source: {chunk.source})\n{chunk.text}")

    context_text = "\n\n".join(blocks)
    return context_text, citations, included
