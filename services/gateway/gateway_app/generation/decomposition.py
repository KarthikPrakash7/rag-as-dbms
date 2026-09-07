"""Multi-query decomposition: split a comparative/multi-hop question into
2-4 retrievable sub-questions via a templated Ollama call. Results are fused
downstream with Reciprocal Rank Fusion (rag_common.fusion)."""

from __future__ import annotations

import httpx

DECOMPOSITION_PROMPT = """Break the following question into 2 to 4 simpler, independently \
searchable sub-questions that together would let someone answer the original question. \
Output ONLY the sub-questions, one per line, no numbering, no extra text.

Question: {query}"""


async def decompose(http: httpx.AsyncClient, ollama_url: str, model: str, query: str) -> list[str]:
    resp = await http.post(
        f"{ollama_url}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": DECOMPOSITION_PROMPT.format(query=query)}],
            "stream": False,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "")
    sub_queries = [line.strip("-* \t") for line in content.splitlines() if line.strip()]
    sub_queries = [q for q in sub_queries if len(q) > 3][:4]
    return sub_queries or [query]
