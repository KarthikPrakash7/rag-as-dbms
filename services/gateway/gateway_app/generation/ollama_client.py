"""Ollama-backed generation. Two model tiers: quality (default) and fast
(selected by the optimizer under a tight latency budget)."""

from __future__ import annotations

import httpx
from rag_common.schemas import ModelTier

SYSTEM_PROMPT = (
    "You are a documentation assistant. Answer ONLY using the numbered context "
    "passages provided. Cite every claim with the matching [n] marker. If the "
    "context does not contain the answer, say so explicitly -- do not guess."
)

PROMPT_TEMPLATE = """Context:
{context}

Question: {query}

Answer using only the context above, with [n] citations:"""


def build_prompt(query: str, context: str) -> str:
    return PROMPT_TEMPLATE.format(context=context, query=query)


async def generate(
    http: httpx.AsyncClient,
    ollama_url: str,
    model_tier: ModelTier,
    quality_model: str,
    fast_model: str,
    query: str,
    context: str,
    timeout: float = 180.0,
) -> str:
    model = quality_model if model_tier == ModelTier.QUALITY else fast_model
    prompt = build_prompt(query, context)

    resp = await http.post(
        f"{ollama_url}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "").strip()


async def classify(http: httpx.AsyncClient, ollama_url: str, model: str, prompt: str) -> str:
    resp = await http.post(
        f"{ollama_url}/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False},
        timeout=15.0,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")
