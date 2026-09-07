"""LangChain-compatible Embeddings wrapper around our own embedding-service,
so ragas uses the exact same local BGE model as the production pipeline
instead of pulling in a second embeddings dependency."""

from __future__ import annotations

import httpx
from langchain_core.embeddings import Embeddings


class EmbeddingServiceEmbeddings(Embeddings):
    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.post(f"{self.base_url}/embed/dense", json={"texts": texts, "is_query": False})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
