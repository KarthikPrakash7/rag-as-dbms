"""Shared env-var configuration. Each service reads what it needs; defaults match .env.example."""

from __future__ import annotations

import os


def env(key: str, default: str | None = None) -> str:
    value = os.environ.get(key, default)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


def env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    return float(raw) if raw is not None else default


def env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    return int(raw) if raw is not None else default


class Settings:
    """Lazy, service-agnostic settings. Each service instantiates once at import time."""

    def __init__(self) -> None:
        self.qdrant_url = env("QDRANT_URL", "http://localhost:6333")
        self.qdrant_collection_prefix = env("QDRANT_COLLECTION_PREFIX", "docs")
        self.ollama_url = env("OLLAMA_URL", "http://localhost:11434")
        self.ollama_model_quality = env("OLLAMA_MODEL_QUALITY", "qwen2.5:7b-instruct")
        self.ollama_model_fast = env("OLLAMA_MODEL_FAST", "phi3.5")
        self.embedding_service_url = env("EMBEDDING_SERVICE_URL", "http://localhost:8001")
        self.embedding_model = env("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        self.embedding_dim = env_int("EMBEDDING_DIM", 768)
        self.reranker_service_url = env("RERANKER_SERVICE_URL", "http://localhost:8002")
        self.retrieval_service_url = env("RETRIEVAL_SERVICE_URL", "http://localhost:8003")
        self.api_key = env("API_KEY", "dev-local-key")
        self.latency_budget_ms_default = env_float("LATENCY_BUDGET_MS_DEFAULT", 3000)
        self.otel_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")

    def collection_name(self, model_name: str, version: str = "v1") -> str:
        safe_model = model_name.replace("/", "_").replace("-", "_").replace(".", "_")
        return f"{self.qdrant_collection_prefix}_{safe_model}_{version}"


settings = Settings()
