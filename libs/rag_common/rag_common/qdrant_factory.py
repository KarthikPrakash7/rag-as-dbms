"""Qdrant client construction. Phase 4 upgrades this to multi-endpoint failover."""

from __future__ import annotations

from qdrant_client import QdrantClient


def make_qdrant_client(url: str) -> QdrantClient:
    return QdrantClient(url=url)
