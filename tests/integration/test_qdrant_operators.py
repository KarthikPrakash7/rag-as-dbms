"""Integration test against a real Qdrant instance (testcontainers) -- no
mocking of the vector store. Exercises the same physical operators the
retrieval service exposes over HTTP. Marked slow: needs Docker, skipped from
the default `pytest -m "not slow"` CI job.

The image is pinned to the same Qdrant version as infra/docker-compose.dev.yml.
testcontainers 4.8.1 defaults to qdrant v1.8.3, which does not implement the
`query_points` API used by qdrant-client 1.11.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest
from qdrant_client.http import models as qm
from retrieval_app import operators
from testcontainers.qdrant import QdrantContainer

QDRANT_IMAGE = "qdrant/qdrant:v1.11.3"


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "info"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not _docker_available(),
        reason="Docker is required for Qdrant testcontainers integration tests",
    ),
]

COLLECTION = "test_docs"
DIM = 8


def _fake_dense_vector(seed: int) -> list[float]:
    vec = [0.0] * DIM
    vec[seed % DIM] = 1.0
    return vec


def _fake_sparse_vector(tokens: list[int]) -> tuple[list[int], list[float]]:
    return tokens, [1.0] * len(tokens)


@pytest.fixture(scope="module")
def qdrant_client():
    with QdrantContainer(image=QDRANT_IMAGE) as container:
        client = container.get_client()
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={"dense": qm.VectorParams(size=DIM, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"sparse": qm.SparseVectorParams()},
        )

        def _vector(seed: int, sparse_indices: list[int]) -> dict:
            return {
                "dense": _fake_dense_vector(seed),
                "sparse": qm.SparseVector(indices=sparse_indices, values=[1.0] * len(sparse_indices)),
            }

        points = [
            qm.PointStruct(
                id=1,
                vector=_vector(0, [1, 2]),
                payload={"chunk_id": "c1", "text": "MVCC keeps multiple row versions", "source": "docs/mvcc"},
            ),
            qm.PointStruct(
                id=2,
                vector=_vector(1, [3, 4]),
                payload={"chunk_id": "c2", "text": "WAL provides durability", "source": "docs/wal"},
            ),
            qm.PointStruct(
                id=3,
                vector=_vector(0, [1, 5]),
                payload={"chunk_id": "c3", "text": "MVCC and vacuum interplay", "source": "docs/vacuum"},
            ),
        ]
        client.upsert(collection_name=COLLECTION, points=points)
        yield client


def test_dense_search_returns_nearest_vector(qdrant_client):
    results = operators.dense_search(qdrant_client, COLLECTION, _fake_dense_vector(0), top_k=2)
    ids = {c.chunk_id for c in results}
    assert "c1" in ids or "c3" in ids
    assert all(c.operator == "dense" for c in results)


def test_sparse_search_matches_by_token_overlap(qdrant_client):
    indices, values = _fake_sparse_vector([1])
    results = operators.sparse_search(qdrant_client, COLLECTION, indices, values, top_k=5)
    ids = {c.chunk_id for c in results}
    assert "c1" in ids and "c3" in ids
    assert "c2" not in ids


def test_hybrid_search_fuses_dense_and_sparse(qdrant_client):
    indices, values = _fake_sparse_vector([1])
    results = operators.hybrid_search(
        qdrant_client, COLLECTION, _fake_dense_vector(0), indices, values, top_k=5
    )
    assert len(results) > 0
    assert all(c.operator == "hybrid" for c in results)


def test_filters_restrict_results(qdrant_client):
    results = operators.dense_search(
        qdrant_client, COLLECTION, _fake_dense_vector(0), top_k=5, filters={"source": "docs/wal"}
    )
    assert all(c.source == "docs/wal" for c in results)
