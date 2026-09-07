"""Ingestion pipeline: read data/corpus/*.json -> chunk -> embed (dense+sparse) -> upsert Qdrant.

Dense and sparse vectors are written into the SAME collection as named
vectors ("dense" / "sparse") so Phase 2 hybrid retrieval requires no
re-ingestion -- the dual-index (per embedding-model-version) pattern lives at
the collection-name level, not the vector level.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ingestion_app.chunker import chunk_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingestion")

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMBEDDING_SERVICE_URL = os.environ.get("EMBEDDING_SERVICE_URL", "http://localhost:8001")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "768"))
COLLECTION_PREFIX = os.environ.get("QDRANT_COLLECTION_PREFIX", "docs")
COLLECTION_VERSION = os.environ.get("QDRANT_COLLECTION_VERSION", "v1")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))
BATCH_SIZE = int(os.environ.get("INGEST_BATCH_SIZE", "16"))


def collection_name(model_name: str = EMBEDDING_MODEL, version: str = COLLECTION_VERSION) -> str:
    safe = model_name.replace("/", "_").replace("-", "_").replace(".", "_")
    return f"{COLLECTION_PREFIX}_{safe}_{version}"


def ensure_collection(client: QdrantClient, name: str) -> None:
    if client.collection_exists(name):
        log.info("collection %s already exists", name)
        return
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": qm.VectorParams(size=EMBEDDING_DIM, distance=qm.Distance.COSINE)},
        sparse_vectors_config={"sparse": qm.SparseVectorParams()},
    )
    log.info("created collection %s", name)


def load_corpus(corpus_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(corpus_dir.glob("*.json")):
        docs.append(json.loads(path.read_text(encoding="utf-8")))
    return docs


def embed_batch(http: httpx.Client, texts: list[str], is_query: bool = False) -> list[list[float]]:
    resp = http.post(
        f"{EMBEDDING_SERVICE_URL}/embed/dense",
        json={"texts": texts, "is_query": is_query},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def embed_sparse_batch(http: httpx.Client, texts: list[str]) -> list[dict]:
    resp = http.post(f"{EMBEDDING_SERVICE_URL}/embed/sparse", json={"texts": texts}, timeout=120)
    resp.raise_for_status()
    return resp.json()["vectors"]


def default_corpus_dir() -> Path:
    env_dir = os.environ.get("CORPUS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "data" / "corpus"


def run(corpus_dir: Path | None = None) -> int:
    corpus_dir = corpus_dir or default_corpus_dir()
    docs = load_corpus(corpus_dir)
    if not docs:
        log.warning("no corpus documents found in %s -- run scripts/fetch_corpus.py first", corpus_dir)
        return 0

    qclient = QdrantClient(url=QDRANT_URL)
    name = collection_name()
    ensure_collection(qclient, name)

    total_chunks = 0
    with httpx.Client() as http:
        for doc in docs:
            chunks = chunk_text(doc["text"], chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            if not chunks:
                continue

            for batch_start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[batch_start : batch_start + BATCH_SIZE]
                texts = [c.text for c in batch]
                dense_vecs = embed_batch(http, texts, is_query=False)
                sparse_vecs = embed_sparse_batch(http, texts)

                points = []
                for chunk, dense, sparse in zip(batch, dense_vecs, sparse_vecs, strict=False):
                    chunk_id = f"{doc['id']}_{chunk.index}"
                    points.append(
                        qm.PointStruct(
                            id=_point_id(chunk_id),
                            vector={
                                "dense": dense,
                                "sparse": qm.SparseVector(indices=sparse["indices"], values=sparse["values"]),
                            },
                            payload={
                                "chunk_id": chunk_id,
                                "text": chunk.text,
                                "source": doc["url"],
                                "title": doc.get("title"),
                                "doc_type": doc.get("doc_type"),
                                "published_date": doc.get("published_date"),
                                "version_tag": doc.get("version_tag"),
                                "section_path": doc.get("section_path"),
                            },
                        )
                    )
                qclient.upsert(collection_name=name, points=points)
                total_chunks += len(points)
                log.info("upserted %d chunks (doc=%s)", len(points), doc.get("title"))

    log.info("done. total chunks indexed: %d into collection=%s", total_chunks, name)
    return total_chunks


def _point_id(chunk_id: str) -> int:
    import hashlib

    return int(hashlib.sha1(chunk_id.encode("utf-8")).hexdigest()[:16], 16) % (2**63)


if __name__ == "__main__":
    run()
