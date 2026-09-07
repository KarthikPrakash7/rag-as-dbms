# ADR 0001: Qdrant over Milvus/pgvector as the vector store

## Status
Accepted

## Context
The project's central conceit is distributed-systems concerns (replication,
failover, sharding) on top of vector search, plus hybrid dense+sparse
retrieval. The vector store needed: a real multi-node clustered mode runnable
in Docker Compose (not just single-node), native sparse-vector support so
hybrid search doesn't require a second stateful search cluster, and a client
library good enough to build physical operators against.

## Decision
Use Qdrant, self-hosted, in a genuine 3-node Raft cluster (Phase 4).

- **vs. pgvector**: pgvector runs inside a single Postgres instance; getting
  genuine multi-node replication/sharding would mean building on Postgres's
  own (heavier, less vector-search-specific) replication story. Also
  thematically confusing to demo "distributed RAG" on top of "single-node
  Postgres extension" for a project whose corpus *is* PostgreSQL docs.
- **vs. Milvus**: Milvus's clustered mode is itself a multi-component
  distributed system (etcd, MinIO/S3, Pulsar/Kafka, query/data/index nodes).
  That's a lot of extra infrastructure to run in Docker Compose for a
  portfolio project, and it becomes its own resilience surface to reason
  about, distracting from the RAG-as-DBMS optimizer/EXPLAIN work.
- Qdrant's Raft-based clustering runs in Compose with just N Qdrant
  containers, and native sparse vectors (`SparseVectorParams`) plus
  server-side `prefetch` + fusion (RRF/DBSF) let dense+sparse hybrid search
  live in one collection without standing up Elasticsearch/OpenSearch
  alongside it (see ADR 0005).

## Consequences
- One less moving part than Milvus for the same distributed-systems story.
- Qdrant's ecosystem/tooling is smaller than Elasticsearch's for pure
  keyword search -- accepted, since BM25-via-sparse-vectors covers the
  hybrid-retrieval use case this project needs.
