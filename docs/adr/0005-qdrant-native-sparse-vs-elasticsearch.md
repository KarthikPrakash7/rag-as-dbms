# ADR 0005: Qdrant native sparse vectors over a separate Elasticsearch/BM25 cluster

## Status
Accepted

## Context
Hybrid retrieval (dense + BM25-style keyword search) traditionally means
running a second stateful search system (Elasticsearch/OpenSearch) alongside
the vector store, and fusing results application-side.

## Decision
Use Qdrant's native sparse vectors (`SparseVectorParams`, FastEmbed's BM25
sparse embedder) in the *same* collection as the dense vectors, and let
Qdrant do server-side hybrid search via `query_points(prefetch=[...],
query=FusionQuery(fusion=Fusion.RRF))` (see `services/retrieval/app/operators.py:hybrid_search`).

## Consequences
- One stateful cluster to run/replicate/chaos-test instead of two -- directly
  supports keeping Phase 4 (multi-node replication/failover) tractable in
  Docker Compose.
- Fusion happens server-side in Qdrant in a single round trip, rather than
  the gateway fetching two ranked lists and fusing them in Python -- lower
  latency, and one less place fusion logic can drift from what's actually
  indexed.
- `rag_common.fusion.reciprocal_rank_fusion` (client-side RRF) still exists
  for the multi-query decomposition plans, where *sub-query* results (not
  dense-vs-sparse results) need fusing -- a genuinely different fusion axis
  that Qdrant's server-side fusion doesn't cover.
- Accepted tradeoff: Qdrant's sparse-vector BM25 is not as fully-featured as
  Elasticsearch's text analysis pipeline (custom analyzers, fuzzy matching,
  etc.). Not needed for this corpus/use case.
