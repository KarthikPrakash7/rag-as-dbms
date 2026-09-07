# Architecture

See the diagram in the [README](../README.md#architecture). This document
covers the query-time control flow and where each stage's logic lives.

## Query lifecycle (`POST /query`)

1. **Analyze** (`services/gateway/app/query_analyzer`) -- spaCy NER extracts
   entities/dates, regex extracts PostgreSQL version numbers, a terminology
   gazetteer flags jargon-heavy queries. A rule-based classifier
   (`rules.classify_query`) produces a `QueryClass` (factual / temporal /
   comparative / multi_hop) with a confidence score. Below
   `LOW_CONFIDENCE_THRESHOLD` (0.55), one Ollama classification call is made
   as a fallback -- the only place the analyzer touches an LLM, and only on
   the minority of ambiguous queries.

2. **Optimize** (`services/gateway/app/optimizer`) -- `CostModel.estimate`
   scores every `PlanKind` against the query profile (seeded static
   latency/recall-proxy/compute-cost tables). `optimizer.choose_plan` filters
   to plans that fit the request's latency/cost budget, then picks the
   highest expected-recall plan among those, tie-breaking on latency.
   Rejected alternatives and their rejection reasons are kept on the
   `PhysicalPlan` for `EXPLAIN RAG`.

3. **Retrieve** (`services/gateway/app/executor.py` dispatching to
   `services/retrieval`) -- embeds the query (and, for decomposition plans,
   each Ollama-generated sub-query) via `embedding-service`, then calls the
   appropriate physical operator on `retrieval` (`/retrieve/dense`,
   `/retrieve/sparse`, `/retrieve/hybrid`). Decomposition plans fuse
   per-sub-query result lists with Reciprocal Rank Fusion
   (`rag_common.fusion`); `decomposition_hybrid_rerank` additionally calls
   the `reranker` cross-encoder on the fused list.

4. **Build context** (`services/gateway/app/context_builder`) -- dedupes by
   `chunk_id`, greedily includes ranked chunks under a token budget
   (dropping the lowest-ranked tail first), and assigns `[1][2]...` citation
   markers.

5. **Generate** (`services/gateway/app/generation`) -- builds a prompt from
   the context + query, calls Ollama with the plan's chosen `model_tier`
   (`quality` = `qwen2.5:7b-instruct`, `fast` = `phi3.5`).

Every stage is wrapped in `TraceRecorder.stage(...)`
(`libs/rag_common/rag_common/trace.py`), which appends a `StageSpan` to the
`QueryTrace` *and* opens a matching OpenTelemetry span -- one recording path
feeding both `EXPLAIN RAG` and Jaeger, so they can never disagree about
timing.

## Storage

- **Qdrant**: one collection per (embedding model, version) with two named
  vectors, `dense` and `sparse`, in the same collection (ADR 0005).
- **Trace storage**: a local SQLite ring buffer per gateway replica
  (`services/gateway/app/trace_store.py`, default 500 traces) backs
  `/explain/{trace_id}`. OTel spans (Phase 3+) additionally flow to Jaeger
  for longer-lived, cross-replica trace storage.
