# ADR 0004: Query Analyzer/Optimizer/Context Builder/Generation stay in-process

## Status
Accepted

## Context
It would be architecturally "tidy" to make every logical component its own
microservice (analyzer-service, optimizer-service, context-builder-service,
generation-service), mirroring the retrieval/reranker/embedding split. But a
real DBMS's query engine -- parser, planner, executor -- is one process, not
an RPC-split set of services, precisely because query planning is
latency-sensitive and the components share fast in-memory state (the query
profile, the chosen plan, intermediate chunk lists).

## Decision
Query Analyzer, Retrieval Optimizer, Context Builder, and Generation live as
in-process Python modules inside `services/gateway` (`app/query_analyzer`,
`app/optimizer`, `app/context_builder`, `app/generation`). Each module is
unit-testable as pure functions/classes independent of FastAPI.

Real service boundaries are reserved for components that need independent
scaling, are model-heavy, or are legitimately a separate "tier" in the
DBMS analogy:

- **Qdrant** -- the data tier, must be distributed (ADR 0001).
- **embedding-service**, **reranker** -- model-heavy, shared across
  ingestion and query time, independently scalable (e.g. GPU-backed
  reranker replicas vs. CPU-only gateway replicas).
- **retrieval** -- the "worker nodes" that execute physical operators
  against Qdrant; horizontally replicable independent of the gateway.
- **advisor** (Phase 6) -- offline/batch, decoupled on purpose so it never
  sits on the query hot path.

## Consequences
- Lower latency on the hot path (`/query`): no extra HTTP hops for
  analyze/optimize/build-context/generate-prompt-assembly.
- Each gateway module is directly unit-testable without spinning up a
  service (`services/gateway/app/optimizer/cost_model.py` has no FastAPI
  dependency at all).
- The gateway is a single point of horizontal scaling for the whole
  "query engine" -- acceptable since it's stateless (aside from the
  in-memory httpx client and the local `TraceStore` used by `/explain`,
  which is per-replica and not meant to be authoritative long-term storage).
- If analyzer/optimizer logic ever needed independent scaling or its own
  release cadence, this ADR would need revisiting -- not expected at this
  project's scale.
