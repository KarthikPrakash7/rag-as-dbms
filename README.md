# rag-dbms-project

[![ci](https://github.com/KarthikPrakash7/rag-as-dbms/actions/workflows/ci.yml/badge.svg)](https://github.com/KarthikPrakash7/rag-as-dbms/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A RAG system architected like a distributed DBMS: a query is analyzed, a
cost-based optimizer picks a physical retrieval strategy, execution is traced
end-to-end (`EXPLAIN RAG`), and the system has real distributed concerns --
multi-node replication/failover, embedding-schema evolution, observability,
and a rule-based performance advisor.

Status: **Phases 1-3 implemented** (single-node ingestion, query
analyzer/optimizer/hybrid retrieval + EXPLAIN RAG, observability + eval
harness). Phases 4-6 (multi-node Qdrant cluster/chaos testing, embedding
migration, performance advisor) are not yet built.

## Architecture

```mermaid
flowchart TB
    client([Client]) -->|POST /query| gateway

    subgraph gateway [Gateway - in-process query engine]
        analyzer[Query Analyzer\nspaCy NER + regex + terminology]
        optimizer[Retrieval Optimizer\ncost model -> PhysicalPlan]
        exec[Executor]
        ctx[Context Builder]
        gen[Generation]
        analyzer --> optimizer --> exec --> ctx --> gen
    end

    exec -->|embed| embedding[Embedding Service\nBGE dense + BM25 sparse]
    exec -->|retrieve| retrieval[Retrieval Service\ndense/sparse/hybrid operators]
    exec -->|rerank| reranker[Reranker\ncross-encoder]
    gen -->|generate| ollama[(Ollama\nqwen2.5 / phi3.5)]

    retrieval --> qdrant[(Qdrant\nnamed dense+sparse vectors)]
    ingestion[Ingestion job] -->|chunk+embed+upsert| qdrant
    ingestion --> embedding

    gateway -->|OTel spans| otel[otel-collector] --> jaeger[(Jaeger)]
    gateway -->|/metrics| prometheus[(Prometheus)] --> grafana[(Grafana)]
    evalharness[Eval harness\nragas, golden_qa] -->|force_plan comparison| gateway
    evalharness -->|push| pushgw[(Pushgateway)] --> prometheus
```

## Quickstart

```bash
cp .env.example .env

# 1. Fetch the corpus (PostgreSQL docs + release notes) -- host-side, one-time
make fetch-corpus

# 2. Bring up the core stack (Qdrant, Ollama, embedding-service, reranker,
#    retrieval, gateway)
make dev-up

# 3. Pull the Ollama models used for generation/decomposition
docker exec $(docker ps -qf name=ollama) ollama pull qwen2.5:7b-instruct
docker exec $(docker ps -qf name=ollama) ollama pull phi3.5

# 4. Ingest the corpus into Qdrant (dense + sparse vectors)
make ingest

# 5. Ask a question
curl -X POST http://localhost:8000/query \
  -H "X-API-Key: dev-local-key" -H "Content-Type: application/json" \
  -d '{"query": "What is MVCC and how does it interact with vacuum?", "explain": true}'

# 6. Inspect the plan the optimizer chose, Postgres-EXPLAIN-ANALYZE style
pip install -e cli/ragctl
ragctl explain <trace_id>

# 7. Bring up observability (Prometheus, Grafana, Jaeger, otel-collector)
make obs-up   # Grafana: http://localhost:3000, Jaeger: http://localhost:16686

# 8. Compare retrieval strategies head-to-head with ragas (local, no API keys)
python scripts/run_eval.py
```

## Repo layout

- `libs/rag_common` -- shared schemas (`QueryProfile`, `PhysicalPlan`,
  `QueryTrace`), the `TraceRecorder` that feeds both EXPLAIN RAG and OTel,
  and RRF fusion.
- `libs/eval` -- ragas-based evaluation harness, judged by the local Ollama
  model + local embedding-service (no paid API keys).
- `services/gateway` -- the query engine: analyzer, optimizer, executor,
  context builder, generation, all in-process (see `docs/adr/0004`).
- `services/retrieval` -- physical operators (dense/sparse/hybrid) executed
  against Qdrant; horizontally replicable.
- `services/embedding-service`, `services/reranker` -- shared, model-heavy
  microservices.
- `services/ingestion` -- fetch/chunk/embed/index pipeline.
- `cli/ragctl` -- `ragctl explain <trace_id>` / `ragctl query "<question>"`.
- `infra/` -- Docker Compose files (dev stack + observability overlay),
  Qdrant/Prometheus/Grafana/otel-collector config.
- `docs/adr/` -- architecture decision records.
- `tests/` -- `unit/` (pure logic, no I/O), `integration/` (Qdrant
  testcontainers, marked `slow`; skipped when Docker is unavailable).

CI runs lint, unit tests, Qdrant integration tests, and Docker image builds.
The ragas eval workflow is manual (`workflow_dispatch`) because it needs the
full local model stack; pull requests that touch eval code run a golden-QA
smoke check instead of a weekly scheduled job.

See `docs/architecture.md` and `docs/explain-rag-format.md` for more detail,
and `docs/adr/` for the reasoning behind the key decisions.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Karthik Prakash.
