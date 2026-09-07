# ADR 0002: Fully local/open-source model stack, no paid APIs

## Status
Accepted

## Context
The project is a portfolio piece meant to be runnable by anyone who clones
it, indefinitely, without an API key or a bill. It also needs the eval
harness (ragas, LLM-judged) to run without paid API calls, since eval is
meant to run repeatedly (CI-schedulable) as strategies/prompts change.

## Decision
- **Generation**: Ollama, `qwen2.5:7b-instruct` as the default "quality"
  tier, `phi3.5` (3.8B) as an optional "fast" tier the optimizer can select
  under a tight latency budget.
- **Embeddings**: `BAAI/bge-base-en-v1.5` (768-dim) via FastEmbed, with
  `bge-small-en-v1.5` as a CPU-latency fallback. BGE requires a query-side
  instruction prefix for correct asymmetric retrieval (see
  `embedding-service`'s `BGE_QUERY_PREFIX`).
- **Reranking**: `BAAI/bge-reranker-base` via `sentence-transformers`, CPU by
  default with CUDA auto-detected.
- **Eval judge**: ragas, configured with the same Ollama model + the same
  embedding-service as the production pipeline (see `libs/eval`) -- not a
  separate paid-API judge model.

## Consequences
- Generation quality is meaningfully below GPT-4/Claude-class models; the
  project's value is in the retrieval/optimizer/observability architecture,
  not generation quality, so this tradeoff is accepted.
- Everything must run on commodity hardware (CPU-capable, GPU optional) --
  keeps the Docker Compose demo actually runnable on a laptop.
- Local-model latency (especially the 7B quality tier) is part of why the
  cost model's latency budgets and the fast/quality tier split exist at all.
