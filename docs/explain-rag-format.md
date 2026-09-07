# EXPLAIN RAG format

`EXPLAIN RAG` is this project's answer to Postgres's `EXPLAIN ANALYZE`: a
structured, inspectable record of exactly how a query was planned and
executed. It's the `QueryTrace` schema (`libs/rag_common/rag_common/schemas.py`),
returned by `POST /query` when `explain: true`, fetchable later via
`GET /explain/{trace_id}`, and rendered as a tree by `ragctl explain`.

## Shape

```jsonc
{
  "trace_id": "3f9a...",
  "query": "How does MVCC affect vacuuming ...?",
  "profile": {
    "query_class": "multi_hop",
    "confidence": 0.65,
    "is_terminology_heavy": true,
    "used_llm_fallback": false,
    "entities": [], "dates": [], "versions": []
  },
  "plan": {
    "kind": "decomposition_hybrid_rerank",
    "model_tier": "quality",
    "estimate": { "latency_ms": 1540.0, "expected_recall_proxy": 0.93, "compute_cost": 6.0 },
    "rejected_alternatives": [
      { "kind": "dense_only", "estimate": {...}, "feasible": true,
        "rejection_reason": null },
      { "kind": "hybrid_dense_bm25", "estimate": {...}, "feasible": true,
        "rejection_reason": null }
    ],
    "sub_queries": ["What is MVCC?", "How does vacuum reclaim space in PostgreSQL?"],
    "top_k": 12, "rerank_top_k": 5
  },
  "stages": [
    { "name": "analyze", "duration_ms": 12.4, "metadata": {"query_class": "multi_hop", ...} },
    { "name": "optimize", "duration_ms": 0.3, "metadata": {"plan_kind": "decomposition_hybrid_rerank"} },
    { "name": "retrieve", "duration_ms": 980.1, "metadata": {"n_chunks": 5, "sub_queries": [...]} },
    { "name": "build_context", "duration_ms": 0.8, "metadata": {"n_included": 5} },
    { "name": "generate", "duration_ms": 2100.5, "metadata": {"answer_len": 812} }
  ],
  "total_duration_ms": 3094.1,
  "retrieved": [ {"chunk_id": "...", "text": "...", "score": 0.031, "operator": "rerank"} ],
  "citations": [ {"marker": "[1]", "chunk_id": "...", "source": "https://www.postgresql.org/docs/current/mvcc-intro.html"} ],
  "answer": "MVCC keeps multiple row versions [1], which means vacuum can only reclaim ..."
}
```

## Worked example per query class

**Factual** -- `"What is a tuple in PostgreSQL?"`
Analyzer: `factual`, high confidence (no comparative/temporal/multi-hop
markers). Optimizer, under the default budget, tends to pick
`hybrid_dense_bm25` (better recall than dense-only for a small latency
premium) unless the query is *not* terminology-heavy, in which case
`dense_only`'s cheaper cost can win on a tight budget.

**Temporal** -- `"What changed in PostgreSQL 16.4?"`
Analyzer extracts `versions: ["16.4"]` via `PG_VERSION_PATTERN`, classifies
as `temporal`. Optimizer's candidate set now includes
`hybrid_with_metadata_filter` (only ever a candidate when
versions/dates/explicit filters are present), which filters retrieval to
`version_tag: ["16.4"]` -- see `plan.metadata_filters` in the trace.

**Comparative** -- `"GIN vs GiST indexes?"`
Analyzer detects the `" vs "` marker -> `comparative`, high confidence. The
recall-proxy table favors decomposition plans for comparative queries (each
side of the comparison retrieved somewhat independently, then fused), so
`multi_query_decomposition_fusion` or `decomposition_hybrid_rerank` is
typically chosen if the latency budget allows it; `plan.sub_queries` shows
the two (or more) sub-questions Ollama generated.

**Multi-hop** -- `"How does MVCC affect vacuuming, and why does that matter
for long-running transactions?"`
Two markers fire (`"and why"` + two `?`s) -> `multi_hop`. This class has the
lowest dense-only recall proxy of the four (0.4) and the highest
decomposition-plan recall proxy (0.93), so the optimizer strongly favors
`decomposition_hybrid_rerank` whenever the budget permits -- this is the
class the `--force_plan` strategy comparison in `scripts/run_eval.py` shows
the widest quality gap for.

## Reading it via `ragctl`

```bash
ragctl explain <trace_id>            # Postgres-EXPLAIN-ANALYZE-style tree
ragctl explain <trace_id> --format json
ragctl query "how does wal support replication?" --explain
```
