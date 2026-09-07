"""Contract tests: EXPLAIN RAG's shape (QueryTrace/PhysicalPlan) is relied on
by ragctl, the gateway's /explain endpoint, and the eval harness. A field
rename or removal here is a breaking change and should fail CI loudly rather
than surface as a silent runtime KeyError downstream.
"""

from rag_common.schemas import PhysicalPlan, QueryTrace

REQUIRED_TRACE_FIELDS = {
    "trace_id",
    "query",
    "profile",
    "plan",
    "retrieved",
    "reranked",
    "answer",
    "citations",
    "stages",
    "total_duration_ms",
    "created_at",
}

REQUIRED_PLAN_FIELDS = {
    "kind",
    "model_tier",
    "estimate",
    "rejected_alternatives",
    "metadata_filters",
    "sub_queries",
    "top_k",
    "rerank_top_k",
}


def test_query_trace_schema_has_required_fields():
    fields = set(QueryTrace.model_fields.keys())
    assert REQUIRED_TRACE_FIELDS <= fields


def test_physical_plan_schema_has_required_fields():
    fields = set(PhysicalPlan.model_fields.keys())
    assert REQUIRED_PLAN_FIELDS <= fields


def test_query_trace_round_trips_through_json():
    trace = QueryTrace(query="what is wal")
    trace.start_stage("analyze").finish(foo="bar")
    trace.finalize()

    raw = trace.model_dump_json()
    restored = QueryTrace.model_validate_json(raw)

    assert restored.query == trace.query
    assert restored.trace_id == trace.trace_id
    assert restored.stages[0].name == "analyze"
    assert restored.stages[0].metadata == {"foo": "bar"}
