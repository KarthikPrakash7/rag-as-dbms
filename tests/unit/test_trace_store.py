from gateway_app.trace_store import TraceStore
from rag_common.schemas import QueryTrace


def test_save_and_get_roundtrip():
    store = TraceStore(max_traces=10)
    trace = QueryTrace(query="what is mvcc")
    store.save(trace)
    fetched = store.get(trace.trace_id)
    assert fetched is not None
    assert fetched.query == "what is mvcc"
    assert fetched.trace_id == trace.trace_id


def test_missing_trace_returns_none():
    store = TraceStore(max_traces=10)
    assert store.get("does-not-exist") is None


def test_ring_buffer_evicts_oldest_when_over_capacity():
    store = TraceStore(max_traces=3)
    traces = [QueryTrace(query=f"q{i}") for i in range(5)]
    for i, t in enumerate(traces):
        t.created_at = float(i)  # deterministic ordering
        store.save(t)
    remaining_ids = {t.trace_id for t in store.recent(limit=10)}
    assert len(remaining_ids) == 3
    # the two oldest (q0, q1) should have been evicted
    assert traces[0].trace_id not in remaining_ids
    assert traces[1].trace_id not in remaining_ids
    assert traces[4].trace_id in remaining_ids


def test_recent_orders_newest_first():
    store = TraceStore(max_traces=10)
    traces = [QueryTrace(query=f"q{i}") for i in range(3)]
    for i, t in enumerate(traces):
        t.created_at = float(i)
        store.save(t)
    recent = store.recent(limit=3)
    assert [t.query for t in recent] == ["q2", "q1", "q0"]
