"""Single recording path for EXPLAIN RAG stage timing + OpenTelemetry spans.

One context manager feeds both systems so there is never a discrepancy
between what /explain shows and what Jaeger shows.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace as otel_trace

from rag_common.schemas import QueryTrace, StageSpan

_tracer = otel_trace.get_tracer("rag_common")


class TraceRecorder:
    def __init__(self, query_trace: QueryTrace):
        self.query_trace = query_trace

    @contextmanager
    def stage(self, name: str, **initial_metadata: Any) -> Iterator[StageSpan]:
        span: StageSpan = self.query_trace.start_stage(name)
        span.metadata.update(initial_metadata)
        with _tracer.start_as_current_span(name) as otel_span:
            for key, value in initial_metadata.items():
                otel_span.set_attribute(key, _otel_safe(value))
            try:
                yield span
            except Exception as exc:  # noqa: BLE001 - re-raised after recording
                span.error = str(exc)
                otel_span.record_exception(exc)
                otel_span.set_status(otel_trace.StatusCode.ERROR)
                raise
            finally:
                span.finish()
                if span.duration_ms is not None:
                    otel_span.set_attribute("duration_ms", span.duration_ms)
                for key, value in span.metadata.items():
                    otel_span.set_attribute(key, _otel_safe(value))


def _otel_safe(value: Any) -> Any:
    if isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, list | tuple) and all(isinstance(v, str | int | float | bool) for v in value):
        return list(value)
    return str(value)
