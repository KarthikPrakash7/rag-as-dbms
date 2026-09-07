"""Prometheus instrumentation shared by every FastAPI service."""

from __future__ import annotations


def instrument_metrics(app) -> None:
    try:
        from prometheus_fastapi_instrumentator import Instrumentator

        Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    except ImportError:
        pass
