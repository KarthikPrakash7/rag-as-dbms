"""Pushes per-(plan_kind, query_class) aggregated ragas + latency metrics to
the Prometheus Pushgateway so eval runs show up in the same Grafana the live
system uses."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway


def push_eval_results(pushgateway_url: str, rows: list[dict]) -> None:
    registry = CollectorRegistry()
    metrics = {
        "ragas_faithfulness": Gauge(
            "ragas_faithfulness", "Mean faithfulness", ["plan_kind", "query_class"], registry=registry
        ),
        "ragas_answer_relevance": Gauge(
            "ragas_answer_relevance", "Mean answer relevancy", ["plan_kind", "query_class"], registry=registry
        ),
        "ragas_context_recall": Gauge(
            "ragas_context_recall", "Mean context recall", ["plan_kind", "query_class"], registry=registry
        ),
        "ragas_eval_query_count": Gauge(
            "ragas_eval_query_count",
            "Number of queries evaluated",
            ["plan_kind", "query_class"],
            registry=registry,
        ),
        "ragas_eval_latency_ms": Gauge(
            "ragas_eval_latency_ms",
            "Mean end-to-end latency (ms)",
            ["plan_kind", "query_class"],
            registry=registry,
        ),
    }

    for row in rows:
        labels = (row["plan_kind"], row["query_class"])
        if row.get("faithfulness") is not None:
            metrics["ragas_faithfulness"].labels(*labels).set(row["faithfulness"])
        if row.get("answer_relevancy") is not None:
            metrics["ragas_answer_relevance"].labels(*labels).set(row["answer_relevancy"])
        if row.get("context_recall") is not None:
            metrics["ragas_context_recall"].labels(*labels).set(row["context_recall"])
        metrics["ragas_eval_query_count"].labels(*labels).set(row["n"])
        metrics["ragas_eval_latency_ms"].labels(*labels).set(row["latency_ms"])

    push_to_gateway(pushgateway_url, job="rag_eval", registry=registry)
