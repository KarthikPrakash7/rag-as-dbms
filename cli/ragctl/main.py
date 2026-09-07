"""ragctl: CLI for the rag-dbms-project gateway. `ragctl explain` renders a
QueryTrace the way `EXPLAIN ANALYZE` renders a Postgres plan."""

from __future__ import annotations

import json
import os

import httpx
import typer

app = typer.Typer(help="Control CLI for the rag-dbms-project gateway")

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "dev-local-key")


def _render_tree(trace: dict) -> None:
    typer.echo(f"Query: {trace['query']}")
    typer.echo(f"Trace ID: {trace['trace_id']}")
    typer.echo(f"Total duration: {trace.get('total_duration_ms', 0):.1f} ms")
    typer.echo("")

    profile = trace.get("profile") or {}
    typer.echo(
        f"Query Class: {profile.get('query_class')} "
        f"(confidence={profile.get('confidence')}, "
        f"terminology_heavy={profile.get('is_terminology_heavy')}, "
        f"llm_fallback={profile.get('used_llm_fallback')})"
    )

    plan = trace.get("plan") or {}
    typer.echo(f"\nPhysical Plan -> {plan.get('kind')} (model_tier={plan.get('model_tier')})")
    est = plan.get("estimate") or {}
    typer.echo(
        f"  estimate: latency={est.get('latency_ms')}ms "
        f"recall_proxy={est.get('expected_recall_proxy')} cost={est.get('compute_cost')}"
    )
    if plan.get("sub_queries"):
        typer.echo(f"  sub_queries: {plan['sub_queries']}")
    if plan.get("metadata_filters"):
        typer.echo(f"  metadata_filters: {plan['metadata_filters']}")

    rejected = plan.get("rejected_alternatives") or []
    if rejected:
        typer.echo("  Rejected alternatives:")
        for alt in rejected:
            reason = alt.get("rejection_reason") or "lower recall_proxy"
            alt_est = alt.get("estimate") or {}
            typer.echo(
                f"    - {alt.get('kind')}: recall_proxy={alt_est.get('expected_recall_proxy')} "
                f"latency={alt_est.get('latency_ms')}ms  [{reason}]"
            )

    typer.echo("\nStages:")
    for stage in trace.get("stages", []):
        dur = stage.get("duration_ms")
        dur_str = f"{dur:.1f}ms" if dur is not None else "n/a"
        typer.echo(f"  -> {stage['name']}  ({dur_str})")
        for key, value in (stage.get("metadata") or {}).items():
            typer.echo(f"       {key}: {value}")
        if stage.get("error"):
            typer.echo(f"       ERROR: {stage['error']}")

    typer.echo(f"\nRetrieved {len(trace.get('retrieved', []))} chunks, "
               f"{len(trace.get('reranked', []))} after rerank/final selection")
    typer.echo(f"\nAnswer:\n{trace.get('answer', '')}")
    citations = trace.get("citations", [])
    if citations:
        typer.echo("\nCitations:")
        for c in citations:
            typer.echo(f"  {c['marker']} {c['source']}")


@app.command()
def explain(
    trace_id: str = typer.Argument(..., help="Trace ID returned by a previous /query call"),
    format: str = typer.Option("tree", "--format", help="tree|json"),
    url: str = typer.Option(GATEWAY_URL, "--url"),
) -> None:
    resp = httpx.get(f"{url}/explain/{trace_id}", timeout=10)
    resp.raise_for_status()
    trace = resp.json()
    if format == "json":
        typer.echo(json.dumps(trace, indent=2))
    else:
        _render_tree(trace)


@app.command()
def query(
    text: str = typer.Argument(..., help="The question to ask"),
    explain: bool = typer.Option(True, "--explain/--no-explain"),
    url: str = typer.Option(GATEWAY_URL, "--url"),
) -> None:
    resp = httpx.post(
        f"{url}/query",
        json={"query": text, "explain": explain},
        headers={"X-API-Key": API_KEY},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    if explain and data.get("explain"):
        _render_tree(data["explain"])
    else:
        typer.echo(data["answer"])


if __name__ == "__main__":
    app()
