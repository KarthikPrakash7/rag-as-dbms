"""Gateway: the query engine. Analyzer -> Optimizer -> Executor -> Context
Builder -> Generation, all in-process (ADR 0004), each stage wrapped in a
TraceRecorder span that feeds both the returned EXPLAIN RAG trace and OTel.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from rag_common.metrics import instrument_metrics
from rag_common.otel_setup import instrument_fastapi
from rag_common.schemas import QueryRequest, QueryResponse, QueryTrace
from rag_common.trace import TraceRecorder

from gateway_app.context_builder.builder import build_context
from gateway_app.executor import ExecutorConfig, execute_plan
from gateway_app.generation.ollama_client import classify, generate
from gateway_app.optimizer.optimizer import choose_plan
from gateway_app.query_analyzer.analyzer import analyze
from gateway_app.trace_store import TraceStore

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMBEDDING_SERVICE_URL = os.environ.get("EMBEDDING_SERVICE_URL", "http://localhost:8001")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
RETRIEVAL_SERVICE_URL = os.environ.get("RETRIEVAL_SERVICE_URL", "http://localhost:8003")
RERANKER_SERVICE_URL = os.environ.get("RERANKER_SERVICE_URL", "http://localhost:8002")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL_QUALITY = os.environ.get("OLLAMA_MODEL_QUALITY", "qwen2.5:7b-instruct")
OLLAMA_MODEL_FAST = os.environ.get("OLLAMA_MODEL_FAST", "phi3.5")
GENERATION_TIMEOUT_S = float(os.environ.get("GENERATION_TIMEOUT_S", "180"))
QDRANT_COLLECTION_PREFIX = os.environ.get("QDRANT_COLLECTION_PREFIX", "docs")
QDRANT_COLLECTION_VERSION = os.environ.get("QDRANT_COLLECTION_VERSION", "v1")
API_KEY = os.environ.get("API_KEY", "dev-local-key")
LATENCY_BUDGET_MS_DEFAULT = float(os.environ.get("LATENCY_BUDGET_MS_DEFAULT", "3000"))
COST_BUDGET_UNITS_DEFAULT = float(os.environ.get("COST_BUDGET_UNITS_DEFAULT", "5.0"))
TRACE_DB_PATH = os.environ.get("TRACE_DB_PATH", ":memory:")


def collection_name(model_name: str = EMBEDDING_MODEL, version: str = QDRANT_COLLECTION_VERSION) -> str:
    safe = model_name.replace("/", "_").replace("-", "_").replace(".", "_")
    return f"{QDRANT_COLLECTION_PREFIX}_{safe}_{version}"


_state: dict[str, Any] = {}
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["http"] = httpx.AsyncClient()
    _state["trace_store"] = TraceStore(TRACE_DB_PATH)
    yield
    await _state["http"].aclose()


app = FastAPI(title="rag-dbms gateway", lifespan=lifespan)
instrument_metrics(app)
instrument_fastapi(app, "gateway", os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    return {"ready": True}


@app.get("/explain/{trace_id}", response_model=QueryTrace)
def get_explain(trace_id: str) -> QueryTrace:
    trace = _state["trace_store"].get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return trace


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
async def query(req: QueryRequest) -> QueryResponse:
    http: httpx.AsyncClient = _state["http"]
    trace = QueryTrace(query=req.query)
    recorder = TraceRecorder(trace)

    exec_cfg = ExecutorConfig(
        embedding_service_url=EMBEDDING_SERVICE_URL,
        retrieval_service_url=RETRIEVAL_SERVICE_URL,
        reranker_service_url=RERANKER_SERVICE_URL,
        ollama_url=OLLAMA_URL,
        ollama_model_fast=OLLAMA_MODEL_FAST,
        collection=collection_name(),
    )

    async def ollama_classify(prompt: str) -> str:
        return await classify(http, OLLAMA_URL, OLLAMA_MODEL_FAST, prompt)

    with recorder.stage("analyze") as span:
        profile = await analyze(req.query, ollama_classify=ollama_classify)
        trace.profile = profile
        span.metadata.update(
            query_class=profile.query_class.value,
            confidence=profile.confidence,
            terminology_heavy=profile.is_terminology_heavy,
            used_llm_fallback=profile.used_llm_fallback,
        )

    with recorder.stage("optimize") as span:
        plan = choose_plan(
            profile,
            latency_budget_ms=req.latency_budget_ms or LATENCY_BUDGET_MS_DEFAULT,
            cost_budget_units=req.cost_budget_units or COST_BUDGET_UNITS_DEFAULT,
            metadata_filters=req.filters,
            force_plan=req.force_plan,
        )
        trace.plan = plan
        span.metadata.update(plan_kind=plan.kind.value, model_tier=plan.model_tier.value)

    with recorder.stage("retrieve") as span:
        chunks, sub_queries = await execute_plan(http, exec_cfg, req.query, plan)
        trace.retrieved = chunks
        trace.plan.sub_queries = sub_queries
        span.metadata.update(n_chunks=len(chunks), sub_queries=sub_queries)

    trace.reranked = [c for c in chunks if c.operator == "rerank"] or chunks

    with recorder.stage("build_context") as span:
        context_text, citations, included = build_context(trace.reranked, token_budget=2000)
        trace.citations = citations
        span.metadata.update(n_included=len(included))

    with recorder.stage("generate") as span:
        answer = await generate(
            http,
            OLLAMA_URL,
            plan.model_tier,
            OLLAMA_MODEL_QUALITY,
            OLLAMA_MODEL_FAST,
            req.query,
            context_text,
            timeout=GENERATION_TIMEOUT_S,
        )
        trace.answer = answer
        span.metadata.update(answer_len=len(answer))

    trace.finalize()
    _state["trace_store"].save(trace)

    return QueryResponse(
        trace_id=trace.trace_id,
        answer=answer,
        citations=citations,
        explain=trace if req.explain else None,
    )
