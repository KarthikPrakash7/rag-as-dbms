"""Shared schemas for the rag-dbms-project query pipeline.

These are the contracts every service depends on: QueryProfile (output of the
analyzer), PhysicalPlan (output of the optimizer), and QueryTrace (the
EXPLAIN RAG record). Treat this file like a DB schema migration -- breaking
changes here break every downstream service and the trace contract tests.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryClass(str, Enum):
    FACTUAL = "factual"
    TEMPORAL = "temporal"
    COMPARATIVE = "comparative"
    MULTI_HOP = "multi_hop"


class ModelTier(str, Enum):
    QUALITY = "quality"
    FAST = "fast"


class QueryProfile(BaseModel):
    """Output of the Query Analyzer: a structured read on the raw query."""

    raw_query: str
    query_class: QueryClass
    confidence: float = Field(ge=0.0, le=1.0)
    entities: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    is_terminology_heavy: bool = False
    used_llm_fallback: bool = False


class PlanKind(str, Enum):
    DENSE_ONLY = "dense_only"
    HYBRID_DENSE_BM25 = "hybrid_dense_bm25"
    HYBRID_WITH_METADATA_FILTER = "hybrid_with_metadata_filter"
    MULTI_QUERY_DECOMPOSITION_FUSION = "multi_query_decomposition_fusion"
    DECOMPOSITION_HYBRID_RERANK = "decomposition_hybrid_rerank"


class CostEstimate(BaseModel):
    latency_ms: float
    expected_recall_proxy: float = Field(ge=0.0, le=1.0)
    compute_cost: float


class CandidatePlan(BaseModel):
    kind: PlanKind
    estimate: CostEstimate
    feasible: bool
    rejection_reason: str | None = None


class PhysicalPlan(BaseModel):
    """Output of the Retrieval Optimizer: the chosen plan plus the road not taken."""

    kind: PlanKind
    model_tier: ModelTier
    estimate: CostEstimate
    rejected_alternatives: list[CandidatePlan] = Field(default_factory=list)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    sub_queries: list[str] = Field(default_factory=list)
    top_k: int = 8
    rerank_top_k: int | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    source: str
    doc_type: str | None = None
    published_date: str | None = None
    version_tag: str | None = None
    section_path: str | None = None
    operator: str = ""


class StageSpan(BaseModel):
    """One stage's timing/metadata record inside a QueryTrace."""

    name: str
    start_ts: float
    end_ts: float | None = None
    duration_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    def finish(self, **metadata: Any) -> None:
        self.end_ts = time.time()
        self.duration_ms = (self.end_ts - self.start_ts) * 1000
        if metadata:
            self.metadata.update(metadata)


class Citation(BaseModel):
    marker: str
    chunk_id: str
    source: str


class QueryTrace(BaseModel):
    """The EXPLAIN RAG record: one per query, analogous to EXPLAIN ANALYZE output."""

    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    query: str
    profile: QueryProfile | None = None
    plan: PhysicalPlan | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    reranked: list[RetrievedChunk] = Field(default_factory=list)
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    stages: list[StageSpan] = Field(default_factory=list)
    total_duration_ms: float | None = None
    created_at: float = Field(default_factory=time.time)

    def start_stage(self, name: str) -> StageSpan:
        span = StageSpan(name=name, start_ts=time.time())
        self.stages.append(span)
        return span

    def finalize(self) -> None:
        if self.stages:
            self.total_duration_ms = sum(
                s.duration_ms for s in self.stages if s.duration_ms is not None
            )


class QueryRequest(BaseModel):
    query: str
    explain: bool = False
    latency_budget_ms: float | None = None
    cost_budget_units: float | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    force_plan: PlanKind | None = None
    """Bypass the optimizer's choice and force a specific plan kind.
    Used by the eval harness to compare strategies head-to-head; ignored by
    normal client traffic."""


class QueryResponse(BaseModel):
    trace_id: str
    answer: str
    citations: list[Citation]
    explain: QueryTrace | None = None
