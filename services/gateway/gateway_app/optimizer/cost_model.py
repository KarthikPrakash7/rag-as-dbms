"""Cost-based plan estimation -- the project's core intellectual conceit.

Mirrors a real query optimizer's cost model: each physical plan gets a
latency estimate, a recall-proxy estimate (stand-in for "selectivity"), and a
compute-cost estimate, all from static tables today. The CostModel interface
is deliberately narrow (`estimate(plan_kind, profile) -> CostEstimate`) so it
can later be swapped for one backed by live Prometheus histograms or a
learned regression without touching the optimizer that calls it.
"""

from __future__ import annotations

from rag_common.schemas import CostEstimate, PlanKind, QueryClass, QueryProfile

# Seeded static per-operator latency (ms), later swappable for live
# Prometheus histogram p50 lookups keyed the same way.
BASE_LATENCY_MS: dict[PlanKind, float] = {
    PlanKind.DENSE_ONLY: 120,
    PlanKind.HYBRID_DENSE_BM25: 220,
    PlanKind.HYBRID_WITH_METADATA_FILTER: 240,
    PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION: 900,
    PlanKind.DECOMPOSITION_HYBRID_RERANK: 1400,
}

# Hand-authored recall-proxy table keyed by (plan, query_class). A dense-only
# plan under-recalls on terminology-heavy factual queries (the advisor's
# canonical example) and on multi-hop queries that need several sub-answers.
RECALL_PROXY: dict[tuple[PlanKind, QueryClass], float] = {
    (PlanKind.DENSE_ONLY, QueryClass.FACTUAL): 0.75,
    (PlanKind.DENSE_ONLY, QueryClass.TEMPORAL): 0.55,
    (PlanKind.DENSE_ONLY, QueryClass.COMPARATIVE): 0.5,
    (PlanKind.DENSE_ONLY, QueryClass.MULTI_HOP): 0.4,
    (PlanKind.HYBRID_DENSE_BM25, QueryClass.FACTUAL): 0.85,
    (PlanKind.HYBRID_DENSE_BM25, QueryClass.TEMPORAL): 0.65,
    (PlanKind.HYBRID_DENSE_BM25, QueryClass.COMPARATIVE): 0.62,
    (PlanKind.HYBRID_DENSE_BM25, QueryClass.MULTI_HOP): 0.55,
    (PlanKind.HYBRID_WITH_METADATA_FILTER, QueryClass.FACTUAL): 0.82,
    (PlanKind.HYBRID_WITH_METADATA_FILTER, QueryClass.TEMPORAL): 0.9,
    (PlanKind.HYBRID_WITH_METADATA_FILTER, QueryClass.COMPARATIVE): 0.65,
    (PlanKind.HYBRID_WITH_METADATA_FILTER, QueryClass.MULTI_HOP): 0.55,
    (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, QueryClass.FACTUAL): 0.8,
    (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, QueryClass.TEMPORAL): 0.7,
    (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, QueryClass.COMPARATIVE): 0.85,
    (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, QueryClass.MULTI_HOP): 0.83,
    (PlanKind.DECOMPOSITION_HYBRID_RERANK, QueryClass.FACTUAL): 0.88,
    (PlanKind.DECOMPOSITION_HYBRID_RERANK, QueryClass.TEMPORAL): 0.85,
    (PlanKind.DECOMPOSITION_HYBRID_RERANK, QueryClass.COMPARATIVE): 0.92,
    (PlanKind.DECOMPOSITION_HYBRID_RERANK, QueryClass.MULTI_HOP): 0.93,
}

# Terminology-heavy queries specifically punish dense-only recall (semantic
# embeddings blur rare/technical tokens) -- this is the exact gap the
# performance advisor is built to catch.
TERMINOLOGY_DENSE_PENALTY = 0.15
TERMINOLOGY_HYBRID_BONUS = 0.05

COMPUTE_COST_UNITS: dict[PlanKind, float] = {
    PlanKind.DENSE_ONLY: 1.0,
    PlanKind.HYBRID_DENSE_BM25: 1.6,
    PlanKind.HYBRID_WITH_METADATA_FILTER: 1.7,
    PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION: 4.5,
    PlanKind.DECOMPOSITION_HYBRID_RERANK: 6.0,
}


class CostModel:
    """Static-table cost model. `estimate` is the only contract callers rely on."""

    def estimate(self, plan_kind: PlanKind, profile: QueryProfile) -> CostEstimate:
        latency = BASE_LATENCY_MS[plan_kind]
        recall = RECALL_PROXY[(plan_kind, profile.query_class)]

        if profile.is_terminology_heavy:
            if plan_kind == PlanKind.DENSE_ONLY:
                recall = max(0.0, recall - TERMINOLOGY_DENSE_PENALTY)
            elif plan_kind != PlanKind.DENSE_ONLY:
                recall = min(1.0, recall + TERMINOLOGY_HYBRID_BONUS)

        # Low-confidence classification adds a small latency tax for
        # decomposition plans (more sub-queries tend to get generated when
        # the analyzer itself is unsure), and a small recall haircut overall.
        if profile.confidence < 0.6:
            recall *= 0.95
            if plan_kind in (
                PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION,
                PlanKind.DECOMPOSITION_HYBRID_RERANK,
            ):
                latency *= 1.1

        return CostEstimate(
            latency_ms=round(latency, 1),
            expected_recall_proxy=round(min(recall, 1.0), 4),
            compute_cost=COMPUTE_COST_UNITS[plan_kind],
        )
