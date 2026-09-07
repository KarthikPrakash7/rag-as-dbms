"""Retrieval Optimizer: enumerates candidate physical plans, filters by budget,
picks the max-recall-proxy plan (tie-break on latency) -- like a real
cost-based optimizer picking a join order, except the "join order" here is a
retrieval strategy.
"""

from __future__ import annotations

from rag_common.schemas import (
    CandidatePlan,
    ModelTier,
    PhysicalPlan,
    PlanKind,
    QueryProfile,
)

from gateway_app.optimizer.cost_model import CostModel

ALL_PLAN_KINDS = list(PlanKind)

DEFAULT_TOP_K = 8
DEFAULT_RERANK_TOP_K = 5


def _default_top_k(kind: PlanKind) -> int:
    if kind in (PlanKind.MULTI_QUERY_DECOMPOSITION_FUSION, PlanKind.DECOMPOSITION_HYBRID_RERANK):
        return 12
    return DEFAULT_TOP_K


def choose_plan(
    profile: QueryProfile,
    latency_budget_ms: float,
    cost_budget_units: float,
    metadata_filters: dict | None = None,
    cost_model: CostModel | None = None,
    force_plan: PlanKind | None = None,
) -> PhysicalPlan:
    cost_model = cost_model or CostModel()
    metadata_filters = metadata_filters or {}

    candidates: list[CandidatePlan] = []
    for kind in ALL_PLAN_KINDS:
        # A metadata-filter plan without any filters to apply is meaningless;
        # skip it as a candidate rather than "feasible but pointless".
        if (
            kind == PlanKind.HYBRID_WITH_METADATA_FILTER
            and kind != force_plan
            and not (metadata_filters or profile.versions or profile.dates)
        ):
            continue

        estimate = cost_model.estimate(kind, profile)
        feasible = estimate.latency_ms <= latency_budget_ms and estimate.compute_cost <= cost_budget_units
        reason = None
        if not feasible:
            reasons = []
            if estimate.latency_ms > latency_budget_ms:
                reasons.append(f"latency {estimate.latency_ms}ms > budget {latency_budget_ms}ms")
            if estimate.compute_cost > cost_budget_units:
                reasons.append(f"cost {estimate.compute_cost} > budget {cost_budget_units}")
            reason = "; ".join(reasons)

        candidates.append(
            CandidatePlan(kind=kind, estimate=estimate, feasible=feasible, rejection_reason=reason)
        )

    if force_plan is not None:
        chosen = next(c for c in candidates if c.kind == force_plan)
        chosen.rejection_reason = None
        for c in candidates:
            if c.kind != chosen.kind:
                c.rejection_reason = (c.rejection_reason or "not chosen") + " (force_plan override active)"
        rejected = [c for c in candidates if c.kind != chosen.kind]
        model_tier = ModelTier.FAST if latency_budget_ms < 2000 else ModelTier.QUALITY
        metadata_filters_out = dict(metadata_filters)
        if profile.versions:
            metadata_filters_out.setdefault("version_tag", profile.versions)
        is_metadata_plan = chosen.kind == PlanKind.HYBRID_WITH_METADATA_FILTER
        is_rerank_plan = chosen.kind == PlanKind.DECOMPOSITION_HYBRID_RERANK
        return PhysicalPlan(
            kind=chosen.kind,
            model_tier=model_tier,
            estimate=chosen.estimate,
            rejected_alternatives=rejected,
            metadata_filters=metadata_filters_out if is_metadata_plan else {},
            top_k=_default_top_k(chosen.kind),
            rerank_top_k=DEFAULT_RERANK_TOP_K if is_rerank_plan else None,
        )

    feasible_candidates = [c for c in candidates if c.feasible]
    if not feasible_candidates:
        # Nothing fits the budget: fall back to the cheapest plan (dense-only)
        # rather than failing the query outright, and say so via the reason.
        fallback = next(c for c in candidates if c.kind == PlanKind.DENSE_ONLY)
        fallback.rejection_reason = None
        chosen = fallback
        for c in candidates:
            if c.kind != chosen.kind:
                c.rejection_reason = (c.rejection_reason or "") + " (fallback: no plan fit budget)"
    else:
        chosen = max(
            feasible_candidates,
            key=lambda c: (c.estimate.expected_recall_proxy, -c.estimate.latency_ms),
        )

    rejected = [c for c in candidates if c.kind != chosen.kind]

    model_tier = ModelTier.FAST if latency_budget_ms < 2000 else ModelTier.QUALITY

    sub_queries: list[str] = []
    metadata_filters_out: dict = {}
    if profile.versions:
        metadata_filters_out["version_tag"] = profile.versions
    metadata_filters_out.update(metadata_filters)

    return PhysicalPlan(
        kind=chosen.kind,
        model_tier=model_tier,
        estimate=chosen.estimate,
        rejected_alternatives=rejected,
        metadata_filters=metadata_filters_out if chosen.kind == PlanKind.HYBRID_WITH_METADATA_FILTER else {},
        sub_queries=sub_queries,
        top_k=_default_top_k(chosen.kind),
        rerank_top_k=DEFAULT_RERANK_TOP_K if chosen.kind == PlanKind.DECOMPOSITION_HYBRID_RERANK else None,
    )
