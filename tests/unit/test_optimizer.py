from gateway_app.optimizer.optimizer import choose_plan
from rag_common.schemas import PlanKind, QueryClass, QueryProfile


def _profile(**overrides) -> QueryProfile:
    defaults = dict(
        raw_query="what is mvcc",
        query_class=QueryClass.FACTUAL,
        confidence=0.8,
        is_terminology_heavy=False,
    )
    defaults.update(overrides)
    return QueryProfile(**defaults)


def test_generous_budget_picks_highest_recall_plan():
    profile = _profile(query_class=QueryClass.MULTI_HOP)
    plan = choose_plan(profile, latency_budget_ms=10_000, cost_budget_units=100)
    assert plan.kind == PlanKind.DECOMPOSITION_HYBRID_RERANK


def test_tight_latency_budget_forces_cheap_plan():
    profile = _profile(query_class=QueryClass.MULTI_HOP)
    plan = choose_plan(profile, latency_budget_ms=150, cost_budget_units=100)
    assert plan.kind == PlanKind.DENSE_ONLY
    assert plan.estimate.latency_ms <= 150


def test_rejected_alternatives_are_populated_with_reasons():
    profile = _profile(query_class=QueryClass.MULTI_HOP)
    plan = choose_plan(profile, latency_budget_ms=150, cost_budget_units=100)
    rejected_kinds = {c.kind for c in plan.rejected_alternatives}
    assert PlanKind.DECOMPOSITION_HYBRID_RERANK in rejected_kinds
    for candidate in plan.rejected_alternatives:
        if not candidate.feasible:
            assert candidate.rejection_reason is not None


def test_metadata_filter_plan_only_considered_when_filters_present():
    profile = _profile()
    plan = choose_plan(profile, latency_budget_ms=10_000, cost_budget_units=100, metadata_filters={})
    all_kinds = {c.kind for c in plan.rejected_alternatives} | {plan.kind}
    assert PlanKind.HYBRID_WITH_METADATA_FILTER not in all_kinds


def test_metadata_filter_plan_considered_when_versions_present():
    profile = _profile(versions=["16.4"])
    plan = choose_plan(profile, latency_budget_ms=10_000, cost_budget_units=100)
    all_kinds = {c.kind for c in plan.rejected_alternatives} | {plan.kind}
    assert PlanKind.HYBRID_WITH_METADATA_FILTER in all_kinds


def test_impossible_budget_falls_back_to_dense_only():
    profile = _profile()
    plan = choose_plan(profile, latency_budget_ms=1, cost_budget_units=0.01)
    assert plan.kind == PlanKind.DENSE_ONLY


def test_force_plan_overrides_optimizer_choice():
    profile = _profile(query_class=QueryClass.FACTUAL)
    plan = choose_plan(
        profile,
        latency_budget_ms=150,  # would normally force dense_only
        cost_budget_units=100,
        force_plan=PlanKind.DECOMPOSITION_HYBRID_RERANK,
    )
    assert plan.kind == PlanKind.DECOMPOSITION_HYBRID_RERANK


def test_force_plan_with_metadata_filter_kind_does_not_raise():
    profile = _profile()  # no versions/dates/filters
    plan = choose_plan(
        profile,
        latency_budget_ms=10_000,
        cost_budget_units=100,
        force_plan=PlanKind.HYBRID_WITH_METADATA_FILTER,
    )
    assert plan.kind == PlanKind.HYBRID_WITH_METADATA_FILTER


def test_fast_tier_selected_under_tight_budget():
    profile = _profile()
    plan = choose_plan(profile, latency_budget_ms=1500, cost_budget_units=100)
    assert plan.model_tier.value == "fast"
