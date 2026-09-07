from gateway_app.optimizer.cost_model import CostModel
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


def test_dense_only_is_cheapest_and_fastest():
    model = CostModel()
    dense = model.estimate(PlanKind.DENSE_ONLY, _profile())
    decomposed = model.estimate(PlanKind.DECOMPOSITION_HYBRID_RERANK, _profile())
    assert dense.latency_ms < decomposed.latency_ms
    assert dense.compute_cost < decomposed.compute_cost


def test_terminology_heavy_penalizes_dense_only_recall():
    model = CostModel()
    plain = model.estimate(PlanKind.DENSE_ONLY, _profile(is_terminology_heavy=False))
    heavy = model.estimate(PlanKind.DENSE_ONLY, _profile(is_terminology_heavy=True))
    assert heavy.expected_recall_proxy < plain.expected_recall_proxy


def test_terminology_heavy_boosts_hybrid_recall():
    model = CostModel()
    plain = model.estimate(PlanKind.HYBRID_DENSE_BM25, _profile(is_terminology_heavy=False))
    heavy = model.estimate(PlanKind.HYBRID_DENSE_BM25, _profile(is_terminology_heavy=True))
    assert heavy.expected_recall_proxy > plain.expected_recall_proxy


def test_multi_hop_favors_decomposition_over_dense_only():
    model = CostModel()
    profile = _profile(query_class=QueryClass.MULTI_HOP)
    dense = model.estimate(PlanKind.DENSE_ONLY, profile)
    decomposed = model.estimate(PlanKind.DECOMPOSITION_HYBRID_RERANK, profile)
    assert decomposed.expected_recall_proxy > dense.expected_recall_proxy


def test_recall_proxy_never_exceeds_one():
    model = CostModel()
    profile = _profile(query_class=QueryClass.MULTI_HOP, is_terminology_heavy=True)
    for kind in PlanKind:
        estimate = model.estimate(kind, profile)
        assert 0.0 <= estimate.expected_recall_proxy <= 1.0


def test_low_confidence_adds_latency_tax_to_decomposition_plans():
    model = CostModel()
    confident = model.estimate(PlanKind.DECOMPOSITION_HYBRID_RERANK, _profile(confidence=0.9))
    unsure = model.estimate(PlanKind.DECOMPOSITION_HYBRID_RERANK, _profile(confidence=0.3))
    assert unsure.latency_ms > confident.latency_ms
