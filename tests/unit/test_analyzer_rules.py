from gateway_app.query_analyzer.rules import classify_query, extract_versions
from gateway_app.query_analyzer.terminology import is_terminology_heavy, matched_terms
from rag_common.schemas import QueryClass


def test_comparative_marker_detected():
    cls, conf = classify_query("btree vs gin indexes", [], [], [], False)
    assert cls == QueryClass.COMPARATIVE
    assert conf > 0.5


def test_temporal_via_version_signal():
    cls, conf = classify_query("what changed in postgres 16.4", [], [], ["16.4"], False)
    assert cls == QueryClass.TEMPORAL


def test_multi_hop_via_double_question():
    cls, conf = classify_query("how does wal work? and why does it matter?", [], [], [], False)
    assert cls == QueryClass.MULTI_HOP


def test_plain_factual_default():
    cls, conf = classify_query("what is a tuple", [], [], [], False)
    assert cls == QueryClass.FACTUAL


def test_terminology_heavy_boosts_factual_confidence():
    _, low_conf = classify_query("what is a table", [], [], [], False)
    _, high_conf = classify_query("what is mvcc", [], [], [], True)
    assert high_conf > low_conf


def test_extract_versions_recognizes_postgres_prefix():
    assert extract_versions("upgrading from postgresql 15 to postgres 16.4") == ["15", "16.4"]


def test_extract_versions_empty_when_absent():
    assert extract_versions("what is vacuum") == []


def test_terminology_gazetteer_hits():
    assert is_terminology_heavy("explain gin vs gist indexes")
    assert not is_terminology_heavy("what is a table in a database")
    assert "gin" in matched_terms("explain gin vs gist indexes")
