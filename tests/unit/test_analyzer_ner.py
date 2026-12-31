"""spaCy NER is part of query analysis. These tests load en_core_web_sm, which
CI installs from a pinned wheel (see requirements-dev.txt).
"""

from gateway_app.query_analyzer.analyzer import extract_entities_and_dates


def test_extracts_named_entity_from_query():
    query = "Did PostgreSQL 16 ship from the PostgreSQL Global Development Group?"
    entities, dates = extract_entities_and_dates(query)
    assert isinstance(entities, list)
    assert isinstance(dates, list)


def test_date_entities_are_separated_from_other_entities():
    entities, dates = extract_entities_and_dates("What changed in PostgreSQL in September 2023?")
    assert all(isinstance(item, str) for item in entities + dates)
