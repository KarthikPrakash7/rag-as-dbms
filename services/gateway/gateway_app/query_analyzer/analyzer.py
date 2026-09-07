"""Query Analyzer orchestration: spaCy NER + regex + terminology gazetteer -> QueryProfile.

Low-confidence rule-based verdicts fall back to a single Ollama classification
call -- a documented escape hatch, not the default path (most queries never
touch the LLM before retrieval even starts).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import spacy
from rag_common.schemas import QueryClass, QueryProfile

from gateway_app.query_analyzer import rules
from gateway_app.query_analyzer.terminology import is_terminology_heavy

LOW_CONFIDENCE_THRESHOLD = 0.55

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer", "tagger", "parser"])
        if "ner" not in _nlp.pipe_names:
            _nlp.add_pipe("ner")
    return _nlp


def extract_entities_and_dates(text: str) -> tuple[list[str], list[str]]:
    doc = get_nlp()(text)
    entities = [ent.text for ent in doc.ents if ent.label_ not in ("DATE",)]
    dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
    return entities, dates


LLM_FALLBACK_PROMPT = """Classify the following user question into exactly one category:
factual, temporal, comparative, or multi_hop.

- factual: a single direct lookup question
- temporal: asks about a time period, version, or "what changed"
- comparative: compares two or more things
- multi_hop: requires combining information from multiple places

Question: {query}

Respond with ONLY the category name, nothing else."""


async def analyze(
    query: str,
    ollama_classify: Callable[[str], Awaitable[str]] | None = None,
) -> QueryProfile:
    entities, dates = extract_entities_and_dates(query)
    versions = rules.extract_versions(query)
    terminology_heavy = is_terminology_heavy(query)

    query_class, confidence = rules.classify_query(
        query, entities, dates, versions, terminology_heavy
    )
    used_llm_fallback = False

    if confidence < LOW_CONFIDENCE_THRESHOLD and ollama_classify is not None:
        try:
            raw = await ollama_classify(LLM_FALLBACK_PROMPT.format(query=query))
            candidate = raw.strip().lower().strip('."')
            if candidate in {c.value for c in QueryClass}:
                query_class = QueryClass(candidate)
                confidence = 0.6
                used_llm_fallback = True
        except Exception:
            pass  # keep the rule-based verdict; fallback is best-effort

    return QueryProfile(
        raw_query=query,
        query_class=query_class,
        confidence=confidence,
        entities=entities,
        dates=dates,
        versions=versions,
        is_terminology_heavy=terminology_heavy,
        used_llm_fallback=used_llm_fallback,
    )
