"""Pure rule-based query classification. No I/O -- unit-testable in isolation.

Takes pre-extracted signals (entities/dates from spaCy, versions from regex,
terminology flag) and produces a (QueryClass, confidence) verdict. Kept
separate from spaCy/NER extraction so the classification logic itself can be
tested without loading a model.
"""

from __future__ import annotations

import re

from rag_common.schemas import QueryClass

VERSION_PATTERN = re.compile(r"\b(?:v(?:ersion)?\s?)?(\d{1,2})(?:\.(\d{1,2}))?\b(?=\s*(?:release|$|[,.\s]))")
PG_VERSION_PATTERN = re.compile(r"\bpostgres(?:ql)?\s+(\d{1,2}(?:\.\d{1,2})?)\b", re.IGNORECASE)

COMPARATIVE_MARKERS = (
    " vs ", " vs. ", " versus ", "difference between", "compare", "compared to",
    "better than", "which is faster", "which one",
)
TEMPORAL_MARKERS = (
    "since version", "before version", "after version", "changed in", "introduced in",
    "deprecated in", "as of", "release notes", "what changed", "new in", "removed in",
)
MULTI_HOP_MARKERS = (
    " and how", " and why", " and what", "how does", "why does", "relationship between",
    "how do", "affect", "impact",
)


def extract_versions(text: str) -> list[str]:
    versions = set()
    for match in PG_VERSION_PATTERN.finditer(text):
        versions.add(match.group(1))
    return sorted(versions)


def classify_query(
    text: str,
    entities: list[str],
    dates: list[str],
    versions: list[str],
    terminology_heavy: bool,
) -> tuple[QueryClass, float]:
    lowered = text.lower()

    comparative_hit = any(marker in lowered for marker in COMPARATIVE_MARKERS)
    temporal_hit = any(marker in lowered for marker in TEMPORAL_MARKERS) or bool(dates or versions)
    multi_hop_hit = any(marker in lowered for marker in MULTI_HOP_MARKERS) or lowered.count("?") > 1

    # Priority: comparative and multi-hop structure are the strongest signals
    # (they imply a retrieval STRATEGY, not just a filter); temporal is next
    # since it maps to a metadata filter; factual is the default.
    if comparative_hit:
        confidence = 0.85 if (" vs " in lowered or "versus" in lowered) else 0.7
        return QueryClass.COMPARATIVE, confidence

    if multi_hop_hit:
        confidence = 0.75 if lowered.count("?") > 1 else 0.65
        return QueryClass.MULTI_HOP, confidence

    if temporal_hit:
        confidence = 0.8 if versions or dates else 0.6
        return QueryClass.TEMPORAL, confidence

    confidence = 0.75 if terminology_heavy else 0.55
    return QueryClass.FACTUAL, confidence
