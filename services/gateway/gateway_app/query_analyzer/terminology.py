"""Static terminology gazetteer used for the terminology-heavy heuristic.

A real system would derive this from an ingestion-time IDF table over the
corpus vocabulary; this hand-authored list is the documented stand-in so the
analyzer doesn't depend on ingestion having already run.
"""

from __future__ import annotations

import re

JARGON_TERMS = {
    "mvcc",
    "wal",
    "write-ahead log",
    "write-ahead logging",
    "vacuum",
    "autovacuum",
    "gin",
    "gist",
    "btree",
    "b-tree",
    "checkpoint",
    "tuple",
    "xid",
    "transaction id wraparound",
    "replication slot",
    "logical replication",
    "streaming replication",
    "wal sender",
    "wal receiver",
    "hot standby",
    "warm standby",
    "point-in-time recovery",
    "pitr",
    "toast",
    "shared buffers",
    "planner",
    "query planner",
    "explain analyze",
    "sequential scan",
    "index scan",
    "bitmap heap scan",
    "isolation level",
    "serializable",
    "repeatable read",
    "read committed",
    "deadlock",
    "advisory lock",
    "row-level security",
    "partitioning",
    "tablespace",
    "oid",
    "superuser",
    "pg_stat_activity",
    "connection pooling",
}

_TERM_PATTERN = re.compile(
    "|".join(re.escape(t) for t in sorted(JARGON_TERMS, key=len, reverse=True)),
    re.IGNORECASE,
)


def is_terminology_heavy(text: str, min_hits: int = 1) -> bool:
    hits = _TERM_PATTERN.findall(text)
    return len(hits) >= min_hits


def matched_terms(text: str) -> list[str]:
    return sorted({m.lower() for m in _TERM_PATTERN.findall(text)})
