"""Local SQLite ring buffer for QueryTrace records (Phase 2 EXPLAIN RAG storage).

Phase 3+ additionally exports every stage as OTel spans (via TraceRecorder),
so Jaeger/Tempo becomes the long-lived store; this ring buffer stays as the
fast local lookup `/explain/{trace_id}` and `ragctl explain` use.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from rag_common.schemas import QueryTrace

DEFAULT_MAX_TRACES = 500


class TraceStore:
    def __init__(self, db_path: str | Path = ":memory:", max_traces: int = DEFAULT_MAX_TRACES):
        self.max_traces = max_traces
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                payload TEXT NOT NULL
            )"""
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces(created_at)")
        self._conn.commit()

    def save(self, trace: QueryTrace) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO traces (trace_id, created_at, payload) VALUES (?, ?, ?)",
            (trace.trace_id, trace.created_at, trace.model_dump_json()),
        )
        self._evict_if_over_capacity()
        self._conn.commit()

    def get(self, trace_id: str) -> QueryTrace | None:
        row = self._conn.execute(
            "SELECT payload FROM traces WHERE trace_id = ?", (trace_id,)
        ).fetchone()
        if row is None:
            return None
        return QueryTrace.model_validate_json(row[0])

    def recent(self, limit: int = 20) -> list[QueryTrace]:
        rows = self._conn.execute(
            "SELECT payload FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [QueryTrace.model_validate_json(r[0]) for r in rows]

    def _evict_if_over_capacity(self) -> None:
        (count,) = self._conn.execute("SELECT COUNT(*) FROM traces").fetchone()
        if count <= self.max_traces:
            return
        excess = count - self.max_traces
        self._conn.execute(
            "DELETE FROM traces WHERE trace_id IN "
            "(SELECT trace_id FROM traces ORDER BY created_at ASC LIMIT ?)",
            (excess,),
        )
