"""Standalone portable SQLite knowledge base with FTS5 BM25 retrieval.

The database is independent of the blackboard: it can be copied to another
machine and queried by any SQLite client. When the SQLite build lacks FTS5 the
sink still stores documents and :meth:`SqliteKbSink.search` falls back to a
``LIKE`` scan. Every row records its ``project_key`` compartment (plus ``bucket``
and ``version``); ``search(project_key=...)`` returns only rows whose ``project_key``
equals that compartment exactly, and ``max_lane`` keeps only rows whose lane is a
valid lane no less restrictive-permitted than ``max_lane`` (NULL/unknown lanes never
match); both filters apply in SQL before ``LIMIT``. ``readonly=True`` opens an
existing database without creating, migrating, or writing it (MCP retrieval), through
:func:`aitopsy.board.readonly.open_readonly`: ``mode=ro`` (WAL honored) on a live store, or a
verified sealed read of a cleanly closed copy in a directory that cannot be written.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.board.readonly import open_readonly
from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    RetrievalResult,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import fts5_available, fts5_query
from aitopsy.errors import AccessError
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import doc_body, document_hash, expand, receipt, remote_id_for, safe_key

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    delivery_key  TEXT PRIMARY KEY,
    remote_id     TEXT NOT NULL,
    artifact_id   TEXT,
    title         TEXT NOT NULL,
    kind          TEXT,
    lane          TEXT,
    body          TEXT NOT NULL,
    document_json TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
"""
_ADDED_COLUMNS = (("project_key", "TEXT"), ("bucket", "TEXT"), ("version", "TEXT"))
_FTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5("
    "title, body, delivery_key UNINDEXED)"
)


class SqliteKbSink:
    capabilities = SinkCapabilities(
        upsert=True,
        retract=True,
        readback=True,
        retrieval=True,
        lanes=(PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE),
    )

    def __init__(
        self, path: str | Path, *, sink_id: str = "sqlite", readonly: bool = False
    ) -> None:
        self.path = expand(path)
        self.sink_id = sink_id
        self.readonly = readonly
        self._conn: sqlite3.Connection | None = None
        self.fts = fts5_available()

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> SqliteKbSink:
        dest = sink.destination or str(paths.state_dir / "sinks" / "knowledge.sqlite")
        return cls(dest, sink_id=str(sink.options.get("sink_id") or sink.kind))

    def _open_readonly(self) -> sqlite3.Connection:
        if not self.path.is_file():
            raise AccessError("knowledge base is not available", details={"sink": self.sink_id})
        try:  # AccessError (incl. a refused sealed read) and BoardBusyError pass through
            conn = open_readonly(self.path, timeout=5.0)
        except sqlite3.Error as exc:
            raise AccessError("knowledge base is not readable") from exc
        try:
            conn.row_factory = sqlite3.Row
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(documents)")}
        except sqlite3.Error as exc:
            conn.close()
            raise AccessError("knowledge base is not readable") from exc
        if "documents" not in names or not {"project_key", "lane"} <= cols:
            conn.close()
            raise AccessError("knowledge base schema is not current")
        self.fts = self.fts and "documents_fts" in names
        return conn

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None and self.readonly:
            self._conn = self._open_readonly()
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.executescript(_SCHEMA)
            present = {r["name"] for r in conn.execute("PRAGMA table_info(documents)")}
            for name, decl in _ADDED_COLUMNS:
                if name not in present:  # forward-migrate an older knowledge base
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {decl}")
            if self.fts:
                conn.execute(_FTS)
            self._conn = conn
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _row(self, delivery_key: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM documents WHERE delivery_key = ?", (delivery_key,)
        ).fetchone()

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        safe_key(delivery_key)
        chash = document_hash(document)
        remote_id = remote_id_for(delivery_key)
        existing = self._row(delivery_key)
        if existing is not None and existing["content_hash"] == chash:
            return receipt(
                self.sink_id,
                delivery_key,
                ReceiptStatus.COMMITTED,
                remote_id,
                chash,
                unchanged=True,
            )
        title, body = str(document.get("title") or "Untitled"), doc_body(document)
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT INTO documents (delivery_key, remote_id, artifact_id, title, kind, lane, "
                "body, document_json, content_hash, updated_at, project_key, bucket, version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT (delivery_key) DO UPDATE SET artifact_id = excluded.artifact_id, "
                "title = excluded.title, kind = excluded.kind, lane = excluded.lane, "
                "body = excluded.body, document_json = excluded.document_json, "
                "content_hash = excluded.content_hash, updated_at = excluded.updated_at, "
                "project_key = excluded.project_key, bucket = excluded.bucket, "
                "version = excluded.version",
                (
                    delivery_key,
                    remote_id,
                    document.get("artifact_id"),
                    title,
                    document.get("kind"),
                    document.get("lane"),
                    body,
                    json.dumps(document, sort_keys=True, ensure_ascii=False, default=str),
                    chash,
                    now,
                    _opt(document.get("project_key") or document.get("project_id")),
                    _opt(document.get("bucket")),
                    _opt(document.get("version")),
                ),
            )
            if self.fts:
                conn.execute("DELETE FROM documents_fts WHERE delivery_key = ?", (delivery_key,))
                conn.execute(
                    "INSERT INTO documents_fts (title, body, delivery_key) VALUES (?, ?, ?)",
                    (title, body, delivery_key),
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, remote_id, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        safe_key(delivery_key)
        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            gone = conn.execute(
                "DELETE FROM documents WHERE delivery_key = ?", (delivery_key,)
            ).rowcount
            if self.fts:
                conn.execute("DELETE FROM documents_fts WHERE delivery_key = ?", (delivery_key,))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return receipt(
            self.sink_id,
            delivery_key,
            ReceiptStatus.RETRACTED,
            remote_id_for(delivery_key),
            absent=gone == 0,
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        row = self._row(delivery_key)
        if row is None:
            return None
        return LookupMatch(delivery_key, row["remote_id"], row["content_hash"])

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        missing: list[str] = []
        mismatched: list[str] = []
        for key in delivery_keys:
            row = self._row(key)
            if row is None:
                missing.append(key)
            elif document_hash(json.loads(row["document_json"])) != row["content_hash"]:
                mismatched.append(key)
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(delivery_keys),
            missing=tuple(missing),
            mismatched=tuple(mismatched),
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        project_key: str | None = None,
        max_lane: PrivacyLane | None = None,
    ) -> list[RetrievalResult]:
        """BM25 search; ``project_key``/``max_lane`` filter in SQL before ``LIMIT``."""
        match = fts5_query(query)
        if not match or top_k <= 0:
            return []
        clauses: list[str] = []
        scoped: list[Any] = []
        if project_key is not None:
            clauses.append("d.project_key = ?")
            scoped.append(project_key)
        if max_lane is not None:
            lanes = permitted_lanes(max_lane)
            clauses.append(f"d.lane IN ({','.join('?' for _ in lanes)})")
            scoped.extend(lanes)
        scope = "".join(f" AND {c}" for c in clauses)
        cols = "d.remote_id, d.title, d.body, d.delivery_key, d.project_key, d.artifact_id, d.lane"
        if self.fts:
            rows = self.conn.execute(
                f"SELECT {cols}, bm25(documents_fts) AS s FROM documents_fts JOIN documents d "
                f"USING (delivery_key) WHERE documents_fts MATCH ?{scope} "
                "ORDER BY s, d.delivery_key LIMIT ?",
                (match, *scoped, top_k),
            ).fetchall()
            scored = [(r, -float(r["s"])) for r in rows]
        else:
            like = "%" + like_escape(query.strip()) + "%"
            rows = self.conn.execute(
                f"SELECT {cols} FROM documents d WHERE (d.body LIKE ? ESCAPE '\\' "
                f"OR d.title LIKE ? ESCAPE '\\'){scope} ORDER BY d.delivery_key LIMIT ?",
                (like, like, *scoped, top_k),
            ).fetchall()
            scored = [(r, 1.0) for r in rows]
        return [
            RetrievalResult(
                r["remote_id"],
                score,
                r["body"],
                {
                    "title": r["title"],
                    "delivery_key": r["delivery_key"],
                    "project_key": r["project_key"],
                    "artifact_id": r["artifact_id"],
                    "lane": r["lane"],
                },
            )
            for r, score in scored
        ]


def permitted_lanes(max_lane: PrivacyLane) -> tuple[str, ...]:
    """Valid lanes a ``max_lane`` reader may see (never NULL or unknown values)."""
    return tuple(lane.value for lane in PrivacyLane if lane.rank <= max_lane.rank)


def like_escape(text: str) -> str:
    """Escape SQL ``LIKE`` wildcards (``%``, ``_``) and the ``\\`` escape itself."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _opt(value: Any) -> str | None:
    return None if value in (None, "") else str(value)


__all__ = ["SqliteKbSink", "like_escape", "permitted_lanes"]
