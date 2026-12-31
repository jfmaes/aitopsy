"""A telemetry writer that reuses the rows of the last published database of a lane.

An incremental ``aitopsy transcripts`` run rebuilds only the conversations that changed.
:class:`SeededTelemetryWriter` writes those into a fresh database like
:class:`aitopsy.telemetry.StreamingTelemetryWriter` does, and at :meth:`finalize` copies
the rows of every conversation the run reuses unchanged (:meth:`keep`) from the
published database of the lane (the *seed*), then rebuilds and checks the full-text
index exactly like a fresh database.

The new file only ever receives live rows. Deleting rows from a copy of the seed would
not do: SQLite leaves stale copies of records in the unallocated space of pages it split
while the seed was written, and ``PRAGMA secure_delete`` only zeroes what is deleted
later. A conversation that left the lane (withdrawn, or moved from ``open/`` to
``hidden/``) must leave no text and no full-text tokens in a file that ``push`` sends off
the machine, so nothing of the seed's pages is carried over. ``secure_delete`` is still
on for the new file. Schema, row digests and generation are those of
:class:`StreamingTelemetryWriter`: a seeded database holds the same rows as a fresh one
(row ids aside) and yields the same generation.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
from pathlib import Path

from aitopsy.errors import AitopsyError
from aitopsy.telemetry import (
    TELEMETRY_APP_ID,
    TELEMETRY_SCHEMA_VERSION,
    ConversationTelemetry,
    StreamingTelemetryWriter,
)

_EVENT_COLUMNS = (
    "conv_id, rel_path, turn_index, ts_utc, local_day, local_ts, event_role, author_kind, "
    "message_kind, model, model_observed, invocation_kind, tool_name, mcp_server, "
    "skill_name, plugin_name, subagent_target, tool_call_id, command, target_path, "
    "exit_code, is_error, tool_status, err_sig, char_len, input_tokens, output_tokens, "
    "reasoning_tokens, cache_read_tokens, text"
)


class SeedMismatchError(AitopsyError):
    """The seed database does not hold the rows the cache says it holds."""


class SeededTelemetryWriter(StreamingTelemetryWriter):
    """:class:`StreamingTelemetryWriter` that copies reused rows from the lane's seed."""

    def __init__(
        self,
        stage_db_path: Path,
        *,
        seed_db: Path,
        lane: str,
        machine: str,
        detail: str,
        zone_name: str,
        threaded_finalize: bool = False,
    ) -> None:
        super().__init__(stage_db_path, lane=lane, machine=machine, detail=detail,
                         zone_name=zone_name, build_fts=True, threaded_finalize=threaded_finalize)
        self.seed_db = seed_db
        self._kept: dict[str, int] = {}  # conv_id -> events it holds in the seed
        self._pinned: Path | None = None

    def keep(self, conv_id: str, rel_path: str, item_digest: str, events: int) -> None:
        """Reuse the seed's rows of ``conv_id`` unchanged (they digest to ``item_digest``)."""
        if conv_id in self.item_digests:
            raise SeedMismatchError(f"conversation recorded twice: {conv_id}")
        self.item_digests[conv_id] = item_digest
        self.rel_by_id[conv_id] = rel_path
        self.conversations_count += 1
        self.events_count += events
        self._kept[conv_id] = events

    def open(self) -> None:
        """Pin the seed now, before the published database can be taken out of the lane
        (a hard link where possible, else a copy, next to the staged database)."""
        if self._pinned is not None or not self._kept:
            return
        pinned = self.stage_db_path.with_name(self.stage_db_path.name + ".seed")
        pinned.parent.mkdir(parents=True, exist_ok=True)
        pinned.unlink(missing_ok=True)
        try:
            os.link(self.seed_db, pinned)
        except OSError:
            shutil.copyfile(self.seed_db, pinned)
        self._pinned = pinned

    def _ensure_open(self) -> sqlite3.Connection:
        fresh = self._conn is None
        conn = super()._ensure_open()
        if fresh:
            conn.execute("PRAGMA secure_delete = ON")
        return conn

    def add(self, c: ConversationTelemetry) -> None:
        if c.conv_id in self.item_digests:
            raise SeedMismatchError(f"conversation recorded twice: {c.conv_id}")
        super().add(c)

    def _copy_kept(self, conn: sqlite3.Connection) -> None:
        assert self._pinned is not None
        conn.execute("COMMIT")
        conn.execute("ATTACH DATABASE ? AS seed", (str(self._pinned),))
        try:
            app_id = conn.execute("PRAGMA seed.application_id").fetchone()[0]
            version = conn.execute("PRAGMA seed.user_version").fetchone()[0]
            if app_id != TELEMETRY_APP_ID or version != TELEMETRY_SCHEMA_VERSION:
                raise SeedMismatchError("seed telemetry database has another schema")
            conn.execute("BEGIN")
            conn.execute("CREATE TEMP TABLE kept_ids(conv_id TEXT PRIMARY KEY)")
            conn.executemany("INSERT INTO temp.kept_ids VALUES (?)",
                             [(cid,) for cid in self._kept])
            conn.execute("INSERT INTO main.conversations SELECT * FROM seed.conversations "
                         "WHERE conv_id IN (SELECT conv_id FROM temp.kept_ids)")
            # A near-complete seed is already in output order. Avoid random
            # index lookups and a second sort of every retained text blob.
            seed_events = conn.execute("SELECT COUNT(*) FROM seed.events").fetchone()[0]
            scan = "NOT INDEXED" if sum(self._kept.values()) * 10 >= seed_events * 9 else ""
            conn.execute(
                f"INSERT INTO main.events ({_EVENT_COLUMNS}) SELECT {_EVENT_COLUMNS} "
                f"FROM seed.events {scan} WHERE conv_id IN (SELECT conv_id FROM temp.kept_ids) "
                "ORDER BY rowid"
            )
            held = dict(conn.execute(
                "SELECT conv_id, COUNT(*) FROM main.events WHERE conv_id IN "
                "(SELECT conv_id FROM temp.kept_ids) GROUP BY conv_id").fetchall())
            convs = conn.execute("SELECT COUNT(*) FROM main.conversations").fetchone()[0]
            events = conn.execute("SELECT COUNT(*) FROM main.events").fetchone()[0]
            conn.execute("DROP TABLE temp.kept_ids")
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        finally:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("DETACH DATABASE seed")
        conn.execute("BEGIN")
        if convs != self.conversations_count or events != self.events_count or any(
            held.get(cid, 0) != n for cid, n in self._kept.items()
        ):
            raise SeedMismatchError("seed telemetry rows differ from the cache")

    def finalize(self, generation: str) -> tuple[Path, str, int] | None:
        if self._closed or self.conversations_count == 0:
            self.abort()
            return None
        try:
            conn = self._ensure_open()
            if self._kept:
                self.open()
                self._copy_kept(conn)
        except BaseException:
            self.abort()
            raise
        finally:
            self._unpin()
        return super().finalize(generation)

    def _unpin(self) -> None:
        if self._pinned is not None:
            with contextlib.suppress(OSError):
                self._pinned.unlink(missing_ok=True)
            self._pinned = None

    def abort(self) -> None:
        super().abort()
        self._unpin()


__all__ = ["SeedMismatchError", "SeededTelemetryWriter"]
