"""Staged, compare-and-swap source cursors (``run_store_deltas`` -> ``source_stores``).

An incremental run *stages* one ``run_store_deltas`` row per selected store at
reservation time (the cursor it was planned against, ``base_generation``, plus the
adapter's opaque next cursor). Only a verified completion *commits*: every staged
row is CAS-applied onto ``source_stores`` (``WHERE cursor_generation = base``),
``source_chat_members`` follows the delta, and the row flips to ``COMMITTED``. Any
CAS miss on a ``DELTA`` row raises and rolls the caller's whole transaction back,
so a lost race can never publish knowledge whose cursor did not advance. ``FULL``
(baseline) rows that lost the race to a newer cursor are retired as ``ABANDONED``
instead: their evidence is complete, but they must not rewind a newer cursor.

``native_hash`` is ``sha256(native_id)``: raw native ids (which may embed local
paths) never land in the delta receipt.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping
from typing import Any

from aitopsy.board.connection import immediate
from aitopsy.errors import InvariantError, RetryableError, UsageError

MODES = ("FULL", "DELTA")


class CursorConflictError(RetryableError):
    """A staged cursor lost its compare-and-swap race (retry the incremental run)."""

    code = "cursor_conflict"


def native_hash(native_id: str) -> str:
    return hashlib.sha256(str(native_id).encode("utf-8")).hexdigest()


def _get(item: Any, name: str) -> Any:
    return item[name] if isinstance(item, Mapping) else getattr(item, name)


def changes_payload(store: Any) -> dict[str, Any]:
    """Delta receipt for one prepared store: hashed natives, never raw ids or text."""
    changes = _get(store, "changes")

    def hashed(refs: Iterable[Any]) -> list[str]:
        return sorted({native_hash(getattr(r, "native_id", r)) for r in refs})

    return {
        "added": hashed(changes.added),
        "changed": hashed(changes.changed),
        "removed": hashed(changes.removed),
        "unreadable_added": hashed(_get(store, "unreadable_added")),
        "unreadable_removed": hashed(_get(store, "unreadable_removed")),
        "members": {},
    }


def stage_cursors(
    conn: sqlite3.Connection, run_id: str, stores: Iterable[Any], *, mode: str
) -> int:
    """Insert one ``STAGED`` delta row per prepared store; returns the rows staged.

    The partial unique index ``uq_delta_pending_store`` makes a second pending
    ``DELTA`` reservation for the same store fail inside the caller's transaction.
    """
    if mode not in MODES:
        raise UsageError(f"cursor mode must be one of {', '.join(MODES)}")
    staged = 0
    with immediate(conn):
        for store in stores:
            changes = _get(store, "changes")
            cursor = changes.next_cursor
            if cursor is None:
                raise InvariantError("adapter returned a change set without a next cursor",
                                     details={"store_id": changes.store_id})
            store_mode = getattr(store, "mode", None) or mode
            conn.execute(
                "INSERT INTO run_store_deltas (run_id, store_id, snapshot_id, mode, phase, "
                "base_generation, scope_hash, next_value, next_at, changes_json) "
                "VALUES (?,?,?,?, 'STAGED', ?,?,?,?,?)",
                (run_id, changes.store_id, _get(store, "snapshot").snapshot_id,
                 store_mode if store_mode in MODES else mode,
                 int(_get(store, "base_generation")), _get(store, "scope_hash"),
                 str(cursor.value), str(cursor.updated_at),
                 json.dumps(changes_payload(store), sort_keys=True)),
            )
            staged += 1
    return staged


def record_members(
    conn: sqlite3.Connection, run_id: str, store_id: str, members: Mapping[str, str]
) -> None:
    """Attach ``native_hash -> conv_id`` membership to a staged delta receipt."""
    with immediate(conn):
        row = conn.execute(
            "SELECT changes_json FROM run_store_deltas WHERE run_id = ? AND store_id = ? "
            "AND phase = 'STAGED'", (run_id, store_id),
        ).fetchone()
        if row is None:
            return
        body = json.loads(row[0] or "{}")
        body["members"] = {str(k): str(v) for k, v in sorted(members.items())}
        conn.execute(
            "UPDATE run_store_deltas SET changes_json = ? WHERE run_id = ? AND store_id = ?",
            (json.dumps(body, sort_keys=True), run_id, store_id),
        )


def _apply_members(
    conn: sqlite3.Connection, store_id: str, snapshot_id: str, body: Mapping[str, Any]
) -> None:
    for gone in body.get("removed") or ():
        conn.execute("DELETE FROM source_chat_members WHERE store_id = ? AND native_hash = ?",
                     (store_id, gone))
    for nhash, conv_id in sorted((body.get("members") or {}).items()):
        known = conn.execute("SELECT 1 FROM conversations WHERE conv_id = ?",
                             (conv_id,)).fetchone()
        if known is None:
            continue  # collapsed/unknown source ids keep their previous membership
        conn.execute(
            "INSERT INTO source_chat_members (store_id, native_hash, conv_id, snapshot_id) "
            "VALUES (?,?,?,?) ON CONFLICT (store_id, native_hash) DO UPDATE SET "
            "conv_id = excluded.conv_id, snapshot_id = excluded.snapshot_id",
            (store_id, nhash, conv_id, snapshot_id),
        )


def commit_cursors(conn: sqlite3.Connection, run_id: str) -> dict[str, int]:
    """CAS-apply every staged row of ``run_id``; any DELTA miss fails the whole tx."""
    out = {"committed": 0, "abandoned": 0}
    with immediate(conn):
        rows = conn.execute(
            "SELECT store_id, snapshot_id, mode, base_generation, scope_hash, next_value, "
            "next_at, changes_json FROM run_store_deltas WHERE run_id = ? AND phase = 'STAGED' "
            "ORDER BY store_id", (run_id,),
        ).fetchall()
        for row in rows:
            store_id, base = str(row[0]), int(row[3])
            hit = conn.execute(
                "UPDATE source_stores SET cursor_value = ?, cursor_at = ?, cursor_scope_hash = ?, "
                "cursor_snapshot_id = ?, cursor_generation = cursor_generation + 1 "
                "WHERE store_id = ? AND cursor_generation = ?",
                (row[5], row[6], row[4], row[1], store_id, base),
            ).rowcount
            if hit != 1:
                if row[2] == "DELTA":
                    raise CursorConflictError(
                        f"source cursor for {store_id} moved since run {run_id} was planned",
                        details={"run_id": run_id, "store_id": store_id,
                                 "base_generation": base},
                    )
                conn.execute("UPDATE run_store_deltas SET phase = 'ABANDONED' "
                             "WHERE run_id = ? AND store_id = ?", (run_id, store_id))
                out["abandoned"] += 1
                continue
            _apply_members(conn, store_id, str(row[1]), json.loads(row[7] or "{}"))
            conn.execute("UPDATE run_store_deltas SET phase = 'COMMITTED' "
                         "WHERE run_id = ? AND store_id = ?", (run_id, store_id))
            out["committed"] += 1
    return out


def abandon_cursors(conn: sqlite3.Connection, run_id: str) -> int:
    """Retire a run's staged rows without moving any cursor (run abandoned/failed)."""
    with immediate(conn):
        return conn.execute(
            "UPDATE run_store_deltas SET phase = 'ABANDONED' WHERE run_id = ? "
            "AND phase = 'STAGED'", (run_id,),
        ).rowcount


def pending_runs(conn: sqlite3.Connection, store_ids: Iterable[str]) -> dict[str, set[str]]:
    """``run_id -> staged store ids`` for in-flight reservations touching ``store_ids``."""
    wanted = sorted(set(store_ids))
    if not wanted:
        return {}
    marks = ",".join("?" * len(wanted))
    runs = conn.execute(
        f"SELECT DISTINCT d.run_id FROM run_store_deltas d JOIN runs r ON r.run_id = d.run_id "
        f"WHERE d.phase = 'STAGED' AND r.status NOT IN ('ABANDONED') "
        f"AND d.store_id IN ({marks})", wanted,
    ).fetchall()
    out: dict[str, set[str]] = {}
    for (run_id,) in runs:
        out[str(run_id)] = {
            str(r[0]) for r in conn.execute(
                "SELECT store_id FROM run_store_deltas WHERE run_id = ? AND phase = 'STAGED'",
                (run_id,),
            )
        }
    return out


def store_cursor(conn: sqlite3.Connection, store_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT cursor_value, cursor_at, cursor_generation, cursor_scope_hash, "
        "cursor_snapshot_id FROM source_stores WHERE store_id = ?", (store_id,),
    ).fetchone()


__all__ = [
    "MODES",
    "CursorConflictError",
    "abandon_cursors",
    "changes_payload",
    "commit_cursors",
    "native_hash",
    "pending_runs",
    "record_members",
    "stage_cursors",
    "store_cursor",
]
