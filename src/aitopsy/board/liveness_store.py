"""Persistence for codebase-liveness checks, durable retraction tombstones, active heads.

``liveness_checks`` rows are upserted per ``(project_key, target_kind, target_id,
subject_hash, git_head)`` so re-checking the same subject at the same commit is
idempotent. ``liveness_retractions`` holds one tombstone per retracted subject; a
decision tombstone hides the decision from the ``active_decisions`` view while its
``decision_records`` row and the Fold log stay untouched (replayable).

Every reader degrades gracefully on a board that predates migration ``007``: the
active-head source falls back to ``decision_records`` filtered on ``ACTIVE`` and the
retraction probes report "not retracted".

Since migration ``008`` the retraction probes also honor operator suppressions
(:mod:`aitopsy.board.suppressions`): a target tombstoned in ``artifact_suppressions``,
or a decision/artifact whose cited evidence lies wholly inside ``evidence_suppressions``,
is retracted exactly like a liveness tombstone (and hidden from ``active_decisions``).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from aitopsy.board import suppressions
from aitopsy.board.connection import utc_now_iso

STATUSES = ("LIVE", "PARTIAL_DRIFT", "STALE_DRIFT", "UNBOUND")
TARGET_KINDS = ("decision", "artifact")


def has_object(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view')", (name,)
    ).fetchone()
    return row is not None


def has_liveness(conn: sqlite3.Connection) -> bool:
    return has_object(conn, "liveness_checks") and has_object(conn, "liveness_retractions")


def active_source(conn: sqlite3.Connection) -> str:
    """``active_decisions`` (v7 view) or the legacy ``decision_records`` table.

    Callers keep their own ``status = 'ACTIVE'`` filter, which is a no-op on the view.
    """
    return "active_decisions" if has_object(conn, "active_decisions") else "decision_records"


def active_decision_ids(conn: sqlite3.Connection, project: str | None = None) -> set[str]:
    sql = f"SELECT decision_id FROM {active_source(conn)} WHERE status = 'ACTIVE'"
    params: tuple[Any, ...] = ()
    if project is not None:
        sql += " AND project_key = ?"
        params = (project,)
    return {str(r[0]) for r in conn.execute(sql, params)}


def _liveness_tombstoned(conn: sqlite3.Connection, project: str, kind: str,
                        target_id: str) -> bool:
    if not has_object(conn, "liveness_retractions"):
        return False
    row = conn.execute(
        "SELECT 1 FROM liveness_retractions WHERE project_key = ? AND target_kind = ? "
        "AND target_id = ?",
        (project, kind, target_id),
    ).fetchone()
    return row is not None


def is_retracted(conn: sqlite3.Connection, project: str, kind: str, target_id: str) -> bool:
    """Liveness tombstone, operator suppression, or a citation that overlaps suppressed evidence."""
    if _liveness_tombstoned(conn, project, kind, target_id):
        return True
    if not suppressions.has_suppressions(conn):
        return False
    if suppressions.target_suppressed(conn, project, kind, target_id):
        return True
    if kind == "decision":
        return suppressions.decision_evidence_suppressed(conn, target_id)
    return suppressions.artifact_evidence_suppressed(conn, target_id)


def retracted_ids(conn: sqlite3.Connection, kind: str) -> set[str]:
    found = suppressions.suppressed_target_ids(conn, kind)
    if has_object(conn, "liveness_retractions"):
        found |= {
            str(r[0]) for r in conn.execute(
                "SELECT target_id FROM liveness_retractions WHERE target_kind = ?", (kind,)
            )
        }
    return found


@dataclass(frozen=True, slots=True)
class CheckRow:
    check_id: int
    project_key: str
    target_kind: str
    target_id: str
    subject_hash: str
    git_head: str
    privacy_lane: str
    status: str
    live_n: int
    missing_n: int
    unknown_n: int


def record_check(
    conn: sqlite3.Connection,
    *,
    project_key: str,
    target_kind: str,
    target_id: str,
    subject_hash: str,
    git_head: str,
    privacy_lane: str,
    status: str,
    live_n: int,
    missing_n: int,
    unknown_n: int,
) -> int:
    """Upsert one check (same subject at the same HEAD -> same row); returns ``check_id``."""
    if status not in STATUSES or target_kind not in TARGET_KINDS:
        raise ValueError(f"invalid liveness check {target_kind}/{status}")
    now = utc_now_iso()
    conn.execute(
        "INSERT INTO liveness_checks (project_key, target_kind, target_id, subject_hash, "
        "git_head, privacy_lane, status, live_n, missing_n, unknown_n, checked_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (project_key, target_kind, target_id, subject_hash, git_head) DO UPDATE "
        "SET privacy_lane = excluded.privacy_lane, status = excluded.status, "
        "live_n = excluded.live_n, missing_n = excluded.missing_n, "
        "unknown_n = excluded.unknown_n, checked_at = excluded.checked_at",
        (project_key, target_kind, target_id, subject_hash, git_head, privacy_lane, status,
         int(live_n), int(missing_n), int(unknown_n), now),
    )
    row = conn.execute(
        "SELECT check_id FROM liveness_checks WHERE project_key = ? AND target_kind = ? "
        "AND target_id = ? AND subject_hash = ? AND git_head = ?",
        (project_key, target_kind, target_id, subject_hash, git_head),
    ).fetchone()
    return int(row[0])


def get_check(conn: sqlite3.Connection, check_id: int) -> CheckRow | None:
    row = conn.execute(
        "SELECT check_id, project_key, target_kind, target_id, subject_hash, git_head, "
        "privacy_lane, status, live_n, missing_n, unknown_n FROM liveness_checks "
        "WHERE check_id = ?",
        (int(check_id),),
    ).fetchone()
    if row is None:
        return None
    return CheckRow(int(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4]),
                    str(row[5]), str(row[6]), str(row[7]), int(row[8]), int(row[9]),
                    int(row[10]))


def next_fold_seq(conn: sqlite3.Connection, project: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq) + 1, 0) FROM project_folds WHERE project_key = ?", (project,)
    ).fetchone()
    return int(row[0])


def insert_retraction(
    conn: sqlite3.Connection,
    *,
    project_key: str,
    target_kind: str,
    target_id: str,
    check_id: int,
    reason: str,
    prior_status: str,
    artifact_version: int | None = None,
    body_hash: str | None = None,
    evidence_hash: str | None = None,
) -> bool:
    """Insert one durable tombstone; ``False`` when the subject was already retracted."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO liveness_retractions (project_key, target_kind, target_id, "
        "check_id, reason, next_fold_seq, prior_status, artifact_version, body_hash, "
        "evidence_hash, retracted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (project_key, target_kind, target_id, int(check_id), reason,
         next_fold_seq(conn, project_key), prior_status, artifact_version, body_hash,
         evidence_hash, utc_now_iso()),
    )
    return cur.rowcount == 1


__all__ = [
    "STATUSES",
    "TARGET_KINDS",
    "CheckRow",
    "active_decision_ids",
    "active_source",
    "get_check",
    "has_liveness",
    "has_object",
    "insert_retraction",
    "is_retracted",
    "next_fold_seq",
    "record_check",
    "retracted_ids",
]
