"""Atomic auto-retraction of fresh ``STALE_DRIFT`` liveness results.

:func:`retract_checked` takes the publication lock (``BEGIN IMMEDIATE``) and re-proves,
inside it, that the check is still *fresh*: the workspace HEAD still equals the
checked OID, the subject still hashes to the checked ``subject_hash``, the check is
the subject's latest result, its status is ``STALE_DRIFT`` and the subject is still
active (``ACTIVE`` decision not tombstoned / ``VERIFIED``|``PUBLISHED`` artifact).
Anything else retracts nothing.

* A decision gets a durable ``liveness_retractions`` tombstone (``prior_status =
  'ACTIVE'``, ``next_fold_seq`` = the project's next Fold seq), which hides it from
  ``active_decisions`` while ``decision_records`` and the Fold log stay replayable.
  Its directly owned compiled artifact (``artifact_id_for(project, decision_id)``) is
  retracted in the same transaction (reason ``OWNER_STALE``); shared ``memory_map``
  rollups need their own stale result.
* An artifact moves to ``RETRACTED`` with a tombstone recording ``prior_status``,
  ``artifact_version``, ``body_hash`` and the ``evidence_hash`` over its sorted
  ``(span_ref, role, verified)`` rows, and one ``RETRACT`` is enqueued per prior
  ``(sink_id, route_id)`` destination using that destination's latest ``UPSERT``
  payload hash (whatever its state) and the artifact's lane. No receipt is ever
  manufactured: the sync engine performs and verifies the remote retract.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from aitopsy.board import liveness_store as store
from aitopsy.board import outbox
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.paths import AppPaths


def evidence_hash(conn: sqlite3.Connection, artifact_id: str) -> str:
    rows = sorted(
        (str(r[0]), str(r[1]), int(r[2])) for r in conn.execute(
            "SELECT span_ref, role, verified FROM artifact_evidence WHERE artifact_id = ?",
            (artifact_id,),
        )
    )
    material = json.dumps(rows, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _enqueue_retracts(conn: sqlite3.Connection, artifact_id: str, lane: str) -> int:
    created = 0
    for row in conn.execute(
        "SELECT sink_id, route_id, payload_hash FROM sink_outbox WHERE outbox_id IN ("
        "SELECT MAX(outbox_id) FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "GROUP BY sink_id, route_id) ORDER BY sink_id, COALESCE(route_id, '')",
        (artifact_id,),
    ).fetchall():
        _item, new = outbox.enqueue(
            conn, str(row[0]), artifact_id, str(row[2]), op=outbox.OutboxOp.RETRACT,
            lane=lane, route_id=row[1],
        )
        created += int(new)
    return created


def retract_artifact(
    conn: sqlite3.Connection, project: str, artifact_id: str, check_id: int, reason: str
) -> tuple[int, int]:
    """Retract one live artifact (call inside the publication lock)."""
    art = conn.execute(
        "SELECT status, version, body_hash, privacy_lane FROM artifacts WHERE artifact_id = ? "
        "AND project_key = ?", (artifact_id, project),
    ).fetchone()
    if art is None or art[0] not in ("VERIFIED", "PUBLISHED"):
        return 0, 0
    inserted = store.insert_retraction(
        conn, project_key=project, target_kind="artifact", target_id=artifact_id,
        check_id=check_id, reason=reason, prior_status=str(art[0]),
        artifact_version=int(art[1]), body_hash=str(art[2]),
        evidence_hash=evidence_hash(conn, artifact_id),
    )
    if not inserted:
        return 0, 0
    conn.execute(
        "UPDATE artifacts SET status = 'RETRACTED', updated_at = ? WHERE artifact_id = ?",
        (utc_now_iso(), artifact_id),
    )
    return 1, _enqueue_retracts(conn, artifact_id, str(art[3]))


def _latest_check_id(conn: sqlite3.Connection, row: store.CheckRow) -> int | None:
    found = conn.execute(
        "SELECT check_id FROM liveness_checks WHERE project_key = ? AND target_kind = ? "
        "AND target_id = ? ORDER BY checked_at DESC, check_id DESC LIMIT 1",
        (row.project_key, row.target_kind, row.target_id),
    ).fetchone()
    return int(found[0]) if found is not None else None


def _still_active(conn: sqlite3.Connection, row: store.CheckRow) -> bool:
    if row.target_kind == "decision":
        return row.target_id in store.active_decision_ids(conn, row.project_key)
    found = conn.execute(
        "SELECT status FROM artifacts WHERE artifact_id = ? AND project_key = ?",
        (row.target_id, row.project_key),
    ).fetchone()
    return found is not None and found[0] in ("VERIFIED", "PUBLISHED")


def _fresh_hash(conn: sqlite3.Connection, paths: AppPaths | None, row: store.CheckRow) -> bool:
    from aitopsy.pipeline import liveness

    proj = liveness._open_projection(paths) if paths is not None else None
    try:
        sub = liveness.load_subject(conn, proj, row.project_key, row.target_kind, row.target_id)
        return sub is not None and liveness.subject_hash(sub) == row.subject_hash
    finally:
        if proj is not None:
            proj.close()


def _head_oid(workspace: Path) -> str | None:
    from aitopsy.pipeline import git_anchors

    head = git_anchors.open_head(workspace)
    return head.oid if head.available else None


def retract_checked(
    conn: sqlite3.Connection,
    check_id: int,
    *,
    workspace: Path | None = None,
    paths: AppPaths | None = None,
) -> tuple[int, int]:
    """Retract the subject of a fresh ``STALE_DRIFT`` check.

    Returns ``(newly_retracted_subjects, newly_queued_deliveries)``. Without a
    ``workspace`` the current HEAD cannot be re-proven, so nothing is retracted.
    """
    if workspace is None or not store.has_liveness(conn):
        return 0, 0
    with immediate(conn):
        row = store.get_check(conn, check_id)
        if row is None or row.status != "STALE_DRIFT":
            return 0, 0
        if _latest_check_id(conn, row) != row.check_id:
            return 0, 0
        if _head_oid(Path(workspace)) != row.git_head:
            return 0, 0
        if not _still_active(conn, row) or not _fresh_hash(conn, paths, row):
            return 0, 0
        if row.target_kind == "artifact":
            return retract_artifact(conn, row.project_key, row.target_id, row.check_id,
                                    "STALE_DRIFT")
        if not store.insert_retraction(
            conn, project_key=row.project_key, target_kind="decision", target_id=row.target_id,
            check_id=row.check_id, reason="STALE_DRIFT", prior_status="ACTIVE",
        ):
            return 0, 0
        from aitopsy.pipeline.compile import artifact_id_for

        owned, queued = retract_artifact(
            conn, row.project_key, artifact_id_for(row.project_key, row.target_id),
            row.check_id, "OWNER_STALE",
        )
        return 1 + owned, queued


__all__ = ["evidence_hash", "retract_artifact", "retract_checked"]
