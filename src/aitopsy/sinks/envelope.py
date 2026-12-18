"""Immutable, versioned delivery envelopes for the sink outbox.

The envelope body is pinned to the outbox row's ``payload_hash`` (the object
that was enqueued), never to whatever the artifact row holds *now*, so a retry
of version ``n`` can never ship version ``n+1``'s text (or vice versa). The lane
is the strictest of the outbox row, the payload, and the current artifact row.
An envelope's ``provenance`` block (tier, project, evidence date, harness) is passed
through verbatim when present; legacy envelopes simply carry none. The stored envelope's
``owner_fp`` (the digest of the destination it was queued for, see
:mod:`aitopsy.sinks.ownership`) is local bookkeeping: only :data:`ENVELOPE_KEYS` reach the
document a sink receives, so it never leaves the board.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from aitopsy.board import outbox
from aitopsy.board.objects import ObjectStore
from aitopsy.errors import AitopsyError, InvariantError
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import TaintLabel, join_lanes, lane_of

ENVELOPE_KEYS = (
    "artifact_id",
    "version",
    "project_key",
    "lane",
    "bucket",
    "route_id",
    "kind",
    "title",
    "body",
    "provenance",
)

PROVENANCE_KEYS = ("source_type", "project", "evidence_date", "harness")

def _col(row: sqlite3.Row | None, name: str) -> Any:
    return row[name] if row is not None and name in row.keys() else None  # noqa: SIM118


def load_envelope(
    conn: sqlite3.Connection, paths: AppPaths, item: outbox.OutboxItem
) -> dict[str, Any]:
    """Versioned delivery envelope for ``item`` (body pinned to ``item.payload_hash``)."""
    store = ObjectStore(conn, paths.objects_dir)
    row = conn.execute(
        "SELECT * FROM artifacts WHERE artifact_id = ?", (item.artifact_id,)
    ).fetchone()
    raw: dict[str, Any] | None = None
    text: str | None = None
    if store.has(item.payload_hash):
        try:
            value = store.get_json(item.payload_hash)
            raw = dict(value) if isinstance(value, dict) else None
        except (AitopsyError, ValueError, UnicodeDecodeError):
            raw = None
        if raw is None:
            text = store.get_text(item.payload_hash)
    if raw is None:
        if row is None or text is None:
            raise InvariantError(
                f"outbox item {item.outbox_id} has no resolvable immutable payload",
                details={"outbox_id": item.outbox_id, "artifact_id": item.artifact_id},
            )
        current = row["body_hash"] == item.payload_hash
        raw = {
            "artifact_id": row["artifact_id"],
            "kind": row["kind"],
            "title": row["title"],
            "body": text,
            "version": row["version"] if current else None,
        }
    if str(raw.get("artifact_id") or item.artifact_id) != item.artifact_id:
        raise InvariantError(
            "payload artifact_id does not match its outbox row",
            details={"outbox_id": item.outbox_id},
        )
    if raw.get("route_id") not in (None, item.route_id):
        raise InvariantError(
            "payload route_id does not match its outbox row (misrouted delivery)",
            details={"outbox_id": item.outbox_id},
        )
    lanes = [lane_of(item.lane), lane_of(raw.get("lane", item.lane))]
    if row is not None:
        lanes.append(lane_of(row["privacy_lane"]))  # never relax below the artifact
    env = {
        "artifact_id": item.artifact_id,
        "version": raw.get("version"),
        "project_key": raw.get("project_key") or raw.get("project_id") or _col(row, "project_key"),
        "lane": join_lanes(*lanes).value,
        "bucket": raw.get("bucket") or _col(row, "bucket"),
        "route_id": item.route_id,
        "kind": raw.get("kind"),
        "title": raw.get("title"),
        "body": str(raw.get("body") or raw.get("text") or ""),
    }
    prov = raw.get("provenance")
    if isinstance(prov, dict):
        env["provenance"] = {k: prov.get(k) for k in PROVENANCE_KEYS if prov.get(k) is not None}
    return env


def load_document(
    conn: sqlite3.Connection, paths: AppPaths, item: outbox.OutboxItem
) -> dict[str, Any]:
    """Backward-compatible alias of :func:`load_envelope`."""
    return load_envelope(conn, paths, item)


def envelope_label(envelope: dict[str, Any]) -> TaintLabel:
    return TaintLabel.from_provenance(envelope.get("project_key"), envelope.get("lane"))


__all__ = ["ENVELOPE_KEYS", "PROVENANCE_KEYS", "envelope_label", "load_document", "load_envelope"]
