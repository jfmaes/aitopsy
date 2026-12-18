"""Transactional sink outbox: idempotent enqueue, delivery state machine, receipts.

States: ``PENDING -> IN_FLIGHT -> COMMITTED | FAILED_RETRYABLE``, ``FAILED_RETRYABLE
-> IN_FLIGHT`` on retry, and ``COMMITTED -> RETRACTED``. An ``IN_FLIGHT`` row left
behind by a crash is ambiguous (the remote write may have landed), so
:func:`recover_in_flight` demotes it to ``FAILED_RETRYABLE`` for readback-based
reconciliation keyed by the same idempotency key.

Claims are fenced: every move to ``IN_FLIGHT`` mints a fresh ``claim_token`` and
every move out of it clears the token. ``mark_committed``/``mark_failed`` called
with a ``claim_token`` are compare-and-swap, so a worker whose claim was swept or
re-claimed (``--retry``) gets :class:`LeaseError` instead of clobbering the newer
delivery. ``claim_token=None`` keeps the legacy unfenced behaviour.

Ordered replacements (schema v10, ``outbox_successors``): a ``RETRACT`` that compile
enqueued for a superseded decision names the decision that replaced it.
:func:`replacement_blocker` makes an ordinary (``WAIT``) withdrawal wait while its
replacement's own ``UPSERT`` to the same ``(sink, route)`` and owner is still unsent,
failed or in flight. The replacement is the newest copy of the supersession chain that is
still live: normally the chain head, or the copy compile retained while a newer head is
held for quality. It never waits for a mandatory (``IMMEDIATE``) withdrawal, a replacement
that is withdrawn or delivered elsewhere, or an old copy that an operator suppression or
liveness check already withdrew. :func:`run_scope` selects what ``sync --run`` owns: the
run's own deliveries plus the earlier copies its supersessions withdraw.

Mandatory over wait: :func:`link_successor` and :func:`escalate_link` only ever move a
queued withdrawal from ``WAIT`` to ``IMMEDIATE``. A withdrawal that already existed without
a link (an operator suppression, a liveness check, a privacy or routing hold) is mandatory
by construction and is never linked as ``WAIT``. Escalation keeps the link's ``run_id``
(the run that queued the withdrawal) and names the mandatory cause, so the run that queued
it and the run that made it mandatory both own it in a scoped sync.

Supersession chains have no hop cap: :func:`chain_head` costs one lookup per decision
actually walked and accepts a per-operation ``memo``. Forward links never change once
written, so a remembered head is only a starting point that is re-read (and followed
further) when a concurrent fold has superseded it since; a cycle or dangling link, which
only a tampered board can hold (``I8``), ends the walk instead of looping.

Urgent privacy withdrawals (schema 014, ``outbox_privacy_retracts``): when a later run's
claims restrict text a delivered copy cites, :func:`retire_routes` records the exact
``RETRACT`` rows it relies on for that run in the same transaction. :func:`run_scope` gives
them (while queued) to that run and to the copy's own run, and :func:`replacement_blocker`
never holds them behind a replacement.

Owners: a caller that knows payload owners (``owner_of``, see
:mod:`aitopsy.sinks.ownership`) makes :func:`retire_routes` and
:func:`replacement_blocker` treat a copy queued for another physical destination behind
the same ``(sink, route)`` as a different destination. Without it they keep the earlier
route-only matching.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from aitopsy.board.connection import epoch_now, immediate, utc_now_iso
from aitopsy.board.liveness_store import active_source, has_object
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.errors import InvalidTransitionError, LeaseError, UsageError


class OutboxState(StrEnum):
    PENDING = "PENDING"
    IN_FLIGHT = "IN_FLIGHT"
    COMMITTED = "COMMITTED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    RETRACTED = "RETRACTED"


class OutboxOp(StrEnum):
    UPSERT = "UPSERT"
    RETRACT = "RETRACT"


OUTBOX_TRANSITIONS: dict[OutboxState, frozenset[OutboxState]] = {
    OutboxState.PENDING: frozenset({OutboxState.IN_FLIGHT}),
    OutboxState.IN_FLIGHT: frozenset({OutboxState.COMMITTED, OutboxState.FAILED_RETRYABLE}),
    OutboxState.FAILED_RETRYABLE: frozenset({OutboxState.IN_FLIGHT}),
    OutboxState.COMMITTED: frozenset({OutboxState.RETRACTED}),
    OutboxState.RETRACTED: frozenset(),
}


def idempotency_key(
    sink_id: str,
    artifact_id: str,
    op: OutboxOp | str,
    payload_hash: str,
    *,
    route_id: str | None = None,
) -> str:
    """SHA-256 delivery key: the same logical delivery always maps to one outbox row.

    ``route_id`` joins the material only when set, so un-routed keys are unchanged
    while two routes to the same sink can never collide.
    """
    parts = [sink_id, artifact_id, str(op), payload_hash]
    if route_id is not None:
        parts = [sink_id, route_id, artifact_id, str(op), payload_hash]
    material = json.dumps(parts, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class OutboxItem:
    outbox_id: int
    idempotency_key: str
    sink_id: str
    artifact_id: str
    op: OutboxOp
    payload_hash: str
    state: OutboxState
    attempts: int
    lane: str
    route_id: str | None = None
    claim_token: str | None = None


def _item(row: sqlite3.Row) -> OutboxItem:
    return OutboxItem(
        outbox_id=int(row["outbox_id"]),
        idempotency_key=row["idempotency_key"],
        sink_id=row["sink_id"],
        artifact_id=row["artifact_id"],
        op=OutboxOp(row["op"]),
        payload_hash=row["payload_hash"],
        state=OutboxState(row["state"]),
        attempts=int(row["attempts"]),
        lane=row["privacy_lane"],
        route_id=row["route_id"],
        claim_token=row["claim_token"],
    )


def get(conn: sqlite3.Connection, outbox_id: int) -> OutboxItem:
    row = conn.execute("SELECT * FROM sink_outbox WHERE outbox_id = ?", (outbox_id,)).fetchone()
    if row is None:
        raise UsageError(f"unknown outbox item {outbox_id}")
    return _item(row)


def enqueue(
    conn: sqlite3.Connection,
    sink_id: str,
    artifact_id: str,
    payload_hash: str,
    *,
    op: OutboxOp = OutboxOp.UPSERT,
    lane: str = "local_only",
    route_id: str | None = None,
) -> tuple[OutboxItem, bool]:
    """Insert a delivery once; returns ``(item, created)``. Re-enqueue is a no-op."""
    key = idempotency_key(sink_id, artifact_id, op, payload_hash, route_id=route_id)
    now = utc_now_iso()
    with immediate(conn):
        cur = conn.execute(
            "INSERT OR IGNORE INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, "
            "payload_hash, privacy_lane, route_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (key, sink_id, artifact_id, op.value, payload_hash, lane, route_id, now, now),
        )
        row = conn.execute("SELECT * FROM sink_outbox WHERE idempotency_key = ?", (key,)).fetchone()
    return _item(row), cur.rowcount == 1


def _transition(
    conn: sqlite3.Connection,
    outbox_id: int,
    target: OutboxState,
    *,
    error: str | None = None,
    next_attempt_at: float | None = None,
    bump_attempts: bool = False,
    claim_token: str | None = None,
) -> OutboxItem:
    """Validated CAS transition (call inside a write transaction).

    ``claim_token`` (when given) must match the live ``IN_FLIGHT`` claim. Entering
    ``IN_FLIGHT`` mints a new token; any other target clears it.
    """
    current = get(conn, outbox_id)
    if claim_token is not None and (
        current.state is not OutboxState.IN_FLIGHT or current.claim_token != claim_token
    ):
        raise LeaseError(
            "stale outbox claim: the delivery was re-claimed or recovered",
            details={"outbox_id": outbox_id, "current": current.state.value},
        )
    if target not in OUTBOX_TRANSITIONS[current.state]:
        raise InvalidTransitionError(
            f"illegal outbox transition {current.state} -> {target}",
            details={"outbox_id": outbox_id, "current": current.state.value},
        )
    new_token = secrets.token_hex(16) if target is OutboxState.IN_FLIGHT else None
    cur = conn.execute(
        "UPDATE sink_outbox SET state = ?, claim_token = ?, last_error = ?, "
        "next_attempt_at = COALESCE(?, next_attempt_at), attempts = attempts + ?, "
        "updated_at = ? WHERE outbox_id = ? AND state = ? AND claim_token IS ?",
        (
            target.value,
            new_token,
            error,
            next_attempt_at,
            1 if bump_attempts else 0,
            utc_now_iso(),
            outbox_id,
            current.state.value,
            current.claim_token,
        ),
    )
    if cur.rowcount != 1:
        raise LeaseError("outbox item changed concurrently", details={"outbox_id": outbox_id})
    return get(conn, outbox_id)


def claim_item(
    conn: sqlite3.Connection, outbox_id: int, *, now: float | None = None, force: bool = False
) -> OutboxItem | None:
    """Fenced claim of one item: ``PENDING`` or due ``FAILED_RETRYABLE`` -> ``IN_FLIGHT``.

    ``force`` ignores the retry backoff (operator ``--retry``) but never steals a live
    ``IN_FLIGHT`` claim. Returns the item with its fresh ``claim_token`` or ``None``.
    """
    now = epoch_now() if now is None else now
    with immediate(conn):
        row = conn.execute(
            "SELECT state, next_attempt_at FROM sink_outbox WHERE outbox_id = ?", (outbox_id,)
        ).fetchone()
        if row is None:
            raise UsageError(f"unknown outbox item {outbox_id}")
        ready = row["state"] == OutboxState.PENDING.value or (
            row["state"] == OutboxState.FAILED_RETRYABLE.value
            and (force or float(row["next_attempt_at"]) <= now)
        )
        if not ready:
            return None
        return _transition(conn, outbox_id, OutboxState.IN_FLIGHT, bump_attempts=True)


def claim_next(
    conn: sqlite3.Connection,
    sink_id: str,
    *,
    now: float | None = None,
    route_id: str | None = None,
) -> OutboxItem | None:
    """Move the oldest ready item for ``sink_id`` (optionally one route) to ``IN_FLIGHT``."""
    now = epoch_now() if now is None else now
    with immediate(conn):
        row = conn.execute(
            "SELECT outbox_id FROM sink_outbox WHERE sink_id = ? AND (? IS NULL OR route_id = ?) "
            "AND (state = 'PENDING' OR (state = 'FAILED_RETRYABLE' AND next_attempt_at <= ?)) "
            "ORDER BY outbox_id LIMIT 1",
            (sink_id, route_id, route_id, now),
        ).fetchone()
        if row is None:
            return None
        return claim_item(conn, int(row[0]), now=now)


def _record_receipt(
    conn: sqlite3.Connection,
    item: OutboxItem,
    status: ReceiptStatus,
    remote_id: str | None,
    content_hash: str | None,
    detail: dict[str, Any] | None,
) -> None:
    conn.execute(
        "INSERT INTO sink_receipts (outbox_id, sink_id, status, remote_id, content_hash, "
        "receipt_json, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            item.outbox_id,
            item.sink_id,
            status.value,
            remote_id,
            content_hash,
            json.dumps(detail or {}, sort_keys=True),
            utc_now_iso(),
        ),
    )


def mark_committed(
    conn: sqlite3.Connection,
    outbox_id: int,
    *,
    remote_id: str | None = None,
    content_hash: str | None = None,
    detail: dict[str, Any] | None = None,
    status: ReceiptStatus = ReceiptStatus.COMMITTED,
    claim_token: str | None = None,
) -> OutboxItem:
    """Commit an ``IN_FLIGHT`` delivery; with ``claim_token`` it is fenced (CAS)."""
    with immediate(conn):
        item = _transition(conn, outbox_id, OutboxState.COMMITTED, claim_token=claim_token)
        _record_receipt(conn, item, status, remote_id, content_hash, detail)
    return item


def mark_failed(
    conn: sqlite3.Connection,
    outbox_id: int,
    error: str,
    *,
    now: float | None = None,
    base_backoff_s: float = 30.0,
    max_backoff_s: float = 3600.0,
    claim_token: str | None = None,
) -> OutboxItem:
    """Record a retryable failure with capped exponential backoff (fenced by token)."""
    now = epoch_now() if now is None else now
    with immediate(conn):
        attempts = get(conn, outbox_id).attempts
        delay = min(max_backoff_s, base_backoff_s * (2 ** max(0, attempts - 1)))
        return _transition(
            conn,
            outbox_id,
            OutboxState.FAILED_RETRYABLE,
            error=error,
            next_attempt_at=now + delay,
            claim_token=claim_token,
        )


def mark_retracted(
    conn: sqlite3.Connection, outbox_id: int, *, detail: dict[str, Any] | None = None
) -> OutboxItem:
    with immediate(conn):
        item = _transition(conn, outbox_id, OutboxState.RETRACTED)
        _record_receipt(conn, item, ReceiptStatus.RETRACTED, None, None, detail)
    return item


def cancel_upsert(conn: sqlite3.Connection, outbox_id: int, *, reason: str) -> bool:
    """Stop an UPSERT that never reached ``COMMITTED`` (``PENDING``/``FAILED_RETRYABLE``).

    On suppression or rerouting, the row moves straight to ``RETRACTED`` (outside the
    delivery state machine, which never sends a ``RETRACTED`` row) and is *kept*, so its
    idempotency key and envelope stay verifiable by ``replay --verify`` / ``I6``. Returns
    ``False`` when the row is not a cancellable UPSERT or holds receipts.
    """
    with immediate(conn):
        row = conn.execute(
            "SELECT op, state FROM sink_outbox WHERE outbox_id = ?", (outbox_id,)
        ).fetchone()
        if row is None or row["op"] != OutboxOp.UPSERT.value or row["state"] not in (
            OutboxState.PENDING.value, OutboxState.FAILED_RETRYABLE.value
        ):
            return False
        if conn.execute(
            "SELECT 1 FROM sink_receipts WHERE outbox_id = ? LIMIT 1", (outbox_id,)
        ).fetchone() is not None:
            return False
        cur = conn.execute(
            "UPDATE sink_outbox SET state = 'RETRACTED', claim_token = NULL, last_error = ?, "
            "updated_at = ? WHERE outbox_id = ? AND state = ?",
            (f"cancelled: {reason}"[:500], utc_now_iso(), outbox_id, row["state"]),
        )
        return cur.rowcount == 1


def retire_routes(
    conn: sqlite3.Connection, artifact_id: str, lane: str, *, reason: str,
    keep: tuple[str, str | None] | None = None, stale: Collection[int] = (),
    owner_of: Callable[[str], str | None] | None = None, run_id: str | None = None,
) -> tuple[int, int]:
    """Cancel unsent writes and retract each retired route with a possible remote write.

    A timeout is ambiguous. Even a failed attempt can require a retract. A newer
    UPSERT must be followed by its own retract, regardless of earlier retracts.

    ``stale`` names rows behind the kept ``(sink, route)`` that were queued for another
    physical destination: they are retired like a route the artifact left. Their retract
    reuses their own payload, so it stays bound to the destination they were queued for.
    With ``owner_of`` (payload hash -> owner digest) one retract is enqueued per
    destination and owner, and only a later retract of the same owner counts as done.

    ``run_id`` (a privacy restriction made this withdrawal urgent): every ``RETRACT`` the
    call relies on, new or already queued, is recorded for that run in the same
    transaction (:data:`PRIVACY_RETRACTS`), so ``sync --run`` of it confirms the deletion.
    """
    cancelled = enqueued = 0
    latest: dict[tuple[str, str | None, str | None], tuple[int, str]] = {}
    moved = set(stale)
    targeted: list[int] = []

    def owner(payload: str) -> str | None:
        return owner_of(payload) if owner_of is not None else None

    with immediate(conn):
        for row in conn.execute(
            "SELECT outbox_id,sink_id,route_id,payload_hash,state,attempts FROM sink_outbox "
            "WHERE artifact_id=? AND op='UPSERT' ORDER BY outbox_id", (artifact_id,),
        ).fetchall():
            oid, sink_id, route, payload, state, attempts = tuple(row)
            dest = (sink_id, route)
            if (dest == keep and oid not in moved) or state == "RETRACTED":
                continue
            if state in ("PENDING", "FAILED_RETRYABLE"):
                cancelled += int(cancel_upsert(conn, oid, reason=reason))
            if state in ("IN_FLIGHT", "COMMITTED") or attempts > 0:
                mark = payload if dest == keep and owner_of is None else owner(payload)
                latest[(sink_id, route, mark)] = (oid, payload)
        for (sink_id, route, mark), (oid, payload) in latest.items():
            done = False
            for later_oid, later_payload in conn.execute(
                "SELECT outbox_id, payload_hash FROM sink_outbox WHERE artifact_id=? "
                "AND sink_id=? AND route_id IS ? AND op='RETRACT' AND outbox_id>? "
                "ORDER BY outbox_id", (artifact_id, sink_id, route, oid),
            ).fetchall():
                if (sink_id, route) == keep and owner_of is None:
                    done = later_payload == payload  # same destination, by its own payload
                else:
                    done = owner_of is None or owner(str(later_payload)) == mark
                if done:
                    targeted.append(int(later_oid))
                    break
            if done:
                continue
            item, created = enqueue(conn, sink_id, artifact_id, payload, op=OutboxOp.RETRACT,
                                    lane=lane, route_id=route)
            enqueued += int(created)
            targeted.append(item.outbox_id)
        if run_id is not None and targeted and has_object(conn, PRIVACY_RETRACTS):
            now = utc_now_iso()
            conn.executemany(
                f"INSERT OR IGNORE INTO {PRIVACY_RETRACTS} (outbox_id, run_id, created_at) "
                "VALUES (?, ?, ?)", [(oid, run_id, now) for oid in targeted])
    return cancelled, enqueued


def committed_routes(conn: sqlite3.Connection, artifact_id: str) -> list[sqlite3.Row]:
    """Latest ``COMMITTED`` UPSERT per ``(sink_id, route_id)`` (what a remote may hold)."""
    return conn.execute(
        "SELECT sink_id, route_id, payload_hash, outbox_id FROM sink_outbox WHERE outbox_id IN ("
        "SELECT MAX(outbox_id) FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "AND state = 'COMMITTED' GROUP BY sink_id, route_id) "
        "ORDER BY sink_id, COALESCE(route_id, '')",
        (artifact_id,),
    ).fetchall()


def enqueue_route_retracts(
    conn: sqlite3.Connection,
    artifact_id: str,
    lane: str,
    *,
    skip: set[tuple[str, str | None]] | frozenset[tuple[str, str | None]] = frozenset(),
) -> int:
    """One ``RETRACT`` per committed destination (reusing its exact UPSERT payload)."""
    created = 0
    for row in committed_routes(conn, artifact_id):
        if (str(row["sink_id"]), row["route_id"]) in skip:
            continue
        _item, new = enqueue(conn, str(row["sink_id"]), artifact_id, str(row["payload_hash"]),
                             op=OutboxOp.RETRACT, lane=lane, route_id=row["route_id"])
        created += int(new)
    return created


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def recover_in_flight(
    conn: sqlite3.Connection, *, now: float | None = None, stale_before: float | None = None
) -> int:
    """Demote crash-orphaned ``IN_FLIGHT`` rows so they are retried/reconciled.

    ``stale_before`` (epoch seconds) limits recovery to claims older than that
    instant, so a ``--retry`` sweep never steals a fresh, live delivery. ``None``
    keeps the legacy "every IN_FLIGHT row" behaviour. Recovery clears the claim
    token, so the orphaned worker's late completion is rejected as stale.
    """
    now = epoch_now() if now is None else now
    cutoff = None if stale_before is None else _iso(stale_before)
    with immediate(conn):
        rows = conn.execute(
            "SELECT outbox_id FROM sink_outbox WHERE state = 'IN_FLIGHT' "
            "AND (? IS NULL OR updated_at < ?) ORDER BY outbox_id",
            (cutoff, cutoff),
        ).fetchall()
        for row in rows:
            _transition(
                conn,
                int(row[0]),
                OutboxState.FAILED_RETRYABLE,
                error="recovered after interrupted delivery",
                next_attempt_at=now,
            )
    return len(rows)


def receipts(conn: sqlite3.Connection, outbox_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM sink_receipts WHERE outbox_id = ? ORDER BY receipt_id", (outbox_id,)
    )
    return [dict(row) for row in rows]


SUCCESSORS = "outbox_successors"
# Urgent privacy withdrawals (schema 014): RETRACT row -> the run whose restriction needs it.
PRIVACY_RETRACTS = "outbox_privacy_retracts"
_LIVE_UPSERT = ("PENDING", "IN_FLIGHT", "FAILED_RETRYABLE")


def privacy_urgent(conn: sqlite3.Connection, outbox_id: int) -> bool:
    """A privacy restriction made this withdrawal mandatory (never behind a replacement)."""
    return has_object(conn, PRIVACY_RETRACTS) and conn.execute(
        f"SELECT 1 FROM {PRIVACY_RETRACTS} WHERE outbox_id = ? LIMIT 1", (outbox_id,)
    ).fetchone() is not None


def decision_artifact_id(project: str, decision_id: str) -> str:
    """The artifact id compile mints for a decision (``pipeline.compile.artifact_id_for``)."""
    return "ar_" + hashlib.sha256(f"{project}\x00{decision_id}".encode()).hexdigest()[:20]


def link_successor(
    conn: sqlite3.Connection, outbox_id: int, *, run_id: str, project: str, decision_id: str,
    successor_id: str, wait: bool, fresh: bool = True,
) -> bool:
    """Record why a RETRACT exists (no-op on boards that predate schema v10).

    Mandatory over wait: a ``WAIT`` link is only created for a withdrawal this call just
    queued (``fresh``). A withdrawal that already existed unlinked was queued by a
    mandatory cause (suppression, liveness, a privacy or routing hold), so it is linked
    ``IMMEDIATE``; an existing ``WAIT`` link is escalated by an ``IMMEDIATE`` one and an
    existing ``IMMEDIATE`` link is never downgraded. Returns whether a row changed.
    """
    if not has_object(conn, SUCCESSORS):
        return False
    cur = conn.execute(
        f"INSERT OR IGNORE INTO {SUCCESSORS} (outbox_id, run_id, project_key, decision_id, "
        "successor_id, mode, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (outbox_id, run_id, project, decision_id, successor_id,
         "WAIT" if wait and fresh else "IMMEDIATE", utc_now_iso()),
    )
    if cur.rowcount == 1:
        return True
    if wait:
        return False
    return escalate_link(conn, outbox_id, decision_id=decision_id, successor_id=successor_id)


def escalate_link(
    conn: sqlite3.Connection, outbox_id: int, *, decision_id: str, successor_id: str,
) -> bool:
    """Make a queued ``WAIT`` withdrawal ``IMMEDIATE`` (mandatory over wait, never back).

    The link keeps its ``run_id`` (the run that queued the withdrawal) and now names the
    mandatory cause, so ``sync --run`` of either run carries it. A withdrawal that already
    left the queue is history and stays as it was.
    """
    if not has_object(conn, SUCCESSORS):
        return False
    cur = conn.execute(
        f"UPDATE {SUCCESSORS} SET decision_id = ?, successor_id = ?, mode = 'IMMEDIATE' "
        "WHERE outbox_id = ? AND mode = 'WAIT' AND outbox_id IN (SELECT outbox_id FROM "
        "sink_outbox WHERE op = 'RETRACT' AND state IN ('PENDING', 'FAILED_RETRYABLE', "
        "'IN_FLIGHT'))",
        (decision_id, successor_id, outbox_id),
    )
    return cur.rowcount == 1


def chain_head(conn: sqlite3.Connection, decision_id: str, *,
               memo: dict[str, str] | None = None) -> str:
    """Follow ``superseded_by`` from ``decision_id`` to the newest decision of its chain.

    No hop cap: the walk costs one lookup per decision it actually passes. ``memo`` (one
    dict per compile or sync pass) remembers where each walked decision led. A
    ``SUPERSEDED`` decision never changes its forward link, so a remembered head is only
    a shortcut that is read again and followed further when a concurrent fold has
    superseded it since. A cycle or a dangling link ends the walk at the last decision
    that could be read.
    """
    current, seen, path = decision_id, {decision_id}, []
    while True:
        jump = memo.get(current) if memo is not None else None
        if jump is not None and jump != current and jump not in seen:
            path.append(current)
            current = jump
            seen.add(current)
            continue
        row = conn.execute(
            "SELECT status, superseded_by FROM decision_records WHERE decision_id = ?",
            (current,),
        ).fetchone()
        if row is None or row[0] != "SUPERSEDED" or not row[1] or str(row[1]) in seen:
            break
        path.append(current)
        current = str(row[1])
        seen.add(current)
    if memo is not None:
        for node in path:
            memo[node] = current
    return current


def hard_withdrawn(conn: sqlite3.Connection, artifact_id: str, decision_id: str | None) -> bool:
    """An operator suppression or liveness tombstone already withdrew this copy."""
    targets = [("artifact", artifact_id)]
    if decision_id:
        targets.append(("decision", decision_id))
    for table in ("artifact_suppressions", "liveness_retractions"):
        if not has_object(conn, table):
            continue
        for kind, target in targets:
            if conn.execute(f"SELECT 1 FROM {table} WHERE target_kind = ? AND target_id = ? "
                            "LIMIT 1", (kind, target)).fetchone():
                return True
    if decision_id and has_object(conn, "evidence_suppressions") and has_object(
            conn, "decision_span_refs"):
        return conn.execute(
            "SELECT 1 FROM decision_span_refs x JOIN evidence_suppressions e "
            "ON e.conv_id = x.conv_id WHERE x.decision_id = ? AND (e.turn_start = -1 OR "
            "(x.turn_start <= e.turn_end AND x.turn_end >= e.turn_start)) LIMIT 1",
            (decision_id,),
        ).fetchone() is not None
    return False


def _latest_here(
    conn: sqlite3.Connection, artifact_id: str, item: OutboxItem,
    owner_of: Callable[[str], str | None] | None,
) -> sqlite3.Row | None:
    """Newest row of ``artifact_id`` at ``item``'s destination (same owner when known)."""
    mine = owner_of(item.payload_hash) if owner_of is not None else None
    for row in conn.execute(
        "SELECT outbox_id, op, state, payload_hash FROM sink_outbox WHERE artifact_id = ? "
        "AND sink_id = ? AND route_id IS ? ORDER BY outbox_id DESC",
        (artifact_id, item.sink_id, item.route_id),
    ):
        theirs = owner_of(str(row["payload_hash"])) if owner_of is not None else None
        if mine is None or theirs is None or mine == theirs:
            return row
    return None


def replacement_blocker(
    conn: sqlite3.Connection, item: OutboxItem, *, memo: dict[str, str] | None = None,
    owner_of: Callable[[str], str | None] | None = None,
) -> int | None:
    """The replacement ``UPSERT`` an ordinary withdrawal must wait for, else ``None``.

    The replacement is the newest live copy of the chain that is queued at the same
    destination: the chain head, or, while the head is held for quality or delivered
    elsewhere, the copy compile retained before it (walked back over the real chain,
    never past the link's own successor). With ``owner_of``, a copy queued for another
    physical destination behind the same ``(sink, route)`` counts as delivered elsewhere.
    """
    if item.op is not OutboxOp.RETRACT or not has_object(conn, SUCCESSORS):
        return None
    link = conn.execute(
        f"SELECT project_key, decision_id, successor_id, mode FROM {SUCCESSORS} "
        "WHERE outbox_id = ?", (item.outbox_id,),
    ).fetchone()
    if link is None or link["mode"] != "WAIT" or privacy_urgent(conn, item.outbox_id):
        return None
    if hard_withdrawn(conn, item.artifact_id, str(link["decision_id"])):
        return None
    project, stop = str(link["project_key"]), str(link["successor_id"])
    head = chain_head(conn, stop, memo=memo)
    if conn.execute(
        f"SELECT 1 FROM {active_source(conn)} WHERE decision_id = ? AND status = 'ACTIVE'",
        (head,),
    ).fetchone() is None:
        return None  # the replacement was itself withdrawn: never strand the retract
    current: str | None = head
    seen: set[str] = set()
    while current is not None and current not in seen:
        seen.add(current)
        successor = decision_artifact_id(project, current)
        art = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                           (successor,)).fetchone()
        if (art is not None and art[0] in ("VERIFIED", "PUBLISHED")
                and not hard_withdrawn(conn, successor, current)):
            latest = _latest_here(conn, successor, item, owner_of)
            if latest is not None and latest["op"] == OutboxOp.UPSERT.value:
                return int(latest["outbox_id"]) if latest["state"] in _LIVE_UPSERT else None
        if current == stop:
            break  # delivered elsewhere, or withdrawn from this destination
        row = conn.execute(
            "SELECT decision_id FROM decision_records WHERE superseded_by = ? "
            "AND project_key = ? LIMIT 1", (current, project),
        ).fetchone()
        current = str(row[0]) if row is not None else None
    return None


def run_scope(conn: sqlite3.Connection, run_id: str, *,
              memo: dict[str, str] | None = None) -> set[int]:
    """Outbox ids ``sync --run`` owns: the run's own artifacts and the copies it replaces.

    A withdrawal linked to a replacement belongs to the run whose supersession enqueued it
    and to every run whose decisions replaced that replacement again (multi-hop chains), so
    a scoped sync can always leave a single latest document. Unrelated work stays pending.
    Chain heads are resolved once per call (``memo``), so the cost follows the real chains.

    An urgent privacy withdrawal (:data:`PRIVACY_RETRACTS`) still queued also belongs to
    the run whose restriction required it, and always to the run that owns the copy.
    """
    own = {int(r[0]) for r in conn.execute(
        "SELECT o.outbox_id FROM sink_outbox o JOIN artifacts a ON a.artifact_id = o.artifact_id "
        "WHERE a.run_id = ?", (run_id,))}
    if has_object(conn, SUCCESSORS):
        _successor_scope(conn, run_id, own, {} if memo is None else memo)
    if has_object(conn, PRIVACY_RETRACTS):
        own.update(int(r[0]) for r in conn.execute(
            f"SELECT DISTINCT p.outbox_id FROM {PRIVACY_RETRACTS} p "
            "JOIN sink_outbox o ON o.outbox_id = p.outbox_id "
            "LEFT JOIN artifacts a ON a.artifact_id = o.artifact_id "
            "WHERE o.op = 'RETRACT' AND o.state IN ('PENDING', 'FAILED_RETRYABLE', 'IN_FLIGHT') "
            "AND (p.run_id = ? OR a.run_id = ?)", (run_id, run_id)))
    return own


def _successor_scope(conn: sqlite3.Connection, run_id: str, own: set[int],
                     memo: dict[str, str]) -> None:
    """Add the supersession withdrawals ``run_id`` owns to ``own``; drop the others'."""
    links = conn.execute(
        f"SELECT s.outbox_id, s.run_id, s.project_key, s.successor_id FROM {SUCCESSORS} s "
        "JOIN sink_outbox o ON o.outbox_id = s.outbox_id "
        "WHERE o.state IN ('PENDING', 'FAILED_RETRYABLE', 'IN_FLIGHT')"
    ).fetchall()
    run_artifacts = {str(r[0]) for r in conn.execute(
        "SELECT artifact_id FROM artifacts WHERE run_id = ?", (run_id,))}
    for oid, link_run, project, successor in links:
        oid = int(oid)
        head_aid = decision_artifact_id(str(project), chain_head(conn, str(successor),
                                                                 memo=memo))
        if link_run == run_id or head_aid in run_artifacts:
            own.add(oid)
        elif oid in own:
            own.discard(oid)  # another run's replacement withdraws this copy


__all__ = [
    "OUTBOX_TRANSITIONS",
    "PRIVACY_RETRACTS",
    "SUCCESSORS",
    "OutboxItem",
    "OutboxOp",
    "OutboxState",
    "cancel_upsert",
    "chain_head",
    "claim_item",
    "claim_next",
    "committed_routes",
    "decision_artifact_id",
    "enqueue",
    "enqueue_route_retracts",
    "escalate_link",
    "get",
    "hard_withdrawn",
    "idempotency_key",
    "link_successor",
    "mark_committed",
    "mark_failed",
    "mark_retracted",
    "privacy_urgent",
    "receipts",
    "recover_in_flight",
    "replacement_blocker",
    "retire_routes",
    "run_scope",
]
