"""Remote half of outbox delivery: remote ops, receipt commits, ordering and PRIVATE gates.

Split out of :mod:`aitopsy.sinks.sync_engine` (which re-exports these names, so its
``_remote_op`` monkeypatch seam is unchanged).

* :func:`claim_ordered` claims an item and, for a ``RETRACT``, first checks -- in the
  same writer transaction -- that no earlier ``UPSERT`` of the same delivery key
  ``(sink_id, artifact_id, route_id)`` is still live ``IN_FLIGHT`` (claimed by another
  worker or process). Such a retract waits (is skipped) so it can never overtake the
  write it is meant to undo. An ordinary replacement's withdrawal also waits while the
  replacement's own ``UPSERT`` to the same destination is unsent, failed or in flight
  (:func:`aitopsy.board.outbox.replacement_blocker`), so a failed replacement never
  removes the only previous copy; mandatory withdrawals never wait. A write about to send
  content passes ``current``, asked in that same writer transaction just before the claim:
  ``False`` (the state its delivery review judged is no longer the stores' state) leaves
  it unclaimed with the reason ``store_changed``, for the caller to judge again.
* :func:`private_gate` refuses a ``PRIVATE`` upsert when no ``private_backend`` is
  configured unless :func:`~aitopsy.sinks.private_delivery.can_deliver_private`
  proves the destination is the eligible built-in local SQLite sink.
* :func:`hydrate_from_receipts` seeds a sink's local delivery index (sinks exposing
  ``hydrate_index``) from the newest committed ``sink_receipts.remote_id`` of the same
  delivery, on the main thread before any worker runs the remote op, so a lost or
  foreign index can never make a retract silently report ``absent``.

Destination ownership (:mod:`aitopsy.sinks.ownership`): callers that know payload owners
pass ``same_owner``/``owner_of`` so receipts, earlier commits and replacements queued for
another physical store behind the same ``(sink, route)`` are never mistaken for this
destination's: a confirmed withdrawal only settles the earlier writes of its own store.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Callable
from typing import Any

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, LeaseError, PolicyBlockedError, SinkError
from aitopsy.paths import AppPaths
from aitopsy.policy.airlock import sanitize_payload
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import lane_of
from aitopsy.sinks.envelope import envelope_label
from aitopsy.sinks.private_delivery import can_deliver_private
from aitopsy.sinks.registry import document_hash
from aitopsy.sinks.routing import SinkRoute, effective_label


def scrub(message: str) -> str:
    return sanitize(message[:2000]).text[:500]


def _error(exc: AitopsyError) -> dict[str, Any]:
    return sanitize_payload(exc.to_dict())


def _fail(conn: sqlite3.Connection, oid: int, message: str, now: float, token: str | None) -> None:
    # A LeaseError means the claim was recovered/re-claimed: the newer owner records it.
    with contextlib.suppress(LeaseError):
        outbox.mark_failed(conn, oid, scrub(message), now=now, claim_token=token)


def _remote_op(
    route: SinkRoute, key: str, env: dict[str, Any], upsert: bool,
) -> tuple[str, Any]:
    try:
        if upsert:
            chash = document_hash(env)
            reconcile = getattr(route.sink, "reconcile_upsert", None)
            if callable(reconcile):
                route.check(env)
                existing = reconcile(key, chash)  # includes the sink's live readback
            else:
                existing = route.lookup(key, env)
                if (existing is not None and existing.content_hash == chash
                        and not route.verify([key], env).ok):
                    existing = None
            if existing is not None and existing.content_hash == chash:
                return "reconciled", {"remote_id": existing.remote_id, "chash": chash}
            rec = route.upsert(key, env, label=envelope_label(env))
            if rec.status is ReceiptStatus.REJECTED:
                return "rejected", {"detail": sanitize_payload(rec.detail)}
            check = route.verify([key], env)
            if not check.ok:
                msg = (
                    f"verify failed: missing={len(check.missing)} "
                    f"mismatched={len(check.mismatched)}"
                )
                return "verify_failed", {"message": msg}
            async_ack = ReceiptStatus.ACCEPTED_ASYNC
            status = rec.status if rec.status is async_ack else ReceiptStatus.COMMITTED
            return "committed", {
                "remote_id": rec.remote_id,
                "content_hash": rec.content_hash or chash,
                "detail": {**rec.detail, "delivery_key": key, "version": env.get("version")},
                "status": status,
            }
        rec = route.retract(key)
        check = route.verify([key])
        if key not in check.missing:
            return "verify_failed", {"message": "retract not confirmed by verify"}
        return "retracted", {
            "remote_id": rec.remote_id,
            "detail": {**rec.detail, "delivery_key": key},
        }
    except sqlite3.OperationalError as exc:
        # A read-only sink can refuse several writes in one sync. Record
        # each failed delivery, including urgent withdrawals, for retry.
        # Board errors occur outside this function and still propagate.
        if getattr(exc, "sqlite_errorname", "").startswith("SQLITE_READONLY"):
            return "exc", SinkError("SQLite destination is read-only")
        return "exc", exc
    except Exception as exc:
        return "exc", exc


def _commit_remote(
    conn: sqlite3.Connection,
    base: dict[str, Any],
    item: outbox.OutboxItem,
    key: str,
    env: dict[str, Any],
    outcome: tuple[str, Any],
    now: float,
    *,
    same_owner: Callable[[str, str], bool] | None = None,
) -> dict[str, Any]:
    token = item.claim_token
    kind, data = outcome
    try:
        if kind == "exc":
            raise data
        if kind == "reconciled":
            outbox.mark_committed(
                conn, item.outbox_id, remote_id=data["remote_id"], content_hash=data["chash"],
                detail={"delivery_key": key, "reconciled": True, "version": env.get("version")},
                claim_token=token,
            )
            return {**base, "outcome": "reconciled", "remote_id": data["remote_id"]}
        if kind == "rejected":
            _fail(conn, item.outbox_id, "rejected: " + json.dumps(data["detail"], sort_keys=True),
                  now, token)
            return {**base, "outcome": "failed", "error": {"code": "sink_rejected", **data}}
        if kind == "verify_failed":
            _fail(conn, item.outbox_id, data["message"], now, token)
            return {**base, "outcome": "failed", "error": {"code": "verify_failed"}}
        if kind == "committed":
            status = data["status"]
            outbox.mark_committed(
                conn, item.outbox_id, remote_id=data["remote_id"],
                content_hash=data["content_hash"], detail=data["detail"],
                status=status, claim_token=token,
            )
            return {**base, "outcome": "committed", "remote_id": data["remote_id"],
                    "status": status.value}
        with immediate(conn):
            outbox.mark_committed(
                conn, item.outbox_id, remote_id=data["remote_id"], detail=data["detail"],
                status=ReceiptStatus.RETRACTED, claim_token=token,
            )
            prior = [row for row in conn.execute(
                "SELECT outbox_id, payload_hash FROM sink_outbox WHERE sink_id = ? "
                "AND artifact_id = ? AND route_id IS ? AND op='UPSERT' AND state='COMMITTED' "
                "AND outbox_id<? ORDER BY outbox_id",
                (item.sink_id, item.artifact_id, item.route_id, item.outbox_id),
            ).fetchall() if same_owner is None or same_owner(item.payload_hash, str(row[1]))]
            for row in prior:
                outbox.mark_retracted(conn, int(row[0]), detail={"by_outbox_id": item.outbox_id})
        return {**base, "outcome": "retracted", "superseded": len(prior)}
    except LeaseError as exc:
        return {**base, "outcome": "skipped", "reason": "stale_claim", "error": _error(exc)}
    except PolicyBlockedError as exc:
        _fail(conn, item.outbox_id, f"{exc.code}: {exc.message}", now, token)
        return {**base, "outcome": "blocked", "error": _error(exc)}
    except AitopsyError as exc:
        _fail(conn, item.outbox_id, f"{exc.code}: {exc.message}", now, token)
        return {**base, "outcome": "failed", "error": _error(exc)}
    except (TimeoutError, OSError) as exc:
        _fail(conn, item.outbox_id, f"transport: {type(exc).__name__}: {exc}", now, token)
        return {**base, "outcome": "failed", "error": {"code": "transport_error"}}
    except Exception as exc:
        _fail(conn, item.outbox_id, f"internal: {type(exc).__name__}", now, token)
        raise


def hydrate_from_receipts(
    conn: sqlite3.Connection, sink: Any, item: outbox.OutboxItem, key: str, *,
    same_owner: Callable[[str, str], bool] | None = None,
) -> bool:
    """Seed ``sink``'s index for ``key`` from the newest committed receipt (if missing).

    With ``same_owner`` only receipts of writes queued for the item's own store count.
    """
    hydrate = getattr(sink, "hydrate_index", None)
    if not callable(hydrate):
        return False
    row = next((r for r in conn.execute(
        "SELECT r.remote_id, r.content_hash, o.payload_hash FROM sink_receipts r "
        "JOIN sink_outbox o ON o.outbox_id = r.outbox_id "
        "WHERE o.sink_id = ? AND o.artifact_id = ? AND o.route_id IS ? AND o.op = 'UPSERT' "
        "AND r.status IN ('COMMITTED', 'ACCEPTED_ASYNC') AND r.remote_id IS NOT NULL "
        "ORDER BY r.receipt_id DESC",
        (item.sink_id, item.artifact_id, item.route_id),
    ) if same_owner is None or same_owner(item.payload_hash, str(r[2]))), None)
    if row is None:
        return False
    try:
        return bool(hydrate(key, str(row[0]), row[1]))
    except (AitopsyError, ValueError, OSError):
        return False


AWAITING_REPLACEMENT = "awaiting_replacement"
ORDERED_BEHIND = "ordered_behind_in_flight"
STORE_CHANGED = "store_changed"


def claim_ordered(
    conn: sqlite3.Connection, item: outbox.OutboxItem, *, now: float, force: bool
) -> tuple[outbox.OutboxItem | None, int | None]:
    """``(claimed, None)``, or ``(None, blocker_outbox_id)`` for a retract behind a write."""
    claimed, blocker, _reason = claim_ordered_reason(conn, item, now=now, force=force)
    return claimed, blocker


def claim_ordered_reason(
    conn: sqlite3.Connection, item: outbox.OutboxItem, *, now: float, force: bool,
    memo: dict[str, str] | None = None, owner_of: Callable[[str], str | None] | None = None,
    current: Callable[[], bool] | None = None,
) -> tuple[outbox.OutboxItem | None, int | None, str | None]:
    """:func:`claim_ordered` plus the reason a retract has to wait.

    ``memo`` shares resolved supersession chains across one sync pass and ``owner_of``
    lets a replacement queued for another store count as delivered elsewhere. ``current``
    runs while this transaction holds the writer lock, so no other connection can commit
    between its answer and the claim: ``False`` claims nothing and returns the reason
    :data:`STORE_CHANGED`.
    """
    with immediate(conn):
        if item.op is outbox.OutboxOp.RETRACT:
            row = conn.execute(
                "SELECT outbox_id FROM sink_outbox WHERE sink_id = ? AND artifact_id = ? "
                "AND route_id IS ? AND outbox_id < ? AND op = 'UPSERT' AND state = 'IN_FLIGHT' "
                "ORDER BY outbox_id LIMIT 1",
                (item.sink_id, item.artifact_id, item.route_id, item.outbox_id),
            ).fetchone()
            if row is not None:
                return None, int(row[0]), ORDERED_BEHIND
            waiting = outbox.replacement_blocker(conn, item, memo=memo, owner_of=owner_of)
            if waiting is not None:
                return None, waiting, AWAITING_REPLACEMENT
        if current is not None and not current():
            return None, None, STORE_CHANGED
        return outbox.claim_item(conn, item.outbox_id, now=now, force=force), None, None


def private_gate(
    config: AitopsyConfig, paths: AppPaths, item: outbox.OutboxItem, env: dict[str, Any]
) -> PolicyBlockedError | None:
    """A ``PolicyBlockedError`` when a PRIVATE upsert has no eligible destination."""
    if config.privacy.private_backend:
        return None
    lane = effective_label(env, config.privacy).lane
    if lane is not PrivacyLane.PRIVATE and lane_of(item.lane) is not PrivacyLane.PRIVATE:
        return None
    if can_deliver_private(config, paths, sink_id=item.sink_id, route_id=item.route_id,
                           document=env):
        return None
    return PolicyBlockedError(
        "private-lane delivery needs privacy.private_backend or an eligible local SQLite sink",
        details={"rule": "private.backend_required", "sink_id": item.sink_id,
                 "route_id": item.route_id},
    )


__all__ = [
    "AWAITING_REPLACEMENT",
    "ORDERED_BEHIND",
    "STORE_CHANGED",
    "claim_ordered",
    "claim_ordered_reason",
    "hydrate_from_receipts",
    "private_gate",
    "scrub",
]
