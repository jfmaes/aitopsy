"""Fenced lease release, visible budget/lane deferral, and metered run usage.

Re-exported by :mod:`aitopsy.board.jobs`. Every mutation is compare-and-swap under
``BEGIN IMMEDIATE`` so a stale worker (superseded ``lease_token``/``fence``) can never
release or defer work that a newer lease now owns.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.ledger import transition_segment
from aitopsy.domain.coverage import LedgerState, WorkUnit
from aitopsy.errors import UsageError

_CLAIMABLE = (LedgerState.PENDING.value, LedgerState.RETRY_PENDING.value)


def _units(row: sqlite3.Row) -> tuple[WorkUnit, ...]:
    return tuple(WorkUnit(c, int(i)) for c, i in json.loads(row["units_json"]))


_RELEASE_TARGETS = frozenset(
    {
        LedgerState.RETRY_PENDING,
        LedgerState.PENDING,
        LedgerState.QUARANTINED,
        LedgerState.EXCLUDED_USER,
        LedgerState.EXCLUDED_PRIVATE_DEFERRED,
        LedgerState.EXCLUDED_BUDGET_DEFERRED,
    }
)
_DEFER_TARGETS = frozenset(
    {LedgerState.EXCLUDED_BUDGET_DEFERRED, LedgerState.EXCLUDED_PRIVATE_DEFERRED}
)


def release_lease(
    conn: sqlite3.Connection,
    pack_id: str,
    *,
    lease_token: str,
    fence: int | None = None,
    target_state: LedgerState = LedgerState.RETRY_PENDING,
    reason: str | None = None,
) -> bool:
    """Give a held lease back (compare-and-swap on token and optional fence).

    ``RETRY_PENDING`` re-queues the same pack; any other target retires the pack
    (``FAILED``) and moves its units to ``target_state``. Returns ``False`` when the
    token/fence no longer owns the pack (a stale worker), never clobbering a newer lease.
    """
    if target_state not in _RELEASE_TARGETS:
        raise UsageError(f"cannot release a lease to {target_state}")
    with immediate(conn):
        row = conn.execute(
            "SELECT * FROM work_packs WHERE pack_id = ? AND state = 'LEASED' AND lease_token = ? "
            "AND (? IS NULL OR fence = ?)",
            (pack_id, lease_token, fence, fence),
        ).fetchone()
        if row is None:
            return False
        for unit in _units(row):
            transition_segment(
                conn,
                row["run_id"],
                unit.conv_id,
                unit.segment_idx,
                target_state,
                expected=LedgerState.LEASED,
                reason=reason,
            )
        requeue = target_state is LedgerState.RETRY_PENDING
        conn.execute(
            "UPDATE work_packs SET state = ?, lease_token = NULL, lease_owner = NULL, "
            "lease_until = NULL, updated_at = ? WHERE pack_id = ?",
            ("PENDING" if requeue else "FAILED", utc_now_iso(), pack_id),
        )
    return True


def defer_unit(
    conn: sqlite3.Connection,
    run_id: str,
    conv_id: str,
    segment_idx: int,
    *,
    state: LedgerState = LedgerState.EXCLUDED_BUDGET_DEFERRED,
    reason: str | None = None,
) -> bool:
    """Visibly defer one unleased unit (budget/lane); ``False`` if it is not claimable.

    A still-``PENDING`` pack holding the unit is retired and its sibling units are
    unbound so they can be re-packed; leased units must go through :func:`release_lease`.
    """
    if state not in _DEFER_TARGETS:
        raise UsageError(f"{state} is not a deferral state")
    with immediate(conn):
        seg = conn.execute(
            "SELECT state, pack_id FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
            "AND segment_idx = ?",
            (run_id, conv_id, segment_idx),
        ).fetchone()
        if seg is None:
            raise UsageError(f"unknown segment {conv_id}/{segment_idx} in run {run_id}")
        if seg["state"] not in _CLAIMABLE:
            return False
        if seg["pack_id"] is not None:
            pack = conn.execute(
                "SELECT state FROM work_packs WHERE pack_id = ?", (seg["pack_id"],)
            ).fetchone()
            if pack is not None and pack["state"] == "LEASED":
                return False
            conn.execute(
                "UPDATE work_packs SET state = 'FAILED', updated_at = ? "
                "WHERE pack_id = ? AND state = 'PENDING'",
                (utc_now_iso(), seg["pack_id"]),
            )
            conn.execute(
                "UPDATE segment_ledger SET pack_id = NULL WHERE run_id = ? AND pack_id = ? "
                f"AND state IN ({', '.join('?' * len(_CLAIMABLE))})",
                (run_id, seg["pack_id"], *_CLAIMABLE),
            )
        transition_segment(conn, run_id, conv_id, segment_idx, state, reason=reason or "deferred")
    return True


def record_run_usage(
    conn: sqlite3.Connection, run_id: str, *, tokens: int, cost_usd: float
) -> dict[str, Any]:
    """Accumulate metered spend on ``runs``; returns the new totals."""
    if tokens < 0 or cost_usd < 0:
        raise UsageError("run usage increments must be non-negative")
    with immediate(conn):
        cur = conn.execute(
            "UPDATE runs SET tokens_spent = tokens_spent + ?, "
            "cost_spent_usd = cost_spent_usd + ? WHERE run_id = ?",
            (int(tokens), float(cost_usd), run_id),
        )
        if cur.rowcount != 1:
            raise UsageError(f"unknown run {run_id}")
        row = conn.execute(
            "SELECT tokens_spent, cost_spent_usd FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    return {"run_id": run_id, "tokens_spent": int(row[0]), "cost_spent_usd": float(row[1])}


__all__ = ["defer_unit", "record_run_usage", "release_lease"]
