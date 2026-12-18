"""Work packs with fenced leases, onboarding state, and the audit sampler re-exports.

The stratified false-negative audit lives in :mod:`aitopsy.board.audit` and the
fenced release / budget deferral / run-usage helpers in :mod:`aitopsy.board.leases`;
both are re-exported here so the job-queue surface stays in one import.

Leases are fenced: every claim bumps ``fence`` and derives a fresh deterministic
``lease_token = sha256(pack_id:fence:worker)[:32]``. A reclaimed lease therefore
invalidates the previous token, so a slow worker can never commit over a newer
one. Submits are idempotent on ``(lease_token, payload_hash)``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from aitopsy.board.audit import (
    record_audit,
    sample_false_negatives,
    strata_to_escalate,
    wilson_upper,
)
from aitopsy.board.connection import epoch_now, immediate, utc_now_iso
from aitopsy.board.leases import defer_unit, record_run_usage, release_lease
from aitopsy.board.ledger import transition_segment
from aitopsy.config import ONBOARDING_STATES
from aitopsy.domain.coverage import (
    TERMINAL_STATES,
    LedgerState,
    WorkLease,
    WorkUnit,
)
from aitopsy.errors import LeaseError, UsageError, VerificationError

DEFAULT_LEASE_TTL_S = 900.0
DEFAULT_MAX_ATTEMPTS = 3
_CLAIMABLE = (LedgerState.PENDING.value, LedgerState.RETRY_PENDING.value)


def _digest(*parts: object, length: int = 32) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:length]


def lease_token_for(pack_id: str, fence: int, worker: str) -> str:
    return _digest(pack_id, fence, worker)


def pack_id_for(run_id: str, kind: str, units: Iterable[WorkUnit], generation: int = 0) -> str:
    """Deterministic pack id; ``generation`` (sum of unit ledger versions) separates re-queues."""
    ordered = sorted((u.conv_id, u.segment_idx) for u in units)
    return "pk_" + _digest(run_id, kind, json.dumps(ordered), generation, length=20)


def _units(row: sqlite3.Row) -> tuple[WorkUnit, ...]:
    return tuple(WorkUnit(c, int(i)) for c, i in json.loads(row["units_json"]))


def create_pack(
    conn: sqlite3.Connection,
    run_id: str,
    kind: str,
    units: Iterable[WorkUnit],
    *,
    priority: int = 0,
) -> str:
    """Create (or return the existing identical) pack over claimable, unassigned segments."""
    unit_list = sorted(set(units), key=lambda u: (u.conv_id, u.segment_idx))
    if not unit_list:
        raise UsageError("a work pack needs at least one unit")
    now = utc_now_iso()
    with immediate(conn):
        rows = [
            conn.execute(
                "SELECT state, pack_id, version FROM segment_ledger "
                "WHERE run_id = ? AND conv_id = ? AND segment_idx = ?",
                (run_id, unit.conv_id, unit.segment_idx),
            ).fetchone()
            for unit in unit_list
        ]
        if any(row is None for row in rows):
            raise UsageError("every pack unit must exist in the frozen segment ledger")
        pack_id = pack_id_for(run_id, kind, unit_list, sum(int(r["version"]) for r in rows))
        if conn.execute("SELECT 1 FROM work_packs WHERE pack_id = ?", (pack_id,)).fetchone():
            return pack_id
        for unit, row in zip(unit_list, rows, strict=True):
            if row["state"] not in _CLAIMABLE or row["pack_id"] is not None:
                raise UsageError(f"unit {unit.unit_id} is not claimable for a new pack")
        conn.execute(
            "INSERT INTO work_packs (pack_id, run_id, kind, units_json, priority, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                pack_id,
                run_id,
                kind,
                json.dumps([[u.conv_id, u.segment_idx] for u in unit_list]),
                priority,
                now,
                now,
            ),
        )
        conn.executemany(
            "UPDATE segment_ledger SET pack_id = ? WHERE run_id = ? AND conv_id = ? "
            "AND segment_idx = ?",
            [(pack_id, run_id, u.conv_id, u.segment_idx) for u in unit_list],
        )
    return pack_id


def sweep_stale(
    conn: sqlite3.Connection,
    *,
    now: float | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    run_id: str | None = None,
) -> int:
    """Reclaim expired leases: retry the pack, or quarantine it after ``max_attempts``.

    ``run_id`` confines the sweep to one run so a scoped claim never mutates another.
    """
    now = epoch_now() if now is None else now
    reclaimed = 0
    with immediate(conn):
        stale = conn.execute(
            "SELECT * FROM work_packs WHERE state = 'LEASED' AND lease_until < ? "
            "AND (? IS NULL OR run_id = ?) ORDER BY pack_id",
            (now, run_id, run_id),
        ).fetchall()
        for row in stale:
            exhausted = int(row["attempts"]) >= max_attempts
            unit_state = LedgerState.QUARANTINED if exhausted else LedgerState.RETRY_PENDING
            for unit in _units(row):
                transition_segment(
                    conn,
                    row["run_id"],
                    unit.conv_id,
                    unit.segment_idx,
                    unit_state,
                    expected=LedgerState.LEASED,
                    reason="lease expired",
                )
            conn.execute(
                "UPDATE work_packs SET state = ?, lease_token = NULL, lease_owner = NULL, "
                "lease_until = NULL, updated_at = ? WHERE pack_id = ?",
                ("FAILED" if exhausted else "PENDING", utc_now_iso(), row["pack_id"]),
            )
            reclaimed += 1
    return reclaimed


def claim(
    conn: sqlite3.Connection,
    worker: str,
    *,
    ttl_s: float = DEFAULT_LEASE_TTL_S,
    now: float | None = None,
    run_id: str | None = None,
    kind: str | None = None,
) -> WorkLease | None:
    """Lease the highest-priority pending pack (sweeping stale leases first).

    When ``run_id`` is given both the sweep and the pick are strictly scoped to it.
    """
    if not worker:
        raise UsageError("worker id is required to claim work")
    now = epoch_now() if now is None else now
    with immediate(conn):
        sweep_stale(conn, now=now, run_id=run_id)
        sql = "SELECT * FROM work_packs WHERE state = 'PENDING'"
        params: list[Any] = []
        if run_id is not None:
            sql += " AND run_id = ?"
            params.append(run_id)
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        row = conn.execute(
            sql + " ORDER BY priority DESC, created_at, pack_id LIMIT 1", params
        ).fetchone()
        if row is None:
            return None
        fence = int(row["fence"]) + 1
        token = lease_token_for(row["pack_id"], fence, worker)
        until = now + ttl_s
        conn.execute(
            "UPDATE work_packs SET state = 'LEASED', fence = ?, lease_token = ?, lease_owner = ?, "
            "lease_until = ?, attempts = attempts + 1, updated_at = ? WHERE pack_id = ?",
            (fence, token, worker, until, utc_now_iso(), row["pack_id"]),
        )
        units = _units(row)
        for unit in units:
            transition_segment(
                conn,
                row["run_id"],
                unit.conv_id,
                unit.segment_idx,
                LedgerState.LEASED,
                pack_id=row["pack_id"],
            )
    return WorkLease(row["pack_id"], token, worker, fence, until, units)


@dataclass(frozen=True, slots=True)
class SubmitResult:
    pack_id: str
    duplicate: bool
    units: int


def submit(
    conn: sqlite3.Connection,
    lease_token: str,
    dispositions: Mapping[tuple[str, int], LedgerState],
    *,
    payload_hash: str,
    now: float | None = None,
) -> SubmitResult:
    """Commit terminal dispositions for a leased pack (idempotent per payload hash)."""
    now = epoch_now() if now is None else now
    with immediate(conn):
        row = conn.execute(
            "SELECT * FROM work_packs WHERE lease_token = ?", (lease_token,)
        ).fetchone()
        if row is None:
            raise LeaseError("unknown or superseded lease token", details={"lease": lease_token})
        units = _units(row)
        if row["state"] == "DONE":
            if row["submit_hash"] == payload_hash:
                return SubmitResult(row["pack_id"], True, len(units))
            raise LeaseError("lease already submitted with a different payload")
        if row["state"] != "LEASED" or float(row["lease_until"]) < now:
            raise LeaseError(
                "lease has expired; re-claim the work", details={"pack": row["pack_id"]}
            )
        expected = {(u.conv_id, u.segment_idx) for u in units}
        given = set(dispositions)
        if expected != given:
            raise VerificationError(
                "manifest bijection (I2) failed: dispositions must match leased units 1:1",
                details={
                    "missing": sorted(f"{c}/{i}" for c, i in expected - given),
                    "unexpected": sorted(f"{c}/{i}" for c, i in given - expected),
                },
            )
        for (conv_id, idx), state in sorted(dispositions.items()):
            if state not in TERMINAL_STATES:
                raise VerificationError(f"disposition for {conv_id}/{idx} must be terminal")
            transition_segment(
                conn,
                row["run_id"],
                conv_id,
                idx,
                state,
                expected=LedgerState.LEASED,
                pack_id=row["pack_id"],
            )
        conn.execute(
            "UPDATE work_packs SET state = 'DONE', submit_hash = ?, lease_until = NULL, "
            "updated_at = ? WHERE pack_id = ?",
            (payload_hash, utc_now_iso(), row["pack_id"]),
        )
    return SubmitResult(row["pack_id"], False, len(units))


# -- onboarding state machine persistence (S0..S10) ---------------------------------
def onboarding_get(conn: sqlite3.Connection, *, initial: str = "S0_BOOTSTRAP") -> dict[str, Any]:
    if initial not in ONBOARDING_STATES:
        raise UsageError(f"unknown onboarding state {initial}")
    with immediate(conn):
        conn.execute(
            "INSERT OR IGNORE INTO onboarding_state (id, state, updated_at) VALUES (1, ?, ?)",
            (initial, utc_now_iso()),
        )
        row = conn.execute("SELECT * FROM onboarding_state WHERE id = 1").fetchone()
    return {
        "state": row["state"],
        "index": ONBOARDING_STATES.index(row["state"]),
        "answers": json.loads(row["answers_json"]),
        "history": json.loads(row["history_json"]),
        "updated_at": row["updated_at"],
    }


def onboarding_set_state(conn: sqlite3.Connection, state: str, *, note: str | None = None) -> dict:
    if state not in ONBOARDING_STATES:
        raise UsageError(
            f"unknown onboarding state {state}", details={"allowed": ONBOARDING_STATES}
        )
    with immediate(conn):
        current = onboarding_get(conn)
        history = [
            *current["history"],
            {"from": current["state"], "to": state, "note": note, "at": utc_now_iso()},
        ]
        conn.execute(
            "UPDATE onboarding_state SET state = ?, history_json = ?, updated_at = ? WHERE id = 1",
            (state, json.dumps(history, sort_keys=True), utc_now_iso()),
        )
    return onboarding_get(conn)


def onboarding_record_answer(conn: sqlite3.Connection, question_id: str, value: Any) -> dict:
    if not question_id:
        raise UsageError("question_id is required")
    with immediate(conn):
        answers = onboarding_get(conn)["answers"]
        answers[question_id] = value
        conn.execute(
            "UPDATE onboarding_state SET answers_json = ?, updated_at = ? WHERE id = 1",
            (json.dumps(answers, sort_keys=True), utc_now_iso()),
        )
    return onboarding_get(conn)


__all__ = [
    "DEFAULT_LEASE_TTL_S",
    "DEFAULT_MAX_ATTEMPTS",
    "SubmitResult",
    "claim",
    "create_pack",
    "defer_unit",
    "lease_token_for",
    "onboarding_get",
    "onboarding_record_answer",
    "onboarding_set_state",
    "pack_id_for",
    "record_audit",
    "record_run_usage",
    "release_lease",
    "sample_false_negatives",
    "strata_to_escalate",
    "submit",
    "sweep_stale",
    "wilson_upper",
]
