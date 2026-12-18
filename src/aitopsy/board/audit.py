"""Stratified false-negative audit (invariant I5) over ``MAPPED_NO_SIGNAL`` segments.

A deterministic, seed-stable sample of ``ceil(rate * n)`` (at least one) segment per
stratum (store x length bucket) is re-audited by a higher-tier model. A confirmed
miss re-queues the segment; strata whose Wilson upper miss bound exceeds the
threshold are escalated one capability tier.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.ledger import transition_segment
from aitopsy.domain.coverage import AuditSample, AuditState, LedgerState
from aitopsy.errors import UsageError


def _digest(*parts: object, length: int = 32) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:length]


def _length_bucket(turns: int) -> str:
    return "short" if turns <= 20 else "medium" if turns <= 100 else "long"


def sample_false_negatives(
    conn: sqlite3.Connection, run_id: str, *, rate: float = 0.05, seed: str = "0"
) -> list[AuditSample]:
    """Deterministically sample ``ceil(rate*n)`` (>= 1) NO_SIGNAL segments per stratum."""
    if not 0.0 < rate <= 1.0:
        raise UsageError("audit rate must be within (0, 1]")
    rows = conn.execute(
        "SELECT s.conv_id, s.segment_idx, cv.store_id, cl.turn_count FROM segment_ledger s "
        "JOIN chat_ledger cl ON cl.run_id = s.run_id AND cl.conv_id = s.conv_id "
        "JOIN conversations cv ON cv.conv_id = s.conv_id "
        "WHERE s.run_id = ? AND s.state = 'MAPPED_NO_SIGNAL'",
        (run_id,),
    ).fetchall()
    strata: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for row in rows:
        strata[f"{row['store_id']}|{_length_bucket(int(row['turn_count']))}"].append(
            (row["conv_id"], int(row["segment_idx"]))
        )
    samples: list[AuditSample] = []
    now = utc_now_iso()
    with immediate(conn):
        for stratum in sorted(strata):
            members = sorted(strata[stratum], key=lambda u: _digest(seed, u[0], u[1], length=64))
            for conv_id, idx in members[: max(1, math.ceil(rate * len(members)))]:
                audit_id = "au_" + _digest(run_id, conv_id, idx, length=20)
                conn.execute(
                    "INSERT OR IGNORE INTO false_neg_audit (audit_id, run_id, conv_id, "
                    "segment_idx, stratum, seed, sampled_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (audit_id, run_id, conv_id, idx, stratum, seed, now),
                )
                samples.append(AuditSample(audit_id, run_id, conv_id, idx, stratum))
    return samples


def record_audit(
    conn: sqlite3.Connection,
    audit_id: str,
    *,
    missed: bool,
    auditor: str,
    result: dict | None = None,
) -> AuditState:
    """Record an audit verdict; a miss re-queues the segment for a higher-tier pass."""
    state = AuditState.AUDITED_MISS if missed else AuditState.AUDITED_CLEAN
    with immediate(conn):
        row = conn.execute(
            "SELECT * FROM false_neg_audit WHERE audit_id = ?", (audit_id,)
        ).fetchone()
        if row is None:
            raise UsageError(f"unknown audit sample {audit_id}")
        if row["state"] != AuditState.SAMPLED.value:
            return AuditState(row["state"])
        conn.execute(
            "UPDATE false_neg_audit SET state = ?, auditor = ?, result_json = ?, audited_at = ? "
            "WHERE audit_id = ?",
            (
                state.value,
                auditor,
                json.dumps(result or {}, sort_keys=True),
                utc_now_iso(),
                audit_id,
            ),
        )
        if missed:
            transition_segment(
                conn,
                row["run_id"],
                row["conv_id"],
                int(row["segment_idx"]),
                LedgerState.PENDING,
                expected=LedgerState.MAPPED_NO_SIGNAL,
                reason="false-negative audit miss",
            )
    return state


def wilson_upper(misses: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 1.0
    p = misses / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / denom)


def strata_to_escalate(
    conn: sqlite3.Connection, run_id: str, *, threshold: float = 0.10
) -> dict[str, float]:
    """Strata whose Wilson upper miss bound exceeds ``threshold`` (re-queue one tier up)."""
    rows = conn.execute(
        "SELECT stratum, SUM(state = 'AUDITED_MISS'), SUM(state <> 'SAMPLED') "
        "FROM false_neg_audit WHERE run_id = ? GROUP BY stratum ORDER BY stratum",
        (run_id,),
    )
    out: dict[str, float] = {}
    for stratum, misses, audited in rows:
        if audited and int(misses) > 0:
            bound = wilson_upper(int(misses), int(audited))
            if bound > threshold:
                out[str(stratum)] = bound
    return out


__all__ = ["record_audit", "sample_false_negatives", "strata_to_escalate", "wilson_upper"]
