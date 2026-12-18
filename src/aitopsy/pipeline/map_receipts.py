"""Bounded Map submit receipts and omission ledgers (board migration ``012``).

Writers run inside the transaction that commits (or releases) one submission attempt,
so a receipt exists exactly when its ledger change does. They store codes, counts and
opaque ids only: never claim, quote, prompt, worker message or transcript text.

Readers are read-only, never migrate, and work on boards created before ``012``: they
then report ``available: false`` instead of guessing.

Outcomes per unit and attempt (``map_unit_receipts.outcome``):

* ``COMMITTED`` -- the unit was dispositioned (``MAPPED_SIGNAL`` / ``MAPPED_NO_SIGNAL``);
  its pruned sibling candidates, if any, are in ``map_candidate_omissions``.
* ``RESLICED`` -- committed candidates and re-queued its final third (lazy tail).
* ``RETRY`` / ``QUARANTINED`` -- the unit failed a structural, schema, tail-receipt or
  mandatory check (or no candidate survived) and keeps the retry contract; ``checks``
  lists the failing check codes.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from aitopsy.board.connection import utc_now_iso
from aitopsy.pipeline.map_view import TURN_OMISSION_REASONS, render_omissions
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import CANDIDATE_CHECKS, Validation

RECEIPT_TABLES = ("map_unit_receipts", "map_candidate_omissions", "map_turn_omissions")
OUTCOMES = ("COMMITTED", "RESLICED", "RETRY", "QUARANTINED")
_MAX_CHECKS = 256
_CHECKS = CANDIDATE_CHECKS | {
    "C1_bijection", "C2_tail_receipt", "C5_lazy_tail", "C6_gist", "C7_episodes",
}


def _attempt(row: Mapping[str, Any] | sqlite3.Row) -> int:
    try:
        return max(0, int(row["attempts"] or 0))
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def _checks(result: Validation, unit: str) -> str:
    codes = sorted({str(v["check"]) for v in result.violations
                    if v.get("unit") in (unit, None) and str(v.get("check", "")).startswith("C")})
    return ",".join(codes)[:_MAX_CHECKS]


def _receipt(
    conn: sqlite3.Connection, row: Any, view: UnitView, *, outcome: str, state: str,
    submitted: int, accepted: int, pruned: int, checks: str, now: str,
) -> dict[str, Any]:
    seen = render_omissions(view)
    conn.execute(
        "INSERT OR IGNORE INTO map_unit_receipts (run_id, pack_id, attempt, conv_id, "
        "segment_idx, outcome, ledger_state, reader, render_version, submitted, accepted, "
        "pruned, withheld_turns, hidden_turns, elided_turns, elided_chars, incomplete_turns, "
        "checks, recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (row["run_id"], row["pack_id"], _attempt(row), view.conv_id, view.segment_idx,
         outcome, state[:32], seen["reader"], seen["render_version"], max(0, submitted),
         max(0, accepted), max(0, pruned), seen["withheld_turns"], seen["hidden_turns"],
         seen["elided_turns"], seen["elided_chars"], seen["incomplete_turns"], checks, now),
    )
    return seen


def record_committed(
    conn: sqlite3.Connection, row: Any, views: Sequence[UnitView], result: Validation,
    states: Mapping[str, str], resliced: Iterable[str] = (),
) -> dict[str, Any]:
    """Receipts, pruned-candidate and per-turn omission rows for committed units.

    Call inside the commit transaction. Returns a bounded summary for the submit reply.
    """
    now = utc_now_iso()
    attempt = _attempt(row)
    resliced_units = set(resliced)
    pruned_out: list[dict[str, Any]] = []
    for view in views:
        unit = view.unit_id
        decision = result.decisions.get(unit)
        if unit not in states or decision is None:
            continue
        omitted = [o for o in result.omissions if o.unit == unit]
        accepted = len(decision.candidates)
        submitted = result.submitted.get(unit, accepted + len(omitted))
        seen = _receipt(
            conn, row, view, outcome="RESLICED" if unit in resliced_units else "COMMITTED",
            state=str(states[unit]), submitted=submitted, accepted=accepted,
            pruned=len(omitted), checks="", now=now,
        )
        for o in omitted:
            if o.check not in CANDIDATE_CHECKS:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO map_candidate_omissions (run_id, pack_id, attempt, "
                "conv_id, segment_idx, candidate_index, check_code, reason, kind, quote_turn, "
                "evidence_ref, recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (row["run_id"], row["pack_id"], attempt, view.conv_id, view.segment_idx,
                 o.index, o.check, o.reason, o.kind, o.quote_turn, o.evidence_ref, now),
            )
            pruned_out.append({"unit": unit, "candidate_index": o.index, "check": o.check,
                               "reason": o.reason})
        for turn, reason, chars in seen["turns"]:
            if reason in TURN_OMISSION_REASONS:
                conn.execute(
                    "INSERT OR IGNORE INTO map_turn_omissions (run_id, pack_id, attempt, "
                    "conv_id, segment_idx, turn_index, reason, chars, recorded_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (row["run_id"], row["pack_id"], attempt, view.conv_id, view.segment_idx,
                     int(turn), reason, max(0, int(chars)), now),
                )
    return {"pruned_count": len(pruned_out), "pruned": pruned_out}


def record_retry(
    conn: sqlite3.Connection, row: Any, views: Sequence[UnitView], result: Validation,
    states: Mapping[str, str],
) -> None:
    """``RETRY`` / ``QUARANTINED`` receipts for units released by a failed attempt."""
    now = utc_now_iso()
    for view in views:
        state = states.get(view.unit_id)
        if state is None:
            continue
        outcome = "QUARANTINED" if state == "QUARANTINED" else "RETRY"
        _receipt(conn, row, view, outcome=outcome, state=state,
                 submitted=result.submitted.get(view.unit_id, 0), accepted=0, pruned=0,
                 checks=_checks(result, view.unit_id), now=now)


# -- read-only API ------------------------------------------------------------------------
def has_receipts(conn: sqlite3.Connection) -> bool:
    """True when the board carries migration ``012`` (never creates anything)."""
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?, ?)",
        RECEIPT_TABLES)}
    return names == set(RECEIPT_TABLES)


def retry_checks(
    conn: sqlite3.Connection, row: sqlite3.Row, views: Sequence[UnitView],
) -> dict[str, list[str]]:
    """Only known checks from this unit's preceding failed attempt, including split packs."""
    previous = _attempt(row) - 1
    if previous < 1 or not has_receipts(conn):
        return {}
    out = {}
    for view in views:
        if view.withheld:
            continue
        receipt = conn.execute(
            "SELECT r.checks, r.reader FROM map_unit_receipts r JOIN work_packs p "
            "ON p.pack_id=r.pack_id AND p.run_id=r.run_id WHERE r.run_id=? AND r.conv_id=? "
            "AND r.segment_idx=? AND p.kind=? AND r.outcome='RETRY' AND r.attempt=? "
            "ORDER BY r.recorded_at DESC, r.pack_id DESC LIMIT 1",
            (row["run_id"], view.conv_id, view.segment_idx, row["kind"], previous),
        ).fetchone()
        if receipt and receipt[1] == ("private" if view.private_reader else "ordinary"):
            codes = sorted(_CHECKS.intersection(receipt[0].split(",")))
            if codes:
                out[view.unit_id] = codes
    return out


def omission_summary(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    """Aggregate, text-free counts of what Map dropped or did not show for ``run_id``.

    ``units`` counts receipt rows by outcome (one per unit and attempt); ``candidates``
    sums the committed units' submitted / accepted / pruned candidates; ``pruned_by_check``
    and ``pruned_by_reason`` break the pruned ones down; ``turns`` counts per-turn
    omissions of committed units by reason. Counts are reproducible from the board.
    """
    if not has_receipts(conn):
        return {"run_id": run_id, "available": False}
    units = Counter({str(o): int(n) for o, n in conn.execute(
        "SELECT outcome, COUNT(*) FROM map_unit_receipts WHERE run_id = ? GROUP BY outcome",
        (run_id,))})
    sums = conn.execute(
        "SELECT COALESCE(SUM(submitted), 0), COALESCE(SUM(accepted), 0), "
        "COALESCE(SUM(pruned), 0), COALESCE(SUM(withheld_turns), 0), "
        "COALESCE(SUM(elided_chars), 0) FROM map_unit_receipts WHERE run_id = ? "
        "AND outcome IN ('COMMITTED', 'RESLICED')", (run_id,)).fetchone()
    readers = Counter({str(r): int(n) for r, n in conn.execute(
        "SELECT reader, COUNT(*) FROM map_unit_receipts WHERE run_id = ? "
        "AND outcome IN ('COMMITTED', 'RESLICED') GROUP BY reader", (run_id,))})
    by_check = Counter({str(c): int(n) for c, n in conn.execute(
        "SELECT check_code, COUNT(*) FROM map_candidate_omissions WHERE run_id = ? "
        "GROUP BY check_code", (run_id,))})
    by_reason = Counter({str(c): int(n) for c, n in conn.execute(
        "SELECT reason, COUNT(*) FROM map_candidate_omissions WHERE run_id = ? GROUP BY reason",
        (run_id,))})
    turns = {str(reason): {"turns": int(n), "chars": int(chars)} for reason, n, chars in
             conn.execute(
                 "SELECT reason, COUNT(*), COALESCE(SUM(chars), 0) FROM map_turn_omissions "
                 "WHERE run_id = ? GROUP BY reason", (run_id,))}
    return {
        "run_id": run_id, "available": True,
        "units": {o: units.get(o, 0) for o in OUTCOMES},
        "readers": dict(sorted(readers.items())),
        "candidates": {"submitted": int(sums[0]), "accepted": int(sums[1]),
                       "pruned": int(sums[2])},
        "withheld_profile_turns": int(sums[3]),
        "elided_chars": int(sums[4]),
        "pruned_by_check": dict(sorted(by_check.items())),
        "pruned_by_reason": dict(sorted(by_reason.items())),
        "turns": {r: turns.get(r, {"turns": 0, "chars": 0}) for r in TURN_OMISSION_REASONS},
    }


class _Quarantine(NamedTuple):
    unit: tuple[str, int]
    pack: str | None
    t3: bool
    cause: str
    checks: frozenset[str]
    retries: int
    repeated: frozenset[str]


def _quarantines(
    conn: sqlite3.Connection, run_id: str, available: bool,
) -> Iterator[_Quarantine]:
    receipts = """
        (SELECT m.checks FROM map_unit_receipts m
         WHERE m.run_id=s.run_id AND m.conv_id=s.conv_id AND m.segment_idx=s.segment_idx
           AND m.pack_id=s.pack_id AND m.outcome='QUARANTINED'
         ORDER BY m.attempt DESC LIMIT 1)
    """ if available else "NULL"
    for conv, idx, pack, reason, t3, recorded in conn.execute(
        f"""SELECT s.conv_id, s.segment_idx, s.pack_id, substr(s.reason,1,300),
                   c.harness='t3_code', {receipts}
            FROM segment_ledger s LEFT JOIN conversations c ON c.conv_id=s.conv_id
            WHERE s.run_id=? AND s.state='QUARANTINED'""", (run_id,),
    ):
        reason = str(reason or "")
        checks = _CHECKS.intersection(str(recorded or "").split(","))
        if recorded is None and reason.startswith("validator: "):
            checks = _CHECKS.intersection(reason.removeprefix("validator: ").split("; "))
        cause = "unknown"
        if checks or reason.startswith("validator: "):
            cause = "validator"
        elif reason.startswith("backend: "):
            cause = "backend"
        elif reason == "lease expired":
            cause = "lease_expired"
        # A mixed pack can split. Follow the segment across packs, never counting
        # an earlier failure as a second quarantine.
        retries = conn.execute(
            "SELECT checks FROM map_unit_receipts WHERE run_id=? "
            "AND conv_id=? AND segment_idx=? AND outcome='RETRY'", (run_id, conv, idx),
        ).fetchall() if available else []
        prior = {code for (codes,) in retries for code in codes.split(",")}
        yield _Quarantine((conv, idx), pack, bool(t3), cause, checks, len(retries), checks & prior)


def repeated_failures(
    conn: sqlite3.Connection, run_id: str, members: set[tuple[str, int]] | None = None,
) -> Counter[str]:
    """Count each recurring check or exhausted infrastructure failure once per unit."""
    counts: Counter[str] = Counter()
    for row in _quarantines(conn, run_id, has_receipts(conn)):
        if members is not None and row.unit not in members:
            continue
        counts.update(row.repeated)
        if row.cause in ("backend", "lease_expired"):
            counts[row.cause] += 1
    return counts


def quarantine_report(
    conn: sqlite3.Connection, run_id: str, packs: Sequence[str], sample: Sequence[sqlite3.Row],
) -> dict[str, Any]:
    """Count current quarantines once. Never expose free-form reasons or worker data."""
    available = has_receipts(conn)
    ids = set(packs)
    members = {(r["conv_id"], r["segment_idx"]) for r in sample}
    repacked = 0
    scopes = {
        name: {"segments": 0, "causes": Counter(), "checks": Counter(), "retry_receipts": 0,
               "t3_segments": 0, "repeated_check_segments": 0}
        for name in ("run", "sample", "original_packs")
    }
    for row in _quarantines(conn, run_id, available):
        reported = ["run"]
        if row.unit in members:
            reported.append("sample")
            if row.pack not in ids:
                repacked += 1
        if row.pack in ids:
            reported.append("original_packs")
        for scope in reported:
            counts = scopes[scope]
            counts["segments"] += 1
            counts["t3_segments"] += int(row.t3)
            counts["causes"][row.cause] += 1
            counts["checks"].update(row.checks)
            counts["retry_receipts"] += row.retries
            counts["repeated_check_segments"] += int(bool(row.repeated))
    return {"ok": True, "schema": "quarantine.v1", "receipts_available": available,
            "sample_packs": len(ids), "sample_units": len(members),
            "repacked_from_sample": repacked, **scopes}


def unit_omissions(
    conn: sqlite3.Connection, run_id: str, conv_id: str, segment_idx: int, *, limit: int = 50,
) -> dict[str, Any]:
    """Codes, indices and verified refs recorded for one unit (bounded, text-free)."""
    if not has_receipts(conn):
        return {"available": False}
    bound = max(0, min(int(limit), 500))
    receipts = [dict(zip(("pack_id", "attempt", "outcome", "ledger_state", "reader",
                          "submitted", "accepted", "pruned", "checks"), r, strict=True))
                for r in conn.execute(
                    "SELECT pack_id, attempt, outcome, ledger_state, reader, submitted, "
                    "accepted, pruned, checks FROM map_unit_receipts WHERE run_id = ? "
                    "AND conv_id = ? AND segment_idx = ? ORDER BY recorded_at, pack_id, attempt "
                    "LIMIT ?", (run_id, conv_id, segment_idx, bound))]
    candidates = [dict(zip(("pack_id", "attempt", "candidate_index", "check", "reason", "kind",
                            "quote_turn", "evidence_ref"), r, strict=True))
                  for r in conn.execute(
                      "SELECT pack_id, attempt, candidate_index, check_code, reason, kind, "
                      "quote_turn, evidence_ref FROM map_candidate_omissions WHERE run_id = ? "
                      "AND conv_id = ? AND segment_idx = ? ORDER BY pack_id, attempt, "
                      "candidate_index LIMIT ?", (run_id, conv_id, segment_idx, bound))]
    turns = [dict(zip(("turn", "reason", "chars"), r, strict=True)) for r in conn.execute(
        "SELECT DISTINCT turn_index, reason, chars FROM map_turn_omissions WHERE run_id = ? "
        "AND conv_id = ? AND segment_idx = ? ORDER BY turn_index, reason LIMIT ?",
        (run_id, conv_id, segment_idx, bound))]
    return {"available": True, "receipts": receipts, "candidates": candidates, "turns": turns}


def deferred_profile_turns(
    conn: sqlite3.Connection, *, run_id: str | None = None, limit: int = 1000,
) -> list[tuple[str, int]]:
    """``(conv_id, turn)`` withheld from ordinary readers (for a later private review)."""
    if not has_receipts(conn):
        return []
    bound = max(0, min(int(limit), 100_000))
    sql = ("SELECT DISTINCT conv_id, turn_index FROM map_turn_omissions WHERE reason = "
           "'profile_withheld'")
    args: tuple[Any, ...] = ()
    if run_id is not None:
        sql += " AND run_id = ?"
        args = (run_id,)
    rows = conn.execute(sql + " ORDER BY conv_id, turn_index LIMIT ?", (*args, bound))
    return [(str(c), int(t)) for c, t in rows]


__all__ = [
    "OUTCOMES",
    "RECEIPT_TABLES",
    "deferred_profile_turns",
    "has_receipts",
    "omission_summary",
    "quarantine_report",
    "record_committed",
    "record_retry",
    "repeated_failures",
    "retry_checks",
    "unit_omissions",
]
