"""Coverage ledgers: frozen chat/segment denominators and their exact accounting.

Invariant ``I1`` (``UNACCOUNTED == 0``): once a run's denominator is frozen,
every chat and every half-open segment must reach a terminal ``LedgerState``.
All mutations run inside ``BEGIN IMMEDIATE`` and validate transitions against
:data:`aitopsy.domain.coverage.ALLOWED_TRANSITIONS`; chat rows are rolled up
from their segments so the two ledgers can never disagree.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.domain.coverage import (
    ROLLUP_PRECEDENCE,
    TERMINAL_STATES,
    KnowledgeVerdict,
    LedgerState,
    can_transition,
    segment_bounds,
)
from aitopsy.errors import CoverageError, InvalidTransitionError, UsageError

_TERMINAL_SQL = ", ".join(f"'{s.value}'" for s in sorted(TERMINAL_STATES))


@dataclass(frozen=True, slots=True)
class AccountingReport:
    run_id: str
    chats_total: int
    chats_terminal: int
    segments_total: int
    segments_terminal: int
    chat_states: dict[str, int] = field(default_factory=dict)
    segment_states: dict[str, int] = field(default_factory=dict)
    inconsistent_chats: tuple[str, ...] = ()
    dangling_lineage: tuple[str, ...] = ()

    @property
    def unaccounted_chats(self) -> int:
        return self.chats_total - self.chats_terminal

    @property
    def unaccounted_segments(self) -> int:
        return self.segments_total - self.segments_terminal

    @property
    def unaccounted(self) -> int:
        return self.unaccounted_chats + self.unaccounted_segments

    @property
    def ok(self) -> bool:
        return self.unaccounted == 0 and not self.inconsistent_chats and not self.dangling_lineage

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "chats_total": self.chats_total,
            "segments_total": self.segments_total,
            "unaccounted_chats": self.unaccounted_chats,
            "unaccounted_segments": self.unaccounted_segments,
            "UNACCOUNTED": self.unaccounted,
            "chat_states": self.chat_states,
            "segment_states": self.segment_states,
            "inconsistent_chats": list(self.inconsistent_chats),
            "dangling_lineage": list(self.dangling_lineage),
            "ok": self.ok,
        }


def create_run(conn: sqlite3.Connection, run_id: str, *, segment_turns: int = 50) -> None:
    with immediate(conn):
        conn.execute(
            "INSERT INTO runs (run_id, status, segment_turns, created_at) "
            "VALUES (?, 'PLANNED', ?, ?)",
            (run_id, segment_turns, utc_now_iso()),
        )


def freeze_run(conn: sqlite3.Connection, run_id: str, chats: Iterable[tuple[str, int]]) -> int:
    """Freeze the denominator: one chat row and ``ceil(turns/size)`` segment rows per chat.

    Zero-turn chats are frozen directly as ``EXCLUDED_EMPTY``. Returns the number of
    segments created. A run can only be frozen once.
    """
    now = utc_now_iso()
    created = 0
    with immediate(conn):
        run = conn.execute(
            "SELECT status, segment_turns FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if run is None:
            raise UsageError(f"unknown run {run_id}")
        if run["status"] != "PLANNED":
            raise CoverageError(f"run {run_id} denominator is already frozen")
        size = int(run["segment_turns"])
        for conv_id, turn_count in chats:
            bounds = segment_bounds(turn_count, size)
            state = LedgerState.PENDING if bounds else LedgerState.EXCLUDED_EMPTY
            conn.execute(
                "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, "
                "reason, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    conv_id,
                    state.value,
                    turn_count,
                    len(bounds),
                    None if bounds else "zero turns",
                    now,
                ),
            )
            conn.executemany(
                "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, "
                "state, updated_at) VALUES (?, ?, ?, ?, ?, 'PENDING', ?)",
                [
                    (run_id, conv_id, idx, start, end, now)
                    for idx, (start, end) in enumerate(bounds)
                ],
            )
            created += len(bounds)
        conn.execute(
            "UPDATE runs SET status = 'FROZEN', frozen_at = ? WHERE run_id = ?", (now, run_id)
        )
    return created


def _segment(conn: sqlite3.Connection, run_id: str, conv_id: str, idx: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM segment_ledger WHERE run_id = ? AND conv_id = ? AND segment_idx = ?",
        (run_id, conv_id, idx),
    ).fetchone()
    if row is None:
        raise UsageError(f"unknown segment {conv_id}/{idx} in run {run_id}")
    return row


def rollup_chat(conn: sqlite3.Connection, run_id: str, conv_id: str) -> LedgerState:
    """Recompute a chat's state from its segments (call inside a write transaction)."""
    chat = conn.execute(
        "SELECT state, segment_count FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
        (run_id, conv_id),
    ).fetchone()
    if chat is None:
        raise UsageError(f"unknown chat {conv_id} in run {run_id}")
    if int(chat["segment_count"]) == 0:
        return LedgerState(chat["state"])
    states = {
        LedgerState(r[0])
        for r in conn.execute(
            "SELECT DISTINCT state FROM segment_ledger WHERE run_id = ? AND conv_id = ?",
            (run_id, conv_id),
        )
    }
    if not states <= TERMINAL_STATES:
        new = LedgerState.LEASED if LedgerState.LEASED in states else LedgerState.PENDING
    else:
        new = next(s for s in ROLLUP_PRECEDENCE if s in states)
    if new.value != chat["state"]:
        conn.execute(
            "UPDATE chat_ledger SET state = ?, version = version + 1, updated_at = ? "
            "WHERE run_id = ? AND conv_id = ?",
            (new.value, utc_now_iso(), run_id, conv_id),
        )
    return new


def transition_segment(
    conn: sqlite3.Connection,
    run_id: str,
    conv_id: str,
    segment_idx: int,
    target: LedgerState,
    *,
    expected: LedgerState | None = None,
    verdict: KnowledgeVerdict | None = None,
    reason: str | None = None,
    lineage_of: str | None = None,
    pack_id: str | None = None,
) -> LedgerState:
    """Atomically move one segment to ``target`` and roll its chat up. Returns chat state."""
    with immediate(conn):
        row = _segment(conn, run_id, conv_id, segment_idx)
        current = LedgerState(row["state"])
        if expected is not None and current is not expected:
            raise InvalidTransitionError(
                f"segment {conv_id}/{segment_idx} is {current}, expected {expected}",
                details={"current": current.value, "expected": expected.value},
            )
        if not can_transition(current, target):
            raise InvalidTransitionError(
                f"illegal segment transition {current} -> {target}",
                details={"current": current.value, "target": target.value},
            )
        if target in (LedgerState.MAPPED_SIGNAL, LedgerState.MAPPED_NO_SIGNAL):
            implied = (
                KnowledgeVerdict.SIGNAL
                if target is LedgerState.MAPPED_SIGNAL
                else KnowledgeVerdict.NO_SIGNAL
            )
            if verdict is not None and verdict is not implied:
                raise InvalidTransitionError(f"verdict {verdict} contradicts state {target}")
            verdict = implied
        if target is LedgerState.EXCLUDED_DUPLICATE_PREFIX and not lineage_of:
            raise InvalidTransitionError("EXCLUDED_DUPLICATE_PREFIX requires lineage_of")
        keep_pack = pack_id if pack_id is not None else row["pack_id"]
        if target is LedgerState.PENDING:
            keep_pack = None
        conn.execute(
            "UPDATE segment_ledger SET state = ?, knowledge_verdict = ?, reason = ?, "
            "lineage_of = COALESCE(?, lineage_of), pack_id = ?, version = version + 1, "
            "updated_at = ? WHERE run_id = ? AND conv_id = ? AND segment_idx = ?",
            (
                target.value,
                verdict.value if verdict else None,
                reason,
                lineage_of,
                keep_pack,
                utc_now_iso(),
                run_id,
                conv_id,
                segment_idx,
            ),
        )
        return rollup_chat(conn, run_id, conv_id)


def _canonical_root(conn: sqlite3.Connection, run_id: str, conv_id: str) -> str:
    seen = {conv_id}
    current = conv_id
    while True:
        row = conn.execute(
            "SELECT state, lineage_of FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
            (run_id, current),
        ).fetchone()
        if row is None:
            raise UsageError(f"lineage target {current} is not part of run {run_id}")
        if row["state"] != LedgerState.EXCLUDED_DUPLICATE_LINEAGE.value:
            return current
        current = row["lineage_of"]
        if current in seen:
            raise InvalidTransitionError("lineage dedup would create a cycle")
        seen.add(current)


def exclude_chat(
    conn: sqlite3.Connection,
    run_id: str,
    conv_id: str,
    state: LedgerState,
    *,
    lineage_of: str | None = None,
    reason: str | None = None,
) -> str | None:
    """Exclude a whole chat (cascading to every non-terminal segment).

    For ``EXCLUDED_DUPLICATE_LINEAGE`` the pointer is resolved to the canonical
    (non-duplicate) root so duplicate chains collapse and cycles are rejected.
    Returns the resolved lineage root, if any.
    """
    if not state.value.startswith("EXCLUDED_") or state is LedgerState.EXCLUDED_DUPLICATE_PREFIX:
        raise InvalidTransitionError(f"{state} is not a chat-level exclusion state")
    with immediate(conn):
        root: str | None = None
        if state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE:
            if not lineage_of:
                raise InvalidTransitionError("EXCLUDED_DUPLICATE_LINEAGE requires lineage_of")
            root = _canonical_root(conn, run_id, lineage_of)
            if root == conv_id:
                raise InvalidTransitionError("a chat cannot be a lineage duplicate of itself")
        chat = conn.execute(
            "SELECT state FROM chat_ledger WHERE run_id = ? AND conv_id = ?", (run_id, conv_id)
        ).fetchone()
        if chat is None:
            raise UsageError(f"unknown chat {conv_id} in run {run_id}")
        segments = conn.execute(
            "SELECT segment_idx, state FROM segment_ledger WHERE run_id = ? AND conv_id = ?",
            (run_id, conv_id),
        ).fetchall()
        current_chat = LedgerState(chat["state"])
        if not segments and not can_transition(current_chat, state):
            raise InvalidTransitionError(f"illegal chat transition {current_chat} -> {state}")
        for seg in segments:
            if LedgerState(seg["state"]) in TERMINAL_STATES:
                continue
            if not can_transition(LedgerState(seg["state"]), state):
                raise InvalidTransitionError(
                    f"illegal segment transition {seg['state']} -> {state}"
                )
            conn.execute(
                "UPDATE segment_ledger SET state = ?, lineage_of = ?, reason = ?, pack_id = NULL, "
                "version = version + 1, updated_at = ? "
                "WHERE run_id = ? AND conv_id = ? AND segment_idx = ?",
                (state.value, root, reason, utc_now_iso(), run_id, conv_id, seg["segment_idx"]),
            )
        conn.execute(
            "UPDATE chat_ledger SET state = ?, lineage_of = ?, reason = ?, version = version + 1, "
            "updated_at = ? WHERE run_id = ? AND conv_id = ?",
            (state.value, root, reason, utc_now_iso(), run_id, conv_id),
        )
        if segments:
            rollup_chat(conn, run_id, conv_id)
    return root


def _counts(conn: sqlite3.Connection, table: str, run_id: str) -> dict[str, int]:
    rows = conn.execute(
        f"SELECT state, COUNT(*) FROM {table} WHERE run_id = ? GROUP BY state ORDER BY state",
        (run_id,),
    )
    return {str(r[0]): int(r[1]) for r in rows}


def accounting(conn: sqlite3.Connection, run_id: str) -> AccountingReport:
    """Recompute exact accounting for ``run_id`` from the ledgers (read-only)."""
    chat_states = _counts(conn, "chat_ledger", run_id)
    seg_states = _counts(conn, "segment_ledger", run_id)
    terminal = {s.value for s in TERMINAL_STATES}
    inconsistent = conn.execute(
        f"SELECT DISTINCT c.conv_id FROM chat_ledger c JOIN segment_ledger s "
        f"ON s.run_id = c.run_id AND s.conv_id = c.conv_id "
        f"WHERE c.run_id = ? AND c.state IN ({_TERMINAL_SQL}) "
        f"AND s.state NOT IN ({_TERMINAL_SQL}) ORDER BY c.conv_id",
        (run_id,),
    ).fetchall()
    dangling = conn.execute(
        "SELECT c.conv_id FROM chat_ledger c LEFT JOIN chat_ledger r "
        "ON r.run_id = c.run_id AND r.conv_id = c.lineage_of "
        "WHERE c.run_id = ? AND c.state = 'EXCLUDED_DUPLICATE_LINEAGE' "
        "AND (r.conv_id IS NULL OR r.state = 'EXCLUDED_DUPLICATE_LINEAGE') ORDER BY c.conv_id",
        (run_id,),
    ).fetchall()
    return AccountingReport(
        run_id=run_id,
        chats_total=sum(chat_states.values()),
        chats_terminal=sum(n for s, n in chat_states.items() if s in terminal),
        segments_total=sum(seg_states.values()),
        segments_terminal=sum(n for s, n in seg_states.items() if s in terminal),
        chat_states=chat_states,
        segment_states=seg_states,
        inconsistent_chats=tuple(r[0] for r in inconsistent),
        dangling_lineage=tuple(r[0] for r in dangling),
    )


def assert_fully_accounted(conn: sqlite3.Connection, run_id: str) -> AccountingReport:
    report = accounting(conn, run_id)
    if not report.ok:
        raise CoverageError(
            f"run {run_id} has UNACCOUNTED={report.unaccounted}", details=report.to_dict()
        )
    return report


__all__ = [
    "AccountingReport",
    "accounting",
    "assert_fully_accounted",
    "create_run",
    "exclude_chat",
    "freeze_run",
    "rollup_chat",
    "transition_segment",
]
