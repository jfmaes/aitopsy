"""The ownership rule on hand-built boards: recorded identities an ingest cannot easily
produce (contract conditions 29 and 31).

Synthetic rows only. The stores named here do not exist on disk, so none is waited for.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.pipeline.codex_binding import (
    BLOCK_COHORT,
    COMPETING,
    MULTI,
    OTHER,
    CodexWorkspaceBinder,
)
from aitopsy.policy import restricted as rs
from aitopsy.sources._util import conv_id_for
from aitopsy.sources.codex_history import locator_for

T = "aaaaaaaa-0000-4000-8000-00000000000a"
ROLL, HIST, T3 = "st-roll", "st-hist", "st-t3"


@pytest.fixture()
def board(tmp_path: Path):
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(conn):
        for store, adapter in ((ROLL, "codex"), (HIST, "codex"), (T3, "t3_code")):
            conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                         "status, discovered_at) VALUES (?, ?, ?, 'x', 'READY', 'n')",
                         (store, adapter, f"/nowhere/{store}"))
    yield conn
    conn.close()


class _Index:
    def thread_facts(self, snapshot: Any) -> list[tuple[str, str | None, str | None]]:
        return [(T, "/work/alpha", "cli")]


def _conversation(conn: sqlite3.Connection, conv_id: str, store: str, native: str,
                  sources: list[str], texts: list[str]) -> None:
    with immediate(conn):
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                     "turn_count, metadata_json) VALUES (?, ?, ?, 'alpha-00000000', ?, ?)",
                     (conv_id, store, native, len(texts),
                      json.dumps({"source_conv_ids": sources})))
        for turn, text in enumerate(texts):
            conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                         "text_hash) VALUES (?, ?, ?, 'assistant', ?)",
                         (f"{conv_id}:{turn}", conv_id, turn, f"{text:0>64}"))


def _binder(conn: sqlite3.Connection) -> tuple[CodexWorkspaceBinder, str]:
    binder = CodexWorkspaceBinder(conn, rs.default_matcher(), adapters={})
    binder.learn("codex", _Index(), None)
    hist = conv_id_for("codex", T, HIST)
    binder.stage(HIST)
    binder.register("codex", HIST, hist, T, locator_for(T))
    return binder, hist


def test_a_rollout_known_only_as_a_source_of_another_conversation_owns_its_thread(board) -> None:
    """The session was recorded under a wrapper's identity: the rollout chat has no row of
    its own, and only ``source_conv_ids`` names it."""
    rollout = conv_id_for("codex", T, ROLL)
    _conversation(board, "t3-session-key", T3, "t3-thread", ["t3_code-0000", rollout], ["a", "b"])
    binder, hist = _binder(board)
    binder.settle()
    assert binder.verdict("codex", hist, T, locator_for(T)).withhold == COMPETING
    assert tuple(board.execute("SELECT owner, owner_conv_id FROM codex_thread_claims WHERE "
                               "thread_id = ?", (T,)).fetchone()) == (OTHER, None)


def test_a_session_recorded_under_its_own_id_owns_its_thread(board) -> None:
    for recorded in (T.upper(), f"{T}~0123456789ab"):  # bare, or qualified for a project
        with immediate(board):
            board.execute("DELETE FROM events")
            board.execute("DELETE FROM conversations")
        _conversation(board, recorded, T3, "t3-thread", ["t3_code-0000"], ["a"])
        binder, hist = _binder(board)
        binder.settle()
        assert binder.verdict("codex", hist, T, locator_for(T)).withhold == COMPETING, recorded


def test_blocked_evidence_whose_other_sources_moved_is_withdrawn_and_its_blocks_carried(
        board) -> None:
    """A blocked wrapper was recorded together with another session, and that session is
    now recorded under an identity of its own: the stale conversation is withdrawn whole,
    and what was withdrawn from it is withdrawn from the session's own conversation too."""
    wrapper, other = "t3_code-0000", conv_id_for("codex", "other-session", ROLL)
    _conversation(board, "joined", T3, "t3-thread", [wrapper, other], ["x", "secret", "y"])
    _conversation(board, other, ROLL, "other-session", [other], ["x", "y", "secret"])
    with immediate(board):
        sup.record_evidence(board, "joined", 1, 1, reason="OPERATOR_RETRACT")
        board.execute("INSERT INTO codex_thread_blocks (conv_id, thread_id, reason, "
                      "blocked_at) VALUES (?, ?, ?, 'n')", (wrapper, T, MULTI))
    binder, _hist = _binder(board)
    binder.settle()
    blocks = {(str(c), int(a), int(b), str(cohort)) for c, a, b, cohort in board.execute(
        "SELECT conv_id, turn_start, turn_end, cohort FROM evidence_suppressions")}
    assert ("joined", -1, -1, BLOCK_COHORT) in blocks  # nothing of the stale copy is offered
    assert (other, 2, 2, "identity:joined") in blocks  # the withdrawn text, where it now is
    assert not binder.refresh  # nothing is left to read again
    before = sorted(blocks)
    binder_again, _hist = _binder(board)
    binder_again.settle()  # settled: a second pass writes nothing
    assert sorted({(str(c), int(a), int(b), str(cohort)) for c, a, b, cohort in board.execute(
        "SELECT conv_id, turn_start, turn_end, cohort FROM evidence_suppressions")}) == before


def test_blocked_evidence_with_a_staged_other_source_is_read_again_instead(board) -> None:
    wrapper, other = "t3_code-0000", conv_id_for("codex", "other-session", ROLL)
    _conversation(board, other, ROLL, "other-session", [wrapper, other], ["x", "y"])
    with immediate(board):
        board.execute("INSERT INTO codex_thread_blocks (conv_id, thread_id, reason, "
                      "blocked_at) VALUES (?, ?, ?, 'n')", (wrapper, T, MULTI))
    binder, _hist = _binder(board)
    binder.stage(ROLL)
    binder.register("codex", ROLL, other, "other-session", "2026/rollout.jsonl")
    binder.settle()
    assert binder.refresh == {other}  # rewritten without the blocked chat by this run
    assert not board.execute("SELECT 1 FROM evidence_suppressions").fetchall()
    unstaged, _hist = _binder(board)  # the other source is not in this run: nothing can be
    unstaged.settle()                 # rewritten, so the conversation is withdrawn whole
    assert [tuple(r) for r in board.execute(
        "SELECT conv_id, turn_start, cohort FROM evidence_suppressions")] == [
            (other, -1, BLOCK_COHORT)]
