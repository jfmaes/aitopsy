"""Regressions from the third code review of the fifth implementation, by condition.

Each test turns a probe the reviewer reproduced into a repository test. Synthetic stores
only (:mod:`codex_thread_fixtures`).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from codex_thread_fixtures import (
    ANSWER,
    ASK,
    HISTORY_DB,
    INDEX_DB,
    LATER,
    Env,
    T,
    add_items,
    agent,
    prompt_log,
    talk,
    user,
    withheld,
)
from test_codex_thread_second_review import _crash_before_freeze, _no_links
from test_codex_thread_wrappers import _drop_ownership_tables

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import projection
from aitopsy.pipeline import map_view
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.codex_binding import INCOMPLETE, OTHER
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.snapshot._common import content_matches
from aitopsy.sources.codex_history import locator_for, result_text

WRAPPED = [("user", ASK), ("assistant", ANSWER)]
EMPTY_T = "ffffffff-0000-4000-8000-000000000060"


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _searchable(env: Env, words: str) -> list[str]:
    proj = open_run_projection(env.paths)
    try:
        return [hit.text for hit in projection.search(
            proj, words, project_id=None, lane=PrivacyLane.PRIVATE, limit=50)]
    finally:
        proj.close()


class _Crash(BaseException):
    """Stands for a killed process: nothing may catch and absorb it."""


# -- 11: blanks before a byte-order mark, and an encoded array cut off ----------------------------
PRIVATE = " \ufeff" + json.dumps({"hidden": True, "text": "HIDE_BOM"})
CUT_OFF = json.dumps(json.dumps(["HIDE_ARRAY"]))[:-1]


@pytest.mark.parametrize("encoded", [
    PRIVATE, "\ufeff \n" + json.dumps({"hidden": True, "text": "HIDE_BOM"}), CUT_OFF,
    json.dumps(json.dumps({"hidden": True, "text": "HIDE_ARRAY"}))[:-3],
    json.dumps(" \ufeff" + json.dumps({"hidden": True, "text": "HIDE_BOM"}))])
def test_a_private_or_cut_off_encoded_result_is_never_shown(encoded: str) -> None:
    assert result_text(encoded) == ""
    assert result_text({"content": [{"type": "text", "text": encoded}]}) == ""


def test_such_results_do_not_reach_a_worker(env: Env) -> None:
    env.indexed(T)
    env.history({T: [
        (1, user("i-1", ASK)),
        (2, {"type": "mcpToolCall", "id": "i-2", "server": "db", "tool": "query",
             "result": PRIVATE}),
        (3, {"type": "functionCallOutput", "id": "i-3", "name": "read", "output": CUT_OFF}),
        (4, {"type": "mcpToolCall", "id": "i-4", "server": "db", "tool": "list",
             "result": {"content": [{"type": "text", "text": CUT_OFF}]}}),
        (5, agent("i-5", ANSWER))]})
    (conv,) = env.ingest().conversations
    proj = open_run_projection(env.paths)
    try:
        turns = map_view.render_map_turns(
            load_view(env.conn, proj, str(env.run_id), conv.conv_id, 0))
    finally:
        proj.close()
    shown = "\n".join(str(t) for t in turns)
    assert "HIDE_BOM" not in shown and "HIDE_ARRAY" not in shown
    assert not [t for t in turns if t["author"] == "tool_result"]  # nothing to quote
    assert not _searchable(env, "HIDE_BOM") and not _searchable(env, "HIDE_ARRAY")


# -- 29: a recorded snapshot replaced by a file of the same size ----------------------------------
def test_a_recorded_snapshot_of_the_same_size_and_other_content_is_not_trusted(env: Env) -> None:
    env.indexed(T)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    env.ingest()
    env.withdraw(ASK)
    wrapper.unlink()
    _drop_ownership_tables(env)
    ((path, size, digest),) = [(Path(str(r[0])), int(r[1]), str(r[2])) for r in env.conn.execute(
        "SELECT s.path, s.size_bytes, s.digest FROM snapshots s JOIN source_stores st "
        "ON st.store_id = s.store_id WHERE st.adapter_id = 't3_code'")]
    assert content_matches(path, size, digest)
    kept = path.read_bytes()
    path.chmod(0o644)
    db = sqlite3.connect(path)  # the binding row is deleted; SQLite keeps the file size
    db.execute("DELETE FROM projection_thread_sessions")
    db.commit()
    db.close()
    assert path.stat().st_size == size and not content_matches(path, size, digest)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims() == {} and withheld(one) == {_hist(env): INCOMPLETE}
    assert env.unread(ASK, LATER)
    path.write_bytes(kept)
    env.ingest()
    assert env.claims()[T] == (OTHER, None) and env.unread(ASK, LATER)


# -- 33: an unchanged prompt-log chat that an index change makes a companion ----------------------
def test_a_prompt_log_chat_read_as_a_companion_still_passes_the_overlap_rule(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    prompt_log(env.home, [(T, ASK), (T, "Another prompt, only in the log.")])
    env.delta()
    hist = _hist(env)
    with immediate(env.conn):  # the shared prompt is withdrawn from the history owner
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    assert env.unread(ASK)
    # only the index changes: a titled row whose id is the log chat's native id links it
    env.index([(T, "", str(env.repo), '"cli"'),
               (f"history:{T}", "Key rotation", str(env.repo), '"cli"')])
    out = env.delta()
    assert out["status"] != "NO_CHANGES"
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())
    assert [c for c, _a in env.authors(ASK)] == [hist]  # no second copy, under any identity
    assert env.readable("Another prompt, only in the log.")
    assert env.delta()["status"] == "NO_CHANGES"


# -- 49: evidence of an interrupted run behind an "empty" or "withheld" receipt -------------------
def _crash_after_board(env: Env, conv_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real = ppers.persist_batch
    fired: list[int] = []

    def persist_then_die(*args: Any, **kw: Any) -> Any:
        batch = next(a for a in args if hasattr(a, "edges"))
        if fired or not any(c.conv_id == conv_id for c in batch.conversations):
            return real(*args, **kw)
        fired.append(1)
        real(*args, **kw)
        raise _Crash  # on the board, the projection not committed

    monkeypatch.setattr(ppers, "persist_batch", persist_then_die)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    env.conn.close()
    env.conn = open_board(env.paths.board_path)
    with immediate(env.conn):
        env.conn.execute("UPDATE runs SET created_at = '2020-01-01T00:00:00.000000Z' "
                         "WHERE status = 'PLANNED'")


def _recorded(env: Env, conv_id: str) -> tuple[int, int]:
    """``(board events, projected turns)`` of one conversation."""
    return (env.conn.execute("SELECT COUNT(*) FROM events WHERE conv_id = ?",
                             (conv_id,)).fetchone()[0],
            len([1 for c, _t in env.projected() if c == conv_id]))


@pytest.mark.parametrize("boundary", ["after_board", "before_freeze"])
def test_an_interrupted_write_does_not_hide_behind_an_empty_receipt(
        env: Env, boundary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(EMPTY_T)
    env.history({}, turn_only=(EMPTY_T,))  # admitted, and holding no item
    env.delta()
    conv = _hist(env, EMPTY_T)
    assert env.receipts()[conv][0] == "empty"
    add_items(env.codex / HISTORY_DB, EMPTY_T, talk(ASK, ANSWER))
    if boundary == "after_board":
        _crash_after_board(env, conv, monkeypatch)
        assert _recorded(env, conv)[0] == 2
    else:
        _crash_before_freeze(env, monkeypatch)
        assert _recorded(env, conv) == (2, 2)
    db = sqlite3.connect(env.codex / HISTORY_DB)  # the items are gone again
    db.execute("DELETE FROM thread_items WHERE thread_id = ?", (EMPTY_T,))
    db.commit()
    db.close()
    env.delta()  # what the dead run wrote is undone before anything is decided
    assert _recorded(env, conv) == (0, 0) and env.unread(ASK, ANSWER)
    assert not _searchable(env, "signing key") and env.receipts()[conv][0] == "empty"
    assert env.delta()["status"] == "NO_CHANGES"


@pytest.mark.parametrize("kind", ["missing", "restricted"])
def test_an_interrupted_admission_does_not_hide_behind_a_withheld_receipt(
        env: Env, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    refused = [] if kind == "missing" else [(T, "", str(env.client), '"cli"')]
    env.index([("another-thread", "", str(env.repo), '"cli"'), *refused])
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    conv = _hist(env)
    assert env.receipts()[conv][0] == "withheld" and _recorded(env, conv) == (0, 0)
    env.indexed(T)  # eligible for a moment
    _crash_before_freeze(env, monkeypatch)
    assert _recorded(env, conv) == (2, 2)  # written and projected, never frozen
    env.index([("another-thread", "", str(env.repo), '"cli"'), *refused])  # ... and back
    env.delta()  # what the dead run wrote is undone before anything is decided
    assert _recorded(env, conv) == (0, 0) and env.unread(ASK, ANSWER)
    assert not _searchable(env, "signing key") and env.receipts()[conv][0] == "withheld"
    assert env.delta()["status"] == "NO_CHANGES"


def test_evidence_a_run_froze_is_kept_when_the_chat_is_withheld_later(env: Env) -> None:
    """The counterpart: what a run froze stays, also when that run's successor is given up."""
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    conv = _hist(env)
    (env.codex / INDEX_DB).unlink()
    env.delta()
    assert env.receipts()[conv][0] == "withheld" and _recorded(env, conv) == (2, 2)
    assert env.delta()["status"] == "NO_CHANGES"


# -- 50: a projection that does not match the board -----------------------------------------------
@pytest.mark.parametrize(("column", "value"), [
    ("source_revision", "snap-of-an-earlier-revision"), ("project_id", "another-project"),
    ("privacy_lane", "cloud"), ("author_kind", "harness_injected"),
    ("message_kind", "meta")])
def test_a_projection_that_disagrees_with_the_board_is_written_again(env: Env, column: str,
                                                                     value: str) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    conv = _hist(env)

    def projected() -> list[tuple[Any, ...]]:
        db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT turn_index, source_revision, project_id, privacy_lane, author_kind, "
                "message_kind, text FROM projection_turns WHERE conv_id = ? ORDER BY 1",
                (conv,))]
        finally:
            db.close()

    sound = projected()
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    db.execute(f"UPDATE projection_turns SET {column} = ? WHERE conv_id = ? AND turn_index = 0",
               (value, conv))
    db.commit()
    db.close()
    assert projected() != sound
    assert env.delta()["status"] != "NO_CHANGES"
    assert projected() == sound  # repaired, not merely noticed
    assert env.delta()["status"] == "NO_CHANGES"


# -- beyond condition 30: a withdrawn turn that arrives while a binding cannot be read ------------
@pytest.mark.parametrize("runner", ["delta", "ingest"])
def test_a_withdrawn_turn_arriving_while_bindings_are_unreadable_is_not_recorded(
        env: Env, runner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    said = [("user", "A T3 prompt."), ("assistant", LATER)]
    run = env.delta if runner == "delta" else env.ingest
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    run()
    hist = _hist(env)
    env.withdraw(LATER)  # withdrawn on the independent T3 chat
    env.t3("t3-thread", [(T, None)], said)  # its binding is added and cannot be read,
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", LATER))])  # the owner gets the words
    _no_links(monkeypatch)
    run()
    assert env.unread(LATER) and LATER not in "\n".join(env.worker_texts())
    assert hist in env.blocks()
    monkeypatch.undo()
    env.t3("t3-thread", [], said)  # the binding is removed before anyone could read it
    run()
    assert env.unread(LATER) and LATER not in "\n".join(env.worker_texts())
