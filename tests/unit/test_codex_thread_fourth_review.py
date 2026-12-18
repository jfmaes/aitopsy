"""Regressions from the fourth code review of the fifth implementation, by condition.

Each test turns a probe the reviewer reproduced into a repository test. Synthetic stores
only (:mod:`codex_thread_fixtures`).
"""

from __future__ import annotations

import importlib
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
from test_codex_thread_third_review import _crash_after_board, _hist, _recorded, _searchable
from test_codex_thread_wrappers import _drop_ownership_tables

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.evidence.normalize import normalize_batch
from aitopsy.pipeline import map_view
from aitopsy.pipeline.codex_binding import INCOMPLETE, MOVED, unread_link_stores
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.sources.codex_history import result_text

ingest_module = importlib.import_module("aitopsy.pipeline.ingest")
WRAPPED = [("user", ASK), ("assistant", ANSWER)]
THREE = [*talk(ASK, ANSWER), (3, user("i-3", LATER))]


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


# -- 11: what opens like a document and is not one is never shown ---------------------------------
ESCAPED = json.dumps("\n" + json.dumps(["HIDE_ARRAY"]))[:-1]
NO_BREAK = "\xa0\ufeff" + json.dumps({"hidden": True, "text": "HIDE_PRIVATE"})
TRIPLE = json.dumps(json.dumps(json.dumps(["HIDE_THREE"])))[:-1]


@pytest.mark.parametrize("encoded", [
    ESCAPED, NO_BREAK, TRIPLE,
    "\u2003\u200b\u2060" + json.dumps({"hidden": True, "text": "HIDE_PRIVATE"}),
    "\x00\xad" + json.dumps(json.dumps({"hidden": True, "text": "HIDE_PRIVATE"})),
    "\u034f\u3164\ufe0f\u2800" + json.dumps({"hidden": True, "text": "HIDE_PRIVATE"}),
    "\U000e0020\ue000\u0301" + json.dumps(json.dumps(["HIDE_ARRAY"]))[:-1],
    '["HIDE_ARRAY"', '{"text": "HIDE_PRIVATE"', '"HIDE_THREE',
    json.dumps(["HIDE_ARRAY"]) + "\u200b trailing words",
    "[note] HIDE_ARRAY", '"HIDE_THREE" he said'])
def test_a_string_that_opens_like_a_document_and_is_not_one_is_withheld_whole(
        encoded: str) -> None:
    assert result_text(encoded) == ""
    assert result_text({"content": [{"type": "text", "text": encoded}]}) == ""


def test_valid_encoded_text_and_independent_siblings_stay() -> None:
    assert result_text(json.dumps({"type": "text", "text": "shown"})) == "shown"
    assert result_text(json.dumps("plain words")) == "plain words"
    assert result_text(json.dumps(json.dumps(["one", "two"]))) == "one\ntwo"
    assert result_text("\xa0" + json.dumps(["kept"])) == "kept"
    assert result_text(["kept", ESCAPED, "also kept"]) == "kept\nalso kept"
    assert result_text({"content": [{"type": "text", "text": TRIPLE},
                                    {"type": "text", "text": "a sibling"}]}) == "a sibling"
    assert result_text("3 rows returned") == "3 rows returned"
    assert result_text("see [1] and {braces}") == "see [1] and {braces}"


def test_the_three_reported_encodings_do_not_reach_a_worker(env: Env) -> None:
    env.indexed(T)
    env.history({T: [
        (1, user("i-1", ASK)),
        (2, {"type": "mcpToolCall", "id": "i-2", "server": "db", "tool": "query",
             "result": ESCAPED}),
        (3, {"type": "mcpToolCall", "id": "i-3", "server": "db", "tool": "read",
             "result": NO_BREAK}),
        (4, {"type": "mcpToolCall", "id": "i-4", "server": "db", "tool": "list",
             "result": TRIPLE}),
        (5, agent("i-5", ANSWER))]})
    (conv,) = env.ingest().conversations
    proj = open_run_projection(env.paths)
    try:
        turns = map_view.render_map_turns(
            load_view(env.conn, proj, str(env.run_id), conv.conv_id, 0))
    finally:
        proj.close()
    shown = "\n".join(str(t) for t in turns) + "\n".join(t for _c, t in env.projected())
    for canary in ("HIDE_ARRAY", "HIDE_PRIVATE", "HIDE_THREE"):
        assert canary not in shown and not _searchable(env, canary)
    assert not [t for t in turns if t["author"] == "tool_result"]  # nothing to quote


# -- 21, 35, 45: a frozen conversation keeps its project and evidence through an interruption -----
def _frozen(env: Env, conv: str) -> tuple[Any, ...]:
    """Project, lane and turn count, the events and the projected authors of one chat."""
    row, events, _blocks, _pins = env.evidence(conv)
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    try:
        shown = [tuple(r) for r in db.execute(
            "SELECT turn_index, author_kind, project_id, text FROM projection_turns "
            "WHERE conv_id = ? ORDER BY 1", (conv,))]
    finally:
        db.close()
    return row, events, tuple(shown)


@pytest.mark.parametrize("change", ["origin", "append", "board_only"])
def test_an_interrupted_rewrite_never_costs_a_frozen_conversation_its_project(
        env: Env, change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    conv = _hist(env)
    frozen = _frozen(env, conv)
    assert frozen[0][0] and frozen[0][2] == 2
    if change == "origin":  # the history bytes stay; only who started the thread changes
        env.indexed(T, source="exec")
        _crash_before_freeze(env, monkeypatch)
        assert _frozen(env, conv)[1] != frozen[1]  # rewritten with other authors, unfrozen
    elif change == "append":
        add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
        _crash_before_freeze(env, monkeypatch)
        assert _recorded(env, conv) == (3, 3)
    else:
        add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
        _crash_after_board(env, conv, monkeypatch)
        assert _recorded(env, conv)[0] == 3
    env.index([(T, "", str(env.other), '"cli"')])  # ... and the index now names project Q
    env.delta()
    assert env.states()[conv][2] == f"withheld:{MOVED}"
    assert _frozen(env, conv) == frozen  # the frozen conversation, under its project
    assert env.unread(LATER) and not _searchable(env, "deployment checklist")
    assert env.delta()["status"] == "NO_CHANGES"  # and it is never admitted under Q
    assert _frozen(env, conv) == frozen
    env.indexed(T)  # back under P: the same identity resumes
    add_items(env.codex / HISTORY_DB, T, [(4, agent("i-4", "A later answer."))])
    env.delta()
    assert env.receipts()[conv][0] == "read" and env.readable("A later answer.") == [conv]
    assert env.evidence(conv)[0][0] == frozen[0][0]


def test_a_lost_receipt_never_costs_a_frozen_conversation_its_project(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    conv = _hist(env)
    frozen = _frozen(env, conv)
    with immediate(env.conn):
        env.conn.execute("DELETE FROM codex_thread_receipts")
    env.index([(T, "", str(env.other), '"cli"')])
    env.delta()
    assert env.states()[conv][2] == f"withheld:{MOVED}" and _frozen(env, conv) == frozen
    assert env.delta()["status"] == "NO_CHANGES" and _frozen(env, conv) == frozen


def test_evidence_no_run_froze_is_undone_before_anything_is_decided(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first read of a chat is interrupted: nothing of it was ever settled, so the next
    run starts from a board that never held it."""
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    _crash_before_freeze(env, monkeypatch)
    conv = _hist(env)
    assert _recorded(env, conv) == (2, 2)
    (env.codex / INDEX_DB).unlink()
    env.delta()
    assert _recorded(env, conv) == (0, 0) and env.unread(ASK, ANSWER)
    assert not _searchable(env, "signing key")
    env.indexed(T)
    env.delta()
    assert _recorded(env, conv) == (2, 2) and env.receipts()[conv][0] == "read"
    assert env.delta()["status"] == "NO_CHANGES"


def test_a_withdrawal_made_on_an_unfrozen_rewrite_survives_its_undoing(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn withdrawn by position while an interrupted rewrite stood on the board is
    still withdrawn once the frozen conversation is back, wherever the turn then is."""
    env.indexed(T)
    env.history({T: [(2, user("i-2", ASK)), (3, agent("i-3", ANSWER))]})
    env.delta()
    conv = _hist(env)
    add_items(env.codex / HISTORY_DB, T, [(1, user("i-1", LATER))])  # ... now the first turn
    _crash_before_freeze(env, monkeypatch)
    assert env.withdraw(ANSWER) == (conv, 2)
    (env.codex / INDEX_DB).unlink()
    env.delta()
    assert _recorded(env, conv) == (2, 2) and env.unread(ANSWER, LATER)


def _undo_records(env: Env) -> int:
    return int(env.conn.execute("SELECT COUNT(*) FROM codex_thread_undo").fetchone()[0])


def _kept_turns(env: Env) -> int:
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    try:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'codex_undo_turns'"
                      ).fetchone() is None:
            return 0
        return int(db.execute("SELECT COUNT(*) FROM codex_undo_turns").fetchone()[0])
    finally:
        db.close()


@pytest.mark.parametrize("age", ["young", "stale"])
def test_a_run_over_other_stores_leaves_a_write_alone_only_while_its_run_may_be_alive(
        env: Env, age: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], [("user", "A T3 prompt."), ("assistant", "A T3 answer.")])
    env.delta()
    conv = _hist(env)
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    _crash_before_freeze(env, monkeypatch)
    made = utc_now_iso() if age == "young" else "2020-01-01T00:00:00.000000Z"
    with immediate(env.conn):  # as a killed process leaves its run: planned
        env.conn.execute("UPDATE runs SET status = 'PLANNED', created_at = ? WHERE run_id = "
                         "(SELECT run_id FROM codex_thread_undo)", (made,))
    assert _undo_records(env) == 1 and _recorded(env, conv) == (3, 3)
    env.delta(harness="t3_code")  # this run does not stage the thread-history store
    if age == "young":
        assert _undo_records(env) == 1 and _recorded(env, conv) == (3, 3)
    else:
        assert _undo_records(env) == 0 and _recorded(env, conv) == (2, 2)
        assert env.unread(LATER)
    env.delta(harness="codex")  # this one does: undone, then read and frozen
    assert _undo_records(env) == 0 and _recorded(env, conv) == (3, 3)
    assert env.receipts()[conv][0] == "read" and env.readable(LATER) == [conv]
    assert env.delta()["status"] == "NO_CHANGES"


def test_kept_turns_do_not_outlive_their_undo_record(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    env.delta()  # the two turns were kept while this run rewrote the chat, then it froze
    assert _undo_records(env) == 0 and _kept_turns(env) == 2
    add_items(env.codex / HISTORY_DB, T, [(4, agent("i-4", "A later answer."))])
    env.delta()  # the next write clears them and keeps the three turns it replaces
    assert _undo_records(env) == 0 and _kept_turns(env) == 3
    env.t3("t3-thread", [], [("user", "A T3 prompt."), ("assistant", "A T3 answer.")])
    env.delta()  # a run that does not write the chat: what was kept for a frozen run goes
    assert _kept_turns(env) == 0 and env.receipts()[_hist(env)][0] == "read"


# -- 29: a historical store with evidence and no recorded snapshot --------------------------------
def test_a_wrapping_store_whose_snapshots_are_all_gone_blocks_first_admission(env: Env) -> None:
    env.indexed(T)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    env.ingest()
    env.withdraw(ASK)
    wrapper.unlink()
    _drop_ownership_tables(env)
    store = env.store_id("state.sqlite")
    env.conn.close()
    db = sqlite3.connect(env.paths.board_path)  # an older board that kept no snapshot of it
    snaps = [str(r[0]) for r in db.execute("SELECT snapshot_id FROM snapshots WHERE store_id = ?",
                                           (store,))]
    marks = ",".join("?" * len(snaps))
    db.execute("UPDATE conversations SET snapshot_id = NULL WHERE store_id = ?", (store,))
    for table in ("occurrences", "snapshot_manifests", "snapshots"):
        db.execute(f"DELETE FROM {table} WHERE snapshot_id IN ({marks})", snaps)
    db.commit()
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    db.close()
    from aitopsy.board.migrate import open_board

    env.conn = open_board(env.paths.board_path)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims() == {} and withheld(one) == {_hist(env): INCOMPLETE}
    assert env.unread(ASK, LATER) and ASK not in "\n".join(env.worker_texts())
    two = env.ingest()  # and it stays so: nothing can say what the store once wrapped
    assert env.claims() == {} and withheld(two) == {_hist(env): INCOMPLETE}


# -- 33: a prompt-log chat that recorded nothing owns no prompt -----------------------------------
def test_a_prompt_log_that_failed_to_normalize_owns_no_prompt(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    only_log = "A prompt only the log holds, which fails to normalize."
    log = prompt_log(env.home, [(T, ASK), (T, only_log)])

    def normalize(conversations: Any, **kw: Any) -> Any:
        if any("fails to normalize" in t.text for c in conversations for t in c.turns):
            raise ValueError("synthetic: this chat cannot be normalized")
        return normalize_batch(conversations, **kw)

    monkeypatch.setattr(ingest_module, "normalize_batch", normalize)
    env.ingest()
    monkeypatch.undo()
    assert env.projected() == []  # the log recorded nothing
    assert env.conn.execute("SELECT COUNT(*) FROM codex_prompt_claims").fetchone()[0] == 0
    log.unlink()
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    env.ingest()
    hist = _hist(env)
    assert env.receipts()[hist][0] == "read"
    assert env.readable(ASK) == [hist] and env.readable(LATER) == [hist]
    assert ASK in "\n".join(env.worker_texts())


def test_a_history_chat_that_failed_to_normalize_owns_no_prompt(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other way round: the prompt log keeps a prompt the history chat never recorded."""
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, agent("i-3", "This one fails to normalize."))]})
    prompt_log(env.home, [(T, ASK)])

    def normalize(conversations: Any, **kw: Any) -> Any:
        if any("fails to normalize" in t.text for c in conversations for t in c.turns):
            raise ValueError("synthetic: this chat cannot be normalized")
        return normalize_batch(conversations, **kw)

    monkeypatch.setattr(ingest_module, "normalize_batch", normalize)
    env.ingest()
    monkeypatch.undo()
    hist = _hist(env)
    assert env.receipts()[hist][0] == "failed"
    assert [c for c in env.readable(ASK) if c != hist] and hist not in env.readable(ASK)


def test_a_prompt_a_dead_run_gave_to_the_history_chat_is_not_lost_with_it(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run reads the prompt from the history chat, drops the log's copy and dies. The
    history chat is then withheld: no claim was frozen, so the log's copy is read."""
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    prompt_log(env.home, [(T, ASK), (T, "Another prompt, only in the log.")])
    _crash_before_freeze(env, monkeypatch)
    hist = _hist(env)
    assert env.readable(ASK) == [hist]
    assert env.conn.execute("SELECT COUNT(*) FROM codex_prompt_claims").fetchone()[0] == 0
    (env.codex / INDEX_DB).unlink()  # the history chat can no longer be read
    env.delta()
    assert _recorded(env, hist) == (0, 0)
    assert env.readable(ASK) and hist not in env.readable(ASK)
    assert {str(r[0]) for r in env.conn.execute(
        "SELECT owner FROM codex_prompt_claims")} == {"prompt_log"}
    assert env.delta()["status"] == "NO_CHANGES"


# -- 49: an interrupted write whose digest an older run froze -------------------------------------
def test_an_interrupted_write_of_an_older_version_is_undone_on_both_sides(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: THREE})
    env.delta()
    conv = _hist(env)
    assert _recorded(env, conv) == (3, 3)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    assert _recorded(env, conv) == (2, 2)
    env.history({T: THREE})  # the first version again, and the run that reads it dies
    _crash_after_board(env, conv, monkeypatch)
    assert _recorded(env, conv) == (3, 2)
    (env.codex / INDEX_DB).unlink()
    env.delta()
    assert _recorded(env, conv) == (2, 2) and env.unread(LATER)
    assert env.receipts()[conv][0] == "withheld"
    assert env.delta()["status"] == "NO_CHANGES" and _recorded(env, conv) == (2, 2)


# -- 50: a projected reference that is not the turn's own ----------------------------------------
def _refs(env: Env, conv: str) -> list[str]:
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    try:
        return [str(r[0]) for r in db.execute(
            "SELECT span_ref FROM projection_turns WHERE conv_id = ? ORDER BY turn_index",
            (conv,))]
    finally:
        db.close()


@pytest.mark.parametrize("kind", ["stale", "swapped"])
def test_a_projected_reference_of_another_text_or_turn_is_written_again(env: Env,
                                                                        kind: str) -> None:
    env.indexed(T)
    env.history({T: talk("An earlier wording of the prompt.", ANSWER)})
    env.delta()
    conv = _hist(env)
    old = _refs(env, conv)
    env.history({T: talk(ASK, ANSWER)})  # the prompt is edited
    env.delta()
    sound = _refs(env, conv)
    assert sound[0] != old[0] and env.delta()["status"] == "NO_CHANGES"
    wrong = old[0] if kind == "stale" else sound[1]
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    db.execute("UPDATE projection_turns SET span_ref = ? WHERE conv_id = ? AND turn_index = 0",
               (wrong, conv))
    db.commit()
    db.close()
    assert env.delta()["status"] != "NO_CHANGES"
    assert _refs(env, conv) == sound  # repaired, not merely noticed
    assert env.delta()["status"] == "NO_CHANGES"


# -- beyond condition 30: an outstanding binding and a later run over Codex alone -----------------
def test_an_outstanding_binding_still_protects_in_a_run_over_codex_alone(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    said = [("user", "A T3 prompt."), ("assistant", LATER)]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    env.delta()
    hist = _hist(env)
    env.withdraw(LATER)  # withdrawn on the independent T3 chat
    env.t3("t3-thread", [(T, None)], said)  # its binding is added and cannot be read
    _no_links(monkeypatch)
    env.delta()
    monkeypatch.undo()
    assert unread_link_stores(env.conn) and env.unread(LATER)
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", LATER))])  # the owner gets the words
    env.delta(harness="codex")  # the T3 store is not part of this run
    assert env.unread(LATER) and LATER not in "\n".join(env.worker_texts())
    assert hist in env.blocks()
    env.t3("t3-thread", [], said)  # the binding is removed before anyone could read it
    env.delta()
    assert env.unread(LATER)
