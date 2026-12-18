"""Regressions from the second code review of the fifth implementation, by condition.

Each test turns a probe the reviewer reproduced into a repository test. Synthetic stores
only (:mod:`codex_thread_fixtures`). The decoder cases of the same review (conditions 8, 9
and 11) are in :mod:`test_codex_history_contract`.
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
    ANSWER_U,
    ASK,
    ASK_U,
    HISTORY_DB,
    LATER,
    Env,
    T,
    U,
    add_items,
    agent,
    conversation,
    prompt_log,
    talk,
    user,
    withheld,
)
from test_codex_thread_wrappers import _drop_ownership_tables

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.codex_binding import COMPETING, HISTORY, INCOMPLETE, MULTI, OTHER
from aitopsy.sources.codex_history import locator_for
from aitopsy.sources.t3_code import T3CodeAdapter

delta_module = importlib.import_module("aitopsy.pipeline.delta")
WRAPPED = [("user", ASK), ("assistant", ANSWER)]


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _t3_chat(env: Env) -> str:
    (found,) = (str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM conversations WHERE conv_id LIKE 't3_code-%'"))
    return found


def _reason(env: Env, conv_id: str) -> str:
    row = env.conn.execute("SELECT reason FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
                           (env.run_id, conv_id)).fetchone()
    return "" if row is None else str(row[0] or "")


def _no_links(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(self: T3CodeAdapter, snapshot: Any) -> Any:
        raise sqlite3.OperationalError("synthetic: no such column: child_thread_id")

    monkeypatch.setattr(T3CodeAdapter, "links", failing)


class _Crash(BaseException):
    """Stands for a killed process: nothing may catch and absorb it."""


def _crash_before_freeze(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run one incremental run that dies after its evidence is written and projected, and
    before it freezes; then reopen the board as the next process would."""
    def dies(*args: Any, **kw: Any) -> None:
        raise _Crash

    monkeypatch.setattr(delta_module, "finish_plan", dies)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    env.conn.close()
    env.conn = open_board(env.paths.board_path)
    with immediate(env.conn):  # a reservation that never froze is abandoned once stale
        env.conn.execute("UPDATE runs SET created_at = '2020-01-01T00:00:00.000000Z' "
                         "WHERE status = 'PLANNED'")


# -- 22, 47: links that could not be read before any thread was owned -----------------------------
def test_a_binding_that_could_not_be_read_stays_outstanding_until_it_is(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.delta()  # the index alone
    wrapper = env.t3("t3-thread", [(T, None)], WRAPPED)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    _no_links(monkeypatch)
    env.delta()
    hist = _hist(env)
    assert _reason(env, hist) == f"withheld:{INCOMPLETE}" and T not in env.claims()
    env.withdraw(ASK)  # on the wrapper: the only copy that was read
    monkeypatch.undo()
    # the T3 store is unchanged since its cursor moved: its links are read all the same
    env.delta(harness="t3_code")
    assert env.claims()[T] == (OTHER, None)
    wrapper.unlink()  # ... so the wrapper may go: the thread stays its own
    env.delta()
    assert env.claims()[T] == (OTHER, None) and _reason(env, hist) == f"withheld:{COMPETING}"
    assert env.unread(ASK, LATER) and env.delta()["status"] == "NO_CHANGES"


def test_no_first_admission_while_a_store_has_unread_links(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T, U)
    env.t3("t3-thread", [(T, None)], WRAPPED)
    _no_links(monkeypatch)
    env.delta()
    monkeypatch.undo()
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.delta(harness="codex")  # the T3 store is left out: its links are still unread
    assert env.claims() == {} and env.unread(ASK_U)
    env.delta()  # read at last: T is the wrapper's, U may be admitted
    assert env.claims() == {T: (OTHER, None), U: (HISTORY, _hist(env, U))}
    assert env.readable(ASK_U) == [_hist(env, U)]


@pytest.mark.parametrize("withdrawn_on", ["history", "wrapper"])
def test_a_projected_wrapper_whose_new_binding_cannot_be_read_offers_no_withdrawn_turn(
        env: Env, withdrawn_on: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], WRAPPED)  # projected, bound to nothing that anyone can see
    env.delta()
    hist, wrapper = _hist(env), _t3_chat(env)
    with immediate(env.conn):  # the prompt is withdrawn on one side
        sup.record_evidence(env.conn, hist if withdrawn_on == "history" else wrapper, 0, 0,
                            reason="OPERATOR_RETRACT")
    env.t3("t3-thread", [(T, None)], WRAPPED)  # the binding is added ...
    _no_links(monkeypatch)  # ... and cannot be read
    env.delta()
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())
    monkeypatch.undo()
    env.t3("t3-thread", [], WRAPPED)  # it is removed again before anyone could read it
    env.delta()
    assert env.unread(ASK) and env.delta()["status"] == "NO_CHANGES"
    # only the chat that repeats the withdrawn turn was closed: nothing else of the store
    assert len(env.conn.execute("SELECT 1 FROM evidence_suppressions WHERE cohort = ?",
                                ("codex-links-unread",)).fetchall()) == (
        1 if withdrawn_on == "history" else 0)
    assert (hist in env.blocks()) is (withdrawn_on == "wrapper")


# -- 29: a recorded snapshot that is not the file that was recorded -------------------------------
def test_a_truncated_recorded_snapshot_is_not_proof_of_no_binding(env: Env) -> None:
    env.indexed(T)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    env.ingest()
    env.withdraw(ASK)
    wrapper.unlink()
    _drop_ownership_tables(env)
    (path,) = (Path(str(r[0])) for r in env.conn.execute(
        "SELECT s.path FROM snapshots s JOIN source_stores st ON st.store_id = s.store_id "
        "WHERE st.adapter_id = 't3_code'"))
    kept = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(b"")  # SQLite opens an empty file: it would list no binding at all
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims() == {} and withheld(one) == {_hist(env): INCOMPLETE}
    assert env.unread(ASK, LATER)
    path.write_bytes(kept)
    two = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(two) == {_hist(env): COMPETING}
    assert env.unread(ASK, LATER)


# -- 30, 31, 47: a blocked wrapper is found to wrap another owned thread --------------------------
@pytest.mark.parametrize("runner", ["delta", "ingest"])
def test_a_blocked_wrapper_that_gains_a_destination_blocks_that_owner_too(env: Env, runner: str
                                                                           ) -> None:
    said = [("user", "A T3 prompt."), ("assistant", LATER)]
    run = env.delta if runner == "delta" else env.ingest
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.t3("t3-thread", [], said)
    run()
    owner_t, owner_u, wrapper = _hist(env, T), _hist(env, U), _t3_chat(env)
    env.withdraw(LATER)  # withdrawn on the independent T3 chat
    env.t3("t3-thread", [(T, None)], said)  # bound to T: no message changes
    run()
    assert env.blocks() == {wrapper: COMPETING, owner_t: COMPETING}
    env.t3("t3-thread", [(T, None), (U, None)], said)  # ... and now to U as well
    out = run()
    if runner == "delta":
        assert out["status"] != "NO_CHANGES"
    assert env.blocks() == {wrapper: MULTI, owner_t: COMPETING, owner_u: COMPETING}
    assert _reason(env, wrapper) == f"withheld:{MULTI}"
    add_items(env.codex / HISTORY_DB, U, [(3, agent("i-3", LATER))])  # U receives the words
    run()
    assert env.unread(LATER, ASK_U) and LATER not in "\n".join(env.worker_texts())
    if runner == "delta":
        assert env.delta()["status"] == "NO_CHANGES"


# -- 32, 52, 55: a history id that collides with another chat's native id -------------------------
def _two_boards(tmp_path: Path) -> tuple[Env, Env]:
    control = Env(tmp_path / "control")
    return control, Env(tmp_path / "with", home=control.home)


def _claude(home: Path, name: str, repo: Path, prompt: str) -> None:
    project = home / ".claude" / "projects" / "demo-project"
    project.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "user", "sessionId": name, "cwd": str(repo), "uuid": f"{name}-1",
              "timestamp": "2026-01-02T10:00:01Z",
              "message": {"role": "user", "content": prompt}},
             {"type": "assistant", "sessionId": name, "cwd": str(repo), "uuid": f"{name}-2",
              "timestamp": "2026-01-02T10:00:02Z",
              "message": {"role": "assistant", "content": [{"type": "text", "text": "Yes."}]}}]
    (project / f"{name}.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def _judged(result: Any) -> dict[str, tuple[Any, ...]]:
    return {c.conv_id: (c.label.project_id, c.source_conv_ids,
                        tuple((e.author, e.kind, e.text) for e in c.events),
                        c.duplicate, c.lineage, c.alias)
            for c in result.conversations}


@pytest.mark.parametrize("admitted", [False, True])
def test_a_history_id_that_looks_like_a_prompt_log_id_changes_no_prompt_log(
        tmp_path: Path, admitted: bool) -> None:
    control, env = _two_boards(tmp_path)
    odd = f"history:{T}"  # a history thread whose literal id is the log chat's native id
    try:
        # Both boards read the same index: only the history database is added. (An index
        # row for the odd id alone already links the log chat, with or without history.)
        rows = [(T, "Key rotation", str(control.repo), '"cli"')]
        control.index([*rows, (odd, "", str(control.repo), '"cli"')] if admitted else rows)
        prompt_log(control.home, [(T, "A prompt in the log.")])
        base = control.ingest()
        log = conversation(base, "A prompt in the log.")
        if not admitted:
            assert log.label.project_id == project_key_for_path(str(control.repo))
        env.history({odd: talk(ASK, ANSWER)})
        result = env.ingest()
        assert (ASK in [e.text for c in result.conversations for e in c.events]) is admitted
        after = _judged(result)
        assert {cid: after.get(cid) for cid in _judged(base)} == _judged(base)
    finally:
        control.close()
        env.close()


@pytest.mark.parametrize("admitted", [False, True])
def test_a_history_id_shared_with_another_chat_changes_no_duplicate_proof(
        tmp_path: Path, admitted: bool) -> None:
    control, env = _two_boards(tmp_path)
    try:
        for name in (T, "another-session"):  # two chats with the same turns and times
            _claude(control.home, name, control.repo, "The same prompt in both sessions.")
        base = control.ingest()
        if admitted:  # the same index on both boards: only the history database is added
            control.indexed(T)
            base = control.ingest()
        before = {cid: v for cid, v in _judged(base).items() if cid.startswith("claude_code-")}
        if not admitted:
            assert sorted(v[3] is not None for v in before.values()) == [False, True]
        env.history({T: talk(ASK, ANSWER)})  # its id is the first chat's native id
        result = env.ingest()
        assert (ASK in [e.text for c in result.conversations for e in c.events]) is admitted
        after = _judged(result)
        assert {cid: after.get(cid) for cid in before} == before
        assert result.link_duplicates == base.link_duplicates
        assert {cid: s for cid, s in env.states().items() if cid in before} == {
            cid: s for cid, s in control.states().items() if cid in before}
    finally:
        control.close()
        env.close()


# -- 33: the same prompt written two ways, and a colliding id -------------------------------------
TAGGED = f"<USER_REQUEST>\n{ASK}\n</USER_REQUEST>"


@pytest.mark.parametrize(("in_history", "in_log"), [(ASK, TAGGED), (TAGGED, ASK)])
@pytest.mark.parametrize("first", ["history", "log"])
def test_a_prompt_written_with_and_without_request_tags_is_one_prompt(
        env: Env, in_history: str, in_log: str, first: str) -> None:
    env.indexed(T)
    if first == "history":
        env.history({T: [(1, user("i-1", in_history)), (2, agent("i-2", ANSWER))]})
    else:
        prompt_log(env.home, [(T, in_log)])
    env.ingest()
    (owner,) = env.readable(ASK)
    env.withdraw(ASK)  # withdrawn where it was recorded first
    env.history({T: [(1, user("i-1", in_history)), (2, agent("i-2", ANSWER))]})
    prompt_log(env.home, [(T, in_log), (T, "Another prompt, only in the log.")])
    env.ingest()
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())
    assert len(env.authors(ASK)) == 1 and env.authors(ASK)[0][0] == owner  # one occurrence
    assert env.readable("Another prompt, only in the log.")


def test_a_colliding_history_id_does_not_take_the_prompt_log_past_the_overlap_rule(env: Env
                                                                                   ) -> None:
    odd = f"history:{T}"
    env.indexed(T, odd)
    env.history({T: talk(ASK, ANSWER), odd: talk(ASK_U, ANSWER_U)})
    env.ingest()
    hist = _hist(env)
    with immediate(env.conn):  # the prompt is withdrawn from the history owner
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    prompt_log(env.home, [(T, ASK), (T, "Another prompt, only in the log.")])
    env.ingest()
    assert env.unread(ASK) and env.readable("Another prompt, only in the log.")
    assert [c for c, _a in env.authors(ASK)] == [hist]  # the log's copy was never recorded


# -- 49, 50: evidence an interrupted run wrote, and a store that went back ------------------------
@pytest.mark.parametrize(("before", "during", "author"), [
    ('"exec"', '"cli"', "harness_injected"), ('"cli"', '"exec"', "human_typed")])
def test_evidence_of_an_interrupted_run_does_not_survive_a_reverted_index(
        env: Env, before: str, during: str, author: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    env.index([(T, "", str(env.repo), before)])
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    assert env.authors(ASK) == [(hist, author)]
    env.index([(T, "", str(env.repo), during)])
    _crash_before_freeze(env, monkeypatch)
    assert env.authors(ASK) != [(hist, author)]  # the interrupted run's evidence is there
    env.index([(T, "", str(env.repo), before)])  # the index goes back before recovery
    env.delta()  # what the dead run wrote is undone before anything is decided
    board = env.conn.execute("SELECT author_kind FROM events WHERE conv_id = ? AND "
                             "turn_index = 0", (hist,)).fetchone()[0]
    assert env.authors(ASK) == [(hist, author)] and board == author
    assert env.delta()["status"] == "NO_CHANGES"


def test_a_turn_an_interrupted_run_recorded_does_not_survive_its_removal(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    _crash_before_freeze(env, monkeypatch)
    assert env.readable(LATER) == [hist]  # written and projected, never frozen
    db = sqlite3.connect(env.codex / HISTORY_DB)  # the item is gone again before recovery
    db.execute("DELETE FROM thread_items WHERE thread_id = ? AND item_id = 'i-3'", (T,))
    db.commit()
    db.close()
    env.delta()  # what the dead run wrote is undone before anything is decided
    assert env.unread(LATER) and [t for c, t in env.projected() if c == hist] == [ASK, ANSWER]
    assert env.delta()["status"] == "NO_CHANGES"
