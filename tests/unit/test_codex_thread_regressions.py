"""Regressions from the code review of the fifth implementation, by contract condition.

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
    ANSWER_U,
    ASK,
    ASK_U,
    HISTORY_DB,
    INDEX_DB,
    LATER,
    T3_LAYOUTS,
    Env,
    T,
    U,
    V,
    add_items,
    agent,
    prompt_log,
    rollout,
    talk,
    texts,
    user,
    withheld,
)

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.errors import PolicyBlockedError
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.codex_binding import (
    COMPETING,
    HISTORY,
    INCOMPLETE,
    MISSING,
    MULTI,
    OTHER,
    CodexWorkspaceBinder,
)
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.policy import restricted as rs
from aitopsy.sources import codex_history
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.codex_history import locator_for
from aitopsy.sources.t3_code import T3CodeAdapter

delta_module = importlib.import_module("aitopsy.pipeline.delta")
ingest_module = importlib.import_module("aitopsy.pipeline.ingest")
triage_module = importlib.import_module("aitopsy.pipeline.triage")
WRAPPED = [("user", ASK), ("assistant", ANSWER)]
SECOND = "thread_history_2.sqlite"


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


def _withdraw_turn(env: Env, conv_id: str, turn: int = 0) -> None:
    with immediate(env.conn):
        sup.record_evidence(env.conn, conv_id, turn, turn, reason="OPERATOR_RETRACT")


def _reversed_staging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage the discovered stores in the opposite order."""
    real = ingest_module.plinks.dedupe_candidates

    def backwards(*args: Any, **kw: Any) -> Any:
        return list(reversed(list(real(*args, **kw))))

    monkeypatch.setattr(ingest_module.plinks, "dedupe_candidates", backwards)


class _Crash(BaseException):
    """Stands for a killed process: nothing may catch and absorb it."""


# -- 22: what a first admission waits for -------------------------------------------------------
def test_a_ready_wrapper_store_the_board_never_read_is_waited_for(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [(T, None)], WRAPPED)  # found by this run, left out by the selector
    env.delta(harness="codex")
    assert T not in env.claims() and env.unread(ASK)
    assert _reason(env, _hist(env)) == f"withheld:{INCOMPLETE}"
    env.delta()  # every store: the wrapper owns the thread
    assert env.claims()[T] == (OTHER, None) and env.blocks() == {}
    assert _reason(env, _hist(env)) == f"withheld:{COMPETING}"


def test_a_store_found_empty_once_cannot_hide_a_rollout_added_since(env: Env) -> None:
    sessions = env.codex / "sessions"
    sessions.mkdir(parents=True)
    env.indexed(T)
    env.ingest()  # the rollout store is discovered while it holds nothing
    rollout(env.home, T, env.repo, ASK, ANSWER, "Only in the rollout.")
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest(exclusions=[str(sessions)])  # ... and is now left out
    assert T not in env.claims() and env.unread(ASK) and ASK not in texts(one)
    assert withheld(one) == {_hist(env): INCOMPLETE}  # "empty" then excuses nothing now
    two = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(two) == {_hist(env): COMPETING}


# -- 23 and 26: the order in which stores are staged ----------------------------------------------
@pytest.mark.parametrize("backwards", [False, True])
def test_the_history_owner_does_not_depend_on_the_order_of_staging(
        env: Env, backwards: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, agent("i-3", "Only the first has this."))]})
    env.history({T: [*talk(ASK, ANSWER), (3, agent("i-3", "Only the second has this."))]}, SECOND)
    if backwards:
        _reversed_staging(monkeypatch)
    one = env.ingest()
    ids = {name: _hist(env, T, name) for name in (HISTORY_DB, SECOND)}
    winner = min(ids.values())  # the same whichever store is staged first
    (loser,) = set(ids.values()) - {winner}
    assert env.claims() == {T: (HISTORY, winner)} and withheld(one) == {loser: COMPETING}
    assert env.readable(ASK) == [winner]


@pytest.mark.parametrize("backwards", [False, True])
def test_rollouts_win_whatever_the_order_of_staging(env: Env, backwards: bool,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    rollout(env.home, T, env.repo, ASK, ANSWER)
    rollout(env.home, T, env.other, ASK, ANSWER, sessions="archived_sessions", hour=11)
    if backwards:
        _reversed_staging(monkeypatch)
    one = env.ingest()
    assert env.claims() == {T: (OTHER, None)} and withheld(one) == {_hist(env): COMPETING}
    assert LATER not in texts(one)


@pytest.mark.parametrize("odd", ["thread:odd", "history:odd"])
def test_a_rollout_is_a_rollout_whatever_its_header_id_looks_like(env: Env, odd: str) -> None:
    env.index([(odd, "", str(env.repo), '"cli"')])
    env.history({odd: talk(ASK, ANSWER)})
    day = env.codex / "sessions" / "2026" / "01" / "02"
    day.mkdir(parents=True)
    lines = [
        {"timestamp": "2026-01-02T10:00:00Z", "type": "session_meta",
         "payload": {"id": odd, "cwd": str(env.repo)}},
        {"timestamp": "2026-01-02T10:00:01Z", "type": "response_item",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": ASK}]}}]
    (day / "rollout-example.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    one = env.ingest()
    assert env.claims()[odd] == (OTHER, None)
    assert withheld(one) == {_hist(env, odd): COMPETING}
    assert len(env.readable(ASK)) == 1  # one copy: the rollout


# -- 28: a wrapper of any harness, in every T3 layout ---------------------------------------------
class _WrappingClaude(ClaudeCodeAdapter):
    """A harness that is not T3 and declares that its session wraps a Codex thread."""

    def links(self, snapshot: Any) -> list[dict[str, Any]]:
        return [{"src_native_id": ref.native_id, "dst_native_id": T, "kind": "wrapper"}
                for ref in self.manifest(snapshot).chats]


def test_a_wrapper_of_another_harness_arriving_with_history_owns_the_thread(env: Env) -> None:
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    project = env.home / ".claude" / "projects" / "demo-project"
    project.mkdir(parents=True)
    (project / "session-1.jsonl").write_text(json.dumps(
        {"type": "user", "sessionId": "session-1", "cwd": str(env.repo),
         "message": {"role": "user", "content": ASK}}) + "\n", encoding="utf-8")
    one = env.ingest(adapters={"codex": CodexAdapter(), "claude_code": _WrappingClaude()})
    assert env.claims()[T] == (OTHER, None)
    assert withheld(one) == {_hist(env): COMPETING} and LATER not in texts(one)
    assert len(env.readable(ASK)) == 1  # the wrapper's own copy


@pytest.mark.parametrize("layout", T3_LAYOUTS)
@pytest.mark.parametrize("first", ["wrapper", "together", "history"])
def test_every_t3_binding_layout_is_a_wrapper(env: Env, layout: str, first: str) -> None:
    env.indexed(T)
    if first == "history":
        env.history({T: talk(ASK, ANSWER)})
        env.ingest()
    env.t3("t3-thread", [(T, T)], WRAPPED, layout=layout)
    if first == "wrapper":
        env.ingest()
        assert env.claims()[T] == (OTHER, None)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    if first == "history":  # the wrapper is the late arrival
        assert env.claims()[T] == (HISTORY, _hist(env))
        assert set(withheld(one).values()) <= {COMPETING, MULTI} and len(withheld(one)) == 1
        assert env.readable(ASK) == [_hist(env)]
    else:
        assert env.claims()[T] == (OTHER, None)
        assert withheld(one) == {_hist(env): COMPETING} and env.unread(LATER)


# -- 29: a binding only an earlier recorded snapshot holds ----------------------------------------
def test_an_older_board_recovers_a_binding_a_later_snapshot_no_longer_holds(env: Env) -> None:
    env.indexed(T)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    env.ingest()
    env.withdraw(ASK)
    # the binding is removed and the chat grows: a newer snapshot supersedes the first
    env.t3("t3-thread", [], [*WRAPPED, ("user", "A later message of the T3 thread.")])
    env.ingest()
    wrapper.unlink()
    from test_codex_thread_wrappers import _drop_ownership_tables

    _drop_ownership_tables(env)  # a board from before the ownership rule
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(one) == {_hist(env): COMPETING}
    assert env.unread(ASK, LATER) and ASK not in "\n".join(env.worker_texts())


# -- 30: a binding whose chat the store no longer lists; links that cannot be read ----------------
def test_a_binding_of_a_chat_the_store_no_longer_lists_still_blocks_that_chat(env: Env) -> None:
    beside = [("other-thread", [("user", "An unrelated T3 thread."), ("assistant", "Yes.")])]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], WRAPPED, beside=beside)  # projected, bound to nothing
    env.ingest()
    hist = _hist(env)
    (wrapper,) = (str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM conversations WHERE native_id = 't3-thread'"))
    _withdraw_turn(env, hist)  # the prompt is withdrawn from the history owner
    assert env.readable(ASK) == [wrapper]
    # its thread and messages are gone from the store; only its binding row is left
    env.t3("t3-thread", [(T, None)], WRAPPED, listed=False, beside=beside)
    env.ingest()
    assert env.blocks() == {wrapper: COMPETING} and env.unread(ASK)
    env.t3("t3-thread", [], WRAPPED, beside=beside)  # the chat is back, without the binding
    two = env.ingest()
    assert withheld(two) == {wrapper: COMPETING} and env.unread(ASK)
    assert ASK not in "\n".join(env.worker_texts())


def test_a_store_whose_links_cannot_be_read_is_not_read_beside_a_history_owner(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    _withdraw_turn(env, hist)
    env.t3("t3-thread", [(T, None)], WRAPPED)  # a wrapper of the owned thread appears

    def no_links(self: T3CodeAdapter, snapshot: Any) -> Any:
        raise sqlite3.OperationalError("synthetic: no such column: child_thread_id")

    monkeypatch.setattr(T3CodeAdapter, "links", no_links)
    env.delta()
    env.delta()  # ... and again: the store is tried, not passed over as unchanged
    assert env.unread(ASK) and env.blocks() == {}  # nothing of it was read at all
    assert not env.conn.execute(
        "SELECT 1 FROM conversations WHERE conv_id LIKE 't3_code-%' AND turn_count > 0"
    ).fetchall()
    full = env.ingest()  # a full ingest refuses the store the same way
    assert env.unread(ASK) and any(
        i.get("code") == "links_unread_store_skipped" for i in full.issues)
    monkeypatch.undo()
    out = env.delta()  # its links can be read again: the wrapper is a late arrival
    assert out["status"] != "NO_CHANGES" and list(env.blocks().values()) == [COMPETING]
    assert env.unread(ASK) and env.delta()["status"] == "NO_CHANGES"


# -- 31: a wrapper of several sessions ------------------------------------------------------------
def test_two_declared_destinations_are_a_multi_session_conflict(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.ingest()
    env.t3("t3-thread", [(T, None), (U, None)], WRAPPED)  # U has no store of its own
    one = env.ingest()
    assert list(withheld(one).values()) == [MULTI] and list(env.blocks().values()) == [MULTI]
    assert env.claims()[U] == (OTHER, None)  # no history ownership through the wrapper


def test_text_withdrawn_on_a_late_wrapper_never_shows_through_the_owner(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, U, env.repo, ASK_U, ANSWER_U)
    env.t3("t3-thread", [], [("user", "A T3 prompt."), ("assistant", LATER)])
    env.ingest()
    hist, wrapper = _hist(env), _t3_chat(env)
    env.withdraw(LATER)  # withdrawn on the independent T3 chat
    # the chat now declares both sessions, and the owner receives the same words
    env.t3("t3-thread", [(T, None), (U, None)], [("user", "A T3 prompt."), ("assistant", LATER)])
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", LATER))])
    one = env.ingest()
    assert withheld(one)[wrapper] == MULTI and env.unread(LATER)
    add_items(env.codex / HISTORY_DB, T, [(4, agent("i-4", "And once more."))])
    env.ingest()
    assert env.unread(LATER) and LATER not in "\n".join(env.worker_texts())
    assert env.claims()[T] == (HISTORY, hist) and env.readable(ANSWER_U)  # U is untouched


def test_a_rewrite_that_replaces_nothing_does_not_leave_the_old_copy_open(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER)})
    path = rollout(env.home, U, env.repo, ASK, ANSWER)  # the other session says the same
    env.t3("t3-thread", [(U, None)], WRAPPED)
    one = env.ingest()
    hist = _hist(env)
    joined = next(c for c in one.conversations if len(c.source_conv_ids) == 2)
    _withdraw_turn(env, hist)  # ASK is withdrawn from the history owner
    assert env.readable(ASK) == [joined.conv_id]
    first_run = env.run_id
    env.t3("t3-thread", [(U, None), (T, None)], WRAPPED)  # the wrapper now also wraps T,
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n",
                    encoding="utf-8")  # ... and the rollout is reduced to its header
    two = env.ingest()
    assert MULTI in withheld(two).values() and env.unread(ASK)
    assert ASK not in "\n".join(env.worker_texts(first_run))  # nor through the earlier run


# -- 33: an older board whose prompt log recorded a normalized prompt -----------------------------
def test_an_older_board_matches_a_prompt_its_log_recorded_without_the_request_tags(env: Env
                                                                                   ) -> None:
    raw = f"<USER_REQUEST>\n{ASK}\n</USER_REQUEST>"
    env.indexed(T)
    prompt_log(env.home, [(T, raw)])
    env.ingest()
    log = env.chat(f"history:{T}", "history.jsonl")
    assert [t for c, t in env.projected() if c == log] == [ASK]  # recorded without the tags
    _withdraw_turn(env, log)
    (env.codex / "history.jsonl").unlink()
    from test_codex_thread_wrappers import _drop_ownership_tables

    _drop_ownership_tables(env)
    env.history({T: [(1, user("i-1", raw)), (2, agent("i-2", ANSWER))]})
    two = env.ingest()
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())
    assert not any(ASK in t for t in texts(two)) and env.readable(ANSWER) == [_hist(env)]


# -- 34, 37, 49: an interruption inside the freeze ------------------------------------------------
def test_a_run_interrupted_while_it_seeds_settles_nothing_and_shows_nothing(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    env.indexed(U)  # the thread loses its workspace
    env.delta(store_id=env.store_id(INDEX_DB))  # the index store alone consumes the change

    def dies(*args: Any, **kw: Any) -> None:
        raise _Crash

    monkeypatch.setattr(triage_module, "_pin_segments", dies)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    (run, status) = env.conn.execute(
        "SELECT run_id, status FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
    state, reason = env.conn.execute("SELECT state, reason FROM chat_ledger WHERE run_id = ? "
                                     "AND conv_id = ?", (run, hist)).fetchone()
    assert status == "ABANDONED"
    assert (state, reason) == ("EXCLUDED_USER", f"withheld:{MISSING}")  # never left pending
    proj = open_run_projection(env.paths)
    try:
        with pytest.raises(PolicyBlockedError):  # no view of the earlier evidence
            load_view(env.conn, proj, str(run), hist, 0)
    finally:
        proj.close()
    binder = CodexWorkspaceBinder(env.conn, rs.default_matcher())
    assert binder.receipts()[hist][0] == "read"  # the abandoned run settled nothing
    out = env.delta()  # recovery settles it for real
    assert out["status"] != "NO_CHANGES" and _reason(env, hist) == f"withheld:{MISSING}"
    assert binder.receipts()[hist][0] == "withheld" and env.delta()["status"] == "NO_CHANGES"


def test_an_interrupted_origin_change_does_not_leave_board_and_projection_apart(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    env.index([(T, "", str(env.repo), '"exec"')])
    real = ppers.persist_batch
    fired: list[int] = []

    def persist_then_die(*args: Any, **kw: Any) -> Any:
        batch = next(a for a in args if hasattr(a, "edges"))
        if fired or not any(c.conv_id == hist for c in batch.conversations):
            return real(*args, **kw)
        fired.append(1)
        real(*args, **kw)
        raise _Crash  # on the board, the projection not committed

    monkeypatch.setattr(ppers, "persist_batch", persist_then_die)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    env.indexed(T)  # the index is put back before anything recovers
    env.conn.close()
    env.conn = open_board(env.paths.board_path)
    with immediate(env.conn):
        env.conn.execute("UPDATE runs SET created_at = '2020-01-01T00:00:00.000000Z' "
                         "WHERE status = 'PLANNED'")
    env.delta()  # what the dead run wrote is undone before anything is decided
    board = [str(r[0]) for r in env.conn.execute(
        "SELECT author_kind FROM events WHERE conv_id = ? ORDER BY turn_index", (hist,))]
    shown = [a for c, a in env.authors(ASK)] + [a for c, a in env.authors(ANSWER)]
    assert board == shown == ["human_typed", "assistant"]
    assert env.delta()["status"] == "NO_CHANGES"


# -- 41: a chat that cannot be decoded ------------------------------------------------------------
def test_a_chat_that_fails_to_decode_is_settled_once_with_a_digest(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    real = codex_history.thread_records

    def records(db: Any, thread_id: str, user_author: Any) -> Any:
        if thread_id == T:
            raise ValueError("synthetic: this thread cannot be decoded")
        return real(db, thread_id, user_author)

    monkeypatch.setattr(codex_history, "thread_records", records)
    assert env.delta()["status"] != "NO_CHANGES"
    settlement, _outcome, digest = env.receipts()[_hist(env)]
    assert settlement == "failed" and len(digest) == 64  # the digest change detection has
    assert env.readable(ASK_U) == [_hist(env, U)]
    assert all(len(r[2]) == 64 for r in env.receipts().values())
    assert [env.delta()["status"] for _ in range(2)] == ["NO_CHANGES"] * 2  # not every run
    monkeypatch.undo()  # its items change (and can be read): the chat is tried again
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    assert env.delta()["status"] != "NO_CHANGES" and env.readable(ASK) == [_hist(env)]


# -- 48: a crash right after a claim, resumed with and without a competitor -----------------------
@pytest.mark.parametrize("resume", ["unchanged", "competitor"])
def test_a_history_claim_without_evidence_is_recovered(env: Env, resume: str,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    real = CodexWorkspaceBinder.claim

    def claim_then_die(self: CodexWorkspaceBinder, conv_id: str, native_id: Any) -> bool:
        real(self, conv_id, native_id)
        raise _Crash

    monkeypatch.setattr(CodexWorkspaceBinder, "claim", claim_then_die)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    hist = _hist(env)
    assert env.claims() == {T: (HISTORY, hist)} and env.receipts() == {} and env.unread(ASK)
    if resume == "competitor":
        rollout(env.home, T, env.repo, ASK, ANSWER, "Only in the rollout.")
    env.delta()
    assert env.claims()[T] == (HISTORY, hist) and env.readable(ASK) == [hist]
    assert env.unread("Only in the rollout.") and env.receipts()[hist][0] == "read"
    assert env.delta()["status"] == "NO_CHANGES"


@pytest.mark.parametrize("resume", ["unchanged", "gone"])
def test_an_other_claim_without_evidence_is_kept(env: Env, resume: str,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, T, env.repo, "The rollout prompt.", ANSWER)
    real = CodexWorkspaceBinder.settle

    def settle_then_die(self: CodexWorkspaceBinder) -> None:
        real(self)
        raise _Crash

    monkeypatch.setattr(CodexWorkspaceBinder, "settle", settle_then_die)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    assert env.claims() == {T: (OTHER, None)}
    if resume == "gone":
        (env.codex / "sessions").rename(env.codex / "gone")
    env.delta()
    assert env.claims() == {T: (OTHER, None)} and env.unread(ASK)
    assert env.receipts()[_hist(env)][0] == "withheld"
    assert bool(env.readable("The rollout prompt.")) is (resume == "unchanged")
    assert env.delta()["status"] == "NO_CHANGES"


# -- 50: a read receipt and what it stands for ----------------------------------------------------
def test_a_read_receipt_is_checked_against_the_events_and_the_projected_text(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.delta()
    hist, other = _hist(env, T), _hist(env, U)
    assert env.delta()["status"] == "NO_CHANGES"
    raw = sqlite3.connect(env.paths.board_path)  # the events are gone, the count is not
    raw.execute("DELETE FROM occurrences WHERE conv_id = ?", (hist,))
    raw.execute("DELETE FROM events WHERE conv_id = ?", (hist,))
    raw.commit()
    raw.close()
    proj = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    proj.execute("UPDATE projection_turns SET text = 'Something else entirely.' "
                 "WHERE conv_id = ? AND turn_index = 1", (other,))  # same count and revision
    proj.commit()
    proj.close()
    assert env.delta()["status"] != "NO_CHANGES"
    assert env.conn.execute("SELECT COUNT(*) FROM events WHERE conv_id = ?",
                            (hist,)).fetchone()[0] == 2
    assert [t for c, t in env.projected() if c == other] == [ASK_U, ANSWER_U]
    assert env.delta()["status"] == "NO_CHANGES"


# -- 51: a claim cannot be replaced ---------------------------------------------------------------
def test_no_statement_replaces_a_claim(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.ingest()
    before = tuple(env.conn.execute("SELECT * FROM codex_thread_claims").fetchone())
    assert env.conn.execute("PRAGMA recursive_triggers").fetchone()[0] == 0
    for statement in (
            "INSERT OR REPLACE INTO codex_thread_claims VALUES (?, 'history', 'H2', 'new')",
            "INSERT OR REPLACE INTO codex_thread_claims VALUES (?, 'other', NULL, 'new')",
            "REPLACE INTO codex_thread_claims VALUES (?, 'other', NULL, 'new')",
            "INSERT OR IGNORE INTO codex_thread_claims VALUES (?, 'other', NULL, 'new')"):
        with immediate(env.conn):
            env.conn.execute(statement, (T,))
        assert tuple(env.conn.execute("SELECT * FROM codex_thread_claims").fetchone()) == before
    with immediate(env.conn):  # another thread is still claimed as usual
        env.conn.execute("INSERT INTO codex_thread_claims VALUES (?, 'other', NULL, 'new')", (V,))
    assert env.claims()[V] == (OTHER, None)
