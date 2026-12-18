"""Regressions from the sixth code review of the fifth implementation.

A withdrawal on one copy of a conversation holds on every other copy: four reproductions
of the reviewer, each turned into a repository test through the real ingest, incremental
and worker paths. Synthetic stores only (:mod:`codex_thread_fixtures`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from codex_thread_fixtures import (
    ANSWER,
    ANSWER_U,
    ASK,
    ASK_U,
    HISTORY_DB,
    INDEX_DB,
    Env,
    T,
    U,
    add_items,
    agent,
    prompt_log,
    talk,
    user,
)
from test_codex_thread_second_review import _crash_before_freeze, _no_links
from test_codex_thread_third_review import _hist

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate

PROMPT = "Share the worksheet for tomorrow."
ONLY_T3 = "An answer only the T3 chat holds."


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _worker(env: Env) -> str:
    return "\n".join(env.worker_texts())


# -- 33: the same prompt, written with other blanks ----------------------------------------------
@pytest.mark.parametrize(("in_history", "in_log"), [
    (PROMPT + "\n", PROMPT), (PROMPT, PROMPT + "\n"), ("  " + PROMPT + "\r\n", PROMPT),
    (PROMPT.replace(" ", "  "), PROMPT), (PROMPT, PROMPT.replace(" the ", "\tthe\n")),
    (PROMPT.replace(" ", "\u00a0"), PROMPT), (PROMPT, "\ufeff" + PROMPT.replace("w", "w\u200b")),
    (PROMPT.upper(), PROMPT), (PROMPT, PROMPT.replace("f", "\uff46"))])
@pytest.mark.parametrize("recovery", ["log_only", "all_without_index"])
def test_a_withdrawn_prompt_written_with_other_blanks_is_not_released_through_the_log(
        env: Env, in_history: str, in_log: str, recovery: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: [(1, user("i-1", in_history)), (2, agent("i-2", ANSWER))]})
    prompt_log(env.home, [(T, in_log), (T, "Another prompt, only in the log.")])
    _crash_before_freeze(env, monkeypatch)
    hist = _hist(env)
    with immediate(env.conn):  # the operator withdraws the prompt on the unfrozen write
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    if recovery == "log_only":
        env.delta(store_id=env.store_id("history.jsonl"))
    else:
        (env.codex / INDEX_DB).unlink()
        env.delta()
    shown = _worker(env) + "\n".join(t for _c, t in env.offered())
    assert "worksheet" not in shown
    assert env.readable("Another prompt, only in the log.")


@pytest.mark.parametrize(("in_history", "in_log"), [
    (PROMPT + "\n", PROMPT), (PROMPT, PROMPT + "\n"), (PROMPT.replace(" ", "  "), PROMPT)])
@pytest.mark.parametrize("first", ["history", "log"])
def test_a_prompt_written_with_other_blanks_is_one_prompt_in_either_order(
        env: Env, in_history: str, in_log: str, first: str) -> None:
    """Frozen runs, no interruption: whichever store records the prompt first keeps it,
    and a withdrawal there is not bypassed through the other store."""
    env.indexed(T)
    if first == "history":
        env.history({T: [(1, user("i-1", in_history)), (2, agent("i-2", ANSWER))]})
        env.delta()
        prompt_log(env.home, [(T, in_log)])
    else:
        prompt_log(env.home, [(T, in_log)])
        env.delta()
        env.history({T: [(1, user("i-1", in_history)), (2, agent("i-2", ANSWER))]})
    env.delta()
    holders = {c for c, t in env.offered() if "worksheet" in t}
    assert len(holders) == 1
    (holder,) = holders
    with immediate(env.conn):
        for turn in (0, 1):  # withdraw it where it is (the log chat holds one turn)
            if env.conn.execute("SELECT 1 FROM events WHERE conv_id = ? AND turn_index = ?",
                                (holder, turn)).fetchone() and turn == 0:
                sup.record_evidence(env.conn, holder, 0, 0, reason="OPERATOR_RETRACT")
    env.ingest()
    assert "worksheet" not in _worker(env) + "\n".join(t for _c, t in env.offered())


# -- 33: only a prompt can be another store's prompt ---------------------------------------------
@pytest.mark.parametrize("kind", ["assistant", "tool"])
def test_an_answer_or_tool_output_with_the_words_of_a_prompt_takes_no_prompt(env: Env,
                                                                            kind: str) -> None:
    words = "Run the checks again."
    said = agent("i-2", words) if kind == "assistant" else {
        "type": "functionCallOutput", "id": "i-2", "name": "note", "output": words}
    env.indexed(T)
    env.history({T: [(1, user("i-1", ASK)), (2, said), (3, agent("i-3", ANSWER))]})
    prompt_log(env.home, [(T, words)])
    env.delta()
    hist = _hist(env)
    typed = [c for c, a in env.authors(words) if a.startswith("human")]
    assert typed and hist not in typed  # the typed prompt is read from the log
    assert env.delta()["status"] == "NO_CHANGES"


# -- 30, 31, 47: a withdrawal on a wrapper that is already blocked -------------------------------
def _blocked_wrapper(env: Env) -> tuple[str, str]:
    """History owns T; a T3 chat is recorded on its own and then bound to T: blocked."""
    said = [("user", "A T3 prompt."), ("assistant", ONLY_T3)]
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.t3("t3-thread", [], said)
    env.delta()
    (wrapper,) = env.readable(ONLY_T3)
    env.t3("t3-thread", [(T, None)], said)
    env.delta()
    assert wrapper in env.blocks() and env.unread(ONLY_T3)
    return _hist(env), wrapper


@pytest.mark.parametrize("span", [(1, 1), (0, 1), (-1, -1)])
def test_a_withdrawal_on_a_blocked_wrapper_reaches_the_history_owner(
        env: Env, span: tuple[int, int]) -> None:
    hist, wrapper = _blocked_wrapper(env)
    with immediate(env.conn):  # the operator withdraws on the wrapper, after it was blocked
        sup.record_evidence(env.conn, wrapper, *span, reason="OPERATOR_RETRACT")
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", ONLY_T3))])
    env.delta()
    assert env.unread(ONLY_T3) and ONLY_T3 not in _worker(env)
    assert hist in env.blocks()
    assert env.delta()["status"] == "NO_CHANGES"


def test_a_withdrawal_on_a_blocked_wrapper_is_noticed_by_an_otherwise_idle_run(env: Env) -> None:
    hist, wrapper = _blocked_wrapper(env)
    assert env.delta()["status"] == "NO_CHANGES"
    with immediate(env.conn):
        sup.record_evidence(env.conn, wrapper, 1, 1, reason="OPERATOR_RETRACT")
    env.delta()  # nothing changed in any store: the owner is blocked all the same
    assert hist in env.blocks()
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", ONLY_T3))])
    env.delta()
    assert env.unread(ONLY_T3) and ONLY_T3 not in _worker(env)


def test_a_withdrawal_on_a_blocked_wrapper_reaches_every_thread_it_ever_wrapped(
        env: Env) -> None:
    said = [("user", "A T3 prompt."), ("assistant", ONLY_T3)]
    hist_t, wrapper = _blocked_wrapper(env)
    hist_u = _hist(env, U)
    env.t3("t3-thread", [(T, None), (U, None)], said)  # it is found to wrap U as well
    env.delta(harness="t3_code")
    env.t3("t3-thread", [], said)  # ... and both bindings go away again
    env.delta(harness="t3_code")
    with immediate(env.conn):
        sup.record_evidence(env.conn, wrapper, 1, 1, reason="OPERATOR_RETRACT")
    add_items(env.codex / HISTORY_DB, U, [(3, agent("i-3", ONLY_T3))])
    env.delta()
    assert env.unread(ONLY_T3) and ONLY_T3 not in _worker(env)
    assert {hist_t, hist_u} <= set(env.blocks())


def test_a_blocked_wrapper_without_a_withdrawal_blocks_no_owner(env: Env) -> None:
    """The counterpart: the owner keeps growing beside a blocked wrapper."""
    hist, _wrapper = _blocked_wrapper(env)
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", ONLY_T3))])
    env.delta()
    assert hist not in env.blocks() and env.readable(ONLY_T3) == [hist]


# -- beyond condition 30: a binding only the unreadable snapshot held ----------------------------
def test_a_binding_seen_only_while_links_were_unreadable_is_read_when_they_recover(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    said = [("user", "A T3 prompt."), ("assistant", ONLY_T3)]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    env.delta()
    hist = _hist(env)
    wrapper, _turn = env.withdraw(ONLY_T3)  # withdrawn on the independent T3 chat
    env.t3("t3-thread", [(T, None)], said)  # its binding is added and cannot be read
    _no_links(monkeypatch)
    env.delta()
    monkeypatch.undo()
    env.t3("t3-thread", [], said)  # the binding is removed, and links can be read again
    env.delta()
    assert wrapper in env.blocks()  # the snapshot that could not be read named the thread
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", ONLY_T3))])
    env.delta()
    assert env.unread(ONLY_T3) and ONLY_T3 not in _worker(env)
    assert hist in env.blocks()


def test_the_precaution_cohorts_are_the_ones_this_rule_records() -> None:
    from aitopsy.pipeline import codex_binding as cb

    assert {cb.BLOCK_COHORT, cb.SHIELD_COHORT, cb.UNDO_COHORT} == sup.PRECAUTION_COHORTS


def test_a_withdrawal_of_a_range_a_precaution_holds_takes_the_row_over(env: Env) -> None:
    _hist_conv, wrapper = _blocked_wrapper(env)
    row = env.conn.execute("SELECT cohort FROM evidence_suppressions WHERE conv_id = ? AND "
                           "turn_start = -1", (wrapper,)).fetchone()
    assert row is not None and row[0] in sup.PRECAUTION_COHORTS
    with immediate(env.conn):
        assert sup.record_evidence(env.conn, wrapper, reason="OPERATOR_RETRACT") is True
        assert sup.record_evidence(env.conn, wrapper, reason="OPERATOR_RETRACT") is False
    assert tuple(env.conn.execute(
        "SELECT cohort, reason FROM evidence_suppressions WHERE conv_id = ? AND "
        "turn_start = -1", (wrapper,)).fetchone()) == ("", "OPERATOR_RETRACT")

