"""Regressions from the fifth code review of the fifth implementation.

Three disclosures the reviewer reproduced through the real reader and worker paths, each
turned into a repository test. Synthetic stores only (:mod:`codex_thread_fixtures`).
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
    Env,
    T,
    add_items,
    agent,
    prompt_log,
    talk,
    user,
)
from test_codex_thread_second_review import _crash_before_freeze, _no_links
from test_codex_thread_third_review import _hist, _recorded, _searchable

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.pipeline import map_view
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.sources.codex_history import result_text, user_text

SIBLING = "A visible sibling."


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _projection(env: Env) -> sqlite3.Connection:
    return sqlite3.connect(env.paths.state_dir / "projection.sqlite")


def _rendered(env: Env, *, projected: bool = True) -> str:
    """Everything a worker view of the last run renders, and (unless ``projected`` is
    off) everything projected."""
    out: list[str] = [text for _c, text in env.projected()] if projected else []
    proj = open_run_projection(env.paths)
    try:
        for conv_id, idx in env.conn.execute(
                "SELECT conv_id, segment_idx FROM segment_ledger WHERE run_id = ?",
                (env.run_id,)).fetchall():
            turns = map_view.render_map_turns(
                load_view(env.conn, proj, str(env.run_id), str(conv_id), int(idx)))
            out.extend(str(t) for t in turns)
    finally:
        proj.close()
    return "\n".join(out)


# -- 9, 10, 11: a declaration that is written twice ----------------------------------------------
BLOCK = ('{"visibility":"private","type":"text","text":"HIDE_BLOCK_CANARY",'
         '"visibility":"public"}')
WHOLE = ('{"type":"userMessage","id":"i-2","hidden":true,"content":[{"type":"text",'
         '"text":"HIDE_WHOLE_CANARY"}],"hidden":false}')
RESULT = '{"hidden":true,"text":"HIDE_DUP_CANARY","hidden":false}'
VISIBILITY = ('{"visibility":"private","type":"text","text":"HIDE_VISIBILITY_CANARY",'
              '"visibility":"public"}')
CANARIES = ("HIDE_BLOCK_CANARY", "HIDE_WHOLE_CANARY", "HIDE_DUP_CANARY", "HIDE_VISIBILITY_CANARY",
            "HIDE_NESTED_CANARY", "HIDE_TYPE_CANARY")


@pytest.mark.parametrize("encoded", [
    RESULT, VISIBILITY, json.dumps(RESULT), "\ufeff " + VISIBILITY,
    '{"type":"image","text":"HIDE_TYPE_CANARY","type":"text"}',
    '{"content":[{"type":"text","text":"HIDE_NESTED_CANARY","hidden":true,"hidden":false}]}'])
def test_an_encoded_result_that_declares_something_twice_shows_nothing(encoded: str) -> None:
    assert result_text(encoded) == ""
    assert result_text({"content": [{"type": "text", "text": encoded}]}) == ""


@pytest.mark.parametrize("flags", [
    {"hidden": 1.0}, {"hidden": [True]}, {"hidden": {"value": True}}, {"hidden": "maybe"},
    {"hidden": 2}, {"is_hidden": "TRUE "}, {"visible": 0}, {"visible": "no"}, {"visible": []},
    {"visible": "off"}, {"visibility": "secret"}, {"visibility": ["private"]},
    {"visibility": 3}, {"Hidden": 1.0}, {"thought": 1.0}, {"thinking": 2}])
def test_a_visibility_key_with_an_unclear_value_closes_its_object(flags: dict[str, Any]) -> None:
    block = {"type": "text", "text": "HIDE_DUP_CANARY", **flags}
    assert result_text(json.dumps(block)) == ""
    assert result_text({"content": [block, {"type": "text", "text": SIBLING}]}) == SIBLING
    assert user_text([block, {"type": "text", "text": SIBLING}]) == SIBLING


@pytest.mark.parametrize("flags", [
    {"hidden": False}, {"hidden": 0}, {"hidden": "false"}, {"hidden": None}, {"visible": True},
    {"visible": "yes"}, {"visibility": "public"}, {"visibility": None}, {"channel": "final"},
    {"visible": 1}, {"thought": 0}, {"thought": False}])
def test_a_plain_no_still_shows_the_text(flags: dict[str, Any]) -> None:
    assert result_text(json.dumps({"type": "text", "text": SIBLING, **flags})) == SIBLING


def test_an_item_with_an_unclear_visibility_value_is_a_hidden_record(env: Env) -> None:
    """Such an item is treated exactly as one that says ``"hidden": true``: a hidden
    record no worker is shown."""
    env.indexed(T)
    env.history({T: [
        (1, user("i-1", ASK)),
        (2, {"type": "agentMessage", "id": "i-2", "text": "HIDE_CONTROL", "hidden": True}),
        (3, {"type": "agentMessage", "id": "i-3", "text": "HIDE_WHOLE_CANARY", "hidden": 1.0}),
        (4, {"type": "userMessage", "id": "i-4", "visible": 0,
             "content": [{"type": "text", "text": "HIDE_BLOCK_CANARY"}]}),
        (5, agent("i-5", ANSWER))]})
    env.ingest()
    kinds = {str(r[0]): (str(r[1]), str(r[2])) for r in _projection(env).execute(
        "SELECT text, author_kind, message_kind FROM projection_turns")}
    assert kinds["HIDE_WHOLE_CANARY"] == kinds["HIDE_CONTROL"] != kinds[ANSWER]
    assert kinds["HIDE_BLOCK_CANARY"][1] == kinds["HIDE_CONTROL"][1]
    assert kinds["HIDE_BLOCK_CANARY"][0] not in ("human_typed", "human_pasted")
    worker = _rendered(env, projected=False)
    for canary in ("HIDE_CONTROL", "HIDE_WHOLE_CANARY", "HIDE_BLOCK_CANARY"):
        assert canary not in worker
    assert ASK in worker and ANSWER in worker


def test_a_thought_body_beside_a_message_hides_only_itself() -> None:
    """Unchanged by the rule above: a thought body next to visible text is never read,
    and the message it sits beside stays."""
    from aitopsy.sources.codex_history import decode_item

    rows = decode_item({"type": "agentMessage", "id": "i-1", "text": SIBLING,
                        "reasoning": "HIDE_DUP_CANARY", "analysis": {"text": "HIDE_DUP_CANARY"}},
                       "loc", {}, user_author=lambda text: None)  # type: ignore[arg-type]
    assert [r["text"] for r in rows] == [SIBLING] and not any(r.get("privacy") for r in rows)
    hidden = decode_item({"type": "agentMessage", "id": "i-2", "text": "HIDE_DUP_CANARY",
                          "thinking": 1.0}, "loc", {}, user_author=lambda text: None)  # type: ignore[arg-type]
    assert all(r.get("privacy") for r in hidden)


def test_a_sibling_of_an_ambiguous_block_is_still_read() -> None:
    doubled = '{"type":"text","text":"HIDE_DUP_CANARY","hidden":true,"hidden":false}'
    assert result_text(f'[{doubled}, {{"type":"text","text":"{SIBLING}"}}]') == SIBLING
    assert result_text([RESULT, SIBLING]) == SIBLING


def test_content_declared_twice_never_reaches_a_worker(env: Env) -> None:
    env.indexed(T)
    env.history({T: [
        (1, user("i-0", ASK)),
        (2, '{"type":"userMessage","id":"i-1","content":[' + BLOCK
            + ',{"type":"text","text":"' + SIBLING + '"}]}'),
        (3, WHOLE),
        (4, {"type": "mcpToolCall", "id": "i-4", "server": "db", "tool": "query",
             "result": RESULT}),
        (5, {"type": "mcpToolCall", "id": "i-5", "server": "db", "tool": "read",
             "result": {"content": [{"type": "text", "text": VISIBILITY}]}}),
        (6, agent("i-6", ANSWER))]})
    env.ingest()
    shown = _rendered(env)
    for canary in CANARIES:
        assert canary not in shown and not _searchable(env, canary), canary
    assert ASK in shown and SIBLING in shown and ANSWER in shown  # the rest is read


# -- 33: a prompt withdrawn on a write that never froze ------------------------------------------
@pytest.mark.parametrize("recovery", ["log_only", "all_without_index", "log_only_young_run"])
def test_a_prompt_withdrawn_on_an_unfrozen_write_is_not_released_through_the_log(
        env: Env, recovery: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    prompt_log(env.home, [(T, ASK), (T, "Another prompt, only in the log.")])
    _crash_before_freeze(env, monkeypatch)  # persisted and projected, never frozen
    hist = _hist(env)
    assert env.withdraw(ASK) == (hist, 0)  # the operator withdraws the prompt
    if recovery == "log_only":
        env.delta(store_id=env.store_id("history.jsonl"))
    elif recovery == "log_only_young_run":
        with immediate(env.conn):  # as a killed process leaves its run: planned, and young
            env.conn.execute("UPDATE runs SET status = 'PLANNED', created_at = ? WHERE "
                             "run_id = (SELECT run_id FROM codex_thread_undo)", (utc_now_iso(),))
        env.delta(store_id=env.store_id("history.jsonl"))
    else:
        (env.codex / INDEX_DB).unlink()
        env.delta()
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())
    assert env.readable("Another prompt, only in the log.")
    env.indexed(T)  # whatever is read later, the withdrawn prompt stays withdrawn
    env.delta()
    assert env.unread(ASK) and ASK not in "\n".join(env.worker_texts())


def test_an_unwithdrawn_prompt_of_an_undone_write_is_read_from_the_log(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The counterpart: without a withdrawal, the log's copy is the one that is left."""
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    prompt_log(env.home, [(T, ASK)])
    _crash_before_freeze(env, monkeypatch)
    hist = _hist(env)
    (env.codex / INDEX_DB).unlink()
    env.delta()
    assert _recorded(env, hist) == (0, 0)
    assert env.readable(ASK) and hist not in env.readable(ASK)


# -- beyond condition 30: a shielded wrapper that carries a withdrawal of its own ----------------
def test_a_shielded_wrapper_keeps_protecting_what_was_withdrawn_from_it(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    only_t3 = "An answer only the T3 chat holds."
    said = [("user", ASK), ("assistant", only_t3)]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    env.delta()
    hist = _hist(env)
    with immediate(env.conn):  # the prompt is withdrawn on the history owner ...
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    wrapper, _turn = env.withdraw(only_t3)  # ... and the answer on the independent T3 chat
    env.t3("t3-thread", [(T, None)], said)  # its binding is added and cannot be read
    _no_links(monkeypatch)
    env.delta()
    monkeypatch.undo()
    cohorts = {str(r[0]) for r in env.conn.execute(
        "SELECT cohort FROM evidence_suppressions WHERE conv_id = ?", (wrapper,))}
    assert "codex-links-unread" in cohorts and len(cohorts) == 2  # closed, next to its own
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", only_t3))])  # the owner gets the words
    env.delta(harness="codex")
    assert env.unread(only_t3) and only_t3 not in "\n".join(env.worker_texts())
    assert hist in env.blocks()



@pytest.mark.parametrize("withdrawal", ["whole", "same_range"])
def test_what_a_closed_chat_holds_is_never_gained_by_a_history_owner(
        env: Env, withdrawal: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The chat is closed first and withdrawn by the operator afterwards, as a whole or as
    exactly the range this rule recorded: neither leaves a block of its own to tell."""
    only_t3 = "An answer only the T3 chat holds."
    said = [("user", ASK), ("assistant", only_t3)]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    env.delta()
    hist = _hist(env)
    with immediate(env.conn):
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    env.t3("t3-thread", [(T, None)], said)
    _no_links(monkeypatch)
    env.delta()  # the T3 chat repeats the withdrawn prompt: closed
    monkeypatch.undo()
    (wrapper,) = {str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM evidence_suppressions WHERE cohort = 'codex-links-unread'")}
    with immediate(env.conn):  # the operator withdraws it after that
        span = (-1, -1) if withdrawal == "whole" else (0, 1)
        sup.record_evidence(env.conn, wrapper, *span, reason="OPERATOR_RETRACT")
    add_items(env.codex / HISTORY_DB, T, [(3, agent("i-3", only_t3))])
    env.delta(harness="codex")
    assert env.unread(only_t3) and only_t3 not in "\n".join(env.worker_texts())
    assert hist in env.blocks()


def test_a_history_owner_still_grows_beside_a_closed_chat(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The counterpart: a turn the closed chat does not hold is read as before."""
    said = [("user", ASK), ("assistant", ANSWER)]
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], said)
    env.delta()
    hist = _hist(env)
    with immediate(env.conn):
        sup.record_evidence(env.conn, hist, 0, 0, reason="OPERATOR_RETRACT")
    env.t3("t3-thread", [(T, None)], said)
    _no_links(monkeypatch)
    env.delta()
    monkeypatch.undo()
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", "A prompt nobody else holds."))])
    env.delta(harness="codex")
    assert hist not in env.blocks() and env.readable("A prompt nobody else holds.") == [hist]
    assert env.unread(ASK)
