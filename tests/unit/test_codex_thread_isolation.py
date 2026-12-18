"""Every other store is read as before (contract E6, conditions 52 to 57).

Synthetic stores only (:mod:`codex_thread_fixtures`). A control board and a board that
also sees a thread-history database read the same synthetic home, so their store ids,
conversation ids and project keys are the same and can be compared directly.
"""

from __future__ import annotations

import importlib
import json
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
    Env,
    T,
    U,
    add_items,
    agent,
    conversation,
    prompt_log,
    rollout,
    talk,
    texts,
    user,
    withheld,
)
from test_antigravity_alias_cli import ASK as ALIAS_ASK
from test_antigravity_alias_cli import REPLY as ALIAS_REPLY
from test_antigravity_alias_cli import _profile

from aitopsy.domain.evidence import AuthorKind
from aitopsy.evidence.lineage_links import is_unknown
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline import ingest_helpers, map_view
from aitopsy.pipeline.codex_binding import COMPETING, HISTORY, MISSING, OTHER
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.sources import codex_history
from aitopsy.sources.codex_history import locator_for

ingest_module = importlib.import_module("aitopsy.pipeline.ingest")


def _thread(n: int) -> str:
    return f"99999999-0000-4000-8000-{n:012d}"


HEADLESS, TOOLS, WRAPPED, BOUND, LOOSE, DUP, PRE, FORK = (_thread(n) for n in range(1, 9))


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _judged(result: Any) -> dict[str, tuple[Any, ...]]:
    """Everything normalization decided about each conversation."""
    return {c.conv_id: (c.label.project_id, c.label.lane, c.source_conv_ids,
                        tuple((e.author, e.kind, e.text) for e in c.events),
                        c.duplicate, c.lineage, c.alias, c.harness)
            for c in result.conversations}


def _states(env: Env, keep: set[str]) -> dict[str, tuple[Any, ...]]:
    return {cid: state for cid, state in env.states().items() if cid in keep}


def _other_stores(home: Path, repo: Path) -> None:
    """Rollouts (one headless, one with tool calls, one wrapped by T3 and the index, copies
    and a fork), and a prompt log with a resolved and an unresolved session."""
    rollout(home, HEADLESS, repo, "Summarise the failing jobs.", "Three failed.",
            originator="codex_exec")
    path = rollout(home, TOOLS, repo, "Run the tests.", "They pass.", hour=11)
    with path.open("a", encoding="utf-8") as fh:
        for payload in (
            {"type": "function_call", "name": "shell", "call_id": "call-1",
             "arguments": json.dumps({"command": ["pytest", "-q"]})},
            {"type": "function_call_output", "call_id": "call-1",
             "output": json.dumps({"output": "2 passed", "metadata": {"exit_code": 0}})}):
            fh.write(json.dumps({"timestamp": "2026-01-02T11:00:09Z", "type": "response_item",
                                 "payload": payload}) + "\n")
    rollout(home, WRAPPED, repo, "Rotate the staging key.", "Rotated.", hour=12)
    rollout(home, BOUND, repo, "A session with a rollout.", "Yes.", hour=13)
    rollout(home, DUP, repo, "Rotate the staging key.", "Rotated.", hour=12,
            sessions="archived_sessions")  # the same turns and times as WRAPPED
    rollout(home, PRE, repo, "Rotate the staging key.", hour=12, sessions="archived_sessions")
    rollout(home, FORK, repo, "Rotate the staging key.", "Rotated.", "And the prod key?",
            "Not yet.", hour=12, sessions="archived_sessions")
    prompt_log(home, [(BOUND, "A prompt of the session with a rollout."),
                      (LOOSE, "A prompt of a session nothing else knows.")])


def _two_boards(tmp_path: Path, root: Path | None = None) -> tuple[Env, Env]:
    control = Env(tmp_path / "control", home=root)
    return control, Env(tmp_path / "with", home=control.home)


# -- 52: the other Codex stores -------------------------------------------------------------------
def test_rollouts_prompt_logs_and_the_index_are_read_as_without_the_history_store(
        tmp_path: Path) -> None:
    control, env = _two_boards(tmp_path)
    try:
        _other_stores(control.home, control.repo)
        control.t3("t3-thread", [(WRAPPED, None)],
                   [("user", "Rotate the staging key."), ("assistant", "Rotated.")])
        rows = [(HEADLESS, "Nightly", str(control.repo), '"exec"'),
                (WRAPPED, "Key rotation", str(control.repo), '"cli"')]
        control.index(rows)
        base = control.ingest()
        before, base_states = _judged(base), control.states()
        base_edges = sorted(tuple(r) for r in control.conn.execute(
            "SELECT src_id, dst_id, kind FROM edges"))
        # the same home gains a history database: an admitted and a withheld thread
        env.index([*rows, (T, "", str(env.repo), '"exec"')])
        env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
        result = env.ingest()
        after = _judged(result)
        mine = {_hist(env, T), _hist(env, U)}
        assert withheld(result) == {_hist(env, U): MISSING} and _hist(env, T) in after
        # every conversation the control board read is identical, piece by piece
        assert {cid: after.get(cid) for cid in before} == before
        assert set(after) - set(before) == {_hist(env, T)}
        assert _states(env, set(base_states)) == base_states
        assert sorted(tuple(r) for r in env.conn.execute(
            "SELECT src_id, dst_id, kind FROM edges")) == base_edges
        assert not set(result.link_duplicates) ^ set(base.link_duplicates)
        # the headless rollout keeps the authorship rollouts always had: only a history
        # thread takes its author from the index
        headless = conversation(result, "Summarise the failing jobs.")
        assert headless.events[0].author is conversation(
            base, "Summarise the failing jobs.").events[0].author
        assert conversation(result, ASK).events[0].author is AuthorKind.HARNESS_INJECTED
        tools = [e for e in conversation(result, "Run the tests.").events
                 if e.author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT)]
        assert len(tools) == 2  # the rollout's own tool records
        bound = conversation(result, "A prompt of the session with a rollout.")
        loose = conversation(result, "A prompt of a session nothing else knows.")
        assert bound.label.project_id == project_key_for_path(str(env.repo))
        assert is_unknown(loose.label.project_id) and not mine & set(bound.source_conv_ids)
    finally:
        control.close()
        env.close()


# -- 53: the prompt log gains no workspace from a history thread ----------------------------------
@pytest.mark.parametrize("log_first", [True, False])
def test_a_history_workspace_never_binds_a_prompt_log_chat(tmp_path: Path, log_first: bool
                                                           ) -> None:
    env = Env(tmp_path)
    try:
        env.indexed(T)  # a blank title: only the index names the workspace
        env.history({T: talk(ASK, ANSWER)})
        if log_first:
            prompt_log(env.home, [(T, "Another prompt, only in the log.")])
        one = env.ingest()
        hist = conversation(one, ASK)
        assert hist.label.project_id == project_key_for_path(str(env.repo))
        if not log_first:  # the history chat is on the board before the log is seen
            prompt_log(env.home, [(T, "Another prompt, only in the log.")])
            one = env.ingest()
        log = conversation(one, "Another prompt, only in the log.")
        assert is_unknown(log.label.project_id) and log.conv_id != hist.conv_id
        (env.codex / INDEX_DB).unlink()  # the index goes away: still no binding from the board
        prompt_log(env.home, [(T, "Another prompt, only in the log."), (T, "And one more.")])
        two = env.ingest()
        assert is_unknown(conversation(two, "And one more.").label.project_id)
        assert env.conn.execute("SELECT project_key FROM conversations WHERE conv_id = ?",
                                (hist.conv_id,)).fetchone()[0] == hist.label.project_id
    finally:
        env.close()


# -- 54: recurrence -------------------------------------------------------------------------------
BLOCK = ("Regenerate the weekly digest from the merged pull requests of the last seven days, "
         "group the entries by component, link every entry to its change, and post the result "
         "to the team channel before the Monday planning meeting.")


@pytest.mark.parametrize("source", ['"exec"', '"cli"', None])
def test_recurrence_in_history_threads_never_reclassifies_a_rollout(
        tmp_path: Path, source: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A paragraph that recurs in headless, interactive or withheld history threads can
    neither strip it from a rollout prompt nor lift or lower what remains."""
    pasted = "\n\n".join([BLOCK] * 40) + "\n\nExplain it."
    threads = [_thread(100 + n) for n in range(6)]
    control, env = _two_boards(tmp_path)
    witnessed: list[str] = []
    real = ingest_helpers.BackstopTracker.observe

    def watch(self: Any, raws: Any) -> Any:
        witnessed.extend(r.conv_id for r in raws)
        return real(self, raws)

    try:
        rollout(control.home, _thread(99), control.repo, pasted, "It collects the changes.")
        base = control.ingest()
        if source is not None:  # ``None``: no index row, so every history thread is withheld
            env.index([(t, "", str(env.repo), source) for t in threads])
        env.history({t: [(1, user("i-1", BLOCK)), (2, agent("i-2", "Posted."))]
                     for t in threads})
        monkeypatch.setattr(ingest_helpers.BackstopTracker, "observe", watch)
        result = env.ingest()
        again = env.ingest()
        mine = {_hist(env, t) for t in threads}
        for run in (result, again):
            rollout_conv = conversation(run, "It collects the changes.")
            assert _judged(run)[rollout_conv.conv_id] == _judged(base)[rollout_conv.conv_id]
        assert not set(witnessed) & mine  # a history chat is never a recurrence witness
        assert (len(withheld(result)) == 6) is (source is None)
    finally:
        control.close()
        env.close()


# -- 55: the index title, and unrelated lineage ---------------------------------------------------
def test_an_index_title_stays_metadata_of_the_index_chat(tmp_path: Path) -> None:
    env = Env(tmp_path)
    try:
        title = "Signing key rotation for staging"
        env.indexed(T, title=title)
        env.history({T: talk(ASK, ANSWER)})
        one = env.ingest()
        hist, index = conversation(one, ASK), conversation(one, title)
        assert index.conv_id == env.chat(f"thread:{T}", INDEX_DB) != hist.conv_id
        assert [e.author for e in index.events] == [AuthorKind.SYSTEM]  # never a typed prompt
        assert env.claims() == {T: (HISTORY, hist.conv_id)}  # the index owns nothing
        assert hist.source_conv_ids == (hist.conv_id,) and index.duplicate is None
        assert not env.conn.execute("SELECT 1 FROM edges").fetchall()  # no link into the island
        assert env.authors(title) == [(index.conv_id, "system")]
        proj = open_run_projection(env.paths)
        try:
            state = env.states()[index.conv_id][0]
            if state == "PENDING":  # were it ever leased, a worker could not quote it
                view = load_view(env.conn, proj, str(env.run_id), index.conv_id, 0)
                assert not any(t.get("quotable") for t in map_view.render_map_turns(view))
            else:
                assert state.startswith("EXCLUDED_")
        finally:
            proj.close()
        assert title not in [t for c, t in env.projected() if c == hist.conv_id]
    finally:
        env.close()


def test_wrappers_duplicates_prefixes_forks_and_aliases_are_judged_as_before(tmp_path: Path
                                                                             ) -> None:
    root = _profile(tmp_path / "shared", [("user", ALIAS_ASK), ("assistant", ALIAS_REPLY)],
                    [(14, ALIAS_ASK), (15, ALIAS_REPLY)])  # an Antigravity alias pair
    control, env = _two_boards(tmp_path, root)
    try:
        _other_stores(control.home, control.repo)
        control.t3("t3-thread", [(WRAPPED, None)],
                   [("user", "Rotate the staging key."), ("assistant", "Rotated.")])
        control.indexed(WRAPPED, title="Key rotation")
        base = control.ingest()
        before = _judged(base)
        assert any(v[4] is not None for v in before.values())  # duplicates exist at all
        assert any(v[6] is not None for v in before.values())  # and a verified alias
        assert any(len(v[2]) > 1 for v in before.values())  # and a wrapper joined to its rollout
        env.index([(WRAPPED, "Key rotation", str(env.repo), '"cli"'),
                   (T, "", str(env.repo), '"cli"')])
        env.history({T: talk("Rotate the staging key.", "Rotated."),  # the neighbours' words
                     U: talk(ASK_U, ANSWER_U)})
        result = env.ingest()
        after = _judged(result)
        hist = _hist(env, T)
        assert withheld(result) == {_hist(env, U): MISSING}, (withheld(result), result.issues)
        assert {cid: after.get(cid) for cid in before} == before
        assert _states(env, set(control.states())) == control.states()
        assert result.link_duplicates == base.link_duplicates
        assert sorted(tuple(r) for r in env.conn.execute("SELECT src_id, dst_id, kind FROM edges")
                      ) == sorted(tuple(r) for r in control.conn.execute(
                          "SELECT src_id, dst_id, kind FROM edges"))
        assert after[hist][2] == (hist,) and after[hist][4:7] == (None, None, None)
        # a withdrawal on a neighbour reaches its proven copies as before, and not the island
        prompt = "Rotate the staging key."
        for board in (control, env):
            cid = board.chat(WRAPPED, "sessions")
            row = board.conn.execute(
                "SELECT c.conv_id, e.turn_index FROM conversations c JOIN events e ON "
                "e.conv_id = c.conv_id WHERE c.metadata_json LIKE ? AND e.turn_index = 0",
                (f"%{cid}%",)).fetchone()
            from aitopsy.board import suppressions as sup
            from aitopsy.board.connection import immediate

            with immediate(board.conn):
                sup.record_evidence(board.conn, str(row[0]), 0, 0, reason="OPERATOR_RETRACT")
        assert [c for c in env.readable(prompt) if c != hist] == control.readable(prompt)
        assert hist in env.readable(prompt)
    finally:
        control.close()
        env.close()


# -- 56: decoding for the digest alone ------------------------------------------------------------
CANARY = "digestcanary-4c1e"


def test_change_detection_decodes_a_withheld_thread_for_its_digest_only(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path)
    decoded: list[str] = []
    normalized: list[str] = []
    witnessed: list[str] = []
    real_records, real_normalize = codex_history.thread_records, ingest_module.normalize_batch
    real_observe = ingest_helpers.BackstopTracker.observe

    def records(db: Any, thread_id: str, user_author: Any) -> Any:
        decoded.append(thread_id)
        return real_records(db, thread_id, user_author)

    def normalize(conversations: Any, **kw: Any) -> Any:
        normalized.extend(t.text for c in conversations for t in c.turns)
        return real_normalize(conversations, **kw)

    def observe(self: Any, raws: Any) -> Any:
        witnessed.extend(t.text for r in raws for t in r.turns)
        return real_observe(self, raws)

    try:
        env.indexed(T)
        env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})  # U: withheld
        env.delta()
        add_items(env.codex / HISTORY_DB, U, [
            (3, user("i-3", f"{CANARY} prompt")), (4, agent("i-4", f"{CANARY} answer")),
            (5, {"type": "commandExecution", "id": "i-5", "command": f"cat {CANARY}",
                 "status": "completed", "exitCode": 0, "aggregatedOutput": f"{CANARY} out"})])
        monkeypatch.setattr(codex_history, "thread_records", records)
        monkeypatch.setattr(ingest_module, "normalize_batch", normalize)
        monkeypatch.setattr(ingest_helpers.BackstopTracker, "observe", observe)
        out = env.delta()
        assert U in decoded  # the store's digest needed its records, in memory
        assert out["status"] != "NO_CHANGES" and CANARY not in json.dumps(out, default=str)
        assert not [t for t in (*normalized, *witnessed) if CANARY in t]
        for path in (env.paths.board_path, env.paths.state_dir / "projection.sqlite"):
            assert CANARY.encode() not in path.read_bytes()
            wal = Path(str(path) + "-wal")
            assert not wal.exists() or CANARY.encode() not in wal.read_bytes()
        assert env.receipts()[_hist(env, U)][0] == "withheld" and env.unread(f"{CANARY} prompt")
        decoded.clear()
        assert env.delta()["status"] == "NO_CHANGES" and decoded == []  # condition 44 again
    finally:
        env.close()


# -- 57: limitations that were there before -------------------------------------------------------
def _wrapped_thread(env: Env) -> str:
    """A thread held by a T3 wrapper, a rollout file and the history database; the prompt is
    withdrawn, the history copy arrives, the rollout file is removed."""
    env.indexed(T)
    path = rollout(env.home, T, env.repo, ASK, ANSWER)
    env.t3("t3-thread", [(T, None)], [("user", ASK), ("assistant", ANSWER)])
    owner = conversation(env.ingest(), ASK)
    assert len(owner.source_conv_ids) == 2
    env.withdraw(ASK)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    assert withheld(env.ingest()) == {_hist(env): COMPETING}
    path.unlink()
    assert withheld(env.ingest()) == {_hist(env): COMPETING}
    return owner.conv_id


def test_the_history_copy_of_a_wrapped_thread_adds_no_copy(tmp_path: Path) -> None:
    env = Env(tmp_path)
    try:
        _wrapped_thread(env)
        hist = _hist(env)
        assert env.claims()[T] == (OTHER, None)
        assert not [text for c, text in env.projected() if c == hist]
        assert LATER not in [text for _c, text in env.projected()]
    finally:
        env.close()


def test_a_t3_wrapper_left_alone_does_not_bring_back_a_withdrawn_turn(tmp_path: Path) -> None:
    env = Env(tmp_path)
    try:
        _wrapped_thread(env)
        assert env.readable(ASK) == []
    finally:
        env.close()


@pytest.mark.parametrize("both", [False, True])
def test_a_rollout_that_moves_between_stores_never_lets_the_history_copy_in(
        tmp_path: Path, both: bool) -> None:
    env = Env(tmp_path)
    try:
        env.indexed(T)
        path = rollout(env.home, T, env.repo, ASK, ANSWER)
        if both:
            rollout(env.home, T, env.repo, ASK, ANSWER, sessions="archived_sessions")
        env.ingest()
        if not both:  # (two rollout stores keep two copies: nothing to withdraw once)
            env.withdraw(ASK)
        env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
        archive = env.codex / "archived_sessions" / "2026" / "01" / "02"
        archive.mkdir(parents=True, exist_ok=True)
        path.replace(archive / path.name)  # Codex archives the rollout
        for _run in range(2):
            result = env.ingest()
            hist = _hist(env)
            assert withheld(result) == {hist: COMPETING} and LATER not in texts(result)
            assert env.claims() == {T: (OTHER, None)}  # no transfer to the history copy
            assert env.states()[hist][:2] == ("EXCLUDED_USER", None)  # no lineage at all
        assert env.unread(LATER) and not [c for c, _t in env.projected() if c == hist]
    finally:
        env.close()
