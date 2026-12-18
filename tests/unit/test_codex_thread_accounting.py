"""The island and the accounting of thread-history chats (contract conditions 32, 34 to 39).

Synthetic stores only (:mod:`codex_thread_fixtures`).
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
    V,
    add_items,
    agent,
    conversation,
    rollout,
    talk,
    texts,
    user,
    withheld,
)

from aitopsy.board.connection import immediate
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.evidence import projection
from aitopsy.evidence.normalize import normalize_batch
from aitopsy.pipeline import ingest_helpers
from aitopsy.pipeline.codex_binding import (
    COMPETING,
    CONFLICTING,
    INCOMPLETE,
    MISSING,
    MOVED,
    MULTI,
    REASONS,
    RESTRICTED,
)
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import _seed_withheld, load_view
from aitopsy.sources import codex_history
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.codex_history import locator_for

ingest_module = importlib.import_module("aitopsy.pipeline.ingest")


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _thread(n: int) -> str:
    return f"ffffffff-0000-4000-8000-{n:012d}"


# -- 32: the island -------------------------------------------------------------------------------
PAIR = (ASK, ANSWER)
SAME, PREFIX, LONGER, FORKED, TWIN = (_thread(n) for n in range(1, 6))


def _neighbours(env: Env, *, fillers: int = 0) -> None:
    """Other sessions with the same words as the history thread, turn for turn."""
    rollout(env.home, SAME, env.repo, *PAIR)  # identical turns and timestamps
    rollout(env.home, PREFIX, env.repo, ASK, hour=11)  # a strict prefix
    rollout(env.home, LONGER, env.repo, *PAIR, LATER, "Updated.", hour=12)  # an extension
    rollout(env.home, FORKED, env.repo, *PAIR, "Another ending.", "Yes.", hour=13)
    for n in range(fillers):  # enough chats to cross the 250-chat flush boundary
        rollout(env.home, _thread(1000 + n), env.repo, f"Filler prompt {n}.", "Noted.",
                hour=14 + n % 8)


def _dispositions(result: Any, skip: set[str]) -> list[tuple[Any, ...]]:
    """How each conversation was judged, named by its words (ids differ between boards):
    ``(turns, duplicate state, turns of its duplicate root, turns of its fork root)``."""
    words = {c.conv_id: tuple(e.text for e in c.events) for c in result.conversations}
    return sorted((
        (words[c.conv_id], None if c.duplicate is None else c.duplicate.state.value,
         None if c.duplicate is None else words.get(c.duplicate.lineage_of, "elsewhere"),
         None if c.lineage is None else words.get(c.lineage.of, "elsewhere"))
        for c in result.conversations if c.conv_id not in skip), key=repr)


@pytest.mark.parametrize("fillers", [0, 255])
def test_a_history_chat_is_tied_to_no_other_conversation(tmp_path: Path, fillers: int,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    control = Env(tmp_path / "control")
    env = Env(tmp_path / "with")
    seen: list[list[Any]] = []

    def spy(conversations: Any, **kw: Any) -> Any:
        seen.append(list(conversations))
        return normalize_batch(conversations, **kw)

    try:
        for each in (control, env):
            _neighbours(each, fillers=fillers)
            each.indexed(T, TWIN, title="Key rotation")  # titled: an index metadata chat too
        before = [control.ingest(), control.ingest()]
        env.history({T: talk(*PAIR), TWIN: talk(*PAIR)}, step=1000)  # the rollout's own times
        monkeypatch.setattr(ingest_module, "normalize_batch", spy)
        runs = [env.ingest(), env.ingest()]  # normalized, then reused unchanged
        monkeypatch.undo()
        mine = {_hist(env, T), _hist(env, TWIN)}
        islands = [batch for batch in seen if any(r.conv_id in mine for r in batch)]
        assert len(islands) == 2 and all(len(batch) == 1 for batch in islands)  # alone
        for (raw,) in islands:
            assert (raw.native_id, raw.provider_session_id, raw.delegation_id) == (None,) * 3
            assert raw.links == () and raw.cwd is not None
        for result, base in zip(runs, before, strict=True):
            for cid in mine:  # its own identity, its own source, no proof of any kind
                (conv,) = (c for c in result.conversations if c.conv_id == cid)
                assert conv.source_conv_ids == (cid,)
                assert (conv.duplicate, conv.lineage, conv.alias) == (None, None, None)
            assert not set(result.link_duplicates) & mine
            assert not set(result.link_duplicates.values()) & mine
            # the neighbours are judged exactly as on a board without the history database
            assert _dispositions(result, mine) == _dispositions(base, set())
            assert not any(root in mine for c in result.conversations if c.conv_id not in mine
                           for root in (c.duplicate and c.duplicate.lineage_of,
                                        c.lineage and c.lineage.of))
        assert not env.conn.execute(
            f"SELECT 1 FROM edges WHERE src_id IN ({','.join('?' * 2)}) OR dst_id IN "
            f"({','.join('?' * 2)})", (*mine, *mine)).fetchall()
        for cid in mine:
            meta = json.loads(env.conn.execute("SELECT metadata_json FROM conversations WHERE "
                                               "conv_id = ?", (cid,)).fetchone()[0])
            assert meta["source_conv_ids"] == [cid]
            assert not {"lineage", "duplicate", "alias"} & set(meta)
        # the same words withdrawn in one conversation stay available in the unrelated ones
        same = env.chat(SAME, "sessions")
        ((turn,),) = env.conn.execute(
            "SELECT turn_index FROM events WHERE conv_id = ? AND author_kind LIKE 'human%'",
            (same,)).fetchall()
        with immediate(env.conn):
            from aitopsy.board import suppressions as sup

            sup.record_evidence(env.conn, same, turn, turn, reason="OPERATOR_RETRACT")
        assert mine <= set(env.readable(ASK)) and same not in env.readable(ASK)
        hist_turn = env.conn.execute("SELECT turn_index FROM events WHERE conv_id = ? ORDER BY "
                                     "turn_index", (_hist(env, T),)).fetchone()[0]
        with immediate(env.conn):
            sup.record_evidence(env.conn, _hist(env, T), hist_turn, hist_turn,
                                reason="OPERATOR_RETRACT")
        assert _hist(env, TWIN) in env.readable(ASK) and _hist(env, T) not in env.readable(ASK)
    finally:
        control.close()
        env.close()


def test_a_chat_of_another_harness_with_the_same_native_id_changes_nothing(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(*PAIR)})
    project = env.home / ".claude" / "projects" / "demo-project"
    project.mkdir(parents=True)
    (project / f"{T}.jsonl").write_text(json.dumps(
        {"type": "user", "sessionId": T, "cwd": str(env.repo),
         "message": {"role": "user", "content": "A Claude session that happens to share the id."}}
    ) + "\n", encoding="utf-8")
    one = env.ingest()
    hist = conversation(one, ASK)
    assert hist.conv_id == _hist(env) and hist.source_conv_ids == (hist.conv_id,)
    other = conversation(one, "A Claude session that happens to share the id.")
    assert other.conv_id != hist.conv_id and hist.conv_id not in other.source_conv_ids
    assert not withheld(one) and other.duplicate is None


# -- 34: the exact disposition of a withheld chat -------------------------------------------------
def _scenario(env: Env, reason: str) -> str:
    """Bring one chat to be withheld for ``reason`` in the last run; its conversation id."""
    env.history({T: talk(ASK, ANSWER)})
    if reason == MISSING:
        env.indexed(U)
    elif reason == CONFLICTING:
        env.index([(T, "", str(env.repo), '"cli"'), (T, "", str(env.other), '"cli"')])
    elif reason == RESTRICTED:
        env.index([(T, "", str(env.client), '"cli"')])
    elif reason == MOVED:
        env.indexed(T)
        env.ingest()
        env.index([(T, "", str(env.other), '"cli"')])
    elif reason == INCOMPLETE:
        env.indexed(T)
        env.ingest(adapters={"codex": CodexAdapter()})  # the index is known to the board
        only = CodexAdapter()
        only.candidate_paths = lambda roots: [env.codex / HISTORY_DB]
        env.ingest(adapters={"codex": only})
        return _hist(env)
    elif reason == COMPETING:
        env.indexed(T)
        rollout(env.home, T, env.repo, ASK, ANSWER)
    elif reason == MULTI:
        env.indexed(T, U)
        env.ingest()
        rollout(env.home, U, env.repo, ASK_U, ANSWER_U)
        env.t3("t3-thread", [(T, None), (U, None)], [("user", ASK), ("assistant", ANSWER)])
        result = env.ingest()
        return next(c for c, why in withheld(result).items() if why == MULTI)
    env.ingest()
    return _hist(env)


@pytest.mark.parametrize("reason", sorted(REASONS))
def test_a_withheld_chat_is_excluded_by_policy_with_one_segment_and_no_lineage(
        env: Env, reason: str) -> None:
    conv_id = _scenario(env, reason)
    run = env.run_id
    chat = env.conn.execute("SELECT state, lineage_of, reason, turn_count, segment_count FROM "
                            "chat_ledger WHERE run_id = ? AND conv_id = ?",
                            (run, conv_id)).fetchall()
    segments = env.conn.execute(
        "SELECT state, lineage_of, reason, source_rev, pack_id, turn_start, turn_end FROM "
        "segment_ledger WHERE run_id = ? AND conv_id = ?", (run, conv_id)).fetchall()
    assert [tuple(r) for r in chat] == [("EXCLUDED_USER", None, f"withheld:{reason}", 1, 1)]
    assert [tuple(r) for r in segments] == [
        ("EXCLUDED_USER", None, f"withheld:{reason}", None, None, 0, 1)]
    env.finish(run)
    report = env.verify(run)
    assert report["ok"], report["violations"]
    acct = report["accounting"]
    assert acct["UNACCOUNTED"] == 0 and not acct["dangling_lineage"] and acct["ok"]
    assert not env.conn.execute("SELECT 1 FROM work_packs WHERE run_id = ? AND units_json LIKE ?",
                                (run, f"%{conv_id}%")).fetchall()  # no map pack, no inference
    assert not env.conn.execute("SELECT 1 FROM run_evidence_pins WHERE run_id = ? AND "
                                "conv_id = ?", (run, conv_id)).fetchall()


def test_an_unknown_withholding_reason_is_refused(env: Env) -> None:
    env.indexed(U)
    env.history({T: talk(ASK, ANSWER)})
    env.ingest()
    with pytest.raises(UsageError):
        _seed_withheld(env.conn, str(env.run_id), _hist(env), "because")


# -- 35: nothing of a withheld chat is evidence ---------------------------------------------------
CANARIES = {"prompt": "canary-prompt-7f3a", "answer": "canary-answer-91bd",
            "tool": "canary-tool-55c2", "title": "canary-title-0e8f"}


def _mentions(env: Env, needle: str) -> list[str]:
    """Every ``table.column`` of the board or the projection whose text holds ``needle``."""
    found = []
    for path in (env.paths.board_path, env.paths.state_dir / "projection.sqlite"):
        db = sqlite3.connect(path)
        try:
            for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
                try:
                    rows = db.execute(f'SELECT * FROM "{table}"').fetchall()
                except sqlite3.Error:
                    continue  # a virtual table's shadow
                if any(isinstance(v, str | bytes) and needle in (
                        v if isinstance(v, str) else v.decode("utf-8", "replace"))
                       for row in rows for v in row):
                    found.append(table)
        finally:
            db.close()
    return found


def test_a_withheld_chat_leaves_no_evidence_anywhere(env: Env, monkeypatch: pytest.MonkeyPatch
                                                     ) -> None:
    witnessed: list[str] = []
    real = ingest_helpers.BackstopTracker.observe

    def watch(self: Any, raws: Any) -> Any:
        witnessed.extend(r.conv_id for r in raws)
        return real(self, raws)

    monkeypatch.setattr(ingest_helpers.BackstopTracker, "observe", watch)
    env.indexed(U, V)  # T has no workspace: withheld
    env.history({
        T: [(1, user("i-1", CANARIES["prompt"])), (2, agent("i-2", CANARIES["answer"])),
            (3, {"type": "commandExecution", "id": "i-3", "command": "cat notes",
                 "status": "completed", "exitCode": 0, "aggregatedOutput": CANARIES["tool"]})],
        V: talk(ASK_U, ANSWER_U)})  # V becomes the owner of its thread
    one = env.ingest()
    # ... and a wrapper titled with a canary turns up for V afterwards: a late arrival
    env.t3("t3-thread", [(V, None)], [("user", CANARIES["prompt"]), ("assistant", "Yes.")])
    db = sqlite3.connect(env.home / ".t3" / "userdata" / "state.sqlite")
    db.execute("UPDATE projection_threads SET title = ?", (CANARIES["title"],))
    db.execute("UPDATE orchestration_events SET payload_json = ?",
               (json.dumps({"title": CANARIES["title"]}),))
    db.commit()
    db.close()
    two = env.ingest()
    held = withheld(two)
    assert held[_hist(env)] == MISSING and COMPETING in held.values() and len(held) == 2
    for needle in CANARIES.values():
        assert _mentions(env, needle) == [], needle  # no event, episode, title or text
    assert env.unread(*CANARIES.values()) and not set(witnessed) & set(held)
    proj = open_run_projection(env.paths)
    try:
        assert not projection.search(proj, "canary", project_id=None, lane=PrivacyLane.PRIVATE)
    finally:
        proj.close()
    for conv_id in held:  # what the board may hold: ids, the store, the locator, the reason
        row = env.conn.execute("SELECT title, turn_count, metadata_json FROM conversations "
                               "WHERE conv_id = ?", (conv_id,)).fetchone()
        assert row[0] is None and row[1] == 0 and json.loads(row[2]) == {"withheld": held[conv_id]}
        assert not env.conn.execute("SELECT 1 FROM events WHERE conv_id = ?",
                                    (conv_id,)).fetchall()
    assert env.receipts()[_hist(env)][0] == "withheld" and len(env.receipts()[_hist(env)][2]) == 64
    assert not withheld(one).keys() - {_hist(env)}  # the first run withheld that chat alone


def test_withholding_a_recorded_chat_never_blanks_its_evidence(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    hist = conversation(env.ingest(), ASK).conv_id
    recorded = env.evidence(hist)
    (env.codex / "state_5.sqlite").unlink()
    two = env.ingest()
    assert withheld(two) == {hist: MISSING} and env.evidence(hist) == recorded
    assert recorded[0][2] == 2 and any(i["code"] == "recorded_evidence_kept" for i in two.issues)


# -- 36: the I13 exemption is narrow --------------------------------------------------------------
def _i13(env: Env) -> list[str]:
    return env.verify()["invariants"]["I13"]["violations"]


def _placeholder_run(env: Env) -> tuple[str, str]:
    """A frozen run with one valid placeholder and one admitted conversation."""
    env.indexed(U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.ingest()
    return _hist(env, T), _hist(env, U)


def _drop_projection(env: Env, conv_id: str) -> None:
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    db.execute("DELETE FROM projection_turns WHERE conv_id = ?", (conv_id,))
    db.commit()
    db.close()


def _ledger(env: Env, table: str, conv_id: str, **values: Any) -> None:
    sets = ", ".join(f"{k} = ?" for k in values)
    with immediate(env.conn):
        env.conn.execute(f"UPDATE {table} SET {sets} WHERE run_id = ? AND conv_id = ?",
                         (*values.values(), env.run_id, conv_id))


def test_only_the_exact_placeholder_shape_is_exempt_from_projection_completeness(env: Env
                                                                                 ) -> None:
    placeholder, admitted = _placeholder_run(env)
    assert _i13(env) == []  # a valid placeholder has no projection, by definition

    def flagged(conv_id: str) -> bool:
        return any(conv_id in message for message in _i13(env))

    reason = f"withheld:{MISSING}"
    _ledger(env, "chat_ledger", placeholder, reason="withheld:whatever")  # an unknown reason
    _ledger(env, "segment_ledger", placeholder, reason="withheld:whatever")
    assert flagged(placeholder)
    _ledger(env, "chat_ledger", placeholder, reason=reason)  # chat and segment disagree
    assert flagged(placeholder)
    _ledger(env, "segment_ledger", placeholder, reason=reason)
    assert not flagged(placeholder)
    _ledger(env, "segment_ledger", placeholder, state="EXCLUDED_PRIVATE_DEFERRED")
    assert flagged(placeholder)
    _ledger(env, "segment_ledger", placeholder, state="EXCLUDED_USER")
    _ledger(env, "chat_ledger", placeholder, turn_count=2)  # more than one accounting turn
    assert flagged(placeholder)
    _ledger(env, "chat_ledger", placeholder, turn_count=1)
    _ledger(env, "segment_ledger", placeholder, lineage_of=admitted)  # a lineage pointer
    assert flagged(placeholder)
    _ledger(env, "segment_ledger", placeholder, lineage_of=None)
    assert not flagged(placeholder)

    # an ordinary conversation is never exempt, whatever its reason says
    _drop_projection(env, admitted)
    assert flagged(admitted)  # projected 0 of its turns
    _ledger(env, "chat_ledger", admitted, reason=reason)  # the prefix on another state
    assert flagged(admitted)
    _ledger(env, "chat_ledger", admitted, state="EXCLUDED_USER", reason="user exclusion")
    _ledger(env, "segment_ledger", admitted, state="EXCLUDED_USER", reason="user exclusion")
    assert flagged(admitted)  # an ordinary user exclusion with a missing projection
    _ledger(env, "chat_ledger", admitted, reason=reason)
    _ledger(env, "segment_ledger", admitted, reason=reason)
    assert flagged(admitted)  # two turns and a pinned revision: not a placeholder


# -- 37: a placeholder is no view -----------------------------------------------------------------
@pytest.mark.parametrize("recorded", [False, True])
def test_a_withheld_segment_cannot_be_loaded_as_a_view(env: Env, recorded: bool) -> None:
    env.history({T: talk(ASK, ANSWER)})
    first = None
    if recorded:  # projected by an earlier run, then withheld
        env.indexed(T)
        env.ingest()
        first = env.run_id
        (env.codex / "state_5.sqlite").unlink()
    two = env.ingest()
    hist = _hist(env)
    assert withheld(two) == {hist: MISSING}
    proj = open_run_projection(env.paths)
    try:
        for kw in ({}, {"tail_only": True}, {"reader_lane": "private"},
                   {"tail_only": True, "reader_lane": "private"}):
            with pytest.raises(PolicyBlockedError) as caught:
                load_view(env.conn, proj, str(env.run_id), hist, 0, **kw)
            assert caught.value.details["rule"] == "withheld_chat"
        if first:  # the frozen earlier run keeps its own pin and protections
            view = load_view(env.conn, proj, first, hist, 0)
            assert [t[2] for t in view.turns] == [ASK, ANSWER]
            env.withdraw(ANSWER)
            assert [t[2] for t in load_view(env.conn, proj, first, hist, 0).turns] == [ASK]
    finally:
        proj.close()


# -- 38: empty, damaged and isolated failures -----------------------------------------------------
EMPTY_T, UNKNOWN_T, BROKEN_T, MIXED_T, RAISES_T, NORM_T, HELD_EMPTY_T, HIDDEN_T, TOOLS_T = (
    _thread(n) for n in range(20, 29))


def test_empty_damaged_and_failing_chats_are_accounted_for_what_they_are(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (T, EMPTY_T, UNKNOWN_T, BROKEN_T, MIXED_T, RAISES_T, NORM_T, HIDDEN_T, TOOLS_T)
    env.indexed(*admitted)
    env.history({
        T: talk(ASK, ANSWER),
        UNKNOWN_T: [(1, {"type": "futureThing", "id": "i-1", "payload": {"x": 1}})],
        BROKEN_T: [(1, "{not json"), (2, "[1, 2")],
        MIXED_T: [(1, user("i-1", ASK_U)), (2, "{not json"), (3, agent("i-3", ANSWER_U))],
        RAISES_T: talk("A prompt whose thread cannot be decoded.", "Never read."),
        NORM_T: talk("A prompt that fails to normalize.", "Never recorded."),
        HIDDEN_T: [(1, {"type": "agentMessage", "id": "i-1", "text": "A hidden note.",
                        "hidden": True})],
        TOOLS_T: [(1, {"type": "commandExecution", "id": "i-1", "command": "ls",
                       "status": "completed", "exitCode": 0, "aggregatedOutput": "a b"})],
    }, turn_only=(EMPTY_T, HELD_EMPTY_T))
    real_records = codex_history.thread_records

    def records(db: Any, thread_id: str, user_author: Any) -> Any:
        if thread_id == RAISES_T:
            raise ValueError("synthetic: this thread cannot be decoded")
        return real_records(db, thread_id, user_author)

    def normalize(conversations: Any, **kw: Any) -> Any:
        if any("fails to normalize" in t.text for c in conversations for t in c.turns):
            raise ValueError("synthetic: this chat cannot be normalized")
        return normalize_batch(conversations, **kw)

    monkeypatch.setattr(codex_history, "thread_records", records)
    monkeypatch.setattr(ingest_module, "normalize_batch", normalize)
    one = env.ingest()
    monkeypatch.undo()
    ids = {name: _hist(env, t) for name, t in (
        ("ok", T), ("empty", EMPTY_T), ("unknown", UNKNOWN_T), ("broken", BROKEN_T),
        ("mixed", MIXED_T), ("raises", RAISES_T), ("norm", NORM_T),
        ("held", HELD_EMPTY_T), ("hidden", HIDDEN_T), ("tools", TOOLS_T))}
    states = {name: env.states()[cid][0] for name, cid in ids.items()}
    assert states == {
        "ok": "PENDING", "empty": "EXCLUDED_EMPTY", "unknown": "EXCLUDED_EMPTY",
        "broken": "UNPARSEABLE", "mixed": "PENDING", "raises": "UNPARSEABLE",
        "norm": "UNPARSEABLE", "held": "EXCLUDED_USER", "hidden": "EXCLUDED_EMPTY",
        "tools": "EXCLUDED_EMPTY"}
    reasons = {name: str(env.conn.execute(
        "SELECT COALESCE(s.reason, c.reason, '') FROM chat_ledger c LEFT JOIN segment_ledger s "
        "ON s.run_id = c.run_id AND s.conv_id = c.conv_id AND s.segment_idx = 0 WHERE "
        "c.run_id = ? AND c.conv_id = ?", (env.run_id, cid)).fetchone()[0])
        for name, cid in ids.items()}
    assert reasons["held"] == f"withheld:{MISSING}"
    assert reasons["hidden"].startswith("hidden_only") and reasons["tools"].startswith("tool_only")
    assert "2 unreadable rows" in reasons["broken"]
    mixed = conversation(one, ASK_U)
    assert [e.text for e in mixed.events if e.text in (ASK_U, ANSWER_U)] == [ASK_U, ANSWER_U]
    assert [i["rows"] for i in one.issues if i.get("code") == "damaged_rows"
            and i.get("conv_id") == ids["mixed"]] == [1]
    assert ASK in texts(one)  # a failing chat takes no other chat with it
    settled = {name: env.receipts()[cid][0] for name, cid in ids.items()}
    assert settled == {"ok": "read", "empty": "empty", "unknown": "empty", "broken": "failed",
                       "mixed": "read", "raises": "failed", "norm": "failed",
                       "held": "withheld", "hidden": "read", "tools": "read"}
    assert env.unread("Never read.", "Never recorded.")
    env.finish()
    assert env.verify()["ok"]


# -- 39: coverage and withdrawals -----------------------------------------------------------------
def test_a_mixed_run_is_fully_accounted_and_passes_every_invariant(env: Env) -> None:
    env.index([(T, "", str(env.repo), '"cli"'), (U, "", str(env.client), '"cli"')])
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U), V: talk(LATER, "Done.")},
                turn_only=(_thread(40),))
    rollout(env.home, _thread(41), env.repo, "A rollout session.", "Yes.")
    rollout(env.home, _thread(42), env.repo, "A wrapped session.", "Yes.", hour=11)
    env.t3("t3-thread", [(_thread(42), None)],
           [("user", "A wrapped session."), ("assistant", "Yes.")])
    one = env.ingest()
    env.finish()
    report = env.verify()
    assert report["ok"], report["violations"]
    acct = report["accounting"]
    assert acct["UNACCOUNTED"] == 0 and not acct["dangling_lineage"] and acct["ok"]
    listed = {str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM chat_ledger WHERE run_id = ?", (env.run_id,))}
    assert set(withheld(one)) <= listed and {c.conv_id for c in one.conversations} <= listed
    assert not env.conn.execute(  # no lineage pointer on, or to, a thread-history chat
        "SELECT 1 FROM segment_ledger WHERE run_id = ? AND lineage_of IS NOT NULL AND "
        "(conv_id IN (SELECT conv_id FROM codex_thread_receipts) OR lineage_of IN "
        "(SELECT conv_id FROM codex_thread_receipts))", (env.run_id,)).fetchall()


def test_a_withdrawal_follows_its_turn_through_refreshes_of_a_history_chat(env: Env) -> None:
    env.indexed(T)
    env.history({T: [(10, user("i-10", ASK)), (20, agent("i-20", ANSWER)),
                     (30, user("i-30", LATER))]})
    hist = conversation(env.ingest(), ASK).conv_id
    proj = open_run_projection(env.paths)
    try:
        (ref,) = (r[0] for r in proj.execute(
            "SELECT span_ref FROM projection_turns WHERE conv_id = ? AND text = ?",
            (hist, ANSWER)))
        resolved = projection.resolve_span_ref(
            proj, ref, project_id=conversation(env.ingest(), ASK).label.project_id,
            lane=PrivacyLane.LOCAL_ONLY)
        assert resolved.text == ANSWER  # a real, digest-verified span of the projection
    finally:
        proj.close()
    env.withdraw(ANSWER)
    add_items(env.codex / HISTORY_DB, T, [(40, agent("i-40", "Appended."))])
    env.ingest()
    assert env.unread(ANSWER) and env.readable("Appended.") == [hist]
    add_items(env.codex / HISTORY_DB, T, [(15, agent("i-15", "Inserted before it."))])
    env.ingest()  # the withdrawn turn moved one position down: blocked there as well, and
    assert env.unread(ANSWER, "Inserted before it.")  # the earlier block is never dropped
    assert env.readable(ASK) == [hist] and env.readable(LATER) == [hist]
    db = sqlite3.connect(env.codex / HISTORY_DB)  # the withdrawn turn itself is rewritten
    db.execute("UPDATE thread_items SET item_json = ? WHERE thread_id = ? AND item_id = 'i-20'",
               (json.dumps(agent("i-20", "Rotated; the old key is revoked today.")), T))
    db.commit()
    db.close()
    env.ingest()
    # an exact relocation cannot be proven: the existing rule withholds the conversation whole
    assert not [c for c, _text in env.offered() if c == hist]
