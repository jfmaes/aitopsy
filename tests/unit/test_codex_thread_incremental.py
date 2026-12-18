"""Receipts, incremental runs and recovery (contract E5, conditions 40 to 51).

Synthetic stores only (:mod:`codex_thread_fixtures`). The incremental runs are the real
runner with its ledger and cursor finalization.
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
    Env,
    T,
    U,
    V,
    add_items,
    agent,
    fixture_adapters,
    rollout,
    talk,
    user,
)

from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.codex_binding import (
    COMPETING,
    HISTORY,
    INCOMPLETE,
    MISSING,
    OTHER,
    RESTRICTED,
    CodexWorkspaceBinder,
    Verdict,
    record_receipts,
)
from aitopsy.policy import restricted as rs
from aitopsy.sources import codex_history
from aitopsy.sources._util import conv_id_for
from aitopsy.sources.codex_history import locator_for

delta_module = importlib.import_module("aitopsy.pipeline.delta")
ingest_module = importlib.import_module("aitopsy.pipeline.ingest")
SECOND = "thread_history_2.sqlite"
EMPTY_T = "ffffffff-0000-4000-8000-000000000050"


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _idle(env: Env, **kw: Any) -> bool:
    return env.delta(**kw)["status"] == "NO_CHANGES"


def _update_item(env: Env, thread: str, item_id: str, item: dict[str, Any]) -> None:
    db = sqlite3.connect(env.codex / HISTORY_DB)
    db.execute("UPDATE thread_items SET item_json = ? WHERE thread_id = ? AND item_id = ?",
               (json.dumps(item), thread, item_id))
    db.commit()
    db.close()


def _settled(env: Env, thread: str = T) -> str:
    return env.receipts().get(_hist(env, thread), ("none",))[0]


def _prompt_author(env: Env, text: str) -> set[str]:
    return {author for _conv, author in env.authors(text)}


def _reason(env: Env, conv_id: str) -> str:
    row = env.conn.execute("SELECT reason FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
                           (env.run_id, conv_id)).fetchone()
    return "" if row is None else str(row[0] or "")


# -- 40: the migration, and what a receipt is -----------------------------------------------------
TABLES = ("codex_thread_claims", "codex_thread_blocks", "codex_prompt_claims",
          "codex_thread_receipts", "codex_thread_state", "codex_thread_undo", "codex_thread_wraps")


def test_the_migration_adds_the_ownership_tables_to_a_fresh_and_to_a_released_board(env: Env
                                                                                    ) -> None:
    def tables(conn: sqlite3.Connection) -> set[str]:
        return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master")}

    assert set(TABLES) <= tables(env.conn)  # a fresh board
    env.indexed(U)
    rollout(env.home, T, env.repo, ASK, ANSWER)
    env.ingest()
    kept = [tuple(r) for r in env.conn.execute("SELECT conv_id, turn_count FROM conversations")]
    env.conn.close()
    db = sqlite3.connect(env.paths.board_path)  # back to the released schema
    db.execute("DROP TRIGGER codex_thread_claims_no_delete")
    for name in TABLES:
        db.execute(f"DROP TABLE {name}")
    db.execute("DELETE FROM schema_migrations WHERE version >= 15")
    db.commit()
    db.close()
    for _again in range(2):  # the real migration; a second open changes nothing
        env.conn = open_board(env.paths.board_path)
        assert set(TABLES) <= tables(env.conn)
        assert [tuple(r) for r in env.conn.execute(
            "SELECT conv_id, turn_count FROM conversations")] == kept
        assert env.conn.execute("PRAGMA foreign_key_check").fetchall() == []
        versions = [r[0] for r in env.conn.execute("SELECT version FROM schema_migrations")]
        assert versions.count(15) == 1
        env.conn.close()
    env.conn = open_board(env.paths.board_path)


def test_a_claim_is_immutable_and_a_receipt_is_per_raw_chat(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.history({T: talk(ASK, ANSWER)}, SECOND)
    env.ingest()
    first, second, other = _hist(env), _hist(env, T, SECOND), _hist(env, U)
    receipts = env.receipts()
    assert len({first, second, other}) == 3 and set(receipts) == {first, second, other}
    assert sorted(r[0] for r in (receipts[first], receipts[second])) == ["read", "withheld"]
    stores = dict(env.conn.execute("SELECT conv_id, store_id FROM codex_thread_receipts"))
    assert stores[first] != stores[second] and stores[first] == stores[other]
    before = {cid: env.conn.execute("SELECT updated_at FROM codex_thread_receipts WHERE "
                                    "conv_id = ?", (cid,)).fetchone()[0] for cid in receipts}
    with immediate(env.conn):  # replacing one settlement touches that chat only
        record_receipts(env.conn, str(env.run_id), [(other, stores[other], "failed", "o", "d")])
    assert env.receipts()[other] == ("failed", "o", "d")
    assert {c: env.receipts()[c] for c in (first, second)} == {c: receipts[c]
                                                               for c in (first, second)}
    assert before[first] == env.conn.execute(
        "SELECT updated_at FROM codex_thread_receipts WHERE conv_id = ?", (first,)).fetchone()[0]

    claim = env.conn.execute("SELECT owner, owner_conv_id, claimed_at FROM codex_thread_claims "
                             "WHERE thread_id = ?", (T,)).fetchone()
    owner = claim[1]
    for statement in ("UPDATE codex_thread_claims SET owner = 'other', owner_conv_id = NULL",
                      "UPDATE codex_thread_claims SET owner_conv_id = 'x'",
                      "DELETE FROM codex_thread_claims"):
        with pytest.raises(sqlite3.DatabaseError), immediate(env.conn):
            env.conn.execute(statement)
    with immediate(env.conn):  # a receipt alone never makes an owner
        loser = second if owner == first else first
        record_receipts(env.conn, str(env.run_id), [(loser, stores[loser], "read", "o", "d")])
        env.conn.execute("INSERT OR IGNORE INTO codex_thread_claims VALUES (?, 'history', ?, 'x')",
                         (T, loser))
    two = env.ingest()
    assert dict(two.withheld) == {loser: COMPETING}
    assert tuple(env.conn.execute("SELECT owner, owner_conv_id, claimed_at FROM "
                                  "codex_thread_claims WHERE thread_id = ?",
                                  (T,)).fetchone()) == tuple(claim)


# -- 41: every settlement, and only for a chat that was decided -----------------------------------
def test_a_verdict_fingerprint_tells_every_deciding_fact_apart() -> None:
    verdicts = [Verdict(workspace="/w/a", origin="cli"), Verdict(workspace="/w/a", origin="exec"),
                Verdict(workspace="/w/b", origin="cli"), Verdict(workspace="/w/a"),
                Verdict(withhold=MISSING), Verdict(withhold=MISSING, origin="cli"),
                Verdict(withhold=COMPETING), Verdict(withhold=RESTRICTED)]
    assert len({v.outcome for v in verdicts}) == len(verdicts)


def test_a_chat_that_was_not_selected_gets_no_settlement(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.delta()
    stamp = dict(env.conn.execute("SELECT conv_id, updated_at FROM codex_thread_receipts"))
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    env.delta()
    after = dict(env.conn.execute("SELECT conv_id, updated_at FROM codex_thread_receipts"))
    assert after[_hist(env, U)] == stamp[_hist(env, U)]  # U was not decided again
    assert env.readable(LATER) == [_hist(env)] and _idle(env)


# -- 42: what the digest sees ---------------------------------------------------------------------
def test_an_edit_inside_an_old_item_is_seen_and_projected(env: Env) -> None:
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))], U: talk(ASK_U, ANSWER_U)})
    env.delta()
    assert env.readable(ANSWER) == [_hist(env)] and _settled(env, U) == "withheld"
    digest = env.receipts()[_hist(env)][2]
    _update_item(env, T, "i-2", agent("i-2", "Rotated; the old key stays for a week."))
    assert env.delta()["status"] != "NO_CHANGES"  # same count, ordinals and times
    assert env.receipts()[_hist(env)][2] != digest
    assert env.readable("Rotated; the old key stays for a week.") == [_hist(env)]
    assert env.readable(ANSWER) == [] and _idle(env)
    # the same visible words, now declared hidden: the evidence is recomputed
    _update_item(env, T, "i-3", {**user("i-3", LATER), "hidden": True})
    assert env.delta()["status"] != "NO_CHANGES"
    assert "human_typed" not in _prompt_author(env, LATER) and _idle(env)
    # a withheld chat changes: its new digest is settled, and nothing of it is evidence
    held = env.receipts()[_hist(env, U)]
    add_items(env.codex / HISTORY_DB, U, [(3, user("i-3", "A later prompt of the other."))])
    assert env.delta()["status"] != "NO_CHANGES"
    assert env.receipts()[_hist(env, U)][0] == "withheld"
    assert env.receipts()[_hist(env, U)][2] != held[2]
    assert env.unread(ASK_U, "A later prompt of the other.") and _idle(env)
    env.indexed(T, U)  # it becomes eligible: the current content is read
    env.delta()
    assert env.readable("A later prompt of the other.") == [_hist(env, U)] and _idle(env)


# -- 43: a missing receipt ------------------------------------------------------------------------
@pytest.mark.parametrize("first", ["delta", "ingest"])
def test_a_chat_without_a_receipt_is_settled_before_the_run_may_be_idle(env: Env, first: str
                                                                        ) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)}, turn_only=(EMPTY_T,))
    if first == "ingest":  # read by a full ingest first, then met by the incremental runner
        env.ingest()
    env.delta()
    assert _idle(env) and len(env.receipts()) == 3
    with immediate(env.conn):
        env.conn.execute("DELETE FROM codex_thread_receipts WHERE conv_id = ?", (_hist(env),))
    assert env.delta()["status"] != "NO_CHANGES"  # nothing was added or edited
    assert _settled(env) == "read" and _idle(env)
    with immediate(env.conn):
        env.conn.execute("DELETE FROM codex_thread_receipts")
    assert env.delta()["status"] != "NO_CHANGES"
    assert {r[0] for r in env.receipts().values()} == {"read", "withheld"} and _idle(env)
    assert len(env.receipts()) == 3


# -- 44: an idle run decodes nothing --------------------------------------------------------------
def test_an_unchanged_run_is_idle_without_decoding_a_history_record(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T, EMPTY_T)  # one chat read, one admitted and empty, one withheld
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)}, turn_only=(EMPTY_T,))
    rollout(env.home, V, env.repo, "A rollout session.", "Yes.")
    (env.codex / "history.jsonl").write_text(
        json.dumps({"session_id": V, "ts": 1767348000, "text": "A logged prompt."}) + "\n",
        encoding="utf-8")
    env.delta()
    assert sorted(r[0] for r in env.receipts().values()) == ["empty", "read", "withheld"]
    runs = env.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    cursors = [tuple(r) for r in env.conn.execute(
        "SELECT store_id, metadata_json FROM source_stores ORDER BY 1")]
    deltas = env.conn.execute("SELECT COUNT(*) FROM run_store_deltas").fetchone()[0]
    decoded: list[str] = []
    built: list[int] = []
    real = codex_history.thread_records

    def spy(db: Any, thread_id: str, user_author: Any) -> Any:
        decoded.append(thread_id)
        return real(db, thread_id, user_author)

    def backend() -> None:
        built.append(1)

    monkeypatch.setattr(codex_history, "thread_records", spy)
    out = delta_module.execute_incremental(env.conn, env.paths, env.config,
                                           adapters=fixture_adapters(env.home),
                                           backend_factory=backend)
    assert out["status"] == "NO_CHANGES" and out["run_id"] is None
    assert decoded == [] and built == []
    assert out["stores"] == 4 and out["stores_without_decode"] == 4  # every Codex store proven
    assert env.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == runs
    assert [tuple(r) for r in env.conn.execute(
        "SELECT store_id, metadata_json FROM source_stores ORDER BY 1")] == cursors
    assert env.conn.execute("SELECT COUNT(*) FROM run_store_deltas").fetchone()[0] == deltas


# -- 45: the index alone changes ------------------------------------------------------------------
def test_an_index_only_change_selects_exactly_the_chats_it_decides(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, other, client = str(env.repo), str(env.other), str(env.client)
    env.index([(T, "", repo, '"cli"'), (V, "", repo, '"exec"')])
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U), V: talk(LATER, "Done.")})
    env.delta()
    hist, bytes_before = _hist(env), (env.codex / HISTORY_DB).read_bytes()
    assert _prompt_author(env, ASK) == {"human_typed"} and _idle(env)

    def step(rows: list[tuple[str, str, str, str]], *more: tuple[str, list[Any]]) -> None:
        env.index(rows)
        for name, extra in more:
            env.index(extra, name)
        assert env.delta()["status"] != "NO_CHANGES"

    exec_v = (V, "", repo, '"exec"')
    step([(T, "", repo, '"exec"'), exec_v])  # interactive -> headless
    assert _prompt_author(env, ASK) == {"harness_injected"} and _idle(env)
    assert _prompt_author(env, LATER) == {"harness_injected"}  # V: untouched throughout
    step([(T, "", repo, '{"subagent": {"depth": 1}}'), exec_v])
    assert _prompt_author(env, ASK) == {"peer_agent"} and _idle(env)
    step([(T, "", repo, '"mystery"'), exec_v])  # unresolved
    assert _prompt_author(env, ASK) == {"human_pasted"} and _idle(env)
    step([(T, "", repo, '"vscode"'), exec_v])  # -> an eligible interactive origin
    assert _prompt_author(env, ASK) == {"human_typed"} and _idle(env)
    step([(T, "", repo, '"cli"'), exec_v, (U, "", repo, '"cli"')])  # U: its first usable row
    assert env.readable(ASK_U) == [_hist(env, U)] and _idle(env)
    step([(T, "", repo, '"cli"'), exec_v])  # ... and that row is removed again
    assert _reason(env, _hist(env, U)) == f"withheld:{MISSING}" and _idle(env)
    recorded = env.evidence(hist)
    step([(T, "", repo, '"cli"'), exec_v], ("state_4.sqlite", [(T, "", other, '"cli"')]))
    assert _settled(env) == "withheld" and env.evidence(hist) == recorded and _idle(env)
    (env.codex / "state_4.sqlite").unlink()  # the conflicting workspace goes away
    assert env.delta()["status"] != "NO_CHANGES" and _settled(env) == "read" and _idle(env)
    step([(T, "", client, '"cli"'), exec_v])  # a restricted workspace
    assert _reason(env, hist) == f"withheld:{RESTRICTED}" and _idle(env)
    step([(T, "", repo, '"cli"'), exec_v])  # restored
    assert _settled(env) == "read" and _idle(env)
    recorded = env.evidence(hist)
    step([(T, "", other, '"cli"'), exec_v])  # P -> Q with evidence recorded under P
    assert _reason(env, hist).startswith("withheld:moved") and env.evidence(hist) == recorded
    assert _idle(env)
    (env.codex / INDEX_DB).unlink()  # the index itself goes away
    assert env.delta()["status"] != "NO_CHANGES"
    assert _reason(env, hist) == f"withheld:{MISSING}" and _idle(env)
    assert (env.codex / HISTORY_DB).read_bytes() == bytes_before  # never a history change
    assert all("~" not in str(r[0]) for r in env.conn.execute("SELECT conv_id FROM conversations"))


# -- 46: a change another selection consumed ------------------------------------------------------
def test_a_change_consumed_by_another_selection_still_reaches_the_history_chat(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, V, env.repo, "A rollout session.", "Yes.")
    env.delta()
    assert _prompt_author(env, ASK) == {"human_typed"}
    env.index([(T, "", str(env.repo), '"exec"')])
    env.delta(store_id=env.store_id(INDEX_DB))  # the index store alone consumes its change
    assert _prompt_author(env, ASK) == {"human_typed"}  # nothing was decided without history
    assert env.delta()["status"] != "NO_CHANGES"  # history bytes unchanged, verdict settled
    assert _prompt_author(env, ASK) == {"harness_injected"} and _idle(env)
    env.config.privacy.restricted_terms = ["repo-a"]  # the policy changes, no store does
    assert env.delta()["status"] != "NO_CHANGES"
    assert _reason(env, _hist(env)) == f"withheld:{RESTRICTED}" and _idle(env)
    env.config.privacy.restricted_terms = ["clientco"]
    assert env.delta()["status"] != "NO_CHANGES" and _settled(env) == "read" and _idle(env)


def test_a_store_that_completes_the_picture_lets_a_waiting_chat_in(env: Env) -> None:
    env.indexed(T)
    rollout(env.home, V, env.repo, "A rollout session.", "Yes.")
    env.t3("t3-thread", [], [("user", "An unrelated T3 thread."), ("assistant", "Yes.")])
    env.delta()
    env.history({T: talk(ASK, ANSWER)})
    env.delta(harness="codex")  # a subset: no first admission, and no claim
    assert _settled(env) == "withheld" and T not in env.claims() and env.unread(ASK)
    assert _reason(env, _hist(env)) == f"withheld:{INCOMPLETE}"
    assert env.delta()["status"] != "NO_CHANGES"  # every store: the proof is complete
    assert env.claims()[T] == (HISTORY, _hist(env)) and _settled(env) == "read" and _idle(env)
    # a required store goes missing for a run, and comes back
    hidden = env.codex / "state_away.sqlite"
    (env.codex / INDEX_DB).rename(hidden)
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    env.delta()
    assert _reason(env, _hist(env)) == f"withheld:{MISSING}" and env.unread(LATER)
    hidden.rename(env.codex / INDEX_DB)
    assert env.delta()["status"] != "NO_CHANGES"
    assert env.readable(LATER) == [_hist(env)] and _idle(env)


# -- 47: ownership learnt in a run without the history store --------------------------------------
@pytest.mark.parametrize("competitor", ["rollout", "wrapper"])
def test_a_competitor_seen_without_the_history_store_is_on_record(env: Env, competitor: str
                                                                  ) -> None:
    env.indexed(T)
    rollout(env.home, V, env.repo, "A rollout session.", "Yes.")
    env.t3("t3-thread", [], [("user", ASK), ("assistant", ANSWER)])
    env.delta()
    assert _idle(env)
    if competitor == "rollout":
        rollout(env.home, T, env.repo, ASK, ANSWER, hour=11)
        env.delta(store_id=env.store_id("sessions"))
    else:  # only the binding changes: no message of the T3 chat does
        env.t3("t3-thread", [(None, T)], [("user", ASK), ("assistant", ANSWER)])
        env.delta(harness="t3_code")
    assert env.claims()[T] == (OTHER, None)  # durable, though no history store was selected
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    env.delta()
    assert _reason(env, _hist(env)) == f"withheld:{COMPETING}" and env.unread(LATER)
    if competitor == "wrapper":  # removing the binding releases nothing
        env.t3("t3-thread", [], [("user", ASK), ("assistant", ANSWER)])
        env.delta()
        assert env.claims()[T] == (OTHER, None) and _settled(env) == "withheld"
    assert _idle(env)


def test_a_binding_added_to_a_projected_chat_is_handled_before_the_run_is_idle(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.t3("t3-thread", [], [("user", ASK), ("assistant", ANSWER)])
    env.delta()
    hist = _hist(env)
    (wrapper,) = (str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM conversations WHERE conv_id LIKE 't3_code-%'"))
    assert sorted(env.readable(ASK)) == sorted([hist, wrapper]) and _idle(env)
    with immediate(env.conn):  # the prompt is withdrawn from the history owner
        from aitopsy.board import suppressions as sup

        turn = env.conn.execute("SELECT turn_index FROM events WHERE conv_id = ? ORDER BY "
                                "turn_index", (hist,)).fetchone()[0]
        sup.record_evidence(env.conn, hist, turn, turn, reason="OPERATOR_RETRACT")
    digest = env.conn.execute("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                              (wrapper,)).fetchone()[0]
    env.t3("t3-thread", [(T, None)], [("user", ASK), ("assistant", ANSWER)])  # binding only
    out = env.delta(harness="t3_code")  # not even the history store is selected
    assert env.blocks() == {wrapper: COMPETING}
    assert env.readable(ASK) == [] and env.readable(ANSWER) == [hist]  # its projection is closed
    assert out["status"] != "NO_CHANGES" and _reason(env, wrapper) == f"withheld:{COMPETING}"
    assert json.loads(digest)["raw_digest"] == json.loads(env.conn.execute(
        "SELECT metadata_json FROM conversations WHERE conv_id = ?",
        (wrapper,)).fetchone()[0])["raw_digest"]  # its recorded evidence was not rewritten
    assert _idle(env)
    env.t3("t3-thread", [], [("user", ASK), ("assistant", ANSWER)])  # the binding is removed
    env.delta()
    assert env.readable(ASK) == [] and env.blocks() == {wrapper: COMPETING} and _idle(env)


# -- 48: a crash between the claim and the evidence -----------------------------------------------
class _Crash(BaseException):
    """Stands for a killed process: nothing may catch and absorb it."""


def test_a_claim_without_evidence_is_recovered_by_its_owner_only(
        env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert env.claims() == {T: (HISTORY, hist)} and env.receipts() == {}  # no false success
    assert env.unread(ASK)
    rollout(env.home, T, env.repo, ASK, ANSWER, "Only in the rollout.")  # a competitor appears
    env.delta()
    assert env.claims() == {T: (HISTORY, hist)}  # ownership did not flip
    assert env.readable(ASK) == [hist] and env.unread("Only in the rollout.")
    assert _settled(env) == "read" and _idle(env)


def test_an_other_claim_survives_a_crash_right_after_it(env: Env,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, T, env.repo, ASK, ANSWER)
    real = CodexWorkspaceBinder.settle

    def settle_then_die(self: CodexWorkspaceBinder) -> None:
        real(self)
        raise _Crash

    monkeypatch.setattr(CodexWorkspaceBinder, "settle", settle_then_die)
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    assert env.claims() == {T: (OTHER, None)}
    (env.codex / "sessions").rename(env.codex / "gone")  # the rollout store is gone on resume
    env.delta()
    assert env.claims() == {T: (OTHER, None)} and _settled(env) == "withheld"
    assert env.unread(ASK) and _idle(env)


# -- 49: a crash between the board, the projection, the receipt and the freeze --------------------
def _crash_once(monkeypatch: pytest.MonkeyPatch, target: Any, name: str, *,
                after: bool, only: str | None = None) -> None:
    """Kill the process at the first call of ``target.name`` (that writes ``only``)."""
    real = getattr(target, name)
    fired: list[int] = []

    def wrapper(*args: Any, **kw: Any) -> Any:
        batch = next((a for a in args if hasattr(a, "edges")), None)
        ours = only is None or (batch is not None and any(
            c.conv_id == only for c in batch.conversations))
        if fired or not ours:
            return real(*args, **kw)
        fired.append(1)
        if after:
            real(*args, **kw)
        raise _Crash

    monkeypatch.setattr(target, name, wrapper)


@pytest.mark.parametrize("boundary", ["before_board", "after_board", "before_freeze",
                                      "after_freeze"])
def test_an_interrupted_run_is_recovered_without_a_false_settlement(
        env: Env, boundary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, V, env.repo, "A rollout session.", "Yes.")
    env.delta()
    hist = _hist(env)
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    if boundary == "before_board":  # normalized, not yet on the board
        _crash_once(monkeypatch, ppers, "persist_batch", after=False, only=hist)
    elif boundary == "after_board":  # on the board, the projection not committed
        _crash_once(monkeypatch, ppers, "persist_batch", after=True, only=hist)
    elif boundary == "before_freeze":  # board and projection written, no receipt, no freeze
        _crash_once(monkeypatch, delta_module, "finish_plan", after=False)
    else:  # frozen with its receipt, the run not executed, no cursor committed
        _crash_once(monkeypatch, delta_module, "_execute", after=False)
    before = env.receipts()[hist]
    with pytest.raises(_Crash):
        env.delta()
    monkeypatch.undo()
    if boundary != "after_freeze":
        assert env.receipts()[hist] == before  # nothing claims the new turn was settled
    env.conn.close()  # the process is gone; the next one opens the board again
    env.conn = open_board(env.paths.board_path)
    with immediate(env.conn):  # a reservation that never froze is abandoned once stale
        env.conn.execute("UPDATE runs SET created_at = '2020-01-01T00:00:00.000000Z' "
                         "WHERE status = 'PLANNED'")
    out = env.delta()
    assert out["status"] != "NO_CHANGES"
    assert env.readable(LATER) == [hist] and env.readable(ASK) == [hist]  # read exactly once
    assert env.claims()[T] == (HISTORY, hist) and _settled(env) == "read"
    assert env.receipts()[hist] != before
    shown = [text for c, text in env.projected() if c == hist]
    recorded = env.conn.execute("SELECT turn_count FROM conversations WHERE conv_id = ?",
                                (hist,)).fetchone()[0]
    assert shown == [ASK, ANSWER, LATER] and recorded == 3  # the board and the projection agree
    assert _idle(env)


# -- 50: records that contradict each other -------------------------------------------------------
def test_a_claim_or_evidence_without_a_receipt_is_settled_again(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    with immediate(env.conn):  # the claim and the evidence are there, the receipt is not
        env.conn.execute("DELETE FROM codex_thread_receipts")
    assert env.delta()["status"] != "NO_CHANGES"
    assert _settled(env) == "read" and env.readable(ASK) == [_hist(env)] and _idle(env)


def test_a_read_receipt_without_its_evidence_is_no_proof(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    env.delta()
    hist, other = _hist(env, T), _hist(env, U)
    proj = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    proj.execute("DELETE FROM projection_turns WHERE conv_id = ? AND turn_index = 1", (hist,))
    proj.commit()  # an interrupted write left the projection behind the board
    proj.close()
    with immediate(env.conn):  # and the board no longer records the other chat's turns
        env.conn.execute("UPDATE conversations SET turn_count = 0 WHERE conv_id = ?", (other,))
    assert {env.receipts()[c][0] for c in (hist, other)} == {"read"}
    assert env.delta()["status"] != "NO_CHANGES"  # both receipts said "read"
    assert [t for c, t in env.projected() if c == hist] == [ASK, ANSWER]
    assert env.readable(ASK_U) == [other] and _idle(env)


def test_contradicting_ownership_records_let_no_copy_take_over(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    env.delta()
    hist = _hist(env)
    with immediate(env.conn):  # the board also holds rollout evidence for the thread
        env.conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                         "status, discovered_at) VALUES ('st-old', 'codex', 'old', 'dir', "
                         "'READY', 'n')")
        env.conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                         "VALUES (?, 'st-old', ?, 2)", (conv_id_for("codex", T, "st-old"), T))
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    env.delta()
    assert env.claims() == {T: (HISTORY, hist)}  # nothing took the claim over
    assert _reason(env, hist) == f"withheld:{COMPETING}" and env.unread(LATER) and _idle(env)


def test_a_failed_chat_is_tried_again_only_when_its_items_change(env: Env) -> None:
    env.indexed(T)
    env.history({T: [(1, "{not json"), (2, "[1, 2")]})
    env.delta()
    assert _settled(env) == "failed" and _idle(env)  # the same failure is not retried
    db = sqlite3.connect(env.codex / HISTORY_DB)
    db.execute("DELETE FROM thread_items WHERE thread_id = ?", (T,))
    db.commit()
    db.close()
    add_items(env.codex / HISTORY_DB, T, talk(ASK, ANSWER))  # the source is corrected
    assert env.delta()["status"] != "NO_CHANGES"
    assert _settled(env) == "read" and env.readable(ASK) == [_hist(env)] and _idle(env)


# -- 51: two writers ------------------------------------------------------------------------------
def _stores(env: Env, *names: str) -> None:
    with immediate(env.conn):
        for name in names:
            env.conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                             "status, discovered_at) VALUES (?, 'codex', ?, 'sqlite', 'READY', "
                             "'n')", (name, f"/nowhere/{name}"))


class _Facts:
    def __init__(self, rows: list[tuple[str, str | None, str | None]]) -> None:
        self.rows = rows

    def thread_facts(self, snapshot: Any) -> list[tuple[str, str | None, str | None]]:
        return self.rows


def _writer(env: Env, store: str, *, rollout_too: bool = False) -> tuple[Any, Any, str]:
    """A second process: its own connection and its own view of one history database."""
    conn = open_board(env.paths.board_path)
    binder = CodexWorkspaceBinder(conn, rs.default_matcher())
    binder.learn("codex", _Facts([(T, "/work/alpha", "cli")]), None)
    cid = conv_id_for("codex", T, store)
    binder.stage(store)
    binder.register("codex", store, cid, T, locator_for(T))
    if rollout_too:
        binder.register("codex", "st-roll", conv_id_for("codex", T, "st-roll"), T, "rollout")
    return conn, binder, cid


def test_of_two_history_writers_one_wins_and_the_other_sees_it(env: Env) -> None:
    _stores(env, "st-h1", "st-h2")
    conn_a, a, cid_a = _writer(env, "st-h1")
    conn_b, b, cid_b = _writer(env, "st-h2")
    try:
        for binder in (a, b):
            binder.settle()
        assert not a.verdict("codex", cid_a, T, locator_for(T)).withhold  # both would read:
        assert not b.verdict("codex", cid_b, T, locator_for(T)).withhold  # neither saw the other
        assert a.claim(cid_a, T) is True
        assert b.claim(cid_b, T) is False  # the loser sees the winner before it reads anything
        assert b.verdict("codex", cid_b, T, locator_for(T)).withhold == COMPETING
        claim = tuple(env.conn.execute("SELECT * FROM codex_thread_claims").fetchone())
        assert claim[:3] == (T, HISTORY, cid_a)
        assert a.claim(cid_a, T) is True and b.claim(cid_b, T) is False  # registered again
        assert tuple(env.conn.execute("SELECT * FROM codex_thread_claims").fetchone()) == claim
    finally:
        conn_a.close()
        conn_b.close()


def test_a_history_writer_loses_to_an_other_claim_written_meanwhile(env: Env) -> None:
    _stores(env, "st-h1", "st-roll")
    conn_a, a, cid_a = _writer(env, "st-h1")
    conn_b, b, _cid_b = _writer(env, "st-h2", rollout_too=True)
    try:
        a.settle()
        stale = a.verdict("codex", cid_a, T, locator_for(T))
        assert not stale.withhold  # computed before the other process wrote anything
        b.settle()  # ... which now records the rollout it sees
        assert a.claim(cid_a, T) is False  # the stale verdict admits nothing
        assert env.claims() == {T: (OTHER, None)}
        assert a.verdict("codex", cid_a, T, locator_for(T)).withhold == COMPETING
    finally:
        conn_a.close()
        conn_b.close()
