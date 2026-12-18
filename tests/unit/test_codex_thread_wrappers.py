"""Wrappers, older boards and the prompt log (contract E3, conditions 24 and 28 to 33).

Synthetic stores only (:mod:`codex_thread_fixtures`).
"""

from __future__ import annotations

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
    agent,
    conversation,
    prompt_log,
    rollout,
    talk,
    texts,
    user,
    withheld,
)

from aitopsy.board.connection import immediate
from aitopsy.domain.source import ChatManifest, NativeChatRef
from aitopsy.evidence.lineage_links import is_unknown
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.codex_binding import (
    BLOCK_COHORT,
    COMPETING,
    HISTORY,
    INCOMPLETE,
    MULTI,
    OTHER,
)
from aitopsy.sources._util import conv_id_for
from aitopsy.sources.codex_history import locator_for

WRAPPED = [("user", ASK), ("assistant", ANSWER)]


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _t3_chat(result: Any) -> str:
    """The raw conversation id of the one T3 chat an ingest staged."""
    found = {s for c in result.conversations for s in c.source_conv_ids
             if s.startswith("t3_code-")}
    assert len(found) == 1, found
    return found.pop()


# -- 24: case-folded identities ------------------------------------------------------------------
def test_one_logical_claim_whatever_the_spelling_of_the_thread_id(env: Env) -> None:
    upper = T.upper()
    env.index([(upper, "", str(env.repo), '"cli"')])  # the index spells it in capitals
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest()
    hist = _hist(env)
    assert env.claims() == {T: (HISTORY, hist)} and conversation(one, ASK).conv_id == hist
    assert conversation(one, ASK).label.project_id == project_key_for_path(str(env.repo))
    # a rollout and a wrapper spelling it in capitals are late arrivals of the same thread
    rollout(env.home, upper, env.repo, ASK, ANSWER, "Only in the rollout.")
    env.t3("t3-thread", [(upper, None)], WRAPPED)
    two = env.ingest()
    assert set(withheld(two).values()) == {COMPETING} and len(withheld(two)) == 2
    assert env.claims() == {T: (HISTORY, hist)} and env.unread("Only in the rollout.")


def test_a_second_spelling_in_a_history_database_is_not_a_second_owner(env: Env) -> None:
    upper = T.upper()
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER), upper: [*talk(ASK, ANSWER), (3, agent("i-3", LATER))]})
    one = env.ingest()
    ids = {_hist(env), _hist(env, upper)}
    assert len(ids) == 2  # two raw conversations, one logical thread
    (owner,) = (c for c in ids if c not in withheld(one))
    assert env.claims() == {T: (HISTORY, owner)} and owner == min(ids)
    assert set(withheld(one)) == ids - {owner} and env.readable(ASK) == [owner]
    env.withdraw(ASK)
    two = env.ingest()
    assert set(withheld(two)) == ids - {owner} and env.unread(ASK)  # no unprotected identity


# -- 28: a wrapper link of any harness; links that do not own -------------------------------------
class _Wrapping:
    """A synthetic adapter of another harness whose one chat wraps a Codex thread."""

    adapter_id = "synthetic_wrap"

    def __init__(self, links: list[dict[str, Any]]) -> None:
        self._links = links

    def links(self, snapshot: Any) -> list[dict[str, Any]]:
        return self._links


def _binder_over(env: Env, adapter: Any, store: str = "st-wrap") -> Any:
    from aitopsy.pipeline.ingest import codex_binder

    cand = type("Cand", (), {"adapter_id": adapter.adapter_id, "store_id": store})()
    manifest = ChatManifest("snap", store, adapter.adapter_id,
                            (NativeChatRef(store, "snap", "outer", "outer"),), "now")
    return codex_binder(env.conn, env.config,
                        [(cand, adapter, None, manifest,
                          [(e["src_native_id"], e["dst_native_id"], e["kind"])
                           for e in adapter.links(None)])],
                        adapters={adapter.adapter_id: adapter})


@pytest.mark.parametrize(("kind", "owner"), [("wrapper", OTHER), ("derived_from", None),
                                             ("fork", None)])
def test_only_a_wrapper_link_of_another_harness_owns_a_thread(env: Env, kind: str,
                                                             owner: str | None) -> None:
    _binder_over(env, _Wrapping([{"src_native_id": "outer", "dst_native_id": T, "kind": kind}]))
    assert env.claims().get(T, (None, None))[0] == owner


def test_the_state_index_wrapping_its_own_thread_owns_nothing(env: Env) -> None:
    env.indexed(T, title="Key rotation")  # a titled row: the index links thread:T -> T
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest()
    assert env.claims() == {T: (HISTORY, _hist(env))} and not withheld(one)


# -- 29: an older board ---------------------------------------------------------------------------
def _drop_ownership_tables(env: Env) -> None:
    """Take the board back to the released schema: no ownership table, version 14."""
    env.conn.close()
    db = sqlite3.connect(env.paths.board_path)
    for name in ("codex_thread_claims", "codex_thread_blocks", "codex_prompt_claims",
                 "codex_thread_receipts", "codex_thread_state", "codex_thread_undo",
                 "codex_thread_wraps"):
        db.execute(f"DROP TABLE IF EXISTS {name}")
    db.execute("DELETE FROM schema_migrations WHERE version >= 15")
    db.commit()
    db.close()
    from aitopsy.board.migrate import open_board

    env.conn = open_board(env.paths.board_path)  # the real migration, again


def test_an_older_board_protects_a_rollout_it_already_holds(env: Env) -> None:
    env.indexed(T)
    path = rollout(env.home, T, env.repo, ASK, ANSWER)
    owner = conversation(env.ingest(), ASK).conv_id
    env.withdraw(ASK)
    path.unlink()  # the source is gone; only the board knows the thread
    _drop_ownership_tables(env)
    assert env.claims() == {}
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims() == {T: (OTHER, None)} and withheld(one) == {_hist(env): COMPETING}
    assert env.unread(ASK, LATER) and env.readable(ANSWER) == [owner]


def test_an_older_board_protects_a_session_recorded_under_a_wrapper(env: Env) -> None:
    env.indexed(T)
    path = rollout(env.home, T, env.repo, ASK, ANSWER)
    wrapper = env.t3("t3-thread", [(T, None)], WRAPPED)
    owner = conversation(env.ingest(), ASK)
    assert len(owner.source_conv_ids) == 2  # the rollout and its wrapper: one conversation
    env.withdraw(ASK)
    path.unlink()
    wrapper.unlink()
    _drop_ownership_tables(env)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(one) == {_hist(env): COMPETING}
    assert env.unread(ASK, LATER)


def test_an_older_board_protects_a_project_qualified_identity(env: Env) -> None:
    env.indexed(T)
    rollout(env.home, T, env.repo, ASK, ANSWER)
    owner = conversation(env.ingest(), ASK).conv_id
    with immediate(env.conn):  # the session as an earlier run recorded it for another project
        env.conn.execute(
            "INSERT INTO conversations (conv_id, store_id, native_id, branch_id, project_key, "
            "turn_count, metadata_json) SELECT conv_id || '~0123456789ab', store_id, native_id, "
            "'moved', 'repo-b-00000000', turn_count, metadata_json FROM conversations "
            "WHERE conv_id = ?", (owner,))
        env.conn.execute("UPDATE conversations SET turn_count = 0 WHERE conv_id = ?", (owner,))
    (env.codex / "sessions").rename(env.codex / "gone")  # and its store is gone
    _drop_ownership_tables(env)
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(one) == {_hist(env): COMPETING}


def test_an_older_board_recovers_a_binding_that_never_became_an_edge(env: Env) -> None:
    """A T3 chat bound to a Codex thread whose own chat was absent recorded no edge: the
    binding is only in the snapshot the chat was read from."""
    env.indexed(T)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    one = env.ingest()
    t3_conv = conversation(one, ASK).conv_id
    assert env.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == 0
    env.withdraw(ASK)
    wrapper.unlink()  # today's store no longer holds the binding
    _drop_ownership_tables(env)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    two = env.ingest()
    assert env.claims()[T] == (OTHER, None) and withheld(two) == {_hist(env): COMPETING}
    assert env.unread(ASK, LATER) and env.readable(ANSWER) == [t3_conv]


def test_an_older_board_blocks_admission_while_a_recorded_snapshot_cannot_be_read(env: Env
                                                                                  ) -> None:
    env.indexed(T, U)
    wrapper = env.t3("t3-thread", [(None, T)], WRAPPED)
    env.ingest()
    wrapper.unlink()
    _drop_ownership_tables(env)
    (path,) = (Path(str(r[0])) for r in env.conn.execute(
        "SELECT s.path FROM snapshots s JOIN source_stores st ON st.store_id = s.store_id "
        "WHERE st.adapter_id = 't3_code'"))
    hidden = path.with_name(path.name + ".away")
    path.rename(hidden)  # the snapshot the T3 chat was read from cannot be opened
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    one = env.ingest()
    assert env.claims() == {}  # nothing is inferred from an empty set of edges
    assert set(withheld(one).values()) == {INCOMPLETE} and env.unread(ASK_U)
    two = env.ingest()  # a partial first pass is not taken for a finished one
    assert env.claims() == {} and set(withheld(two).values()) == {INCOMPLETE}
    hidden.rename(path)  # the uncertainty is resolved
    three = env.ingest()
    assert env.claims()[T] == (OTHER, None) and env.claims()[U] == (HISTORY, _hist(env, U))
    assert withheld(three) == {_hist(env): COMPETING} and ASK_U in texts(three)


def test_a_zero_turn_placeholder_is_no_proof_of_earlier_evidence(env: Env) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    with immediate(env.conn):  # an empty or unparseable rollout an earlier run only noted
        env.conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                         "status, discovered_at) VALUES ('st-old', 'codex', 'old', 'dir', "
                         "'READY', 'n')")
        env.conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                         "VALUES (?, 'st-old', ?, 0)", (conv_id_for("codex", T, "st-old"), T))
    one = env.ingest()
    assert env.claims() == {T: (HISTORY, _hist(env))} and ASK in texts(one)


# -- 30: a wrapper binding that arrives late, and its removal -------------------------------------
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("withdrawn", ["history", "wrapper"])
def test_a_late_wrapper_is_blocked_and_neither_copy_offers_a_withdrawn_turn(
        env: Env, existing: bool, withdrawn: str) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    if existing:  # a T3 chat projected before its binding to the thread is known
        env.t3("t3-thread", [], WRAPPED)
    one = env.ingest()
    hist = _hist(env)
    assert env.claims()[T] == (HISTORY, hist)
    wrapper = _t3_chat(one) if existing else None
    if existing and withdrawn == "wrapper":
        ((conv_id, turn),) = [(c, t) for c, t in _turns(env, ASK) if c != hist]
        with immediate(env.conn):
            from aitopsy.board import suppressions as sup

            sup.record_evidence(env.conn, conv_id, turn, turn, reason="OPERATOR_RETRACT")
    else:
        ((conv_id, turn),) = [(c, t) for c, t in _turns(env, ASK) if c == hist]
        with immediate(env.conn):
            from aitopsy.board import suppressions as sup

            sup.record_evidence(env.conn, conv_id, turn, turn, reason="OPERATOR_RETRACT")
    env.t3("t3-thread", [(T, None)], WRAPPED)  # only the binding is new: same messages
    two = env.ingest()
    held = withheld(two)
    wrapper = wrapper or next(c for c in held if c.startswith("t3_code-"))
    assert held[wrapper] == COMPETING and env.blocks()[wrapper] == COMPETING
    assert env.claims()[T] == (HISTORY, hist)
    assert env.unread(ASK)  # through neither copy
    assert not any(c != hist for c, _text in env.offered())  # nothing of the wrapper is left
    if existing and withdrawn == "wrapper":
        assert env.blocks()[hist] == COMPETING and env.unread(ANSWER)  # both, to be safe
    else:
        assert env.readable(ANSWER) == [hist]
    env.t3("t3-thread", [], WRAPPED)  # the binding is removed again
    three = env.ingest()
    assert withheld(three)[wrapper] == COMPETING  # blocked for good
    assert env.unread(ASK) and not any(c == wrapper for c, _text in env.offered())


def _turns(env: Env, text: str) -> list[tuple[str, int]]:
    db = sqlite3.connect(env.paths.state_dir / "projection.sqlite")
    try:
        return [(str(r[0]), int(r[1])) for r in db.execute(
            "SELECT conv_id, turn_index FROM projection_turns WHERE text = ?", (text,))]
    finally:
        db.close()


# -- 31: a wrapper of several sessions ------------------------------------------------------------
@pytest.mark.parametrize("order", [(T, U), (U, T)])
def test_a_wrapper_seen_first_owns_every_session_it_declares(env: Env, order) -> None:
    env.indexed(T, U)
    env.t3("t3-thread", [(s, None) for s in order], WRAPPED)
    env.ingest()
    assert env.claims()[T] == (OTHER, None) and env.claims()[U] == (OTHER, None)
    env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U)})
    one = env.ingest()
    assert set(withheld(one)) == {_hist(env, T), _hist(env, U)}
    assert set(withheld(one).values()) == {COMPETING} and env.unread(ASK_U)


@pytest.mark.parametrize("order", [(T, U), (U, T)])
def test_a_wrapper_of_an_owned_thread_and_another_session_is_withheld_whole(env: Env, order
                                                                            ) -> None:
    env.indexed(T, U)
    env.history({T: talk(ASK, ANSWER)})
    rollout(env.home, U, env.repo, ASK_U, ANSWER_U)
    env.t3("t3-thread", [(U, None)], [("user", ASK_U), ("assistant", ANSWER_U)])
    one = env.ingest()
    hist, joined = _hist(env), conversation(one, ASK_U)
    wrapper = _t3_chat(one)
    assert set(joined.source_conv_ids) == {wrapper, env.chat(U, "sessions")}
    env.withdraw(ASK_U)  # a withdrawal on the session the wrapper is joined with
    before = env.evidence(joined.conv_id)

    only_wrapper = "A message only the wrapper holds."
    env.t3("t3-thread", [(s, None) for s in order],
           [("user", ASK_U), ("assistant", ANSWER_U), ("user", only_wrapper)])
    two = env.ingest()
    # The wrapper carried a withdrawal, and which session it meant cannot be told for
    # good: the history owner of the thread is blocked with it. Its claim does not move.
    assert withheld(two) == {wrapper: MULTI, hist: COMPETING}
    assert env.blocks() == {wrapper: MULTI, hist: COMPETING}
    assert env.claims()[T] == (HISTORY, hist) and env.claims()[U] == (OTHER, None)
    # the other session keeps its identity, its evidence and its withdrawal, without the wrapper
    after = conversation(two, ANSWER_U)
    assert after.conv_id == joined.conv_id and after.source_conv_ids == (env.chat(U, "sessions"),)
    assert env.evidence(joined.conv_id)[2] == before[2] and env.unread(ASK_U, only_wrapper)
    assert env.readable(ANSWER_U) == [joined.conv_id] and env.unread(ANSWER)
    # the other session is not withdrawn whole: it is still evidence under its own rules
    assert [str(r[0]) for r in env.conn.execute(
        "SELECT conv_id FROM evidence_suppressions WHERE cohort = ?", (BLOCK_COHORT,))] == [hist]
    three = env.ingest()  # and it settles: nothing is read again for it
    assert withheld(three) == {wrapper: MULTI, hist: COMPETING}
    assert env.unread(ASK_U, only_wrapper) and env.readable(ANSWER_U) == [joined.conv_id]


# -- 33: the prompt log ---------------------------------------------------------------------------
SHARED, LOG_ONLY, DB_ONLY = "Show me the open migrations.", "Only the prompt log has this.", \
    "Only the history database has this."


def _log_chat(env: Env, session: str = T) -> str:
    return env.chat(f"history:{session}", "history.jsonl")


@pytest.mark.parametrize("bound", [False, True])
def test_a_prompt_recorded_first_in_the_prompt_log_is_never_read_twice(env: Env, bound: bool
                                                                      ) -> None:
    # a titled index row is a chat with a workspace: the existing rule binds the log to it
    env.indexed(T, title="Key rotation" if bound else "")
    prompt_log(env.home, [(T, SHARED), (T, LOG_ONLY)])
    env.ingest()
    log = _log_chat(env)
    assert env.readable(SHARED) == [log]
    env.withdraw(SHARED)
    env.history({T: [(1, user("i-1", SHARED)), (2, agent("i-2", ANSWER)),
                     (3, user("i-3", DB_ONLY))]})
    two = env.ingest()
    hist = _hist(env)
    assert SHARED not in [e.text for e in conversation(two, DB_ONLY).events]
    assert env.unread(SHARED)  # the withdrawal on the prompt log is not bypassed
    # (a prompt-log chat bound by the index is re-read under a second, unknown-compartment
    # identity ``<id>~<tag>``: true before this change, and it carries the withdrawal)
    assert env.readable(DB_ONLY) == [hist]
    assert {c.split("~")[0] for c in env.readable(LOG_ONLY)} == {log}
    assert conversation(two, DB_ONLY).label.project_id == project_key_for_path(str(env.repo))
    project = env.conn.execute("SELECT project_key FROM conversations WHERE conv_id = ?",
                               (log,)).fetchone()[0]
    # unknown, or the project its own rule gave it before: never moved by the history chat
    assert (project == project_key_for_path(str(env.repo))) if bound else is_unknown(project)


def test_an_older_board_keeps_a_shared_prompt_with_its_prompt_log(env: Env) -> None:
    env.indexed(T)
    prompt_log(env.home, [(T, SHARED)])
    env.ingest()
    log = _log_chat(env)
    env.withdraw(SHARED)
    (env.codex / "history.jsonl").unlink()  # the log is gone: only the board holds the prompt
    _drop_ownership_tables(env)  # ... on a board from before the prompt claims
    env.history({T: [(1, user("i-1", SHARED)), (2, agent("i-2", ANSWER))]})
    two = env.ingest()
    assert SHARED not in texts(two) and env.unread(SHARED)
    assert env.readable(ANSWER) == [_hist(env)] and log != _hist(env)


@pytest.mark.parametrize("first", ["together", "history"])
def test_a_shared_prompt_is_read_from_the_history_database_otherwise(env: Env, first: str
                                                                    ) -> None:
    env.indexed(T)
    env.history({T: [(1, user("i-1", SHARED)), (2, agent("i-2", ANSWER)),
                     (3, user("i-3", DB_ONLY))]})
    if first == "history":
        env.ingest()
        env.withdraw(SHARED)  # withdrawn from the history side before the log arrives
    prompt_log(env.home, [(T, SHARED), (T, LOG_ONLY)])
    env.ingest()
    hist, log = _hist(env), _log_chat(env)
    if first == "together":
        assert env.readable(SHARED) == [hist]  # typed, under its project, once
        assert env.authors(SHARED) == [(hist, "human_typed")]
        env.withdraw(SHARED)
    assert env.unread(SHARED)
    assert env.readable(LOG_ONLY) == [log] and env.readable(DB_ONLY) == [hist]
    prompt_log(env.home, [(T, SHARED), (T, LOG_ONLY), (T, "A new prompt in the log.")])
    env.ingest()  # the log grows: the shared prompt still is not read from it
    assert env.unread(SHARED) and env.readable("A new prompt in the log.") == [log]


def test_the_same_words_in_another_session_or_other_prompts_are_left_alone(env: Env) -> None:
    env.indexed(T, U)
    env.history({T: [(1, user("i-1", DB_ONLY)), (2, agent("i-2", ANSWER))],
                 U: [(1, user("i-1", SHARED)), (2, agent("i-2", ANSWER_U))]})
    prompt_log(env.home, [(T, LOG_ONLY), (V, SHARED)])  # same session, other prompt; and the
    env.ingest()                                       # same prose under an unrelated session
    assert env.readable(DB_ONLY) == [_hist(env, T)] and env.readable(LOG_ONLY) == [_log_chat(env)]
    assert env.readable(SHARED) == sorted([_hist(env, U), _log_chat(env, V)])
    env.withdraw(LOG_ONLY)
    env.ingest()
    assert env.readable(SHARED) == sorted([_hist(env, U), _log_chat(env, V)])


