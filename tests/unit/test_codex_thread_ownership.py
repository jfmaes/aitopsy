"""Who owns a Codex thread, in every order of arrival (contract E3, conditions 23 to 28).

Synthetic stores only (:mod:`codex_thread_fixtures`). A *withdrawal* here is a real
evidence suppression recorded on the board, checked through the readers' suppression index
and the worker view of the run.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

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
    rollout,
    talk,
    texts,
    user,
    withheld,
)

from aitopsy.board.connection import immediate
from aitopsy.pipeline.codex_binding import COMPETING, HISTORY, INCOMPLETE, OTHER
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.codex_history import locator_for

SECOND = "thread_history_2.sqlite"
ONLY_FIRST, ONLY_SECOND = "A note only the first database holds.", "One only the second holds."


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


# -- 23: one durable history owner ---------------------------------------------------------------
@pytest.mark.parametrize("first", [HISTORY_DB, SECOND])
def test_two_history_databases_have_one_owner_that_never_changes(env: Env, first: str) -> None:
    second = SECOND if first == HISTORY_DB else HISTORY_DB
    env.indexed(T)
    # discovery order follows the names, so each database is written under both names in turn
    env.history({T: [*talk(ASK, ANSWER), (3, agent("i-3", ONLY_FIRST))]}, first)
    env.history({T: [*talk(ASK, ANSWER), (3, agent("i-3", ONLY_SECOND))]}, second)
    one = env.ingest()
    ids = {name: _hist(env, T, name) for name in (first, second)}
    winner = min(ids.values())  # deterministic: whichever order the stores are found in
    win_name = next(n for n, c in ids.items() if c == winner)
    lose_name = next(n for n in ids if n != win_name)
    kept, lost = (ONLY_FIRST, ONLY_SECOND) if win_name == first else (ONLY_SECOND, ONLY_FIRST)
    assert env.claims() == {T: (HISTORY, winner)}
    assert withheld(one) == {ids[lose_name]: COMPETING}
    assert env.readable(ASK) == [winner] and env.readable(kept) == [winner]
    assert env.unread(lost)

    # the winner's database goes away and the other one grows: ownership does not move
    removed = (env.codex / win_name).read_bytes()
    (env.codex / win_name).unlink()
    add_items(env.codex / lose_name, T, [(9, agent("i-9", "Grown while the owner was away."))])
    two = env.ingest()
    assert env.claims() == {T: (HISTORY, winner)}
    assert withheld(two) == {ids[lose_name]: COMPETING}
    assert env.unread(lost, "Grown while the owner was away.")
    assert env.readable(ASK) == [winner]  # recorded evidence stays where it was

    # it comes back: the same raw conversation resumes
    (env.codex / win_name).write_bytes(removed)
    add_items(env.codex / win_name, T, [(8, agent("i-8", "The owner continues."))])
    three = env.ingest()
    assert conversation(three, "The owner continues.").conv_id == winner
    assert withheld(three) == {ids[lose_name]: COMPETING}
    receipts = env.receipts()
    assert receipts[winner][0] == "read" and receipts[ids[lose_name]][0] == "withheld"
    with immediate(env.conn):  # the claim names the owner: no receipt is needed to tell
        env.conn.execute("DELETE FROM codex_thread_receipts")
    four = env.ingest()
    assert withheld(four) == {ids[lose_name]: COMPETING}
    assert env.claims() == {T: (HISTORY, winner)} and env.readable(ASK) == [winner]


# -- 25: rollout first ---------------------------------------------------------------------------
@pytest.mark.parametrize("sessions", ["sessions", "archived_sessions"])
def test_a_thread_first_seen_as_a_rollout_is_never_read_from_history(env: Env, sessions: str
                                                                    ) -> None:
    env.indexed(T)
    path = rollout(env.home, T, env.repo, ASK, ANSWER, sessions=sessions)
    one = env.ingest()
    owner = conversation(one, ASK).conv_id
    env.withdraw(ASK)
    recorded = env.evidence(owner)
    assert env.claims() == {T: (OTHER, None)}

    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    two = env.ingest()  # both stores
    hist = _hist(env)
    assert withheld(two) == {hist: COMPETING}
    path.unlink()
    three = env.ingest()  # history alone
    add_items(env.codex / HISTORY_DB, T, [(4, agent("i-4", "A history-only answer."))])
    four = env.ingest()
    for result in (two, three, four):
        assert withheld(result) == {hist: COMPETING}
        assert not {ASK, LATER, "A history-only answer."} & set(
            e.text for c in result.conversations if c.conv_id == hist for e in c.events)
    assert env.claims() == {T: (OTHER, None)}  # immutable
    assert env.evidence(owner) == recorded  # the rollout evidence and its withdrawal
    assert env.unread(ASK, LATER, "A history-only answer.")
    assert all(state[:2] == ("EXCLUDED_USER", None) for cid, state in env.states().items()
               if cid == hist)


# -- 26: simultaneous arrival, several rollout stores ---------------------------------------------
@pytest.mark.parametrize("stores", list(itertools.permutations(("sessions", "archived_sessions"))))
def test_rollouts_win_on_a_fresh_board_whatever_becomes_of_them(env: Env, stores) -> None:
    env.indexed(T)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    paths = [rollout(env.home, T, repo, ASK, ANSWER, sessions=name, hour=10 + n)
             for n, (name, repo) in enumerate(zip(stores, (env.repo, env.other), strict=True))]
    one = env.ingest()
    hist = _hist(env)
    assert env.claims() == {T: (OTHER, None)}
    assert withheld(one) == {hist: COMPETING}
    assert LATER not in texts(one)
    for path in paths:  # either store, then both, removed
        path.unlink()
        again = env.ingest()
        assert withheld(again) == {hist: COMPETING}
        assert env.states()[hist][:2] == ("EXCLUDED_USER", None)  # never a lineage pointer
    assert env.unread(LATER)


@pytest.mark.parametrize("body", [
    "",  # an empty placeholder still owns the thread named in its filename
    "{not json\n",  # unreadable: only the file name names the thread
    json.dumps({"timestamp": "2026-01-02T10:00:00Z", "type": "session_meta",
                "payload": {"id": T, "cwd": "/work/alpha"}}) + "\n",  # listed, and empty
    json.dumps({"timestamp": "2026-01-02T10:00:00Z", "type": "session_meta",
                "payload": {"id": T, "cwd": "/work/alpha"}}) + "\n{broken\n[1, 2\n",
])
def test_a_rollout_that_is_empty_or_fails_to_decode_still_owns_its_thread(env: Env, body: str
                                                                         ) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    day = env.codex / "sessions" / "2026" / "01" / "02"
    day.mkdir(parents=True)
    (day / f"rollout-2026-01-02T10-00-00-{T}.jsonl").write_text(body, encoding="utf-8")
    rollout(env.home, U, env.repo, ASK_U, ANSWER_U, hour=11)  # the store itself is readable
    one = env.ingest()
    if body.startswith("{not"):  # the whole store is refused: nothing is admitted beside it
        assert T not in env.claims() and withheld(one) == {_hist(env): INCOMPLETE}
    else:
        assert env.claims()[T] == (OTHER, None) and withheld(one) == {_hist(env): COMPETING}
    assert ASK not in texts(one) and env.unread(ASK)


# -- 27: history first, then a rollout ------------------------------------------------------------
@pytest.mark.parametrize("sessions", ["sessions", "archived_sessions"])
def test_a_rollout_that_arrives_after_the_history_owner_is_never_read(env: Env, sessions: str
                                                                     ) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest()
    hist = conversation(one, ASK).conv_id
    assert hist == _hist(env) and env.claims() == {T: (HISTORY, hist)}
    env.withdraw(ASK)
    marker = "A turn only the rollout file holds."
    rollout(env.home, T, env.repo, ASK, ANSWER, marker, sessions=sessions)

    two = env.ingest()  # both stores
    roll = next(iter(withheld(two)))
    assert withheld(two) == {roll: COMPETING} and roll != hist
    assert env.blocks() == {roll: COMPETING}
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    three = env.ingest()  # the owner grows: it is still read
    assert conversation(three, LATER).conv_id == hist
    only = CodexAdapter()  # only the rollout store is selected: withheld there too
    only.candidate_paths = lambda roots: [env.codex / sessions]
    alone = env.ingest(adapters={"codex": only})
    assert withheld(alone) == {roll: COMPETING} and marker not in texts(alone)
    kept = (env.codex / HISTORY_DB).read_bytes()
    (env.codex / HISTORY_DB).unlink()
    four = env.ingest()  # history absent: the rollout is still withheld
    for result in (two, three, four):
        assert withheld(result) == {roll: COMPETING}
        assert marker not in texts(result)
    assert env.claims() == {T: (HISTORY, hist)}
    assert env.unread(ASK, marker) and env.readable(ANSWER) == [hist]
    (env.codex / HISTORY_DB).write_bytes(kept)
    five = env.ingest()
    assert conversation(five, LATER).conv_id == hist and env.unread(ASK, marker)


# -- 28: wrapper first, and a wrapper together with history ---------------------------------------
@pytest.mark.parametrize("binding", [(T, None), (None, T), (T.upper(), "pt")])
@pytest.mark.parametrize("together", [False, True])
def test_a_wrapper_owns_the_thread_it_wraps(env: Env, binding, together: bool) -> None:
    env.indexed(T)
    wrapper = env.t3("t3-thread", [binding], [("user", ASK), ("assistant", ANSWER)])
    if not together:
        env.ingest()  # the wrapper alone
        assert env.claims()[T] == (OTHER, None)
    env.history({T: [*talk(ASK, ANSWER), (3, user("i-3", LATER))]})
    one = env.ingest()
    hist = _hist(env)
    assert env.claims()[T] == (OTHER, None)
    assert withheld(one) == {hist: COMPETING} and LATER not in texts(one)
    wrapper.unlink()  # the wrapper disappears: history stays withheld
    two = env.ingest()
    assert withheld(two) == {hist: COMPETING} and env.unread(LATER)
