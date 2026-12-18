"""Supersession chains and withdrawal links on a synthetic board (no CLI, no sinks).

* :func:`aitopsy.board.outbox.chain_head` has no hop cap, costs one lookup per decision it
  walks, remembers resolved prefixes per operation and still follows a chain that a
  concurrent fold extended; cycles and dangling links terminate.
* compile's backward walk visits each decision once per run, so a run with thousands of
  successive updates withdraws the original copy behind the true head in linear work.
* :func:`aitopsy.board.outbox.link_successor` and :func:`escalate_link` are mandatory over
  wait: ``WAIT`` only for a freshly queued withdrawal, escalation keeps the run that queued
  it, ``IMMEDIATE`` never moves back and settled history is never rewritten.
* :func:`aitopsy.board.outbox.replacement_blocker` treats a replacement queued for another
  physical store behind the same route as delivered elsewhere.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.pipeline.compile import Outcome, _chain_back, _retract_superseded, artifact_id_for

PROJECT = "proj-chain"
NOW = "2026-03-01T00:00:00Z"


@contextmanager
def _counted(conn: sqlite3.Connection) -> Iterator[list[str]]:
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    try:
        yield seen
    finally:
        conn.set_trace_callback(None)


def _chain(conn: sqlite3.Connection, n: int, *, prefix: str = "d") -> list[str]:
    """``n + 1`` decisions ``d0 -> d1 -> ... -> dn`` (only the last one is active)."""
    ids = [f"{prefix}{i:05d}" for i in range(n + 1)]
    with immediate(conn):
        for i in reversed(range(n + 1)):  # successors first: the forward links exist
            conn.execute(
                "INSERT INTO decision_records (decision_id, project_key, statement, status, "
                "superseded_by, span_refs_json, created_at) VALUES (?, ?, ?, ?, ?, '[]', ?)",
                (ids[i], PROJECT, f"Set the pool timeout in src/cache.py to {30 + i} seconds.",
                 "ACTIVE" if i == n else "SUPERSEDED", ids[i + 1] if i < n else None, NOW))
    return ids


def _selects(statements: list[str]) -> int:
    return sum(1 for s in statements if s.lstrip().upper().startswith("SELECT"))


def test_chain_head_has_no_hop_cap_and_costs_one_lookup_per_hop(
        board: sqlite3.Connection) -> None:
    ids = _chain(board, 3000)
    with _counted(board) as statements:
        assert outbox.chain_head(board, ids[0]) == ids[-1]
    assert _selects(statements) == len(ids)  # one lookup per decision walked
    memo: dict[str, str] = {}
    assert outbox.chain_head(board, ids[0], memo=memo) == ids[-1]
    with _counted(board) as statements:
        assert all(outbox.chain_head(board, d, memo=memo) == ids[-1] for d in ids[::100])
    assert _selects(statements) <= 2 * len(ids[::100])  # remembered: re-read the head only


def test_memoized_head_follows_a_concurrent_extension(board: sqlite3.Connection) -> None:
    ids = _chain(board, 40)
    memo: dict[str, str] = {}
    assert outbox.chain_head(board, ids[3], memo=memo) == ids[-1]
    newer = "e00001"
    with immediate(board):  # another fold supersedes the remembered head meanwhile
        board.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                      "created_at) VALUES (?, ?, 'Set the pool timeout to 90 seconds.', ?)",
                      (newer, PROJECT, NOW))
        board.execute("UPDATE decision_records SET status = 'SUPERSEDED', superseded_by = ? "
                      "WHERE decision_id = ?", (newer, ids[-1]))
    assert outbox.chain_head(board, ids[3], memo=memo) == newer
    assert outbox.chain_head(board, ids[0], memo=memo) == newer


def test_cycles_and_dangling_links_terminate(board: sqlite3.Connection) -> None:
    ids = _chain(board, 3, prefix="c")
    board.execute("PRAGMA foreign_keys = OFF")
    with immediate(board):  # only a tampered board can hold these (I8 reports them)
        board.execute("UPDATE decision_records SET status = 'SUPERSEDED', superseded_by = ? "
                      "WHERE decision_id = ?", (ids[0], ids[-1]))
        board.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                      "status, superseded_by, created_at) VALUES ('x1', ?, 's', 'SUPERSEDED', "
                      "'missing', ?)", (PROJECT, NOW))
    for start in ids:
        assert outbox.chain_head(board, start) in ids
        assert outbox.chain_head(board, start, memo={}) in ids
    assert sorted(_chain_back(board, PROJECT, ids[0])) == sorted(ids)
    assert outbox.chain_head(board, "x1") == "missing"  # never mistaken for a live head


def test_backward_walk_visits_each_decision_once_per_run(board: sqlite3.Connection) -> None:
    ids = _chain(board, 1200)
    assert _chain_back(board, PROJECT, ids[-1]) == list(reversed(ids))  # full history
    seen: set[str] = set()
    with _counted(board) as statements:
        walked = [d for target in ids[:-1] for d in _chain_back(board, PROJECT, target, seen=seen)]
    assert walked == ids[:-1]  # one pass over the chain for one row per update
    assert _selects(statements) <= 3 * len(ids)


def _artifact(conn: sqlite3.Connection, decision: str, run_id: str) -> str:
    aid = artifact_id_for(PROJECT, decision)
    body = ObjectStore(conn).put_text(f"# {decision}", kind="artifact")
    conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "run_id, created_at, updated_at, project_key, bucket) VALUES (?, 'knowledge_doc', 'T', "
        "?, 'local_only', 'VERIFIED', ?, ?, ?, ?, 'general_dev')",
        (aid, body, run_id, NOW, NOW, PROJECT))
    return aid


def _single_run_history(conn: sqlite3.Connection, n: int) -> tuple[list[str], str]:
    from aitopsy.board import ledger

    for run in ("r0", "r1"):
        ledger.create_run(conn, run)
    ids = _chain(conn, n)
    store = ObjectStore(conn)
    with immediate(conn):
        conn.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
                     "created_at) VALUES (?, 0, 'r0', 'ADD_DECISION', ?, ?)",
                     (PROJECT, ids[0], NOW))
        conn.executemany(
            "INSERT INTO project_folds (project_key, seq, run_id, op_kind, target_id, new_id, "
            "created_at) VALUES (?, ?, 'r1', 'SUPERSEDE', ?, ?, ?)",
            [(PROJECT, i, ids[i - 1], ids[i], NOW) for i in range(1, n + 1)])
        first = _artifact(conn, ids[0], "r0")
        _artifact(conn, ids[-1], "r1")
    item, _ = outbox.enqueue(conn, "sqlite", first, store.put_json({"artifact_id": first}))
    claimed = outbox.claim_item(conn, item.outbox_id)
    assert claimed is not None
    outbox.mark_committed(conn, item.outbox_id, claim_token=claimed.claim_token)
    return ids, first


@pytest.mark.parametrize("n", [300, 1200])
def test_long_single_run_withdraws_the_original_behind_the_true_head(
        board: sqlite3.Connection, n: int) -> None:
    ids, first = _single_run_history(board, n)
    outcome = Outcome("DELIVERABLE", "enqueued", artifact_id_for(PROJECT, ids[-1]), "local_only")
    with _counted(board) as statements:
        stats = _retract_superseded(board, "r1", {ids[-1]: outcome})
    assert stats["retracted"] == 1 and not stats["retracted_immediate"]
    links = board.execute("SELECT o.artifact_id, s.decision_id, s.successor_id, s.mode "
                          "FROM outbox_successors s JOIN sink_outbox o USING (outbox_id)"
                          ).fetchall()
    assert [tuple(r) for r in links] == [(first, ids[0], ids[-1], "WAIT")]
    assert len(statements) <= 12 * n  # linear in the real chain, no quadratic rescans


def _retract_row(conn: sqlite3.Connection, aid: str, payload: str, *, settle: bool = False
                 ) -> tuple[int, bool]:
    item, created = outbox.enqueue(conn, "sqlite", aid, payload, op=outbox.OutboxOp.RETRACT)
    if settle:
        claimed = outbox.claim_item(conn, item.outbox_id)
        assert claimed is not None
        outbox.mark_committed(conn, item.outbox_id, claim_token=claimed.claim_token)
    return item.outbox_id, created


def _link(conn: sqlite3.Connection, oid: int) -> tuple[str, str, str, str]:
    row = conn.execute("SELECT run_id, decision_id, successor_id, mode FROM outbox_successors "
                       "WHERE outbox_id = ?", (oid,)).fetchone()
    return tuple(row) if row else ()  # type: ignore[return-value]


def test_links_are_mandatory_over_wait_and_never_downgrade(board: sqlite3.Connection) -> None:
    kw = {"project": PROJECT}
    fresh, created = _retract_row(board, "a1", "1" * 64)
    assert created and outbox.link_successor(board, fresh, run_id="r1", decision_id="d1",
                                             successor_id="d2", wait=True, **kw)
    assert _link(board, fresh) == ("r1", "d1", "d2", "WAIT")
    # A later mandatory cause escalates the queued ordinary withdrawal: the run that
    # queued it stays, the cause becomes the mandatory one.
    assert outbox.link_successor(board, fresh, run_id="r3", decision_id="d7",
                                 successor_id="d8", wait=False, **kw)
    assert _link(board, fresh) == ("r1", "d7", "d8", "IMMEDIATE")
    # Nothing ever moves back to WAIT.
    assert not outbox.link_successor(board, fresh, run_id="r4", decision_id="d9",
                                     successor_id="d10", wait=True, **kw)
    assert _link(board, fresh) == ("r1", "d7", "d8", "IMMEDIATE")
    # A withdrawal that already existed unlinked (suppression, liveness, privacy or
    # routing hold) is mandatory by construction: a supersession links it IMMEDIATE.
    held, _ = _retract_row(board, "a2", "2" * 64)
    again, created = _retract_row(board, "a2", "2" * 64)
    assert again == held and not created
    outbox.link_successor(board, held, run_id="r2", decision_id="d3", successor_id="d4",
                          wait=True, fresh=created, **kw)
    assert _link(board, held)[3] == "IMMEDIATE"
    # Settled history is never rewritten.
    done, _ = _retract_row(board, "a3", "3" * 64)
    outbox.link_successor(board, done, run_id="r1", decision_id="d5", successor_id="d6",
                          wait=True, **kw)
    claimed = outbox.claim_item(board, done)
    assert claimed is not None
    outbox.mark_committed(board, done, claim_token=claimed.claim_token)
    assert not outbox.escalate_link(board, done, decision_id="d9", successor_id="d10")
    assert _link(board, done) == ("r1", "d5", "d6", "WAIT")


def test_replacement_queued_for_another_store_counts_as_delivered_elsewhere(
        board: sqlite3.Connection) -> None:
    from aitopsy.board import ledger
    from aitopsy.sinks.ownership import Owners

    store = ObjectStore(board)
    for run in ("r0", "r1"):
        ledger.create_run(board, run)
    ids = _chain(board, 1, prefix="o")
    with immediate(board):
        old = _artifact(board, ids[0], "r0")
        new = _artifact(board, ids[1], "r1")
        board.execute("UPDATE artifacts SET status = 'RETRACTED' WHERE artifact_id = ?", (old,))

    def envelope(aid: str, owner: str) -> str:
        return store.put_json({"schema": "delivery.v1", "artifact_id": aid, "owner_fp": owner})

    replacement, _ = outbox.enqueue(board, "sqlite", new, envelope(new, "b" * 64))
    withdrawal, _ = outbox.enqueue(board, "sqlite", old, envelope(old, "a" * 64),
                                   op=outbox.OutboxOp.RETRACT)
    outbox.link_successor(board, withdrawal.outbox_id, run_id="r1", project=PROJECT,
                          decision_id=ids[0], successor_id=ids[1], wait=True)
    assert outbox.replacement_blocker(board, withdrawal) == replacement.outbox_id  # route-only
    owners = Owners(store)
    assert outbox.replacement_blocker(board, withdrawal, owner_of=owners) is None
    same, _ = outbox.enqueue(board, "sqlite", new, json.dumps({"v": 2}).encode().hex())
    assert outbox.replacement_blocker(board, withdrawal, owner_of=owners) == same.outbox_id
