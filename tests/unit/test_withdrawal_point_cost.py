"""A worker's question about one conversation costs what that conversation's copies cost.

Synthetic board rows only. :func:`aitopsy.pipeline.withdrawal.for_conversation` is asked on
every lease render and submit. After any write it is answered again from the board, so the
answer must start in the queried conversation's project and follow only its proven copies:
never re-read every withdrawal on the board, nor every hold and prefix of a crowded project.
Work is counted with SQLite's own operation counter and the statements a connection runs,
never with a clock.

The answers must stay those of the whole-project computation of
:mod:`aitopsy.board.withdrawal_copies` on a varied board -- forks, a later sibling without a
link, native links in both directions, a link only the copy's own metadata records, stale
and alias links, cited decisions and artifacts, a memory-map rollup, unusual project keys,
holds and whole holds -- and must follow another connection's withdrawal, a relink, an edit,
a rollback, nested savepoints and a later import at once. A batch pin answers as of the
moment it was taken.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.pipeline import withdrawal

AT = "2026-03-19T13:03:00Z"
Turn = tuple[str, str, str | None]  # (author kind, text, ts)
_SCOPED = re.compile(r"project_key\s*=\s*[?']")  # traced statements carry bound values


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def at(second: int) -> str:
    return f"2026-02-01T10:{second // 60:02d}:{second % 60:02d}Z"


def new_board(path: Path) -> sqlite3.Connection:
    """A board with one web-export store, one native store and one run."""
    db = open_board(path)
    with immediate(db):
        for store, adapter in (("w", "chatgpt_export"), ("s", "claude_code")):
            db.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES (?, ?, 'fixture', 'json', 'READY', ?)", (store, adapter, AT))
        db.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r', 'FROZEN', ?)", (AT,))
    return db


@pytest.fixture()
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    board = new_board(tmp_path / "state" / "blackboard.sqlite")
    yield board
    board.close()


def chat(db: sqlite3.Connection, cid: str, turns: Sequence[Turn], *, project: str | None = "p",
         store: str = "w", meta: dict[str, Any] | None = None,
         edge: tuple[str, str] | None = None, kinds: Sequence[str] | None = None) -> str:
    """One recorded conversation (caller's transaction), with its ingest metadata and edge."""
    db.execute(
        "INSERT INTO conversations (conv_id, store_id, native_id, project_key, turn_count, "
        "metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
        (cid, store, cid, project, len(turns), json.dumps(meta or {})))
    for i, (author, text, ts) in enumerate(turns):
        db.execute(
            "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, ts, "
            "text_hash, char_len) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (f"{cid}-{i}", cid, i, author, (kinds or ["text"] * len(turns))[i], ts, sha(text),
             len(text)))
    if edge is not None:
        db.execute("INSERT INTO edges (src_id, dst_id, kind, created_at) VALUES (?, ?, ?, ?)",
                   (cid, edge[0], edge[1], AT))
    return cid


def lineage(of: str, shared: int, reason: str = "shared prefix") -> dict[str, Any]:
    return {"lineage": {"of": of, "shared_turns": shared, "reason": reason}}


def pair(db: sqlite3.Connection, i: int, project: str, *, hold: bool = True) -> None:
    """``<project>-<i>-left`` and ``-right`` share four turns: two branches of one web export
    for an even ``i``; a native session and the fork ingest linked to it for an odd ``i``."""
    native = bool(i % 2)
    shared = [("human_typed", f"{project} {i} shared turn {j}", AT) for j in range(4)]
    left = chat(db, f"{project}-{i}-left", [*shared, ("assistant", f"{project} {i} left", AT)],
                project=project, store="s" if native else "w")
    chat(db, f"{project}-{i}-right", [*shared, ("assistant", f"{project} {i} right", AT)],
         project=project, store="s" if native else "w",
         meta=lineage(left, 4) if native else None, edge=(left, "fork") if native else None)
    if hold:
        sup.record_evidence(db, left, 1, 1, reason="OPERATOR_RETRACT")


def unrelated_write(db: sqlite3.Connection) -> None:
    with immediate(db):
        db.execute("UPDATE runs SET tokens_spent = tokens_spent + 1 WHERE run_id = 'r'")


class Meter:
    """SQLite operations and statements of one connection while the block runs."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.steps = 0
        self.statements: list[str] = []

    def _tick(self) -> int:
        self.steps += 1
        return 0

    def __enter__(self) -> Meter:
        self.conn.set_progress_handler(self._tick, 1)
        self.conn.set_trace_callback(self.statements.append)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.conn.set_progress_handler(None, 0)
        self.conn.set_trace_callback(None)


def unscoped(statements: Sequence[str]) -> list[str]:
    """Statements reading ``evidence_suppressions`` for no named conversation or project
    (the change stamps' aggregates and a first-row existence probe excepted)."""
    out = []
    for sql in statements:
        text = " ".join(sql.lower().split())
        if "from evidence_suppressions" not in text:
            continue
        if any(k in text for k in ("where conv_id", "count(*)", "max(rowid)",
                                   "exists (select 1 from evidence_suppressions)")):
            continue
        out.append(text)
    return out


def carried(conn: sqlite3.Connection, cid: str) -> set[tuple[int, int]]:
    return {(b.start, b.end) for b in withdrawal.for_conversation(conn, cid).blocks if b.copy}


# -- cost: the queried project and the queried copies only ---------------------------------
def test_a_point_query_after_an_unrelated_write_never_reads_other_projects(tmp_path) -> None:
    """Holding the queried project at four chats (web and native copies), going from 20 to
    600 copy pairs with holds in another project changes nothing a point query runs."""
    cost: dict[int, tuple[int, int]] = {}
    for unrelated in (20, 600):
        path = tmp_path / f"board-{unrelated}" / "blackboard.sqlite"
        db = new_board(path)
        cold = connect(path)
        try:
            with immediate(db):
                for i in range(2):
                    pair(db, i, "small")
                for i in range(unrelated):
                    pair(db, i, "big")
            withdrawal.for_conversation(db, "small-0-right")
            spent = []
            for conn in (db, cold):
                unrelated_write(db)
                with Meter(conn) as meter:
                    for cid in ("small-0-right", "small-1-right"):
                        w = withdrawal.for_conversation(conn, cid)
                        assert w.covers(1) and not w.covers(4) and not w.whole, cid
                assert unscoped(meter.statements) == []
                assert not [s for s in meter.statements if "'big" in s]
                spent.append(meter.steps)
            cost[unrelated] = (spent[0], spent[1])
        finally:
            cold.close()
            db.close()
    for which in (0, 1):  # own connection after a write; another connection
        assert cost[600][which] <= cost[20][which] * 1.05 + 20, cost


def test_a_point_query_parses_no_other_projects_suppressed_decisions(
        tmp_path, monkeypatch) -> None:
    """Suppressed decisions and artifacts are withdrawals too. No index leads from a
    conversation to what cites it, so SQLite still passes over every tombstone; with 20 or
    600 of each citing another project, only the citations that can name the question's
    copies are parsed, and each other tombstone costs a few SQLite operations."""
    parsed = 0
    parse = copied.SpanRef.parse

    class Counted(copied.SpanRef):
        @classmethod
        def parse(cls, value: str) -> SpanRef:
            nonlocal parsed
            parsed += 1
            return parse(value)

    monkeypatch.setattr(copied, "SpanRef", Counted)
    cost: dict[int, tuple[int, int]] = {}
    for tombstones in (20, 600):
        db = new_board(tmp_path / f"cited-{tombstones}" / "blackboard.sqlite")
        try:
            with immediate(db):
                for i in range(2):
                    pair(db, i, "small")
                _tombstone_decision(db, "d-small", [ref("small-0-left", 2)])
                for i in range(tombstones):
                    pair(db, i, "big", hold=False)
                    _tombstone_decision(db, f"d-big-{i}", [ref(f"big-{i}-left", 1)])
                    _artifact(db, f"ar-big-{i}", [ref(f"big-{i}-left", 2)], "knowledge_doc")
            withdrawal.for_conversation(db, "small-0-right")
            unrelated_write(db)
            parsed = 0
            with Meter(db) as meter:
                w = withdrawal.for_conversation(db, "small-0-right")
                assert w.covers(1) and w.covers(2) and not w.covers(4)
                assert withdrawal.for_conversation(db, "small-1-right").covers(1)
            assert unscoped(meter.statements) == []
            cost[tombstones] = (parsed, meter.steps)
        finally:
            db.close()
    assert cost[600][0] == cost[20][0], cost
    questions, unrelated = 2, 2 * (600 - 20)  # each pair adds a decision and an artifact
    assert cost[600][1] - cost[20][1] <= 25 * questions * unrelated, cost


def test_a_point_query_in_a_crowded_project_follows_only_its_own_copies(tmp_path) -> None:
    """A project of 60 or 600 chats, each pair withdrawn on one side: the statements one
    question runs do not grow with the project's other holds."""
    counts: dict[int, int] = {}
    for size in (30, 300):
        db = new_board(tmp_path / f"crowded-{size}" / "blackboard.sqlite")
        try:
            with immediate(db):
                for i in range(size):
                    pair(db, i, "p")
            unrelated_write(db)
            with Meter(db) as meter:
                for cid in ("p-0-right", "p-1-right", "p-0-left"):
                    w = withdrawal.for_conversation(db, cid)
                    assert w.covers(1) and not w.covers(4), cid
            assert unscoped(meter.statements) == []
            counts[size] = len(meter.statements)
        finally:
            db.close()
    assert counts[300] == counts[30], counts
    assert counts[300] <= 60, counts


def test_every_question_in_one_board_state_scans_the_project_a_bounded_number_of_times(
        db) -> None:
    """A bulk phase asking about each conversation in turn (a pack render loop, a pricing
    pass) shares the project scans of one board state: no N+1 full scans."""
    with immediate(db):
        for i in range(80):
            pair(db, i, "p")
    unrelated_write(db)
    convs = [str(r[0]) for r in db.execute("SELECT conv_id FROM conversations ORDER BY conv_id")]
    with Meter(db) as meter:
        found = {cid: withdrawal.for_conversation(db, cid) for cid in convs}
    for cid, w in found.items():
        assert w.covers(1) and not w.covers(0) and not w.covers(4), cid
    scans = [s for s in meter.statements if _SCOPED.search(s)]
    assert len(scans) <= 6, len(scans)
    assert len(meter.statements) <= 20 * len(convs), len(meter.statements)


def test_no_hold_in_the_project_and_already_whole_answers_stay_small(db) -> None:
    with immediate(db):
        for i in range(4):
            pair(db, i, "quiet", hold=False)
        for i in range(40):
            pair(db, i, "busy")
        sup.record_evidence(db, "busy-0-right", reason="PROJECT_STOPPED")
    unrelated_write(db)
    with Meter(db) as meter:
        assert withdrawal.for_conversation(db, "quiet-0-right").empty
        assert withdrawal.for_conversation(db, "quiet-1-right").empty
    assert len(meter.statements) <= 24, meter.statements
    assert not [s for s in meter.statements if "join events" in s.lower()]
    with Meter(db) as meter:
        w = withdrawal.for_conversation(db, "busy-0-right")
    assert w.whole and [b.copy for b in w.blocks] == [False]
    assert len(meter.statements) <= 12, meter.statements


# -- a batch pin answers as of the moment it was taken --------------------------------------
def test_a_batch_pin_answers_as_of_the_moment_it_was_taken(db) -> None:
    """Both copies hold their own rows. Re-reading one of them in the same transaction (a
    refresh batch) must not change what the pin says about the other."""
    shared: list[Turn] = [("human_typed", "pin shared request", AT),
                          ("assistant", "pin shared reply", AT)]
    with immediate(db):
        chat(db, "A", [*shared, ("assistant", "A keeps its own ending", AT)])
        chat(db, "B", [*shared, ("assistant", "B keeps its own ending", AT)])
        sup.record_evidence(db, "A", 0, 0, reason="OPERATOR_RETRACT")
        sup.record_evidence(db, "B", 1, 1, reason="BIO_CORRECTION")
    with immediate(db):
        pin = copied.view(db)
        assert withdrawal.conversations_with_blocks(db, ["A", "B"], copies=pin) == {"A", "B"}
        db.execute("DELETE FROM events WHERE conv_id = 'A'")  # A now opens with a new message
        for i, (author, text, ts) in enumerate([("human_typed", "a new opening", AT), *shared]):
            db.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, ts, text_hash) "
                "VALUES (?, 'A', ?, ?, ?, ?)", (f"A-new-{i}", i, author, ts, sha(text)))
        pinned = withdrawal.for_conversation(db, "B", copies=pin)
        assert pinned.covers(0) and pinned.covers(1)  # A's turn 0, as the pin saw it
        assert not withdrawal.for_conversation(db, "B").covers(0)  # the board moved on


# -- the same evidence, the same immediacy ------------------------------------------------
def test_answers_follow_other_connections_relinks_and_edits_at_once(tmp_path) -> None:
    path = tmp_path / "state" / "blackboard.sqlite"
    db = new_board(path)
    other = connect(path)
    try:
        talk: list[Turn] = [("human_typed", "native ask", at(1)),
                            ("assistant", "native reply", at(2)),
                            ("human_typed", "native follow", at(3))]
        with immediate(db):
            chat(db, "P", [*talk, ("assistant", "parent ending", at(4))], store="s")
            chat(db, "C", [*talk, ("assistant", "child ending", at(5))], store="s")
            sup.record_evidence(db, "P", 1, 1, reason="OPERATOR_RETRACT")
        assert carried(db, "C") == set()  # two native files: only ingest proves a copy
        with immediate(other):  # relinked by another connection
            other.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = 'C'",
                          (json.dumps(lineage("P", 3)),))
            other.execute("INSERT INTO edges (src_id, dst_id, kind, created_at) "
                          "VALUES ('C', 'P', 'fork', ?)", (AT,))
        assert carried(db, "C") == {(1, 1)}
        with immediate(other):  # an external withdrawal
            sup.record_evidence(other, "P", 0, 0, reason="BIO_CORRECTION")
        assert carried(db, "C") == {(0, 0), (1, 1)}
        with immediate(other):  # an edit: the copy's reply is no longer the same turn
            other.execute("UPDATE events SET text_hash = ? WHERE conv_id = 'C' AND turn_index = 1",
                          (sha("native reply, edited"),))
        assert carried(db, "C") == {(0, 0), (1, 2)}  # proven turn 0; the unproven claim held
        with immediate(other):
            other.execute("UPDATE events SET text_hash = ? WHERE conv_id = 'C' AND turn_index = 1",
                          (sha("native reply"),))
            other.execute("DELETE FROM edges WHERE src_id = 'C'")
        # The parent finds its copy only through the edge; the copy still names its parent.
        assert carried(db, "C") == set()
        with immediate(other):
            sup.record_evidence(other, "C", 2, 2, reason="NOISE_COHORT")
        assert carried(db, "P") == {(2, 2)}  # recorded only in the copy's own metadata
        with immediate(other):
            other.execute("UPDATE conversations SET metadata_json = '{}' WHERE conv_id = 'C'")
        assert carried(db, "P") == set() and carried(db, "C") == set()
    finally:
        other.close()
        db.close()


def test_answers_follow_rollbacks_savepoints_and_later_imports(tmp_path) -> None:
    path = tmp_path / "state" / "blackboard.sqlite"
    db = new_board(path)
    other = connect(path)
    try:
        talk: list[Turn] = [("human_typed", "export ask", at(1)),
                            ("assistant", "export reply", at(2)),
                            ("human_typed", "export follow", at(3))]
        with immediate(db):
            chat(db, "E1", [*talk, ("assistant", "first ending", at(4))])
            chat(db, "E2", [*talk, ("assistant", "second ending", at(5))])
        assert carried(db, "E2") == set()
        db.execute("BEGIN IMMEDIATE")
        sup.record_evidence(db, "E1", 1, 1, reason="OPERATOR_RETRACT")
        assert carried(db, "E2") == {(1, 1)}
        db.execute("ROLLBACK")
        assert carried(db, "E2") == set()
        db.execute("BEGIN IMMEDIATE")
        db.execute("SAVEPOINT outer_hold")
        sup.record_evidence(db, "E1", 0, 0, reason="OPERATOR_RETRACT")
        db.execute("SAVEPOINT inner_hold")
        sup.record_evidence(db, "E1", 2, 2, reason="BIO_CORRECTION")
        assert carried(db, "E2") == {(0, 0), (2, 2)}
        db.execute("ROLLBACK TO inner_hold")
        assert carried(db, "E2") == {(0, 0)}
        db.execute("ROLLBACK TO outer_hold")
        assert carried(db, "E2") == set()
        db.execute("RELEASE outer_hold")
        sup.record_evidence(db, "E1", 2, 2, reason="BIO_CORRECTION")
        db.execute("COMMIT")
        assert carried(db, "E2") == {(2, 2)}
        with immediate(other):  # a later import: a third branch, recorded with no link
            chat(other, "E3", [*talk, ("assistant", "third ending", at(6))])
        assert carried(db, "E3") == {(2, 2)}
        with immediate(other):  # a later branch withdrawn on its own copy of the request
            chat(other, "E4", [*talk[:2], ("assistant", "fourth ending", at(7))])
            sup.record_evidence(other, "E4", 0, 0, reason="NOISE_COHORT")
        assert carried(db, "E1") == {(0, 0)} and carried(db, "E3") == {(0, 0), (2, 2)}
    finally:
        other.close()
        db.close()


def _tombstone_decision(conn: sqlite3.Connection, decision: str, refs: list[str]) -> None:
    conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                 "span_refs_json, created_at) VALUES (?, 'p', 's', ?, ?)",
                 (decision, json.dumps(refs), AT))
    sup.record_target(conn, project_key="p", target_kind="decision", target_id=decision,
                      reason="OPERATOR_RETRACT", prior_status="ACTIVE")


def test_a_rolled_back_citation_never_answers_for_a_later_one(tmp_path) -> None:
    """A suppressed decision recorded and rolled back, then another committed: the second
    tombstone takes the same row id and count. Only what is committed may be cited."""
    path = tmp_path / "state" / "blackboard.sqlite"
    db = new_board(path)
    other = connect(path)
    try:
        with immediate(db):
            chat(db, "Q", [("human_typed", "cited ask", at(1)), ("assistant", "cited reply", at(2)),
                           ("assistant", "cited ending", at(3))], store="s")
        db.execute("BEGIN IMMEDIATE")
        _tombstone_decision(db, "d-rolled-back", ["Q:2-2#0-5@0a1b2c3d"])
        assert withdrawal.for_conversation(db, "Q").covers(2)
        db.execute("ROLLBACK")
        assert withdrawal.for_conversation(db, "Q").empty
        with immediate(other):
            _tombstone_decision(other, "d-committed", ["Q:0-0#0-5@0a1b2c3d"])
        w = withdrawal.for_conversation(db, "Q")
        assert w.covers(0) and not w.covers(2)
        assert withdrawal.conversations_with_blocks(db, ["Q"]) == {"Q"}
    finally:
        other.close()
        db.close()


def test_a_question_interrupted_mid_scan_leaves_nothing_half_learned(db) -> None:
    """A read that fails part-way (interrupted, busy) propagates; the next question in the
    same board state, through the same cached view, still finds every copy."""
    with immediate(db):
        for i in range(6):
            pair(db, i, "p")
    unrelated_write(db)
    view = copied.view(db)
    scanning = False

    def watch(sql: str) -> None:
        nonlocal scanning
        scanning = scanning or "e.turn_index =" in sql

    db.set_trace_callback(watch)
    db.set_progress_handler(lambda: int(scanning), 1)
    try:
        with pytest.raises(sqlite3.OperationalError):
            copied.copies(db, "p-0-right")
    finally:
        db.set_trace_callback(None)
        db.set_progress_handler(None, 0)
    assert scanning and copied.view(db) is view  # the same board state, the same view
    assert {(c.start, c.end) for c in copied.copies(db, "p-0-right")} == {(1, 1)}
    assert carried(db, "p-2-right") == {(1, 1)}


def test_in_memory_legacy_holds_still_reach_proven_copies(db) -> None:
    """A whole hold a reader adds in memory (a board not upgraded yet) is carried as well."""
    with immediate(db):
        pair(db, 0, "p", hold=False)
    ranges: dict[str, list[tuple[int, int]]] = {"p-0-left": [(-1, -1)]}
    refs: set[str] = set()
    copied.extend_index(db, ranges, refs)
    assert ranges["p-0-right"] == [(0, 3)] and not refs
    assert carried(db, "p-0-right") == set()  # workers read upgraded boards: rows only


# -- the same answers as the whole-project computation ------------------------------------
def reference(conn: sqlite3.Connection) -> dict[str, tuple[copied.Copy, ...]]:
    """Every compartment computed whole, from every withdrawal the board records."""
    sources = copied.board_withdrawals(conn)
    where = copied._Reader(conn).compartments(sources)
    by_key: dict[str, dict[str, tuple[copied.Held, ...]]] = defaultdict(dict)
    for conv in sorted(sources):
        if where.get(conv):
            by_key[str(where[conv])][conv] = sources[conv]
    out: dict[str, tuple[copied.Copy, ...]] = {}
    for key, found in sorted(by_key.items()):
        out.update(copied.propagate(copied._Reader(conn), key, found))
    return out


def own_rows(conn: sqlite3.Connection, cid: str) -> set[tuple[int, int]]:
    return {(int(a), int(b)) for a, b in conn.execute(
        "SELECT turn_start, turn_end FROM evidence_suppressions WHERE conv_id = ?", (cid,))}


def assert_point_answers_match(conn: sqlite3.Connection, extra: Sequence[str] = ()) -> None:
    expected = reference(conn)
    convs = [str(r[0]) for r in conn.execute("SELECT conv_id FROM conversations ORDER BY 1")]
    convs += list(extra)
    whole = {c for c in convs if (-1, -1) in own_rows(conn, c)}
    for cid in convs:  # a fresh view per question: each one starts from its own conversation
        want = () if cid in whole else expected.get(cid, ())
        assert copied.CopyView.build(conn).of(conn, cid) == want, cid
    shared = copied.CopyView.build(conn)  # one view answering every question in turn
    for cid in reversed(convs):
        assert shared.of(conn, cid) == (() if cid in whole else expected.get(cid, ())), cid
    want_targets = {c for c in convs if c not in whole and expected.get(c)}
    assert copied.CopyView.build(conn).targets(conn, convs) == want_targets
    unrelated_write(conn)
    for cid in convs:
        w = withdrawal.for_conversation(conn, cid)
        got = {(b.start, b.end, b.reason, b.at) for b in w.blocks if b.copy}
        want = set() if w.whole else {(c.start, c.end, c.reason, c.at)
                                      for c in expected.get(cid, ())}
        assert got == want, cid
    index = sup.SuppressionIndex.load(conn)
    for cid in convs:
        assert set(index.ranges.get(cid, ())) == own_rows(conn, cid) | {
            (c.start, c.end) for c in expected.get(cid, ()) if c.ref is None}, cid
    assert {c.ref for found in expected.values() for c in found if c.ref} <= index.span_refs


def _artifact(conn: sqlite3.Connection, aid: str, refs: list[str], kind: str) -> None:
    conn.execute("INSERT OR IGNORE INTO objects (hash, kind, size_bytes, body, created_at) "
                 "VALUES (?, 'artifact', 2, X'6f6b', ?)", ("a" * 64, AT))
    conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                 "status, project_key, created_at, updated_at) VALUES (?, ?, 't', ?, "
                 "'local_only', 'VERIFIED', 'alpha', ?, ?)", (aid, kind, "a" * 64, AT, AT))
    for ref in refs:
        conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, verified) "
                     "VALUES (?, ?, 1)", (aid, ref))
    sup.record_target(conn, project_key="alpha", target_kind="artifact", target_id=aid,
                      reason="NOISE_COHORT", prior_status="VERIFIED", artifact_version=1,
                      body_hash="a" * 64, evidence_hash="b" * 64)


def ref(cid: str, turn: int) -> str:
    return SpanRef(cid, turn, turn, 0, 4, "0a1b2c3d").format()


def test_point_answers_match_the_whole_project_on_a_varied_board(db) -> None:
    ask, reply, follow = (("human_typed", "export ask", at(1)),
                          ("assistant", "export reply", at(2)),
                          ("human_typed", "export follow", at(3)))
    nask, nreply, nfollow = (("human_typed", "native ask", at(20)),
                             ("assistant", "native reply", at(21)),
                             ("human_typed", "native follow", at(22)))
    hidden: Turn = ("system", "hidden export preamble", None)
    weird = "we%ird_'key\"ü"
    with immediate(db):
        # Web-export branches: linked forks, a nested fork and a later unlinked sibling.
        chat(db, "X1", [ask, reply, follow, ("assistant", "x1 ending", at(4))], project="alpha")
        chat(db, "X2", [ask, reply, follow, ("assistant", "x2 ending", at(5))], project="alpha",
             meta=lineage("X1", 3), edge=("X1", "fork"))
        chat(db, "X3", [ask, reply, ("assistant", "x3 ending", at(6))], project="alpha",
             meta=lineage("X1", 2), edge=("X1", "fork"))
        chat(db, "X4", [ask, reply, follow, ("assistant", "x4 ending", at(7))], project="alpha")
        chat(db, "X5", [ask, reply, follow, ("assistant", "x2 ending", at(5)),
                        ("human_typed", "x5 nested", at(8))], project="alpha",
             meta=lineage("X2", 4), edge=("X2", "fork"))
        # Anchored after an untimed opening, untimed repeats, the same words later.
        chat(db, "Y1", [hidden, ("human_typed", "y ask", at(10)), ("assistant", "y reply", at(11)),
                        ("assistant", "y1 ending", at(12))], project="alpha")
        chat(db, "Y2", [hidden, ("human_typed", "y ask", at(10)), ("assistant", "y reply", at(11)),
                        ("assistant", "y2 ending", at(13))], project="alpha")
        chat(db, "U1", [("human_typed", "untimed ask", None), ("assistant", "untimed", None)],
             project="alpha")
        chat(db, "U2", [("human_typed", "untimed ask", None), ("assistant", "untimed", None)],
             project="alpha")
        chat(db, "T1", [("human_typed", "export ask", at(30)),
                        ("assistant", "export reply", at(31))], project="alpha")
        # Native sessions: a chain, a duplicate, a link only metadata records, a stale link.
        chat(db, "N1", [nask, nreply, nfollow, ("assistant", "n1 ending", at(23))], project="alpha",
             store="s")
        chat(db, "N2", [nask, nreply, nfollow, ("assistant", "n2 ending", at(24))], project="alpha",
             store="s", meta=lineage("N1", 3), edge=("N1", "fork"))
        chat(db, "N3", [nask, nreply, ("assistant", "n3 ending", at(25))], project="alpha",
             store="s", meta=lineage("N2", 2), edge=("N2", "fork"))
        chat(db, "N4", [nask, nreply, nfollow, ("assistant", "n1 ending", at(23))], project="alpha",
             store="s", meta={"duplicate": {"of": "N1", "state": "EXCLUDED_DUPLICATE_LINEAGE",
                                            "reason": "identical turns"}}, edge=("N1", "lineage"))
        chat(db, "N5", [nask, nreply, ("assistant", "n5 ending", at(26))], project="alpha",
             store="s", meta=lineage("N1", 2))  # no edge
        chat(db, "N6", [nask, ("assistant", "native reply, edited", at(21)), nfollow,
                        ("assistant", "n6 ending", at(27))], project="alpha", store="s",
             meta=lineage("N1", 3), edge=("N1", "fork"))
        chat(db, "R1", [("human_typed", "repeat ask", at(40)), ("assistant", "repeat", at(41))],
             project="alpha", store="s")
        chat(db, "R2", [("human_typed", "repeat ask", at(40)), ("assistant", "repeat", at(41))],
             project="alpha", store="s")
        # An adapter alias proven on visible prose.
        chat(db, "AT", [("human_typed", "alias ask", None), ("assistant", "alias reply", None),
                        ("human_typed", "alias follow", None)], project="alpha", store="s")
        chat(db, "AL", [("human_typed", "alias ask", None), ("tool_call", "ls src", None),
                        ("assistant", "alias reply", None), ("assistant", "alias end", None)],
             project="alpha", store="s",
             meta=lineage("AT", 3, "alias prose copy (unverified id)"), edge=("AT", "fork"),
             kinds=["text", "command", "text", "text"])
        # Another project linked to this one, empty and missing keys, an unusual key.
        chat(db, "B1", [nask, nreply, ("assistant", "b1 ending", at(28))], project="beta",
             store="s", meta=lineage("N1", 2), edge=("N1", "fork"))
        for key, prefix in (("", "E"), (None, "Z"), (weird, "W")):
            chat(db, f"{prefix}1", [ask, ("assistant", f"{prefix} one", at(50))], project=key)
            chat(db, f"{prefix}2", [ask, ("assistant", f"{prefix} two", at(51))], project=key)
            sup.record_evidence(db, f"{prefix}1", 0, 0, reason="NOISE_COHORT")
        for cid, start, end in (("X1", 1, 1), ("X3", 2, 2), ("N3", 0, 0), ("N5", 1, 1),
                                ("Y2", -1, -1), ("U1", 0, 0), ("R1", 0, 0), ("AT", 1, 1),
                                ("AL", 0, 0), ("B1", -1, -1), ("X5", 4, 4)):
            sup.record_evidence(db, cid, start, end, reason="BIO_CORRECTION")
        _tombstone_decision(db, "d-x2", [ref("X2", 0), "not a span ref"])
        _artifact(db, "ar_doc", [ref("N2", 2)], "knowledge_doc")
        _artifact(db, "ar_mm_rollup", [ref("N1", 3)], "memory_map")
    expected = reference(db)
    # A few anchors for the reader: what each path is meant to carry.
    assert {(c.start, c.end) for c in expected["X4"]} >= {(0, 0), (1, 1)}  # unlinked sibling
    assert {(c.start, c.end) for c in expected["N1"]} >= {(0, 0), (1, 1)}  # child -> parent
    assert any(c.doubt for c in expected["N6"])  # a stale link holds its unproven claim
    assert {(c.start, c.end) for c in expected["AL"]} >= {(2, 2)}  # alias prose order
    assert {(c.start, c.end) for c in expected["Y1"]} == {(0, 2)}  # whole -> copied part
    assert {(c.start, c.end) for c in expected["W2"]} == {(0, 0)}
    assert not {"U2", "R2", "T1", "E2", "Z2", "B1"} & set(expected)
    assert_point_answers_match(db, extra=["ghost"])


def test_a_closure_larger_than_the_cited_scope_reads_every_citation_alike(db) -> None:
    """Seventy branches of one export tree share their request: one closure, past
    :data:`~aitopsy.board.withdrawal_copies.CITED_SCOPE`, answered from every citation."""
    request: Turn = ("human_typed", "wide export request", at(1))
    reply: Turn = ("assistant", "wide export reply", at(2))
    with immediate(db):
        for b in range(copied.CITED_SCOPE + 6):
            chat(db, f"wide-{b:02d}", [request, reply, ("assistant", f"ending {b}", at(3 + b))])
        _tombstone_decision(db, "d-wide", [ref("wide-07", 1)])
        sup.record_evidence(db, "wide-11", 0, 0, reason="NOISE_COHORT")
    assert carried(db, "wide-42") == {(0, 0), (1, 1)}
    assert_point_answers_match(db)


def _random_board(db: sqlite3.Connection, seed: int) -> None:
    """Families of branches with random links, stale claims, missing edges and holds."""
    rnd = random.Random(seed)
    convs: list[str] = []
    with immediate(db):
        for fam in range(28):
            project = rnd.choice(["r0", "r0", "r1"])
            native = rnd.random() < 0.5
            store = "s" if native else "w"
            length = rnd.randint(2, 6)
            timed = [rnd.random() < 0.85 for _ in range(length)]
            root: list[Turn] = [
                (rnd.choice(["human_typed", "assistant", "human_pasted"]),
                 f"f{fam} turn {j}", at(fam * 10 + j) if timed[j] else None)
                for j in range(length)]
            members = [chat(db, f"f{fam}-root", root, project=project, store=store)]
            bodies = {members[0]: root}
            for b in range(rnd.randint(1, 4)):
                parent = rnd.choice(members)
                base = bodies[parent]
                keep = rnd.randint(1, len(base))
                body = [*base[:keep], ("assistant", f"f{fam} branch {b} ending", at(fam * 10 + 7))]
                if rnd.random() < 0.15 and keep > 1:  # an edit inside the claimed part
                    j = rnd.randrange(keep)
                    body[j] = (body[j][0], body[j][1] + " (edited)", body[j][2])
                cid = f"f{fam}-b{b}"
                meta, edge = None, None
                if native or rnd.random() < 0.4:
                    claim = keep + (1 if rnd.random() < 0.1 else 0)
                    meta = lineage(parent, claim)
                    edge = None if rnd.random() < 0.2 else (parent, "fork")
                elif rnd.random() < 0.1:
                    meta = {"duplicate": {"of": parent, "state": "EXCLUDED_DUPLICATE_PREFIX"}}
                    edge = (parent, "prefix_of")
                members.append(chat(db, cid, body, project=project, store=store, meta=meta,
                                    edge=edge))
                bodies[cid] = body
            convs += members
        for cid in rnd.sample(convs, 24):
            if rnd.random() < 0.2:
                sup.record_evidence(db, cid, reason="OPERATOR_RETRACT")
            else:
                turn = rnd.randint(0, 3)
                sup.record_evidence(db, cid, turn, turn + rnd.randint(0, 1),
                                    reason=rnd.choice(sup.REASONS))
        cites = [ref(cid, rnd.randint(0, 2)) for cid in rnd.sample(convs, 4)]
        db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                   "span_refs_json, created_at) VALUES ('d-random', 'r0', 's', ?, ?)",
                   (json.dumps(cites), AT))
        sup.record_target(db, project_key="r0", target_kind="decision", target_id="d-random",
                          reason="BIO_CORRECTION", prior_status="ACTIVE")


@pytest.mark.parametrize("seed", [3, 11, 29, 47])
def test_point_answers_match_the_whole_project_on_random_families(db, seed) -> None:
    _random_board(db, seed)
    assert reference(db)  # the board does carry something
    assert_point_answers_match(db)
