"""A withdrawal reaches every proven copy of the same turns, and nothing else.

Synthetic board rows only. Branches of one conversation (owner, child, sibling, nested),
an unrecorded later sibling, exact and prefix duplicates, a stale recorded link and an
adapter alias: a withdrawal on any copy holds the same turns on all of them, keeps its
reason and time, and never reaches a branch's own ending, another project, another time,
another position, another role or an unrelated untimed repeat.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import AuthorKind
from aitopsy.pipeline import withdrawal
from aitopsy.pipeline.suppress import SuppressRequest, suppress

ASK = "Retain the firecrest invoices for six months in src/invoices.py unless closed."
REPLY = "The county council validates vendor registration forms with src/validation.py."
FOLLOW = "Please keep the mariner documentation in src/mariner.py concise for the release."
ENDS = {k: f"Branch {k} keeps the tangerine forecast in reports/{k}.csv for the quarter."
        for k in "abcdefgh"}
Turn = tuple[str, str, str | None]  # (author kind, text, ts)


def at(second: int) -> str:
    return f"2026-02-01T10:00:{second:02d}Z"


SHARED: list[Turn] = [("human_typed", ASK, at(0)), ("assistant", REPLY, at(1))]


def end(key: str, second: int) -> Turn:
    return ("assistant", ENDS[key], at(second))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture()
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A board with a web export (every branch of a tree is a chat) and a native store."""
    board = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(board):
        for store, adapter in (("st", "chatgpt_export"), ("nat", "claude_code")):
            board.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES (?, ?, 'fixture', 'dir', 'READY', 'now')",
                (store, adapter))
    yield board
    board.close()


def chat(conn: sqlite3.Connection, cid: str, turns: Sequence[Turn], *, project: str = "proj",
         lineage: tuple[str, int] | None = None, duplicate: tuple[str, str] | None = None,
         reason: str | None = None, kinds: Sequence[str] | None = None,
         store: str = "st") -> str:
    """One recorded conversation (+ its ingest metadata and edge when a link is given)."""
    meta: dict[str, object] = {}
    if lineage is not None:
        meta["lineage"] = {"of": lineage[0], "shared_turns": lineage[1],
                           "reason": reason or "shared prefix"}
    if duplicate is not None:
        meta["duplicate"] = {"of": duplicate[0], "state": duplicate[1],
                             "reason": reason or "identical turns"}
    with immediate(conn):
        conn.execute(
            "INSERT INTO conversations (conv_id, store_id, native_id, project_key, turn_count, "
            "metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
            (cid, store, cid, project, len(turns), json.dumps(meta)))
        for i, (author, text, ts) in enumerate(turns):
            conn.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
                "ts, text_hash, char_len) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (f"{cid}-{i}", cid, i, author, (kinds or ["text"] * len(turns))[i], ts,
                 sha(text), len(text)))
        if lineage is not None or duplicate is not None:
            kind = "fork" if lineage is not None else (
                "prefix_of" if duplicate and duplicate[1].endswith("PREFIX") else "lineage")
            conn.execute("INSERT INTO edges (src_id, dst_id, kind, created_at) "
                         "VALUES (?, ?, ?, 'now')",
                         (cid, (lineage or duplicate or ("",))[0], kind))
    return cid


def block(conn: sqlite3.Connection, cid: str, start: int = -1, end_: int = -1,
          reason: str = "BIO_CORRECTION") -> str:
    with immediate(conn):
        sup.record_evidence(conn, cid, start, end_, reason=reason)
    row = conn.execute("SELECT suppressed_at FROM evidence_suppressions WHERE conv_id = ? "
                       "AND turn_start = ? AND turn_end = ?", (cid, start, end_)).fetchone()
    return str(row[0])


def spans(conn: sqlite3.Connection, cid: str) -> set[tuple[int, int]]:
    return {(c.start, c.end) for c in copied.copies(conn, cid)}


def family(conn: sqlite3.Connection) -> None:
    """Owner A, children B and C forked after the shared request and reply."""
    chat(conn, "A", [*SHARED, end("a", 3)])
    chat(conn, "B", [*SHARED, end("b", 4)], lineage=("A", 2))
    chat(conn, "C", [*SHARED, end("c", 5)], lineage=("A", 2))


# -- directions, ranges, endings ----------------------------------------------------------
def test_owner_withdrawal_reaches_both_branches_with_its_reason_and_time(conn) -> None:
    family(conn)
    when = block(conn, "A", 0, 0)
    for cid in ("B", "C"):
        (carried,) = copied.copies(conn, cid)
        assert (carried.start, carried.end, carried.reason, carried.at) == (
            0, 0, "BIO_CORRECTION", when)
        assert not carried.doubt and not carried.cited and not carried.whole
    assert copied.copies(conn, "A") == ()
    w = withdrawal.for_conversation(conn, "B")
    assert w.covers(0) and not w.covers(1) and not w.whole
    assert w.reason == "withdrawn:BIO_CORRECTION" and [b.copy for b in w.blocks] == [True]


def test_child_withdrawal_reaches_owner_and_sibling(conn) -> None:
    family(conn)
    block(conn, "B", 1, 1)
    assert spans(conn, "A") == spans(conn, "C") == {(1, 1)}
    assert spans(conn, "B") == set()


def test_a_branch_ending_is_never_carried(conn) -> None:
    family(conn)
    block(conn, "B", 2, 2)
    assert spans(conn, "A") == spans(conn, "C") == set()
    assert withdrawal.conversations_with_blocks(conn, ["A", "B", "C"]) == {"B"}


def test_whole_withdrawal_becomes_the_copied_part_never_the_copy(conn) -> None:
    family(conn)
    block(conn, "C")
    for cid in ("A", "B"):
        assert spans(conn, cid) == {(0, 1)}
        w = withdrawal.for_conversation(conn, cid)
        assert not w.whole and not w.covers(2)
    assert withdrawal.conversations_with_blocks(conn, ["A", "B", "C", "Z"]) == {"A", "B", "C"}


def test_a_range_is_clipped_to_the_copied_part(conn) -> None:
    family(conn)
    block(conn, "A", 1, 2)
    assert spans(conn, "B") == spans(conn, "C") == {(1, 1)}


def test_nested_branches_stop_at_each_divergence(conn) -> None:
    follow: Turn = ("human_typed", FOLLOW, at(2))
    chat(conn, "A", [*SHARED, follow, end("a", 3)])
    chat(conn, "B", [*SHARED, follow, end("b", 4)], lineage=("A", 3))
    chat(conn, "C", [*SHARED, end("c", 5)], lineage=("B", 2))  # forks from the child
    block(conn, "A", 2, 2)
    assert spans(conn, "B") == {(2, 2)} and spans(conn, "C") == set()
    block(conn, "C", 1, 1)  # through the child's parent to the grandparent and back
    assert spans(conn, "A") == spans(conn, "B") - {(2, 2)} == {(1, 1)}


# -- copies that record no link, and repeats that are not copies --------------------------
def test_a_later_sibling_without_a_recorded_link_is_protected(conn) -> None:
    family(conn)
    block(conn, "A", 0, 0)
    chat(conn, "D", [*SHARED, end("d", 6)])  # imported later, normalized alone: no link
    assert spans(conn, "D") == {(0, 0)}
    assert withdrawal.for_conversation(conn, "D").covers(0)


def test_unrelated_repeats_stay_available(conn) -> None:
    family(conn)
    chat(conn, "P", [*SHARED, end("d", 6)], project="other")  # another project
    chat(conn, "T", [("human_typed", ASK, at(30)), ("assistant", REPLY, at(31))])  # later
    chat(conn, "Q", [("human_typed", FOLLOW, at(0)), *SHARED])  # after another history
    chat(conn, "R", [("assistant", ASK, at(0)), ("assistant", REPLY, at(1))])  # another role
    chat(conn, "U1", [("human_typed", ASK, None), ("assistant", REPLY, None)])
    chat(conn, "U2", [("human_typed", ASK, None), ("assistant", REPLY, None)])  # untimed
    block(conn, "A")
    block(conn, "U1")
    for cid in ("P", "T", "Q", "R", "U2"):
        assert spans(conn, cid) == set(), cid
        assert not withdrawal.for_conversation(conn, cid).blocks, cid
    index = sup.SuppressionIndex.load(conn)
    assert not any(cid in index.ranges for cid in ("P", "T", "Q", "R", "U2"))


def test_unrelated_native_sessions_repeating_the_same_turns_stay_independent(conn) -> None:
    turns = [*SHARED, end("a", 3)]
    chat(conn, "N1", turns, store="nat")
    chat(conn, "N2", turns, store="nat")  # same words, even the same recorded times
    block(conn, "N1", 0, 0)
    assert spans(conn, "N2") == set()  # sessions are files: only ingest can prove a copy
    assert not withdrawal.for_conversation(conn, "N2").blocks
    chat(conn, "N3", turns, store="nat", duplicate=("N1", "EXCLUDED_DUPLICATE_LINEAGE"))
    assert spans(conn, "N3") == {(0, 0)}  # what ingest proved is followed


def test_a_reclassified_user_turn_is_still_the_same_turn(conn) -> None:
    family(conn)
    chat(conn, "J", [("harness_injected", ASK, at(0)), SHARED[1], end("d", 6)])
    block(conn, "A", 0, 1)
    assert spans(conn, "J") == {(0, 1)}


# -- duplicates and recorded links --------------------------------------------------------
def test_exact_and_prefix_duplicates_without_timestamps_follow_the_recorded_proof(conn) -> None:
    untimed: list[Turn] = [("human_typed", ASK, None), ("assistant", REPLY, None),
                           ("human_typed", FOLLOW, None)]
    chat(conn, "K", untimed)
    chat(conn, "X", untimed, duplicate=("K", "EXCLUDED_DUPLICATE_LINEAGE"))
    chat(conn, "Y", untimed[:2], duplicate=("K", "EXCLUDED_DUPLICATE_PREFIX"),
         reason="strict prefix re-snapshot")
    block(conn, "X", 2, 2)  # withdrawn on the excluded copy: the keeper is what workers see
    assert spans(conn, "K") == {(2, 2)} and spans(conn, "Y") == set()
    block(conn, "K")
    assert spans(conn, "X") == {(0, 2)} and spans(conn, "Y") == {(0, 1)}


def test_a_stale_link_withholds_only_its_unproven_claim(conn) -> None:
    follow: Turn = ("human_typed", FOLLOW, at(2))
    chat(conn, "A", [*SHARED, follow, end("a", 3)])
    edited: Turn = ("assistant", REPLY + " (re-rendered)", at(1))
    chat(conn, "S", [SHARED[0], edited, follow, end("e", 4)], lineage=("A", 3))
    block(conn, "A", 2, 2)
    (held,) = copied.copies(conn, "S")
    assert (held.start, held.end, held.doubt) == (1, 2, True)  # never the ending (turn 3)
    block(conn, "A", 0, 0)
    assert spans(conn, "S") == {(0, 0), (1, 2)}


def test_links_across_compartments_are_not_followed(conn) -> None:
    chat(conn, "A", [*SHARED, end("a", 3)])
    chat(conn, "B", [*SHARED, end("b", 4)], project="other", lineage=("A", 2))
    block(conn, "A")
    block(conn, "B", 1, 1)
    assert spans(conn, "A") == spans(conn, "B") == set()


def test_alias_copies_pair_prose_turns_in_order(conn) -> None:
    reason = "alias prose copy (unverified id)"
    chat(conn, "T", [("human_typed", ASK, None), ("assistant", REPLY, None),
                     ("human_typed", FOLLOW, None)])
    chat(conn, "AL", [("human_typed", ASK, None), ("tool_call", "ls src", None),
                      ("assistant", REPLY, None), ("assistant", ENDS["e"], None)],
         lineage=("T", 3), reason=reason, kinds=["text", "command", "text", "text"])
    block(conn, "T", 1, 1)
    assert spans(conn, "AL") == {(2, 2)}  # the reply is the alias's second prose turn
    block(conn, "AL", 1, 1)  # a tool row was never compared: nothing to carry
    assert spans(conn, "T") == set()
    block(conn, "AL", 0, 0)
    assert spans(conn, "T") == {(0, 0)}


def test_an_unprovable_alias_pair_withholds_the_claimed_part(conn) -> None:
    chat(conn, "T", [("human_typed", ASK, None), ("assistant", REPLY, None)])
    chat(conn, "AL", [("human_typed", ASK, None), ("assistant", ENDS["f"], None),
                      ("assistant", ENDS["g"], None)],
         lineage=("T", 2), reason="alias prose copy (unverified id)")
    block(conn, "T", 1, 1)
    (held,) = copied.copies(conn, "AL")
    assert (held.start, held.end, held.doubt) == (0, 1, True)  # turn 2 is the alias's own


# -- what is carried --------------------------------------------------------------------
def _tombstone_decision(conn: sqlite3.Connection, refs: list[str]) -> str:
    with immediate(conn):
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                      "span_refs_json, created_at) VALUES ('d1', 'proj', 's', ?, 'now')",
                      (json.dumps(refs),))
        sup.record_target(conn, project_key="proj", target_kind="decision", target_id="d1",
                          reason="OPERATOR_RETRACT", prior_status="ACTIVE")
    return str(conn.execute("SELECT suppressed_at FROM artifact_suppressions").fetchone()[0])


def _artifact(conn: sqlite3.Connection, aid: str, refs: list[str], kind: str = "knowledge_doc"
              ) -> None:
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO objects (hash, kind, size_bytes, body, created_at) "
                     "VALUES (?, 'artifact', 2, X'6f6b', 'now')", ("a" * 64,))
        conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                     "status, project_key, created_at, updated_at) VALUES (?, ?, 't', ?, "
                     "'local_only', 'VERIFIED', 'proj', 'now', 'now')", (aid, kind, "a" * 64))
        for ref in refs:
            conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, verified) "
                         "VALUES (?, ?, 1)", (aid, ref))


def test_a_tombstoned_citation_is_an_exact_ref_for_readers_and_a_turn_for_workers(conn) -> None:
    family(conn)
    when = _tombstone_decision(conn, ["A:0-0#0-12@0a1b2c3d"])
    index = sup.SuppressionIndex.load(conn)
    assert {"B:0-0#0-12@0a1b2c3d", "C:0-0#0-12@0a1b2c3d"} <= index.span_refs
    assert "B" not in index.ranges and index.blocks_ref("B:0-0#0-12@0a1b2c3d")
    w = withdrawal.for_conversation(conn, "B")
    assert [(b.start, b.end, b.reason, b.at, b.copy) for b in w.blocks] == [
        (0, 0, "OPERATOR_RETRACT", when, True)]
    # The evidence-block probe of a decision keeps its row-only rule for citations.
    assert not copied.intersects(conn, ["B:0-0#0-12@0a1b2c3d"])


def test_a_memory_map_citation_is_not_carried(conn) -> None:
    family(conn)
    _artifact(conn, "ar_mm_rollup", ["A:1-1#0-9@0a1b2c3d"], kind="memory_map")
    with immediate(conn):
        sup.record_target(conn, project_key="proj", target_kind="artifact",
                          target_id="ar_mm_rollup", reason="OPERATOR_RETRACT",
                          prior_status="VERIFIED", artifact_version=1, body_hash="a" * 64,
                          evidence_hash="b" * 64)
    assert spans(conn, "B") == set() and "B:1-1#0-9@0a1b2c3d" not in (
        sup.SuppressionIndex.load(conn).span_refs)


def test_mid_flight_checks_see_the_original_time(conn) -> None:
    family(conn)
    before = "0000-01-01T00:00:00Z"
    when = block(conn, "A", 0, 0)
    w = withdrawal.for_conversation(conn, "B")
    assert w.changed_since(before) and not w.changed_since(when + "~")
    assert w.as_of(before).empty and w.as_of(when + "~").covers(0)


def test_readers_and_the_liveness_probe_see_carried_blocks(conn) -> None:
    family(conn)
    block(conn, "A", 0, 0)
    index = sup.SuppressionIndex.load(conn)
    assert (0, 0) in index.ranges["B"] and index.blocks_ref("C:0-0#0-5@0a1b2c3d")
    assert not index.blocks_ref("C:2-2#0-5@0a1b2c3d")
    with immediate(conn):
        for did, ref in (("cites-copy", "C:0-0#0-5@0a1b2c3d"), ("cites-end", "C:2-2#0-5@0a1b2c3d")):
            conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                         "span_refs_json, created_at) VALUES (?, 'proj', 's', ?, 'now')",
                         (did, json.dumps([ref])))
    assert sup.decision_evidence_suppressed(conn, "cites-copy")
    assert not sup.decision_evidence_suppressed(conn, "cites-end")


def test_the_echo_rule_runs_on_the_copy(conn) -> None:
    echo = f"Noted: {ASK} I will do that."
    chat(conn, "A", [*SHARED, end("a", 3)])
    chat(conn, "B", [*SHARED, ("assistant", echo, at(4))], lineage=("A", 2))
    block(conn, "A", 0, 0)
    proj = sqlite3.connect(":memory:")
    try:
        proj.execute("CREATE TABLE projection_turns (conv_id TEXT, turn_index INTEGER, text TEXT)")
        proj.executemany("INSERT INTO projection_turns VALUES ('B', ?, ?)",
                         [(0, ASK), (1, REPLY), (2, echo)])
        rows = [(0, "human_typed", ASK, "text"), (1, "assistant", REPLY, "text"),
                (2, "assistant", echo, "text")]
        held = withdrawal.withheld_turns(conn, proj, "B", rows)
        assert held.turns == frozenset({0, 2}) and not held.whole
    finally:
        proj.close()


# -- suppression engine: delivered copies are retracted too ---------------------------------
def test_suppress_tombstones_artifacts_citing_a_copy_but_records_only_the_request(conn) -> None:
    family(conn)
    _artifact(conn, "ar_copy", ["B:0-0#0-12@0a1b2c3d"])
    _artifact(conn, "ar_end", ["B:2-2#0-12@0a1b2c3d"])
    out = suppress(conn, SuppressRequest(ranges=["A:0-0"], reason="BIO_CORRECTION"))
    assert out["applied"]["artifacts_suppressed"] == 1
    assert sup.target_suppressed(conn, None, "artifact", "ar_copy")
    assert not sup.target_suppressed(conn, None, "artifact", "ar_end")
    assert [tuple(r) for r in conn.execute(
        "SELECT conv_id, turn_start, turn_end FROM evidence_suppressions")] == [("A", 0, 0)]


# -- re-import: a refreshed copy keeps the block where its turns went ---------------------
def rewrite(conn: sqlite3.Connection, cid: str, turns: Sequence[Turn]) -> None:
    """What a refresh does to a recorded conversation (caller's transaction): new events,
    and the metadata of a chat normalized again without its old owner (no recorded link)."""
    conn.execute("DELETE FROM events WHERE conv_id = ?", (cid,))
    conn.execute("UPDATE conversations SET turn_count = ?, metadata_json = '{}' "
                 "WHERE conv_id = ?", (len(turns), cid))
    for i, (author, text, ts) in enumerate(turns):
        conn.execute(
            "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
            "ts, text_hash, char_len) VALUES (?, ?, ?, ?, 'text', ?, ?, ?)",
            (f"{cid}-r{i}", cid, i, author, ts, sha(text), len(text)))


def _refresh(conn: sqlite3.Connection, batch: dict[str, Sequence[Turn]]) -> list[object]:
    from aitopsy.pipeline.withdrawal_refresh import RefreshGuard

    outcomes = []
    with immediate(conn):
        guard = RefreshGuard(conn, list(batch))
        for cid, turns in batch.items():
            held = guard.capture(cid)
            rewrite(conn, cid, turns)
            outcomes.append(guard.apply(held))
    return outcomes


def _rows(conn: sqlite3.Connection, cid: str) -> list[tuple[int, int, str, str]]:
    return [tuple(r) for r in conn.execute(
        "SELECT turn_start, turn_end, reason, cohort FROM evidence_suppressions "
        "WHERE conv_id = ? ORDER BY turn_start", (cid,))]


def test_a_copy_that_moves_in_a_refresh_is_recorded_where_it_went(conn) -> None:
    from aitopsy.pipeline.withdrawal_refresh import COPY_COHORT

    family(conn)
    block(conn, "A", 1, 1, reason="OPERATOR_RETRACT")
    inserted: Turn = ("human_typed", FOLLOW, at(40))
    _refresh(conn, {"B": [inserted, *SHARED, end("b", 4)]})  # a turn now precedes the copy
    assert _rows(conn, "B") == [(2, 2, "OPERATOR_RETRACT", COPY_COHORT)]
    assert withdrawal.for_conversation(conn, "B").covers(2)
    assert not withdrawal.for_conversation(conn, "B").covers(3)


def test_a_native_copy_keeps_its_block_when_a_refresh_loses_its_recorded_link(conn) -> None:
    from aitopsy.pipeline.withdrawal_refresh import COPY_COHORT

    chat(conn, "X", [*SHARED, end("a", 3)], store="nat")
    chat(conn, "Y", [*SHARED, end("b", 4)], store="nat", lineage=("X", 2))
    block(conn, "X", 0, 0, reason="OPERATOR_RETRACT")
    assert spans(conn, "Y") == {(0, 0)}  # only the recorded proof carries it
    # Y grows and is read again without X (the owner's file is gone): no link is recorded.
    _refresh(conn, {"Y": [*SHARED, end("b", 4), end("c", 5)]})
    assert _rows(conn, "Y") == [(0, 0, "OPERATOR_RETRACT", COPY_COHORT)]
    assert withdrawal.for_conversation(conn, "Y").covers(0)
    _refresh(conn, {"Y": [*SHARED, end("b", 4), end("c", 5)]})  # a replay adds nothing
    assert len(_rows(conn, "Y")) == 1


def test_a_copy_that_left_the_conversation_holds_nothing_whole(conn) -> None:
    family(conn)
    block(conn, "A", 1, 1)
    other = [("human_typed", FOLLOW, at(50)), end("d", 51), end("e", 52)]
    (outcome,) = _refresh(conn, {"B": other})  # a re-export now shows another branch here
    assert outcome is None and _rows(conn, "B") == []
    w = withdrawal.for_conversation(conn, "B")
    assert w.empty and not w.whole
    assert spans(conn, "C") == {(1, 1)}  # the withdrawal stays where it is recorded


def test_a_copy_refreshed_after_its_source_in_one_batch_is_judged_before_both(conn) -> None:
    family(conn)
    block(conn, "A", 1, 1)
    lead: Turn = ("human_typed", FOLLOW, at(40))
    _refresh(conn, {"A": [lead, *SHARED, end("a", 3)],
                    "B": [("human_typed", FOLLOW, at(41)), *SHARED, end("b", 4)]})
    assert (2, 2) in {(a, b) for a, b, _r, _c in _rows(conn, "A")}
    assert {(a, b) for a, b, _r, _c in _rows(conn, "B")} == {(2, 2)}  # not lost in the batch


# -- the shared view: bounded, and current for this and every other connection ------------
def test_the_view_follows_own_writes_other_connections_and_rollbacks(conn, tmp_path) -> None:
    family(conn)
    first = copied.view(conn)
    assert copied.view(conn) is first  # nothing written or committed since
    other = connect(tmp_path / "state" / "blackboard.sqlite")
    try:
        block(other, "A", 0, 0)  # committed by another connection
        assert spans(conn, "B") == {(0, 0)}
    finally:
        other.close()
    conn.execute("BEGIN IMMEDIATE")
    sup.record_evidence(conn, "A", 1, 1, reason="BIO_CORRECTION")
    assert spans(conn, "B") == {(0, 0), (1, 1)}  # read inside the transaction, never kept
    conn.execute("ROLLBACK")
    assert spans(conn, "B") == {(0, 0)}


def test_views_are_bounded(tmp_path: Path) -> None:
    path = tmp_path / "state" / "blackboard.sqlite"
    open_board(path).close()
    conns = [connect(path) for _ in range(copied.MAX_VIEWS + 3)]
    try:
        views = [copied.view(each) for each in conns]
        assert len(copied._VIEWS) <= copied.MAX_VIEWS
        assert copied.view(conns[-1]) is views[-1]  # the newest connections stay cached
    finally:
        for each in conns:
            each.close()


def test_pinned_vocabularies_match_their_sources() -> None:
    from aitopsy.evidence import alias_proof

    recorded = {alias_proof.REASON_ALIAS_SHARED, alias_proof.REASON_ALIAS_COPY,
                alias_proof.REASON_ALIAS_PREFIX}
    assert recorded == copied.ALIAS_REASONS
    assert {kind.value for kind in AuthorKind} == set(copied.ROLES)
