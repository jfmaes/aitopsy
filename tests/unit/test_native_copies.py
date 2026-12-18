"""A native message copied by a later import is proven only by its own message identity.

Synthetic ids, board rows and records only. The key hashes a valid Claude Code message id
under a domain prefix and nothing else gets one. A recorded conversation and a later one
are linked when their leading turns agree on key, speaker, text and source digests and
time, in one compartment; the longest proven peer wins, an existing link stands, links
never form a cycle, and a withdrawal then reaches the copied turns only, both ways.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.domain.source import NativeChatRef
from aitopsy.pipeline import native_copies as nc
from aitopsy.pipeline.ingest_helpers import raw_conversation

ASK = "Keep the heron payroll export in src/heron.py for nine weeks after each close."
REPLY = "The lighthouse rota lists every keeper shift in data/rota.csv by the week."
FOLLOW = "Store the walnut audit trail in src/walnut.py beside the yearly ledger."
IDS = [f"7c0e4a1b-3d2f-4e5a-9b6c-{n:012x}" for n in range(1, 40)]
Turn = tuple[str, str, str | None, str | None]  # (author kind, text, ts, message id)


def at(second: int, day: int = 3) -> str:
    return f"2026-04-{day:02d}T08:30:{second:02d}Z"


def key(index: int, block: str = "") -> str:
    found = nc.message_key("claude_code", IDS[index], f"demo/s.jsonl#L{index}{block}")
    assert found is not None
    return found


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SHARED: list[Turn] = [("human_typed", ASK, at(0), key(0)), ("assistant", REPLY, at(1), key(1))]


def own(index: int, text: str, second: int) -> Turn:
    return ("human_typed", text, at(second), key(index))


@pytest.fixture()
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    board = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(board):
        board.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                      "status, discovered_at) VALUES ('cc', 'claude_code', 'fixture', 'dir', "
                      "'READY', 'now')")
    yield board
    board.close()


def chat(conn: sqlite3.Connection, cid: str, turns: Sequence[Turn], *,
         project: str | None = "proj", meta: dict[str, object] | None = None,
         source: dict[int, str] | None = None) -> str:
    """One recorded conversation as persist writes it (``source``: changed raw digests)."""
    stamps = [t[2] for t in turns if t[2]]
    with immediate(conn):
        conn.execute(
            "INSERT INTO conversations (conv_id, store_id, native_id, project_key, turn_count, "
            "started_at, metadata_json) VALUES (?, 'cc', ?, ?, ?, ?, ?)",
            (cid, cid, project, len(turns), min(stamps) if stamps else None,
             json.dumps(meta or {"source_conv_ids": [cid]}, sort_keys=True)))
        for i, (author, text, ts, mkey) in enumerate(turns):
            conn.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
                "ts, text_hash, object_hash, char_len, meta_json) "
                "VALUES (?, ?, ?, ?, 'text', ?, ?, ?, ?, ?)",
                (f"{cid}-{i}", cid, i, author, ts, sha(text),
                 (source or {}).get(i, sha("raw:" + text)), len(text),
                 json.dumps({nc.META_KEY: mkey} if mkey else {})))
    return cid


def link(conn: sqlite3.Connection, *convs: str) -> dict[str, tuple[str, int]]:
    with immediate(conn):
        return nc.link(conn, convs)


def lineage(conn: sqlite3.Connection, cid: str) -> object:
    (raw,) = conn.execute("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                          (cid,)).fetchone()
    return json.loads(raw).get("lineage")


def edges(conn: sqlite3.Connection) -> set[tuple[str, str, str]]:
    return {tuple(r) for r in conn.execute("SELECT src_id, dst_id, kind FROM edges")}


# -- the identity ----------------------------------------------------------------------------
def test_the_key_hashes_a_valid_claude_code_id_under_its_domain() -> None:
    first = nc.message_key("claude_code", IDS[0], "p/s.jsonl#L3")
    assert first is not None and len(first) == 32 and int(first, 16) >= 0
    assert IDS[0] not in first and IDS[0].replace("-", "") not in first
    assert first == nc.message_key("claude_code", IDS[0].upper(), "q/t.jsonl#L9")
    assert first == hashlib.sha256("\x00".join(
        (nc.DOMAIN, "claude_code", IDS[0], "")).encode()).hexdigest()[:32]
    blocks = {nc.message_key("claude_code", IDS[0], f"p/s.jsonl#L3#b{i}") for i in range(3)}
    assert len(blocks | {first}) == 4  # each block of one message is its own turn
    assert first != nc.message_key("claude_code", IDS[1], "p/s.jsonl#L3")


@pytest.mark.parametrize("value", [
    "u0", "", None, 7, "00000000-0000-0000-0000-000000000000",
    "ffffffff-ffff-ffff-ffff-ffffffffffff", "{7c0e4a1b-3d2f-4e5a-9b6c-000000000001}",
    "urn:uuid:7c0e4a1b-3d2f-4e5a-9b6c-000000000001", "7c0e4a1b3d2f4e5a9b6c000000000001",
    " 7c0e4a1b-3d2f-4e5a-9b6c-000000000001", "7c0e4a1b-3d2f-0e5a-9b6c-000000000001",
    "7c0e4a1b-3d2f-4e5a-1b6c-000000000001", "7c0e4a1b-3d2f-fe5a-9b6c-000000000001",
    "case-1-0", "7c0e4a1b-3d2f-4e5a-9b6c-000000000001-0"])
def test_ids_of_another_shape_prove_nothing(value: object) -> None:
    assert nc.message_key("claude_code", value, "p/s.jsonl#L1") is None


@pytest.mark.parametrize("adapter", ["codex", "claude_desktop", "claude_export", "t3_code",
                                     "chatgpt_export", "generic_export", "my_plugin"])
def test_other_sources_get_no_key(adapter: str) -> None:
    assert nc.message_key(adapter, IDS[0], "p/s.jsonl#L1") is None


def _records(sid: str) -> list[dict[str, object]]:
    return [{"seq": i, "locator": f"demo/{sid}.jsonl#L{i}", "role": role, "text": text,
             "ts": at(i), "author": None, "meta": {"uuid": IDS[i], "sessionId": sid,
                                                  "cwd": "/work/heron"}}
            for i, (role, text) in enumerate((("user", ASK), ("assistant", REPLY)))]


@pytest.mark.parametrize("adapter", ["claude_code", "codex", "my_plugin"])
def test_read_records_carry_the_key_only_for_claude_code(adapter: str) -> None:
    sid = "5d1e2f3a-4b5c-4d6e-8f70-818283848586"
    cand = SimpleNamespace(adapter_id=adapter, store_id=f"{adapter}:1")
    ref = NativeChatRef(f"{adapter}:1", "snap", sid, f"demo/{sid}.jsonl")
    turn_meta: dict[tuple[str, str], dict[str, object]] = {}
    raw, _model = raw_conversation("conv", "snap", cand, ref, _records(sid),
                                   config_from_mapping({}), 0, turn_meta)
    found = {loc: m.get(nc.META_KEY) for (_c, loc), m in turn_meta.items()}
    if adapter == "claude_code":
        assert sorted(found.values()) == sorted(
            nc.message_key("claude_code", IDS[i], f"demo/{sid}.jsonl#L{i}") for i in (0, 1))
    else:
        assert not any(found.values())
    assert not any(i in repr(turn_meta) for i in IDS[:2])  # what persist writes: no raw id
    assert [t.native_message_id for t in raw.turns] == IDS[:2]  # normalization input as before


# -- the proof -------------------------------------------------------------------------------
def test_a_later_copy_records_the_shared_prefix_and_one_fork_edge(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", [*SHARED, own(3, "Branch B ends with the copper report.", 9)])
    assert link(conn, "B") == {"B": ("A", 2)}
    assert lineage(conn, "B") == {"of": "A", "shared_turns": 2, "reason": nc.REASON}
    assert lineage(conn, "A") is None
    assert edges(conn) == {("B", "A", "fork")}
    meta = json.loads(conn.execute("SELECT metadata_json FROM conversations WHERE conv_id='B'"
                                   ).fetchone()[0])
    assert meta["source_conv_ids"] == ["B"]  # the rest of the record is kept


def _changed(turn: Turn, field: str) -> Turn:
    author, text, ts, mkey = turn
    other = "human_typed" if author == "assistant" else "assistant"
    return {"id": (author, text, ts, key(20)), "role": (other, text, ts, mkey),
            "text": (author, text + " ", ts, mkey), "time": (author, text, at(5, day=4), mkey),
            "old": (author, text, ts, None), "untimed": (author, text, None, mkey)}[field]


@pytest.mark.parametrize("field", ["id", "role", "text", "time", "old", "untimed"])
def test_any_difference_in_the_first_turn_proves_nothing(conn, field: str) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", [_changed(SHARED[0], field), SHARED[1]])
    assert link(conn, "B") == {} and lineage(conn, "B") is None and not edges(conn)


@pytest.mark.parametrize("field", ["id", "role", "text", "time", "old", "untimed"])
def test_the_copy_ends_at_the_first_changed_turn(conn, field: str) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", [SHARED[0], _changed(SHARED[1], field), own(2, FOLLOW, 2)])
    assert link(conn, "B") == {"B": ("A", 1)}


def test_a_changed_source_digest_ends_the_copy(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", list(SHARED), source={1: sha("another raw text")})
    assert link(conn, "B") == {"B": ("A", 1)}


def test_the_same_source_recorded_as_other_text_ends_the_copy(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])  # e.g. sanitized under other settings
    chat(conn, "B", [SHARED[0], ("assistant", REPLY.replace("rota", "<HOST>"), at(1), key(1))],
         source={1: sha("raw:" + REPLY)})
    assert link(conn, "B") == {"B": ("A", 1)}


def test_user_side_kinds_are_one_speaker(conn) -> None:
    chat(conn, "A", list(SHARED))
    chat(conn, "B", [("human_pasted", ASK, at(0), key(0)), SHARED[1]])
    assert link(conn, "B") == {"B": ("A", 2)}


@pytest.mark.parametrize("project", ["elsewhere", None])
def test_another_or_no_compartment_is_never_a_peer(conn, project: str | None) -> None:
    chat(conn, "A", list(SHARED), project=project)
    chat(conn, "B", list(SHARED))
    chat(conn, "C", list(SHARED), project=None)
    assert link(conn, "B", "C") == {}
    assert lineage(conn, "B") is None and lineage(conn, "C") is None and not edges(conn)


def test_a_recorded_same_batch_link_or_duplicate_stands(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "C", [SHARED[0], own(4, "Branch C answers differently.", 3)])
    chat(conn, "B", [*SHARED, own(2, FOLLOW, 2)], meta={
        "lineage": {"of": "C", "shared_turns": 1, "reason": "shared prefix"}})
    chat(conn, "D", list(SHARED), meta={
        "duplicate": {"of": "C", "state": "EXCLUDED_DUPLICATE_PREFIX", "reason": "x"}})
    chat(conn, "E", list(SHARED))
    with immediate(conn):  # unreadable metadata is never rewritten
        conn.execute("UPDATE conversations SET metadata_json = '{broken' WHERE conv_id = 'E'")
    assert link(conn, "B", "D", "E") == {}
    assert lineage(conn, "B") == {"of": "C", "shared_turns": 1, "reason": "shared prefix"}
    assert tuple(conn.execute("SELECT metadata_json FROM conversations WHERE conv_id = 'E'"
                              ).fetchone()) == ("{broken",)


def test_the_longest_proven_peer_wins_and_ties_are_stable(conn) -> None:
    chat(conn, "A", [*SHARED, own(5, "Branch A goes its own way.", 3)])
    chat(conn, "B", [*SHARED, own(2, FOLLOW, 2), own(6, "Branch B ends here.", 4)])
    chat(conn, "C", [*SHARED, own(2, FOLLOW, 2), own(7, "Branch C ends here.", 5)])
    assert link(conn, "C") == {"C": ("B", 3)}
    chat(conn, "D", [*SHARED, own(8, "Branch D ends here.", 6)])
    chat(conn, "E", [*SHARED, own(9, "Branch E ends here.", 7)])
    assert link(conn, "E") == {"E": ("B", 2)}  # longer peers first, then the smaller id


def test_links_never_form_a_cycle(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", [*SHARED, own(3, "Branch B.", 3)])
    chat(conn, "C", [*SHARED, own(4, "Branch C.", 4)])
    assert link(conn, "B") == {"B": ("A", 2)} and link(conn, "C") == {"C": ("A", 2)}
    assert link(conn, "A") == {}  # re-read later: every peer already leads back to it
    with immediate(conn):  # a refresh rewrote B without its link: it may link again
        conn.execute("UPDATE conversations SET metadata_json = '{}' WHERE conv_id = 'B'")
    assert link(conn, "B") == {"B": ("A", 2)}


@pytest.mark.parametrize("shape", ["long", "loop"])
def test_a_chain_too_long_or_looping_to_follow_is_never_extended(conn, shape: str) -> None:
    chat(conn, "A", list(SHARED))
    chat(conn, "ROOT", [own(30, "An unrelated root.", 30)])
    previous = "ROOT"
    for i in range(nc.MAX_CHAIN + 1 if shape == "long" else 2):
        previous = chat(conn, f"L{i:03d}", [own(31, "Unrelated chain member.", 31)],
                        meta={"lineage": {"of": previous, "shared_turns": 1}})
    if shape == "loop":  # L000 -> L001 -> L000: a damaged record that never ends
        with immediate(conn):
            conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = 'L000'",
                         (json.dumps({"lineage": {"of": "L001", "shared_turns": 1}}),))
    chat(conn, "Z", list(SHARED), meta={"lineage": {"of": previous, "shared_turns": 1}})
    assert link(conn, "A") == {}  # Z might lead back: never risk a cycle
    assert lineage(conn, "A") is None


def test_linking_again_changes_nothing(conn) -> None:
    chat(conn, "A", list(SHARED))
    chat(conn, "B", [*SHARED, own(2, FOLLOW, 2)])
    link(conn, "B")
    before = (lineage(conn, "B"), edges(conn))
    assert link(conn, "B", "B") == {} and (lineage(conn, "B"), edges(conn)) == before


def test_peers_are_found_by_their_first_instant_not_by_a_scan(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    for i in range(300):  # unrelated conversations of the same project
        chat(conn, f"N{i:03d}", [("human_typed", f"Unrelated request {i}.", at(i % 60, 9),
                                  None)])
    chat(conn, "B", [*SHARED, own(3, "Branch B.", 3)])
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        assert link(conn, "B") == {"B": ("A", 2)}
    finally:
        conn.set_trace_callback(None)
    reads = [s for s in statements if s.lstrip().upper().startswith("SELECT")]
    assert len(reads) <= 8, reads
    plan = " ".join(str(r[-1]) for r in conn.execute(
        "EXPLAIN QUERY PLAN SELECT conv_id, turn_count FROM conversations WHERE project_key = ? "
        "AND started_at = ? AND conv_id <> ?", ("proj", at(0), "B")))
    assert "idx_conversations_project" in plan


def test_many_resumed_copies_compare_only_the_longest(conn) -> None:
    history: list[Turn] = list(SHARED)
    for i in range(12):  # each resume copies everything before it and adds one turn
        history.append(own(10 + i, f"Resume {i} adds the step for module m{i}.", 10 + i))
        chat(conn, f"R{i:02d}", list(history))
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        assert link(conn, "R11") == {"R11": ("R10", 13)}
    finally:
        conn.set_trace_callback(None)
    assert sum("FROM events" in s for s in statements) <= 3  # own, first and longest peer


# -- what the recorded link carries ----------------------------------------------------------
def block(conn: sqlite3.Connection, cid: str, start: int = -1, end: int = -1) -> None:
    with immediate(conn):
        sup.record_evidence(conn, cid, start, end, reason="BIO_CORRECTION")


def held(conn: sqlite3.Connection, cid: str) -> set[tuple[int, int]]:
    return {(c.start, c.end) for c in copied.copies(conn, cid)}


@pytest.mark.parametrize(("withdrawn", "start", "end", "expect"), [
    ("A", 0, 0, {"B": {(0, 0)}}), ("B", 1, 1, {"A": {(1, 1)}}), ("A", 2, 2, {}),
    ("B", 2, 2, {}), ("A", -1, -1, {"B": {(0, 1)}}), ("B", -1, -1, {"A": {(0, 1)}})])
def test_a_withdrawal_reaches_the_copied_turns_both_ways(
        conn, withdrawn: str, start: int, end: int, expect: dict[str, set[tuple[int, int]]],
) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2)])
    chat(conn, "B", [*SHARED, own(3, "Branch B ends with the copper report.", 9)])
    block(conn, withdrawn, start, end)
    assert held(conn, "A") | held(conn, "B") == set()  # unlinked: nothing is carried
    link(conn, "B")
    assert {c: held(conn, c) for c in "AB" if held(conn, c)} == expect


def test_three_branches_recorded_one_at_a_time_share_their_common_turns(conn) -> None:
    chat(conn, "A", [*SHARED, own(2, FOLLOW, 2), own(3, "Branch A.", 3)])
    link(conn, "A")
    chat(conn, "B", [*SHARED, own(2, FOLLOW, 2), own(4, "Branch B.", 4)])
    link(conn, "B")
    chat(conn, "C", [*SHARED, own(5, "Branch C.", 5)])
    link(conn, "C")
    assert lineage(conn, "B") == {"of": "A", "shared_turns": 3, "reason": nc.REASON}
    assert lineage(conn, "C") == {"of": "A", "shared_turns": 2, "reason": nc.REASON}
    block(conn, "C", 1, 1)
    block(conn, "B", 2, 2)
    assert held(conn, "A") == {(1, 1), (2, 2)}
    assert held(conn, "B") == {(1, 1)}  # its own block is a row, not a copy
    assert held(conn, "C") == set()  # B's turn 2 is not C's turn 2
