"""Replacing a conversation's projected turns when they move, and the identity readers check.

Synthetic conversations only (in-memory or temporary projection files). A turn that moves
up, down or round a cycle keeps its event id and must not trip the unique event id or turn
position on the way; an id another conversation holds still fails; unchanged rows are not
rewritten; a held chunk stays invisible until its caller commits; one board snapshot keeps
a reader on one commit; a projected turn matches the board only as the same event with the
same full text digest. A stored digest that is not a full SHA-256 proves nothing; only a
board without the digest column is judged by event id and position.
"""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError
from aitopsy.evidence.normalize import NormalizedBatch, NormalizedConversation
from aitopsy.evidence.projection import open_projection, project_conversation, search
from aitopsy.evidence.projection_identity import (
    board_snapshot,
    disputed_turns,
    matches,
    recorded_events,
    text_digest,
)
from aitopsy.pipeline import persist as ppers
from aitopsy.policy.taint import TaintLabel

P = "alpha-0000abcd"
WORDS = {"a": "Keep the alder cache in src/alder.py warm.",
         "b": "Rotate the birch tokens in src/birch.py weekly.",
         "c": "Pin the cedar release in src/cedar.py to three.",
         "d": "Archive the dogwood notes in src/dogwood.py monthly."}


def _conv(conv_id: str, keys: list[str], *, texts: dict[str, str] | None = None,
          indexes: list[int] | None = None) -> NormalizedConversation:
    texts = texts or WORDS
    events = tuple(
        CanonicalEvent(f"{conv_id}-{key}", conv_id, idx, AuthorKind.HUMAN_TYPED,
                       MessageKind.TEXT, (ContentBlock(MessageKind.TEXT, texts[key]),))
        for idx, key in zip(indexes or range(len(keys)), keys, strict=True)
    )
    return NormalizedConversation(conv_id=conv_id, label=TaintLabel(PrivacyLane.LOCAL_ONLY, P),
                                  source_conv_ids=(conv_id,), events=events, episodes=(),
                                  segments=())


def _rows(conn: sqlite3.Connection, conv_id: str) -> list[tuple[int, str, str]]:
    return [(int(r[0]), str(r[1]), str(r[2])) for r in conn.execute(
        "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? "
        "ORDER BY turn_index", (conv_id,))]


def _rowids(conn: sqlite3.Connection, conv_id: str) -> dict[str, int]:
    return {str(r[1]): int(r[0]) for r in conn.execute(
        "SELECT rowid, event_id FROM projection_turns WHERE conv_id = ?", (conv_id,))}


def _found(conn: sqlite3.Connection, word: str) -> set[tuple[str, int]]:
    return {(h.conv_id, h.turn_index) for h in
            search(conn, word, project_id=P, lane=PrivacyLane.PRIVATE, limit=50)}


@pytest.mark.parametrize(("before", "after"), [
    (["a", "b", "c", "d"], ["b", "c", "d"]),  # a leading turn removed: every turn moves up
    (["b", "c"], ["a", "b", "c"]),  # a turn inserted ahead: every turn moves down
    (["a", "b", "c"], ["c", "a", "b"]),  # round a cycle
    (["a", "b"], ["b", "a"]),  # a swap
    (["a", "b", "c", "d"], ["a", "c", "b"]),  # a swap and a removal at the end
])
def test_moved_turns_replace_without_tripping_the_unique_identity(
        before: list[str], after: list[str]) -> None:
    conn = open_projection()
    project_conversation(conn, _conv("c1", ["a", "b"]), source_revision="r0")  # control
    project_conversation(conn, _conv("c2", before), source_revision="r1")
    assert project_conversation(conn, _conv("c2", after), source_revision="r2") == len(after)
    assert _rows(conn, "c2") == [(i, f"c2-{k}", WORDS[k]) for i, k in enumerate(after)]
    assert _rows(conn, "c1") == [(0, "c1-a", WORDS["a"]), (1, "c1-b", WORDS["b"])]
    for key, text in WORDS.items():  # the full-text index follows every move exactly
        word = text.split()[2]
        expected = {("c2", after.index(key))} if key in after else set()
        assert {hit for hit in _found(conn, word) if hit[0] == "c2"} == expected
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.execute("INSERT INTO projection_fts (projection_fts) VALUES ('integrity-check')")


def test_unchanged_rows_are_not_rewritten_and_an_append_only_adds() -> None:
    conn = open_projection()
    project_conversation(conn, _conv("c1", ["a", "b"]), source_revision="r1")
    kept = _rowids(conn, "c1")
    changes = conn.total_changes
    project_conversation(conn, _conv("c1", ["a", "b"]), source_revision="r1")
    assert conn.total_changes == changes  # a repeated scan writes nothing
    project_conversation(conn, _conv("c1", ["a", "b", "c"]), source_revision="r1")
    now = _rowids(conn, "c1")
    assert {k: now[k] for k in kept} == kept and len(now) == 3
    assert _found(conn, "cedar") == {("c1", 2)}


def test_the_same_event_with_other_text_or_labels_is_updated_in_place() -> None:
    conn = open_projection()
    project_conversation(conn, _conv("c1", ["a", "b"]), source_revision="r1")
    rowids = _rowids(conn, "c1")
    edited = {**WORDS, "b": "Rotate the hemlock tokens in src/hemlock.py weekly."}
    project_conversation(conn, _conv("c1", ["a", "b"], texts=edited), source_revision="r2")
    assert _rowids(conn, "c1") == rowids
    assert _found(conn, "birch") == set() and _found(conn, "hemlock") == {("c1", 1)}
    assert {str(r[0]) for r in conn.execute(
        "SELECT source_revision FROM projection_turns WHERE conv_id = 'c1'")} == {"r2"}


def test_an_event_id_held_by_another_conversation_still_fails() -> None:
    conn = open_projection()
    project_conversation(conn, _conv("c1", ["a", "b"]), source_revision="r1")
    clash = _conv("c2", ["c"])
    clash = NormalizedConversation(
        conv_id="c2", label=clash.label, source_conv_ids=("c2",), episodes=(), segments=(),
        events=(CanonicalEvent("c1-a", "c2", 0, AuthorKind.HUMAN_TYPED, MessageKind.TEXT,
                               (ContentBlock(MessageKind.TEXT, WORDS["c"]),)),))
    with pytest.raises(sqlite3.IntegrityError):
        project_conversation(conn, clash, source_revision="r1")
    assert _rows(conn, "c2") == []
    assert _rows(conn, "c1") == [(0, "c1-a", WORDS["a"]), (1, "c1-b", WORDS["b"])]


def test_two_rows_at_one_turn_fail_closed_without_a_write() -> None:
    conn = open_projection()
    project_conversation(conn, _conv("c1", ["a"]), source_revision="r1")
    with pytest.raises(ValueError, match="two rows at one turn"):
        project_conversation(conn, _conv("c1", ["b", "c"], indexes=[0, 0]), source_revision="r2")
    assert _rows(conn, "c1") == [(0, "c1-a", WORDS["a"])]


def _chunk(proj: sqlite3.Connection, *convs: NormalizedConversation,
           hold: bool) -> tuple[int, NormalizedBatch, Any]:
    batch = NormalizedBatch(conversations=list(convs))
    result = SimpleNamespace(unparseable=[])
    refs = {c.conv_id: {"snapshot_id": "snap-2"} for c in convs}
    count = ppers.project_chunk(proj, batch, refs, AitopsyConfig(), result,
                                project_fn=project_conversation, hold=hold)
    return count, batch, result


def test_a_held_chunk_is_invisible_until_committed_and_isolates_one_conversation(
        tmp_path: Path) -> None:
    path = tmp_path / "projection.sqlite"
    proj = open_projection(path)
    project_conversation(proj, _conv("k", ["d"]), source_revision="snap-1")
    project_conversation(proj, _conv("c1", ["a", "b"]), source_revision="snap-1")
    clash = NormalizedConversation(  # holds the event id of another conversation
        conv_id="c9", label=TaintLabel(PrivacyLane.LOCAL_ONLY, P), source_conv_ids=("c9",),
        episodes=(), segments=(),
        events=(CanonicalEvent("k-d", "c9", 0, AuthorKind.HUMAN_TYPED, MessageKind.TEXT,
                               (ContentBlock(MessageKind.TEXT, WORDS["c"]),)),))
    count, batch, result = _chunk(proj, _conv("c1", ["b", "a", "c"]), clash, hold=True)
    assert count == 3 and [c.conv_id for c in batch.conversations] == ["c1"]
    assert [cid for cid, _why in result.unparseable] == ["c9"]
    assert proj.in_transaction  # held for the caller
    with contextlib.closing(connect(path, readonly=True)) as reader:
        assert _rows(reader, "c1") == [(0, "c1-a", WORDS["a"]), (1, "c1-b", WORDS["b"])]
    proj.rollback()  # the board write failed: the previous version stays
    assert _rows(proj, "c1") == [(0, "c1-a", WORDS["a"]), (1, "c1-b", WORDS["b"])]
    _chunk(proj, _conv("c1", ["b", "a", "c"]), hold=True)
    proj.commit()  # the board recorded the chunk
    with contextlib.closing(connect(path, readonly=True)) as reader:
        assert [r[1] for r in _rows(reader, "c1")] == ["c1-b", "c1-a", "c1-c"]
    proj.execute("BEGIN")
    with pytest.raises(InvariantError):  # a held write never joins someone else's transaction
        _chunk(proj, _conv("c1", ["a"]), hold=True)
    proj.rollback()
    proj.close()


def test_board_snapshot_keeps_one_commit_for_the_whole_block(tmp_path: Path) -> None:
    path = tmp_path / "blackboard.sqlite"
    open_board(path).close()
    writer = connect(path)
    reader = connect(path, readonly=True)

    def blocks() -> int:
        return int(reader.execute("SELECT COUNT(*) FROM evidence_suppressions").fetchone()[0])

    def suppress(turn: int) -> None:
        writer.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                       "reason, suppressed_at) VALUES ('c1', ?, ?, 'PROJECT_STOPPED', 'now')",
                       (turn, turn))

    try:
        with board_snapshot(reader) as same:
            assert same is reader and blocks() == 0
            suppress(0)  # an import commits while the request runs
            assert blocks() == 0
            with board_snapshot(reader):  # nested: joins the outer snapshot
                assert blocks() == 0
            assert reader.in_transaction
        assert not reader.in_transaction and blocks() == 1
        with pytest.raises(RuntimeError), board_snapshot(reader):
            raise RuntimeError("a failing request")
        assert not reader.in_transaction
        with board_snapshot(None) as nothing:
            assert nothing is None
    finally:
        reader.close()
        writer.close()


def test_matches_requires_the_same_event_and_full_text_digest() -> None:
    text = WORDS["a"]
    row = {"event_id": "e1", "text_hash": hashlib.sha256(text.encode()).hexdigest()}
    assert text_digest(text) == row["text_hash"]
    assert matches(row, "e1", text)
    assert not matches(row, "e2", text)  # another event at this position
    assert not matches(row, "e1", text + " ")  # other text under the same id
    assert not matches(None, "e1", text) and not matches(row, None, text)
    assert not matches(row, "e1", None)
    assert not matches({"event_id": "e1", "text_hash": "h"}, "e1", "x")  # a placeholder
    assert matches({"event_id": "e1"}, "e1", "x")  # a minimal table without the column
    assert matches({"event_id": "e1", "text_hash": None}, "e1", "x")  # read as NULL there
    assert not matches({"text_hash": row["text_hash"]}, "e1", text)  # no id: never


TEXT = WORDS["a"]
REAL = hashlib.sha256(TEXT.encode()).hexdigest()
# What a damaged, restored or hand-edited board can hold where every aitopsy build stores
# the full lowercase SHA-256 hex digest of the turn's text.
UNREADABLE: dict[str, Any] = {
    "blank": "", "placeholder": "h", "short": REAL[:4], "one_short": REAL[:-1],
    "one_long": REAL + "0", "nonhex": "X" * 64, "uppercase": REAL.upper(),
    "padded": f" {REAL}", "newline": f"{REAL}\n", "blob": REAL.encode("ascii"),
    "integer": 0, "real": 1.5,
}


@pytest.mark.parametrize("stored", list(UNREADABLE.values()), ids=list(UNREADABLE))
def test_a_present_but_unreadable_digest_never_proves_the_text(stored: Any) -> None:
    assert matches({"event_id": "e1", "text_hash": REAL}, "e1", TEXT)  # control
    assert not matches({"event_id": "e1", "text_hash": stored}, "e1", TEXT)
    board = sqlite3.connect(":memory:")
    board.row_factory = sqlite3.Row
    try:  # read back from SQLite: the release declaration and an untyped legacy column
        board.execute("CREATE TABLE events (event_id TEXT, text_hash TEXT NOT NULL)")
        board.execute("CREATE TABLE loose (event_id TEXT, text_hash)")
        for table in ("events", "loose"):
            board.execute(f"INSERT INTO {table} VALUES ('e1', ?)", (stored,))
            row = board.execute(f"SELECT event_id, text_hash FROM {table}").fetchone()
            assert not matches(row, "e1", TEXT), (table, row["text_hash"])
    finally:
        board.close()


def test_only_a_board_without_the_digest_column_is_judged_by_id_and_position(
        tmp_path: Path) -> None:
    board = open_board(tmp_path / "blackboard.sqlite")
    try:  # a release board can never hold a NULL digest
        declared = {str(r[1]): int(r[3]) for r in board.execute("PRAGMA table_info(events)")}
        assert declared["text_hash"] == 1
    finally:
        board.close()
    projected = {0: ("e0", TEXT, "human_typed", "text")}
    legacy = sqlite3.connect(":memory:")
    try:
        legacy.execute("CREATE TABLE events (conv_id TEXT, turn_index INTEGER, event_id TEXT)")
        legacy.execute("INSERT INTO events VALUES ('c1', 0, 'e0')")
        recorded = recorded_events(legacy, "c1")
        assert recorded is not None and recorded[0]["text_hash"] is None  # no such column
        assert disputed_turns(recorded, projected) == frozenset()
        assert disputed_turns(recorded, {0: ("e9", TEXT, "human_typed", "text")}) == {0}
        legacy.execute("ALTER TABLE events ADD COLUMN text_hash TEXT")
        for stored in ("h", "", REAL[:4], REAL.upper(), REAL.encode("ascii")):
            legacy.execute("UPDATE events SET text_hash = ?", (stored,))
            assert disputed_turns(recorded_events(legacy, "c1") or {}, projected) == {0}
        legacy.execute("UPDATE events SET text_hash = ?", (REAL,))
        assert disputed_turns(recorded_events(legacy, "c1") or {}, projected) == frozenset()
    finally:
        legacy.close()
