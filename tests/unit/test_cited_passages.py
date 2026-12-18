"""Board-level proof of a suppressed citation's passage (:mod:`aitopsy.board.cited_passages`).

Hand-built boards (the real migrations, synthetic events) check what
:class:`~aitopsy.board.suppressions.SuppressionIndex` withholds once a note citing one
sentence of a message is suppressed: the original citation and every citation that contains,
lies inside or partly overlaps it, in the message or in a whole-turn repeat of it proven by the
same full-turn digest in the same chat. Half-open endpoints, the independent sentence, the
neighbour, the same words in another chat or inside other text, multi-turn citations, damaged
digests, legacy lengths, malformed refs, rollup-only suppressions, boards without events and
an unreadable board are covered, and so is the cost: nothing is read for an index or a chat
without a suppressed citation, and each chat at most once per index.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest

from aitopsy.board import cited_passages as cp
from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef

SECRET = "Pin the orchard cache warmup in src/catalog.py to the hazel replica at dawn."
CLEAN = "Rotate the catalog exports in src/catalog.py every Tuesday for auditors."
NEIGHBOUR = "Archive the walnut summaries under src/catalog.py after each quarterly review."
MESSAGE = f"{SECRET} {CLEAN}"
EDGE = len(SECRET)  # the withdrawn passage is MESSAGE[0:EDGE]
CHAT = [MESSAGE, NEIGHBOUR, MESSAGE, f"Before we start: {MESSAGE}"]
AT = "2026-03-19T13:03:00Z"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _span(texts: Sequence[str], start: int, end: int, lo: int = 0, hi: int | None = None,
          conv: str = "c1") -> str:
    joined = "\n".join(texts[start:end + 1])
    return SpanRef.from_text(conv, start, end, joined, lo, len(joined) if hi is None else hi
                             ).format()


CITED = _span(CHAT, 0, 0, 0, EDGE)  # the suppressed note: the first sentence only


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('s', 'claude_code', 'fixture', 'json', 'READY', ?)",
                     (AT,))
    yield conn
    conn.close()


def _chat(conn: sqlite3.Connection, conv: str, texts: Sequence[str], *,
          digests: Mapping[int, str] | None = None, lengths: Mapping[int, int] | None = None
          ) -> None:
    with immediate(conn):
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                     "turn_count) VALUES (?, 's', ?, 'p', ?)", (conv, conv, len(texts)))
        for i, text in enumerate(texts):
            conn.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, ts, text_hash, "
                "char_len) VALUES (?, ?, ?, 'human_typed', ?, ?, ?)",
                (f"{conv}-e{i}", conv, i, AT, (digests or {}).get(i, _sha(text)),
                 (lengths or {}).get(i, len(text))))


def _suppress(conn: sqlite3.Connection, did: str, refs: Sequence[str]) -> None:
    """A suppressed decision citing ``refs`` (what ``aitopsy suppress --ids`` records)."""
    with immediate(conn):
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                     "span_refs_json, created_at) VALUES (?, 'p', 's', ?, ?)",
                     (did, json.dumps(list(refs)), AT))
        sup.record_target(conn, project_key="p", target_kind="decision", target_id=did,
                          reason="TIER0_COMPLIANCE", prior_status="ACTIVE",
                          evidence_digest=sup.evidence_digest(refs))


def _events_read(statements: list[str]) -> list[str]:
    """The passage proof's own reads (the copy proof reads event identities separately)."""
    return [s for s in statements if "turn_index, text_hash, char_len FROM events" in s]


def test_the_original_a_containing_a_contained_and_an_overlapping_citation_are_blocked(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    _suppress(board, "d1", [CITED])
    index = sup.SuppressionIndex.load(board)
    withheld = [
        CITED,  # the original citation
        _span(CHAT, 0, 0),  # the full message: contains the passage
        _span(CHAT, 0, 0, 3, 9),  # inside it
        _span(CHAT, 0, 0, EDGE - 5, EDGE + 10),  # straddles the end of the passage
        _span(CHAT, 0, 0, EDGE - 1, EDGE),  # its last character
        _span(CHAT, 0, 1),  # a larger span over the message and its neighbour
    ]
    assert all(index.blocks_cited(r) and index.overlaps_cited(r) for r in withheld)
    readable = [
        _span(CHAT, 0, 0, EDGE + 1),  # the independent second sentence of the same message
        _span(CHAT, 0, 0, EDGE),  # starts exactly where the passage ends (half-open)
        _span(CHAT, 0, 0, 4, 4),  # an empty range shows nothing
        _span(CHAT, 0, 1, EDGE + 1),  # the second sentence and the neighbour
        _span(CHAT, 1, 1),  # the healthy neighbour
    ]
    assert not any(index.blocks_cited(r) for r in readable)
    assert index.keep_refs([_span(CHAT, 0, 0), readable[0]]) == [readable[0]]
    assert index.blocks_evidence([readable[0], _span(CHAT, 0, 0)])
    assert not index.blocks_evidence([readable[0], readable[-1]])


def test_the_raw_reader_gate_keeps_its_exact_meaning(board: sqlite3.Connection) -> None:
    """A single requested span is judged later by the raw reader, after its own rules."""
    _chat(board, "c1", CHAT)
    _suppress(board, "d1", [CITED])
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_ref(CITED)  # the exact citation, as before
    assert not index.blocks_ref(_span(CHAT, 0, 0))  # the full message: the reader decides
    assert index.blocks_cited(_span(CHAT, 0, 0))  # ... while a note citing it is withdrawn
    assert index.blocks_evidence([_span(CHAT, 0, 0)])
    assert index.keep_refs([_span(CHAT, 0, 0)]) == []
    with immediate(board):
        sup.record_evidence(board, "c1", 1, 1, reason="NOISE_COHORT")
    ranged = sup.SuppressionIndex.load(board)
    assert ranged.blocks_ref(_span(CHAT, 1, 1)) and ranged.blocks_cited(_span(CHAT, 1, 1))


def test_a_whole_turn_repeat_keeps_the_original_interval_at_the_second_position(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    _chat(board, "c2", [NEIGHBOUR, MESSAGE])  # the same words in another chat
    _suppress(board, "d1", [CITED])
    index = sup.SuppressionIndex.load(board)
    for ref in (_span(CHAT, 2, 2), _span(CHAT, 2, 2, 0, 5), _span(CHAT, 2, 2, EDGE - 1),
                _span(CHAT, 1, 2, 3)):
        assert index.blocks_cited(ref), ref  # turn 2 holds the same complete text
    assert not index.blocks_cited(_span(CHAT, 2, 2, EDGE + 1))  # its independent sentence
    assert not index.blocks_cited(_span(CHAT, 2, 2, EDGE))  # half-open at the new position too
    # the same words inside other text are no whole-turn repeat; words are never searched
    assert not index.blocks_cited(_span(CHAT, 3, 3))
    assert not index.blocks_cited(_span(CHAT, 3, 3, 17, 17 + EDGE))
    # another conversation holding the identical message is not withdrawn
    assert not index.blocks_cited(_span([NEIGHBOUR, MESSAGE], 1, 1, conv="c2"))


def test_a_suppressed_whole_message_withdraws_every_note_inside_it(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    _suppress(board, "d1", [_span(CHAT, 0, 0)])  # the longer note is the one withdrawn
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_cited(CITED)  # contained: the first sentence
    assert index.blocks_cited(_span(CHAT, 0, 0, EDGE + 1))  # contained: the second sentence
    assert index.blocks_cited(_span(CHAT, 2, 2, EDGE + 1))  # ... and in the repeat
    assert not index.blocks_cited(_span(CHAT, 0, 1, len(MESSAGE)))  # separator and neighbour
    assert not index.blocks_cited(_span(CHAT, 1, 1))


def test_citations_of_several_turns_use_recorded_lengths_or_withhold_whole(
        board: sqlite3.Connection) -> None:
    texts = [MESSAGE, NEIGHBOUR, "Thanks, that is all for the catalog today."]
    _chat(board, "c1", texts)
    pair = _span(texts, 0, 1, EDGE + 1, len(MESSAGE) + 1 + 10)  # second sentence + 10 chars
    _suppress(board, "d1", [pair])
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_cited(_span(texts, 0, 0, EDGE + 5, EDGE + 9))
    assert index.blocks_cited(_span(texts, 1, 1, 0, 5)) and index.blocks_cited(_span(texts, 1, 2))
    assert not index.blocks_cited(_span(texts, 0, 0, 0, EDGE))  # the first sentence
    assert not index.blocks_cited(_span(texts, 1, 1, 10))  # the rest of the neighbour
    assert not index.blocks_cited(_span(texts, 0, 1, 0, EDGE))  # cut with the recorded lengths
    # a candidate of several turns is cut the same way: it reaches turn 1 only after 10 chars
    assert not index.blocks_cited(_span(texts, 1, 2, 10))


def test_legacy_lengths_withhold_a_multi_turn_citation_whole(board: sqlite3.Connection) -> None:
    texts = [MESSAGE, NEIGHBOUR, "Thanks, that is all for the catalog today."]
    _chat(board, "c1", texts, lengths={0: 0, 1: 0})  # never recorded (the column default)
    _suppress(board, "d1", [_span(texts, 0, 1, EDGE + 1, len(MESSAGE) + 1 + 10)])
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_cited(_span(texts, 0, 0, 0, EDGE))  # no lengths: each turn whole
    assert index.blocks_cited(_span(texts, 1, 1, 10))
    assert not index.blocks_cited(_span(texts, 2, 2))


def test_a_damaged_digest_proves_no_repeat_and_positions_still_hold(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT, digests={0: "not-a-digest"})
    _suppress(board, "d1", [CITED])
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_cited(_span(CHAT, 0, 0)) and not index.blocks_cited(_span(CHAT, 0, 0, EDGE))
    # no proven digest at the cited position: the repeat is left to the readers' proof
    # (aitopsy.evidence.withdrawn_repeats refuses such a conversation as a whole)
    assert not index.blocks_cited(_span(CHAT, 2, 2))
    _chat(board, "c3", [MESSAGE, NEIGHBOUR])
    _suppress(board, "d3", [_span([MESSAGE], 0, 0, 7, 7, conv="c3")])  # an empty citation
    later = sup.SuppressionIndex.load(board)
    assert not later.blocks_cited(_span([MESSAGE], 0, 0, conv="c3"))  # withdraws nothing


def test_nothing_is_read_without_a_suppressed_citation_and_each_chat_once(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    _chat(board, "c2", [NEIGHBOUR, MESSAGE])
    reads: list[str] = []
    board.set_trace_callback(reads.append)
    try:
        none = sup.SuppressionIndex.load(board)  # no suppression at all
        assert not none.blocks_cited(_span(CHAT, 0, 0)) and not _events_read(reads)
        with immediate(board):  # a turn-range block alone: no citation, no events read
            sup.record_evidence(board, "c9", 0, 0, reason="NOISE_COHORT")
        ranges_only = sup.SuppressionIndex.load(board)
        reads.clear()
        assert not ranges_only.blocks_cited(_span(CHAT, 0, 0)) and not _events_read(reads)
        _suppress(board, "d1", [CITED])
        reads.clear()
        index = sup.SuppressionIndex.load(board)
        assert not _events_read(reads)  # loading reads no events: proofs are on demand
        assert not index.blocks_cited(_span([NEIGHBOUR, MESSAGE], 1, 1, conv="c2"))
        assert not _events_read(reads)  # a chat no suppressed citation names: nothing read
        page = [_span(CHAT, t, t) for t in range(len(CHAT))] * 5
        verdicts = [index.blocks_cited(r) for r in page]
        assert verdicts[:4] == [True, False, True, False]
        assert len(_events_read(reads)) == 1  # one indexed read of c1, for a whole page
        again = sup.SuppressionIndex.load(board)
        reads.clear()
        assert again.blocks_cited(_span(CHAT, 2, 2)) and len(_events_read(reads)) == 1
    finally:
        board.set_trace_callback(None)


def test_malformed_refs_and_rollup_only_suppressions_withdraw_no_passage(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    _suppress(board, "d1", ["not a span ref"])
    index = sup.SuppressionIndex.load(board)
    assert index.blocks_cited("not a span ref")  # the exact legacy value stays blocked
    assert not index.blocks_cited("still not a ref") and not index.blocks_cited(_span(CHAT, 0, 0))
    with immediate(board):
        board.execute("INSERT INTO objects (hash, kind, size_bytes, body, created_at) "
                      "VALUES (?, 'artifact', 2, X'6f6b', ?)", ("b" * 64, AT))
        board.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, "
                      "privacy_lane, status, run_id, created_at, updated_at, project_key) "
                      "VALUES ('ar_mm_rollup', 'memory_map', 't', ?, 'local_only', "
                      "'RETRACTED', NULL, ?, ?, 'p')", ("b" * 64, AT, AT))
        board.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, role, verified) "
                      "VALUES ('ar_mm_rollup', ?, 'pullback', 1)", (CITED,))
        sup.record_target(board, project_key="p", target_kind="artifact",
                          target_id="ar_mm_rollup", reason="OPERATOR_RETRACT",
                          prior_status="VERIFIED", artifact_version=1, body_hash="b" * 64,
                          evidence_hash="c" * 64)
    rollup = sup.SuppressionIndex.load(board)
    assert rollup.blocks_target("artifact", "ar_mm_rollup")
    assert not rollup.blocks_cited(CITED) and not rollup.blocks_cited(_span(CHAT, 0, 0))


def test_an_index_built_by_hand_knows_the_cited_positions_only() -> None:
    copy = SpanRef.parse(CITED)
    moved = SpanRef("c2", 0, 0, copy.char_start, copy.char_end, copy.digest).format()
    index = sup.SuppressionIndex(span_refs=frozenset({CITED, moved}))  # no board bound
    assert index.blocks_cited(_span(CHAT, 0, 0)) and not index.blocks_cited(_span(CHAT, 0, 0, EDGE))
    # a proven copy the index re-addresses the citation to is withheld the same way
    assert index.blocks_cited(_span([MESSAGE], 0, 0, conv="c2"))
    assert not index.blocks_cited(_span([MESSAGE], 0, 0, EDGE + 1, conv="c2"))
    assert not index.blocks_cited(_span(CHAT, 2, 2))  # repeats need the board's digests
    assert sup.SuppressionIndex().passages is not None and not sup.SuppressionIndex().passages


def test_boards_without_events_and_unreadable_boards() -> None:
    bare = sqlite3.connect(":memory:")
    try:
        found = cp.CitedPassages([CITED], bare)  # no events table: positions only
        assert found.overlaps(SpanRef.parse(_span(CHAT, 0, 0)))
        assert not found.overlaps(SpanRef.parse(_span(CHAT, 2, 2)))
        bare.execute("CREATE TABLE events (event_id TEXT, conv_id TEXT, turn_index INTEGER)")
        bare.executemany("INSERT INTO events VALUES (?, 'c1', ?)", [("e0", 0), ("e2", 2)])
        legacy = cp.CitedPassages([CITED], bare)  # an older table without digest or length
        assert legacy.overlaps(SpanRef.parse(_span(CHAT, 0, 0, 3, 9)))
        assert not legacy.overlaps(SpanRef.parse(_span(CHAT, 2, 2)))
    finally:
        bare.close()
    closed = sqlite3.connect(":memory:")
    closed.close()
    failed = cp.CitedPassages([CITED], closed)  # events that cannot be read: fail closed
    assert failed.overlaps(SpanRef.parse(_span(CHAT, 1, 1)))
    assert not failed.overlaps(SpanRef.parse(_span([NEIGHBOUR], 0, 0, conv="c7")))


def test_cut_matches_the_reader_convention() -> None:
    span = SpanRef("c1", 3, 4, 3, 8, "0" * 8)  # over "aaaaa\nbbbb": "aa", "\n", "bb"
    assert cp.cut(span, [5, 4]) == {3: (3, 5), 4: (0, 2)}
    assert cp.cut(SpanRef("c1", 3, 4, 5, 6, "0" * 8), [5, 4]) == {}  # the separator alone
    assert cp.cut(SpanRef("c1", 3, 4, 2, 2, "0" * 8), [5, 4]) == {}  # an empty range
    assert cp.cut(SpanRef("c1", 3, 4, 0, 99, "0" * 8), [5, 4]) == {3: (0, 5), 4: (0, 4)}


def test_a_huge_declared_width_is_never_expanded_turn_by_turn(
        board: sqlite3.Connection) -> None:
    _chat(board, "c1", CHAT)
    wide = SpanRef("c1", 0, 10**9, 0, 5, "0" * 8).format()  # a tampered, unplaceable citation
    _suppress(board, "d1", [CITED, wide])
    index = sup.SuppressionIndex.load(board)
    asked = SpanRef("c1", 0, 10**9, EDGE + 1, EDGE + 5, "0" * 8).format()  # a huge read
    assert index.blocks_cited(asked) and index.blocks_cited(_span(CHAT, 1, 1))
    assert index.passages is not None
    held = index.passages.held("c1")
    assert held.whole == ((0, 10**9),) and len(held.ranges) <= len(CHAT)
    narrow = sup.SuppressionIndex(span_refs=frozenset({CITED}))  # positions only, no board
    # no lengths: the read may reach every later turn whole, but turn 0 is cut exactly
    assert narrow.blocks_cited(SpanRef("c1", 0, 10**9, 3, 9, "0" * 8).format())
    assert not narrow.blocks_cited(asked)  # starts after the passage; no repeat is proven
    assert not narrow.blocks_cited(SpanRef("c1", 1, 10**9, 0, 5, "0" * 8).format())
