"""A suppressed citation of part of a message is withheld inside larger and overlapping reads.

Helper level (:mod:`aitopsy.evidence.withdrawn_passages` on hand-built stores): half-open
ranges are cut per turn without the separators; the original citation, a span containing it,
an overlapping span and every range of a whole-turn repeat of the message are withheld, while
a disjoint excerpt of the same message, the neighbour and another conversation holding the
same words stay available. Other text at the cited position withholds that turn whole; a
pinned version is compared on its own text and on the cited text of the current version; a
refused proof withholds everything. Nothing is read for a conversation without a suppressed
citation, the cited positions are read once per merged interval and once per guard.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Mapping, Sequence

import pytest

from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import withdrawn_passages as wp
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.mcp.guard import EvidenceGuard
from aitopsy.policy.restricted import matcher_for

SECRET = "Pin the orchard cache warmup in src/catalog.py to the hazel replica at dawn."
CLEAN = "Rotate the catalog exports in src/catalog.py every Tuesday for auditors."
NEIGHBOUR = "Archive the walnut summaries under src/catalog.py after each quarterly review."
MESSAGE = f"{SECRET} {CLEAN}"
EDGE = len(SECRET)  # the withdrawn passage is MESSAGE[0:EDGE]
CHAT = [MESSAGE, NEIGHBOUR, MESSAGE, f"Before we start: {MESSAGE}"]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_missing_pin_table_and_unreadable_pin_table_are_distinct() -> None:
    db = sqlite3.connect(":memory:")
    try:
        ref = SpanRef.from_text("one", 0, 0, MESSAGE, 0, EDGE)
        held = wr.Repeats(refs=(ref,))
        assert wp.traced(db, db, "one", held) is held  # before pins were introduced
        db.execute("CREATE TABLE run_evidence_pins (conv_id TEXT)")
        assert wp.traced(db, db, "one", held).refused
        assert wp.traced(db, db, "other", wr.EMPTY) is wr.EMPTY
    finally:
        db.close()


def _stores(chats: Mapping[str, Sequence[str]], *, ids: Mapping[tuple[str, int], str] | None
            = None, digests: Mapping[tuple[str, int], str] | None = None
            ) -> tuple[sqlite3.Connection, sqlite3.Connection]:
    """A board ``events`` table and a live projection of the given conversations."""
    board = sqlite3.connect(":memory:")
    board.row_factory = sqlite3.Row
    board.execute("CREATE TABLE events (event_id TEXT, conv_id TEXT, turn_index INTEGER, "
                  "author_kind TEXT, message_kind TEXT, text_hash TEXT)")
    proj = sqlite3.connect(":memory:")
    proj.execute("CREATE TABLE projection_turns (event_id TEXT, conv_id TEXT, "
                 "turn_index INTEGER, text TEXT)")
    for conv, texts in chats.items():
        for i, text in enumerate(texts):
            event = f"{conv}-e{i}"
            board.execute("INSERT INTO events VALUES (?, ?, ?, ?, 'text', ?)",
                          (event, conv, i, "assistant" if i % 2 else "human_typed",
                           (digests or {}).get((conv, i), _sha(text))))
            proj.execute("INSERT INTO projection_turns VALUES (?, ?, ?, ?)",
                         ((ids or {}).get((conv, i), event), conv, i, text))
    return board, proj


def _span(texts: Sequence[str], start: int, end: int, lo: int = 0, hi: int | None = None,
          conv: str = "c1") -> SpanRef:
    joined = "\n".join(texts[start:end + 1])
    return SpanRef.from_text(conv, start, end, joined, lo, len(joined) if hi is None else hi)


CITED = _span(CHAT, 0, 0, 0, EDGE)  # the suppressed citation: the first sentence only


def _passages(texts: Sequence[str] = CHAT, refs: Sequence[SpanRef] = (CITED,)
              ) -> wp.Passages:
    board, proj = _stores({"c1": texts})
    held = wr.prove(board, proj, "c1", (), refs)
    return wp.locate(held, dict(enumerate(texts)))


def _shows(found: wp.Passages, span: SpanRef, texts: Sequence[str] = CHAT) -> bool:
    return not found.overlaps(span, list(texts[span.turn_start:span.turn_end + 1]))


def test_a_half_open_range_is_cut_per_turn_without_the_separators() -> None:
    span = SpanRef("c1", 3, 4, 3, 8, "0" * 8)  # over "aaaaa\nbbbb": "aa", "\n", "bb"
    assert wp.cut(span, [5, 4]) == {3: (3, 5), 4: (0, 2)}
    assert wp.cut(SpanRef("c1", 3, 4, 5, 6, "0" * 8), [5, 4]) == {}  # the separator alone
    assert wp.cut(SpanRef("c1", 3, 4, 2, 2, "0" * 8), [5, 4]) == {}  # an empty range
    assert wp.cut(SpanRef("c1", 3, 4, 0, 99, "0" * 8), [5, 4]) == {3: (0, 5), 4: (0, 4)}


def test_the_original_a_containing_and_an_overlapping_span_are_withheld() -> None:
    found = _passages()
    withheld = [
        CITED,  # the original citation
        _span(CHAT, 0, 0),  # the full message
        _span(CHAT, 0, 0, EDGE - 5, EDGE + 10),  # straddles the end of the passage
        _span(CHAT, 0, 0, EDGE - 1, EDGE),  # its last character
        _span(CHAT, 0, 0, 3, 9),  # inside it
        _span(CHAT, 0, 1),  # a larger span over the message and its neighbour
    ]
    assert not any(_shows(found, s) for s in withheld)
    opened = [
        _span(CHAT, 0, 0, EDGE + 1),  # the separate second sentence of the same message
        _span(CHAT, 0, 0, EDGE),  # starts exactly where the passage ends (half-open)
        _span(CHAT, 0, 0, 4, 4),  # an empty range shows nothing
        _span(CHAT, 0, 1, EDGE + 1),  # the second sentence and the neighbour
        _span(CHAT, 1, 1),  # the healthy neighbour
    ]
    assert all(_shows(found, s) for s in opened)
    assert found.holds(0, MESSAGE) and not found.holds(1, NEIGHBOUR)


def test_a_whole_cited_message_is_withheld_inside_a_larger_span() -> None:
    found = _passages(refs=[_span(CHAT, 0, 0)])  # the citation is the full message
    assert not _shows(found, _span(CHAT, 0, 1)) and not _shows(found, _span(CHAT, 0, 1, 10))
    assert not _shows(found, _span(CHAT, 1, 2))  # turn 2 repeats it whole
    assert _shows(found, _span(CHAT, 0, 1, len(MESSAGE)))  # the separator and the neighbour
    assert _shows(found, _span(CHAT, 1, 1)) and _shows(found, _span(CHAT, 3, 3))


def test_a_whole_turn_repeat_is_withheld_at_any_range_and_keeps_its_clean_part() -> None:
    found = _passages()
    for span in (_span(CHAT, 2, 2), _span(CHAT, 2, 2, 0, 5), _span(CHAT, 1, 2, 3)):
        assert not _shows(found, span)  # turn 2 repeats the message whole, any range of it
    assert _shows(found, _span(CHAT, 2, 2, EDGE + 1))
    assert found.holds(2, MESSAGE)
    # the same words inside other text are no whole-turn repeat: words are never searched
    assert _shows(found, _span(CHAT, 3, 3)) and not found.holds(3, CHAT[3])


def test_another_conversation_with_the_same_words_is_not_withdrawn() -> None:
    board, proj = _stores({"c1": CHAT, "c2": [NEIGHBOUR, MESSAGE]})
    guard = EvidenceGuard("p", SuppressionIndex(span_refs=frozenset({CITED.format()})),
                          matcher_for(None), projection=proj)
    assert guard.passages(board, "c2") is wp.NOTHING
    assert guard.passages(board, "c1").holds(0, MESSAGE)
    assert not guard.passages(board, "c1").holds(1, NEIGHBOUR)


def test_other_text_at_the_cited_position_withholds_that_turn_whole() -> None:
    shifted = [f"Before we start: {MESSAGE}", NEIGHBOUR]  # the passage moved inside the turn
    found = _passages(shifted)
    assert not _shows(found, _span(shifted, 0, 0, len(shifted[0]) - len(CLEAN)), shifted)
    assert not _shows(found, _span(shifted, 0, 0, 0, 5), shifted)
    assert _shows(found, _span(shifted, 1, 1), shifted)  # the neighbour


def test_a_version_without_the_cited_turns_withholds_what_it_holds_there() -> None:
    pair = _span([MESSAGE, NEIGHBOUR], 0, 1, EDGE - 3, len(MESSAGE) + 9)
    board, proj = _stores({"c1": [MESSAGE, NEIGHBOUR]})
    held = wr.prove(board, proj, "c1", (), [pair])
    found = wp.locate(held, {0: MESSAGE})  # a version that holds only the first cited turn
    assert found.holds(0, MESSAGE)
    assert not _shows(found, _span([MESSAGE], 0, 0, EDGE + 1), [MESSAGE])
    exact = wp.locate(held, {0: MESSAGE, 1: NEIGHBOUR})  # all of it: exact ranges
    assert _shows(exact, _span([MESSAGE], 0, 0, 0, EDGE - 3), [MESSAGE])
    assert not _shows(exact, _span([MESSAGE], 0, 0, EDGE - 4, EDGE - 2), [MESSAGE])
    assert _shows(exact, _span([MESSAGE, NEIGHBOUR], 1, 1, 10), [MESSAGE, NEIGHBOUR])
    assert not _shows(exact, _span([MESSAGE, NEIGHBOUR], 1, 1, 0, 3), [MESSAGE, NEIGHBOUR])


def test_a_pinned_version_is_compared_on_its_own_and_on_the_current_cited_text() -> None:
    edited = f"{SECRET} Rotate the catalog exports in src/catalog.py every Friday instead."
    current = [edited, NEIGHBOUR, "Thanks, that is all for the catalog today."]
    board, proj = _stores({"c1": current})
    held = wr.prove(board, proj, "c1", (), [CITED])  # the live text still verifies
    pinned = [MESSAGE, NEIGHBOUR, MESSAGE, edited]  # what an earlier run froze
    version = held.version({0: _sha(pinned[0])})
    found = wp.locate(version, dict(enumerate(pinned)))
    for turn in (0, 2):  # the pinned message and its pinned repeat
        assert not _shows(found, _span(pinned, turn, turn), pinned)
        assert _shows(found, _span(pinned, turn, turn, EDGE + 1), pinned)
    # turn 3 of the pin holds the *current* cited message: verified again on its own text
    assert not _shows(found, _span(pinned, 3, 3), pinned)
    assert _shows(found, _span(pinned, 3, 3, EDGE + 1), pinned)
    assert _shows(found, _span(pinned, 1, 1), pinned)


def test_a_cited_message_of_several_turns_repeated_elsewhere_is_withheld_whole() -> None:
    texts = [MESSAGE, NEIGHBOUR, "Thanks.", NEIGHBOUR]
    pair = _span(texts, 0, 1, EDGE + 1)  # the second sentence and the whole neighbour
    board, proj = _stores({"c1": texts})
    held = wr.prove(board, proj, "c1", (), [pair])
    found = wp.locate(held, dict(enumerate(texts)))
    assert _shows(found, _span(texts, 0, 0, 0, EDGE), texts)  # this version: exact ranges
    assert not _shows(found, _span(texts, 3, 3, 30), texts)  # repeat of a cited turn
    other = held.version({0: _sha("An earlier first message."), 1: _sha(NEIGHBOUR)})
    elsewhere = wp.locate(other, {0: "An earlier first message.", 1: NEIGHBOUR})
    # another version's key of two turns: offsets unknown on a lone repeat, withheld whole
    assert elsewhere.holds(3, NEIGHBOUR)


def test_a_refused_proof_withholds_every_span() -> None:
    board, proj = _stores({"c1": CHAT}, digests={("c1", 0): "3" * 64})
    held = wr.prove(board, proj, "c1", (), [CITED])
    assert held.refused and wp.locate(held, dict(enumerate(CHAT))) is wp.REFUSED
    assert wp.REFUSED.holds(1, NEIGHBOUR)
    assert wp.REFUSED.overlaps(_span(CHAT, 1, 1), [NEIGHBOUR])


def test_a_live_row_that_is_not_the_boards_event_proves_nothing() -> None:
    board, proj = _stores({"c1": CHAT}, ids={("c1", 0): "c1-e9"})
    assert wp.live_texts(board, proj, "c1", [CITED]) is None
    board, proj = _stores({"c1": CHAT})
    assert wp.live_texts(board, proj, "c1", [CITED]) == {0: MESSAGE}


def test_without_the_text_every_cited_position_is_withheld_whole() -> None:
    board, proj = _stores({"c1": CHAT})
    found = wp.locate(wr.prove(board, proj, "c1", (), [CITED]), None)
    assert not _shows(found, _span(CHAT, 0, 0, EDGE + 1))  # cannot be cut: whole turn
    assert _shows(found, _span(CHAT, 2, 2, EDGE + 1))  # a repeat: verified on its own text
    assert not _shows(found, _span(CHAT, 2, 2, 0, 4)) and _shows(found, _span(CHAT, 1, 1))
    guard = EvidenceGuard("p", SuppressionIndex(span_refs=frozenset({CITED.format()})),
                          matcher_for(None))  # a board-only caller
    assert guard.passages(board, "c1").holds(0, MESSAGE)


@pytest.mark.parametrize("hi", [0, 1])
def test_an_empty_citation_withholds_nothing(hi: int) -> None:
    found = _passages(refs=[_span(CHAT, 0, 0, 0, hi)])
    assert found.holds(0, MESSAGE) is bool(hi)
    assert _shows(found, _span(CHAT, 0, 0, 1)) and _shows(found, _span(CHAT, 1, 1))


def test_a_proven_copy_named_by_the_index_is_located_in_the_copy() -> None:
    board, proj = _stores({"c1": CHAT, "c2": [MESSAGE, "Fork ending in reports/c2.csv."]})
    copy = SpanRef("c2", 0, 0, 0, EDGE, CITED.digest)  # as withdrawal_copies re-addresses it
    index = SuppressionIndex(span_refs=frozenset({CITED.format(), copy.format()}))
    guard = EvidenceGuard("p", index, matcher_for(None), projection=proj)
    found = guard.passages(board, "c2")
    texts = [MESSAGE, "Fork ending in reports/c2.csv."]
    assert not _shows(found, _span(texts, 0, 0, conv="c2"), texts)
    assert _shows(found, _span(texts, 0, 0, EDGE + 1, conv="c2"), texts)
    assert _shows(found, _span(texts, 1, 1, conv="c2"), texts)


def test_nothing_is_read_without_a_citation_and_cited_turns_once_per_guard() -> None:
    texts = [MESSAGE, NEIGHBOUR, *[f"Note {i} about src/catalog.py." for i in range(40)]]
    board, proj = _stores({"c1": texts, "c2": [NEIGHBOUR]})
    refs = [CITED, _span(texts, 1, 1, 0, 6), _span(texts, 30, 30, 0, 4)]
    index = SuppressionIndex(span_refs=frozenset(r.format() for r in refs))
    reads: list[str] = []
    board.set_trace_callback(reads.append)
    proj.set_trace_callback(reads.append)
    guard = EvidenceGuard("p", index, matcher_for(None), projection=proj)
    assert guard.passages(board, "c2") is wp.NOTHING and reads == []
    first = guard.passages(board, "c1")
    ranged = [r for r in reads if "BETWEEN" in r]
    # only the cited turns, merged into two intervals, of this conversation: the repeat
    # proof reads the projection once per interval, the passages each store once more
    assert all("'c1'" in r and ("BETWEEN 0 AND 1" in r or "BETWEEN 30 AND 30" in r)
               for r in ranged)
    assert len([r for r in ranged if "FROM events" in r]) == 2
    assert len([r for r in ranged if "FROM projection_turns" in r]) == 4
    count = len(reads)
    for turn, text in enumerate(texts):  # a page of results: no further read per item
        assert first.holds(turn, text) is (turn in (0, 1, 30))
        assert guard.passages(board, "c1") is first
    assert len(reads) == count
    assert EvidenceGuard("p", index, matcher_for(None), projection=proj).passages(
        board, "c1") == first and len(reads) > count  # another request reads again
