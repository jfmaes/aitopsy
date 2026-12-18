"""A suppressed passage inside a whole-turn repeat of its message, after an edit of the original.

Helper level (:meth:`aitopsy.evidence.withdrawn_repeats.Repeats.cited_repeat`) on the stores
the real CLI wrote from generated Claude Code sessions: a typed message of two sentences
(``QUOTE``, then ``OTHER``) is sent twice in one chat, a note quotes ``QUOTE`` at the first
position, and the same message also opens a chat of another project. A later import appends
a sentence to the first message, so the two live copies no longer share a digest: only the
first run's pin still proves that the repeat holds the withdrawn sentence.

* In the run's pin a citation that contains, lies inside or partly overlaps the withdrawn
  sentence is a ``passage`` -- at the repeat and at the original position, before and after
  the edit, where the board-level proof no longer sees the repeat -- while one starting where
  it ends, ending where it starts or citing only the other sentence is not (half-open);
* a range withdrawal of the repeat makes every citation of the first position a ``repeat``;
* no projection, a pin holding fewer turns than cited, a whole withdrawal or a damaged pin is
  ``unproven``: withheld, never a passage; the other project's chat has nothing withdrawn;
* cost: a citation of a turn holding no cited message reads its own pinned turn only; one that
  holds a cited message reads the pin's cited positions once more; nothing is proven again.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli, write_claude

from aitopsy.board import cited_passages as cp
from aitopsy.board.connection import connect
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block

QUOTE = "Set the redwood cache timeout in src/cache.py to 30 seconds."
OTHER = "Keep marine manifests in src/cellar.py for nightly reporting."
MSG = f"{QUOTE} {OTHER}"
EDGE = len(QUOTE)  # QUOTE is MSG[0:EDGE], OTHER is MSG[EDGE + 1:]
REPLY = "I will check the cache configuration for this component."
TAIL = " Check the independent queue tomorrow."
CHAT = "00000000-0000-4000-8000-000000000001"
ELSEWHERE = "00000000-0000-4000-8000-000000000002"

# (char range at the repeat or the original, expected reason) with QUOTE withdrawn
QUOTED = [
    ((0, len(MSG)), wr.PASSAGE),  # the whole message contains it
    ((5, EDGE + 10), wr.PASSAGE),  # partly overlapping, into the other sentence
    ((3, EDGE - 3), wr.PASSAGE),  # inside it
    ((EDGE - 1, EDGE + 1), wr.PASSAGE),  # its last character
    ((0, EDGE), wr.PASSAGE),  # the citation itself, re-addressed
    ((EDGE, len(MSG)), None),  # starts where it ends
    ((EDGE + 1, len(MSG)), None),  # the other sentence only
]


def _drain(cli: Cli) -> None:
    """Answer every unit with one note quoting ``QUOTE`` on the unit's first typed turn."""
    for packs in range(20):
        lease = cli("work", "claim", "--worker", "repeat-passage-worker")["lease"]
        if not lease:
            return
        replies = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            replies.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "record the cache setting", "outcome": "unknown"}],
                "candidates": [{"kind": "knowledge_doc", "claim": QUOTE, "quote": QUOTE,
                                "quote_turn": unit["turn_start"], "anchors": ["src/cache.py"],
                                "bucket": "general_dev"}]})
        path = cli.root / f"answer-{packs}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": replies}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(path))["accepted"]
    raise AssertionError("the pull queue never drained")


@dataclass
class Stores:
    cli: Cli
    run: str  # the run whose pin froze the chat before any edit
    chat: str
    other: str  # the other project's chat opening with the same message


def _stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, edited: bool) -> Stores:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, lagoon, harbor = root / "home", root / "work" / "lagoon", root / "work" / "harbor"
    turns: list[tuple[str, Any]] = [("user", MSG), ("assistant", REPLY), ("user", MSG),
                                    ("assistant", "Done.")]
    write_claude(home, CHAT, lagoon, turns, day=1)
    write_claude(home, ELSEWHERE, harbor, [("user", MSG), ("assistant", REPLY)], day=2)
    run = str(cli("plan-run", "--root", str(home))["plan_id"])
    _drain(cli)
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    if edited:  # a later import: the first message gained a sentence, its repeat did not
        write_claude(home, CHAT, lagoon, [("user", MSG + TAIL), *turns[1:]], day=1)
        cli("plan-run", "--root", str(home))

    def conv(workspace: Path) -> str:
        (row,) = cli.query("SELECT conv_id FROM conversations WHERE project_key = ?",
                           (project_key_for_path(str(workspace)),))
        return str(row[0])

    return Stores(cli, run, conv(lagoon), conv(harbor))


@contextmanager
def _open(s: Stores) -> Iterator[tuple[sqlite3.Connection, sqlite3.Connection]]:
    with closing(connect(s.cli.board, readonly=True)) as board, closing(
            connect(s.cli.state / "projection.sqlite", readonly=True)) as proj:
        yield board, proj


def _ref(conv: str, turn: int, lo: int, hi: int) -> SpanRef:
    return SpanRef.from_text(conv, turn, turn, MSG, lo, hi)


@pytest.mark.parametrize("edited", [False, True], ids=["unedited", "edited"])
def test_a_passage_in_a_repeat_is_withheld_with_exact_half_open_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: bool,
) -> None:
    s = _stores(tmp_path, monkeypatch, edited=edited)
    quote = _ref(s.chat, 0, 0, EDGE)  # what the owner withdraws
    with _open(s) as (board, proj):
        if edited:
            live = board.execute("SELECT COUNT(DISTINCT text_hash) FROM events WHERE "
                                 "conv_id = ? AND turn_index IN (0, 2)", (s.chat,)).fetchone()
            assert live[0] == 2  # the two live copies differ now
        held = wr.prove(board, proj, s.chat, [], [quote])
        assert not held.refused
        for turn in (2, 0):  # the repeat, and the original as the run pinned it
            for (lo, hi), why in QUOTED:
                span = _ref(s.chat, turn, lo, hi)
                assert held.cited_repeat(board, proj, s.run, span) == why, (turn, lo, hi)
                assert held.withholds_cited(board, proj, s.run, span) is (why is not None)
        # The board-level proof compares current digests: after the edit only the pin can
        # show that the repeat holds the withdrawn sentence.
        containing = _ref(s.chat, 2, 0, len(MSG))
        assert cp.prove(board, s.chat, [quote]).overlaps(containing) is not edited
        # The other sentence withdrawn instead: a citation ending where it starts is clean.
        held = wr.prove(board, proj, s.chat, [], [_ref(s.chat, 0, EDGE + 1, len(MSG))])
        for turn in (2, 0):
            assert held.cited_repeat(board, proj, s.run, _ref(s.chat, turn, 0, EDGE + 1)) is None
            assert held.cited_repeat(board, proj, s.run,
                                     _ref(s.chat, turn, 0, EDGE + 2)) == wr.PASSAGE
        # The same message in another project's chat: nothing of it is withdrawn there.
        assert wr.prove(board, proj, s.other, [], []).empty


@pytest.mark.parametrize("edited", [False, True], ids=["unedited", "edited"])
def test_a_range_withdrawal_of_the_repeat_holds_the_first_position_as_a_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: bool,
) -> None:
    s = _stores(tmp_path, monkeypatch, edited=edited)
    with _open(s) as (board, proj):
        held = wr.prove(board, proj, s.chat, [(2, 2)], [])
        for lo, hi in ((0, len(MSG)), (EDGE + 1, len(MSG)), (0, EDGE)):  # whole-turn grain
            assert held.cited_repeat(board, proj, s.run, _ref(s.chat, 0, lo, hi)) == wr.REPEAT
        reply = SpanRef.from_text(s.chat, 1, 1, REPLY, 0, len(REPLY))
        assert held.cited_repeat(board, proj, s.run, reply) is None
        assert not held.withholds_cited(board, proj, s.run, reply)


def test_what_cannot_be_proven_is_withheld_but_never_a_passage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _stores(tmp_path, monkeypatch, edited=True)
    quote = _ref(s.chat, 0, 0, EDGE)
    clean = _ref(s.chat, 2, EDGE + 1, len(MSG))
    containing = _ref(s.chat, 2, 0, len(MSG))
    with _open(s) as (board, proj):
        held = wr.prove(board, proj, s.chat, [], [quote])
        for span in (clean, containing):  # no projection to read the run's pin
            assert held.cited_repeat(board, None, s.run, span) == wr.UNPROVEN
            assert held.withholds_cited(board, None, s.run, span)
        wider = SpanRef(s.chat, 2, 9, 0, 5, containing.digest)  # more turns than pinned
        assert held.cited_repeat(board, proj, s.run, wider) == wr.UNPROVEN
        whole = wr.prove(board, proj, s.chat, [(-1, -1)], [quote])
        assert whole.cited_repeat(board, proj, s.run, clean) == wr.UNPROVEN
    (pin,) = s.cli.query("SELECT pin_hash FROM run_evidence_pins WHERE run_id = ? "
                         "AND conv_id = ?", (s.run, s.chat))
    with closing(sqlite3.connect(s.cli.state / "projection.sqlite")) as db:  # a damaged pin
        db.execute("UPDATE projection_evidence_turns SET turn_json = replace(turn_json, "
                   "'this component', 'that component') WHERE pin_hash = ? AND turn_index = 1",
                   (str(pin[0]),))
        db.commit()
    with _open(s) as (board, proj):
        held = wr.prove(board, proj, s.chat, [], [quote])
        assert held.refused  # the frozen version cannot show what was withdrawn
        for span in (clean, containing):
            assert held.cited_repeat(board, proj, s.run, span) == wr.UNPROVEN


def test_only_a_turn_holding_a_cited_message_is_located(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _stores(tmp_path, monkeypatch, edited=True)
    reply = SpanRef.from_text(s.chat, 1, 1, REPLY, 0, len(REPLY))
    clean = _ref(s.chat, 2, EDGE + 1, len(MSG))
    with _open(s) as (board, proj):
        held = wr.prove(board, proj, s.chat, [], [_ref(s.chat, 0, 0, EDGE)])
        versions: dict[tuple[str, str], wr.Repeats] = {}
        assert held.cited_repeat(board, proj, s.run, reply, versions=versions) is None  # warm

        def proven(*_args: Any, **_kwargs: Any) -> wr.Repeats:
            raise AssertionError("a judged citation never proves its conversation again")

        monkeypatch.setattr(wr, "prove", proven)
        reads: list[str] = []
        proj.set_trace_callback(reads.append)
        try:
            assert held.cited_repeat(board, proj, s.run, reply, versions=versions) is None
            pinned = [r for r in reads if "projection_evidence_turns" in r]
            assert len(pinned) == 1  # its own pinned turn
            reads.clear()
            assert held.cited_repeat(board, proj, s.run, clean, versions=versions) is None
            pinned = [r for r in reads if "projection_evidence_turns" in r]
            assert len(pinned) == 2  # its own turn and the pin's cited positions
        finally:
            proj.set_trace_callback(None)
