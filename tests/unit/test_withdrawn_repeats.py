"""A withdrawn turn repeated verbatim in the same conversation stays withdrawn for readers.

Helper level (:mod:`aitopsy.evidence.withdrawn_repeats`, hand-built stores): every full-turn
repeat of a withdrawn range is withheld whoever wrote it, a suppressed citation is withheld
re-addressed to a whole repeat, and a withdrawn position whose text cannot be proven (a
malformed or a well-shaped but wrong digest, one store only, another event) withholds the
conversation. Nothing is read without a withdrawal; one guard reads a conversation once.

Reader level (generated Claude Code sessions, real CLI and MCP, mode ``none`` so the run
pins what it froze): live and frozen ``show``, CLI and MCP search, ``aitopsy_open_span``,
``review-signals`` and the project menu all withhold the repeats, keep the healthy
neighbour and keep the same words in an independent conversation. A damaged digest at the
withdrawn position withholds that conversation only; damage elsewhere and a moved source
keep genuine pins; a run without pins reopens only text the board still records; a
withdrawal recorded, or rolled back, between two proofs of one reader reaches the next one.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sqlite3
import stat
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli
from signal_fixtures import claude

from aitopsy.board.connection import connect, immediate
from aitopsy.board.suppressions import SuppressionIndex, record_evidence
from aitopsy.cli import CommandContext
from aitopsy.commands.show_frozen import frozen_reader
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.mcp import tools
from aitopsy.mcp.guard import EvidenceGuard
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context
from aitopsy.paths import AppPaths
from aitopsy.policy.restricted import matcher_for

WITHDRAWN = ("Retain the sunflower export as plain text in src/sunflower.py for the weekly "
             "shop report.")
NEIGHBOUR = ("Use src/nutshell.py for assembling the annual vendor tax summaries before "
             "distribution.")
OTHER = "Keep the mariner documentation in src/mariner.py concise for the next release."
APPENDED = "Also archive the nutshell summaries in src/nutshell.py every quarter."


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- the helper on hand-built stores ------------------------------------------------------
def _stores(texts: Sequence[str], *, digests: dict[int, str] | None = None,
            column: bool = True, ids: dict[int, str] | None = None,
            projected: Sequence[int] | None = None) -> tuple[sqlite3.Connection,
                                                              sqlite3.Connection]:
    """A board ``events`` table and a projection of one conversation ``c1`` (plus ``c2``)."""
    board = sqlite3.connect(":memory:")
    board.row_factory = sqlite3.Row
    extra = ", text_hash TEXT" if column else ""
    board.execute("CREATE TABLE events (event_id TEXT, conv_id TEXT, turn_index INTEGER, "
                  f"author_kind TEXT, message_kind TEXT{extra})")
    proj = sqlite3.connect(":memory:")
    proj.execute("CREATE TABLE projection_turns (event_id TEXT, conv_id TEXT, "
                 "turn_index INTEGER, text TEXT)")
    for conv, rows in (("c1", texts), ("c2", [WITHDRAWN, OTHER])):
        for i, text in enumerate(rows):
            author = "assistant" if i % 2 else "human_typed"
            stored = (digests or {}).get(i, _sha(text)) if conv == "c1" else _sha(text)
            values = [f"{conv}-e{i}", conv, i, author, "text", *([stored] if column else [])]
            board.execute(f"INSERT INTO events VALUES ({','.join('?' * len(values))})", values)
            if conv == "c2" or projected is None or i in projected:
                event = (ids or {}).get(i, f"{conv}-e{i}") if conv == "c1" else f"{conv}-e{i}"
                proj.execute("INSERT INTO projection_turns VALUES (?, ?, ?, ?)",
                             (event, conv, i, text))
    return board, proj


def _ref(texts: Sequence[str], start: int, end: int, lo: int = 0, hi: int | None = None
         ) -> SpanRef:
    joined = "\n".join(texts[start:end + 1])
    return SpanRef.from_text("c1", start, end, joined, lo, len(joined) if hi is None else hi)


CHAT = [WITHDRAWN, NEIGHBOUR, WITHDRAWN, WITHDRAWN, f"Before we start: {WITHDRAWN}"]


def test_nothing_is_read_for_a_conversation_without_a_withdrawal() -> None:
    board, proj = _stores(CHAT)
    reads: list[str] = []
    board.set_trace_callback(reads.append)
    proj.set_trace_callback(reads.append)
    guard = EvidenceGuard("p", SuppressionIndex(ranges={"c2": [(0, 0)]}), matcher_for(None),
                          projection=proj)
    assert guard.repeats(board, "c1") is wr.EMPTY
    assert reads == []
    assert not guard.ref_blocked(board, _ref(CHAT, 2, 2).format())
    assert not [r for r in reads if "events" in r or "projection_turns" in r]


def test_every_full_turn_repeat_is_withheld_whoever_wrote_it() -> None:
    board, proj = _stores(CHAT)
    held = wr.prove(board, proj, "c1", [(0, 0)], ())
    assert not held.refused and held.digests == {_sha(WITHDRAWN)}
    assert held.repeated == (0, 2, 3)  # 2 is the assistant's, 3 the user's own repeat
    assert held.blocks(_ref(CHAT, 2, 2)) and held.blocks(_ref(CHAT, 1, 3, 5, 20))
    assert not held.blocks(_ref(CHAT, 1, 1))  # the healthy neighbour
    assert not held.blocks(_ref(CHAT, 4, 4))  # quoted inside other text: not a full turn
    assert held.withholds(_sha(WITHDRAWN)) and not held.withholds(_sha(NEIGHBOUR))
    assert wr.prove(board, proj, "c2", [], ()) == wr.Repeats()  # another conversation


@pytest.mark.parametrize("stored", ["X" * 64, "00ab", "", "3" * 64, _sha(WITHDRAWN).upper()])
def test_a_damaged_digest_at_the_withdrawn_position_refuses_the_conversation(
    stored: str,
) -> None:
    board, proj = _stores(CHAT, digests={0: stored})
    held = wr.prove(board, proj, "c1", [(0, 0)], ())
    assert held.refused and held.blocks(_ref(CHAT, 1, 1)) and held.withholds(_sha(NEIGHBOUR))
    damaged_elsewhere = wr.prove(*_stores(CHAT, digests={1: stored}), "c1", [(0, 0)], ())
    assert not damaged_elsewhere.refused and damaged_elsewhere.repeated == (0, 2, 3)


def test_a_board_only_proof_still_refuses_a_value_that_is_no_digest() -> None:
    for stored, refused in (("X" * 64, True), ("00ab", True), ("", True), ("3" * 64, False)):
        board, _proj = _stores(CHAT, digests={0: stored})
        assert wr.prove(board, None, "c1", [(0, 0)], ()).refused is refused
    board, _proj = _stores(CHAT)
    assert wr.prove(board, None, "c1", [(0, 0)], ()).repeated == (0, 2, 3)


@pytest.mark.parametrize("case", ["projection_missing", "board_missing", "other_event"])
def test_a_withdrawn_position_held_by_one_store_or_another_event_refuses(case: str) -> None:
    if case == "projection_missing":
        board, proj = _stores(CHAT, projected=[1, 2, 3, 4])
    elif case == "other_event":
        board, proj = _stores(CHAT, ids={0: "c1-e9"})
    else:
        board, proj = _stores(CHAT)
        board.execute("DELETE FROM events WHERE conv_id = 'c1' AND turn_index = 0")
    assert wr.prove(board, proj, "c1", [(0, 0)], ()).refused
    beyond = wr.prove(*_stores(CHAT), "c1", [(40, 60)], ())  # nothing recorded there
    assert not beyond.refused and beyond.repeated == ()


def test_an_unreadable_projection_or_a_whole_withdrawal_refuses() -> None:
    board, proj = _stores(CHAT)
    proj.execute("DROP TABLE projection_turns")
    assert wr.prove(board, proj, "c1", [(0, 0)], ()).refused
    assert wr.prove(*_stores(CHAT), "c1", [(-1, -1)], ()).refused


def test_a_legacy_board_without_digests_is_proven_by_event_id_and_projected_text() -> None:
    board, proj = _stores(CHAT, column=False)
    held = wr.prove(board, proj, "c1", [(0, 0)], ())
    assert not held.refused and held.withholds(_sha(WITHDRAWN))
    assert held.repeated == ()  # no stored digest to place a repeat: compared by digest only
    assert not wr.prove(board, None, "c1", [(0, 0)], ()).refused


def test_empty_text_never_repeats() -> None:
    texts = ["", NEIGHBOUR, ""]
    held = wr.prove(*_stores(texts), "c1", [(0, 0)], ())
    assert held.digests == frozenset() and held.repeated == ()
    assert not held.version({2: _sha("")}).withholds(_sha(""))


def test_a_suppressed_citation_is_withheld_readdressed_to_a_whole_repeat() -> None:
    single = _ref(CHAT, 0, 0, 0, 30)
    held = wr.prove(*_stores(CHAT), "c1", [], [single])
    moved = SpanRef("c1", 3, 3, 0, 30, single.digest)
    assert held.readdressed == {SpanRef("c1", 2, 2, 0, 30, single.digest).format(),
                                moved.format(), single.format()}
    assert held.blocks(moved) and not held.blocks(_ref(CHAT, 3, 3))  # citation grain
    assert held.withholds_turn(_sha(WITHDRAWN)) and not held.withholds(_sha(WITHDRAWN))
    assert held.withholds_span(moved, [_sha(WITHDRAWN)])
    texts = [WITHDRAWN, NEIGHBOUR, OTHER, WITHDRAWN, NEIGHBOUR]
    pair = _ref(texts, 0, 1, 10, 120)
    two = wr.prove(*_stores(texts), "c1", [], [pair])
    assert SpanRef("c1", 3, 4, 10, 120, pair.digest).format() in two.readdressed
    assert not two.blocks(SpanRef("c1", 2, 3, 10, 120, pair.digest))


def test_a_frozen_version_adds_its_own_withdrawn_text() -> None:
    held = wr.prove(*_stores(CHAT), "c1", [(0, 0)], ())
    earlier = held.version({0: _sha(OTHER), 1: _sha(NEIGHBOUR), 2: _sha(OTHER)})
    assert earlier.withholds(_sha(OTHER)) and earlier.withholds(_sha(WITHDRAWN))
    assert not earlier.withholds(_sha(NEIGHBOUR))
    assert held.version({}) == held and wr.EMPTY.version({0: _sha(OTHER)}) is wr.EMPTY


def test_one_guard_proves_a_conversation_once() -> None:
    board, proj = _stores(CHAT)
    reads: list[str] = []
    board.set_trace_callback(reads.append)
    proj.set_trace_callback(reads.append)
    guard = EvidenceGuard("p", SuppressionIndex(ranges={"c1": [(0, 0)]}), matcher_for(None),
                          projection=proj)
    assert guard.ref_blocked(board, _ref(CHAT, 3, 3).format())
    first = len(reads)
    assert first and guard.ref_blocked(board, _ref(CHAT, 2, 2).format())
    assert not guard.ref_blocked(board, _ref(CHAT, 1, 1).format())
    assert len(reads) == first  # kept for this guard: no second read
    board_only = EvidenceGuard("p", guard.index, guard.matcher)
    assert board_only.repeats(board, "c1") == guard.repeats(board, "c1")  # same proof here
    assert len(reads) > first  # another guard (another request) reads again


# -- the readers on generated sessions ----------------------------------------------------
@dataclass
class Profile:
    cli: Cli
    root: Path
    key: str
    run: str
    chat: str  # the conversation with the withdrawn turn and its repeats
    other: str  # an independent conversation holding the same words
    refs: dict[tuple[str, int], str]

    @property
    def paths(self) -> AppPaths:
        return AppPaths(self.cli.state, self.root / "config.toml", self.root / "cache")

    def live(self, conv: str, turn: int) -> bool:
        code, payload = self.cli.raw("show", self.refs[conv, turn], "--project", self.key)
        return code == 0 and bool(payload["data"]["verified"])

    def frozen(self, conv: str, turn: int, run: str | None = None) -> bool:
        code, payload = self.cli.raw("show", self.refs[conv, turn], "--project", self.key,
                                     "--run", run or self.run)
        return code == 0 and bool(payload["data"]["verified"])

    def found(self, word: str = "sunflower") -> set[tuple[str, int]]:
        hits = self.cli("search", word, "--project", self.key, "--max-lane", "private")
        return {_where(h["span_ref"]) for h in hits["results"] if h.get("span_ref")}

    def mcp(self, name: str, **arguments: Any) -> dict[str, Any] | None:
        config = load_config(self.paths.config_file)
        ctx = open_context(bind(config, project=self.key, max_lane="private", workspace=None),
                           self.paths, config)
        try:
            return tools.call_tool(name, arguments, ctx)
        except tools.ToolUnavailable:
            return None
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()

    def opened(self, conv: str, turn: int) -> bool:
        return self.mcp("aitopsy_open_span", span_ref=self.refs[conv, turn],
                        context_turns=0) is not None

    def mcp_found(self) -> set[tuple[str, int]]:
        found = self.mcp("aitopsy_search_local", query="sunflower", limit=20)
        assert found is not None
        return {_where(h["span_ref"]) for h in found["results"] if h.get("span_ref")}

    def signals(self) -> set[tuple[str, int]]:
        items = self.cli("review-signals", "sunflower", "--project", self.key, "--run",
                         self.run, "--max-lane", "private", "--limit", "50")["items"]
        return {(str(i["conversation"]), int(i["turn"])) for i in items
                if "sunflower" in i["text"]}

    def menu(self) -> int:
        listed = self.cli("search", "--list-projects", "--with-evidence", "--max-lane",
                          "private")["projects"]
        return sum(int(r["conversations"]) for r in listed if r["project_key"] == self.key)

    def withdraw(self) -> None:
        self.cli("suppress", "--evidence", f"{self.chat}:0-0", "--reason", "OPERATOR_RETRACT")

    def damage(self, turn: int, stored: str) -> None:
        with closing(connect(self.cli.board)) as db, immediate(db):
            db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = ?",
                       (stored, self.chat, turn))


def _where(raw: str) -> tuple[str, int]:
    span = SpanRef.parse(raw)
    return span.conv_id, span.turn_start


CHAT_TURNS = [("user", WITHDRAWN), ("user", NEIGHBOUR), ("assistant", WITHDRAWN),
              ("user", WITHDRAWN)]


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Profile:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    work = root / "work" / "orchard"
    work.mkdir(parents=True)
    claude(root / "home", 1, CHAT_TURNS, work, day=1)
    claude(root / "home", 2, [("user", OTHER), ("user", WITHDRAWN)], work, day=2)
    run = str(cli("plan-run", "--root", str(root / "home"))["plan_id"])
    (chat,) = cli.query("SELECT conv_id FROM events WHERE text_hash = ?", (_sha(NEIGHBOUR),))
    (other,) = cli.query("SELECT conv_id FROM events WHERE text_hash = ?", (_sha(OTHER),))
    with closing(sqlite3.connect((cli.state / "projection.sqlite").as_uri() + "?mode=ro",
                                 uri=True)) as proj:
        refs = {(str(c), int(i)): str(r) for c, i, r in proj.execute(
            "SELECT conv_id, turn_index, span_ref FROM projection_turns")}
    key = project_key_for_path(str(work))
    assert key is not None
    return Profile(cli, root, key, run, str(chat[0]), str(other[0]), refs)


def test_every_reader_withholds_a_repeat_and_keeps_its_neighbour_and_other_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    chat, other = p.chat, p.other
    assert all(p.live(chat, i) and p.frozen(chat, i) for i in range(4))  # nothing withdrawn
    assert p.found() == {(chat, 0), (chat, 3), (other, 1)} and p.opened(chat, 3)
    assert p.menu() == 2
    p.withdraw()
    for turn in (0, 2, 3):
        assert not p.live(chat, turn) and not p.frozen(chat, turn)
    assert not p.opened(chat, 3) and not p.opened(chat, 0)
    assert p.live(chat, 1) and p.frozen(chat, 1) and p.opened(chat, 1)  # the neighbour
    assert p.live(other, 1) and p.frozen(other, 1) and p.opened(other, 1)  # words alone
    assert p.found() == {(other, 1)} and p.mcp_found() == {(other, 1)}
    assert p.signals() == {(other, 1)}
    assert p.menu() == 2
    with closing(connect(p.cli.board, readonly=True)) as board, closing(
            connect(p.cli.state / "projection.sqlite", readonly=True)) as proj:
        guard = EvidenceGuard.load(board, None, p.key, projection=proj)
        # what a knowledge answer citing the repeat is checked with (BoardCheck.verify)
        assert guard.refs_blocked(board, [p.refs[chat, 3]])
        assert not guard.refs_blocked(board, [p.refs[chat, 1], p.refs[other, 1]])


def test_review_repeats_counts_a_withdrawn_repeat_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    work = root / "work" / "orchard"
    work.mkdir(parents=True)
    for n in range(4):
        opener = [("user", f"Ticket {n}: look at job {n} first."), ("assistant", f"Job {n}.")]
        again = [("assistant", "Done."), ("user", WITHDRAWN)] if n == 0 else []
        claude(root / "home", 10 + n, [*opener, ("user", WITHDRAWN), *again], work, day=n + 1)
    cli("plan-run", "--root", str(root / "home"))
    (row,) = cli.query("SELECT conv_id FROM events WHERE turn_index = 4")
    key = project_key_for_path(str(work))
    assert key is not None

    def group() -> dict[str, Any]:
        (found,) = cli("review-repeats", "--project", key, "--max-lane", "private")["groups"]
        return found

    before = group()
    assert before["conversations"] == 4 and before["occurrences"] == 5
    cli("suppress", "--evidence", f"{row[0]}:2-2", "--reason", "OPERATOR_RETRACT")
    after = group()
    assert after["conversations"] == 3 and after["occurrences"] == 3
    assert row[0] not in {e["conversation"] for e in after["evidence"]}


@pytest.mark.parametrize("stored", ["X" * 64, "00ab", "", "3" * 64])
def test_a_damaged_withdrawn_digest_withholds_that_chat_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    p.withdraw()
    p.damage(0, stored)
    for turn in range(4):  # what was withdrawn cannot be proven: the chat is refused
        assert not p.live(p.chat, turn) and not p.frozen(p.chat, turn)
    assert not p.opened(p.chat, 1) and not p.opened(p.chat, 3)
    assert p.found() == {(p.other, 1)} and p.mcp_found() == {(p.other, 1)}
    assert p.signals() == {(p.other, 1)}
    assert p.live(p.other, 1) and p.frozen(p.other, 1) and p.menu() == 1


def test_damage_elsewhere_and_a_moved_source_keep_genuine_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    p.withdraw()
    p.damage(1, "3" * 64)  # the neighbour's digest, not the withdrawn one
    assert p.frozen(p.chat, 1) and not p.live(p.chat, 1)  # the pin proves it, live does not
    assert not p.frozen(p.chat, 3) and not p.frozen(p.chat, 2)
    claude(p.root / "home", 1, [*CHAT_TURNS, ("user", APPENDED)],
           p.root / "work" / "orchard", day=1)
    second = str(p.cli("plan-run", "--root", str(p.root / "home"))["plan_id"])
    assert p.frozen(p.chat, 1) and p.frozen(p.chat, 1, second) and p.live(p.chat, 1)
    assert not p.frozen(p.chat, 3) and not p.frozen(p.chat, 3, second)
    assert not p.live(p.chat, 3) and p.found() == {(p.other, 1)}


def test_a_run_without_pins_reopens_only_text_the_board_still_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    with closing(connect(p.cli.board)) as db, immediate(db):
        db.execute("DELETE FROM run_evidence_pins WHERE run_id = ?", (p.run,))
    assert p.frozen(p.chat, 1) and p.frozen(p.chat, 3)  # the exact revision, still live
    p.withdraw()
    assert p.frozen(p.chat, 1) and not p.frozen(p.chat, 3) and not p.frozen(p.chat, 2)
    replaced = NEIGHBOUR.replace("nutshell", "cinnabar")
    span = SpanRef.from_text(p.chat, 1, 1, replaced, 0, len(replaced)).format()
    with closing(connect(p.cli.state / "projection.sqlite")) as proj, immediate(proj):
        proj.execute("UPDATE projection_turns SET text = ?, span_ref = ? WHERE conv_id = ? "
                     "AND turn_index = 1", (replaced, span, p.chat))
    p.refs[p.chat, 1] = span
    assert not p.frozen(p.chat, 1) and not p.live(p.chat, 1)  # same revision, other text
    code, payload = p.cli.raw("show", span, "--project", p.key, "--run", p.run)
    assert code == 4 and payload["error"]["details"]["rule"] == "historical_evidence_unavailable"


def test_one_reader_sees_a_withdrawal_and_its_rollback_on_the_next_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    ctx = CommandContext(p.paths, load_config(p.paths.config_file), True)

    def args(turn: int) -> argparse.Namespace:
        return argparse.Namespace(span_ref=p.refs[p.chat, turn], run_id=p.run,
                                  project=p.key, lane=None)

    def shown(open_ref: Any, turn: int) -> bool:
        try:
            return bool(open_ref(args(turn))["verified"])
        except Exception:
            return False

    with frozen_reader(ctx) as open_ref:
        assert shown(open_ref, 3) and shown(open_ref, 1)
        with closing(connect(p.cli.board)) as db, immediate(db):
            assert record_evidence(db, p.chat, 0, 0, reason="OPERATOR_RETRACT")
        assert not shown(open_ref, 3) and shown(open_ref, 1)
        with closing(connect(p.cli.board)) as db, immediate(db):
            db.execute("DELETE FROM evidence_suppressions WHERE conv_id = ?", (p.chat,))
        assert shown(open_ref, 3) and shown(open_ref, 2)  # nothing kept from before


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0,
                    reason="POSIX permission bits (root ignores them)")
def test_a_sealed_profile_withholds_the_same_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    p.withdraw()
    for name in ("blackboard.sqlite", "projection.sqlite"):  # closed cleanly, no sidecars
        with closing(sqlite3.connect(p.cli.state / name)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    modes = {q: stat.S_IMODE(q.lstat().st_mode) for q in [p.cli.state, *p.cli.state.rglob("*")]}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)
    try:
        assert not p.live(p.chat, 3) and not p.frozen(p.chat, 3) and not p.opened(p.chat, 3)
        assert p.live(p.chat, 1) and p.frozen(p.chat, 1) and p.opened(p.chat, 1)
        assert p.found() == {(p.other, 1)} and p.mcp_found() == {(p.other, 1)}
        assert p.signals() == {(p.other, 1)}
    finally:
        for item, mode in modes.items():
            item.chmod(mode)


def test_review_reads_leave_the_stores_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    p.withdraw()
    before = [hashlib.sha256((p.cli.state / n).read_bytes()).hexdigest()
              for n in ("blackboard.sqlite", "projection.sqlite")]
    assert not p.live(p.chat, 3) and not p.frozen(p.chat, 3) and p.found()
    assert p.signals() == {(p.other, 1)} and not p.opened(p.chat, 3)
    after = [hashlib.sha256((p.cli.state / n).read_bytes()).hexdigest()
             for n in ("blackboard.sqlite", "projection.sqlite")]
    assert before == after
