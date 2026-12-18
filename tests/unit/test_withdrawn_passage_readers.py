"""Raw readers withhold a suppressed citation inside larger, overlapping and repeated reads.

Reader level. Generated Claude Code sessions run through the real CLI and MCP: a pull worker
cites the first sentence of a two-sentence typed message, then the operator suppresses that
decision or its note. Live ``show``, ``show --run`` (pinned and through one
:func:`~aitopsy.commands.show_frozen.frozen_reader`), CLI and MCP search,
``aitopsy_open_span`` (centre and optional context) and the project menu must withhold the
passage when it is returned as part of the full message, a larger or overlapping span or a
whole-turn repeat (typed again by the user, or echoed by the assistant), in the live and in a
pinned version, also after a later edit. The second sentence of the same message, the healthy
neighbour, the same words in an independent conversation and a suppressed memory-map rollup's
citations stay available, and lane, project and role rules keep their own refusals. A
hand-built board checks a branch that the withdrawal index proves is a copy.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, drain, isolate, make_cli, write_claude

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import open_board
from aitopsy.cli import CommandContext
from aitopsy.commands.show_frozen import frozen_reader
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.mcp import tools
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context
from aitopsy.paths import AppPaths

SECRET = "Pin the orchard cache warmup in src/catalog.py to the hazel replica at dawn."
CLEAN = "Rotate the catalog exports in src/catalog.py every Tuesday for auditors."
NEIGHBOUR = "Archive the walnut summaries under src/catalog.py after each quarterly review."
OPENER = "Morning: we continue the catalog audit in src/catalog.py today."
REPLY = "Noted, I will check the catalog cache."
MESSAGE = f"{SECRET} {CLEAN}"
EDGE = len(SECRET)  # the withdrawn passage is MESSAGE[0:EDGE]
WORD = "hazel"  # only in the withdrawn sentence
CHAT_TURNS = [("user", MESSAGE), ("assistant", REPLY), ("user", NEIGHBOUR),
              ("assistant", MESSAGE), ("user", MESSAGE)]
# 0: the message, its first sentence cited; 1: a reply; 2: the healthy neighbour;
# 3: the assistant echoes the message whole; 4: the user sends it again
OTHER_TURNS = [("user", OPENER), ("user", MESSAGE)]  # an independent chat, the same words
CHAT_ID = "00000000-0000-4000-8000-0000000000a1"
OTHER_ID = "00000000-0000-4000-8000-0000000000a2"


def _cite(unit: dict[str, Any]) -> list[dict[str, Any]]:
    """Cite the first sentence of the message's first typed occurrence (the chat only)."""
    rows = [r for r in unit["turns"] if str(r["text"]) == MESSAGE]
    if not rows or not any(str(r["text"]) == NEIGHBOUR for r in unit["turns"]):
        return []  # the independent chat: the driver quotes its opener instead
    return [{"kind": "knowledge_doc", "claim": SECRET, "quote": SECRET,
             "quote_turn": min(int(r["turn"]) for r in rows), "bucket": "general_dev",
             "anchors": ["src/catalog.py"]}]


@dataclass
class Chat:
    cli: Cli
    root: Path
    home: Path
    work: Path
    key: str
    run: str
    chat: str
    other: str
    decision: str
    artifact: str
    cited: str

    @property
    def paths(self) -> AppPaths:
        return AppPaths(self.cli.state, self.root / "config.toml", self.root / "cache")

    def ref(self, turn: int, lo: int = 0, hi: int | None = None, text: str = MESSAGE,
            conv: str | None = None) -> str:
        return SpanRef.from_text(conv or self.chat, turn, turn, text, lo,
                                 len(text) if hi is None else hi).format()

    def span(self, start: int, end: int, texts: list[str], lo: int = 0) -> str:
        joined = "\n".join(texts)
        return SpanRef.from_text(self.chat, start, end, joined, lo, len(joined)).format()

    def show(self, ref: str, *extra: str) -> tuple[int, dict[str, Any]]:
        code, payload = self.cli.raw("show", ref, "--project", self.key, *extra)
        return code, payload["data"] if code == 0 else payload["error"]

    def live(self, ref: str) -> str | None:
        code, data = self.show(ref)
        return str(data["text"]) if code == 0 else None

    def frozen(self, ref: str, run: str | None = None) -> str | None:
        code, data = self.show(ref, "--run", run or self.run)
        return str(data["text"]) if code == 0 else None

    def refusal(self, ref: str, *extra: str) -> tuple[int, str]:
        code, data = self.show(ref, *extra)
        assert code != 0, (ref, extra)
        return code, str(data["details"]["rule"])

    def opened(self, ref: str, context: int = 0, project: str | None = None
               ) -> dict[str, Any] | None:
        config = load_config(self.paths.config_file)
        ctx = open_context(bind(config, project=project or self.key, max_lane="private",
                                workspace=None), self.paths, config)
        try:
            return tools.call_tool("aitopsy_open_span",
                                   {"span_ref": ref, "context_turns": context}, ctx)
        except tools.ToolUnavailable:
            return None
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()

    def found(self, word: str = WORD) -> set[tuple[str, int]]:
        hits = self.cli("search", word, "--project", self.key, "--max-lane", "private")
        return {_where(h["span_ref"]) for h in hits["results"] if h.get("span_ref")}

    def mcp_found(self, word: str = WORD) -> set[tuple[str, int]]:
        config = load_config(self.paths.config_file)
        ctx = open_context(bind(config, project=self.key, max_lane="private", workspace=None),
                           self.paths, config)
        try:
            hits = tools.call_tool("aitopsy_search_local", {"query": word, "limit": 20}, ctx)
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()
        return {_where(h["span_ref"]) for h in hits["results"] if h.get("span_ref")}

    def menu(self) -> int:
        listed = self.cli("search", "--list-projects", "--with-evidence", "--max-lane",
                          "private")["projects"]
        return sum(int(r["conversations"]) for r in listed if r["project_key"] == self.key)

    def suppress(self, what: str) -> None:
        target = self.decision if what == "decision" else self.artifact
        self.cli("suppress", "--ids", target, "--reason", "TIER0_COMPLIANCE")

    def replan(self, turns: list[tuple[str, str]]) -> str:
        """Edit the chat's session file and re-import it (a new pinned plan)."""
        write_claude(self.home, CHAT_ID, self.work, turns, day=1)
        return str(self.cli("plan-run", "--root", str(self.home))["plan_id"])


def _where(raw: str) -> tuple[str, int]:
    span = SpanRef.parse(raw)
    return span.conv_id, span.turn_start


def _chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
          turns: list[tuple[str, str]] = CHAT_TURNS) -> Chat:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, work = root / "sessions", root / "work" / "orchard"
    write_claude(home, CHAT_ID, work, turns, day=1)
    write_claude(home, OTHER_ID, work, OTHER_TURNS, day=2)
    run = str(cli("plan-run", "--root", str(home))["plan_id"])
    drain(cli, _cite)
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    cli("sync")
    (chat,) = cli.query("SELECT conv_id FROM events WHERE text_hash = ?",
                        (text_digest(NEIGHBOUR),))
    (other,) = cli.query("SELECT conv_id FROM events WHERE text_hash = ?",
                         (text_digest(OPENER),))
    cited = SpanRef.from_text(str(chat[0]), 0, 0, MESSAGE, 0, EDGE).format()
    (decision,) = [str(r[0]) for r in cli.query(
        "SELECT decision_id, span_refs_json FROM decision_records")
        if json.loads(r[1]) == [cited]]
    (artifact,) = cli.query("SELECT artifact_id FROM artifact_evidence WHERE span_ref = ? "
                            "AND verified = 1", (cited,))
    key = project_key_for_path(str(work))
    assert key is not None
    return Chat(cli, root, home, work, key, run, str(chat[0]), str(other[0]), decision,
                str(artifact[0]), cited)


@pytest.mark.parametrize("what", ["decision", "artifact"])
def test_every_raw_reader_withholds_the_passage_inside_larger_and_repeated_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    whole, second = c.ref(0), c.ref(0, EDGE + 1)
    larger = c.span(0, 2, [MESSAGE, REPLY, NEIGHBOUR])
    overlapping = [c.ref(0, EDGE - 5, EDGE + 10), c.ref(0, EDGE - 1, EDGE), c.ref(0, 3, 9)]
    again, echo = c.ref(4), c.ref(3)
    other = c.ref(1, conv=c.other)
    assert c.live(whole) == MESSAGE and c.frozen(whole) == MESSAGE
    assert c.opened(whole) is not None and c.live(larger) is not None
    assert c.found() == {(c.chat, 0), (c.chat, 4), (c.other, 1)} and c.menu() == 2
    before = c.opened(second)
    assert before is not None and before["turns"][0]["text"] == MESSAGE  # ordinary chat
    assert [t["turn"] for t in c.opened(c.ref(2, text=NEIGHBOUR), 3)["turns"]] == [0, 1, 2, 3, 4]

    c.suppress(what)
    for ref in (c.cited, whole, larger, *overlapping, again, c.ref(4, 0, 5), echo):
        assert c.live(ref) is None and c.frozen(ref) is None, ref
        assert c.refusal(ref) == (6, "evidence.withdrawn")
    for ref in (c.cited, whole, *overlapping, again, c.ref(4, 0, 5)):
        assert c.opened(ref) is None, ref
    # the second sentence opens alone, the passage's end is half-open, the repeat keeps it too
    for ref in (second, c.ref(4, EDGE + 1), c.ref(3, EDGE + 1)):
        assert c.live(ref) == CLEAN and c.frozen(ref) == CLEAN
    assert c.live(c.ref(0, EDGE)) == f" {CLEAN}"
    for ref in (second, c.ref(4, EDGE + 1)):
        shown = c.opened(ref, 3)  # no context, and the centre cut to the verified excerpt
        assert shown is not None and shown["text"] == CLEAN
        assert shown["turns"] == [{"turn": SpanRef.parse(ref).turn_start,
                                   "author_kind": "human_typed", "text": CLEAN,
                                   "truncated": True}]
    neighbour = c.opened(c.ref(2, text=NEIGHBOUR), 3)
    assert neighbour is not None and [t["turn"] for t in neighbour["turns"]] == [2]
    assert WORD not in json.dumps(neighbour)
    assert c.live(c.ref(2, text=NEIGHBOUR)) == NEIGHBOUR
    assert c.frozen(c.ref(2, text=NEIGHBOUR)) == NEIGHBOUR
    # the same words in an independent conversation are no withdrawal
    assert c.live(other) == MESSAGE and c.frozen(other) == MESSAGE
    beside = c.opened(other, 3)
    assert beside is not None and [t["turn"] for t in beside["turns"]] == [0, 1]
    assert c.found() == c.mcp_found() == {(c.other, 1)}
    assert c.found("Tuesday") == {(c.other, 1)}  # a raw hit is a whole turn: withheld
    assert c.menu() == 2


def test_lane_project_and_role_rules_keep_their_own_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    c.suppress("decision")
    second = c.ref(0, EDGE + 1)
    assert c.refusal(second, "--lane", "cloud") == (6, "taint.lane_downgrade")
    assert c.refusal(c.ref(0), "--lane", "cloud") == (6, "taint.lane_downgrade")
    assert c.live(second) == CLEAN
    code, payload = c.cli.raw("show", second, "--project", "elsewhere-0000abcd")
    assert code == 6 and payload["error"]["details"]["rule"] == "projection.compartment_conflict"
    assert c.opened(second, project="elsewhere-0000abcd") is None
    # MCP opens typed user turns only: an assistant's echo stays closed whatever its range
    assert c.opened(c.ref(3, EDGE + 1)) is None and c.live(c.ref(3, EDGE + 1)) == CLEAN
    assert c.opened(c.ref(1, text=REPLY)) is None and c.live(c.ref(1, text=REPLY)) == REPLY


def test_an_edited_source_is_judged_in_the_version_each_reader_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    turns = [("user", MESSAGE), ("assistant", REPLY), ("user", NEIGHBOUR), ("user", MESSAGE)]
    c = _chat(tmp_path, monkeypatch, turns)
    friday = CLEAN.replace("Tuesday", "Friday")
    edited = f"{SECRET} {friday}"  # the cited sentence is unchanged, the other one is not
    closing_note = "Thanks, that is all for the catalog today."
    second_run = c.replan([("user", edited), ("assistant", REPLY), ("user", NEIGHBOUR),
                           ("user", closing_note), ("user", MESSAGE)])
    c.suppress("decision")
    assert c.live(c.ref(0, text=edited)) is None
    assert c.live(c.ref(0, EDGE + 1, text=edited)) == friday
    assert c.frozen(c.ref(0, text=edited), second_run) is None
    assert c.frozen(c.ref(0, EDGE + 1, text=edited), second_run) == friday
    # the earlier run still pinned the original message and its repeat at turn 3
    for turn in (0, 3):
        assert c.frozen(c.ref(turn)) is None and c.frozen(c.ref(turn, 0, 4)) is None
        assert c.frozen(c.ref(turn, EDGE + 1)) == CLEAN
    assert c.live(c.ref(3, text=closing_note)) == closing_note  # no longer a repeat
    assert c.opened(c.ref(3, text=closing_note)) is not None
    # turn 4 now repeats the original message, as the earlier run froze the cited turn
    for read in (c.live, lambda r: c.frozen(r, second_run)):
        assert read(c.ref(4)) is None and read(c.ref(4, EDGE + 1)) == CLEAN
    assert c.opened(c.ref(4)) is None and c.opened(c.ref(4, EDGE + 1)) is not None
    assert c.found() == {(c.other, 1)}


def test_a_passage_moved_inside_its_message_withholds_the_live_message_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    moved = f"Before we start: {MESSAGE}"
    c.replan([("user", moved), *CHAT_TURNS[1:]])
    c.suppress("decision")
    tail = len(moved) - len(CLEAN)
    # the cited range no longer verifies there: no offset is proven, so nothing of it opens
    assert c.live(c.ref(0, text=moved)) is None and c.live(c.ref(0, tail, text=moved)) is None
    assert c.opened(c.ref(0, tail, text=moved)) is None
    assert c.frozen(c.ref(0, EDGE + 1)) == CLEAN  # the run that froze the original
    assert c.live(c.ref(2, text=NEIGHBOUR)) == NEIGHBOUR
    assert (c.chat, 0) not in c.found("Before")
    # the original message the earlier run froze is still repeated whole at turns 3 and 4
    for turn in (3, 4):
        assert c.live(c.ref(turn)) is None and c.live(c.ref(turn, EDGE + 1)) == CLEAN
    assert c.opened(c.ref(4)) is None and c.found() == {(c.other, 1)}


def test_an_unreadable_pin_withholds_that_chat_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    c.suppress("decision")
    with closing(connect(c.cli.state / "projection.sqlite")) as proj, immediate(proj):
        assert proj.execute(
            "UPDATE projection_evidence_turns SET turn_json = replace(turn_json, 'walnut', "
            "'chestnut') WHERE turn_json LIKE '%walnut%'").rowcount == 1
    # which version held the cited text can no longer be proven: the chat is withheld
    assert c.live(c.ref(2, text=NEIGHBOUR)) is None and c.live(c.ref(0, EDGE + 1)) is None
    assert c.opened(c.ref(2, text=NEIGHBOUR)) is None and c.found("walnut") == set()
    assert c.live(c.ref(1, conv=c.other)) == MESSAGE and c.found() == {(c.other, 1)}


def test_a_suppressed_memory_map_rollup_keeps_its_cited_messages_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    rollup = "ar_mm_" + "0" * 18
    with closing(connect(c.cli.board)) as db, immediate(db):
        db.execute("INSERT OR IGNORE INTO objects (hash, kind, size_bytes, body, created_at) "
                   "VALUES (?, 'artifact', 2, X'6f6b', 'now')", ("a" * 64,))
        db.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                   "status, project_key, created_at, updated_at) VALUES (?, 'memory_map', "
                   "'rollup', ?, 'local_only', 'VERIFIED', ?, 'now', 'now')",
                   (rollup, "a" * 64, c.key))
        for ref in (c.cited, c.ref(2, text=NEIGHBOUR)):
            db.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, verified) "
                       "VALUES (?, ?, 1)", (rollup, ref))
        sup.record_target(db, project_key=c.key, target_kind="artifact", target_id=rollup,
                          reason="OPERATOR_RETRACT", prior_status="VERIFIED",
                          artifact_version=1, body_hash="a" * 64, evidence_hash="b" * 64)
    # one retracted episode does not revoke the rollup's other citations, or the message
    assert c.live(c.ref(0)) == MESSAGE and c.frozen(c.ref(0)) == MESSAGE
    assert c.live(c.cited) == SECRET and c.opened(c.ref(0)) is not None
    shown = c.opened(c.ref(0, EDGE + 1), 3)
    assert shown is not None and shown["turns"][0]["text"] == MESSAGE
    assert len(shown["turns"]) > 1  # context as in any ordinary chat
    assert {(c.chat, 0), (c.chat, 4)} <= c.found()


def test_one_frozen_reader_sees_a_new_citation_withdrawal_on_its_next_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    ctx = CommandContext(c.paths, load_config(c.paths.config_file), True)

    def args(ref: str) -> argparse.Namespace:
        return argparse.Namespace(span_ref=ref, run_id=c.run, project=c.key, lane=None)

    def opened(open_ref: Any, ref: str) -> str | None:
        try:
            return str(open_ref(args(ref))["text"])
        except PolicyBlockedError:
            return None

    with frozen_reader(ctx) as open_ref:
        assert opened(open_ref, c.ref(0)) == MESSAGE and opened(open_ref, c.ref(4)) == MESSAGE
        c.suppress("artifact")  # another connection commits between two proofs
        assert opened(open_ref, c.ref(0)) is None and opened(open_ref, c.ref(4)) is None
        for ref in (c.ref(0, EDGE + 1), c.ref(4, EDGE + 1)):
            assert opened(open_ref, ref) == CLEAN == c.frozen(ref)
        assert opened(open_ref, c.ref(2, text=NEIGHBOUR)) == NEIGHBOUR


# -- a branch the withdrawal index proves to be a copy (hand-built web export) -------------
P = "exports-0000abcd"
ENDINGS = {"A": "Branch A keeps the tangerine forecast in reports/a.csv for review.",
           "B": "Branch B keeps the tangerine forecast in reports/b.csv for review."}


def _branches(root: Path) -> AppPaths:
    """Two branches of one exported tree sharing a typed message, a reply and their times."""
    paths = AppPaths(root / "state", root / "config.toml", root / "cache")
    paths.config_file.write_text('[inference]\nmode="none"\n', encoding="utf-8")
    board = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    with immediate(board):
        board.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                      "status, discovered_at) VALUES ('st', 'chatgpt_export', 'fixture', "
                      "'zip', 'READY', 'now')")
        for conv, end in ENDINGS.items():
            turns = [("human_typed", "TRUSTED_USER", MESSAGE, "2026-02-01T10:00:00Z"),
                     ("assistant", "PEER_AGENT", REPLY, "2026-02-01T10:00:01Z"),
                     ("human_typed", "TRUSTED_USER", end, f"2026-02-01T10:00:0{2 + len(conv)}Z")]
            board.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                          "privacy_lane, turn_count, metadata_json) VALUES (?, 'st', ?, ?, "
                          "'local_only', 3, '{}')", (conv, conv, P))
            for i, (author, trust, text, ts) in enumerate(turns):
                board.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                              "trust_tier, message_kind, ts, text_hash) VALUES "
                              "(?, ?, ?, ?, ?, 'text', ?, ?)",
                              (f"{conv}e{i}", conv, i, author, trust, ts, text_digest(text)))
                proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                             "author_kind, message_kind, span_ref, project_id, privacy_lane, "
                             "source_revision, policy_version, text) VALUES (?, ?, ?, ?, "
                             "'text', ?, ?, 'local_only', 'rev1', 'p1', ?)",
                             (f"{conv}e{i}", conv, i, author,
                              SpanRef.from_text(conv, i, i, text, 0, len(text)).format(), P,
                              text))
    proj.commit()
    proj.close()
    board.close()
    return paths


def test_a_proven_copy_withholds_the_same_passage_and_keeps_its_own_ending(
    tmp_path: Path,
) -> None:
    root = tmp_path / "copy"
    root.mkdir()
    paths = _branches(root)
    cli = Cli(root)
    config = load_config(paths.config_file)

    def ref(conv: str, turn: int = 0, lo: int = 0, text: str = MESSAGE) -> str:
        return SpanRef.from_text(conv, turn, turn, text, lo, len(text)).format()

    def opened(span: str) -> dict[str, Any] | None:
        ctx = open_context(bind(config, project=P, max_lane="local_only", workspace=None),
                           paths, config)
        try:
            return tools.call_tool("aitopsy_open_span", {"span_ref": span, "context_turns": 2},
                                   ctx)
        except tools.ToolUnavailable:
            return None
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()

    def shown(span: str) -> str | None:
        code, payload = cli.raw("show", span, "--project", P)
        return str(payload["data"]["text"]) if code == 0 else None

    assert shown(ref("B")) == MESSAGE and opened(ref("B")) is not None
    cited = SpanRef.from_text("A", 0, 0, MESSAGE, 0, EDGE).format()
    with closing(connect(paths.board_path)) as db, immediate(db):
        db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                   "span_refs_json, created_at) VALUES ('d1', ?, 'warmup', ?, 'now')",
                   (P, json.dumps([cited])))
        sup.record_target(db, project_key=P, target_kind="decision", target_id="d1",
                          reason="OPERATOR_RETRACT", prior_status="ACTIVE")
    with closing(connect(paths.board_path, readonly=True)) as db:
        copy = SpanRef.from_text("B", 0, 0, MESSAGE, 0, EDGE).format()
        assert copy in sup.SuppressionIndex.load(db).span_refs  # the index proves the copy
    for conv in ("A", "B"):
        assert shown(ref(conv)) is None and opened(ref(conv)) is None
        assert shown(ref(conv, lo=EDGE + 1)) == CLEAN
        served = opened(ref(conv, lo=EDGE + 1))
        assert served is not None and WORD not in json.dumps(served)
        assert [t["turn"] for t in served["turns"]] == [0]
        assert shown(ref(conv, 2, text=ENDINGS[conv])) == ENDINGS[conv]
    ctx = open_context(bind(config, project=P, max_lane="local_only", workspace=None), paths,
                       config)
    try:
        hits = tools.call_tool("aitopsy_search_local", {"query": WORD, "limit": 10}, ctx)
        assert hits["count"] == 0
        found = tools.call_tool("aitopsy_search_local", {"query": "tangerine", "limit": 10},
                                ctx)
        assert {_where(h["span_ref"]) for h in found["results"]} == {("A", 2), ("B", 2)}
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()


def test_review_reads_leave_the_stores_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _chat(tmp_path, monkeypatch)
    c.suppress("decision")
    for name in ("blackboard.sqlite", "projection.sqlite"):  # closed cleanly, no sidecars
        with closing(sqlite3.connect(c.cli.state / name)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    files = sorted(p for p in c.cli.state.rglob("*") if p.is_file())
    before = {p: p.read_bytes() for p in files}
    assert c.live(c.ref(0)) is None and c.frozen(c.ref(0, EDGE + 1)) == CLEAN
    assert c.opened(c.ref(0, EDGE + 1), 3) is not None and c.found() == {(c.other, 1)}
    assert c.menu() == 2
    assert {p: p.read_bytes() for p in files} == before
