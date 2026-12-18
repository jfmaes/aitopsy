"""A withdrawn turn repeated verbatim in its own chat never reaches a sink or a reader.

Generated Claude Code sessions through the real CLI (a deterministic pull worker quoting
each unit's typed turn, a disposable local SQLite destination). The operator withdraws the
*later* repeat of a typed setting; the compiled note cites the earlier, identical turn:

* **queued** -- the withdrawal is recorded before the first ``sync``: the note's upsert is
  held before any destination call (``blocked``, ``grounding.suppressed``, ``withdrawal``
  ``repeat`` or ``unproven``), also when a later import edited the live copy (the run's
  pin still repeats it) or the withdrawn position's digest is damaged; the row stays
  pending with no receipt, and a memory map quoting the message is held the same way. An
  unrelated note of the same project, the same words in another project and a later
  unrelated message stay deliverable; a map tombstone does not withdraw the notes it
  cites, and a withdrawal rolled back before the next sync no longer holds anything.
* **delivered** -- the note was already delivered; afterwards the live copy of the
  withdrawn turn is edited. CLI search and browse, MCP search and the evidence-backed
  project list stop offering it, as ``show --run`` refuses its citation, also on a sealed
  profile, while the delivered copy is left where it is (nothing claims a recall).
* **cost** -- one sync and one reader request prove a held conversation once, however many
  notes cite it, read nothing for a conversation without a withdrawal and load the
  suppression index once.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli, write_claude

from aitopsy.board.connection import connect, immediate
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.mcp import guard as guard_module
from aitopsy.mcp import tools
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context
from aitopsy.paths import AppPaths
from aitopsy.pipeline.prompts import parse_data_block

SETTING = ("Set the database connection pool timeout in src/cache.py to 30 seconds before "
           "retrying failed requests during staging deployments.")
LATER = "The query in src/cache.py is failing intermittently after a cold schema restart."
EDITED = "Rotate the audit archive in src/archive.py every Sunday before the weekly backup."
EXPORT = ("Keep the nightly export in src/export.py limited to one archive per day for the "
          "audit team.")
REPLY = "I will check the pool configuration for this component."
WORDS = "connection pool timeout"

Turns = list[tuple[str, Any]]
Answer = Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]]


def _typed(unit: dict[str, Any]) -> tuple[int, str]:
    """The unit's first turn (a typed request in every session here) and its text."""
    row = next(r for r in unit["turns"] if r["turn"] == unit["turn_start"])
    return int(row["turn"]), str(row["text"])


def _note(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One episode over the unit, one note quoting its first typed turn (that very turn)."""
    turn, text = _typed(unit)
    episode = {"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
               "intent": "record the module setting", "outcome": "unknown"}
    return [episode], [_candidate(text, turn)]


def _candidate(text: str, turn: int) -> dict[str, Any]:
    anchors = [w.strip(".,") for w in text.split() if w.startswith("src/")]
    return {"kind": "knowledge_doc", "claim": text, "quote": text, "quote_turn": turn,
            "anchors": anchors, "bucket": "general_dev"}


def _drain(cli: Cli, answer: Answer) -> None:
    for packs in range(60):
        lease = cli("work", "claim", "--worker", "repeat-delivery-worker")["lease"]
        if not lease:
            return
        replies = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            episodes, candidates = answer(unit)
            replies.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": episodes, "candidates": candidates})
        path = cli.root / f"answer-{packs}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": replies}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(path))["accepted"]
    raise AssertionError("the pull queue never drained")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Profile:
    cli: Cli
    root: Path
    run: str
    key: str  # the project of the chat and its neighbour
    other_key: str  # another project holding the same words
    chat: str  # conversation id of the chat whose later turn is withdrawn

    @property
    def paths(self) -> AppPaths:
        return AppPaths(self.cli.state, self.root / "config.toml", self.root / "cache")

    @property
    def kb(self) -> Path:
        return self.root / "knowledge.sqlite"

    def notes(self, project: str | None = None) -> dict[str, str]:
        """``artifact_id -> cited conversation`` of every compiled note (of ``project``)."""
        return {str(r[0]): SpanRef.parse(str(r[1])).conv_id for r in self.cli.query(
            "SELECT a.artifact_id, MIN(e.span_ref) FROM artifacts a JOIN artifact_evidence e "
            "USING (artifact_id) WHERE a.kind = 'knowledge_doc' AND a.project_key = "
            "COALESCE(?, a.project_key) GROUP BY a.artifact_id", (project,))}

    def note_of(self, conv: str) -> str:
        found = [aid for aid, c in self.notes().items() if c == conv]
        assert len(found) == 1, (conv, self.notes())
        return found[0]

    def shown(self, artifact: str) -> bool:
        """``show --run`` reopens every citation of ``artifact`` as its run froze it."""
        refs = [str(r[0]) for r in self.cli.query(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (artifact,))]
        for ref in refs:
            code, payload = self.cli.raw("show", ref, "--run", self.run, "--project", self.key)
            if code or not payload["data"]["verified"]:
                return False
        return bool(refs)

    def delivered(self, project: str | None = None) -> dict[str, str]:
        """``artifact_id -> body`` of every document the destination holds (of ``project``)."""
        if not self.kb.exists():
            return {}
        with closing(sqlite3.connect(self.kb.as_uri() + "?mode=ro", uri=True)) as db:
            return {str(r[0]): str(r[1]) for r in db.execute(
                "SELECT artifact_id, body FROM documents WHERE project_key = "
                "COALESCE(?, project_key)", (project,))}

    def withdraw(self, turn: int = 2, reason: str = "TIER0_COMPLIANCE") -> None:
        self.cli("suppress", "--evidence", f"{self.chat}:{turn}-{turn}", "--reason", reason)

    def edit_live(self, turn: int, text: str) -> None:
        """What a later import leaves: the live turn holds other text (board and projection)."""
        ref = SpanRef.from_text(self.chat, turn, turn, text, 0, len(text)).format()
        with closing(connect(self.cli.board)) as db, immediate(db):
            db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = ?",
                       (_sha(text), self.chat, turn))
        with closing(connect(self.cli.state / "projection.sqlite")) as proj, immediate(proj):
            proj.execute("UPDATE projection_turns SET text = ?, span_ref = ? WHERE conv_id = ? "
                         "AND turn_index = ?", (text, ref, self.chat, turn))

    def damage(self, turn: int) -> None:
        with closing(connect(self.cli.board)) as db, immediate(db):
            db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = ?",
                       ("3" * 64, self.chat, turn))

    # -- readers --------------------------------------------------------------------------
    def browse(self, key: str | None = None) -> list[str]:
        found = self.cli("search", "--browse", "--project", key or self.key, "--max-lane",
                         "local_only", "--limit", "10")
        return [str(h["id"]) for h in found["results"]]

    def searched(self, key: str | None = None) -> set[str]:
        found = self.cli("search", WORDS, "--project", key or self.key, "--max-lane",
                         "local_only")
        return {str(h["id"]) for h in found["results"] if h["source"] == "kb"}

    def mcp_searched(self) -> set[str]:
        config = load_config(self.paths.config_file)
        ctx = open_context(bind(config, project=self.key, max_lane="local_only",
                                workspace=None), self.paths, config)
        try:
            found = tools.call_tool("aitopsy_search_local", {"query": WORDS, "limit": 10}, ctx)
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()
        return {str(h["id"]) for h in found["results"] if h["source"] == "kb"}

    def menu(self) -> int:
        listed = self.cli("search", "--list-projects", "--with-evidence", "--max-lane",
                          "local_only")["projects"]
        return sum(int(r["knowledge"]) for r in listed if r["project_key"] == self.key)


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chat: Turns,
             answer: Answer = _note, *, more: Sequence[Turns] = (),
             worker_lane: str = "local_only") -> Profile:
    """One run over the chat, an unrelated note of its project and the same words elsewhere."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, worker_lane=worker_lane)
    home, marsh, lagoon = root / "home", root / "work" / "marsh", root / "work" / "lagoon"
    write_claude(home, "00000000-0000-4000-8000-000000000001", marsh, chat, day=1)
    write_claude(home, "00000000-0000-4000-8000-000000000002", marsh,
                 [("user", EXPORT), ("assistant", "Noted.")], day=2)
    write_claude(home, "00000000-0000-4000-8000-000000000003", lagoon,
                 [("user", SETTING), ("assistant", "Noted.")], day=3)
    for n, turns in enumerate(more, 4):
        write_claude(home, f"00000000-0000-4000-8000-{n:012d}", marsh, turns, day=4)
    run = str(cli("plan-run", "--root", str(home))["plan_id"])
    _drain(cli, answer)
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    key, other = project_key_for_path(str(marsh)), project_key_for_path(str(lagoon))
    assert key is not None and other is not None
    (row,) = cli.query("SELECT conv_id FROM events WHERE turn_index = 2 AND text_hash = ?",
                       (_sha(chat[2][1]),))
    return Profile(cli, root, run, key, other, str(row[0]))


def _sync(p: Profile) -> dict[str, Any]:
    return p.cli("sync")


def _item(result: dict[str, Any], artifact: str) -> dict[str, Any]:
    (found,) = [i for i in result["items"] if i["artifact_id"] == artifact]
    return found


def _receipted(p: Profile, artifact: str) -> list[sqlite3.Row]:
    return p.cli.query(
        "SELECT o.state, o.attempts, r.status FROM sink_outbox o LEFT JOIN sink_receipts r "
        "USING (outbox_id) WHERE o.artifact_id = ? AND o.op = 'UPSERT'", (artifact,))


# -- a write queued before the withdrawal --------------------------------------------------
@pytest.mark.parametrize(("mode", "why"), [("control", None), ("repeat", "repeat"),
                                           ("changed", "repeat"), ("damaged", "unproven")])
def test_a_queued_write_of_a_withdrawn_repeat_never_reaches_the_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, why: str | None,
) -> None:
    follow = LATER if mode in ("control", "damaged") else SETTING
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", follow)])
    note = p.note_of(p.chat)
    (neighbour,) = set(p.notes(p.key)) - {note}  # an unrelated note of the same project
    (elsewhere,) = p.notes(p.other_key)  # the same words in another project's chat
    assert not p.delivered()  # nothing synced yet: every write is still queued
    p.withdraw(2)  # before the first sync
    if mode == "changed":
        p.edit_live(2, EDITED)  # the live copy changed; the run's pin still repeats it
    elif mode == "damaged":
        p.damage(2)  # what was withdrawn there can no longer be proven
    result = _sync(p)
    assert {neighbour, elsewhere} <= set(p.delivered())  # unrelated work is never held
    if why is None:
        assert note in p.delivered() and result["ok"] and result["blocked"] == 0
        return
    item = _item(result, note)
    assert item["outcome"] == "blocked"
    assert item["error"]["details"] == {"rule": "grounding.suppressed", "withdrawal": why}
    assert note not in p.delivered() and not result["ok"] and result["blocked"] == 1
    assert [tuple(r) for r in _receipted(p, note)] == [("PENDING", 0, None)]  # no receipt
    again = _sync(p)  # held again, never sent on a later pass either
    assert _item(again, note)["outcome"] == "blocked" and note not in p.delivered()


def test_a_queued_map_quoting_a_withdrawn_repeat_is_held_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        turn, text = _typed(unit)
        if unit["turn_end"] - unit["turn_start"] < 3:  # a two-turn session
            return [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                     "intent": "record the module setting", "gist": text,
                     "outcome": "unknown"}], [_candidate(text, turn)]
        # the chat: its first exchange states the setting, the second only repeats it
        return [{"turn_start": turn, "turn_end": turn + 1, "intent": "record the setting",
                 "gist": text, "outcome": "unknown"},
                {"turn_start": turn + 2, "turn_end": unit["turn_end"],
                 "intent": "confirm the request", "outcome": "unknown"}], [
                    _candidate(text, turn)]

    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", SETTING), ("assistant", "Done.")], answer)
    (mapped,) = p.cli.query("SELECT artifact_id FROM artifacts WHERE kind = 'memory_map' "
                            "AND project_key = ?", (p.key,))
    cited = {SpanRef.parse(str(r[0])) for r in p.cli.query(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (mapped[0],))}
    chat = {(s.turn_start, s.turn_end) for s in cited if s.conv_id == p.chat}
    assert chat == {(0, 0)}  # the map quotes the message at its earlier position only
    note = p.note_of(p.chat)
    p.withdraw(2)
    states = {str(r[0]): str(r[1]) for r in p.cli.query(
        "SELECT artifact_id, state FROM sink_outbox WHERE op = 'UPSERT'")}
    assert states[mapped[0]] == states[note] == "PENDING"  # nothing cited turn 2 itself
    result = _sync(p)
    for artifact in (mapped[0], note):
        item = _item(result, artifact)
        assert item["outcome"] == "blocked"
        assert item["error"]["details"] == {"rule": "grounding.suppressed",
                                            "withdrawal": "repeat"}
    sent = p.delivered(p.key)
    assert sent and not set(sent) & {mapped[0], note}  # the unrelated note still went
    assert not any(SETTING in body for body in sent.values())
    assert any(SETTING in body for body in p.delivered(p.other_key).values())


SELF = "My name is Dana Whitfield and I live in Harrowgate near the old mill."


def test_a_personal_statement_withdrawn_in_a_later_episode_is_held_and_verify_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private profile note cites the first statement; the operator withdraws its repeat.

    The repeat sits in another episode, so no suppression cascade reaches the note. The
    delivery review holds it; ``verify`` keeps judging claims only (I18 stays green).
    """
    chat: Turns = [("user", SELF), ("assistant", "Noted, Dana."),
                   ("user", "Please keep the tables compact in src/report.py output."),
                   ("assistant", "Sure."), ("user", SELF), ("assistant", "Noted again.")]

    def answer(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if _typed(unit)[1] != SELF:
            return _note(unit)
        return [{"turn_start": 0, "turn_end": 3, "intent": "introduce myself",
                 "outcome": "unknown"},
                {"turn_start": 4, "turn_end": 5, "intent": "repeat the introduction",
                 "outcome": "unknown"}], [
                    {"kind": "preference", "claim": SELF, "quote": SELF, "quote_turn": 0,
                     "anchors": [], "bucket": "general_dev", "recommended_lane": "private"}]

    p = _profile(tmp_path, monkeypatch, chat, answer, worker_lane="private")
    (profile,) = p.cli.query(
        "SELECT a.artifact_id, a.privacy_lane FROM artifacts a JOIN artifact_evidence e "
        "USING (artifact_id) WHERE e.span_ref LIKE ?", (f"{p.chat}:0-0#%",))
    assert profile[1] == "private"
    p.withdraw(4, "BIO_CORRECTION")
    assert p.cli.query("SELECT status FROM artifacts WHERE artifact_id = ?",
                       (profile[0],))[0][0] == "VERIFIED"  # nothing cascaded to it
    item = _item(_sync(p), str(profile[0]))
    assert item["outcome"] == "blocked"
    assert item["error"]["details"] == {"rule": "grounding.suppressed", "withdrawal": "repeat"}
    assert str(profile[0]) not in p.delivered()
    assert p.cli("verify", "--level", "all")["ok"]


def _mapped(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every unit's episode carries its typed turn as the gist, so the project gets a map."""
    episodes, candidates = _note(unit)
    return [{**episodes[0], "gist": candidates[0]["claim"]}], candidates


def test_a_withdrawn_map_does_not_withdraw_the_notes_it_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A map tombstone withdraws the map; its citations are not withdrawn one by one."""
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", SETTING)], _mapped)
    (mapped,) = p.cli.query("SELECT artifact_id FROM artifacts WHERE kind = 'memory_map' "
                            "AND project_key = ?", (p.key,))
    cited = {SpanRef.parse(str(r[0])) for r in p.cli.query(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (mapped[0],))}
    note = p.note_of(p.chat)
    (quoted,) = [str(r[0]) for r in p.cli.query(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (note,))]
    # The map cites the later copy whole; as a withdrawn citation it would re-address
    # to the very excerpt the note cites.
    first = SpanRef.parse(quoted)
    later = SpanRef(p.chat, 2, 2, first.char_start, first.char_end, first.digest).format()
    assert first.turn_start == 0 and later in {s.format() for s in cited}
    p.cli("suppress", "--ids", str(mapped[0]), "--reason", "OPERATOR_RETRACT")
    result = _sync(p)
    assert result["ok"] and result["blocked"] == 0
    assert set(p.notes(p.key)) <= set(p.delivered()) and str(mapped[0]) not in p.delivered()
    assert note in p.browse()


def test_a_withdrawal_rolled_back_between_syncs_reaches_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing proven for one sync is reused by the next: each sync reads the board anew."""
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", SETTING)])
    note = p.note_of(p.chat)
    p.withdraw(2)
    assert _item(_sync(p), note)["outcome"] == "blocked"
    with closing(connect(p.cli.board)) as db, immediate(db):
        db.execute("DELETE FROM evidence_suppressions WHERE conv_id = ?", (p.chat,))
    assert _item(_sync(p), note)["outcome"] == "committed" and note in p.delivered()
    assert note in p.browse()


def test_one_request_proves_only_conversations_with_a_withdrawal_and_each_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", SETTING)])
    p.withdraw(2)
    with closing(connect(p.cli.board, readonly=True)) as board, closing(
            connect(p.cli.state / "projection.sqlite", readonly=True)) as proj:
        index = SuppressionIndex.load(board)
        others = [str(r[0]) for r in board.execute(
            "SELECT conv_id FROM conversations WHERE conv_id <> ?", (p.chat,))]
        reads: list[str] = []
        board.set_trace_callback(reads.append)
        proj.set_trace_callback(reads.append)
        request = wr.proofs(board, proj, index.ranges, index.span_refs)
        assert others and all(request(conv) is wr.EMPTY for conv in others)
        assert reads == []  # nothing is read for a conversation without a withdrawal
        held = request(p.chat)
        assert held.repeated == (0, 2) and reads
        first = len(reads)
        assert request(p.chat) is held and len(reads) == first  # once per request
        assert wr.proofs(board, proj, index.ranges, index.span_refs)(p.chat) == held
        assert len(reads) > first  # another request proves it again


# -- a note delivered before the withdrawal --------------------------------------------------
def _state_digests(p: Profile) -> dict[str, str]:
    files = [p.cli.board, p.cli.state / "projection.sqlite", p.kb]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


@pytest.mark.parametrize("mode", ["control", "repeat", "changed"])
def test_a_delivered_note_resting_on_a_withdrawn_repeat_is_no_longer_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    follow = LATER if mode == "control" else SETTING
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", follow)])
    assert _sync(p)["ok"]
    note = p.note_of(p.chat)
    assert note in p.browse() and note in p.searched() and note in p.mcp_searched()
    assert p.menu() == 2 and p.shown(note)
    elsewhere = p.searched(p.other_key)
    assert len(elsewhere) == 1
    p.withdraw(2)
    if mode == "changed":
        p.edit_live(2, EDITED)  # only the version the note's run pinned repeats it now
    outbox = [tuple(r) for r in p.cli.query("SELECT * FROM sink_outbox ORDER BY outbox_id")]
    before = _state_digests(p)
    held = mode != "control"
    assert p.shown(note) is not held  # the readers agree with `show --run`
    assert (note in p.browse()) is not held
    assert (note in p.searched()) is not held
    assert (note in p.mcp_searched()) is not held
    assert p.menu() == (1 if held else 2)  # a withheld note is not counted either
    assert len(p.browse()) == (1 if held else 2)
    assert p.searched(p.other_key) == elsewhere  # the same words in another project
    # Readers never write, never queue a withdrawal and never touch the delivered copy:
    # the copy stays where it is, and nothing claims it was recalled.
    assert _state_digests(p) == before
    assert [tuple(r) for r in p.cli.query("SELECT * FROM sink_outbox ORDER BY outbox_id")
            ] == outbox
    assert note in p.delivered()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0,
                    reason="POSIX permission bits (root ignores them)")
def test_a_sealed_profile_withholds_the_frozen_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, [("user", SETTING), ("assistant", REPLY),
                                         ("user", SETTING)])
    assert _sync(p)["ok"]
    note = p.note_of(p.chat)
    p.withdraw(2)
    p.edit_live(2, EDITED)
    for path in (p.cli.board, p.cli.state / "projection.sqlite", p.kb):
        with closing(sqlite3.connect(path)) as db:  # closed cleanly, no sidecars
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    sealed = [p.cli.state, *p.cli.state.rglob("*"), p.kb]
    modes = {q: stat.S_IMODE(q.lstat().st_mode) for q in sealed}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)
    try:
        assert p.browse() and note not in p.browse()
        assert note not in p.searched() and note not in p.mcp_searched()
        assert p.menu() == 1
    finally:
        for item, mode in modes.items():
            item.chmod(mode)


# -- cost -----------------------------------------------------------------------------------
SETTINGS = (
    "Pin the scheduler worker count in src/scheduler.py to four threads for batch jobs.",
    "Store the invoice exports from src/invoices.py under the shared finance folder.",
    "Compress every log archive written by src/logs.py with zstd before upload.",
    "Retry the webhook delivery in src/webhooks.py three times with exponential backoff.",
    "Validate uploaded spreadsheets in src/uploads.py against the column schema first.",
    "Cache the currency rates in src/rates.py for fifteen minutes between refreshes.",
    "Send the weekly digest from src/digest.py only to subscribed team members.",
    "Lock the migration runner in src/migrate.py while another deploy is running.",
)


def test_one_sync_and_one_reader_prove_a_held_chat_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Many notes, one long chat cited by most of them, a few holds: one proof per request."""
    chat: Turns = []
    for k, text in enumerate(SETTINGS):
        chat += [("user", text), ("assistant", f"Setting {k} is recorded.")]
    chat += [("user", SETTINGS[0]), ("assistant", "Done.")]  # turn 16 repeats turn 0

    def answer(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not any(r["text"] in SETTINGS for r in unit["turns"]):
            return _note(unit)
        episode = {"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                   "intent": "record the module settings", "outcome": "unknown"}
        first: dict[str, int] = {}
        for row in unit["turns"]:
            if row["text"] in SETTINGS:
                first.setdefault(str(row["text"]), int(row["turn"]))
        return [episode], [_candidate(text, turn) for text, turn in first.items()]

    more = [[("user", f"Rename the report heading in src/report{n}.py to Totals {n}."),
             ("assistant", "Noted.")] for n in range(6)]
    p = _profile(tmp_path, monkeypatch, chat, answer, more=more)
    cited = {a for a, c in p.notes().items() if c == p.chat}
    assert len(cited) == len(SETTINGS) and len(p.notes(p.key)) == len(SETTINGS) + 1 + 6
    (first,) = [a for a in cited if p.cli.query(  # the note citing turn 0
        "SELECT 1 FROM artifact_evidence WHERE artifact_id = ? AND span_ref LIKE ?",
        (a, f"{p.chat}:0-0#%"))]
    p.withdraw(16)  # the repeat of turn 0
    p.withdraw(5)  # an assistant reply nothing cites
    proofs: list[str] = []
    loads: list[int] = []
    real_prove, real_load = wr.prove, SuppressionIndex.load

    def prove(*args: Any, **kwargs: Any) -> wr.Repeats:
        proofs.append(str(args[2]))
        return real_prove(*args, **kwargs)

    def load(conn: sqlite3.Connection) -> SuppressionIndex:
        loads.append(1)
        return real_load(conn)

    monkeypatch.setattr(wr, "prove", prove)
    monkeypatch.setattr(guard_module, "prove", prove)
    monkeypatch.setattr(SuppressionIndex, "load", staticmethod(load))
    result = _sync(p)
    blocked = {i["artifact_id"] for i in result["items"] if i["outcome"] == "blocked"}
    assert blocked == {first} and first not in p.delivered()
    assert cited - {first} <= set(p.delivered())  # the other notes of the held chat went
    assert proofs == [p.chat] and loads == [1]  # once per sync, not once per note
    proofs.clear()
    loads.clear()
    listed = p.browse()
    assert len(listed) == 10 and first not in listed
    assert proofs == [p.chat] and loads == [1]  # once per reader request
