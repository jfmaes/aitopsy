"""A withdrawal committed while ``sync`` runs reaches every write it has not yet claimed.

Generated Claude Code sessions through the real CLI (a deterministic pull worker quoting each
unit's first typed turn) and disposable destinations: the local SQLite sink (its calls
recorded) or an in-memory, thread-safe sink double. In the chat under test a typed setting is
answered by the assistant and then typed again; its note cites the first copy. While a sync
runs, another connection withdraws the later copy -- with ``aitopsy suppress`` or the
production ``record_evidence`` write -- before the note's delivery is prepared, after its route
check or after its delivery review. The note is held (``grounding.suppressed``, ``repeat``):
nothing is claimed, sent or receipted for it, and its neighbours are delivered. Withdrawing
the assistant reply instead, which nothing cites, holds nothing.

Also: a decision's citation and a note suppressed by id during sync, a withdrawal committed
before and during the repeat proof, a rolled-back and a removed withdrawal, a changed live
copy, a changed and a replaced projection, a replaced board, a stale read snapshot, the
parallel drain, ``sync --retry``, ``deliver_one``, one unrelated commit, a store that keeps or
stops changing, background churn, retractions under churn, the claim boundary and the cost of a
long batch.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli, write_claude

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import connect, immediate, utc_now_iso
from aitopsy.board.outbox import decision_artifact_id
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.config import AitopsyConfig, load_config
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import BoardBusyError
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.paths import AppPaths
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.sinks import sync_engine
from aitopsy.sinks.registry import delivery_key_for, document_hash
from aitopsy.sinks.sqlite_kb import SqliteKbSink

SETTING = ("Set the database connection pool timeout in src/cache.py to 30 seconds before "
           "retrying failed requests during staging deployments.")
REPLY = "I will check the pool configuration for this component."
LATER = "The query in src/cache.py is failing intermittently after a cold schema restart."
EXPORT = ("Keep the nightly export in src/export.py limited to one archive per day for the "
          "audit team.")
EDITED = "Rotate the audit archive in src/archive.py every Sunday before the weekly backup."
EXTRA = "Rename the report heading in src/report{n}.py to Totals {n} for the monthly summary."
HELD = {"rule": "grounding.suppressed", "withdrawal": "repeat"}
UNSETTLED = {"reason": "store_changed", "views": sync_engine.VIEW_ATTEMPTS}
POINTS = ("_prepare_delivery", "check_route", "review_artifact")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _note(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One episode over the unit and one note quoting its first typed turn."""
    row = next(r for r in unit["turns"] if r["turn"] == unit["turn_start"])
    text, turn = str(row["text"]), int(row["turn"])
    anchors = [w.strip(".,") for w in text.split() if w.startswith("src/")]
    episode = {"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
               "intent": "record the module setting", "outcome": "unknown"}
    return [episode], [{"kind": "knowledge_doc", "claim": text, "quote": text,
                        "quote_turn": turn, "anchors": anchors, "bucket": "general_dev"}]


def _drain_queue(cli: Cli) -> None:
    for packs in range(80):
        lease = cli("work", "claim", "--worker", "claim-boundary-worker")["lease"]
        if not lease:
            return
        replies = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            episodes, candidates = _note(unit)
            replies.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": episodes, "candidates": candidates})
        path = cli.root / f"answer-{packs}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": replies}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(path))["accepted"]
    raise AssertionError("the pull queue never drained")


@dataclass
class Profile:
    cli: Cli
    chat: str  # the chat whose third turn repeats its first
    note: str  # the note citing that chat's first turn
    neighbour: str  # an unrelated note of the same project
    others: frozenset[str]  # every note but ``note``

    @property
    def paths(self) -> AppPaths:
        return AppPaths(self.cli.state, self.cli.root / "config.toml", self.cli.root / "cache")

    def config(self, slots: int = 1) -> AitopsyConfig:
        config = load_config(self.paths.config_file)
        return dataclasses.replace(
            config, inference=dataclasses.replace(config.inference, standard_slots=slots))

    def delivered(self) -> set[str]:
        kb = self.cli.root / "knowledge.sqlite"
        if not kb.exists():
            return set()
        with closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as db:
            return {str(r[0]) for r in db.execute("SELECT artifact_id FROM documents")}

    def outbox_id(self, artifact: str) -> int:
        (row,) = self.cli.query("SELECT outbox_id FROM sink_outbox WHERE artifact_id = ? "
                                "AND op = 'UPSERT'", (artifact,))
        return int(row[0])

    def sink_id(self) -> str:
        (row,) = self.cli.query("SELECT DISTINCT sink_id FROM sink_outbox")
        return str(row[0])

    def key(self, artifact: str) -> str:
        (row,) = self.cli.query("SELECT sink_id, route_id FROM sink_outbox WHERE "
                                "artifact_id = ? AND op = 'UPSERT'", (artifact,))
        return delivery_key_for(str(row[0]), artifact, row[1])

    def conv_of(self, artifact: str) -> str:
        (row,) = self.cli.query("SELECT MIN(span_ref) FROM artifact_evidence "
                                "WHERE artifact_id = ?", (artifact,))
        return SpanRef.parse(str(row[0])).conv_id

    def rows(self, artifact: str) -> list[tuple[str, int, int]]:
        """``(state, attempts, receipts)`` of every UPSERT of ``artifact``."""
        return [(str(r[0]), int(r[1]), int(r[2])) for r in self.cli.query(
            "SELECT o.state, o.attempts, COUNT(r.receipt_id) FROM sink_outbox o LEFT JOIN "
            "sink_receipts r USING (outbox_id) WHERE o.artifact_id = ? AND o.op = 'UPSERT' "
            "GROUP BY o.outbox_id ORDER BY o.outbox_id", (artifact,))]

    def in_flight(self) -> int:
        return int(self.cli.query(
            "SELECT COUNT(*) FROM sink_outbox WHERE state = 'IN_FLIGHT'")[0][0])


def _sid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, follow: str = SETTING,
             extra: int = 0) -> Profile:
    """The chat, an unrelated note of its project, its words in another project, extras."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, marsh, lagoon = root / "home", root / "work" / "marsh", root / "work" / "lagoon"
    write_claude(home, _sid(1), marsh, [("user", SETTING), ("assistant", REPLY),
                                        ("user", follow)], day=1)
    write_claude(home, _sid(2), marsh, [("user", EXPORT), ("assistant", "Noted.")], day=2)
    write_claude(home, _sid(3), lagoon, [("user", SETTING), ("assistant", "Noted.")], day=3)
    for n in range(extra):
        write_claude(home, _sid(4 + n), marsh, [("user", EXTRA.format(n=n)),
                                                ("assistant", "Noted.")], day=4)
    run = str(cli("plan-run", "--root", str(home))["plan_id"])
    _drain_queue(cli)
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    (chat,) = {str(r[0]) for r in cli.query(
        "SELECT conv_id FROM events WHERE turn_index = 1 AND text_hash = ?", (_sha(REPLY),))}
    (export,) = {str(r[0]) for r in cli.query(
        "SELECT conv_id FROM events WHERE turn_index = 0 AND text_hash = ?", (_sha(EXPORT),))}
    notes = {str(r[0]): SpanRef.parse(str(r[1])) for r in cli.query(
        "SELECT a.artifact_id, MIN(e.span_ref) FROM artifacts a JOIN artifact_evidence e "
        "USING (artifact_id) WHERE a.kind = 'knowledge_doc' GROUP BY a.artifact_id")}
    (note,) = [a for a, ref in notes.items() if ref.conv_id == chat]
    (neighbour,) = [a for a, ref in notes.items() if ref.conv_id == export]
    assert notes[note].turn_start == 0 and len(notes) == 3 + extra
    assert {str(r[0]) for r in cli.query("SELECT state FROM sink_outbox")} == {"PENDING"}
    return Profile(cli, chat, note, neighbour, frozenset(notes) - {note})


# -- what another connection does while the sync runs ----------------------------------------
def _withdraw(p: Profile, turn: int, conv: str | None = None) -> None:
    """The production write behind ``aitopsy suppress --evidence``, on its own connection."""
    with closing(connect(p.cli.board)) as db, immediate(db):
        assert sup.record_evidence(db, conv or p.chat, turn, turn, reason="TIER0_COMPLIANCE")


def _suppress(p: Profile, turn: int) -> None:
    p.cli("suppress", "--evidence", f"{p.chat}:{turn}-{turn}", "--reason", "TIER0_COMPLIANCE")


WITHDRAW: dict[str, Callable[[Profile, int], None]] = {"record": _withdraw, "cli": _suppress}


def _churn(p: Profile) -> None:
    """One commit that no delivery review reads: the clock of a queued row."""
    with closing(connect(p.cli.board)) as db, immediate(db):
        db.execute("UPDATE sink_outbox SET updated_at = ? WHERE outbox_id = "
                   "(SELECT MIN(outbox_id) FROM sink_outbox)", (utc_now_iso(),))


def _edit_live(p: Profile, turn: int, text: str) -> None:
    """What a later import leaves: the live turn holds other text (board and projection)."""
    ref = SpanRef.from_text(p.chat, turn, turn, text, 0, len(text)).format()
    with closing(connect(p.cli.board)) as db, immediate(db):
        db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = ?",
                   (_sha(text), p.chat, turn))
    with closing(connect(p.cli.state / "projection.sqlite")) as proj, immediate(proj):
        proj.execute("UPDATE projection_turns SET text = ?, span_ref = ? WHERE conv_id = ? "
                     "AND turn_index = ?", (text, ref, p.chat, turn))


def _touch_projection(p: Profile) -> None:
    """An outside writer commits to the projection (nothing any review reads)."""
    with closing(sqlite3.connect(p.cli.state / "projection.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS outside_writer (n INTEGER)")
        db.execute("INSERT INTO outside_writer VALUES (1)")
        db.commit()


def _replace_projection(p: Profile) -> None:
    """A restore: an identical copy is renamed over the projection the sync has open."""
    path = p.cli.state / "projection.sqlite"
    copy = path.with_name("restored-projection.sqlite")
    with closing(sqlite3.connect(path)) as src, closing(sqlite3.connect(copy)) as dst:
        src.backup(dst)
    for suffix in ("-wal", "-shm"):  # the restored file never inherits the old sidecars
        with suppress(FileNotFoundError):
            os.unlink(f"{path}{suffix}")
    os.replace(copy, path)


# -- hooks around the real control points -------------------------------------------------------
def _hook(monkeypatch: pytest.MonkeyPatch, name: str, action: Callable[[], None], *,
          before: bool = False, when: Callable[..., bool] | None = None,
          times: int | None = 1) -> list[int]:
    """Run ``action`` around the real ``sync_engine.<name>`` (at most ``times`` times)."""
    real = getattr(sync_engine, name)
    done: list[int] = []

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        due = (times is None or len(done) < times) and (when is None or when(*args, **kwargs))
        if due and before:
            action()
            done.append(1)
        out = real(*args, **kwargs)
        if due and not before:
            action()
            done.append(1)
        return out

    monkeypatch.setattr(sync_engine, name, wrapped)
    return done


def _about(p: Profile, point: str, artifact: str | None = None) -> Callable[..., bool]:
    """The call of ``point`` that handles ``artifact`` (default: the note)."""
    target = artifact or p.note
    if point == "_prepare_delivery":
        oid = p.outbox_id(target)
        return lambda *a, **k: a[3] == oid
    if point == "check_route":
        return lambda *a, **k: a[1].get("artifact_id") == target
    return lambda *a, **k: a[2] == target


def _watch_sqlite(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every call the local SQLite destination receives: ``(operation, delivery key)``."""
    calls: list[tuple[str, str]] = []
    real = {n: getattr(SqliteKbSink, n) for n in ("upsert", "retract", "lookup", "verify")}

    def upsert(self: SqliteKbSink, delivery_key: str, document: dict[str, Any]) -> Any:
        calls.append(("upsert", delivery_key))
        return real["upsert"](self, delivery_key, document)

    def retract(self: SqliteKbSink, delivery_key: str) -> Any:
        calls.append(("retract", delivery_key))
        return real["retract"](self, delivery_key)

    def lookup(self: SqliteKbSink, delivery_key: str) -> Any:
        calls.append(("lookup", delivery_key))
        return real["lookup"](self, delivery_key)

    def verify(self: SqliteKbSink, delivery_keys: Any) -> Any:
        keys = list(delivery_keys)
        calls.extend(("verify", key) for key in keys)
        return real["verify"](self, keys)

    for name, method in (("upsert", upsert), ("retract", retract), ("lookup", lookup),
                         ("verify", verify)):
        monkeypatch.setattr(SqliteKbSink, name, method)
    return calls


def _count(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Suppression index loads and repeat proofs (by conversation) from now on."""
    seen: dict[str, list[str]] = {"loads": [], "proofs": []}
    real_load, real_prove = SuppressionIndex.load, wr.prove

    def load(conn: sqlite3.Connection) -> SuppressionIndex:
        seen["loads"].append("load")
        return real_load(conn)

    def prove(board: Any, proj: Any, conv_id: str, *rest: Any) -> wr.Repeats:
        seen["proofs"].append(str(conv_id))
        return real_prove(board, proj, conv_id, *rest)

    monkeypatch.setattr(SuppressionIndex, "load", staticmethod(load))
    monkeypatch.setattr(wr, "prove", prove)
    return seen


class _Double:
    """A thread-safe in-memory destination that records every call it receives."""

    capabilities = SinkCapabilities(upsert=True, retract=True, readback=True,
                                    lanes=(PrivacyLane.LOCAL_ONLY,))
    thread_safe_http = True

    def __init__(self, sink_id: str) -> None:
        self.sink_id = sink_id
        self.docs: dict[str, str] = {}
        self.calls: list[tuple[str, str, bool]] = []  # (operation, key, on a worker thread)
        self._lock = threading.Lock()

    def _seen(self, op: str, key: str) -> None:
        with self._lock:
            self.calls.append((op, key, threading.current_thread() is not threading.main_thread()))

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        self._seen("upsert", delivery_key)
        with self._lock:
            self.docs[delivery_key] = document_hash(document)
            chash = self.docs[delivery_key]
        return SinkReceipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED,
                           f"mem-{delivery_key[:8]}", chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        self._seen("retract", delivery_key)
        with self._lock:
            self.docs.pop(delivery_key, None)
        return SinkReceipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED)

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        self._seen("lookup", delivery_key)
        with self._lock:
            chash = self.docs.get(delivery_key)
        return LookupMatch(delivery_key, f"mem-{delivery_key[:8]}", chash) if chash else None

    def verify(self, delivery_keys: Any) -> VerifyResult:
        keys = list(delivery_keys)
        for key in keys:
            self._seen("verify", key)
        with self._lock:
            missing = tuple(k for k in keys if k not in self.docs)
        return VerifyResult(self.sink_id, not missing, len(keys), missing)

    def touched(self, key: str) -> list[str]:
        return [op for op, k, _ in self.calls if k == key]


def _item(result: dict[str, Any], artifact: str, op: str = "UPSERT") -> dict[str, Any]:
    (found,) = [i for i in result["items"] if i["artifact_id"] == artifact and i["op"] == op]
    return found


def _assert_held(p: Profile, result: dict[str, Any], details: dict[str, Any] = HELD) -> None:
    item = _item(result, p.note)
    assert item["outcome"] == "blocked" and item["error"]["details"] == details
    assert p.note not in p.delivered() and p.in_flight() == 0


# -- the claim sees a withdrawal committed after the review began --------------------------------
@pytest.mark.parametrize("how", ["cli", "record"])
@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize(("turn", "held"), [(2, True), (1, False)], ids=["repeat", "reply"])
def test_a_withdrawal_committed_during_sync_reaches_the_unclaimed_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, point: str, turn: int,
    held: bool,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    calls = _watch_sqlite(monkeypatch)
    done = _hook(monkeypatch, point, lambda: WITHDRAW[how](p, turn),
                 before=point == "_prepare_delivery", when=_about(p, point))
    result = p.cli("sync")
    assert done == [1]
    assert p.others <= p.delivered() and p.in_flight() == 0  # neighbours are never held
    if not held:  # the reply: nothing cites it, nothing repeats it
        assert _item(result, p.note)["outcome"] == "committed" and p.note in p.delivered()
        assert result["ok"] and result["blocked"] == 0
        return
    _assert_held(p, result)
    assert not result["ok"] and result["blocked"] == 1
    assert p.rows(p.note) == [("PENDING", 0, 0)]  # never claimed, nothing receipted
    key = p.key(p.note)
    assert all(k != key for _, k in calls) and any(op == "upsert" for op, _ in calls)
    _assert_held(p, p.cli("sync"))  # a later pass holds it as well


@pytest.mark.parametrize("how", ["decision", "ids"])
def test_a_citation_or_note_suppressed_during_sync_is_never_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str,
) -> None:
    p = _profile(tmp_path, monkeypatch, follow=LATER)

    def suppressed() -> None:
        if how == "ids":
            p.cli("suppress", "--ids", p.note, "--reason", "OPERATOR_RETRACT")
            return
        (row,) = [r for r in p.cli.query(
            "SELECT decision_id, project_key, status, span_refs_json FROM decision_records")
            if decision_artifact_id(str(r[1]), str(r[0])) == p.note]
        refs = json.loads(row[3] or "[]")
        with closing(connect(p.cli.board)) as db, immediate(db):
            assert sup.record_target(db, project_key=str(row[1]), target_kind="decision",
                                     target_id=str(row[0]), reason="OPERATOR_RETRACT",
                                     prior_status=str(row[2]),
                                     evidence_digest=sup.evidence_digest(refs))

    calls = _watch_sqlite(monkeypatch)
    _hook(monkeypatch, "review_artifact", suppressed, when=_about(p, "review_artifact"))
    result = p.cli("sync")
    rule = "grounding.suppressed" if how == "decision" else "grounding.retracted"
    _assert_held(p, result, {"rule": rule})
    assert p.others <= p.delivered() and all(k != p.key(p.note) for _, k in calls)
    assert [r[1:] for r in p.rows(p.note)] == [(0, 0)]  # never attempted, nothing receipted


@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
def test_a_withdrawal_committed_around_the_repeat_proof_reaches_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: bool,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    _withdraw(p, 1)  # the reply, which nothing cites: the chat needs a proof from the start
    proven: list[str] = []
    real = wr.prove

    def prove(board: Any, proj: Any, conv_id: str, *rest: Any) -> wr.Repeats:
        if before and not proven:
            _withdraw(p, 2)  # lands after the view was read, before its proof reads
        found = real(board, proj, conv_id, *rest)
        proven.append(str(conv_id))
        if not before and len(proven) == 1:
            _withdraw(p, 2)  # lands after the proof, before the claim
        return found

    monkeypatch.setattr(wr, "prove", prove)
    result = p.cli("sync")
    assert proven == [p.chat, p.chat]  # one proof per view: the stale one and a fresh one
    _assert_held(p, result)
    assert p.others <= p.delivered() and p.rows(p.note) == [("PENDING", 0, 0)]


# -- rollback, removal and changed sources ---------------------------------------------------
def test_a_rolled_back_withdrawal_holds_nothing_and_reads_no_fresh_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    seen = _count(monkeypatch)

    def rolled_back() -> None:
        db = connect(p.cli.board)
        try:
            db.execute("BEGIN IMMEDIATE")
            assert sup.record_evidence(db, p.chat, 2, 2, reason="TIER0_COMPLIANCE")
            db.execute("ROLLBACK")
        finally:
            db.close()

    _hook(monkeypatch, "review_artifact", rolled_back, when=_about(p, "review_artifact"))
    result = p.cli("sync")
    assert result["ok"] and {p.note, *p.others} <= p.delivered()
    assert seen["loads"] == ["load"]  # nothing was committed: the first view stayed current


def test_a_withdrawal_removed_during_sync_no_longer_holds_the_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    _withdraw(p, 2)

    def removed() -> None:
        with closing(connect(p.cli.board)) as db, immediate(db):
            db.execute("DELETE FROM evidence_suppressions WHERE conv_id = ?", (p.chat,))

    _hook(monkeypatch, "review_artifact", removed, before=True,
          when=_about(p, "review_artifact"))
    result = p.cli("sync")
    # Held on the view read before the removal, judged again on the stores' state, sent.
    assert _item(result, p.note)["outcome"] == "committed" and result["ok"]
    assert {p.note, *p.others} <= p.delivered()


def test_a_withdrawal_and_an_edited_live_copy_during_sync_still_hold_the_pinned_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)

    def changed() -> None:
        _withdraw(p, 2)
        _edit_live(p, 2, EDITED)  # a later import: only the run's pin still repeats it

    _hook(monkeypatch, "check_route", changed, when=_about(p, "check_route"))
    _assert_held(p, p.cli("sync"))
    assert p.others <= p.delivered() and p.rows(p.note) == [("PENDING", 0, 0)]


@pytest.mark.parametrize("change", ["changed", "replaced"])
def test_a_projection_changed_or_replaced_during_sync_is_read_again_before_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    if change == "replaced" and os.name != "posix":
        pytest.skip("renaming over an open file needs POSIX semantics")
    p = _profile(tmp_path, monkeypatch, follow=LATER)
    _withdraw(p, 1)  # so the chat's proof reads the projection
    seen = _count(monkeypatch)
    action = _replace_projection if change == "replaced" else _touch_projection
    _hook(monkeypatch, "review_artifact", lambda: action(p), when=_about(p, "review_artifact"))
    result = p.cli("sync")
    assert result["ok"] and {p.note, *p.others} <= p.delivered()
    assert seen["loads"] == ["load", "load"]  # one fresh view, after the outside change
    assert seen["proofs"] == [p.chat, p.chat]  # proven again on the projection read anew


@pytest.mark.skipif(os.name != "posix", reason="renaming over an open file needs POSIX semantics")
def test_a_board_replaced_under_the_sync_connection_is_never_claimed_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, follow=LATER)
    double, key = _Double(p.sink_id()), p.key(p.note)

    def replaced() -> None:
        copy = p.cli.board.with_name("restored-board.sqlite")
        with closing(sqlite3.connect(p.cli.board)) as src, closing(sqlite3.connect(copy)) as dst:
            src.backup(dst)
        os.replace(copy, p.cli.board)

    _hook(monkeypatch, "review_artifact", replaced, when=_about(p, "review_artifact"))
    with closing(connect(p.cli.board)) as conn:
        result = sync_engine.sync_outbox(conn, p.paths, p.config(), sinks=[double])
    item = _item(result, p.note)
    assert item["outcome"] == "blocked" and item["error"]["code"] == "board_busy"
    assert item["error"]["details"] == UNSETTLED and not result["ok"]
    assert double.touched(key) == []  # this connection's file is no longer the board


def test_a_stale_read_snapshot_of_the_sync_connection_can_never_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    double = _Double(p.sink_id())
    with closing(connect(p.cli.board)) as conn:
        pending = conn.execute("SELECT outbox_id FROM sink_outbox ORDER BY outbox_id")
        assert pending.fetchone() is not None  # an unfinished read pins this snapshot
        _withdraw(p, 2)  # committed by another connection after that snapshot
        with pytest.raises(BoardBusyError):
            sync_engine.sync_outbox(conn, p.paths, p.config(), sinks=[double])
        assert double.calls == [] and p.in_flight() == 0  # SQLite refused the first claim
        pending.close()
        result = sync_engine.sync_outbox(conn, p.paths, p.config(), sinks=[double])
    item = _item(result, p.note)
    assert item["outcome"] == "blocked" and item["error"]["details"] == HELD
    assert double.touched(p.key(p.note)) == []
    assert all(double.touched(p.key(a)).count("upsert") == 1 for a in p.others)


# -- parallel, retry and standalone paths -----------------------------------------------------
def test_the_parallel_drain_never_calls_the_sink_for_a_note_withdrawn_after_its_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, extra=6)
    double = _Double(p.sink_id())
    _hook(monkeypatch, "review_artifact", lambda: _withdraw(p, 2),
          when=_about(p, "review_artifact"))
    with closing(connect(p.cli.board)) as conn:
        result = sync_engine.sync_outbox(conn, p.paths, p.config(slots=4), sinks=[double])
    item = _item(result, p.note)
    assert item["outcome"] == "blocked" and item["error"]["details"] == HELD
    assert double.touched(p.key(p.note)) == []  # not even a lookup or a verify
    assert all(double.touched(p.key(a)).count("upsert") == 1 for a in p.others)
    assert any(worker for _, _, worker in double.calls)  # remote writes ran on workers
    assert p.in_flight() == 0 and p.rows(p.note) == [("PENDING", 0, 0)]


def test_a_retry_holds_a_withdrawal_committed_after_its_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    real_op = sync_engine._remote_op

    def outage(route: Any, key: str, env: dict[str, Any], upsert: bool) -> tuple[str, Any]:
        if env.get("artifact_id") == p.note:
            return "exc", OSError("synthetic transport outage")
        return real_op(route, key, env, upsert)

    with monkeypatch.context() as m:
        m.setattr(sync_engine, "_remote_op", outage)
        assert _item(p.cli("sync"), p.note)["outcome"] == "failed"
    assert p.rows(p.note) == [("FAILED_RETRYABLE", 1, 0)]
    calls = _watch_sqlite(monkeypatch)
    _hook(monkeypatch, "review_artifact", lambda: _withdraw(p, 2),
          when=_about(p, "review_artifact"))
    _assert_held(p, p.cli("sync", "--retry"))
    assert all(k != p.key(p.note) for _, k in calls)
    assert p.rows(p.note) == [("FAILED_RETRYABLE", 1, 0)]  # not claimed again


def test_a_single_delivery_is_judged_again_on_its_own_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    double = _Double(p.sink_id())
    elsewhere = next(iter(p.others - {p.neighbour}))
    with closing(connect(p.cli.board)) as conn:
        stale = SuppressionIndex.load(conn)  # a caller's index, read before the withdrawal
        _withdraw(p, 2)
        held = sync_engine.deliver_one(conn, p.paths, p.config(), double,
                                       p.outbox_id(p.note), suppressed=stale)
        assert held["outcome"] == "blocked" and held["error"]["details"] == HELD
        conv = p.conv_of(p.neighbour)  # its own cited turn, withdrawn after its review
        _hook(monkeypatch, "review_artifact", lambda: _withdraw(p, 0, conv),
              when=_about(p, "review_artifact", p.neighbour))
        late = sync_engine.deliver_one(conn, p.paths, p.config(), double,
                                       p.outbox_id(p.neighbour))
        assert late["outcome"] == "blocked"
        assert late["error"]["details"] == {"rule": "grounding.suppressed"}
        sent = sync_engine.deliver_one(conn, p.paths, p.config(), double, p.outbox_id(elsewhere))
        assert sent["outcome"] == "committed"
    assert double.touched(p.key(p.note)) == [] and double.touched(p.key(p.neighbour)) == []
    assert p.rows(p.note) == p.rows(p.neighbour) == [("PENDING", 0, 0)]


# -- a changing store: one commit, churn, settling, retractions, the boundary -------------------
def test_one_unrelated_commit_costs_one_fresh_view_for_the_rest_of_the_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, extra=4)
    seen = _count(monkeypatch)
    _hook(monkeypatch, "review_artifact", lambda: _churn(p), when=_about(p, "review_artifact"))
    result = p.cli("sync")
    assert result["ok"] and {p.note, *p.others} <= p.delivered()
    assert seen["loads"] == ["load", "load"] and seen["proofs"] == []


def test_a_store_that_keeps_changing_refuses_unclaimed_and_a_quiet_sync_delivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    _withdraw(p, 2)
    calls = _watch_sqlite(monkeypatch)
    with monkeypatch.context() as m:
        _hook(m, "check_route", lambda: _churn(p), times=None)  # every route check commits
        busy = p.cli("sync")
    for other in p.others:
        item = _item(busy, other)
        assert item["outcome"] == "blocked" and item["error"]["code"] == "board_busy"
        assert item["error"]["details"] == UNSETTLED
        assert p.rows(other) == [("PENDING", 0, 0)]  # refused before any claim
    _assert_held(p, busy)  # its own hold, judged on every view: never sent either
    assert not busy["ok"] and calls == [] and not p.delivered()
    quiet = p.cli("sync")
    assert p.others <= p.delivered()
    _assert_held(p, quiet)


def test_a_store_that_settles_lets_the_same_sync_deliver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    _withdraw(p, 2)
    seen = _count(monkeypatch)
    _hook(monkeypatch, "check_route", lambda: _churn(p), times=sync_engine.VIEW_ATTEMPTS - 1)
    result = p.cli("sync")
    assert p.others <= p.delivered()
    _assert_held(p, result)
    assert len(seen["loads"]) == sync_engine.VIEW_ATTEMPTS  # one fresh view per change


def test_background_churn_never_lets_the_withdrawn_note_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, extra=6)
    calls = _watch_sqlite(monkeypatch)
    stop, commits = threading.Event(), []

    def writer() -> None:
        with closing(connect(p.cli.board)) as db:
            while not stop.is_set():
                with immediate(db):
                    db.execute("UPDATE sink_outbox SET updated_at = ? WHERE outbox_id = "
                               "(SELECT MAX(outbox_id) FROM sink_outbox)", (utc_now_iso(),))
                commits.append(1)
                time.sleep(0.002)

    _hook(monkeypatch, "review_artifact", lambda: _withdraw(p, 2),
          when=_about(p, "review_artifact"))
    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        result = p.cli("sync")
    finally:
        stop.set()
        thread.join(timeout=60)
    assert commits and not thread.is_alive()
    assert _item(result, p.note)["outcome"] == "blocked"
    assert all(k != p.key(p.note) for _, k in calls) and p.note not in p.delivered()
    for other in p.others:
        item = _item(result, other)
        assert item["outcome"] in ("committed", "blocked"), item
        if item["outcome"] == "blocked":  # visibly refused, untouched for the next sync
            assert item["error"]["details"] == UNSETTLED
            assert p.rows(other) == [("PENDING", 0, 0)]
    assert p.in_flight() == 0
    p.cli("sync")  # once the store is quiet, every healthy note goes
    assert p.others <= p.delivered() and p.note not in p.delivered()


def test_retractions_are_never_held_by_a_changing_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch)
    assert p.cli("sync")["ok"] and p.neighbour in p.delivered()
    p.cli("suppress", "--ids", p.neighbour, "--reason", "OPERATOR_RETRACT")  # queues a retract
    _hook(monkeypatch, "_prepare_delivery", lambda: _churn(p), before=True, times=None)
    result = p.cli("sync")
    assert _item(result, p.neighbour, "RETRACT")["outcome"] == "retracted"
    assert p.neighbour not in p.delivered() and p.in_flight() == 0


def test_a_withdrawal_committed_after_the_claim_does_not_recall_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The boundary is the committed claim: a later withdrawal recalls nothing in flight."""
    p = _profile(tmp_path, monkeypatch)
    real_op = sync_engine._remote_op

    def during(route: Any, key: str, env: dict[str, Any], upsert: bool) -> tuple[str, Any]:
        if env.get("artifact_id") == p.note:
            _withdraw(p, 2)  # after the claim committed, before the remote write
        return real_op(route, key, env, upsert)

    monkeypatch.setattr(sync_engine, "_remote_op", during)
    result = p.cli("sync")
    assert _item(result, p.note)["outcome"] == "committed" and p.note in p.delivered()
    later = p.cli("sync")  # committed work is never sent again
    assert all(i["artifact_id"] != p.note for i in later["items"])


# -- cost ---------------------------------------------------------------------------------------
def test_a_long_batch_reads_a_view_per_outside_commit_and_none_per_own_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _profile(tmp_path, monkeypatch, extra=16)
    _withdraw(p, 2)  # one held chat among many deliveries
    seen = _count(monkeypatch)
    views: list[int] = []
    checks: list[bool] = []
    real_read, real_current = sync_engine._View.read, sync_engine._View.current

    def read(self: Any, *args: Any) -> None:
        views.append(1)
        real_read(self, *args)

    def current(self: Any) -> bool:
        checks.append(real_current(self))
        return checks[-1]

    monkeypatch.setattr(sync_engine._View, "read", read)
    monkeypatch.setattr(sync_engine._View, "current", current)
    middle = sorted(p.others - {p.neighbour})[len(p.others) // 2]
    _hook(monkeypatch, "check_route", lambda: _churn(p), when=_about(p, "check_route", middle))
    result = p.cli("sync")
    sent = [i for i in result["items"] if i["outcome"] == "committed"]
    assert len(sent) == len(p.others) == 18 and p.note not in p.delivered()
    # 18 claims and 18 receipts on the sync's own connection read no view; the one outside
    # commit costs one, the held chat is proven once, and each claim costs one stamp check.
    assert seen["loads"] == ["load", "load"] and len(views) == 2
    assert seen["proofs"] == [p.chat]
    assert checks.count(False) == 1 and len(checks) == len(sent) + 2  # + refused + the hold
