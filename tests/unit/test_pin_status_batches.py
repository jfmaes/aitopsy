"""Frozen tool status in evidence pins and bounded pin batches (generated data only).

A pin freezes, per tool turn, exactly the allowlisted typed status the run saw (an integer
exit code with ``0`` kept, the status flags, the fixed status category and bounded call
ids) plus a by-reference pointer to the one unambiguous call turn of a result. Commands,
paths and every other adapter key stay out. A later status change mints a new version and
never touches the old one; a version without tool status hashes exactly as before; status
is never borrowed from a source whose events moved on. Pins are written in bounded
transactions: content commits and is re-verified before the board references it, so an
interrupted or repeated run leaves at most an unreferenced version, never a dangling or
uncertified reference.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import open_board
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.projection import make_span_ref, open_projection

USER = ("human_typed", "Run the catalog tests in tests/test_catalog.py and report the result.")
CALL = ("tool_call", 'Bash({"command": "pytest tests/test_catalog.py"})')
FAIL = ("tool_result", "FAILED tests/test_catalog.py::test_title - ValueError: empty title")
PASS = ("tool_result", "17 passed in 1.24s")
SAID = ("assistant", "The catalog tests pass now.")
LEAKY = {"command": "pytest tests/test_catalog.py", "path": "/home/someone/private/notes.md",
         "tool": "Bash", "stdout": "secret output", "script": "rm -rf build", "uid": 1000}


@pytest.fixture()
def dbs(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, sqlite3.Connection]]:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    proj = open_projection(tmp_path / "state" / "projection.sqlite")
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'claude_code', 'r', 'dir', 'READY', 'now')")
    yield conn, proj
    proj.close()
    conn.close()


def _ingest(conn: sqlite3.Connection, proj: sqlite3.Connection, conv: str,
            turns: list[tuple[str, str]], rev: str, metas: dict[int, dict[str, Any]] | None = None,
            *, project_rev: str | None = None) -> None:
    """Rewrite one conversation's events (board) and live projection rows at ``rev``."""
    metas = metas or {}
    texts = {i: text for i, (_a, text) in enumerate(turns)}
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, "
                     "digest, created_at) VALUES (?, 'st', 'file_copy', 'p', 'd', 'now')", (rev,))
        conn.execute("INSERT OR IGNORE INTO conversations (conv_id, store_id, native_id, "
                     "turn_count) VALUES (?, 'st', ?, ?)", (conv, conv, len(turns)))
        conn.execute("UPDATE conversations SET snapshot_id = ?, turn_count = ?, "
                     "project_key = 'proj-a' WHERE conv_id = ?", (rev, len(turns), conv))
        conn.execute("DELETE FROM events WHERE conv_id = ?", (conv,))
        for i, (author, text) in enumerate(turns):
            conn.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
                "trust_tier, ts, text_hash, char_len, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"{conv}-e{i}", conv, i, author, "text", "TRUSTED_USER", f"2026-02-01T00:0{i}",
                 hashlib.sha256(text.encode()).hexdigest(), len(text),
                 json.dumps(metas.get(i, {}))))
    if project_rev is None:
        project_rev = rev
    with proj:
        proj.execute("DELETE FROM projection_turns WHERE conv_id = ?", (conv,))
        for i, (author, text) in enumerate(turns):
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"{conv}-e{i}", conv, i, author, make_span_ref(conv, texts, i).format(),
                 "proj-a", "local_only", project_rev, "policy.v1", text))


def _freeze(conn: sqlite3.Connection, run_id: str, convs: list[tuple[str, int, str]]) -> None:
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO runs (run_id, status, created_at) VALUES "
                     "(?, 'COMPLETED', ?)", (run_id, run_id))
        for conv, turns, rev in convs:
            conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                         "segment_count, updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, 1, 'n')",
                         (run_id, conv, turns))
            conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                         "turn_end, state, source_rev, updated_at) VALUES (?, ?, 0, 0, ?, "
                         "'MAPPED_SIGNAL', ?, 'n')", (run_id, conv, turns, rev))


def _pinned(proj: sqlite3.Connection, conn: sqlite3.Connection, run_id: str,
            conv: str) -> list[dict[str, Any]]:
    pin = ph.pin_row(conn, run_id, conv)[0]
    return [json.loads(r[0]) for r in proj.execute(
        "SELECT turn_json FROM projection_evidence_turns WHERE pin_hash = ? ORDER BY turn_index",
        (pin,))]


def _legacy_pin(conn: sqlite3.Connection, proj: sqlite3.Connection, conv: str) -> str:
    """The pin hash the pre-status algorithm computed (no ``meta`` key anywhere)."""
    rows = proj.execute(
        "SELECT event_id, turn_index, author_kind, message_kind, span_ref, project_id, "
        "privacy_lane, source_revision, policy_version, text FROM projection_turns "
        "WHERE conv_id = ? ORDER BY turn_index", (conv,)).fetchall()
    events = {str(e[0]): (e[1], e[2]) for e in conn.execute(
        "SELECT event_id, trust_tier, ts FROM events WHERE conv_id = ?", (conv,))}
    turns = []
    for r in rows:
        trust, ts = events.get(str(r[0]), (None, None))
        turns.append(ph.canonical_json({
            "author_kind": str(r[2]), "event_id": str(r[0]), "message_kind": str(r[3] or "text"),
            "span_ref": str(r[4]), "text": str(r[9]),
            "text_hash": hashlib.sha256(str(r[9]).encode()).hexdigest(), "trust_tier": trust,
            "ts": ts, "turn_index": int(r[1])}))
    header = ph.canonical_json({
        "conv_id": conv, "source_revision": str(rows[0][7]), "project_key": "proj-a",
        "privacy_lane": "local_only", "policy_version": "policy.v1", "turn_count": len(rows),
        "episodes": []})
    return ph.pin_hash_of(header, turns)


def test_tool_status_is_frozen_per_turn_without_disclosure(dbs) -> None:
    conn, proj = dbs
    metas = {1: {"tool_use_id": "toolu_01", **LEAKY},
             2: {"tool_use_id": "toolu_01", "exit_code": 0, "is_error": False,
                 "truncated": True, "tool_status": "done", **LEAKY},
             3: {"hidden": True, "exit_code": 9}}
    _ingest(conn, proj, "cv", [USER, CALL, PASS, SAID], "s1", metas)
    _freeze(conn, "r1", [("cv", 4, "s1")])
    assert ph.pin_run_evidence(conn, proj, "r1") == 1
    turns = _pinned(proj, conn, "r1", "cv")
    assert [t.get("meta") for t in turns] == [
        None, {"tool_use_id": "toolu_01"},
        {"call_turn": 1, "exit_code": 0, "is_error": False, "tool_status": "completed",
         "tool_use_id": "toolu_01", "truncated": True}, None]
    assert "meta" not in turns[0] and "meta" not in turns[3]  # only tool turns carry status
    stored = "".join(r[0] for r in proj.execute("SELECT turn_json FROM projection_evidence_turns"))
    for value in ("/home/someone", "secret output", "rm -rf", "uid", '"tool"', '"path"'):
        assert value not in stored
    status = ph.historical_status(conn, proj, "r1", "cv")
    assert dict(status[2]) == turns[2]["meta"] and set(status) == {1, 2}
    with pytest.raises(TypeError):
        status[2]["exit_code"] = 1  # type: ignore[index]  # the shared read is immutable


@pytest.mark.parametrize("metas", [{}, {1: {"command": "pytest"}, 2: {"stdout": "x"}}])
def test_a_version_without_tool_status_pins_exactly_as_before(dbs, metas) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, PASS], "s1", metas)
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    assert ph.pin_row(conn, "r1", "cv")[0] == _legacy_pin(conn, proj, "cv")


def test_a_status_change_without_a_text_change_keeps_history_immutable(dbs) -> None:
    conn, proj = dbs
    turns = [USER, CALL, PASS]
    _ingest(conn, proj, "cv", turns, "s1", {1: {"call_id": "c1"}, 2: {"call_id": "c1",
                                                                      "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    _ingest(conn, proj, "cv", turns, "s2", {1: {"call_id": "c1"}, 2: {"call_id": "c1",
                                                                      "exit_code": 0}})
    _freeze(conn, "r2", [("cv", 3, "s2")])
    _freeze(conn, "r3", [("cv", 3, "s2")])
    ph.pin_run_evidence(conn, proj, "r2")
    ph.pin_run_evidence(conn, proj, "r3")
    first, second, third = (ph.pin_row(conn, r, "cv")[0] for r in ("r1", "r2", "r3"))
    assert first != second == third  # changed status: new version; same output: same digest
    assert ph.historical_status(conn, proj, "r1", "cv")[2]["exit_code"] == 1
    assert ph.historical_status(conn, proj, "r2", "cv")[2]["exit_code"] == 0
    assert ph.verify_pin(proj, first) is not None


def test_status_is_never_borrowed_from_a_source_that_moved_on(dbs) -> None:
    conn, proj = dbs
    turns = [USER, CALL, FAIL]
    metas = {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1, "is_error": True}}
    # The board's events already hold another revision while the projection still holds s1.
    _ingest(conn, proj, "cv", turns, "s2", metas, project_rev="s1")
    _freeze(conn, "r1", [("cv", 3, "s1")])
    assert ph.pin_run_evidence(conn, proj, "r1") == 1
    assert all("meta" not in t for t in _pinned(proj, conn, "r1", "cv"))
    assert ph.historical_status(conn, proj, "r1", "cv") == {}  # unknown, never inferred
    assert ph.historical_status(conn, proj, "r9", "cv") is None  # unpinned


@pytest.mark.parametrize(("turns", "metas"), [
    ([USER, CALL, FAIL, PASS], {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1},
                                 3: {"call_id": "c1", "exit_code": 0}}),  # reused result id
    ([USER, CALL, CALL, PASS], {1: {"call_id": "c1"}, 2: {"call_id": "c1"},
                                 3: {"call_id": "c1", "exit_code": 0}}),  # reused call id
    ([USER, CALL, PASS], {1: {"call_id": "c1", "hidden": True},
                          2: {"call_id": "c1", "exit_code": 0}}),  # hidden call
    ([USER, PASS, CALL], {1: {"call_id": "c1", "exit_code": 0}, 2: {"call_id": "c1"}}),
])
def test_ambiguous_hidden_or_later_calls_are_never_referenced(dbs, turns, metas) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", turns, "s1", metas)
    _freeze(conn, "r1", [("cv", len(turns), "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    status = ph.historical_status(conn, proj, "r1", "cv")
    assert status and all(ph.CALL_TURN_KEY not in meta for meta in status.values())


@pytest.mark.parametrize(("value", "kept"), [
    (0, 0), (-1, -1), (2**31 - 1, 2**31 - 1), (2**31, None), (True, None), ("3", None),
    (1.0, None),
])
def test_exit_codes_are_exact_bounded_integers(dbs, value, kept) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, PASS], "s1",
            {2: {"exit_code": value, "is_error": "yes", "tool_call_id": "bad id with spaces"}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    status = ph.historical_status(conn, proj, "r1", "cv")
    assert dict(status.get(2, {})) == ({} if kept is None else {"exit_code": kept})


def test_a_tampered_or_partial_version_is_never_certified(dbs) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, FAIL], "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    built = ph.build_pin(conn, proj, "cv", expected_revision="s1")
    pin, header_json, turns, _header = built
    forged = json.loads(turns[2])
    forged["meta"]["exit_code"] = 0  # a pre-existing copy under the same hash, status edited
    with proj:
        proj.execute("INSERT INTO projection_evidence_versions VALUES (?, 'cv', ?)",
                     (pin, header_json))
        proj.execute("INSERT INTO projection_evidence_turns VALUES (?, 2, ?)",
                     (pin, ph.canonical_json(forged)))
    assert ph.pin_run_evidence(conn, proj, "r1") == 0
    assert ph.pin_row(conn, "r1", "cv") is None  # no reference to unverifiable content
    with proj:
        proj.execute("DELETE FROM projection_evidence_turns WHERE pin_hash = ?", (pin,))
        proj.execute("DELETE FROM projection_evidence_versions WHERE pin_hash = ?", (pin,))
    assert ph.pin_run_evidence(conn, proj, "r1") == 1
    tampered = _pinned(proj, conn, "r1", "cv")[2]
    tampered["meta"]["exit_code"] = 0
    with proj:
        proj.execute("UPDATE projection_evidence_turns SET turn_json = ? WHERE pin_hash = ? "
                     "AND turn_index = 2", (ph.canonical_json(tampered), pin))
    with pytest.raises(InvariantError):
        ph.historical_status(conn, proj, "r1", "cv")
    assert ph.verify_pin(proj, pin) is None


def _many(conn: sqlite3.Connection, proj: sqlite3.Connection, count: int, run_id: str) -> None:
    for i in range(count):
        _ingest(conn, proj, f"cv{i:04d}", [USER, CALL, FAIL if i % 2 else PASS], "s1",
                {1: {"tool_use_id": f"t{i}"}, 2: {"tool_use_id": f"t{i}", "exit_code": i % 2}})
    _freeze(conn, run_id, [(f"cv{i:04d}", 3, "s1") for i in range(count)])


def _commits(*conns: sqlite3.Connection) -> Counter[int]:
    seen: Counter[int] = Counter()
    for pos, conn in enumerate(conns):
        def observe(sql: str, pos: int = pos) -> None:
            if sql.strip().upper() in ("COMMIT", "END"):
                seen[pos] += 1
        conn.set_trace_callback(observe)
    return seen


def test_pins_are_written_in_bounded_batches_with_identical_digests(dbs, tmp_path) -> None:
    conn, proj = dbs
    _many(conn, proj, 150, "r1")
    seen = _commits(proj, conn)
    assert ph.pin_run_evidence(conn, proj, "r1") == 150
    assert seen == Counter({0: 3, 1: 3})  # 64 + 64 + 22 conversations, content then references
    assert not conn.in_transaction and not proj.in_transaction
    batched = {c: p for c, p in conn.execute("SELECT conv_id, pin_hash FROM run_evidence_pins")}
    with immediate(conn):
        conn.execute("DELETE FROM run_evidence_pins")
    with proj:
        proj.execute("DELETE FROM projection_evidence_turns")
        proj.execute("DELETE FROM projection_evidence_versions")
    seen.clear()
    assert ph.pin_run_evidence(conn, proj, "r1", batch_items=150, batch_bytes=4096) > 0
    assert seen[0] > 3  # the byte cap closes transactions earlier than the item cap
    assert dict(conn.execute("SELECT conv_id, pin_hash FROM run_evidence_pins")) == batched
    assert all(ph.verify_pin(proj, p) is not None for p in batched.values())


def test_an_interrupted_run_leaves_only_recoverable_versions(dbs) -> None:
    conn, proj = dbs
    _many(conn, proj, 70, "r1")
    with immediate(conn):
        conn.execute("CREATE TRIGGER crash BEFORE INSERT ON run_evidence_pins "
                     "BEGIN SELECT RAISE(ABORT, 'simulated crash'); END")
    with pytest.raises(sqlite3.IntegrityError):
        ph.pin_run_evidence(conn, proj, "r1")
    assert conn.execute("SELECT COUNT(*) FROM run_evidence_pins").fetchone()[0] == 0
    stored = proj.execute("SELECT COUNT(*) FROM projection_evidence_versions").fetchone()[0]
    assert stored == 64  # the first batch's content committed, unreferenced and intact
    assert not conn.in_transaction and not proj.in_transaction
    with immediate(conn):
        conn.execute("DROP TRIGGER crash")
    assert ph.pin_run_evidence(conn, proj, "r1") == 70  # the retry references everything
    assert ph.pin_run_evidence(conn, proj, "r1") == 0  # and a repeat changes nothing
    assert proj.execute("SELECT COUNT(*) FROM projection_evidence_versions").fetchone()[0] == 70


def test_a_second_pinner_agrees_and_adds_nothing(dbs, tmp_path) -> None:
    conn, proj = dbs
    _many(conn, proj, 5, "r1")
    other = connect(tmp_path / "state" / "blackboard.sqlite")
    other_proj = open_projection(tmp_path / "state" / "projection.sqlite")
    try:
        assert ph.pin_run_evidence(other, other_proj, "r1") == 5
        assert ph.pin_run_evidence(conn, proj, "r1") == 0
        query = "SELECT conv_id, pin_hash FROM run_evidence_pins ORDER BY conv_id"
        assert [tuple(r) for r in conn.execute(query)] == [
            tuple(r) for r in other.execute(query)]
    finally:
        other_proj.close()
        other.close()


def test_a_caller_transaction_on_the_board_is_never_committed(dbs) -> None:
    conn, proj = dbs
    _many(conn, proj, 3, "r1")
    conn.execute("BEGIN")
    assert ph.pin_run_evidence(conn, proj, "r1") == 3
    assert conn.in_transaction  # the references wait for the caller
    conn.execute("ROLLBACK")
    assert conn.execute("SELECT COUNT(*) FROM run_evidence_pins").fetchone()[0] == 0
    assert ph.pin_run_evidence(conn, proj, "r1") == 3  # committed content is reused


def test_dry_runs_and_historical_reads_stay_read_only(dbs, tmp_path) -> None:
    conn, proj = dbs
    _many(conn, proj, 4, "r1")
    board = tmp_path / "state" / "blackboard.sqlite"
    with contextlib.closing(connect(board, readonly=True)) as ro, contextlib.closing(
            connect(tmp_path / "state" / "projection.sqlite", readonly=True)) as ro_proj:
        before = ro_proj.total_changes, ro.total_changes
        got = ph.pin_runs(ro, ro_proj, run_ids=["r1"], dry_run=True)
        assert got["pinned"] == 4 and (ro_proj.total_changes, ro.total_changes) == before
    assert conn.execute("SELECT COUNT(*) FROM run_evidence_pins").fetchone()[0] == 0
    ph.pin_run_evidence(conn, proj, "r1")
    with contextlib.closing(connect(board, readonly=True)) as ro, contextlib.closing(
            connect(tmp_path / "state" / "projection.sqlite", readonly=True)) as ro_proj:
        assert ph.historical_status(ro, ro_proj, "r1", "cv0001")[2]["exit_code"] == 1


def test_suppressed_evidence_discloses_no_status(dbs) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, FAIL], "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    with immediate(conn):
        conn.execute("INSERT INTO evidence_suppressions VALUES ('cv', 1, 1, '', "
                     "'OPERATOR_RETRACT', 'n')")
    status = ph.historical_status(conn, proj, "r1", "cv")
    assert set(status) == {2} and ph.CALL_TURN_KEY not in status[2]
    with immediate(conn):
        conn.execute("INSERT INTO evidence_suppressions VALUES ('cv', -1, -1, '', "
                     "'OPERATOR_RETRACT', 'n')")
    assert ph.historical_status(conn, proj, "r1", "cv") == {}


def test_pinned_outcome_respects_a_withdrawal_on_another_branch(dbs) -> None:
    conn, proj = dbs
    for conv in ("cv", "child"):
        _ingest(conn, proj, conv, [USER, CALL, FAIL], "s1",
                {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1"), ("child", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    assert ph.historical_status(conn, proj, "r1", "child")[2][ph.CALL_TURN_KEY] == 1
    with immediate(conn):
        conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = 'child'",
                     (json.dumps({"lineage": {"of": "cv", "shared_turns": 3}}),))
        conn.execute("INSERT INTO edges(src_id, dst_id, kind, created_at) "
                     "VALUES ('child', 'cv', 'fork', 'n')")
        conn.execute("INSERT INTO evidence_suppressions VALUES ('cv', 1, 1, '', "
                     "'OPERATOR_RETRACT', 'n')")
    status = ph.historical_status(conn, proj, "r1", "child")
    assert set(status) == {2} and ph.CALL_TURN_KEY not in status[2]
    with immediate(conn):
        conn.execute("INSERT INTO evidence_suppressions VALUES ('child', 2, 2, '', "
                     "'OPERATOR_RETRACT', 'n')")
    assert ph.historical_status(conn, proj, "r1", "cv") == {}


def test_spans_still_resolve_from_status_bearing_pins(dbs) -> None:
    conn, proj = dbs
    turns = [USER, CALL, FAIL]
    _ingest(conn, proj, "cv", turns, "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    _ingest(conn, proj, "cv", [USER, ("human_typed", "Something else entirely.")], "s2")
    span = make_span_ref("cv", {i: t for i, (_a, t) in enumerate(turns)}, 2).format()
    got = ph.resolve_run_span(conn, proj, "r1", span, project_key="proj-a",
                              lane=PrivacyLane.PRIVATE)
    assert got.text == FAIL[1]
    assert ph.historical_authors(conn, proj, "r1", "cv") == {0: "human_typed", 1: "tool_call",
                                                             2: "tool_result"}


def test_replay_verifies_status_bearing_pins_and_detects_an_edited_status(dbs) -> None:
    from aitopsy.pipeline.replay import Report, check_run

    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, FAIL], "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1, "is_error": True}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    report = Report()
    check_run(conn, proj, "r1", report)
    assert report.failures == [] and report.checked["pins"] == 1
    edited = _pinned(proj, conn, "r1", "cv")[2]
    edited["meta"]["is_error"] = False  # status only: the text and its digest are untouched
    with proj:
        proj.execute("UPDATE projection_evidence_turns SET turn_json = ? WHERE turn_index = 2",
                     (ph.canonical_json(edited),))
    report = Report()
    check_run(conn, proj, "r1", report)
    assert [f["reason"] for f in report.failures] == ["pin_missing_or_corrupt"]


@pytest.mark.parametrize("savepoint", [False, True])
def test_rollback_of_a_pin_repair_invalidates_the_verification(dbs, savepoint) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, FAIL], "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    original = _pinned(proj, conn, "r1", "cv")[2]
    restored = ph.canonical_json(original)
    original["meta"]["exit_code"] = 0
    sql = "UPDATE projection_evidence_turns SET turn_json = ? WHERE turn_index = 2"
    with proj:
        proj.execute(sql, (ph.canonical_json(original),))
    with pytest.raises(InvariantError):
        ph.historical_status(conn, proj, "r1", "cv")

    proj.execute("BEGIN")
    if savepoint:
        proj.execute("SAVEPOINT repair")
    proj.execute(sql, (restored,))
    assert ph.historical_status(conn, proj, "r1", "cv")[2]["exit_code"] == 1
    proj.execute("ROLLBACK TO repair" if savepoint else "ROLLBACK")
    with pytest.raises(InvariantError):
        ph.historical_status(conn, proj, "r1", "cv")
    if savepoint:
        proj.rollback()


def test_a_board_that_recorded_no_status_keeps_legacy_pins(dbs) -> None:
    conn, proj = dbs
    _ingest(conn, proj, "cv", [USER, CALL, FAIL], "s1",
            {1: {"call_id": "c1"}, 2: {"call_id": "c1", "exit_code": 1}})
    try:
        conn.execute("ALTER TABLE events DROP COLUMN meta_json")
        conn.commit()
    except sqlite3.OperationalError:
        pytest.skip("this SQLite build cannot drop a column")
    _freeze(conn, "r1", [("cv", 3, "s1")])
    ph.pin_run_evidence(conn, proj, "r1")
    assert ph.pin_row(conn, "r1", "cv")[0] == _legacy_pin(conn, proj, "cv")
    assert ph.historical_status(conn, proj, "r1", "cv") == {}
