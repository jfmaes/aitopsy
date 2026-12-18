"""Frozen historical projection evidence: pins, run-scoped resolution, legacy fallback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError, PolicyBlockedError
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.episodes import make_span_ref
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.verify import verify_invariants

CONV = "codex-conv-1"
V1 = ["please fix the loader import", "fixed the import in config"]
V2 = ["please fix the LOADER import", "fixed the import in config", "thanks, it works"]


@pytest.fixture()
def dbs(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, sqlite3.Connection]]:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    proj = open_projection(tmp_path / "state" / "projection.sqlite")
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'codex', 'r', 'dir', 'READY', 'now')")
        for snap in ("snap-1", "snap-2"):
            conn.execute("INSERT INTO snapshots (snapshot_id, store_id, method, path, digest, "
                         "created_at) VALUES (?, 'st', 'file_copy', 'p', 'd', 'now')", (snap,))
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                     "VALUES (?, 'st', 'n1', 2)", (CONV,))
    yield conn, proj
    proj.close()
    conn.close()


def _ingest(conn: sqlite3.Connection, proj: sqlite3.Connection, texts: list[str], rev: str,
            *, lane: str = "local_only") -> None:
    """Simulate a re-ingest: rewrite events + live projection rows at revision ``rev``."""
    by_turn = dict(enumerate(texts))
    with immediate(conn):
        conn.execute("DELETE FROM events WHERE conv_id = ?", (CONV,))
        conn.execute("UPDATE conversations SET snapshot_id = ?, turn_count = ?, "
                     "project_key = 'proj-a' WHERE conv_id = ?",
                     (rev, len(texts), CONV))
        for i, text in by_turn.items():
            conn.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, trust_tier, ts, "
                "text_hash, char_len) VALUES (?, ?, ?, ?, 'TRUSTED_USER', ?, ?, ?)",
                (f"{rev}-e{i}", CONV, i, "human_typed" if i % 2 == 0 else "assistant",
                 f"2026-01-0{i + 1}", hashlib.sha256(text.encode()).hexdigest(), len(text)))
    with proj:
        proj.execute("DELETE FROM projection_turns WHERE conv_id = ?", (CONV,))
        for i, text in by_turn.items():
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"{rev}-e{i}", CONV, i, "human_typed" if i % 2 == 0 else "assistant",
                 make_span_ref(CONV, by_turn, i).format(), "proj-a", lane, rev, "policy.v1",
                 text))


def _freeze(conn: sqlite3.Connection, run_id: str, turns: int, rev: str) -> None:
    with immediate(conn):
        conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES (?, 'COMPLETED', ?)",
                     (run_id, run_id))
        conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count,"
                     " updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, 1, 'now')",
                     (run_id, CONV, turns))
        conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                     "turn_end, state, source_rev, updated_at) VALUES (?, ?, 0, 0, ?, "
                     "'MAPPED_SIGNAL', ?, 'now')", (run_id, CONV, turns, rev))


def _span(texts: list[str], turn: int = 0) -> str:
    return make_span_ref(CONV, dict(enumerate(texts)), turn).format()


def test_pin_hash_is_canonical_header_plus_turns(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    built = ph.build_pin(conn, proj, CONV)
    assert built is not None
    pin, header_json, turns, header = built
    assert pin == hashlib.sha256((header_json + "\n" + "\n".join(turns)).encode()).hexdigest()
    assert header["source_revision"] == "snap-1" and header["turn_count"] == 2
    assert header["privacy_lane"] == "local_only" and header["project_key"] == "proj-a"
    first = json.loads(turns[0])
    assert {"text", "span_ref", "event_id", "turn_index", "author_kind", "trust_tier",
            "message_kind", "ts", "text_hash"} <= set(first)
    assert ph.build_pin(conn, proj, CONV, expected_revision="snap-2") is None


def test_pinned_run_survives_edit_and_never_lowers_lane(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    ph.pin_run_evidence(conn, proj, "r1")  # idempotent
    assert conn.execute("SELECT COUNT(*) FROM run_evidence_pins").fetchone()[0] == 1
    old_ref = _span(V1)
    _ingest(conn, proj, V2, "snap-2")  # edit + append overwrites the live projection
    got = ph.resolve_run_span(conn, proj, "r1", old_ref, project_key="proj-a",
                              lane=PrivacyLane.PRIVATE)
    assert got.text == V1[0] and got.privacy_lane is PrivacyLane.LOCAL_ONLY
    with pytest.raises(PolicyBlockedError):  # cross-compartment read stays blocked
        ph.resolve_run_span(conn, proj, "r1", old_ref, project_key="proj-b",
                            lane=PrivacyLane.PRIVATE)
    _ingest(conn, proj, V2, "snap-2", lane="private")  # chat later turned private
    with pytest.raises(PolicyBlockedError):
        ph.resolve_run_span(conn, proj, "r1", old_ref, project_key="proj-a",
                            lane=PrivacyLane.LOCAL_ONLY)
    header = ph.verify_pin(proj, conn.execute("SELECT pin_hash FROM run_evidence_pins")
                           .fetchone()[0])
    assert header is not None and header["turn_count"] == 2


def test_tampered_pin_is_detected(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = conn.execute("SELECT pin_hash FROM run_evidence_pins").fetchone()[0]
    with proj:
        proj.execute("UPDATE projection_evidence_turns SET turn_json = "
                     "replace(turn_json, 'loader', 'LOADER') WHERE pin_hash = ?", (pin,))
    assert ph.verify_pin(proj, pin) is None
    with pytest.raises(InvariantError):
        ph.resolve_run_span(conn, proj, "r1", _span(V1), project_key="proj-a",
                            lane=PrivacyLane.PRIVATE)


def test_legacy_run_falls_back_only_while_live_text_matches(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r6", 2, "snap-1")  # a v6 run: completed, zero pins
    ref = _span(V1)
    live = ph.resolve_run_span(conn, proj, "r6", ref, project_key="proj-a",
                               lane=PrivacyLane.PRIVATE)
    assert live.text == V1[0]
    _ingest(conn, proj, V2, "snap-2")  # overwritten before any pin existed
    with pytest.raises(ph.HistoricalEvidenceUnavailable) as err:
        ph.resolve_run_span(conn, proj, "r6", ref, project_key="proj-a",
                            lane=PrivacyLane.PRIVATE)
    assert err.value.code == "historical_evidence_unavailable"
    still_same = _span(V1, turn=1)  # turn 1 text is unchanged by the edit
    got = ph.resolve_run_span(conn, proj, "r6", still_same, project_key="proj-a",
                              lane=PrivacyLane.PRIVATE)
    assert got.text == V1[1]


def test_prior_runs_are_pinned_before_overwrite(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r6", 2, "snap-1")
    assert ph.pin_prior_runs(conn, proj, [CONV]) == 1
    assert ph.pin_prior_runs(conn, proj, [CONV]) == 0  # run now has pins
    _ingest(conn, proj, V2, "snap-2")
    got = ph.resolve_run_span(conn, proj, "r6", _span(V1), project_key="proj-a",
                              lane=PrivacyLane.PRIVATE)
    assert got.text == V1[0]


def _verify(conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str,
            tmp_path: Path) -> dict:
    return verify_invariants(conn, proj, run_id, objects=ObjectStore(conn, tmp_path / "obj"),
                             level="all")


def _candidate(conn: sqlite3.Connection, run_id: str, ref: str, quote: str) -> None:
    cols = {r[1]: r for r in conn.execute("PRAGMA table_info(candidates)")}
    values = {"candidate_id": f"cand-{run_id}", "run_id": run_id, "conv_id": CONV,
              "segment_idx": 0, "kind": "knowledge_doc", "claim": "loader import fixed",
              "quote": quote, "span_ref": ref, "project_key": "proj-a"}
    for name, info in cols.items():
        if name not in values and info[3] and info[4] is None and not info[5]:
            values[name] = "x"
    with immediate(conn):
        conn.execute(f"INSERT INTO candidates ({','.join(values)}) VALUES "
                     f"({','.join('?' * len(values))})", tuple(values.values()))


def test_verifier_uses_pins_for_historical_runs(dbs: tuple, tmp_path: Path) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    _candidate(conn, "r1", _span(V1), "fix the loader")
    _freeze(conn, "r6", 2, "snap-1")  # legacy twin without pins
    _candidate(conn, "r6", _span(V1), "fix the loader")
    _ingest(conn, proj, V2, "snap-2")
    pinned = _verify(conn, proj, "r1", tmp_path)["invariants"]
    assert pinned["I3"]["ok"] and pinned["I13"]["ok"], (pinned["I3"], pinned["I13"])
    legacy = _verify(conn, proj, "r6", tmp_path)["invariants"]
    assert not legacy["I3"]["ok"]
    assert "historical_evidence_unavailable" in legacy["I3"]["violations"][0]


def test_tampered_pin_turn_rejected_on_readonly_db(dbs: tuple, tmp_path: Path) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = ph.pin_row(conn, "r1", CONV)[0]
    row = json.loads(proj.execute(
        "SELECT turn_json FROM projection_evidence_turns WHERE pin_hash = ? AND turn_index = 0",
        (pin,),
    ).fetchone()[0])
    row["author_kind"] = "system"
    with proj:
        proj.execute(
            "UPDATE projection_evidence_turns SET turn_json = ? "
            "WHERE pin_hash = ? AND turn_index = 0",
            (ph.canonical_json(row), pin),
        )
    proj_path = Path(proj.execute("PRAGMA database_list").fetchone()[2])
    ro = sqlite3.connect(f"file:{proj_path}?mode=ro", uri=True)
    try:
        with pytest.raises(InvariantError):
            ph.pinned_turns(ro, pin)
        with pytest.raises(InvariantError):
            ph.historical_authors(conn, ro, "r1", CONV)
        with pytest.raises(InvariantError):
            ph.resolve_run_span(conn, ro, "r1", _span(V1), project_key="proj-a",
                                lane=PrivacyLane.PRIVATE)
        assert ph.verify_pin(ro, pin) is None
    finally:
        ro.close()


def _tamper_author(proj: sqlite3.Connection, pin: str) -> None:
    row = json.loads(proj.execute(
        "SELECT turn_json FROM projection_evidence_turns WHERE pin_hash = ? AND turn_index = 0",
        (pin,)).fetchone()[0])
    row["author_kind"] = "system"  # text (and its digest) unchanged: only the pin hash breaks
    with proj:
        proj.execute("UPDATE projection_evidence_turns SET turn_json = ? "
                     "WHERE pin_hash = ? AND turn_index = 0", (ph.canonical_json(row), pin))


def test_pin_verification_is_memoized_until_the_projection_changes(dbs: tuple,
                                                                    monkeypatch) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = ph.pin_row(conn, "r1", CONV)[0]
    calls: list[str] = []
    real = ph.load_pin

    def counting(p: sqlite3.Connection, h: str):  # type: ignore[no-untyped-def]
        calls.append(h)
        return real(p, h)

    monkeypatch.setattr(ph, "load_pin", counting)
    for _ in range(5):
        got = ph.resolve_run_span(conn, proj, "r1", _span(V1), project_key="proj-a",
                                  lane=PrivacyLane.PRIVATE)
        assert got.text == V1[0]
    first = ph.historical_authors(conn, proj, "r1", CONV)
    again = ph.historical_authors(conn, proj, "r1", CONV)
    assert first is again and dict(first) == {0: "human_typed", 1: "assistant"}
    with pytest.raises(TypeError):
        first[0] = "system"  # type: ignore[index]  # shared memo is read-only
    assert len(calls) == 1  # one full verification shared by spans and authors
    _tamper_author(proj, pin)  # a write through this connection drops the memo
    with pytest.raises(InvariantError):
        ph.resolve_run_span(conn, proj, "r1", _span(V1), project_key="proj-a",
                            lane=PrivacyLane.PRIVATE)
    with pytest.raises(InvariantError):
        ph.historical_authors(conn, proj, "r1", CONV)


def test_pin_memo_sees_commits_from_another_connection(dbs: tuple) -> None:
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = ph.pin_row(conn, "r1", CONV)[0]
    proj_path = Path(proj.execute("PRAGMA database_list").fetchone()[2])
    ro = sqlite3.connect(f"file:{proj_path}?mode=ro", uri=True)
    try:
        got = ph.resolve_run_span(conn, ro, "r1", _span(V1), project_key="proj-a",
                                  lane=PrivacyLane.PRIVATE)
        assert got.text == V1[0] and ph.historical_authors(conn, ro, "r1", CONV) is not None
        _tamper_author(proj, pin)  # committed by the writer connection, not by ``ro``
        with pytest.raises(InvariantError):
            ph.resolve_run_span(conn, ro, "r1", _span(V1), project_key="proj-a",
                                lane=PrivacyLane.PRIVATE)
        with pytest.raises(InvariantError):
            ph.historical_authors(conn, ro, "r1", CONV)
    finally:
        ro.close()


@pytest.mark.parametrize("column,value", [
    ("privacy_lane", "cloud"), ("source_revision", "different"), ("project_key", "proj-b"),
    ("turn_count", 3),
])
def test_board_metadata_cannot_override_sealed_pin(dbs, column, value):
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1", lane="private")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    with proj:
        proj.execute("DELETE FROM projection_turns")
    conn.execute(f"UPDATE run_evidence_pins SET {column}=?", (value,))
    with pytest.raises(InvariantError):
        ph.resolve_run_span(conn, proj, "r1", _span(V1), project_key="proj-a",
                            lane=PrivacyLane.CLOUD)
    with pytest.raises(InvariantError):
        ph.historical_authors(conn, proj, "r1", CONV)


def test_returned_header_never_mutates_shared_verification(dbs):
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = ph.pin_row(conn, "r1", CONV)[0]
    header = ph.verified_pin_header(proj, pin)
    header["turn_count"] = 999
    header["episodes"].append([0, 999])
    fresh = ph.verify_pin(proj, pin)
    assert fresh["turn_count"] == 2 and fresh["episodes"] == []
    ph.clear_memo(proj)
    assert id(proj) not in ph._MEMO


def test_change_during_range_read_fails_closed(dbs, monkeypatch):
    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    pin = ph.pin_row(conn, "r1", CONV)[0]
    real = ph._verified

    def change_after_check(handle, digest):
        summary = real(handle, digest)
        _tamper_author(handle, digest)
        return summary

    monkeypatch.setattr(ph, "_verified", change_after_check)
    with pytest.raises(InvariantError, match="changed during evidence read"):
        ph.pinned_turn_range(proj, pin, 0, 0)


def test_new_runs_reject_pinned_thinking_even_after_live_prose_replaces_it(dbs):
    from types import SimpleNamespace

    from aitopsy.pipeline.verify_quality import check_i14

    conn, proj = dbs
    _ingest(conn, proj, V1, "snap-1")
    proj.execute("UPDATE projection_turns SET message_kind='thinking' WHERE turn_index=1")
    _freeze(conn, "r1", 2, "snap-1")
    ph.pin_run_evidence(conn, proj, "r1")
    _candidate(conn, "r1", _span(V1, 1), V1[1])
    _ingest(conn, proj, V2, "snap-2")
    ctx = SimpleNamespace(conn=conn, proj=proj, run_id="r1", parameterize_hosts=True,
                          parameterize_secrets=True)
    assert not check_i14(ctx)
    conn.execute("UPDATE runs SET plan_json=? WHERE run_id='r1'",
                 (json.dumps({"evidence_policy": "single-visible-turn.v1"}),))
    assert "thinking turn" in check_i14(ctx)[0]
