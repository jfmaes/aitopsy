"""Wave 9: replay building blocks (pins, objects, outbox, fold logs, refold basis)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import InvariantError, UsageError
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_history import (
    canonical_json,
    ensure_history_schema,
    pin_hash_of,
)
from aitopsy.paths import AppPaths
from aitopsy.pipeline import replay, replay_fold


def _paths(tmp_path: Path) -> AppPaths:
    return AppPaths(tmp_path / "state", tmp_path / "config.toml", tmp_path / "cache")


def _pin(proj: sqlite3.Connection, texts: list[str]) -> str:
    ensure_history_schema(proj)
    header = canonical_json({"conv_id": "c1", "source_revision": "rev1", "turn_count": len(texts)})
    turns = [canonical_json({"turn_index": i, "text": t, "author_kind": "human_typed",
                             "text_hash": replay.turn_hash(t)}) for i, t in enumerate(texts)]
    pin = pin_hash_of(header, turns)
    proj.execute("INSERT INTO projection_evidence_versions VALUES (?, 'c1', ?)", (pin, header))
    proj.executemany("INSERT INTO projection_evidence_turns VALUES (?, ?, ?)",
                     [(pin, i, t) for i, t in enumerate(turns)])
    proj.commit()
    return pin


def test_load_pin_detects_corruption(tmp_path: Path) -> None:
    proj = open_projection(tmp_path / "p.sqlite")
    pin = _pin(proj, ["alpha", "beta"])
    header, turns = replay.load_pin(proj, pin) or ({}, {})
    assert header["conv_id"] == "c1" and turns[1]["text"] == "beta"
    assert replay.load_pin(proj, "0" * 64) is None
    proj.execute("UPDATE projection_evidence_turns SET turn_json = replace(turn_json, "
                 "'beta', 'BETA')")
    assert replay.load_pin(proj, pin) is None
    assert replay.load_pin(None, pin) is None


def test_select_runs_and_unknown_run(tmp_path: Path) -> None:
    conn = open_board(tmp_path / "b.sqlite")
    for rid, status, at in (("r2", "COMPLETED", "2"), ("r1", "COMPLETED", "1"),
                            ("r3", "FAILED", "3")):
        conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES (?, ?, ?)",
                     (rid, status, at))
    assert replay.select_runs(conn, None) == ["r1", "r2"]
    assert replay.select_runs(conn, "r3") == ["r3"]
    with pytest.raises(UsageError):
        replay.select_runs(conn, "nope")
    with pytest.raises(UsageError):
        replay_fold.refold_run(conn, run_id="nope")


@pytest.mark.usefixtures("require_symlinks")
def test_object_store_rejects_noncanonical_and_escaping_paths(tmp_path: Path) -> None:
    conn = open_board(tmp_path / "b.sqlite")
    store = ObjectStore(conn, tmp_path / "objects", inline_limit=4)
    digest = store.put_bytes(b"0123456789")
    assert store.verify_object(digest) is None
    conn.execute("UPDATE objects SET external_path = ? WHERE hash = ?", ("../x", digest))
    with pytest.raises(InvariantError):
        store.get_bytes(digest)
    assert store.verify_object(digest) == "path"
    conn.execute("UPDATE objects SET external_path = ? WHERE hash = ?",
                 (f"{digest[:2]}/{digest}", digest))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / digest).write_bytes(b"0123456789")
    shard = tmp_path / "objects" / digest[:2]
    (shard / digest).unlink()
    shard.rmdir()
    os.symlink(outside, shard)
    assert store.verify_object(digest) == "path"
    assert store.verify_object("f" * 64) == "missing"


def test_outbox_key_and_retract_reuse(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    conn = open_board(paths.board_path)
    store = ObjectStore(conn, paths.objects_dir)
    body = store.put_text("body")
    env = store.put_json({"schema": "delivery.v1", "artifact_id": "a1", "route_id": None})
    conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                 "created_at, updated_at) VALUES ('a1', 'rule', 't', ?, 'local_only', 'n', 'n')",
                 (body,))
    outbox.enqueue(conn, "s", "a1", env)
    outbox.enqueue(conn, "s", "a1", body)  # legacy body-only payload
    outbox.enqueue(conn, "s", "a1", env, op=outbox.OutboxOp.RETRACT)
    report = replay.Report()
    replay.check_outbox(conn, paths, None, report)
    assert report.failures == [] and report.checked["outbox"] == 3
    outbox.enqueue(conn, "s", "a1", "e" * 64, op=outbox.OutboxOp.RETRACT)
    conn.execute("UPDATE sink_outbox SET idempotency_key = ? WHERE outbox_id = 1", ("9" * 64,))
    report = replay.Report()
    replay.check_outbox(conn, paths, ["no-run"], report)
    assert report.checked["outbox"] == 0
    replay.check_outbox(conn, paths, None, report)
    reasons = sorted(f["reason"] for f in report.failures)
    assert reasons == ["idempotency_key_mismatch", "retract_envelope_not_reused"]


def _fold(conn: sqlite3.Connection, seq: int, kind: str, new: str | None, target: str | None,
          text: str, run: str = "r1") -> None:
    payload = {"candidate_ids": [f"c{seq}"], "span_refs": [f"c1:0-0#0-1@{seq:08x}"],
               "text": text}
    at = f"2026-01-01T00:00:{seq:02d}Z"
    conn.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, target_id, "
                 "new_id, payload_json, created_at) VALUES ('p', ?, ?, ?, ?, ?, ?, ?)",
                 (seq, run, kind, target, new, json.dumps(payload, sort_keys=True), at))
    if kind in ("ADD_DECISION", "SUPERSEDE"):
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                     "span_refs_json, created_at) VALUES (?, 'p', ?, ?, ?)",
                     (new, text, json.dumps(payload["span_refs"]), at))
    if kind == "SUPERSEDE":
        conn.execute("UPDATE decision_records SET status = 'SUPERSEDED', superseded_by = ? "
                     "WHERE decision_id = ?", (new, target))


def test_fold_log_replay_equality_and_tamper(tmp_path: Path) -> None:
    conn = open_board(tmp_path / "b.sqlite")
    conn.execute("PRAGMA foreign_keys = OFF")
    _fold(conn, 0, "ADD_DECISION", "dr_a", None, "use uv")
    _fold(conn, 1, "SUPERSEDE", "dr_b", "dr_a", "use uv run")
    report = replay.Report()
    replay_fold.verify_fold_logs(conn, ["p"], report)
    assert report.failures == []
    conn.execute("UPDATE decision_records SET statement = 'evil' WHERE decision_id = 'dr_b'")
    replay_fold.verify_fold_logs(conn, ["p"], report)
    assert [f["reason"] for f in report.failures] == ["decision_mismatch"]
    conn.execute("UPDATE project_folds SET seq = 5 WHERE seq = 1")
    report = replay.Report()
    replay_fold.verify_fold_logs(conn, ["p"], report)
    assert [f["reason"] for f in report.failures] == ["seq_not_contiguous"]


def test_refold_without_recorded_ops_uses_current_head(tmp_path: Path) -> None:
    conn = open_board(tmp_path / "b.sqlite")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r9', 'COMPLETED', '9')")
    conn.execute("INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, "
                 "claim, quote, span_ref, project_key, ts, created_at) VALUES "
                 "('k1', 'r9', 'c1', 0, 'knowledge_doc', 'retry lives in fetch.py', 'q', "
                 "'c1:0-0#0-1@00000000', 'p', '2026-01-01', 'n')")
    _fold(conn, 0, "ADD_DECISION", "dr_a", None, "use uv", run="r0")
    conn.close()
    ro = connect(tmp_path / "b.sqlite", readonly=True)
    out = replay_fold.refold_run(ro, run_id=None)
    assert out["run_id"] == "r9" and out["basis"] == "current_head_no_recorded_ops"
    assert out["candidates"] == 1 and out["decisions"]["recorded"] == 0
    assert out["llm_calls"] == 0 and set(out["supersede_edges"]) == {
        "recorded", "refolded", "added", "removed"}
    assert ro.execute("SELECT COUNT(*) FROM project_folds").fetchone()[0] == 1  # untouched
    ro.close()


def test_check_run_caches_unpinned_live_turns_once_per_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = open_board(tmp_path / "b.sqlite")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        "INSERT INTO runs (run_id, status, created_at) VALUES ('r_cache', 'COMPLETED', 'n')"
    )
    proj = open_projection(tmp_path / "p.sqlite")
    turns = ["first turn alpha", "second turn beta"]
    for idx, text in enumerate(turns):
        ref = SpanRef.from_text("c_unpinned", idx, idx, text, 0, len(text))
        proj.execute(
            "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
            "message_kind, span_ref, project_id, privacy_lane, source_revision, "
            "policy_version, text) VALUES (?, 'c_unpinned', ?, 'human_typed', 'text', ?, "
            "'p1', 'local_only', 'rev1', 'pv1', ?)",
            (f"ev_{idx}", idx, ref.format(), text),
        )
    proj.commit()
    joined = "\n".join(turns)
    spans = [SpanRef.from_text("c_unpinned", 0, 1, joined, i, i + 6).format() for i in range(5)]
    conn.executemany(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, quote, "
        "span_ref, project_key, ts, created_at) VALUES (?, 'r_cache', 'c_unpinned', 0, "
        "'knowledge_doc', 'c', 'q', ?, 'p1', '2026-01-01', 'n')",
        [(f"cand_{i}", s) for i, s in enumerate(spans)],
    )
    calls = 0
    orig = replay._live_turns

    def counted(p: sqlite3.Connection | None, conv_id: str) -> dict[int, sqlite3.Row]:
        nonlocal calls
        calls += 1
        return orig(p, conv_id)

    monkeypatch.setattr(replay, "_live_turns", counted)
    report = replay.Report()
    replay.check_run(conn, proj, "r_cache", report)
    assert report.failures == []
    assert report.checked["spans"] == 5
    assert calls == 1


def test_check_objects_over_sqlite_variable_limit_and_empty_refold(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    conn = open_board(paths.board_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    store = ObjectStore(conn, paths.objects_dir)
    body = store.put_text("shared artifact body")
    payload = store.put_text("shared outbox payload")
    conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r_big', 'COMPLETED', 'n')")
    conn.execute(
        "INSERT INTO runs (run_id, status, created_at) VALUES ('r_empty', 'COMPLETED', 'z')"
    )
    conn.executemany(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, run_id, "
        "created_at, updated_at) VALUES (?, 'rule', 't', ?, 'local_only', 'r_big', 'n', 'n')",
        [(f"art_{i}", body) for i in range(20_000)],
    )
    conn.executemany(
        "INSERT INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, payload_hash, "
        "privacy_lane, state, created_at, updated_at) VALUES "
        "(?, 's', ?, 'UPSERT', ?, 'local_only', 'PENDING', 'n', 'n')",
        [(f"{i:064x}", f"art_{i}", payload) for i in range(20_000)],
    )
    conn.commit()
    report = replay.Report()
    replay.check_objects(conn, paths, ["r_big"], report)
    assert report.failures == []
    assert report.checked["objects"] == 2
    conn.close()
    ro = connect(paths.board_path, readonly=True)
    out = replay_fold.refold_run(ro, run_id="r_empty")
    assert out["run_id"] == "r_empty" and out["candidates"] == 0 and out["llm_calls"] == 0
    ro.close()
