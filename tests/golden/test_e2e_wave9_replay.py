"""Golden Wave 9: deterministic L0 replay and L2 refold over a real Mode A run."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.board.connection import connect
from aitopsy.commands.replay_cmd import run_replay
from aitopsy.config import load_config
from aitopsy.errors import UsageError, VerificationError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.replay import verify_replay
from aitopsy.pipeline.replay_fold import refold_run


def _tree(root: Path) -> dict[str, str]:
    """Content of every state file (SQLite's empty WAL/shm side files excluded)."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith("-shm")
            and not (p.name.endswith("-wal") and p.stat().st_size == 0)}


def _completed(tmp_path: Path) -> tuple[gd.Cli, Any, str]:
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT)
    cli = gd.pull_cli(tmp_path)
    plan, run = gd.mode_a(cli, home)
    assert run["status"] == "COMPLETED", run
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    return cli, ctx, plan["plan_id"]


def _ro(ctx: Any) -> tuple[sqlite3.Connection, sqlite3.Connection]:
    return (connect(ctx.paths.board_path, readonly=True),
            connect(ctx.paths.state_dir / "projection.sqlite", readonly=True))


def test_verify_and_refold_are_deterministic_and_read_only(tmp_path: Path) -> None:
    _cli, ctx, run_id = _completed(tmp_path)
    before = _tree(ctx.paths.state_dir)
    out = run_replay(SimpleNamespace(verify=True, refold=False, run_id=None), ctx)
    assert out["ok"] and out["failures"] == [] and out["llm_calls"] == 0
    assert out["checked"]["runs"] >= 1 and out["checked"]["spans"] >= 1
    assert out["checked"]["projects"] >= 1 and set(out["checked"]) == {
        "runs", "pins", "spans", "objects", "projects", "outbox"}
    one = run_replay(SimpleNamespace(verify=True, refold=False, run_id=run_id), ctx)
    assert one["run_id"] == run_id and one["scope"]["runs"] == "selected"
    fold = run_replay(SimpleNamespace(verify=False, refold=True, run_id=None), ctx)
    assert fold["mode"] == "refold" and fold["run_id"] == run_id and fold["llm_calls"] == 0
    assert fold["decisions"]["delta"] == 0, fold
    assert fold["supersede_edges"]["added"] == [] == fold["supersede_edges"]["removed"]
    assert fold["basis"] == "prefix_before_first_run_op"
    again = run_replay(SimpleNamespace(verify=False, refold=True, run_id=run_id), ctx)
    assert {k: v for k, v in again.items() if k != "elapsed_ms"} == {
        k: v for k, v in fold.items() if k != "elapsed_ms"}
    assert _tree(ctx.paths.state_dir) == before  # read-only: no byte of state changed


def test_unknown_run_and_missing_board_are_usage_errors(tmp_path: Path) -> None:
    _cli, ctx, _run = _completed(tmp_path)
    with pytest.raises(UsageError):
        run_replay(SimpleNamespace(verify=True, refold=False, run_id="nope"), ctx)
    with pytest.raises(UsageError):
        run_replay(SimpleNamespace(verify=False, refold=True, run_id="nope"), ctx)
    with pytest.raises(UsageError):
        run_replay(SimpleNamespace(verify=True, refold=True, run_id=None), ctx)


def _tamper(ctx: Any, sql: str, params: tuple[Any, ...] = (), *, proj: bool = False) -> None:
    path = ctx.paths.state_dir / "projection.sqlite" if proj else ctx.paths.board_path
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(sql, params)
    conn.commit()
    conn.close()


@pytest.mark.parametrize("case", ["projection_text", "fold_statement", "fold_gap",
                                  "outbox_key", "object_body", "pin_turn"])
def test_tampering_fails_verification_with_capped_report(tmp_path: Path, case: str) -> None:
    _cli, ctx, _run_id = _completed(tmp_path)
    if case == "projection_text":
        _tamper(ctx, "UPDATE projection_turns SET text = 'X' || substr(text, 2)", proj=True)
        _tamper(ctx, "DELETE FROM run_evidence_pins")
    elif case == "fold_statement":
        _tamper(ctx, "UPDATE decision_records SET statement = statement || '!'")
    elif case == "fold_gap":
        _tamper(ctx, "UPDATE project_folds SET seq = seq + 100 WHERE seq = (SELECT MAX(seq) "
                     "FROM project_folds)")
    elif case == "pin_turn":
        _tamper(ctx, "UPDATE projection_evidence_turns SET turn_json = "
                     "replace(turn_json, 'e', 'E')", proj=True)
    elif case == "outbox_key":
        _tamper(ctx, "UPDATE sink_outbox SET idempotency_key = ? WHERE outbox_id = "
                     "(SELECT MIN(outbox_id) FROM sink_outbox)", ("0" * 64,))
    else:
        _tamper(ctx, "UPDATE objects SET body = CAST('evil' AS BLOB) WHERE body IS NOT NULL")
    conn, proj = _ro(ctx)
    try:
        with pytest.raises(VerificationError) as err:
            verify_replay(conn, proj, ctx.paths, run_id=None)
    finally:
        conn.close()
        proj.close()
    report = err.value.details
    assert report["ok"] is False and report["failure_total"] >= 1
    assert len(report["failures"]) <= 50
    text = json.dumps(report)
    assert str(ctx.paths.state_dir) not in text


def test_refold_reports_recorded_vs_refolded(tmp_path: Path) -> None:
    _cli, ctx, run_id = _completed(tmp_path)
    conn, proj = _ro(ctx)
    try:
        out = refold_run(conn, run_id=run_id)
        recorded = conn.execute(
            "SELECT COUNT(*) FROM project_folds WHERE run_id = ? AND op_kind IN "
            "('ADD_DECISION', 'SUPERSEDE')", (run_id,)).fetchone()[0]
    finally:
        conn.close()
        proj.close()
    assert out["decisions"]["recorded"] == recorded == out["decisions"]["refolded"]
    assert out["candidates"] >= 1 and out["interleaved_foreign_ops"] == 0


def test_pre_v7_run_without_pins_falls_back_to_unchanged_live_turns(tmp_path: Path) -> None:
    _cli, ctx, run_id = _completed(tmp_path)
    _tamper(ctx, "DELETE FROM run_evidence_pins")
    conn, proj = _ro(ctx)
    try:
        out = verify_replay(conn, proj, ctx.paths, run_id=run_id)
        assert out["ok"] and out["checked"]["pins"] == 0 and out["checked"]["spans"] >= 1
    finally:
        conn.close()
        proj.close()
