"""Golden Wave 9: the scoped stdio MCP server over a real Mode A run."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fixture_recipes as fr
import golden_driver as gd

from aitopsy.commands.mcp_cmd import serve_stdio
from aitopsy.config import load_config
from aitopsy.paths import resolve_paths


def _setup(tmp_path: Path) -> tuple[Any, str]:
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT)
    cli = gd.pull_cli(tmp_path)
    _plan, run = gd.mode_a(cli, home)
    assert run["status"] == "COMPLETED"
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    board = sqlite3.connect(ctx.paths.board_path)
    project = board.execute("SELECT project_key FROM conversations WHERE project_key IS NOT "
                            "NULL AND project_key NOT LIKE '\\_\\_%' ESCAPE '\\' LIMIT 1"
                            ).fetchone()[0]
    board.close()
    return ctx, project


def _session(ctx: Any, project: str, calls: list[tuple[str, dict[str, Any]]],
             *, lane: str = "local_only") -> list[dict[str, Any]]:
    frames = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "golden", "version": "1"}}},
              {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    for i, (name, args) in enumerate(calls, start=1):
        frames.append({"jsonrpc": "2.0", "id": i, "method": "tools/call",
                       "params": {"name": name, "arguments": args}})
    stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
    stdout, stderr = io.BytesIO(), io.StringIO()
    args = SimpleNamespace(project=project, max_lane=lane, workspace=None)
    assert serve_stdio(args, ctx, stdin=stdin, stdout=stdout, stderr=stderr) == 0
    lines = stdout.getvalue().splitlines()
    assert stderr.getvalue() == "" and len(lines) == len(calls) + 1
    return [json.loads(line) for line in lines]


def _typed_span(ctx: Any, project: str) -> str:
    proj = sqlite3.connect(ctx.paths.state_dir / "projection.sqlite")
    row = proj.execute("SELECT span_ref FROM projection_turns WHERE project_id = ? AND "
                       "author_kind = 'human_typed' AND text LIKE '%loader%' "
                       "ORDER BY turn_index LIMIT 1", (project,)).fetchone()
    proj.close()
    return str(row[0])


def test_scoped_tools_end_to_end(tmp_path: Path) -> None:
    ctx, project = _setup(tmp_path)
    span = _typed_span(ctx, project)
    out = _session(ctx, project, [
        ("aitopsy_open_span", {"span_ref": span, "context_turns": 2}),
        ("aitopsy_search_local", {"query": "loader", "limit": 5}),
        ("aitopsy_repo_briefing", {}),
    ])
    init, opened, found, brief = out
    assert init["result"]["protocolVersion"] == "2025-06-18"
    res = opened["result"]
    assert "isError" not in res, res
    data = res["structuredContent"]
    assert data["verified"] is True and data["project_key"] == project
    assert data["turns"] and any(t["author_kind"] == "human_typed" for t in data["turns"])
    assert json.loads(res["content"][0]["text"]) == data
    hits = found["result"]["structuredContent"]
    assert hits["count"] >= 1 and all(h["source"] in ("kb", "projection")
                                      for h in hits["results"])
    assert any(h["span_ref"] for h in hits["results"])
    summary = brief["result"]["structuredContent"]
    assert summary["project_key"] == project
    assert set(summary) == {"project_key", "open_mysteries", "stale_alerts",
                            "utilization_proposals", "covered_but_violated"}
    assert summary["covered_but_violated"]["days"] == 30


def test_foreign_project_and_cloud_binding_are_unavailable(tmp_path: Path) -> None:
    ctx, project = _setup(tmp_path)
    span = _typed_span(ctx, project)
    other = _session(ctx, "other-0000aaaa", [("aitopsy_open_span", {"span_ref": span})])
    assert other[1]["result"]["isError"] is True
    assert other[1]["result"]["structuredContent"] == {"error": {"code": "unavailable"}}
    assert project not in json.dumps(other)  # no foreign compartment leaks
    cloud = _session(ctx, project, [("aitopsy_open_span", {"span_ref": span})], lane="cloud")
    assert cloud[1]["result"]["isError"] is True  # local_only evidence never flows to cloud


def test_feedback_on_decision_is_idempotent(tmp_path: Path) -> None:
    ctx, project = _setup(tmp_path)
    board = sqlite3.connect(ctx.paths.board_path)
    decision = board.execute("SELECT decision_id FROM decision_records WHERE project_key = ? "
                             "LIMIT 1", (project,)).fetchone()[0]
    posterior = board.execute("SELECT COUNT(*) FROM intervention_observations").fetchone()[0]
    board.close()
    call = ("aitopsy_record_feedback", {"target_id": decision, "verdict": "helpful",
                                        "note": "  works for me  "})
    first = _session(ctx, project, [call, call])
    a, b = (r["result"] for r in first[1:])
    assert not a.get("isError"), a
    assert a["structuredContent"]["recorded"] is True
    assert b["structuredContent"]["recorded"] is False
    assert a["structuredContent"]["feedback_id"] == b["structuredContent"]["feedback_id"]
    board = sqlite3.connect(ctx.paths.board_path)
    note = board.execute("SELECT note FROM agent_feedback").fetchone()[0]
    assert note == "works for me"
    assert board.execute("SELECT COUNT(*) FROM intervention_observations").fetchone()[0] \
        == posterior
    board.close()
