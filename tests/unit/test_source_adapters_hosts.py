"""Real-host schema upgrades: OpenCode v2 tables, T3 turn items/links, Codex & Claude links."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import AuthorKind
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.opencode import OpenCodeAdapter
from aitopsy.sources.t3_code import T3CodeAdapter


def _snap(adapter: Any, path: Path, tmp: Path, kind: str | None = None):
    cand = adapter.make_candidate(path, kind=kind)
    match = adapter.fingerprint(cand)
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp / "snaps")))
    return match, snap, {r.native_id: r for r in adapter.manifest(snap).chats}


def _db(path: Path, ddl: list[str], rows: dict[str, list[tuple]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        for stmt in ddl:
            db.execute(stmt)
        for table, values in rows.items():
            for value in values:
                marks = ",".join("?" * len(value))
                db.execute(f"INSERT INTO {table} VALUES ({marks})", value)
    return path


def _j(obj: Any) -> str:
    return json.dumps(obj)


def test_opencode_enumerates_legacy_and_v2_tables_deduplicating_ids(tmp_path: Path) -> None:
    ddl = [
        "CREATE TABLE session (id TEXT, parent_id TEXT, title TEXT, directory TEXT)",
        "CREATE TABLE message (id TEXT, session_id TEXT, time_created INT, data TEXT)",
        "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INT, "
        "data TEXT)",
        "CREATE TABLE session_v2 (id TEXT, parent_id TEXT, fork_session_id TEXT, title TEXT, "
        "directory TEXT, model TEXT)",
        "CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT, seq INT, "
        "time_created INT, data TEXT)",
        "CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INT, type TEXT, "
        "call_id TEXT, data TEXT)",
    ]
    tool = {"type": "tool", "name": "bash", "state": {
        "status": "completed", "input": {"command": "pytest -q"},
        "content": [{"type": "text", "text": "1 failed"}], "metadata": {"exit": 1}}}
    rows = {
        "session": [("legacy", None, "Legacy", "/srv/old"), ("both", None, "Old", "/srv/x")],
        "message": [("lm1", "legacy", 1, _j({"role": "user"}))],
        "part": [("lp1", "lm1", "legacy", 1, _j({"type": "text", "text": "legacy ask"}))],
        "session_v2": [("both", None, None, "New", "/srv/x", _j({"providerID": "p", "id": "m1"})),
                       ("kid", "both", "legacy", "Child", "/srv/x", None)],
        "session_message": [
            ("m1", "both", "user", 1, 1, _j({"text": "v2 ask", "time": {"created": 1}})),
            ("m2", "both", "assistant", 2, 2, _j({"content": [{"type": "text", "text": "dup"}]})),
            ("m3", "both", "idle", 3, 3, _j({"outcome": "ok"})),
            ("m4", "both", "synthetic", 4, 4, _j({"text": "injected reminder"})),
        ],
        "session_part": [("m2", "both", 0, "text", None, _j({"type": "text", "text": "answer"})),
                         ("m2", "both", 1, "tool", "c1", _j(tool))],
    }
    db = _db(tmp_path / "opencode.db", ddl, rows)
    adapter = OpenCodeAdapter()
    match, snap, chats = _snap(adapter, db, tmp_path, kind="sqlite")
    assert match.schema_version == "sqlite-v2" and match.supported
    assert sorted(chats) == ["both", "kid", "legacy"]  # overlapping id listed once
    assert chats["both"].locator == "session_v2/both" and chats["both"].title == "New"
    recs = list(adapter.read_chat(snap, chats["both"]))
    assert [(r["author"], r["text"]) for r in recs] == [
        ("human_typed", "v2 ask"), ("assistant", "answer"),
        ("tool_call", 'bash({"command": "pytest -q"})'), ("tool_result", "1 failed"),
        ("harness_injected", "injected reminder")]  # parts win over inline content
    assert recs[3]["meta"]["exit_code"] == 1 and recs[2]["meta"]["command"] == "pytest -q"
    assert recs[0]["meta"]["cwd"] == "/srv/x" and recs[0]["meta"]["model"] == "p/m1"
    legacy = list(adapter.read_chat(snap, chats["legacy"]))
    assert [r["text"] for r in legacy] == ["legacy ask"]
    kinds = {(e["src_native_id"], e["dst_native_id"], e["kind"]) for e in adapter.links(snap)}
    assert {("kid", "both", "derived_from"), ("kid", "legacy", "fork")} <= kinds


T3_DDL = [
    "CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT, project_id TEXT, "
    "title TEXT)",
    "CREATE TABLE projection_projects (project_id TEXT, workspace_root TEXT)",
    "CREATE TABLE orchestration_v2_projection_turn_items (turn_item_id TEXT, thread_id TEXT, "
    "run_id TEXT, node_id TEXT, provider_thread_id TEXT, provider_turn_id TEXT, "
    "parent_item_id TEXT, ordinal INT, type TEXT, status TEXT, updated_at TEXT, "
    "payload_json TEXT)",
    "CREATE TABLE orchestration_v2_projection_provider_session_bindings "
    "(provider_session_id TEXT, thread_id TEXT)",
    "CREATE TABLE orchestration_v2_projection_provider_threads (provider_thread_id TEXT, "
    "thread_id TEXT, provider TEXT)",
    "CREATE TABLE orchestration_v2_events (sequence INT, event_id TEXT, thread_id TEXT, "
    "event_type TEXT, occurred_at TEXT, payload_json TEXT)",
]


def _item(iid: str, tid: str, ordinal: int, payload: dict) -> tuple:
    return (iid, tid, "r1", "n1", "pt-native", "turn-1", None, ordinal, payload["type"],
            "completed", "2026-01-01", _j(payload))


def test_t3_turn_items_events_and_typed_links(tmp_path: Path) -> None:
    items = [
        _item("i1", "th", 0, {"type": "user_message", "text": "fix the build"}),
        _item("i2", "th", 1, {"type": "command_execution", "input": "make test",
                              "output": "error: 2 failed", "exitCode": 2}),
        _item("i3", "th", 2, {"type": "assistant_message", "text": "Fixed."}),
        _item("i4", "th", 3, {"type": "subagent", "prompt": "review", "result": "ok",
                              "childThreadId": "kid"}),
        _item("i5", "th", 4, {"type": "checkpoint"}),
    ]
    rows = {
        "orchestration_v2_projection_threads": [("th", "p1", "Build"), ("ev", "p1", None)],
        "projection_projects": [("p1", "/srv/proj")],
        "orchestration_v2_projection_turn_items": items,
        "orchestration_v2_projection_provider_session_bindings": [("prov-sess", "th")],
        "orchestration_v2_projection_provider_threads": [("native-uuid", "th", "claudeAgent")],
        "orchestration_v2_events": [
            (1, "e1", "ev", "item.updated", "t", _j({"item": {"type": "user_message",
                                                              "id": "x", "text": "draft"}})),
            (2, "e2", "ev", "item.updated", "t", _j({"item": {"type": "user_message",
                                                              "id": "x", "text": "final"}})),
        ],
    }
    db = _db(tmp_path / "statev2.sqlite", T3_DDL, rows)
    adapter = T3CodeAdapter()
    match, snap, chats = _snap(adapter, db, tmp_path, kind="sqlite")
    assert match.schema_version == "statev2-items"
    assert chats["th"].project_hint == "/srv/proj"
    recs = list(adapter.read_chat(snap, chats["th"]))
    assert [r["author"] for r in recs] == [
        "human_typed", "tool_call", "tool_result", "assistant", "tool_call", "tool_result"]
    assert recs[1]["meta"]["command"] == "make test" and recs[2]["meta"]["exit_code"] == 2
    assert recs[0]["meta"]["cwd"] == "/srv/proj" and recs[0]["meta"]["harness"] == "t3_code"
    assert [r["text"] for r in adapter.read_chat(snap, chats["ev"])] == ["final"]
    kinds = {(e["src_native_id"], e["dst_native_id"], e["kind"]) for e in adapter.links(snap)}
    assert {("th", "prov-sess", "wrapper"), ("th", "native-uuid", "wrapper"),
            ("kid", "th", "derived_from")} <= kinds


def test_codex_attached_parent_spawn_edges_and_rollout_fork(tmp_path: Path) -> None:
    ddl = ["CREATE TABLE threads (id TEXT, title TEXT, cwd TEXT, model TEXT, "
           "attached_thread_parent_id TEXT)",
           "CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT, "
           "status TEXT)"]
    rows = {"threads": [("t-1", "Root", "/srv/a", "m", None), ("t-2", "Kid", "/srv/a", "m", "t-1")],
            "thread_spawn_edges": [("t-1", "t-3", "done")]}
    adapter = CodexAdapter()
    _m, snap, chats = _snap(adapter, _db(tmp_path / "state_5.sqlite", ddl, rows), tmp_path,
                            kind="sqlite")
    rec = next(iter(adapter.read_chat(snap, chats["thread:t-2"])))
    assert rec["meta"]["attached_thread_parent_id"] == "t-1" and rec["meta"]["harness"] == "codex"
    kinds = {(e["src_native_id"], e["dst_native_id"], e["kind"]) for e in adapter.links(snap)}
    assert {("t-2", "t-1", "derived_from"), ("t-3", "t-1", "derived_from"),
            ("thread:t-1", "t-1", "wrapper")} <= kinds
    sid = "11111111-2222-3333-4444-555555555555"
    rollout = tmp_path / "sessions" / f"rollout-2026-01-01T00-00-00-{sid}.jsonl"
    rollout.parent.mkdir()
    lines = [
        {"type": "session_meta", "payload": {"id": sid, "cwd": "/srv/a", "forked_from_id": "f0",
                                             "source": {"subagent": {"thread_spawn": {
                                                 "parent_thread_id": "t-1"}}}}},
        {"type": "turn_context", "payload": {"model": "model-z", "cwd": "/srv/a"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell",
                                              "call_id": "c1",
                                              "arguments": _j({"command": ["ls", "-la"]})}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1",
                                              "output": _j({"output": "x",
                                                            "metadata": {"exit_code": 0}})}},
    ]
    rollout.write_text("".join(_j(line) + "\n" for line in lines))
    _m, rsnap, rchats = _snap(adapter, rollout.parent, tmp_path)
    recs = list(adapter.read_chat(rsnap, rchats[sid]))
    call, out = recs[-2]["meta"], recs[-1]["meta"]
    assert call["command"] == "ls -la" and call["model"] == "model-z" and call["cwd"] == "/srv/a"
    assert out["exit_code"] == 0 and out["command"] == "ls -la"
    kinds = {(e["src_native_id"], e["dst_native_id"], e["kind"]) for e in adapter.links(rsnap)}
    assert kinds == {(sid, "t-1", "derived_from"), (sid, "f0", "fork")}


def test_claude_subagent_links_and_tool_telemetry(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    main = root / "-srv-a" / "sess-1.jsonl"
    sub = root / "-srv-a" / "sess-1" / "subagents" / "agent-7.jsonl"
    sub.parent.mkdir(parents=True)
    use = {"type": "assistant", "cwd": "/srv/a", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls"}}]}}
    res = {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu1", "is_error": True, "content": "boom"}]}}
    main.write_text(_j(use) + "\n" + _j(res) + "\n")
    sub.write_text(_j({"type": "user", "message": {"role": "user", "content": "sub"}}) + "\n")
    adapter = ClaudeCodeAdapter()
    _m, snap, chats = _snap(adapter, root, tmp_path)
    recs = list(adapter.read_chat(snap, chats["sess-1"]))
    assert recs[0]["author"] == AuthorKind.TOOL_CALL.value
    assert (recs[0]["meta"]["tool"], recs[0]["meta"]["command"]) == ("Bash", "ls")
    assert recs[1]["meta"]["is_error"] is True and recs[1]["meta"]["tool_use_id"] == "tu1"
    assert adapter.links(snap) == [{
        "src_native_id": "sess-1/agent-7", "dst_native_id": "sess-1", "kind": "derived_from",
        "evidence": {"file": "-srv-a/sess-1/subagents/agent-7.jsonl",
                     "field": "parent_session_id"}}]
