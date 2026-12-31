"""Real-host schema upgrades: OpenCode v2 tables, T3 turn items/links, Codex & Claude links."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import AuthorKind
from aitopsy.sources._util import MAX_JSONL_LINE_BYTES
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.opencode import OpenCodeAdapter
from aitopsy.sources.t3_code import T3CodeAdapter
from aitopsy.telemetry import query_telemetry_events
from aitopsy.telemetry_audit import audit_mirror
from aitopsy.transcripts import export_transcripts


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


def _item(iid: str, tid: str, ordinal: int, payload: dict, *, status: str = "completed") -> tuple:
    return (iid, tid, "r1", "n1", "pt-native", "turn-1", None, ordinal, payload["type"],
            status, "2026-01-01", _j(payload))


def test_t3_thread_workspace_fallback_is_trusted_but_message_paths_are_not(tmp_path: Path) -> None:
    ddl = [
        "CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT, title TEXT, "
        "workspace_root TEXT, worktree_path TEXT, project_id TEXT)",
        *T3_DDL[1:],
    ]
    threads = [
        ("direct", "Build", "/srv/project", None, None),
        ("tree", "Build", "/srv/project", "/srv/checkout", None),
        ("linked", "Build", "/srv/stale", None, "p1"),
        ("none", "Build", "relative/path", None, None),
    ]
    rows = {
        "orchestration_v2_projection_threads": threads,
        "projection_projects": [("p1", "/srv/linked")],
        "orchestration_v2_projection_turn_items": [
            _item(f"i-{tid}", tid, 0, {"type": "user_message", "text": "cwd: /srv/other"})
            for tid, *_ in threads
        ],
    }
    db = _db(tmp_path / "statev2.sqlite", ddl, rows)
    adapter = T3CodeAdapter()
    _, snap, chats = _snap(adapter, db, tmp_path, kind="sqlite")
    expected = {"direct": "/srv/project", "tree": "/srv/checkout",
                "linked": "/srv/linked", "none": None}
    for tid, root in expected.items():
        record, = adapter.read_chat(snap, chats[tid])
        assert chats[tid].project_hint == record["meta"].get("cwd") == root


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


@pytest.mark.parametrize("detail", ["prose", "full"])
@pytest.mark.parametrize("layout", ["items", "events"])
def test_t3_silent_failures_survive_export(tmp_path: Path, detail: str, layout: str) -> None:
    home, mirror = tmp_path / "home", tmp_path / "mirror"
    payloads = [
        dict(type="user_message", text="Run the checks."),
        dict(type="command_execution", command="check", status="completed", exitCode=23),
        dict(type="command_execution", command="check", status="completed", exitCode=0),
        dict(type="dynamic_tool", toolName="probe", status="failed", output=""),
        dict(type="dynamic_tool", toolName="fetch", status="timed_out", output=[]),
        dict(type="dynamic_tool", toolName="review", status="cancelled", output={}),
        dict(type="dynamic_tool", toolName="wait", status="running"),
        dict(type="dynamic_tool", toolName="private", status="failed", hidden=True),
        dict(type="command_execution", command="pending", exitCode=True),
        dict(type="assistant_message", text="Checked.", model="codex"),
    ]
    rows = {
        "orchestration_v2_projection_threads": [("th", "p1", "Build")],
        "projection_projects": [("p1", str(tmp_path))],
    }
    if layout == "items":
        # The projection can store the status separately from the JSON payload.
        items = []
        for i, payload in enumerate(payloads):
            status = payload.pop("status", "completed")
            items.append(_item(f"i{i}", "th", i, payload, status=status))
        rows["orchestration_v2_projection_turn_items"] = items
    else:
        rows["orchestration_v2_events"] = [
            (i, f"e{i}", "th", "item.updated", "t", _j(payload))
            for i, payload in enumerate(payloads)
        ]
    _db(home / ".t3" / "userdata" / "statev2.sqlite", T3_DDL, rows)
    result = export_transcripts(config_from_mapping({}), mirror, roots=[home],
                                sources=("t3_code",), machine="test-host", detail=detail)
    assert result["complete"] and result["conversations"]["open"] == 1
    events = query_telemetry_events(mirror / "open", event_role="tool_result")["events"]
    assert sorted((e["tool_name"], e["tool_status"], e.get("exit_code")) for e in events) == [
        ("fetch", "timeout", None), ("probe", "failed", None),
        ("review", "cancelled", None), ("shell", "completed", 23),
    ]
    assert all(e["text"] == "" for e in events if e["tool_name"] != "shell")
    assert audit_mirror(mirror / "open")["summary"]["tool_errors"] == 4


@pytest.mark.parametrize("other", ["empty", "partial", "malformed", "oversized"])
def test_codex_only_zero_byte_rollouts_are_safe_empty_chats(tmp_path: Path, other: str) -> None:
    root = tmp_path / "home"
    sessions = root / ".codex" / "sessions"
    sessions.mkdir(parents=True)
    header = _j({"type": "session_meta", "payload": {"cwd": "/srv/demo"}}) + "\n"
    ask = _j({"type": "response_item", "payload": {
        "type": "message", "role": "user", "content": "Check the parser."}}) + "\n"
    (sessions / "rollout-a.jsonl").touch()
    (sessions / "rollout-b.jsonl").write_text(header + ask, encoding="utf-8")
    extra = sessions / "rollout-c.jsonl"
    if other == "oversized":
        with extra.open("wb") as stream:
            stream.write(header.encode() + b'{"type":"event_msg","payload":{"message":"')
            stream.write(b"x" * MAX_JSONL_LINE_BYTES)
            stream.write(b'"}}\n')
    else:
        extra.write_text({"empty": "", "partial": '{"type":', "malformed": "{bad\n"}[other],
                         encoding="utf-8")
    result = export_transcripts(config_from_mapping({}), tmp_path / "out", roots=[root],
                                sources=("codex",), machine="test-host")
    if other == "empty":
        assert result["complete"] and not result["open_frozen"]
        assert result["conversations"]["open"] == 1 and not result["unreadable"]
        _, _, chats = _snap(CodexAdapter(), sessions, tmp_path)
        assert set(chats) == {"rollout-a", "rollout-b", "rollout-c"}
    else:
        assert not result["complete"] and result["open_frozen"] and result["unreadable"]


@pytest.mark.parametrize("cached", [False, True])
def test_codex_empty_rollout_never_shadows_a_real_copy(tmp_path: Path, cached: bool) -> None:
    root = tmp_path / "home"
    sessions = root / ".codex" / "sessions"
    sessions.mkdir(parents=True)
    sid = "00000000-0000-4000-8000-000000000001"
    (sessions / f"rollout-a-{sid}.jsonl").touch()
    header = _j({"type": "session_meta", "payload": {"id": sid, "cwd": "/srv/demo"}})
    ask = _j({"type": "response_item", "payload": {
        "type": "message", "role": "user", "content": "Check the parser."}})
    (sessions / f"rollout-b-{sid}.jsonl").write_text(f"{header}\n{ask}\n", encoding="utf-8")
    result = export_transcripts(config_from_mapping({}), tmp_path / "out", roots=[root],
                                sources=("codex",), machine="test-host",
                                cache_dir=tmp_path / "cache" if cached else None)
    assert result["complete"] and result["conversations"]["open"] == 1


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
