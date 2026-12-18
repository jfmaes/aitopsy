"""Claude Code and Codex adapters against synthetic stores."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from aitopsy.discovery import scan
from aitopsy.domain.source import Cursor, DiscoveryRoots, StoreStatus
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter

PEER = '[T3 Code: the agent in T3 thread "peer-1" sent this message, not the user.]\n\nreview'
SESSION = "11111111-2222-3333-4444-555555555555"


def _jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def _snapshots(adapter: Any, home: Path, snaps: Path) -> dict[str, Any]:
    report = scan(DiscoveryRoots(home=str(home)), [adapter])
    out = {}
    for cand in report.candidates:
        assert cand.status is StoreStatus.READY, (cand.path, cand.match)
        out[Path(cand.path).name] = adapter.take_snapshot(adapter.snapshot_spec(cand, str(snaps)))
    return out


def _authors(records: list[dict[str, Any]]) -> list[str]:
    return [r["author"] for r in records]


def test_claude_code_sessions_subagents_and_history(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-demo"
    base = {"sessionId": SESSION, "timestamp": "2026-01-01T00:00:00Z"}
    _jsonl(
        proj / f"{SESSION}.jsonl",
        [
            {"type": "summary", "summary": "Fix the parser"},
            {**base, "type": "user", "uuid": "u1", "message": {"role": "user", "content": "hi"}},
            {
                **base,
                "type": "assistant",
                "uuid": "a1",
                "parentUuid": "u1",
                "message": {
                    "role": "assistant",
                    "model": "m",
                    "content": [
                        {"type": "text", "text": "running"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
                    ],
                },
            },
            {
                **base,
                "type": "assistant",
                "uuid": "a2",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "Read", "input": {"path": "x"}}],
                },
            },
            {
                **base,
                "type": "user",
                "uuid": "u2",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": "file.txt"}],
                },
            },
            {
                **base,
                "type": "user",
                "uuid": "u3",
                "isMeta": True,
                "message": {"role": "user", "content": "<system-reminder>x</system-reminder>"},
            },
            {**base, "type": "user", "uuid": "u4", "message": {"role": "user", "content": PEER}},
            {"type": "file-history-snapshot", "snapshot": {}},
        ],
    )
    with (proj / f"{SESSION}.jsonl").open("a") as handle:
        handle.write("{not json\n")
    _jsonl(
        proj / SESSION / "subagents" / "agent-a1.jsonl",
        [
            {
                **base,
                "type": "user",
                "isSidechain": True,
                "message": {"role": "user", "content": "sub task"},
            }
        ],
    )
    _jsonl(
        home / ".claude" / "history.jsonl",
        [
            {"display": "first", "timestamp": 1767225600000, "project": "/work/demo"},
            {
                "display": "second",
                "timestamp": 1767225601000,
                "project": "/work/demo",
                "sessionId": "s9",
            },
        ],
    )
    before = _digest(home)
    adapter = ClaudeCodeAdapter()
    snaps = _snapshots(adapter, home, tmp_path / "snaps")
    proj_snap = snaps["projects"]
    manifest = adapter.manifest(proj_snap)
    ids = [c.native_id for c in manifest.chats]
    assert ids == [SESSION, f"{SESSION}/agent-a1"]
    main = manifest.chats[0]
    assert main.title == "Fix the parser" and main.project_hint == "-work-demo"
    recs = list(adapter.read_chat(proj_snap, main))
    assert _authors(recs) == [
        "system",
        "human_typed",
        "assistant",  # a1 text block ...
        "tool_call",  # ... and its Bash call are split at the typed block boundary
        "tool_call",
        "tool_result",
        "harness_injected",
        "peer_agent",
        "system",
    ]
    assert [r["text"] for r in recs[2:4]] == ["running", 'Bash({"command": "ls"})']
    assert [r["locator"].rsplit("#", 1)[-1] for r in recs[2:4]] == ["b0", "b1"]
    assert recs[3]["meta"]["command"] == "ls"
    assert recs[7]["meta"]["peer_thread_id"] == "peer-1"
    assert recs[-1]["meta"] == {"unparseable": True}
    assert recs[1]["byte_start"] is not None and recs[1]["locator"].endswith("#L2")
    sub = list(adapter.read_chat(proj_snap, manifest.chats[1]))
    assert sub[0]["meta"]["parent_session_id"] == SESSION
    occ = list(adapter.occurrences(proj_snap, main))
    assert len({o.occurrence_id for o in occ}) == len(recs) == len(occ)
    assert all(o.conv_id == adapter.conv_id(main) for o in occ)
    hist = adapter.manifest(snaps["history.jsonl"])
    assert sorted(c.native_id for c in hist.chats) == ["history:project:/work/demo", "history:s9"]
    texts = [r["text"] for c in hist.chats for r in adapter.read_chat(snaps["history.jsonl"], c)]
    assert sorted(texts) == ["first", "second"]
    assert _digest(home) == before


def test_claude_code_changes_cursor(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = home / ".claude" / "projects" / "p" / "s1.jsonl"
    msg = {"type": "user", "sessionId": "s1", "message": {"role": "user", "content": "a"}}
    _jsonl(path, [msg])
    adapter = ClaudeCodeAdapter()
    snap = _snapshots(adapter, home, tmp_path / "snaps")["projects"]
    first = adapter.changes(snap, None)
    assert [r.native_id for r in first.added] == ["s1"] and first.next_cursor is not None
    assert adapter.changes(snap, first.next_cursor).is_empty
    _jsonl(path, [msg, {**msg, "message": {"role": "user", "content": "b"}}])
    _jsonl(path.with_name("s2.jsonl"), [msg])
    snap2 = _snapshots(adapter, home, tmp_path / "snaps")["projects"]
    delta = adapter.changes(snap2, first.next_cursor)
    assert [r.native_id for r in delta.changed] == ["s1"]
    assert [r.native_id for r in delta.added] == ["s2"]
    gone = adapter.changes(snap2, Cursor("x", json.dumps({"old": "h"}), "t"))
    assert gone.removed == ("old",)


def _codex_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    day = home / ".codex" / "sessions" / "2026" / "01" / "02"
    _jsonl(
        day / f"rollout-2026-01-02T10-00-00-{SESSION}.jsonl",
        [
            {
                "timestamp": "2026-01-02T10:00:00Z",
                "type": "session_meta",
                "payload": {"id": SESSION, "cwd": "/work", "instructions": "be brief"},
            },
            {
                "timestamp": "t",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "<environment_context>x"}],
                },
            },
            {
                "timestamp": "t",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "go"}],
                },
            },
            {
                "timestamp": "t",
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "go"},
            },
            {
                "timestamp": "t",
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "shell",
                    "arguments": '{"cmd":"ls"}',
                    "call_id": "c1",
                },
            },
            {
                "timestamp": "t",
                "type": "response_item",
                "payload": {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
            },
            {
                "timestamp": "t",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            },
            {"timestamp": "t", "type": "turn_context", "payload": {}},
        ],
    )
    _jsonl(
        day / "rollout-2025-01-01T00-00-00-legacy.jsonl",
        [
            {"id": "legacy", "timestamp": "2025-01-01", "instructions": ""},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "old"}]},
            {"record_type": "state"},
        ],
    )
    _jsonl(
        home / ".codex" / "history.jsonl",
        [
            {"session_id": SESSION, "ts": 1767348000, "text": "go"},
            {"session_id": "other", "ts": 1767348001, "text": PEER},
        ],
    )
    db = sqlite3.connect(home / ".codex" / "state_5.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT, title TEXT, "
        "cwd TEXT, created_at INTEGER, agent_role TEXT)"
    )
    db.execute(
        "CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT, status TEXT)"
    )
    db.execute(
        "INSERT INTO threads VALUES (?, ?, 'Demo', '/work', 1767348000, NULL)",
        (SESSION, f"/x/rollout-{SESSION}.jsonl"),
    )
    db.execute("INSERT INTO threads VALUES ('child', NULL, 'Sub', '/work', 1767348001, 'worker')")
    db.execute(f"INSERT INTO thread_spawn_edges VALUES ('{SESSION}', 'child', 'done')")
    db.commit()
    db.close()
    return home


def test_codex_rollouts_history_and_state(tmp_path: Path) -> None:
    home = _codex_home(tmp_path)
    adapter = CodexAdapter()
    before = _digest(home)
    snaps = _snapshots(adapter, home, tmp_path / "snaps")
    assert set(snaps) == {"sessions", "history.jsonl", "state_5.sqlite"}
    rollouts = adapter.manifest(snaps["sessions"])
    assert [c.native_id for c in rollouts.chats] == [SESSION, "legacy"]
    recs = list(adapter.read_chat(snaps["sessions"], rollouts.chats[0]))
    assert _authors(recs) == [
        "harness_injected",
        "harness_injected",
        "human_typed",
        "tool_call",
        "tool_result",
        "assistant",
    ]
    assert recs[3]["text"] == 'shell({"cmd":"ls"})' and recs[4]["meta"]["call_id"] == "c1"
    legacy = list(adapter.read_chat(snaps["sessions"], rollouts.chats[1]))
    assert [r["text"] for r in legacy] == ["", "old"]
    hist = adapter.manifest(snaps["history.jsonl"])
    by_id = {c.native_id: list(adapter.read_chat(snaps["history.jsonl"], c)) for c in hist.chats}
    assert by_id[f"history:{SESSION}"][0]["author"] == "human_typed"
    assert by_id["history:other"][0]["author"] == "peer_agent"
    state = snaps["state_5.sqlite"]
    assert state.quick_check_ok is True
    threads = adapter.manifest(state)
    assert [c.title for c in threads.chats] == ["Demo", "Sub"]
    meta = next(adapter.read_chat(state, threads.chats[0]))
    assert meta["meta"]["linked_native_id"] == SESSION
    assert meta["meta"]["rollout_name"] == f"rollout-{SESSION}.jsonl"
    links = adapter.links(state)
    assert {
        "src_native_id": "child",
        "dst_native_id": SESSION,
        "kind": "derived_from",
        "evidence": {"table": "thread_spawn_edges"},
    } in links
    assert sum(1 for e in links if e["kind"] == "wrapper") == 2
    assert _digest(home) == before
