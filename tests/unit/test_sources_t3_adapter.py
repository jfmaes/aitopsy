"""T3 Code orchestration store adapter (statev2 / projection-v1 / events-v1)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from aitopsy.discovery import scan
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.source import DiscoveryRoots, StoreStatus
from aitopsy.sources.t3_code import T3CodeAdapter

PEER = '[T3 Code: the agent in T3 thread "peer-1" sent this message, not the user.]\n\nreview'
SESSION = "11111111-2222-3333-4444-555555555555"


def _t3_db(path: Path, schema: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE orchestration_events (sequence INTEGER PRIMARY KEY, event_id TEXT, "
        "aggregate_kind TEXT, stream_id TEXT, stream_version INTEGER, event_type TEXT, "
        "occurred_at TEXT, payload_json TEXT, metadata_json TEXT)"
    )
    events = [
        ("e1", "parent", "thread.created", {"title": "Parent"}),
        (
            "e2",
            "parent",
            "thread.message-sent",
            {"messageId": "m1", "role": "user", "text": "draft", "createdAt": "2026-01-01"},
        ),
        (
            "e3",
            "parent",
            "thread.message-sent",
            {"messageId": "m1", "role": "user", "text": "final ask", "createdAt": "2026-01-01"},
        ),
        ("e4", "parent", "subagent.updated", {"subagent": {"childThreadId": "child"}}),
        ("e5", "parent", "provider-session.attached", {"providerSessionId": SESSION}),
        ("e6", "child", "thread.message-sent", {"messageId": "m2", "role": "user", "text": PEER}),
    ]
    for i, (eid, stream, etype, payload) in enumerate(events, start=1):
        db.execute(
            "INSERT INTO orchestration_events VALUES (?, ?, 'thread', ?, ?, ?, ?, ?, '{}')",
            (i, eid, stream, i, etype, f"2026-01-01T00:00:0{i}Z", json.dumps(payload)),
        )
    if schema in ("v1", "v2"):
        db.execute(
            "CREATE TABLE projection_threads (thread_id TEXT, project_id TEXT, "
            "title TEXT, created_at TEXT, deleted_at TEXT)"
        )
        db.execute("INSERT INTO projection_threads VALUES ('parent', 'p', 'Parent', 't', NULL)")
        db.execute(
            "CREATE TABLE projection_thread_messages (message_id TEXT, thread_id TEXT, "
            "turn_id TEXT, role TEXT, text TEXT, created_at TEXT)"
        )
        db.executemany(
            "INSERT INTO projection_thread_messages VALUES (?, ?, 't', ?, ?, ?)",
            [
                ("m1", "parent", "user", "final ask", "2026-01-01T00:00:01Z"),
                ("m3", "parent", "assistant", "answer", "2026-01-01T00:00:02Z"),
                ("m2", "child", "user", PEER, "2026-01-01T00:00:03Z"),
            ],
        )
        db.execute(
            "CREATE TABLE projection_thread_sessions (thread_id TEXT, provider_name TEXT, "
            "provider_session_id TEXT, provider_thread_id TEXT)"
        )
        db.execute(
            f"INSERT INTO projection_thread_sessions VALUES ('parent', 'codex', '{SESSION}', 'pt')"
        )
    if schema == "v2":
        db.execute(
            "CREATE TABLE orchestration_v2_projection_messages (message_id TEXT, "
            "thread_id TEXT, run_id TEXT, node_id TEXT, role TEXT, streaming INTEGER, "
            "created_at TEXT, updated_at TEXT, payload_json TEXT, search_text TEXT)"
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('v1', 'parent', "
            "'r1', 'n1', 'user', 0, '2026-01-02', 't', ?, 'v2 ask')",
            (json.dumps({"parts": [{"type": "text", "text": "v2 ask"}]}),),
        )
        db.execute(
            "CREATE TABLE orchestration_v2_projection_subagents (subagent_id TEXT, "
            "thread_id TEXT, run_id TEXT, child_thread_id TEXT, provider_thread_id TEXT)"
        )
        db.execute(
            "INSERT INTO orchestration_v2_projection_subagents VALUES "
            "('sa', 'parent', 'r1', 'child2', 'pt2')"
        )
    db.commit()
    db.close()


def test_t3_code_schemas_and_orchestration_links(tmp_path: Path) -> None:
    adapter = T3CodeAdapter()
    expected_versions = {"events": "events-v1", "v1": "projection-v1", "v2": "statev2"}
    for schema, version in expected_versions.items():
        home = tmp_path / schema
        _t3_db(home / ".t3" / "userdata" / "statev2.sqlite", schema)
        report = scan(DiscoveryRoots(home=str(home)), [adapter])
        (cand,) = report.candidates
        assert cand.match is not None and cand.match.schema_version == version
        snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
        chats = {c.native_id: c for c in adapter.manifest(snap).chats}
        assert {"parent", "child"} <= set(chats)
        parent = list(adapter.read_chat(snap, chats["parent"]))
        child = list(adapter.read_chat(snap, chats["child"]))
        assert child[0]["author"] == AuthorKind.PEER_AGENT.value
        assert child[0]["meta"]["peer_thread_id"] == "peer-1"
        if schema == "events":
            assert [r["text"] for r in parent] == ["final ask"]  # last revision wins
        elif schema == "v1":
            assert [r["text"] for r in parent] == ["final ask", "answer"]
            assert chats["parent"].title == "Parent"
        else:
            assert [r["text"] for r in parent] == ["v2 ask"]  # v2 projection preferred
        links = adapter.links(snap)
        kinds = {(e["src_native_id"], e["dst_native_id"], e["kind"]) for e in links}
        assert ("child", "parent", "derived_from") in kinds
        assert ("parent", SESSION, "wrapper") in kinds
        if schema == "v2":
            assert ("child2", "parent", "derived_from") in kinds


def test_t3_unknown_schema_is_detected_unsupported(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = home / ".t3" / "userdata" / "statev2.sqlite"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE unrelated (x)")
        db.execute("INSERT INTO unrelated VALUES (1)")
    report = scan(DiscoveryRoots(home=str(home)), [T3CodeAdapter()])
    (cand,) = report.candidates
    assert cand.status is StoreStatus.DETECTED_UNSUPPORTED
    assert cand.match is not None and cand.match.diagnostics
