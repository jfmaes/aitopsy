"""Synthetic-store tests for the OpenCode, Cursor, and Antigravity source adapters."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy.discovery import scan
from aitopsy.domain.source import DiscoveryRoots, StoreStatus
from aitopsy.errors import MissingDependencyError
from aitopsy.sources import antigravity as ag_mod
from aitopsy.sources.antigravity import REMEDIATION, AntigravityAdapter
from aitopsy.sources.cursor import LEGACY_CHAT_KEY, CursorAdapter
from aitopsy.sources.opencode import OpenCodeAdapter


def tree_hash(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def run(adapter: Any, cand: Any, tmp_path: Path) -> tuple[Any, Any, Any, dict[str, list]]:
    match = adapter.fingerprint(cand)
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
    man = adapter.manifest(snap)
    recs = {ref.native_id: list(adapter.read_chat(snap, ref)) for ref in man.chats}
    for ref in man.chats:
        occ = list(adapter.occurrences(snap, ref))
        assert len(occ) == len(recs[ref.native_id])
        assert len({o.occurrence_id for o in occ}) == len(occ)
        assert all(o.snapshot_id == snap.snapshot_id for o in occ)
    return match, snap, man, recs


# -- OpenCode ---------------------------------------------------------------------------
def _opencode_json(storage: Path) -> None:
    write_json(storage / "session/proj1/ses_a.json",
               {"id": "ses_a", "title": "Fix parser", "directory": "/work/demo",
                "time": {"created": 1_700_000_000_000}})
    write_json(storage / "session/proj1/ses_b.json",
               {"id": "ses_b", "parentID": "ses_a", "title": "child"})
    (storage / "session/proj1/broken.json").write_text("{not json", encoding="utf-8")
    write_json(storage / "message/ses_a/msg_1.json",
               {"id": "msg_1", "role": "user", "time": {"created": 1_700_000_000_001}})
    write_json(storage / "message/ses_a/msg_2.json",
               {"id": "msg_2", "role": "assistant", "time": {"created": 1_700_000_000_002}})
    write_json(storage / "part/msg_1/prt_1.json", {"id": "prt_1", "type": "text",
                                                   "text": "Please fix the parser"})
    write_json(storage / "part/msg_2/prt_2.json", {"id": "prt_2", "type": "reasoning",
                                                   "text": "thinking"})
    write_json(storage / "part/msg_2/prt_3.json",
               {"id": "prt_3", "type": "tool", "tool": "bash",
                "state": {"status": "completed", "input": {"command": "ls"}, "output": "a.txt"}})
    write_json(storage / "part/msg_2/prt_4.json", {"id": "prt_4", "type": "text", "text": "Done."})
    write_json(storage / "part/msg_2/prt_5.json", {"id": "prt_5", "type": "step-finish"})
    write_json(storage / "message/ses_b/msg_3.json", {"id": "msg_3", "role": "user"})
    write_json(storage / "part/msg_3/prt_6.json", {"id": "prt_6", "type": "text",
                                                   "text": "child task"})


def _opencode_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, title TEXT, directory TEXT,"
        " time_created INTEGER);"
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,"
        " data TEXT);"
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,"
        " time_created INTEGER, data TEXT);"
    )
    conn.execute("INSERT INTO session VALUES ('s1', NULL, 'db chat', '/work/demo', 1)")
    conn.execute("INSERT INTO session VALUES ('s2', 's1', 'sub agent', '/work/demo', 2)")
    conn.execute("INSERT INTO message VALUES ('m1', 's1', 1, ?)", (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO message VALUES ('m2', 's1', 2, ?)",
                 (json.dumps({"role": "assistant"}),))
    conn.execute("INSERT INTO message VALUES ('m3', 's2', 3, ?)", (json.dumps({"role": "user"}),))
    for pid, mid, sid, ts, data in (
        ("p1", "m1", "s1", 1, {"type": "text", "text": "hello db"}),
        ("p2", "m2", "s1", 2, {"type": "text", "text": "hi from model"}),
        ("p3", "m3", "s2", 3, {"type": "text", "text": "delegated", "synthetic": True}),
    ):
        conn.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)",
                     (pid, mid, sid, ts, json.dumps(data)))
    conn.commit()
    conn.close()


def test_opencode_json_and_sqlite(tmp_path: Path) -> None:
    home = tmp_path / "home"
    base = home / ".local/share/opencode"
    _opencode_json(base / "storage")
    _opencode_db(base / "opencode.db")
    before = tree_hash(home)
    adapter = OpenCodeAdapter()
    cands = {c.kind: c for c in adapter.discover(DiscoveryRoots(home=str(home)))}
    assert set(cands) == {"dir", "sqlite"}

    match, _snap, man, recs = run(adapter, cands["dir"], tmp_path)
    assert match.supported
    assert {c.native_id for c in man.chats} == {"ses_a", "ses_b"}
    assert any("broken.json" in u for u in man.unreadable)
    authors = [r["author"] for r in recs["ses_a"]]
    assert authors == ["human_typed", "assistant", "tool_call", "tool_result", "assistant"]
    assert recs["ses_a"][0]["text"] == "Please fix the parser"
    assert recs["ses_a"][1]["kind"] == "thinking"
    assert recs["ses_a"][2]["text"] == 'bash({"command": "ls"})'
    assert recs["ses_a"][3]["text"] == "a.txt"
    assert recs["ses_b"][0]["meta"]["parent_session_id"] == "ses_a"

    match, _snap, man, recs = run(adapter, cands["sqlite"], tmp_path)
    assert match.supported and match.schema_version == "sqlite-v1"
    assert [c.native_id for c in man.chats] == ["s1", "s2"]
    assert [r["text"] for r in recs["s1"]] == ["hello db", "hi from model"]
    assert [r["author"] for r in recs["s1"]] == ["human_typed", "assistant"]
    assert recs["s2"][0]["author"] == "harness_injected"
    assert recs["s2"][0]["meta"]["parent_session_id"] == "s1"
    assert tree_hash(home) == before


# -- Cursor -----------------------------------------------------------------------------
def _cursor_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE ItemTable (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
    conn.execute("CREATE TABLE cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
    inline = {"name": "Inline chat", "conversation": [
        {"type": 1, "text": "how do I add a route?", "bubbleId": "b1"},
        {"type": 2, "text": "Use the router.", "bubbleId": "b2"},
    ]}
    headers = {"name": "Split chat", "fullConversationHeadersOnly": [
        {"bubbleId": "x1", "type": 1}, {"bubbleId": "x2", "type": 2}, {"bubbleId": "x3", "type": 2},
    ]}
    rows = [
        ("composerData:c1", json.dumps(inline)),
        ("composerData:c2", json.dumps(headers)),
        ("composerData:bad", "not json"),
        ("bubbleId:c2:x1", json.dumps({"type": 1, "text": "run the tests"}).encode()),
        ("bubbleId:c2:x2", json.dumps({"type": 2, "toolFormerData": {"name": "run_terminal",
                                                                     "rawArgs": "pytest"}})),
    ]
    conn.executemany("INSERT INTO cursorDiskKV VALUES (?, ?)", rows)
    legacy = {"tabs": [{"tabId": "t1", "chatTitle": "Old chat", "bubbles": [
        {"type": "user", "text": "legacy question", "id": "u1"},
        {"type": "ai", "rawText": "legacy answer", "id": "a1"},
    ]}]}
    conn.execute("INSERT INTO ItemTable VALUES (?, ?)", (LEGACY_CHAT_KEY, json.dumps(legacy)))
    conn.commit()
    conn.close()


def test_cursor_composer_bubbles_and_legacy(tmp_path: Path) -> None:
    home = tmp_path / "home"
    user = home / ".config/Cursor/User"
    _cursor_db(user / "globalStorage/state.vscdb")
    other = user / "workspaceStorage/ws9/state.vscdb"
    other.parent.mkdir(parents=True)
    conn = sqlite3.connect(other)
    conn.execute("CREATE TABLE unrelated (x)")
    conn.commit()
    conn.close()
    before = tree_hash(home)
    adapter = CursorAdapter()
    cands = {Path(c.path).parent.name: c for c in adapter.discover(DiscoveryRoots(home=str(home)))}
    assert set(cands) == {"globalStorage", "ws9"}
    assert not adapter.fingerprint(cands["ws9"]).supported

    match, _snap, man, recs = run(adapter, cands["globalStorage"], tmp_path)
    assert match.supported and match.schema_version == "cursorDiskKV"
    assert {c.native_id for c in man.chats} == {"composer:c1", "composer:c2", "aichat:t1"}
    assert any("composerData:bad" in u for u in man.unreadable)
    assert [r["text"] for r in recs["composer:c1"]] == ["how do I add a route?", "Use the router."]
    assert [r["author"] for r in recs["composer:c1"]] == ["human_typed", "assistant"]
    split = recs["composer:c2"]
    assert [r["author"] for r in split] == ["human_typed", "tool_call", "system"]
    assert split[0]["text"] == "run the tests"
    assert split[1]["text"] == "run_terminal(pytest)"
    assert split[2]["meta"]["missing_bubble"] is True
    assert [r["text"] for r in recs["aichat:t1"]] == ["legacy question", "legacy answer"]
    assert tree_hash(home) == before


# -- Antigravity ------------------------------------------------------------------------
def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(num: int, payload: bytes) -> bytes:
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _antigravity_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    root = home / ".gemini/antigravity"
    brain = root / "brain"
    (brain / "conv-1").mkdir(parents=True)
    (brain / "conv-1/task.md").write_text("# Ship the feature\n- [ ] step one\n")
    (brain / "conv-1/implementation_plan.md").write_text("## Plan\nDo the thing.\n")
    write_json(brain / "conv-1/task.md.metadata.json", {"artifactType": "task"})
    (brain / "conv-2").mkdir()
    (brain / "conv-2/walkthrough.md").write_text("Walkthrough text\n")
    pb = root / "conversations"
    pb.mkdir(parents=True)
    message = (_field(1, b"hello agent") + _field(2, _field(1, b"nested text"))
               + _varint(3 << 3) + _varint(5))
    (pb / "c1.pb").write_bytes(message)
    (pb / "c2.pb").write_bytes(b"\xff\xff\xff\xff")
    return home


def test_antigravity_missing_protobuf_degrades_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ag_mod, "protobuf_available", lambda: False)
    home = _antigravity_home(tmp_path)
    before = tree_hash(home)
    adapter = AntigravityAdapter()
    roots = DiscoveryRoots(home=str(home))
    cands = {c.kind: c for c in adapter.discover(roots)}
    assert set(cands) == {"brain_dir", "protobuf_dir"}

    pb_match = adapter.fingerprint(cands["protobuf_dir"])
    assert not pb_match.supported
    assert any(REMEDIATION in d for d in pb_match.diagnostics)
    pb_snap = adapter.take_snapshot(adapter.snapshot_spec(cands["protobuf_dir"],
                                                          str(tmp_path / "snaps")))
    with pytest.raises(MissingDependencyError) as info:
        adapter.manifest(pb_snap)
    assert info.value.exit_code == 3
    assert info.value.details["remediation"] == REMEDIATION

    report = scan(roots, [adapter])
    statuses = {c.kind: c.status for c in report.candidates}
    assert statuses == {"brain_dir": StoreStatus.READY,
                        "protobuf_dir": StoreStatus.DETECTED_UNSUPPORTED}

    match, _snap, man, recs = run(adapter, cands["brain_dir"], tmp_path)
    assert match.supported
    titles = {c.native_id: c.title for c in man.chats}
    assert titles == {"conv-1": "Ship the feature", "conv-2": None}
    conv1 = recs["conv-1"]
    assert {r["meta"]["artifact"] for r in conv1} == {
        "implementation_plan.md", "task.md", "task.md.metadata.json"}
    assert {r["author"] for r in conv1 if r["meta"]["artifact"].endswith(".md")} == {"assistant"}
    assert tree_hash(home) == before


def test_antigravity_pb_decodes_when_protobuf_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ag_mod, "protobuf_available", lambda: True)
    home = _antigravity_home(tmp_path)
    adapter = AntigravityAdapter()
    cands = {c.kind: c for c in adapter.discover(DiscoveryRoots(home=str(home)))}
    match, _snap, man, recs = run(adapter, cands["protobuf_dir"], tmp_path)
    assert match.supported
    assert [c.native_id for c in man.chats] == ["c1"]
    assert any(u.startswith("c2.pb") for u in man.unreadable)
    assert [r["text"] for r in recs["c1"]] == ["hello agent", "nested text"]
    assert recs["c1"][1]["meta"]["field_path"] == "2.1"
