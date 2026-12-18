"""Real-host schema upgrades: VS Code journals, Antigravity trajectory dbs, Cursor headers
and derived search index, Gemini Takeout / Perplexity exports (or clean UNSUPPORTED)."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

from aitopsy.discovery import scan
from aitopsy.domain.source import DiscoveryRoots, StoreStatus
from aitopsy.sources.antigravity import AntigravityAdapter
from aitopsy.sources.cursor import CursorAdapter
from aitopsy.sources.generic_export import GenericExportAdapter
from aitopsy.sources.vscode_chat import VSCodeChatAdapter, replay_journal


def _snap(adapter: Any, cand: Any, tmp: Path):
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp / "snaps")))
    return snap, {r.native_id: r for r in adapter.manifest(snap).chats}


def _j(obj: Any) -> str:
    return json.dumps(obj)


def _pb(field: int, value: bytes) -> bytes:
    """Length-delimited protobuf field (wire type 2)."""
    out, n = bytearray([(field << 3) | 2]), len(value)
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out + value)


def test_vscode_reads_json_and_jsonl_sessions_never_state_db(tmp_path: Path) -> None:
    ws = tmp_path / "workspaceStorage" / "abc" / "chatSessions"
    ws.mkdir(parents=True)
    (ws.parent / "state.vscdb").write_bytes(b"SQLite format 3\0" + b"\0" * 100)
    (ws / "old.json").write_text(_j({"sessionId": "old", "requests": [
        {"message": {"text": "json ask"}, "response": [{"value": "json answer"}]}]}))
    journal = [
        {"kind": 0, "v": {"sessionId": "new", "requests": []}},
        {"kind": 2, "k": ["requests"], "v": [{"message": {"text": "draft"}, "response": []}]},
        {"kind": 1, "k": ["requests", 0, "message"], "v": {"text": "jsonl ask"}},
        {"kind": 2, "k": ["requests", 0, "response"], "v": [{"value": "jsonl answer"}]},
        {"kind": 2, "k": ["requests"], "v": [{"message": {"text": "gone"}}]},
        {"kind": 3, "k": ["requests", 1]},
    ]
    (ws / "new.jsonl").write_text("".join(_j(op) + "\n" for op in journal))
    assert [r["message"]["text"] for r in replay_journal(ws / "new.jsonl")["requests"]] == [
        "jsonl ask"]
    adapter = VSCodeChatAdapter()
    cand = adapter.make_candidate(tmp_path / "workspaceStorage", kind="workspace_dir")
    assert adapter.fingerprint(cand).supported
    snap, chats = _snap(adapter, cand, tmp_path)
    assert sorted(chats) == ["new", "old"]
    assert all("state.vscdb" not in rel for rel, _p in adapter.files(snap))
    texts = [r["text"] for r in adapter.read_chat(snap, chats["new"])]
    assert texts == ["jsonl ask", "jsonl answer"]


def test_antigravity_trajectory_db_decoded_with_stdlib(tmp_path: Path) -> None:
    conv = tmp_path / ".gemini" / "antigravity" / "conversations"
    conv.mkdir(parents=True)
    parent = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    db = conv / "ffffffff-0000-1111-2222-333333333333.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE trajectory_meta (trajectory_id TEXT, cascade_id TEXT, "
                  "trajectory_type INT, source INT)")
        c.execute("CREATE TABLE steps (idx INT, step_type INT, status INT, metadata BLOB, "
                  "step_payload BLOB)")
        c.execute("CREATE TABLE parent_references (idx INT, data BLOB)")
        c.execute("INSERT INTO trajectory_meta VALUES ('traj-1', 'casc-1', 1, 1)")
        user = _pb(1, _pb(2, b"please refactor the parser") + _pb(3, b"step_id_42"))
        c.execute("INSERT INTO steps VALUES (0, 14, 3, NULL, ?)", (user,))
        c.execute("INSERT INTO steps VALUES (1, 15, 3, NULL, ?)", (_pb(4, b"Done, see diff."),))
        c.execute("INSERT INTO steps VALUES (2, 132, 3, NULL, ?)", (_pb(1, b"ran ls output"),))
        c.execute("INSERT INTO parent_references VALUES (0, ?)", (_pb(1, parent.encode()),))
    roots = DiscoveryRoots(home=str(tmp_path))
    adapter = AntigravityAdapter()
    cands = [c for c in scan(roots, [adapter]).candidates if c.kind == "sqlite"]
    assert len(cands) == 1 and cands[0].status is StoreStatus.READY
    assert cands[0].match is not None and cands[0].match.schema_version == "trajectory-db-v1"
    snap, chats = _snap(adapter, cands[0], tmp_path)
    recs = list(adapter.read_chat(snap, chats["casc-1"]))
    assert [(r["author"], r["text"]) for r in recs] == [
        ("human_typed", "please refactor the parser"), ("assistant", "Done, see diff."),
        ("system", "ran ls output")]
    assert adapter.links(snap) == [{
        "src_native_id": "casc-1", "dst_native_id": parent, "kind": "derived_from",
        "evidence": {"table": "parent_references", "idx": 0}}]


def test_cursor_headers_remote_agents_and_derived_search_index(tmp_path: Path) -> None:
    state = tmp_path / "state.vscdb"
    bubble = {"type": 2, "toolFormerData": {"name": "run_terminal_cmd",
                                            "rawArgs": _j({"command": "npm test"}),
                                            "userDecision": "accepted"}}
    with sqlite3.connect(state) as c:
        c.execute("CREATE TABLE cursorDiskKV (key TEXT, value BLOB)")
        c.execute("CREATE TABLE composerHeaders (composerId TEXT, workspaceId TEXT, "
                  "isSubagent INT, value TEXT)")
        c.execute("CREATE TABLE remoteAgentHeaders (sessionId TEXT, hostKey TEXT, value TEXT)")
        c.execute("INSERT INTO cursorDiskKV VALUES ('composerData:c1', ?)", (_j({
            "name": "Main", "conversation": [{"type": 1, "text": "run tests"}, bubble]}),))
        c.execute("INSERT INTO composerHeaders VALUES ('c1', 'w', 0, ?)", (_j({"name": "Main"}),))
        c.execute("INSERT INTO composerHeaders VALUES ('c2', 'w', 1, ?)",
                  (_j({"name": "Sub", "parentComposerId": "c1"}),))
        c.execute("INSERT INTO remoteAgentHeaders VALUES ('r1', 'h', ?)", (_j({"name": "Cloud"}),))
    adapter = CursorAdapter()
    snap, chats = _snap(adapter, adapter.make_candidate(state, kind="sqlite"), tmp_path)
    assert sorted(chats) == ["composer:c1", "composer:c2", "remote:r1"]
    recs = list(adapter.read_chat(snap, chats["composer:c1"]))
    assert recs[1]["meta"]["command"] == "npm test" and recs[1]["meta"]["approval"] == "accepted"
    remote = list(adapter.read_chat(snap, chats["remote:r1"]))
    assert remote[0]["text"] == "Cloud" and remote[0]["meta"]["remote_agent"] is True
    assert {(e["src_native_id"], e["dst_native_id"]) for e in adapter.links(snap)} == {
        ("composer:c2", "composer:c1")}
    search = tmp_path / "conversation-search.db"
    with sqlite3.connect(search) as c:
        c.execute("CREATE TABLE conversations (fts_rowid INT, source TEXT, scope TEXT, id TEXT, "
                  "title TEXT)")
        c.execute("CREATE TABLE conversation_fts (title TEXT, body TEXT, branches TEXT)")
        c.execute("INSERT INTO conversations VALUES (1, 's', 'g', 'c1', 'Main')")
        c.execute("INSERT INTO conversation_fts VALUES ('Main', 'full body text', '')")
    cand = adapter.make_candidate(search, kind="sqlite")
    assert adapter.fingerprint(cand).schema_version == "search-index-derived"
    ssnap, schats = _snap(adapter, cand, tmp_path)
    (rec,) = list(adapter.read_chat(ssnap, schats["search:c1"]))
    assert rec["text"] == "Main" and rec["meta"]["derived_index"] is True  # body not re-ingested
    assert adapter.links(ssnap)[0]["dst_native_id"] == "composer:c1"


def test_gemini_perplexity_exports_decode_or_report_unsupported(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    activity = [
        {"header": "Gemini Apps", "title": "Prompted how do I pin deps?",
         "time": "2026-01-02T10:00:00Z", "products": ["Gemini Apps"],
         "safeHtmlItem": [{"html": "<p>Use a <b>lock</b> file.</p>"}]},
        {"header": "Gemini Apps", "title": "Prompted and in uv?", "time": "2026-01-02T10:05:00Z",
         "products": ["Gemini Apps"], "safeHtmlItem": [{"html": "<p>uv lock</p>"}]},
    ]
    with zipfile.ZipFile(inbox / "takeout.zip", "w") as zf:
        zf.writestr("Takeout/My Activity/Gemini Apps/MyActivity.json", _j(activity))
    with zipfile.ZipFile(inbox / "perplexity-export.zip", "w") as zf:
        zf.writestr("perplexity/threads.json", _j([{"uuid": "t1", "title": "Deps", "entries": [
            {"query": "best lockfile?", "answer": "uv.lock"}]}]))
    with zipfile.ZipFile(inbox / "takeout-html.zip", "w") as zf:
        zf.writestr("Takeout/My Activity/Gemini Apps/MyActivity.html", "<html></html>")
    roots = DiscoveryRoots(home=str(tmp_path / "nohome"), extra_roots=(str(inbox),))
    adapter = GenericExportAdapter()
    by_name = {Path(c.path).name: c for c in scan(roots, [adapter]).candidates}
    assert by_name["takeout-html.zip"].status is StoreStatus.DETECTED_UNSUPPORTED
    assert by_name["takeout.zip"].status is StoreStatus.READY
    snap, chats = _snap(adapter, by_name["takeout.zip"], tmp_path)
    (native,) = chats
    recs = list(adapter.read_chat(snap, chats[native]))
    assert [(r["author"], r["text"]) for r in recs] == [
        ("human_pasted", "how do I pin deps?"), ("assistant", "Use a lock file."),
        ("human_pasted", "and in uv?"), ("assistant", "uv lock")]
    assert all(r["meta"]["untrusted_export"] for r in recs)
    psnap, pchats = _snap(adapter, by_name["perplexity-export.zip"], tmp_path)
    (pid,) = pchats
    assert pid.endswith("perplexity:t1") and pchats[pid].title == "Deps"
    assert [r["text"] for r in adapter.read_chat(psnap, pchats[pid])] == ["best lockfile?",
                                                                          "uv.lock"]
