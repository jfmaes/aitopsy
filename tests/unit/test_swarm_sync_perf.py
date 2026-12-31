"""Synthetic unit tests for incremental transcript refresh, SQLite/brain caching, and aliases."""

from __future__ import annotations

import ast
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy import transcripts as tr
from aitopsy.config import config_from_mapping
from aitopsy.sources import _base as sbase
from aitopsy.sources.antigravity import AntigravityAdapter
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.t3_code import T3CodeAdapter
from aitopsy.transcripts_cache import TranscriptCache, cache_file

_CLOCK = [0]
_BASE_NS = 1_700_000_000_000_000_000
_MACHINE = "synthbox"
_SOURCES = ("claude_code", "codex", "antigravity", "t3_code")


def _settle(path: Path) -> Path:
    _CLOCK[0] += 1
    when = _BASE_NS + _CLOCK[0] * 1_000_000_000
    os.utime(path, ns=(when, when))
    return path


def _sid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _md_tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*.md"))
    }


def _db_rows(db_path: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    if not db_path.exists():
        return [], []
    conn = sqlite3.connect(db_path)
    try:
        convs = conn.execute("SELECT * FROM conversations ORDER BY conv_id").fetchall()
        cols = [r[1] for r in conn.execute("PRAGMA table_info(events)") if r[1] != "rowid"]
        events = conn.execute(
            f"SELECT {', '.join(cols)} FROM events ORDER BY conv_id, turn_index, text"
        ).fetchall()
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'events_fts'"
        ).fetchone():
            assert conn.execute("SELECT COUNT(*) FROM events_fts").fetchone()[0] == len(events)
        return convs, events
    finally:
        conn.close()


def _assert_matches_full(
    home: Path,
    out: Path,
    res: dict[str, Any],
    tmp_path: Path,
    *,
    sources: tuple[str, ...] = _SOURCES,
) -> None:
    ref_out = tmp_path / f"full-{_CLOCK[0]}"
    _CLOCK[0] += 1
    cfg = config_from_mapping({"transcripts": {"workers": 1}})
    ref = tr.export_transcripts(
        cfg, ref_out, roots=[home], time_zone="UTC", machine=_MACHINE, sources=sources
    )
    assert res["complete"] == ref["complete"]
    assert res["generations"] == ref["generations"]
    for lane in ("open", "hidden"):
        mine, theirs = out / lane / _MACHINE, ref_out / lane / _MACHINE
        assert _md_tree(mine) == _md_tree(theirs), lane
        assert _db_rows(mine / "telemetry.sqlite") == _db_rows(theirs / "telemetry.sqlite"), lane


def _build_mixed_home(root: Path, n_per_source: int = 12) -> tuple[Path, list[Path], Path]:
    home = root / "home"
    workspaces = [root / f"ws-{idx}" for idx in range(4)]
    for ws in workspaces:
        ws.mkdir(parents=True, exist_ok=True)
    for i in range(n_per_source):
        ws = workspaces[i % len(workspaces)]
        # Claude Code
        cid = f"cc-{i:04d}"
        ccp = home / ".claude" / "projects" / f"-{ws.name}" / f"{cid}.jsonl"
        ccp.parent.mkdir(parents=True, exist_ok=True)
        cc_rows = [
            {"type": "user", "sessionId": cid, "cwd": str(ws), "uuid": f"{cid}-0",
             "timestamp": f"2026-12-10T08:{i % 60:02d}:00Z",
             "message": {"role": "user", "content": f"Claude prompt {i}"}},
            {"type": "assistant", "sessionId": cid, "cwd": str(ws), "uuid": f"{cid}-1",
             "timestamp": f"2026-12-10T08:{i % 60:02d}:20Z",
             "message": {"role": "assistant", "model": "claude-sonnet-4-5",
                         "content": f"Claude reply {i}"}},
        ]
        ccp.write_text("".join(json.dumps(r) + "\n" for r in cc_rows), encoding="utf-8")
        _settle(ccp)
        # Codex
        sid = _sid(i)
        cxp = (home / ".codex" / "sessions" / "2026" / "12" / "10"
               / f"rollout-2026-12-10T09-00-00-{sid}.jsonl")
        cxp.parent.mkdir(parents=True, exist_ok=True)
        cx_rows = [
            {"timestamp": "2026-12-10T09:00:00Z", "type": "session_meta",
             "payload": {"id": sid, "cwd": str(ws), "instructions": ""}},
            {"timestamp": "2026-12-10T09:00:00Z", "type": "turn_context",
             "payload": {"cwd": str(ws), "model": "gpt-5-codex"}},
            {"timestamp": "2026-12-10T09:01:00Z", "type": "response_item",
             "payload": {"type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": f"Codex prompt {i}"}]}},
            {"timestamp": "2026-12-10T09:01:20Z", "type": "response_item",
             "payload": {"type": "message", "role": "assistant",
                         "content": [{"type": "output_text", "text": f"Codex reply {i}"}]}},
        ]
        cxp.write_text("".join(json.dumps(r) + "\n" for r in cx_rows), encoding="utf-8")
        _settle(cxp)
        # Antigravity brain_dir
        ag_dir = home / ".gemini" / "antigravity" / "brain" / f"ag-{i:04d}"
        logs = ag_dir / ".system_generated" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        task = ag_dir / "task.md"
        task.write_text(f"# Task {i}\nSummary {i}\n", encoding="utf-8")
        _settle(task)
        tr_file = logs / "transcript.jsonl"
        ag_rows = [
            {"type": "USER_INPUT", "step_index": 0,
             "created_at": f"2026-12-10T10:{i % 60:02d}:00Z",
             "cwd": str(ws), "content": f"Brain prompt {i}"},
            {"type": "PLANNER_RESPONSE", "step_index": 1,
             "created_at": f"2026-12-10T10:{i % 60:02d}:20Z",
             "cwd": str(ws), "model": "gemini-3", "content": f"Brain reply {i}"},
        ]
        tr_file.write_text("".join(json.dumps(r) + "\n" for r in ag_rows), encoding="utf-8")
        _settle(tr_file)

    t3_db = home / ".t3" / "userdata" / "statev2.sqlite"
    t3_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(t3_db)
    conn.executescript(
        """
        CREATE TABLE orchestration_v2_projection_threads (
            thread_id TEXT, project_id TEXT, title TEXT, model TEXT
        );
        CREATE TABLE orchestration_v2_projection_provider_sessions (
            thread_id TEXT, run_id TEXT, executed_model TEXT
        );
        CREATE TABLE projection_projects (project_id TEXT, workspace_root TEXT);
        CREATE TABLE orchestration_v2_projection_turn_items (
            turn_item_id TEXT, thread_id TEXT, run_id TEXT, node_id TEXT,
            provider_thread_id TEXT, provider_turn_id TEXT, parent_item_id TEXT,
            ordinal INT, type TEXT, status TEXT, updated_at TEXT, payload_json TEXT
        );
        """
    )
    for pi, ws in enumerate(workspaces):
        conn.execute("INSERT INTO projection_projects VALUES (?, ?)", (f"p{pi}", str(ws)))
    for i in range(n_per_source):
        tid = f"t3-{i:04d}"
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?, ?)",
            (tid, f"p{i % len(workspaces)}", f"Thread {i}", "codex"),
        )
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_sessions VALUES (?, ?, ?)",
            (tid, f"r{i}", f"model-{i % 2}"),
        )
        for k, (itype, text) in enumerate((
            ("user_message", f"T3 prompt {i}"),
            ("assistant_message", f"T3 reply {i}"),
        )):
            conn.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"{tid}-{k}", tid, f"r{i}", f"n{i}", f"pt-{i}", f"turn-{k}", None, k,
                 itype, "completed", "2026-12-10T11:00:00Z",
                 json.dumps({"type": itype, "text": text})),
            )
    conn.commit()
    conn.close()
    _settle(t3_db)
    return home, workspaces, t3_db


def test_warm_incremental_skips_unchanged_work_and_duplicate_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspaces, t3_db = _build_mixed_home(tmp_path, n_per_source=12)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({"transcripts": {"workers": 1}})

    cold = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert cold["complete"] and cold["conversations"]["open"] == 48

    # Mutate 1 conversation in each of the 4 stores (all in ws-0 -> 3 chats per store in ws-0).
    cc0 = home / ".claude" / "projects" / "-ws-0" / "cc-0000.jsonl"
    cc0.write_text(
        cc0.read_text(encoding="utf-8")
        + json.dumps({"type": "user", "sessionId": "cc-0000", "cwd": str(workspaces[0]),
                      "uuid": "cc-0000-2", "timestamp": "2026-12-10T14:00:00Z",
                      "message": {"role": "user", "content": "Updated claude"}}) + "\n",
        encoding="utf-8",
    )
    _settle(cc0)
    cx0 = (home / ".codex" / "sessions" / "2026" / "12" / "10"
           / f"rollout-2026-12-10T09-00-00-{_sid(0)}.jsonl")
    cx0.write_text(
        cx0.read_text(encoding="utf-8")
        + json.dumps({"timestamp": "2026-12-10T14:00:00Z", "type": "response_item",
                      "payload": {"type": "message", "role": "user",
                                  "content": [{"type": "input_text", "text": "Updated codex"}]}})
        + "\n",
        encoding="utf-8",
    )
    _settle(cx0)
    ag0 = (home / ".gemini" / "antigravity" / "brain" / "ag-0000"
           / ".system_generated" / "logs" / "transcript.jsonl")
    ag0.write_text(
        ag0.read_text(encoding="utf-8")
        + json.dumps({"type": "USER_INPUT", "step_index": 2, "created_at": "2026-12-10T14:00:00Z",
                      "cwd": str(workspaces[0]), "content": "Updated brain"}) + "\n",
        encoding="utf-8",
    )
    _settle(ag0)
    conn = sqlite3.connect(t3_db)
    conn.execute(
        "INSERT INTO orchestration_v2_projection_turn_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("t3-0000-2", "t3-0000", "r0", "n0", "pt-0", "turn-2", None, 2,
         "user_message", "completed", "2026-12-10T14:00:00Z",
         json.dumps({"type": "user_message", "text": "Updated t3"})),
    )
    conn.commit()
    conn.close()
    _settle(t3_db)

    counts = {
        "scan": 0, "fast_store_sig": 0, "list_members": 0, "take_snapshot": 0,
        "t3_read": 0, "ag_read": 0, "cx_read": 0, "cc_read": 0,
    }
    orig_scan = tr.scan
    orig_fss = tr._fast_store_sig
    orig_lm = sbase.BaseAdapter.list_members
    orig_ts = sbase.BaseAdapter.take_snapshot
    orig_t3 = T3CodeAdapter.read_chat
    orig_ag = AntigravityAdapter.read_chat
    orig_cx = CodexAdapter.read_chat
    orig_cc = ClaudeCodeAdapter.read_chat

    monkeypatch.setattr(tr, "scan", lambda *a, **k: (
        counts.__setitem__("scan", counts["scan"] + 1) or orig_scan(*a, **k)
    ))
    monkeypatch.setattr(tr, "_fast_store_sig", lambda *a, **k: (
        counts.__setitem__("fast_store_sig", counts["fast_store_sig"] + 1) or orig_fss(*a, **k)
    ))
    monkeypatch.setattr(sbase.BaseAdapter, "list_members", lambda self, *a, **k: (
        counts.__setitem__("list_members", counts["list_members"] + 1) or orig_lm(self, *a, **k)
    ))
    monkeypatch.setattr(sbase.BaseAdapter, "take_snapshot", lambda self, *a, **k: (
        counts.__setitem__("take_snapshot", counts["take_snapshot"] + 1) or orig_ts(self, *a, **k)
    ))
    monkeypatch.setattr(T3CodeAdapter, "read_chat", lambda self, *a, **k: (
        counts.__setitem__("t3_read", counts["t3_read"] + 1) or orig_t3(self, *a, **k)
    ))
    monkeypatch.setattr(AntigravityAdapter, "read_chat", lambda self, *a, **k: (
        counts.__setitem__("ag_read", counts["ag_read"] + 1) or orig_ag(self, *a, **k)
    ))
    monkeypatch.setattr(CodexAdapter, "read_chat", lambda self, *a, **k: (
        counts.__setitem__("cx_read", counts["cx_read"] + 1) or orig_cx(self, *a, **k)
    ))
    monkeypatch.setattr(ClaudeCodeAdapter, "read_chat", lambda self, *a, **k: (
        counts.__setitem__("cc_read", counts["cc_read"] + 1) or orig_cc(self, *a, **k)
    ))

    warm = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert warm["complete"] and warm["incremental"]["warm"]
    assert warm["incremental"]["files_built"] == 4
    assert warm["incremental"]["files_reused"] == 44
    assert counts["scan"] == 1
    assert counts["fast_store_sig"] == 1
    assert counts["list_members"] == 0
    assert counts["take_snapshot"] == 1
    # Independent chats are sub-batched (<= 3 chats in ws-0's batch per store).
    assert 1 <= counts["t3_read"] <= 3
    assert 1 <= counts["ag_read"] <= 3
    assert 1 <= counts["cx_read"] <= 3
    assert 1 <= counts["cc_read"] <= 3
    _assert_matches_full(home, out, warm, tmp_path)


def test_antigravity_brain_group_add_and_delete_artifact(tmp_path: Path) -> None:
    home, _workspaces, _t3_db = _build_mixed_home(tmp_path, n_per_source=4)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({"transcripts": {"workers": 1}})
    srcs = ("antigravity",)
    tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    extra = home / ".gemini" / "antigravity" / "brain" / "ag-0001" / "notes.md"
    extra.write_text("# Notes\nExtra context.\n", encoding="utf-8")
    _settle(extra)
    added = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert added["incremental"]["members_read"] == 1
    _assert_matches_full(home, out, added, tmp_path, sources=srcs)

    extra.unlink()
    deleted = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert deleted["incremental"]["members_read"] == 1
    _assert_matches_full(home, out, deleted, tmp_path, sources=srcs)


def test_t3_fingerprints_detect_inplace_update_model_project_and_delete(tmp_path: Path) -> None:
    home, _workspaces, t3_db = _build_mixed_home(tmp_path, n_per_source=4)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({"transcripts": {"workers": 1}})
    srcs = ("t3_code",)
    tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )

    # 1. In-place payload UPDATE (same row count and max rowid)
    conn = sqlite3.connect(t3_db)
    conn.execute(
        "UPDATE orchestration_v2_projection_turn_items SET payload_json = ? "
        "WHERE turn_item_id = ?",
        (json.dumps({"type": "user_message", "text": "Edited in place"}), "t3-0001-0"),
    )
    conn.commit()
    conn.close()
    _settle(t3_db)
    r1 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert r1["incremental"]["files_built"] == 1
    assert b"Edited in place" in b"".join(_md_tree(out / "open" / _MACHINE).values())
    _assert_matches_full(home, out, r1, tmp_path, sources=srcs)

    # 2. Model change in provider_sessions
    conn = sqlite3.connect(t3_db)
    conn.execute(
        "UPDATE orchestration_v2_projection_provider_sessions SET executed_model = ? "
        "WHERE thread_id = ?",
        ("model-updated", "t3-0002"),
    )
    conn.commit()
    conn.close()
    _settle(t3_db)
    r2 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert r2["incremental"]["files_built"] == 1
    _assert_matches_full(home, out, r2, tmp_path, sources=srcs)

    # 3. Project workspace_root update
    moved = tmp_path / "ws-moved"
    moved.mkdir()
    conn = sqlite3.connect(t3_db)
    conn.execute(
        "UPDATE projection_projects SET workspace_root = ? WHERE project_id = ?",
        (str(moved), "p3"),
    )
    conn.commit()
    conn.close()
    _settle(t3_db)
    r3 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert r3["incremental"]["files_built"] == 1
    _assert_matches_full(home, out, r3, tmp_path, sources=srcs)

    # 4. Row DELETE
    conn = sqlite3.connect(t3_db)
    conn.execute(
        "DELETE FROM orchestration_v2_projection_turn_items WHERE turn_item_id = ?",
        ("t3-0000-1",),
    )
    conn.commit()
    conn.close()
    _settle(t3_db)
    r4 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=srcs, cache_dir=cache,
    )
    assert r4["incremental"]["files_built"] == 1
    _assert_matches_full(home, out, r4, tmp_path, sources=srcs)


def test_consecutive_frozen_runs_keep_mirror_safe_and_avoid_full_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspaces, _t3_db = _build_mixed_home(tmp_path, n_per_source=8)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({"transcripts": {"workers": 1}})
    first = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert first["complete"]

    bad = (home / ".codex" / "sessions" / "2026" / "12" / "10"
           / f"rollout-2026-12-10T15-00-00-{_sid(999)}.jsonl")
    bad.write_bytes(b'{"partial":')
    _settle(bad)

    f1 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not f1["complete"] and f1["open_frozen"] and f1["unreadable"] == 1
    # Cache validity stays '0' so require_warm refuses to run.
    tc = TranscriptCache(cache_file(cache, out, _MACHINE))
    try:
        assert tc.meta()["valid"] == "0"
    finally:
        tc.close()
    skipped = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache, require_warm=True,
    )
    assert skipped["skipped"] == "cold"

    reads = {"n": 0}
    orig_t3 = T3CodeAdapter.read_chat
    orig_ag = AntigravityAdapter.read_chat
    monkeypatch.setattr(T3CodeAdapter, "read_chat", lambda self, *a, **k: (
        reads.__setitem__("n", reads["n"] + 1) or orig_t3(self, *a, **k)
    ))
    monkeypatch.setattr(AntigravityAdapter, "read_chat", lambda self, *a, **k: (
        reads.__setitem__("n", reads["n"] + 1) or orig_ag(self, *a, **k)
    ))
    f_idle = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not f_idle["complete"] and f_idle["open_frozen"] and f_idle["unreadable"] == 1
    assert not f_idle["incremental"]["warm"]
    assert f_idle["incremental"]["files_built"] == 0
    assert f_idle["incremental"]["files_reused"] == 32
    assert reads["n"] == 0

    # Also append a healthy Claude session while frozen: it must wait until recovery.
    cc0 = home / ".claude" / "projects" / "-ws-0" / "cc-0000.jsonl"
    cc0.write_text(
        cc0.read_text(encoding="utf-8")
        + json.dumps({"type": "user", "sessionId": "cc-0000", "cwd": str(workspaces[0]),
                      "uuid": "cc-0000-late", "timestamp": "2026-12-10T16:00:00Z",
                      "message": {"role": "user", "content": "Deferred update"}}) + "\n",
        encoding="utf-8",
    )
    _settle(cc0)

    f2 = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not f2["complete"] and f2["open_frozen"] and f2["unreadable"] == 1
    assert not f2["incremental"]["warm"]
    assert f2["incremental"]["files_built"] == 1
    assert f2["incremental"]["files_reused"] == 31
    assert reads["n"] == 0
    assert b"Deferred update" not in b"".join(_md_tree(out / "open" / _MACHINE).values())

    # Remove the unreadable file: the deferred update publishes cleanly and matches full.
    bad.unlink()
    recovered = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert recovered["complete"] and not recovered["open_frozen"]
    assert b"Deferred update" in b"".join(_md_tree(out / "open" / _MACHINE).values())
    _assert_matches_full(home, out, recovered, tmp_path)


def test_workspace_aliases_resolve_without_accepting_opaque_strings(tmp_path: Path) -> None:
    home, out = tmp_path / "home", tmp_path / "out"
    ws_cx, ws_t3 = tmp_path / "codex-proj", tmp_path / "t3-proj"
    ws_cx.mkdir()
    ws_t3.mkdir()

    # Codex session_meta using workspace_root instead of cwd
    cx = (home / ".codex" / "sessions" / "2026" / "12" / "10"
          / f"rollout-2026-12-10T09-00-00-{_sid(10)}.jsonl")
    cx.parent.mkdir(parents=True, exist_ok=True)
    cx_rows = [
        {"timestamp": "2026-12-10T09:00:00Z", "type": "session_meta",
         "payload": {"id": _sid(10), "workspace_root": str(ws_cx), "instructions": ""}},
        {"timestamp": "2026-12-10T09:00:01Z", "type": "response_item",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "Alias test"}]}},
    ]
    cx.write_text("".join(json.dumps(r) + "\n" for r in cx_rows), encoding="utf-8")

    # Codex session_meta with opaque string must remain unknown
    cx_bad = (home / ".codex" / "sessions" / "2026" / "12" / "10"
              / f"rollout-2026-12-10T09-00-00-{_sid(11)}.jsonl")
    cx_bad_rows = [
        {"timestamp": "2026-12-10T09:00:00Z", "type": "session_meta",
         "payload": {"id": _sid(11), "workspace_root": "opaque-id", "instructions": ""}},
        {"timestamp": "2026-12-10T09:00:01Z", "type": "response_item",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "Unknown test"}]}},
    ]
    cx_bad.write_text("".join(json.dumps(r) + "\n" for r in cx_bad_rows), encoding="utf-8")

    # T3 threads table with cwd column and no project_id match
    t3_db = home / ".t3" / "userdata" / "statev2.sqlite"
    t3_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(t3_db)
    conn.executescript(
        """
        CREATE TABLE orchestration_v2_projection_threads (
            thread_id TEXT, project_id TEXT, title TEXT, cwd TEXT
        );
        CREATE TABLE orchestration_v2_projection_turn_items (
            turn_item_id TEXT, thread_id TEXT, run_id TEXT, node_id TEXT,
            provider_thread_id TEXT, provider_turn_id TEXT, parent_item_id TEXT,
            ordinal INT, type TEXT, status TEXT, updated_at TEXT, payload_json TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?, ?)",
        ("t-ok", None, "Alias T3", str(ws_t3)),
    )
    conn.execute(
        "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?, ?)",
        ("t-opaque", None, "Opaque T3", "not-a-path"),
    )
    for tid in ("t-ok", "t-opaque"):
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"{tid}-0", tid, "r1", "n1", "pt", "tu", None, 0, "user_message", "completed",
             "2026-12-10T10:00:00Z", json.dumps({"type": "user_message", "text": tid})),
        )
    conn.commit()
    conn.close()

    res = tr.export_transcripts(
        config_from_mapping({}), out, roots=[home], time_zone="UTC",
        machine=_MACHINE, sources=("codex", "t3_code"),
    )
    assert res["complete"] and res["conversations"]["open"] == 2
    assert res["open_unknown_workspaces"] == {}
    assert res["not_written"] == {"unknown_workspace": 2}


def test_modified_src_modules_stay_stdlib_only() -> None:
    import sys

    root = Path(__file__).resolve().parents[2] / "src"
    stdlib = set(sys.stdlib_module_names)
    for rel in (
        "aitopsy/transcripts.py",
        "aitopsy/transcripts_cache.py",
        "aitopsy/sources/_base.py",
        "aitopsy/sources/antigravity.py",
        "aitopsy/sources/t3_code.py",
        "aitopsy/sources/codex.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in stdlib or top == "aitopsy", (rel, top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in stdlib or top == "aitopsy", (rel, top)
