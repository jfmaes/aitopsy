"""Golden host-schema + snapshot regressions (Astra H3/H7/M15, Mythos H2/H10): drifted T3
wrapper collapse via ``adapter.links()``, OpenCode v2 + legacy dual tables, VS Code
``.jsonl`` sessions, probe/ingest root parity, and 0700/0600 snapshot permissions."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd

from aitopsy.paths import resolve_paths

DRIFTED = [(role, f"(T3) {text}".replace("three attempts", "3 attempts"))
           for role, text in fr.CODEX_DIALOG]
OPENCODE_DDL = (
    "CREATE TABLE session (id TEXT, parent_id TEXT, title TEXT, directory TEXT)",
    "CREATE TABLE message (id TEXT, session_id TEXT, time_created INT, data TEXT)",
    "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INT, data TEXT)",
    "CREATE TABLE session_v2 (id TEXT, parent_id TEXT, fork_session_id TEXT, title TEXT, "
    "directory TEXT, model TEXT)",
    "CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT, seq INT, "
    "time_created INT, data TEXT)",
    "CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INT, type TEXT, "
    "call_id TEXT, data TEXT)",
)


def _j(obj: Any) -> str:
    return json.dumps(obj)


def opencode_db(home: Path) -> Path:
    """OpenCode store holding a legacy-only, a legacy+v2 overlapping, and a v2-only session."""
    tool = {"type": "tool", "name": "bash", "state": {
        "status": "completed", "input": {"command": "pytest -q tests/test_cache.py"},
        "content": [{"type": "text", "text": "1 failed in tests/test_cache.py"}],
        "metadata": {"exit": 1}}}
    rows: dict[str, list[tuple]] = {
        "session": [("oc-legacy", None, "Legacy", "/srv/cache"),
                    ("oc-both", None, "Old title", "/srv/cache")],
        "message": [("lm1", "oc-legacy", 1, _j({"role": "user"}))],
        "part": [("lp1", "lm1", "oc-legacy", 1,
                  _j({"type": "text", "text": "legacy question about the cache warmup job"}))],
        "session_v2": [("oc-both", None, None, "New title", "/srv/cache",
                        _j({"providerID": "prov", "id": "model-a"}))],
        "session_message": [
            ("m1", "oc-both", "user", 1, 1, _j({"text": "why does warm_cache fail in "
                                                 "tests/test_cache.py", "time": {"created": 1}})),
            ("m2", "oc-both", "assistant", 2, 2, _j({"content": []})),
        ],
        "session_part": [
            ("m2", "oc-both", 0, "text", None,
             _j({"type": "text", "text": "warm_cache reads a stale fixture; regenerating it."})),
            ("m2", "oc-both", 1, "tool", "c1", _j(tool)),
        ],
    }
    path = home / ".local" / "share" / "opencode" / "opencode.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        for ddl in OPENCODE_DDL:
            db.execute(ddl)
        for table, values in rows.items():
            for value in values:
                db.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(value))})", value)
    db.close()
    return path


def vscode_session(home: Path) -> Path:
    """A VS Code ``chatSessions/*.jsonl`` mutation journal next to a never-read state DB."""
    chats = home / ".config" / "Code" / "User" / "workspaceStorage" / "ws1" / "chatSessions"
    chats.mkdir(parents=True)
    (chats.parent / "state.vscdb").write_bytes(b"SQLite format 3\0" + b"\0" * 100)
    journal = [
        {"kind": 0, "v": {"sessionId": "vs-1", "requests": []}},
        {"kind": 2, "k": ["requests"], "v": [{"message": {"text": "draft"}, "response": []}]},
        {"kind": 1, "k": ["requests", 0, "message"],
         "v": {"text": "how do I configure ruff_line_length in pyproject"}},
        {"kind": 2, "k": ["requests", 0, "response"],
         "v": [{"value": "Set ruff_line_length under tool.ruff in pyproject.toml."}]},
    ]
    path = chats / "vs-1.jsonl"
    path.write_text("".join(_j(op) + "\n" for op in journal), encoding="utf-8")
    return path


def _ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def test_host_schemas_flow_end_to_end_into_the_blackboard(tmp_path: Path) -> None:
    home = tmp_path / "home"
    fr.codex_rollout(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    fr.t3_statev2(home, "t3-drift", fr.SESSION_CODEX, DRIFTED)  # wrapper text drifted
    opencode_db(home)
    vscode_session(home)
    cli = gd.pull_cli(tmp_path)

    probe = cli("probe", "--root", str(home), "--offline", "--no-record")
    probed = {c["adapter_id"] for c in probe["stores"]["candidates"] if c["status"] == "READY"}
    plan = cli("plan-run", "--root", str(home))
    ingested = {s["adapter_id"] for s in plan["ingest"]["stores"] if s["status"] == "READY"}
    assert probed == ingested  # probe and ingest share one hermetic root resolver
    assert {"codex", "t3_code", "opencode", "vscode_chat"} <= ingested
    assert not plan["ingest"]["unparseable"] and plan["ingest"]["collapsed_links"] >= 1

    state = cli.state_dir
    board, proj = _ro(state / "blackboard.sqlite"), _ro(state / "projection.sqlite")
    try:
        convs = {r["conv_id"]: dict(r) for r in board.execute(
            "SELECT c.conv_id, c.native_id, c.harness, c.model, c.project_key, c.turn_count, "
            "c.metadata_json, s.adapter_id FROM conversations c "
            "JOIN source_stores s ON s.store_id = c.store_id")}
        by_native = {v["native_id"]: v for v in convs.values()}
        # 1) The drifted T3 wrapper merged onto the native Codex chat: one session. Its
        #    uniformly decorated "(T3) " copies collapse onto the native turns, but the copy
        #    whose content changed ("three attempts" -> "3 attempts") is not a proven copy of
        #    the native turn: it stays its own turn instead of being silently merged away.
        codex = next(v for v in convs.values() if v["adapter_id"] == "codex")
        assert "t3-drift" not in by_native and codex["turn_count"] == len(fr.CODEX_DIALOG) + 1
        assert len(json.loads(codex["metadata_json"])["source_conv_ids"]) == 2
        texts = [r[0] for r in proj.execute("SELECT text FROM projection_turns WHERE conv_id = ?",
                                            (codex["conv_id"],))]
        assert len(texts) == len(fr.CODEX_DIALOG) + 1
        assert all(t in texts for _r, t in fr.CODEX_DIALOG)  # native text preferred
        assert [t for t in texts if "(T3)" in t] == [DRIFTED[1][1]]
        assert codex["project_key"].startswith("net-")  # <basename>-<hash8> compartment
        # 2) OpenCode: the id present in both table generations is listed once (v2 wins).
        oc = {n: v for n, v in by_native.items() if v["adapter_id"] == "opencode"}
        assert sorted(oc) == ["oc-both", "oc-legacy"]
        assert oc["oc-both"]["model"] == "prov/model-a" and oc["oc-both"]["harness"] == "opencode"
        metas = [json.loads(r[0]) for r in board.execute(
            "SELECT meta_json FROM events WHERE conv_id = ? ORDER BY turn_index",
            (oc["oc-both"]["conv_id"],))]
        assert any(m.get("command") == "pytest -q tests/test_cache.py" for m in metas)
        assert any(m.get("exit_code") == 1 for m in metas)  # full tool telemetry persisted
        # 3) VS Code: the .jsonl journal is replayed; the draft request never survives.
        vs = by_native["vs-1"]
        vs_text = " ".join(r[0] for r in proj.execute(
            "SELECT text FROM projection_turns WHERE conv_id = ?", (vs["conv_id"],)))
        assert "ruff_line_length" in vs_text and "draft" not in vs_text
        assert vs["project_key"].startswith("ws1-")  # workspace hint -> <basename>-<hash8>
    finally:
        board.close()
        proj.close()

    # 4) Snapshots are private (Astra H7 / Mythos H10): the root is 0700 and every frozen
    #    entry carries no group/other bits (frozen copies are read-only 0500/0400).
    snaps = resolve_paths(state_dir=state, config=cli.config, env={}).snapshots_dir
    if os.name == "posix":
        assert stat.S_IMODE(snaps.stat().st_mode) == 0o700
    entries = list(snaps.rglob("*"))
    assert any(p.is_file() for p in entries) and any(p.is_dir() for p in entries)
    for path in entries:
        mode = stat.S_IMODE(path.lstat().st_mode)
        if os.name == "posix":
            assert mode & 0o077 == 0, (str(path.relative_to(snaps)), oct(mode))
        elif path.is_file():
            assert not mode & stat.S_IWRITE
        assert mode & 0o400, (str(path.relative_to(snaps)), oct(mode))

    gd.drain_queue(cli)
    run = gd.finish_run(cli, plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    verify = cli("verify", "--level", "all")
    assert verify["ok"] and verify["accounting"]["UNACCOUNTED"] == 0
