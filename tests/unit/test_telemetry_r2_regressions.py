"""Round-2 4-eyes adversarial regression suite for enriched telemetry & transcripts.

Reproduces and guards every P0/P1/P2 privacy, withdrawal, MCP, pagination, and adapter
finding from Round-2 cross-model verification. All fixtures are 100% synthetic.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

from aitopsy import telemetry
from aitopsy.config import config_from_mapping
from aitopsy.errors import AitopsyError, PolicyBlockedError, UsageError
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_mcp import TranscriptStore

SYNTH_SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
TOOL_CANARY = "PROSE-HIDDEN-CMD-CANARY"
HIDDEN_CANARY = "DECLARED-HIDDEN-CANARY"


def _cfg() -> Any:
    return config_from_mapping({})


def _ws(tmp_path: Path, *parts: str) -> Path:
    p = tmp_path.joinpath("work", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _claude_chat(
    home: Path,
    sid: str,
    cwd: Path | str,
    rows: list[dict[str, Any]],
    *,
    folder: str = "-work-app",
) -> Path:
    p = home / ".claude" / "projects" / folder / f"{sid}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in enumerate(rows):
        out.append(
            json.dumps(
                {
                    "sessionId": sid,
                    "uuid": r.get("uuid", f"{sid}-{i}"),
                    "timestamp": r.get("timestamp", f"2026-02-01T12:{i:02d}:00Z"),
                    "cwd": str(cwd),
                    **r,
                }
            )
        )
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return p


def test_p0_default_prose_omits_tool_inputs_and_web_search_result_not_prose(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "app")
    _claude_chat(
        home,
        "91000001-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Run a check please"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Checking now."},
                        {
                            "type": "tool_use",
                            "id": "tu1",
                            "name": "Bash",
                            "input": {"command": f"echo {TOOL_CANARY}"},
                        },
                    ],
                },
            },
            # Hidden message carrying a command: command MUST NOT leak even in --detail full!
            {
                "type": "assistant",
                "hidden": True,
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_hid",
                            "name": "Bash",
                            "input": {"command": f"echo {HIDDEN_CANARY}"},
                        }
                    ],
                },
            },
            # Standalone web_search_tool_result in assistant turn: NOT visible assistant prose!
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srv_1",
                            "content": "WEB_SEARCH_RAW_RESULT_BODY",
                        }
                    ],
                },
            },
        ],
    )
    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res["complete"] is True
    open_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file()
    )
    assert TOOL_CANARY.encode() not in open_bytes
    assert HIDDEN_CANARY.encode() not in open_bytes
    assert b"WEB_SEARCH_RAW_RESULT_BODY" not in open_bytes

    store = TranscriptStore(tmp_path / "out" / "open")
    evs = store.query_events()["events"]
    assert all("command" not in e and "target_path" not in e and "err_sig" not in e for e in evs)

    # Even in --detail full, the hidden message's command MUST NOT appear in open/!
    export_transcripts(
        _cfg(),
        tmp_path / "out_full",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
        detail="full",
    )
    full_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out_full" / "open").rglob("*") if p.is_file()
    )
    assert HIDDEN_CANARY.encode() not in full_bytes


def test_p0_hidden_content_never_becomes_exportable_reasoning(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "agproj")
    # 1. Antigravity PLANNER_RESPONSE with hidden:true row and hidden:true part
    ag_log = (
        home
        / ".gemini"
        / "antigravity"
        / "brain"
        / "conv-ag-1"
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    ag_log.parent.mkdir(parents=True, exist_ok=True)
    ag_rows = [
        {
            "step_index": 1,
            "type": "USER_INPUT",
            "created_at": "2026-02-01T10:00:00Z",
            "cwd": str(ws),
            "content": "Hello",
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-02-01T10:01:00Z",
            "model": "gemini-4-carbon",
            "thinking": "REAL_AG_THOUGHT",
            "parts": [
                {"text": "PART_HIDDEN_AG_SECRET", "hidden": True},
                {"text": "Visible reply from planner."},
            ],
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-02-01T10:02:00Z",
            "model": "gemini-4-carbon",
            "hidden": True,
            "content": "ROW_HIDDEN_AG_SECRET",
        },
    ]
    ag_log.write_text("\n".join(json.dumps(r) for r in ag_rows) + "\n", encoding="utf-8")

    # 2. Claude redacted_reasoning block
    _claude_chat(
        home,
        "91000002-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Check redacted"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "content": [
                        {"type": "redacted_reasoning", "thinking": "REDACTED_REASONING_BODY"},
                        {"type": "text", "text": "Visible Claude answer."},
                    ],
                },
            },
        ],
    )

    export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("antigravity", "claude_code"),
        detail="full",
    )
    open_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file()
    )
    assert b"REAL_AG_THOUGHT" in open_bytes
    assert b"PART_HIDDEN_AG_SECRET" not in open_bytes
    assert b"ROW_HIDDEN_AG_SECRET" not in open_bytes
    assert b"REDACTED_REASONING_BODY" not in open_bytes


def test_p0_opencode_hidden_text_gemini_checkpoint_thought_and_t3_gemini_models(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "poly")

    # 1. OpenCode v2 SQLite with hidden:true text part
    oc_db = home / ".local" / "share" / "opencode" / "opencode.db"
    oc_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(oc_db))
    conn.executescript(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, title TEXT, directory TEXT, "
        "parent_id TEXT, fork_session_id TEXT, model TEXT);\n"
        "CREATE TABLE session_message ("
        "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, "
        "seq INT, time_created INT, data TEXT);\n"
        "CREATE TABLE session_part ("
        "id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, "
        "ordinal INT, type TEXT, call_id TEXT, data TEXT);\n"
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES "
        "('s1', 'Demo', ?, NULL, NULL, 'anthropic/claude-sonnet-4-6')",
        (str(ws),),
    )
    conn.execute(
        "INSERT INTO session_message VALUES "
        "('m1', 's1', 'user', 1, 1769900000, '{\"text\":\"hi\"}')"
    )
    conn.execute(
        "INSERT INTO session_part VALUES "
        "('p1', 'm1', 's1', 0, 'text', NULL, '{\"type\":\"text\",\"text\":\"hi\"}')"
    )
    conn.execute(
        "INSERT INTO session_message VALUES ('m2', 's1', 'assistant', 2, 1769900010, '{}')"
    )
    conn.execute(
        "INSERT INTO session_part VALUES ('p2', 'm2', 's1', 0, 'text', NULL, "
        '\'{"type":"text","hidden":true,"text":"OPENCODE_HIDDEN_PART"}\')'
    )
    conn.execute(
        "INSERT INTO session_part VALUES ('p3', 'm2', 's1', 1, 'text', NULL, "
        '\'{"type":"text","text":"Visible OpenCode reply."}\')'
    )
    conn.commit()
    conn.close()

    # 2. Gemini CLI checkpoint with thought:true part AND local model in session
    gem_dir = home / ".gemini" / "tmp" / "projhash" / "chats"
    gem_dir.mkdir(parents=True, exist_ok=True)
    (home / ".gemini" / "tmp" / "projhash" / "checkpoint-1.json").write_text(
        json.dumps(
            [
                {"role": "user", "parts": [{"text": "Solve it"}]},
                {
                    "role": "model",
                    "model": "gemini-2.5-pro",
                    "parts": [
                        {"thought": True, "text": "GEMINI_CHECKPOINT_THOUGHT"},
                        {"text": "Visible Gemini checkpoint reply."},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (gem_dir / "session-local.json").write_text(
        json.dumps(
            {
                "sessionId": "gem-loc-1",
                "messages": [
                    {"id": "1", "type": "user", "content": "local prompt"},
                    {
                        "id": "2",
                        "type": "gemini",
                        "model": "deepseek-r1-local",
                        "content": "GEMINI_LOCAL_MODEL_REPLY",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 3. T3 Code SQLite with local model on turn/session
    t3_db = home / ".t3" / "userdata" / "state.sqlite"
    t3_db.parent.mkdir(parents=True, exist_ok=True)
    tconn = sqlite3.connect(str(t3_db))
    tconn.executescript(
        "CREATE TABLE projection_threads ("
        "thread_id TEXT PRIMARY KEY, title TEXT, worktree_path TEXT);\n"
        "CREATE TABLE projection_thread_sessions ("
        "session_id TEXT PRIMARY KEY, thread_id TEXT, provider_session_id TEXT, model TEXT);\n"
        "CREATE TABLE projection_thread_messages ("
        "message_id TEXT PRIMARY KEY, thread_id TEXT, turn_id TEXT, "
        "role TEXT, text TEXT, created_at TEXT);\n"
    )
    tconn.execute("INSERT INTO projection_threads VALUES ('t3-loc', 'T3 Local', ?)", (str(ws),))
    tconn.execute(
        "INSERT INTO projection_thread_sessions VALUES ('ps1', 't3-loc', NULL, 'deepseek-coder-v3')"
    )
    tconn.execute(
        "INSERT INTO projection_thread_messages VALUES "
        "('tm1', 't3-loc', 'tu1', 'user', 'hello t3', '2026-02-01T10:00:00Z')"
    )
    tconn.execute(
        "INSERT INTO projection_thread_messages VALUES "
        "('tm2', 't3-loc', 'tu1', 'assistant', 'T3_LOCAL_MODEL_REPLY', '2026-02-01T10:01:00Z')"
    )
    tconn.commit()
    tconn.close()

    hide = tmp_path / "hide.txt"
    hide.write_text("model: *deepseek*\n", encoding="utf-8")
    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        hide_list=hide,
        time_zone="UTC",
        machine="box",
        sources=("opencode", "gemini_cli", "t3_code"),
        isolated="open",
    )
    assert res["complete"] is True
    open_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file()
    )
    assert b"OPENCODE_HIDDEN_PART" not in open_bytes
    assert b"GEMINI_CHECKPOINT_THOUGHT" not in open_bytes
    assert b"GEMINI_LOCAL_MODEL_REPLY" not in open_bytes
    assert b"T3_LOCAL_MODEL_REPLY" not in open_bytes
    assert res["hidden"].get("local_model", 0) == 2


def test_p0_explicit_codex_fork_propagates_h_mask_and_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "forkws")
    r_parent = (
        home / ".codex" / "sessions" / "2025" / "12" / "31" / "rollout-2025-12-31T10-00-00-p1.jsonl"
    )
    r_child = (
        home / ".codex" / "sessions" / "2026" / "01" / "02" / "rollout-2026-01-02T10-00-00-c1.jsonl"
    )
    r_parent.parent.mkdir(parents=True, exist_ok=True)
    r_child.parent.mkdir(parents=True, exist_ok=True)

    r_parent.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2025-12-31T10:00:00Z",
                        "type": "session_meta",
                        "payload": {"id": "p1", "cwd": str(ws), "model": "deepseek-local"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2025-12-31T10:00:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "SHARED_SHORT_FORK_PROMPT"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2025-12-31T10:00:02Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Parent short reply."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r_child.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-01-02T10:00:00Z",
                        "type": "session_meta",
                        "payload": {
                            "id": "c1",
                            "forked_from_id": "p1",
                            "cwd": str(ws),
                            "model": "gpt-5",
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-01-02T10:00:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "SHARED_SHORT_FORK_PROMPT"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-01-02T10:00:02Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Child hosted reply."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hide = tmp_path / "hide.txt"
    hide.write_text("model: *deepseek*\n", encoding="utf-8")
    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        hide_list=hide,
        time_zone="UTC",
        machine="box",
        sources=("codex",),
    )
    assert res["conversations"] == {"open": 0, "hidden": 2}
    assert not (tmp_path / "out" / "open" / "box").exists()


def test_p0_secret_workspace_slug_machine_name_and_pre_build_policy_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    secret_ws = _ws(tmp_path, SYNTH_SECRET)
    _claude_chat(
        home,
        "91000003-1111-4111-8111-111111111111",
        secret_ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Hello workspace"}},
            {
                "type": "assistant",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": "Hi"},
            },
        ],
    )
    # Secret or IP in --machine MUST be rejected!
    with pytest.raises(UsageError):
        export_transcripts(
            _cfg(),
            tmp_path / "out_bad",
            roots=[home],
            time_zone="UTC",
            machine=SYNTH_SECRET,
            sources=("claude_code",),
        )

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res["complete"] is True
    for p in (tmp_path / "out" / "open").rglob("*"):
        assert SYNTH_SECRET not in str(p)
        if p.is_file():
            assert SYNTH_SECRET.encode() not in p.read_bytes()

    # PolicyBlockedError during model sanitization moves chat to H_MASK instead of crashing!
    real_san = telemetry.sanitize

    def fail_on_model(val: str, *, hosts: bool = True, secrets: bool = True) -> Any:
        if "claude-sonnet-4-6" in val:
            raise PolicyBlockedError("model failed to converge")
        return real_san(val, hosts=hosts, secrets=secrets)

    monkeypatch.setattr(telemetry, "sanitize", fail_on_model)
    res2 = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res2["conversations"] == {"open": 0, "hidden": 1}
    assert res2["hidden"] == {"masking": 1}
    assert not (tmp_path / "out" / "open" / "box").exists()


def test_p0_withdrawal_unwritable_dir_frozen_stale_db_and_token_overflow(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "withdraw")
    p1 = _claude_chat(
        home,
        "91000004-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Chat one"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "usage": {"input_tokens": 2**63},  # overflow value MUST NOT crash!
                    "content": "WITHDRAWN_ONE_CANARY",
                },
            },
        ],
    )
    _claude_chat(
        home,
        "91000005-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Chat two"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "KEEP_TWO",
                },
            },
        ],
    )
    out = tmp_path / "out"
    r1 = export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",)
    )
    assert r1["conversations"] == {"open": 2, "hidden": 0}

    # Case A: Externally remove chat 1's .md + day file, mark chat 1 /private, add corrupt chat 3.
    # Frozen run MUST still delete open/box/telemetry.sqlite because it holds withdrawn chat 1!
    for md in list((out / "open" / "box").rglob("*.md")):
        if "WITHDRAWN_ONE_CANARY" in md.read_text(encoding="utf-8") or "days" in md.parts:
            md.unlink()
    _claude_chat(
        home,
        "91000004-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "/private\nChat one"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "WITHDRAWN_ONE_CANARY",
                },
            },
        ],
    )
    bad = p1.parent / "91000006-1111-4111-8111-111111111111.jsonl"
    bad.write_text("{corrupt_json\n", encoding="utf-8")

    r_frozen = export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",)
    )
    assert r_frozen["open_frozen"] is True
    assert not (out / "open" / "box" / telemetry.TELEMETRY_DB_NAME).exists()
    bad.unlink()

    # Case B (POSIX): read-only dir blocking telemetry.sqlite unlink MUST NOT silently succeed!
    if os.name != "nt":
        _claude_chat(
            home,
            "91000004-1111-4111-8111-111111111111",
            ws,
            [
                {"type": "user", "message": {"role": "user", "content": "Chat one open again"}},
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": "OPEN_AGAIN",
                    },
                },
            ],
        )
        export_transcripts(
            _cfg(), out, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",)
        )
        box_dir = out / "open" / "box"
        assert (box_dir / telemetry.TELEMETRY_DB_NAME).is_file()
        _claude_chat(
            home,
            "91000004-1111-4111-8111-111111111111",
            ws,
            [
                {"type": "user", "message": {"role": "user", "content": "/private\nWithdraw"}},
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": "OPEN_AGAIN",
                    },
                },
            ],
        )
        os.chmod(box_dir, stat.S_IRUSR | stat.S_IXUSR)
        try:
            with pytest.raises((OSError, AitopsyError)):
                export_transcripts(
                    _cfg(),
                    out,
                    roots=[home],
                    time_zone="UTC",
                    machine="box",
                    sources=("claude_code",),
                )
        finally:
            os.chmod(box_dir, stat.S_IRWXU)


def test_p0_mcp_mixed_root_generation_restored_mtime_corrupt_int_and_pagination(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "mcp")
    # Create 55 conversations sharing the exact same timestamp for pagination check
    for idx in range(55):
        _claude_chat(
            home,
            f"9200{idx:04d}-1111-4111-8111-111111111111",
            ws,
            [
                {
                    "type": "user",
                    "timestamp": "2026-02-10T15:00:00Z",
                    "message": {"role": "user", "content": f"Prompt number {idx:03d}"},
                },
                {
                    "type": "assistant",
                    "timestamp": "2026-02-10T15:00:00Z",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": f"Reply {idx:03d}",
                    },
                },
            ],
        )
    # Also one /private chat so out/hidden exists!
    _claude_chat(
        home,
        "92999999-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "/private\nhidden note"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "SECRET_HIDDEN",
                },
            },
        ],
    )
    out = tmp_path / "out"
    export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="m1", sources=("claude_code",)
    )
    export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="m2", sources=("claude_code",)
    )

    # 1. Mixed root pointing at parent `out` (which contains `hidden/`) MUST raise UsageError!
    with pytest.raises(UsageError):
        TranscriptStore(out)

    store = TranscriptStore(out / "open")

    # 2. Pagination over m1 (55 events sharing ts): 6 pages of 10 -> 55 distinct conv_ids!
    seen_cids: list[str] = []
    for page in range(6):
        r = store.query_events(machine="m1", event_role="assistant", limit=10, offset=page * 10)
        seen_cids.extend(e["conv_id"] for e in r["events"])
    assert len(seen_cids) == 55 and len(set(seen_cids)) == 55

    # 3. Tamper m2's manifest generation to 64 zeros -> MUST skip m2 with partial=True!
    man2 = out / "open" / "m2" / telemetry.TELEMETRY_MANIFEST_NAME
    man2_orig = man2.read_text(encoding="utf-8")
    man2_obj = json.loads(man2_orig)
    man2_obj["generation"] = "0" * 64
    man2.write_text(json.dumps(man2_obj), encoding="utf-8")
    res_gen = store.query_events()
    assert res_gen["partial"] is True and res_gen["machines_queried"] == ["m1"]
    man2.write_text(man2_orig, encoding="utf-8")

    # 4. Warm reader + same-size in-place SQLite edit with restored mtime_ns -> MUST reject!
    assert store.query_events(machine="m2")["partial"] is False
    db2 = out / "open" / "m2" / telemetry.TELEMETRY_DB_NAME
    st2 = db2.stat()
    raw_db2 = bytearray(db2.read_bytes())
    idx_pos = raw_db2.find(b"Reply 001")
    assert idx_pos > 0
    raw_db2[idx_pos : idx_pos + 9] = b"TAMPER001"
    db2.write_bytes(bytes(raw_db2))
    os.utime(db2, ns=(st2.st_atime_ns, st2.st_mtime_ns))
    res_tamper = store.query_events(machine="m2")
    assert res_tamper["partial"] is True and res_tamper["events"] == []

    # 5. Corrupt integer column with valid checksum + generation on m2 -> m1 still succeeds!
    db2.write_bytes(bytes(raw_db2).replace(b"TAMPER001", b"Reply 001"))
    conn2 = sqlite3.connect(str(db2))
    conn2.execute("UPDATE events SET turn_index = 'not-an-int' WHERE rowid = 1")
    conn2.commit()
    conn2.close()
    man2_obj2 = json.loads(man2_orig)
    man2_obj2["db_sha256"] = telemetry._sha256_file(db2)
    man2.write_text(json.dumps(man2_obj2), encoding="utf-8")

    q_res = store.query_events()
    assert (
        q_res["partial"] is True
        and q_res["machines_queried"] == ["m1"]
        and len(q_res["events"]) > 0
    )
    s_res = store.summarize_telemetry()
    assert s_res["partial"] is True and s_res["conversations_matched"] == 55


def test_adapter_edge_cases_blank_first_tokens_hooks_paired_model_and_grok_backend(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "edges")

    # 1. Claude blank-first file + shared message.id + hookInfos command + paired model switch
    cdir = home / ".claude" / "projects" / "-work-edges"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "0000-blank.jsonl").write_bytes(b"")
    _claude_chat(
        home,
        "93000001-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Run tool"}},
            {
                "type": "system",
                "subtype": "stop_hook_summary",
                "hookInfos": [{"command": "python3 /secret/hook_cmd --flag DO_NOT_SHOW_CMD"}],
            },
            # Dominant model: sonnet (3 turns)
            {
                "type": "assistant",
                "message": {
                    "id": "msg_s1",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "s1",
                },
            },
            {
                "type": "assistant",
                "message": {
                    "id": "msg_s2",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "s2",
                },
            },
            # Two streaming lines sharing message.id = msg_opus_1 -> MUST count 10/5 once!
            {
                "type": "assistant",
                "message": {
                    "id": "msg_opus_1",
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [{"type": "thinking", "thinking": "opus thought"}],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "id": "msg_opus_1",
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_op",
                            "name": "Bash",
                            "input": {"command": "true"},
                        }
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_op", "content": "ok"}],
                },
            },
        ],
        folder="-work-edges",
    )

    # 2. Codex call -> output -> token_count delta 8/2
    rollout = (
        home
        / ".codex"
        / "sessions"
        / "2026"
        / "02"
        / "01"
        / "rollout-2026-02-01T10-00-00-cx1.jsonl"
    )
    rollout.parent.mkdir(parents=True, exist_ok=True)
    rollout.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:00Z",
                        "type": "session_meta",
                        "payload": {"id": "cx1", "cwd": str(ws), "model": "gpt-6.3-astra"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "go"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:02Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call",
                            "call_id": "c1",
                            "name": "shell",
                            "arguments": '{"command":"ls"}',
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:03Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call_output",
                            "call_id": "c1",
                            "output": "a.py",
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:04Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {"input_tokens": 8, "output_tokens": 2},
                                "last_token_usage": {"input_tokens": 8, "output_tokens": 2},
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-01T10:00:05Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Done."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Grok Build backend_tool_call
    grok_dir = home / ".grok" / "sessions" / "g1" / "s1"
    grok_dir.mkdir(parents=True, exist_ok=True)
    (grok_dir / "prompt_context.json").write_text(
        json.dumps({"version": 1, "working_directory": str(ws)}), encoding="utf-8"
    )
    (grok_dir / "chat_history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "content": "Search X for news"}),
                json.dumps(
                    {
                        "type": "backend_tool_call",
                        "kind": {
                            "id": "bk1",
                            "tool_type": "web_search",
                            "action": {"query": "news"},
                            "status": "completed",
                        },
                    }
                ),
                json.dumps({"type": "assistant", "model": "grok-4", "content": "Found the news."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code", "codex", "grok_build"),
    )
    assert res["complete"] is True and res["unreadable"] == 0
    open_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file()
    )
    assert b"DO_NOT_SHOW_CMD" not in open_bytes

    store = TranscriptStore(tmp_path / "out" / "open")
    claude_sum = store.summarize_telemetry(harness="claude_code")
    assert claude_sum["token_usage"]["input_tokens"] == 10
    assert claude_sum["token_usage"]["output_tokens"] == 5

    codex_sum = store.summarize_telemetry(harness="codex")
    assert codex_sum["token_usage"]["input_tokens"] == 8
    assert codex_sum["token_usage"]["output_tokens"] == 2

    # Paired tool_result inherited claude-opus-4-6, NOT dominant claude-sonnet-4-6!
    res_ev = store.query_events(harness="claude_code", event_role="tool_result")["events"]
    assert len(res_ev) == 1 and res_ev[0]["model"] == "claude-opus-4-6"

    grok_calls = store.query_events(harness="grok_build", event_role="tool_call")["events"]
    assert len(grok_calls) == 1 and grok_calls[0]["tool_name"] == "web_search"


def test_r3_p0_hidden_plus_thought_and_hidden_tool_calls_never_export(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r3hid")

    # 1. Claude thinking block carrying hidden:true alongside thought:true / type:thinking
    _claude_chat(
        home,
        "94000001-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Hello r3"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "content": [
                        {
                            "type": "thinking",
                            "hidden": True,
                            "thought": True,
                            "thinking": "CC_R3_HIDDEN_THOUGHT",
                        },
                        {"type": "text", "text": "Visible Claude r3."},
                    ],
                },
            },
        ],
    )

    # 2. Antigravity PLANNER_RESPONSE with hidden:true + thought:true + tool_calls + hidden result
    ag_log = (
        home
        / ".gemini"
        / "antigravity"
        / "brain"
        / "conv-ag-r3"
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    ag_log.parent.mkdir(parents=True, exist_ok=True)
    ag_log.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "created_at": "2026-02-01T10:00:00Z",
                    "cwd": str(ws),
                    "content": "Hi ag",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-02-01T10:01:00Z",
                    "model": "gemini-4-carbon",
                    "hidden": True,
                    "thought": True,
                    "thinking": "AG_R3_HIDDEN_THOUGHT",
                    "tool_calls": [
                        {
                            "id": "ag_tc1",
                            "name": "AG_SECRET_TOOL",
                            "args": {"command": "AG_HID_CMD"},
                        }
                    ],
                },
                {
                    "step_index": 3,
                    "type": "GENERIC",
                    "created_at": "2026-02-01T10:02:00Z",
                    "hidden": True,
                    "tool_call_id": "ag_tc1",
                    "text": "AG_R3_HIDDEN_RESULT",
                },
                {
                    "step_index": 4,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-02-01T10:03:00Z",
                    "model": "gemini-4-carbon",
                    "content": "Visible AG r3.",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Gemini CLI session + checkpoint with hidden:true + thought:true + toolCalls/functionCall
    gem_base = home / ".gemini" / "tmp" / "r3gem"
    (gem_base / "chats").mkdir(parents=True, exist_ok=True)
    (gem_base / "chats" / "session-r3.json").write_text(
        json.dumps(
            {
                "sessionId": "gem-r3",
                "messages": [
                    {"id": "1", "type": "user", "content": "Hi gem"},
                    {
                        "id": "2",
                        "type": "gemini",
                        "model": "gemini-2.5-pro",
                        "hidden": True,
                        "thought": True,
                        "content": "GEM_R3_HIDDEN_THOUGHT",
                        "toolCalls": [
                            {
                                "name": "GEM_SECRET_TOOL",
                                "args": {"cmd": "GEM_HID_CMD"},
                                "result": "GEM_HID_RES",
                            }
                        ],
                    },
                    {
                        "id": "3",
                        "type": "gemini",
                        "model": "gemini-2.5-pro",
                        "content": "Visible Gemini session r3.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (gem_base / "checkpoint-r3.json").write_text(
        json.dumps(
            [
                {"role": "user", "parts": [{"text": "Hi ck"}]},
                {
                    "role": "model",
                    "model": "gemini-2.5-pro",
                    "hidden": True,
                    "parts": [
                        {"thought": True, "hidden": True, "text": "GEM_CK_HIDDEN_THOUGHT"},
                        {"functionCall": {"name": "GEM_CK_SECRET_TOOL", "args": {}}},
                    ],
                },
                {"role": "model", "model": "gemini-2.5-pro", "parts": [{"text": "Visible ck."}]},
            ]
        ),
        encoding="utf-8",
    )

    for mode, sub in (("prose", "out_prose"), ("full", "out_full")):
        res = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home],
            time_zone="UTC",
            machine="box",
            sources=("claude_code", "antigravity", "gemini_cli"),
            isolated="open",
            detail=mode,
        )
        assert res["complete"] is True
        blob = b"".join(p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file())
        for canary in (
            b"CC_R3_HIDDEN_THOUGHT",
            b"AG_R3_HIDDEN_THOUGHT",
            b"AG_SECRET_TOOL",
            b"AG_HID_CMD",
            b"AG_R3_HIDDEN_RESULT",
            b"GEM_R3_HIDDEN_THOUGHT",
            b"GEM_SECRET_TOOL",
            b"GEM_HID_CMD",
            b"GEM_HID_RES",
            b"GEM_CK_HIDDEN_THOUGHT",
            b"GEM_CK_SECRET_TOOL",
        ):
            assert canary not in blob, (mode, canary)


def test_r3_p0_frozen_run_invalidates_db_when_single_event_becomes_hidden(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r3froz")
    p1 = _claude_chat(
        home,
        "94000002-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Check status"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Running now."},
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "id"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "WITHDRAWN_TOOL_RESULT_R3",
                        }
                    ],
                },
            },
        ],
    )
    out = tmp_path / "out"
    export_transcripts(
        _cfg(),
        out,
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
        detail="full",
    )
    store = TranscriptStore(out / "open")
    assert store.query_events(query="WITHDRAWN_TOOL_RESULT_R3")["total_matches"] == 1

    # Mark ONLY the tool_result row hidden AND add a corrupt second chat so open_frozen=True.
    # Also revert the Markdown on disk to match or leave it: either way telemetry.sqlite MUST go!
    _claude_chat(
        home,
        "94000002-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Check status"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Running now."},
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "id"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "hidden": True,
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "WITHDRAWN_TOOL_RESULT_R3",
                        }
                    ],
                },
            },
        ],
    )
    # Test even prose mode where Markdown does NOT contain tool_result text!
    out_p = tmp_path / "out_p"
    _claude_chat(
        home,
        "94000003-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Prose status"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Checking."},
                        {
                            "type": "tool_use",
                            "id": "t2",
                            "name": "Bash",
                            "input": {"command": "id"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "is_error": False,
                            "content": "ok",
                        }
                    ],
                },
            },
        ],
    )
    export_transcripts(
        _cfg(), out_p, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",)
    )
    assert (out_p / "open" / "box" / telemetry.TELEMETRY_DB_NAME).is_file()
    # Change tool_result timestamp so prose Markdown bytes stay identical while event row changes!
    _claude_chat(
        home,
        "94000003-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Prose status"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Checking."},
                        {
                            "type": "tool_use",
                            "id": "t2",
                            "name": "Bash",
                            "input": {"command": "id"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-02-01T12:59:00Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "is_error": False,
                            "content": "ok",
                        }
                    ],
                },
            },
        ],
    )
    bad = p1.parent / "94000099-1111-4111-8111-111111111111.jsonl"
    bad.write_text("{corrupt\n", encoding="utf-8")

    rf1 = export_transcripts(
        _cfg(),
        out,
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
        detail="full",
    )
    assert rf1["open_frozen"] is True
    assert not (out / "open" / "box" / telemetry.TELEMETRY_DB_NAME).exists()
    assert store.query_events(query="WITHDRAWN_TOOL_RESULT_R3")["total_matches"] == 0

    rf2 = export_transcripts(
        _cfg(), out_p, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",)
    )
    assert rf2["open_frozen"] is True
    assert not (out_p / "open" / "box" / telemetry.TELEMETRY_DB_NAME).exists()


@pytest.mark.parametrize(
    "bad_machine",
    ["192.0.2.1", "127.0.0.1", "::1", "192-0-2-1", "node.example.org"],
)
def test_r3_p1_machine_rejects_ips_and_fqdns(tmp_path: Path, bad_machine: str) -> None:
    with pytest.raises(UsageError):
        export_transcripts(
            _cfg(),
            tmp_path / "out",
            roots=[tmp_path / "empty"],
            time_zone="UTC",
            machine=bad_machine,
            sources=("claude_code",),
        )


def test_r3_p1_p2_corrupt_delegated_and_model_observed_isolated_and_tokens_saturated(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r3tok")
    cap = 1 << 62
    _claude_chat(
        home,
        "94000010-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Tokens"}},
            {
                "type": "assistant",
                "message": {
                    "id": "m_a",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "usage": {"input_tokens": cap},
                    "content": "One",
                },
            },
            {
                "type": "assistant",
                "message": {
                    "id": "m_b",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "usage": {"input_tokens": cap},
                    "content": "Two",
                },
            },
        ],
    )
    out = tmp_path / "out"
    export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="m1", sources=("claude_code",)
    )
    export_transcripts(
        _cfg(), out, roots=[home], time_zone="UTC", machine="m2", sources=("claude_code",)
    )
    store = TranscriptStore(out / "open")

    # 1. Cross-machine + multi-event token totals saturate at 1 << 62 (never 2**63)!
    s0 = store.summarize_telemetry()
    assert s0["partial"] is False
    assert s0["token_usage"]["input_tokens"] == cap

    # 2. Malformed conversations.delegated on m2 -> BOTH query_events & summarize report partial!
    db2 = out / "open" / "m2" / telemetry.TELEMETRY_DB_NAME
    man2 = out / "open" / "m2" / telemetry.TELEMETRY_MANIFEST_NAME
    man2_orig = json.loads(man2.read_text(encoding="utf-8"))
    raw_orig = db2.read_bytes()

    c = sqlite3.connect(str(db2))
    c.execute("UPDATE conversations SET delegated = 'bad-flag'")
    c.commit()
    c.close()
    man2.write_text(
        json.dumps({**man2_orig, "db_sha256": telemetry._sha256_file(db2)}), encoding="utf-8"
    )
    q_del = store.query_events()
    s_del = store.summarize_telemetry()
    assert q_del["partial"] is True and q_del["machines_queried"] == ["m1"]
    assert s_del["partial"] is True and s_del["machines_queried"] == ["m1"]

    # 3. Restore and corrupt events.model_observed on m2 -> BOTH report partial!
    db2.write_bytes(raw_orig)
    c = sqlite3.connect(str(db2))
    c.execute("UPDATE events SET model_observed = 'bad-obs'")
    c.commit()
    c.close()
    man2.write_text(
        json.dumps({**man2_orig, "db_sha256": telemetry._sha256_file(db2)}), encoding="utf-8"
    )
    q_obs = store.query_events()
    s_obs = store.summarize_telemetry()
    assert q_obs["partial"] is True and q_obs["machines_queried"] == ["m1"]
    assert s_obs["partial"] is True and s_obs["machines_queried"] == ["m1"]


def test_r4_p0_hidden_parent_reasoning_opencode_v1_v2_and_t3(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r4parents")

    # 1. OpenCode v1 JSON storage: hidden parent message + reasoning child part
    oc1_root = home / ".local" / "share" / "opencode" / "storage"
    (oc1_root / "session" / "proj1").mkdir(parents=True, exist_ok=True)
    (oc1_root / "message" / "ses1").mkdir(parents=True, exist_ok=True)
    (oc1_root / "part" / "msg1").mkdir(parents=True, exist_ok=True)
    (oc1_root / "part" / "msg2").mkdir(parents=True, exist_ok=True)
    (oc1_root / "part" / "msg3").mkdir(parents=True, exist_ok=True)
    (oc1_root / "session" / "proj1" / "ses1.json").write_text(
        json.dumps({"id": "ses1", "directory": str(ws), "title": "OC1"}), encoding="utf-8"
    )
    (oc1_root / "message" / "ses1" / "msg1.json").write_text(
        json.dumps({"id": "msg1", "sessionID": "ses1", "role": "user", "time": {"created": 1000}}),
        encoding="utf-8",
    )
    (oc1_root / "part" / "msg1" / "p1.json").write_text(
        json.dumps({"id": "p1", "type": "text", "text": "Hello oc1"}), encoding="utf-8"
    )
    (oc1_root / "message" / "ses1" / "msg2.json").write_text(
        json.dumps(
            {
                "id": "msg2",
                "sessionID": "ses1",
                "role": "assistant",
                "modelID": "claude-sonnet-4-6",
                "hidden": True,
                "thought": True,
                "time": {"created": 2000},
            }
        ),
        encoding="utf-8",
    )
    (oc1_root / "part" / "msg2" / "p2.json").write_text(
        json.dumps(
            {
                "id": "p2",
                "type": "reasoning",
                "thought": True,
                "text": "OC1_HIDDEN_PARENT_REASONING",
            }
        ),
        encoding="utf-8",
    )
    (oc1_root / "message" / "ses1" / "msg3.json").write_text(
        json.dumps(
            {
                "id": "msg3",
                "sessionID": "ses1",
                "role": "assistant",
                "modelID": "claude-sonnet-4-6",
                "time": {"created": 3000},
            }
        ),
        encoding="utf-8",
    )
    (oc1_root / "part" / "msg3" / "p3.json").write_text(
        json.dumps({"id": "p3", "type": "text", "text": "Visible OC1 reply."}), encoding="utf-8"
    )

    # 2. OpenCode v2 SQLite: hidden parent session_message + reasoning child session_part
    oc_db = home / ".local" / "share" / "opencode" / "opencode.db"
    conn = sqlite3.connect(str(oc_db))
    conn.executescript(
        "CREATE TABLE session_v2 ("
        "id TEXT PRIMARY KEY, title TEXT, directory TEXT, "
        "parent_id TEXT, fork_session_id TEXT, model TEXT);\n"
        "CREATE TABLE session_message ("
        "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, "
        "seq INT, time_created INT, data TEXT);\n"
        "CREATE TABLE session_part ("
        "id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, "
        "ordinal INT, type TEXT, call_id TEXT, data TEXT);\n"
    )
    conn.execute(
        "INSERT INTO session_v2 VALUES ('sv2', 'OC2', ?, NULL, NULL, 'claude-sonnet-4-6')",
        (str(ws),),
    )
    conn.execute(
        "INSERT INTO session_message VALUES ('m1', 'sv2', 'user', 1, 1000, '{\"text\":\"hi\"}')"
    )
    conn.execute(
        "INSERT INTO session_part VALUES "
        "('p1', 'm1', 'sv2', 0, 'text', NULL, '{\"type\":\"text\",\"text\":\"hi\"}')"
    )
    conn.execute(
        "INSERT INTO session_message VALUES "
        "('m2', 'sv2', 'assistant', 2, 2000, '{\"hidden\":true,\"thought\":true}')"
    )
    conn.execute(
        "INSERT INTO session_part VALUES ('p2', 'm2', 'sv2', 0, 'reasoning', NULL, "
        '\'{"type":"reasoning","thought":true,"text":"OC2_HIDDEN_PARENT_REASONING"}\')'
    )
    conn.execute("INSERT INTO session_message VALUES ('m3', 'sv2', 'assistant', 3, 3000, '{}')")
    conn.execute(
        "INSERT INTO session_part VALUES ('p3', 'm3', 'sv2', 0, 'text', NULL, "
        '\'{"type":"text","text":"Visible OC2 reply."}\')'
    )
    conn.commit()
    conn.close()

    # 3. T3 Code orchestration_v2_events: hidden outer event container + reasoning inner item
    t3_db = home / ".t3" / "userdata" / "statev2.sqlite"
    t3_db.parent.mkdir(parents=True, exist_ok=True)
    tconn = sqlite3.connect(str(t3_db))
    tconn.executescript(
        "CREATE TABLE orchestration_v2_projection_threads ("
        "thread_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT, model TEXT);\n"
        "CREATE TABLE orchestration_v2_events ("
        "sequence INT PRIMARY KEY, event_id TEXT, thread_id TEXT, "
        "event_type TEXT, payload_json TEXT);\n"
    )
    tconn.execute(
        "INSERT INTO orchestration_v2_projection_threads VALUES "
        "('t3-r4', 'T3 R4', ?, 'claude-sonnet-4-6')",
        (str(ws),),
    )
    tconn.execute(
        "INSERT INTO orchestration_v2_events VALUES (1, 'e1', 't3-r4', 'item', ?)",
        (json.dumps({"item": {"id": "i1", "type": "user_message", "text": "Hello T3"}}),),
    )
    tconn.execute(
        "INSERT INTO orchestration_v2_events VALUES (2, 'e2', 't3-r4', 'item', ?)",
        (
            json.dumps(
                {
                    "hidden": True,
                    "item": {
                        "id": "i2",
                        "type": "reasoning",
                        "thought": True,
                        "text": "T3_HIDDEN_PARENT_REASONING",
                    },
                }
            ),
        ),
    )
    tconn.execute(
        "INSERT INTO orchestration_v2_events VALUES (3, 'e3', 't3-r4', 'item', ?)",
        (
            json.dumps(
                {"item": {"id": "i3", "type": "assistant_message", "text": "Visible T3 reply."}}
            ),
        ),
    )
    tconn.commit()
    tconn.close()

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("opencode", "t3_code"),
        detail="full",
    )
    assert res["complete"] is True
    blob = b"".join(p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file())
    assert b"OC1_HIDDEN_PARENT_REASONING" not in blob
    assert b"OC2_HIDDEN_PARENT_REASONING" not in blob
    assert b"T3_HIDDEN_PARENT_REASONING" not in blob


def test_r4_p0_grok_individually_hidden_tool_and_gemini_log_and_nested_result(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r4tools")

    # 1. Grok Build visible assistant message carrying an individually hidden tool_call
    grok_dir = home / ".grok" / "sessions" / "gr4" / "sr4"
    grok_dir.mkdir(parents=True, exist_ok=True)
    (grok_dir / "prompt_context.json").write_text(
        json.dumps({"version": 1, "working_directory": str(ws)}), encoding="utf-8"
    )
    (grok_dir / "chat_history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "content": "Hi grok"}),
                json.dumps(
                    {
                        "type": "assistant",
                        "model": "grok-4",
                        "content": "Visible Grok reply.",
                        "tool_calls": [
                            {
                                "id": "gtc_hid",
                                "hidden": True,
                                "name": "GROK_HIDDEN_TOOL_NAME",
                                "arguments": '{"secret":"GROK_HIDDEN_TOOL_ARG"}',
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Gemini CLI logs.json hidden entry + session.json nested hidden tool result
    gem_base = home / ".gemini" / "tmp" / "r4gem"
    (gem_base / "chats").mkdir(parents=True, exist_ok=True)
    (gem_base / "logs.json").write_text(
        json.dumps(
            [
                {"sessionId": "glog1", "type": "user", "message": "Visible log prompt"},
                {
                    "sessionId": "glog1",
                    "type": "gemini",
                    "hidden": True,
                    "message": "GEMINI_HIDDEN_LOG_MESSAGE",
                },
                {"sessionId": "glog1", "type": "gemini", "message": "Visible log answer"},
            ]
        ),
        encoding="utf-8",
    )
    (gem_base / "chats" / "session-r4.json").write_text(
        json.dumps(
            {
                "sessionId": "gsess-r4",
                "messages": [
                    {"id": "1", "type": "user", "content": "Run gem tool"},
                    {
                        "id": "2",
                        "type": "gemini",
                        "model": "gemini-2.5-pro",
                        "content": "Running tool.",
                        "toolCalls": [
                            {
                                "name": "read_data",
                                "args": {"k": "v"},
                                "result": {
                                    "hidden": True,
                                    "output": "GEMINI_NESTED_HIDDEN_RESULT",
                                },
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    for mode, sub in (("prose", "out_prose"), ("full", "out_full")):
        res = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home],
            time_zone="UTC",
            machine="box",
            sources=("grok_build", "gemini_cli"),
            isolated="open",
            detail=mode,
        )
        assert res["complete"] is True
        blob = b"".join(p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file())
        assert b"GROK_HIDDEN_TOOL_NAME" not in blob, mode
        assert b"GROK_HIDDEN_TOOL_ARG" not in blob, mode
        assert b"GEMINI_HIDDEN_LOG_MESSAGE" not in blob, mode
        assert b"GEMINI_NESTED_HIDDEN_RESULT" not in blob, mode


def test_r4_p0_codex_hidden_reasoning_block_and_structured_hidden_tool_output(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r4codex")
    rollout = (
        home
        / ".codex"
        / "sessions"
        / "2026"
        / "02"
        / "02"
        / "rollout-2026-02-02T10-00-00-cxr4.jsonl"
    )
    rollout.parent.mkdir(parents=True, exist_ok=True)
    rollout.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:00Z",
                        "type": "session_meta",
                        "payload": {"id": "cxr4", "cwd": str(ws), "model": "gpt-6.3-astra"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Go r4"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:02Z",
                        "type": "response_item",
                        "payload": {
                            "type": "reasoning",
                            "summary": [
                                {
                                    "type": "summary_text",
                                    "hidden": True,
                                    "text": "CODEX_HIDDEN_REASON_BLOCK",
                                },
                                {
                                    "type": "summary_text",
                                    "text": "CODEX_VISIBLE_REASON_BLOCK",
                                },
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:03Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call",
                            "call_id": "c_r4_1",
                            "name": "shell",
                            "arguments": '{"command":"true"}',
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:04Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call_output",
                            "call_id": "c_r4_1",
                            "output": {"hidden": True, "content": "CODEX_STRUCT_HIDDEN_OUT"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:05Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call",
                            "call_id": "c_r4_2",
                            "name": "shell",
                            "arguments": '{"command":"true"}',
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:06Z",
                        "type": "response_item",
                        "payload": {
                            "type": "function_call_output",
                            "call_id": "c_r4_2",
                            "output": json.dumps(
                                {"hidden": True, "content": "CODEX_JSONSTR_HIDDEN_OUT"}
                            ),
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:07Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Done r4."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("codex",),
        detail="full",
    )
    assert res["complete"] is True
    blob = b"".join(p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file())
    assert b"CODEX_VISIBLE_REASON_BLOCK" in blob
    assert b"CODEX_HIDDEN_REASON_BLOCK" not in blob
    assert b"CODEX_STRUCT_HIDDEN_OUT" not in blob
    assert b"CODEX_JSONSTR_HIDDEN_OUT" not in blob


def test_r4_bonus_cursor_vscode_antigravity_and_blocks_visibility(tmp_path: Path) -> None:
    """Cursor, VS Code Chat, Antigravity nested tool results and Anthropic tool_result
    JSON strings fail closed on declared hidden/private blocks in prose and full."""
    home = tmp_path / "home"
    # 1. Cursor composer with hidden bubble + hidden toolFormerData
    cur_dir = home / ".config" / "Cursor" / "User" / "globalStorage"
    cur_dir.mkdir(parents=True)
    conn = sqlite3.connect(cur_dir / "state.vscdb")
    try:
        conn.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value TEXT)")
        composer = {
            "name": "Cursor vis",
            "conversation": [
                {"type": 1, "bubbleId": "b1", "text": "Check cursor"},
                {
                    "type": 2,
                    "bubbleId": "b2",
                    "hidden": True,
                    "thought": True,
                    "text": "CUR_HID_TH",
                },
                {
                    "type": 2,
                    "bubbleId": "b3",
                    "toolFormerData": {
                        "name": "cur_secret_tool",
                        "hidden": True,
                        "rawArgs": '{"command":"echo CUR_HID_ARG"}',
                    },
                },
                {"type": 2, "bubbleId": "b4", "text": "Cursor visible reply."},
            ],
        }
        conn.execute(
            "INSERT INTO cursorDiskKV VALUES ('composerData:c1', ?)",
            (json.dumps(composer),),
        )
        conn.commit()
    finally:
        conn.close()

    # 2. VS Code Copilot Chat with thinking + hidden response items
    vs_dir = home / ".config" / "Code" / "User" / "globalStorage" / "emptyWindowChatSessions"
    vs_dir.mkdir(parents=True)
    (vs_dir / "s1.json").write_text(
        json.dumps(
            {
                "sessionId": "vs1",
                "requests": [
                    {
                        "requestId": "req1",
                        "modelId": "gpt-4o",
                        "timestamp": 1738490400000,
                        "message": {"text": "Check vscode"},
                        "response": [
                            {"kind": "thinking", "value": "VS_GENUINE_THINKING"},
                            {"kind": "thinking", "hidden": True, "value": "VS_HIDDEN_THINKING"},
                            {"value": "VS visible reply."},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 3. Claude Code JSON-encoded hidden tool_result
    cc_dir = home / ".claude" / "projects" / "-tmp-r4b"
    cc_dir.mkdir(parents=True)
    sid = "51000100-2222-4551-8101-121212121299"
    (cc_dir / f"{sid}.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "u1",
                        "sessionId": sid,
                        "cwd": "/tmp/r4b",
                        "timestamp": "2026-02-02T10:00:00Z",
                        "message": {"role": "user", "content": "Run cc"},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "uuid": "a1",
                        "sessionId": sid,
                        "cwd": "/tmp/r4b",
                        "timestamp": "2026-02-02T10:00:01Z",
                        "message": {
                            "role": "assistant",
                            "model": "claude-sonnet-4-6",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "tu_r4b",
                                    "name": "Bash",
                                    "input": {"command": "true"},
                                }
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "u2",
                        "sessionId": sid,
                        "cwd": "/tmp/r4b",
                        "timestamp": "2026-02-02T10:00:02Z",
                        "message": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_r4b",
                                    "content": json.dumps(
                                        {"hidden": True, "output": "CC_JSONSTR_HID_RES"}
                                    ),
                                }
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "uuid": "a2",
                        "sessionId": sid,
                        "cwd": "/tmp/r4b",
                        "timestamp": "2026-02-02T10:00:03Z",
                        "message": {
                            "role": "assistant",
                            "model": "claude-sonnet-4-6",
                            "content": [{"type": "text", "text": "CC done."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for mode, sub in (("prose", "out-p"), ("full", "out-f")):
        res = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home],
            time_zone="UTC",
            machine="box",
            isolated="open",
            sources=("cursor", "vscode_chat", "claude_code"),
            detail=mode,
        )
        assert res["complete"] is True
        blob = b"".join(p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file())
        assert b"CUR_HID_TH" not in blob, mode
        assert b"cur_secret_tool" not in blob, mode
        assert b"CUR_HID_ARG" not in blob, mode
        assert b"VS_HIDDEN_THINKING" not in blob, mode
        assert b"CC_JSONSTR_HID_RES" not in blob, mode
        if mode == "prose":
            assert b"VS_GENUINE_THINKING" not in blob
        else:
            assert b"VS_GENUINE_THINKING" in blob


def test_r5_all_five_visibility_defects(tmp_path: Path) -> None:
    """Round-5 reproductions:
    1. OpenCode v1/v2 redacted_thinking part + state.hidden=true tool input/output
    2. VS Code & ChatGPT nested content.hidden=true
    3. Antigravity, Gemini CLI, VS Code & ChatGPT redacted_thinking never exported in full
    4. visible_tool_output wrapped JSON-encoded hidden object under content/output/response/result
    5. Grok Build tool_result JSON-encoded hidden object
    """
    from aitopsy.sources._util import visible_tool_output

    for wrap_key in ("content", "output", "response", "result"):
        assert visible_tool_output({wrap_key: '{"hidden":true,"text":"R5_WRAP"}'}) == "", wrap_key

    home = tmp_path / "home"

    # 1. OpenCode v1 JSON + v2 SQLite
    oc_json = home / ".local" / "share" / "opencode" / "storage"
    for sub in ("session/proj", "message/s_r5", "part/m_r5"):
        (oc_json / sub).mkdir(parents=True)
    (oc_json / "session/proj/s_r5.json").write_text(
        json.dumps({"id": "s_r5", "title": "OC R5", "directory": "/tmp/oc-r5"}),
        encoding="utf-8",
    )
    (oc_json / "message/s_r5/m_r5.json").write_text(
        json.dumps(
            {
                "id": "m_r5",
                "sessionID": "s_r5",
                "role": "assistant",
                "modelID": "claude-sonnet-4-6",
                "time": {"created": 1738490400000},
            }
        ),
        encoding="utf-8",
    )
    for pid, payload in (
        ("p1", {"id": "p1", "type": "redacted_thinking", "text": "R5_OC1_REDACTED"}),
        (
            "p2",
            {
                "id": "p2",
                "type": "tool",
                "tool": "shell",
                "state": {
                    "hidden": True,
                    "input": {"command": "R5_OC1_INPUT"},
                    "output": "R5_OC1_OUTPUT",
                },
            },
        ),
        ("p3", {"id": "p3", "type": "text", "text": "OC1_R5_VISIBLE"}),
    ):
        (oc_json / f"part/m_r5/{pid}.json").write_text(json.dumps(payload), encoding="utf-8")

    oc_db = home / ".local" / "share" / "opencode" / "opencode.db"
    conn = sqlite3.connect(oc_db)
    try:
        conn.executescript(
            """
            CREATE TABLE session_v2 (
                id TEXT PRIMARY KEY, title TEXT, directory TEXT,
                parent_id TEXT, fork_session_id TEXT, model TEXT
            );
            CREATE TABLE session_message (
                id TEXT PRIMARY KEY, session_id TEXT, type TEXT,
                seq INT, time_created INT, data TEXT
            );
            CREATE TABLE session_part (
                id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
                ordinal INT, type TEXT, call_id TEXT, data TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO session_v2 VALUES ('sv2_r5','OC2 R5','/tmp/oc2-r5',NULL,NULL,'gpt-5')"
        )
        conn.execute(
            "INSERT INTO session_message VALUES ('m2_r5','sv2_r5','assistant',1,1000,'{}')"
        )
        conn.execute(
            "INSERT INTO session_part VALUES ('p1','m2_r5','sv2_r5',0,'redacted_thinking',NULL,?)",
            (json.dumps({"type": "redacted_thinking", "text": "R5_OC2_REDACTED"}),),
        )
        conn.execute(
            "INSERT INTO session_part VALUES ('p2','m2_r5','sv2_r5',1,'tool',NULL,?)",
            (
                json.dumps(
                    {
                        "type": "tool",
                        "name": "shell",
                        "state": {
                            "hidden": True,
                            "input": {"command": "R5_OC2_INPUT"},
                            "output": "R5_OC2_OUTPUT",
                        },
                    }
                ),
            ),
        )
        conn.execute(
            "INSERT INTO session_part VALUES ('p3','m2_r5','sv2_r5',2,'text',NULL,?)",
            (json.dumps({"type": "text", "text": "OC2_R5_VISIBLE"}),),
        )
        conn.commit()
    finally:
        conn.close()

    # 2 & 3. VS Code Chat (nested content.hidden + redacted_thinking)
    vs_dir = home / ".config" / "Code" / "User" / "globalStorage" / "emptyWindowChatSessions"
    vs_dir.mkdir(parents=True)
    (vs_dir / "vs_r5.json").write_text(
        json.dumps(
            {
                "sessionId": "vs_r5",
                "requests": [
                    {
                        "requestId": "rq1",
                        "modelId": "gpt-4o",
                        "timestamp": 1738490400000,
                        "message": {"text": "VS R5 prompt"},
                        "response": [
                            {"content": {"hidden": True, "value": "R5_VS_NESTED_HID"}},
                            {"kind": "redacted_thinking", "value": "R5_VS_REDACTED"},
                            {"value": "VS_R5_VISIBLE"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2 & 3. ChatGPT export (nested content.hidden + redacted_thinking)
    inbox = home / "Downloads"
    inbox.mkdir(parents=True)
    (inbox / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "id": "cgpt_r5",
                    "title": "CGPT R5",
                    "current_node": "n4",
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": ["n1"], "message": None},
                        "n1": {
                            "id": "n1",
                            "parent": "n0",
                            "children": ["n2"],
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 1738490400.0,
                                "content": {"content_type": "text", "parts": ["CGPT prompt"]},
                            },
                        },
                        "n2": {
                            "id": "n2",
                            "parent": "n1",
                            "children": ["n3"],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1738490401.0,
                                "content": {
                                    "content_type": "text",
                                    "hidden": True,
                                    "parts": ["R5_CGPT_NESTED_HID"],
                                },
                            },
                        },
                        "n3": {
                            "id": "n3",
                            "parent": "n2",
                            "children": ["n4"],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1738490402.0,
                                "content": {
                                    "content_type": "redacted_thinking",
                                    "parts": ["R5_CGPT_REDACTED"],
                                },
                            },
                        },
                        "n4": {
                            "id": "n4",
                            "parent": "n3",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1738490403.0,
                                "content": {"content_type": "text", "parts": ["CGPT_R5_VISIBLE"]},
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    # 3. Antigravity + Gemini CLI redacted_thinking + wrapped JSON-encoded hidden output
    ag_dir = (
        home
        / ".gemini"
        / "antigravity"
        / "brain"
        / "99999999-2222-4333-8444-555555555555"
        / ".system_generated"
        / "logs"
    )
    ag_dir.mkdir(parents=True)
    (ag_dir / "transcript.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "cwd": "/tmp/ag-r5",
                        "timestamp": "2026-02-02T10:00:00Z",
                        "text": "AG R5 prompt",
                    }
                ),
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "model": "gemini-4-carbon",
                        "timestamp": "2026-02-02T10:00:01Z",
                        "parts": [
                            {"type": "redacted_thinking", "text": "R5_AG_REDACTED"},
                            {"text": "AG_R5_VISIBLE"},
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    gem_dir = home / ".gemini" / "tmp" / "projr5" / "chats"
    gem_dir.mkdir(parents=True)
    (gem_dir / "session-r5.json").write_text(
        json.dumps(
            {
                "sessionId": "gem_s_r5",
                "messages": [
                    {"id": "g1", "type": "user", "content": "Gem R5"},
                    {
                        "id": "g2",
                        "type": "gemini",
                        "model": "gemini-2.5-pro",
                        "content": "GEM_R5_VISIBLE",
                        "toolCalls": [
                            {
                                "name": "run_shell",
                                "args": {"cmd": "true"},
                                "result": {"output": '{"hidden":true,"text":"R5_GEM_WRAP_RES"}'},
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (home / ".gemini" / "tmp" / "projr5" / "checkpoint-r5.json").write_text(
        json.dumps(
            [
                {"role": "user", "parts": [{"text": "Gem ckpt"}]},
                {
                    "role": "model",
                    "model": "gemini-2.5-pro",
                    "parts": [
                        {"type": "redacted_thinking", "text": "R5_GEM_REDACTED"},
                        {"text": "GEM_CKPT_VISIBLE"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )

    # 5. Grok Build tool_result with JSON-encoded hidden object
    gb_dir = home / ".grok" / "sessions" / "gr5" / "sr5"
    gb_dir.mkdir(parents=True)
    (gb_dir / "prompt_context.json").write_text(
        json.dumps({"version": 1, "working_directory": "/tmp/gb-r5"}),
        encoding="utf-8",
    )
    (gb_dir / "chat_history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "content": "Grok R5"}),
                json.dumps(
                    {
                        "type": "assistant",
                        "model": "grok-4",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_gb_r5",
                                "name": "shell",
                                "arguments": '{"command":"true"}',
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_result",
                        "tool_call_id": "tc_gb_r5",
                        "content": '{"hidden":true,"text":"R5_GROK_JSON_RES"}',
                    }
                ),
                json.dumps({"type": "assistant", "model": "grok-4", "content": "GB_R5_VISIBLE"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    banned = (
        b"R5_OC1_REDACTED",
        b"R5_OC1_INPUT",
        b"R5_OC1_OUTPUT",
        b"R5_OC2_REDACTED",
        b"R5_OC2_INPUT",
        b"R5_OC2_OUTPUT",
        b"R5_VS_NESTED_HID",
        b"R5_VS_REDACTED",
        b"R5_CGPT_NESTED_HID",
        b"R5_CGPT_REDACTED",
        b"R5_AG_REDACTED",
        b"R5_GEM_WRAP_RES",
        b"R5_GEM_REDACTED",
        b"R5_GROK_JSON_RES",
    )
    expected = (
        b"OC1_R5_VISIBLE",
        b"OC2_R5_VISIBLE",
        b"VS_R5_VISIBLE",
        b"CGPT_R5_VISIBLE",
        b"AG_R5_VISIBLE",
        b"GEM_R5_VISIBLE",
        b"GEM_CKPT_VISIBLE",
        b"GB_R5_VISIBLE",
    )
    for mode, sub in (("prose", "r5-p"), ("full", "r5-f")):
        res = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home],
            time_zone="UTC",
            machine="box",
            isolated="open",
            sources=(
                "opencode",
                "vscode_chat",
                "chatgpt_export",
                "antigravity",
                "gemini_cli",
                "grok_build",
            ),
            detail=mode,
        )
        assert res["complete"] is True
        blob = b"".join(p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file())
        for tok in expected:
            assert tok in blob, (mode, tok)
        for tok in banned:
            assert tok not in blob, (mode, tok)


def test_r6_nested_hidden_reasoning_and_content_type_redacted(tmp_path: Path) -> None:
    """Round-6 reproductions:
    1. Nested hidden/redacted items inside thinking bodies (Antigravity, Claude Code,
       Claude Export, Grok Build, Grok Export) never export in prose or full, while
       sibling genuine thinking exports in full only.
    2. Nested content_type: redacted_thinking blocks (Codex, ChatGPT Export, Gemini CLI,
       Generic Export) never export in prose or full.
    """
    home = tmp_path / "home"
    ws = _ws(tmp_path, "r6ws")

    # 1a. Antigravity nested thinking array
    ag_dir = (
        home
        / ".gemini"
        / "antigravity"
        / "brain"
        / "88888888-2222-4333-8444-555555555555"
        / ".system_generated"
        / "logs"
    )
    ag_dir.mkdir(parents=True)
    (ag_dir / "transcript.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "cwd": str(ws),
                        "timestamp": "2026-02-02T10:00:00Z",
                        "text": "AG R6 prompt",
                    }
                ),
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "cwd": str(ws),
                        "model": "gemini-4-carbon",
                        "timestamp": "2026-02-02T10:00:01Z",
                        "thinking": [
                            {"hidden": True, "text": "R6_AG_HIDDEN"},
                            {"type": "redacted_thinking", "text": "R6_AG_REDACTED"},
                            {"text": "R6_AG_GENUINE"},
                        ],
                        "parts": [{"text": "AG_R6_VISIBLE"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1b. Claude Code nested thinking block
    cc_dir = home / ".claude" / "projects" / "-r6ws"
    cc_dir.mkdir(parents=True)
    cc_sid = "61000100-2222-4551-8101-121212121299"
    (cc_dir / f"{cc_sid}.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "u1",
                        "sessionId": cc_sid,
                        "cwd": str(ws),
                        "timestamp": "2026-02-02T10:00:00Z",
                        "message": {"role": "user", "content": "CC R6 prompt"},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "uuid": "a1",
                        "sessionId": cc_sid,
                        "cwd": str(ws),
                        "timestamp": "2026-02-02T10:00:01Z",
                        "message": {
                            "role": "assistant",
                            "model": "claude-sonnet-4-6",
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [
                                        {"hidden": True, "text": "R6_CC_HIDDEN"},
                                        {"type": "redacted_thinking", "text": "R6_CC_REDACTED"},
                                        {"text": "R6_CC_GENUINE"},
                                    ],
                                },
                                {"type": "text", "text": "CC_R6_VISIBLE"},
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1c. Grok Build nested thinking block
    gb_dir = home / ".grok" / "sessions" / "gr6" / "sr6"
    gb_dir.mkdir(parents=True)
    (gb_dir / "prompt_context.json").write_text(
        json.dumps({"version": 1, "working_directory": str(ws)}), encoding="utf-8"
    )
    (gb_dir / "chat_history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "content": "GB R6 prompt"}),
                json.dumps(
                    {
                        "type": "assistant",
                        "model": "grok-4",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [
                                    {"hidden": True, "text": "R6_GB_HIDDEN"},
                                    {"type": "redacted_thinking", "text": "R6_GB_REDACTED"},
                                    {"text": "R6_GB_GENUINE"},
                                ],
                            },
                            {"type": "text", "text": "GB_R6_VISIBLE"},
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2a. Codex rollout with nested content_type: redacted_thinking
    cx_dir = home / ".codex" / "sessions" / "2026" / "02" / "02"
    cx_dir.mkdir(parents=True)
    cx_sid = "71000100-2222-4551-8101-121212121299"
    (cx_dir / f"rollout-2026-02-02T10-00-00-{cx_sid}.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:00Z",
                        "type": "session_meta",
                        "payload": {"id": cx_sid, "cwd": str(ws), "model": "gpt-5"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "CX R6 prompt"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-02-02T10:00:02Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "CX_R6_VISIBLE"},
                                {"content_type": "redacted_thinking", "text": "R6_CX_PRIVATE"},
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2b. ChatGPT Export + Gemini CLI + Generic Export nested content_type: redacted_thinking
    dl_dir = home / "Downloads"
    dl_dir.mkdir(parents=True)
    (dl_dir / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "id": "cgpt_r6",
                    "title": "CGPT R6",
                    "current_node": "n2",
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": ["n1"], "message": None},
                        "n1": {
                            "id": "n1",
                            "parent": "n0",
                            "children": ["n2"],
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 1738490400.0,
                                "content": {"content_type": "text", "parts": ["CGPT R6 prompt"]},
                            },
                        },
                        "n2": {
                            "id": "n2",
                            "parent": "n1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1738490401.0,
                                "content": {
                                    "content_type": "multimodal_text",
                                    "parts": [
                                        "CGPT_R6_VISIBLE",
                                        {
                                            "content_type": "redacted_thinking",
                                            "text": "R6_CGPT_PRIVATE",
                                        },
                                    ],
                                },
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    gem_dir = home / ".gemini" / "tmp" / "projr6" / "chats"
    gem_dir.mkdir(parents=True)
    (gem_dir / "session-r6.json").write_text(
        json.dumps(
            {
                "sessionId": "gem_r6",
                "messages": [
                    {"id": "1", "type": "user", "content": "Gem R6 prompt"},
                    {
                        "id": "2",
                        "type": "gemini",
                        "model": "gemini-2.5-pro",
                        "content": [
                            {"type": "text", "text": "GEM_R6_VISIBLE"},
                            {"content_type": "redacted_thinking", "text": "R6_GEM_PRIVATE"},
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    inbox_extra = tmp_path / "extra"
    inbox_extra.mkdir()
    (inbox_extra / "gen_r6.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {"conversation_id": "gen_r6", "role": "user", "content": "Gen R6 prompt"}
                ),
                json.dumps(
                    {
                        "conversation_id": "gen_r6",
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "GEN_R6_VISIBLE"},
                            {"content_type": "redacted_thinking", "text": "R6_GEN_PRIVATE"},
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    banned = (
        b"R6_AG_HIDDEN",
        b"R6_AG_REDACTED",
        b"R6_CC_HIDDEN",
        b"R6_CC_REDACTED",
        b"R6_GB_HIDDEN",
        b"R6_GB_REDACTED",
        b"R6_CX_PRIVATE",
        b"R6_CGPT_PRIVATE",
        b"R6_GEM_PRIVATE",
        b"R6_GEN_PRIVATE",
    )
    genuine = (b"R6_AG_GENUINE", b"R6_CC_GENUINE", b"R6_GB_GENUINE")
    visible = (
        b"AG_R6_VISIBLE",
        b"CC_R6_VISIBLE",
        b"GB_R6_VISIBLE",
        b"CX_R6_VISIBLE",
        b"CGPT_R6_VISIBLE",
        b"GEM_R6_VISIBLE",
        b"GEN_R6_VISIBLE",
    )

    # Check default isolation (`skip`) for workspace-bound stores first.
    for mode, sub in (("prose", "r6-skip-p"), ("full", "r6-skip-f")):
        res_skip = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home],
            time_zone="UTC",
            machine="box",
            sources=("antigravity", "claude_code", "grok_build", "codex"),
            detail=mode,
        )
        assert res_skip["complete"] is True
        blob_s = b"".join(
            p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file()
        )
        for tok in banned:
            assert tok not in blob_s, ("skip", mode, tok)
        for tok in genuine:
            if mode == "prose":
                assert tok not in blob_s, ("skip", mode, tok)
            else:
                assert tok in blob_s, ("skip", mode, tok)

    # Then check `--isolated open` across all 7 adapters including web exports
    for mode, sub in (("prose", "r6-open-p"), ("full", "r6-open-f")):
        res_open = export_transcripts(
            _cfg(),
            tmp_path / sub,
            roots=[home, inbox_extra],
            time_zone="UTC",
            machine="box",
            isolated="open",
            sources=(
                "antigravity",
                "claude_code",
                "grok_build",
                "codex",
                "chatgpt_export",
                "gemini_cli",
                "generic_export",
            ),
            detail=mode,
        )
        assert res_open["complete"] is True
        blob_o = b"".join(
            p.read_bytes() for p in (tmp_path / sub / "open").rglob("*") if p.is_file()
        )
        for tok in visible:
            assert tok in blob_o, ("open", mode, tok)
        for tok in banned:
            assert tok not in blob_o, ("open", mode, tok)
        for tok in genuine:
            if mode == "prose":
                assert tok not in blob_o, ("open", mode, tok)
            else:
                assert tok in blob_o, ("open", mode, tok)


def test_r7_combined_visibility_guards(tmp_path: Path) -> None:
    """Round-7 reproductions across all 5 findings (11 markers):
    1. Nested list inside content list (`content=[[dict(content_type='redacted_thinking',...)]]`)
    2. Message-level `content_type='redacted_thinking'` on scalar messages
    3. Antigravity `content_type='thinking'` parts + trailing-newline hidden thought echo
    4. Hidden child items in T3 `questions`/`web_search.results` and Claude `attachments`
    5. Large structured JSON-encoded tool outputs (>500 elements) failing closed on hidden tail
    """
    test_r6_nested_hidden_reasoning_and_content_type_redacted(tmp_path)
    test_r4_p0_hidden_parent_reasoning_opencode_v1_v2_and_t3(tmp_path)
    h = tmp_path / "home"

    def add_line(pattern: str, row: dict[str, Any]) -> None:
        with next(h.rglob(pattern)).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    red = "redacted_thinking"
    for payload in (
        {
            "type": "message",
            "role": "assistant",
            "content": [[{"content_type": red, "text": "R7List"}]],
        },
        {
            "type": "function_call_output",
            "call_id": "r7",
            "output": json.dumps([{}] * 500 + [{"hidden": True, "text": "R7Tail"}]),
        },
    ):
        add_line("rollout-*.jsonl", {"type": "response_item", "payload": payload})

    add_line(
        "chat_history.jsonl",
        {"type": "assistant", "model": "grok-4", "content_type": red, "content": "R7Row"},
    )
    add_line(
        "transcript.jsonl",
        {
            "type": "PLANNER_RESPONSE",
            "model": "gemini",
            "thinking": [{"hidden": True, "text": "R7Echo\n"}],
            "parts": [
                {"text": "R7Echo"},
                {"content_type": "thinking", "text": "R7Thought"},
            ],
        },
    )

    cl = h / "Downloads" / "claude-export"
    cl.mkdir(parents=True, exist_ok=True)
    (cl / "users.json").write_text("[]", encoding="utf-8")
    (cl / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-r7",
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": "Hello",
                            "attachments": [{"hidden": True, "extracted_content": "R7Attachment"}],
                        },
                        {"sender": "assistant", "content_type": red, "text": "R7Claude"},
                        {"sender": "assistant", "text": "R7ClaudeVisible"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    g = h / "Downloads" / "grok-export"
    g.mkdir(parents=True, exist_ok=True)
    (g / "prod-grok-backend.json").write_text(
        json.dumps(
            {
                "conversations": [
                    {
                        "conversation": {"id": "g-r7", "title": "Web test"},
                        "responses": [
                            {"response": {"_id": "g1", "sender": "human", "message": "Web q"}},
                            {
                                "response": {
                                    "_id": "g2",
                                    "sender": "assistant",
                                    "content_type": red,
                                    "message": "R7WebRow",
                                }
                            },
                            {
                                "response": {
                                    "_id": "g3",
                                    "sender": "assistant",
                                    "message": "R7WebVisible",
                                }
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with (tmp_path / "extra" / "gen_r6.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "conversation_id": "gen_r6",
                    "role": "assistant",
                    "content_type": red,
                    "content": "R7Generic",
                }
            )
            + "\n"
        )

    t3_path = next(h.rglob("statev2.sqlite"))
    conn = sqlite3.connect(t3_path)
    try:
        for i, item in enumerate(
            (
                {
                    "id": "i4",
                    "type": "user_input_request",
                    "questions": [{"hidden": True, "question": "R7Question"}],
                },
                {
                    "id": "i5",
                    "type": "web_search",
                    "query": "test",
                    "results": [{"hidden": True, "preview": "R7Result"}],
                },
            ),
            start=4,
        ):
            conn.execute(
                "INSERT INTO orchestration_v2_events VALUES (?, ?, 't3-r4', 'item', ?)",
                (i, str(i), json.dumps({"item": item})),
            )
        conn.commit()
    finally:
        conn.close()

    never_exported = (
        b"R7List",
        b"R7Tail",
        b"R7Row",
        b"R7Echo",
        b"R7Attachment",
        b"R7Claude\n",
        b'"R7Claude"',
        b"R7WebRow",
        b"R7Generic",
        b"R7Question",
        b"R7Result",
    )
    for policy in ("skip", "open"):
        for mode in ("prose", "full"):
            out = tmp_path / f"r7-{policy}-{mode}"
            res = export_transcripts(
                _cfg(),
                out,
                roots=[h, tmp_path / "extra"],
                time_zone="UTC",
                machine="box",
                sources=(
                    "codex",
                    "grok_build",
                    "antigravity",
                    "claude_export",
                    "t3_code",
                    "grok_export",
                    "generic_export",
                ),
                detail=mode,
                isolated=policy,
            )
            assert res["complete"] is True
            blob = b"".join(p.read_bytes() for p in (out / "open").rglob("*") if p.is_file())
            for tok in never_exported:
                assert tok not in blob, (policy, mode, tok)
            assert b"R7Claude" not in blob.replace(b"R7ClaudeVisible", b""), (policy, mode)
            if mode == "prose":
                assert b"R7Thought" not in blob, (policy, mode)
            else:
                assert b"R7Thought" in blob, (policy, mode)
