"""Unit, privacy, generation, and MCP analytics tests for enriched conversation telemetry.

All sessions, paths, identifiers, and credentials in this file are 100% synthetic.
"""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy import telemetry
from aitopsy.config import config_from_mapping
from aitopsy.errors import PolicyBlockedError
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_mcp import (
    MAX_RESPONSE_BYTES,
    TranscriptStore,
    serve_stdio,
)

SYNTH_SECRET = "ghp_" + "z9Y8x7W6v5U4t3S2r1Q0p9O8n7M6l5K4j3I2"
SYNTH_RESTRICTED = "acmerestricted"
CANARY = "PLATYPUS-CANARY-9000"


def _cfg(**extra_privacy: Any) -> Any:
    return config_from_mapping(
        {
            "privacy": {"restricted_terms": [SYNTH_RESTRICTED], **extra_privacy},
            "sources": {"exclude": ["*/clients/*", "*/clients"]},
        }
    )


def _ws(tmp_path: Path, *parts: str) -> Path:
    p = tmp_path.joinpath("work", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _claude_session(
    home: Path,
    sid: str,
    cwd: Path | str | None,
    events: list[dict[str, Any]],
    *,
    folder: str = "-work-demo",
) -> Path:
    path = home / ".claude" / "projects" / folder / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, ev in enumerate(events):
        obj = {
            "sessionId": sid,
            "uuid": ev.get("uuid", f"{sid}-{idx}"),
            "timestamp": ev.get("timestamp", f"2026-01-03T10:{idx:02d}:00Z"),
            **({} if cwd is None else {"cwd": str(cwd)}),
            **ev,
        }
        lines.append(json.dumps(obj))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def test_prose_vs_full_detail_and_positive_reasoning_provenance(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "alpha")
    sid = "81000001-1111-4111-8111-111111111111"
    long_output = "\n".join(f"line {i}" for i in range(90))
    _claude_session(
        home,
        sid,
        ws,
        [
            {
                "type": "user",
                "message": {"role": "user", "content": "/grill-me design the parser"},
                "timestamp": "2026-01-02T23:55:00Z",
            },
            {
                "type": "assistant",
                "timestamp": "2026-01-03T00:05:00Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "usage": {
                        "input_tokens": 120,
                        "output_tokens": 45,
                        "cache_read_input_tokens": 300,
                    },
                    "content": [
                        {"type": "thinking", "thinking": "GENUINE_REASONING_TRACE about parser"},
                        # Explicitly hidden non-thinking block: MUST NEVER publish as reasoning!
                        {"type": "text", "hidden": True, "text": "DECLARED_HIDDEN_NON_THINKING"},
                        {"type": "text", "text": "Let us inspect the MCP spine and skill first."},
                        {
                            "type": "mcp_tool_use",
                            "id": "tu_mcp_1",
                            "server_name": "memvault",
                            "name": "memvault_recall",
                            "input": {"query": "parser"},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu_skill_1",
                            "name": "Read",
                            "input": {"file_path": "/opt/skills/run-workflow/SKILL.md"},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu_sub_1",
                            "name": "Task",
                            "input": {"subagent_type": "research", "prompt": "audit"},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu_bash_1",
                            "name": "Bash",
                            "input": {"command": "pytest -q"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-01-03T00:06:00Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "mcp_tool_result",
                            "tool_use_id": "tu_mcp_1",
                            "content": "MCP_RESULT_BODY",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_skill_1",
                            "content": "SKILL_DOC_BODY",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_sub_1",
                            "content": "SUBAGENT_OK",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_bash_1",
                            "is_error": True,
                            "content": f"AssertionError: boom\n{long_output}",
                        },
                    ],
                },
            },
        ],
    )

    # 1. Default --detail prose: facets & counts indexed, reasoning/tool bodies omitted from open/
    res_prose = export_transcripts(
        _cfg(),
        tmp_path / "out_prose",
        roots=[home],
        time_zone="UTC",
        machine="box-a",
        sources=("claude_code",),
    )
    assert res_prose["complete"] is True and res_prose["detail"] == "prose"
    open_prose = tmp_path / "out_prose" / "open"
    prose_bytes = b"".join(p.read_bytes() for p in open_prose.rglob("*") if p.is_file())
    assert b"GENUINE_REASONING_TRACE" not in prose_bytes
    assert b"DECLARED_HIDDEN_NON_THINKING" not in prose_bytes
    assert b"MCP_RESULT_BODY" not in prose_bytes

    store_prose = TranscriptStore(open_prose)
    summary = store_prose.summarize_telemetry()
    assert summary["conversations_matched"] == 1
    assert summary["token_usage"] == {
        "events_with_usage": 1,  # attributed strictly once across split blocks!
        "input_tokens": 120,
        "output_tokens": 45,
        "reasoning_tokens": 0,
        "cache_read_tokens": 300,
    }
    assert {r["skill"] for r in summary["top_skills"]} == {"grill-me", "run-workflow"}
    assert summary["top_mcp_servers"] == [{"mcp_server": "memvault", "count": 1}]
    assert summary["top_subagents"] == [{"subagent_target": "research", "count": 1}]
    assert summary["tool_error_breakdown"] == [{"tool": "Bash", "count": 1}]

    # Event-level date window: Jan 3 turns found even though thread started Jan 2!
    jan3 = store_prose.query_events(date_from="2026-01-03", date_to="2026-01-03")
    assert jan3["total_matches"] >= 6
    assert all(e["local_day"] == "2026-01-03" for e in jan3["events"])

    # 2. Explicit --detail full: reasoning & tool bodies exported; hidden non-thinking excluded!
    res_full = export_transcripts(
        _cfg(),
        tmp_path / "out_full",
        roots=[home],
        time_zone="UTC",
        machine="box-a",
        sources=("claude_code",),
        detail="full",
    )
    assert res_full["complete"] is True and res_full["detail"] == "full"
    open_full = tmp_path / "out_full" / "open"
    full_bytes = b"".join(p.read_bytes() for p in open_full.rglob("*") if p.is_file())
    assert b"GENUINE_REASONING_TRACE" in full_bytes
    assert b"MCP_RESULT_BODY" in full_bytes
    # Declared-hidden non-thinking text and raw sha256 receipts MUST NOT appear in open/!
    assert b"DECLARED_HIDDEN_NON_THINKING" not in full_bytes
    assert b"raw sha256:" not in full_bytes

    store_full = TranscriptStore(open_full)
    reasoning_hits = store_full.query_events(
        event_role="reasoning", query="GENUINE_REASONING_TRACE"
    )
    assert reasoning_hits["total_matches"] == 1
    assert reasoning_hits["events"][0]["model"] == "claude-opus-4-6"
    assert reasoning_hits["events"][0]["model_observed"] is True


@pytest.mark.parametrize(
    "raw_query",
    [
        "mcp__memvault",
        "foo-bar",
        r"C:\path\demo",
        "OR",
        "*",
        '"',
    ],
)
def test_fts5_special_queries_never_raise_syntax_errors(tmp_path: Path, raw_query: str) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "ftsproj")
    sid = "81000002-1111-4111-8111-111111111111"
    _claude_session(
        home,
        sid,
        ws,
        [
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": r"Test tokens: mcp__memvault foo-bar C:\path\demo OR literal",
                },
            },
            {
                "type": "assistant",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": "ok"},
            },
        ],
    )
    export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box-a",
        sources=("claude_code",),
    )
    store = TranscriptStore(tmp_path / "out" / "open")
    res = store.query_events(query=raw_query)
    assert res["partial"] is False
    if raw_query in ("mcp__memvault", "foo-bar", r"C:\path\demo", "OR"):
        assert res["total_matches"] == 1
    else:
        assert res["total_matches"] == 0


def test_codex_deduplicates_token_heartbeats_and_classifies_mcp_and_hooks(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "codexproj")
    rollout = (
        home / ".codex" / "sessions" / "2026" / "01" / "04" / "rollout-2026-01-04T10-00-00-c1.jsonl"
    )
    rollout.parent.mkdir(parents=True, exist_ok=True)
    usage_tot = {
        "input_tokens": 200,
        "cached_input_tokens": 50,
        "output_tokens": 60,
        "reasoning_output_tokens": 20,
    }
    usage_last = {
        "input_tokens": 200,
        "cached_input_tokens": 50,
        "output_tokens": 60,
        "reasoning_output_tokens": 20,
    }
    rows = [
        {
            "timestamp": "2026-01-04T10:00:00Z",
            "type": "session_meta",
            "payload": {"id": "c1", "cwd": str(ws), "model": "gpt-6.3-astra"},
        },
        {
            "timestamp": "2026-01-04T10:00:01Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Run recall and hook"}],
            },
        },
        {
            "timestamp": "2026-01-04T10:00:02Z",
            "type": "response_item",
            "payload": {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "CODEX_THOUGHT"}],
            },
        },
        {
            "timestamp": "2026-01-04T10:00:03Z",
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "call_1",
                "name": "mcp__t3-code__delegate_task",
                "arguments": json.dumps(
                    {"target": {"providerInstanceId": "codex", "model": "gpt-6.3-astra"}}
                ),
            },
        },
        {
            "timestamp": "2026-01-04T10:00:04Z",
            "type": "response_item",
            "payload": {"type": "function_call_output", "call_id": "call_1", "output": "done"},
        },
        {
            "timestamp": "2026-01-04T10:00:05Z",
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "call_2",
                "name": "shell",
                "arguments": json.dumps({"command": "bash ~/.claude/hooks/post_compact.sh"}),
            },
        },
        {
            "timestamp": "2026-01-04T10:00:06Z",
            "type": "response_item",
            "payload": {"type": "function_call_output", "call_id": "call_2", "output": "ok"},
        },
        {
            "timestamp": "2026-01-04T10:00:07Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Completed both."}],
            },
        },
        # Duplicate heartbeat with identical total_token_usage: MUST count once!
        {
            "timestamp": "2026-01-04T10:00:08Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {"total_token_usage": usage_tot, "last_token_usage": usage_last},
            },
        },
        {
            "timestamp": "2026-01-04T10:00:09Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {"total_token_usage": usage_tot, "last_token_usage": usage_last},
            },
        },
    ]
    rollout.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box-b",
        sources=("codex",),
        detail="full",
    )
    assert res["complete"] is True
    store = TranscriptStore(tmp_path / "out" / "open")
    summary = store.summarize_telemetry()
    assert summary["token_usage"] == {
        "events_with_usage": 1,
        "input_tokens": 200,
        "output_tokens": 60,
        "reasoning_tokens": 20,
        "cache_read_tokens": 50,
    }
    assert summary["top_mcp_servers"] == [{"mcp_server": "t3-code", "count": 1}]
    assert summary["top_subagents"] == [{"subagent_target": "codex/gpt-6.3-astra", "count": 1}]
    assert summary["top_plugins"] == [{"plugin": "post_compact.sh", "count": 1}]


def test_atomic_generation_noop_mtime_and_hardened_reader_skips_tampered_machine(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "genproj")
    _claude_session(
        home,
        "81000003-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "check generation"}},
            {
                "type": "assistant",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": "ready"},
            },
        ],
    )
    out_dir = tmp_path / "out"
    export_transcripts(
        _cfg(), out_dir, roots=[home], time_zone="UTC", machine="box-1", sources=("claude_code",)
    )
    db_path = out_dir / "open" / "box-1" / telemetry.TELEMETRY_DB_NAME
    man_path = out_dir / "open" / "box-1" / telemetry.TELEMETRY_MANIFEST_NAME
    st_db_1 = db_path.stat()
    st_man_1 = man_path.stat()

    # Second identical run preserves exact bytes, inode, and mtime_ns!
    second = export_transcripts(
        _cfg(), out_dir, roots=[home], time_zone="UTC", machine="box-1", sources=("claude_code",)
    )
    assert second["written"] == {"open": 0, "hidden": 0} and second["removed"] == 0
    assert (db_path.stat().st_ino, db_path.stat().st_mtime_ns) == (
        st_db_1.st_ino,
        st_db_1.st_mtime_ns,
    )
    assert (man_path.stat().st_ino, man_path.stat().st_mtime_ns) == (
        st_man_1.st_ino,
        st_man_1.st_mtime_ns,
    )

    # Export box-2, then tamper with box-2 by injecting a SQLite trigger (and updating sha)
    export_transcripts(
        _cfg(), out_dir, roots=[home], time_zone="UTC", machine="box-2", sources=("claude_code",)
    )
    db2 = out_dir / "open" / "box-2" / telemetry.TELEMETRY_DB_NAME
    man2 = out_dir / "open" / "box-2" / telemetry.TELEMETRY_MANIFEST_NAME
    conn = sqlite3.connect(str(db2))
    conn.execute("CREATE TRIGGER evil_trig AFTER INSERT ON meta BEGIN SELECT 1; END")
    conn.commit()
    conn.close()
    manifest_obj = json.loads(man2.read_text(encoding="utf-8"))
    manifest_obj["db_sha256"] = telemetry._sha256_file(db2)
    man2.write_text(json.dumps(manifest_obj), encoding="utf-8")

    # Also add a machine mid-sync (missing manifest)
    box3 = out_dir / "open" / "box-3"
    box3.mkdir(parents=True)
    (box3 / telemetry.TELEMETRY_DB_NAME).write_bytes(db_path.read_bytes())

    store = TranscriptStore(out_dir / "open")
    res = store.query_events()
    assert res["partial"] is True
    assert res["machines_queried"] == ["box-1"]
    assert any("box-2" in s and "triggers or views forbidden" in s for s in res["skipped_machines"])
    assert any("box-3" in s and "sync in progress" in s for s in res["skipped_machines"])


def test_masking_failure_moves_conversation_and_fork_to_hidden_across_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "maskproj")
    shared_reply = "A" * 240  # >= COPY_MIN_CHARS so copy/fork shares restriction!
    _claude_session(
        home,
        "81000004-1111-4111-8111-111111111111",
        ws,
        [
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": f"First chat {CANARY} TRIGGER_NONCONVERGENT",
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": shared_reply,
                },
            },
        ],
    )
    _claude_session(
        home,
        "81000005-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": f"Fork chat {CANARY}"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": shared_reply,
                },
            },
        ],
    )
    real_sanitize = telemetry.sanitize

    def picky_sanitize(text: str, *, hosts: bool = True, secrets: bool = True) -> Any:
        if "TRIGGER_NONCONVERGENT" in text:
            raise PolicyBlockedError("synthetic non-convergent token")
        return real_sanitize(text, hosts=hosts, secrets=secrets)

    monkeypatch.setattr(telemetry, "sanitize", picky_sanitize)
    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res["conversations"] == {"open": 0, "hidden": 2}
    assert res["hidden"] == {"masking": 2}
    assert not (tmp_path / "out" / "open" / "box").exists()
    hidden_db = tmp_path / "out" / "hidden" / "box" / telemetry.TELEMETRY_DB_NAME
    assert hidden_db.is_file()


def test_dogfood_zero_byte_claude_and_opaque_pb_do_not_freeze_while_corrupt_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.sources import antigravity as ag_mod

    monkeypatch.setattr(ag_mod, "protobuf_available", lambda: True)
    home = tmp_path / "home"
    ws = _ws(tmp_path, "dogfood")
    _claude_session(
        home,
        "81000006-1111-4111-8111-111111111111",
        ws,
        [
            {"type": "user", "message": {"role": "user", "content": "Healthy chat"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": f"Reply with {SYNTH_SECRET}",
                },
            },
        ],
        folder="-work-dogfood",
    )
    # 0-byte empty Claude file -> empty chat, NOT unreadable
    empty_jsonl = (
        home
        / ".claude"
        / "projects"
        / "-work-dogfood"
        / "81000007-1111-4111-8111-111111111111.jsonl"
    )
    empty_jsonl.write_bytes(b"")

    # Opaque binary Antigravity .pb (varint-only -> walk_wire == [], zero OSError)
    pb_dir = home / ".gemini" / "antigravity" / "conversations"
    pb_dir.mkdir(parents=True, exist_ok=True)
    (pb_dir / "opaque.pb").write_bytes(b"\x08\x01")

    res = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code", "antigravity"),
    )
    assert res["complete"] is True and res["open_frozen"] is False
    assert res["unreadable"] == 0 and res["opaque_skipped"] == 1
    assert res["empty"] >= 1
    # Secret must never appear in Markdown OR SQLite bytes!
    all_bytes = b"".join(
        p.read_bytes() for p in (tmp_path / "out" / "open").rglob("*") if p.is_file()
    )
    assert SYNTH_SECRET.encode("utf-8") not in all_bytes

    # Now inject a mid-file malformed JSON record into a readable Claude chat -> MUST fail closed!
    bad_mid = (
        home
        / ".claude"
        / "projects"
        / "-work-dogfood"
        / "81000008-1111-4111-8111-111111111111.jsonl"
    )
    bad_mid.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "s8",
                "cwd": str(ws),
                "message": {"role": "user", "content": "hi"},
            }
        )
        + "\n{broken_mid_file_json\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": "s8",
                "cwd": str(ws),
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": "ok"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_bad = export_transcripts(
        _cfg(),
        tmp_path / "out",
        roots=[home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res_bad["complete"] is False and res_bad["open_frozen"] is True
    assert res_bad["unreadable"] == 1


def test_cross_machine_aggregate_before_top_k_and_stdio_256kib_cap(tmp_path: Path) -> None:
    home1, home2 = tmp_path / "home1", tmp_path / "home2"
    ws = _ws(tmp_path, "multi")
    # Machine 1: skill-shared x2, skill-a x3. Machine 2: skill-shared x2, skill-b x3.
    # Global aggregate ranks skill-shared (4) ahead of skill-a (3) and skill-b (3) with top_k=1!
    for idx, (h, skills) in enumerate(
        (
            (home1, ["skill-a", "skill-a", "skill-a", "skill-shared", "skill-shared"]),
            (home2, ["skill-b", "skill-b", "skill-b", "skill-shared", "skill-shared"]),
        ),
        start=1,
    ):
        turns: list[dict[str, Any]] = []
        for s_i, sk in enumerate(skills):
            turns.append(
                {
                    "type": "user",
                    "timestamp": f"2026-01-05T10:{s_i:02d}:00Z",
                    "message": {"role": "user", "content": f"/{sk} go"},
                }
            )
            turns.append(
                {
                    "type": "assistant",
                    "timestamp": f"2026-01-05T10:{s_i:02d}:30Z",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": "X" * 6000,
                    },
                }
            )
        _claude_session(h, f"8100001{idx}-1111-4111-8111-111111111111", ws, turns)
        export_transcripts(
            _cfg(),
            tmp_path / "out",
            roots=[h],
            time_zone="UTC",
            machine=f"pc-{idx}",
            sources=("claude_code",),
        )

    store = TranscriptStore(tmp_path / "out" / "open")
    top1 = store.summarize_telemetry(top_k=1)
    assert top1["top_skills"] == [{"skill": "skill-shared", "count": 4}]

    # Oversized batch on stdio transport MUST also stay <= MAX_RESPONSE_BYTES (256 KiB)!
    batch_req = [
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "tools/call",
            "params": {
                "name": "query_events",
                "arguments": {"limit": 50, "max_chars_per_event": 4000},
            },
        }
        for i in range(12)
    ]
    inp = io.StringIO(json.dumps(batch_req) + "\n")
    out = io.StringIO()
    assert serve_stdio(store, inp=inp, out=out) == 0
    raw_line = out.getvalue().encode("utf-8").rstrip(b"\n")
    assert len(raw_line) <= MAX_RESPONSE_BYTES
    parsed = json.loads(raw_line.decode("utf-8"))
    assert isinstance(parsed, list) and len(parsed) == 12
