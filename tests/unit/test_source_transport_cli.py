"""Mixed transports through the real CLI: worker payload, pins and re-import.

Every session, config and state directory is synthetic and lives under the test's
temporary directory. A mixed Claude session and a clipped Antigravity transcript go
through plan, claim, submit, run and replay: private reasoning and tool arguments never
reach quotable worker input, each tool result keeps its own id and typed status, a
typed note beside tool results is quotable without becoming a tool result or a typed
human, earlier run pins still verify, and a status-only re-import is never reused stale.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from pull_session_fixtures import Cli, answer_pack, finish

from aitopsy.pipeline.prompts import parse_data_block

SID = "91000100-2222-4551-8101-121212121211"
START = "Inspect src/receipt.py to fix total rounding errors in the monthly sales ledger."
NOTE = "Preserve the VAT column too."


def _cli(tmp_path: Path) -> Cli:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    return Cli(tmp_path / "state", config)


def _rows(cli: Cli, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    path = cli.state_dir / "blackboard.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(sql, args).fetchall()


def _claude_session(home: Path, ws: Path, docs_error: bool) -> None:
    turns = [
        ("user", START),
        ("assistant", [
            {"type": "thinking", "thinking": "HIDDEN_THOUGHT about the ledger."},
            {"type": "text", "text": "Run pytest tests/test_receipt.py after the change."},
            {"type": "tool_use", "id": "unit", "name": "Bash",
             "input": {"command": "pytest tests/test_receipt.py",
                       "description": "FAKE_TOOL_ASSERTION"}},
            {"type": "tool_use", "id": "docs", "name": "Bash",
             "input": {"command": "pytest tests/test_guides.py"}},
        ]),
        ("user", [
            {"type": "tool_result", "tool_use_id": "docs", "content": "73 passed in 1.80s",
             "is_error": docs_error},
            {"type": "tool_result", "tool_use_id": "unit",
             "content": "ValueError: an incorrect VAT amount in src/receipt.py",
             "is_error": True},
            {"type": "text", "text": NOTE},
        ]),
        ("assistant", "I will inspect the invoice parser in src/receipt.py."),
    ]
    path = home / ".claude" / "projects" / "-repo" / f"{SID}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({
        "type": role, "sessionId": SID, "uuid": f"{SID}-{i}", "cwd": str(ws),
        "timestamp": f"2026-03-01T10:{i:02d}:00Z", "message": {"role": role, "content": c},
    }) + "\n" for i, (role, c) in enumerate(turns)), encoding="utf-8")


def _claim(cli: Cli, run_id: str) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    lease = cli("work", "claim", "--worker", "transport-check", "--run", run_id)["lease"]
    assert lease, run_id
    payload = lease["messages"][1]["content"]
    turns = [t for u in parse_data_block(payload)["units"] for t in u["turns"]]
    return lease, payload, turns


def test_mixed_claude_session_payload_pins_and_status_reimport(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws" / "receipts"
    ws.mkdir(parents=True)
    _claude_session(home, ws, docs_error=False)
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    lease, payload, turns = _claim(cli, plan["plan_id"])
    quotable = [t for t in turns if t.get("quotable", True)]
    texts = [t["text"] for t in quotable]
    assert "HIDDEN_THOUGHT" not in payload
    assert not any("FAKE_TOOL_ASSERTION" in t for t in texts)
    assert any("73 passed" in t for t in texts) and any("incorrect VAT" in t for t in texts)
    assert all(not ("73 passed" in t and "incorrect VAT" in t) for t in texts)
    (note,) = [t for t in quotable if NOTE in t["text"]]
    assert note["author"] not in ("tool_result", "human_typed")
    reply = tmp_path / "answer.json"
    reply.write_text(json.dumps(answer_pack(lease)), encoding="utf-8")
    cli("work", "submit", lease["lease_id"], str(reply))
    assert finish(cli, plan["plan_id"], tmp_path / "work")["status"] == "COMPLETED"
    assert cli("replay", "--verify")["ok"]
    results = dict(_rows(cli, "SELECT json_extract(meta_json, '$.tool_use_id'), message_kind "
                              "FROM events WHERE author_kind = 'tool_result'"))
    assert results == {"docs": "tool_io", "unit": "error"}

    _claude_session(home, ws, docs_error=True)  # byte-identical text, flipped typed status
    again = cli("plan-run", "--root", str(home))
    assert again["plan_id"] != plan["plan_id"]
    results = dict(_rows(cli, "SELECT json_extract(meta_json, '$.tool_use_id'), message_kind "
                              "FROM events WHERE author_kind = 'tool_result'"))
    assert results == {"docs": "error", "unit": "error"}
    assert cli("replay", "--verify")["ok"]  # the first run's pins still verify


def test_clipped_antigravity_transcript_through_cli(tmp_path: Path) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    logs = (tmp_path / "home" / ".gemini" / "antigravity" / "brain" / SID
            / ".system_generated" / "logs")
    logs.mkdir(parents=True)
    rows = [
        {"type": "USER_INPUT", "text": START},
        {"type": "PLANNER_RESPONSE", "analysis": True, "text": "HIDDEN_ANALYSIS"},
        {"type": "PLANNER_RESPONSE", "reasoning": True, "text": "HIDDEN_REASONING"},
        {"type": "PLANNER_RESPONSE", "content": "Run pytest tests/test_receipt.py now.",
         "tool_calls": [{"name": "run_command", "id": "check_b",
                         "args": {"command": "pytest tests/test_receipt.py"}}]},
        {"type": "TOOL_RESULT", "tool_call_id": "check_b", "text": "Running receipt tests now.",
         "truncated_fields": ["text"]},
        {"type": "TOOL_RESULT", "tool_call_id": "check_c", "text": "Tests were launched." * 14,
         "exit_code": 7, "is_error": True},
        {"type": "TOOL_RESULT", "tool_call_id": "check_d", "text": "All tests pass",
         "truncated_fields": ["text"]},
    ]
    rows = [{"step_index": k, "cwd": str(repo), "ts": f"2026-03-01T10:{k:02d}:00Z", **r}
            for k, r in enumerate(rows)]
    full = [dict(r) for r in rows]
    full[4].update(text="73 passed in 1.80s", exit_code=0)
    full[4].pop("truncated_fields")
    del full[6]  # check_d never got a complete row
    for name, data in (("transcript.jsonl", rows), ("transcript_full.jsonl", full)):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(tmp_path / "home"))
    _lease, payload, turns = _claim(cli, plan["plan_id"])
    texts = [t["text"] for t in turns if t.get("quotable", True)]
    assert "HIDDEN_" not in payload
    assert "73 passed in 1.80s" in texts and START in texts
    assert not any("All tests pass" in t for t in texts)  # an unverified clip implies nothing
    status = {r[0]: r[1:] for r in _rows(
        cli, "SELECT json_extract(meta_json, '$.tool_call_id'), message_kind, "
             "json_extract(meta_json, '$.exit_code'), json_extract(meta_json, '$.is_error'), "
             "json_extract(meta_json, '$.truncated') FROM events "
             "WHERE author_kind = 'tool_result'")}
    assert status == {"check_b": ("tool_io", 0, None, None), "check_c": ("error", 7, 1, None),
                      "check_d": ("meta", None, None, 1)}
