"""Tests for ``aitopsy find`` over exported open/ and hidden/ transcript mirrors."""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from aitopsy import cli
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _make_claude_chat(
    home: Path,
    *,
    cwd: Path,
    conv_id: str,
    user_text: str,
    assistant_text: str,
    is_error: bool = False,
) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:00Z",
            "message": {"role": "user", "content": user_text},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"tu-{conv_id}",
                        "name": "Bash",
                        "input": {"command": "pytest -q"},
                    },
                    {"type": "text", "text": assistant_text},
                ],
            },
        }),
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:06Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"tu-{conv_id}",
                        "is_error": is_error,
                        "content": "FAILED test_timeout" if is_error else "1 passed",
                    }
                ],
            },
        }),
    ]
    p = proj_dir / f"{conv_id}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_find_events_files_summary_days_and_hidden_lane(tmp_path: Path) -> None:
    home = tmp_path / "home"
    pub_ws = tmp_path / "shop-app"
    pub_ws.mkdir()
    _make_claude_chat(
        home,
        cwd=pub_ws,
        conv_id="c-open",
        user_text="Fix the flaky redis timeout in checkout",
        assistant_text="Increased redis pool timeout to 5s.",
        is_error=True,
    )
    _make_claude_chat(
        home,
        cwd=pub_ws,
        conv_id="c-priv",
        user_text="/private secret boardroom merger notes",
        assistant_text="Kept strictly hidden.",
        is_error=False,
    )

    mirror = tmp_path / "mirror"
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}})
    res = export_transcripts(
        cfg, mirror, roots=[home], machine="devbox", sources=("claude_code",)
    )
    assert res["conversations"] == {"open": 1, "hidden": 1}

    # 1) Default FTS5 event search on open/ finds public chat and never leaks hidden chat
    code, out, _ = _run_cli("find", "timeout", "--out", str(mirror), "--json")
    assert code == 0, out
    ev_data = json.loads(out)["data"]
    assert ev_data["mode"] == "events" and ev_data["lane"] == "open"
    assert ev_data["total_matches"] >= 1
    assert all("boardroom" not in str(e.get("text", "")).lower() for e in ev_data["events"])

    # Hidden text does NOT appear in default open lane
    code_leak, out_leak, _ = _run_cli("find", "boardroom", "--out", str(mirror), "--json")
    assert code_leak == 0
    assert json.loads(out_leak)["data"]["total_matches"] == 0

    # Explicit --lane hidden finds hidden chat locally
    code_hid, out_hid, _ = _run_cli(
        "find", "boardroom", "--out", str(mirror), "--lane", "hidden", "--json"
    )
    assert code_hid == 0, out_hid
    hid_data = json.loads(out_hid)["data"]
    assert hid_data["lane"] == "hidden" and hid_data["total_matches"] >= 1

    # 2) --errors filters to error tool_result events
    code_err, out_err, _ = _run_cli("find", "--errors", "--out", str(mirror), "--json")
    assert code_err == 0, out_err
    assert json.loads(out_err)["data"]["total_matches"] >= 1

    # 3) --files searches Markdown files directly
    code_f, out_f, _ = _run_cli("find", "timeout", "--files", "--out", str(mirror), "--json")
    assert code_f == 0, out_f
    fdata = json.loads(out_f)["data"]
    assert fdata["mode"] == "files" and len(fdata["matches"]) == 1

    # 4) --summary returns aggregated telemetry rollup
    code_s, out_s, _ = _run_cli("find", "--summary", "--out", str(mirror), "--json")
    assert code_s == 0, out_s
    sdata = json.loads(out_s)["data"]
    assert sdata["mode"] == "summary" and sdata["conversations_matched"] == 1
    code_sh, shout, _ = _run_cli("find", "--summary", "--out", str(mirror))
    assert code_sh == 0 and "1 conversations" in shout and "Harnesses" in shout

    # 5) --days lists daily index files
    code_d, out_d, _ = _run_cli("find", "--days", "--out", str(mirror), "--json")
    assert code_d == 0, out_d
    ddata = json.loads(out_d)["data"]
    assert ddata["mode"] == "days" and ddata["total"] >= 1

    # 6) Human-readable output renders cleanly without JSON envelope
    code_h, hout, _ = _run_cli("find", "timeout", "--out", str(mirror))
    assert code_h == 0 and "[open]" in hout and "devbox/" in hout

    # 7) Validation guards: mutually exclusive modes, --limit 0, & missing mirror
    code_bad, _, _ = _run_cli("find", "--files", "--summary", "--out", str(mirror), "--json")
    assert code_bad == 2
    code_zero, _, _ = _run_cli("find", "timeout", "--limit", "0", "--out", str(mirror), "--json")
    assert code_zero == 2
    code_miss, _, _ = _run_cli("find", "x", "--out", str(tmp_path / "missing"), "--json")
    assert code_miss == 2

    # 8) Terminal ANSI escape stripping in human output
    assert "\x1b" not in cli._safe_term_text("\x1b[31mRED\x1b[0m\x07ok")
    assert cli._safe_term_text("\x1b[31mRED\x1b[0m\x07ok") == "RED ok"


@pytest.mark.parametrize("detail", ["prose", "full"])
def test_failure_signals_agree_across_search_summary_and_audit(tmp_path: Path, detail: str) -> None:
    home, mirror = tmp_path / "home", tmp_path / "mirror"
    db = home / ".t3" / "userdata" / "statev2.sqlite"
    db.parent.mkdir(parents=True)
    records = [
        dict(type="user_message", text="Run the checks."),
        dict(type="dynamic_tool", toolName="delegate", status="failed", output="No worker"),
        dict(type="dynamic_tool", toolName="delegate", status="completed", output="Accepted"),
        dict(type="dynamic_tool", toolName="agent", status="cancelled", output="Stopped"),
        dict(type="command_execution", command="check", status="completed", exitCode=1,
             output="Two issues"),
        dict(type="command_execution", command="check", status="completed", exitCode=0,
             output="1 passed, 0 failed"),
        dict(type="assistant_message", text="Checked."),
    ]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(
            "CREATE TABLE orchestration_v2_projection_threads ("
            "thread_id TEXT PRIMARY KEY, title TEXT, worktree_path TEXT, model TEXT);"
            "CREATE TABLE orchestration_v2_events (sequence INT PRIMARY KEY, event_id TEXT, "
            "thread_id TEXT, event_type TEXT, payload_json TEXT);"
        )
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('job', 'Run', ?, 'codex')",
            (str(tmp_path),),
        )
        for i, record in enumerate(records, 1):
            item = dict(record, id=f"i{i}", startedAt=f"2026-12-19T10:00:0{i}Z")
            conn.execute(
                "INSERT INTO orchestration_v2_events VALUES (?, ?, 'job', 'item', ?)",
                (i, f"e{i}", json.dumps({"item": item})),
            )
    result = export_transcripts(
        config_from_mapping({}), mirror, roots=[home], machine="test-host",
        sources=("t3_code",), detail=detail,
    )
    assert result["complete"]

    def query(*args: str) -> dict:
        code, out, err = _run_cli(*args, "--out", str(mirror), "--json")
        assert code == 0, err
        return json.loads(out)["data"]

    hits = query("find", "--errors")
    assert [(e["tool_name"], e["turn_index"]) for e in hits["events"]] == [
        ("shell", 8), ("agent", 6), ("delegate", 2),
    ]
    page = query("find", "--errors", "--offset", "1", "--limit", "1")
    assert page["total_matches"] == 3 and page["events"] == hits["events"][1:2]
    summary = query("find", "--summary")["tool_error_breakdown"]
    audit = query("audit-mirror")
    assert audit["top_failing_tools"] == summary
    assert audit["summary"]["tool_errors"] == sum(row["count"] for row in summary) == 3
    assert sum(row["tool_errors"] for row in audit["daily_audit"]) == 3


def test_zero_failures_does_not_hide_independent_errors() -> None:
    from aitopsy.evidence.compaction import error_signature

    for clean in ("0 failed", "1 passed, 0 failed", "0 FAILED, 5 passed"):
        assert error_signature(clean) is None
        assert error_signature(clean, is_error=True)
        assert error_signature(clean, exit_code=1)
    for problem in ("10 failed", "job 0 failed", "0 failed to load", "error: denied, 0 failed"):
        assert error_signature(problem)
