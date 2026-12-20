"""Tests for ``aitopsy find`` over exported open/ and hidden/ transcript mirrors."""

from __future__ import annotations

import io
import json
from pathlib import Path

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
