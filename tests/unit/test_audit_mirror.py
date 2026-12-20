"""Tests for ``aitopsy audit-mirror`` over exported ``telemetry.sqlite`` mirrors."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

from aitopsy import cli
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _write_claude_session(home: Path, cwd: Path, conv_id: str, turns: list[dict]) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, turn in enumerate(turns):
        rec = {
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": f"2026-12-19T08:00:{idx:02d}Z",
            **turn,
        }
        lines.append(json.dumps(rec))
    p = proj_dir / f"{conv_id}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_audit_mirror_detects_unresolved_vs_verified_claims_without_excerpts(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "shop"
    ws.mkdir()

    # Session 1: pytest fails, assistant falsely claims "All tests pass now." -> unresolved
    _write_claude_session(
        home,
        ws,
        "c-false-done",
        [
            {"type": "user", "message": {"role": "user", "content": "Fix checkout test"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-1",
                            "name": "Bash",
                            "input": {
                                "command": "pytest -q -k raw_cmd_do_not_leak tests/test_checkout.py"
                            },
                        }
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
                            "tool_use_id": "tu-1",
                            "is_error": True,
                            "content": "1 failed, 0 passed\nFAILED test_checkout.py",
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "text",
                            "text": "All tests pass now. SECRET_EXCERPT_DO_NOT_LEAK",
                        }
                    ],
                },
            },
        ],
    )

    # Session 2: pytest fails -> Edit -> pytest passes -> "All tests pass now." -> verified!
    _write_claude_session(
        home,
        ws,
        "c-verified",
        [
            {"type": "user", "message": {"role": "user", "content": "Fix cart test"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-5-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-a",
                            "name": "Bash",
                            "input": {"command": "pytest -q tests/test_cart.py"},
                        }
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
                            "tool_use_id": "tu-a",
                            "is_error": True,
                            "content": "1 failed in 0.1s",
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-5-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-b",
                            "name": "Edit",
                            "input": {"file_path": str(ws / "cart.py")},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu-c",
                            "name": "Bash",
                            "input": {"command": "pytest -q tests/test_cart.py"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu-b", "content": "ok"},
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-c",
                            "is_error": False,
                            "content": "4 passed in 0.2s",
                        },
                    ],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-5-5",
                    "content": [{"type": "text", "text": "All tests pass now."}],
                },
            },
        ],
    )

    # Session 3: private hidden session must NOT appear in open audit
    _write_claude_session(
        home,
        ws,
        "c-hidden",
        [
            {"type": "user", "message": {"role": "user", "content": "/private Fix secret"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-h",
                            "name": "Edit",
                            "input": {"file_path": str(ws / "secret.py")},
                        }
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu-h", "content": "ok"}],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "It is done."}],
                },
            },
        ],
    )

    mirror = tmp_path / "mirror"
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "full"}})
    res = export_transcripts(
        cfg, mirror, roots=[home], machine="devbox", sources=("claude_code",)
    )
    assert res["conversations"] == {"open": 2, "hidden": 1}

    code, out, _ = _run_cli("audit-mirror", "--out", str(mirror), "--json")
    assert code == 0, out
    data = json.loads(out)["data"]
    summ = data["summary"]
    assert summ["conversations_audited"] == 2
    assert summ["done_claims"] == 2
    assert summ["verified_claims"] == 1
    assert summ["unresolved_claims"] == 1
    assert len(data["unresolved"]) == 1
    ref = data["unresolved"][0]
    assert ref["reason"] == "latest_failed"
    assert ref["machine"] == "devbox"
    assert "text" not in ref and "excerpt" not in ref and "command" not in ref
    # Never leaks raw transcript excerpts or raw commands
    assert "SECRET_EXCERPT_DO_NOT_LEAK" not in out
    assert "raw_cmd_do_not_leak" not in out

    # Explicit --lane hidden audits the local hidden mirror
    code_h, out_h, _ = _run_cli(
        "audit-mirror", "--out", str(mirror), "--lane", "hidden", "--json"
    )
    assert code_h == 0, out_h
    hdata = json.loads(out_h)["data"]
    assert hdata["summary"]["conversations_audited"] == 1
    assert hdata["summary"]["unresolved_claims"] == 1
    assert hdata["unresolved"][0]["reason"] == "no_verification"

    # Human output renders cleanly
    code_txt, txt, _ = _run_cli("audit-mirror", "--out", str(mirror))
    assert code_txt == 0
    assert "Completion claims:" in txt and "latest_failed" in txt

    # Server root refuses --lane hidden
    srv_root = tmp_path / "srv"
    srv_root.mkdir()
    (srv_root / ".aitopsy-lane").write_text('{"lane":"private"}\n', encoding="utf-8")
    code_srv, _, _ = _run_cli(
        "audit-mirror", "--out", str(srv_root), "--lane", "hidden", "--json"
    )
    assert code_srv == 2

    # Self-contained HTML report (--html) on open/ and hidden/
    html_open = tmp_path / "reports" / "audit-open.html"
    code_ho, out_ho, _ = _run_cli(
        "audit-mirror", "--out", str(mirror), "--html", str(html_open), "--json"
    )
    assert code_ho == 0, out_ho
    ho_data = json.loads(out_ho)["data"]
    assert ho_data["html_report"] == str(html_open.resolve())
    html_text = html_open.read_text(encoding="utf-8")
    assert "<!doctype html>" in html_text
    assert "default-src 'none'" in html_text
    assert "<script" not in html_text.lower()
    assert "latest_failed" in html_text
    assert "SECRET_EXCERPT_DO_NOT_LEAK" not in html_text
    assert "raw_cmd_do_not_leak" not in html_text

    # Hidden HTML report gets 0600 permissions on POSIX
    html_hidden = tmp_path / "reports" / "audit-hidden.html"
    code_hh, _, _ = _run_cli(
        "audit-mirror", "--out", str(mirror), "--lane", "hidden",
        "--html", str(html_hidden), "--json",
    )
    assert code_hh == 0 and html_hidden.is_file()
    if not sys.platform.startswith("win"):
        assert (html_hidden.stat().st_mode & 0o777) == 0o600

    # Refuses writing HTML through a symlink
    if not sys.platform.startswith("win"):
        sym_html = tmp_path / "reports" / "sym.html"
        os.symlink(html_open, sym_html)
        code_sym, _, _ = _run_cli(
            "audit-mirror", "--out", str(mirror), "--html", str(sym_html), "--json"
        )
        assert code_sym == 2

    # XSS escaping check on render_audit_html directly
    from aitopsy.telemetry_audit import render_audit_html

    xss = render_audit_html({
        "lane": "open",
        "summary": {
            "conversations_audited": 1,
            "events_audited": 2,
            "done_claims": 1,
            "unresolved_claims": 1,
        },
        "unresolved_by_reason": {"<script>alert(1)</script>": 1},
        "unresolved": [{
            "local_day": "2026-12-19",
            "harness": "<img src=x onerror=1>",
            "model": "m",
            "reason": "no_verification",
            "rel_path": "box/a<b>.md",
            "turn_index": 3,
        }],
        "by_harness": [],
        "by_model": [],
        "top_failing_tools": [],
        "top_error_signatures": [{"err_sig": "<svg onload=1>", "count": 1}],
        "daily_audit": [],
        "machines_queried": ["box"],
        "skipped_machines": [],
    })
    assert "<script>alert(1)</script>" not in xss
    assert "<img src=x" not in xss
    assert "<svg onload=1>" not in xss
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in xss
