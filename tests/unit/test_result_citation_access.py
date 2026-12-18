"""Visible tool outcomes open as cited evidence without becoming raw agent context."""

from pathlib import Path

import pytest
import test_raw_context_privacy as evidence

from aitopsy.errors import PolicyBlockedError


def test_reopen_tool_results_without_showing_hidden_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = "ObservedOutcome"  # visible in an explicit show, absent from MCP context
    trust = "UNTRUSTED_TOOL_OR_WEB"
    rows = [
        evidence.TURNS[0],
        ("tool_result", trust, "error", {"exit_code": 5}, f"{marker} 1 failed"),
        ("tool_result", trust, "tool_io", {"exit_code": 0}, f"{marker} 7 passed"),
        ("tool_result", trust, "tool_io", {"truncated": True}, f"{marker} incomplete"),
        ("tool_result", trust, "error", {"hidden": True}, f"{marker} hidden"),
        ("tool_call", trust, "command", {}, f"{marker} command"),
        ("tool_call", trust, "tool_io", {}, f"{marker} call"),
    ]
    monkeypatch.setattr(evidence, "TURNS", rows)
    paths = evidence._state(tmp_path)
    for i in (1, 2):
        receipt = evidence._show(paths, i, "local_only")
        assert receipt["verified"] and receipt["text"] == rows[i][4]
    for i in (3, 4, 5, 6):
        with pytest.raises(PolicyBlockedError):
            evidence._show(paths, i, "private")
    ctx = evidence._ctx(paths)
    try:
        assert marker not in str(evidence._open(ctx, 0, 3))
        assert not evidence._search(ctx, marker)["results"]
    finally:
        ctx.board.close()
        ctx.projection.close()
