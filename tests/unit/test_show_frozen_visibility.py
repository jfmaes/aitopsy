"""Frozen ``show --run`` visibility: judged on the pinned turns, fail closed when unknown.

Synthetic rows only. A single tool output stays openable to the operator when its frozen
status is known (the version froze statuses, or the board still holds that very version)
and is neither hidden nor truncated; a pin that knows no status at all, a hidden/truncated
flag (pinned, or on the current record of the same event), reasoning, ``meta``, a tool
call and tool output inside a multi-turn span are refused.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

from aitopsy.commands.show_frozen import _visible
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import PolicyBlockedError


def _board(*events: tuple[str, int, str, str, dict[str, Any]]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, conv_id TEXT, turn_index "
                 "INTEGER, author_kind TEXT, trust_tier TEXT, message_kind TEXT, meta_json TEXT)")
    conn.executemany("INSERT INTO events VALUES (?, 'c1', ?, ?, 'UNTRUSTED_TOOL_OR_WEB', ?, ?)",
                     [(e, i, a, k, json.dumps(m)) for e, i, a, k, m in events])
    return conn


def _turn(idx: int, author: str, kind: str, event: str) -> dict[str, Any]:
    return {"turn_index": idx, "author_kind": author, "message_kind": kind, "event_id": event,
            "text": "ImportError: cannot import name load_config"}


REF = SpanRef("c1", 3, 3, 0, 10, "00000000")


def _ok(board: sqlite3.Connection, turns: list[dict[str, Any]], status: Any,
        live: bool = False, ref: SpanRef = REF) -> bool:
    try:
        _visible(board, ref, turns, status=status, live_revision=live)
    except PolicyBlockedError as exc:
        assert exc.details["rule"] == "evidence.hidden"
        return False
    return True


def test_a_single_tool_output_with_known_status_stays_openable() -> None:
    out = [_turn(3, "tool_result", "error", "e3")]
    assert _ok(_board(), out, {3: {"is_error": True, "exit_code": 1}})
    assert _ok(_board(), out, {1: {"exit_code": 0}})  # the version froze statuses
    assert _ok(_board(("e3", 3, "tool_result", "error", {})), out, {}, live=True)


def test_unknown_or_concealed_tool_output_is_refused() -> None:
    out = [_turn(3, "tool_result", "tool_io", "e3")]
    assert not _ok(_board(), out, {})  # a pin that froze no status at all
    assert not _ok(_board(("e3", 3, "tool_result", "tool_io", {})), out, {}, live=False)
    assert not _ok(_board(("x9", 3, "tool_result", "tool_io", {})), out, {}, live=True)
    for flag in ("hidden", "truncated"):
        assert not _ok(_board(), out, {3: {flag: True}})
    hidden_now = _board(("e3", 3, "tool_result", "tool_io", {"truncated": True}))
    assert not _ok(hidden_now, out, {3: {"exit_code": 0}})  # the same event, flagged today


def test_reasoning_meta_commands_and_multi_turn_output_are_refused() -> None:
    board = _board()
    assert not _ok(board, [_turn(3, "assistant", "thinking", "e3")], {})
    assert not _ok(board, [_turn(3, "harness_injected", "meta", "e3")], {})
    assert not _ok(board, [_turn(3, "tool_call", "command", "e3")], {3: {"exit_code": 0}})
    assert not _ok(board, [_turn(3, "assistant", "attachment", "e3")], {})
    wide = SpanRef("c1", 2, 3, 0, 10, "00000000")
    pair = [_turn(2, "assistant", "text", "e2"), _turn(3, "tool_result", "tool_io", "e3")]
    assert not _ok(board, pair, {3: {"exit_code": 0}}, ref=wide)
    assert not _ok(board, pair[:1], {}, ref=wide)  # an incomplete span
    assert _ok(board, [_turn(3, "assistant", "text", "e3")], {})


@pytest.mark.parametrize("kind", ["text", "code", "diff"])
def test_visible_prose_is_openable_unless_the_current_record_hides_it(kind: str) -> None:
    prose = [_turn(3, "human_typed", kind, "e3")]
    assert _ok(_board(("e3", 3, "human_typed", kind, {})), prose, {})
    assert not _ok(_board(("e3", 3, "human_typed", kind, {"hidden": True})), prose, {})
    assert _ok(_board(("other", 3, "human_typed", kind, {"hidden": True})), prose, {})
