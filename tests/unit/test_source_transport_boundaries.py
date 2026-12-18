"""Source-adapter transport boundaries: private reasoning, clipped events, typed tool status.

Synthetic Antigravity, Claude Code and Codex records only. Hidden reasoning stays private
under any declared label, an unresolved clipped fragment is never a quotable turn or an
implied success, typed tool results keep their call ids and exit codes (``0`` distinct
from absent), and mixed Claude messages split at their typed block boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SnapshotMethod
from aitopsy.evidence import normalize_batch
from aitopsy.pipeline.ingest_helpers import raw_conversation
from aitopsy.sources import antigravity_join as agjoin
from aitopsy.sources import antigravity_transcript as agtr
from aitopsy.sources._util import tool_meta
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter

REMINDER = "<system-reminder>\nAlways run the formatter.\n</system-reminder>"
PEER = '[T3 Code: the agent in T3 thread "t-7" sent this message, not the user.]\nreview it'


def _logs(tmp_path: Path, compact: list[Any], full: list[Any] | None = None) -> tuple:
    a, b = tmp_path / "transcript.jsonl", tmp_path / "transcript_full.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in compact), encoding="utf-8")
    if full is None:
        return a.name, a, None, None
    b.write_text("".join(json.dumps(r) + "\n" for r in full), encoding="utf-8")
    return a.name, a, b.name, b


def _read(tmp_path: Path, compact: list[Any], full: list[Any] | None = None) -> list[dict]:
    return list(agtr.read_transcript_files(*_logs(tmp_path, compact, full)))


def _normalized(records: list[dict], adapter_id: str = "antigravity") -> Any:
    cand = SimpleNamespace(adapter_id=adapter_id, store_id="st")
    ref = NativeChatRef("st", "snap", "n1", "loc")
    raw, _model = raw_conversation("c1", "snap", cand, ref, records, config_from_mapping({}),
                                   0, {})
    return normalize_batch([raw]).conversations[0]


# -- Antigravity: private reasoning ----------------------------------------------------
def test_alternate_hidden_flags_and_bodies_never_become_visible_text(tmp_path: Path) -> None:
    rows = [
        {"type": "PLANNER_RESPONSE", "thought": True, "text": "HIDDEN_FLAG"},
        {"type": "PLANNER_RESPONSE", "analysis": True, "text": "HIDDEN_ANALYSIS"},
        {"type": "PLANNER_RESPONSE", "reasoning": "yes", "content": "HIDDEN_REASONING_FLAG"},
        {"type": "PLANNER_RESPONSE", "isThought": 1, "message": "HIDDEN_IS_THOUGHT"},
        {"type": "PLANNER_RESPONSE", "visibility": "hidden", "text": "HIDDEN_VISIBILITY"},
        {"type": "PLANNER_RESPONSE", "channel": "analysis", "text": "HIDDEN_CHANNEL"},
        {"type": "PLANNER_RESPONSE", "reasoning_content": "HIDDEN_BODY",
         "content": "Visible answer seven."},
        {"type": "PLANNER_RESPONSE", "thoughts": [{"text": "HIDDEN_LIST_BODY"}],
         "content": "Visible answer eight."},
        {"type": "PLANNER_RESPONSE", "parts": [
            {"kind": "reasoning", "text": "HIDDEN_PART_KIND"}, {"text": "Visible part nine."},
            {"thought": "true", "text": "HIDDEN_PART_FLAG"}]},
        {"type": "PLANNER_RESPONSE", "thought": False, "text": "Visible answer ten."},
        {"type": "THINKING", "text": "HIDDEN_UNKNOWN_TYPE"},
    ]
    records = _read(tmp_path, rows)
    for rec in records:
        if "HIDDEN_" in rec["text"]:
            assert rec["kind"] == "thinking", rec
        else:
            assert (rec["author"], rec["kind"]) == ("assistant", "text"), rec
    visible = [r["text"] for r in records if r["kind"] == "text"]
    assert visible == ["Visible answer seven.", "Visible answer eight.", "Visible part nine.",
                       "Visible answer ten."]
    conv = _normalized(records)
    assert not any("HIDDEN_" in e.text for e in conv.events if e.kind is MessageKind.TEXT)


def test_backfill_repeating_private_text_is_private_but_short_mentions_stay_visible(
    tmp_path: Path,
) -> None:
    secret = "I should compare both retry budgets before telling the user anything."
    rows = [
        {"type": "PLANNER_RESPONSE", "parts": [{"thought": True, "text": secret},
                                               {"text": "Use a retry budget of five."}],
         "content": f"{secret}\nUse a retry budget of five."},
        {"type": "PLANNER_RESPONSE", "thinking": "Check logs",
         "content": "Check logs first, then restart the worker."},
    ]
    records = _read(tmp_path, rows)
    visible = [r["text"] for r in records if r["kind"] == "text"]
    assert visible == ["Use a retry budget of five.", "Check logs first, then restart the worker."]
    assert all(secret not in r["text"] for r in records if r["kind"] != "thinking")


def test_divergent_compact_and_full_visibility_keeps_private_text_private(
    tmp_path: Path,
) -> None:
    compact = [
        {"type": "PLANNER_RESPONSE", "step_index": 1, "thought": True,
         "text": "Secret plan prefix", "truncated_fields": ["text"]},
        {"type": "PLANNER_RESPONSE", "step_index": 2, "truncated_fields": ["parts"],
         "parts": [{"type": "thinking", "text": "Private step"}, {"text": "Answer pre"}]},
        {"type": "PLANNER_RESPONSE", "step_index": 3, "content": "Short",
         "truncated_fields": ["content"]},
        {"type": "PLANNER_RESPONSE", "step_index": 4, "truncated_fields": ["thinking", "content"],
         "thinking": "Partial thought", "content": "Partial answer"},
    ]
    full = [
        {"type": "PLANNER_RESPONSE", "step_index": 1,
         "text": "Secret plan prefix and the rest of the private plan."},
        {"type": "PLANNER_RESPONSE", "step_index": 2,
         "parts": [{"text": "Private step written out in full"},
                   {"text": "Answer preserved completely."}]},
        {"type": "PLANNER_RESPONSE", "step_index": 3, "thought": True,
         "content": "Short private continuation"},
        {"type": "PLANNER_RESPONSE", "step_index": 4, "thinking": "Full thought text.",
         "content": "Full complete answer for step four."},
    ]
    records = _read(tmp_path, compact, full)
    by_step = {}
    for rec in records:
        by_step.setdefault(rec["locator"].split("#")[1], []).append(rec)
    for line in ("L1", "L2"):  # compact declared private what the full row shows: all private
        assert {r["kind"] for r in by_step[line]} == {"thinking"}
        assert all(r["meta"].get("ambiguous") for r in by_step[line])
    assert [r["kind"] for r in by_step["L3"]] == ["thinking"]  # full declares it private
    assert [(r["kind"], r["text"]) for r in by_step["L4"]] == [
        ("thinking", "Full thought text."), ("text", "Full complete answer for step four.")]
    assert all(r["locator"].startswith("transcript_full.jsonl#") for r in records)


def test_adjacent_duplicate_events_never_hydrate_and_neighbours_keep_visibility(
    tmp_path: Path,
) -> None:
    compact = [
        {"type": "PLANNER_RESPONSE", "step_index": 5, "content": "The parser is",
         "truncated_fields": ["content"]},
        {"type": "PLANNER_RESPONSE", "step_index": 6, "thought": True, "text": "HIDDEN_NEXT"},
        {"type": "PLANNER_RESPONSE", "step_index": 7, "content": "Visible neighbour answer."},
    ]
    full = [
        {"type": "PLANNER_RESPONSE", "step_index": 5, "content": "The parser is fixed."},
        {"type": "PLANNER_RESPONSE", "step_index": 5, "content": "The parser is broken."},
        {"type": "PLANNER_RESPONSE", "step_index": 6, "thought": True, "text": "HIDDEN_NEXT"},
        {"type": "PLANNER_RESPONSE", "step_index": 7, "content": "Visible neighbour answer."},
    ]
    first, hidden, neighbour = _read(tmp_path, compact, full)
    assert (first["kind"], first["meta"]["truncated"]) == ("meta", True)  # ambiguous: unresolved
    assert first["locator"] == "transcript.jsonl#L1#m0" and first["text"] == "The parser is"
    assert hidden["kind"] == "thinking"
    assert (neighbour["kind"], neighbour["text"]) == ("text", "Visible neighbour answer.")


def test_unresolved_fragments_are_never_quotable_or_typed_and_complete_prose_survives(
    tmp_path: Path,
) -> None:
    rows = [
        {"type": "USER_INPUT", "text": "Never change the currency", "truncated_fields": ["text"]},
        {"type": "PLANNER_RESPONSE", "content": "All 73 tests pass", "truncatedFields": "content"},
        {"type": "PLANNER_RESPONSE", "thinking": "Clipped private",
         "truncated_fields": ["thinking"],
         "content": "Complete visible answer about src/receipt.py."},
        {"type": "PLANNER_RESPONSE", "content": "Odd declaration", "truncated_fields": True},
        "not an object",
        {"type": "USER_INPUT", "text": "Ordinary complete question?"},
    ]
    records = _read(tmp_path, rows)
    user, clipped, thought, answer, odd, broken, typed = records
    assert (user["author"], user["kind"]) == ("harness_injected", "meta")
    assert user["meta"]["truncated"] and user["meta"]["is_meta"]
    assert (clipped["kind"], clipped["meta"]["truncated"]) == ("meta", True)
    assert thought["kind"] == "thinking"
    assert (answer["kind"], answer["meta"].get("truncated")) == ("text", None)
    assert odd["kind"] == "meta" and odd["meta"]["truncated"]  # unreadable declaration: clipped
    assert broken["meta"] == {"unparseable": True} and broken["text"] == ""
    assert typed["author"] == "human_typed" and typed["meta"]["author_unverified"]
    conv = _normalized(records)
    quotable = [e.text for e in conv.events if e.kind is MessageKind.TEXT]
    assert quotable == ["Complete visible answer about src/receipt.py.",
                        "Ordinary complete question?"]


# -- Antigravity: clipped tool results and typed status ---------------------------------
def test_truncated_typed_tool_results_hydrate_only_from_a_proven_bounded_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agjoin, "MAX_FULL_TOOL_BYTES", 2000)
    call = {"type": "PLANNER_RESPONSE", "step_index": 0, "tool_calls": [
        {"name": "run_command", "id": "call_a", "args": {"command": "pytest -q",
                                                         "description": "FAKE_ASSERTION"}}]}
    compact = [
        call,
        {"type": "TOOL_RESULT", "step_index": 1, "tool_call_id": "call_a", "text": "Running",
         "truncated_fields": ["text"]},
        {"type": "TOOL_RESULT", "step_index": 2, "tool_call_id": "call_b", "text": "Partial out",
         "truncated_fields": ["text"]},
        {"type": "ERROR_MESSAGE", "step_index": 3, "error": "Boom partial",
         "truncated_fields": ["error"]},
        {"type": "GENERIC", "step_index": 4, "text": "log head", "truncated_fields": ["text"]},
        {"type": "TOOL_RESULT", "step_index": 5, "tool_call_id": "call_c", "text": "Big head",
         "truncated_fields": ["text"]},
    ]
    summary = "collected 9 items\n" + "test line\n" * 30 + "9 passed in 0.42s"
    full = [
        call,
        {"type": "TOOL_RESULT", "step_index": 1, "tool_call_id": "call_a", "text": summary,
         "exit_code": 0},
        {"type": "TOOL_RESULT", "step_index": 2, "tool_call_id": "call_x", "text": "9 passed"},
        {"type": "ERROR_MESSAGE", "step_index": 3, "error": "Boom: ValueError in src/x.py"},
        {"type": "GENERIC", "step_index": 4, "text": "full generic log " * 400},
        {"type": "TOOL_RESULT", "step_index": 5, "tool_call_id": "call_c", "text": "x" * 5000},
    ]
    decoded: list[int] = []
    real_loads = json.loads

    def spy(raw: Any, **kw: Any) -> Any:
        decoded.append(len(raw))
        return real_loads(raw, **kw)

    monkeypatch.setattr(agjoin.json, "loads", spy)
    tool_call, ok, mismatched, error, generic, oversized = _read(tmp_path, compact, full)
    assert max(decoded) < 2000  # neither the GENERIC noise nor the oversized dump decoded
    assert tool_call["meta"]["tool_call_id"] == "call_a"
    assert tool_call["meta"]["command"] == "pytest -q"
    assert ok["text"].endswith("9 passed in 0.42s") and ok["kind"] == "tool_io"
    assert ok["locator"] == "transcript_full.jsonl#L2"
    assert (ok["meta"]["exit_code"], ok["meta"]["tool_call_id"]) == (0, "call_a")
    assert "truncated" not in ok["meta"] and "is_error" not in ok["meta"]
    for clipped in (mismatched, generic, oversized):
        assert (clipped["kind"], clipped["meta"]["truncated"]) == ("meta", True)
        assert clipped["locator"].startswith("transcript.jsonl#")
    assert mismatched["meta"]["tool_call_id"] == "call_b" and mismatched["text"] == "Partial out"
    assert (error["kind"], error["meta"]["is_error"]) == ("error", True)
    assert error["text"] == "Boom: ValueError in src/x.py"


def test_tool_rows_carry_only_typed_status(tmp_path: Path) -> None:
    rows = [
        {"type": "TOOL_RESULT", "text": "ok", "exit_code": 0},
        {"type": "TOOL_RESULT", "text": "plain"},
        {"type": "TOOL_RESULT", "text": "bad", "exit_code": "2"},
        {"type": "TOOL_RESULT", "text": "flag", "exit_code": True},
        {"type": "TOOL_RESULT", "text": "str", "is_error": "false"},
        {"type": "TOOL_RESULT", "text": "stopped", "status": "CANCELLED"},
        {"type": "TOOL_RESULT", "text": "slow", "state": "timed_out"},
        {"type": "ERROR_MESSAGE", "text": "oops", "is_error": False},
        {"type": "TOOL_RESULT", "text": "y", "isError": True, "toolCallId": "c-9"},
        {"type": "TOOL_RESULT", "text": "z", "tool_call_id": "bad id with spaces"},
        {"type": "TOOL_RESULT", "text": "nested", "metadata": {"exitCode": 1}},
    ]
    status = [
        ({k: v for k, v in r["meta"].items()
          if k in ("exit_code", "is_error", "tool_status", "tool_call_id")}, r["kind"])
        for r in _read(tmp_path, rows)
    ]
    assert status == [
        ({"exit_code": 0}, "tool_io"),
        ({}, "tool_io"),
        ({"exit_code": 2}, "error"),
        ({}, "tool_io"),
        ({}, "tool_io"),
        ({"tool_status": "cancelled"}, "error"),
        ({"tool_status": "timedout"}, "error"),
        ({"is_error": True}, "error"),
        ({"is_error": True, "tool_call_id": "c-9"}, "error"),
        ({}, "tool_io"),
        ({"exit_code": 1}, "error"),
    ]


def test_call_ids_are_identity_on_otherwise_identical_rows() -> None:
    base = {"type": "TOOL_RESULT", "step_index": 4, "ts": "2026-03-01T10:04:00Z"}
    assert agjoin.same_event({**base, "tool_call_id": "a"}, {**base, "tool_call_id": "a"})
    assert not agjoin.same_event({**base, "tool_call_id": "a"}, {**base, "tool_call_id": "b"})
    assert not agjoin.same_event(dict(base), {**base, "tool_call_id": "b"})
    assert not agjoin.same_event({**base, "callId": "a"}, dict(base))
    assert not agjoin.same_event({"type": "TOOL_RESULT"}, {"type": "TOOL_RESULT"})
    assert not agjoin.same_event({**base, "step_index": True}, {**base, "step_index": True})


def test_hydration_streams_a_bounded_window_of_the_full_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    compact = [{"type": "TOOL_RESULT", "step_index": 0, "tool_call_id": "c0", "text": "head",
                "truncated_fields": ["text"]}]
    full = [{"type": "TOOL_RESULT", "step_index": 0, "tool_call_id": "c0", "text": "0 failed"}]
    full += [{"type": "GENERIC", "step_index": i, "text": "noise"} for i in range(1, 500)]
    consumed: list[int] = []
    real = agjoin.bounded_lines

    def counting(path: Any, **kw: Any) -> Any:
        for row in real(path, **kw):
            consumed.append(row[0])
            yield row

    monkeypatch.setattr(agjoin, "bounded_lines", counting)
    (rec,) = _read(tmp_path, compact, full)
    assert rec["text"] == "0 failed" and max(consumed) <= 3


def test_antigravity_status_survives_normalization(tmp_path: Path) -> None:
    compact = [
        {"type": "USER_INPUT", "step_index": 0, "text": "Fix rounding in src/receipt.py."},
        {"type": "TOOL_RESULT", "step_index": 1, "tool_call_id": "check_b",
         "text": "Running receipt tests now.", "truncated_fields": ["text"]},
        {"type": "TOOL_RESULT", "step_index": 2, "tool_call_id": "check_c",
         "text": "Tests were launched." * 14, "exit_code": 7, "is_error": True},
        {"type": "TOOL_RESULT", "step_index": 3, "tool_call_id": "check_d",
         "text": "Unverified prefix", "truncated_fields": ["text"]},
    ]
    full = [dict(compact[0]),
            {"type": "TOOL_RESULT", "step_index": 1, "tool_call_id": "check_b",
             "text": "73 passed in 1.80s", "exit_code": 0}, dict(compact[2])]
    conv = _normalized(_read(tmp_path, compact, full))
    events = {e.blocks[0].meta.get("tool_call_id"): e for e in conv.events}
    ok, failed, clipped = events["check_b"], events["check_c"], events["check_d"]
    assert (ok.kind, ok.text, ok.blocks[0].meta["exit_code"]) == (
        MessageKind.TOOL_IO, "73 passed in 1.80s", 0)
    assert failed.kind is MessageKind.ERROR
    assert (failed.blocks[0].meta["exit_code"], failed.blocks[0].meta["is_error"]) == (7, True)
    assert clipped.kind is MessageKind.META and clipped.blocks[0].meta["truncated"] is True


# -- Claude Code: typed block boundaries -------------------------------------------------
def _claude(
    tmp_path: Path, turns: list[tuple[str, Any]], envelope: dict[int, dict[str, Any]] | None = None
) -> tuple[Any, Any]:
    home = tmp_path / "home"
    sid = "91000100-2222-4551-8101-121212121211"
    path = home / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (role, content) in enumerate(turns):
        extra = (envelope or {}).get(i, {})
        rows.append({"type": role, "sessionId": sid, "uuid": f"u-{i}", "cwd": "/work/demo",
                     "timestamp": f"2026-03-01T10:{i:02d}:00Z",
                     "message": {"role": role, "content": content}, **extra})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    snap = Snapshot("snap-1", "st", SnapshotMethod.FILE_COPY, str(path.parent), "d", 1, "now")
    adapter = ClaudeCodeAdapter()
    adapter.files = lambda _s: [(f"-repo/{sid}.jsonl", path)]  # type: ignore[method-assign]
    return adapter, snap


MIXED = [
    ("user", "Inspect src/receipt.py to fix total rounding errors."),
    ("assistant", [
        {"type": "text", "text": "Run pytest tests/test_receipt.py after the change."},
        {"type": "tool_use", "id": "unit", "name": "Bash",
         "input": {"command": "pytest tests/test_receipt.py",
                   "description": "FAKE_TOOL_ASSERTION"}},
        {"type": "tool_use", "id": "docs", "name": "Bash",
         "input": {"command": "pytest tests/test_guides.py"}},
    ]),
    ("user", [
        {"type": "tool_result", "tool_use_id": "docs", "content": "73 passed in 1.80s",
         "is_error": False},
        {"type": "tool_result", "tool_use_id": "unit",
         "content": "ValueError: an incorrect VAT amount in src/receipt.py", "is_error": True},
        {"type": "text", "text": "Preserve the VAT column too."},
    ]),
    ("assistant", "I will inspect the invoice parser in src/receipt.py."),
]


def test_mixed_claude_messages_split_at_typed_block_boundaries(tmp_path: Path) -> None:
    adapter, snap = _claude(tmp_path, MIXED)
    (ref,) = adapter.list_chats(snap)[0]
    recs = list(adapter.read_chat(snap, ref))
    shape = [(r["locator"].split("#", 1)[1], r["author"], r["kind"]) for r in recs]
    assert shape == [
        ("L1", "human_typed", "text"),
        ("L2#b0", "assistant", "text"),
        ("L2#b1", "tool_call", "tool_io"),
        ("L2#b2", "tool_call", "tool_io"),
        ("L3#b0", "tool_result", "tool_io"),
        ("L3#b1", "tool_result", "tool_io"),
        ("L3#b2", "human_pasted", "text"),
        ("L4", "assistant", "text"),
    ]
    assert [r["seq"] for r in recs] == list(range(len(recs)))
    assert [r["meta"].get("tool_use_id") for r in recs[2:6]] == ["unit", "docs", "docs", "unit"]
    assert [r["meta"].get("is_error") for r in recs[4:6]] == [False, True]
    assert recs[2]["meta"]["command"] == "pytest tests/test_receipt.py"
    assert all("FAKE_TOOL_ASSERTION" not in r["text"] for r in recs if r["author"] != "tool_call")
    assert all("description" not in json.dumps(r["meta"]) for r in recs)
    assert recs[6]["meta"]["mixed_transport"] is True
    assert "author_unverified" not in recs[6]["meta"]
    conv = _normalized(recs, "claude_code")
    authors = {e.text: (e.author.value, e.kind) for e in conv.events}
    assert authors["Preserve the VAT column too."] == ("human_pasted", MessageKind.TEXT)
    assert authors["73 passed in 1.80s"] == ("tool_result", MessageKind.TOOL_IO)
    assert authors["Run pytest tests/test_receipt.py after the change."] == (
        "assistant", MessageKind.TEXT)
    assert sum(1 for e in conv.events if e.kind is MessageKind.ERROR) == 1


def test_text_beside_tool_results_is_never_upgraded_to_typed_human(tmp_path: Path) -> None:
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "done"}
    adapter, snap = _claude(tmp_path, [
        ("user", [result, {"type": "text", "text": REMINDER}]),
        ("user", [result, {"type": "text", "text": PEER}]),
        ("user", [result, {"type": "text", "text": "Please keep the VAT column."}]),
        ("user", [result, {"type": "text", "text": "Hook said: keep going."}]),
    ], {3: {"isMeta": True}})
    (ref,) = adapter.list_chats(snap)[0]
    texts = [r for r in adapter.read_chat(snap, ref) if r["author"] != "tool_result"]
    assert [r["author"] for r in texts] == [
        "human_pasted", "peer_agent", "human_pasted", "harness_injected"]
    assert texts[1]["meta"]["peer_thread_id"] == "t-7"
    conv = _normalized(list(adapter.read_chat(snap, ref)), "claude_code")
    assert {e.author.value for e in conv.events if e.author.is_human} == {"human_pasted"}
    assert not any(REMINDER.split("\n")[1] in e.text for e in conv.events
                   if e.author.is_human)


def test_unpaired_or_untyped_results_stay_plain_observations(tmp_path: Path) -> None:
    adapter, snap = _claude(tmp_path, [
        ("user", [{"type": "tool_result", "content": "orphan output"},
                  {"type": "text", "text": "Note beside an orphan."}]),
        ("user", [{"type": "tool_result", "tool_use_id": "x9", "content": "string flag",
                   "is_error": "false"}]),
        ("assistant", [{"type": "text", "text": "  "},
                       {"type": "tool_use", "id": "solo", "name": "Read",
                        "input": {"file_path": "src/a.py"}}]),
    ])
    (ref,) = adapter.list_chats(snap)[0]
    orphan, note, flagged, solo = adapter.read_chat(snap, ref)
    assert orphan["author"] == "tool_result" and "tool_use_id" not in orphan["meta"]
    assert "is_error" not in orphan["meta"] and note["author"] == "human_pasted"
    assert flagged["locator"].endswith("#L2") and flagged["meta"] == {
        **flagged["meta"], "tool_use_id": "x9"}
    assert "is_error" not in flagged["meta"]  # "false" is not a typed status flag
    assert (solo["author"], solo["locator"].rsplit("#", 1)[-1]) == ("tool_call", "L3")
    assert solo["meta"]["path"] == "src/a.py" and solo["meta"]["tool_use_id"] == "solo"


def test_split_records_keep_identity_dedup_and_incremental_digests(tmp_path: Path) -> None:
    same = {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}
    turns = [("assistant", [{**same, "id": "a"}, {**same, "id": "b"}]),
             ("user", [{"type": "tool_result", "tool_use_id": "a", "content": "x.txt",
                        "is_error": False},
                       {"type": "tool_result", "tool_use_id": "b", "content": "x.txt",
                        "is_error": False}])]
    adapter, snap = _claude(tmp_path, turns)
    (ref,) = adapter.list_chats(snap)[0]
    recs = list(adapter.read_chat(snap, ref))
    assert recs == list(adapter.read_chat(snap, ref))  # deterministic re-read
    conv = _normalized(recs, "claude_code")
    assert len(conv.events) == 4 and len({e.event_id for e in conv.events}) == 4
    assert [e.blocks[0].meta.get("tool_use_id") for e in conv.events] == ["a", "b", "a", "b"]
    first = adapter.changes(snap, None)
    assert adapter.changes(snap, first.next_cursor).is_empty
    turns[1][1][1]["is_error"] = True  # only one result's typed status flips
    adapter, snap = _claude(tmp_path, turns)
    assert [r.native_id for r in adapter.changes(snap, first.next_cursor).changed] == [
        ref.native_id]


# -- Codex and shared typed telemetry -----------------------------------------------------
def test_tool_meta_exit_codes_are_typed() -> None:
    assert tool_meta(exit_code=0) == {"exit_code": 0}
    assert tool_meta(exit_code="-2") == {"exit_code": -2}
    assert tool_meta(exit_code=3.0) == {"exit_code": 3}
    for junk in (True, False, 1.5, "ok", 2**40, None):
        assert tool_meta(exit_code=junk) == {}


def test_codex_outputs_join_only_unambiguous_calls_and_read_typed_status(
    tmp_path: Path,
) -> None:
    def item(payload: dict[str, Any]) -> dict[str, Any]:
        return {"timestamp": "2026-01-02T10:00:00Z", "type": "response_item", "payload": payload}

    def call(cid: str, cmd: str) -> dict[str, Any]:
        return item({"type": "function_call", "name": "shell", "call_id": cid,
                     "arguments": json.dumps({"command": ["bash", "-lc", cmd]})})

    nested = "[" * 5000 + "]" * 5000
    rows = [
        {"timestamp": "2026-01-02T10:00:00Z", "type": "session_meta",
         "payload": {"id": "s1", "cwd": "/work"}},
        call("dup", "rm -rf build"), call("dup", "pytest -q"),
        item({"type": "function_call_output", "call_id": "dup", "output": "1 passed"}),
        call("c2", "ls"),
        item({"type": "function_call_output", "call_id": "c2",
              "output": json.dumps({"output": "a.txt", "metadata": {"exit_code": 0}})}),
        item({"type": "function_call_output", "call_id": "c3",
              "output": json.dumps({"content": "nope", "success": False})}),
        item({"type": "function_call_output", "call_id": "c4", "output": nested}),
    ]
    path = tmp_path / "rollout-2026-01-02T10-00-00-11111111-2222-3333-4444-555555555555.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    recs = list(CodexAdapter()._read_rollout(path, path.name))
    outputs = {r["meta"]["call_id"]: r["meta"] for r in recs if r["author"] == "tool_result"}
    assert "command" not in outputs["dup"]  # a re-used call id proves no pairing
    assert outputs["c2"]["command"] == "bash -lc ls" and outputs["c2"]["exit_code"] == 0
    assert outputs["c3"]["is_error"] is True and "exit_code" not in outputs["c3"]
    assert "exit_code" not in outputs["c4"] and "is_error" not in outputs["c4"]
