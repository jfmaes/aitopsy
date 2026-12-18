"""Declared message visibility across Claude Code, Codex, T3 and generic JSONL transports.

Synthetic stores only. A message whose container (line envelope, payload, row, event
payload) or nested message declares a true hidden or thought flag, a private channel, a
hidden visibility or a thinking type stays one record with its usual locator that is
``THINKING`` (assistant reasoning) or ``META`` and flagged ``hidden``; a hidden user
message is asserted ``harness_injected`` and never becomes typed input. A reasoning block
inside a visible message never joins the answer, structured output holding reasoning is
never serialized, and prose that merely mentions "analysis", "hidden" or "private" stays
an ordinary visible turn.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SnapshotMethod
from aitopsy.evidence import normalize_batch
from aitopsy.pipeline.ingest_helpers import raw_conversation
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.sources import _visibility as vis
from aitopsy.sources import t3_items
from aitopsy.sources._util import content_privacy, flatten_content
from aitopsy.sources.chatgpt_export import _content_text
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter, decode_item
from aitopsy.sources.export_decoders import decode_perplexity
from aitopsy.sources.generic_export import GenericExportAdapter
from aitopsy.sources.opencode_v2 import part_records
from aitopsy.sources.t3_code import T3CodeAdapter, _payload_text

ANSWER = ("Set the cache pool timeout in src/cache.py to 30 seconds before retrying "
          "failed requests during staging deployments.")
QUESTION = "How long should src/cache.py wait before retrying a failed request?"
PROSE = ("The analysis channel note is private: the hidden flag stays internal until the "
         "visible thinking summary in src/notes.py is reviewed.")
FLAGS = [({"channel": "analysis"}, "thinking"), ({"hidden": True}, "meta"),
         ({"visibility": "internal"}, "meta"), ({"isThinking": True}, "thinking"),
         ({"thought": "true"}, "thinking"), ({"visible": False}, "meta")]


def _normalized(records: list[dict], adapter_id: str) -> Any:
    cand = SimpleNamespace(adapter_id=adapter_id, store_id="st")
    ref = NativeChatRef("st", "snap", "n1", "loc")
    raw, _model = raw_conversation("c1", "snap", cand, ref, records, config_from_mapping({}),
                                   0, {})
    return normalize_batch([raw]).conversations[0]


# -- shared helpers ---------------------------------------------------------------------
def test_flatten_keeps_only_visible_blocks_unless_asked() -> None:
    content = [
        {"type": "reasoning", "text": "R1"},
        {"type": "output_text", "text": "visible one"},
        {"type": "text", "text": "R2", "hidden": True},
        {"type": "text", "text": "R3", "thinking": "R3 body"},
        {"type": "tool_result", "content": [{"type": "thinking", "thinking": "R4"},
                                            {"type": "text", "text": "visible two"}]},
        {"type": "note", "thinking": ""},
        "visible three",
    ]
    text, types = flatten_content(content)
    assert text == "visible one\nvisible two\nvisible three"
    assert types == ["reasoning", "output_text", "text", "text", "tool_result", "note", "text"]
    full = flatten_content(content, include_private=True)[0]
    assert all(t in full for t in ("R1", "R2", "R3", "R4", "visible one"))
    assert flatten_content({"type": "thinking", "thinking": "R5"}) == ("", ["thinking"])
    assert flatten_content({"parts": [{"text": "a"}, {"text": "R6", "thought": True}]})[0] == "a"
    assert content_privacy([{"type": "reasoning", "text": "R1"}]) == vis.REASONING
    assert content_privacy([{"type": "text", "text": "a"}, {"type": "reasoning"}]) is None
    assert content_privacy("plain") is None and content_privacy([]) is None


def test_container_privacy_reads_declarations_not_bodies_or_words() -> None:
    assert vis.declared_privacy({"channel": "analysis"}) == vis.REASONING
    assert vis.declared_privacy({"isThinking": 1}) == vis.REASONING
    assert vis.declared_privacy({"visibility": "Internal"}) == vis.HIDDEN
    assert vis.declared_privacy({"visible": "false", "hidden": True}) == vis.HIDDEN
    assert vis.declared_privacy({"thinking": "a sibling body, not a flag"}) is None
    assert vis.declared_privacy({"text": PROSE, "channel": "final"}) is None
    assert vis.declared_privacy({"type": "thinking"}, type_keys=()) is None
    assert vis.strongest(vis.HIDDEN, None, vis.REASONING) == vis.REASONING
    author, kind, flags = vis.privatize(AuthorKind.HUMAN_TYPED, vis.REASONING)
    assert (author, kind, flags) == (AuthorKind.HARNESS_INJECTED, MessageKind.META,
                                     {"hidden": True})
    assert vis.privatize(AuthorKind.ASSISTANT, vis.HIDDEN)[1] is MessageKind.META
    assert vis.holds_private({"output": [{"type": "reasoning", "text": "x"}]})
    assert not vis.holds_private({"output": [{"type": "text", "text": "x"}], "n": 1})


def test_other_surfaces_share_the_visible_flattening() -> None:
    parts = ["Answer A", {"type": "thinking", "text": "PRIVATE_PART"}, {"text": "Answer B"}]
    text, kind, _ctype = _content_text(
        {"content": {"content_type": "multimodal_text", "parts": parts}})
    assert (text, kind) == ("Answer A\nAnswer B", MessageKind.TEXT)

    def records(part: dict[str, Any]) -> list[dict[str, Any]]:
        return part_records(part, role="assistant", author=AuthorKind.ASSISTANT, locator="p",
                            seq=0, ts=None, meta={}, raw=b"{}")

    (thought,) = records({"type": "reasoning",
                          "content": [{"type": "reasoning_text", "text": "Plan first."}]})
    assert (thought["kind"], thought["text"]) == ("thinking", "Plan first.")
    tool = {"type": "tool", "name": "q", "state": {"input": {}, "output": [
        {"type": "reasoning", "text": "PRIVATE_OUTPUT"}]}}
    assert records(tool)[1]["text"] == ""
    tool["state"]["output"] = {"rows": 3}
    assert records(tool)[1]["text"] == json.dumps({"rows": 3})  # unchanged fallback


# -- Claude Code ------------------------------------------------------------------------
def _claude(tmp_path: Path, rows: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
    sid = "91000100-2222-4551-8101-121212121299"
    path = tmp_path / f"{sid}.jsonl"
    full = [{"sessionId": sid, "uuid": f"u-{i}", "cwd": "/work/demo",
             "timestamp": f"2026-03-01T10:{i:02d}:00Z", **row} for i, row in enumerate(rows)]
    path.write_text("".join(json.dumps(r) + "\n" for r in full), encoding="utf-8")
    snap = Snapshot("snap-1", "st", SnapshotMethod.FILE_COPY, str(tmp_path), "d", 1, "now")
    adapter = ClaudeCodeAdapter()
    adapter.files = lambda _s: [(f"-repo/{sid}.jsonl", path)]  # type: ignore[method-assign]
    (ref,) = adapter.list_chats(snap)[0]
    return adapter, snap, ref


@pytest.mark.parametrize(("flag", "kind"), FLAGS)
@pytest.mark.parametrize("where", ["message", "envelope"])
def test_claude_code_hidden_message_stays_one_private_record(
    tmp_path: Path, flag: dict[str, Any], kind: str, where: str,
) -> None:
    secret = "PRIVATE_CC_CANARY is not an answer."
    hidden_row: dict[str, Any] = {"type": "assistant", "message": {
        "role": "assistant", "content": [{"type": "text", "text": secret}]}}
    if where == "message":
        hidden_row["message"].update(flag)
    else:
        hidden_row.update(flag)
    rows = [{"type": "user", "message": {"role": "user", "content": QUESTION}}, hidden_row,
            {"type": "assistant", "message": {"role": "assistant",
                                              "content": [{"type": "text", "text": ANSWER}]}}]
    adapter, snap, ref = _claude(tmp_path, rows)
    recs = list(adapter.read_chat(snap, ref))
    assert [r["locator"].rsplit("#", 1)[1] for r in recs] == ["L1", "L2", "L3"]
    assert (recs[1]["kind"], recs[1]["meta"]["hidden"], recs[1]["text"]) == (kind, True, secret)
    assert [r["kind"] for r in (recs[0], recs[2])] == ["text", "text"]
    assert recs[2]["text"] == ANSWER and "hidden" not in recs[2]["meta"]


def test_claude_code_hidden_user_message_is_never_typed(tmp_path: Path) -> None:
    rows = [{"type": "user", "message": {"role": "user", "content": QUESTION,
                                         "visibility": "hidden"}},
            {"type": "user", "message": {"role": "user", "content": PROSE}},
            {"type": "assistant", "message": {"role": "assistant", "content": ANSWER}}]
    adapter, snap, ref = _claude(tmp_path, rows)
    recs = list(adapter.read_chat(snap, ref))
    assert (recs[0]["author"], recs[0]["kind"]) == ("harness_injected", "meta")
    assert "author_unverified" not in recs[0]["meta"]
    conv = _normalized(recs, "claude_code")
    authors = {e.text: (e.author, e.kind) for e in conv.events}
    assert authors[QUESTION] == (AuthorKind.HARNESS_INJECTED, MessageKind.META)
    prose_author, prose_kind = authors[PROSE]  # words alone never hide a turn
    assert prose_author.is_human and prose_kind is MessageKind.TEXT


# -- Codex ------------------------------------------------------------------------------
def _codex(tmp_path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [{"timestamp": "2026-01-02T10:00:00Z", "type": "session_meta",
             "payload": {"id": "s1", "cwd": "/work"}}]
    for item in items:
        envelope = item.pop("_envelope", {})
        rows.append({"timestamp": "2026-01-02T10:00:01Z", "type": "response_item",
                     "payload": item, **envelope})
    path = tmp_path / "rollout-2026-01-02T10-00-00-11111111-2222-3333-4444-555555555556.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return list(CodexAdapter()._read_rollout(path, path.name))[1:]


def _msg(role: str, *blocks: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": "message", "role": role, "content": list(blocks), **extra}


def _out(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text}


@pytest.mark.parametrize(("flag", "kind"), FLAGS)
def test_codex_flags_on_payload_or_envelope_hide_one_record(
    tmp_path: Path, flag: dict[str, Any], kind: str,
) -> None:
    items = [_msg("assistant", _out("PRIVATE_CODEX_PAYLOAD"), **flag),
             {**_msg("assistant", _out("PRIVATE_CODEX_ENVELOPE")), "_envelope": flag},
             _msg("assistant", _out(ANSWER))]
    recs = _codex(tmp_path, items)
    assert [r["locator"].rsplit("#", 1)[1] for r in recs] == ["L2", "L3", "L4"]
    for rec in recs[:2]:
        assert (rec["kind"], rec["meta"]["hidden"]) == (kind, True)
    assert (recs[2]["kind"], recs[2]["text"]) == ("text", ANSWER)


def test_codex_mixed_message_keeps_only_its_visible_blocks(tmp_path: Path) -> None:
    items = [
        _msg("user", {"type": "input_text", "text": QUESTION}),
        _msg("assistant", {"type": "reasoning", "text": "MIXED_REASONING_CANARY"}, _out(ANSWER)),
        _msg("assistant", {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "ONLY_REASONING_CANARY"}]},
             {"type": "reasoning_text", "text": "ONLY_REASONING_TEXT"}),
        _msg("user", {"type": "input_text", "text": "HIDDEN_USER_CANARY"}, hidden=True),
        _msg("assistant", _out(PROSE), channel="final"),
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan summary."}]},
    ]
    recs = _codex(tmp_path, items)
    question, mixed, only, hidden_user, prose, reasoning = recs
    assert (question["text"], question["kind"]) == (QUESTION, "text")
    assert (mixed["text"], mixed["kind"], mixed["locator"].rsplit("#", 1)[1]) == (
        ANSWER, "text", "L3")
    assert "hidden" not in mixed["meta"]
    assert (only["kind"], only["meta"]["hidden"]) == ("thinking", True)
    assert "ONLY_REASONING_TEXT" in only["text"]
    assert (hidden_user["author"], hidden_user["kind"]) == ("harness_injected", "meta")
    assert (prose["text"], prose["kind"]) == (PROSE, "text")
    assert (reasoning["text"], reasoning["kind"]) == ("Plan summary.", "thinking")
    assert "hidden" not in reasoning["meta"]  # an ordinary reasoning item is unchanged
    conv = _normalized(recs, "codex")
    by_text = {e.text: e for e in conv.events}
    assert by_text["HIDDEN_USER_CANARY"].author is AuthorKind.HARNESS_INJECTED
    assert not any("CANARY" in e.text for e in conv.events if e.kind is MessageKind.TEXT)


def test_codex_private_call_lends_no_command_to_its_output(tmp_path: Path) -> None:
    call = {"type": "function_call", "name": "shell", "call_id": "c9", "channel": "analysis",
            "arguments": json.dumps({"command": ["bash", "-lc", "cat PRIVATE_ARG_CANARY"]})}
    shown = {"type": "function_call", "name": "shell", "call_id": "c8",
             "arguments": json.dumps({"command": ["bash", "-lc", "ls"]})}
    recs = _codex(tmp_path, [
        call, {"type": "function_call_output", "call_id": "c9", "output": "done"},
        shown, {"type": "function_call_output", "call_id": "c8", "output": "a.txt"}])
    hidden_call, hidden_out, visible_call, visible_out = recs
    assert (hidden_call["kind"], hidden_call["meta"]["hidden"]) == ("thinking", True)
    assert "command" not in hidden_out["meta"] and hidden_out["kind"] == "tool_io"
    assert visible_out["meta"]["command"] == "bash -lc ls" == visible_call["meta"]["command"]


def test_codex_structured_output_with_reasoning_is_never_serialized() -> None:
    private = {"type": "function_call_output", "call_id": "c1",
               "output": [{"type": "reasoning", "text": "OUTPUT_REASONING_CANARY"}]}
    plain = {"type": "function_call_output", "call_id": "c2", "output": {"rows": 3}}
    assert decode_item(private)[2] == ""
    assert decode_item(plain)[2] == json.dumps({"rows": 3})  # unchanged fallback


# -- T3 Code ----------------------------------------------------------------------------
T3_DDL = [
    "CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT, project_id TEXT, "
    "title TEXT)",
    "CREATE TABLE projection_projects (project_id TEXT, workspace_root TEXT)",
    "CREATE TABLE orchestration_v2_projection_turn_items (turn_item_id TEXT, thread_id TEXT, "
    "run_id TEXT, node_id TEXT, provider_thread_id TEXT, provider_turn_id TEXT, "
    "parent_item_id TEXT, ordinal INT, type TEXT, status TEXT, updated_at TEXT, "
    "payload_json TEXT)",
]


def _t3_items(tmp_path: Path, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    db = tmp_path / "statev2.sqlite"
    with contextlib.closing(sqlite3.connect(db)) as conn:
        for statement in T3_DDL:
            conn.execute(statement)
        conn.execute("INSERT INTO projection_projects VALUES ('p1', '/work/demo')")
        conn.execute("INSERT INTO orchestration_v2_projection_threads VALUES ('th','p1','T')")
        for i, payload in enumerate(payloads):
            conn.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"i{i}", "th", "r1", "n1", "pt", "turn-1", None, i, payload["type"],
                 "completed", "2026-03-01", json.dumps(payload)))
        conn.commit()
    snap = Snapshot("snap-t3", "st", SnapshotMethod.SQLITE_BACKUP, str(db), "d", 1, "now")
    adapter = T3CodeAdapter()
    (ref,) = adapter.list_chats(snap)[0]
    return list(adapter.read_chat(snap, ref))


@pytest.mark.parametrize(("flag", "kind"), FLAGS)
def test_t3_turn_item_flags_hide_one_record(
    tmp_path: Path, flag: dict[str, Any], kind: str,
) -> None:
    recs = _t3_items(tmp_path, [
        {"type": "user_message", "text": QUESTION},
        {"type": "assistant_message", "text": "PRIVATE_T3_CANARY", **flag},
        {"type": "user_message", "text": "PRIVATE_T3_USER", **flag},
        {"type": "assistant_message", "text": PROSE},
    ])
    question, hidden, hidden_user, prose = recs
    assert (hidden["kind"], hidden["meta"]["hidden"]) == (kind, True)
    assert (hidden_user["author"], hidden_user["kind"]) == ("harness_injected", "meta")
    assert (question["kind"], prose["kind"], prose["text"]) == ("text", "text", PROSE)
    assert hidden["locator"].endswith("turn_item_id=i1")


def test_t3_event_container_and_message_payloads(tmp_path: Path) -> None:
    item = {"type": "assistant_message", "id": "m1", "text": "PRIVATE_EVENT_CANARY"}
    rows = t3_items.decode_item(item, "loc", {}, container={"item": item, "hidden": True})
    assert rows[0]["privacy"] == vis.HIDDEN
    assert "privacy" not in t3_items.decode_item(dict(item, id="m2"), "loc", {})[0]
    reasoning_only = {"content": [{"type": "reasoning", "text": "PRIVATE_BODY"}]}
    assert _payload_text(reasoning_only, "PRIVATE_SEARCH_TEXT") == ""
    assert _payload_text({"content": []}, "fallback text") == "fallback text"
    assert _payload_text({"content": [{"type": "text", "text": "a"}]}, "x") == "a"
    assert t3_items._dump([{"type": "reasoning", "text": "PRIVATE_OUT"}]) == ""
    assert t3_items._dump({"rows": 3}) == json.dumps({"rows": 3})


# -- generic JSONL and Perplexity -------------------------------------------------------
def _generic(tmp_path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps({"conversation_id": "g1", **r}) + "\n" for r in rows),
                    encoding="utf-8")
    snap = Snapshot("snap-g", "st", SnapshotMethod.FILE_COPY, str(tmp_path), "d", 1, "now")
    adapter = GenericExportAdapter()
    adapter.files = lambda _s: [("session.jsonl", path)]  # type: ignore[method-assign]
    (ref,) = adapter.list_chats(snap)[0]
    return list(adapter.read_chat(snap, ref))


@pytest.mark.parametrize(("flag", "kind"), FLAGS)
def test_generic_rows_declaring_privacy_stay_private(
    tmp_path: Path, flag: dict[str, Any], kind: str,
) -> None:
    recs = _generic(tmp_path, [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "PRIVATE_GENERIC_CANARY", **flag},
        {"role": "user", "content": "PRIVATE_GENERIC_USER", **flag},
        {"role": "assistant", "content": [{"type": "reasoning", "text": "MIXED_CANARY"},
                                          {"type": "text", "text": ANSWER}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "ONLY_CANARY"}]},
        {"role": "assistant", "content": PROSE, "channel": "final"},
    ])
    question, hidden, hidden_user, mixed, only, prose = recs
    assert question["author"] == "human_pasted"  # untrusted export, as before
    assert (hidden["kind"], hidden["meta"]["hidden"]) == (kind, True)
    assert (hidden_user["author"], hidden_user["kind"]) == ("harness_injected", "meta")
    assert (mixed["text"], mixed["kind"]) == (ANSWER, "text")
    assert (only["kind"], only["meta"]["hidden"]) == ("thinking", True)
    assert (prose["text"], prose["kind"]) == (PROSE, "text")
    assert [r["locator"].rsplit("#", 1)[1] for r in recs] == [f"L{i}" for i in range(1, 7)]


def test_perplexity_entries_declaring_privacy_stay_private() -> None:
    (chat,) = decode_perplexity({"threads": [{"uuid": "t1", "entries": [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "PRIVATE_PPLX", "visibility": "internal"},
        {"query": "PRIVATE_QUERY", "answer": "PRIVATE_ANSWER", "hidden": True},
        {"role": "assistant", "content": [{"type": "reasoning", "text": "R"},
                                          {"type": "text", "text": ANSWER}]},
    ]}]})
    assert [(t.text, t.privacy) for t in chat.turns] == [
        (QUESTION, None), ("PRIVATE_PPLX", vis.HIDDEN), ("PRIVATE_QUERY", vis.HIDDEN),
        ("PRIVATE_ANSWER", vis.HIDDEN), (ANSWER, None)]


# -- real CLI: plan-run and a private pull worker ---------------------------------------
def _write_cli_sources(root: Path, kind: str) -> Path:
    secrets = [(f"PRIVATE_FLAG_CANARY_{i} must stay out of workers.", flag)
               for i, (flag, _k) in enumerate(FLAGS)]
    turns = [(QUESTION, {}), *secrets, (ANSWER, {}), (PROSE, {})]
    logs = root / "logs"
    if kind == "codex":
        sid = "11111111-2222-3333-4444-555555555557"
        path = logs / ".codex" / "sessions" / "2026" / "03" / "01" / (
            f"rollout-2026-03-01T10-00-00-{sid}.jsonl")
        rows = [{"timestamp": "2026-03-01T10:00:00Z", "type": "session_meta",
                 "payload": {"id": sid, "cwd": str(root / "repo"), "instructions": ""}}]
        for i, (text, flag) in enumerate(turns):
            role = "user" if i == 0 else "assistant"
            blocks = [{"type": "input_text" if i == 0 else "output_text", "text": text}]
            if text == ANSWER:
                blocks.insert(0, {"type": "reasoning", "text": "PRIVATE_FLAG_CANARY_mixed"})
            rows.append({"timestamp": f"2026-03-01T10:{i + 1:02d}:00Z", "type": "response_item",
                         "payload": {"type": "message", "role": role, "content": blocks,
                                     **flag}})
    else:
        sid = "91000100-2222-4551-8101-121212121288"
        path = logs / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
        rows = []
        for i, (text, flag) in enumerate(turns):
            role = "user" if i == 0 else "assistant"
            blocks = [{"type": "text", "text": text}]
            if text == ANSWER:
                blocks.insert(0, {"type": "thinking", "thinking": "PRIVATE_FLAG_CANARY_mixed"})
            rows.append({"type": role, "uuid": f"m{i}", "sessionId": sid,
                         "cwd": str(root / "repo"), "timestamp": f"2026-03-01T10:{i:02d}:00Z",
                         "message": {"role": role, "content": blocks, **flag}})
    (root / "repo").mkdir(exist_ok=True)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return logs


@pytest.mark.parametrize("kind", ["codex", "claude_code"])
def test_flagged_turns_never_reach_a_private_worker(tmp_path: Path, kind: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(_write_cli_sources(tmp_path, kind)))
    bodies = []
    for _ in range(4):
        lease = cli("work", "claim", "--worker", "flags", "--run", plan["plan_id"])["lease"]
        if not lease:
            break
        bodies.append(lease["messages"][1]["content"])
    body = "\n".join(bodies)
    assert "PRIVATE_FLAG_CANARY" not in body
    quotable = [t["text"] for b in bodies for u in parse_data_block(b)["units"]
                for t in u["turns"] if t.get("quotable", True)]
    assert {QUESTION, ANSWER, PROSE} <= set(quotable)
