"""Web exports keep private material out of worker input without dropping visible work.

Synthetic Claude and ChatGPT archives only. Claude ``thinking`` blocks, tool arguments
and the flattened ``text`` backfill never become quotable prose while the visible answer
in the same message stays quotable; ChatGPT ``analysis`` channel, ``thoughts`` (however
partial) and visually hidden messages are private and never typed user input, while the
adjacent visible answer survives.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter
from aitopsy.sources.claude_export import ClaudeExportAdapter

ANSWER = ("Set database connection pool timeout inside src/cache.py to 30 seconds before "
          "retrying failed requests during automated staging deployments under load.")
QUESTION = "Investigate the cache timeout in src/cache.py before publishing the settings."


def _snapshot(adapter: Any, tmp_path: Path, data: Any) -> Snapshot:
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    adapter.files = lambda _snap: [("conversations.json", path)]
    return Snapshot("snap", "st", SnapshotMethod.FILE_COPY, str(tmp_path), "d", 1, "now")


def _claude_chat() -> list[dict[str, Any]]:
    return [{
        "uuid": "91110000-2222-4444-8111-333333333338", "name": "Cache settings",
        "chat_messages": [
            {"uuid": "x1", "sender": "human", "text": QUESTION,
             "created_at": "2026-03-10T11:00:00Z",
             "content": [{"type": "text", "text": QUESTION}]},
            {"uuid": "x2", "sender": "assistant", "created_at": "2026-03-10T11:01:00Z",
             "text": "HIDDEN_BACKFILL thinking and answer flattened together",
             "content": [
                 {"type": "thinking", "thinking": "HIDDEN_WEB_CANARY"},
                 {"type": "text", "text": ANSWER},
                 {"type": "tool_use", "id": "tu1", "name": "Edit",
                  "input": {"text": "HIDDEN_ARGS_CANARY"}},
                 {"type": "tool_result", "tool_use_id": "tu1", "content": "Edit applied.",
                  "is_error": False},
                 {"thinking": "HIDDEN_TYPELESS_CANARY"},
                 {"type": "text", "text": "HIDDEN_FLAGGED_CANARY", "hidden": True},
                 {"type": "redacted_thinking", "data": "opaque"},
             ]},
            {"uuid": "x3", "sender": "assistant", "created_at": "2026-03-10T11:02:00Z",
             "text": "Done.", "content": [{"type": "text", "text": "Done."}]},
        ],
    }]


def test_claude_web_message_splits_private_blocks_from_the_visible_answer(
    tmp_path: Path,
) -> None:
    adapter = ClaudeExportAdapter()
    snap = _snapshot(adapter, tmp_path, _claude_chat())
    (ref,) = adapter.manifest(snap).chats
    recs = list(adapter.read_chat(snap, ref))
    shape = [(r["locator"].split("#", 1)[1], r["author"], r["kind"]) for r in recs]
    assert shape == [
        ("/0/chat_messages/0", "human_typed", "text"),
        ("/0/chat_messages/1/content/0", "assistant", "thinking"),
        ("/0/chat_messages/1/content/1", "assistant", "text"),
        ("/0/chat_messages/1/content/2", "tool_call", "tool_io"),
        ("/0/chat_messages/1/content/3", "tool_result", "tool_io"),
        ("/0/chat_messages/1/content/4", "assistant", "thinking"),
        ("/0/chat_messages/1/content/5", "assistant", "thinking"),
        ("/0/chat_messages/2", "assistant", "text"),
    ]
    assert recs[2]["text"] == ANSWER
    assert (recs[3]["meta"]["tool_use_id"], recs[4]["meta"]["tool_use_id"]) == ("tu1", "tu1")
    assert recs[4]["meta"]["is_error"] is False
    assert all("HIDDEN" not in r["text"] for r in recs if r["kind"] == "text")
    assert not any("HIDDEN_BACKFILL" in r["text"] for r in recs)


def _chatgpt_chat() -> dict[str, Any]:
    def node(k: str, parent: str | None, children: list[str], msg: dict | None) -> dict:
        return {"id": k, "parent": parent, "children": children, "message": msg}

    def msg(role: str, body: str, ts: float, **extra: Any) -> dict[str, Any]:
        content = extra.pop("content", {"content_type": "text", "parts": [body]})
        return {"author": {"role": role}, "create_time": ts, "content": content, **extra}

    chain = [
        ("p1", msg("user", QUESTION, 1.0)),
        ("p2", msg("assistant", "HIDDEN_ANALYSIS_CANARY", 2.0, channel="analysis")),
        ("p3", msg("assistant", "python('probe')", 3.0, channel="analysis", recipient="python")),
        ("p4", msg("tool", "HIDDEN_TOOL_CANARY", 4.0, channel="analysis")),
        ("p5", msg("assistant", "", 5.0, content={"content_type": "thoughts", "thoughts": [7],
                                                  "parts": ["HIDDEN_THOUGHT_PARTS"]})),
        ("p6", msg("user", "HIDDEN_CONTEXT_CANARY", 6.0,
                   metadata={"is_visually_hidden_from_conversation": "true"})),
        ("p7", msg("assistant", ANSWER, 7.0, channel="final")),
        ("p8", msg("assistant", "HIDDEN_META_CANARY", 8.0,
                   metadata={"is_visually_hidden_from_conversation": True})),
    ]
    mapping = {"p0": node("p0", None, ["p1"], None)}
    for k, (key, message) in enumerate(chain):
        parent = "p0" if k == 0 else chain[k - 1][0]
        child = [chain[k + 1][0]] if k + 1 < len(chain) else []
        mapping[key] = node(key, parent, child, message)
    return {"id": "gpt-1", "title": "Catalog", "mapping": mapping, "current_node": "p8"}


def test_chatgpt_private_channels_and_hidden_messages_never_read_as_answers(
    tmp_path: Path,
) -> None:
    adapter = ChatGPTExportAdapter()
    snap = _snapshot(adapter, tmp_path, [_chatgpt_chat()])
    (ref,) = adapter.manifest(snap).chats
    recs = {r["meta"]["node_id"]: r for r in adapter.read_chat(snap, ref)}
    assert (recs["p1"]["author"], recs["p1"]["kind"]) == ("human_typed", "text")
    assert (recs["p2"]["kind"], recs["p2"]["meta"]["hidden"]) == ("thinking", True)
    assert recs["p3"]["kind"] == "thinking" and recs["p3"]["author"] == "tool_call"
    assert (recs["p4"]["kind"], recs["p4"]["meta"]["hidden"]) == ("meta", True)
    assert recs["p5"]["kind"] == "thinking" and recs["p5"]["text"] == "HIDDEN_THOUGHT_PARTS"
    assert (recs["p6"]["author"], recs["p6"]["kind"]) == ("harness_injected", "meta")
    assert (recs["p7"]["kind"], recs["p7"]["text"]) == ("text", ANSWER)
    assert recs["p7"]["meta"]["hidden"] is False
    assert (recs["p8"]["kind"], recs["p8"]["meta"]["hidden"]) == ("meta", True)


@pytest.mark.parametrize("kind", ["claude", "chatgpt"])
def test_web_archives_reach_the_worker_without_private_material(
    tmp_path: Path, kind: str,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    archive = tmp_path / "export.zip"
    data = _claude_chat() if kind == "claude" else [_chatgpt_chat()]
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("conversations.json", json.dumps(data))
    cli("import-export", str(archive))
    (tmp_path / "logs").mkdir()
    plan = cli("plan-run", "--root", str(tmp_path / "logs"))
    assert plan["accounting"]["chats_total"] == 1
    lease = cli("work", "claim", "--worker", "web", "--run", plan["plan_id"])["lease"]
    body = lease["messages"][1]["content"]
    (unit,) = parse_data_block(body)["units"]
    quotable = [t["text"] for t in unit["turns"] if t.get("quotable", True)]
    assert "HIDDEN" not in body and "opaque" not in body
    assert ANSWER in quotable and QUESTION in quotable


def test_claude_web_call_beside_an_empty_text_block_is_not_prose(tmp_path: Path) -> None:
    chat = _claude_chat()
    chat[0]["chat_messages"][1]["content"] = [
        {"type": "text", "text": ""},
        {"type": "tool_use", "id": "tu9", "name": "Edit", "input": {"text": "HIDDEN_ARGS"}},
    ]
    adapter = ClaudeExportAdapter()
    snap = _snapshot(adapter, tmp_path, chat)
    (ref,) = adapter.manifest(snap).chats
    call = list(adapter.read_chat(snap, ref))[1]
    assert (call["author"], call["kind"]) == ("tool_call", "tool_io")
    assert call["locator"].endswith("/chat_messages/1") and call["meta"]["tool_use_id"] == "tu9"
