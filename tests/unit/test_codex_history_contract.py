"""The thread-history item decoder, condition by condition (contract E1, 1 to 13).

Synthetic payloads only. :mod:`test_codex_history_items` holds the earlier unit tests of
the same decoder; the tests here follow the acceptance contract and end with real
ingests whose projection and worker rendering are checked.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from codex_thread_fixtures import ANSWER, ASK, Env, T, agent, user

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.evidence.provenance import TRUSTED_PATH_KEYS
from aitopsy.pipeline import map_view
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.sources import codex
from aitopsy.sources.codex_history import (
    MAX_THREAD_IDS,
    PENDING_ORIGIN,
    decode_item,
    result_text,
    thread_records,
    user_text,
    visible_text,
)

LOC = "thread_items/thread_id=t-1/item_id=i-1"
BANNER = '[T3 Code: the agent in T3 thread "abc-123" sent this message, not the user.]'
INJECTED = "<environment_context>\n  <cwd>/work/alpha</cwd>\n</environment_context>"


def rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return decode_item(payload, LOC, {"harness": "codex"}, user_author=codex._user_author)


def leaked(found: list[dict[str, Any]], needle: str) -> bool:
    return needle in json.dumps([{**r, "author": str(r["author"]), "kind": str(r["kind"])}
                                 for r in found], default=str)


# -- 1 and 2: user messages -----------------------------------------------------------------------
@pytest.mark.parametrize("content", [
    [{"type": "text", "text": "First line.", "text_elements": []}, {"type": "text",
                                                                    "text": "Second line."}],
    "First line.\nSecond line.",
    ["First line.", {"text": "Second line."}],
])
def test_a_user_message_is_pasted_and_pending_whatever_its_shape(content: Any) -> None:
    (row,) = rows({"type": "userMessage", "id": "i-1", "content": content})
    assert row["text"] == "First line.\nSecond line."  # in source order
    assert (row["role"], row["author"], row["kind"]) == (
        "user", AuthorKind.HUMAN_PASTED, MessageKind.TEXT)
    assert row["meta"][PENDING_ORIGIN] is True  # the database alone never says "typed"


def test_injected_and_peer_messages_are_told_by_their_markers_and_are_not_pending() -> None:
    (injected,) = rows(user("i-1", INJECTED))
    (peer,) = rows(user("i-2", f"{BANNER} run the suite"))
    (bad_peer,) = rows(user("i-3", BANNER.replace("abc-123", "abc 123 " + "x" * 300) + " go"))
    assert injected["author"] is AuthorKind.HARNESS_INJECTED
    assert peer["author"] is AuthorKind.PEER_AGENT and peer["meta"]["peer_thread_id"] == "abc-123"
    assert PENDING_ORIGIN not in injected["meta"] and PENDING_ORIGIN not in peer["meta"]
    assert "peer_thread_id" not in bad_peer["meta"]  # only a bounded identifier is kept


# -- 3: assistant prose and reasoning -------------------------------------------------------------
def test_assistant_prose_keeps_a_valid_phase_and_reasoning_is_thinking() -> None:
    (said,) = rows({"type": "agentMessage", "id": "i-1", "text": "Done.", "phase": "final_answer"})
    (plan,) = rows({"type": "plan", "id": "i-2", "text": "1. Rename."})
    (odd,) = rows({"type": "agentMessage", "id": "i-3", "text": "Done.",
                   "phase": "not a label: " + "x" * 200})
    (thought,) = rows({"type": "reasoning", "id": "i-4", "summary": ["summary-marker"],
                       "content": ["content-marker"]})
    for row in (said, plan, odd):
        assert (row["author"], row["kind"]) == (AuthorKind.ASSISTANT, MessageKind.TEXT)
    assert said["meta"]["phase"] == "final_answer" and "phase" not in odd["meta"]
    assert thought["kind"] is MessageKind.THINKING
    assert thought["text"] == "summary-marker\ncontent-marker"  # summary before content
    (parts,) = rows({"type": "reasoning", "id": "i-5", "summary": [
        {"type": "summary_text", "text": "summary-marker"}], "content": [
        {"type": "reasoning_text", "text": "content-marker"},
        {"type": "tool_use", "name": "query", "input": {"arg": "argcanary-in-reasoning"}},
        {"type": "function_call", "arguments": "{\"arg\": \"argcanary-in-reasoning\"}"}]})
    assert parts["text"] == "summary-marker\ncontent-marker" and not leaked([parts], "argcanary")


# -- 4: shell -------------------------------------------------------------------------------------
def _shell(**kw: Any) -> dict[str, Any]:
    return {"type": "commandExecution", "id": "call-1", "command": "pytest -q",
            "cwd": "/work/alpha/packages/api", "status": "completed", **kw}


def test_a_command_is_a_call_and_a_result_with_typed_status() -> None:
    (alone,) = rows(_shell())
    ok = rows(_shell(exitCode=0, aggregatedOutput="2 passed"))
    failed = rows(_shell(exitCode=2, aggregatedOutput="1 failed", status="failed"))
    flagged = rows(_shell(exitCode=True, aggregatedOutput="who knows"))
    assert alone["author"] is AuthorKind.TOOL_CALL and alone["text"] == "shell(pytest -q)"
    for pair in (ok, failed, flagged):
        call, result = pair
        assert (call["author"], result["author"]) == (AuthorKind.TOOL_CALL,
                                                      AuthorKind.TOOL_RESULT)
        assert (call["locator"], result["locator"]) == (f"{LOC}#/input", f"{LOC}#/output")
        assert call["meta"]["call_id"] == result["meta"]["call_id"] == "call-1"
        assert call["meta"]["command"] == "pytest -q" and call["meta"]["tool"] == "shell"
        assert call["meta"]["command_cwd"] == "/work/alpha/packages/api"
        assert not set(TRUSTED_PATH_KEYS) & set(call["meta"])  # no workspace is asserted
    assert ok[0]["meta"]["exit_code"] == 0 and failed[0]["meta"]["exit_code"] == 2
    assert "exit_code" not in flagged[0]["meta"]  # a flag is not exit code 1, nor success
    assert failed[0]["meta"]["status"] == "failed"
    assert "call_id" not in rows(_shell(id="not an id " + "x" * 200))[0]["meta"]


# -- 5: file changes ------------------------------------------------------------------------------
def test_file_changes_keep_every_visible_path_and_diff_in_order() -> None:
    changes = [
        {"path": "src/a.py", "kind": {"type": "update"}, "diff": "+first"},
        {"path": "src/secret.py", "kind": {"type": "add"}, "diff": "+hidden-diff", "hidden": True},
        {"path": "src/b.py", "kind": "delete", "diff": "-second"},
    ]
    (row,) = rows({"type": "fileChange", "id": "i-1", "changes": changes, "status": "completed"})
    assert row["text"] == "file_change(src/a.py)\n+first\nfile_change(src/b.py)\n-second"
    assert row["meta"]["path"] == "src/a.py" and row["meta"]["tool"] == "file_change"
    assert not leaked([row], "secret.py") and not leaked([row], "hidden-diff")
    (only_private,) = rows({"type": "fileChange", "id": "i-2", "changes": [changes[1]]})
    assert "path" not in only_private["meta"] and not leaked([only_private], "secret")
    for declared in ({"kind": "image"}, {"type": "audio"}, {"kind": "resource"},
                     {"kind": "reasoning"}, {"kind": "output_image"},
                     {"kind": {"type": "output_audio"}}, {"type": "???"},
                     {"kind": "something_new"}, {"kind": 7}):  # not a known operation
        (data,) = rows({"type": "fileChange", "id": "i-3", "changes": [
            {"path": "canary.png", "diff": "CANARY", **declared}, changes[0]]})
        assert data["text"] == "file_change(src/a.py)\n+first"
        assert data["meta"]["path"] == "src/a.py"
        assert not leaked([data], "canary") and not leaked([data], "CANARY"), declared


# -- 6: MCP calls and function results ------------------------------------------------------------
def _mcp(**kw: Any) -> dict[str, Any]:
    return {"type": "mcpToolCall", "id": "call-2", "server": "db", "tool": "query", **kw}


def test_an_mcp_call_is_named_and_only_visible_output_follows_it() -> None:
    text = rows(_mcp(result={"content": [{"type": "text", "text": "3 rows"}]}))
    mixed = rows(_mcp(result={"content": [{"type": "text", "text": "first"},
                                           {"type": "image", "data": "aGVsbG8="},
                                           {"type": "text", "text": "second"}]}))
    error = rows(_mcp(error={"message": "connection refused"}))
    (silent,) = rows(_mcp())
    (structured,) = rows(_mcp(result={"rows": [{"id": 1, "name": "only-structure"}]}))
    assert [r["text"] for r in text] == ["db.query()", "3 rows"]
    assert mixed[1]["text"] == "first\nsecond" and not leaked(mixed, "aGVsbG8=")
    assert error[1]["text"] == "connection refused"
    assert silent["text"] == "db.query()" and silent["meta"]["tool"] == "db.query"
    assert structured["text"] == "db.query()" and not leaked([structured], "only-structure")
    (out,) = rows({"type": "functionCallOutput", "id": "i-9", "namespace": "files",
                   "name": "read", "output": "the file body"})
    assert (out["author"], out["text"]) == (AuthorKind.TOOL_RESULT, "the file body")
    assert out["meta"]["tool"] == "files.read"


# -- 7: no tool arguments, ever -------------------------------------------------------------------
def _deep(canary: str, levels: int) -> Any:
    value: Any = {"text": canary}
    for _ in range(levels):
        value = {"content": [value]}
    return value


ARGUMENTS = {
    "string": "argcanary-string",
    "json_string": json.dumps({"query": "argcanary-json"}),
    "mapping": {"filter": {"name": "argcanary-mapping"}},
    "list": ["x", ["argcanary-list"]],
    "command_path": {"command": "cat argcanary-command", "path": "/work/argcanary-path"},
    "private_child": {"visible": "x", "note": {"thinking": "argcanary-private"}},
    "too_deep": _deep("argcanary-deep", 12),
    "past_the_cap": [*([{"text": "x"}] * 600), {"hidden": True, "text": "argcanary-cap"}],
}


@pytest.mark.parametrize("shape", sorted(ARGUMENTS))
def test_arguments_never_reach_the_board_the_projection_or_a_worker(tmp_path: Path, shape: str
                                                                    ) -> None:
    env = Env(tmp_path)
    try:
        env.indexed(T)
        env.history({T: [(1, user("i-1", ASK)), (2, _mcp(
            arguments=ARGUMENTS[shape],
            result={"content": [{"type": "text", "text": "the visible result"}]})),
            (3, agent("i-3", ANSWER))]})
        (conv,) = env.ingest().conversations
        turns, view = _rendered(env, conv.conv_id)
        assert "argcanary" not in _everything(env)  # events, their metadata, projected text
        assert "argcanary" not in "\n".join(str(t) for t in turns)  # stubs and worker input
        assert "argcanary" not in "\n".join(map_view.rendered_signal_texts(view).values())
        assert [t["text"] for t in turns if t["author"] == "tool_result"] == [
            "the visible result"]
    finally:
        env.close()


@pytest.mark.parametrize("shape", sorted(ARGUMENTS))
def test_arguments_never_reach_text_or_telemetry(shape: str) -> None:
    found = rows(_mcp(arguments=ARGUMENTS[shape],
                      result={"content": [{"type": "text", "text": "the visible result"}]}))
    assert [r["text"] for r in found] == ["db.query()", "the visible result"]
    assert not leaked(found, "argcanary")
    assert set(found[0]["meta"]) <= {"harness", "item_type", "tool", "call_id", "status"}


# -- 8 and 9: text allowlists and visibility declarations -----------------------------------------
NOT_TEXT = [
    {"type": "text", "text": {"nested": "canary"}},  # a text that is a structure
    {"type": "widget", "text": "canary"},  # an unknown block type
    {"type": "audio", "text": "canary", "data": "canary"},
    {"type": "resource", "text": "canary", "uri": "https://example.invalid/canary"},
    {"kind": "image", "text": "canary"},  # ``kind`` declares it, as ``type`` would
    {"kind": "audio", "text": "canary"},
    {"kind": "resource", "text": "canary"},
    {"type": "text", "kind": "image", "text": "canary"},  # the declarations disagree
    {"type": {"x": 1}, "text": "canary"},  # a type that is no label
    {"type": ["text"], "text": "canary"},
    {"kind": 7, "text": "canary"},
    {"data": "canary", "blob": "canary"},  # nothing that is text
    {"type": "???", "text": "canary"},  # a declaration that normalizes to nothing
    {"kind": "\u56fe\u50cf", "text": "canary"},  # ... or is written in another script
    {"type": "text", "kind": "--", "text": "canary"},
    {"kind": "output_image", "text": "canary"},
    {"type": "output_audio", "text": "canary"},
]
PRIVATE = [
    {"type": "text", "text": "canary", "hidden": True},
    {"type": "text", "text": "canary", "visibility": "private"},
    {"type": "text", "text": "canary", "channel": "analysis"},
    {"type": "reasoning", "text": "canary"},
    {"type": "text", "kind": "reasoning", "text": "canary"},
    {"kind": "thinking", "text": "canary"},
    {"type": "text", "text": "visible-looking", "thinking": "canary"},
    {"hidden": True, "content": [{"type": "text", "text": "canary"}]},  # a closed parent
    {"visible": False, "content": {"content": [{"type": "text", "text": "canary"}]}},
]


@pytest.mark.parametrize("block", NOT_TEXT + PRIVATE, ids=lambda b: json.dumps(b)[:60])
def test_a_block_that_is_not_plain_visible_text_contributes_nothing(block: dict[str, Any]
                                                                   ) -> None:
    beside = {"type": "text", "text": "kept"}  # an independent sibling stays
    for reader in (visible_text, result_text):
        assert reader([block, beside]) == "kept" and reader({"content": [block]}) == ""
    assert "canary" not in user_text([block, beside])
    assert user_text([block, beside]).endswith("kept")
    found = rows(_mcp(result={"content": [block, beside]})) + rows(
        {"type": "functionCallOutput", "id": "i-1", "output": [block, beside]})
    assert not leaked(found, "canary") and found[1]["text"] == "kept"
    assert not leaked(rows({"type": "userMessage", "id": "i-1", "content": [block, beside]}),
                      "canary")


def test_user_media_leaves_a_bounded_marker_and_nothing_of_its_data() -> None:
    content = [{"type": "text", "text": "Look at this."},
               {"type": "image", "image_url": "https://example.invalid/canary.png"},
               {"type": "localImage", "path": "/work/canary.png"},
               {"kind": "image", "data": "canary"}]
    assert user_text(content) == "Look at this.\n[image]\n[localimage]\n[image]"


def test_private_search_results_hook_fragments_and_changes_are_skipped_alone() -> None:
    for extra in ({"hidden": True}, {"kind": "reasoning"}, {"kind": "image"},
                  {"type": "audio"}, {"kind": "resource"}, {"type": {"x": 1}},
                  {"visibility": "internal"}, {"kind": "output_image"},
                  {"type": "output_audio"}, {"kind": "???"}, {"kind": "\u56fe\u50cf"},
                  {"type": "something_new"}):
        search = rows({"type": "webSearch", "id": "i-1", "query": "rollback", "results": [
            {"title": "Kept title", "url": "https://example.invalid/a", "snippet": "Kept."},
            {"title": "canary", "url": "https://example.invalid/canary", "snippet": "canary",
             **extra}]})
        (hook,) = rows({"type": "hookPrompt", "id": "i-2", "fragments": [
            {"text": "kept fragment"}, {"text": "canary", **extra}]})
        assert search[1]["text"] == "Kept title https://example.invalid/a\nKept."
        assert hook["text"] == "kept fragment" and not leaked([*search, hook], "canary"), extra
    # an operation name is not a block type: these stay
    (change,) = rows({"type": "fileChange", "id": "i-3", "changes": [
        {"path": "src/a.py", "kind": {"type": "update"}, "diff": "+x"}]})
    (activity,) = rows({"type": "subAgentActivity", "id": "i-4", "kind": "spawn",
                        "agentThreadId": "child-1"})
    assert change["text"].startswith("file_change(src/a.py)")
    assert activity["text"] == "subagent spawn" and "privacy" not in activity


def test_a_bounded_walk_stops_without_showing_what_it_did_not_visit() -> None:
    assert visible_text(_deep("canary", 12)) == "" and result_text(_deep("canary", 12)) == ""
    assert visible_text([*([{"text": "x"}] * 500), {"text": "canary"}]).count("x") == 500
    assert "canary" not in visible_text([*([{"text": "x"}] * 500), {"text": "canary"}])


# -- 10: hidden whole items -----------------------------------------------------------------------
HIDDEN_ITEMS = {
    "user": {"type": "userMessage", "id": "i-1", "content": [{"type": "text", "text": "canary"}]},
    "assistant": {"type": "agentMessage", "id": "i-2", "text": "canary"},
    "command": _shell(aggregatedOutput="canary-out", command="cat canary"),
    "mcp": _mcp(result={"content": [{"type": "text", "text": "canary"}]}),
    "result": {"type": "functionCallOutput", "id": "i-5", "name": "read", "output": "canary"},
    "collab": {"type": "collabAgentToolCall", "id": "i-6", "tool": "send", "prompt": "canary",
               "receiverThreadIds": ["peer-1"]},
}
DECLARATIONS = ({"hidden": True}, {"visibility": "private"}, {"channel": "analysis"},
                {"kind": "reasoning"}, {"isHidden": "true"}, {"visible": False})


@pytest.mark.parametrize("name", sorted(HIDDEN_ITEMS))
@pytest.mark.parametrize("declared", DECLARATIONS, ids=lambda d: next(iter(d)))
def test_a_hidden_item_is_hidden_in_every_row_and_keeps_no_telemetry(
        tmp_path: Path, name: str, declared: dict[str, Any]) -> None:
    db = sqlite3.connect(tmp_path / "h.sqlite")
    db.execute("CREATE TABLE thread_items (thread_id, turn_id, item_id, rollout_ordinal, "
               "created_at_ms, item_json, item_type)")
    db.execute("INSERT INTO thread_items VALUES ('t', 'turn-1', 'i', 1, 1, ?, 'x')",
               (json.dumps({**HIDDEN_ITEMS[name], **declared}),))
    records = list(thread_records(db, "t", codex._user_author))
    db.close()
    assert records and len(records) == (2 if name in ("command", "mcp") else 1)
    for record in records:
        assert record["kind"] in (MessageKind.THINKING.value, MessageKind.META.value)
        assert record["meta"]["hidden"] is True
        assert record["author"] not in (AuthorKind.HUMAN_TYPED.value,
                                        AuthorKind.HUMAN_PASTED.value)
        assert PENDING_ORIGIN not in record["meta"]
        assert not {"tool", "command", "path", "command_cwd", "call_id", "exit_code",
                    "receiver_thread_ids", "child_thread_id", "peer_thread_id"} & set(
                        record["meta"])


# -- 11: tool results encoded as JSON strings -----------------------------------------------------
def _enc(value: Any) -> str:
    return json.dumps(value)


ENCODED = [
    (_enc({"type": "text", "text": "shown"}), "shown"),
    (_enc([{"type": "text", "text": "shown"}, {"type": "text", "text": "canary",
                                               "hidden": True}]), "shown"),
    (_enc({"hidden": True, "content": [{"type": "text", "text": "canary"}]}), ""),
    (_enc({"type": "image", "text": "canary", "data": "canary"}), ""),
    (_enc({"type": "resource", "resource": {"text": "canary"}}), ""),
    (_enc({"rows": [{"name": "canary"}], "count": 1}), ""),  # an arbitrary structure
    (_enc({"type": "text", "text": _enc({"kind": "reasoning", "text": "canary"})}), ""),
    (_enc([{"type": "text", "text": _enc([{"type": "text", "text": "shown"}])}]), "shown"),
    (_enc(_deep("canary", 12)), ""),  # too deep to walk
    ('{"type": "text", "text": "canary", "private": {"thinking": "can', ""),  # malformed
    ("[" * 50000 + "]" * 50000, ""),  # too deep to parse
    ('  {"kind": "image", "text": "canary"}', ""),
    (_enc(_enc({"hidden": True, "text": "canary"})), ""),  # encoded twice: a string literal
    (_enc(_enc(_enc([{"type": "text", "text": "shown"}]))), "shown"),
    (_enc(_enc({"type": "text", "text": "shown"})), "shown"),
    ("\ufeff" + _enc({"hidden": True, "text": "canary"}), ""),  # behind a byte-order mark
    ("\ufeff" + _enc({"type": "text", "text": "shown"}), "shown"),
    ('[1, "canary"', ""),  # an array cut off after its first value
    ('["canary", {"text": "canary"', ""),
    (_enc({"hidden": True, "text": "canary"}) + " and then some words", ""),
    (_enc(["canary"]) + " trailing", ""),
    ('"' + '{\\"hidden\\": true, \\"text\\": \\"canary\\"' + '"', ""),  # ... and broken
]


@pytest.mark.parametrize(("encoded", "shown"), ENCODED, ids=[str(n) for n in range(len(ENCODED))])
def test_an_encoded_result_is_read_as_the_structure_it_encodes(encoded: str, shown: str) -> None:
    assert result_text(encoded) == shown
    for payload in (_mcp(result=encoded), _mcp(error=encoded),
                    _mcp(result={"content": [{"type": "text", "text": encoded}]}),
                    {"type": "functionCallOutput", "id": "i-1", "name": "read",
                     "output": encoded}):
        found = rows(payload)
        assert not leaked(found, "canary"), payload["type"]
        got = [r["text"] for r in found if r["author"] is AuthorKind.TOOL_RESULT and r["text"]]
        # inside another container the bounded walk may stop first: then nothing is shown
        assert got == [shown] or (got == [] and (not shown or "content" in str(payload)))


@pytest.mark.parametrize("prose", ["3 rows returned", "see [1] and {braces}", "- item\n- item",
                                   "INFO [build] finished", "he said \"quoted\" words",
                                   "(1) see the log", "null pointer in step 2"])
def test_ordinary_tool_prose_stays_as_it_is(prose: str) -> None:
    assert result_text(prose) == prose
    assert rows(_mcp(result=prose))[1]["text"] == prose


@pytest.mark.parametrize("prose", ["[INFO] build finished", "{not json at all}",
                                   "[note] retry tomorrow", "[failed] build", "[1] see the log",
                                   "[true] is what it printed", '"quoted" at the start',
                                   "[null pointer in step 2", "\xa0\u200b[failed] build"])
def test_prose_that_opens_like_a_document_is_withheld_whole(prose: str) -> None:
    """The decoder fails closed (amended condition 11): what opens with a bracket or a
    quote must parse as a document, or nothing of it is shown. Such prose is lost."""
    assert result_text(prose) == ""
    assert [r["text"] for r in rows(_mcp(result=prose))
            if r["author"] is AuthorKind.TOOL_RESULT] == []


def test_shell_output_that_looks_like_json_stays_literal() -> None:
    stdout = _enc({"hidden": True, "text": "it is what the command printed"})
    call, result = rows(_shell(aggregatedOutput=stdout, exitCode=0))
    assert result["text"] == stdout and call["text"] == "shell(pytest -q)"
    (only,) = rows(_shell(aggregatedOutput={"not": "a stream"}))  # only a string is a stream
    assert only["text"] == call["text"] and only["author"] is AuthorKind.TOOL_CALL


# -- 12: the remaining item families --------------------------------------------------------------
def test_search_collaboration_hooks_images_and_notices() -> None:
    search = rows({"type": "webSearch", "id": "i-1", "query": "sqlite rollback", "results": [
        {"title": "Rollback", "url": "https://example.invalid/r", "snippet": "How to roll back."}]})
    assert search[0]["text"] == "web_search(sqlite rollback)"
    assert search[1]["text"] == "Rollback https://example.invalid/r\nHow to roll back."
    ids = [f"peer-{n}" for n in range(MAX_THREAD_IDS + 20)]
    (collab,) = rows({"type": "collabAgentToolCall", "id": "i-2", "tool": "send",
                      "prompt": "Review it.", "agentPath": "/agents/canary",
                      "receiverThreadIds": [*ids[:3], "not an id", {"x": 1}, "y" * 300, *ids[3:]]})
    assert collab["meta"]["receiver_thread_ids"] == [*ids[:3], *ids[3:MAX_THREAD_IDS - 3]]
    assert collab["text"] == "collab.send(Review it.)" and not leaked([collab], "canary")
    (child,) = rows({"type": "subAgentActivity", "id": "i-3", "kind": "spawn",
                     "agentThreadId": "child-1", "agentPath": "/agents/canary"})
    (lost,) = rows({"type": "subAgentActivity", "id": "i-4", "agentThreadId": {"id": "canary"}})
    assert child["meta"]["child_thread_id"] == "child-1" and "child_thread_id" not in lost["meta"]
    assert not leaked([child, lost], "canary")
    (hook,) = rows({"type": "hookPrompt", "id": "i-5", "fragments": [{"text": "Run the linter."}]})
    assert (hook["author"], hook["kind"], hook["text"]) == (
        AuthorKind.HARNESS_INJECTED, MessageKind.META, "Run the linter.")
    (compaction,) = rows({"type": "contextCompaction", "id": "i-6", "summary": "canary"})
    assert compaction["meta"]["compacted"] is True and compaction["kind"] is MessageKind.META
    assert compaction["author"] is AuthorKind.HARNESS_INJECTED and not leaked([compaction],
                                                                              "canary")
    (made,) = rows({"type": "imageGeneration", "id": "i-7", "revisedPrompt": "A blue logo.",
                    "savedPath": "/work/alpha/logo.png", "result": "canary-base64"})
    (seen,) = rows({"type": "imageView", "id": "i-8", "path": "/work/alpha/logo.png",
                    "result": {"data": "canary-base64"}})
    assert made["text"] == "image_generation(A blue logo.)" and made["meta"]["path"].endswith(
        "logo.png")
    assert seen["text"] == "image_view(/work/alpha/logo.png)" and not leaked([made, seen],
                                                                             "canary")
    (sleep,) = rows({"type": "sleep", "id": "i-9", "durationMs": 1000})
    assert (sleep["author"], sleep["kind"], sleep["text"]) == (
        AuthorKind.SYSTEM, MessageKind.META, "sleep")


# -- 13: unknown types, malformed labels, malformed records ---------------------------------------
@pytest.mark.parametrize("declared", [
    "futureThing", "x" * 400, {"canary": "canary"}, ["canary"], "canary prose, with spaces",
    "canary\x00\x07", 7, True,
])
def test_an_unknown_or_invalid_type_is_a_flagged_textless_record(declared: Any) -> None:
    (row,) = rows({"type": declared, "id": "i-1", "text": "canary-body",
                   "content": [{"type": "text", "text": "canary-body"}]})
    assert (row["author"], row["kind"], row["text"]) == (AuthorKind.SYSTEM, MessageKind.META, "")
    assert row["meta"]["unknown_item_type"] is True and not leaked([row], "canary")
    if declared == "futureThing":
        assert row["meta"]["item_type"] == "futureThing"  # a valid label is kept
    else:
        assert "item_type" not in row["meta"]


def test_a_typeless_payload_keeps_its_zero_rows() -> None:
    assert rows({"id": "i-1", "text": "no type"}) == [] and rows({"type": None}) == []
    assert rows({"type": ""}) == []


def test_malformed_items_are_bounded_unparseable_records(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / "h.sqlite")
    db.execute("CREATE TABLE thread_items (thread_id, turn_id, item_id, rollout_ordinal, "
               "created_at_ms, item_json, item_type)")
    bodies = ["{not json", "[1, 2, 3]", '"just a string"', "7", "[" * 30000 + "]" * 30000,
              json.dumps(user("i-6", ASK)), None]
    for n, body in enumerate(bodies, start=1):
        db.execute("INSERT INTO thread_items VALUES ('t', ?, ?, ?, 1, ?, 'x')",
                   ("turn 1 with spaces" if n == 1 else "turn-1", f"i-{n}", n, body))
    db.execute("INSERT INTO thread_items VALUES ('other', 'turn-1', 'i-1', 1, 1, ?, 'x')",
               (json.dumps(agent("i-1", ANSWER)),))
    records = list(thread_records(db, "t", codex._user_author))
    other = list(thread_records(db, "other", codex._user_author))
    db.close()
    assert [bool(r["meta"].get("unparseable")) for r in records] == [
        True, True, True, True, True, False, True]
    assert all(r["text"] == "" for r in records if r["meta"].get("unparseable"))
    assert "turn_id" not in records[0]["meta"] and records[1]["meta"]["turn_id"] == "turn-1"
    assert records[5]["text"] == ASK and [r["text"] for r in other] == [ANSWER]


# -- through the projection and the worker view ---------------------------------------------------
@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _rendered(env: Env, conv_id: str) -> tuple[list[dict[str, Any]], Any]:
    proj = open_run_projection(env.paths)
    try:
        view = load_view(env.conn, proj, str(env.run_id), conv_id, 0)
        return map_view.render_map_turns(view), view
    finally:
        proj.close()


def _everything(env: Env) -> str:
    """Every string the board and the projection hold (the closed snapshot is elsewhere)."""
    out = []
    for path in (env.paths.board_path, env.paths.state_dir / "projection.sqlite"):
        db = sqlite3.connect(path)
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'"
                                   ).fetchall():
            try:
                out.extend(str(v) for row in db.execute(f'SELECT * FROM "{table}"')
                           for v in row if isinstance(v, str))
            except sqlite3.Error:
                continue
        db.close()
    return "\n".join(out)


def test_what_a_worker_is_shown_of_a_thread(env: Env) -> None:
    env.indexed(T)
    env.history({T: [
        (1, user("i-1", ASK)),
        (2, {"type": "reasoning", "id": "i-2", "summary": ["thinkcanary-summary"],
             "content": ["thinkcanary-content"]}),
        (3, {"type": "agentMessage", "id": "i-3", "text": "thinkcanary-kind", "kind": "reasoning"}),
        (4, _shell(id="call-4", exitCode=2, aggregatedOutput="1 failed", status="failed")),
        (5, _mcp(id="call-5", arguments={"sql": "argcanary-sql", "path": "/work/argcanary"},
                 result={"content": [{"type": "text", "text": "3 rows"},
                                     {"kind": "image", "text": "hidecanary-image"}]})),
        (6, {"type": "functionCallOutput", "id": "i-6", "name": "read",
             "output": _enc({"hidden": True, "text": "hidecanary-encoded"})}),
        (7, {"type": "userMessage", "id": "i-7", "hidden": True,
             "content": [{"type": "text", "text": "hidecanary-user"}]}),
        (8, _shell(id="call-8", command="cat hidecanary-command", hidden=True,
                   aggregatedOutput="hidecanary-output")),
        (9, {"type": {"hidecanary": "type"}, "id": "i-9", "text": "hidecanary-body"}),
        (10, _shell(id="call-10", command="ruff check", exitCode=0, aggregatedOutput="clean")),
        (11, _shell(id="call-11", command="make lint", exitCode=True,
                    aggregatedOutput="who knows")),
        (12, _mcp(id="call-12", tool="hidden_query", hidden=True, arguments={"q": "argcanary"},
                  result={"content": [{"type": "text", "text": "hidecanary-mcp-result"}]})),
        (13, {"type": "functionCallOutput", "id": "i-13", "name": "read", "hidden": True,
              "output": "hidecanary-function-output"}),
        (14, {"type": "reasoning", "id": "i-14", "content": [
            {"type": "tool_use", "name": "query", "input": {"arg": "argcanary-reasoning"}}]}),
        (15, {"type": "userMessage", "id": "i-15", "content": [
            {"type": "???", "text": "hidecanary-unlabelled"},
            {"kind": "\u56fe\u50cf", "text": "hidecanary-script"}]}),
        (16, _mcp(id="call-16", tool="lookup", result={"content": [
            {"kind": "output_audio", "text": "hidecanary-audio"},
            {"type": "text", "text": "\ufeff" + _enc({"hidden": True,
                                                       "text": "hidecanary-bom"})},
            {"type": "text", "text": '[1, "hidecanary-truncated"'}]})),
        (17, {"type": "fileChange", "id": "i-17", "changes": [
            {"path": "hidecanary-image.png", "kind": "output_image", "diff": "+hidecanary"}]}),
        (18, {"type": "webSearch", "id": "i-18", "query": "rollback", "results": [
            {"title": "hidecanary-result", "url": "https://example.invalid/x",
             "kind": "output_image"}]}),
        (19, agent("i-19", ANSWER)),
    ]})
    result = env.ingest()
    (conv,) = result.conversations
    turns, view = _rendered(env, conv.conv_id)
    shown = "\n".join(str(t) for t in turns)
    for needle in ("thinkcanary", "argcanary", "hidecanary"):
        assert needle not in shown, needle  # never rendered for a worker
    stored = _everything(env)
    assert "argcanary" not in stored and "hidecanary-image" not in stored
    assert "hidecanary-encoded" not in stored and "hidecanary-body" not in stored
    assert "{'hidecanary'" not in stored and '{"hidecanary"' not in stored
    by_text = {t["text"]: t for t in turns}
    assert by_text[ASK]["quotable"] and by_text[ASK]["author"] == "human_typed"
    assert by_text[ANSWER]["quotable"] and by_text[ANSWER]["author"] == "assistant"
    stubs = [t for t in turns if t["author"] == "tool_call"]
    assert stubs and all(not t["quotable"] and t["text"].startswith("[TOOL CALL STUB]")
                         for t in stubs)
    assert [t["summary"].split("(")[0] for t in stubs] == [
        "shell", "db.query", "shell", "shell", "db.lookup", "web_search"]
    assert "shell(pytest -q)" in shown and "db.query()" in shown
    for needle in ("unlabelled", "script", "audio", "bom", "truncated", "image.png",
                   "result"):
        assert f"hidecanary-{needle}" not in stored, needle  # nor recorded anywhere
    (failed,) = (t for t in turns if t.get("status") == "failed")
    assert failed["exit_code"] == 2 and "1 failed" in failed["text"]
    (passed,) = (t for t in turns if "clean" in t["text"] and t["author"] == "tool_result")
    assert (passed["status"], passed["exit_code"]) == ("exit_0", 0)  # an explicit zero
    (flagged,) = (t for t in turns if "who knows" in t["text"])
    assert flagged["status"] == "unknown" and "exit_code" not in flagged  # a flag is no code
    assert "argcanary" not in stored and "hidden_query" not in shown
    assert any(t["text"] == "3 rows" for t in turns)
    signals = "\n".join(map_view.rendered_signal_texts(view).values())
    assert not any(n in signals for n in ("thinkcanary", "argcanary", "hidecanary"))  # no score
    quotable = set(map_view.quotable_turn_order(view))
    events = {e.turn_index: e for e in conv.events}
    assert not any(events[i].kind in (MessageKind.THINKING, MessageKind.META) for i in quotable)
    hidden = [e for e in conv.events if "canary" in e.text]
    assert hidden and all(e.kind in (MessageKind.THINKING, MessageKind.META) for e in hidden)
    assert all(not e.author.is_human for e in hidden)  # hidden context is never a prompt


def test_injected_and_peer_prompts_stay_what_they_are_in_an_interactive_thread(env: Env) -> None:
    env.indexed(T)
    env.history({T: [(1, user("i-1", INJECTED)), (2, user("i-2", f"{BANNER} run the suite")),
                     (3, user("i-3", ASK)), (4, agent("i-4", ANSWER))]})
    (conv,) = env.ingest().conversations
    assert [e.author for e in conv.events][:3] == [
        AuthorKind.HARNESS_INJECTED, AuthorKind.PEER_AGENT, AuthorKind.HUMAN_TYPED]
