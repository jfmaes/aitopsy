"""Codex thread-history items decode into record rows (synthetic payloads only)."""

from __future__ import annotations

import json

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.evidence.provenance import TRUSTED_PATH_KEYS
from aitopsy.sources import codex
from aitopsy.sources.codex_history import PENDING_ORIGIN, decode_item, user_text, visible_text

LOC = "thread_items/thread_id=t-1/item_id=i-1"


def _rows(payload: dict) -> list[dict]:
    return decode_item(payload, LOC, {"harness": "codex"}, user_author=codex._user_author)


def _user(text: str) -> dict:
    return {"type": "userMessage", "id": "i-1", "clientId": None,
            "content": [{"type": "text", "text": text, "text_elements": []}]}


def test_a_user_message_is_never_typed_on_this_store_alone():
    (row,) = _rows(_user("Rename the orders table and keep the old view."))
    assert (row["role"], row["author"], row["kind"]) == (
        "user", AuthorKind.HUMAN_PASTED, MessageKind.TEXT)
    assert row["text"] == "Rename the orders table and keep the old view."
    assert row["locator"] == LOC and row["meta"][PENDING_ORIGIN] is True


def test_a_peer_banner_is_a_peer_prompt_and_is_not_pending():
    banner = '[T3 Code: the agent in T3 thread "abc-123" sent this message, not the user.]'
    (row,) = _rows(_user(f"{banner} run the suite"))
    assert row["author"] is AuthorKind.PEER_AGENT and PENDING_ORIGIN not in row["meta"]
    assert row["meta"]["peer_thread_id"] == "abc-123"


def test_injected_context_is_harness_text_and_is_not_pending():
    (row,) = _rows(_user("<environment_context>\n<cwd>/work/alpha</cwd>"))
    assert row["author"] is AuthorKind.HARNESS_INJECTED and PENDING_ORIGIN not in row["meta"]


def test_a_user_message_joins_text_blocks_and_marks_other_blocks():
    payload = {"type": "userMessage", "id": "i-1", "content": [
        {"type": "text", "text": "Compare these two."},
        {"type": "image", "url": "file:///tmp/a.png"},
        {"type": "text", "text": "Which is newer?"},
    ]}
    (row,) = _rows(payload)
    assert row["text"] == "Compare these two.\n[image]\nWhich is newer?"


def test_agent_message_and_plan_are_assistant_text():
    (answer,) = _rows({"type": "agentMessage", "id": "i-2", "text": "Done.",
                       "phase": "final_answer", "memoryCitation": None})
    assert (answer["author"], answer["kind"], answer["text"]) == (
        AuthorKind.ASSISTANT, MessageKind.TEXT, "Done.")
    assert answer["meta"]["phase"] == "final_answer"
    (plan,) = _rows({"type": "plan", "id": "i-3", "text": "1. Read\n2. Patch"})
    assert (plan["author"], plan["kind"]) == (AuthorKind.ASSISTANT, MessageKind.TEXT)


def test_reasoning_is_thinking_and_keeps_summary_before_content():
    (row,) = _rows({"type": "reasoning", "id": "i-4", "summary": ["Check the schema."],
                    "content": [{"type": "reasoning_text", "text": "Columns differ."}]})
    assert (row["author"], row["kind"]) == (AuthorKind.ASSISTANT, MessageKind.THINKING)
    assert row["text"] == "Check the schema.\nColumns differ."


def test_command_execution_is_a_call_and_a_result_and_asserts_no_workspace():
    payload = {"type": "commandExecution", "id": "i-5", "command": "pytest -q",
               "cwd": "/work/alpha/packages/api", "status": "failed", "exitCode": 2,
               "aggregatedOutput": "1 failed", "durationMs": 310, "commandActions": []}
    call, result = _rows(payload)
    assert (call["author"], call["kind"], call["text"]) == (
        AuthorKind.TOOL_CALL, MessageKind.TOOL_IO, "shell(pytest -q)")
    assert (result["author"], result["text"]) == (AuthorKind.TOOL_RESULT, "1 failed")
    assert call["locator"] == f"{LOC}#/input" and result["locator"] == f"{LOC}#/output"
    for row in (call, result):
        assert row["meta"]["command_cwd"] == "/work/alpha/packages/api"
        assert row["meta"]["exit_code"] == 2 and row["meta"]["command"] == "pytest -q"
        assert not set(row["meta"]) & set(TRUSTED_PATH_KEYS)  # a subdirectory is no project


def test_command_without_output_yields_only_the_call():
    (call,) = _rows({"type": "commandExecution", "id": "i-5", "command": "true", "cwd": "/w",
                     "status": "completed", "exitCode": 0, "aggregatedOutput": None})
    assert call["meta"]["exit_code"] == 0


def test_file_change_lists_every_path_with_its_diff():
    payload = {"type": "fileChange", "id": "i-6", "status": "completed", "changes": [
        {"path": "src/a.py", "kind": {"type": "update"}, "diff": "-x\n+y"},
        {"path": "src/b.py", "kind": {"type": "add"}, "diff": "+z"},
    ]}
    (row,) = _rows(payload)
    assert row["author"] is AuthorKind.TOOL_CALL
    assert row["text"] == "file_change(src/a.py)\n-x\n+y\nfile_change(src/b.py)\n+z"
    assert row["meta"]["tool"] == "file_change" and row["meta"]["path"] == "src/a.py"


def test_an_mcp_call_is_recorded_by_name_with_its_visible_result_text():
    payload = {"type": "mcpToolCall", "id": "i-7", "server": "docs", "tool": "search",
               "status": "completed", "arguments": {"query": "retry policy", "path": "a.md"},
               "result": {"content": [{"type": "text", "text": "Three retries."}],
                          "structuredContent": None}, "error": None, "durationMs": 12}
    call, result = _rows(payload)
    assert call["text"] == "docs.search()" and result["text"] == "Three retries."
    assert call["meta"]["tool"] == "docs.search"
    assert "path" not in call["meta"] and "command" not in call["meta"]


def test_structured_output_holding_reasoning_is_never_serialized():
    payload = {"type": "mcpToolCall", "id": "i-7", "server": "s", "tool": "t",
               "status": "completed", "arguments": {},
               "result": {"content": [{"type": "thinking", "thinking": "private chain"}]}}
    rows = _rows(payload)
    assert all("private chain" not in row["text"] for row in rows)


CANARY = "canary-7f3a"


def _texts(rows: list[dict]) -> str:
    return "\n".join(f"{r['text']} {sorted(r['meta'].items())}" for r in rows)


def test_a_hidden_result_container_closes_everything_below_it():
    payload = {"type": "mcpToolCall", "id": "i-7", "server": "s", "tool": "t",
               "status": "completed", "arguments": {"query": "open"},
               "result": {"hidden": True, "content": [{"type": "text", "text": CANARY}],
                          "structuredContent": {"note": CANARY}}}
    rows = _rows(payload)
    assert len(rows) == 1 and CANARY not in _texts(rows)  # the call only, no result row


def test_structured_and_binary_results_are_never_serialized():
    payload = {"type": "mcpToolCall", "id": "i-7", "server": "s", "tool": "t",
               "status": "completed", "arguments": {},
               "result": {"content": [{"type": "audio", "data": CANARY, "mimeType": "audio/wav"},
                                      {"type": "resource", "resource": {"blob": CANARY}},
                                      {"type": "text", "text": "Two tracks."}],
                          "structuredContent": {"rows": [{"secret": CANARY}]}}}
    call, result = _rows(payload)
    assert result["text"] == "Two tracks." and CANARY not in _texts([call, result])
    only_structured = {**payload, "result": {"content": [], "structuredContent": {"k": CANARY}}}
    assert len(_rows(only_structured)) == 1  # nothing visible: no result row at all


def test_tool_arguments_are_never_shown_whatever_their_shape():
    deep: dict = {"hidden": True, "v": CANARY}
    for _ in range(20000):
        deep = {"next": deep}
    shapes = (
        {"visibility": "private", "command": CANARY, "path": CANARY},
        {"command": json.dumps({"hidden": True, "v": CANARY}), "path": CANARY},
        {"command": CANARY, "extra": {"hidden": True, "v": CANARY}},
        {"items": [{"n": i} for i in range(600)] + [{"hidden": True, "v": CANARY}]},
        deep,
        json.dumps({"command": CANARY}),
        CANARY,
        [CANARY],
    )
    for args in shapes:
        rows = _rows({"type": "mcpToolCall", "id": "i-7", "server": "s", "tool": "run",
                      "status": "completed", "arguments": args,
                      "result": {"content": [{"type": "text", "text": "ok"}]}})
        assert [r["text"] for r in rows] == ["s.run()", "ok"]
        assert all(CANARY not in str(sorted(r["meta"].items())) for r in rows)
        assert "command" not in rows[0]["meta"] and "path" not in rows[0]["meta"]


def test_nested_hidden_function_output_and_search_snippets_stay_closed():
    out = _rows({"type": "functionCallOutput", "id": "i-8", "name": "wait", "namespace": "c",
                 "output": {"content": [{"type": "text", "text": "done"},
                                        {"hidden": True, "text": CANARY},
                                        {"type": "text", "content": {"visibility": "internal",
                                                                     "text": CANARY}}]}})
    assert out[0]["text"] == "done"
    search = _rows({"type": "webSearch", "id": "i-9", "query": "q", "action": {"type": "search"},
                    "results": [{"type": "text_result", "title": "Open", "url": "https://a.example",
                                 "snippet": "Shown."},
                                {"type": "text_result", "hidden": True, "title": CANARY,
                                 "url": "https://b.example", "snippet": CANARY}]})
    assert search[1]["text"] == "Open https://a.example\nShown." and CANARY not in _texts(search)


def test_a_private_change_or_hook_fragment_is_skipped_on_its_own():
    (row,) = _rows({"type": "fileChange", "id": "i-6", "status": "completed", "changes": [
        {"path": f"src/{CANARY}.py", "kind": {"type": "update"}, "diff": CANARY, "hidden": True},
        {"path": "src/b.py", "kind": {"type": "add"}, "diff": "+z"}]})
    assert row["text"] == "file_change(src/b.py)\n+z" and row["meta"]["path"] == "src/b.py"
    (hook,) = _rows({"type": "hookPrompt", "id": "i-12", "fragments": [
        {"text": CANARY, "hookRunId": "h-1", "visibility": "private"},
        {"text": "Run the linter first.", "hookRunId": "h-2"}]})
    assert hook["text"] == "Run the linter first."


def test_user_text_is_strings_and_text_blocks_whose_text_is_a_string():
    payload = {"type": "userMessage", "id": "i-1", "content": [
        {"type": "text", "text": "First."},
        {"type": "text", "text": {"hidden": True, "value": CANARY}},  # a structure, not text
        {"type": "text", "text": {"value": CANARY}},
        {"type": "text", "content": CANARY},  # only ``text`` is read
        {"type": "mention", "text": CANARY},  # an unknown block type
        {"type": "image", "url": f"file:///{CANARY}.png"},
        {"type": "text", "text": CANARY, "channel": "analysis"},
        {"text": "Second."},
        "Third.",
        7,
    ]}
    (row,) = _rows(payload)
    assert row["text"] == "First.\n[image]\nSecond.\nThird."
    assert user_text("plain") == "plain" and user_text({"text": CANARY}) == ""
    assert user_text(None) == "" and user_text([{"type": "text"}]) == ""


def test_thread_ids_are_kept_only_when_they_are_bounded_identifiers():
    (collab,) = _rows({"type": "collabAgentToolCall", "id": "i-11", "tool": "spawn",
                       "status": "completed", "senderThreadId": "t-1", "prompt": "Review it.",
                       "receiverThreadIds": ["t-2", {"hidden": True, "v": CANARY}, CANARY * 40,
                                             "has space", 7]})
    assert collab["meta"]["receiver_thread_ids"] == ["t-2", "7"]
    (activity,) = _rows({"type": "subAgentActivity", "id": "i-10", "kind": "started",
                         "agentThreadId": {"v": CANARY}, "agentPath": CANARY})
    assert "child_thread_id" not in activity["meta"]
    assert CANARY not in str(sorted(activity["meta"].items()))


def test_a_result_container_is_judged_by_its_own_type_and_declaration():
    for result in ({"type": "image", "content": CANARY},
                   {"type": "audio", "text": CANARY},
                   {"channel": "analysis", "content": [{"type": "text", "text": CANARY}]}):
        rows = _rows({"type": "mcpToolCall", "id": "i-7", "server": "s", "tool": "t",
                      "status": "completed", "arguments": {}, "result": result})
        assert len(rows) == 1 and CANARY not in _texts(rows), result


def test_visible_text_is_an_allowlist():
    assert visible_text("plain") == "plain"
    blocks = [{"type": "text", "text": "a"}, {"text": "b"}, {"message": "c"}]
    assert visible_text(blocks) == "a\nb\nc"
    assert visible_text({"type": "image", "text": CANARY}) == ""
    assert visible_text({"rows": [CANARY]}) == "" and visible_text(7) == ""
    assert visible_text(None) == ""
    deep: dict = {"content": CANARY}
    for _ in range(12):
        deep = {"content": deep}
    assert visible_text(deep) == ""  # bounded depth: never an unbounded walk


def test_a_mixed_message_keeps_only_its_visible_blocks():
    payload = {"type": "userMessage", "id": "i-1", "content": [
        {"type": "text", "text": "Visible request."},
        {"type": "thinking", "thinking": CANARY},
        {"type": "text", "text": CANARY, "hidden": True}]}
    (row,) = _rows(payload)
    assert row["text"] == "Visible request."


def test_the_two_rows_of_a_tool_item_share_a_bounded_call_id():
    call, result = _rows({"type": "commandExecution", "id": "call_ab-12", "command": "ls",
                          "cwd": "/w", "status": "completed", "exitCode": 0,
                          "aggregatedOutput": "a.txt"})
    assert call["meta"]["call_id"] == result["meta"]["call_id"] == "call_ab-12"
    (odd,) = _rows({"type": "imageView", "id": "bad id with spaces", "path": "/w/a.png"})
    assert "call_id" not in odd["meta"]


def test_function_call_output_is_a_tool_result():
    (row,) = _rows({"type": "functionCallOutput", "id": "i-8", "name": "wait",
                    "namespace": "collab", "output": "finished"})
    assert (row["author"], row["kind"], row["text"]) == (
        AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO, "finished")
    assert row["meta"]["tool"] == "collab.wait"


def test_web_search_keeps_titles_and_addresses_as_tool_output():
    payload = {"type": "webSearch", "id": "i-9", "query": "sqlite backup api",
               "action": {"type": "search"}, "results": [
                   {"type": "text_result", "title": "Backup", "url": "https://example.org/b",
                    "snippet": "Online backup."}]}
    call, result = _rows(payload)
    assert call["text"] == "web_search(sqlite backup api)"
    assert result["text"] == "Backup https://example.org/b\nOnline backup."


def test_subagent_and_collaboration_items_record_the_other_thread():
    (activity,) = _rows({"type": "subAgentActivity", "id": "i-10", "kind": "started",
                         "agentThreadId": "t-2", "agentPath": "root/reviewer"})
    assert "agent_path" not in activity["meta"]
    assert (activity["author"], activity["kind"]) == (AuthorKind.SYSTEM, MessageKind.META)
    assert activity["meta"]["child_thread_id"] == "t-2"
    (collab,) = _rows({"type": "collabAgentToolCall", "id": "i-11", "tool": "spawn",
                       "status": "completed", "senderThreadId": "t-1",
                       "receiverThreadIds": ["t-2", "t-3"], "prompt": "Review the diff.",
                       "agentsStates": {}})
    assert collab["text"] == "collab.spawn(Review the diff.)"
    assert collab["meta"]["receiver_thread_ids"] == ["t-2", "t-3"]


def test_hook_prompt_and_compaction_are_harness_context():
    (hook,) = _rows({"type": "hookPrompt", "id": "i-12", "fragments": [
        {"text": "Run the linter first.", "hookRunId": "h-1"}]})
    assert (hook["author"], hook["kind"], hook["text"]) == (
        AuthorKind.HARNESS_INJECTED, MessageKind.META, "Run the linter first.")
    (compaction,) = _rows({"type": "contextCompaction", "id": "i-13"})
    assert compaction["author"] is AuthorKind.HARNESS_INJECTED
    assert compaction["meta"]["compacted"] is True


def test_image_items_never_put_binary_results_into_text():
    blob = "iVBORw0KGgo" * 400
    (generated,) = _rows({"type": "imageGeneration", "id": "i-14", "status": "completed",
                          "revisedPrompt": "a red kite", "result": blob,
                          "savedPath": "/work/out/kite.png"})
    assert generated["text"] == "image_generation(a red kite)"
    assert blob not in generated["text"] and generated["meta"]["path"] == "/work/out/kite.png"
    (viewed,) = _rows({"type": "imageView", "id": "i-15", "path": "/work/out/kite.png"})
    assert viewed["text"] == "image_view(/work/out/kite.png)"


def test_an_item_that_declares_itself_hidden_marks_every_row():
    payload = {"type": "agentMessage", "id": "i-16", "text": "internal note", "hidden": True}
    (row,) = _rows(payload)
    assert row["privacy"] == "hidden"


def test_an_unknown_item_type_is_kept_as_a_flagged_record_without_its_body():
    (row,) = _rows({"type": "holoDeck", "id": "i-17", "text": "new vendor field"})
    assert (row["author"], row["kind"], row["text"]) == (AuthorKind.SYSTEM, MessageKind.META, "")
    assert row["meta"]["unknown_item_type"] is True and row["meta"]["item_type"] == "holoDeck"


def test_sleep_and_a_typeless_payload():
    (row,) = _rows({"type": "sleep", "id": "i-18", "durationMs": 500})
    assert (row["kind"], row["text"]) == (MessageKind.META, "sleep")
    assert _rows({"id": "i-19"}) == []
