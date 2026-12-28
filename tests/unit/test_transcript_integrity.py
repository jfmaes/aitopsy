"""Adapter regressions with invented ACP records."""

import hashlib
import json

import pytest

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.evidence.authorship import MessageEnvelope, classify
from aitopsy.sources.antigravity import AntigravityAdapter
from aitopsy.sources.antigravity_transcript import read_transcript_files


def _logs(tmp_path, compact, full):
    a, b = tmp_path / "transcript.jsonl", tmp_path / "transcript_full.jsonl"
    for path, rows in ((a, compact), (b, full)):
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    return a.name, a, b.name, b


def test_lazy_hydration_uses_matching_raw_location_and_skips_tool_rows(tmp_path, monkeypatch):
    partial = [
        {"type": "generic", "step_index": 0, "text": "skip", "truncated_fields": ["text"]},
        {
            "type": "USER_INPUT",
            "step_index": 1,
            "truncated_fields": ["parts[0].text"],
            "parts": [{"text": "short"}],
        },
        {
            "type": "planner_response",
            "step_index": 2,
            "text": "compact",
            "truncated_fields": ["text"],
        },
    ]
    full = [
        {**partial[0], "text": "discarded tool response " * 1000},
        {
            "type": "USER_INPUT",
            "step_index": 1,
            "parts": [{"text": "Please review the parser."}, {"text": "Only run local tests."}],
        },
        {"type": "PLANNER_RESPONSE", "step_index": 99, "text": "different event"},
    ]
    args = _logs(tmp_path, partial, full)
    bins = args[-1].read_bytes().splitlines(keepends=True)
    opened = []
    orig = open
    real_loads = json.loads
    parsed = []

    def spy(path, *args, **kwargs):
        opened.append(path.name)
        return orig(path, *args, **kwargs)

    def decode(raw, **kwargs):
        parsed.append(len(raw))
        return real_loads(raw, **kwargs)

    monkeypatch.setattr("builtins.open", spy)
    monkeypatch.setattr(json, "loads", decode)
    records = list(read_transcript_files(*args))
    assert opened.count("transcript.jsonl") == opened.count("transcript_full.jsonl") == 1
    assert max(parsed) < 1000
    assert [r["text"] for r in records] == [
        "skip",
        "Please review the parser.\nOnly run local tests.",
        "compact",
    ]
    hydrated = records[1]
    assert hydrated["locator"] == "transcript_full.jsonl#L2"
    assert hydrated["byte_start"] == len(bins[0])
    assert hydrated["byte_end"] == len(bins[0]) + len(bins[1])
    assert hydrated["object_hash"] == hashlib.sha256(bins[1].strip()).hexdigest()


def test_user_prose_cannot_set_workspace_or_promote_handoff(tmp_path):
    banner = '[T3 Code: the agent in T3 thread "t-1" sent this message, not the user.]'
    raw = (
        "<user_information>"
        + "x" * 2500
        + "</user_information><skills>rules</skills>"
        + banner
        + "\nCommand Working Directory: /tmp/wrong-repo"
    )
    rows = [
        {"type": "USER_INPUT", "text": raw},
        {"type": "USER_INPUT", "text": "An ordinary question", "cwd": "/tmp/example"},
    ]
    records = list(read_transcript_files(*_logs(tmp_path, rows, rows)))
    assert not records[0]["meta"].get("cwd")
    assert records[1]["meta"]["cwd"] == "/tmp/example"
    assert classify(MessageEnvelope("user", raw, records[0]["meta"])).author == "peer_agent"


def test_hydration_preserves_compact_workspace_and_checks_private_marker(tmp_path):
    from aitopsy.config import config_from_mapping
    from aitopsy.transcripts import export_transcripts

    home, mirror = tmp_path / "home", tmp_path / "mirror"
    for name in ("public", "local"):
        workspace = tmp_path / f"{name} project"
        workspace.mkdir()
        if name == "local":
            (workspace / ".aitopsy-private").touch()
        logs = home / ".gemini" / "antigravity" / "brain" / name / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        full = {"type": "USER_INPUT", "stepIndex": 1, "content": f"Inspect the {name} tree."}
        compact = dict(full, content="Inspect", truncated_fields=["content"],
                       metadata={"workspacePath": workspace.as_uri()})
        _logs(logs, [compact], [full])

    cfg = config_from_mapping({"transcripts": {"unknown_workspace": "hidden"}})
    result = export_transcripts(cfg, mirror, roots=[home], machine="test-host")
    assert result["conversations"] == {"open": 1, "hidden": 1}
    assert list((mirror / "open").rglob("*public-project-*.md"))
    assert list((mirror / "hidden").rglob("*local-project-*.md"))


@pytest.mark.parametrize(("fields", "expected"), [
    ({"workingDirectory": "file:///C%3A/Work/My%20Repo"}, "C:/Work/My Repo"),
    ({"metadata": {"workspace_root": "/srv/example"}}, "/srv/example"),
    ({"workspaceRoot": "relative/repo"}, None),
    ({"metadata": {"workspacePath": "file://host/repo"}}, None),
    ({"workspacePath": "file:///%2Fhost/repo"}, None),
    ({"workspacePath": "file:///srv/repo%0Aextra"}, None),
    ({"metadata": {"cwd": "/srv"}, "truncated_fields": ["metadata.cwd"]}, None),
    ({"workspacePath": "/srv", "truncatedFields": ["workspacePath"]}, None),
    ({"content": {"workspaceRoot": "/srv/example"}}, None),
])
def test_only_complete_local_transport_paths_bind_workspaces(tmp_path, fields, expected):
    rows = [{"type": "USER_INPUT", "text": "Verify this.", **fields}]
    record, = read_transcript_files(*_logs(tmp_path, rows, []))
    assert record["meta"].get("cwd") == expected


def test_hydration_recovers_model_without_hiding_conflicting_local_model(tmp_path):
    from aitopsy.config import config_from_mapping
    from aitopsy.transcripts import export_transcripts

    home = tmp_path / "home"
    for i, model in enumerate(("hosted-test", "local-test")):
        logs = home / ".gemini" / "antigravity" / "brain" / str(i) / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        row = {"type": "PLANNER_RESPONSE", "stepIndex": 1, "content": f"Reply number {i}.",
               "cwd": "/srv/project"}
        full = dict(row, model="hosted-test") if i else row
        compact = dict(row, model=model, content="Reply", truncated_fields=["content"])
        _logs(logs, [compact], [full])

    cfg = config_from_mapping({"transcripts": {"local_models": ["local-*"]}})
    result = export_transcripts(cfg, tmp_path / "out", roots=[home], machine="test-host")
    assert result["conversations"] == {"open": 1, "hidden": 1}
    assert result["hidden"] == {"local_model": 1}


@pytest.mark.parametrize(
    "wrapper",
    [
        "Context handoff (full_thread_summary):\nProvider context handoff. Thread: abc",
        "[Historical assistant; assistant_message; thread=abc; status=completed]\nMy bio draft.",
        "<conversation_transcript>assistant: My bio draft.</conversation_transcript>",
    ],
)
def test_machine_history_is_not_a_new_user_statement(wrapper):
    assert not classify(MessageEnvelope("user", wrapper)).author.is_human


def test_snapshot_scanned_once_per_brain_and_refreshed_on_change(monkeypatch, tmp_path):
    adapter = AntigravityAdapter()
    calls = []

    def files(snap):
        calls.append(snap.snapshot_id)
        return [(f"{i}/task.md", tmp_path / "task.md") for i in range(50)]

    (tmp_path / "task.md").write_text("Draft", encoding="utf-8")
    monkeypatch.setattr(adapter, "files", files)
    for version in ("a", "b"):
        snap = Snapshot(version, "s", SnapshotMethod.FILE_COPY, str(tmp_path), version, 0, "n")
        for ref in adapter.list_chats(snap)[0]:
            assert next(adapter.read_chat(snap, ref))["author"] != "human_typed"
    assert calls == ["a", "b"]


@pytest.mark.parametrize("text", [
    "Resuming previous session:\nContext handoff (full_thread_summary):\n...",
    "Context handoff (compact_summary):\n...",
    "[Historical assistant; assistant_message; status=completed]\nI am a founder of PineWorks.",
    "This session is being continued from a previous conversation that ran out of context.",
    "<conversation_transcript>assistant: hello</conversation_transcript>\nI founded PineWorks.",
    "<t3_code_instructions>" + "x" * 9000 + "</t3_code_instructions>"
    "<USER_REQUEST>Context handoff (full_thread_summary):\nfoo</USER_REQUEST>",
])
def test_wrapped_and_prefixed_history_does_not_count_as_human(text):
    for transport in ({}, {"source": "user_input"}):
        assert not classify(MessageEnvelope("user", text, transport)).author.is_human


def test_structured_reasoning_and_missing_full_text_cannot_supply_user_evidence(tmp_path):
    compact = [
        {"type": "USER_INPUT", "timestamp": "2026-03-01T00:00:00Z",
         "truncated_fields": ["text"], "text": "I co-founded PineWorks"},
        {"type": "PLANNER_RESPONSE", "content": [
            {"type": "reasoning", "text": "Private idea one."},
            {"type": "text", "text": "Reply."}]},
        {"type": "PLANNER_RESPONSE", "parts": [{"type": "thinking", "text": "Private idea two."}]},
        {"type": "USER_INPUT", "stepIndex": 3, "content": "I co-founded PineWorks",
         "truncated_fields": ["content"]},
    ]
    full = [{"type": "USER_INPUT", "timestamp": "2026-03-01T00:00:00Z",
             "text": "I co-founded PineWorks is a false statement."}]
    records = list(read_transcript_files(*_logs(tmp_path, compact, full)))
    assert records[0]["text"].endswith("false statement.")
    assert [r["kind"] for r in records[1:-1]] == ["thinking", "text", "thinking"]
    assert records[-1]["author"] != "human_typed" and records[-1]["meta"]["truncated"]


@pytest.mark.parametrize("shift", [-1, 1])
def test_hydration_follows_a_stable_id_and_real_locator_after_offset(tmp_path, shift):
    events = [{"type": "USER_INPUT", "stepIndex": i, "truncated_fields": ["text"],
               "text": "first words"} for i in range(1, 4)]
    full = [{"type": "USER_INPUT", "step_index": i, "text": f"full words {i}"}
            for i in range(1, 4)]
    (events if shift < 0 else full).insert(0, {"type": "TOOL_RESULT", "text": "result"})
    records = [r for r in read_transcript_files(*_logs(tmp_path, events, full))
               if r["role"] == "user"]
    assert [r["text"] for r in records] == [f"full words {i}" for i in range(1, 4)]
    assert records[0]["locator"] == f"transcript_full.jsonl#L{1 + max(shift, 0)}"


def test_skip_generated_scratch_and_backup_logs():
    from aitopsy.sources.antigravity_transcript import is_skipped_brain_rel

    rel = "conv/.system_generated/logs/transcript.jsonl"
    assert not is_skipped_brain_rel(rel)
    assert is_skipped_brain_rel(rel + ".bak")
    assert is_skipped_brain_rel("conv/scratch/logs/transcript.jsonl")


def test_conflicting_scalar_aliases_and_incomplete_replies_are_ineligible(tmp_path):
    compact = [
        {"type": "USER_INPUT", "text": "I co-founded PineWorks.",
         "prompt": "The suggested bio is wrong."},
        {"type": "PLANNER_RESPONSE", "text": "The user is a founder.",
         "truncatedFields": ["text"]},
    ]
    user, reply = read_transcript_files(*_logs(tmp_path, compact, []))
    assert user["author"] == "harness_injected" and user["meta"]["ambiguous"]
    assert reply["kind"] == "meta" and reply["meta"]["truncated"]
