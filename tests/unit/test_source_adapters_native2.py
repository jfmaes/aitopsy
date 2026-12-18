"""Synthetic-store tests for the VS Code Chat, Gemini CLI, and Aider source adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from aitopsy.domain.source import DiscoveryRoots
from aitopsy.sources.aider import AiderAdapter
from aitopsy.sources.gemini_cli import GeminiCliAdapter
from aitopsy.sources.vscode_chat import VSCodeChatAdapter


def tree_hash(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def run(adapter: Any, cand: Any, tmp_path: Path) -> tuple[Any, Any, Any, dict[str, list]]:
    match = adapter.fingerprint(cand)
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
    man = adapter.manifest(snap)
    recs = {ref.native_id: list(adapter.read_chat(snap, ref)) for ref in man.chats}
    for ref in man.chats:
        occ = list(adapter.occurrences(snap, ref))
        assert len(occ) == len(recs[ref.native_id])
        assert len({o.occurrence_id for o in occ}) == len(occ)
    return match, snap, man, recs


# -- VS Code Chat -----------------------------------------------------------------------
def _session(sid: str, requests: list[dict[str, Any]]) -> dict[str, Any]:
    return {"version": 3, "sessionId": sid, "creationDate": 1_700_000_000_000,
            "requests": requests}


def test_vscode_chat_sessions_skip_state_db(tmp_path: Path) -> None:
    home = tmp_path / "home"
    user = home / ".config/Code/User"
    ws = user / "workspaceStorage"
    write_json(ws / "ws1/chatSessions/s1.json", _session("s1", [
        {"requestId": "r1", "message": {"text": "explain this function"},
         "response": [{"value": "It parses "}, {"kind": "markdownContent",
                                                 "content": {"value": "the config."}}],
         "timestamp": 1_700_000_000_500},
        {"requestId": "r2", "message": {"parts": [{"text": "and tests?"}]},
         "response": [{"kind": "toolInvocationSerialized",
                       "pastTenseMessage": {"value": "Ran tests"}}]},
    ]))
    (ws / "ws1/state.vscdb").write_bytes(b"SQLite format 3\x00" + b"\x00" * 4096)
    (ws / "ws2").mkdir()
    write_json(ws / "ws2/workspace.json", {"folder": "file:///work/other"})
    empty = user / "globalStorage/emptyWindowChatSessions"
    write_json(empty / "e1.json", _session("e1", [
        {"requestId": "r9", "message": {"text": "quick question"}, "response": []},
    ]))
    (empty / "bad.json").write_text("{oops", encoding="utf-8")
    before = tree_hash(home)

    adapter = VSCodeChatAdapter()
    cands = {Path(c.path).name: c for c in adapter.discover(DiscoveryRoots(home=str(home)))}
    assert set(cands) == {"workspaceStorage", "emptyWindowChatSessions"}
    assert cands["workspaceStorage"].kind == "workspace_dir"

    match, snap, man, recs = run(adapter, cands["workspaceStorage"], tmp_path)
    assert match.supported
    frozen = [rel for rel, _ in adapter.files(snap)]
    assert frozen == ["ws1/chatSessions/s1.json"]  # state.vscdb and workspace.json not copied
    assert [c.native_id for c in man.chats] == ["s1"]
    assert man.chats[0].project_hint == "ws1"
    s1 = recs["s1"]
    assert [r["author"] for r in s1] == ["human_typed", "assistant", "human_typed", "assistant"]
    assert s1[1]["text"] == "It parses the config."
    assert s1[2]["text"] == "and tests?"
    assert s1[3]["text"] == "Ran tests"

    _m, _s, man2, recs2 = run(adapter, cands["emptyWindowChatSessions"], tmp_path)
    assert [c.native_id for c in man2.chats] == ["e1"]
    assert any(u.startswith("bad.json") for u in man2.unreadable)
    assert [r["text"] for r in recs2["e1"]] == ["quick question"]
    assert tree_hash(home) == before


def test_vscode_workspace_without_sessions_is_not_a_candidate(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".config/Code/User/workspaceStorage/ws1").mkdir(parents=True)
    assert list(VSCodeChatAdapter().discover(DiscoveryRoots(home=str(home)))) == []


# -- Gemini CLI -------------------------------------------------------------------------
def test_gemini_cli_chats_logs_checkpoints_and_history(tmp_path: Path) -> None:
    home = tmp_path / "home"
    gem = home / ".gemini"
    proj = gem / "tmp/hash1"
    write_json(proj / "chats/session-1.json", {
        "sessionId": "s1", "projectHash": "hash1", "startTime": "2025-01-01T00:00:00Z",
        "messages": [
            {"id": "m1", "timestamp": "2025-01-01T00:00:01Z", "type": "user",
             "content": "read a.py"},
            {"id": "m2", "timestamp": "2025-01-01T00:00:02Z", "type": "gemini",
             "content": "Reading it now.",
             "toolCalls": [{"name": "read_file", "args": {"path": "a.py"},
                            "result": [{"functionResponse": {"response": {"output": "x=1"}}}],
                            "status": "success"}]},
            {"id": "m3", "type": "info", "content": "Request cancelled."},
        ],
    })
    write_json(proj / "logs.json", [
        {"sessionId": "s1", "messageId": 0, "type": "user", "message": "read a.py",
         "timestamp": "2025-01-01T00:00:01Z"},
        {"sessionId": "s2", "messageId": 0, "type": "user", "message": "other session"},
    ])
    write_json(proj / "checkpoint-save1.json", [
        {"role": "user", "parts": [{"text": "list files"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "ls", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "ls", "response": {}}}]},
    ])
    (proj / "notes.txt").write_text("not frozen")
    (gem / "history").mkdir(parents=True)
    (gem / "history/proj1").write_text("first prompt\n\nsecond prompt\n")
    (gem / "antigravity/brain/c1").mkdir(parents=True)
    before = tree_hash(home)

    adapter = GeminiCliAdapter()
    cands = {Path(c.path).name: c for c in adapter.discover(DiscoveryRoots(home=str(home)))}
    assert set(cands) == {"tmp", "history"}  # antigravity is not this adapter's store

    match, snap, man, recs = run(adapter, cands["tmp"], tmp_path)
    assert match.supported
    assert "hash1/notes.txt" not in [rel for rel, _ in adapter.files(snap)]
    assert {c.native_id for c in man.chats} == {
        "chat:s1", "log:hash1:s1", "log:hash1:s2", "checkpoint:hash1/checkpoint-save1.json"}
    chat = recs["chat:s1"]
    assert [r["author"] for r in chat] == [
        "human_typed", "assistant", "tool_call", "tool_result", "system"]
    assert chat[2]["text"] == 'read_file({"path": "a.py"})'
    assert "x=1" in chat[3]["text"]
    assert [r["text"] for r in recs["log:hash1:s2"]] == ["other session"]
    assert [r["author"] for r in recs["checkpoint:hash1/checkpoint-save1.json"]] == [
        "human_typed", "tool_call", "tool_result"]

    match, _snap, man, recs = run(adapter, cands["history"], tmp_path)
    assert match.supported
    assert [c.native_id for c in man.chats] == ["history:proj1"]
    hist = recs["history:proj1"]
    assert [r["text"] for r in hist] == ["first prompt", "second prompt"]
    assert hist[1]["locator"] == "proj1#L3"
    assert tree_hash(home) == before


# -- Aider ------------------------------------------------------------------------------
CHAT_MD = """# aider chat started at 2024-05-01 10:00:00

> Aider v0.50.0
> Model: example-model

#### add a hello function

Here is the change:

```python
# hello.py
def hello():
    return "hi"
```

> Applied edit to hello.py

#### thanks

You're welcome.

# aider chat started at 2024-05-02 09:00:00

#### second session prompt

ok
"""

INPUT_HISTORY = """
# 2024-05-01 10:00:00.123456
+add a hello function

# 2024-05-01 10:05:00.000000
+multi
+line
"""


def test_aider_home_and_project_histories(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / ".aider.chat.history.md").write_text(CHAT_MD)
    projects = tmp_path / "projects"
    demo = projects / "demo"
    demo.mkdir(parents=True)
    (demo / ".aider.chat.history.md").write_text("#### lone prompt\n\nreply\n")
    (demo / ".aider.input.history").write_text(INPUT_HISTORY)
    before = (tree_hash(home), tree_hash(projects))

    adapter = AiderAdapter()
    roots = DiscoveryRoots(home=str(home), extra_roots=(str(projects),))
    cands = {Path(c.path).relative_to(tmp_path).as_posix(): c for c in adapter.discover(roots)}
    assert set(cands) == {"home/.aider.chat.history.md", "projects/demo/.aider.chat.history.md",
                          "projects/demo/.aider.input.history"}

    match, _snap, man, recs = run(adapter, cands["home/.aider.chat.history.md"], tmp_path)
    assert match.supported and match.schema_version == "chat-md-v1"
    assert len(man.chats) == 2
    first, second = sorted(man.chats, key=lambda c: int(c.native_id.rsplit(":", 1)[1]))
    assert first.title == "aider chat 2024-05-01 10:00:00"
    roles = [(r["author"], r["text"].splitlines()[0]) for r in recs[first.native_id]]
    assert roles == [
        ("tool_result", "Aider v0.50.0"),
        ("human_typed", "add a hello function"),
        ("assistant", "Here is the change:"),
        ("tool_result", "Applied edit to hello.py"),
        ("human_typed", "thanks"),
        ("assistant", "You're welcome."),
    ]
    assert "# hello.py" in recs[first.native_id][2]["text"]
    assert [r["text"] for r in recs[second.native_id]] == ["second session prompt", "ok"]

    _m, _s, man, recs = run(adapter, cands["projects/demo/.aider.chat.history.md"], tmp_path)
    assert len(man.chats) == 1
    assert [r["author"] for r in next(iter(recs.values()))] == ["human_typed", "assistant"]

    match, _s, man, recs = run(adapter, cands["projects/demo/.aider.input.history"], tmp_path)
    assert match.schema_version == "input-history-v1"
    prompts = recs[man.chats[0].native_id]
    assert [r["text"] for r in prompts] == ["add a hello function", "multi\nline"]
    assert all(r["author"] == "human_typed" for r in prompts)
    assert (tree_hash(home), tree_hash(projects)) == before
