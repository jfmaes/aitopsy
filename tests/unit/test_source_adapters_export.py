"""Web-export adapters against synthetic ChatGPT / Claude / Grok / generic exports."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

from aitopsy.domain.source import DiscoveryRoots, SnapshotMethod, StoreStatus
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter, branch_paths
from aitopsy.sources.claude_export import ClaudeExportAdapter
from aitopsy.sources.generic_export import GenericExportAdapter
from aitopsy.sources.grok_export import GrokExportAdapter


def _node(nid: str, parent: str | None, children: list[str], msg: dict | None) -> dict:
    return {"id": nid, "parent": parent, "children": children, "message": msg}


def _msg(role: str, parts: list[Any], ts: float, **extra: Any) -> dict:
    content = {"content_type": extra.pop("content_type", "text"), "parts": parts}
    return {"author": {"role": role}, "content": content, "create_time": ts, **extra}


def chatgpt_conversations() -> list[Any]:
    branching = {
        "n0": _node("n0", None, ["n1"], None),
        "n1": _node(
            "n1",
            "n0",
            ["n2"],
            _msg("system", [""], 1.0, metadata={"is_visually_hidden_from_conversation": True}),
        ),
        "n2": _node("n2", "n1", ["n3"], _msg("user", ["hello there"], 2.0)),
        "n3": _node("n3", "n2", ["n4a", "n4b"], _msg("assistant", ["hi, how can I help"], 3.0)),
        "n4a": _node("n4a", "n3", ["n5a"], _msg("user", ["question v1"], 4.0)),
        "n5a": _node("n5a", "n4a", [], _msg("assistant", ["answer v1"], 5.0)),
        "n4b": _node("n4b", "n3", ["n5b"], _msg("user", ["question v2 edited"], 6.0)),
        "n5b": _node("n5b", "n4b", [], _msg("assistant", ["answer v2"], 7.0)),
    }
    linear = {
        "r": _node("r", None, ["u"], None),
        "u": _node("u", "r", ["a"], _msg("user", ["see this", {"asset_pointer": "file-x"}], 10.0)),
        "a": _node(
            "a",
            "u",
            ["t"],
            _msg("assistant", ["search('docs')"], 11.0, content_type="code", recipient="browser"),
        ),
        "t": _node("t", "a", ["f"], _msg("tool", ["result body"], 12.0)),
        "f": _node("f", "t", [], _msg("assistant", ["final answer"], 13.0)),
    }
    return [
        {"id": "conv-1", "title": "Branchy", "mapping": branching, "current_node": "n5b"},
        {"conversation_id": "conv-2", "title": "Tools", "mapping": linear, "current_node": "f"},
        "not-a-conversation",
    ]


def claude_conversations() -> list[Any]:
    return [
        {
            "uuid": "cl-1",
            "name": "Synthetic chat",
            "created_at": "2025-01-01T00:00:00Z",
            "chat_messages": [
                {
                    "uuid": "m1",
                    "sender": "human",
                    "text": "please review",
                    "created_at": "2025-01-01T00:00:01Z",
                    "content": [{"type": "text", "text": "please review"}],
                    "attachments": [{"file_name": "notes.txt", "extracted_content": "pasted body"}],
                    "files": [{"file_name": "diagram.png"}],
                },
                {
                    "uuid": "m2",
                    "sender": "assistant",
                    "text": "",
                    "created_at": "2025-01-01T00:00:02Z",
                    "content": [{"type": "tool_use", "name": "web_search", "input": {"q": "x"}}],
                },
                {
                    "uuid": "m3",
                    "sender": "assistant",
                    "text": "looks good",
                    "created_at": "2025-01-01T00:00:03Z",
                },
            ],
        }
    ]


def grok_payload() -> dict:
    responses = [
        {
            "response": {
                "_id": "r3",
                "message": "third",
                "sender": "ASSISTANT",
                "create_time": "2025-02-01T00:00:03Z",
            }
        },
        {
            "response": {
                "_id": "r1",
                "message": "first",
                "sender": "human",
                "create_time": {"$date": {"$numberLong": "1738368001000"}},
            }
        },
        {
            "response": {
                "_id": "r2",
                "message": "second",
                "sender": "assistant",
                "create_time": 1738368002,
                "parent_response_id": "r1",
            }
        },
        {"response": {"_id": "r4", "message": "undated", "sender": "human"}},
    ]
    return {
        "conversations": [
            {"conversation": {"id": "gk-1", "title": "Grok chat"}, "responses": responses},
            {"oops": True},
        ]
    }


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _tgz(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def _j(value: Any) -> bytes:
    return json.dumps(value).encode()


@pytest.fixture()
def world(tmp_path: Path) -> DiscoveryRoots:
    home = tmp_path / "home"
    downloads = home / "Downloads"
    inbox = tmp_path / "inbox"
    downloads.mkdir(parents=True)
    inbox.mkdir()
    _zip(
        downloads / "chatgpt-export.zip",
        {
            "conversations.json": _j(chatgpt_conversations()),
            "chat.html": b"<html></html>",
            "user.json": _j({"id": "user-x"}),
        },
    )
    _zip(
        downloads / "claude-export.zip",
        {
            "conversations.json": _j(claude_conversations()),
            "users.json": _j([{"uuid": "u1"}]),
            "projects.json": _j([]),
        },
    )
    _tgz(
        downloads / "grok-export.tgz",
        {
            "export/data/prod-grok-backend.json": _j(grok_payload()),
        },
    )
    unpacked = downloads / "claude-unpacked"
    unpacked.mkdir()
    (unpacked / "conversations.json").write_bytes(_j(claude_conversations()))
    (unpacked / "users.json").write_bytes(_j([]))
    (inbox / "conversations.json").write_bytes(_j(chatgpt_conversations()))
    (inbox / "claude-conversations.json").write_bytes(_j(claude_conversations()))
    lines = [
        {"conversation_id": "g1", "role": "user", "content": "first q", "ts": 1700000000},
        {"conversation_id": "g2", "role": "user", "text": "other conv"},
        {
            "conversation_id": "g1",
            "role": "assistant",
            "content": [{"type": "text", "text": "first a"}],
        },
    ]
    body = "\n".join(json.dumps(x) for x in lines) + "\n"
    (inbox / "session.jsonl").write_text(body + body.splitlines()[0][:10] + "\n")
    (inbox / "notes.md").write_text(
        "# Saved chat\n\n## User\nhow do I x?\n\n## Assistant\nlike this.\n\n**User:** thanks\n"
    )
    (inbox / "random.md").write_text("# Just notes\nno turns here\n")
    return DiscoveryRoots(home=str(home), extra_roots=(str(inbox),))


def _pipeline(adapter: Any, roots: DiscoveryRoots, tmp_path: Path) -> list[tuple]:
    out = []
    for cand in adapter.discover(roots):
        assert cand.status is StoreStatus.READY
        match = adapter.fingerprint(cand)
        assert match.supported, (cand.path, match.diagnostics)
        spec = adapter.snapshot_spec(cand, str(tmp_path / "snaps"))
        snap = adapter.take_snapshot(spec)
        out.append((cand, snap, adapter.manifest(snap)))
    return out


def test_branch_paths_cycle_safe_and_main_selection() -> None:
    mapping = {
        "a": {"parent": None, "children": ["b", "c"]},
        "b": {"parent": "a", "children": []},
        "c": {"parent": "a", "children": []},
        "x": {"parent": "y", "children": ["y"]},
        "y": {"parent": "x", "children": ["x"]},
        "orphan": {"parent": "missing", "children": []},
    }
    branches = branch_paths(mapping, "c")
    leaves = {leaf: (path, main) for leaf, path, main in branches}
    assert leaves["b"] == (["a", "b"], False)
    assert leaves["c"] == (["a", "c"], True)
    assert leaves["orphan"] == (["orphan"], False)
    visited = [n for _l, path, _m in branches for n in path]
    assert sorted(set(visited)) == sorted(mapping) and len(visited) == len(set(visited)) + 1


def test_chatgpt_zip_branching_linearizer(world: DiscoveryRoots, tmp_path: Path) -> None:
    adapter = ChatGPTExportAdapter()
    results = _pipeline(adapter, world, tmp_path)
    kinds = sorted(c.kind for c, _s, _m in results)
    assert kinds == ["archive", "json"]  # zip in Downloads + plain conversations.json in inbox
    _cand, snap, manifest = next(r for r in results if r[0].kind == "archive")
    assert snap.method is SnapshotMethod.ARCHIVE_MEMBER
    assert snap.watermark["provider"] == "chatgpt"
    natives = sorted(ref.native_id for ref in manifest.chats)
    assert natives == ["conv-1", "conv-1~n5a", "conv-2"]
    assert len(manifest.unreadable) == 1
    refs = {ref.native_id: ref for ref in manifest.chats}
    main = list(adapter.read_chat(snap, refs["conv-1"]))
    alt = list(adapter.read_chat(snap, refs["conv-1~n5a"]))
    assert [r["meta"]["node_id"] for r in main] == ["n1", "n2", "n3", "n4b", "n5b"]
    assert [r["meta"]["node_id"] for r in alt] == ["n1", "n2", "n3", "n4a", "n5a"]
    assert all(r["meta"]["is_main_branch"] for r in main)
    assert not any(r["meta"]["is_main_branch"] for r in alt)
    assert [r["object_hash"] for r in main[:3]] == [r["object_hash"] for r in alt[:3]]
    assert main[3]["object_hash"] != alt[3]["object_hash"]
    assert [r["author"] for r in main] == [
        "system",
        "human_typed",
        "assistant",
        "human_typed",
        "assistant",
    ]
    assert main[0]["meta"]["hidden"] is True
    assert refs["conv-1"].title == "Branchy"
    occ_ids = [o.occurrence_id for ref in manifest.chats for o in adapter.occurrences(snap, ref)]
    assert len(occ_ids) == len(set(occ_ids))
    tools = list(adapter.read_chat(snap, refs["conv-2"]))
    assert [r["author"] for r in tools] == ["human_typed", "tool_call", "tool_result", "assistant"]
    assert tools[0]["kind"] == "attachment" and "[attachment]" in tools[0]["text"]
    assert tools[1]["kind"] == "tool_io" and tools[0]["ts"].startswith("1970-01-01T00:00:10")


def test_chatgpt_changes_cursor(world: DiscoveryRoots, tmp_path: Path) -> None:
    adapter = ChatGPTExportAdapter()
    _cand, snap, manifest = _pipeline(adapter, world, tmp_path)[0]
    first = adapter.changes(snap, None)
    assert {r.native_id for r in first.added} == {r.native_id for r in manifest.chats}
    assert first.next_cursor is not None
    second = adapter.changes(snap, first.next_cursor)
    assert second.is_empty


def test_claude_export_zip_dir_and_plain_json(world: DiscoveryRoots, tmp_path: Path) -> None:
    adapter = ClaudeExportAdapter()
    results = _pipeline(adapter, world, tmp_path)
    assert sorted(c.kind for c, _s, _m in results) == ["archive", "dir", "json"]
    for _cand, snap, manifest in results:
        assert [r.native_id for r in manifest.chats] == ["cl-1"]
        assert manifest.chats[0].title == "Synthetic chat"
        recs = list(adapter.read_chat(snap, manifest.chats[0]))
        assert [r["author"] for r in recs] == [
            "human_typed",
            "human_pasted",
            "tool_call",
            "assistant",
        ]
        assert recs[1]["kind"] == "attachment" and recs[1]["text"] == "pasted body"
        assert recs[0]["meta"]["files"] == ["diagram.png"]
        assert recs[1]["locator"].endswith("/chat_messages/0/attachments/0")
        occs = list(adapter.occurrences(snap, manifest.chats[0]))
        assert len(occs) == 4 and len({o.conv_id for o in occs}) == 1


def test_grok_nested_tgz_ordering(world: DiscoveryRoots, tmp_path: Path) -> None:
    adapter = GrokExportAdapter()
    results = _pipeline(adapter, world, tmp_path)
    assert len(results) == 1
    _cand, snap, manifest = results[0]
    assert snap.watermark["archive_kind"] == "tar"
    assert [r.native_id for r in manifest.chats] == ["gk-1"]
    assert len(manifest.unreadable) == 1
    recs = list(adapter.read_chat(snap, manifest.chats[0]))
    assert [r["text"] for r in recs] == ["first", "second", "third", "undated"]
    assert [r["author"] for r in recs] == ["human_typed", "assistant", "assistant", "human_typed"]
    assert recs[0]["ts"].startswith("2025-02-01T00:00:01")
    assert recs[1]["meta"]["parent_response_id"] == "r1"
    assert recs[3]["ts"] is None


def test_providers_do_not_cross_claim(world: DiscoveryRoots) -> None:
    chatgpt = {Path(c.path).name for c in ChatGPTExportAdapter().discover(world)}
    claude = {Path(c.path).name for c in ClaudeExportAdapter().discover(world)}
    grok = {Path(c.path).name for c in GrokExportAdapter().discover(world)}
    generic = {Path(c.path).name for c in GenericExportAdapter().discover(world)}
    assert chatgpt == {"chatgpt-export.zip", "conversations.json"}
    assert claude == {"claude-export.zip", "claude-unpacked", "claude-conversations.json"}
    assert grok == {"grok-export.tgz"}
    assert generic == {"session.jsonl", "notes.md"}


def test_generic_jsonl_and_markdown(world: DiscoveryRoots, tmp_path: Path) -> None:
    adapter = GenericExportAdapter()
    results = {Path(c.path).name: (s, m) for c, s, m in _pipeline(adapter, world, tmp_path)}
    snap, manifest = results["session.jsonl"]
    assert [r.native_id for r in manifest.chats] == ["session.jsonl:g1", "session.jsonl:g2"]
    assert manifest.unreadable == ("session.jsonl#L4",)
    recs = list(adapter.read_chat(snap, manifest.chats[0]))
    assert [(r["author"], r["text"]) for r in recs] == [
        ("human_pasted", "first q"),  # untrusted exports never count as typed
        ("assistant", "first a"),
    ]
    assert recs[0]["byte_start"] == 0 and recs[0]["ts"].startswith("2023-11-14")
    md_snap, md_manifest = results["notes.md"]
    assert md_manifest.chats[0].title == "Saved chat"
    turns = list(adapter.read_chat(md_snap, md_manifest.chats[0]))
    assert [(t["role"], t["text"]) for t in turns] == [
        ("user", "how do I x?"),
        ("assistant", "like this."),
        ("user", "thanks"),
    ]
    raw = (Path(world.extra_roots[0]) / "notes.md").read_bytes()
    assert raw[turns[1]["byte_start"] : turns[1]["byte_end"]].startswith(b"## Assistant")


def test_bad_export_json_is_unreadable_not_fatal(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    bad = inbox / "conversations.json"
    bad.write_text('[{"id": "c", "mapping": {"a": ')  # truncated but peek-detectable
    roots = DiscoveryRoots(home=str(tmp_path / "nohome"), extra_roots=(str(inbox),))
    adapter = ChatGPTExportAdapter()
    (cand,) = list(adapter.discover(roots))
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
    manifest = adapter.manifest(snap)
    assert manifest.chat_count == 0 and len(manifest.unreadable) == 1
