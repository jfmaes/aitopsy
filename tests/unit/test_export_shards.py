"""ChatGPT archive shards: isolated decode failures, stable identity and bounded work.

Synthetic exports only. A malformed member never hides intact ones, conversations without
or with re-used ids keep distinct content-derived identities (stable across re-import and
re-ordering, exact copies counted once, never joined through a branch label), every
member decodes once per pass with bounded residency, and the branch forest reproduces the
previous linearizer's paths in linear work.
"""

from __future__ import annotations

import gc
import json
import random
import weakref
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

import aitopsy.sources._exports as exports
from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.sources import chatgpt_export as cg
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter, branch_forest, branch_paths


def _conv(num: int, fact: str, cid: Any = "auto", *, fork: str | None = None) -> dict[str, Any]:
    def node(k: str, parent: str | None, children: list[str], role: str | None, body: str):
        msg = None if role is None else {
            "author": {"role": role}, "create_time": float(num * 10 + len(k)),
            "content": {"content_type": "text", "parts": [body]}}
        return {"id": k, "parent": parent, "children": children, "message": msg}

    mapping = {
        "p0": node("p0", None, ["p1"], None, ""),
        "p1": node("p1", "p0", ["p2"], "user", f"Question {num}: how should src/m{num}.py retry?"),
        "p2": node("p2", "p1", [], "assistant", fact),
    }
    current = "p2"
    if fork is not None:
        mapping["p1"]["children"] = ["p2", "p3"]
        mapping["p3"] = node("p3", "p1", [], "assistant", fork)
        current = "p3"
    conv: dict[str, Any] = {"title": f"chat {num}", "mapping": mapping, "current_node": current,
                            "create_time": float(num * 10)}
    if cid == "auto":
        conv["id"] = f"conv-{num}"
    elif cid is not None:
        conv["id"] = cid
    return conv


def _snapshot(tmp_path: Path, members: dict[str, Any]) -> tuple[ChatGPTExportAdapter, Snapshot]:
    root = tmp_path / f"snap-{len(list(tmp_path.iterdir()))}"
    files = []
    for rel, body in members.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
        files.append((rel, path))
    adapter = ChatGPTExportAdapter()
    adapter.files = lambda _snap: list(files)  # type: ignore[method-assign]
    snap = Snapshot(root.name, "st", SnapshotMethod.FILE_COPY, str(root), "d", 1, "now")
    return adapter, snap


def _texts(adapter: ChatGPTExportAdapter, snap: Snapshot) -> dict[str, list[str]]:
    manifest = adapter.manifest(snap)
    return {ref.native_id: [r["text"] for r in adapter.read_chat(snap, ref)]
            for ref in manifest.chats}


def test_damaged_member_is_unreadable_by_name_and_siblings_survive(tmp_path: Path) -> None:
    adapter, snap = _snapshot(tmp_path, {
        "nested/conversations-000.json": [_conv(1, "Fact one.")],
        "nested/conversations-001.json": '[{"id": "interrupted"',
        "nested/conversations-002.json": [_conv(2, "Fact two."), "junk", _conv(3, "Fact three.")],
        "nested/conversations-003.json": {"unexpected": "shape"},
    })
    manifest = adapter.manifest(snap)
    assert [r.native_id for r in manifest.chats] == ["conv-1", "conv-2", "conv-3"]
    assert manifest.unreadable == ("nested/conversations-001.json",
                                   "nested/conversations-002.json#/1")
    assert all(snap.snapshot_id not in u and "Error" not in u for u in manifest.unreadable)
    assert adapter.export_members(snap) == [f"nested/conversations-00{i}.json" for i in range(4)]
    with pytest.raises(ValueError):  # the eager helper stays fail-fast; listing streams
        adapter.load_export_shards(snap)


def test_missing_ids_get_content_identities_stable_across_reimport_and_reorder(
    tmp_path: Path,
) -> None:
    convs = [_conv(n, f"Fact {n}.", cid=None) for n in range(1, 5)]
    first = _texts(*_snapshot(tmp_path, {"conversations-000.json": convs[:1],
                                         "conversations-001.json": convs[1:3],
                                         "conversations-002.json": convs[3:]}))
    assert len(first) == 4 and all(n.startswith("anon-") for n in first)
    again = _texts(*_snapshot(tmp_path, {"conversations-000.json": [convs[3], convs[1]],
                                         "conversations-001.json": [convs[2]],
                                         "conversations-002.json": [convs[0]]}))
    assert again == first  # each identity still names the same conversation


def test_reused_ids_keep_distinct_conversations_and_count_exact_copies_once(
    tmp_path: Path,
) -> None:
    same, other = _conv(1, "Fact one.", "session-1"), _conv(2, "Fact two.", "session-1")
    members = {"conversations-000.json": [same], "conversations-001.json": [dict(same)],
               "conversations-002.json": [other], "conversations-003.json": [_conv(3, "Three.")]}
    texts = _texts(*_snapshot(tmp_path, members))
    reused = sorted(n for n in texts if n.startswith("session-1@"))
    assert len(texts) == 3 and len(reused) == 2 and "conv-3" in texts
    assert sorted(texts[n][-1] for n in reused) == ["Fact one.", "Fact two."]
    swapped = dict(zip(members, [[other], [same], [dict(same)], members["conversations-003.json"]],
                       strict=True))
    assert _texts(*_snapshot(tmp_path, swapped)) == texts
    unique = _texts(*_snapshot(tmp_path, {"conversations.json": [same, _conv(3, "Three.")]}))
    assert sorted(unique) == ["conv-3", "session-1"]  # legitimate unique ids are unchanged


def test_branch_labels_never_join_unrelated_conversations(tmp_path: Path) -> None:
    forked = _conv(1, "Original answer.", "x", fork="Forked answer.")
    plain = [n for n, _p, main in branch_paths(forked["mapping"], forked["current_node"])
             if not main]
    impostor = _conv(2, "Unrelated answer.", f"x~{plain[0]}")
    texts = _texts(*_snapshot(tmp_path, {"conversations.json": [forked, impostor]}))
    assert len(texts) == 3 and all("@" in n for n in texts)
    finals = sorted(t[-1] for t in texts.values())
    assert finals == ["Forked answer.", "Original answer.", "Unrelated answer."]


def test_integer_and_unusual_ids(tmp_path: Path) -> None:
    convs = [_conv(1, "One.", 7), _conv(2, "Two.", 0), _conv(3, "Three.", True)]
    convs[2]["conversation_id"] = "fallback-3"
    texts = _texts(*_snapshot(tmp_path, {"conversations.json": convs}))
    assert sorted(texts) == ["0", "7", "fallback-3"]


def test_listing_and_reading_decode_each_member_once_with_bounded_residency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = {}
    for i in range(9):
        batch = []
        for j in range(4):
            conv = _conv(i * 4 + j + 1, f"Fact {i}-{j}.")
            conv["id"] = f"chat{j}-{i}"  # native ids interleave across members
            batch.append(conv)
        members[f"nested/conversations-{i:03d}.json"] = batch
    adapter, snap = _snapshot(tmp_path, members)

    class Counted(list):
        pass

    live, peak, calls = [0], [0], [0]
    real = exports.load_json

    def load(*args: Any, **kwargs: Any) -> Any:
        out = Counted(real(*args, **kwargs))
        calls[0] += 1
        live[0] += 1
        peak[0] = max(peak[0], live[0])
        weakref.finalize(out, lambda: live.__setitem__(0, live[0] - 1))
        return out

    monkeypatch.setattr(exports, "load_json", load)
    manifest = adapter.manifest(snap)
    assert [r.locator.split("#")[0] for r in manifest.chats] == [
        rel for rel in members for _ in range(4)]  # archive order, not native-id order
    for ref in manifest.chats:
        assert list(adapter.read_chat(snap, ref))
    gc.collect()
    assert calls[0] <= 2 * len(members) and peak[0] <= 3


def _reference(mapping: dict[str, Any], current_node: Any = None) -> list[tuple]:
    """The previous branch linearizer, verbatim, as an oracle (it copied each path)."""
    nodes = {k: v for k, v in mapping.items() if isinstance(v, dict)}
    children: dict[str, list[str]] = {k: [] for k in nodes}
    for node_id, node in nodes.items():
        for child in node.get("children") or []:
            if isinstance(child, str) and child in nodes and child not in children[node_id]:
                children[node_id].append(child)
    for node_id, node in sorted(nodes.items()):
        parent = node.get("parent")
        if isinstance(parent, str) and parent in nodes and node_id not in children[parent]:
            children[parent].append(node_id)

    def parent_of(node_id: str) -> str | None:
        parent = nodes[node_id].get("parent")
        return parent if isinstance(parent, str) and parent in nodes else None

    roots = [k for k in nodes if parent_of(k) is None]
    visited: set[str] = set()
    paths: list[tuple[str, list[str]]] = []
    pending = list(roots)
    while True:
        for root in pending:
            if root in visited:
                continue
            stack: list[tuple[str, list[str]]] = [(root, [root])]
            visited.add(root)
            while stack:
                node_id, path = stack.pop()
                fresh = [c for c in children[node_id] if c not in visited]
                if not fresh:
                    paths.append((node_id, path))
                    continue
                for child in reversed(fresh):
                    visited.add(child)
                    stack.append((child, [*path, child]))
        leftovers = sorted(k for k in nodes if k not in visited)
        if not leftovers:
            break
        pending = [leftovers[0]]
    main_idx = next((i for i, (leaf, _p) in enumerate(paths) if leaf == current_node), None)
    if main_idx is None:
        main_idx = next((i for i, (_l, p) in enumerate(paths) if current_node in p), 0)
    return [(leaf, path, i == main_idx) for i, (leaf, path) in enumerate(paths)]


def _random_mapping(rng: random.Random) -> tuple[dict[str, Any], Any]:
    ids = [f"n{k}" for k in range(rng.randint(0, 14))]
    mapping: dict[str, Any] = {}
    for node_id in ids:
        pick = [*ids, "ghost", None]
        mapping[node_id] = {
            "parent": rng.choice(pick),
            "children": [rng.choice(pick) for _ in range(rng.randint(0, 3))],
        }
    if ids and rng.random() < 0.2:
        mapping[rng.choice(ids)]["children"] = rng.choice(["n1", 5, {"n2": 1}, None])
    if rng.random() < 0.1:
        mapping["junk"] = "not a node"
    current = rng.choice([*ids, None, "ghost"]) if ids else None
    return mapping, current


def test_branch_forest_reproduces_the_previous_paths_on_malformed_trees() -> None:
    crafted = {
        "a": {"parent": None, "children": ["b", "c", "b"]},
        "b": {"parent": "a", "children": "c"},
        "c": {"parent": "a", "children": []},
        "x": {"parent": "y", "children": ["y"]},
        "y": {"parent": "x", "children": ["x"]},
        "orphan": {"parent": "missing", "children": [None, 3]},
    }
    for current in ("c", "a", "x", "nowhere", None, ["unhashable"]):
        assert branch_paths(crafted, current) == _reference(crafted, current)
    rng = random.Random(20261212)
    for _ in range(400):
        mapping, current = _random_mapping(rng)
        try:
            expected = _reference(mapping, current)
        except TypeError:  # the old linearizer crashed on a non-iterable ``children``
            assert branch_forest(mapping, current) is not None
            continue
        assert branch_paths(mapping, current) == expected
    assert branch_paths({}) == [] and branch_forest({}).leaves == ()


def test_long_chains_and_many_branches_do_linear_memoized_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 30_000
    chain = {f"m{k}": {"parent": f"m{k - 1}" if k else None,
                       "children": [f"m{k + 1}"] if k < n - 1 else []} for k in range(n)}
    ((leaf, path, main),) = branch_paths(chain, f"m{n - 1}")
    assert (leaf, len(path), path[0], main) == (f"m{n - 1}", n, "m0", True)
    forest = branch_forest(chain)
    assert len(forest.parent) == n and forest.leaves == (f"m{n - 1}",)
    root = _conv(1, "Answer 0.")
    for k in range(1, 25):  # 25 regenerated answers under the same question
        root["mapping"]["p1"]["children"].append(f"r{k}")
        root["mapping"][f"r{k}"] = {"id": f"r{k}", "parent": "p1", "children": [], "message": {
            "author": {"role": "assistant"}, "create_time": 50.0 + k,
            "content": {"content_type": "text", "parts": [f"Answer {k}."]}}}
    adapter, snap = _snapshot(tmp_path, {"conversations.json": [root]})
    refs = adapter.manifest(snap).chats
    built = []
    real = cg.branch_forest
    monkeypatch.setattr(cg, "branch_forest", lambda *a: built.append(1) or real(*a))
    finals = sorted(list(adapter.read_chat(snap, ref))[-1]["text"] for ref in refs)
    assert len(refs) == 25 and len(built) == 1
    assert finals == sorted(f"Answer {k}." for k in range(25))


def test_damaged_and_reused_archive_members_through_cli(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    facts = [f"Keep the {k} importer in src/{k}.py idempotent across retries."
             for k in ("orders", "items", "notes")]
    archive = tmp_path / "logs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/conversations-000.json", json.dumps([_conv(1, facts[0], None)]))
        zf.writestr("nested/conversations-001.json", '[{"id": "broken"')
        zf.writestr("nested/conversations-002.json", json.dumps([_conv(2, facts[1], "s-1")]))
        zf.writestr("nested/conversations-003.json", json.dumps([_conv(3, facts[2], "s-1")]))
    cli("import-export", str(archive))
    (tmp_path / "empty").mkdir()
    plan = cli("plan-run", "--root", str(tmp_path / "empty"))
    assert plan["accounting"]["chats_total"] == 4
    assert plan["accounting"]["segment_states"] == {"PENDING": 3, "UNPARSEABLE": 1}
    quoted: set[str] = set()
    while lease := cli("work", "claim", "--worker", "shards", "--run", plan["plan_id"])["lease"]:
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            quoted.update(t["text"] for t in unit["turns"] if t.get("quotable", True))
    assert set(facts) <= quoted
