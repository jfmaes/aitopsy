"""Web-export groups: every member of a split or multi-period export counts.

Synthetic exports only. One Claude, Grok or ChatGPT export can hold several periods in
distinct folders, a base file next to numbered parts, or numbered parts only. Every
member counts; a damaged member or item is one unreadable accounting row (by name,
never content) while its healthy siblings still count; identity is resolved over the
whole group (reused ids stay distinct, exact copies collapse, a missing id is
content-derived) and each native id points at its own member and array index, on a
full listing and on an incremental refresh. Numbered layouts with provider metadata are
recognized by name. Listing and reading decode each member a bounded number of times
with at most two members resident.

Success controls (they hold before and after the group change): a single file with
unique ids keeps its native-id order and locators, a lone renamed JSON is accepted, the
prior ChatGPT name signatures keep their provider, and another provider's data is never
read as this provider's conversations.
"""

from __future__ import annotations

import contextlib
import gc
import json
import random
import sqlite3
import weakref
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

import aitopsy.snapshot as snapshot_pkg
import aitopsy.sources._exports as exports
from aitopsy.domain.source import NativeChatRef, Snapshot
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.snapshot import clear_listing_cache, detect_export_provider, freeze_path
from aitopsy.sources._util import canonical, sha256_hex
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter
from aitopsy.sources.claude_export import ClaudeExportAdapter
from aitopsy.sources.grok_export import GrokExportAdapter

QUESTION = "How long should src/cache.py wait before retrying a failed request?"
ANSWERS = [f"Set the cache pool timeout in src/cache.py to {11 + j} seconds before retrying."
           for j in range(6)]
HIDDEN = "HIDDEN_GROUP_CANARY never reaches a worker."
ADAPTERS: dict[str, Any] = {"claude": ClaudeExportAdapter, "grok": GrokExportAdapter,
                            "chatgpt": ChatGPTExportAdapter}
FILES = {"claude": "conversations.json", "grok": "prod-grok-backend.json",
         "chatgpt": "conversations.json"}


# -- synthetic exports ------------------------------------------------------------------
def _claude(cid: Any, answer: str) -> dict[str, Any]:
    conv: dict[str, Any] = {"name": "Cache settings", "chat_messages": [
        {"uuid": "m1", "sender": "human", "text": QUESTION, "created_at": "2026-03-10T11:00:00Z"},
        {"uuid": "m2", "sender": "assistant", "created_at": "2026-03-10T11:01:00Z",
         "content": [{"type": "thinking", "thinking": HIDDEN}, {"type": "text", "text": answer}]},
    ]}
    if cid is not None:
        conv["uuid"] = cid
    return conv


def _grok(cid: Any, answer: str) -> dict[str, Any]:
    conv: dict[str, Any] = {"title": "Cache settings"}
    if cid is not None:
        conv["id"] = cid
    return {"conversation": conv, "responses": [
        {"response": {"_id": "q1", "message": QUESTION, "sender": "human",
                      "create_time": "2026-03-10T11:00:00Z"}},
        {"response": {"_id": "a1", "message": answer, "sender": "assistant", "thinking": HIDDEN,
                      "create_time": "2026-03-10T11:01:00Z", "parent_response_id": "q1"}},
    ]}


def _chatgpt(cid: Any, answer: str, *, fork: str | None = None) -> dict[str, Any]:
    def node(k: str, parent: str | None, children: list[str], role: str | None, body: str,
             at: float) -> dict[str, Any]:
        msg = None if role is None else {"author": {"role": role}, "create_time": at,
                                         "content": {"content_type": "text", "parts": [body]}}
        return {"id": k, "parent": parent, "children": children, "message": msg}

    mapping = {"p0": node("p0", None, ["p1"], None, "", 0.0),
               "p1": node("p1", "p0", ["p2"], "user", QUESTION, 1.0),
               "p2": node("p2", "p1", [], "assistant", answer, 2.0)}
    current = "p2"
    if fork is not None:
        mapping["p1"]["children"].append("p3")
        mapping["p3"] = node("p3", "p1", [], "assistant", fork, 3.0)
        current = "p3"
    conv: dict[str, Any] = {"title": "Cache settings", "mapping": mapping, "current_node": current}
    if cid is not None:
        conv["id"] = cid
    return conv


def _conv(kind: str, cid: Any, answer: str) -> dict[str, Any]:
    return {"claude": _claude, "grok": _grok, "chatgpt": _chatgpt}[kind](cid, answer)


def _payload(kind: str, convs: list[Any]) -> Any:
    return {"conversations": convs} if kind == "grok" else convs


def _part(kind: str, number: int, folder: str = "") -> str:
    stem = FILES[kind].removesuffix(".json")
    return f"{folder}{stem}-{number:03d}.json"


def _digest(conv: Any) -> str:
    return sha256_hex(canonical(conv))


def _frozen(tmp_path: Path, kind: str, members: dict[str, Any]) -> tuple[Any, Snapshot]:
    """A real frozen snapshot of ``members`` (``str`` bodies are written verbatim)."""
    source = tmp_path / f"export-{len(list(tmp_path.glob('export-*')))}"
    for rel, body in members.items():
        path = source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
    snap = freeze_path(source, tmp_path / "snaps", store_id=f"{kind}:{source.name}",
                       patterns=("*.json",))
    return ADAPTERS[kind](), snap


def _answers(adapter: Any, snap: Snapshot) -> dict[str, tuple[str, str]]:
    """``native id -> (member, final visible text)`` of every manifest chat."""
    out = {}
    for ref in adapter.manifest(snap).chats:
        records = list(adapter.read_chat(snap, ref))
        out[ref.native_id] = (ref.locator.partition("#")[0], records[-1]["text"])
    return out


def _layout(kind: str, layout: str) -> list[str]:
    if layout == "folders":
        return [f"period-{j}/{FILES[kind]}" for j in range(3)]
    if layout == "parts":
        return [FILES[kind], _part(kind, 1), _part(kind, 2)]
    return [_part(kind, j) for j in range(3)]


# -- every member counts, with group-wide identity --------------------------------------
@pytest.mark.parametrize("layout", ["folders", "parts", "numbered"])
@pytest.mark.parametrize("kind", ["claude", "grok", "chatgpt"])
def test_every_member_of_a_split_or_multi_period_export_counts(
    kind: str, layout: str, tmp_path: Path,
) -> None:
    rels = _layout(kind, layout)
    shared = [_conv(kind, "shared", ANSWERS[j]) for j in range(3)]  # one id, three chats
    own = [_conv(kind, f"own-{j}", ANSWERS[3 + j % 3]) for j in range(3)]
    members: dict[str, Any] = {rel: _payload(kind, [shared[j], own[j]])
                               for j, rel in enumerate(rels)}
    if layout == "folders":  # an exact copy of a whole period counts once
        members[f"period-9/{FILES[kind]}"] = _payload(kind, [shared[2], own[2]])
    if kind == "claude":
        members["users.json"] = [{"uuid": "u1"}]
    adapter, snap = _frozen(tmp_path, kind, members)
    manifest = adapter.manifest(snap)
    assert manifest.unreadable == ()
    expected = {f"shared@{_digest(shared[j])[:12]}": (rels[j], ANSWERS[j]) for j in range(3)}
    expected.update({f"own-{j}": (rels[j], ANSWERS[3 + j]) for j in range(3)})
    assert _answers(adapter, snap) == expected  # each id names its own member and item


@pytest.mark.parametrize("kind", ["claude", "grok"])
def test_damaged_members_and_items_are_accounted_by_name_while_siblings_count(
    kind: str, tmp_path: Path,
) -> None:
    name = FILES[kind]
    good, other = _conv(kind, "c-1", ANSWERS[0]), _conv(kind, "c-2", ANSWERS[1])
    wrong = {"conversations": "not a list"} if kind == "grok" else {"not": "a list"}
    adapter, snap = _frozen(tmp_path, kind, {
        f"a/{name}": '[{"unfinished": true',  # truncated download
        f"b/{name}": wrong,
        f"c/{name}": _payload(kind, [good, "junk", other]),
        f"d/{name}": _payload(kind, []),
    })
    manifest = adapter.manifest(snap)
    pointer = "/conversations/1" if kind == "grok" else "/1"
    assert manifest.unreadable == (f"a/{name}", f"b/{name}", f"c/{name}#{pointer}")
    assert all(snap.snapshot_id not in row and "Error" not in row for row in manifest.unreadable)
    assert _answers(adapter, snap) == {"c-1": (f"c/{name}", ANSWERS[0]),
                                       "c-2": (f"c/{name}", ANSWERS[1])}
    # No member at all is one stable accounting row, never a silent empty store.
    adapter, snap = _frozen(tmp_path, kind, {"users.json": [], "notes.json": {"x": 1}})
    manifest = adapter.manifest(snap)
    assert (manifest.chats, manifest.unreadable) == ((), (f"{name}: FileNotFoundError",))


@pytest.mark.parametrize("kind", ["claude", "grok"])
def test_oversized_member_is_unreadable_by_name_while_siblings_count(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = exports.load_json
    monkeypatch.setattr(exports, "load_json", lambda path: real(path, max_bytes=4096))
    big = _conv(kind, "big", ANSWERS[0] + " " + "padding " * 900)
    adapter, snap = _frozen(tmp_path, kind, {
        _part(kind, 0): _payload(kind, [big]),
        _part(kind, 1): _payload(kind, [_conv(kind, "small", ANSWERS[1])]),
    })
    manifest = adapter.manifest(snap)
    assert manifest.unreadable == (_part(kind, 0),)
    assert _answers(adapter, snap) == {"small": (_part(kind, 1), ANSWERS[1])}


@pytest.mark.parametrize("kind", ["claude", "grok"])
def test_group_identity_is_content_derived_and_independent_of_member_order(
    kind: str, tmp_path: Path,
) -> None:
    anon, again = _conv(kind, None, ANSWERS[0]), _conv(kind, None, ANSWERS[0])
    first, second = _conv(kind, "r", ANSWERS[1]), _conv(kind, "r", ANSWERS[2])
    anon_id = f"anon-{_digest(anon)[:16]}"
    squatter = _conv(kind, anon_id, ANSWERS[3])  # a declared id equal to a content id
    name = FILES[kind]
    layout = {"one": [anon, first], "two": [again, squatter], "three": [second]}
    texts = _answers(*_frozen(tmp_path, kind, {f"{k}/{name}": _payload(kind, v)
                                               for k, v in layout.items()}))
    assert sorted(texts) == sorted([
        f"{anon_id}@{_digest(anon)[:12]}", f"{anon_id}@{_digest(squatter)[:12]}",
        f"r@{_digest(first)[:12]}", f"r@{_digest(second)[:12]}"])
    assert sorted(t for _rel, t in texts.values()) == sorted(ANSWERS[:4])
    # The same conversations under other folder names and order keep every identity.
    moved = {"z": [second, squatter], "y": [again], "x": [first, anon]}
    again_texts = _answers(*_frozen(tmp_path, kind, {f"{k}/{name}": _payload(kind, v)
                                                     for k, v in moved.items()}))
    assert {n: t for n, (_r, t) in again_texts.items()} == {n: t for n, (_r, t) in texts.items()}


@pytest.mark.parametrize("kind", ["claude", "grok"])
def test_adversarial_suffix_collisions_across_members_stay_distinct(
    kind: str, tmp_path: Path,
) -> None:
    one, two = _conv(kind, "x", ANSWERS[0]), _conv(kind, "x", ANSWERS[1])
    impostor = _conv(kind, f"x@{_digest(one)[:12]}", ANSWERS[2])
    adapter, snap = _frozen(tmp_path, kind, {_part(kind, 0): _payload(kind, [one]),
                                             _part(kind, 1): _payload(kind, [two]),
                                             _part(kind, 2): _payload(kind, [impostor])})
    texts = _answers(adapter, snap)
    assert sorted(t for _r, t in texts.values()) == ANSWERS[:3]


def test_chatgpt_base_and_numbered_parts_keep_every_branch_once(tmp_path: Path) -> None:
    forked = _chatgpt("conv-f", ANSWERS[0], fork=ANSWERS[1])
    adapter, snap = _frozen(tmp_path, "chatgpt", {
        "conversations.json": [forked],
        "conversations-001.json": [json.loads(json.dumps(forked))],  # exact copy
        "conversations-002.json": [_chatgpt("conv-o", ANSWERS[2])],
        "chat.html": "<html></html>",
    })
    texts = _answers(adapter, snap)
    assert texts == {"conv-f": ("conversations.json", ANSWERS[1]),
                     "conv-f~p2": ("conversations.json", ANSWERS[0]),
                     "conv-o": ("conversations-002.json", ANSWERS[2])}


# -- single and renamed files (success controls and the staged-import case) -------------
@pytest.mark.parametrize("kind", ["claude", "grok", "chatgpt"])
def test_single_file_with_unique_ids_keeps_order_locators_and_records(
    kind: str, tmp_path: Path,
) -> None:
    convs = [_conv(kind, "c-2", ANSWERS[1]), _conv(kind, "c-1", ANSWERS[0])]
    adapter, snap = _frozen(tmp_path, kind, {FILES[kind]: _payload(kind, convs)})
    chats = adapter.manifest(snap).chats
    pointer = "/conversations/{}" if kind == "grok" else "/{}"
    if kind == "chatgpt":  # ChatGPT lists chats in archive order, one ref per branch
        assert [r.native_id for r in chats] == ["c-2", "c-1"]
        assert [r.locator for r in chats] == [f"{FILES[kind]}#/{i}/mapping/p2" for i in (0, 1)]
    else:  # native-id order, as before the group change
        assert [r.native_id for r in chats] == ["c-1", "c-2"]
        assert [r.locator for r in chats] == [f"{FILES[kind]}#{pointer.format(i)}"
                                              for i in (1, 0)]
    again_adapter, again = _frozen(tmp_path, kind, {FILES[kind]: _payload(kind, convs)})
    assert [again_adapter.chat_digest(again, r) for r in again_adapter.manifest(again).chats] == [
        adapter.chat_digest(snap, r) for r in chats]


@pytest.mark.parametrize("kind", ["claude", "grok", "chatgpt"])
def test_renamed_export_alone_or_staged_beside_metadata_is_read(
    kind: str, tmp_path: Path,
) -> None:
    payload = _payload(kind, [_conv(kind, "c-1", ANSWERS[0])])
    alone = _answers(*_frozen(tmp_path, kind, {"my-export.json": payload}))
    assert alone == {"c-1": ("my-export.json", ANSWERS[0])}  # success control
    staged = {"manifest.json": {"format": "aitopsy.file.v1", "files": [{"rel": "x.json"}]},
              "files/my-export.json": payload}  # the layout `import-export` stages
    assert _answers(*_frozen(tmp_path, kind, staged)) == {
        "c-1": ("files/my-export.json", ANSWERS[0])}


@pytest.mark.parametrize("kind", ["claude", "grok", "chatgpt"])
def test_another_providers_data_is_never_read_as_this_provider(
    kind: str, tmp_path: Path,
) -> None:
    other = {"claude": "chatgpt", "grok": "claude", "chatgpt": "grok"}[kind]
    foreign = _payload(other, [_conv(other, "c-1", ANSWERS[0])])
    adapter, snap = _frozen(tmp_path, kind, {"manifest.json": {"format": "x"},
                                             "files/renamed.json": foreign})
    manifest = adapter.manifest(snap)
    assert manifest.chats == ()
    assert manifest.unreadable == (f"{FILES[kind]}: FileNotFoundError",)


# -- recognition by name ----------------------------------------------------------------
@pytest.mark.parametrize(("names", "provider"), [
    (["users.json", "conversations-000.json", "conversations-001.json"], "claude"),
    (["projects.json", "data/conversations-001.json"], "claude"),
    (["manifest.json", "files/users.json", "files/conversations-000.json",
      "files/conversations-001.json"], "claude"),  # a staged import seen by discovery
    (["conversations.json", "users.json"], "claude"),
    (["prod-grok-backend-000.json", "prod-grok-backend-001.json"], "grok"),
    (["export/prod-grok-backend-7.json"], "grok"),
    (["files/prod-grok-backend.json", "files/prod-grok-backend-001.json"], "grok"),
    # Prior ChatGPT signatures keep their provider.
    (["nested/conversations-000.json", "nested/conversations-001.json"], "chatgpt"),
    (["conversations-000.json", "chat.html"], "chatgpt"),
    (["conversations.json", "chat.html", "users.json"], "chatgpt"),
    (["conversations-000.json", "conversations-001.json", "message_feedback.json",
      "users.json"], "chatgpt"),
    (["conversations.json", "chat.html", "user.json"], "chatgpt"),
    (["Takeout/My Activity/Gemini Apps/MyActivity.json"], "gemini"),
    (["perplexity/threads.json"], "perplexity"),
    (["conversations.json", "users.json", "conversations-000.json", "conversations-001.json"],
     "claude"),  # provider metadata beats bare numbering
    # Cross-provider names: prior strong signatures keep deciding, numbered parts of two
    # providers are not guessed, and provider-unique numbered names beat bare numbering.
    (["prod-grok-backend-000.json", "Takeout/My Activity/Gemini Apps/MyActivity.json"],
     "gemini"),
    (["prod-grok-backend-000.json", "conversations.json", "chat.html"], "chatgpt"),
    (["users.json", "conversations-000.json", "prod-grok-backend-000.json"], None),
    (["prod-grok-backend-000.json", "conversations-000.json", "conversations-001.json"], "grok"),
    # Nothing provider-specific: no guess.
    (["conversations-001.json", "conversations-002.json"], None),
    (["conversations.json"], None),
    (["users.json", "my-conversations-000.json"], None),
    (["prod-grok-backend-x.json", "notes.json"], None),
])
def test_export_provider_recognition_prefers_strong_names(
    names: list[str], provider: str | None,
) -> None:
    assert detect_export_provider(names) == provider
    assert detect_export_provider(reversed(names)) == provider


def test_member_order_is_natural_and_deterministic() -> None:
    rels = ["b/conversations.json", "conversations-10.json", "conversations-2.json",
            "conversations.json", "a/conversations-001.json", "a/conversations.json",
            "conversations-002.json", "Conversations-1.JSON"]
    ordered = ["conversations.json", "Conversations-1.JSON", "conversations-002.json",
               "conversations-2.json", "conversations-10.json", "a/conversations.json",
               "a/conversations-001.json", "b/conversations.json"]
    for seed in range(5):
        shuffled = rels[:]
        random.Random(seed).shuffle(shuffled)
        assert sorted(shuffled, key=exports.member_key) == ordered


# -- bounded work at archive scale ------------------------------------------------------
class _Lists(list):  # weak-referenceable conversation list
    pass


def _counted(monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    """Count decodes and track how many decoded conversation lists are alive at once."""
    calls, live, peak = [0], [0], [0]
    real = exports.load_json

    def load(*args: Any, **kwargs: Any) -> Any:
        data = real(*args, **kwargs)
        holder = data.get("conversations") if isinstance(data, dict) else data
        if isinstance(holder, list):
            holder = _Lists(holder)
            if isinstance(data, dict):
                data["conversations"] = holder
            else:
                data = holder
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            weakref.finalize(holder, lambda: live.__setitem__(0, live[0] - 1))
        calls[0] += 1
        return data

    monkeypatch.setattr(exports, "load_json", load)
    return calls, peak


@pytest.mark.parametrize("clash", [False, True])
@pytest.mark.parametrize("kind", ["claude", "grok"])
def test_listing_and_reading_decode_each_member_a_bounded_number_of_times(
    kind: str, clash: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    members: dict[str, Any] = {}
    for i in range(9):
        # Native ids interleave across members (or all clash on one id).
        batch = [_conv(kind, "same" if clash else f"chat{j}-{i}", f"{ANSWERS[j]} Part {i}.")
                 for j in range(4)]
        members[f"period-{i}/{FILES[kind]}"] = _payload(kind, batch)
    adapter, snap = _frozen(tmp_path, kind, members)
    clear_listing_cache()
    manifests, searches = [0], [0]
    real_manifest, real_members = snapshot_pkg.read_manifest, adapter.export_members

    def read_manifest(*args: Any, **kwargs: Any) -> Any:
        manifests[0] += 1
        return real_manifest(*args, **kwargs)

    def export_members(*args: Any, **kwargs: Any) -> Any:
        searches[0] += 1
        return real_members(*args, **kwargs)

    monkeypatch.setattr(snapshot_pkg, "read_manifest", read_manifest)
    monkeypatch.setattr(adapter, "export_members", export_members)
    calls, peak = _counted(monkeypatch)
    manifest = adapter.manifest(snap)
    order = [r.locator.partition("#")[0] for r in manifest.chats]
    assert order == [rel for rel in members for _ in range(4)]  # member by member
    for ref in manifest.chats:
        records = list(adapter.read_chat(snap, ref))
        assert records[0]["text"] == QUESTION and records[-1]["text"].endswith(".")
    gc.collect()
    assert len(manifest.chats) == 36
    assert calls[0] <= (3 if clash else 2) * len(members)
    assert peak[0] <= exports.MEMBER_CACHE_SIZE + 1
    assert (manifests[0], searches[0]) == (1, 1)  # one manifest parse, one member search


def test_noncontiguous_reads_decode_at_most_once_per_chat_never_per_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_chat = _claude("long", ANSWERS[0])
    long_chat["chat_messages"] *= 40  # 120 records (question, thought, answer) in one chat
    members = {f"p{i}/conversations.json": [_claude(f"c{i}-{j}", ANSWERS[j]) for j in range(3)]
               for i in range(5)}
    members["p0/conversations.json"].append(long_chat)
    adapter, snap = _frozen(tmp_path, "claude", members)
    refs = list(adapter.manifest(snap).chats)
    calls, peak = _counted(monkeypatch)
    random.Random(7).shuffle(refs)
    for ref in refs:
        list(adapter.read_chat(snap, ref))
    assert calls[0] <= len(refs) and peak[0] <= exports.MEMBER_CACHE_SIZE + 1
    before = calls[0]
    (long_ref,) = [r for r in refs if r.native_id == "long"]
    adapter.__dict__.pop("_rel_cache", None)
    assert len(list(adapter.read_chat(snap, long_ref))) == 120
    assert calls[0] == before + 1


def test_a_ref_never_resolves_outside_its_member(tmp_path: Path) -> None:
    adapter, snap = _frozen(tmp_path, "claude", {"conversations.json": [_claude("c", ANSWERS[0])]})
    (ref,) = adapter.manifest(snap).chats
    for locator in ("conversations.json#/1", "conversations.json#/-1", "conversations.json#",
                    "elsewhere.json#/0", "conversations.json#/x"):
        bad = NativeChatRef(ref.store_id, ref.snapshot_id, "c", locator)
        with pytest.raises((ValueError, OSError)):
            list(adapter.read_chat(snap, bad))


# -- real CLI: import, plan-run, workers and an incremental refresh ---------------------
def _cli(tmp_path: Path) -> Cli:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    return Cli(tmp_path / "state", config)


def _worker_texts(cli: Cli, run_id: str) -> tuple[list[str], str]:
    quotable: list[str] = []
    bodies: list[str] = []
    while lease := cli("work", "claim", "--worker", "groups", "--run", run_id)["lease"]:
        bodies.append(lease["messages"][1]["content"])
        for unit in parse_data_block(bodies[-1])["units"]:
            quotable.extend(t["text"] for t in unit["turns"] if t.get("quotable", True))
    return quotable, "\n".join(bodies)


@pytest.mark.parametrize(("kind", "layout"), [("claude", "numbered"), ("grok", "numbered"),
                                              ("claude", "folders"), ("grok", "parts")])
def test_cli_split_archives_register_their_provider_and_reach_workers_whole(
    kind: str, layout: str, tmp_path: Path,
) -> None:
    rels = _layout(kind, layout)
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        if kind == "claude":
            zf.writestr("users.json", "[]")
        zf.writestr(rels[0], '[{"unfinished": true')  # one damaged member
        for j, rel in enumerate(rels[1:], 1):
            zf.writestr(rel, json.dumps(_payload(kind, [_conv(kind, "shared", ANSWERS[j])])))
    cli = _cli(tmp_path)
    assert cli("import-export", str(archive))["provider"] == kind
    (tmp_path / "logs").mkdir()
    plan = cli("plan-run", "--root", str(tmp_path / "logs"))
    assert plan["accounting"]["chats_total"] == 3
    assert plan["accounting"]["chat_states"].get("UNPARSEABLE") == 1
    quotable, body = _worker_texts(cli, plan["plan_id"])
    assert ANSWERS[1] in quotable and ANSWERS[2] in quotable
    assert "HIDDEN_GROUP_CANARY" not in body


@pytest.mark.parametrize("kind", ["chatgpt", "claude", "grok"])
@pytest.mark.parametrize("zipped", [False, True])
def test_renamed_file_keeps_one_store_id_from_registration_to_planning(
    tmp_path: Path, kind: str, zipped: bool,
) -> None:
    payload = json.dumps(_payload(kind, [_conv(kind, "c-1", ANSWERS[0])]))
    source = tmp_path / ("export.zip" if zipped else "personal-notes.json")
    if zipped:
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("personal-notes.json", payload)
    else:
        source.write_text(payload, encoding="utf-8")
    cli = _cli(tmp_path)
    info = cli("import-export", str(source))
    assert info["provider"] == kind and info["adapter_id"] == f"{kind}_export"
    again = cli("import-export", str(source))
    assert again["already_registered"] and again["store_id"] == info["store_id"]
    (tmp_path / "logs").mkdir()
    plan = cli("plan-run", "--root", str(tmp_path / "logs"))
    assert plan["accounting"]["chats_total"] == 1
    assert [s["store_id"] for s in plan["ingest"]["stores"]] == [info["store_id"]]
    quoted, _ = _worker_texts(cli, plan["plan_id"])
    assert ANSWERS[0] in quoted


def test_cli_incremental_refresh_adds_only_the_new_members_conversations(
    tmp_path: Path,
) -> None:
    cli = _cli(tmp_path)
    home = tmp_path / "home"
    folder = home / "Downloads" / "claude-export"
    (folder / "2024").mkdir(parents=True)
    (folder / "users.json").write_text("[]", encoding="utf-8")
    first, second = _claude("c-a", ANSWERS[0]), _claude("c-b", ANSWERS[1])
    (folder / "2024" / "conversations.json").write_text(json.dumps([first, second]))
    cli("plan-run", "--root", str(home))
    boot = cli("run", "--incremental")
    assert (boot["status"], boot["added"]) == ("AWAITING_WORKERS", 2)
    board = sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")
    with contextlib.closing(board) as conn, conn:  # settle as if workers had finished it
        for table in ("segment_ledger", "chat_ledger"):
            conn.execute(f"UPDATE {table} SET state = 'EXCLUDED_USER' WHERE run_id = ? "
                         "AND state IN ('PENDING', 'LEASED', 'RETRY_PENDING')",
                         (boot["run_id"],))
    assert cli("run", "--incremental")["cursor_committed"] is True
    newer = [json.loads(json.dumps(first)), _claude("c-c", ANSWERS[2]), _claude(None, ANSWERS[3])]
    (folder / "2025").mkdir()
    (folder / "2025" / "conversations.json").write_text(json.dumps(newer))
    out = cli("run", "--incremental")
    assert (out["status"], out["added"], out["changed"], out["removed"]) == (
        "AWAITING_WORKERS", 2, 0, 0)
    quotable, _body = _worker_texts(cli, out["run_id"])
    assert ANSWERS[2] in quotable and ANSWERS[3] in quotable
    assert ANSWERS[0] not in quotable and ANSWERS[1] not in quotable
