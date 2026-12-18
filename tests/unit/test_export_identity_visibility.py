"""Grok and Claude web exports: conversation identity and declared message visibility.

Synthetic archives only. Inside one export, two different conversations claiming the
same provider id both survive (``<id>@<sha12>``), exact copies collapse to one identity,
a conversation without an id is identified by its content (``anon-<sha16>``), and
conversations with unique ids keep their ids and locators. A whole message that declares
itself hidden or private reasoning stays one non-quotable record (a hidden human message
is never typed input), a thought body stored beside a visible answer never hides that
answer, and a structured Grok message is decoded block by block instead of printed.
"""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.sources._exports import export_identities
from aitopsy.sources._util import canonical, sha256_hex
from aitopsy.sources.claude_export import ClaudeExportAdapter
from aitopsy.sources.grok_export import GrokExportAdapter

ANSWER = ("Set the cache pool timeout in src/cache.py to 30 seconds before retrying "
          "failed requests during staging deployments.")
OTHER = ANSWER.replace("30", "45")
QUESTION = "How long should src/cache.py wait before retrying a failed request?"
FLAGS = ({"hidden": True}, {"channel": "analysis"}, {"visibility": "internal"},
         {"type": "thinking"}, {"isThinking": True}, {"visible": False})


def _grok_conv(cid: Any, answer: str = ANSWER) -> dict[str, Any]:
    conv: dict[str, Any] = {"title": "Cache settings"}
    if cid is not None:
        conv["id"] = cid
    return {"conversation": conv, "responses": [
        {"response": {"_id": "q1", "message": QUESTION, "sender": "human",
                      "create_time": "2026-03-10T11:00:00Z"}},
        {"response": {"_id": "a1", "message": answer, "sender": "assistant",
                      "create_time": "2026-03-10T11:01:00Z", "parent_response_id": "q1"}},
    ]}


def _claude_conv(cid: Any, answer: str = ANSWER) -> dict[str, Any]:
    conv: dict[str, Any] = {"name": "Cache settings", "chat_messages": [
        {"uuid": "m1", "sender": "human", "text": QUESTION,
         "created_at": "2026-03-10T11:00:00Z"},
        {"uuid": "m2", "sender": "assistant", "text": answer,
         "created_at": "2026-03-10T11:01:00Z"},
    ]}
    if cid is not None:
        conv["uuid"] = cid
    return conv


def _adapter(kind: str, tmp_path: Path, convs: list[Any]) -> tuple[Any, Snapshot]:
    root = tmp_path / f"snap-{len(list(tmp_path.glob('snap-*')))}"
    root.mkdir()
    if kind == "grok":
        adapter: Any = GrokExportAdapter()
        name, data = "prod-grok-backend.json", {"conversations": convs}
    else:
        adapter, name, data = ClaudeExportAdapter(), "conversations.json", convs
    path = root / name
    path.write_text(json.dumps(data), encoding="utf-8")
    adapter.files = lambda _snap: [(name, path)]
    snap = Snapshot(root.name, "st", SnapshotMethod.FILE_COPY, str(root), "d", 1, "now")
    return adapter, snap


def _conv(kind: str, cid: Any, answer: str = ANSWER) -> dict[str, Any]:
    return _grok_conv(cid, answer) if kind == "grok" else _claude_conv(cid, answer)


def _texts(adapter: Any, snap: Snapshot) -> dict[str, list[str]]:
    return {ref.native_id: [r["text"] for r in adapter.read_chat(snap, ref)]
            for ref in adapter.manifest(snap).chats}


# -- identity ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_reused_id_keeps_both_different_conversations(kind: str, tmp_path: Path) -> None:
    first, second = _conv(kind, "c-1"), _conv(kind, "c-1", OTHER)
    adapter, snap = _adapter(kind, tmp_path, [first, second])
    chats = adapter.manifest(snap).chats
    digests = [sha256_hex(canonical(c))[:12] for c in (first, second)]
    assert {r.native_id for r in chats} == {f"c-1@{d}" for d in digests}
    texts = _texts(adapter, snap)
    assert sorted(t[-1] for t in texts.values()) == sorted([ANSWER, OTHER])
    # Deterministic and independent of archive order.
    adapter2, snap2 = _adapter(kind, tmp_path, [second, first])
    assert {r.native_id for r in adapter2.manifest(snap2).chats} == {r.native_id for r in chats}


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_exact_copies_collapse_and_unique_ids_are_unchanged(kind: str, tmp_path: Path) -> None:
    copy_a, copy_b, other = _conv(kind, "c-1"), _conv(kind, "c-1"), _conv(kind, "c-2", OTHER)
    adapter, snap = _adapter(kind, tmp_path, [copy_a, other, copy_b])
    chats = adapter.manifest(snap).chats
    assert [r.native_id for r in chats] == ["c-1", "c-2"]
    pointer = "/conversations/0" if kind == "grok" else "/0"
    assert chats[0].locator.endswith(f"#{pointer}")  # the first copy, as before


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_three_claimants_keep_two_distinct_conversations(kind: str, tmp_path: Path) -> None:
    convs = [_conv(kind, "c-1"), _conv(kind, "c-1", OTHER), _conv(kind, "c-1")]
    adapter, snap = _adapter(kind, tmp_path, convs)
    assert sorted(t[-1] for t in _texts(adapter, snap).values()) == sorted([ANSWER, OTHER])


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_missing_ids_use_content_identity(kind: str, tmp_path: Path) -> None:
    first, second, again = _conv(kind, None), _conv(kind, None, OTHER), _conv(kind, None)
    adapter, snap = _adapter(kind, tmp_path, [first, second, again])
    natives = [r.native_id for r in adapter.manifest(snap).chats]
    expected = {f"anon-{sha256_hex(canonical(c))[:16]}" for c in (first, second)}
    assert set(natives) == expected and len(natives) == 2  # the exact copy counts once
    # A declared id that happens to equal an anonymous one never merges them.
    squatter = _conv(kind, f"anon-{sha256_hex(canonical(first))[:16]}", OTHER + " Later.")
    adapter, snap = _adapter(kind, tmp_path, [first, squatter])
    assert len(adapter.manifest(snap).chats) == 2


def test_export_identities_digests_only_what_it_needs() -> None:
    convs = [{"n": i} for i in range(6)]
    seen: list[int] = []

    def fetch(i: int) -> Any:
        seen.append(i)
        return convs[i]

    ids = export_identities([(0, "a"), (1, "b"), (2, None), (3, "c"), (4, "c"), (5, "d")], fetch)
    assert sorted(set(seen)) == [2, 3, 4]  # missing id and the clashing pair only
    assert ids[0] == "a" and ids[1] == "b" and ids[5] == "d"
    assert ids[2].startswith("anon-") and ids[3] != ids[4]
    assert ids[3].startswith("c@") and ids[4].startswith("c@")


def test_export_identities_separate_adversarial_suffix_collisions() -> None:
    convs = [{"n": 0}, {"n": 1}, {"n": 2}]
    digest = sha256_hex(canonical(convs[0]))[:12]
    ids = export_identities([(0, "x"), (1, "x"), (2, f"x@{digest}")], convs.__getitem__)
    assert len(set(ids.values())) == 3


# -- declared visibility ----------------------------------------------------------------
@pytest.mark.parametrize("kind", ["grok", "claude"])
@pytest.mark.parametrize("flag", FLAGS)
def test_hidden_message_stays_one_private_record(
    kind: str, flag: dict[str, Any], tmp_path: Path,
) -> None:
    conv = _conv(kind, "c-1")
    secret = "PRIVATE_EXPORT_CANARY never reaches a reader."
    if kind == "grok":
        conv["responses"].append({"response": {"_id": "h1", "message": secret,
                                               "sender": "assistant", **flag}})
    else:
        conv["chat_messages"].append({"uuid": "h1", "text": secret, "sender": "assistant",
                                      **flag})
    adapter, snap = _adapter(kind, tmp_path, [conv])
    (ref,) = adapter.manifest(snap).chats
    recs = list(adapter.read_chat(snap, ref))
    assert [r["text"] for r in recs[:2]] == [QUESTION, ANSWER]
    assert all(r["kind"] == "text" and "hidden" not in r["meta"] for r in recs[:2])
    (hidden,) = recs[2:]
    assert hidden["text"] == secret and hidden["meta"]["hidden"] is True
    reasoning = any(k in flag for k in ("channel", "type", "isThinking"))
    assert hidden["kind"] == ("thinking" if reasoning else "meta")
    pointer = "/conversations/0/responses/2" if kind == "grok" else "/0/chat_messages/2"
    assert hidden["locator"].endswith(f"#{pointer}")  # one record, its own locator


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_hidden_human_message_is_never_typed(kind: str, tmp_path: Path) -> None:
    conv = _conv(kind, "c-1")
    if kind == "grok":
        conv["responses"][0]["response"]["hidden"] = True
    else:
        conv["chat_messages"][0]["visibility"] = "private"
        conv["chat_messages"][0]["attachments"] = [
            {"file_name": "notes.txt", "extracted_content": "HIDDEN_ATTACHMENT_CANARY"}]
    adapter, snap = _adapter(kind, tmp_path, [conv])
    (ref,) = adapter.manifest(snap).chats
    recs = list(adapter.read_chat(snap, ref))
    for rec in recs[:-1]:  # the question (and its attachment) stay hidden context
        assert (rec["author"], rec["kind"], rec["meta"]["hidden"]) == (
            "harness_injected", "meta", True)
    assert recs[-1]["text"] == ANSWER and recs[-1]["kind"] == "text"


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_visible_words_and_sibling_thoughts_never_hide_a_message(
    kind: str, tmp_path: Path,
) -> None:
    prose = "The analysis is private: keep the hidden channel internal and visible later."
    conv = _conv(kind, "c-1", prose)
    target = conv["responses"][1]["response"] if kind == "grok" else conv["chat_messages"][1]
    target.update({"thinking": "SIBLING_THOUGHT_CANARY", "channel": "final",
                   "visibility": "public", "hidden": False})
    adapter, snap = _adapter(kind, tmp_path, [conv])
    (ref,) = adapter.manifest(snap).chats
    answer = list(adapter.read_chat(snap, ref))[-1]
    assert (answer["text"], answer["kind"], answer["author"]) == (prose, "text", "assistant")
    assert "hidden" not in answer["meta"]


def test_structured_grok_message_is_decoded_by_block(tmp_path: Path) -> None:
    conv = _grok_conv("c-1")
    conv["responses"].append({"response": {
        "_id": "s1", "sender": "assistant", "create_time": "2026-03-10T11:02:00Z",
        "message": [{"type": "thinking", "text": "THOUGHT_BLOCK_CANARY"},
                    {"type": "text", "text": OTHER},
                    {"type": "tool_use", "name": "search",
                     "input": {"query": "TOOL_INPUT_CANARY"}},
                    {"type": "card", "payload": {"x": "UNTYPED_CANARY"}},
                    ["NESTED_CANARY"], 7]}})
    conv["responses"].append({"response": {
        "_id": "s2", "sender": "assistant", "create_time": "2026-03-10T11:03:00Z",
        "message": [{"type": "text", "text": "Single visible block."}]}})
    conv["responses"].append({"response": {
        "_id": "s3", "sender": "assistant", "create_time": "2026-03-10T11:04:00Z",
        "message": {"opaque": {"nested": "UNRESOLVED_CANARY"}}}})
    adapter, snap = _adapter("grok", tmp_path, [conv])
    (ref,) = adapter.manifest(snap).chats
    recs = list(adapter.read_chat(snap, ref))
    shape = [(r["locator"].split("#", 1)[1], r["author"], r["kind"]) for r in recs[2:]]
    base = "/conversations/0/responses"
    assert shape == [
        (f"{base}/2/message/0", "assistant", "thinking"),
        (f"{base}/2/message/1", "assistant", "text"),
        (f"{base}/2/message/2", "tool_call", "tool_io"),
        (f"{base}/3", "assistant", "text"),
        (f"{base}/4", "system", "meta"),
    ]
    assert recs[3]["text"] == OTHER and recs[5]["text"] == "Single visible block."
    assert recs[6]["text"] == "" and recs[6]["meta"]["unknown_block"] is True
    visible = [r["text"] for r in recs if r["kind"] == "text"]
    assert not any("CANARY" in t or "{'" in t for t in visible)


@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_stable_exports_keep_records(kind: str, tmp_path: Path) -> None:
    conv = _conv(kind, "c-1")
    adapter, snap = _adapter(kind, tmp_path, [conv])
    (ref,) = adapter.manifest(snap).chats
    first = list(adapter.read_chat(snap, ref))
    digest = adapter.chat_digest(snap, ref)
    adapter, snap = _adapter(kind, tmp_path, [copy.deepcopy(conv)])
    (ref2,) = adapter.manifest(snap).chats
    pointer = "/conversations/0" if kind == "grok" else "/0"
    assert ref.native_id == ref2.native_id == "c-1"
    assert ref.locator.endswith(f"#{pointer}") and ref2.locator == ref.locator
    assert adapter.chat_digest(snap, ref2) == digest
    assert [(r["text"], r["kind"], r["author"]) for r in first] == [
        (QUESTION, "text", "human_typed"), (ANSWER, "text", "assistant")]
    assert all("hidden" not in r["meta"] for r in first)


# -- real CLI: plan-run and a private pull worker ---------------------------------------
@pytest.mark.parametrize("kind", ["grok", "claude"])
def test_exports_reach_the_worker_whole_and_without_private_material(
    kind: str, tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    first, second = _conv(kind, "c-1"), _conv(kind, "c-1", OTHER)
    for i, flag in enumerate(FLAGS):
        secret = f"PRIVATE_EXPORT_CANARY_{i} stays out of every worker."
        if kind == "grok":
            first["responses"].append({"response": {"_id": f"h{i}", "message": secret,
                                                    "sender": "assistant", **flag}})
        else:
            first["chat_messages"].append({"uuid": f"h{i}", "text": secret,
                                           "sender": "assistant", **flag})
    name = "prod-grok-backend.json" if kind == "grok" else "conversations.json"
    data = {"conversations": [first, second]} if kind == "grok" else [first, second]
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(name, json.dumps(data))
    cli("import-export", str(archive))
    (tmp_path / "logs").mkdir()
    plan = cli("plan-run", "--root", str(tmp_path / "logs"))
    assert plan["accounting"]["chats_total"] == 2
    bodies = []
    for _ in range(4):
        lease = cli("work", "claim", "--worker", "web", "--run", plan["plan_id"])["lease"]
        if not lease:
            break
        bodies.append(lease["messages"][1]["content"])
    body = "\n".join(bodies)
    assert "PRIVATE_EXPORT_CANARY" not in body
    quotable = [t["text"] for b in bodies for u in parse_data_block(b)["units"]
                for t in u["turns"] if t.get("quotable", True)]
    assert ANSWER in quotable and OTHER in quotable
