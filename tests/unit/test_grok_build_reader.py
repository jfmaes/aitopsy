"""Grok Build reader: shapes, visibility, typed tools, companions and snapshot revisions.

Synthetic sessions only (see :mod:`native_session_fixtures`): the adapter is driven
through discovery, fingerprinting, its composite snapshot, the manifest and
``read_chat``/``changes``, exactly as ingest and incremental runs call it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from native_session_fixtures import (
    COMPANION,
    FACT,
    REPLY,
    SECRET,
    frozen_bytes,
    grok_rows,
    grok_session,
    roots,
    watching,
)

from aitopsy.adapters.conformance import verify_adapter
from aitopsy.config import config_from_mapping
from aitopsy.discovery import override_roots, scan
from aitopsy.domain.source import StoreStatus
from aitopsy.sources import _session_snapshot as css
from aitopsy.sources.grok_build import GrokBuildAdapter

SID = "5f0d6c1e-8a51-4c43-9b8e-0c1d2e3f4a5b"
OTHER = "7a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


def _snapshot(home: Path, work: Path, adapter: GrokBuildAdapter | None = None) -> tuple[
        GrokBuildAdapter, Any]:
    adapter = adapter or GrokBuildAdapter()
    (cand,) = list(adapter.discover(roots(home)))
    assert cand.status is StoreStatus.READY
    assert adapter.fingerprint(cand).schema_version == "grok-chat-history-v1"
    return adapter, adapter.take_snapshot(adapter.snapshot_spec(cand, str(work)))


def _records(adapter: GrokBuildAdapter, snap: Any, native: str | None = None
             ) -> list[dict[str, Any]]:
    chats = adapter.manifest(snap).chats
    ref = next(c for c in chats if native is None or c.native_id == native)
    rows = list(adapter.read_chat(snap, ref))
    assert [r["seq"] for r in rows] == list(range(len(rows)))
    return rows


def _by_locator(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["locator"].split("#", 1)[1]: r for r in rows}


def test_roles_visibility_and_tool_boundaries(tmp_path: Path) -> None:
    rows = [
        *grok_rows(),
        {"type": "tool_result", "tool_call_id": "call_b2", "content": "boom", "is_error": True,
         "exit_code": True},
        {"type": "assistant", "content": [{"type": "thinking", "thinking": SECRET},
                                          {"type": "text", "text": "Retry window updated."}]},
        {"type": "user", "content": [{"type": "text", "text": "Also keep the log level."},
                                     {"type": "reasoning", "text": SECRET},
                                     {"type": "context_blob", "content": SECRET}]},
        {"type": "assistant", "hidden": True, "content": SECRET,
         "tool_calls": [{"name": "bash", "id": "call_h", "arguments": {"command": SECRET}}]},
        {"type": "tool_result", "tool_call_id": "call_h", "content": "hidden call output"},
        {"type": "user", "content": "Plain string prompt for src/app.py."},
    ]
    grok_session(tmp_path / "home", "billing", SID, rows, workspace=tmp_path / "repo")
    adapter, snap = _snapshot(tmp_path / "home", tmp_path / "snaps")
    by = _by_locator(_records(adapter, snap))
    kinds = {loc: (r["author"], r["kind"]) for loc, r in by.items()}
    assert kinds["L1"] == ("system", "meta")
    assert kinds["L2"] == ("human_typed", "text") and by["L2"]["text"] == FACT
    assert by["L2"]["meta"]["author_unverified"] is True  # typed input is never asserted
    assert kinds["L3"] == ("assistant", "thinking") and by["L3"]["meta"]["hidden"] is True
    assert kinds["L4"] == ("assistant", "text") and by["L4"]["text"] == REPLY
    call = by["L4/tool_calls/0"]
    assert (call["author"], call["kind"]) == ("tool_call", "tool_io")
    assert call["meta"]["tool_call_id"] == "call_a1" and call["meta"]["tool"] == "edit_file"
    assert call["meta"]["path"] == "src/billing/export.py" and SECRET not in call["meta"].values()
    result = by["L5"]
    assert (result["author"], result["meta"]["tool_call_id"]) == ("tool_result", "call_a1")
    assert result["meta"]["tool"] == "edit_file" and "exit_code" not in result["meta"]
    assert "is_error" not in result["meta"]  # no invented success
    failed = by["L6"]
    assert failed["meta"]["is_error"] is True and "exit_code" not in failed["meta"]  # bool != code
    assert by["L7/content/0"]["kind"] == "thinking"
    assert by["L7/content/1"]["text"] == "Retry window updated."
    assert by["L8"]["text"] == "Also keep the log level."  # private/unknown blocks excluded
    hidden = [r for loc, r in by.items() if loc.startswith("L9")]
    assert hidden and all(r["kind"] in ("meta", "thinking") and r["meta"]["hidden"]
                          for r in hidden)
    assert "tool" not in by["L10"]["meta"]  # a hidden call lends nothing to its result
    assert by["L11"]["text"] == "Plain string prompt for src/app.py."
    visible = [r["text"] for r in by.values() if r["kind"] == "text"]
    assert not any(SECRET in t for t in visible)


def test_companions_keep_only_allowed_values_and_never_lose_a_chat(tmp_path: Path) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    grok_session(home, "g1", SID, grok_rows(), workspace=repo, summary={
        "created_at": "2026-03-19T13:03:00Z", "updated_at": "2026-03-19T13:07:00Z",
        "summary": COMPANION, "title": COMPANION})
    grok_session(home, "g1", OTHER, grok_rows())  # no companions at all
    bad = grok_session(home, "g2", SID, grok_rows(), context={
        "version": 1, "working_directory": "relative/path", "prompt": COMPANION})
    (bad / "summary.json").write_text("{not json", encoding="utf-8")
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    members = [rel for rel, _p in adapter.files(snap)]
    assert sorted(members) == sorted([
        css.DERIVED_REL, f"g1/{SID}/chat_history.jsonl", f"g1/{OTHER}/chat_history.jsonl",
        f"g2/{SID}/chat_history.jsonl"])  # no companion, settings or telemetry is frozen
    assert COMPANION.encode() not in frozen_bytes(snap)  # prompts and summaries never kept
    doc = json.loads(adapter.frozen_path(snap, css.DERIVED_REL).read_text("utf-8"))
    assert doc["sessions"][f"g1/{SID}"] == {
        "context_version": 1, "created_at": "2026-03-19T13:03:00Z", "prompt_context": "ok",
        "summary": "ok", "updated_at": "2026-03-19T13:07:00Z", "workspace": str(repo)}
    assert doc["sessions"][f"g1/{OTHER}"] == {"prompt_context": "missing",
                                               "summary": "missing"}
    assert doc["sessions"][f"g2/{SID}"] == {"context_version": 1,
                                             "prompt_context": "invalid_workspace",
                                             "summary": "invalid_json"}
    chats = {c.native_id for c in adapter.manifest(snap).chats}
    assert chats == {f"g1/{SID}", f"g1/{OTHER}", f"g2/{SID}"}  # duplicates stay separate
    first = _records(adapter, snap, f"g1/{SID}")
    assert {r["meta"].get("cwd") for r in first} == {str(repo)}
    assert {r["meta"]["session_created_at"] for r in first} == {"2026-03-19T13:03:00Z"}
    assert all(r["ts"] is None for r in first)  # session times are never message times
    assert not any("cwd" in r["meta"] for r in _records(adapter, snap, f"g1/{OTHER}"))
    assert not any("cwd" in r["meta"] for r in _records(adapter, snap, f"g2/{SID}"))


def test_linked_companions_and_logs_are_refused_and_accounted(
        tmp_path: Path, require_symlinks: None) -> None:
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "context.json").write_text(json.dumps(
        {"version": 1, "working_directory": str(tmp_path / "elsewhere")}), encoding="utf-8")
    folder = grok_session(home, "g", SID, grok_rows())
    (folder / "prompt_context.json").symlink_to(outside / "context.json")
    linked = home / ".grok" / "sessions" / "g" / OTHER
    linked.mkdir(parents=True)
    (linked / "chat_history.jsonl").symlink_to(folder / "chat_history.jsonl")
    (home / ".grok" / "sessions" / "elsewhere").symlink_to(outside)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    manifest = adapter.manifest(snap)
    assert [c.native_id for c in manifest.chats] == [f"g/{SID}"]
    assert sorted(manifest.unreadable) == sorted([
        "elsewhere: link_not_followed", f"g/{OTHER}/chat_history.jsonl: link_not_followed"])
    doc = json.loads(adapter.frozen_path(snap, css.DERIVED_REL).read_text("utf-8"))
    assert doc["sessions"][f"g/{SID}"]["prompt_context"] == "link_not_followed"
    assert not any("cwd" in r["meta"] for r in _records(adapter, snap))


def test_telemetry_and_unrelated_files_are_never_opened(tmp_path: Path) -> None:
    home = tmp_path / "home"
    folder = grok_session(home, "g", SID, grok_rows(), workspace=tmp_path / "repo")
    events = folder / "events.jsonl"
    events.write_text("".join(json.dumps({"type": "text_delta", "text": SECRET}) + "\n"
                              for _ in range(200)), encoding="utf-8")
    other = folder / "ignored.jsonl"
    other.write_text(json.dumps({"type": "user", "content": SECRET}) + "\n", encoding="utf-8")
    nested = folder / "attachments"
    nested.mkdir()
    (nested / "chat_history.jsonl").write_text(json.dumps({"type": "user"}) + "\n")
    misplaced = home / ".grok" / "sessions" / "g" / "chat_history.jsonl"
    misplaced.write_text(json.dumps({"type": "user", "content": SECRET}) + "\n")
    with watching(events, other, nested, misplaced) as seen:
        adapter, snap = _snapshot(home, tmp_path / "snaps")
        records = _records(adapter, snap)
    assert (seen["opens"], seen["lists"]) == ([], [])
    assert sorted(rel for rel, _p in adapter.files(snap)) == sorted(
        [css.DERIVED_REL, f"g/{SID}/chat_history.jsonl"])
    assert any(r["text"] == FACT for r in records)


def test_untyped_and_unknown_lines_are_conservative_and_accounted(tmp_path: Path) -> None:
    rows = [
        {"role": "user", "content": "Role-only prompt about src/app.py."},
        {"tool_call_id": "c9", "content": "result without a type"},
        {"tool_calls": [{"name": "grep", "id": "c9", "arguments": "{}"}], "content": ""},
        {"summary": SECRET},
        {"content": SECRET},
        {"type": "checkpoint", "content": SECRET},
        {"type": "user", "content": 42},
        "not an object",
    ]
    grok_session(tmp_path / "home", "g", SID, rows)
    adapter, snap = _snapshot(tmp_path / "home", tmp_path / "snaps")
    by = _by_locator(_records(adapter, snap))
    assert by["L1"]["author"] == "human_pasted" and by["L1"]["meta"]["role_guess"] is True
    assert "author_unverified" not in by["L1"]["meta"]
    assert by["L2"]["author"] == "tool_result" and by["L2"]["meta"]["tool_call_id"] == "c9"
    assert by["L3/tool_calls/0"]["author"] == "tool_call"
    assert by["L4"]["kind"] == "thinking"
    for loc in ("L5", "L6", "L7", "L8"):  # unknown shapes: accounted, never text
        assert by[loc]["meta"]["unparseable"] is True and by[loc]["text"] == ""


def test_delegated_and_agent_sessions_never_speak_for_the_user(tmp_path: Path) -> None:
    home = tmp_path / "home"
    grok_session(home, "g", SID, grok_rows())
    grok_session(home, "g", OTHER, grok_rows("Act on the delegated task now."),
                 summary={"created_at": "2026-03-01T10:00:00Z", "parent_session_id": SID,
                          "agent_id": "worker"})
    third = "0b1c2d3e-4f5a-4b6c-8d7e-8f9a0b1c2d3e"
    grok_session(home, "g", third, grok_rows("Prompt from an agent session."),
                 summary={"updated_at": "2026-03-01T10:00:00Z", "agent_id": "builder"})
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    users = {native: next(r for r in _records(adapter, snap, native) if r["role"] == "user")
             for native in (f"g/{SID}", f"g/{OTHER}", f"g/{third}")}
    assert users[f"g/{SID}"]["author"] == "human_typed"
    delegated = users[f"g/{OTHER}"]
    assert delegated["author"] == "peer_agent" and delegated["meta"]["is_sidechain"] is True
    assert delegated["meta"]["parent_session_id"] == f"g/{SID}"  # resolved to the parent chat
    assert users[f"g/{third}"]["author"] == "human_pasted"
    assert users[f"g/{third}"]["meta"]["agent_session"] is True


def test_ids_are_exact_and_case_aware(tmp_path: Path) -> None:
    home = tmp_path / "home"
    lower = "abcdef01-2345-4678-9abc-def012345678"
    grok_session(home, "proj", lower, grok_rows())
    upper_dir = home / ".grok" / "sessions" / "proj" / lower.upper()
    try:
        upper_dir.mkdir()
    except FileExistsError:
        pytest.skip("case-insensitive filesystem")
    grok_session(home, "proj", lower.upper(), grok_rows("A different session entirely."))
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    ids = [c.native_id for c in adapter.manifest(snap).chats]
    assert sorted(ids) == sorted([f"proj/{lower}", f"proj/{lower.upper()}"])
    assert len({adapter.conv_id(c) for c in adapter.manifest(snap).chats}) == 2
    _fresh, again = _snapshot(home, tmp_path / "snaps")
    assert again.snapshot_id == snap.snapshot_id  # same bytes, same revision
    assert [c.native_id for c in _fresh.manifest(again).chats] == ids


def test_metadata_changes_are_new_revisions_and_closed_snapshots_never_move(
        tmp_path: Path) -> None:
    home = tmp_path / "home"
    folder = grok_session(home, "g", SID, grok_rows(), workspace=tmp_path / "one")
    adapter, first = _snapshot(home, tmp_path / "snaps")
    base = adapter.changes(first, None)
    assert [r.native_id for r in base.added] == [f"g/{SID}"]
    _a, same = _snapshot(home, tmp_path / "snaps")
    assert same.snapshot_id == first.snapshot_id
    assert adapter.changes(same, base.next_cursor).is_empty
    (folder / "prompt_context.json").write_text(json.dumps(
        {"version": 1, "working_directory": str(tmp_path / "two")}), encoding="utf-8")
    _b, moved = _snapshot(home, tmp_path / "snaps")
    assert moved.snapshot_id != first.snapshot_id  # metadata is part of the revision
    delta = adapter.changes(moved, base.next_cursor)
    assert [r.native_id for r in delta.changed] == [f"g/{SID}"]
    assert {r["meta"]["cwd"] for r in _records(adapter, first)} == {str(tmp_path / "one")}
    assert {r["meta"]["cwd"] for r in _records(adapter, moved)} == {str(tmp_path / "two")}
    with (folder / "chat_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "user", "content": "One more typed request."}) + "\n")
    _c, edited = _snapshot(home, tmp_path / "snaps")
    assert adapter.changes(edited, delta.next_cursor).changed
    assert _records(adapter, edited)[-1]["text"] == "One more typed request."
    assert len(_records(adapter, moved)) == len(_records(adapter, edited)) - 1


def test_exclusions_and_restricted_terms_hold_before_any_listing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    grok_session(home, "app", SID, grok_rows())
    restricted = grok_session(home, "acmeclient-portal", OTHER, grok_rows()).parent
    excluded = grok_session(home, "app", "private-notes", grok_rows()).parent
    config = config_from_mapping({"privacy": {"restricted_terms": ["acmeclient"]},
                                  "sources": {"exclude": ["*/private-notes"]}})
    adapter = GrokBuildAdapter()
    scope = override_roots(config.sources, [home])  # how probe and plan-run carry excludes
    with watching(restricted, excluded / "private-notes") as seen:
        report = scan(scope, [adapter], config=config)
        (cand,) = report.by_status(StoreStatus.READY)
        snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
        manifest = adapter.manifest(snap)
    assert (seen["opens"], seen["lists"]) == ([], [])
    assert [c.native_id for c in manifest.chats] == [f"app/{SID}"]
    assert "acmeclient" not in json.dumps([manifest.unreadable, report.to_dict()]).lower()


def test_unknown_log_schema_is_detected_unsupported_with_a_reason(tmp_path: Path) -> None:
    home = tmp_path / "home"
    grok_session(home, "g", SID, [{"event": "token", "delta": "x"}] * 3)
    adapter = GrokBuildAdapter()
    (cand,) = list(adapter.discover(roots(home)))
    match = adapter.fingerprint(cand)
    assert not match.supported and match.schema_version is None
    assert match.diagnostics == ("unrecognized record keys: ['delta', 'event']",)
    empty = tmp_path / "empty"
    grok_session(empty, "g", SID, [])
    (cand,) = list(GrokBuildAdapter().discover(roots(empty)))
    assert cand.status is StoreStatus.EMPTY  # nothing to read is not a failure


def test_conformance_kit_accepts_the_reader(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    grok_session(fixture, "g", SID, grok_rows(), workspace=tmp_path / "repo",
                 summary={"created_at": "2026-03-01T10:00:00Z"})
    report = verify_adapter("grok_build", fixture=fixture)
    assert report["ok"], report
    assert os.listdir(fixture / ".grok" / "sessions" / "g" / SID)  # the fixture is untouched
