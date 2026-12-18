"""Claude Desktop local agent sessions: audit + nested logs, mirrors, trust and scope.

Synthetic folders only (see :mod:`native_session_fixtures`). The adapter is driven
through discovery, fingerprinting, its composite snapshot, the manifest and
``read_chat``, exactly as ingest and incremental runs call it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from native_session_fixtures import (
    COMPANION,
    FACT,
    REPLY,
    SECRET,
    desktop_local,
    desktop_message,
    desktop_session,
    frozen_bytes,
    jsonl,
    roots,
    watching,
)

from aitopsy.adapters.conformance import verify_adapter
from aitopsy.config import config_from_mapping
from aitopsy.discovery import override_roots, scan
from aitopsy.domain.source import StoreStatus
from aitopsy.sources import _session_snapshot as css
from aitopsy.sources.claude_desktop import UNBOUND, ClaudeDesktopAdapter

S1 = "aaaaaaaa-1111-4111-8111-111111111111"
S2 = "bbbbbbbb-2222-4222-8222-222222222222"
LOCAL = "local_0f1e2d3c-4b5a-4968-8778-695a4b3c2d1e"


def _msg(kind: str, uuid: str, content: Any, *, audit: bool, session: str = S1,
         minute: int | None = None, **extra: Any) -> dict[str, Any]:
    ts = None if minute is None else f"2026-03-19T13:{minute:02d}:00Z"
    return desktop_message(kind, uuid, content, session=session, audit=audit, ts=ts, **extra)


def _shared(audit: bool, cwd: Path | None = None, session: str = S1) -> list[dict[str, Any]]:
    extra = {} if audit or cwd is None else {"cwd": str(cwd)}
    return [
        _msg("user", "u0", FACT, audit=audit, session=session, minute=0, **extra),
        _msg("assistant", "u1", [{"type": "thinking", "thinking": SECRET},
                                 {"type": "text", "text": REPLY}], audit=audit,
             session=session, minute=1, **extra),
    ]


def _snapshot(home: Path, work: Path) -> tuple[ClaudeDesktopAdapter, Any]:
    adapter = ClaudeDesktopAdapter()
    (cand,) = list(adapter.discover(roots(home)))
    assert cand.status is StoreStatus.READY
    assert adapter.fingerprint(cand).schema_version == "local-agent-v1"
    return adapter, adapter.take_snapshot(adapter.snapshot_spec(cand, str(work)))


def _chat(adapter: ClaudeDesktopAdapter, snap: Any, session: str = S1
          ) -> list[dict[str, Any]]:
    ref = next(c for c in adapter.manifest(snap).chats if c.native_id.endswith("/" + session))
    rows = list(adapter.read_chat(snap, ref))
    assert [r["seq"] for r in rows] == list(range(len(rows)))
    return rows


def _visible(rows: list[dict[str, Any]]) -> list[str]:
    return [r["text"] for r in rows if r["kind"] == "text" and r["text"]]


def test_shared_rows_count_once_and_one_sided_messages_survive(tmp_path: Path) -> None:
    home, repo = tmp_path / "home", tmp_path / "repo"
    audit = [{"type": "system", "subtype": "init", "session_id": S1, "text": SECRET},
             *_shared(True),
             _msg("user", "a9", "Audit only follow-up about src/billing/export.py.", audit=True,
                  minute=3),
             {"type": "result", "session_id": S1, "result": REPLY, "is_error": False}]
    nested = [*_shared(False, repo),
              _msg("assistant", "n2", "Native only note on src/billing/export.py.",
                   audit=False, minute=2, cwd=str(repo))]
    desktop_session(home, LOCAL, S1, audit=audit, nested=nested)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    rows = _chat(adapter, snap)
    assert _visible(rows) == [FACT, REPLY, "Native only note on src/billing/export.py.",
                              "Audit only follow-up about src/billing/export.py."]
    assert sum(r["kind"] == "thinking" for r in rows) == 1  # one private block, once
    assert all("/.claude/projects/" in r["locator"] for r in rows[:3])  # native locators
    assert rows[0]["meta"]["mirror_locator"].endswith("audit.jsonl#L2")
    assert {r["meta"].get("cwd") for r in rows if "cwd" in r["meta"]} == {str(repo)}
    assert len(adapter.manifest(snap).chats) == 1


def test_either_log_alone_is_a_chat(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    only_audit, only_native = tmp_path / "a", tmp_path / "n"
    desktop_session(only_audit, LOCAL, S1, audit=_shared(True), nested=None, cwd=repo)
    desktop_session(only_native, LOCAL, S1, audit=None, nested=_shared(False, repo))
    for home in (only_audit, only_native):
        adapter, snap = _snapshot(home, tmp_path / "snaps" / home.name)
        rows = _chat(adapter, snap)
        assert _visible(rows) == [FACT, REPLY]
        assert {r["meta"]["cwd"] for r in rows} == {str(repo)}  # sibling or native workspace


def test_wrapper_never_raises_native_trust_and_divergence_is_kept(tmp_path: Path) -> None:
    home = tmp_path / "home"
    audit = [_msg("user", "m1", "Expanded command text for src/app.py.", audit=True),
             _msg("user", "m2", "Original wording for src/app.py retries.", audit=True),
             _msg("user", "m3", "Shared wording for src/app.py.", audit=True,
                  isSidechain=True)]
    nested = [_msg("user", "m1", "Expanded command text for src/app.py.", audit=False,
                   isMeta=True),
              _msg("user", "m2", "Edited wording for src/app.py retries.", audit=False),
              _msg("user", "m3", "Shared wording for src/app.py.", audit=False)]
    desktop_session(home, LOCAL, S1, audit=audit, nested=nested)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    rows = _chat(adapter, snap)
    got = [(r["text"].split(" for ")[0], r["author"], r["locator"].rsplit("/", 1)[-1][:5])
           for r in rows]
    assert got == [("Expanded command text", "harness_injected", "aaaaa"),
                   ("Original wording", "human_pasted", "audit"),
                   ("Edited wording", "human_typed", "aaaaa"),
                   ("Shared wording", "human_typed", "aaaaa")]
    assert rows[1]["meta"]["divergent_mirror"] is True
    assert rows[3]["meta"]["isSidechain"] is True  # the downgrade flag survives the mirror
    assert "author_unverified" not in rows[0]["meta"]


def test_sessions_children_and_unbound_messages_never_coalesce(tmp_path: Path) -> None:
    home = tmp_path / "home"
    audit = [*_shared(True),
             _msg("user", "c1", "Subagent task prompt for src/app.py.", audit=True,
                  parent_tool_use_id="toolu_01"),
             _msg("user", "s2", "Second session prompt for src/app.py.", audit=True,
                  session=S2),
             {"type": "user", "uuid": "x1", "message": {"role": "user", "content": "No id."}},
             "damaged line"]
    desktop_session(home, LOCAL, S1, audit=audit, nested=_shared(False))
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    ids = [c.native_id.rsplit("/", 1)[1] for c in adapter.manifest(snap).chats]
    assert ids == [S1, S2, UNBOUND]
    first = _chat(adapter, snap, S1)
    child = next(r for r in first if r["text"].startswith("Subagent"))
    assert child["meta"]["is_sidechain"] is True  # a peer agent's prompt, never the user's
    assert _visible(_chat(adapter, snap, S2)) == ["Second session prompt for src/app.py."]
    unbound = _chat(adapter, snap, UNBOUND)
    assert _visible(unbound) == ["No id."]
    assert [r["meta"].get("unparseable") for r in unbound] == [None, True]


def test_single_session_adopts_messages_without_an_id(tmp_path: Path) -> None:
    home = tmp_path / "home"
    audit = [*_shared(True), {"type": "user", "uuid": "x1",
                              "message": {"role": "user", "content": "No id but one session."}}]
    desktop_session(home, LOCAL, S1, audit=audit, nested=None)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    assert [c.native_id.rsplit("/", 1)[1] for c in adapter.manifest(snap).chats] == [S1]
    assert _visible(_chat(adapter, snap)) == [FACT, REPLY, "No id but one session."]


def test_repeats_inside_one_log_count_once_at_their_lowest_trust(tmp_path: Path) -> None:
    home = tmp_path / "home"
    retry = _msg("user", "r1", "Retried prompt for src/app.py.", audit=True)
    flagged = _msg("user", "r1", "Retried prompt for src/app.py.", audit=True, isMeta=True)
    other = _msg("user", "r2", "A separate prompt for src/app.py.", audit=True)
    desktop_session(home, LOCAL, S1, audit=[retry, dict(retry), flagged, other], nested=[
        _msg("user", "r1", "Retried prompt for src/app.py.", audit=False),
        _msg("user", "r2", "A separate prompt for src/app.py.", audit=False)])
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    rows = _chat(adapter, snap)
    # Three audit copies and one native copy are one message; a flagged copy lowers its
    # trust, a plain copy never raises it.
    assert [(r["text"], r["author"]) for r in rows] == [
        ("Retried prompt for src/app.py.", "harness_injected"),
        ("A separate prompt for src/app.py.", "human_typed")]
    assert rows[0]["meta"]["mirror_locator"].endswith("audit.jsonl#L1")


def test_order_falls_back_to_audit_order_without_times(tmp_path: Path) -> None:
    home = tmp_path / "home"
    audit = [_msg("user", "k1", "First shared prompt.", audit=True),
             _msg("user", "a1", "Audit only, untimed.", audit=True),
             _msg("user", "k2", "Second shared prompt.", audit=True)]
    nested = [_msg("user", "k1", "First shared prompt.", audit=False),
              _msg("assistant", "n1", "Native only, untimed.", audit=False),
              _msg("user", "k2", "Second shared prompt.", audit=False)]
    desktop_session(home, LOCAL, S1, audit=audit, nested=nested)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    assert _visible(_chat(adapter, snap)) == [
        "First shared prompt.", "Audit only, untimed.", "Native only, untimed.",
        "Second shared prompt."]


def test_sibling_metadata_is_allow_listed_and_bound_to_its_session(tmp_path: Path) -> None:
    home = tmp_path / "home"
    native_cwd, sibling_cwd = tmp_path / "native", tmp_path / "sibling"
    desktop_session(home, LOCAL, S1, audit=_shared(True), nested=_shared(False, native_cwd),
                    cwd=sibling_cwd)
    other = "local_11111111-0000-4000-8000-000000000000"
    desktop_session(home, other, S2, audit=_shared(True, session=S2), nested=None,
                    sibling={"sessionId": "local_somebody-else", "cwd": str(sibling_cwd),
                             "cliSessionId": S2})
    third = "local_22222222-0000-4000-8000-000000000000"
    desktop_session(home, third, S2, audit=[_msg("user", "q", FACT, audit=True, session=S2)],
                    nested=None, sibling={"sessionId": third, "cliSessionId": S1,
                                          "cwd": str(sibling_cwd), "title": COMPANION})
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    assert COMPANION.encode() not in frozen_bytes(snap)  # titles and settings never kept
    doc = json.loads(adapter.frozen_path(snap, css.DERIVED_REL).read_text("utf-8"))
    assert set(doc["locals"][f"acct-1/space-1/{LOCAL}"]) == {
        "metadata", "cli_session_id", "workspace"}
    assert doc["locals"][f"acct-1/space-1/{other}"] == {"metadata": "session_mismatch"}
    chats = {c.native_id: c for c in adapter.manifest(snap).chats}
    rows = list(adapter.read_chat(snap, chats[f"acct-1/space-1/{LOCAL}/{S1}"]))
    assert {r["meta"].get("cwd") for r in rows} == {str(native_cwd)}  # native cwd wins
    for local in (other, third):  # a mismatched or foreign sibling is never applied
        rows = list(adapter.read_chat(snap, chats[f"acct-1/space-1/{local}/{S2}"]))
        assert not any("cwd" in r["meta"] for r in rows)
    assert all(c.project_hint is None and c.title is None for c in chats.values())


def test_settings_tasks_attachments_and_code_sessions_are_never_opened(tmp_path: Path) -> None:
    home = tmp_path / "home"
    folder = desktop_session(home, LOCAL, S1, audit=_shared(True), nested=_shared(False))
    claude = folder / ".claude"
    blocked = [jsonl(claude / "settings.json", [{"token": SECRET}]),
               jsonl(claude / ".claude.json", [{"oauth": SECRET}]),
               jsonl(claude / ".credentials.json", [{"key": SECRET}]),
               claude / "tasks", claude / "todos", folder / "uploads", folder / "outputs",
               claude / "projects" / "-repo" / S1,
               home / "AppData" / "Roaming" / "Claude" / "claude-code-sessions"]
    jsonl(claude / "tasks" / "task.jsonl", [{"type": "user", "content": SECRET}])
    jsonl(claude / "todos" / "t.json", [{"content": SECRET}])
    jsonl(folder / "uploads" / "audit.jsonl", _shared(True))
    jsonl(folder / "outputs" / f"{S1}.jsonl", _shared(False))
    jsonl(claude / "projects" / "-repo" / S1 / "subagents" / "agent-1.jsonl", _shared(False))
    jsonl(claude / "projects" / "-repo" / "notes.jsonl", [{"type": "user"}])
    jsonl(home / "AppData" / "Roaming" / "Claude" / "claude-code-sessions" / "x" / "s.json",
          [{"type": "user", "message": {"role": "user", "content": SECRET}}])
    blocked.append(claude / "projects" / "-repo" / "notes.jsonl")
    with watching(*blocked) as seen:
        adapter, snap = _snapshot(home, tmp_path / "snaps")
        rows = _chat(adapter, snap)
    assert (seen["opens"], seen["lists"]) == ([], [])
    members = sorted(rel for rel, _p in adapter.files(snap))
    assert members == sorted([css.DERIVED_REL, f"acct-1/space-1/{LOCAL}/audit.jsonl",
                              f"acct-1/space-1/{LOCAL}/.claude/projects/-repo/{S1}.jsonl"])
    assert _visible(rows) == [FACT, REPLY]


def test_linked_logs_are_refused_and_accounted(tmp_path: Path, require_symlinks: None) -> None:
    home = tmp_path / "home"
    folder = desktop_session(home, LOCAL, S1, audit=None, nested=_shared(False))
    elsewhere = jsonl(tmp_path / "elsewhere" / "audit.jsonl", _shared(True))
    (folder / "audit.jsonl").symlink_to(elsewhere)
    linked = desktop_local(home, "local_linked")
    linked.symlink_to(elsewhere.parent, target_is_directory=True)
    adapter, snap = _snapshot(home, tmp_path / "snaps")
    manifest = adapter.manifest(snap)
    assert [c.native_id.rsplit("/", 1)[1] for c in manifest.chats] == [S1]
    assert sorted(manifest.unreadable) == sorted([
        "acct-1/space-1/local_linked: link_not_followed",
        f"acct-1/space-1/{LOCAL}/audit.jsonl: link_not_followed"])


def test_restricted_and_excluded_folders_hold_before_any_listing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    folder = desktop_session(home, LOCAL, S1, audit=_shared(True), nested=_shared(False),
                             encoded="-home-me-acmeclient-portal")
    restricted = folder / ".claude" / "projects" / "-home-me-acmeclient-portal"
    hidden = desktop_session(home, "local_private-notes", S2, audit=_shared(True, None),
                             nested=None)
    config = config_from_mapping({"privacy": {"restricted_terms": ["acmeclient"]},
                                  "sources": {"exclude": ["*/local_private-notes"]}})
    adapter = ClaudeDesktopAdapter()
    with watching(restricted, hidden, hidden.parent / "local_private-notes.json") as seen:
        report = scan(override_roots(config.sources, [home]), [adapter], config=config)
        (cand,) = report.by_status(StoreStatus.READY)
        snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
        rows = _chat(adapter, snap)
    assert (seen["opens"], seen["lists"]) == ([], [])
    assert [r["locator"].rsplit("/", 1)[-1][:11] for r in rows] == ["audit.jsonl"] * 3
    assert "acmeclient" not in json.dumps(report.to_dict()).lower()


def test_unknown_log_schema_is_detected_unsupported_with_a_reason(tmp_path: Path) -> None:
    home = tmp_path / "home"
    desktop_session(home, LOCAL, S1, audit=[{"kind": "frame", "bytes": 3}], nested=None)
    adapter = ClaudeDesktopAdapter()
    (cand,) = list(adapter.discover(roots(home)))
    match = adapter.fingerprint(cand)
    assert not match.supported and match.diagnostics == (
        "unrecognized record keys: ['bytes', 'kind']",)


def test_conformance_kit_accepts_the_reader(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    desktop_session(fixture, LOCAL, S1, audit=_shared(True), nested=_shared(False),
                    cwd=tmp_path / "repo")
    assert verify_adapter("claude_desktop", fixture=fixture)["ok"]
