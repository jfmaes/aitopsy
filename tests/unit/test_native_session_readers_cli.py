"""Grok Build and Claude Desktop sessions through the real CLI.

Every home, config, state directory and sink lives under the test's temporary
directory. Each reader delivers a typed statement end to end (plan, pull worker, run,
verify, sync into a local SQLite sink) and the delivered citation reopens to the exact
original text in the workspace's project; private reasoning, prompts, companions and
tool arguments never reach worker input; incremental runs pick up appended messages and
metadata-only revisions and prove an untouched store without decoding it; and ingest
assigns conservative authorship and explicit accounting.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from native_session_fixtures import (
    COMPANION,
    FACT,
    REPLY,
    SECRET,
    desktop_message,
    desktop_session,
    grok_rows,
    grok_session,
)
from pull_session_fixtures import Cli, finish

from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.provenance import normalize_workspace_path, project_key_for_path
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.prompts import parse_data_block

SID = "5f0d6c1e-8a51-4c43-9b8e-0c1d2e3f4a5b"
OTHER = "7a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
THIRD = "0b1c2d3e-4f5a-4b6c-8d7e-8f9a0b1c2d3e"
LOCAL = "local_0f1e2d3c-4b5a-4968-8778-695a4b3c2d1e"
LATER = "Also keep the invoice export batch size in src/billing/export.py at 200 rows per run."


def _cli(tmp_path: Path) -> Cli:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(tmp_path / "kb.sqlite"))}\n', encoding="utf-8")
    return Cli(tmp_path / "state", config)


def _rows(cli: Cli, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    path = cli.state_dir / "blackboard.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(sql, args).fetchall()


def _payloads(work: Path) -> str:
    packs = [p for p in sorted(work.glob("*.json")) if not p.name.endswith(".result.json")]
    assert packs, "no pack was claimed"
    return "\n".join(json.loads(p.read_text("utf-8"))["messages"][1]["content"] for p in packs)


def _frozen_rels(cli: Cli) -> list[str]:
    snapshots = resolve_paths(state_dir=cli.state_dir, env=os.environ).snapshots_dir
    rels: list[str] = []
    for manifest in sorted(snapshots.glob("*/manifest.json")):
        rels += [e["rel"] for e in json.loads(manifest.read_text("utf-8"))["files"]]
    return rels


def _deliver(cli: Cli, home: Path, work: Path, workspace: Path, harness: str) -> str:
    """Plan, map, verify and sync; the delivered citation reopens to ``FACT`` exactly."""
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["chats_total"] == 1
    assert finish(cli, plan["plan_id"], work)["status"] == "COMPLETED"
    report = cli("verify", "--run", plan["plan_id"], "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]
    key = project_key_for_path(str(workspace))
    (hit,) = [r for r in cli("search", "invoice export retry window", "--project", key)[
        "results"] if r["source"] == "kb"]
    assert hit["authority"] == "human_verified"
    (ref,) = hit["citations"]
    assert SpanRef.parse(ref).conv_id.startswith(f"{harness}-")
    shown = cli("show", ref, "--project", key, "--lane", "local_only")
    assert shown["verified"] and shown["text"] == FACT and shown["project_id"] == key
    payload = _payloads(work)
    for hidden in (SECRET, COMPANION):
        assert hidden not in payload
    return payload


def test_grok_build_delivers_a_typed_statement_with_its_exact_citation(tmp_path: Path) -> None:
    home, repo = tmp_path / "home", tmp_path / "billing"
    repo.mkdir()
    rows = grok_rows()[1:]  # the system prompt stays out of this unit's first turn
    rows.append({"type": "assistant", "hidden": True, "content": SECRET})
    folder = grok_session(home, "billing", SID, rows, workspace=repo, summary={
        "created_at": "2026-03-19T13:03:00Z", "updated_at": "2026-03-19T13:07:00Z",
        "summary": COMPANION})
    (folder / "events.jsonl").write_text(json.dumps({"text": COMPANION}) + "\n")
    cli = _cli(tmp_path)
    payload = _deliver(cli, home, tmp_path / "work", repo, "grok_build")
    assert payload.count(FACT) >= 1 and REPLY in payload
    assert "src/billing/export.py" in payload  # the call stub keeps only its bounded target
    assert sorted(set(_frozen_rels(cli))) == sorted({
        ".aitopsy-derived/session-metadata.json", f"billing/{SID}/chat_history.jsonl"})


def test_claude_desktop_delivers_once_from_both_logs_with_its_exact_citation(
        tmp_path: Path) -> None:
    home, repo = tmp_path / "home", tmp_path / "billing"
    repo.mkdir()
    session = "aaaaaaaa-1111-4111-8111-111111111111"

    def rows(audit: bool) -> list[dict[str, Any]]:
        extra = {} if audit else {"cwd": str(repo)}
        return [desktop_message("user", "u0", FACT, session=session, audit=audit,
                                ts="2026-03-19T13:00:00Z", **extra),
                desktop_message("assistant", "u1", [{"type": "thinking", "thinking": SECRET},
                                                     {"type": "text", "text": REPLY}],
                                session=session, audit=audit, ts="2026-03-19T13:01:00Z",
                                **extra)]

    audit = [{"type": "system", "subtype": "init", "session_id": session, "text": SECRET},
             *rows(True), {"type": "result", "session_id": session, "result": REPLY}]
    folder = desktop_session(home, LOCAL, session, audit=audit, nested=rows(False), cwd=repo)
    (folder / ".claude" / "settings.json").write_text(json.dumps({"token": COMPANION}))
    cli = _cli(tmp_path)
    payload = _deliver(cli, home, tmp_path / "work", repo, "claude_desktop")
    assert payload.count(REPLY) == 1  # the mirrored reply is mapped once
    assert all(rel.endswith((".jsonl", "session-metadata.json")) for rel in _frozen_rels(cli))


def _settle(cli: Cli, result: dict[str, Any], work: Path) -> dict[str, Any]:
    if result.get("status") == "AWAITING_WORKERS":
        finished = finish(cli, result["run_id"], work)
        assert finished["status"] == "COMPLETED", finished
    return result


def test_incremental_runs_follow_edits_and_metadata_and_skip_untouched_stores(
        tmp_path: Path) -> None:
    home, repo, moved = tmp_path / "home", tmp_path / "billing", tmp_path / "billing-v2"
    repo.mkdir()
    moved.mkdir()
    folder = grok_session(home, "billing", SID, grok_rows()[1:], workspace=repo)
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert finish(cli, plan["plan_id"], tmp_path / "w0")["status"] == "COMPLETED"
    _settle(cli, cli("run", "--incremental"), tmp_path / "w1")
    idle = cli("run", "--incremental")
    assert idle["status"] == "NO_CHANGES" and idle["stores_without_decode"] == 1
    with (folder / "chat_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "user", "content": LATER}) + "\n")
    edited = _settle(cli, cli("run", "--incremental"), tmp_path / "w2")
    assert edited["changed"] == 1 and edited["added"] == 0
    assert LATER in _payloads(tmp_path / "w2")
    (folder / "prompt_context.json").write_text(json.dumps(
        {"version": 1, "working_directory": str(moved)}), encoding="utf-8")
    relocated = _settle(cli, cli("run", "--incremental"), tmp_path / "w3")
    assert relocated["changed"] == 1 and relocated.get("stores_without_decode", 0) == 0
    workspaces = {json.loads(m or "{}").get("workspace_dir") for (m,) in _rows(
        cli, "SELECT metadata_json FROM conversations WHERE harness = 'grok_build'")}
    assert normalize_workspace_path(str(moved)) in workspaces
    assert cli("verify", "--level", "all")["ok"]


def test_workspaces_known_only_from_companions_still_meet_the_restricted_gate(
        tmp_path: Path) -> None:
    """Folder names are harmless here: only the recorded workspace names the client."""
    home = tmp_path / "home"
    secret_ws, plain_ws = tmp_path / "acmeclient-portal", tmp_path / "billing"
    for folder in (secret_ws, plain_ws):
        folder.mkdir()
    grok_session(home, "g", SID, grok_rows()[1:], workspace=secret_ws)
    grok_session(home, "g", OTHER, grok_rows()[1:], workspace=plain_ws)
    session = "aaaaaaaa-1111-4111-8111-111111111111"
    desktop_session(home, LOCAL, session, nested=None, cwd=secret_ws, audit=[
        desktop_message("user", "u0", LATER, session=session, audit=True)])
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      '[privacy]\nrestricted_terms = ["acmeclient"]\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["chats_total"] == 3
    excluded = {str(n): str(r) for n, r in _rows(
        cli, "SELECT c.native_id, l.reason FROM chat_ledger l JOIN conversations c "
             "ON c.conv_id = l.conv_id WHERE l.state = 'EXCLUDED_USER'")}
    assert set(excluded) == {f"g/{SID}", f"acct-1/space-1/{LOCAL}/{session}"}
    assert all(reason.startswith("T0e:restricted") for reason in excluded.values())
    assert "acmeclient" not in json.dumps(plan).lower()


def _private_payloads(tmp_path: Path, home: Path) -> str:
    config = tmp_path / "private.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "private-state", config)
    plan = cli("plan-run", "--root", str(home))
    texts: list[str] = []
    for _ in range(8):
        lease = cli("work", "claim", "--worker", "private-review", "--run", plan["plan_id"])
        if not lease["lease"]:
            break
        units = parse_data_block(lease["lease"]["messages"][1]["content"])["units"]
        texts += [t["text"] for u in units for t in u["turns"] if t.get("quotable")]
    return "\n".join(texts)


def _authors(cli: Cli, harness: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for native, author, kind in _rows(
            cli, "SELECT c.native_id, e.author_kind, e.message_kind FROM events e "
                 "JOIN conversations c ON c.conv_id = e.conv_id WHERE c.harness = ? "
                 "ORDER BY c.native_id, e.turn_index", harness):
        out.setdefault(str(native), []).append((str(author), str(kind)))
    return out


def test_ingest_authorship_is_conservative_and_unknown_input_is_accounted(
        tmp_path: Path, require_symlinks: None) -> None:
    home = tmp_path / "home"
    typed = "Keep the invoice export retries in src/billing/export.py at three attempts."
    grok_session(home, "g", SID, [{"type": "user", "content": typed}])
    grok_session(home, "g", OTHER, [{"type": "user", "content": "Do the delegated part now."}],
                 summary={"created_at": "2026-03-01T10:00:00Z", "parent_session_id": SID})
    grok_session(home, "g", THIRD, [{"type": "user", "content": "Prompt in an agent run."}],
                 summary={"updated_at": "2026-03-01T10:00:00Z", "agent_id": "builder"})
    grok_session(home, "h", SID, [{"role": "user", "content": "Role-only prompt."}])
    grok_session(home, "h", OTHER, [{"type": "checkpoint", "content": SECRET}, "junk"])
    linked = home / ".grok" / "sessions" / "h" / THIRD
    linked.mkdir(parents=True)
    (linked / "chat_history.jsonl").symlink_to(
        home / ".grok" / "sessions" / "g" / SID / "chat_history.jsonl")
    session = "aaaaaaaa-1111-4111-8111-111111111111"

    def msg(uuid: str, text: str, audit: bool, **extra: Any) -> dict[str, Any]:
        return desktop_message("user", uuid, text, session=session, audit=audit, **extra)

    desktop_session(home, LOCAL, session, audit=[
        msg("m1", "Expanded command body for src/app.py.", True),
        msg("m2", "Original wording for src/app.py.", True)], nested=[
        msg("m1", "Expanded command body for src/app.py.", False, isMeta=True),
        msg("m2", "Edited wording for src/app.py.", False)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    states = plan["accounting"]["chat_states"]
    assert plan["accounting"]["chats_total"] == 7 and states.get("UNPARSEABLE") == 2
    grok = _authors(cli, "grok_build")
    assert grok[f"g/{SID}"] == [("human_typed", "text")]
    assert grok[f"g/{OTHER}"] == [("peer_agent", "text")]  # a delegated sub-session
    assert grok[f"g/{THIRD}"] == [("human_pasted", "text")]  # an agent-run session
    assert grok[f"h/{SID}"] == [("human_pasted", "text")]  # a role guessed from structure
    desktop = _authors(cli, "claude_desktop")
    assert list(desktop.values()) == [[("harness_injected", "text"), ("human_pasted", "text"),
                                       ("human_typed", "text")]]
    unreadable = {str(n) for (n,) in _rows(
        cli, "SELECT c.native_id FROM conversations c JOIN source_stores s "
             "ON s.store_id = c.store_id WHERE s.adapter_id = 'grok_build' "
             "AND json_extract(c.metadata_json, '$.unparseable')")}
    assert unreadable == {f"h/{THIRD}/chat_history.jsonl: link_not_followed", f"h/{OTHER}"}
    # Uncertain self-authored text still reaches a private reviewer (at most pasted).
    reviewed = _private_payloads(tmp_path, home)
    for text in ("Prompt in an agent run.", "Role-only prompt.", typed,
                 "Original wording for src/app.py.", "Edited wording for src/app.py."):
        assert text in reviewed
    assert SECRET not in reviewed
