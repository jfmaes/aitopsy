"""The MCP briefing offers an open question only as an owner report would show it.

Real CLI on generated transcripts (the :mod:`proposal_fixtures` driver): an isolated home,
profile and working directory, an explicit ``--state-dir``/``--config`` and a synthetic
``plan-run --root``; every briefing is read through the real ``aitopsy mcp serve`` stdio
entry. Rows an earlier build could leave behind -- no fold op, a folded lane over no
evidence, another project's citation, an edited question, a lost pin, a disputed source --
are written into the synthetic board the way such a build left them, and the reason each
is withheld is read back from the shared proof. Positive controls keep the genuine question
whole, reopenable through ``show`` and ``aitopsy_open_span``, and offered again once a
restriction is lifted. The shared guard is checked on unreadable metadata, workspace
aliases, linked worktrees, git remotes, untrusted exports, older boards and a sealed copy,
and the run-time rule proposals against the operator's own restrictions.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import stat
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from proposal_fixtures import Cli, drain, full_run, isolate, make_cli, write_claude

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.board.readonly import SEALED, access_of
from aitopsy.cli import run as cli_run
from aitopsy.config import AitopsyConfig, PrivacyConfig, load_config
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.mcp import guard as guard_module
from aitopsy.mcp import tools
from aitopsy.mcp.guard import EvidenceGuard
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import tier0

QUESTION = "The cache rebuild in src/cache.py is flaky during concurrent database initialization."
OTHER = "The upload worker in src/upload.py keeps timing out intermittently during nightly syncs."
HEALTHY = "Keep the cache warm in src/cache.py before every staging deploy."
CLAIM = "The ledger export in src/ledger.py is flaky during month-end batches."
CORRECTION = "No, that is wrong, the ledger export in src/ledger.py works during month-end batches."
ACCEPTED = "Thanks, noted."
LEGACY = "The legacy importer in src/importer.py is flaky after every schema upgrade."
CHANGED = "The premium order queue in src/cache.py always fails in production."
TERM = "ledgerco"
LOCAL = {"floor_lane": "local_only", "buckets": ["general_dev"]}
_NOTES = {QUESTION: "src/cache.py", OTHER: "src/upload.py", HEALTHY: "src/cache.py",
          CORRECTION: "src/ledger.py"}
INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "briefing-scope", "version": "1"}}}


def _mapper(unit: dict[str, Any]) -> list[dict[str, Any]]:
    """Quote each known typed request verbatim (the worker's exact quote)."""
    return [{"kind": "knowledge_doc", "claim": str(r["text"]), "quote": str(r["text"]),
             "bucket": "general_dev", "anchors": [_NOTES[str(r["text"])]]}
            for r in unit["turns"] if str(r["text"]) in _NOTES]


def _sid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """A question in ``marsh`` (plus a healthy note), one in ``lagoon``, two in ``dune``."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    for n, space, turns in (
        (1, "marsh", [("user", QUESTION), ("assistant", "Noted for component 1.")]),
        (2, "lagoon", [("user", OTHER), ("assistant", "Noted for component 2.")]),
        (3, "marsh", [("user", HEALTHY), ("assistant", "Noted for component 3.")]),
        (4, "dune", [("user", "Review the ledger export in src/ledger.py before the close."),
                     ("assistant", CLAIM), ("user", CORRECTION)]),
        (5, "dune", [("user", "Look at the ledger export in src/ledger.py for the audit today."),
                     ("assistant", CLAIM), ("user", ACCEPTED)]),
    ):
        write_claude(root / "logs", _sid(n), root / space, turns, day=n)
    full_run(cli, root / "logs", _mapper)
    return cli


# -- helpers ------------------------------------------------------------------------------
def _write(path: Path, sql: str, params: tuple[Any, ...] = ()) -> None:
    with closing(sqlite3.connect(path)) as db, immediate(db):
        db.execute(sql, params)


def _key(cli: Cli, name: str) -> str:
    (key,) = {str(r[0]) for r in cli.query(
        "SELECT project_key FROM conversations WHERE project_key LIKE ?", (f"{name}-%",))}
    return key


def _conv(cli: Cli, text: str) -> str:
    with closing(sqlite3.connect(cli.state / "projection.sqlite")) as proj:
        (conv,) = {str(r[0]) for r in proj.execute(
            "SELECT conv_id FROM projection_turns WHERE text = ?", (text,))}
    return conv


def _ref(cli: Cli, conv: str, turn: int) -> str:
    with closing(sqlite3.connect(cli.state / "projection.sqlite")) as proj:
        (ref,) = proj.execute("SELECT span_ref FROM projection_turns WHERE conv_id = ? AND "
                              "turn_index = ?", (conv, turn)).fetchone()
    return str(ref)


def _run_of(cli: Cli, conv: str) -> str:
    (row,) = cli.query("SELECT run_id FROM run_evidence_pins WHERE conv_id = ?", (conv,))
    return str(row[0])


def _genuine(cli: Cli) -> tuple[str, str]:
    """``(mystery_id, cited ref)`` of the question the real run folded in ``marsh``."""
    (row,) = cli.query("SELECT mystery_id, span_refs_json FROM open_mysteries "
                       "WHERE question = ? AND status = 'OPEN'", (QUESTION,))
    (ref,) = json.loads(row[1])
    return str(row[0]), str(ref)


def _add_question(cli: Cli, project: str, mid: str, question: str, refs: list[str],
                  payload: dict[str, Any] | None, run: str | None) -> None:
    """An open question as an earlier build stored it (``payload``: its fold op, if any)."""
    _write(cli.board, "INSERT INTO open_mysteries (mystery_id, project_key, question, "
           "span_refs_json, created_at) VALUES (?, ?, ?, ?, '2026-04-01T00:00:00Z')",
           (mid, project, question, json.dumps(refs)))
    if payload is not None:
        (row,) = cli.query("SELECT COALESCE(MAX(seq), -1) + 1 FROM project_folds "
                           "WHERE project_key = ?", (project,))
        _write(cli.board, "INSERT INTO project_folds (project_key, seq, run_id, op_kind, "
               "new_id, payload_json, created_at) VALUES (?, ?, ?, 'OPEN_MYSTERY', ?, ?, "
               "'2026-04-01T00:00:00Z')", (project, int(row[0]), run, mid, json.dumps(payload)))


def _privacy(cli: Cli, body: str = "") -> None:
    """Replace the ``[privacy]`` table of the CLI's config (``""``: none)."""
    config = cli.root / "config.toml"
    base = config.read_text(encoding="utf-8").split("\n[privacy]")[0].rstrip("\n")
    config.write_text(base + "\n" + (f"\n[privacy]\n{body}\n" if body else ""), encoding="utf-8")


def _mcp(cli: Cli, project: str, calls: list[tuple[str, dict[str, Any]]], *,
         lane: str = "local_only") -> list[dict[str, Any]]:
    """Structured results of ``calls`` through the real ``aitopsy mcp serve`` stdio entry."""
    frames = [INIT, {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    frames += [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": name, "arguments": args}}
               for i, (name, args) in enumerate(calls, start=1)]
    raw_in = io.BytesIO(b"".join(json.dumps(f).encode("utf-8") + b"\n" for f in frames))
    raw_out = io.BytesIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stdin", io.TextIOWrapper(raw_in, encoding="utf-8"))
        patch.setattr(sys, "stdout", io.TextIOWrapper(raw_out, encoding="utf-8"))
        code = cli_run(["--state-dir", str(cli.state), "--config", str(cli.root / "config.toml"),
                        "mcp", "serve", "--project", project, "--max-lane", lane],
                       err=io.StringIO())
        lines = raw_out.getvalue().splitlines()
    assert code == 0 and len(lines) == len(calls) + 1
    return [json.loads(line)["result"]["structuredContent"] for line in lines[1:]]


def _brief(cli: Cli, project: str, *, lane: str = "local_only") -> dict[str, Any]:
    (result,) = _mcp(cli, project, [("aitopsy_repo_briefing", {})], lane=lane)
    assert "error" not in result, result
    return result


def _ids(brief: dict[str, Any]) -> list[str]:
    return [str(m["id"]) for m in brief["open_mysteries"]]


def _reasons(cli: Cli, project: str) -> dict[str, str | None]:
    """Each open question's reason code under the shared strict proof (``None``: shown)."""
    from aitopsy.commands.report_scope import GuardScope, KnowledgeProof, proof_projection

    config = load_config(cli.root / "config.toml")
    with closing(connect(cli.board, readonly=True)) as board, \
            proof_projection(cli.state / "projection.sqlite") as proj:
        proof = KnowledgeProof(GuardScope(board, EvidenceGuard.load(board, config, project)),
                               proj, strict=True)
        return {str(r["mystery_id"]): proof.question(r).reason for r in board.execute(
            "SELECT mystery_id, project_key, question, span_refs_json FROM open_mysteries "
            "WHERE project_key = ? AND status = 'OPEN'", (project,))}


def _raw_refs(cli: Cli, query: str, project: str) -> set[str]:
    """Raw chat turns a named-project ``search`` lists."""
    found = cli("search", query, "--project", project, "--limit", "25")["results"]
    return {str(r["span_ref"]) for r in found if r["source"] == "projection"}


# -- 1. the genuine question ----------------------------------------------------------------
def test_a_genuine_question_is_offered_whole_and_its_citation_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh, lagoon = _key(cli, "marsh"), _key(cli, "lagoon")
    mid, ref = _genuine(cli)
    brief, opened = _mcp(cli, marsh, [("aitopsy_repo_briefing", {}),
                                      ("aitopsy_open_span", {"span_ref": ref})])
    assert [(m["id"], m["question"]) for m in brief["open_mysteries"]] == [(mid, QUESTION)]
    assert _reasons(cli, marsh) == {mid: None}
    assert opened["verified"] is True and opened["text"] == QUESTION
    assert cli("show", ref)["text"] == QUESTION
    assert [m["question"] for m in _brief(cli, lagoon)["open_mysteries"]] == [OTHER]


# -- 2. rows without a lane or proof ----------------------------------------------------
def test_legacy_rows_without_a_lane_or_proof_are_withheld_and_never_quoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh = _key(cli, "marsh")
    mid, ref = _genuine(cli)
    run = _run_of(cli, ref.split(":", 1)[0])
    _write(cli.board, "INSERT INTO runs (run_id, status, created_at) VALUES ('run-unpinned', "
           "'COMPLETED', '2026-04-01T00:00:00Z')")
    rows: dict[str, tuple[str, list[str], dict[str, Any] | None, str | None]] = {
        "my_bare": (LEGACY, [], None, None),  # no fold op: no lane, no proof
        "my_lane_only": (LEGACY, [], {"floor_lane": "local_only"}, None),  # a lane, no evidence
        "my_no_text": (LEGACY, [ref], {**LOCAL, "span_refs": [ref]}, run),  # op names no text
        "my_no_run": (LEGACY, [ref], {**LOCAL, "span_refs": [ref], "text": LEGACY}, None),
        # the exact text and a real citation, but the run that minted it never pinned it
        "my_unpinned": (QUESTION, [ref], {**LOCAL, "span_refs": [ref], "text": QUESTION},
                        "run-unpinned"),
    }
    for item, (question, refs, payload, minted_by) in rows.items():
        _add_question(cli, marsh, item, question, refs, payload, minted_by)
    brief = _brief(cli, marsh)
    assert _ids(brief) == [mid]
    assert LEGACY not in json.dumps(brief) and "importer" not in json.dumps(brief)
    assert _reasons(cli, marsh) == {mid: None, **{item: "unproven" for item in rows}}


# -- 3. another project's evidence, an edited question, changed or lost evidence ----------
def test_a_question_resting_on_another_project_or_changed_evidence_is_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh = _key(cli, "marsh")
    mid, ref = _genuine(cli)
    conv = ref.split(":", 1)[0]
    foreign = _ref(cli, _conv(cli, OTHER), 0)
    _add_question(cli, marsh, "my_foreign", OTHER, [foreign],
                  {**LOCAL, "span_refs": [foreign], "text": OTHER},
                  _run_of(cli, foreign.split(":", 1)[0]))
    _privacy(cli, 'restricted_terms = ["unrelatedterm"]')  # some term: identities are read
    with pytest.MonkeyPatch.context() as patch:
        reads = _spy_git(patch)
        brief = _brief(cli, marsh)
    assert _ids(brief) == [mid]
    assert "upload" not in json.dumps(brief)  # no word of the other project's question
    assert any(r.endswith("/marsh") for r in reads)  # its own workspace is judged ...
    assert not any(r.endswith("/lagoon") for r in reads)  # ... nothing of the other is read
    assert _reasons(cli, marsh)["my_foreign"] == "out_of_scope"
    _privacy(cli)

    original = (QUESTION, json.dumps([ref]), mid)
    bad_digest = json.dumps([ref[:-8] + ("0" * 8 if not ref.endswith("0" * 8) else "1" * 8)])
    for column, value in (("question", CHANGED), ("span_refs_json", bad_digest)):
        _write(cli.board, f"UPDATE open_mysteries SET {column} = ? WHERE mystery_id = ?",
               (value, mid))
        brief = _brief(cli, marsh)
        assert _ids(brief) == [] and "premium" not in json.dumps(brief)
        assert _reasons(cli, marsh)[mid] == "mismatched"
        _write(cli.board, "UPDATE open_mysteries SET question = ?, span_refs_json = ? "
               "WHERE mystery_id = ?", original)

    # The question is proven against what its run froze, never live edited text ...
    _write(cli.state / "projection.sqlite", "UPDATE projection_turns SET text = ? "
           "WHERE conv_id = ? AND turn_index = 0", (CHANGED, conv))
    brief = _brief(cli, marsh)
    assert _ids(brief) == [mid] and "premium" not in json.dumps(brief)
    # ... and without that frozen evidence there is no live fallback at all.
    _write(cli.board, "DELETE FROM run_evidence_pins WHERE conv_id = ?", (conv,))
    assert _ids(_brief(cli, marsh)) == []
    assert _reasons(cli, marsh)[mid] == "unproven"


# -- 4. a source the user disputed ------------------------------------------------------
def test_a_question_whose_source_the_user_disputed_is_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    dune = _key(cli, "dune")
    for item, reply in (("my_disputed", CORRECTION), ("my_accepted", ACCEPTED)):
        conv = _conv(cli, reply)  # the assistant's claim (turn 1), then the user's reply
        claim = _ref(cli, conv, 1)
        _add_question(cli, dune, item, CLAIM, [claim], {**LOCAL, "span_refs": [claim],
                                                        "text": CLAIM}, _run_of(cli, conv))
    assert _ids(_brief(cli, dune)) == ["my_accepted"]
    reasons = _reasons(cli, dune)
    assert reasons["my_disputed"] == "disputed" and reasons["my_accepted"] is None


# -- 5. a running reader: new restrictions and withdrawals -------------------------------
def test_new_restrictions_and_withdrawals_reach_a_running_reader_and_lift_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh, lagoon = _key(cli, "marsh"), _key(cli, "lagoon")
    mid, ref = _genuine(cli)
    paths = resolve_paths(cli.state, cli.root / "config.toml")
    config = load_config(paths.config_file)
    ctx = open_context(bind(config, project=marsh, max_lane="local_only", workspace=None),
                       paths, config)  # held like a long-running server

    def brief() -> dict[str, Any]:
        return tools.call_tool("aitopsy_repo_briefing", {}, ctx)

    try:
        assert _ids(brief()) == [mid]
        # A confidential term the question names (not its project or workspace).
        _privacy(cli, 'restricted_terms = ["rebuild"]')
        shown = brief()
        assert _ids(shown) == [] and "rebuild" not in json.dumps(shown).lower()
        assert _ids(_brief(cli, lagoon)) != []  # unrelated knowledge stays readable
        _privacy(cli)
        assert _ids(brief()) == [mid]  # lifted: the same question is offered again
        # The checkout's git remote now names a restricted workspace: read afresh per call.
        git = cli.root / "marsh" / ".git"
        git.mkdir()
        (git / "config").write_text(
            f'[remote "origin"]\n\turl = git@git.example.test:{TERM}/marsh.git\n',
            encoding="utf-8")
        _privacy(cli, f'restricted_terms = ["{TERM}"]')
        hidden = brief()
        assert _ids(hidden) == [] and "cache rebuild" not in json.dumps(hidden)
        assert _reasons(cli, marsh)[mid] == "withdrawn"
        (git / "config").write_text(
            '[remote "origin"]\n\turl = git@git.example.test:team/marsh.git\n',
            encoding="utf-8")
        assert _ids(brief()) == [mid]  # no stale identity in a running reader
        # A suppression another process records afterwards.
        cli("suppress", "--evidence", f"{ref.split(':', 1)[0]}:0-0",
            "--reason", "TIER0_COMPLIANCE")
        withdrawn = brief()
        assert _ids(withdrawn) == [] and "cache rebuild" not in json.dumps(withdrawn)
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()


# -- 6. lanes --------------------------------------------------------------------------
def test_question_lanes_follow_bucket_shared_evidence_and_conversation_floors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh = _key(cli, "marsh")
    mid, ref = _genuine(cli)

    def at(lane: str) -> list[str]:
        return _ids(_brief(cli, marsh, lane=lane))

    assert at("local_only") == [mid]
    _privacy(cli, 'bucket_floors = { general_dev = "private" }')  # today's floor of its bucket
    assert at("local_only") == [] and at("private") == [mid]
    _privacy(cli)
    # A private decision citing the very same turn: shared evidence behind private knowledge.
    _write(cli.board, "INSERT INTO decision_records (decision_id, project_key, statement, "
           "span_refs_json, created_at) VALUES ('dr_shared', ?, 'A private note.', ?, "
           "'2026-04-01T00:00:00Z')", (marsh, json.dumps([ref])))
    (row,) = cli.query("SELECT MAX(seq) + 1 FROM project_folds WHERE project_key = ?", (marsh,))
    _write(cli.board, "INSERT INTO project_folds (project_key, seq, op_kind, new_id, "
           "payload_json, created_at) VALUES (?, ?, 'ADD_DECISION', 'dr_shared', ?, "
           "'2026-04-01T00:00:00Z')", (marsh, int(row[0]), json.dumps({"floor_lane": "private"})))
    assert at("local_only") == [] and at("private") == [mid]
    _write(cli.board, "DELETE FROM project_folds WHERE new_id = 'dr_shared'")
    assert at("local_only") == [mid]
    _write(cli.board, "UPDATE conversations SET privacy_lane = 'private' WHERE conv_id = ?",
           (ref.split(":", 1)[0],))
    assert at("local_only") == [] and at("private") == [mid]


# -- 7. never cut short ------------------------------------------------------------------
def test_a_question_is_offered_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.mcp import briefing

    cli = _world(tmp_path, monkeypatch)
    marsh = _key(cli, "marsh")
    mid, _cited = _genuine(cli)
    monkeypatch.setattr(briefing, "TEXT_CHARS", len(QUESTION) - 1)
    brief = _brief(cli, marsh)
    assert _ids(brief) == [] and QUESTION[:40] not in json.dumps(brief)
    monkeypatch.setattr(briefing, "TEXT_CHARS", len(QUESTION))
    assert [(m["id"], m["question"]) for m in _brief(cli, marsh)["open_mysteries"]] == [
        (mid, QUESTION)]


# -- 8. the shared guard -----------------------------------------------------------------
MALFORMED = ('{"incomplete":', "[1, 2]", '"text"', '{"cwd": 7}', '{"workspace": ["a"]}')


def test_unreadable_metadata_withholds_only_its_conversation_and_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh = _key(cli, "marsh")
    mid, ref = _genuine(cli)
    conv, healthy = ref.split(":", 1)[0], _ref(cli, _conv(cli, HEALTHY), 0)
    (row,) = cli.query("SELECT metadata_json FROM conversations WHERE conv_id = ?", (conv,))
    assert {ref, healthy} <= _raw_refs(cli, "cache", marsh)
    for bad in MALFORMED:
        _write(cli.board, "UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
               (bad, conv))
        with closing(connect(cli.board, readonly=True)) as board:
            guard = EvidenceGuard.load(board, load_config(cli.root / "config.toml"), marsh)
            assert guard.conversation_blocked(board, conv)
            assert not guard.conversation_blocked(board, healthy.split(":", 1)[0])
        found = _raw_refs(cli, "cache", marsh)  # a named-project query
        assert ref not in found and healthy in found
        refused = cli.refused("show", ref)
        assert refused["details"]["rule"] == "evidence.withdrawn", refused
        assert cli("show", healthy)["text"] == HEALTHY
        assert _ids(_brief(cli, marsh)) == []
    _write(cli.board, "UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
           (row[0], conv))
    assert ref in _raw_refs(cli, "cache", marsh) and _ids(_brief(cli, marsh)) == [mid]


def test_restricted_aliases_linked_worktrees_and_remotes_withhold_from_every_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    marsh, lagoon = _key(cli, "marsh"), _key(cli, "lagoon")
    mid, ref = _genuine(cli)
    conv = ref.split(":", 1)[0]
    main = cli.root / f"{TERM}-main" / ".git"
    (main / "worktrees" / "wt").mkdir(parents=True)
    (main / "worktrees" / "wt" / "commondir").write_text("../..\n", encoding="utf-8")
    linked = cli.root / "wt"
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {main / 'worktrees' / 'wt'}\n", encoding="utf-8")
    remote = cli.root / "checkout"
    (remote / ".git").mkdir(parents=True)
    (remote / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = git@git.example.test:{TERM}/app.git\n', encoding="utf-8")
    layouts = ({"cwd": str(cli.root / f"{TERM}-portal")},  # an alias the report reads
               {"workspace_dir": str(linked)},  # a linked worktree of a restricted checkout
               {"workspace_root": str(remote)})  # a checkout whose remote is restricted
    for meta in layouts:
        _write(cli.board, "UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
               (json.dumps(meta), conv))
        _privacy(cli)  # positive control: the same layout, nothing restricted
        assert _ids(_brief(cli, marsh)) == [mid] and ref in _raw_refs(cli, "cache", marsh)
        _privacy(cli, f'restricted_terms = ["{TERM}"]')
        assert _ids(_brief(cli, marsh)) == []
        assert ref not in _raw_refs(cli, "cache", marsh)
        assert cli.refused("show", ref)["details"]["rule"] == "evidence.withdrawn"
        assert _ids(_brief(cli, lagoon)) != []  # unrelated knowledge stays readable


def _board(tmp_path: Path, rows: list[tuple[str, str, str]]) -> sqlite3.Connection:
    """A migrated board holding ``(conv, adapter, metadata_json)`` conversations."""
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(conn):
        for conv, adapter, meta in rows:
            conn.execute("INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, "
                         "kind, status, discovered_at) VALUES (?, ?, 'r', 'dir', 'READY', 'now')",
                         (f"s-{adapter}", adapter))
            conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                         "metadata_json) VALUES (?, ?, ?, 'app-0000abcd', ?)",
                         (conv, f"s-{adapter}", conv, meta))
    return conn


def _spy_git(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reads: list[str] = []
    read = guard_module.git_identity.__wrapped__

    def recorded(path: str) -> Any:
        reads.append(path)
        return read(path)

    monkeypatch.setattr(guard_module, "git_identity", SimpleNamespace(__wrapped__=recorded))
    return reads


def test_git_metadata_is_read_only_for_local_workspaces_of_trusted_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    (checkout / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = git@git.example.test:{TERM}/app.git\n', encoding="utf-8")
    reads = _spy_git(monkeypatch)
    there = json.dumps({"workspace_dir": str(checkout)})
    conn = _board(tmp_path, [
        ("local", "claude_code", there),  # an actual local workspace: its remote is judged
        ("export", "chatgpt_export", there),  # an untrusted export: path tokens only, no IO
        ("unc", "claude_code", json.dumps({"cwd": "\\\\fileserver\\share\\app"})),
        ("relative", "claude_code", json.dumps({"cwd": "app/src"})),
        ("urlhost", "claude_code", json.dumps({"cwd": "file://fileserver/share/app"})),
        ("none", "claude_code", "{}"),
        ("named", "chatgpt_export", json.dumps({"cwd": f"/work/{TERM}-portal"})),
    ])
    try:
        guard = EvidenceGuard.load(conn, AitopsyConfig(privacy=PrivacyConfig(
            restricted_terms=[TERM])), "app-0000abcd")
        verdicts = {c: guard.conversation_blocked(conn, c) for c in (
            "local", "export", "unc", "relative", "urlhost", "none", "named")}
    finally:
        conn.close()
    assert verdicts == {"local": True, "export": False, "unc": False, "relative": False,
                        "urlhost": False, "none": False, "named": True}
    assert reads == [normalize_workspace_path(str(checkout))]  # one read, one workspace


def test_report_and_workspace_scans_never_follow_export_or_network_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.commands.report_scope import ReportView
    from aitopsy.utilization.board_sessions import workspace_dirs

    hidden = tmp_path / "imported"
    local = tmp_path / "local"
    for folder in (hidden, local):
        (folder / ".git").mkdir(parents=True)
        (folder / ".git" / "config").write_text(
            f'[remote "origin"]\n\turl = git@git.example.test:{TERM}/app.git\n', encoding="utf-8")
    conn = _board(tmp_path, [
        ("bad", "chatgpt_export", json.dumps({"workspace_dir": str(hidden)})),
        ("relative", "claude_code", json.dumps({"cwd": "relative"})),
        ("network", "claude_code", json.dumps({"workspace_dir": "file://elsewhere/share"})),
        ("named", "chatgpt_export", json.dumps({"cwd": f"/work/{TERM}-portal"})),
        ("malformed", "claude_code", "{xx"),
        ("local", "claude_code", json.dumps({"workspace_dir": str(local)})),
    ])
    try:
        with immediate(conn):
            conn.execute("UPDATE source_stores SET root_path=? WHERE adapter_id='chatgpt_export'",
                         (str(hidden),))
        config = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=[TERM]))
        view = ReportView.load(conn, config)
        seen: list[Path] = []
        original_stat = Path.stat

        def watch(path: Path, *args: Any, **kwargs: Any) -> Any:
            if path == hidden or hidden in path.parents or path == Path("relative"):
                seen.append(path)
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", watch)
        assert not view.conversation_restricted("bad")
        assert not view.conversation_restricted("relative")
        assert not view.conversation_restricted("network")
        assert view.conversation_restricted("named")
        assert view.conversation_restricted("malformed")
        assert view.conversation_restricted("local")
        assert workspace_dirs(conn, matcher=view.matcher) == []
        assert not seen
    finally:
        conn.close()


def test_guard_caches_are_bounded_and_each_workspace_is_read_once_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [tmp_path / name for name in ("alpha", "beta", f"{TERM}-app", "gamma")]
    for space in spaces:
        (space / ".git").mkdir(parents=True)
    reads = _spy_git(monkeypatch)
    conn = _board(tmp_path, [(f"c{i}", "claude_code",
                              json.dumps({"workspace_dir": str(spaces[i % 4])}))
                             for i in range(40)])
    config = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=[TERM]))
    expected = [f"c{i}" for i in range(40) if i % 4 == 2]
    readable = sorted(normalize_workspace_path(str(s)) or "" for s in spaces
                      if TERM not in s.name)  # the restricted name needs no read at all

    def blocked(guard: EvidenceGuard) -> list[str]:
        return [f"c{i}" for i in range(40) if guard.conversation_blocked(conn, f"c{i}")]

    try:
        guard = EvidenceGuard.load(conn, config, "app-0000abcd")
        assert blocked(guard) == expected and blocked(guard) == expected
        assert sorted(reads) == readable  # once per distinct workspace in one request
        reads.clear()
        assert blocked(EvidenceGuard.load(conn, config, "app-0000abcd")) == expected
        assert sorted(reads) == readable  # the next request reads afresh: never stale
        # Tiny bounds: the caches never grow past them and every verdict stays the same.
        monkeypatch.setattr(guard_module, "CONVERSATIONS_CACHED", 8)
        monkeypatch.setattr(guard_module, "WORKSPACES_CACHED", 3)
        small = EvidenceGuard.load(conn, config, "app-0000abcd")
        for _ in range(2):
            assert blocked(small) == expected
            assert len(small._convs) <= 8 and len(small._spaces) <= 3
    finally:
        conn.close()


posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permission bits (root ignores them)")


@contextmanager
def _sealed(root: Path) -> Iterator[None]:
    modes = {p: stat.S_IMODE(p.lstat().st_mode) for p in [root, *root.rglob("*")]}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)
    try:
        yield
    finally:
        for item, mode in modes.items():
            item.chmod(mode)


@posix_user
def test_older_boards_and_a_sealed_copy_are_judged_without_raising_or_writing(
    tmp_path: Path,
) -> None:
    config = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=[TERM]))
    with closing(sqlite3.connect(tmp_path / "older.sqlite")) as older:  # no metadata, no stores
        older.execute("CREATE TABLE conversations (conv_id TEXT PRIMARY KEY, project_key TEXT)")
        older.executemany("INSERT INTO conversations VALUES (?, ?)",
                          [("c1", "app-0000abcd"), ("c2", f"{TERM}-app-0000abcd")])
        guard = EvidenceGuard.load(older, config, "app-0000abcd")
        assert [guard.conversation_blocked(older, c) for c in ("c1", "c2", "c3")] == [
            False, True, False]
        assert guard.conversation_project(older, "c1") == "app-0000abcd"
    with closing(sqlite3.connect(":memory:")) as bare:  # no conversation table at all
        assert not EvidenceGuard.load(bare, config, "x").conversation_blocked(bare, "c1")

    live = _board(tmp_path / "live", [
        ("ok", "claude_code", json.dumps({"workspace_dir": "/work/app"})),
        ("bad", "claude_code", '{"incomplete":'),
        ("named", "claude_code", json.dumps({"project_root": f"/work/{TERM}-app"}))])
    live.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    live.close()
    root = tmp_path / "copy"
    (root / "state").mkdir(parents=True)
    shutil.copy2(tmp_path / "live" / "state" / "blackboard.sqlite",
                 root / "state" / "blackboard.sqlite")
    with _sealed(root):
        before = sorted((p, p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*"))
        with closing(connect(root / "state" / "blackboard.sqlite", readonly=True)) as sealed:
            assert access_of(sealed) == SEALED
            guard = EvidenceGuard.load(sealed, config, "app-0000abcd")
            assert {c: guard.conversation_blocked(sealed, c) for c in ("ok", "bad", "named")} \
                == {"ok": False, "bad": True, "named": True}
        assert sorted((p, p.stat().st_mtime_ns, p.stat().st_size)
                      for p in root.rglob("*")) == before


# -- 9. run-time rule proposals ------------------------------------------------------------
def test_rule_proposals_skip_restricted_evidence_targets_and_claims_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    conv = _conv(cli, HEALTHY)
    span = _ref(cli, conv, 0)
    (row,) = cli.query("SELECT candidate_id FROM candidates WHERE conv_id = ?", (conv,))
    rules = {name: tmp_path / "rules" / name / "AGENTS.md"
             for name in ("plain", f"{TERM}-rules", "remote")}
    for path in rules.values():
        path.parent.mkdir(parents=True)
        path.write_text("# Rules\n\n- Keep the cache warm in src/cache.py before deploys.\n",
                        encoding="utf-8")
    (rules["remote"].parent / ".git").mkdir()
    (rules["remote"].parent / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = git@git.example.test:{TERM}/rules.git\n', encoding="utf-8")
    reads: list[str] = []
    read = tier0.read_target_text

    def spied(path: Path) -> Any:
        reads.append(str(path))
        return read(path)

    monkeypatch.setattr(tier0, "read_target_text", spied)

    def proposals(target: Path, config: AitopsyConfig | None, claim: str = HEALTHY) -> list[Any]:
        verdict = {"verdict": "COVERED_BUT_VIOLATED", "span_ref": span, "conv_id": conv,
                   "claim": claim, "target": f"AGENTS.md@{target.parent.name}#1",
                   "target_path": str(target)}
        with closing(connect(cli.board)) as conn:
            store = ObjectStore(conn, cli.state / "objects")
            return tier0.violation_events({"verdicts": {str(row[0]): verdict}}, store,
                                          config=config)

    restricted = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=[TERM]))
    (event,) = proposals(rules["plain"], restricted)  # positive control
    assert event.payload["patch_hash"] and reads == [str(rules["plain"])]
    reads.clear()
    assert proposals(rules[f"{TERM}-rules"], restricted) == []  # the target's path
    assert proposals(rules["remote"], restricted) == []  # the target checkout's remote
    assert proposals(rules["plain"], restricted, claim=f"Keep the {TERM} cache warm "
                     "in src/cache.py before deploys.") == []  # the claim names it
    marsh = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=["marsh"]))
    assert proposals(rules["plain"], marsh) == []  # the evidence's workspace
    assert reads == []  # no restricted rule file was ever read
    (unrestricted,) = proposals(rules[f"{TERM}-rules"], None)  # the built-in floor alone
    assert unrestricted.payload["patch_hash"]


RULE_TEXT = "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."


def _rule_world(base: Path, monkeypatch: pytest.MonkeyPatch, *, restrict_after_map: bool
                ) -> dict[str, Any]:
    """A rule restated in three sessions of a repo whose AGENTS.md already says it."""
    root = isolate(monkeypatch, base)
    cli = make_cli(root)
    repo = root / f"{TERM}-repo"
    repo.mkdir()
    agents = repo / "AGENTS.md"
    agents.write_text(f"# Repo rules\n\n- Keep diffs small and focused.\n- {RULE_TEXT}\n",
                      encoding="utf-8")
    for n, topic in enumerate(("cache", "settings", "plugin"), start=1):
        write_claude(root / "logs", _sid(n), repo, [
            ("user", f"Please fix the {topic} loader regression in src/demo/{topic}.py today"),
            ("assistant", f"I patched src/demo/{topic}.py and the {topic} loader is fixed now."),
            ("user", RULE_TEXT),
            ("assistant", f"Understood, rerunning the {topic} checks with that exact command."),
        ], day=n)

    def mapper(unit: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"kind": "rule", "claim": RULE_TEXT, "quote": RULE_TEXT,
                 "bucket": "general_dev", "anchors": ["--maxfail=1"],
                 "correction": "user had to repeat the maxfail rule"}
                for r in unit["turns"] if str(r["text"]) == RULE_TEXT]

    plan = cli("plan-run", "--root", str(root / "logs"), "--root", str(repo))
    drain(cli, mapper)
    if restrict_after_map:
        _privacy(cli, f'restricted_terms = ["{TERM}"]')
    before = agents.read_bytes()
    reads: list[Path] = []
    original_open = Path.open

    def watch(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == agents:
            reads.append(path)
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", watch)
        result = cli("run", "--plan", plan["plan_id"])
    assert bool(reads) is not restrict_after_map
    assert agents.read_bytes() == before  # no rule file is ever written
    friction = cli.query("SELECT COUNT(*) FROM friction_events WHERE detector_id = 'D12'")
    return {"run": result, "d12": int(friction[0][0])}


def test_run_time_rule_proposals_follow_the_operators_restrictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ordinary = _rule_world(tmp_path / "ordinary", monkeypatch, restrict_after_map=False)
    assert ordinary["run"]["store_diff"]["counts"].get("COVERED_BUT_VIOLATED") == 3
    (proposal,) = ordinary["run"]["compile"]["violation_proposals"]  # the positive control
    assert proposal["detector"] == "D12" and proposal["patch_hash"]
    restricted = _rule_world(tmp_path / "restricted", monkeypatch, restrict_after_map=True)
    assert restricted["run"]["store_diff"]["counts"].get("COVERED_BUT_VIOLATED", 0) == 0
    assert restricted["run"]["compile"]["violation_proposals"] == []
    assert restricted["d12"] == 0
