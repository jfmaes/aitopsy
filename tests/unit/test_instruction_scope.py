"""D12 instruction scope: an unrelated or unknown directory is never anyone's policy.

Only the user's home (and its user-level harness directories) is global; an instruction
file applies to exactly the recorded workspace it lives in. Same-named files in different
workspaces get different item ids and rule ids. Includes a dedicated negative case through
the real CLI with a synthetic pull worker.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from proposal_fixtures import drain, isolate, make_cli, quoting, write_claude

from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import workspace_path
from aitopsy.pipeline.store_diff import (
    GLOBAL_SCOPE,
    instruction_tag,
    run_store_diff,
    scoped_instruction_paths,
)

RULE = "I already told you to run pytest on src/cache.py before archiving each catalog update."


def test_recorded_drive_is_translated_only_for_native_file_access() -> None:
    mount = "/mnt/d/Example Project/catalog"
    assert workspace_path(mount, platform="win32") == Path("d:/Example Project/catalog")
    assert workspace_path(mount, platform="linux") == Path(mount)
    assert workspace_path("/mnt/data/repo", platform="win32") == Path("/mnt/data/repo")
    assert project_key_for_path(mount) == project_key_for_path("D:/Example Project/catalog")


def test_scopes_follow_demonstrable_applicability(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    (home / ".claude").mkdir(parents=True)
    (home / "AGENTS.md").write_text("global rule text here\n", encoding="utf-8")
    (home / ".claude" / "CLAUDE.md").write_text("user level rule text\n", encoding="utf-8")
    a, b = tmp_path / "x" / "repo", tmp_path / "y" / "repo"
    for repo in (a, b):
        repo.mkdir(parents=True)
        (repo / "AGENTS.md").write_text("same named file rule\n", encoding="utf-8")
    scopes = {str(p): s for p, s in scoped_instruction_paths([home, home / ".claude", a, b])}
    assert scopes[str(home / "AGENTS.md")] == GLOBAL_SCOPE
    assert scopes[str(home / ".claude" / "CLAUDE.md")] == GLOBAL_SCOPE
    assert scopes[str(a / "AGENTS.md")] == project_key_for_path(str(a.resolve()))
    assert instruction_tag(a / "AGENTS.md") != instruction_tag(b / "AGENTS.md")


def _board_with_claim(tmp_path: Path, workspace: Path) -> sqlite3.Connection:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    key = project_key_for_path(str(workspace.resolve()))
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'synthetic', 'r', 'jsonl_dir', 'READY', 'n')")
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key) "
                     "VALUES ('c1', 'st', 'c1', ?)", (key,))
        conn.execute("INSERT INTO runs (run_id, status, plan_json, created_at) "
                     "VALUES ('r1', 'FROZEN', '{}', 'n')")
        conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                     "segment_count, updated_at) VALUES ('r1', 'c1', 'MAPPED_SIGNAL', 2, 1, 'n')")
        conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                     "turn_end, state, updated_at) VALUES ('r1', 'c1', 0, 0, 1, "
                     "'MAPPED_SIGNAL', 'n')")
        conn.execute("INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, "
                     "claim, quote, span_ref, project_key, created_at) VALUES ('k1', 'r1', 'c1', "
                     "0, 'rule', ?, ?, 'c1:0-0#0-4@00000000', ?, 'n')", (RULE, RULE, key))
    return conn


@pytest.mark.parametrize("where", ["unrelated", "parent", "own"])
def test_store_diff_never_borrows_an_unrelated_root(tmp_path: Path, where: str) -> None:
    alpha = tmp_path / "alpha"
    (alpha / "src").mkdir(parents=True)
    beta = tmp_path / "beta"
    beta.mkdir()
    workspace = alpha / "src" if where == "parent" else alpha
    holder = {"unrelated": beta, "parent": alpha, "own": alpha}[where]
    (holder / "AGENTS.md").write_text(RULE + "\n", encoding="utf-8")
    conn = _board_with_claim(tmp_path, workspace)
    try:
        diff = run_store_diff(conn, "r1", roots=[beta, alpha])
    finally:
        conn.close()
    verdict = diff["verdicts"]["k1"]
    if where == "own":
        assert verdict["verdict"] == "COVERED_BUT_VIOLATED"
        assert verdict["target_path"] == str(alpha / "AGENTS.md")
    else:  # conservative NOVEL beats a rule patch aimed at the wrong directory
        assert verdict["verdict"] == "NOVEL" and diff["store_items"] == 0


def test_unrelated_root_never_yields_a_rule_patch_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    alpha, beta = root / "alpha", root / "beta"
    beta.mkdir()
    (beta / "AGENTS.md").write_text(RULE + "\n", encoding="utf-8")
    before = (beta / "AGENTS.md").read_bytes()
    write_claude(root / "logs", "s1", alpha, [("user", RULE), ("assistant", "Checking.")], day=1)
    plan = cli("plan-run", "--root", str(root / "logs"), "--root", str(beta),
               "--root", str(alpha))
    drain(cli, quoting(RULE, "knowledge_doc", anchors=("src/cache.py",)))
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED"
    assert run["store_diff"]["counts"] == {"NOVEL": 1}
    for prop in cli("proposals", "list", "--limit", "50")["proposals"]:
        shown = cli("proposals", "show", prop["proposal_id"])
        assert shown.get("default_root") != str(beta.resolve())
        assert prop["detector_id"] != "D12"
    assert (beta / "AGENTS.md").read_bytes() == before
    rows = cli.query("SELECT payload_json FROM friction_events WHERE detector_id = 'D12'")
    assert not [r for r in rows if json.loads(r["payload_json"]).get("patch_hash")]


def test_own_workspace_rule_patch_is_rooted_there(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    alpha = root / "alpha"
    alpha.mkdir()
    (alpha / "AGENTS.md").write_text(RULE + "\n", encoding="utf-8")
    write_claude(root / "logs", "s1", alpha, [("user", RULE), ("assistant", "Checking.")], day=1)
    plan = cli("plan-run", "--root", str(root / "logs"), "--root", str(alpha))
    drain(cli, quoting(RULE, "knowledge_doc", anchors=("src/cache.py",)))
    assert cli("run", "--plan", plan["plan_id"])["store_diff"]["counts"] == {
        "COVERED_BUT_VIOLATED": 1}
    (d12,) = [p for p in cli("proposals", "list")["proposals"] if p["detector_id"] == "D12"]
    assert cli("proposals", "show", d12["proposal_id"])["default_root"] == str(alpha.resolve())


def test_tier0_rule_predicates_govern_only_their_own_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.utilization.rule_sources import load_workspace_rule_predicates

    root = isolate(monkeypatch, tmp_path)
    alpha, beta, home = root / "alpha", root / "beta", Path.home()
    assert home.is_relative_to(root)
    for where, text in ((alpha, "- Never run `git push --force` here.\n"),
                        (beta, "- Never run `make deploy` from a laptop.\n"),
                        (home, "- Never run `rm -rf build` without asking.\n")):
        where.mkdir(exist_ok=True)
        (where / "AGENTS.md").write_text(text, encoding="utf-8")
    conn = _board_with_claim(tmp_path, alpha)
    try:
        preds = load_workspace_rule_predicates([alpha, beta, home], conn=conn)
    finally:
        conn.close()
    scopes = {p.commands[0]: p.scope for p in preds}
    assert scopes == {"git push --force": project_key_for_path(str(alpha.resolve())),
                      "rm -rf build": None}  # beta is no recorded workspace: no policy
    alpha_rule = next(p for p in preds if p.scope)
    assert alpha_rule.applies_to(alpha_rule.scope) and not alpha_rule.applies_to("beta-1234")
