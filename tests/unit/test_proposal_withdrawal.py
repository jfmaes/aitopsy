"""Suppressed evidence withdraws proposals from every channel (real CLI, generated data).

Covers whole conversations and overlapping ranges, grouped evidence beyond the bounded
``evidence_json`` sample, a cached patch, an old (0.1.0-style) cached patch without
provenance, a cached biography rule, both reports (JSON and HTML), compaction selection and
an applied proposal that must stay revertible. Positive controls keep ordinary proposals
visible. No ``apply --commit`` runs; previews target isolated temporary roots.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from proposal_fixtures import Cli, full_run, isolate, make_cli, tree, workflow_turns, write_claude

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.config import load_config
from aitopsy.domain.policy import PrivacyLane
from aitopsy.mcp.briefing import _target, repo_briefing
from aitopsy.mcp.scope import Binding
from aitopsy.mcp.tools import ToolContext, ToolUnavailable
from aitopsy.paths import resolve_paths
from aitopsy.utilization.proposal_guard import ProposalGuard


def _write(cli: Cli, sql: str, params: tuple = ()) -> None:
    with closing(sqlite3.connect(cli.board)) as db, immediate(db):
        db.execute(sql, params)


def _skill(cli: Cli) -> dict:
    (prop,) = [p for p in cli("proposals", "list", "--limit", "50")["proposals"]
               if p["actuator_id"] in ("A3", "A4")]
    return prop


def _channels(cli: Cli, pid: str) -> list[str]:
    """Every channel that still shows ``pid`` (an empty list means fully withdrawn)."""
    seen = []
    if pid in json.dumps(cli("proposals", "list", "--limit", "200")):
        seen.append("list")
    for tier in ("--tier0", "--full"):
        report = cli("report", tier)
        html = Path(report["files"]["html"]).read_text(encoding="utf-8")
        if pid in json.dumps(report) + html:
            seen.append(tier)
    for argv in (("proposals", "show", pid), ("apply", "--proposal", pid, "--preview")):
        code, payload = cli.raw(*argv)
        if code == 0 or "src/catalog.py" in json.dumps(payload):
            seen.append(argv[0])
    return seen


def _seeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int = 3) -> tuple[Cli, Path]:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, repo = root / "logs", root / "catalog"
    for i in range(n):
        write_claude(home, f"wf-{i}", repo, workflow_turns(i), day=i + 1)
    full_run(cli, home)
    return cli, repo


def _tier0_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int) -> Cli:
    """``n`` sessions typing the same numbered request (Tier-0 only, no worker)."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    for i in range(n):
        prompt = (f"Validate the schema in src/catalog.py for ticket {100 + i} and run "
                  "pytest tests/test_catalog.py after each change.")
        write_claude(root / "logs", f"wf-{i}", root / "catalog",
                     workflow_turns(i, prompt), day=i + 1)
    cli("plan-run", "--root", str(root / "logs"))
    cli("report", "--tier0")
    return cli


def test_suppressing_a_conversation_withdraws_the_cached_skill_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, repo = _seeded(tmp_path, monkeypatch)
    prop = _skill(cli)
    target = tmp_path / "preview-root"
    target.mkdir()
    preview = cli("apply", "--proposal", prop["proposal_id"], "--root", str(target), "--preview")
    assert "SKILL.md" in preview["diff"] and not list(target.iterdir())
    (row,) = cli.query("SELECT patch_hash FROM utilization_proposals WHERE proposal_id = ?",
                       (prop["proposal_id"],))
    assert row["patch_hash"]  # the preview cached a patch that records its evidence
    assert _channels(cli, prop["proposal_id"]) == ["list", "--tier0", "--full", "proposals",
                                                   "apply"]
    conv = cli.query("SELECT conv_id FROM conversations ORDER BY conv_id")[0]["conv_id"]
    cli("suppress", "--conv-ids", conv, "--reason", "TIER0_COMPLIANCE")
    assert _channels(cli, prop["proposal_id"]) == []
    refusal = cli.refused("apply", "--proposal", prop["proposal_id"], "--preview")
    assert refusal["details"]["rule"] == "evidence.withdrawn"
    assert "src/catalog.py" not in json.dumps(refusal)
    assert not list(target.iterdir()) and tree(repo) == {}  # nothing written anywhere


@pytest.mark.parametrize("turns", ["0-1", "4-4", "5-5"], ids=["cited-prompt", "call", "result"])
def test_overlapping_range_beyond_the_evidence_sample_withdraws_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: str
) -> None:
    cli = _tier0_group(tmp_path, monkeypatch, 7)
    prop = _skill(cli)
    sample = json.loads(cli.query(
        "SELECT evidence_json FROM utilization_proposals WHERE proposal_id = ?",
        (prop["proposal_id"],))[0]["evidence_json"])
    assert len(sample) == 5
    cited = {ref.split(":", 1)[0] for ref in sample}
    beyond = [r["conv_id"] for r in cli.query("SELECT conv_id FROM conversations")
              if r["conv_id"] not in cited]
    assert beyond  # two members live only beyond the bounded sample
    # Positive control: a range that does not touch any cited member turn changes nothing.
    cli("suppress", "--evidence", f"{beyond[0]}:8-8", "--reason", "NOISE_COHORT")
    assert "list" in _channels(cli, prop["proposal_id"])
    # A range overlapping what a member outside the sample contributed (its cited prompt,
    # or the passing check the skill gate cites) withdraws the whole proposal.
    cli("suppress", "--evidence", f"{beyond[0]}:{turns}", "--reason", "TIER0_COMPLIANCE")
    assert _channels(cli, prop["proposal_id"]) == []


def test_old_cached_patch_without_provenance_is_never_served_after_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _repo = _seeded(tmp_path, monkeypatch)
    prop = _skill(cli)
    target = tmp_path / "preview-root"
    target.mkdir()
    cli("apply", "--proposal", prop["proposal_id"], "--root", str(target), "--preview")
    with closing(sqlite3.connect(cli.board)) as db:
        db.row_factory = sqlite3.Row
        store = ObjectStore(db, overflow_dir=cli.state / "objects")
        digest = db.execute("SELECT patch_hash FROM utilization_proposals WHERE proposal_id = ?",
                            (prop["proposal_id"],)).fetchone()[0]
        doc = store.get_json(digest)
        assert doc["evidence"]  # new patches record the evidence they were compiled from
        doc.pop("evidence")  # what a 0.1.0 board cached: no record of the compiled evidence
        legacy = store.put_json(doc, kind="patchset")
        with immediate(db):
            db.execute("UPDATE utilization_proposals SET patch_hash = ? WHERE proposal_id = ?",
                       (legacy, prop["proposal_id"]))
    shown = cli("proposals", "show", prop["proposal_id"])
    assert "SKILL.md" in shown["diff"]  # control: the legacy patch is still served while live
    member = json.loads(cli.query(
        "SELECT evidence_json FROM utilization_proposals WHERE proposal_id = ?",
        (prop["proposal_id"],))[0]["evidence_json"])[-1].split(":", 1)[0]
    cli("suppress", "--conv-ids", member, "--reason", "TIER0_COMPLIANCE")
    assert _channels(cli, prop["proposal_id"]) == []
    assert cli("proposals", "compact", "--dry-run")["withdrawn"] == 1  # never selected


def test_cached_biography_rule_and_applied_proposal_stay_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _repo = _seeded(tmp_path, monkeypatch)
    conv = cli.query("SELECT conv_id FROM conversations ORDER BY conv_id")[0]["conv_id"]
    span = cli.query("SELECT span_ref FROM candidates WHERE conv_id = ?", (conv,))[0]["span_ref"]
    bio = "I worked at SpringVista as an editor before moving into publishing."
    now = utc_now_iso()
    # A 0.1.0 board could hold a biography turned into a rule proposal: never show it again.
    _write(cli, "INSERT INTO friction_events (friction_id, detector_id, conv_id, severity, "
           "span_ref, payload_json, created_at) VALUES ('fx-bio', 'D4', ?, 0.6, ?, ?, ?)",
           (conv, span, json.dumps({"source": "tier1", "candidate_kind": "preference",
                                    "actuator": "A2", "claim": bio, "rule_id": "t1-bio",
                                    "kind": "SPEC_GAP"}), now))
    _write(cli, "INSERT INTO utilization_proposals (proposal_id, detector_id, actuator_id, "
           "title, opportunity_predicate, target_metric, guardrail_metric, context_token_cost, "
           "evidence_json, status, rank_score, created_at, updated_at) VALUES ('pr-bio', 'D4', "
           "'A2', 'D4->A2: address rule_id=t1-bio', 'D4[rule_id=t1-bio] in >= 1 session(s)', "
           "'t', 'g', 0, ?, 'OPEN', 99, ?, ?)", (json.dumps([span]), now, now))
    assert "pr-bio" not in json.dumps(cli("proposals", "list", "--limit", "200"))
    assert cli.refused("proposals", "show", "pr-bio")["details"]["rule"] == "proposal.personal"
    assert "SpringVista" not in json.dumps(cli.refused("apply", "--proposal", "pr-bio",
                                                       "--preview"))
    report = cli("report", "--full")
    assert "pr-bio" not in json.dumps(report) + Path(report["files"]["html"]).read_text()
    # An applied proposal whose evidence is later suppressed stays revertible: the refusal
    # names its journal, and ``revert`` only needs that journal.
    prop = _skill(cli)
    _write(cli, "UPDATE utilization_proposals SET status = 'APPLIED' WHERE proposal_id = ?",
           (prop["proposal_id"],))
    _write(cli, "INSERT INTO interventions (intervention_id, proposal_id, state, "
           "opportunity_signature, revert_bundle_hash, created_at, updated_at) VALUES "
           "('iv-j1', ?, 'SHADOW_ACTIVE', 'p', 'j1', ?, ?)", (prop["proposal_id"], now, now))
    cli("suppress", "--conv-ids", conv, "--reason", "TIER0_COMPLIANCE")
    refusal = cli.refused("proposals", "show", prop["proposal_id"])
    assert refusal["details"]["revert_hint"] == "aitopsy revert j1"
    assert cli.query("SELECT status FROM utilization_proposals WHERE proposal_id = ?",
                     (prop["proposal_id"],))[0]["status"] == "APPLIED"  # never mutated


def test_guard_is_reusable_and_keeps_unrelated_proposals_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _repo = _seeded(tmp_path, monkeypatch)
    with closing(sqlite3.connect(cli.board.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM utilization_proposals").fetchall()
        guard = ProposalGuard.load(db)
        assert rows and all(guard.visible(r) for r in rows)  # nothing is suppressed yet
        skill = next(r for r in rows if r["actuator_id"] in ("A3", "A4"))
        members = {m["conv_id"] for m in guard.members(skill)}
    assert len(members) == 3  # the whole group, not just the cited sample


def test_tier0_report_preserves_project_and_refreshes_open_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _tier0_group(tmp_path, monkeypatch, 3)
    pid = _skill(cli)["proposal_id"]
    project = cli.query("SELECT project_key FROM conversations LIMIT 1")[0]["project_key"]
    _write(cli, "UPDATE utilization_proposals SET rank_score=-1, project_key=NULL "
                "WHERE proposal_id=?", (pid,))
    cli("report", "--tier0")
    row, = cli.query("SELECT * FROM utilization_proposals WHERE proposal_id=?", (pid,))
    assert row["project_key"] == project
    assert row["rank_score"] != -1
    assert _skill(cli)["proposal_id"] == pid


def test_group_suppression_withdraws_briefing_feedback_and_intervention_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _tier0_group(tmp_path, monkeypatch, 7)
    pid = _skill(cli)["proposal_id"]
    project = cli.query("SELECT project_key FROM conversations LIMIT 1")[0]["project_key"]
    _write(cli, "UPDATE utilization_proposals SET project_key=?, privacy_lane='local_only' "
                "WHERE proposal_id=?", (project, pid))
    row, = cli.query("SELECT * FROM utilization_proposals WHERE proposal_id=?", (pid,))
    cited = {ref.split(":", 1)[0] for ref in json.loads(row["evidence_json"])}
    outside = next(c["conv_id"] for c in cli.query("SELECT conv_id FROM conversations")
                   if c["conv_id"] not in cited)
    now = utc_now_iso()
    _write(cli, "INSERT INTO interventions (intervention_id, proposal_id, state, "
                "opportunity_signature, created_at, updated_at) VALUES "
                "('iv-sampled', ?, 'SHADOW_ACTIVE', 'p', ?, ?)", (pid, now, now))
    paths = resolve_paths(state_dir=cli.state, config=cli.root / "config.toml")
    with closing(sqlite3.connect(cli.board.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        ctx = ToolContext(Binding(project, PrivacyLane.LOCAL_ONLY), paths,
                          load_config(paths.config_file), board=db)
        assert pid in {p["id"] for p in repo_briefing(ctx)[0]["utilization_proposals"]}
        assert _target(ctx, db, "iv-sampled")[0] == "intervention"
        assert cli("interventions", "list")["interventions"][0]["title"] == row["title"]
        cli("suppress", "--evidence", f"{outside}:4-5", "--reason", "TIER0_COMPLIANCE")
        assert pid not in {p["id"] for p in repo_briefing(ctx)[0]["utilization_proposals"]}
        with pytest.raises(ToolUnavailable):
            _target(ctx, db, "iv-sampled")
        hidden = cli("interventions", "list")["interventions"][0]
        assert hidden["title"] is None and hidden["project_key"] is None
        assert hidden["withheld"] and hidden["intervention_id"] == "iv-sampled"
