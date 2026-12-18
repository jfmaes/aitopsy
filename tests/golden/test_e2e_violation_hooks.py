"""Golden ``COVERED_BUT_VIOLATED`` round-trip: AGENTS.md rule -> D12 -> apply/revert -> hook."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import fixture_recipes as fr
import golden_driver as gd

from aitopsy.actuators import HookSpec, apply_engine, compile_hook
from aitopsy.actuators.hook_compiler import coverage_from_events
from aitopsy.board.objects import ObjectStore
from aitopsy.commands._common import update_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import DetectorId, FrictionEvent

TOPICS = (("cache", "cache"), ("settings", "settings"), ("plugin", "plugins"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _d12_events(board: Path) -> list[FrictionEvent]:
    conn = sqlite3.connect(f"file:{board}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT friction_id, conv_id, severity, span_ref, payload_json FROM friction_events "
            "WHERE detector_id = 'D12' ORDER BY friction_id"
        ).fetchall()
    finally:
        conn.close()
    return [
        FrictionEvent(fid, DetectorId.D12, conv, float(sev),
                      span_ref=SpanRef.parse(ref) if ref else None, payload=json.loads(payload))
        for fid, conv, sev, ref, payload in rows
    ]


def test_covered_but_violated_rule_round_trip_and_hook_safeguard(tmp_path: Path) -> None:
    home, repo = tmp_path / "home", fr.demo_repo(tmp_path / "repo")
    for i, (topic, module) in enumerate(TOPICS):
        session = f"eeeeeeee-0000-4000-8000-00000000e00{i}"
        # The sessions run *in* the repository whose AGENTS.md they violate. (The fixture used
        # to record a nonexistent ``/work/demo`` cwd, which only matched because any unknown
        # root was treated as global policy; an unrelated root now applies to nobody.)
        fr.claude_session(home, session, fr.violation_dialog(topic, module), cwd=str(repo))
    agents = repo / "AGENTS.md"
    original = agents.read_bytes()
    cli = gd.Cli(tmp_path / "state", tmp_path / "config.toml")
    cli("answer", "bootstrap_ack", "yes")
    update_config(cli.config, gd.LOCAL_PULL)

    _plan, run = gd.mode_a(cli, home, repo)
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    assert run["verify"]["accounting"]["UNACCOUNTED"] == 0
    assert run["store_diff"]["counts"] == {"COVERED_BUT_VIOLATED": len(TOPICS)}
    # Store-diff is advisory: the rule already in AGENTS.md is reported, never vetoed.
    assert run["compile"]["artifacts"].get("advisory_existing") == 1
    assert "skipped_existing" not in run["compile"]["artifacts"]
    (prop,) = run["compile"]["violation_proposals"]
    assert prop["detector"] == "D12" and prop["actuator"] == "A2" and prop["patch_hash"]

    # The stored patch_hash names a real, digest-verified patch document.
    board = cli.state_dir / "blackboard.sqlite"
    conn = sqlite3.connect(board)
    conn.row_factory = sqlite3.Row
    try:
        doc = ObjectStore(conn, cli.state_dir / "objects").get_json(prop["patch_hash"])
    finally:
        conn.close()
    assert doc["format"] == "aitopsy.patchset.v1" and doc["root"] == str(repo.resolve())
    (patch,) = doc["patches"]
    assert patch["target"] == "AGENTS.md" and patch["base_hash"] == _sha(agents)

    listed = cli("proposals", "list", "--status", "OPEN")["proposals"]
    assert prop["proposal_id"] in {p["proposal_id"] for p in listed}
    shown = cli("proposals", "show", prop["proposal_id"])
    assert shown["targets"] == ["AGENTS.md"] and "maxfail" in shown["diff"]

    preview = cli("apply", "--proposal", prop["proposal_id"], "--preview")
    assert preview["ok"] and preview["writes"] == 0 and preview["conflicts"] == []
    assert agents.read_bytes() == original
    commit = cli("apply", "--proposal", prop["proposal_id"], "--commit")
    assert commit["targets"] == ["AGENTS.md"] and _sha(agents) == patch["new_hash"]
    assert b"IMPORTANT" in agents.read_bytes()
    again = cli("apply", "--proposal", prop["proposal_id"], "--commit", expect=2)
    assert "APPLIED" in again["error"]["message"]
    reverted = cli("revert", commit["journal_id"])
    assert reverted["restored"] == ["AGENTS.md"] and agents.read_bytes() == original
    statuses = {p["proposal_id"]: p["status"] for p in cli("proposals", "list")["proposals"]}
    assert statuses[prop["proposal_id"]] == "REVERTED"

    # Hook safeguard synthesis from the pipeline's own D12 friction evidence.
    events = _d12_events(board)
    rule_id = str(events[0].payload["rule_id"])
    coverage, violations, sessions = coverage_from_events(events, rule_id)
    assert (coverage, violations, sessions) == ("COVERED_BUT_VIOLATED", 3, 3)
    spec = HookSpec(
        hook_id="require_maxfail", rule_id=rule_id, event="stop", predicate="require",
        pattern=r"pytest -q --maxfail=1", message=fr.RULE_TEXT,
        allow_examples=("ran uv run pytest -q --maxfail=1 and the loader is fixed",),
        block_examples=("the loader is fixed, all tests pass",),
    )
    hook = compile_hook(spec, proposal_id=prop["proposal_id"], coverage=coverage,
                        violations=violations, sessions=sessions)
    hooks_root = tmp_path / "harness"
    receipt = apply_engine.apply(hook.compiled.patch_set, tmp_path / "hook-journal", commit=True,
                                 root=hooks_root)
    script, paired = hooks_root / hook.script_path, hooks_root / hook.test_path
    for text, expected in (("loader is fixed", 2), ("ran pytest -q --maxfail=1 first", 0)):
        proc = subprocess.run([sys.executable, str(script)], input=json.dumps({"transcript": text}),
                              capture_output=True, text=True, timeout=60, check=False)
        assert proc.returncode == expected, (text, proc.stderr)
    replay = subprocess.run([sys.executable, str(paired)], capture_output=True, text=True,
                            timeout=120, check=False, cwd=paired.parent)
    assert replay.returncode == 0, replay.stderr
    apply_engine.revert(receipt.journal_id, tmp_path / "hook-journal", root=hooks_root)
    assert not script.exists() and not paired.exists()
    assert cli("verify", "--level", "all")["ok"]
