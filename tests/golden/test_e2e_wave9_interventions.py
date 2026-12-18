"""Golden W9-3: consented apply freezes the observation spec; list/evaluate stay advisory."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pytest

from aitopsy import cli
from aitopsy.actuators.diffing import file_patch
from aitopsy.board import interventions as iv
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.interventions_cmd import run_interventions
from aitopsy.commands.proposals_apply import patch_set_to_doc
from aitopsy.config import AitopsyConfig
from aitopsy.domain.change import PatchSet
from aitopsy.domain.utilization import ActuatorId, DetectorId, Proposal
from aitopsy.errors import UsageError, exit_code_for
from aitopsy.paths import resolve_paths
from aitopsy.utilization.observation_match import build_observation_spec

SPEC = build_observation_spec("D1", "command=git status", [{"command": "git status"}],
                              project_key="proj-g")


def _run(state: Path, *argv: str) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run([*argv, "--json", "--state-dir", str(state)], out=out, err=err)
    return code, json.loads(out.getvalue())


def _seed(state: Path, root: Path) -> None:
    target = root / "settings.json"
    target.write_text('{"allow": []}\n', encoding="utf-8")
    original = target.read_bytes().decode("utf-8")
    patch = file_patch("settings.json", original, '{"allow": ["git status"]}\n')
    conn = open_board(state / "blackboard.sqlite")
    try:
        digest = ObjectStore(conn).put_json(patch_set_to_doc(PatchSet("ps-g", "prop-g", (patch,))))
        iv.create_proposal(
            conn,
            Proposal("prop-g", DetectorId.D1, ActuatorId.A1, "Allow git status",
                     "D1[command=git status] in >= 2 session(s)", "prompts_per_session",
                     "denied_commands", 12, patch_hash=digest),
            rank_score=0.9, project_key="proj-g", privacy_lane="local_only",
            observation_spec=SPEC,
        )
    finally:
        conn.close()


def _ns(action: str, ident: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(action=action, intervention_id=ident)


def test_apply_freezes_spec_and_lists_activation_and_feedback(tmp_path: Path) -> None:
    state, root = tmp_path / "state", tmp_path / "harness"
    root.mkdir()
    open_board(state / "blackboard.sqlite").close()
    _seed(state, root)
    code, payload = _run(state, "apply", "--proposal", "prop-g", "--commit", "--root", str(root))
    assert code == 0, payload
    iid = payload["data"]["intervention_id"]
    ctx = cli.CommandContext(resolve_paths(state), AitopsyConfig(), True)
    conn = open_board(state / "blackboard.sqlite")
    try:
        row = conn.execute("SELECT state, applied_at, regime_json FROM interventions").fetchone()
        assert row["state"] == "SHADOW_ACTIVE" and row["applied_at"]
        assert json.loads(row["regime_json"]) == SPEC  # frozen preregistered spec
        with immediate(conn):
            for verdict, n in (("helpful", 2), ("stale", 1)):
                for k in range(n):
                    conn.execute(
                        "INSERT INTO agent_feedback (feedback_id, project_key, privacy_lane, "
                        "target_kind, target_id, verdict, note, created_at) "
                        "VALUES (?, 'proj-g', 'local_only', 'intervention', ?, ?, 'n', 'now')",
                        (hashlib.sha256(f"{verdict}{k}".encode()).hexdigest(), iid, verdict))
        iv.observe(conn, iid, successes=1, failures=0, conv_id=None)
        applied = row["applied_at"]
    finally:
        conn.close()
    listed = run_interventions(_ns("list"), ctx)
    assert listed["count"] == 1
    (item,) = listed["interventions"]
    assert item["activated_at"] == applied and item["project_key"] == "proj-g"
    assert item["feedback"] == {"stale": 1, "helpful": 2, "harmful": 0}
    assert item["observations"] == {"treated_n": 1, "baseline_n": 0}
    evaluated = run_interventions(_ns("evaluate", iid), ctx)
    assert evaluated["evaluated"] == 1 and evaluated["advisory"]
    (rec,) = evaluated["items"]
    assert rec["recommended"] is None and (rec["treated_n"], rec["baseline_n"]) == (1, 0)
    for action in ("list", "evaluate"):
        with pytest.raises(UsageError) as err:
            run_interventions(_ns(action, "iv-unknown"), ctx)
        assert exit_code_for(err.value) == 2
    with pytest.raises(UsageError):
        run_interventions(_ns("promote"), ctx)
    conn = open_board(state / "blackboard.sqlite")
    try:
        assert conn.execute("SELECT state FROM interventions").fetchone()[0] == "SHADOW_ACTIVE"
    finally:
        conn.close()
