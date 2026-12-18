"""Wave 5E cross-wave seams: store-isolated unknown taint, CRLF-safe D12 patches, patched
D12 dedup of Tier-1 rule events, shared probe/ingest roots, and pilot re-packing."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from test_pipeline_runner import LONG, SESSION_A, SESSION_B, SHORT, _session

from aitopsy.board.interventions import record_friction
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.discovery import override_roots
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.errors import UsageError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import claim_work, execute_run, plan_run
from aitopsy.pipeline.ingest import discovery_roots
from aitopsy.pipeline.tier0 import _drop_covered, violation_events
from aitopsy.policy.taint import (
    UNKNOWN_PROJECT,
    TaintLabel,
    flow_violation,
    is_unknown_compartment,
)

STORE_UNKNOWN = f"{UNKNOWN_PROJECT}:store-1"


@pytest.mark.parametrize("project", [UNKNOWN_PROJECT, STORE_UNKNOWN, None])
def test_store_isolated_unknown_compartments_fail_closed(project: str | None) -> None:
    assert is_unknown_compartment(project) and not is_unknown_compartment("demo-1234abcd")
    label = TaintLabel.from_provenance(project)
    assert label.lane is PrivacyLane.PRIVATE  # no lane + unknown provenance -> private
    local = TaintLabel(PrivacyLane.LOCAL_ONLY, project or UNKNOWN_PROJECT)
    rule = flow_violation(local, destination_lane=PrivacyLane.LOCAL_ONLY,
                          destination_project=local.project_id)
    assert rule == "taint.unknown_provenance"
    assert flow_violation(local, destination_lane=PrivacyLane.PRIVATE,
                          destination_project=local.project_id) is None


def test_violation_events_patch_crlf_rules_and_dedupe_tier1(tmp_path: Path) -> None:
    agents = tmp_path / "AGENTS.md"
    agents.write_bytes(b"# Rules\r\n\r\n- Keep diffs small.\r\n")
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    try:
        store = ObjectStore(conn, tmp_path / "objects")
        diff = {"verdicts": {"cand-1": {
            "verdict": "COVERED_BUT_VIOLATED", "span_ref": "c1:0-0#0-4@00000000",
            "target": "rule-1", "target_path": str(agents), "claim": "Keep diffs small.",
            "conv_id": "c1"}}}
        (event,) = violation_events(diff, store)
        doc = store.get_json(event.payload["patch_hash"])
        (patch,) = doc["patches"]
        assert patch["base_hash"] == hashlib.sha256(agents.read_bytes()).hexdigest()
        assert event.payload["candidate_id"] == "cand-1"
        record_friction(conn, event)
        dup = FrictionEvent("fx_t1", DetectorId.D4, "c1", 0.6, payload={
            "source": "tier1", "candidate_id": "cand-9", "claim": "keep  DIFFS small."})
        other = FrictionEvent("fx_t2", DetectorId.D4, "c1", 0.6, payload={
            "source": "tier1", "candidate_id": "cand-2", "claim": "Run make lint first."})
        tier0 = FrictionEvent("fx_t0", DetectorId.D10, "c1", 0.5, payload={})
        assert _drop_covered(conn, [dup, other, tier0]) == [other, tier0]
    finally:
        conn.close()


def test_probe_and_ingest_share_override_roots(tmp_path: Path) -> None:
    cfg = config_from_mapping({"sources": {"roots": [str(tmp_path / "configured")],
                                           "exclude": ["*.tmp"]}})
    roots = [tmp_path / "a", tmp_path / "b"]
    ingest_roots = discovery_roots(cfg, roots)
    assert ingest_roots == override_roots(cfg.sources, roots)
    assert ingest_roots.home == str(roots[0]) and str(roots[1]) in ingest_roots.extra_roots
    assert str(tmp_path / "configured") not in ingest_roots.all_roots()  # hermetic
    with pytest.raises(UsageError):
        discovery_roots(cfg, [])


def test_pull_mode_pilot_repacks_the_admitted_slice(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-demo"
    _session(proj / f"{SESSION_A}.jsonl", SESSION_A, LONG)
    _session(proj / f"{SESSION_B}.jsonl", SESSION_B, SHORT)
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
    conn = open_board(paths.board_path)
    try:
        plan = plan_run(conn, paths, cfg, roots=[home])
        out = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], pilot=True)
        assert out["status"] == "AWAITING_WORKERS"
        states = dict(conn.execute(
            "SELECT state, COUNT(*) FROM segment_ledger GROUP BY state").fetchall())
        assert states == {"EXCLUDED_BUDGET_DEFERRED": 1, "PENDING": 1}
        lease = claim_work(conn, paths, cfg, worker_id="pilot-worker")
        assert lease is not None  # the admitted unit was re-packed, not stranded
        assert _pending_unpacked(conn) == 0
    finally:
        conn.close()
    assert AitopsyConfig().inference.worker_lane == "cloud"


def _pending_unpacked(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM segment_ledger WHERE state = 'PENDING' "
                            "AND pack_id IS NULL").fetchone()[0])
