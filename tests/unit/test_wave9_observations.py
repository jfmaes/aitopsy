"""Wave 9 W9-3: observational.v1 matching, keyed observations, arms, provenance, loop."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from aitopsy.board import interventions as iv
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import (
    ActuatorId,
    DetectorId,
    FrictionEvent,
    InterventionState,
    Proposal,
)
from aitopsy.errors import UsageError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.tier0 import persist_proposals, violation_events
from aitopsy.utilization.evaluator import LoopPolicy, decide
from aitopsy.utilization.observation_loop import evaluate_interventions, observe_completed_run
from aitopsy.utilization.observation_match import (
    build_observation_spec,
    explain_session,
    match_session,
    pattern_hash,
)

ACT = "2026-06-01T12:00:00+00:00"
CMD = "npm run build"
PROPOSAL = Proposal("pr-w9", DetectorId.D11, ActuatorId.A3, "D11->A3: npm build",
                    "D11[command=npm run build] in >= 1 session(s)",
                    "repeated_identical_failures", "hook_override_rate", 60)


def _spec(project: str | None = "proj-a", pattern: str = f"command={CMD}") -> dict:
    return build_observation_spec("D11", pattern, [{"command": CMD}], ["build"],
                                  project_key=project)


def _sess(conv: str = "cx", *, recurred: bool = False, **extra: object) -> dict:
    base = {"conv_id": conv, "project_key": "proj-a", "task_class": "build",
            "outcome": "resolved", "model": "m1",
            "friction_patterns": [pattern_hash("D11", f"command={CMD}")] if recurred else []}
    return {**base, **extra}


EVENTS = [{"author_kind": "tool_call", "text": "", "meta": {"command": "npm   run build"}}]


def _explain(spec: dict, session: dict, start: str, end: str, events=EVENTS):
    return explain_session(spec, session, activated_at=ACT, started_at=start, ended_at=end,
                           events=events)


# -- observational.v1 matching ------------------------------------------------------------
def test_spec_keeps_only_signatures_and_marks_unsupported_predicates() -> None:
    spec = _spec()
    assert spec["schema"] == "observational.v1" and spec["measurable"]
    assert CMD not in json.dumps(spec) and spec["predicates"]["task_class"] == "build"
    fam = build_observation_spec("D1", "family=git status", [{"family": "git status"}])
    assert not fam["measurable"] and fam["reason"] == "unsupported_predicate"
    rule = build_observation_spec("D12", "rule_id=r1", [{"rule_id": "r1"}])
    assert not rule["measurable"]  # no declared relevance predicate -> unmeasurable
    ruled = build_observation_spec("D12", "rule_id=r1", [{"rule_id": "r1",
                                                          "rule_paths": ["src/*.py"]}])
    assert ruled["measurable"] and ruled["predicates"]["rule_paths"] == ["src/*.py"]
    obs, why = _explain(fam | {"project_key": "proj-a"}, _sess(),
                        "2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z")
    assert obs is None and why == "unmeasurable"


def test_arms_and_exclusions() -> None:
    spec = _spec()
    base = _explain(spec, _sess("b1", recurred=True), "2026-05-20T10:00:00Z",
                    "2026-05-20T11:00:00+00:00")[0]
    assert base is not None and (base.arm, base.recurred, base.failures) == ("baseline", True, 1)
    treated = _explain(spec, _sess("t1"), "2026-06-01T12:00:01Z", "2026-06-01T13:00:00Z")[0]
    assert treated is not None and (treated.arm, treated.successes) == ("treated", 1)
    assert treated.reason == "no_recurrence"
    cases = {
        "straddles_activation": ("2026-06-01T11:00:00Z", "2026-06-01T13:00:00Z", _sess()),
        "time_ambiguous": ("2026-06-02T00:00:00", "2026-06-02T01:00:00", _sess()),
        "time_missing": (None, "2026-06-02T01:00:00Z", _sess()),
        "outside_window": ("2026-04-01T00:00:00Z", "2026-04-01T01:00:00Z", _sess()),
        "time_invalid": ("2026-06-03T00:00:00Z", "2026-06-02T00:00:00Z", _sess()),
        "outcome_unknown": ("2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                            _sess(outcome="unknown")),
        "project_mismatch": ("2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                             _sess(project_key="proj-b")),
        "task_class_mismatch": ("2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                                _sess(task_class="docs")),
        "window_incomplete": ("2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                              _sess(observed_until="2026-06-02T00:30:00Z")),
        "regime_inactive": ("2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                            _sess(regime_ended_at="2026-06-02T00:30:00Z")),
    }
    for reason, (start, end, sess) in cases.items():
        obs, why = _explain(spec, sess, start, end)
        assert obs is None and why == reason, reason


def test_quiet_sessions_and_unscoped_specs_are_never_counted() -> None:
    quiet = [{"author_kind": "human_typed", "text": "npm run build please", "meta": {}}]
    obs, why = _explain(_spec(), _sess(), "2026-06-02T00:00:00Z", "2026-06-02T01:00:00Z",
                        events=quiet)
    assert obs is None and why == "no_opportunity"  # prose never counts as a command
    obs, why = _explain(_spec(project=None), _sess(), "2026-06-02T00:00:00Z",
                        "2026-06-02T01:00:00Z")
    assert obs is None and why == "unscoped"
    prompt = build_observation_spec("D2", "prompt=run the <n> checks", [{}],
                                    project_key="proj-a")
    typed = [{"author_kind": "human_typed", "text": "Run the 3 checks!", "meta": {}}]
    pasted = [{"author_kind": "human_pasted", "text": "Run the 3 checks!", "meta": {}}]
    assert match_session(prompt, _sess(), activated_at=ACT, started_at="2026-06-02T00:00:00Z",
                         ended_at="2026-06-02T00:10:00Z", events=typed) is not None
    assert match_session(prompt, _sess(), activated_at=ACT, started_at="2026-06-02T00:00:00Z",
                         ended_at="2026-06-02T00:10:00Z", events=pasted) is None


# -- keyed observations -------------------------------------------------------------------
def _intervention(board: sqlite3.Connection, ident: str = "iv-w9", *,
                  spec: dict | None = None, state=InterventionState.SHADOW_ACTIVE) -> None:
    if board.execute("SELECT 1 FROM utilization_proposals WHERE proposal_id = 'pr-w9'"
                     ).fetchone() is None:
        iv.create_proposal(board, PROPOSAL, project_key="proj-a", privacy_lane="local_only",
                           observation_spec=spec or _spec())
    iv.start_intervention(board, ident, "pr-w9", opportunity_signature="D11:npm")
    iv.transition(board, ident, state)


def test_session_observation_dedup_and_conflict(board: sqlite3.Connection) -> None:
    _intervention(board)
    stats, status = iv.observe_session(board, "iv-w9", successes=1, failures=0, conv_id="c1")
    assert status == "recorded" and (stats.alpha, stats.observations) == (2.0, 1)
    again, status = iv.observe_session(board, "iv-w9", successes=1, failures=0, conv_id="c1")
    assert status == "duplicate" and again.alpha == 2.0
    clash, status = iv.observe_session(board, "iv-w9", successes=0, failures=1,
                                       arm="baseline", conv_id="c1")
    assert status == "conflict" and (clash.alpha, clash.beta) == (1.0, 1.0)
    row = board.execute("SELECT alpha, beta, baseline_alpha, baseline_beta FROM interventions"
                        ).fetchone()
    assert tuple(row) == (2.0, 1.0, 1.0, 1.0)
    with pytest.raises(UsageError):
        iv.observe(board, "iv-w9", successes=2, failures=0, conv_id="c2")
    legacy = iv.observe(board, "iv-w9", successes=3, failures=1)  # unkeyed aggregate
    assert (legacy.alpha, legacy.beta, legacy.observations) == (5.0, 2.0, 5)
    assert board.execute("SELECT COUNT(*) FROM intervention_observations").fetchone()[0] == 2


def test_activation_freezes_applied_at_and_regime(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-c", state=InterventionState.CANARY)  # consented canary
    row = board.execute("SELECT applied_at, regime_json FROM interventions").fetchone()
    assert row["applied_at"] and json.loads(row["regime_json"])["schema"] == "observational.v1"
    first = row["applied_at"]
    with immediate(board):
        board.execute("UPDATE utilization_proposals SET observation_spec_json = '{\"x\": 1}'")
    iv.transition(board, "iv-c", InterventionState.PROMOTED)
    again = board.execute("SELECT applied_at, regime_json FROM interventions").fetchone()
    assert again["applied_at"] == first and "observational.v1" in again["regime_json"]
    assert not iv.freeze_regime(board, "iv-c")


# -- evaluator ----------------------------------------------------------------------------
def test_unequal_arms_hold_and_treated_guardrail_rolls_back(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-u")
    iv.observe(board, "iv-u", successes=20, failures=0)
    iv.observe(board, "iv-u", successes=0, failures=3, arm="baseline")
    dec = decide(board, "iv-u", LoopPolicy(min_observations=10))
    assert dec.recommended is None and (dec.rates.treated_n, dec.rates.baseline_n) == (20, 3)
    assert dec.report.treated.observations == 20 and dec.report.baseline.observations == 3
    _intervention(board, "iv-b")
    iv.observe(board, "iv-b", successes=1, failures=0, arm="baseline", guardrail_ok=False)
    assert not decide(board, "iv-b").rollback_recommended  # baseline breach is not treated harm
    iv.observe(board, "iv-b", successes=1, failures=0, guardrail_ok=False)
    dec = decide(board, "iv-b")
    assert dec.rollback_recommended and "guardrail" in dec.reason
    out = evaluate_interventions(board, None, AitopsyConfig())  # type: ignore[arg-type]
    assert out["advisory"] and out["evaluated"] == 2
    assert board.execute("SELECT state FROM interventions WHERE intervention_id = 'iv-b'"
                         ).fetchone()[0] == "SHADOW_ACTIVE"  # advisory: nothing applied
    with pytest.raises(UsageError):
        evaluate_interventions(board, None, AitopsyConfig(), intervention_id="nope")  # type: ignore[arg-type]


# -- tier0 provenance ---------------------------------------------------------------------
def _scope(board: sqlite3.Connection, lanes: dict[str, tuple[str | None, str]]) -> None:
    with immediate(board):
        for conv, (proj, lane) in lanes.items():
            board.execute("UPDATE conversations SET project_key = ?, privacy_lane = ? "
                          "WHERE conv_id = ?", (proj, lane, conv))


def _d11(conv: str, n: int, cmd: str = CMD, detector: DetectorId = DetectorId.D11
         ) -> FrictionEvent:
    return FrictionEvent(f"fx-{cmd[:3]}-{conv}-{n}", detector, conv, 0.8,
                         span_ref=SpanRef.parse(f"{conv}:{n}-{n}#0-4@0000000{n % 10}"),
                         payload={"command": cmd})


def test_proposal_scope_uses_full_group(board: sqlite3.Connection) -> None:
    _scope(board, {"c1": ("proj-a", "local_only"), "c2": ("proj-a", "private"),
                   "c3": ("proj-a", "cloud"), "c4": ("proj-b", "local_only")})
    # D10 -> A5 (a hook): scope provenance is independent of the A3/A4 repetition gate.
    scoped = [_d11("c1", i, detector=DetectorId.D10) for i in range(4)] + [
        _d11("c2", 5, detector=DetectorId.D10)]
    persist_proposals(board, scoped)
    row = board.execute("SELECT project_key, privacy_lane, observation_spec_json "
                        "FROM utilization_proposals").fetchone()
    assert (row[0], row[1]) == ("proj-a", "private")
    assert json.loads(row[2])["project_key"] == "proj-a"
    # 6 evidence spans from proj-a and a 7th (beyond max_evidence=5) from proj-b -> mixed.
    mixed = [_d11("c3", i, "make test", DetectorId.D10) for i in range(6)] + [
        _d11("c4", 7, "make test", DetectorId.D10)]
    persist_proposals(board, mixed)
    row = board.execute("SELECT project_key, privacy_lane, evidence_json, observation_spec_json "
                        "FROM utilization_proposals WHERE title LIKE '%make test%'").fetchone()
    assert row[0] is None and row[1] is None and len(json.loads(row[2])) == 5
    assert json.loads(row[3])["project_key"] is None


def test_violation_events_carry_verdict(tmp_path: Path) -> None:
    from aitopsy.board.migrate import open_board

    conn = open_board(tmp_path / "b.sqlite")
    try:
        diff = {"verdicts": {"cand-1": {
            "verdict": "COVERED_BUT_VIOLATED", "span_ref": "c1:0-0#0-4@00000000",
            "target": "rule-1", "claim": "Keep diffs small.", "conv_id": "c1"}}}
        (event,) = violation_events(diff, ObjectStore(conn, tmp_path / "objects"))
        assert event.payload["verdict"] == "COVERED_BUT_VIOLATED"
    finally:
        conn.close()


# -- completed-run catch-up ---------------------------------------------------------------
def _seed_sessions(board: sqlite3.Connection, run: str) -> None:
    sessions = {  # conv: (start, end, recurred)
        "c1": ("2026-05-20T10:00:00Z", "2026-05-20T11:00:00Z", True),   # baseline failure
        "c2": ("2026-06-02T10:00:00Z", "2026-06-02T11:00:00Z", False),  # treated success
        "c3": ("2026-06-01T11:00:00Z", "2026-06-01T13:00:00Z", False),  # straddles
        "c4": ("2026-06-03T10:00:00", "2026-06-03T11:00:00", False),    # naive timestamps
    }
    with immediate(board):
        board.execute("UPDATE runs SET status = 'COMPLETED', completed_at = ? WHERE run_id = ?",
                      ("2026-06-05T00:00:00Z", run))
        for conv, (start, end, _r) in sessions.items():
            board.execute("UPDATE conversations SET project_key = 'proj-a', started_at = ?, "
                          "ended_at = ? WHERE conv_id = ?", (start, end, conv))
            board.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, text_hash, "
                "meta_json) VALUES (?, ?, 0, 'tool_call', 'h', ?)",
                (f"e-{conv}", conv, json.dumps({"command": CMD})))
            board.execute(
                "INSERT INTO episode_annotations (run_id, conv_id, segment_idx, turn_start, "
                "turn_end, intent, outcome, task_class) VALUES (?, ?, 0, 0, 1, 'x', "
                "'resolved', 'build')", (run, conv))
        board.execute("UPDATE interventions SET applied_at = ?", (ACT,))
    for conv, (_s, _e, recurred) in sessions.items():
        if recurred:
            iv.record_friction(board, _d11(conv, 1))


def test_observe_completed_run_is_idempotent(board: sqlite3.Connection, run: str,
                                             tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "st", config=tmp_path / "c.toml", env={})
    with pytest.raises(UsageError):
        observe_completed_run(board, paths, AitopsyConfig(), "missing-run")
    _intervention(board)
    assert observe_completed_run(board, paths, AitopsyConfig(), run)["run_not_completed"] == 1
    _seed_sessions(board, run)
    first = observe_completed_run(board, paths, AitopsyConfig(), run)
    assert (first["observed"], first["excluded"]) == (2, 2)
    assert first["excluded:straddles_activation"] == 1 and first["excluded:time_ambiguous"] == 1
    rows = board.execute("SELECT conv_id, arm, successes, failures, note FROM "
                         "intervention_observations ORDER BY conv_id").fetchall()
    assert [tuple(r) for r in rows] == [("c1", "baseline", 0, 1, "recurred"),
                                        ("c2", "treated", 1, 0, "no_recurrence")]
    second = observe_completed_run(board, paths, AitopsyConfig(), run)
    assert (second["observed"], second["duplicates"]) == (0, 2)
    assert board.execute("SELECT alpha, beta, baseline_alpha, baseline_beta FROM interventions"
                         ).fetchone()[:] == (2.0, 1.0, 1.0, 2.0)


def test_legacy_unkeyed_boundary_is_respected(board: sqlite3.Connection, run: str,
                                              tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "st", config=tmp_path / "c.toml", env={})
    _intervention(board)
    _seed_sessions(board, run)
    iv.observe(board, "iv-w9", successes=4, failures=4, arm="baseline")  # legacy aggregate
    with immediate(board):
        board.execute("UPDATE intervention_observations SET observed_at = "
                      "'2026-06-01T00:00:00.000000Z' WHERE conv_id IS NULL")
    out = observe_completed_run(board, paths, AitopsyConfig(), run)
    assert out["legacy_boundary"] == 1 and out["observed"] == 1  # c1 already aggregated
    keyed = [r[0] for r in board.execute(
        "SELECT conv_id FROM intervention_observations WHERE conv_id IS NOT NULL")]
    assert keyed == ["c2"]


def test_unmeasurable_specs_are_surfaced(board: sqlite3.Connection, run: str,
                                         tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "st", config=tmp_path / "c.toml", env={})
    fam = build_observation_spec("D1", "family=git status", [{}], project_key="proj-a")
    _intervention(board, spec=fam)
    _seed_sessions(board, run)
    out = observe_completed_run(board, paths, AitopsyConfig(), run)
    assert out["unmeasurable"] == 1 and out["observed"] == 0
