"""Closed-loop evaluator (beta-binomial lifecycle) and holdout replay benchmarks."""

from __future__ import annotations

import sqlite3

from aitopsy.board import interventions as iv
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind, SpanRef
from aitopsy.domain.utilization import ActuatorId, DetectorId, InterventionState, Proposal
from aitopsy.utilization import benchmarks as bm
from aitopsy.utilization.evaluator import LoopPolicy, decide, mark_reverted, run_loop, step
from aitopsy.utilization.features import Session

PROPOSAL = Proposal(
    proposal_id="pr-loop",
    detector=DetectorId.D11,
    actuator=ActuatorId.A3,
    title="D11->A3: recovery skill for npm build loop",
    opportunity_predicate="D11[command=npm run build] in >= 1 session(s)",
    target_metric="repeated_identical_failures",
    guardrail_metric="hook_override_rate",
    context_token_cost=60,
)


def _intervention(board: sqlite3.Connection, ident: str) -> None:
    if not board.execute(
        "SELECT 1 FROM utilization_proposals WHERE proposal_id = 'pr-loop'"
    ).fetchone():
        iv.create_proposal(board, PROPOSAL)
    iv.start_intervention(board, ident, PROPOSAL.proposal_id, opportunity_signature="D11:npm")
    iv.transition(board, ident, InterventionState.SHADOW_ACTIVE)


def test_evaluator_promotes_effective_intervention(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-good")
    iv.observe(board, "iv-good", successes=18, failures=2)
    iv.observe(board, "iv-good", successes=10, failures=10, arm="baseline")
    first = step(board, "iv-good")
    assert first.recommended is InterventionState.CANARY and first.improvement_probability > 0.9
    second = step(board, "iv-good")
    assert second.recommended is InterventionState.PROMOTED and not second.rollback_recommended
    assert decide(board, "iv-good").state is InterventionState.PROMOTED


def test_evaluator_holds_without_enough_observations(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-thin")
    iv.observe(board, "iv-thin", successes=3, failures=0)
    decision = step(board, "iv-thin")
    assert decision.recommended is None and decision.reason.startswith("hold")
    assert decide(board, "iv-thin").state is InterventionState.SHADOW_ACTIVE


def test_evaluator_detects_regression_and_recommends_rollback(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-bad")
    iv.observe(board, "iv-bad", successes=4, failures=16)
    iv.observe(board, "iv-bad", successes=15, failures=5, arm="baseline")
    policy = LoopPolicy(regression_threshold=0.10)
    decisions = run_loop(board, policy)
    assert decisions[0].recommended is InterventionState.REGRESSED
    assert decisions[0].rollback_recommended and decisions[0].rates.regression > 0.5
    pending = step(board, "iv-bad", policy)
    assert pending.recommended is InterventionState.REVERTED
    assert decide(board, "iv-bad").state is InterventionState.REGRESSED  # never auto-reverted
    mark_reverted(board, "iv-bad")
    assert decide(board, "iv-bad").state is InterventionState.REVERTED


def test_guardrail_breach_forces_rollback(board: sqlite3.Connection) -> None:
    _intervention(board, "iv-guard")
    iv.observe(board, "iv-guard", successes=20, failures=0, guardrail_ok=False)
    decision = decide(board, "iv-guard")
    assert decision.rollback_recommended and "guardrail" in decision.reason


def _event(
    turn: int, author: AuthorKind, kind: MessageKind, text: str, **meta: object
) -> CanonicalEvent:
    block = ContentBlock(kind, text, meta=meta)
    return CanonicalEvent(f"b1-{turn}", "b1", turn, author, kind, (block,))


def test_benchmark_replay_mines_anonymized_cases_and_scores() -> None:
    error = "fatal: no upstream for /srv/app/repo at 192.0.2.10"
    events = (
        _event(0, AuthorKind.HUMAN_TYPED, MessageKind.TEXT, "publish branch"),
        _event(1, AuthorKind.TOOL_CALL, MessageKind.COMMAND, "git push origin main", tool="bash"),
        _event(2, AuthorKind.TOOL_RESULT, MessageKind.ERROR, error, exit_code=1),
        _event(3, AuthorKind.TOOL_CALL, MessageKind.COMMAND, "git push --set-upstream origin main"),
        _event(4, AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO, "ok", exit_code=0),
    )
    cases = bm.mine_replay_cases([Session("b1", events, task_class="ops")])
    assert len(cases) == 1
    case = cases[0]
    assert "<PATH>" in case.failure_signature and "<IP>" in case.failure_signature
    assert "/srv/" not in case.failure_signature and case.family == "git push"
    assert case.task_class == "ops" and all(isinstance(s, SpanRef) for s in case.evidence)
    assert case.evidence[0].verify(events[1].text)
    skill = bm.skill_responder({case.failure_signature: "git push --set-upstream origin main"})
    report = bm.score_replay(cases, bm.baseline_responder, skill)
    assert report.baseline_pass_rate == 0.0 and report.treated_pass_rate == 1.0
    assert report.delta == 1.0 and report.improved == 1 and report.baseline_thrash_rate == 1.0
    hooked = bm.score_replay(cases, bm.baseline_responder, bm.hook_responder(r"^git push origin"))
    assert hooked.treated_thrash_rate == 0.0 and hooked.regressed == 0
    assert bm.holdout_split(cases, 0.0) == (cases, [])
    assert bm.holdout_split(cases, 1.0) == ([], cases)
