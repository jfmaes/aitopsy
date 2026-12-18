"""Pillar 4 contracts: detectors, actuators, interventions, and posterior evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from aitopsy.domain.evidence import SpanRef


class DetectorId(StrEnum):
    D1 = "D1"  # permission friction
    D2 = "D2"  # manual prompt macro
    D3 = "D3"  # exploration tax
    D4 = "D4"  # context starvation
    D5 = "D5"  # context bloat / compaction tax
    D6 = "D6"  # premature edits (planning mismatch)
    D7 = "D7"  # ceremony without gain (planning mismatch)
    D8 = "D8"  # frontier model on trivial work
    D9 = "D9"  # under-powered model/effort
    D10 = "D10"  # false-done
    D11 = "D11"  # tool-failure loops
    D12 = "D12"  # covered-but-violated escalation
    D13 = "D13"  # dead rules
    D14 = "D14"  # abandonment clusters
    D15 = "D15"  # cross-harness handoff tax
    D16 = "D16"  # friction-matched unused features


class ActuatorId(StrEnum):
    A1 = "A1"  # permission allowlist patch
    A2 = "A2"  # prune / relocate rules
    A3 = "A3"  # slash command / recovery skill
    A4 = "A4"  # SKILL.md / prompt template
    A5 = "A5"  # stop-time verification hook
    A6 = "A6"  # routing / effort defaults
    A7 = "A7"  # session-split nudge hook
    A8 = "A8"  # repo memory map
    A9 = "A9"  # plan-first workflow gate
    A10 = "A10"  # habit card


class InterventionState(StrEnum):
    PROPOSED = "PROPOSED"
    SHADOW_ACTIVE = "SHADOW_ACTIVE"
    CANARY = "CANARY"
    PROMOTED = "PROMOTED"
    REGRESSED = "REGRESSED"
    REVERTED = "REVERTED"
    RETIRED = "RETIRED"


INTERVENTION_TRANSITIONS: dict[InterventionState, frozenset[InterventionState]] = {
    InterventionState.PROPOSED: frozenset(
        {InterventionState.SHADOW_ACTIVE, InterventionState.CANARY, InterventionState.RETIRED}
    ),
    InterventionState.SHADOW_ACTIVE: frozenset(
        {InterventionState.CANARY, InterventionState.REGRESSED, InterventionState.RETIRED}
    ),
    InterventionState.CANARY: frozenset(
        {InterventionState.PROMOTED, InterventionState.REGRESSED, InterventionState.RETIRED}
    ),
    InterventionState.PROMOTED: frozenset({InterventionState.REGRESSED, InterventionState.RETIRED}),
    InterventionState.REGRESSED: frozenset({InterventionState.REVERTED}),
    InterventionState.REVERTED: frozenset({InterventionState.RETIRED}),
    InterventionState.RETIRED: frozenset(),
}


class EvalVerdict(StrEnum):
    EFFECTIVE = "EFFECTIVE"
    HARMFUL = "HARMFUL"
    INCONCLUSIVE = "INCONCLUSIVE"


class CausalLabel(StrEnum):
    OBSERVATIONAL = "observational"
    CAUSAL = "causal"


@dataclass(frozen=True, slots=True)
class FrictionEvent:
    friction_id: str
    detector: DetectorId
    conv_id: str
    severity: float
    episode_id: str | None = None
    task_class: str | None = None
    span_ref: SpanRef | None = None
    ts: str | None = None
    payload: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Proposal:
    """No finding without a proposal, preregistered metrics, and a revert bundle."""

    proposal_id: str
    detector: DetectorId
    actuator: ActuatorId
    title: str
    opportunity_predicate: str
    target_metric: str
    guardrail_metric: str
    context_token_cost: int
    patch_hash: str | None = None
    evidence: tuple[SpanRef, ...] = ()


@dataclass(frozen=True, slots=True)
class PosteriorStats:
    alpha: float
    beta: float
    mean: float
    variance: float
    lower95: float
    upper95: float
    observations: int


@dataclass(frozen=True, slots=True)
class EvalReport:
    intervention_id: str
    verdict: EvalVerdict
    p_gain: float
    p_worse: float
    guardrail_ok: bool
    treated: PosteriorStats
    baseline: PosteriorStats
    label: CausalLabel = CausalLabel.OBSERVATIONAL


__all__ = [
    "INTERVENTION_TRANSITIONS",
    "ActuatorId",
    "CausalLabel",
    "DetectorId",
    "EvalReport",
    "EvalVerdict",
    "FrictionEvent",
    "InterventionState",
    "PosteriorStats",
    "Proposal",
]
