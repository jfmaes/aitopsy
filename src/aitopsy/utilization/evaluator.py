"""Closed-loop intervention effectiveness engine over ``board.interventions`` posteriors.

Lifecycle: ``PROPOSED -> SHADOW_ACTIVE -> CANARY -> PROMOTED | REGRESSED -> REVERTED |
RETIRED``. Each scheduled tick reads the Beta(alpha, beta) posteriors of the treated
and baseline arms, computes the exact improvement probability ``P(p_t > p_b)``, and
recommends the next legal transition. A rollback is recommended whenever the posterior
verdict is HARMFUL (guardrail breach or ``P(worse) >= harmful_threshold``) or the
observed success-rate regression versus baseline exceeds ``regression_threshold``.

``treated_n`` and ``baseline_n`` are counted independently per arm
(``SUM(successes + failures)``); promotion and posterior/rate regression need at
least ``min_observations`` in *both* arms, while a measured guardrail breach on the
treated arm recommends rollback immediately. :func:`decide` is advisory only.

``REGRESSED -> REVERTED`` is never auto-applied here: files are restored by
``actuators.apply_engine.revert`` first, then :func:`mark_reverted` records it.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from dataclasses import dataclass

from aitopsy.board import interventions as iv
from aitopsy.config import UtilizationConfig
from aitopsy.domain.change import RevertReceipt
from aitopsy.domain.utilization import EvalReport, EvalVerdict, InterventionState
from aitopsy.errors import UsageError

S = InterventionState
ACTIVE_STATES = frozenset({S.SHADOW_ACTIVE, S.CANARY, S.PROMOTED})


@dataclass(frozen=True, slots=True)
class LoopPolicy:
    effective_threshold: float = 0.80
    harmful_threshold: float = 0.80
    regression_threshold: float = 0.10
    min_observations: int = 10
    canary_min_p_gain: float = 0.50

    @classmethod
    def from_config(cls, cfg: UtilizationConfig, **overrides: float) -> LoopPolicy:
        base = cls(
            effective_threshold=cfg.effective_threshold,
            harmful_threshold=cfg.harmful_threshold,
        )
        return dataclasses.replace(base, **overrides)


@dataclass(frozen=True, slots=True)
class ArmRates:
    treated_rate: float
    treated_n: int
    baseline_rate: float
    baseline_n: int

    @property
    def regression(self) -> float:
        """Observed drop of the treated success rate below baseline (0 when unknown)."""
        if not self.treated_n or not self.baseline_n:
            return 0.0
        return round(self.baseline_rate - self.treated_rate, 6)


@dataclass(frozen=True, slots=True)
class LoopDecision:
    intervention_id: str
    state: InterventionState
    recommended: InterventionState | None
    report: EvalReport
    rates: ArmRates
    rollback_recommended: bool
    reason: str

    @property
    def improvement_probability(self) -> float:
        return self.report.p_gain


def observed_rates(conn: sqlite3.Connection, intervention_id: str) -> ArmRates:
    stats: dict[str, tuple[int, int]] = {}
    for arm in ("treated", "baseline"):
        row = conn.execute(
            "SELECT COALESCE(SUM(successes), 0), COALESCE(SUM(failures), 0) "
            "FROM intervention_observations WHERE intervention_id = ? AND arm = ?",
            (intervention_id, arm),
        ).fetchone()
        stats[arm] = (int(row[0]), int(row[1]))

    def rate(arm: str) -> tuple[float, int]:
        succ, fail = stats.get(arm, (0, 0))
        total = succ + fail
        return (succ / total if total else 0.0), total

    t_rate, t_n = rate("treated")
    b_rate, b_n = rate("baseline")
    return ArmRates(t_rate, t_n, b_rate, b_n)


def _state(conn: sqlite3.Connection, intervention_id: str) -> InterventionState:
    row = conn.execute(
        "SELECT state FROM interventions WHERE intervention_id = ?", (intervention_id,)
    ).fetchone()
    if row is None:
        raise UsageError(f"unknown intervention {intervention_id}")
    return InterventionState(row[0])


def decide(
    conn: sqlite3.Connection, intervention_id: str, policy: LoopPolicy | None = None
) -> LoopDecision:
    """Compute the recommended next transition without mutating the board."""
    policy = policy or LoopPolicy()
    state = _state(conn, intervention_id)
    report = iv.evaluate(
        conn,
        intervention_id,
        effective_threshold=policy.effective_threshold,
        harmful_threshold=policy.harmful_threshold,
    )
    rates = observed_rates(conn, intervention_id)
    enough = (
        rates.treated_n >= policy.min_observations and rates.baseline_n >= policy.min_observations
    )
    breach = not report.guardrail_ok  # measured on the treated arm only
    harmful = report.verdict is EvalVerdict.HARMFUL
    regressed = breach or (enough and (harmful or rates.regression > policy.regression_threshold))
    recommended: InterventionState | None = None
    rollback = False
    if state in ACTIVE_STATES and regressed:
        recommended, rollback = S.REGRESSED, True
        reason = (
            "guardrail breach" if not report.guardrail_ok else
            f"regression {rates.regression:.3f} / P(worse)={report.p_worse:.3f}"
        )  # fmt: skip
    elif state is S.REGRESSED:
        recommended, rollback = S.REVERTED, True
        reason = "regressed intervention awaiting revert"
    elif state is S.PROPOSED:
        reason = "awaiting consented apply"
    elif state is S.SHADOW_ACTIVE and enough and report.p_gain >= policy.canary_min_p_gain:
        recommended = S.CANARY
        reason = f"shadow evidence P(gain)={report.p_gain:.3f}"
    elif state is S.CANARY and enough and report.verdict is EvalVerdict.EFFECTIVE:
        recommended = S.PROMOTED
        reason = f"effective P(gain)={report.p_gain:.3f}"
    else:
        reason = (
            f"hold ({report.verdict.value}, n={rates.treated_n}, "
            f"treated_n={rates.treated_n}, baseline_n={rates.baseline_n})"
        )
    return LoopDecision(intervention_id, state, recommended, report, rates, rollback, reason)


def step(
    conn: sqlite3.Connection,
    intervention_id: str,
    policy: LoopPolicy | None = None,
    *,
    apply: bool = True,
) -> LoopDecision:
    """Decide and (when ``apply``) perform any transition except ``-> REVERTED``."""
    decision = decide(conn, intervention_id, policy)
    if apply and decision.recommended not in (None, S.REVERTED):
        iv.transition(conn, intervention_id, decision.recommended)
    return decision


def mark_reverted(
    conn: sqlite3.Connection, intervention_id: str, receipt: RevertReceipt | None = None
) -> None:
    """Record that the revert bundle was restored (``REGRESSED -> REVERTED``)."""
    if receipt is not None and receipt.skipped_user_edited:
        raise UsageError(
            "revert skipped user-edited files; resolve conflicts before marking REVERTED",
        )
    iv.transition(conn, intervention_id, S.REVERTED)


def run_loop(
    conn: sqlite3.Connection, policy: LoopPolicy | None = None, *, apply: bool = True
) -> list[LoopDecision]:
    """One scheduled tick over every active or regressed intervention."""
    states = sorted(s.value for s in (*ACTIVE_STATES, S.REGRESSED))
    marks = ",".join("?" for _ in states)
    ids = [
        row[0]
        for row in conn.execute(
            f"SELECT intervention_id FROM interventions WHERE state IN ({marks}) "
            "ORDER BY intervention_id",
            states,
        )
    ]
    return [step(conn, i, policy, apply=apply) for i in ids]


__all__ = [
    "ACTIVE_STATES",
    "ArmRates",
    "LoopDecision",
    "LoopPolicy",
    "decide",
    "mark_reverted",
    "observed_rates",
    "run_loop",
    "step",
]
