"""Pillar 4 closed loop: friction events, proposals, interventions, beta-binomial posteriors.

Each intervention keeps a Beta(alpha, beta) posterior for its treated arm and a
baseline posterior (untreated task classes / holdout). Observations append to
``intervention_observations`` with the post-update parameters so the posterior
history is fully auditable and replayable.

Per-session observations (``conv_id`` set) are exactly one Bernoulli trial each and
are deduplicated by ``uq_observation_session``: a repeat is a no-op, and a repeat
with a different arm/outcome is reported as a conflict without touching either arm.
Aggregate observations (``conv_id`` is ``None``) keep the legacy unkeyed behaviour.
``applied_at`` is frozen on first entry into ``SHADOW_ACTIVE`` or ``CANARY`` together
with the proposal's preregistered ``observation_spec_json`` (into ``regime_json``).
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.domain.utilization import (
    INTERVENTION_TRANSITIONS,
    CausalLabel,
    EvalReport,
    EvalVerdict,
    FrictionEvent,
    InterventionState,
    PosteriorStats,
    Proposal,
)
from aitopsy.errors import InvalidTransitionError, UsageError

ACTIVATING = frozenset({InterventionState.SHADOW_ACTIVE, InterventionState.CANARY})


def record_friction(conn: sqlite3.Connection, event: FrictionEvent) -> None:
    with immediate(conn):
        conn.execute(
            "INSERT OR IGNORE INTO friction_events (friction_id, detector_id, conv_id, episode_id, "
            "task_class, severity, span_ref, ts, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.friction_id,
                event.detector.value,
                event.conv_id,
                event.episode_id,
                event.task_class,
                event.severity,
                str(event.span_ref) if event.span_ref else None,
                event.ts,
                json.dumps(event.payload, sort_keys=True),
                utc_now_iso(),
            ),
        )


def columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def has_table(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (table,)
    ).fetchone() is not None


_SCOPE_COLS = ("project_key", "privacy_lane", "observation_spec_json")


def create_proposal(
    conn: sqlite3.Connection, proposal: Proposal, *, rank_score: float = 0.0,
    project_key: str | None = None, privacy_lane: str | None = None,
    observation_spec: dict[str, Any] | None = None,
) -> None:
    """Insert one proposal; scope/provenance columns are written when the board has them."""
    for name in ("opportunity_predicate", "target_metric", "guardrail_metric"):
        if not getattr(proposal, name).strip():
            raise UsageError(f"proposal {proposal.proposal_id} is missing {name}")
    now = utc_now_iso()
    scoped = set(_SCOPE_COLS) <= columns(conn, "utilization_proposals")
    extra_cols = ", project_key, privacy_lane, observation_spec_json" if scoped else ""
    extra_vals: tuple[Any, ...] = ()
    if scoped:
        spec = json.dumps(observation_spec, sort_keys=True) if observation_spec else None
        extra_vals = (project_key, privacy_lane, spec)
    marks = ", ".join("?" for _ in range(13 + len(extra_vals)))
    with immediate(conn):
        conn.execute(
            "INSERT INTO utilization_proposals (proposal_id, detector_id, actuator_id, title, "
            "opportunity_predicate, target_metric, guardrail_metric, context_token_cost, "
            f"patch_hash, evidence_json, rank_score, created_at, updated_at{extra_cols}) "
            f"VALUES ({marks})",
            (
                proposal.proposal_id,
                proposal.detector.value,
                proposal.actuator.value,
                proposal.title,
                proposal.opportunity_predicate,
                proposal.target_metric,
                proposal.guardrail_metric,
                proposal.context_token_cost,
                proposal.patch_hash,
                json.dumps([str(s) for s in proposal.evidence]),
                rank_score,
                now,
                now,
                *extra_vals,
            ),
        )


def start_intervention(
    conn: sqlite3.Connection,
    intervention_id: str,
    proposal_id: str,
    *,
    opportunity_signature: str,
    prior: tuple[float, float] = (1.0, 1.0),
    baseline: tuple[float, float] = (1.0, 1.0),
    causal: bool = False,
    revert_bundle_hash: str | None = None,
) -> None:
    if min(*prior, *baseline) <= 0:
        raise UsageError("beta priors must be strictly positive")
    now = utc_now_iso()
    with immediate(conn):
        conn.execute(
            "INSERT INTO interventions (intervention_id, proposal_id, opportunity_signature, "
            "causal_label, alpha, beta, baseline_alpha, baseline_beta, revert_bundle_hash, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                intervention_id,
                proposal_id,
                opportunity_signature,
                (CausalLabel.CAUSAL if causal else CausalLabel.OBSERVATIONAL).value,
                prior[0],
                prior[1],
                baseline[0],
                baseline[1],
                revert_bundle_hash,
                now,
                now,
            ),
        )


def _row(conn: sqlite3.Connection, intervention_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM interventions WHERE intervention_id = ?", (intervention_id,)
    ).fetchone()
    if row is None:
        raise UsageError(f"unknown intervention {intervention_id}")
    return row


def _freeze_regime(conn: sqlite3.Connection, intervention_id: str) -> bool:
    """Copy the proposal's observation spec into an empty ``regime_json`` (once)."""
    if "observation_spec_json" not in columns(conn, "utilization_proposals"):
        return False
    cur = conn.execute(
        "UPDATE interventions SET regime_json = (SELECT p.observation_spec_json FROM "
        "utilization_proposals p WHERE p.proposal_id = interventions.proposal_id) "
        "WHERE intervention_id = ? AND COALESCE(regime_json, '{}') IN ('{}', '') "
        "AND EXISTS (SELECT 1 FROM utilization_proposals p WHERE p.proposal_id = "
        "interventions.proposal_id AND p.observation_spec_json IS NOT NULL)",
        (intervention_id,),
    )
    return cur.rowcount == 1


def freeze_regime(conn: sqlite3.Connection, intervention_id: str) -> bool:
    """Public, idempotent freeze of the preregistered observation spec."""
    with immediate(conn):
        _row(conn, intervention_id)
        return _freeze_regime(conn, intervention_id)


def transition(conn: sqlite3.Connection, intervention_id: str, target: InterventionState) -> None:
    with immediate(conn):
        current = InterventionState(_row(conn, intervention_id)["state"])
        if target not in INTERVENTION_TRANSITIONS[current]:
            raise InvalidTransitionError(f"illegal intervention transition {current} -> {target}")
        applied = utc_now_iso() if target in ACTIVATING else None
        conn.execute(
            "UPDATE interventions SET state = ?, applied_at = COALESCE(applied_at, ?), "
            "updated_at = ? WHERE intervention_id = ?",
            (target.value, applied, utc_now_iso(), intervention_id),
        )
        if target in ACTIVATING:
            _freeze_regime(conn, intervention_id)


def posterior(alpha: float, beta: float, observations: int = 0) -> PosteriorStats:
    """Beta posterior summary with a normal-approximation 95% interval clipped to [0, 1]."""
    total = alpha + beta
    mean = alpha / total
    variance = alpha * beta / (total * total * (total + 1))
    sd = math.sqrt(variance)
    return PosteriorStats(
        alpha=alpha,
        beta=beta,
        mean=mean,
        variance=variance,
        lower95=max(0.0, mean - 1.96 * sd),
        upper95=min(1.0, mean + 1.96 * sd),
        observations=observations,
    )


def _arm_count(conn: sqlite3.Connection, intervention_id: str, arm: str) -> int:
    return int(conn.execute(
        "SELECT COALESCE(SUM(successes + failures), 0) FROM intervention_observations "
        "WHERE intervention_id = ? AND arm = ?",
        (intervention_id, arm),
    ).fetchone()[0])


def observe_session(
    conn: sqlite3.Connection,
    intervention_id: str,
    *,
    successes: int,
    failures: int,
    arm: str = "treated",
    guardrail_ok: bool = True,
    note: str | None = None,
    conv_id: str | None = None,
) -> tuple[PosteriorStats, str]:
    """:func:`observe` plus its outcome: ``recorded``, ``duplicate`` or ``conflict``."""
    if successes < 0 or failures < 0:
        raise UsageError("observation counts must be non-negative")
    if arm not in ("treated", "baseline"):
        raise UsageError("arm must be 'treated' or 'baseline'")
    if conv_id is not None and successes + failures != 1:
        raise UsageError("a per-session observation is exactly one trial")
    a_col, b_col = ("alpha", "beta") if arm == "treated" else ("baseline_alpha", "baseline_beta")
    with immediate(conn):
        row = _row(conn, intervention_id)
        alpha = float(row[a_col]) + successes
        beta = float(row[b_col]) + failures
        values = (intervention_id, arm, successes, failures, alpha, beta, int(guardrail_ok),
                  note, utc_now_iso())
        if conv_id is None:
            conn.execute(
                "INSERT INTO intervention_observations (intervention_id, arm, successes, "
                "failures, alpha_after, beta_after, guardrail_ok, note, observed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                values,
            )
            inserted = True
        else:
            if "conv_id" not in columns(conn, "intervention_observations"):
                raise UsageError("board predates per-session observations; run migrations")
            cur = conn.execute(
                "INSERT INTO intervention_observations (intervention_id, arm, successes, "
                "failures, alpha_after, beta_after, guardrail_ok, note, observed_at, conv_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(intervention_id, conv_id) "
                "WHERE conv_id IS NOT NULL DO NOTHING",
                (*values, conv_id),
            )
            inserted = cur.rowcount == 1
        if inserted:
            conn.execute(
                f"UPDATE interventions SET {a_col} = ?, {b_col} = ?, updated_at = ? "
                "WHERE intervention_id = ?",
                (alpha, beta, utc_now_iso(), intervention_id),
            )
            status = "recorded"
        else:
            prior = conn.execute(
                "SELECT arm, successes, failures FROM intervention_observations "
                "WHERE intervention_id = ? AND conv_id = ?",
                (intervention_id, conv_id),
            ).fetchone()
            same = prior is not None and (prior[0], int(prior[1]), int(prior[2])) == (
                arm, successes, failures)
            status = "duplicate" if same else "conflict"
            alpha, beta = float(row[a_col]), float(row[b_col])
        count = _arm_count(conn, intervention_id, arm)
    return posterior(alpha, beta, count), status


def observe(
    conn: sqlite3.Connection,
    intervention_id: str,
    *,
    successes: int,
    failures: int,
    arm: str = "treated",
    guardrail_ok: bool = True,
    note: str | None = None,
    conv_id: str | None = None,
) -> PosteriorStats:
    """Conjugate update: alpha += successes, beta += failures for the chosen arm.

    With ``conv_id`` the observation is one session-keyed Bernoulli trial recorded at
    most once; a repeated or conflicting ``conv_id`` leaves both arms untouched.
    """
    return observe_session(
        conn, intervention_id, successes=successes, failures=failures, arm=arm,
        guardrail_ok=guardrail_ok, note=note, conv_id=conv_id,
    )[0]


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def prob_greater(a_t: float, b_t: float, a_b: float, b_b: float) -> float:
    """Exact P(p_treated > p_baseline) for Beta posteriors (integer ``a_t`` required).

    Uses the closed form sum_{i=0}^{a_t-1} B(a_b+i, b_b+b_t) / ((b_t+i) B(1+i, b_t) B(a_b, b_b)).
    """
    if not float(a_t).is_integer():
        raise UsageError("prob_greater requires an integer treated alpha")
    total = 0.0
    for i in range(int(a_t)):
        total += math.exp(
            _log_beta(a_b + i, b_b + b_t)
            - math.log(b_t + i)
            - _log_beta(1 + i, b_t)
            - _log_beta(a_b, b_b)
        )
    return min(1.0, max(0.0, total))


def evaluate(
    conn: sqlite3.Connection,
    intervention_id: str,
    *,
    effective_threshold: float = 0.80,
    harmful_threshold: float = 0.80,
) -> EvalReport:
    """Classify an intervention as EFFECTIVE, HARMFUL, or INCONCLUSIVE."""
    row = _row(conn, intervention_id)
    guardrail_breaches = conn.execute(
        "SELECT COUNT(*) FROM intervention_observations "
        "WHERE intervention_id = ? AND guardrail_ok = 0 AND arm = 'treated'",
        (intervention_id,),
    ).fetchone()[0]
    treated = posterior(float(row["alpha"]), float(row["beta"]),
                        _arm_count(conn, intervention_id, "treated"))
    baseline = posterior(float(row["baseline_alpha"]), float(row["baseline_beta"]),
                         _arm_count(conn, intervention_id, "baseline"))
    p_gain = prob_greater(treated.alpha, treated.beta, baseline.alpha, baseline.beta)
    p_worse = 1.0 - p_gain
    guardrail_ok = guardrail_breaches == 0
    if not guardrail_ok or p_worse >= harmful_threshold:
        verdict = EvalVerdict.HARMFUL
    elif p_gain >= effective_threshold:
        verdict = EvalVerdict.EFFECTIVE
    else:
        verdict = EvalVerdict.INCONCLUSIVE
    return EvalReport(
        intervention_id=intervention_id,
        verdict=verdict,
        p_gain=p_gain,
        p_worse=p_worse,
        guardrail_ok=guardrail_ok,
        treated=treated,
        baseline=baseline,
        label=CausalLabel(row["causal_label"]),
    )


__all__ = [
    "ACTIVATING",
    "columns",
    "create_proposal",
    "evaluate",
    "freeze_regime",
    "has_table",
    "observe",
    "observe_session",
    "posterior",
    "prob_greater",
    "record_friction",
    "start_intervention",
    "transition",
]
