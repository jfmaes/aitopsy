"""Shared plan finalization for full ``plan-run`` and incremental delta runs.

:func:`finish_plan` takes an ingested :class:`~aitopsy.pipeline.ingest.IngestResult`
for a freshly created run and freezes the denominator, admits the budget, builds the
work packs, pins the run's frozen evidence versions (schema v7), and records the plan
body, including ``outcome_policy`` so verification (``I17``) can tell a run that must keep
a durable outcome for each active decision from a historical one, and ``evidence_policy =
claim-support.v1`` so ``I18`` re-checks every generated claim of a new run against its
verified evidence (older runs keep the invariants they were planned under). Full planning and
:func:`aitopsy.pipeline.delta.execute_incremental` both call it, so a delta run is
accounted exactly like a full one.

Active evidence suppressions are applied before admission: a unit with nothing left a
worker may see is ``EXCLUDED_USER`` (``withdrawn:<REASON>``), partially withdrawn units
are ranked, sized and packed on their eligible turns only, and the plan records the
restricted-policy fingerprint it was seeded with (``restricted_policy``) so claims can
tell a tightened policy from the planned one.

Units are ranked, admitted, packed and estimated as rendered for the configured worker
(:func:`aitopsy.pipeline.worker.reader_for`; ``estimates.reader`` records ``private`` or
``ordinary``), each rendered once per plan (:class:`~aitopsy.pipeline.budget.PlanMeasures`).
The G0 watchdog keeps its own independent ordinary-reader rendering, and every claim
re-renders and re-admits its pack for the worker that actually takes it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.config import AitopsyConfig
from aitopsy.evidence.projection_history import pin_run_evidence
from aitopsy.paths import AppPaths
from aitopsy.pipeline import budget, withdrawal
from aitopsy.pipeline import pack_builder as packs
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import freeze_and_seed
from aitopsy.pipeline.verify_outcomes import OUTCOME_POLICY
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY
from aitopsy.pipeline.watchdog import check_ingest_health, seed_canary_priorities
from aitopsy.pipeline.worker import reader_for
from aitopsy.policy.restricted import matcher_for


def finish_plan(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str,
    result: Any, *, preset: str, exclusions: Sequence[str], caps: budget.BudgetCaps,
    roots: Sequence[str] = (), explicit_roots: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze + seed + split + admit + pack + pin, then persist the plan body."""
    plan = packs.preset_for(preset)
    reader = reader_for(config)
    seeded = freeze_and_seed(conn, run_id, result, config, exclusions=exclusions)
    split = budget.split_oversized(conn, run_id, plan.max_chars)
    proj = open_run_projection(paths)
    try:
        pin_run_evidence(conn, proj, run_id)
        withdrawn = packs.sweep_withdrawn(conn, proj, run_id, reader_lane=reader)
        measures = budget.PlanMeasures(run_id, reader)  # shared by the next three steps only
        admission = budget.admit_plan(conn, proj, run_id, caps, measures=measures)
        pack_ids = packs.build_packs(conn, proj, run_id, preset=preset, measures=measures)
        canary_packs = seed_canary_priorities(conn, run_id)
        units, chars = budget.pending_chars(conn, proj, run_id, measures=measures)
        watchdog_g0 = check_ingest_health(conn, proj, run_id)  # independent ordinary render
    finally:
        proj.close()
    estimates = {
        "units": units, "packs": len(pack_ids),
        "input_tokens": chars // budget.CHARS_PER_TOKEN
        + budget.PROMPT_OVERHEAD_TOKENS * len(pack_ids),
        "output_tokens": budget.OUTPUT_TOKENS_PER_UNIT * units,
        "budget_usd": caps.budget_usd, "max_tokens_per_run": caps.max_tokens,
        "llm_calls": len(pack_ids), "reader": budget.reader_label(reader),
    }
    body = {"preset": preset, "roots": list(roots), "exclusions": list(exclusions),
            "explicit_roots": None if explicit_roots is None else list(explicit_roots),
            "estimates": estimates, "admission": admission, "split_segments": split,
            "canary_packs": canary_packs, "watchdog_g0": watchdog_g0,
            "audit_rate": max(plan.audit_rate, config.onboarding.audit_rate),
            **dict(extra or {}), "evidence_policy": CLAIM_SUPPORT_POLICY,
            "outcome_policy": OUTCOME_POLICY,
            "restricted_policy": withdrawal.matcher_fingerprint(matcher_for(config))}
    if withdrawn:
        body["withdrawn"] = withdrawn
    with immediate(conn):
        conn.execute(
            "UPDATE runs SET preset = ?, plan_json = ?, budget_json = ? WHERE run_id = ?",
            (preset, json.dumps(body, sort_keys=True), json.dumps(caps.to_dict()), run_id),
        )
    out = {
        "plan_id": run_id, "run_id": run_id, "status": "FROZEN", "preset": preset,
        "ingest": result.to_dict(), "seeded": seeded, "estimates": estimates,
        "budget": {**caps.to_dict(), **admission},
        "accounting": ledger.accounting(conn, run_id).to_dict(),
    }
    if withdrawn:
        out["withdrawn"] = withdrawn  # counts only: no unit, conversation or text
    return out


__all__ = ["finish_plan"]
