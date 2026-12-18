"""Pipeline orchestration: ``plan_run``, ``execute_run``, ``claim_work``, ``submit_work``,
``release_work``, ``verify_state``.

``execute_run`` drives Map -> false-negative audit (re-queue/escalate) -> R1 Fold ->
Store-Diff -> R3 Compile -> outbox enqueue -> ``verify --level all``. All state lives
on the blackboard, so a crashed run resumes with ``resume=True`` without redoing
committed work. Token/USD budgets (:mod:`aitopsy.pipeline.budget`) are admitted at
plan time and re-checked before every pack. Pull workers (``work_pull``) are gated by
``inference.worker_lane``: a cloud-lane worker never receives work while
``privacy.allow_cloud_egress`` is off, and never ``local_only``/``private`` units.

Evidence withdrawn after planning is honored on every path: ``execute_run`` (direct,
pull, pilot, incremental) first settles every unleased unit that is now withdrawn or
restricted, ``claim_work`` re-renders each claimed pack before releasing its prompt, and
``submit_work`` re-checks before accepting anything (:mod:`aitopsy.pipeline.withdrawal`).

Token estimates follow the reader. Plans are measured for the configured worker; a claim
renders the pack for the worker that actually takes it (its trust may have changed since
planning, or the plan, a retry or a tail pack may predate it) and admits *that* estimate
against the run's caps before any prompt exists, so a later upgrade to a private worker
can never lease over budget and a downgrade never receives withheld material.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy import errors
from aitopsy.board import jobs, ledger
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import (
    LeaseError,
    PolicyBlockedError,
    UsageError,
)
from aitopsy.paths import AppPaths
from aitopsy.pipeline import budget, withdrawal
from aitopsy.pipeline import pack_builder as packs
from aitopsy.pipeline.audit import Judge, backend_judge
from aitopsy.pipeline.finalize import (
    audit_round,
    finalize_run,
    finalize_without_backend,
    resolve_run,
    set_status,
    verify_state,
)
from aitopsy.pipeline.ingest import discovery_roots, ingest, open_run_projection
from aitopsy.pipeline.parallel_map import (
    prepare_pack_request,
    run_parallel_map_loop,
    submit_pack_result,
)
from aitopsy.pipeline.prompts import model_id_for
from aitopsy.pipeline.run_plan import finish_plan
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.worker import pull_lane, reader_for, submit_lane
from aitopsy.policy.restricted import matcher_for

MAX_ROUNDS = 3


def plan_run(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    preset: str = "balanced", roots: Sequence[Path] | None = None, exclusions: Sequence[str] = (),
    pilot: bool = False, max_tokens_per_run: int | None = None, budget_usd: float | None = None,
) -> dict[str, Any]:
    """Snapshot + normalize sources, freeze the denominator, admit the budget, build packs."""
    caps = budget.resolve_caps(config, preset, max_tokens_per_run=max_tokens_per_run,
                               budget_usd=budget_usd, pilot=pilot)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    run_id = f"run_{stamp}_{secrets.token_hex(3)}"
    ledger.create_run(conn, run_id, segment_turns=config.sources.segment_turns)
    result = ingest(conn, paths, config, roots=roots, exclusions=exclusions, run_id=run_id)
    used_roots = list(discovery_roots(config, roots, exclusions).all_roots())
    return finish_plan(
        conn, paths, config, run_id, result, preset=preset, exclusions=exclusions, caps=caps,
        roots=used_roots, explicit_roots=None if roots is None else [str(r) for r in roots],
    )


def _prepare(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, pack_id: str, *,
    destination: str, lane: PrivacyLane, model_id: str,
    views: Sequence[UnitView] | None = None,
) -> tuple[Any, dict[str, Any], Any]:
    return prepare_pack_request(
        conn, paths, config, pack_id, destination=destination, lane=lane, model_id=model_id,
        views=views,
    )


def _settle_claim(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, row: sqlite3.Row,
    lane: PrivacyLane,
) -> list[UnitView] | None:
    """Re-render a claimed pack under current suppressions; ``None`` when it was settled.

    Withdrawn or newly restricted units leave the pack (``EXCLUDED_USER``) and the healthy
    rest goes to a fresh pack without losing an attempt; a drifted projection defers the
    pack visibly as before.
    """
    proj = open_run_projection(paths)
    try:
        check = packs.checked_views(
            conn, proj, row, reader_lane=lane.value, matcher=matcher_for(config),
            planned=withdrawal.planned_policy(conn, row["run_id"]))
    except PolicyBlockedError as exc:
        packs.defer_lease(conn, row, reason=_rule(exc))
        return None
    finally:
        proj.close()
    if check.blocked:
        packs.settle_withdrawn(conn, row, check, held=True)
        return None
    return check.views


def _sweep(conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
           run_id: str, reader: str | None = None) -> dict[str, int]:
    proj = open_run_projection(paths)
    try:
        return packs.sweep_withdrawn(conn, proj, run_id, matcher=matcher_for(config),
                                     planned=withdrawal.planned_policy(conn, run_id),
                                     reader_lane=reader)
    finally:
        proj.close()


def _run_caps(conn: sqlite3.Connection, config: AitopsyConfig, run_id: str) -> budget.BudgetCaps:
    return budget.caps_from_run(resolve_run(conn, run_id), config)


def _rule(exc: errors.AitopsyError) -> str:
    return str(exc.details.get("rule", exc.message))


def claim_work(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    worker_id: str = "cli-worker", run_id: str | None = None,
) -> dict[str, Any] | None:
    """Lease the next pack for a pull worker; returns the airlocked prompt, or ``None``.

    The pack is re-rendered under the suppressions recorded *now* before any prompt is
    built, so work planned or packed before a withdrawal never carries it. The estimate
    admitted against the run's caps, reported as ``est_tokens`` and charged by default is
    that of exactly these views for this worker's reader, not the planner's forecast.
    """
    lane = pull_lane(config)
    while True:
        lease = jobs.claim(conn, worker_id, run_id=run_id)
        if lease is None:
            return None
        row = packs.pack_row(conn, pack_id=lease.pack_id)
        views = _settle_claim(conn, paths, config, row, lane)
        if views is None:
            continue
        est_tokens = packs.pack_est_tokens(views)
        if not budget.admit_pack(conn, row["run_id"], _run_caps(conn, config, row["run_id"]),
                                 est_tokens):
            packs.release_to(conn, row, LedgerState.EXCLUDED_BUDGET_DEFERRED,
                             reason="budget: run token/USD cap reached")
            continue
        if not packs.bind_estimate(conn, row, est_tokens):
            continue  # superseded meanwhile: this worker no longer holds the pack
        try:
            request, payload, receipt = _prepare(
                conn, paths, config, lease.pack_id, destination=f"work_pull:{worker_id}",
                lane=lane, model_id=model_id_for(config, None), views=views,
            )
        except PolicyBlockedError as exc:
            packs.defer_lease(conn, row, reason=_rule(exc))
            continue
        return {
            "lease_id": lease.lease_token, "pack_id": lease.pack_id, "worker": worker_id,
            "run_id": row["run_id"], "fence": lease.fence, "lease_until": lease.lease_until,
            "schema": "map.v1", "units": [u.unit_id for u in lease.units],
            "messages": list(request.messages), "payload": payload,
            "egress_receipt": receipt.receipt_id, "prompt_version": request.prompt_version,
            "worker_lane": lane.value, "est_tokens": est_tokens,
        }


def release_work(conn: sqlite3.Connection, *, lease_id: str, reason: str) -> dict[str, Any]:
    """A pull worker gives a lease back (fenced; the attempt still counts)."""
    row = packs.pack_row(conn, token=lease_id)
    if row is None or row["state"] != "LEASED":
        raise LeaseError("unknown or superseded lease token", details={"lease": lease_id})
    released = packs.release_lease(conn, row, reason=f"released: {reason}")
    if released == "STALE":
        raise LeaseError("lease was superseded before release", details={"lease": lease_id})
    return {"lease_id": lease_id, "pack_id": row["pack_id"], "run_id": row["run_id"],
            "released_to": released}


def submit_work(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    lease_id: str, submission: dict[str, Any], metered: bool = False,
    isolate_partial: bool = True, prune_candidates: bool = True,
) -> dict[str, Any]:
    """Validate (C0 + 8 anti-lazy checks + C9) and commit one ``map.v1`` submission.

    Pull workers get the same candidate pruning as direct backends: a unit with valid
    candidates commits them and counts each pruned sibling (``pruned_count``). An
    independently valid unit can commit while a failed sibling retries. An ambiguous
    pack or a pack without a valid unit is rejected (exit 4). Views are re-rendered
    for the same configured pull-worker lane used at claim time.
    """
    return submit_pack_result(
        conn, paths, config, lease_id=lease_id, submission=submission,
        metered=metered, isolate_partial=isolate_partial,
        reader_lane=submit_lane(config).value, prune_candidates=prune_candidates,
    )


def _map_loop(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str,
    backend: InferenceBackend, worker: str, stats: Counter[str], caps: budget.BudgetCaps,
) -> None:
    run_parallel_map_loop(conn, paths, config, run_id, backend, worker, stats, caps)


def _build(conn: sqlite3.Connection, paths: AppPaths, run_id: str, preset: str,
           round_no: int, reader: str | None = None) -> None:
    proj = open_run_projection(paths)
    try:
        packs.build_packs(conn, proj, run_id, preset=preset,
                          kind=packs.MAP_KIND if round_no == 0 else packs.ESCALATED_KIND,
                          priority_boost=1000 * round_no, reader_lane=reader)
    finally:
        proj.close()


def execute_run(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    plan_id: str | None = None, resume: bool = False,
    backend: InferenceBackend | None = None, judge: Judge | None = None, pilot: bool = False,
) -> dict[str, Any]:
    """Execute a frozen plan end-to-end (or Tier-0 only when no backend is available)."""
    run = resolve_run(conn, plan_id)
    run_id, status = run["run_id"], run["status"]
    if status == "COMPLETED" and not resume:
        verify = verify_state(conn, paths, config, run_id=run_id, level="quick")
        return {
            "run_id": run_id, "status": status,
            "quarantined_units": int(
                verify["accounting"].get("segment_states", {}).get("QUARANTINED", 0)
            ),
            "verify": verify,
        }
    if status == "RUNNING" and not resume:
        raise UsageError(f"run {run_id} is already RUNNING; pass --resume to continue it")
    if status not in ("FROZEN", "RUNNING", "COMPLETED", "FAILED"):
        raise UsageError(f"run {run_id} is {status}; only frozen plans can be executed")
    plan = json.loads(run["plan_json"] or "{}")
    preset = plan.get("preset") or run["preset"] or "balanced"
    caps = budget.caps_from_run(run, config, pilot=pilot)
    stats: Counter[str] = Counter()
    reader = reader_for(config, backend)  # who reads this run's prompts now
    # Packs prepared before a withdrawal (or a tightened restricted policy) are settled
    # before anything is admitted, ranked, claimed or finalized for this run.
    stats.update(_sweep(conn, paths, config, run_id, reader))
    if pilot:
        proj = open_run_projection(paths)
        try:
            measures = budget.PlanMeasures(run_id, reader)  # admission + re-pack only
            stats.update({f"pilot_{k}": v for k, v in
                          budget.admit_plan(conn, proj, run_id, caps,
                                            measures=measures).items()})
            # Deferral retires a pack and unbinds its siblings: re-pack the admitted slice
            # now, or pull workers (no backend `_build` loop) could never claim it.
            packs.build_packs(conn, proj, run_id, preset=preset, measures=measures)
        finally:
            proj.close()
    if backend is None:
        return finalize_without_backend(conn, paths, config, run, plan, judge)
    set_status(conn, run_id, "RUNNING")
    worker = f"backend:{backend.backend_id}:{secrets.token_hex(4)}"
    if resume:
        stats["reclaimed_leases"] += packs.expire_worker_leases(
            conn, run_id, f"backend:{backend.backend_id}:")
    metered = budget.MeteredBackend(backend, conn, run_id, caps)
    audits: list[dict[str, Any]] = []
    audit_judge = judge or backend_judge(config, metered, paths.cache_dir)
    rate = float(plan.get("audit_rate", 0.05))
    requeued = False
    workers = max(1, int(config.inference.standard_slots))
    for round_no in range(MAX_ROUNDS):
        _build(conn, paths, run_id, preset, round_no, reader)
        _map_loop(conn, paths, config, run_id, metered, worker, stats, caps)
        audit = audit_round(conn, paths, run_id, rate=rate, seed=f"{run_id}:{round_no}",
                            judge=audit_judge, auditor=worker, workers=workers)
        audits.append(audit)
        requeued = bool(audit.get("requeued"))
        if not requeued:
            break
    if requeued:  # trailing map: the last audit's re-queued misses must not stay owed
        _build(conn, paths, run_id, preset, MAX_ROUNDS, reader)
        _map_loop(conn, paths, config, run_id, metered, worker, stats, caps)
        stats["trailing_map_rounds"] += 1
    stats.pop("_transient_streak", None)
    return finalize_run(conn, paths, config, run_id, backend=metered, stats=stats,
                        audits=audits)


__all__ = ["claim_work", "execute_run", "plan_run", "release_work", "submit_work",
           "verify_state"]
