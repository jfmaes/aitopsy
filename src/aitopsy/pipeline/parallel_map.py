"""Concurrent map-pack execution and partial-pack failing-unit isolation.

Worker threads in :class:`concurrent.futures.ThreadPoolExecutor` run only stateless
HTTP/inference calls (plus per-hash atomic LLM response cache I/O) and never touch
SQLite. All blackboard claims, budget admission/metering, submission validation,
commits, and lease releases stay strictly single-threaded on the caller thread.

Direct backends and pull workers share :func:`submit_pack_result`: views are rendered for
the worker's lane (``reader_lane``) on both the request and the submit side, a mixed unit
keeps its valid candidates and records each pruned sibling (``pruned_count`` /
``pruned`` in the reply, rows in ``map_candidate_omissions``), and a failed unit keeps the
retry contract with a ``RETRY`` / ``QUARANTINED`` receipt written atomically with its
release.

Withdrawals (:mod:`aitopsy.pipeline.withdrawal`) are re-read before every prompt and
again before any result is accepted. At claim time a withdrawn or newly restricted unit
leaves the pack before its prompt exists and its siblings go to a fresh pack. At submit
time, if a unit was withdrawn or its visible turns changed after the lease was rendered,
the worker answered from now-withdrawn words: nothing it returned for that pack is saved
(candidates, episodes, gist terms, annotations), withdrawn units are excluded and every
other unit is reissued from a clean view, without costing an attempt. The commit
re-checks the suppression stamp under the writer lock, receipts never point at a
withheld turn, and rejections in a pack with withheld turns carry check codes only,
never the worker's quoted words.

Budget admission uses the estimate of the views each claim just rendered for the backend's
reader (bound to the lease), never a stored forecast made for another reader, an older
plan or a tail pack. A pack whose true size no longer fits beside the packs in flight is
handed back unpenalized with its corrected estimate and claimed once they finish.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy import errors
from aitopsy.board import jobs, ledger
from aitopsy.board.connection import epoch_now, immediate
from aitopsy.board.objects import json_hash
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend, InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import LedgerState, WorkLease, WorkUnit
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import (
    BackendError,
    BudgetExceededError,
    LeaseError,
    PolicyBlockedError,
    UsageError,
    VerificationError,
)
from aitopsy.paths import AppPaths
from aitopsy.pipeline import budget, map_receipts, withdrawal
from aitopsy.pipeline import pack_builder as packs
from aitopsy.pipeline import watchdog as wd
from aitopsy.pipeline.commit import commit_submission
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.pack_builder import ESCALATED_KIND
from aitopsy.pipeline.prompts import (
    build_map_request,
    complete_cached,
    invalidate_cached,
    is_cached,
    model_id_for,
)
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import Validation, validate_submission
from aitopsy.pipeline.worker import backend_failure, reader_for
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import lane_of

SUBMIT_ROUNDS = 3  # re-validations when evidence is withdrawn during a submit


@dataclass(frozen=True, slots=True)
class _InFlight:
    lease: WorkLease
    row: sqlite3.Row
    request: InferenceRequest
    est_tokens: int


def _rule(exc: errors.AitopsyError) -> str:
    return str(exc.details.get("rule", exc.message))


def prepare_pack_request(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    pack_id: str,
    *,
    destination: str,
    lane: PrivacyLane,
    model_id: str,
    proj: sqlite3.Connection | None = None,
    reader_lane: str | None = None,
    views: Sequence[UnitView] | None = None,
) -> tuple[InferenceRequest, dict[str, Any], Any]:
    """Load pack views and build an airlocked ``map.v1`` inference request.

    ``reader_lane`` (default: the destination ``lane``) is the exact lane the worker is
    trusted with; the same value must be given back to :func:`submit_pack_result`.
    ``views`` reuses views just rendered by :func:`~aitopsy.pipeline.pack_builder.checked_views`
    for the same reader (the pack's withdrawals already settled).
    """
    row = packs.pack_row(conn, pack_id=pack_id)
    if views is None:
        pdb = open_run_projection(paths) if proj is None else proj
        try:
            views = packs.pack_views(
                conn, pdb, row, reader_lane=lane.value if reader_lane is None else reader_lane)
        finally:
            if proj is None:
                pdb.close()
    hints = audit_hints(conn, row["run_id"], views) if row["kind"] == ESCALATED_KIND else None
    return build_map_request(
        config, pack_id=pack_id, kind=row["kind"], views=views,
        destination=destination, lane=lane, model_id=model_id,
        escalated=(int(row["attempts"] or 0) > 1), audit_hints=hints,
        retry_checks=map_receipts.retry_checks(conn, row, views), attempt=int(row["attempts"]),
    )


def audit_hints(
    conn: sqlite3.Connection, run_id: str, views: Sequence[UnitView]
) -> dict[str, str]:
    """``unit -> reason`` of the false-negative audit miss that re-queued each unit.

    No hint is given for a unit whose conversation has any withdrawal: the auditor may
    have read the withdrawn words, and its free text could repeat them.
    """
    out: dict[str, str] = {}
    for view in views:
        if view.withheld or not withdrawal.for_conversation(conn, view.conv_id).empty:
            continue
        row = conn.execute(
            "SELECT result_json FROM false_neg_audit WHERE run_id = ? AND conv_id = ? "
            "AND segment_idx = ? AND state = 'AUDITED_MISS' ORDER BY audited_at DESC LIMIT 1",
            (run_id, view.conv_id, view.segment_idx),
        ).fetchone()
        if row is None:
            continue
        try:
            reason = str(json.loads(row[0] or "{}").get("reason") or "").strip()
        except (ValueError, AttributeError):
            continue
        if reason:
            out[view.unit_id] = " ".join(reason.split())[:300]
    return out


def _unit_reason(violations: list[dict[str, Any]], unit_id: str) -> str:
    checks = sorted({v["check"] for v in violations if v.get("unit") == unit_id})
    if not checks:
        checks = sorted({v["check"] for v in violations})
    return ("validator: " + "; ".join(checks))[:240]


def _isolate_partial_pack(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    valid_views: Sequence[UnitView],
    bad_views: Sequence[UnitView],
    result: Validation,
    payload_hash: str,
    *,
    max_attempts: int = jobs.DEFAULT_MAX_ATTEMPTS,
    stamp: tuple[int, ...] | None = None,
    bucket_floors: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Commit healthy units, close the multi-unit pack DONE, and isolate failing units."""
    keep = {v.unit_id for v in valid_views}
    pruned = Validation(
        decisions={v.unit_id: result.decisions[v.unit_id] for v in valid_views},
        omissions=result.omissions_for(keep),
        submitted={u: n for u, n in result.submitted.items() if u in keep},
    )
    attempts = int(row["attempts"])
    priority = int(row["priority"])
    retry_packs: list[str] = []
    quarantined_units: list[str] = []
    released: dict[str, str] = {}
    with immediate(conn):
        committed = commit_submission(conn, row, valid_views, pruned, payload_hash,
                                      withdrawal_stamp=stamp, bucket_floors=bucket_floors)
        for bad_view in bad_views:
            reason = _unit_reason(result.violations, bad_view.unit_id)
            if attempts >= max_attempts:
                ledger.transition_segment(
                    conn, row["run_id"], bad_view.conv_id, bad_view.segment_idx,
                    LedgerState.QUARANTINED, expected=LedgerState.LEASED,
                    pack_id=row["pack_id"], reason=reason,
                )
                committed["states"][bad_view.unit_id] = LedgerState.QUARANTINED.value
                released[bad_view.unit_id] = LedgerState.QUARANTINED.value
                quarantined_units.append(bad_view.unit_id)
                continue
            ledger.transition_segment(
                conn, row["run_id"], bad_view.conv_id, bad_view.segment_idx,
                LedgerState.RETRY_PENDING, expected=LedgerState.LEASED, reason=reason,
            )
            conn.execute(
                "UPDATE segment_ledger SET pack_id = NULL WHERE run_id = ? AND conv_id = ? "
                "AND segment_idx = ?",
                (row["run_id"], bad_view.conv_id, bad_view.segment_idx),
            )
            retry_pack_id = jobs.create_pack(
                conn, row["run_id"], row["kind"],
                [WorkUnit(bad_view.conv_id, bad_view.segment_idx)], priority=priority,
            )
            conn.execute(
                "UPDATE work_packs SET attempts = ?, est_tokens = ? WHERE pack_id = ?",
                (attempts, packs.unit_est_tokens(bad_view), retry_pack_id),
            )
            committed["states"][bad_view.unit_id] = LedgerState.RETRY_PENDING.value
            released[bad_view.unit_id] = LedgerState.RETRY_PENDING.value
            retry_packs.append(retry_pack_id)
        map_receipts.record_retry(conn, row, bad_views, result, released)
    return {
        **committed,
        "partial": True,
        "isolated_units": [v.unit_id for v in bad_views],
        "retry_packs": retry_packs,
        "quarantined_units": quarantined_units,
        "violations": result.violations,
    }


def _ref_turns(raw: str | None) -> range:
    try:
        ref = SpanRef.parse(str(raw))
    except (UsageError, ValueError, TypeError, AttributeError):
        return range(0)
    return range(ref.turn_start, ref.turn_end + 1)


def _scrub(result: Validation, views: Sequence[UnitView]) -> None:
    """Drop every pointer at a withheld turn from what a commit records (in place).

    Pruned-candidate rows lose a ``quote_turn`` / ``evidence_ref`` naming a withheld turn,
    and episode bounds shrink onto the unit's visible turns (an episode left with none is
    dropped), so receipts and annotations carry no metadata about withdrawn evidence.
    """
    held = {v.unit_id: v for v in views if v.withheld}
    if not held:
        return
    scrubbed = []
    for o in result.omissions:
        view = held.get(o.unit)
        if view is not None and (o.quote_turn in view.withheld
                                 or any(t in view.withheld for t in _ref_turns(o.evidence_ref))):
            o = dataclasses.replace(o, quote_turn=None, evidence_ref=None)
        scrubbed.append(o)
    result.omissions = scrubbed
    for unit, view in held.items():
        decision = result.decisions.get(unit)
        if decision is None:
            continue
        visible = sorted(t[0] for t in view.turns)
        kept: list[dict[str, Any]] = []
        for ep in decision.episodes:
            try:
                lo, hi = int(ep["turn_start"]), int(ep["turn_end"])
            except (KeyError, TypeError, ValueError):
                continue
            inside = [t for t in visible if lo <= t <= hi]
            if inside:
                kept.append({**ep, "turn_start": inside[0], "turn_end": inside[-1]})
        decision.episodes = kept


def _redact(violations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check codes and bounded reason codes only: no quoted worker text in a rejection."""
    return [{**{k: v for k, v in viol.items() if k != "message"},
             "message": f"{viol.get('check')} failed"} for viol in violations]


def _submit_withdrawn(
    conn: sqlite3.Connection, row: sqlite3.Row, submission: Any, check: packs.PackCheck,
    stamp: tuple[int, ...], base: dict[str, Any], *, metered: bool,
) -> dict[str, Any]:
    """Settle a submission answered from a prompt that held now-withdrawn words.

    The worker saw text that is withdrawn now, so nothing it returned for this pack is
    validated or saved (a sibling's free-text annotation could repeat it as well):
    withdrawn units are excluded, every other unit is reissued from a clean view in one
    fresh pack without losing an attempt, and the reply carries counts only.
    """
    summary = packs.withdrawn_summary(check.blocked, [v.unit_id for v in check.views],
                                      deferred=len(check.deferred))
    states: dict[str, str] = {}
    with immediate(conn):
        if withdrawal.stamp(conn) != stamp:
            raise withdrawal.WithdrawalChanged()
        settled = packs.settle_withdrawn(conn, row, check, held=True)
        if settled["stale"]:
            raise LeaseError("lease is no longer held; re-claim it", details=base)
        for v in check.views:
            states[v.unit_id] = LedgerState.PENDING.value
    out: dict[str, Any] = {**base, "accepted": False, "duplicate": False, "states": states,
                           "candidates": 0, "withdrawn": summary}
    if not metered:
        tokens, cost = budget.reported_usage(submission, int(row["est_tokens"]))
        out["usage"] = budget.charge(conn, row["run_id"], tokens=tokens, cost_usd=cost)
    return out


def submit_pack_result(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    *,
    lease_id: str,
    submission: dict[str, Any],
    metered: bool = True,
    isolate_partial: bool = True,
    proj: sqlite3.Connection | None = None,
    reader_lane: str | None = None,
    prune_candidates: bool | None = None,
) -> dict[str, Any]:
    """Validate and commit one ``map.v1`` submission, isolating partial multi-unit failures.

    ``reader_lane`` must be the lane the pack was rendered for at claim time (the backend
    lane, or the pull worker lane), so the tail challenge and the visible excerpts match
    what the worker saw. ``prune_candidates`` (default: ``isolate_partial``) prunes the
    invalid candidates of an otherwise valid unit and counts every pruned one;
    ``isolate_partial`` additionally commits the valid units of a multi-unit pack and
    re-queues only the failing ones. Without it any failing unit rejects the pack.

    Suppressions and the restricted policy are re-read first. When a unit was withdrawn,
    or its visible turns changed, after the lease was rendered, nothing from this
    submission is kept: withdrawn units are excluded, the others are reissued from a clean
    view (``accepted: false``; ``withdrawn`` holds counts only). Evidence withdrawn while
    validating restarts the check (at most :data:`SUBMIT_ROUNDS` times, then a retryable
    :class:`LeaseError`).
    """
    for _round in range(SUBMIT_ROUNDS):
        try:
            return _submit_once(
                conn, paths, config, lease_id=lease_id, submission=submission,
                metered=metered, isolate_partial=isolate_partial, proj=proj,
                reader_lane=reader_lane, prune_candidates=prune_candidates,
            )
        except withdrawal.WithdrawalChanged:
            continue
    raise withdrawal.WithdrawalChanged()


def _submit_once(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *, lease_id: str,
    submission: dict[str, Any], metered: bool, isolate_partial: bool,
    proj: sqlite3.Connection | None, reader_lane: str | None,
    prune_candidates: bool | None,
) -> dict[str, Any]:
    row = packs.pack_row(conn, token=lease_id)
    if row is None:
        raise LeaseError("unknown or superseded lease token", details={"lease": lease_id})
    payload_hash = json_hash(submission)
    base = {"pack_id": row["pack_id"], "run_id": row["run_id"], "lease_id": lease_id}
    if row["state"] == "DONE":
        if row["submit_hash"] == payload_hash:
            return {**base, "accepted": True, "duplicate": True}
        raise LeaseError("lease already submitted with a different payload", details=base)
    if row["state"] != "LEASED" or float(row["lease_until"] or 0) < epoch_now():
        raise LeaseError("lease has expired; re-claim the work", details=base)
    if isinstance(submission, dict) and submission.get("lease_token") not in (None, lease_id):
        raise LeaseError("submission lease_token does not match the lease", details=base)
    stamp = withdrawal.stamp(conn)  # before rendering: anything later aborts the commit
    pdb = open_run_projection(paths) if proj is None else proj
    try:
        check = packs.checked_views(
            conn, pdb, row, reader_lane=reader_lane, matcher=matcher_for(config),
            planned=withdrawal.planned_policy(conn, row["run_id"]))
        stale = packs.stale_units(conn, pdb, row, check.views)
    finally:
        if proj is None:
            pdb.close()
    prune = isolate_partial if prune_candidates is None else prune_candidates
    if check.blocked or stale:
        return _submit_withdrawn(conn, row, submission, check, stamp, base, metered=metered)
    views = check.views
    redact = any(v.withheld for v in views)
    result = validate_submission(
        submission, views, pack_id=row["pack_id"], kind=row["kind"],
        buckets=config.privacy.buckets, prune_invalid=prune,
    )
    _scrub(result, views)
    if result.ok:
        committed = commit_submission(conn, row, views, result, payload_hash,
                                      withdrawal_stamp=stamp,
                                      bucket_floors=config.privacy.bucket_floors)
    else:
        bad_units = {v.get("unit") for v in result.violations}
        valid_views = [
            v for v in views if v.unit_id not in bad_units and v.unit_id in result.decisions
        ]
        bad_views = [v for v in views if v.unit_id not in {vv.unit_id for vv in valid_views}]
        can_isolate = (
            isolate_partial
            and len(views) > 1
            and bad_units <= {v.unit_id for v in views}
            and not any(v["check"] == "C1_bijection" for v in result.violations)
            and not redact
            and bool(valid_views)
            and bool(bad_views)
        )
        if can_isolate:
            committed = _isolate_partial_pack(
                conn, row, valid_views, bad_views, result, payload_hash, stamp=stamp,
                bucket_floors=config.privacy.bucket_floors,
            )
            if not metered:
                committed["violations"] = _redact(result.violations)
        else:
            with immediate(conn):
                released = packs.release_lease(
                    conn, row,
                    reason="validator: " + "; ".join(
                        sorted({v["check"] for v in result.violations})),
                )
                if released != "STALE":
                    map_receipts.record_retry(conn, row, views, result,
                                              {v.unit_id: released for v in views})
            violations = _redact(result.violations) if redact else result.violations
            raise VerificationError(
                f"map submission rejected ({len(result.violations)} violation(s))",
                details={**base, "violations": violations, "released_to": released},
            )
    if not metered:
        tokens, cost = budget.reported_usage(submission, int(row["est_tokens"]))
        committed["usage"] = budget.charge(conn, row["run_id"], tokens=tokens, cost_usd=cost)
    return {**base, "accepted": True, "duplicate": False, **committed}


def _budget_exhausted(conn: sqlite3.Connection, run_id: str, caps: budget.BudgetCaps) -> bool:
    if not budget.admit_pack(conn, run_id, caps, 0):
        return True
    return bool(caps.max_tokens and budget.spent(conn, run_id)[0] >= caps.max_tokens)


def _fits_in_flight(
    conn: sqlite3.Connection, run_id: str, caps: budget.BudgetCaps,
    in_flight: dict[Any, _InFlight], est_tokens: int,
) -> bool:
    """Spend + in-flight reservations + ``est_tokens`` stays within the token cap."""
    if not in_flight or not caps.max_tokens:
        return True
    spent_tokens, _ = budget.spent(conn, run_id)
    reserved = sum(item.est_tokens for item in in_flight.values())
    return spent_tokens + reserved + max(0, int(est_tokens)) <= caps.max_tokens


def _headroom_allows_claim(
    conn: sqlite3.Connection, run_id: str, caps: budget.BudgetCaps,
    in_flight: dict[Any, _InFlight],
) -> bool:
    if not in_flight or not caps.max_tokens:
        return True
    nxt = conn.execute(
        "SELECT est_tokens FROM work_packs WHERE run_id = ? AND state = 'PENDING' "
        "ORDER BY priority DESC, created_at, pack_id LIMIT 1",
        (run_id,),
    ).fetchone()
    if nxt is None:
        return True
    return _fits_in_flight(conn, run_id, caps, in_flight, int(nxt[0]))


def _handle_completed(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    run_id: str,
    caps: budget.BudgetCaps,
    stats: Counter[str],
    fut: concurrent.futures.Future[InferenceResponse],
    item: _InFlight,
    proj: sqlite3.Connection | None = None,
    reader_lane: str | None = None,
) -> None:
    try:
        response = fut.result()
    except BudgetExceededError:
        stats["budget_deferred_units"] += packs.release_to(
            conn, item.row, LedgerState.EXCLUDED_BUDGET_DEFERRED, reason="budget: cap spent",
        )
        return
    except BackendError as exc:
        backend_failure(conn, item.row, exc, stats)
        return
    stats["_transient_streak"] = 0
    tokens = int(getattr(response, "input_tokens", 0) or 0) + int(
        getattr(response, "output_tokens", 0) or 0
    )
    cost_usd = float(getattr(response, "cost_usd", 0.0) or 0.0)
    if tokens or cost_usd:
        budget.charge(conn, run_id, tokens=tokens, cost_usd=cost_usd)
    submission = {
        **response.payload,
        "schema": response.payload.get("schema", "map.v1"),
        "pack_id": item.lease.pack_id,
        "lease_token": item.lease.lease_token,
    }
    try:
        submitted = submit_pack_result(
            conn, paths, config, lease_id=item.lease.lease_token,
            submission=submission, metered=True, isolate_partial=True, proj=proj,
            reader_lane=reader_lane,
        )
        stats["accepted_packs" if submitted.get("accepted") else "withdrawn_packs"] += 1
        if submitted.get("pruned_count"):
            stats["pruned_candidates"] += int(submitted["pruned_count"])
            for entry in submitted.get("pruned", ()):
                stats[f"pruned:{entry['check']}"] += 1
        if submitted.get("partial"):
            invalidate_cached(paths.cache_dir, item.request)
            stats["partial_packs"] += 1
            stats["isolated_units"] += len(submitted.get("isolated_units", ()))
            for violation in submitted.get("violations", ()):
                stats[f"violation:{violation['check']}"] += 1
        gone = submitted.get("withdrawn") or {}
        if any(gone.values()):  # the cached answer was written from now-withdrawn words
            invalidate_cached(paths.cache_dir, item.request)
            stats["withdrawn_units"] += int(gone.get("excluded_units", 0))
            stats["reissued_units"] += int(gone.get("reissued_units", 0))
            stats["deferred_units"] += int(gone.get("deferred_units", 0))
    except withdrawal.WithdrawalChanged:
        invalidate_cached(paths.cache_dir, item.request)
        packs.release_lease(conn, item.row, reason="withdrawn during submit", refund=True)
        stats["reissued_packs"] += 1
    except (VerificationError, LeaseError) as exc:
        invalidate_cached(paths.cache_dir, item.request)
        stats["rejected_packs"] += 1
        for violation in exc.details.get("violations", []):
            stats[f"violation:{violation['check']}"] += 1
    budget.enforce(conn, run_id, caps)


def run_parallel_map_loop(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    run_id: str,
    backend: InferenceBackend,
    worker: str,
    stats: Counter[str],
    caps: budget.BudgetCaps,
) -> None:
    """Execute map packs concurrently across ``standard_slots`` worker threads.

    Every claimed pack is re-rendered under the current suppressions and restricted
    policy before its prompt exists (a suppression recorded by another process during
    the run is honored at the next claim and again at submit), and admitted on the
    estimate of exactly those views for the backend's reader.
    """
    workers = max(1, int(config.inference.standard_slots))
    lane = lane_of(backend.lane)
    reader = reader_for(config, backend)
    raw_backend = backend.inner if isinstance(backend, budget.MeteredBackend) else backend
    model_id = model_id_for(config, backend)
    destination = f"backend:{backend.backend_id}"
    matcher = matcher_for(config)
    planned = withdrawal.planned_policy(conn, run_id)
    in_flight: dict[concurrent.futures.Future[InferenceResponse], _InFlight] = {}
    canary_ids = wd.canary_pack_ids_for_run(conn, run_id)
    canary_done = not canary_ids or wd.canary_gate_passed(conn, run_id)
    done_n = int(conn.execute("SELECT COUNT(*) FROM work_packs WHERE run_id = ? AND kind = 'map' "
                              "AND state IN ('DONE', 'FAILED')", (run_id,)).fetchone()[0])
    next_rolling = max(100, done_n + 50)
    proj = open_run_projection(paths)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            try:
                while True:
                    while (
                        len(in_flight) < workers
                        and wd.claim_allowed(conn, run_id, canary_ids, canary_done)
                        and _headroom_allows_claim(conn, run_id, caps, in_flight)
                    ):
                        lease = jobs.claim(conn, worker, run_id=run_id)
                        if lease is None:
                            break
                        row = packs.pack_row(conn, pack_id=lease.pack_id)
                        try:
                            check = packs.checked_views(conn, proj, row, reader_lane=reader,
                                                        matcher=matcher, planned=planned)
                        except PolicyBlockedError as exc:
                            stats["deferred_units"] += packs.defer_lease(
                                conn, row, reason=_rule(exc)
                            )
                            continue
                        if check.blocked:
                            settled = packs.settle_withdrawn(conn, row, check, held=True)
                            stats["withdrawn_units"] += int(settled.get("excluded", 0))
                            stats["repacked_units"] += int(settled.get("repacked", 0))
                            stats["deferred_units"] += int(settled.get("deferred", 0))
                            continue
                        est_tokens = packs.pack_est_tokens(check.views)
                        if not budget.admit_pack(conn, run_id, caps, est_tokens):
                            stats["budget_deferred_units"] += packs.release_to(
                                conn, row, LedgerState.EXCLUDED_BUDGET_DEFERRED,
                                reason="budget: pack estimate exceeds the remaining run cap",
                            )
                            continue
                        if not _fits_in_flight(conn, run_id, caps, in_flight, est_tokens):
                            # Larger than its stored forecast (another reader, an older plan,
                            # a tail pack): wait for the packs in flight, then claim it again.
                            if packs.requeue_for_budget(
                                    conn, row, est_tokens,
                                    reason="budget: re-estimated for this reader; waiting "
                                           "for packs in flight"):
                                stats["budget_requeued_packs"] += 1
                            break
                        if not packs.bind_estimate(conn, row, est_tokens):
                            continue  # superseded meanwhile
                        try:
                            request, _payload, _receipt = prepare_pack_request(
                                conn, paths, config, lease.pack_id,
                                destination=destination, lane=lane, model_id=model_id, proj=proj,
                                reader_lane=reader, views=check.views,
                            )
                        except PolicyBlockedError as exc:
                            stats["deferred_units"] += packs.defer_lease(
                                conn, row, reason=_rule(exc)
                            )
                            continue
                        if caps.capped and _budget_exhausted(conn, run_id, caps) and not is_cached(
                            paths.cache_dir, request
                        ):
                            stats["budget_deferred_units"] += packs.release_to(
                                conn, row, LedgerState.EXCLUDED_BUDGET_DEFERRED,
                                reason="budget: cap spent",
                            )
                            continue
                        fut = executor.submit(
                            complete_cached, raw_backend, request, paths.cache_dir
                        )
                        in_flight[fut] = _InFlight(lease, row, request, est_tokens)
                    if not in_flight:
                        if not wd.claim_allowed(conn, run_id, canary_ids, canary_done):
                            canary_done, next_rolling = wd.watchdog_step(
                                conn, run_id, stats, canary_ids, canary_done, 0, next_rolling
                            )
                            continue
                        break
                    with contextlib.closing(
                        concurrent.futures.as_completed(in_flight)
                    ) as done_iter:
                        fut = next(done_iter)
                    item = in_flight.pop(fut)
                    _handle_completed(
                        conn, paths, config, run_id, caps, stats, fut, item, proj=proj,
                        reader_lane=reader,
                    )
                    canary_done, next_rolling = wd.watchdog_step(
                        conn, run_id, stats, canary_ids, canary_done, len(in_flight), next_rolling
                    )
            except BaseException:
                [f.cancel() for f in in_flight]
                packs.expire_worker_leases(conn, run_id, worker)
                raise
    finally:
        proj.close()


__all__ = ["prepare_pack_request", "run_parallel_map_loop", "submit_pack_result"]
