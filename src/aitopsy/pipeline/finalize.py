"""Run finalization: Fold -> Store-Diff -> Compile -> Tier-0/Tier-1 -> ``verify --level all``.

A verified completion publishes atomically (:func:`publish_completion`): run status,
the utilization observation loop, ``source_chat_members``, and the CAS commit of the
run's staged source cursors share one transaction, with I1 rechecked inside it, so an
integrity error rolls the whole publication back. ``AWAITING_WORKERS`` and
``TIER0_ONLY`` leave cursors ``STAGED``; failed verification marks the run ``FAILED``
and abandons its staged delta reservation without advancing ``cursor_generation``.

Also hosts the backend-less (``inference.mode = none`` / ``work_pull``) execute path:
a pull run whose units are all accounted for is audited (``I5``) and finalized, and an
inbox / Tier-0-only run with nothing left to map finalizes cleanly instead of stalling.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any

from aitopsy.board import ledger
from aitopsy.board.connection import connect, immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.board.source_cursors import abandon_cursors, commit_cursors
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend
from aitopsy.errors import AitopsyError, CoverageError, MissingDependencyError, UsageError
from aitopsy.evidence.projection_history import clear_memo, pin_run_evidence
from aitopsy.paths import AppPaths
from aitopsy.pipeline.audit import Judge, audit_pull_run, run_false_negative_audit
from aitopsy.pipeline.compile import compile_run, run_tier0_report
from aitopsy.pipeline.fold import backend_proposer, fold_run
from aitopsy.pipeline.ingest import open_run_projection, projection_path
from aitopsy.pipeline.store_diff import plan_roots, run_store_diff
from aitopsy.pipeline.verify import verify_invariants
from aitopsy.pipeline.watchdog import check_map_completion
from aitopsy.policy.restricted import matcher_for
from aitopsy.utilization.board_sessions import scan_roots


def resolve_run(conn: sqlite3.Connection, run_id: str | None) -> sqlite3.Row:
    if run_id is None:
        row = conn.execute("SELECT * FROM runs ORDER BY created_at DESC, run_id DESC").fetchone()
    else:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise UsageError("no such run; create one with `aitopsy plan-run`",
                         details={"run_id": run_id})
    return row


def verify_state(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    run_id: str | None = None, level: str = "quick", raise_on_failure: bool = False,
) -> dict[str, Any]:
    run = resolve_run(conn, run_id)
    path = projection_path(paths)
    proj = connect(path, readonly=True) if path.exists() else None
    try:
        return verify_invariants(
            conn, proj, run["run_id"], objects=ObjectStore(conn, paths.objects_dir), level=level,
            private_backend=bool(config.privacy.private_backend),
            parameterize_hosts=bool(config.privacy.parameterize_hosts),
            parameterize_secrets=bool(config.privacy.parameterize_secrets),
            raise_on_failure=raise_on_failure, config=config, paths=paths,
        )
    finally:
        if proj is not None:
            clear_memo(proj)
            proj.close()


def set_status(conn: sqlite3.Connection, run_id: str, status: str) -> None:
    with immediate(conn):
        conn.execute(
            "UPDATE runs SET status = ?, completed_at = CASE WHEN ? = 'COMPLETED' THEN ? "
            "ELSE completed_at END WHERE run_id = ?",
            (status, status, utc_now_iso(), run_id),
        )


def _observer() -> Any:
    try:  # the Wave 9 observation loop is optional in builds that predate it
        from aitopsy.utilization.observation_loop import observe_completed_run
    except ImportError:
        return None
    return observe_completed_run


def publish_completion(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str
) -> dict[str, Any]:
    """Atomically mark ``run_id`` COMPLETED, observe it, and commit its source cursors."""
    observed: Any = None
    with immediate(conn):
        set_status(conn, run_id, "COMPLETED")
        observe = _observer()
        if observe is not None:
            observed = observe(conn, paths, config, run_id)
        committed = commit_cursors(conn, run_id)
        acct = ledger.accounting(conn, run_id)
        if not acct.ok:
            raise CoverageError(
                f"run {run_id} lost accounting during publication",
                details={"unaccounted": acct.unaccounted,
                         "inconsistent": list(acct.inconsistent_chats)},
            )
    return {"cursors": committed, "observations": observed}


def _pin(conn: sqlite3.Connection, paths: AppPaths, run_id: str) -> None:
    proj = open_run_projection(paths)
    try:
        pin_run_evidence(conn, proj, run_id)  # idempotent; covers runs planned pre-v7
    finally:
        proj.close()


def audit_round(
    conn: sqlite3.Connection, paths: AppPaths, run_id: str, *, rate: float, seed: str,
    judge: Judge, auditor: str, workers: int = 1,
) -> dict[str, Any]:
    proj = open_run_projection(paths)
    try:
        return run_false_negative_audit(conn, proj, run_id, rate=rate, seed=seed, judge=judge,
                                        auditor=auditor, workers=workers)
    except AitopsyError as exc:
        return {"error": exc.to_dict(), "requeued": []}
    finally:
        proj.close()


def finalize_run(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str, *,
    backend: InferenceBackend | None, stats: Counter[str], audits: list[dict[str, Any]],
) -> dict[str, Any]:
    warnings = check_map_completion(conn, run_id)
    propose = backend_proposer(conn, paths, config, backend) if backend is not None else None
    workers = max(1, int(config.inference.standard_slots)) if backend is not None else 1
    proj = open_run_projection(paths)  # authorship is read from the runs' frozen pins
    try:  # withdrawals and the live restricted policy are honored at Fold time
        folded = fold_run(conn, run_id, propose=propose, workers=workers, proj=proj,
                          config=config)
    finally:
        clear_memo(proj)
        proj.close()
    diff = run_store_diff(
        conn, run_id, objects=ObjectStore(conn, paths.objects_dir),
        roots=scan_roots(plan_roots(conn, run_id), matcher_for(config)),
    )
    compiled = compile_run(conn, paths, config, run_id, diff)
    tier0 = run_tier0_report(conn, paths, config, run_id=run_id)
    _pin(conn, paths, run_id)
    report = verify_state(conn, paths, config, run_id=run_id, level="all")
    status = "COMPLETED" if report["ok"] else "FAILED"
    published: dict[str, Any] = {}
    if report["ok"]:
        published = publish_completion(conn, paths, config, run_id)
    else:
        with immediate(conn):
            set_status(conn, run_id, status)
            abandon_cursors(conn, run_id)
    usage = conn.execute("SELECT tokens_spent, cost_spent_usd FROM runs WHERE run_id = ?",
                         (run_id,)).fetchone()
    quarantined_units = int(
        report["accounting"].get("segment_states", {}).get("QUARANTINED", 0)
    )
    return {
        "run_id": run_id, "status": status, "quarantined_units": quarantined_units,
        **({"quality_warnings": warnings} if warnings else {}),
        "map": dict(sorted(stats.items())), "audits": audits, "fold": folded,
        "store_diff": {"counts": diff["counts"], "store_items": diff["store_items"]},
        "compile": compiled,
        "tier0": {"sessions": tier0["sessions"], "proposals": len(tier0["proposals"]),
                  "tier1_events": tier0.get("tier1_events", 0)},
        "usage": {"tokens_spent": int(usage[0]), "cost_spent_usd": float(usage[1])},
        "verify": report, **({"published": published} if published else {}),
    }


def finalize_without_backend(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run: sqlite3.Row,
    plan: dict[str, Any], judge: Judge | None,
) -> dict[str, Any]:
    """``inference.mode = none`` / ``work_pull``: audit + finalize once nothing is owed."""
    run_id, mode = run["run_id"], config.inference.mode
    acct = ledger.accounting(conn, run_id)
    if acct.unaccounted and mode not in ("none", "work_pull"):
        raise MissingDependencyError(
            f"inference.mode = {mode!r} requires a configured backend for the Tier-1 Map",
            details={"run_id": run_id, "unaccounted": acct.unaccounted, "mode": mode},
        )
    if not acct.unaccounted:
        proj = open_run_projection(paths)  # I5: pull runs are audited before finalize
        try:
            audit = audit_pull_run(
                conn, proj, run_id, rate=float(plan.get("audit_rate", 0.05)),
                preset=plan.get("preset") or run["preset"] or "balanced", judge=judge)
        finally:
            clear_memo(proj)
            proj.close()
        if not audit["requeued"]:
            return finalize_run(conn, paths, config, run_id, backend=None, stats=Counter(),
                                audits=[audit])
        acct = ledger.accounting(conn, run_id)  # misses re-queued for pull workers
    tier0 = run_tier0_report(conn, paths, config, run_id=run_id)
    waiting = "AWAITING_WORKERS" if mode == "work_pull" else "TIER0_ONLY"
    return {"run_id": run_id, "status": waiting if acct.unaccounted else "TIER0_COMPLETE",
            "quarantined_units": int(acct.segment_states.get("QUARANTINED", 0)),
            "tier0": tier0, "accounting": acct.to_dict(),
            "next": "configure [inference] or run `aitopsy work claim` workers"}


__all__ = [
    "audit_round",
    "finalize_run",
    "finalize_without_backend",
    "publish_completion",
    "resolve_run",
    "set_status",
    "verify_state",
]
