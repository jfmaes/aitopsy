"""On-demand Tier-0 (+ fused Tier-1) detector sweep for ``aitopsy report --tier0``.

Runs when ``friction_events`` is still empty (e.g. right after ``plan-run``, before any
``run``), so the S4 report is never a page of zeros. Sessions are rebuilt with their
tool metadata, workspace ``AGENTS.md``/``CLAUDE.md`` rules become ``D12``/``D13``
predicates, Tier-1 candidates/annotations are fused in, and the ranked proposals are
persisted idempotently. Zero LLM calls.

Exclusions hold here exactly as in ``report --full``: the operator's own configuration
(``[privacy].restricted_terms``) decides which conversations are analysed and fused, and a
restricted workspace's instruction, skill, MCP and plugin files are never read
(:func:`~aitopsy.utilization.board_sessions.scan_roots`).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.objects import ObjectStore
from aitopsy.commands._common import latest_run_id
from aitopsy.domain.utilization import FrictionEvent
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.store_diff import plan_roots
from aitopsy.policy.restricted import matcher_for
from aitopsy.utilization import (
    DetectorContext,
    fuse_tier1_events,
    load_board_sessions,
    load_workspace_rule_predicates,
    run_detectors,
)
from aitopsy.utilization.board_sessions import scan_roots, workspace_dirs
from aitopsy.utilization.customization_audit import customization_events

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def workspace_roots(
    ctx: CommandContext, conn: sqlite3.Connection, *, run_id: str | None = None
) -> list[Path]:
    """Configured roots, invoking dir, run plan roots, and recorded workspace dirs.

    A workspace the operator restricted is never among them (nothing inside it is read).
    """
    matcher = matcher_for(ctx.config)
    roots = [Path(r).expanduser() for r in ctx.config.sources.roots]
    roots.append(Path.cwd())
    if run_id is not None:
        roots.extend(Path(r).expanduser() for r in plan_roots(conn, run_id))
    roots.extend(workspace_dirs(conn, matcher=matcher))
    return scan_roots(roots, matcher)


def persist(conn: sqlite3.Connection, events: list[FrictionEvent]) -> list[dict[str, Any]]:
    """Keep the CLI sweep and run finalization on the same grouping and scope policy."""
    from aitopsy.pipeline.tier0 import persist_proposals

    return persist_proposals(conn, events)


def sweep(ctx: CommandContext, conn: sqlite3.Connection, *, force: bool = False) -> dict:
    """Populate/refresh ``friction_events`` and proposals idempotently (zero LLM calls)."""
    del force
    path = ctx.paths.state_dir / "projection.sqlite"
    if not path.is_file():
        return {"ran": False, "reason": "no evidence projection yet (run `aitopsy plan-run`)"}
    run_id = latest_run_id(conn)
    proj = open_projection(path)
    try:
        sessions = load_board_sessions(conn, proj, run_id=run_id, config=ctx.config)
    finally:
        proj.close()
    store = ObjectStore(conn, overflow_dir=ctx.paths.objects_dir)
    roots = workspace_roots(ctx, conn, run_id=run_id)
    rules = load_workspace_rule_predicates(roots, conn=conn, store=store,
                                           matcher=matcher_for(ctx.config))
    tier0 = run_detectors(sessions, DetectorContext(rules=rules))
    custom = customization_events(roots, sessions)
    seen = {e.friction_id for e in tier0}
    base = [*tier0, *(e for e in custom if e.friction_id not in seen)]
    fused = fuse_tier1_events(conn, sessions, tier0=base, run_id=run_id, config=ctx.config)
    proposals = persist(conn, fused)
    return {
        "ran": True,
        "run_id": run_id,
        "sessions": len(sessions),
        "rules": len(rules),
        "tier0_events": len(tier0),
        "customization_events": len(custom),
        "tier1_events": max(0, len(fused) - len(base)),
        "proposals": len(proposals),
        "llm_calls": 0,
    }


__all__ = ["persist", "sweep", "workspace_roots"]
