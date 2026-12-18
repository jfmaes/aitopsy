"""``interventions list|evaluate [ID]``: frozen activation, arm counts, advisory verdicts.

``list`` reports each intervention with its frozen ``activated_at`` (first entry into
``SHADOW_ACTIVE`` or consented ``CANARY``), per-arm observation counts, and agent
feedback counts (when the board has ``agent_feedback``). ``evaluate`` returns the
advisory recommendation only; nothing is applied, promoted or reverted.
"""

from __future__ import annotations

import argparse
import sqlite3
from typing import TYPE_CHECKING, Any

from aitopsy.board import interventions as iv
from aitopsy.commands._common import board
from aitopsy.errors import UsageError
from aitopsy.utilization.observation_loop import evaluate_interventions
from aitopsy.utilization.proposal_guard import ProposalGuard

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

FEEDBACK_VERDICTS = ("stale", "helpful", "harmful")


def _feedback(conn: sqlite3.Connection, intervention_id: str) -> dict[str, int]:
    counts = dict.fromkeys(FEEDBACK_VERDICTS, 0)
    if not iv.has_table(conn, "agent_feedback"):
        return counts
    for verdict, n in conn.execute(
        "SELECT verdict, COUNT(*) FROM agent_feedback WHERE target_kind = 'intervention' "
        "AND target_id = ? GROUP BY verdict",
        (intervention_id,),
    ):
        if verdict in counts:
            counts[verdict] = int(n)
    return counts


def _arms(conn: sqlite3.Connection, intervention_id: str) -> dict[str, int]:
    out = {"treated_n": 0, "baseline_n": 0}
    for arm, n in conn.execute(
        "SELECT arm, COALESCE(SUM(successes + failures), 0) FROM intervention_observations "
        "WHERE intervention_id = ? GROUP BY arm",
        (intervention_id,),
    ):
        out[f"{arm}_n"] = int(n)
    return out


def list_interventions(
    conn: sqlite3.Connection, intervention_id: str | None = None, *,
    ctx: CommandContext | None = None,
) -> dict[str, Any]:
    scoped = "project_key" in iv.columns(conn, "utilization_proposals")
    guard = ProposalGuard.load(conn, ctx.config if ctx else None,
                               ctx.paths.objects_dir if ctx else None)
    sql = (
        "SELECT i.intervention_id, i.proposal_id, i.state, i.causal_label, i.applied_at, "
        "i.created_at, i.updated_at, p.* "
        "FROM interventions i LEFT JOIN utilization_proposals p "
        "ON p.proposal_id = i.proposal_id"
    )
    params: tuple[Any, ...] = ()
    if intervention_id is not None:
        sql += " WHERE i.intervention_id = ?"
        params = (intervention_id,)
    rows = conn.execute(sql + " ORDER BY i.intervention_id", params).fetchall()
    if intervention_id is not None and not rows:
        raise UsageError(
            f"unknown intervention {intervention_id}", details={"intervention_id": intervention_id}
        )
    items = []
    for row in rows:
        iid = str(row["intervention_id"])
        # Preserve the intervention's audit trail without repeating a withdrawn title.
        visible = row["title"] is not None and guard.visible(row)
        items.append(
            {
                "intervention_id": iid,
                "proposal_id": row["proposal_id"],
                "state": row["state"],
                "causal_label": row["causal_label"],
                "activated_at": row["applied_at"],
                "title": row["title"] if visible else None,
                "withheld": not visible,
                "detector_id": row["detector_id"],
                "actuator_id": row["actuator_id"],
                "project_key": row["project_key"] if visible and scoped else None,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "observations": _arms(conn, iid),
                "feedback": _feedback(conn, iid),
            }
        )
    return {"count": len(items), "interventions": items}


def run_interventions(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    action = getattr(args, "action", None) or "list"
    target = getattr(args, "intervention_id", None) or None
    if action not in ("list", "evaluate"):
        raise UsageError(f"unknown interventions action {action!r}; use list or evaluate")
    with board(ctx) as conn:
        if action == "list":
            return list_interventions(conn, target, ctx=ctx)
        return evaluate_interventions(conn, ctx.paths, ctx.config, intervention_id=target)


__all__ = ["FEEDBACK_VERDICTS", "list_interventions", "run_interventions"]
