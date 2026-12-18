"""``aitopsy proposals compact``: shrink the OPEN backlog (:mod:`aitopsy.utilization.compact`)."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import board
from aitopsy.utilization.compact import compact_proposals

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_compact(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    with board(ctx) as conn:
        result = compact_proposals(
            conn, ctx, dry_run=bool(getattr(args, "dry_run", False)),
            preview_check=not bool(getattr(args, "no_preview_check", False)),
        )
    result["next"] = "aitopsy proposals list --ranked --status OPEN"
    return result


__all__ = ["run_compact"]
