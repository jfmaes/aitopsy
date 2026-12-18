"""``aitopsy liveness [--workspace DIR] [--run ID] [--retract-stale]``.

Checks the active decisions and compiled artifacts of the workspace's project against
the exact Git HEAD of that workspace (read-only Git, nothing is executed) and, with
``--retract-stale``, atomically retracts subjects whose anchors all went missing.
An unknown ``--run`` exits 2; a missing repository or HEAD yields a clean diagnostic
with zero retractions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import board
from aitopsy.pipeline.liveness import check_liveness

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_liveness(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    workspace = getattr(args, "workspace", None) or getattr(args, "root", None)
    run_id = getattr(args, "run", None) or getattr(args, "run_id", None)
    retract = bool(getattr(args, "retract_stale", False) or getattr(args, "retract", False))
    with board(ctx) as conn:
        return check_liveness(
            conn, ctx.paths, ctx.config,
            workspace=Path(workspace) if workspace else Path.cwd(),
            run_id=run_id, retract_stale=retract,
        )


__all__ = ["run_liveness"]
