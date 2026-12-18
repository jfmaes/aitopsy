"""``aitopsy pin-runs``: freeze historical evidence pins before any re-ingest.

Pins every ``(run_id, conv_id)`` ledger pair that has no pin yet, per conversation (a run
that already pinned some chats still gets the rest), whenever its frozen segment revision
still matches the live projection. Overwritten text is never certified: drifted or
revision-less conversations are only counted.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.commands._common import board
from aitopsy.errors import UsageError
from aitopsy.evidence.projection_history import pin_runs
from aitopsy.pipeline.ingest import open_run_projection, projection_path

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_pin_runs(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    run_ids = [r for r in (getattr(args, "run_id", None) or []) if r]
    if not projection_path(ctx.paths).exists():
        raise UsageError("no projection.sqlite yet: nothing can be pinned",
                         details={"state_dir": str(ctx.paths.state_dir)})
    with board(ctx, readonly=bool(getattr(args, "dry_run", False))) as conn:
        for rid in run_ids:
            if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (rid,)).fetchone() is None:
                raise UsageError(f"unknown run {rid}", details={"run_id": rid})
        proj = (connect(projection_path(ctx.paths), readonly=True)
                if getattr(args, "dry_run", False) else open_run_projection(ctx.paths))
        try:
            return pin_runs(conn, proj, run_ids=run_ids or None,
                            dry_run=bool(getattr(args, "dry_run", False)))
        finally:
            proj.close()


__all__ = ["run_pin_runs"]
