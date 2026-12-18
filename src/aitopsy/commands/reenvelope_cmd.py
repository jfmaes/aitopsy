"""``aitopsy re-envelope``: re-stamp compiled artifacts with 4-tier provenance in place."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import board
from aitopsy.errors import UsageError
from aitopsy.pipeline.reenvelope import reenvelope
from aitopsy.pipeline.suppress import read_ids

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_reenvelope(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    run_id = getattr(args, "run_id", None)
    ids = read_ids(getattr(args, "ids", None) or []) or None
    with board(ctx, readonly=bool(getattr(args, "dry_run", False))) as conn:
        if run_id and conn.execute("SELECT 1 FROM runs WHERE run_id = ?",
                                   (run_id,)).fetchone() is None:
            raise UsageError(f"unknown run {run_id}", details={"run_id": run_id})
        result = reenvelope(conn, ctx.paths, ctx.config, run_id=run_id, artifact_ids=ids,
                            rekind=bool(getattr(args, "rekind", False)),
                            dry_run=bool(getattr(args, "dry_run", False)))
    if result["dry_run"]:
        result["next"] = "Review holds and the proposed version changes. No writes were queued."
    else:
        result["next"] = "aitopsy sync  # deliver the re-stamped envelopes in place"
    return result


__all__ = ["run_reenvelope"]
