"""``aitopsy replay --verify | --refold [--run ID]``: deterministic, zero-LLM replay.

The live ``blackboard.sqlite`` and ``projection.sqlite`` are opened strictly
read-only (``connect(..., readonly=True)``; WAL preserved, never ``immutable=1``).
This command never calls ``board(ctx)`` / ``open_board()`` / ``open_projection()``,
so it can neither create nor migrate state; scratch work is ``:memory:`` only. The
projection, when present, gives ``--verify`` the frozen evidence and ``--refold`` the
runs' pinned authorship of sources a later import rewrote.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.errors import AccessError, UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

PROJECTION_FILENAME = "projection.sqlite"


@contextmanager
def _readonly(path: Any, *, required: bool) -> Iterator[sqlite3.Connection | None]:
    if not path.is_file():
        if required:
            raise AccessError("no blackboard to replay; run `aitopsy plan-run` first")
        yield None
        return
    conn = connect(path, readonly=True)
    try:
        yield conn
    finally:
        conn.close()


def run_replay(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    verify = bool(getattr(args, "verify", False))
    refold = bool(getattr(args, "refold", False))
    if verify == refold:
        raise UsageError("choose exactly one of --verify or --refold")
    run_id = getattr(args, "run_id", None) or getattr(args, "run", None)
    with _readonly(ctx.paths.board_path, required=True) as conn:
        assert conn is not None
        with _readonly(ctx.paths.state_dir / PROJECTION_FILENAME, required=False) as proj:
            if refold:
                from aitopsy.pipeline.replay_fold import refold_run

                return refold_run(conn, run_id=run_id, proj=proj)
            from aitopsy.pipeline.replay import verify_replay

            return verify_replay(conn, proj, ctx.paths, run_id=run_id)


__all__ = ["run_replay"]
