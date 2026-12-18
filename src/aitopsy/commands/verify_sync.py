"""``aitopsy verify --level quick|all`` and ``aitopsy sync --run <id> [--retry]``.

``verify`` delegates to :func:`aitopsy.pipeline.verify_state` when the pipeline is
installed. Without it, a kernel-only check still recomputes the schema version,
the coverage ledger (``UNACCOUNTED == 0``), and (at ``--level all``) the object
store digests and outbox consistency.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from aitopsy.board import ledger
from aitopsy.board.migrate import load_migrations, schema_version
from aitopsy.board.objects import ObjectStore
from aitopsy.commands._common import as_result, board, latest_run_id, optional_module, require
from aitopsy.errors import CoverageError, InvariantError, VerificationError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def kernel_verify(
    ctx: CommandContext, conn: sqlite3.Connection, run_id: str | None, level: str
) -> dict[str, Any]:
    expected = len(load_migrations())
    version = schema_version(conn)
    if version != expected:
        raise InvariantError(f"blackboard schema is at {version}, expected {expected}")
    checks: dict[str, Any] = {"schema_version": version}
    target = run_id or latest_run_id(conn)
    if target is not None:
        report = ledger.accounting(conn, target)
        checks["accounting"] = report.to_dict()
        if not report.ok:
            raise CoverageError(
                f"run {target} is not fully accounted (UNACCOUNTED={report.unaccounted})",
                details=report.to_dict(),
            )
    if level == "all":
        bad = ObjectStore(conn, overflow_dir=ctx.paths.objects_dir).verify_all()
        checks["objects_corrupt"] = bad
        if bad:
            raise InvariantError("object store digest mismatch", details={"objects": bad})
        orphans = conn.execute(
            "SELECT COUNT(*) FROM sink_receipts r LEFT JOIN sink_outbox o "
            "ON o.outbox_id = r.outbox_id WHERE o.outbox_id IS NULL"
        ).fetchone()[0]
        checks["orphan_receipts"] = int(orphans)
        if orphans:
            raise InvariantError("sink receipts without an outbox row")
    return {"ok": True, "level": level, "run_id": target, "engine": "kernel", "checks": checks}


def run_verify(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    pipeline = optional_module("aitopsy.pipeline")
    verify_state = getattr(pipeline, "verify_state", None)
    run_id = getattr(args, "run_id", None)
    with board(ctx, readonly=True) as conn:
        if not callable(verify_state):
            return kernel_verify(ctx, conn, run_id, args.level)
        result = as_result(
            verify_state(conn, ctx.paths, ctx.config, run_id=run_id, level=args.level),
            "verification",
        )
    if result.get("ok") is False:
        raise VerificationError("verification failed", details=result)
    return result


def run_sync(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    resolve_sinks = require("aitopsy.sinks", "resolve_sinks", command="sync")
    sync_outbox = require("aitopsy.sinks", "sync_outbox", command="sync")
    from aitopsy.sinks import SinkRoute

    sinks = resolve_sinks(ctx.config, ctx.paths)
    # CLI calls can share a process. Release our destinations even if opening
    # the board or syncing fails, before a caller moves or backs up a vault.
    with ExitStack() as stack:
        for item in sinks:
            target = item.sink if isinstance(item, SinkRoute) else item
            close = getattr(target, "close", None)
            if callable(close):
                stack.callback(close)
        conn = stack.enter_context(board(ctx))
        result = sync_outbox(
            conn,
            ctx.paths,
            ctx.config,
            sinks=sinks,
            run_id=args.run_id,
            retry_failed=bool(args.retry),
        )
    return as_result(result, "sync")


__all__ = ["kernel_verify", "run_sync", "run_verify"]
