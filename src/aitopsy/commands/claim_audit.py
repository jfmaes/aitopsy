"""Local evidence review. Never migrate, acquire a worker or put claims in output."""

from __future__ import annotations

import argparse
from contextlib import closing
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect, transaction
from aitopsy.commands._common import latest_run_id
from aitopsy.commands.show_report import projection_path
from aitopsy.errors import AccessError, UsageError
from aitopsy.pipeline.claim_audit import audit_run

if TYPE_CHECKING:
    from aitopsy.cli import CommandContext


def run_claim_audit(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    terms = [term.strip().casefold() for term in args.term]
    if len(terms) > 20 or any(not term or len(term) > 256 for term in terms):
        raise UsageError("supply at most 20 nonempty terms of at most 256 characters")
    if not 0 <= args.limit <= 1000:
        raise UsageError("--limit must be between 0 and 1000")
    if args.antigravity_root:
        if args.run_id or args.harness:
            raise UsageError("--antigravity-root cannot be combined with --run or --harness")
        from aitopsy.pipeline.claim_audit import audit_transcripts

        return audit_transcripts(ctx.config, args.antigravity_root, terms, before=args.before)
    if args.before is not None:
        raise UsageError("--before requires --antigravity-root")
    paths = ctx.paths
    if not paths.board_path.is_file() or not projection_path(ctx).is_file():
        raise AccessError("claim review needs an existing board and evidence projection")
    with (
        closing(connect(paths.board_path, readonly=True)) as conn,
        closing(connect(projection_path(ctx), readonly=True)) as proj,
        transaction(conn),
        transaction(proj),
    ):
        run_id = args.run_id or latest_run_id(conn)
        if (
            not run_id
            or not conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone()
        ):
            raise UsageError("select an existing run with --run")
        return audit_run(conn, proj, paths, ctx.config, run_id, args.harness, terms, args.limit)
