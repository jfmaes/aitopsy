"""``aitopsy suppress``: durable operator suppression + atomic delivery retraction.

Thin CLI shell over :mod:`aitopsy.pipeline.suppress` (ids from ``--ids`` /
``--ids-file``, evidence scopes from ``--conv-ids`` / ``--sql-conv-ids`` / ``--evidence``)
plus an optional ``--re-envelope`` pass over every surviving artifact. The live projection
is opened read-only so the request can prove same-chat repeats in a note's pinned version;
a projection that is absent or cannot be opened proves nothing more, and the request still
applies.
"""

from __future__ import annotations

import argparse
import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import board
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence.projection_history import projection_reader
from aitopsy.pipeline.suppress import SuppressRequest, read_ids, select_conv_ids, suppress

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


@contextlib.contextmanager
def _projection(ctx: CommandContext) -> Iterator[sqlite3.Connection | None]:
    """The live projection, read-only (``None``: absent or not openable)."""
    with contextlib.ExitStack() as stack:
        try:
            proj = stack.enter_context(
                projection_reader(ctx.paths.state_dir / "projection.sqlite"))
        except (AitopsyError, OSError, sqlite3.Error):
            proj = None
        yield proj


def _ids(args: argparse.Namespace) -> list[str]:
    values = list(getattr(args, "ids", None) or [])
    ids_file = getattr(args, "ids_file", None)
    if ids_file:
        path = Path(ids_file).expanduser()
        if not path.is_file():
            raise UsageError(f"--ids-file not found: {ids_file}", details={"path": ids_file})
        values.append(path.read_text(encoding="utf-8"))
    return read_ids(values)


def run_suppress(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    ids = _ids(args)
    conv_ids = read_ids(getattr(args, "conv_ids", None) or [])
    ranges = [r for r in (getattr(args, "evidence", None) or []) if r.strip()]
    sql = getattr(args, "sql_conv_ids", None)
    backfill = bool(getattr(args, "backfill_retracted", False))
    reenvelope = bool(getattr(args, "re_envelope", False))
    if not (ids or conv_ids or ranges or sql or backfill or reenvelope):
        raise UsageError(
            "nothing to suppress: pass --ids/--ids-file, --conv-ids/--sql-conv-ids/--evidence, "
            "--backfill-retracted or --re-envelope",
            details={"usage": "aitopsy suppress --reason REASON [--cohort NAME] (--ids ID ...)"},
        )
    with (board(ctx, readonly=bool(getattr(args, "dry_run", False))) as conn,
          _projection(ctx) as proj):
        if sql:
            conv_ids = list(dict.fromkeys([*conv_ids, *select_conv_ids(conn, sql)]))
        req = SuppressRequest(
            ids=ids, conv_ids=conv_ids, ranges=ranges, cohort=str(args.cohort or ""),
            reason=str(args.reason), backfill_retracted=backfill,
            cascade_maps=not bool(getattr(args, "no_cascade", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        result = suppress(conn, req, projection=proj)
        if reenvelope:
            from aitopsy.pipeline.reenvelope import reenvelope as restamp

            result["re_envelope"] = restamp(
                conn, ctx.paths, ctx.config, rekind=bool(getattr(args, "rekind", False)),
                dry_run=req.dry_run,
            )
    result["next"] = "aitopsy sync --retry  # deliver the queued RETRACT/UPSERT rows"
    return result


__all__ = ["run_suppress"]
