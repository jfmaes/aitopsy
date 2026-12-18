"""``aitopsy federate-specs``: federate committed canonical specs into knowledge spaces.

The manifest defaults to ``federation.toml`` next to the active ``config.toml``. A
``--dry-run`` opens the board read-only (or not at all) and never contacts a sink.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.commands._common import board
from aitopsy.errors import UsageError
from aitopsy.federation import federate, load_manifest

if TYPE_CHECKING:  # pragma: no cover
    import sqlite3

    from aitopsy.cli import CommandContext


def manifest_path(args: argparse.Namespace, ctx: CommandContext) -> Path:
    explicit = getattr(args, "manifest", None)
    path = Path(explicit).expanduser() if explicit else ctx.paths.config_file.parent / (
        "federation.toml")
    if not path.is_file():
        raise UsageError(
            f"federation manifest not found: {path}",
            details={"path": str(path),
                     "hint": "copy examples/federation.example.toml and pass --manifest"},
        )
    return path


@contextlib.contextmanager
def _readonly_board(ctx: CommandContext) -> Iterator[sqlite3.Connection | None]:
    path = ctx.paths.board_path
    if not path.is_file():
        yield None
        return
    conn = connect(path, readonly=True)
    try:
        has = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'canonical_docs'").fetchone()
        yield conn if has else None
    finally:
        conn.close()


def run_federate_specs(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    manifest = load_manifest(manifest_path(args, ctx), buckets=tuple(ctx.config.privacy.buckets))
    only = [k for k in (getattr(args, "only", None) or []) if k]
    dry_run = bool(getattr(args, "dry_run", False))
    purge = bool(getattr(args, "purge_missing", False))
    if purge and only:
        raise UsageError("--purge-missing cannot be combined with --only")
    opener = _readonly_board(ctx) if dry_run else board(ctx)
    with opener as conn:
        return federate(conn, ctx.paths, ctx.config, manifest, only=only or None,
                        dry_run=dry_run, purge_missing=purge)


__all__ = ["manifest_path", "run_federate_specs"]
