"""``aitopsy mcp``: launch the project- and lane-scoped stdio MCP server.

stdout carries JSON-RPC frames only. :func:`run_mcp` therefore never returns a
result dict for the CLI spine to print: it serves until EOF and then exits the
process with the server's code (``SystemExit``), so no banner or trailing JSON can
ever reach the client. Use :func:`serve_stdio` from tests or embedding code.

All databases are opened read-only; ``blackboard.sqlite`` is opened read-write
only inside ``aitopsy_record_feedback``. Nothing is created or migrated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NoReturn, TextIO

from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import serve

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def _binding(args: argparse.Namespace, ctx: CommandContext) -> Any:
    workspace = getattr(args, "workspace", None)
    return bind(
        ctx.config,
        project=getattr(args, "project", None),
        max_lane=getattr(args, "max_lane", None) or getattr(args, "lane", None),
        workspace=Path(workspace).expanduser() if workspace else None,
    )


def serve_stdio(
    args: argparse.Namespace,
    ctx: CommandContext,
    *,
    stdin: BinaryIO,
    stdout: BinaryIO,
    stderr: TextIO,
) -> int:
    """Bind once (``UsageError`` before any frame is read), then serve until EOF."""
    binding = _binding(args, ctx)
    return serve(binding, ctx.paths, ctx.config, stdin=stdin, stdout=stdout, stderr=stderr)


def run_mcp(args: argparse.Namespace, ctx: CommandContext) -> NoReturn:
    code = serve_stdio(
        args, ctx, stdin=sys.stdin.buffer, stdout=sys.stdout.buffer, stderr=sys.stderr
    )
    raise SystemExit(code)


__all__ = ["run_mcp", "serve_stdio"]
