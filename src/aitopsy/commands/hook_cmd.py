"""``aitopsy hook session-end``: a harness session ended -> run one incremental delta.

The hook never reads stdin: harnesses pipe session JSON (paths, transcript excerpts)
into hook commands, and none of it is trusted here. Store selection comes only from
``--store`` / ``--harness`` and the committed source cursors, and the delta itself is
:func:`aitopsy.pipeline.delta.execute_incremental` — identical to
``aitopsy run --incremental``.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from aitopsy.commands.run_work import run_incremental

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_session_end(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    return {"hook": "session-end", **run_incremental(args, ctx)}


__all__ = ["run_session_end"]
