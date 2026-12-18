"""``aitopsy carry-withdrawals``: keep an owner's earlier withdrawals out of a fresh profile.

Operator order (docs/carry-withdrawals.md): plan a fresh private ``work_pull`` profile
(``aitopsy plan-run``), preview with ``carry-withdrawals --from-state OLD``, record with
``--commit`` and an explicit ``--state-dir``, preview again (``additions`` must be ``0``),
and only then claim any work.

The older profile is read sealed (:mod:`aitopsy.board.carry_source`); the engine is
:mod:`aitopsy.pipeline.carry_withdrawals`. Output is a closed set of booleans, integer
counters and fixed text. Every failure is a :class:`~aitopsy.board.carry_source.CarryError`
with a fixed message and no details, so no id, reference, path, name or raw error of either
profile ever reaches stdout or stderr.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.carry_source import CarryError, read_source
from aitopsy.paths import BOARD_FILENAME

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def _same_file(a: Path, b: Path) -> bool:
    try:
        sa, sb = os.stat(a), os.stat(b)
    except OSError:
        return False
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def _inside(path: Path, directory: Path) -> bool:
    """``path`` is ``directory`` or lies below it, by path or by file identity (any alias,
    including case-insensitive or bind-mounted spellings)."""
    if path == directory or directory in path.parents:
        return True
    return any(_same_file(candidate, directory) for candidate in (path, *path.parents))


def refuse_aliases(from_state: Path, state_dir: Path, target_board: Path) -> None:
    """Never let the target be, or live inside, the older profile (any alias)."""
    try:
        old_dir = from_state.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CarryError("carry_source_missing") from exc
    if not old_dir.is_dir():
        raise CarryError("carry_source_missing")
    if _inside(state_dir.resolve(), old_dir) or _same_file(old_dir, state_dir):
        raise CarryError("carry_same_board")
    try:
        real_target = target_board.resolve(strict=True)
    except (OSError, RuntimeError):
        return  # a missing target is reported by the target preflight
    if _inside(real_target, old_dir) or _same_file(old_dir / BOARD_FILENAME, real_target):
        raise CarryError("carry_same_board")


def run_carry_withdrawals(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.pipeline import carry_withdrawals as engine

    commit = bool(getattr(args, "commit", False))
    if commit and not getattr(args, "state_dir", None):
        raise CarryError("carry_commit_needs_state_dir")  # never a default or env target
    raw = getattr(args, "from_state", None)
    if not raw:
        raise CarryError("carry_source_missing")
    try:
        from_state = Path(str(raw)).expanduser()
        refuse_aliases(from_state, ctx.paths.state_dir, ctx.paths.board_path)
        source = read_source(from_state)
        if commit:
            return engine.commit(source, ctx.paths.board_path)
        return engine.preview(source, ctx.paths.board_path)
    except CarryError:
        raise
    except Exception as exc:  # never echo a raw error (sqlite3, OS or typed) or a traceback
        raise CarryError("carry_failed") from exc


__all__ = ["refuse_aliases", "run_carry_withdrawals"]
