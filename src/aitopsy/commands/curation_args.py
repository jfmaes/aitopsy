"""Lazy handlers for the knowledge-curation commands.

``suppress``, ``re-envelope``, ``pin-runs`` and ``federate-specs`` import their
implementation only when they run (the spine's ``--help`` never loads them), and
cross-flag rules are validated here (exit 2 on conflicts).
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from aitopsy.errors import UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_suppress(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if getattr(args, "rekind", False) and not getattr(args, "re_envelope", False):
        raise UsageError("--rekind applies to `aitopsy suppress --re-envelope` only")
    from aitopsy.commands.suppress_cmd import run_suppress as impl

    return impl(args, ctx)


def run_reenvelope(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if getattr(args, "run_id", None) and getattr(args, "ids", None):
        raise UsageError("choose one of --run or --ids for `aitopsy re-envelope`")
    from aitopsy.commands.reenvelope_cmd import run_reenvelope as impl

    return impl(args, ctx)


def run_pin_runs(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.commands.pin_runs_cmd import run_pin_runs as impl

    return impl(args, ctx)


def run_federate_specs(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.commands.federate_cmd import run_federate_specs as impl

    return impl(args, ctx)


CURATION_HANDLERS = {
    "suppress": run_suppress,
    "re-envelope": run_reenvelope,
    "pin-runs": run_pin_runs,
    "federate-specs": run_federate_specs,
}

__all__ = ["CURATION_HANDLERS"]
