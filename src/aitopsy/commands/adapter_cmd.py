"""``aitopsy adapter list | init NAME [--dir DIR] | verify TARGET [--fixture DIR]``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.errors import UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def _arg(args: argparse.Namespace, *names: str) -> Any:
    return next((getattr(args, n) for n in names if getattr(args, n, None) is not None), None)


def run_adapter(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    action = _arg(args, "action", "adapter_action")
    if action == "list":
        from aitopsy.adapters.catalog import list_catalog

        return list_catalog(config=ctx.config)
    target = _arg(args, "name", "target", "adapter_id", "adapter")
    if not isinstance(target, str) or not target:
        raise UsageError(f"`aitopsy adapter {action}` needs a name or target")
    if action == "init":
        from aitopsy.adapters.scaffold import init_adapter

        return init_adapter(
            target, Path(_arg(args, "dir", "directory") or Path.cwd()),
            kind=_arg(args, "kind"),
        )
    if action == "verify":
        from aitopsy.adapters.conformance import verify_adapter

        return verify_adapter(
            target, fixture=_arg(args, "fixture"), roots=_arg(args, "roots"), config=ctx.config,
        )
    raise UsageError("adapter action must be one of list, init, verify")


__all__ = ["run_adapter"]
