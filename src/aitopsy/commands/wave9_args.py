"""Wave 9 command wrappers: flag validation plus *lazy* handler imports.

The argument contract lives in :data:`aitopsy.cli.PLANNED_COMMANDS`; this module
validates cross-flag rules (exit 2 on conflicts) and imports each implementation
module only when its command runs, so ``aitopsy --help`` and every other command keep
working in builds where a Wave 9 module (``liveness_cmd``, ``interventions_cmd``,
``mcp_cmd``, ``replay_cmd``, ``adapter_cmd``) is not present yet.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TextIO

from aitopsy.errors import CommandNotImplementedError, UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def validate_run_flags(args: argparse.Namespace) -> None:
    """Reject conflicting ``aitopsy run`` flag combinations (exit 2)."""
    incremental = bool(getattr(args, "incremental", False))
    if getattr(args, "store", None) and not incremental:
        raise UsageError("--store applies to `aitopsy run --incremental` only")
    if incremental and getattr(args, "plan_id", None):
        raise UsageError("--incremental plans its own delta; it cannot take --plan")
    if incremental and getattr(args, "pilot", False):
        raise UsageError("--incremental cannot be combined with --pilot")
    if getattr(args, "pilot", False) and getattr(args, "resume", False):
        raise UsageError("choose one of --pilot or --resume")


def _delegate(command: str, module: str, *names: str) -> Callable[..., Any]:
    try:
        mod = importlib.import_module(f"aitopsy.commands.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"aitopsy.commands.{module}":
            raise
        raise CommandNotImplementedError(
            f"`aitopsy {command}` is not available in this build",
            details={"command": command, "module": module, "status": "planned"},
        ) from exc
    for name in names:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise CommandNotImplementedError(
        f"`aitopsy {command}` has no handler in aitopsy.commands.{module}",
        details={"command": command, "module": module, "expected": list(names)},
    )


def run_hook(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """``aitopsy hook {session-end,mirror,recall,status,install,uninstall}``: zero-daemon hooks."""
    if args.action == "session-end":
        from aitopsy.commands.hook_cmd import run_session_end

        return run_session_end(args, ctx)
    if args.action == "mirror":
        from aitopsy.commands.hook_cmd import run_mirror_hook

        return run_mirror_hook(args, ctx)
    if args.action == "status":
        from aitopsy.commands.hook_install import run_hook_status

        return run_hook_status(args, ctx)
    if args.action == "install":
        from aitopsy.commands.hook_install import run_hook_install

        return run_hook_install(args, ctx)
    if args.action == "uninstall":
        from aitopsy.commands.hook_install import run_hook_uninstall

        return run_hook_uninstall(args, ctx)
    raise UsageError(
        f"unknown hook action {args.action!r}",
        details={
            "usage": (
                "aitopsy hook session-end [--store ID] [--harness ID] | "
                "aitopsy hook mirror [--out DIR] [--push] [--lane {open,private}] [--detach] | "
                "aitopsy hook recall [--harness {claude,codex,antigravity,cursor}] | "
                "aitopsy hook status [--dir DIR] | "
                "aitopsy hook {install,uninstall} [--target {claude,codex,all}] "
                "[--recall] [--commit]"
            )
        },
    )


def run_liveness(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    return _delegate("liveness", "liveness_cmd", "run_liveness", "run")(args, ctx)


def run_interventions(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    return _delegate("interventions", "interventions_cmd", "run_interventions", "run")(args, ctx)


def run_replay(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    verify, refold = bool(getattr(args, "verify", False)), bool(getattr(args, "refold", False))
    if verify == refold:
        raise UsageError("`aitopsy replay` needs exactly one of --verify or --refold",
                         details={"usage": "aitopsy replay (--verify | --refold) [--run ID]"})
    return _delegate("replay", "replay_cmd", "run_replay", "run")(args, ctx)


_ADAPTER_USAGE = ("aitopsy adapter {list | init NAME --kind {source,sink} [--dir DIR] "
                  "| verify ADAPTER_ID [--roots DIR ...]}")


def validate_adapter_flags(args: argparse.Namespace) -> None:
    action, target = args.action, getattr(args, "target", None)
    kind, folder, roots = getattr(args, "kind", None), getattr(args, "dir", None), getattr(
        args, "roots", None)
    problems = []
    if action == "list" and (target or kind or folder or roots):
        problems.append("`adapter list` takes no arguments")
    if action == "init":
        if not target or not kind:
            problems.append("`adapter init` needs NAME and --kind {source,sink}")
        if roots:
            problems.append("--roots applies to `adapter verify` only")
    if action == "verify":
        if not target:
            problems.append("`adapter verify` needs ADAPTER_ID")
        if kind or folder:
            problems.append("--kind/--dir apply to `adapter init` only")
    if problems:
        raise UsageError("; ".join(problems), details={"usage": _ADAPTER_USAGE})


def run_adapter(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    validate_adapter_flags(args)
    return _delegate("adapter", "adapter_cmd", "run_adapter", "run")(args, ctx)


def run_mcp(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Envelope path is never used for ``mcp`` (the spine dispatches stdio first)."""
    raise UsageError("`aitopsy mcp serve` runs over stdio and has no --json envelope")


def run_mcp_stdio(args: argparse.Namespace, ctx: CommandContext, *, err: TextIO) -> int:
    """``aitopsy mcp serve``: hand raw binary stdio to the MCP server; return its exit code."""
    if args.action != "serve":
        raise UsageError(f"unknown mcp action {args.action!r}",
                         details={"usage": "aitopsy mcp serve [--project KEY] "
                                           "[--max-lane LANE] [--workspace DIR]"})
    serve = _delegate("mcp", "mcp_cmd", "serve_stdio")
    return int(serve(args, ctx, stdin=sys.stdin.buffer, stdout=sys.stdout.buffer, stderr=err))


WAVE9_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "hook": run_hook,
    "liveness": run_liveness,
    "interventions": run_interventions,
    "mcp": run_mcp,
    "replay": run_replay,
    "adapter": run_adapter,
}
STDIO_HANDLERS: dict[str, Callable[..., int]] = {"mcp": run_mcp_stdio}


__all__ = [
    "STDIO_HANDLERS",
    "WAVE9_HANDLERS",
    "run_adapter",
    "run_hook",
    "run_interventions",
    "run_liveness",
    "run_mcp",
    "run_mcp_stdio",
    "run_replay",
    "validate_adapter_flags",
    "validate_run_flags",
]
