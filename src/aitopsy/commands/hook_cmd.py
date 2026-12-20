"""``aitopsy hook {session-end,mirror}``: zero-daemon harness lifecycle hooks.

Neither hook ever reads stdin: harnesses pipe untrusted session JSON into hook
commands, and none of it is trusted here.

* ``session-end`` runs one incremental blackboard delta via
  :func:`aitopsy.pipeline.delta.execute_incremental`.
* ``mirror`` runs one incremental transcript mirror refresh using the warm
  per-chat cache (``require_warm=True``) — never triggering a cold rebuild or
  blocking on a busy lock — and optionally pushes ``open/`` when its generation
  changed. ``--detach`` launches a single one-shot detached child process (no
  resident daemon) so the calling harness returns immediately.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands.run_work import run_incremental
from aitopsy.errors import AitopsyError, RetryableError
from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_session_end(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    return {"hook": "session-end", **run_incremental(args, ctx)}


def _read_lane_generation(out_dir: Path, lane: str, machine: str) -> str | None:
    manifest_lane = "open" if lane == "open" else "hidden"
    mp = out_dir / manifest_lane / machine / TELEMETRY_MANIFEST_NAME
    if mp.is_symlink() or not mp.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("generation"), str):
            return str(data["generation"])
    return None


def _spawn_detached_mirror(args: argparse.Namespace, ctx: CommandContext, out_dir: Path) -> int:
    cmd = [sys.executable, "-m", "aitopsy", "hook", "mirror", "--out", str(out_dir), "--json"]
    if getattr(args, "config", None):
        cmd.extend(["--config", str(args.config)])
    if getattr(args, "state_dir", None):
        cmd.extend(["--state-dir", str(args.state_dir)])
    elif ctx.paths.state_dir:
        cmd.extend(["--state-dir", str(ctx.paths.state_dir)])
    if getattr(args, "push", False):
        cmd.append("--push")
    lane = getattr(args, "lane", None)
    if lane:
        cmd.extend(["--lane", str(lane)])
    if getattr(args, "machine", None):
        cmd.extend(["--machine", str(args.machine)])
    if getattr(args, "harness", None):
        cmd.extend(["--harness", str(args.harness)])

    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        kwargs["creationflags"] = creationflags
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return int(proc.pid)


def run_mirror_hook(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """One-shot incremental transcript mirror refresh (never blocks, never runs cold)."""
    from aitopsy.transcripts import SOURCES, export_transcripts, resolve_machine_label

    raw_out = getattr(args, "out", None) or ctx.config.transcripts.out or "~/aitopsy-transcripts"
    out_dir = Path(raw_out).expanduser()
    explicit_machine = getattr(args, "machine", None)
    resolved_machine = resolve_machine_label(explicit_machine)
    lane = str(getattr(args, "lane", None) or "open")
    do_push = bool(getattr(args, "push", False))
    detach = bool(getattr(args, "detach", False))
    harness = getattr(args, "harness", None)

    if detach:
        pid = _spawn_detached_mirror(args, ctx, out_dir)
        return {
            "hook": "mirror",
            "detached": True,
            "pid": pid,
            "out": str(out_dir),
            "machine": resolved_machine,
            "push": do_push,
        }

    sources = (str(harness),) if harness else SOURCES
    prev_gen = _read_lane_generation(out_dir, lane, resolved_machine)
    try:
        res = export_transcripts(
            ctx.config,
            out_dir,
            machine=explicit_machine,
            sources=sources,
            cache_dir=ctx.paths.cache_dir,
            require_warm=True,
        )
    except RetryableError:
        return {
            "hook": "mirror",
            "skipped": "busy",
            "out": str(out_dir),
            "machine": resolved_machine,
        }

    eff_machine = str(res.get("machine") or resolved_machine)
    skipped = res.get("skipped")
    if skipped == "cold":
        return {
            "hook": "mirror",
            "skipped": "cold",
            "out": str(out_dir),
            "machine": eff_machine,
            "hint": f"run `aitopsy transcripts --out {out_dir}` once to warm the cache",
        }
    if skipped == "busy":
        return {
            "hook": "mirror",
            "skipped": "busy",
            "out": str(out_dir),
            "machine": eff_machine,
        }

    new_gen = _read_lane_generation(out_dir, lane, eff_machine)
    changed = bool(new_gen and new_gen != prev_gen)
    push_result: dict[str, Any] | None = None
    push_error: str | None = None
    if do_push and changed:
        from aitopsy.remote.client import push_lane

        try:
            push_result = push_lane(
                ctx.config,
                out_dir,
                lane=lane,
                machine=eff_machine,
            )
        except (AitopsyError, OSError) as exc:
            push_error = f"{type(exc).__name__}: {exc}"

    out_payload: dict[str, Any] = {
        "hook": "mirror",
        "skipped": None,
        "out": str(out_dir),
        "machine": eff_machine,
        "lane": lane,
        "generation_changed": changed,
        "generation": new_gen,
        "mirror": res,
        "pushed": push_result,
    }
    if push_error is not None:
        out_payload["push_error"] = push_error
    return out_payload


__all__ = ["run_mirror_hook", "run_session_end"]
