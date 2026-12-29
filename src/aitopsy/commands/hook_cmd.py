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
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands.run_work import run_incremental
from aitopsy.errors import AitopsyError, RetryableError, UsageError
from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_session_end(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    return {"hook": "session-end", **run_incremental(args, ctx)}


def _sync_state_path(cache_dir: Path) -> Path:
    return cache_dir / "hook-sync-state.json"


def _sync_state_key(out_dir: Path, lane: str, machine: str) -> str:
    return f"{out_dir.expanduser().resolve()}|{lane}|{machine}"


@contextlib.contextmanager
def _advisory_file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-platform blocking advisory file lock; refuses symlinks."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_symlink():
        raise UsageError(f"refusing symlinked lock file: {lock_path}")
    fh = lock_path.open("a+b")
    try:
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(lock_path, 0o600)
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        elif os.name == "nt":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        yield
    finally:
        if os.name == "posix":
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        elif os.name == "nt":
            import msvcrt

            with contextlib.suppress(OSError):
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        with contextlib.suppress(OSError):
            fh.close()


@contextlib.contextmanager
def _sync_state_lock(cache_dir: Path) -> Iterator[None]:
    """Serialize ``hook-sync-state.json`` read-modify-write updates."""
    with _advisory_file_lock(cache_dir / "hook-sync-state.lock"):
        yield


@contextlib.contextmanager
def _sync_push_lock(cache_dir: Path, out_dir: Path, lane: str, machine: str) -> Iterator[None]:
    """Serialize remote uploads per ``(out_dir, lane, machine)`` so older gens never roll back."""
    skey = _sync_state_key(out_dir, lane, machine)
    digest = hashlib.sha256(skey.encode("utf-8")).hexdigest()[:16]
    with _advisory_file_lock(cache_dir / f"hook-push-{digest}.lock"):
        yield


def read_hook_sync_state(cache_dir: Path) -> dict[str, Any]:
    """Read persisted per-(out, lane, machine) push acknowledgement state."""
    p = _sync_state_path(cache_dir)
    if p.is_symlink() or not p.is_file():
        return {"entries": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"entries": {}}
    entries = data.get("entries") if isinstance(data, dict) else None
    state: dict[str, Any] = {"entries": dict(entries) if isinstance(entries, dict) else {}}
    last = data.get("last_mirror") if isinstance(data, dict) else None
    if isinstance(last, dict):
        state["last_mirror"] = last
    return state


def _write_hook_sync_state(cache_dir: Path, state: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = _sync_state_path(cache_dir)
    if p.is_symlink():
        return
    fd, tmp_name = tempfile.mkstemp(prefix=".hook-sync-state.", suffix=".tmp", dir=str(cache_dir))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(state, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _record_hook_push_outcome(
    cache_dir: Path,
    out_dir: Path,
    lane: str,
    machine: str,
    attempted_gen: str,
    *,
    push_result: dict[str, Any] | None = None,
    push_error: str | None = None,
) -> None:
    """Atomically update ``hook-sync-state.json`` without clobbering newer pending retries."""
    skey = _sync_state_key(out_dir, lane, machine)
    now_iso = _utc_now_iso()
    with _sync_state_lock(cache_dir):
        sync_state = read_hook_sync_state(cache_dir)
        entry = dict(sync_state["entries"].get(skey) or {})
        disk_gen = _read_lane_generation(out_dir, lane, machine)
        cur_acked = entry.get("last_acked_generation")
        cur_pending = entry.get("pending_generation")

        entry["out"] = str(out_dir.expanduser().resolve())
        entry["lane"] = lane
        entry["machine"] = machine
        entry["last_attempt_at"] = now_iso

        if push_error is not None:
            if disk_gen is not None and disk_gen != attempted_gen:
                # Disk moved past attempted_gen while this push was in flight.
                if cur_acked != disk_gen:
                    entry["pending_generation"] = disk_gen
                    entry["last_error"] = entry.get("last_error") or push_error
            elif cur_acked != attempted_gen:
                entry["pending_generation"] = attempted_gen
                entry["last_error"] = push_error
        else:
            mach_rows = push_result.get("machines") if isinstance(push_result, dict) else []
            first_row = mach_rows[0] if isinstance(mach_rows, list) and mach_rows else {}
            if disk_gen is None or disk_gen == attempted_gen or cur_acked != disk_gen:
                entry["last_acked_generation"] = attempted_gen
            entry["last_push_at"] = now_iso
            entry["last_mode"] = first_row.get("mode")
            entry["last_bytes"] = first_row.get("bytes")
            if disk_gen is not None and disk_gen != attempted_gen:
                # A newer local generation landed while this older push ran — keep it pending!
                if entry.get("last_acked_generation") != disk_gen:
                    entry["pending_generation"] = disk_gen
            elif cur_pending not in (None, attempted_gen):
                # Another concurrent hook recorded a different pending generation — preserve it!
                entry["pending_generation"] = cur_pending
            else:
                entry["pending_generation"] = None
                entry["last_error"] = None

        sync_state["entries"][skey] = entry
        _write_hook_sync_state(cache_dir, sync_state)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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
    """Report the last worker outcome even when a detached caller discards stdout."""
    outcome = "error"
    try:
        result = _refresh_mirror(args, ctx)
        if result.get("detached"):
            outcome = ""  # Only the worker can tell whether a refresh took place.
        elif result.get("skipped") in ("busy", "cold"):
            outcome = result["skipped"]
        elif result["mirror"].get("complete") is not True:
            outcome = "incomplete"
        else:
            outcome = "complete"
        return result
    finally:
        if outcome:
            cache = ctx.paths.cache_dir
            with contextlib.suppress(OSError, UsageError), _sync_state_lock(cache):
                state = read_hook_sync_state(cache)
                state["last_mirror"] = {"outcome": outcome, "at": _utc_now_iso()}
                _write_hook_sync_state(cache, state)


def _refresh_mirror(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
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
    sync_state = read_hook_sync_state(ctx.paths.cache_dir)
    skey = _sync_state_key(out_dir, lane, eff_machine)
    entry = dict(sync_state["entries"].get(skey) or {})
    last_acked = entry.get("last_acked_generation")
    pending_gen = entry.get("pending_generation")
    retry_pending = bool(new_gen and pending_gen == new_gen and last_acked != new_gen)
    push_result: dict[str, Any] | None = None
    push_error: str | None = None
    if do_push and new_gen and (changed or retry_pending):
        from aitopsy.remote.client import push_lane

        try:
            with _sync_push_lock(ctx.paths.cache_dir, out_dir, lane, eff_machine):
                # Re-check on-disk generation and acked state inside the serialized push lock
                # so two overlapping hooks never upload an older generation after a newer one.
                cur_disk_gen = _read_lane_generation(out_dir, lane, eff_machine)
                latest_entry = dict(
                    read_hook_sync_state(ctx.paths.cache_dir)["entries"].get(skey) or {}
                )
                latest_acked = latest_entry.get("last_acked_generation")
                latest_pending = latest_entry.get("pending_generation")
                should_push = bool(
                    cur_disk_gen
                    and cur_disk_gen != latest_acked
                    and (changed or cur_disk_gen != new_gen or latest_pending == cur_disk_gen)
                )
                if should_push and cur_disk_gen is not None:
                    new_gen = cur_disk_gen
                    try:
                        push_result = push_lane(
                            ctx.config,
                            out_dir,
                            lane=lane,
                            machine=eff_machine,
                        )
                    except (AitopsyError, OSError) as exc:
                        push_error = f"{type(exc).__name__}: {exc}"
                        with contextlib.suppress(OSError):
                            _record_hook_push_outcome(
                                ctx.paths.cache_dir,
                                out_dir,
                                lane,
                                eff_machine,
                                cur_disk_gen,
                                push_error=push_error,
                            )
                    else:
                        with contextlib.suppress(OSError):
                            _record_hook_push_outcome(
                                ctx.paths.cache_dir,
                                out_dir,
                                lane,
                                eff_machine,
                                cur_disk_gen,
                                push_result=push_result,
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
        "retry_pending": bool(do_push and retry_pending and not changed),
        "generation": new_gen,
        "mirror": res,
        "pushed": push_result,
    }
    if push_error is not None:
        out_payload["push_error"] = push_error
    return out_payload


__all__ = ["read_hook_sync_state", "run_mirror_hook", "run_session_end"]
