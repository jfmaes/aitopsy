"""``plan-run``, ``run``, and ``work claim|submit|release`` wired to :mod:`aitopsy.pipeline`.

Low-token subagent contract: ``aitopsy work claim --out <file> --json`` writes the full
pack (messages + payload) to ``<file>`` atomically with ``0600`` permissions and prints
only compact lease metadata, so a parent agent can hand the *path* to a fresh 1-pack
subagent instead of relaying the prompt through its own context window.

``run --incremental`` (and a bare ``run --resume`` once the latest run is COMPLETED)
dispatches to :func:`aitopsy.pipeline.delta.execute_incremental`; an explicit
``run --plan ID --resume`` stays pinned to ``ID``. The inference backend is built
lazily, so a ``NO_CHANGES`` delta never constructs one.

Pipeline features (``plan_run(max_tokens_per_run=)``, ``execute_run(pilot=)``,
``release_work(conn, *, lease_id, reason)``) are detected by signature; older builds
get a documented fallback or a structured ``missing_dependency`` error (exit 3).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import as_result, board, optional_module, read_json_input, require
from aitopsy.commands.wave9_args import validate_run_flags
from aitopsy.config import AitopsyConfig, InferenceConfig
from aitopsy.errors import LeaseError, MissingDependencyError, UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

LEASE_META_KEYS = (
    "lease_id", "pack_id", "worker", "fence", "lease_until", "schema", "egress_receipt",
    "prompt_version", "run_id", "worker_lane", "est_tokens",
)  # fmt: skip


def accepts(fn: Callable[..., Any], name: str) -> bool:
    """True when ``fn`` takes keyword ``name`` (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def run_plan(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    plan_run = require("aitopsy.pipeline", "plan_run", command="plan-run")
    budget = getattr(args, "budget", None)
    if budget is not None and budget < 1:
        raise UsageError("--budget must be a positive token count")
    config = ctx.config
    kwargs: dict[str, Any] = {}
    if budget is not None:
        if accepts(plan_run, "max_tokens_per_run"):
            kwargs["max_tokens_per_run"] = budget
        elif accepts(plan_run, "budget"):
            kwargs["budget"] = budget
        else:  # older pipeline: the configured run token ceiling carries the same intent
            inference = dataclasses.replace(config.inference, max_tokens_per_run=budget)
            config = dataclasses.replace(config, inference=inference)
    raw_roots = tuple(
        Path(str(r).strip()) for r in (getattr(args, "roots", None) or ()) if str(r).strip()
    )
    with board(ctx) as conn:
        result = plan_run(
            conn,
            ctx.paths,
            config,
            preset=args.preset,
            roots=raw_roots or None,
            exclusions=tuple(getattr(args, "exclude", None) or ()),
            **kwargs,
        )
    out = as_result(result, "plan")
    if budget is not None:
        out.setdefault("budget_tokens", budget)
    return out


def _with_backend_override(args: argparse.Namespace, config: AitopsyConfig) -> AitopsyConfig:
    override = getattr(args, "backend", None)
    if not override:
        return config
    modes = InferenceConfig.CHOICES["mode"]
    if override not in modes:
        raise UsageError(f"--backend must be one of {', '.join(modes)}")
    inference = dataclasses.replace(config.inference, mode=override)
    return dataclasses.replace(config, inference=inference)


def incremental_backend_factory(config: AitopsyConfig, paths: Any) -> Callable[[], Any]:
    """Lazily resolve the inference backend (pull/none modes need none)."""

    def factory() -> Any:
        if config.inference.mode in ("none", "work_pull"):
            return None
        resolve = require("aitopsy.inference", "resolve_inference_backend", command="run")
        return resolve(config, paths)

    return factory


def _latest_completed(ctx: CommandContext) -> bool:
    with board(ctx) as conn:
        row = conn.execute(
            "SELECT status FROM runs ORDER BY created_at DESC, run_id DESC LIMIT 1"
        ).fetchone()
    return row is not None and row[0] == "COMPLETED"


def run_incremental(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.pipeline.delta import execute_incremental

    config = _with_backend_override(args, ctx.config)
    with board(ctx) as conn:
        result = execute_incremental(
            conn, ctx.paths, config, store_id=getattr(args, "store", None),
            harness=getattr(args, "harness", None),
            backend_factory=incremental_backend_factory(config, ctx.paths),
        )
    return {"mode": "incremental", **result}


def run_execute(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    validate_run_flags(args)
    pilot = bool(getattr(args, "pilot", False))
    if getattr(args, "incremental", False):
        return run_incremental(args, ctx)
    if not args.plan_id and not args.resume and not pilot:
        raise UsageError(
            "`aitopsy run` needs --plan <plan_id>, --pilot, --resume, or --incremental"
        )
    if args.resume and not args.plan_id and not pilot and _latest_completed(ctx):
        return run_incremental(args, ctx)
    execute_run = require("aitopsy.pipeline", "execute_run", command="run")
    kwargs: dict[str, Any] = {}
    if pilot:
        if not accepts(execute_run, "pilot"):
            raise MissingDependencyError(
                "`aitopsy run --pilot` needs a pipeline build with pilot sampling",
                details={"module": "aitopsy.pipeline", "parameter": "pilot", "command": "run"},
            )
        kwargs["pilot"] = True
    config = _with_backend_override(args, ctx.config)
    backend = None
    if config.inference.mode not in ("none", "work_pull"):
        resolve = require("aitopsy.inference", "resolve_inference_backend", command="run")
        backend = resolve(config, ctx.paths)
    with board(ctx) as conn:
        result = execute_run(
            conn,
            ctx.paths,
            config,
            plan_id=args.plan_id,
            resume=bool(args.resume),
            backend=backend,
            **kwargs,
        )
    return as_result(result, "run")


def default_worker_id() -> str:
    return f"cli-{os.getpid()}"


def write_private_json(path: Path, value: Any) -> tuple[int, str]:
    """Atomically write ``value`` as JSON with ``0600`` permissions; return (bytes, sha256)."""
    data = (json.dumps(value, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".aitopsy-pack-", dir=target.parent)
    try:
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        os.chmod(target, 0o600)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return len(data), hashlib.sha256(data).hexdigest()


def _claim(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if args.lease_id or args.file:
        raise UsageError("`aitopsy work claim` takes no positional arguments")
    claim_work = require("aitopsy.pipeline", "claim_work", command="work claim")
    worker = getattr(args, "worker", None) or default_worker_id()
    run_id = getattr(args, "run_id", None)
    kwargs: dict[str, Any] = {"worker_id": worker}
    if run_id:
        kwargs["run_id"] = run_id
    with board(ctx) as conn:
        lease = claim_work(conn, ctx.paths, ctx.config, **kwargs)
    if lease is None:
        return {"lease": None, "message": "no work available", "worker_id": worker}
    shaped = as_result(lease, "lease")
    out = getattr(args, "out", None)
    if not out:
        return {"lease": shaped, "worker_id": worker}
    size, digest = write_private_json(Path(out), shaped)
    meta = {k: shaped[k] for k in LEASE_META_KEYS if k in shaped}
    units = shaped.get("units") or []
    meta.update({"units": len(units), "out": str(Path(out).expanduser()), "bytes": size,
                 "sha256": digest})  # fmt: skip
    lease_id = meta.get("lease_id", "<lease_id>")
    return {
        "lease": meta,
        "worker_id": worker,
        "submit_hint": f"aitopsy work submit {lease_id} <result.json> --json",
        "release_hint": f"aitopsy work release {lease_id} --json",
    }


def _release(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if not args.lease_id or args.file:
        raise UsageError(
            "usage: aitopsy work release <lease_id>",
            details={"usage": "aitopsy work release <lease_id>"},
        )
    pipeline = optional_module("aitopsy.pipeline")
    release_work = getattr(pipeline, "release_work", None) if pipeline else None
    with board(ctx) as conn:
        if callable(release_work):
            kwargs: dict[str, Any] = {"lease_id": args.lease_id}
            if accepts(release_work, "reason"):
                kwargs["reason"] = "released by worker"
            params = inspect.signature(release_work).parameters
            lead = (ctx.paths, ctx.config) if "paths" in params else ()
            result = release_work(conn, *lead, **kwargs)
            return as_result(result, "release")
        from aitopsy.board import leases

        row = conn.execute(
            "SELECT pack_id, run_id FROM work_packs WHERE lease_token = ?", (args.lease_id,)
        ).fetchone()
        if row is None:
            raise LeaseError("unknown or superseded lease token", details={"lease": args.lease_id})
        released = leases.release_lease(
            conn, row["pack_id"], lease_token=args.lease_id, reason="released by worker"
        )
    if not released:
        raise LeaseError("lease is no longer held by this token", details={"lease": args.lease_id})
    return {"lease_id": args.lease_id, "pack_id": row["pack_id"], "run_id": row["run_id"],
            "released": True, "released_to": "RETRY_PENDING"}  # fmt: skip


def run_work(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if args.action == "claim":
        return _claim(args, ctx)
    if args.action == "release":
        return _release(args, ctx)
    if getattr(args, "out", None) or getattr(args, "run_id", None):
        raise UsageError("--out/--run apply to `aitopsy work claim` only")
    if not args.lease_id or not args.file:
        raise UsageError(
            "usage: aitopsy work submit <lease_id> <file|->",
            details={"usage": "aitopsy work submit <lease_id> <file|->"},
        )
    submit_work = require("aitopsy.pipeline", "submit_work", command="work submit")
    submission = read_json_input(args.file)
    with board(ctx) as conn:
        result = submit_work(
            conn, ctx.paths, ctx.config, lease_id=args.lease_id, submission=submission
        )
    return as_result(result, "submission")


__all__ = [
    "accepts",
    "default_worker_id",
    "incremental_backend_factory",
    "run_execute",
    "run_incremental",
    "run_plan",
    "run_work",
    "write_private_json",
]
