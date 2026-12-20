"""``aitopsy recall`` CLI handler: fast direct-FTS5 episodic conversation recall."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.errors import UsageError
from aitopsy.recall import (
    DEFAULT_MAX_CHARS,
    DEFAULT_RECALL_LIMIT,
    discover_lane_machine_dirs,
    recall_conversations,
    recall_remote,
)
from aitopsy.remote.client import authorize_sync_endpoint

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_recall(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    query = str(getattr(args, "query", None) or "").strip()
    if not query:
        raise UsageError("recall requires a non-empty query string")

    lane = str(getattr(args, "lane", None) or "open")
    if lane not in ("open", "private"):
        raise UsageError(f"--lane must be 'open' or 'private', got {lane!r}")
    manifest_lane = "open" if lane == "open" else "hidden"

    project = getattr(args, "project", None)
    project_only = bool(getattr(args, "project_only", False))
    limit = int(getattr(args, "limit", None) or DEFAULT_RECALL_LIMIT)
    max_chars = int(getattr(args, "max_chars", None) or DEFAULT_MAX_CHARS)
    explain = bool(getattr(args, "explain", False))
    force = bool(getattr(args, "force", False))
    exclude_convs = set(getattr(args, "exclude_conv", None) or [])
    exclude_sids = set(getattr(args, "exclude_session", None) or [])

    endpoint = getattr(args, "endpoint", None)
    if getattr(args, "remote", False) and not endpoint:
        endpoint = (
            ctx.config.sync.private_endpoint if lane == "private" else ctx.config.sync.endpoint
        )
        if not endpoint:
            raise UsageError(f"--remote requires [sync].endpoint (or --endpoint) for lane {lane!r}")

    if endpoint:
        auth_ep = authorize_sync_endpoint(str(endpoint), lane=lane, cfg=ctx.config)
        t_env = getattr(args, "token_env", None) or (
            ctx.config.sync.private_token_env if lane == "private" else ctx.config.sync.token_env
        )
        token = os.environ.get(t_env, "").strip() if t_env else None
        if t_env and not token:
            raise UsageError(f"environment variable {t_env!r} is not set or empty")
        res = recall_remote(
            auth_ep,
            query,
            token=token,
            project=project,
            project_only=project_only,
            limit=limit,
            max_chars=max_chars,
            exclude_conv_ids=sorted(exclude_convs),
            exclude_session_ids=sorted(exclude_sids),
            force=force,
            explain=explain,
            timeout_s=10.0,
            bypass_proxy=(lane == "private"),
        )
        return {"source": "remote", "lane": lane, **res}

    raw_out = getattr(args, "out", None) or ctx.config.transcripts.out or "~/aitopsy-transcripts"
    lane_root = Path(str(raw_out)).expanduser() / manifest_lane
    machine_dirs = discover_lane_machine_dirs(lane_root)
    res = recall_conversations(
        machine_dirs,
        query,
        allowed_lane=manifest_lane,
        project=project,
        project_only=project_only,
        limit=limit,
        max_chars=max_chars,
        exclude_conv_ids=exclude_convs,
        exclude_session_ids=exclude_sids,
        force=force,
        explain=explain,
    )
    return {"source": "local", "lane": lane, "root": str(lane_root), **res}


__all__ = ["run_recall"]
