"""``aitopsy changes`` CLI handler: incremental RAG consumer feed."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.changes import (
    DEFAULT_CHANGES_LIMIT,
    compute_local_changes,
    fetch_remote_changes,
)
from aitopsy.errors import UsageError
from aitopsy.remote.client import authorize_sync_endpoint

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext


def run_changes(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    lane = str(getattr(args, "lane", None) or "open")
    if lane not in ("open", "private"):
        raise UsageError(f"--lane must be 'open' or 'private', got {lane!r}")
    manifest_lane = "open" if lane == "open" else "hidden"
    limit = int(getattr(args, "limit", None) or DEFAULT_CHANGES_LIMIT)
    include_text = bool(getattr(args, "include_text", False))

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
        since = int(getattr(args, "since", None) or 0)
        res = fetch_remote_changes(
            auth_ep,
            token=token,
            since=since,
            limit=limit,
            include_text=include_text,
            bypass_proxy=(lane == "private"),
        )
        return {"source": "remote", **res}

    raw_out = getattr(args, "out", None) or ctx.config.transcripts.out or "~/aitopsy-transcripts"
    lane_root = Path(str(raw_out)).expanduser() / manifest_lane
    raw_cursor = getattr(args, "cursor_file", None)
    cursor_path = Path(str(raw_cursor)).expanduser() if raw_cursor else None
    return compute_local_changes(
        lane_root,
        lane=lane,
        cursor_file=cursor_path,
        cache_dir=ctx.paths.cache_dir,
        commit=bool(getattr(args, "commit", False)),
        limit=limit,
        include_text=include_text,
    )


__all__ = ["run_changes"]
