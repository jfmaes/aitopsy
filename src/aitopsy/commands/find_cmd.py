"""``aitopsy find``: fast local search & telemetry rollup over exported transcript mirrors.

Thin CLI wrapper around :class:`aitopsy.transcripts_mcp.TranscriptStore`,
:func:`aitopsy.telemetry.query_telemetry_events`, and
:func:`aitopsy.telemetry.summarize_telemetry_root`. Reads exported ``open/``
(default) or ``hidden/`` (explicit ``--lane hidden``) mirrors only; never opens
live chat stores or mutates the board.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aitopsy.errors import UsageError
from aitopsy.telemetry import (
    EVENT_ROLES,
    TELEMETRY_DB_NAME,
    query_telemetry_events,
    summarize_telemetry_root,
)
from aitopsy.transcripts_mcp import TranscriptStore


def _resolve_lane_dir(mirror_out: Path, lane: str) -> Path:
    """Resolve the target lane directory inside ``mirror_out`` safely."""
    if lane not in ("open", "hidden"):
        raise UsageError(f"lane must be 'open' or 'hidden', got {lane!r}")
    root = mirror_out.expanduser()
    if root.is_symlink():
        raise UsageError(f"refusing to read symlinked mirror root: {root}")
    candidate = root / lane
    if candidate.is_symlink():
        raise UsageError(f"refusing to read symlinked lane directory: {candidate}")
    if candidate.is_dir():
        return candidate.resolve()
    # Convenience: allow passing an explicit .../open or .../hidden lane folder directly
    # as long as it is not a mixed parent root.
    if root.is_dir() and root.name.lower() == lane:
        other = "hidden" if lane == "open" else "open"
        if not (root / other).exists() and not (root / lane).exists():
            return root.resolve()
    raise UsageError(
        f"no {lane}/ mirror found under {root}; run "
        f"`aitopsy transcripts --out {root}` first"
    )


def _has_telemetry_db(lane_dir: Path) -> bool:
    try:
        for entry in lane_dir.iterdir():
            if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            db = entry / TELEMETRY_DB_NAME
            if db.is_file() and not db.is_symlink():
                return True
    except OSError:
        return False
    return False


def run_find(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy find``: search exported transcripts/events or summarize telemetry."""
    raw_out = getattr(args, "out", None) or ctx.config.transcripts.out or "~/aitopsy-transcripts"
    mirror_out = Path(raw_out).expanduser()
    lane = str(getattr(args, "lane", "open") or "open")
    use_files = bool(getattr(args, "files", False))
    use_summary = bool(getattr(args, "summary", False))
    use_days = bool(getattr(args, "days", False))
    mode_flags = sum((use_files, use_summary, use_days))
    if mode_flags > 1:
        raise UsageError("choose at most one of --files, --summary, or --days")

    query = getattr(args, "query", None)
    project = getattr(args, "project", None)
    harness = getattr(args, "harness", None)
    machine = getattr(args, "machine", None)
    date_from = getattr(args, "date_from", None)
    date_to = getattr(args, "date_to", None)
    event_role = getattr(args, "role", None)
    tool_name = getattr(args, "tool", None)
    skill_name = getattr(args, "skill", None)
    mcp_server = getattr(args, "mcp_server", None)
    model = getattr(args, "model", None)
    errors_only = bool(getattr(args, "errors", False))
    include_delegated = bool(getattr(args, "include_delegated", False))
    raw_limit = getattr(args, "limit", None)
    limit = 15 if raw_limit is None else int(raw_limit)
    raw_offset = getattr(args, "offset", None)
    offset = 0 if raw_offset is None else int(raw_offset)

    if limit < 1 or limit > 50:
        raise UsageError("--limit must be between 1 and 50")
    if offset < 0 or offset > 2000:
        raise UsageError("--offset must be between 0 and 2000")
    if event_role is not None and event_role not in EVENT_ROLES:
        raise UsageError(f"--role must be one of: {', '.join(EVENT_ROLES)}")

    has_event_filters = any(
        (event_role, tool_name, skill_name, mcp_server, errors_only)
    )
    if (use_files or use_days) and (has_event_filters or model):
        raise UsageError(
            "--role, --tool, --skill, --mcp-server, --model, and --errors apply to "
            "event search or --summary, not --files/--days"
        )
    if use_summary and (query or has_event_filters):
        raise UsageError(
            "--summary does not accept a query or event-only filters "
            "(--role/--tool/--skill/--mcp-server/--errors)"
        )
    if use_days and (query or project or harness or date_from or date_to):
        raise UsageError("--days accepts only --machine and --limit")

    lane_dir = _resolve_lane_dir(mirror_out, lane)
    store = TranscriptStore(lane_dir, allowed_lane=lane)

    if use_days:
        res = store.list_days(machine=machine, limit=limit)
        return {"mode": "days", "lane": lane, "root": str(lane_dir), **res}

    if use_summary:
        res = summarize_telemetry_root(
            lane_dir,
            date_from=date_from,
            date_to=date_to,
            project=project,
            harness=harness,
            machine=machine,
            model=model,
            include_delegated=include_delegated,
            top_k=limit,
            expected_lane=lane,
        )
        return {"mode": "summary", "lane": lane, "root": str(lane_dir), **res}

    if use_files or (not has_event_filters and not model and not _has_telemetry_db(lane_dir)):
        res = store.search_transcripts(
            query=query,
            project=project,
            harness=harness,
            machine=machine,
            date_from=date_from,
            date_to=date_to,
            include_delegated=include_delegated,
            limit=limit,
        )
        return {"mode": "files", "lane": lane, "root": str(lane_dir), **res}

    res = query_telemetry_events(
        lane_dir,
        query=query,
        date_from=date_from,
        date_to=date_to,
        event_role=event_role,
        tool_name=tool_name,
        skill_name=skill_name,
        mcp_server=mcp_server,
        model=model,
        harness=harness,
        project=project,
        machine=machine,
        is_error=True if errors_only else None,
        include_delegated=include_delegated,
        limit=limit,
        offset=offset,
        expected_lane=lane,
    )
    return {"mode": "events", "lane": lane, "root": str(lane_dir), **res}


__all__ = ["run_find"]
