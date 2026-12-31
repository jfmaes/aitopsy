"""``aitopsy find``: fast local search & telemetry rollup over exported transcript mirrors.

Thin CLI wrapper around :class:`aitopsy.transcripts_mcp.TranscriptStore`,
:func:`aitopsy.telemetry.query_telemetry_events`, and
:func:`aitopsy.telemetry.summarize_telemetry_root`. Reads exported ``open/``
(default) or ``hidden/`` (explicit ``--lane hidden``) mirrors only; never opens
live chat stores or mutates the board.
"""

from __future__ import annotations

import contextlib
import json
import shlex
from pathlib import Path
from typing import Any

from aitopsy.errors import UsageError
from aitopsy.telemetry import (
    EVENT_ROLES,
    TELEMETRY_DB_NAME,
    query_telemetry_events,
    summarize_telemetry_root,
)
from aitopsy.transcript_lanes import validate_lane_root


def _export_root(mirror_out: Path, lane_dir: Path, lane: str) -> Path:
    if lane_dir.name.lower() == lane and lane_dir.parent != lane_dir:
        return lane_dir.parent
    return mirror_out.expanduser()


def _safe_nonneg_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def export_health_entries(
    mirror_dir: Path,
    cache_dir: Path,
    *,
    machine_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Read cached export status metadata for ``mirror_dir`` without scanning live stores."""
    root = mirror_dir.expanduser()
    if root.is_symlink() or not root.is_dir():
        return []
    from aitopsy.transcripts_cache import cache_file, read_export_status

    machines: set[str] = set()
    for lane_name in ("open", "hidden"):
        ldir = root / lane_name
        if not ldir.is_dir() or ldir.is_symlink():
            continue
        with contextlib.suppress(OSError):
            for entry in ldir.iterdir():
                if not entry.name.startswith(".") and entry.is_dir() and not entry.is_symlink():
                    machines.add(entry.name)
    with contextlib.suppress(OSError):
        for lock_p in root.glob(".transcripts.*.lock"):
            if not lock_p.is_symlink():
                mach = lock_p.name.removeprefix(".transcripts.").removesuffix(".lock")
                if mach:
                    machines.add(mach)

    want = machine_filter.strip().lower() if machine_filter and machine_filter.strip() else None
    found: dict[str, dict[str, Any]] = {}
    for mach in sorted(machines):
        if want and mach.lower() != want:
            continue
        status = read_export_status(cache_file(cache_dir, root, mach), include_legacy_counts=False)
        if isinstance(status, dict):
            found[mach] = {**status, "machine": mach}

    with contextlib.suppress(OSError):
        for sp in sorted(root.glob(".transcripts-sig.*.json")):
            if sp.is_symlink() or not sp.is_file():
                continue
            mach = sp.name.removeprefix(".transcripts-sig.").removesuffix(".json")
            if not mach or mach in found or (want and mach.lower() != want):
                continue
            with contextlib.suppress(OSError, ValueError, TypeError):
                if sp.stat().st_size > 2_097_152:
                    continue
                raw = json.loads(sp.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                res = raw.get("result")
                if isinstance(res, dict):
                    found[mach] = {**res, "machine": mach}
                elif isinstance(raw.get("summary"), dict):
                    complete = bool(raw["summary"].get("complete"))
                    found[mach] = {"machine": mach, "complete": complete}
    return [found[k] for k in sorted(found)]


def format_export_warnings(
    entries: list[dict[str, Any]],
    mirror_dir: Path,
    *,
    lane: str = "open",
) -> list[str]:
    """Turn cached export statuses into concise warnings with exact remediation steps."""
    warnings: list[str] = []
    quoted = shlex.quote(str(mirror_dir))
    remedy = f"aitopsy transcripts --out {quoted} --explain --json"
    for ent in entries:
        mach = str(ent.get("machine") or "?")
        unreadable = _safe_nonneg_int(ent.get("unreadable"))
        pending = _safe_nonneg_int(ent.get("pending_codex_gaps"))
        if lane == "open" and ent.get("open_frozen") is True:
            from aitopsy.transcripts_cache import export_issue_codes

            reasons = export_issue_codes(ent)
            details = [f"{unreadable} unreadable chat(s)"] if unreadable else []
            details.extend(reasons)
            if not details:
                details.append("cause unavailable in cached summary")
            skipped = ent.get("not_written")
            if isinstance(skipped, dict):
                # Isolation skips are context, never by themselves a reason to freeze.
                keys = ("unknown_workspace", "excluded_path", "project_key", "workspace",
                        "tool_paths", "excluded_source")
                counts = [f"{k}={n}" for k in keys
                          if 0 < (n := _safe_nonneg_int(skipped.get(k))) < 10**12]
                if counts:
                    details.append("not_written: " + ", ".join(counts))
            gap_note = (
                f" ({pending} interrupted Codex response(s) pending review)"
                if pending > 0
                else ""
            )
            warnings.append(
                f"OPEN FROZEN on {mach}: incomplete export ({', '.join(details)}) "
                f"suppressed new open telemetry{gap_note}. Run: {remedy}"
            )
        elif ent.get("complete") is False:
            warnings.append(
                f"INCOMPLETE EXPORT on {mach}: latest export did not finish "
                f"({unreadable} unreadable chat(s)); results may be stale or empty. Run: {remedy}"
            )
        if ent.get("stale") is True:
            warnings.append(
                f"STALE EXPORT on {mach}: a newer export is running or was interrupted; "
                f"results reflect the previous export. Run: aitopsy status --out {quoted}"
            )
    return warnings


def _resolve_lane_dir(
    mirror_out: Path, lane: str, *, cache_dir: Path | None = None,
    machine_filter: str | None = None,
) -> Path:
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
    if lane == "open" and cache_dir is not None:
        entries = export_health_entries(root, cache_dir, machine_filter=machine_filter)
        warnings = format_export_warnings(entries, root, lane=lane)
        if warnings:
            raise UsageError(f"no {lane}/ mirror found under {root}. " + " | ".join(warnings))
    raise UsageError(
        f"no {lane}/ mirror found under {root}; run "
        f"`aitopsy transcripts --out {shlex.quote(str(root))}` first"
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
    no_dedupe = bool(getattr(args, "no_dedupe", False))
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
    if no_dedupe and (use_files or use_summary or use_days):
        raise UsageError("--no-dedupe applies only to event search, not --files/--summary/--days")

    cache_dir = ctx.paths.cache_dir
    lane_dir = _resolve_lane_dir(mirror_out, lane, cache_dir=cache_dir, machine_filter=machine)
    lane_dir = validate_lane_root(lane_dir, lane)
    export_root = _export_root(mirror_out, lane_dir, lane)
    warnings = format_export_warnings(
        export_health_entries(export_root, cache_dir, machine_filter=machine),
        export_root,
        lane=lane,
    )
    warn_extra: dict[str, Any] = {"warnings": warnings} if warnings else {}
    if use_days:
        from aitopsy.transcripts_mcp import TranscriptStore

        store = TranscriptStore(lane_dir, allowed_lane=lane)
        res = store.list_days(machine=machine, limit=limit)
        return {"mode": "days", "lane": lane, "root": str(lane_dir), **res, **warn_extra}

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
            fast_local=True,
        )
        return {"mode": "summary", "lane": lane, "root": str(lane_dir), **res, **warn_extra}

    if use_files or (not has_event_filters and not model and not _has_telemetry_db(lane_dir)):
        from aitopsy.transcripts_mcp import TranscriptStore

        store = TranscriptStore(lane_dir, allowed_lane=lane)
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
        return {"mode": "files", "lane": lane, "root": str(lane_dir), **res, **warn_extra}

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
        errors_only=errors_only,
        include_delegated=include_delegated,
        limit=limit,
        offset=offset,
        expected_lane=lane,
        fast_local=True,
        dedupe=not no_dedupe,
    )
    return {"mode": "events", "lane": lane, "root": str(lane_dir), **res, **warn_extra}


__all__ = ["export_health_entries", "format_export_warnings", "run_find"]
