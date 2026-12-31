"""``aitopsy audit-mirror``: crime-scene audit over exported ``telemetry.sqlite`` mirrors."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Any

from aitopsy.commands.find_cmd import (
    _export_root,
    _resolve_lane_dir,
    export_health_entries,
    format_export_warnings,
)
from aitopsy.errors import UsageError
from aitopsy.telemetry_audit import audit_mirror, render_audit_html


def _write_html_report(raw_path: str, content: str, *, private_mode: bool) -> Path:
    dest = Path(raw_path).expanduser()
    if dest.is_symlink() or dest.parent.is_symlink():
        raise UsageError(f"refusing to write HTML report through symlink: {dest}")
    if dest.exists() and dest.is_dir():
        raise UsageError(f"--html path is a directory, expected a file path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600 if private_mode else 0o644)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return dest.resolve()


def run_audit_mirror(args: Any, ctx: Any) -> dict[str, Any]:
    """Run read-only unverified-claim & tool-reliability audit on an exported mirror."""
    raw_out = getattr(args, "out", None) or ctx.config.transcripts.out or "~/aitopsy-transcripts"
    mirror_out = Path(raw_out).expanduser()
    lane = str(getattr(args, "lane", "open") or "open")
    raw_limit = getattr(args, "limit", None)
    limit = 20 if raw_limit is None else int(raw_limit)
    if limit < 1 or limit > 100:
        raise UsageError("--limit must be between 1 and 100")

    raw_html = getattr(args, "html", None)
    if raw_html is not None and not str(raw_html).strip():
        raise UsageError("--html requires a non-empty file path")

    machine = getattr(args, "machine", None)
    cache_dir = ctx.paths.cache_dir
    lane_dir = _resolve_lane_dir(mirror_out, lane, cache_dir=cache_dir)
    export_root = _export_root(mirror_out, lane_dir, lane)
    warnings = format_export_warnings(
        export_health_entries(export_root, cache_dir, machine_filter=machine),
        export_root,
        lane=lane,
    )
    report = audit_mirror(
        lane_dir,
        lane=lane,
        date_from=getattr(args, "date_from", None),
        date_to=getattr(args, "date_to", None),
        project=getattr(args, "project", None),
        harness=getattr(args, "harness", None),
        machine=machine,
        model=getattr(args, "model", None),
        include_delegated=bool(getattr(args, "include_delegated", False)),
        top_k=limit,
    )
    if warnings:
        report["warnings"] = warnings
    if raw_html is not None:
        written = _write_html_report(
            str(raw_html),
            render_audit_html(report),
            private_mode=(lane == "hidden"),
        )
        report["html_report"] = str(written)
    return report


__all__ = ["run_audit_mirror"]
