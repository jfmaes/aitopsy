"""Shared lane validation for the local mirror reader and the transcript server."""

from __future__ import annotations

import tempfile
from pathlib import Path

from aitopsy.errors import UsageError


def _lane_check_parts(resolved: Path) -> tuple[str, ...]:
    """Path components checked for ``hidden`` / ``private`` lane names.

    Accounts for macOS ``/private/var/...`` and ``/private/tmp/...`` system prefixes and
    the OS temporary-directory root while still rejecting ``<tmp>/hidden`` or ``<tmp>/private``.
    """
    try:
        temp_root = Path(tempfile.gettempdir()).resolve()
        if resolved.is_relative_to(temp_root):
            return resolved.relative_to(temp_root).parts
    except OSError:
        pass
    parts = resolved.parts
    if (
        len(parts) >= 3
        and parts[0] in ("/", "\\")
        and parts[1].lower() == "private"
        and parts[2].lower() in ("var", "tmp", "etc")
    ):
        return parts[2:]
    return parts


def validate_lane_root(root: Path, allowed_lane: str) -> Path:
    """Resolve the lane and reject private or mixed roots when serving open data."""
    if allowed_lane not in ("open", "hidden"):
        raise UsageError(f"unsupported allowed_lane: {allowed_lane!r}")
    resolved = root.expanduser().resolve()
    if allowed_lane == "open":
        bad_lane = any(
            part.lower() in ("hidden", "private") for part in _lane_check_parts(resolved)
        )
        if not bad_lane and resolved.is_dir():
            for child in ("hidden", "private"):
                cand = resolved / child
                if cand.exists() or cand.is_symlink():
                    bad_lane = True
                    break
        if bad_lane:
            raise UsageError(
                "refusing to serve a hidden/ or private/ directory (or mixed parent root) "
                "over transcripts-mcp; point --root at open/ only"
            )
    return resolved
