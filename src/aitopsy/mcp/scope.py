"""Launch-time binding of the MCP server to exactly one project compartment and lane.

The binding is resolved once, before the first request is read, and never changes:
an explicit ``--project`` and/or the project derived from the resolved Git worktree
of ``--workspace`` (via :func:`~aitopsy.evidence.provenance.project_key_for_path`).
When both are given they must agree exactly. Empty, wildcard, and unknown
(``__unknown__``) compartments are refused, as is a compartment the current restricted
matcher names. ``max_lane`` defaults to ``cloud``; cloud results are additionally gated by
``[privacy].allow_cloud_egress`` through the airlock. The same binding scopes the CLI
``aitopsy search``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import UsageError
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import is_unknown_compartment

_WILDCARD = re.compile(r"[*?%\[\]\s\x00]")
MAX_PROJECT_KEY = 200


@dataclass(frozen=True, slots=True)
class Binding:
    project_key: str
    max_lane: PrivacyLane
    workspace: Path | None = None


def git_worktree_root(start: Path) -> Path | None:
    """Nearest ancestor holding a ``.git`` directory or worktree ``.git`` file."""
    current = start.resolve()
    for candidate in (current, *current.parents):
        marker = candidate / ".git"
        if marker.is_dir() or marker.is_file():
            return candidate
    return None


def _valid_project(value: str) -> str:
    key = value.strip()
    if (
        not key
        or len(key) > MAX_PROJECT_KEY
        or _WILDCARD.search(key)
        or is_unknown_compartment(key)
    ):
        raise UsageError("the MCP binding needs one concrete project compartment")
    return key


def _lane(value: str | None) -> PrivacyLane:
    if value is None:
        return PrivacyLane.CLOUD
    try:
        return PrivacyLane(value.strip().lower())
    except ValueError as exc:
        raise UsageError(
            "max lane must be one of cloud, local_only, private",
            details={"allowed": [lane.value for lane in PrivacyLane]},
        ) from exc


def bind(
    config: AitopsyConfig,
    *,
    project: str | None,
    max_lane: str | None,
    workspace: Path | None,
) -> Binding:
    """Resolve the immutable server binding (``UsageError`` on any ambiguity)."""
    lane = _lane(max_lane)
    derived: str | None = None
    resolved_ws: Path | None = None
    if workspace is not None:
        root = git_worktree_root(Path(workspace))
        if root is None:
            raise UsageError("workspace is not inside a Git worktree")
        resolved_ws = root
        derived = project_key_for_path(str(root))
        if derived is None:
            raise UsageError("cannot derive a project compartment from the workspace")
    explicit = _valid_project(project) if project is not None else None
    if explicit is not None and derived is not None and explicit != derived:
        raise UsageError("--project does not match the workspace compartment")
    chosen = explicit or derived
    if chosen is None:
        raise UsageError("the MCP server needs --project or --workspace")
    key = _valid_project(chosen)
    if matcher_for(config).match_key(key):
        raise UsageError("the project compartment is restricted")
    # lane egress policy is enforced per response by the airlock
    return Binding(project_key=key, max_lane=lane, workspace=resolved_ws)


__all__ = ["MAX_PROJECT_KEY", "Binding", "bind", "git_worktree_root"]
