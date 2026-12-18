"""Utilization-only project grouping keys (``conversations.project_key`` stays immutable).

Provenance keys isolate compartments precisely (``<basename slug>-<hash8>`` per path), which
is right for privacy but splits *utilization* statistics: a repo cloned twice, its git /
T3 worktrees and its Windows/WSL twins become separate "projects", and every 1-off scratch
directory becomes one more. :func:`canonical_scope` maps a key (plus, when known, the
recorded workspace path) onto one grouping key:

* worktrees collapse onto their repository: ``<repo>-wt/<branch>``,
  ``<repo>/.worktrees/<name>`` and ``~/.t3/worktrees/<repo>/t3-*`` -> ``<repo>``;
* drop the path hash (``sample-site-1111aaaa`` and ``sample-site-2222bbbb`` -> ``sample-site``);
* restricted workspaces (:mod:`aitopsy.policy.restricted`) and sub-agent scratch dirs
  (``agent<N>-...``) -> :data:`EXCLUDED` (never scored, never proposed);
* throwaway scratch dirs (``<32 hex>``, ``ws-<hash8>``, ``work-<hash8>``) -> :data:`EPHEMERAL`.

Unknown-provenance compartments (``__unknown__:<store>``) are kept as they are.

Same name is not same repository: when the board records *different* workspaces for keys
sharing one base name, :class:`ScopeResolver` pools them only when both checkouts name the
same ``origin`` remote in their ``.git/config`` (a clone twice is one repository); two
unrelated repositories that merely share a directory name keep their exact keys, so one
never lends the other support or receives the other's skill. Only each workspace's own
``.git/config`` is read (bounded, no subprocess, no walk).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping

from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.paths import workspace_path
from aitopsy.policy.restricted import RestrictedMatcher, default_matcher, path_segments
from aitopsy.policy.taint import UNKNOWN_PROJECT

GLOBAL = "global"
EXCLUDED = "__excluded__"
EPHEMERAL = "__ephemeral__"
DROPPED_SCOPES = frozenset({EXCLUDED, EPHEMERAL})
_HASH_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")
_AGENT_RE = re.compile(r"^agent\d+(?:-|$)")
_EPHEMERAL_RES = (
    re.compile(r"^[0-9a-f]{32}$"),
    re.compile(r"^(?:ws|work)-[0-9a-f]{8}$"),
)
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-.") or "root"


def strip_hash(key: str) -> str:
    """``<slug>-<hash8>`` -> ``<slug>`` (anything else is returned unchanged)."""
    return _HASH_SUFFIX_RE.sub("", key)


def worktree_repo(workspace: str | None) -> str | None:
    """Repository name a worktree path belongs to (``None`` for a plain checkout)."""
    norm = normalize_workspace_path(workspace) if workspace else None
    if not norm:
        return None
    parts = path_segments(norm)
    for i, part in enumerate(parts):
        if part == ".t3" and i + 2 < len(parts) and parts[i + 1] == "worktrees":
            return parts[i + 2]
        if part == ".worktrees" and i >= 1:
            return parts[i - 1]
        if part.endswith("-wt") and len(part) > 3 and i + 1 < len(parts):
            return part[:-3]
    return None


def canonical_scope(
    project_key: str | None,
    *,
    workspace: str | None = None,
    matcher: RestrictedMatcher | None = None,
) -> str | None:
    """Utilization grouping key for ``project_key``; ``None`` means unscoped (global)."""
    key = str(project_key or "").strip()
    if not key or key == GLOBAL:
        return None
    if key.startswith(UNKNOWN_PROJECT):
        return key
    guard = matcher or default_matcher()
    if guard.match_key(key) or (workspace and guard.match_path(workspace)):
        return EXCLUDED
    base = strip_hash(key)
    if _AGENT_RE.match(base):
        return EXCLUDED
    if any(rx.match(base) for rx in _EPHEMERAL_RES) or any(rx.match(key) for rx in _EPHEMERAL_RES):
        return EPHEMERAL
    repo = worktree_repo(workspace)
    if repo:
        repo_slug = _slug(repo)
        return EXCLUDED if guard.match_key(repo_slug) else repo_slug
    return base


_REMOTE_RE = re.compile(r'(?ms)^\[remote "origin"\][^\[]*?^\s*url\s*=\s*(\S+)')
MAX_GIT_CONFIG_BYTES = 64 * 1024


def origin_remote(workspace: str | None) -> str | None:
    """The ``origin`` URL in ``<workspace>/.git/config`` (``None`` when unknown)."""
    norm = normalize_workspace_path(workspace) if workspace else None
    if not norm:
        return None
    config = workspace_path(norm) / ".git" / "config"
    try:
        if not config.is_file() or config.stat().st_size > MAX_GIT_CONFIG_BYTES:
            return None
        match = _REMOTE_RE.search(config.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    return match.group(1).rstrip("/").removesuffix(".git").casefold() if match else None


class ScopeResolver:
    """Raw project key -> canonical scope, using recorded workspaces when available."""

    def __init__(self, workspaces: Mapping[str, str] | None = None,
                 matcher: RestrictedMatcher | None = None) -> None:
        self.workspaces = dict(workspaces or {})
        self.matcher = matcher or default_matcher()
        self._cache: dict[str, str | None] = {}
        self._distinct = self._unrelated_namesakes()

    def _unrelated_namesakes(self) -> set[str]:
        """Keys whose base name another *different* recorded checkout also uses."""
        by_base: dict[str, dict[str, str | None]] = {}
        for key, ws in self.workspaces.items():
            norm = normalize_workspace_path(ws)
            if not norm or worktree_repo(ws):
                continue
            by_base.setdefault(strip_hash(key), {})[key] = norm
        distinct: set[str] = set()
        for keys in by_base.values():
            if len(set(keys.values())) < 2:
                continue
            remotes = {k: origin_remote(v) for k, v in keys.items()}
            known = set(remotes.values())
            if len(known) == 1 and None not in known:
                continue  # every checkout names the same origin: one repository
            distinct.update(keys)
        return distinct

    @classmethod
    def from_board(cls, conn: sqlite3.Connection,
                   matcher: RestrictedMatcher | None = None) -> ScopeResolver:
        workspaces: dict[str, str] = {}
        try:
            rows = conn.execute(
                "SELECT project_key, metadata_json FROM conversations "
                "WHERE project_key IS NOT NULL AND metadata_json LIKE '%workspace_dir%'"
            ).fetchall()
        except sqlite3.Error:
            rows = []
        for key, raw in rows:
            try:
                ws = json.loads(raw or "{}").get("workspace_dir")
            except (ValueError, AttributeError):
                continue
            if isinstance(ws, str) and ws:
                workspaces.setdefault(str(key), ws)
        return cls(workspaces, matcher)

    def __call__(self, project_key: str | None) -> str | None:
        key = str(project_key or "")
        if key not in self._cache:
            canon = canonical_scope(key, workspace=self.workspaces.get(key), matcher=self.matcher)
            if key in self._distinct and canon == strip_hash(key):
                canon = key  # an unrelated namesake keeps its exact compartment
            self._cache[key] = canon
        return self._cache[key]


__all__ = [
    "DROPPED_SCOPES",
    "EPHEMERAL",
    "EXCLUDED",
    "GLOBAL",
    "ScopeResolver",
    "canonical_scope",
    "origin_remote",
    "strip_hash",
    "worktree_repo",
]
