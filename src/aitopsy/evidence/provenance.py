"""Trusted project provenance and compartment labels for Stage-0 normalization.

A conversation's project compartment comes only from trusted metadata: an explicit
project id, or the ``cwd``/workspace path recorded by a *local* harness. Paths are
normalized (a Windows drive path equals its ``/mnt/<drive>/...`` WSL form, case-folded;
``file://`` URIs decoded)
and keyed as ``<basename slug>-<hash8>`` so two different repositories that share a
basename never share a compartment. Turn text is never consulted (a pasted or
injected ``AGENTS.md`` path must not re-home a conversation). Unknown provenance is
isolated per store as ``__unknown__:<store>`` instead of one pooled sentinel.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol
from urllib.parse import unquote

from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.lineage_links import is_unknown, may_join
from aitopsy.policy.taint import UNKNOWN_PROJECT, TaintLabel, join_lanes
from aitopsy.sources._util import local_workspace_path

_WIN_DRIVE = re.compile(r"^/?([A-Za-z]):(?:[\\/]+|$)(.*)$")
_MNT_DRIVE = re.compile(r"^/mnt/[a-z](?:/|$)", re.IGNORECASE)
TRUSTED_PATH_KEYS = ("cwd", "workspace", "workspace_root", "project_root")


class _Conv(Protocol):
    store_kind: str
    snapshot_id: str
    store_id: str | None
    project_id: str | None
    cwd: str | None
    privacy_lane: Any
    turns: Sequence[Any]


def normalize_workspace_path(path: str) -> str | None:
    """Canonical POSIX form of a workspace path (``C:\\x`` == ``/mnt/c/x``, case-folded)."""
    text = path.strip()
    if text.lower().startswith("file://"):
        text = unquote(text[7:])
    text = text.replace("\\", "/")
    drive = _WIN_DRIVE.match(text)
    if drive:
        text = f"/mnt/{drive[1].lower()}/{drive[2]}"
    if _MNT_DRIVE.match(text):
        text = text.lower()  # Windows volumes are case-insensitive
    text = posixpath.normpath(text) if text else ""
    return None if text in ("", ".", "/", "//") else text


def project_key_for_path(path: str) -> str | None:
    """``<basename slug>-<hash8 of the normalized path>``: readable, collision-free."""
    norm = normalize_workspace_path(path)
    if norm is None:
        return None
    tail = norm.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"[^a-z0-9._-]+", "-", tail.lower()).strip("-.") or "root"
    return f"{slug}-{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:8]}"


def metadata_workspaces(source: Mapping[str, Any]) -> Iterator[str]:
    """Native cwd plus absolute workspace aliases. A project name is not a directory."""
    for key in TRUSTED_PATH_KEYS:
        value = source.get(key)
        if not isinstance(value, str) or not (value := value.strip()):
            continue
        if key == "cwd" and not value.lower().startswith("file://"):
            yield value  # retain native cwd spellings such as UNC and home-relative paths
        elif path := local_workspace_path(value):
            yield path
    aliases = source.get("workspace_aliases")
    if isinstance(aliases, (tuple, list)):
        for alias in aliases:
            if path := local_workspace_path(alias):
                yield path


def trusted_workspaces(conv: _Conv) -> Iterator[str]:
    """Identity uses the first path. Isolation checks every path, including later moves."""
    if not may_join(conv.store_kind) or getattr(conv, "max_trust", None) is not None:
        return
    if conv.cwd:
        yield from metadata_workspaces({"cwd": conv.cwd})
    for turn in conv.turns:
        transport = getattr(turn, "transport", None) or {}
        meta = getattr(turn, "meta", None) or {}
        # Kernel-supplied paths from the manifest and records with no message.
        yield from transport.get("extra_workspaces", ())
        if transport.get("untrusted_export") or meta.get("untrusted_export"):
            continue
        yield from metadata_workspaces(transport)
        yield from metadata_workspaces(meta)


def infer_project(conv: _Conv) -> str | None:
    """Explicit project, else a trusted ``cwd``/workspace path; never turn text."""
    if conv.project_id:
        return conv.project_id
    path = next(trusted_workspaces(conv), None)
    return project_key_for_path(path) if path else None


def unknown_compartment(conv: _Conv) -> str:
    """Per-store isolation for unknown provenance (never one pooled sentinel)."""
    return f"{UNKNOWN_PROJECT}:{conv.store_id or conv.snapshot_id}"


def assign_compartment(conv: _Conv) -> TaintLabel:
    label = TaintLabel.from_provenance(infer_project(conv), conv.privacy_lane)
    if label.project_id == UNKNOWN_PROJECT:
        return TaintLabel(label.lane, unknown_compartment(conv))
    return label


def session_label(labels: Sequence[TaintLabel]) -> TaintLabel:
    """One physical session seen through several stores shares one compartment."""
    lane = join_lanes(*(lb.lane for lb in labels))
    known = sorted({lb.project_id for lb in labels if not is_unknown(lb.project_id)})
    if len(known) > 1:
        raise PolicyBlockedError(
            "one session claims several project compartments",
            details={"rule": "taint.session_compartments", "projects": known},
        )
    unknown = sorted({lb.project_id for lb in labels if lb.project_id} - set(known))
    if known:
        project: str | None = known[0]
    else:
        project = None if lane is PrivacyLane.CLOUD else (unknown or [UNKNOWN_PROJECT])[0]
    return TaintLabel(lane, project)


__all__ = [
    "TRUSTED_PATH_KEYS",
    "assign_compartment",
    "infer_project",
    "metadata_workspaces",
    "normalize_workspace_path",
    "project_key_for_path",
    "session_label",
    "trusted_workspaces",
    "unknown_compartment",
]
