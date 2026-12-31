"""Conversations as Markdown files: ``aitopsy transcripts`` (see ``docs/transcripts.md``).

Reads the chat stores through the source adapters and writes one file per conversation.
It never opens the board or the projection, calls no model and contacts no service.

Every conversation ends in one of three places:

* **not written**: a conversation of an isolated workspace. The configured exclusions and
  the restricted matcher are applied to every workspace the conversation names, its
  project key and the paths its tool calls mention. ``isolated="hidden"`` keeps these
  below ``hidden/`` instead, and then also reads what the exclusions keep out of a
  store: a conversation that reads differently with and without them is isolated. A
  conversation that names no workspace cannot be checked and is treated the same way.
* **hidden**: written below ``hidden/``, which is meant never to leave the machine: a
  conversation answered by a model the owner runs (``model:`` lines of the hide list),
  one in which the owner typed ``/private`` or whose workspace holds ``.aitopsy-private``
  (in every ``isolated`` mode), one the hide list names, one whose store can
  use local models and records none, and one whose text the sanitizer cannot settle.
* **open**: everything else, written below ``open/`` after secrets and identifiers were
  masked. A model that runs elsewhere has read these already.

A restriction travels with the conversation: every copy and every fork of a conversation
gets the strongest place any of them has, and the sub-agents of an isolated, marked or
listed conversation follow it (and it them). A sub-agent answered by a local model does
not hide a parent a hosted model answered.

Only what the owner or an assistant visibly wrote is exported. Reasoning, injected context
and system rows are left out, and tool traffic is reduced to a count.

The output is a mirror, not an archive: each run decides everything again from the stores
and leaves below ``open/MACHINE/`` and ``hidden/MACHINE/`` exactly the files it decided
on. Nothing is carried from one run to the next, so a lost file, an interrupted run or a
changed rule cannot leave a conversation where it no longer belongs. A run first takes
out of ``open/`` everything that will not be there unchanged, and only then writes; one
run at a time writes a machine's folders.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import errno
import fnmatch
import hashlib
import html
import json
import os
import pickle
import posixpath
import re
import shlex
import shutil
import socket
import sqlite3
import stat
import struct
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aitopsy import __version__
from aitopsy import telemetry as _telem_mod
from aitopsy.config import AitopsyConfig
from aitopsy.discovery.roots import PathFilter, configured_filter
from aitopsy.discovery.scanner import scan
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, MessageKind
from aitopsy.domain.source import NativeChatRef, StoreStatus
from aitopsy.errors import AitopsyError, PolicyBlockedError, RetryableError, UsageError
from aitopsy.evidence.backstop import BackstopTracker
from aitopsy.evidence.normalization_types import NormalizedConversation, RawConversation
from aitopsy.evidence.normalize import normalize_batch
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.restricted import RestrictedMatcher, git_identity, matcher_for
from aitopsy.policy.taint import is_unknown_compartment
from aitopsy.sources._base import digest_records
from aitopsy.telemetry import (
    DETAIL_MODES,
    TELEMETRY_DB_NAME,
    TELEMETRY_MANIFEST_NAME,
    ConversationTelemetry,
    StreamingTelemetryWriter,
    compute_generation_digest_from_digests,
    extract_conversation_telemetry,
    frozen_open_db_is_safe_from_digests,
    generation_is_current,
    invalidate_lane_telemetry,
    publish_staged_telemetry,
    sanitize_telemetry_for_open,
)
from aitopsy.transcripts_cache import MemberEntry, StoreEntry, TranscriptCache, cache_file

_DEFAULT_SANITIZE = sanitize
_COPY_LINK_KINDS = frozenset(
    {"fork", "lineage", "resume", "prefix_of", "supersedes", "wrapper", "duplicate"}
)
_SAFE_MACHINE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
_DASHED_IPV4_RE = re.compile(r"^\d{1,3}(?:-\d{1,3}){3}$")

OPEN, HIDDEN = "open", "hidden"
SOURCES = (
    "aider", "antigravity", "chatgpt_export", "claude_code", "claude_desktop",
    "claude_export", "codex", "cursor", "gemini_cli", "generic_export",
    "grok_build", "grok_export", "opencode", "t3_code", "vscode_chat",
)
ISOLATED_MODES = ("skip", "hidden", "open")
MARKER = re.compile(r"(?mi)^\s*/private(?:\s|$)|<command-name>\s*/?private\s*</command-name>")
HIDE_LIST_NAME = "hide.txt"
COPY_MIN_CHARS = 200  # a reply this long, found in two conversations, makes them copies
_MODEL_LINE = re.compile(r"(?i)^model\s*:\s*(.+)$")
_SOURCE_LINE = re.compile(r"(?i)^(?:harness|source)\s*:\s*(.+)$")
_HOSTED_ONLY_STORES = ("claude_code",)  # stores whose replies always record their model
_HUMAN = (AuthorKind.HUMAN_TYPED, AuthorKind.HUMAN_PASTED)
_TOOLS = (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT)
_TOOL_KINDS = ("tool_io", "command", "tool_call", "tool_result")
_UNSEEN_KINDS = (MessageKind.THINKING, MessageKind.META)
_SPEAKER = {
    AuthorKind.HUMAN_TYPED: "You", AuthorKind.HUMAN_PASTED: "You (pasted)",
    AuthorKind.ASSISTANT: "Assistant", AuthorKind.PEER_AGENT: "Other agent",
}
_BARE = re.compile(r"[\W_]*(?:y|yes|yep|yeah|ok|okay|no|nope|sure|go|continue|thanks|"
                   r"thank you|do it|go ahead|proceed|\d{1,2})[\W_]*", re.IGNORECASE)
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_WIN_RESERVED = re.compile(
    r"(?i)^(?:CON|PRN|AUX|NUL|COM[1-9\xb9\xb2\xb3]|LPT[1-9\xb9\xb2\xb3])(?:\..*)?$"
)
_UTC_ALIASES = frozenset({"UTC", "ETC/UTC", "ETC/GMT", "GMT", "Z"})
_WS = re.compile(r"\s+")
_TOKENS = re.compile(r"[\s\"'`,;()\[\]{}<>|=]+")
_ABSOLUTE = re.compile(r"^(?:[\\/~]|[A-Za-z]:)")
_HERE = re.compile(r"^(?:\$PWD|\$\{PWD\}|\.)[\\/]+")  # "here", as a shell writes it
_NAME = re.compile(r"[\w.@+~-]{2,}")
SHELL_MAX_CHARS = 4000  # longer arguments are file contents, not command lines
_SEPS = re.compile(r"[\\/]+")
_MNT = re.compile(r"^/mnt/([a-z])/(.*)$")
# Reasons a conversation is isolated. They are codes, never names.
R_UNKNOWN, R_PATH, R_KEY, R_WORKSPACE, R_TOOLS, R_FOLDER = (
    "unknown_workspace", "excluded_path", "project_key", "workspace", "tool_paths",
    "excluded_source")
# Reasons a conversation is kept in ``hidden/``.
H_MODEL, H_NO_MODEL, H_MARKER, H_LIST, H_ISOLATED, H_MASK, H_UNKNOWN, H_TOOLS, H_SOURCE = (
    "local_model", "model_unknown", "marker", "hide_list", "isolated", "masking",
    "unknown_workspace", "tool_paths", "private_source")


@dataclass(frozen=True, slots=True)
class IsolationPolicy:
    """Lane policy per isolation category (workspace/key vs unknown_workspace vs tool_paths)."""

    isolated: str = "skip"
    unknown_workspace: str = "skip"
    tool_paths: str = "skip"
    unknown_model: str | None = None

    def mode_for(self, reason: str | None) -> str | None:
        if reason is None:
            return None
        if reason == R_UNKNOWN:
            return self.unknown_workspace
        if reason == R_TOOLS:
            return self.tool_paths
        return self.isolated


def _coerce_policy(
    isolated: str | IsolationPolicy,
    unknown_workspace: str | None = None,
    tool_paths: str | None = None,
) -> IsolationPolicy:
    if isinstance(isolated, IsolationPolicy):
        return isolated
    return IsolationPolicy(
        isolated=isolated,
        unknown_workspace=unknown_workspace if unknown_workspace is not None else isolated,
        tool_paths=tool_paths if tool_paths is not None else isolated,
    )


_MODE_RANK = {"open": 1, "hidden": 2, "skip": 3}
_REASON_SPECIFICITY = {
    R_FOLDER: 6,
    R_KEY: 5,
    R_PATH: 4,
    R_WORKSPACE: 3,
    R_TOOLS: 2,
    R_UNKNOWN: 1,
}


def _reason_rank(reason: str | None, policy: IsolationPolicy) -> tuple[int, int]:
    if reason is None:
        return (0, 0)
    mode = policy.mode_for(reason) or "skip"
    return (_MODE_RANK.get(mode, 3), _REASON_SPECIFICITY.get(reason, 0))


@dataclass(slots=True)
class Summary:
    """What one run did. Counts only: no path, project or text of anything left out."""

    stores: int = 0
    read: int = 0
    excluded: Counter[str] = field(default_factory=Counter)
    hidden: Counter[str] = field(default_factory=Counter)
    duplicates: int = 0
    empty: int = 0
    prompt_logs: int = 0
    unreadable: int = 0
    recovered_codex_gaps: int = 0
    resolved_history_workspaces: int = 0
    codex_gap_candidates: list[str] = field(default_factory=list)
    opaque_skipped: int = 0
    undated: int = 0
    issues: list[str] = field(default_factory=list)
    complete: bool = True


@dataclass(frozen=True, slots=True)
class HideRules:
    """The hide list: patterns of conversations, models the owner runs, and private sources."""

    patterns: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(slots=True)
class _Conv:
    """One conversation read in this run and what decides its place."""

    conv: NormalizedConversation | None
    workspaces: list[str]  # as written by the store, first seen first
    keys: list[str]  # what a hide-list pattern is matched against
    natives: list[tuple[str, str]]  # (store, native id) of every source of it
    models: list[str]
    no_model: bool  # a reply without a model, in a store that can use local ones
    marked: bool
    isolated: str | None
    copy_of: str | None  # normalization found it to be a copy of this conversation
    fork_of: str | None  # normalization proved its first turns are those of this one
    replies: frozenset[str]  # what a copy of it would share with it
    raws: list[RawConversation] = field(default_factory=list)
    primaries: Mapping[str, str] = field(default_factory=dict)
    occ_by_id: Mapping[str, Any] = field(default_factory=dict)
    pre_sanitized: bool = False
    listed: bool = False  # the hide list names it
    source_private: bool = False  # harness/source marked private by config or hide list
    mask_failed: bool = False  # open/ sanitization failed to converge
    conv_id: str = ""
    spill_path: Path | None = None
    marked_text: bool = False  # the owner typed the marker (``marked`` adds the workspace)
    iso_facts: list[Any] | None = None  # :func:`_isolation_facts` (``isolated`` adds git)
    conv_key: str = ""  # digest of everything its file is built from ("": not cached)
    batch_key: str = ""  # the cache key of the batch it was normalized in


@dataclass(frozen=True, slots=True)
class _File:
    lane: str
    rel: str  # below ``<lane>/<machine>/``
    text: str
    days: Mapping[str, tuple[str, int]]  # local day -> (first time that day, typed turns)
    project: str
    harness: str
    excerpt: str
    delegated: bool
    telemetry: ConversationTelemetry


class _SystemLocalZone(tzinfo):
    """Host OS local timezone converting each instant via its own historical DST offset."""

    def _resolve(self, dt: datetime | None) -> datetime:
        if dt is None:
            return datetime.now().astimezone()
        if dt.tzinfo is None or dt.tzinfo is self:
            return dt.replace(tzinfo=None).astimezone()
        return dt.astimezone()

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return self._resolve(dt).utcoffset()

    def dst(self, dt: datetime | None) -> timedelta | None:
        return timedelta(0)

    def tzname(self, dt: datetime | None) -> str | None:
        return self._resolve(dt).tzname()

    def fromutc(self, dt: datetime) -> datetime:
        return dt.replace(tzinfo=UTC).astimezone()


_LOCAL_ZONE = _SystemLocalZone()


def _when(ts: str | None, zone: tzinfo) -> datetime | None:
    """The instant ``ts`` names, in ``zone``. Anything else than a full instant is no time."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        stamp = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return None  # a wall clock without an offset cannot be placed on a day
    if isinstance(zone, _SystemLocalZone):
        return stamp.astimezone()
    return stamp.astimezone(zone)


def zone_for(name: str | None) -> tuple[tzinfo, str]:
    if name:
        cleaned = name.strip()
        if cleaned.upper() in _UTC_ALIASES:
            return UTC, cleaned
        try:
            return ZoneInfo(cleaned), cleaned
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise UsageError(
                f"unknown time zone: {name} (use --tz UTC or install system tzdata)"
            ) from exc
    return _LOCAL_ZONE, str(datetime.now().astimezone().tzname() or "local")


def read_hide_list(path: Path | None, *, required: bool = False) -> HideRules:
    """A hide list: one pattern per line, ``model: PATTERN`` names a model the owner runs,
    ``#`` starts a comment. A ``required`` list that cannot be read is an error: a list
    that was asked for and is gone must never read as "nothing is hidden"."""
    if path is None:
        return HideRules()
    try:
        text = path.read_text(encoding="utf-8-sig")  # an editor may have added a mark
    except (OSError, UnicodeDecodeError) as exc:
        if required or not isinstance(exc, FileNotFoundError):
            raise UsageError(f"hide list cannot be read: {path}") from exc
        return HideRules()
    patterns: list[str] = []
    models: list[str] = []
    sources: list[str] = []
    for line in text.splitlines():
        entry = line.split("#", 1)[0].strip()
        model = _MODEL_LINE.match(entry)
        source = _SOURCE_LINE.match(entry)
        if model:
            models.append(model[1].strip().lower())
        elif source:
            sources.append(source[1].strip().lower())
        elif entry:
            patterns.append(entry)
    return HideRules(
        tuple(patterns),
        tuple(m for m in models if m),
        tuple(s for s in sources if s),
    )


def merge_hide_rules(base: HideRules, transcripts_cfg: Any) -> HideRules:
    """Merge ``[transcripts].hide``, ``local_models``, and ``private_sources`` with ``base``."""
    patterns: list[str] = []
    models: list[str] = []
    sources: list[str] = []
    for raw in getattr(transcripts_cfg, "hide", ()) or ():
        entry = str(raw).strip()
        if not entry:
            continue
        model = _MODEL_LINE.match(entry)
        source = _SOURCE_LINE.match(entry)
        if model:
            val = model[1].strip().lower()
            if val:
                models.append(val)
        elif source:
            val = source[1].strip().lower()
            if val:
                sources.append(val)
        else:
            patterns.append(entry)
    for raw in getattr(transcripts_cfg, "local_models", ()) or ():
        entry = str(raw).strip()
        if not entry:
            continue
        model = _MODEL_LINE.match(entry)
        val = (model[1].strip() if model else entry).lower()
        if val:
            models.append(val)
    for raw in getattr(transcripts_cfg, "private_sources", ()) or ():
        entry = str(raw).strip()
        if not entry:
            continue
        source = _SOURCE_LINE.match(entry)
        val = (source[1].strip() if source else entry).lower()
        if val:
            sources.append(val)
    patterns.extend(base.patterns)
    models.extend(base.models)
    sources.extend(base.sources)
    return HideRules(
        tuple(dict.fromkeys(patterns)),
        tuple(dict.fromkeys(m for m in models if m)),
        tuple(dict.fromkeys(s for s in sources if s)),
    )


def _visible(event: CanonicalEvent) -> bool:
    return event.author in _SPEAKER and event.kind not in _UNSEEN_KINDS and bool(
        event.text.strip())


# -- where a conversation ran ----------------------------------------------------------
def _plain_drive_path(path: str) -> str:
    """Codex state indexes can spell an ordinary drive path with a Win32 prefix.

    Never turn UNC, device paths or relative names into local drive paths.
    """
    if path.startswith("\\\\?\\") and re.match(r"^[A-Za-z]:\\", path[4:]):
        return path[4:]
    return path


def path_forms(path: str) -> list[str]:
    """The spellings one location can be matched in: as written, with single forward
    slashes, as a WSL mount and as the drive path of that mount, absolute and not."""
    text = path.strip().replace("\\\\", "\\")
    seeds = [text]
    if (drive := _plain_drive_path(path)) != path:
        seeds.append(drive)
    if "<USER_HOME>" in text:
        home_str = os.path.expanduser("~")
        seeds.append(text.replace("<USER_HOME>", home_str))
    forms: dict[str, None] = {}
    for seed in seeds:
        for candidate in (seed, _SEPS.sub("/", seed), normalize_workspace_path(seed) or ""):
            if not candidate:
                continue
            forms.setdefault(candidate)
            mount = _MNT.match(candidate)
            if mount:
                forms.setdefault(f"{mount[1]}:/{mount[2]}")
    for candidate in list(forms):
        plain = _SEPS.sub("/", candidate)
        if not plain.startswith("/") and not re.match(r"^[A-Za-z]:", plain):
            forms.setdefault("/" + plain.lstrip("./"))
    return list(forms)


_PRIVATE_MARKER_NAME = ".aitopsy-private"
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_SENSITIVE_BASENAMES = frozenset({
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
    ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    "application_default_credentials.json",
    ".env", ".env.local", ".env.production", ".env.prod", ".env.staging",
    ".env.secret", ".env.development", ".env.dev", ".envrc",
})
_SAFE_ENV_SUFFIXES = (".example", ".sample", ".template", ".dist")
_SAFE_SSH_NAMES = frozenset({"known_hosts", "known_hosts.old", "config"})


def _candidate_os_paths(workspace: str) -> list[Path]:
    """Convert an absolute POSIX/Windows/WSL workspace string into host-OS ``Path`` candidates."""
    text = _plain_drive_path(workspace).strip().replace("\\\\", "\\")
    if not text:
        return []
    out: list[Path] = []
    if text.startswith("~"):
        out.append(Path(text).expanduser())
    elif os.name == "posix":
        m = _WIN_DRIVE_RE.match(text)
        if m:
            drive = m.group(1).lower()
            rest = _SEPS.sub("/", m.group(2)).lstrip("/")
            out.append(Path(f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"))
        elif text.startswith("/"):
            out.append(Path(text))
    else:
        m = _MNT.match(_SEPS.sub("/", text))
        if m:
            out.append(Path(f"{m.group(1).upper()}:/{m.group(2)}"))
        elif _WIN_DRIVE_RE.match(text) or text.startswith("\\\\"):
            out.append(Path(text))
    seen: list[Path] = []
    for p in out:
        if p.is_absolute() and p not in seen:
            seen.append(p)
    return seen


def _has_private_marker(workspace: str, cache: dict[str, bool] | None = None) -> bool:
    """True when ``workspace`` or any ancestor up to ``~``/root contains ``.aitopsy-private``."""
    key = f"marker:{workspace}"
    if cache is not None and key in cache:
        return cache[key]
    found = False
    try:
        home = Path.home()
        for start in _candidate_os_paths(workspace):
            cur = start
            try:
                if cur.is_file():
                    cur = cur.parent
            except OSError:
                continue
            visited: set[Path] = set()
            while cur not in visited:
                visited.add(cur)
                if (cur / _PRIVATE_MARKER_NAME).exists():
                    found = True
                    break
                if cur == home or cur.parent == cur:
                    break
                cur = cur.parent
            if found:
                break
    except OSError:
        found = False
    if cache is not None:
        cache[key] = found
    return found


def _workspace_state_entry(workspace: str, cache: dict[str, bool] | None = None) -> list[Any]:
    """``[marker, main_checkout, main_marker, remotes]`` of ``workspace`` as seen right now."""
    main, remotes = git_identity(workspace)
    return [
        _has_private_marker(workspace, cache),
        main,
        _has_private_marker(main, cache) if main else False,
        sorted(remotes),
    ]


def _workspaces_marked(
    workspaces: Sequence[str],
    cache: dict[str, bool] | None = None,
    seen: dict[str, list[Any] | None] | None = None,
) -> bool:
    """True when a workspace (or the main checkout of its worktree) has ``.aitopsy-private``.

    ``seen`` records, per workspace, the marker and git state this decision was made on,
    so the fast-path signature stores what placement saw rather than a later re-read.
    """
    marked = False
    for workspace in workspaces:
        entry = seen.get(workspace) if seen is not None else None
        if entry is None:
            entry = _workspace_state_entry(workspace, cache)
            if seen is not None and workspace not in seen:  # keep a recorded conflict
                seen[workspace] = entry
        marked = marked or bool(entry[0] or entry[2])  # record every workspace, no early exit
    return marked


def _is_sensitive_secret_path(path: str) -> bool:
    """High-precision check for unmistakable local credential/key files."""
    norm = _SEPS.sub("/", path).strip().lower()
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts:
        return False
    base = parts[-1]
    if base.endswith(_SAFE_ENV_SUFFIXES) or base.endswith(".pub"):
        return False
    if base == ".env" or base.startswith(".env."):
        return True
    if base in _SENSITIVE_BASENAMES:
        return True
    if base.endswith((".pem", ".key")):
        return True
    if ".ssh" in parts:
        return base not in _SAFE_SSH_NAMES
    if ".gnupg" in parts:
        return True
    if ".aws" in parts and base in ("credentials", "config"):
        return True
    if ".docker" in parts and base == "config.json":
        return True
    if ".azure" in parts and base in ("accesstokens.json", "msal_token_cache.json"):
        return True
    return ".kube" in parts and base == "config"


def _covered(path: str, matcher: RestrictedMatcher, path_filter: PathFilter,
             known: dict[str, bool] | None = None) -> bool:
    """An exclusion, restricted term, or secret file covers ``path``; ``known`` caches answers."""
    if known is not None and path in known:
        return known[path]
    answer = _is_sensitive_secret_path(path) or any(
        path_filter.excludes(form) or matcher.match_path(form)
        for form in path_forms(path)
    )
    if known is not None:
        known[path] = answer
    return answer


def _workspaces(raws: Iterable[RawConversation]) -> list[str]:
    """Every workspace the conversation's messages name, in first-seen order."""
    from aitopsy.evidence.provenance import trusted_workspaces

    return list(dict.fromkeys(path for raw in raws for path in trusted_workspaces(raw)))


def isolation_reason(
    conv: NormalizedConversation, workspaces: Sequence[str], matcher: RestrictedMatcher,
    path_filter: PathFilter, refused: bool = False, known: dict[str, bool] | None = None,
    raws: Sequence[RawConversation] = (),
) -> str | None:
    """Why ``conv`` belongs to an isolated workspace (a code), or ``None``.

    Naming a restricted term in conversation is no reason: only where the conversation
    ran and which paths its tools touched count. ``refused`` says the exclusions keep it,
    or a part of it, out of its store.
    """
    facts = _isolation_facts(conv, workspaces, matcher, path_filter, refused, known, raws)
    return _isolation_from_facts(facts, workspaces, path_filter, matcher)


def _isolation_facts(
    conv: NormalizedConversation, workspaces: Sequence[str], matcher: RestrictedMatcher,
    path_filter: PathFilter, refused: bool = False, known: dict[str, bool] | None = None,
    raws: Sequence[RawConversation] = (),
) -> list[Any]:
    """What :func:`isolation_reason` decides from the conversation and the rules alone.

    ``[pre, ws_hits, tools]``: the reason found before any workspace is checked, the
    reason each workspace gives by itself, and the tool-path reason (computed only when
    nothing else can decide). The git checkout behind each workspace is the one input
    that changes without the conversation or the rules changing, so
    :func:`_isolation_from_facts` reads it again every run.
    """
    if refused:
        return [R_FOLDER, [], None]
    if matcher.match_key(conv.label.project_id):
        return [R_KEY, [], None]
    # A ``.aitopsy-private`` marker is no isolation reason: it marks the conversation
    # (``_workspaces_marked``) so it lands in ``hidden/`` whatever ``isolated`` says.
    ws_hits: list[str | None] = []
    for workspace in workspaces:
        if any(path_filter.excludes(form) for form in path_forms(workspace)):
            ws_hits.append(R_PATH)
        elif any(matcher.workspace_reason(form, check_git=False) is not None
                 for form in path_forms(workspace)):
            ws_hits.append(R_WORKSPACE)
        else:
            ws_hits.append(None)
    if any(ws_hits):
        return [None, ws_hits, None]  # a workspace decides before the tools are read
    return [None, ws_hits, _tool_paths_reason(conv, workspaces, matcher, path_filter, known,
                                              raws)]


def _isolation_from_facts(
    facts: Sequence[Any], workspaces: Sequence[str], path_filter: PathFilter,
    matcher: RestrictedMatcher,
) -> str | None:
    """:func:`isolation_reason` from :func:`_isolation_facts` and today's git checkouts."""
    pre, ws_hits, tools = facts
    if pre:
        return str(pre)
    for workspace, hit in zip(workspaces, ws_hits, strict=False):
        if hit:
            return str(hit)
        main, remotes = git_identity(workspace)
        if main and any(path_filter.excludes(form) or matcher.match_path(form)
                        for form in path_forms(main)):
            return R_WORKSPACE
        if any(matcher.match_remote(url) for url in remotes):
            return R_WORKSPACE
    if tools:
        return str(tools)
    return None if workspaces else R_UNKNOWN


def _tool_paths_reason(
    conv: NormalizedConversation, workspaces: Sequence[str], matcher: RestrictedMatcher,
    path_filter: PathFilter, known: dict[str, bool] | None,
    raws: Sequence[RawConversation],
) -> str | None:
    """``R_TOOLS`` when a tool call of ``conv`` names an excluded or restricted path."""
    literal: list[str] = []
    for p in path_filter.exclude:
        if any(ch in p for ch in "*?["):
            continue
        norm_p = _SEPS.sub("/", PathFilter._norm(p))
        literal.append(norm_p)
        with contextlib.suppress(PolicyBlockedError):
            masked_p = _SEPS.sub("/", sanitize(p, hosts=True, secrets=False).text).rstrip("/")
            if masked_p and masked_p != norm_p:
                literal.append(masked_p)

    seen_blobs: set[str] = set()

    def _matches_tool_text(blob: str) -> bool:
        if blob in seen_blobs:
            return False
        seen_blobs.add(blob)
        plain = _SEPS.sub("/", blob.replace("\\\\", "\\"))
        plain_low = plain.lower()
        if any(p and (p in plain or p.lower() in plain_low) for p in literal):
            return True
        return any(
            _covered(path, matcher, path_filter, known)
            for path in call_paths(blob, workspaces)
        )

    for event in conv.events:
        bmeta = event.blocks[0].meta if event.blocks else {}
        if event.author is AuthorKind.TOOL_CALL and _matches_tool_text(event.text):
            return R_TOOLS
        for mkey in ("path", "command"):
            mval = bmeta.get(mkey)
            if isinstance(mval, str) and mval and _matches_tool_text(mval):
                return R_TOOLS
    for raw in raws:
        for turn in raw.turns:
            tmeta = turn.meta or {}
            for mkey in ("path", "file_path", "command", "cmd"):
                mval = tmeta.get(mkey)
                if isinstance(mval, str) and mval and _matches_tool_text(mval):
                    return R_TOOLS
    return None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    return []


@lru_cache(maxsize=8192)
def _call_paths_cached(text: str, workspaces_key: tuple[str, ...]) -> tuple[str, ...]:
    arguments: list[str] = []
    start = text.find("(")
    if start > 0 and text.rstrip().endswith(")"):
        with contextlib.suppress(ValueError):
            arguments = _strings(json.loads(text.rstrip()[start + 1:-1]))
    found: dict[str, None] = {}
    names: dict[str, None] = {}  # bare words of a command line: "cd clients"
    for value in arguments or [text]:
        found.setdefault(value)
        if len(value) <= SHELL_MAX_CHARS:
            for shell_in in dict.fromkeys((value, value.replace("\\", "/"))):
                with contextlib.suppress(ValueError):
                    for word in shlex.split(shell_in):
                        found.setdefault(word)
                        if _NAME.fullmatch(word):
                            names.setdefault(word)
        for token in _TOKENS.split(value):
            found.setdefault(token)
    paths = [c for c in found if c and len(c) <= 1024 and ("/" in c or "\\" in c)]
    resolved: dict[str, None] = {}
    for candidate in (*paths, *names):
        candidate = _HERE.sub("", candidate)
        plain = _SEPS.sub("/", candidate.replace("\\\\", "\\"))
        if _ABSOLUTE.match(candidate) or not plain:
            continue
        for workspace in workspaces_key:
            for form in path_forms(workspace):
                resolved.setdefault(posixpath.normpath(
                    posixpath.join(_SEPS.sub("/", form), plain)))
    return (*paths, *resolved)


def call_paths(text: str, workspaces: Sequence[str]) -> list[str]:
    """Everything in a tool call that may name a path: each argument whole (a path may
    hold spaces), each shell word of it, each bare token, and every relative one resolved
    against the workspaces the conversation names."""
    return list(_call_paths_cached(text, tuple(workspaces)))


# -- who answered, and what the owner asked for ----------------------------------------
def _model_names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip().lower()[:160]] if value.strip() else []
    if isinstance(value, Mapping):
        return [n for v in value.values() for n in _model_names(v)]
    return []


def _is_tool_turn(turn: Any) -> bool:
    author = str(turn.transport.get("author_kind") or "")
    return author in (AuthorKind.TOOL_CALL.value, AuthorKind.TOOL_RESULT.value) or (
        turn.kind in _TOOL_KINDS)


def _models(raws: Sequence[RawConversation]) -> tuple[list[str], bool]:
    """Every model a reply names, and whether some reply names none."""
    names: dict[str, None] = {}
    missing = False
    for raw in raws:
        fallback = _model_names(raw.model)
        artifact_only = False
        has_reply = False
        for turn in raw.turns:
            if _is_tool_turn(turn) or turn.kind in ("thinking", "meta"):
                continue
            is_reply = turn.role in ("assistant", "model", "gemini") or (
                (turn.transport or {}).get("author_kind") == AuthorKind.ASSISTANT.value
            )
            if not is_reply:
                continue
            # Brain files accompany a conversation. They aren't additional replies,
            # but a standalone artifact still has no known answering model.
            if raw.store_kind == "antigravity" and turn.meta.get("brain_artifact"):
                artifact_only = True
                continue
            has_reply = True
            found = [n for key in ("model", "modelID", "model_id")
                     for n in _model_names(turn.meta.get(key))]
            provider = [n for key in ("provider", "providerID")
                        for n in _model_names(turn.meta.get(key))]
            for name in (*found, *(f"{p}/{n}" for p in provider for n in found)):
                names.setdefault(name)
            if not found:
                missing = True
        if artifact_only and not has_reply:
            missing = True
        for name in fallback:
            names.setdefault(name)
    return list(names), missing


def model_matches(name: str, patterns: Sequence[str]) -> bool:
    """``name``, one of its ``provider/model`` parts, or such a part without its
    ``:tag``, matches a pattern."""
    parts = {name}
    for part in name.split("/"):
        parts.update((part, re.split(r"[:@]", part)[0]))
    return any(fnmatch.fnmatchcase(part, pattern) for part in parts if part
               for pattern in patterns)


def _marked(conv: NormalizedConversation, raws: Sequence[RawConversation]) -> bool:
    """The owner typed the marker: in any turn of theirs, beside an attachment or not."""
    for raw in raws:
        for turn in raw.turns:
            if turn.role == "user" and not _is_tool_turn(turn) and MARKER.search(turn.text):
                return True
    return any(e.author in _HUMAN and MARKER.search(e.text) for e in conv.events)


def _replies(conv: NormalizedConversation) -> frozenset[str]:
    """Digests a copy of ``conv`` shares with it: its long replies, or all it shows."""
    shown = [e.text.strip() for e in conv.events if _visible(e)]
    long_ones = [e.text.strip() for e in conv.events
                 if e.author is AuthorKind.ASSISTANT and _visible(e)
                 and len(e.text.strip()) >= COPY_MIN_CHARS]
    if not long_ones and shown:
        long_ones = ["\x1e".join(shown)]
    return frozenset(hashlib.sha256(t.encode("utf-8")).hexdigest() for t in long_ones)


_WEB_EXPORTS = frozenset({"chatgpt_export", "claude_export", "generic_export", "grok_export"})
_TELEMETRY_INTERNAL = frozenset({TELEMETRY_DB_NAME, TELEMETRY_MANIFEST_NAME})


def _spread(
    convs: Sequence[_Conv],
    links: Iterable[tuple[tuple[str, str], tuple[str, str]]],
    wrapper_links: Iterable[tuple[tuple[str, str], str]] = (),
    copy_links: Iterable[tuple[tuple[str, str], tuple[str, str]]] = (),
    policy: IsolationPolicy | None = None,
) -> list[list[int]]:
    """Give every conversation the strongest restriction of its copies and forks, and the
    isolation, the marker and the listing of its family (a session and its sub-agents).

    Copies are what normalization proved (a duplicate, a fork sharing its first turns),
    the same session of one harness found in two stores, cross-harness T3 wrapper links,
    and conversations that share a long reply or, having none, all they show."""
    by_id = {
        (c.conv_id or (c.conv.conv_id if c.conv is not None else "")): i
        for i, c in enumerate(convs)
    }

    def groups(pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
        parent = list(range(len(convs)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in pairs:
            parent[find(a)] = find(b)
        out: dict[int, list[int]] = {}
        for i in range(len(convs)):
            out.setdefault(find(i), []).append(i)
        return [g for g in out.values() if len(g) > 1]

    copy_pairs: list[tuple[int, int]] = []
    first_with: dict[str, int] = {}
    for i, item in enumerate(convs):
        for proven in (item.copy_of, item.fork_of):
            if proven in by_id:
                copy_pairs.append((i, by_id[proven]))
        for digest in item.replies:
            copy_pairs.append((i, first_with.setdefault(digest, i)))
    by_native: dict[tuple[str, str], list[int]] = {}
    by_bare_local: dict[str, list[int]] = {}
    for i, item in enumerate(convs):
        for native in item.natives:
            by_native.setdefault(native, []).append(i)
            if native[0] not in _WEB_EXPORTS:
                by_bare_local.setdefault(native[1], []).append(i)
    for same in by_native.values():  # one session, found in two stores of its harness
        copy_pairs.extend((same[0], other) for other in same[1:])
    for src, dst_bare in wrapper_links:
        for a in by_native.get(src, ()):
            for b in by_bare_local.get(dst_bare, ()):
                if a != b:
                    copy_pairs.append((a, b))
    for src, dst in copy_links:
        for a in by_native.get(src, ()):
            for b in by_native.get(dst, ()):
                if a != b:
                    copy_pairs.append((a, b))
    family_pairs = [(a, b) for src, dst in links
                    for a in by_native.get(src, ()) for b in by_native.get(dst, ())]
    copies, families = groups(copy_pairs), groups(family_pairs)
    eff_policy = policy if policy is not None else IsolationPolicy()
    for _ in range(len(convs) + 1):  # until nothing changes
        changed = False
        for group, everything in (*((g, True) for g in copies), *((g, False) for g in families)):
            members = [convs[i] for i in group]
            # Missing workspace evidence is local to one chat. Never let it
            # outweigh a real restriction that must reach the entire group.
            isolated = max(
                (m.isolated for m in members if m.isolated and m.isolated != R_UNKNOWN),
                key=lambda r: _reason_rank(r, eff_policy),
                default=None,
            )
            best_rank = _reason_rank(isolated, eff_policy)
            marked = any(m.marked for m in members)
            listed = any(m.listed for m in members)
            models = list(dict.fromkeys(n for m in members for n in m.models))
            no_model = any(m.no_model for m in members)
            for member in members:
                current = None if member.isolated == R_UNKNOWN else member.isolated
                upgrade_iso = _reason_rank(current, eff_policy) < best_rank
                wanted = (
                    isolated if upgrade_iso else member.isolated,
                    marked,
                    listed,
                )
                if (member.isolated, member.marked, member.listed) != wanted:
                    member.isolated, member.marked, member.listed = wanted
                    changed = True
                if everything and (member.models != models or member.no_model != no_model):
                    member.models, member.no_model = models, no_model
                    changed = True
        if not changed:
            return copies
    return copies


def place(
    item: _Conv,
    rules: HideRules,
    isolated: str | IsolationPolicy,
    *,
    unknown_workspace: str | None = None,
    tool_paths: str | None = None,
) -> tuple[str | None, str]:
    """``(lane, why)``: ``lane`` is ``None`` when the conversation is not written."""
    policy = _coerce_policy(isolated, unknown_workspace, tool_paths)
    reason = item.isolated
    if not item.workspaces and _reason_rank(R_UNKNOWN, policy) > _reason_rank(reason, policy):
        reason = R_UNKNOWN
    mode = policy.mode_for(reason)
    if reason and mode != "open":
        if mode != "hidden":
            return None, reason
        if reason == R_UNKNOWN:
            return HIDDEN, H_UNKNOWN
        if reason == R_TOOLS:
            return HIDDEN, H_TOOLS
        return HIDDEN, H_ISOLATED
    if any(model_matches(name, rules.models) for name in item.models):
        return HIDDEN, H_MODEL
    if item.no_model and (policy.unknown_model or mode or policy.isolated) != "open":
        return HIDDEN, H_NO_MODEL
    if item.marked:
        return HIDDEN, H_MARKER
    if item.source_private or (
        bool(rules.sources) and any(src.lower() in rules.sources for src, _ in item.natives)
    ):
        return HIDDEN, H_SOURCE
    if item.listed:
        return HIDDEN, H_LIST
    return OPEN, ""


def _listed(item: _Conv, rules: HideRules) -> bool:
    keys = [*item.keys, *(form for w in item.workspaces for form in path_forms(w))]
    return any(fnmatch.fnmatchcase(k, p) for p in rules.patterns for k in keys if k)


# -- one file ----------------------------------------------------------------------------
def _excerpt(events: Sequence[CanonicalEvent]) -> str:
    """Start of the first typed turn that says more than a bare confirmation."""
    fallback = ""
    for event in events:
        if event.author not in _HUMAN:
            continue
        line = _WS.sub(" ", event.text).strip()
        if not line:
            continue
        fallback = fallback or line
        if not _BARE.fullmatch(line):
            return line[:100]
    return fallback[:100]


def _yaml_scalar(value: str) -> str:
    cleaned = _WS.sub(" ", value).strip()
    if not cleaned:
        return "unknown"
    if any(ch in cleaned for ch in (",", "[", "]", "#", '"')) or cleaned.startswith((":", "-")):
        return json.dumps(cleaned, ensure_ascii=False)
    return cleaned


def _yaml_list(items: Sequence[str]) -> str:
    return "[" + ", ".join(_yaml_scalar(v) for v in items if v and v.strip()) + "]"


def _escape_details_body(text: str) -> str:
    return re.sub(r"(?i)</details", "&lt;/details", text.strip())


def _render(
    conv: NormalizedConversation,
    telem: ConversationTelemetry,
    workspaces: Sequence[str],
    zone: tzinfo,
    zone_name: str,
    machine: str,
    *,
    detail: str = "prose",
    session_hashes: tuple[str, ...] = (),
) -> tuple[str, str, dict[str, tuple[str, int]], datetime | None]:
    """Markdown of one conversation, its active days and its first dated turn."""
    body: list[str] = []
    days: dict[str, tuple[str, int]] = {}
    first: datetime | None = None
    last: datetime | None = None
    tools = 0
    shown_day = ""
    counts = Counter[str]()
    ev_by_turn = {ev.turn_index: ev for ev in telem.events}

    def flush_tools() -> None:
        nonlocal tools
        if tools:
            body.append(f"*[{tools} tool call{'s' if tools != 1 else ''} or result"
                        f"{'s' if tools != 1 else ''} left out]*\n")
            tools = 0

    def note_stamp(stamp: datetime | None, is_human: bool) -> str:
        nonlocal first, last, shown_day
        if stamp is None:
            return ""
        first = first or stamp
        last = stamp
        day = stamp.strftime("%Y-%m-%d")
        clock = stamp.strftime("%H:%M") if day == shown_day else stamp.strftime("%Y-%m-%d %H:%M")
        shown_day = day
        start, typed = days.get(day, (stamp.strftime("%H:%M"), 0))
        days[day] = (start, typed + (1 if is_human else 0))
        return clock

    for event in conv.events:
        tev = ev_by_turn.get(event.turn_index)
        if (
            detail == "full"
            and tev is not None
            and tev.event_role == "reasoning"
            and tev.text.strip()
        ):
            flush_tools()
            clock = note_stamp(_when(event.ts, zone), False)
            parts = ["Reasoning"]
            if clock:
                parts.append(clock)
            if tev.model:
                parts.append(tev.model)
            summary_lbl = html.escape(" · ".join(parts) + f" ({tev.char_len} chars)")
            body.append(
                f"<details><summary>{summary_lbl}</summary>\n\n"
                f"{_escape_details_body(tev.text)}\n\n</details>\n"
            )
            continue
        if event.author in _TOOLS:
            if (
                detail == "full"
                and tev is not None
                and tev.event_role in ("tool_call", "tool_result")
            ):
                clock = note_stamp(_when(event.ts, zone), False)
                kind_lbl = "Tool call" if tev.event_role == "tool_call" else "Tool result"
                facet = (
                    f"{tev.mcp_server}:{tev.tool_name}"
                    if (tev.mcp_server and tev.tool_name)
                    else (tev.skill_name or tev.plugin_name or tev.tool_name or "tool")
                )
                parts = [f"{kind_lbl}: {facet}"]
                if tev.invocation_kind:
                    parts.append(tev.invocation_kind)
                if tev.exit_code is not None:
                    parts.append(f"exit={tev.exit_code}")
                if tev.is_error is True:
                    parts.append("error")
                if clock:
                    parts.append(clock)
                summary_lbl = html.escape(" · ".join(parts))
                rendered_body = _escape_details_body(tev.text) or "(empty)"
                body.append(
                    f"<details><summary>{summary_lbl}</summary>\n\n"
                    f"````text\n{rendered_body}\n````\n\n</details>\n"
                )
            else:
                tools += 1
            continue
        if not _visible(event):
            continue
        flush_tools()
        label = _SPEAKER[event.author]
        counts[label] += 1
        clock = note_stamp(_when(event.ts, zone), event.author in _HUMAN)
        mdl_suffix = ""
        if (
            detail == "full"
            and tev is not None
            and tev.model
            and event.author is AuthorKind.ASSISTANT
        ):
            mdl_suffix = f" · {_WS.sub(' ', tev.model).strip()}"
        body.append(
            f"## {label}{' · ' + clock if clock else ''}{mdl_suffix}\n\n{event.text.strip()}\n"
        )
    flush_tools()
    head = [
        "---",
        f"conversation: {_WS.sub(' ', conv.conv_id).strip()}",
        f"harness: {_WS.sub(' ', conv.harness or 'unknown').strip()}",
        f"project: {_WS.sub(' ', conv.label.project_id or 'unknown').strip()}",
        f"workspace: {_WS.sub(' ', workspaces[0] if workspaces else 'unknown').strip()}",
        f"machine: {machine}",
        f"first_activity: {first.isoformat(timespec='minutes') if first else 'unknown'}",
        f"last_activity: {last.isoformat(timespec='minutes') if last else 'unknown'}",
        f"time_zone: {_WS.sub(' ', zone_name).strip()}",
        f"days: [{', '.join(sorted(days))}]",
        "turns: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())),
    ]
    if telem.models:
        head.append(f"models: {_yaml_list(telem.models)}")
    if telem.skills:
        head.append(f"skills: {_yaml_list(telem.skills)}")
    if telem.mcp_servers:
        head.append(f"mcp_servers: {_yaml_list(telem.mcp_servers)}")
    if telem.plugins:
        head.append(f"plugins: {_yaml_list(telem.plugins)}")
    if telem.subagents:
        head.append(f"subagents: {_yaml_list(telem.subagents)}")
    if telem.reasoning_turns:
        head.append(f"reasoning_turns: {telem.reasoning_turns}")
    if telem.tool_calls:
        head.append(f"tool_calls: {telem.tool_calls}")
    if telem.tool_errors:
        head.append(f"tool_errors: {telem.tool_errors}")
    if session_hashes:
        head.append(f"session_hashes: [{', '.join(session_hashes)}]")
    title_line = _WS.sub(" ", _excerpt(conv.events) or conv.conv_id).strip()
    head.extend(["---", "", f"# {title_line}", ""])
    return "\n".join(head), "\n".join(body), days, first


def _slug(text: str, *, limit: int = 48) -> str:
    cleaned = _SAFE.sub("-", text).strip("-.")[:limit] or "unknown"
    return f"_{cleaned}" if _WIN_RESERVED.match(cleaned) else cleaned


def _san_text(
    text: str, *, hosts: bool, secrets: bool, disabled_rules: tuple[str, ...]
) -> str:
    if not hosts and not secrets:
        return text
    if disabled_rules:
        return sanitize(text, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules).text
    return sanitize(text, hosts=hosts, secrets=secrets).text


def _has_residual(
    text: str, *, hosts: bool, secrets: bool, disabled_rules: tuple[str, ...]
) -> bool:
    if not hosts and not secrets:
        return False
    if disabled_rules:
        return bool(
            residual_findings(text, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)
        )
    return bool(residual_findings(text, hosts=hosts, secrets=secrets))


def _build(
    item: _Conv,
    lane: str,
    zone: tzinfo,
    zone_name: str,
    machine: str,
    *,
    detail: str = "prose",
    open_hosts: bool = True,
    open_secrets: bool = True,
    scrub_hidden: bool = True,
    hidden_hosts: bool = False,
    hidden_secrets: bool = True,
    disabled_rules: tuple[str, ...] = (),
) -> tuple[_File | None, bool]:
    """The file of ``item`` in ``lane`` and whether masking failed for ``open/``."""
    conv = item.conv
    has_visible = any(_visible(e) for e in conv.events)
    if not has_visible and detail == "prose":
        return None, False
    delegated = not any(e.author in _HUMAN for e in conv.events if _visible(e))
    workspace = item.workspaces[0] if item.workspaces else "unknown"
    raw_title = _WS.sub(" ", _excerpt(conv.events) or conv.conv_id).strip()
    is_open = lane == OPEN
    is_custom_san = sanitize is not _DEFAULT_SANITIZE
    do_hidden_scrub = (not is_open) and scrub_hidden and (hidden_hosts or hidden_secrets)
    try:
        # Extract structured telemetry first (rel_path updated once first instant is known)
        telem = extract_conversation_telemetry(
            conv,
            item.raws,
            primaries=item.primaries,
            occ_by_id=item.occ_by_id,
            rel_path="",
            title=raw_title,
            workspace=workspace,
            machine=machine,
            delegated=delegated,
            zone=zone,
            detail=detail,
            hosts=open_hosts if is_open else (hidden_hosts if do_hidden_scrub else False),
            secrets=open_secrets if is_open else (hidden_secrets if do_hidden_scrub else False),
        )
        if not has_visible and not any(
            ev.event_role in ("reasoning", "tool_call", "tool_result") and ev.text.strip()
            for ev in telem.events
        ):
            return None, False
        sid_hashes = tuple(
            sorted({
                hashlib.sha256(f"aitopsy-sid-v1:{nid.strip().lower()}".encode()).hexdigest()[:16]
                for _, nid in item.natives
                if nid and nid.strip()
            })
        )
        head_text, body_text, days, first = _render(
            conv,
            telem,
            item.workspaces,
            zone,
            zone_name,
            machine,
            detail=detail,
            session_hashes=sid_hashes,
        )
        for raw in item.raws:
            if raw.store_kind == "codex" and raw.turns:
                line = raw.turns[0].transport.get("codex_gap_line")
                if line:
                    body_text = (
                        f"> Partial recovery. An interrupted Codex response on source line "
                        f"{line} is missing.\n\n" + body_text
                    )
        raw_proj = conv.label.project_id or "unknown"
        raw_cid = conv.conv_id
        if is_open:
            raw_proj = _san_text(
                raw_proj, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
            )
            raw_cid = _san_text(
                raw_cid, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
            )
            if is_custom_san and (
                _has_residual(
                    raw_proj,
                    hosts=open_hosts,
                    secrets=open_secrets,
                    disabled_rules=disabled_rules,
                )
                or _has_residual(
                    raw_cid,
                    hosts=open_hosts,
                    secrets=open_secrets,
                    disabled_rules=disabled_rules,
                )
            ):
                raise PolicyBlockedError("residual findings in open filename component")
        project = _slug(raw_proj, limit=32)
        cid_slug = _slug(raw_cid, limit=36)
        cid_tag = hashlib.sha256(conv.conv_id.encode("utf-8")).hexdigest()[:8]
        name = f"{project}_{cid_slug}-{cid_tag}.md"
        folder = f"{first:%Y/%m}" if first else "undated"
        stem = f"{first:%Y-%m-%d}_{name}" if first else name
        rel = "/".join(p for p in ("delegated" if delegated else "", folder, stem) if p)
        if is_open and _has_residual(
            rel, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
        ):
            raise PolicyBlockedError("residual findings in open relative path")
        telem = dataclasses.replace(telem, rel_path=rel)
        if is_open:
            fast_ok = (
                item.pre_sanitized
                and not is_custom_san
                and not disabled_rules
                and _telem_mod.sanitize is _telem_mod._DEFAULT_SANITIZE
            )
            if fast_ok:
                clean_head = _san_text(
                    head_text, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
                )
                text = clean_head + body_text
                if _has_residual(
                    text, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
                ):
                    text = _san_text(
                        text, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
                    )
            else:
                text = _san_text(
                    head_text + body_text,
                    hosts=open_hosts,
                    secrets=open_secrets,
                    disabled_rules=disabled_rules,
                )
                if is_custom_san and _has_residual(
                    text, hosts=open_hosts, secrets=open_secrets, disabled_rules=disabled_rules
                ):
                    raise PolicyBlockedError("residual findings in open markdown")
            telem = sanitize_telemetry_for_open(
                telem,
                text_pre_sanitized=fast_ok,
                hosts=open_hosts,
                secrets=open_secrets,
                disabled_rules=disabled_rules,
            )
        elif do_hidden_scrub:
            text = _san_text(
                head_text + body_text,
                hosts=hidden_hosts,
                secrets=hidden_secrets,
                disabled_rules=disabled_rules,
            )
            telem = sanitize_telemetry_for_open(
                telem,
                text_pre_sanitized=False,
                hosts=hidden_hosts,
                secrets=hidden_secrets,
                disabled_rules=disabled_rules,
            )
        else:
            text = head_text + body_text
    except PolicyBlockedError:
        if is_open:
            return None, True
        raise
    excerpt = _WS.sub(" ", text.split("\n# ", 1)[-1].split("\n", 1)[0]).strip()
    telem = dataclasses.replace(telem, title=excerpt or telem.title)
    return _File(
        lane,
        rel,
        text,
        days,
        telem.project,
        telem.harness,
        excerpt,
        delegated,
        telem,
    ), False


@dataclass(slots=True)
class _FileMeta:
    """Per-conversation metadata for day indexes and export counts."""

    lane: str
    rel: str
    project: str
    harness: str
    delegated: bool
    excerpt: str
    days: dict[str, tuple[str, int]]


def _day_files(files: Sequence[_FileMeta], lane: str, machine: str, zone_name: str,
               ) -> dict[str, str]:
    """``days/<day>.md`` of ``lane``: the conversations active on each day."""
    by_day: dict[str, list[tuple[str, int, _FileMeta]]] = {}
    for item in files:
        if item.lane != lane:
            continue
        for day, (start, typed) in item.days.items():
            by_day.setdefault(day, []).append((start, typed, item))
    out: dict[str, str] = {}
    for day, rows in by_day.items():
        own = sorted((r for r in rows if not r[2].delegated), key=lambda r: (r[0], r[2].rel))
        other = sorted((r for r in rows if r[2].delegated), key=lambda r: (r[0], r[2].rel))
        per_source = Counter(r[2].harness for r in rows)
        lines = [
            f"# {day}", "",
            f"Machine: {machine}. Time zone: {zone_name}. Conversations active this day: "
            + ", ".join(f"{n} from {src}" for src, n in sorted(per_source.items())) + ".",
            "",
        ]
        for title, group in (("Conversations", own), ("Started by an agent", other)):
            if not group:
                continue
            lines += [f"## {title}", "", "| First turn | Project | Source | Typed turns | "
                      "Conversation |", "|---|---|---|---|---|"]
            for start, typed, item in group:
                link = "../" + item.rel.replace(" ", "%20")
                label = item.excerpt.replace("|", "\\|").replace("[", "(").replace("]", ")")
                lines.append(f"| {start} | {item.project} | {item.harness} | {typed} | "
                             f"[{label or 'conversation'}]({link}) |")
            lines.append("")
        out[f"days/{day}.md"] = "\n".join(lines)
    return out


# -- the output folders ------------------------------------------------------------------
def _discard(scratch: Path) -> bool:
    """Delete the copies made to read the stores. Snapshots are frozen read-only, so both
    folders and frozen files are made writable first (required on Windows). Returns whether
    nothing is left."""
    for folder, _dirs, files in os.walk(scratch):
        base = Path(folder)
        with contextlib.suppress(OSError):
            os.chmod(base, stat.S_IRWXU)
        for name in files:
            with contextlib.suppress(OSError):
                os.chmod(base / name, stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(scratch, ignore_errors=True)
    return not scratch.exists()


def _prune_digests(
    root: Path,
    wanted_digests: Mapping[str, bytes],
    *,
    changed: bool = False,
    keep_telemetry: bool = False,
    trusted: Container[str] = (),
) -> tuple[int, int]:
    """Remove every file below ``root`` not in ``wanted_digests`` (streaming SHA-256 check).

    ``trusted`` files are reused unchanged from the last run, whose Markdown stats this
    run verified: they are kept without being hashed again.
    """
    removed = unlinked_changed = 0
    if not root.is_dir():
        return 0, 0
    for folder, _dirs, names in os.walk(root, topdown=False):
        here = Path(folder)
        for name in names:
            path = here / name
            rel_posix = path.relative_to(root).as_posix()
            if here == root and name in _TELEMETRY_INTERNAL:
                if not keep_telemetry:
                    path.unlink(missing_ok=True)
                continue
            expected_sha = wanted_digests.get(rel_posix)
            if expected_sha is None:
                path.unlink()
                removed += 1
            elif changed and rel_posix not in trusted:
                try:
                    same = hashlib.sha256(path.read_bytes()).digest() == expected_sha
                except OSError:
                    same = False
                if not same:
                    path.unlink()
                    unlinked_changed += 1
        if here != root:
            with contextlib.suppress(OSError):
                here.rmdir()
    return removed, unlinked_changed


@dataclass(frozen=True, slots=True)
class _StagedFiles:
    """Streaming stand-in for ``wanted: dict[str, str]`` passed to :func:`_fill`."""

    stage_dir: Path
    digests: Mapping[str, bytes]


def _write_staged_md(stage_lane_dir: Path, rel: str, text: str) -> bytes:
    """Write ``text`` to ``stage_lane_dir / rel`` and return its 32-byte SHA-256 digest."""
    raw = text.encode("utf-8")
    target = stage_lane_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return hashlib.sha256(raw).digest()


def _prune(
    root: Path,
    wanted: Mapping[str, str],
    *,
    changed: bool = False,
    keep_telemetry: bool = False,
) -> tuple[int, int]:
    """Remove every file below ``root`` this run did not decide on, and empty folders.

    With ``changed`` a file whose text will change goes too (it is written again later),
    so that nothing stale is left if the run stops before it gets there. Returns
    ``(removed_for_good, unlinked_changed)`` for Markdown files.
    """
    removed = unlinked_changed = 0
    if not root.is_dir():
        return 0, 0
    for folder, _dirs, names in os.walk(root, topdown=False):
        here = Path(folder)
        for name in names:
            path = here / name
            rel_posix = path.relative_to(root).as_posix()
            if here == root and name in _TELEMETRY_INTERNAL:
                if not keep_telemetry:
                    path.unlink(missing_ok=True)
                continue
            text = wanted.get(rel_posix)
            if text is None:
                path.unlink()
                removed += 1
            elif changed and path.read_bytes() != text.encode("utf-8"):
                path.unlink()
                unlinked_changed += 1
        if here != root:
            with contextlib.suppress(OSError):
                here.rmdir()
    return removed, unlinked_changed


@contextlib.contextmanager
def run_lock(out_dir: Path, machine: str) -> Any:
    """One run at a time decides and writes a machine's folders below ``out_dir``."""
    path = out_dir / f".transcripts.{machine}.lock"
    handle = path.open("a+")
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            unsupported = {
                errno.EINVAL,
                getattr(errno, "ENOLCK", -1),
                getattr(errno, "EOPNOTSUPP", -1),
                getattr(errno, "ENOSYS", -1),
            }
            if exc.errno in unsupported:
                raise UsageError(
                    f"file locking is not supported on {out_dir}; choose a local filesystem path"
                ) from exc
            raise RetryableError(
                "another transcripts run is writing to this folder; try again when it "
                "has finished") from exc
        yield
    finally:
        handle.close()  # releases the lock


def _atomic_move_file(src: Path, dst: Path) -> None:
    """Move ``src`` to ``dst`` atomically, falling back to same-volume copy on EXDEV."""
    try:
        os.replace(src, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    part = dst.with_name(dst.name + ".part")
    try:
        shutil.copyfile(src, part)
        os.replace(part, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        src.unlink(missing_ok=True)


def _fill(root: Path, wanted: Mapping[str, str] | _StagedFiles) -> tuple[int, int]:
    """Write what differs from what is there. Returns ``(written, unchanged)``."""
    written = unchanged = 0
    if isinstance(wanted, _StagedFiles):
        for rel, expected_sha in wanted.digests.items():
            path = root / rel
            staged = wanted.stage_dir / rel
            try:
                same = (
                    path.is_file()
                    and hashlib.sha256(path.read_bytes()).digest() == expected_sha
                )
            except OSError:
                same = False
            if same:
                unchanged += 1
                with contextlib.suppress(OSError):
                    staged.unlink(missing_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_move_file(staged, path)
            written += 1
        return written, unchanged
    for rel, text in wanted.items():
        path = root / rel
        data = text.encode("utf-8")
        try:
            same = path.read_bytes() == data
        except OSError:
            same = False
        if same:
            unchanged += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        written += 1
    return written, unchanged


# -- reading the stores ------------------------------------------------------------------
_RECENT_NS = 2_000_000_000  # a file this recently modified may still be changing


class _CacheStale(Exception):
    """The cache no longer describes the sources (they changed under the run): go cold."""


@dataclass(slots=True)
class _Batch:
    """One normalization batch: chats of one store, in the order the planner decided."""

    store: StoreEntry
    rank: int
    members: list[int]  # positions in ``store.chats``
    payload: Any = None  # the raw chats read this run (list, spill file(s)) or ``None``
    partial: dict[int, Any] = field(default_factory=dict)  # some of them (position -> raw)
    key: str = ""  # cache key ("": no cache)
    convs: list[_Conv] = field(default_factory=list)
    clean: bool = False  # its normalization comes from the cache
    failed: bool = False


@dataclass(slots=True)
class _RunCache:
    """The incremental state of one run (``prior`` is empty in a cold run)."""

    cache: TranscriptCache
    prior: dict[str, StoreEntry]
    prior_batches: set[str]
    outputs: dict[tuple[str, str], tuple[str, bool, dict[str, Any]]]
    started_ns: int
    warm: bool = False
    stores: list[StoreEntry] = field(default_factory=list)
    batches: dict[str, list[dict[str, Any]] | None] = field(default_factory=dict)
    materialize: Callable[[set[str]], None] | None = None
    reread: int = 0  # chats read again only because a batch needed them
    stores_reused: int = 0
    members_read: int = 0
    batch_failed: bool = False
    unsettled_stores: set[str] = field(default_factory=set)


def _codex_history_workspaces(stores: Sequence[StoreEntry]) -> dict[str, str]:
    """Resolve thread history by exact session ID within one Codex profile.

    Never infer a workspace from a shared reply, parent, file name in prose or
    command directory. Conflicting or excluded evidence cannot supply a binding.
    """
    from aitopsy.pipeline.codex_binding import chat_kind
    from aitopsy.sources._util import local_workspace_path

    claims: dict[tuple[Path, str], dict[str | None, str | None]] = {}
    history: dict[str, tuple[Path, str]] = {}
    for store in stores:
        if store.adapter_id != "codex":
            continue
        profile = Path(store.path).parent
        for chat in store.chats:
            kind = chat_kind(chat.native_id, chat.locator)
            sid = chat.native_id.removeprefix("thread:") if kind == "index" else chat.native_id
            if not sid:
                continue
            key = (profile, sid)
            if kind == "history" and chat.readable:
                history[chat.conv_id] = key
            elif kind in ("rollout", "index") and chat.project_hint is not None:
                path = None if chat.refused else local_workspace_path(chat.project_hint)
                identity = normalize_workspace_path(path) if path else None
                claims.setdefault(key, {}).setdefault(identity, path if identity else None)
    return {cid: path for cid, key in history.items()
            if (paths := claims.get(key)) and len(paths) == 1
            and (path := next(iter(paths.values())))}


def _batch_key(store: StoreEntry, members: Sequence[int], backstop: BackstopTracker,
               bindings: Mapping[str, str]) -> str:
    """Digest of everything normalizing a batch reads: its raw chats in order, whether
    the exclusions refuse each, and the backstop class of their user blocks."""
    rows = []
    for pos in members:
        f = store.chats[pos]
        rows.append([f.conv_id, f.digest, f.refused, backstop.signature_of(f.blocks),
                     bindings.get(f.conv_id)])
    blob = json.dumps([store.store_id, rows], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _canon(value: Any) -> Any:
    """``value`` as plain JSON data that does not depend on the process: sets and
    mappings in sorted order (``hash(str)`` is salted per process, so set iteration and
    pickled bytes differ between runs), dataclasses and enums tagged with their type."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, enum.Enum):
        return {"__enum__": [type(value).__name__, _canon(value.value)]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__dc__": type(value).__name__,
                "f": [[f.name, _canon(getattr(value, f.name))] for f in dataclasses.fields(value)]}
    if isinstance(value, Mapping):
        items = [[_canon(k), _canon(v)] for k, v in value.items()]
        return {"__map__": sorted(items, key=_canon_order)}
    if isinstance(value, (set, frozenset)):
        return {"__set__": sorted((_canon(v) for v in value), key=_canon_order)}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    return {"__repr__": f"{type(value).__name__}:{value!r}"}


def _canon_order(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _payload_key(payload: Any) -> str:
    """Digest of everything a conversation's file is built from (stable across runs)."""
    blob = json.dumps(_canon(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _convs_of_batch(
    batch: Any, raws: Sequence[RawConversation], aid: str, matcher: RestrictedMatcher,
    path_filter: PathFilter, refused: Iterable[str] | frozenset[str],
    known: dict[str, bool], ws_seen: dict[str, list[Any] | None], *,
    spill: Callable[[int], Path] | None = None, want_key: bool = False,
) -> list[_Conv]:
    """The conversations of one normalized batch and what decides their place.

    With ``spill`` each conversation's payload is pickled to ``spill(index)`` and only
    its facts stay in memory. With ``want_key`` each gets a ``conv_key``: the digest of
    that payload, which is everything its file is built from (a copy elsewhere in the
    batch changing does not change it, so its file is reused).
    """
    refused_ids = refused if isinstance(refused, (set, frozenset)) else set(refused)
    by_id = {r.conv_id: r for r in raws}
    occ_by_id = {o.occurrence_id: o for o in batch.occurrences}
    primaries = dict(getattr(batch, "primary", None) or {})
    out: list[_Conv] = []
    for c_i, conv in enumerate(batch.conversations):
        mine = [by_id[c] for c in dict.fromkeys((conv.conv_id, *conv.source_conv_ids))
                if c in by_id]
        workspaces = _workspaces(mine)
        models, missing = _models(mine)
        natives = [(aid, str(r.native_id)) for r in mine if r.native_id]
        # Slice occurrences & primary map strictly to this single conversation so
        # multi-conversation batches never amplify pickle/RAM size by N^2.
        conv_oids = {oid for ev in conv.events for oid in ev.occurrence_ids}
        conv_occ = {oid: occ_by_id[oid] for oid in conv_oids if oid in occ_by_id}
        conv_eids = {ev.event_id for ev in conv.events}
        conv_primaries = {eid: primaries[eid] for eid in conv_eids if eid in primaries}
        iso_facts = _isolation_facts(
            conv, workspaces, matcher, path_filter,
            refused=any(r.conv_id in refused_ids for r in mine), known=known, raws=mine,
        )
        marked_text = _marked(conv, mine)
        sp = None
        payload = (conv, mine, conv_primaries, conv_occ)
        if spill is not None:
            sp = spill(c_i)
            with sp.open("wb") as fh:
                pickle.dump(payload, fh, pickle.HIGHEST_PROTOCOL)
        out.append(_Conv(
            conv=None if sp is not None else conv,
            conv_id=conv.conv_id,
            spill_path=sp,
            workspaces=workspaces,
            keys=sorted({k for k in (conv.conv_id, conv.label.project_id or "",
                                     *conv.source_conv_ids, *(n for _s, n in natives)) if k}),
            natives=natives, models=models,
            no_model=missing and aid not in _HOSTED_ONLY_STORES,
            marked=_workspaces_marked(workspaces, known, ws_seen) or marked_text,
            isolated=_isolation_from_facts(iso_facts, workspaces, path_filter, matcher),
            copy_of=conv.duplicate.lineage_of if conv.duplicate is not None else None,
            fork_of=conv.lineage.of if conv.lineage is not None else None,
            replies=_replies(conv),
            raws=[] if sp is not None else mine,
            primaries={} if sp is not None else conv_primaries,
            occ_by_id={} if sp is not None else conv_occ,
            pre_sanitized=False,
            marked_text=marked_text,
            iso_facts=iso_facts,
            conv_key=_payload_key(payload) if want_key else "",
        ))
    return out


def _conv_facts(item: _Conv) -> dict[str, Any]:
    """What the cache keeps of a conversation decided from its batch alone."""
    return {
        "conv_id": item.conv_id, "workspaces": item.workspaces, "keys": item.keys,
        "natives": [list(n) for n in item.natives], "models": item.models,
        "no_model": item.no_model, "marked_text": item.marked_text,
        "iso": item.iso_facts, "copy_of": item.copy_of, "fork_of": item.fork_of,
        "replies": sorted(item.replies), "conv_key": item.conv_key,
    }


def _conv_from_facts(
    facts: Mapping[str, Any], matcher: RestrictedMatcher, path_filter: PathFilter,
    known: dict[str, bool],
    ws_seen: dict[str, list[Any] | None],
) -> _Conv:
    """A cached conversation, with today's markers and git checkouts applied."""
    workspaces = list(facts["workspaces"])
    iso_facts = list(facts["iso"])
    return _Conv(
        conv=None, conv_id=facts["conv_id"], workspaces=workspaces, keys=list(facts["keys"]),
        natives=[(str(a), str(n)) for a, n in facts["natives"]], models=list(facts["models"]),
        no_model=bool(facts["no_model"]),
        marked=_workspaces_marked(workspaces, known, ws_seen) or bool(facts["marked_text"]),
        isolated=_isolation_from_facts(iso_facts, workspaces, path_filter, matcher),
        copy_of=facts["copy_of"], fork_of=facts["fork_of"],
        replies=frozenset(facts["replies"]), marked_text=bool(facts["marked_text"]),
        iso_facts=iso_facts, conv_key=str(facts.get("conv_key") or ""),
    )


def _collect(
    config: AitopsyConfig,
    roots: Sequence[Path] | None,
    sources: Sequence[str],
    scratch: Path,
    summary: Summary,
    isolated: str,
    *,
    detail: str = "prose",
    workers: int = 1,
    ws_seen: dict[str, list[Any] | None] | None = None,
    run_cache: _RunCache | None = None,
    scan_ctx: _ScanContext | None = None,
) -> tuple[
    list[_Conv],
    list[tuple[tuple[str, str], tuple[str, str]]],
    list[tuple[tuple[str, str], str]],
    list[tuple[tuple[str, str], tuple[str, str]]],
]:
    """Read every admitted store once per distinct snapshot view.

    ``ws_seen`` collects the marker and git state each workspace had when its
    conversations were placed (``None`` for a workspace two workers saw differently).

    With ``run_cache`` a store whose signature did not change is not read at all, a
    store of member files reads only the members that changed, and a batch whose inputs
    did not change takes its conversations from the cache. Everything the cache stands in
    for is decided exactly as a full read would decide it: Pass 1 facts are replayed in
    the same order, batches are planned by the same :class:`BatchPlanner`, and a batch
    is reused only when its key (raw digests, refusals, backstop classes) is unchanged.
    """
    if ws_seen is None:
        ws_seen = {}
    from aitopsy.pipeline import links as plinks
    from aitopsy.pipeline.ingest import discovery_roots
    from aitopsy.sources import discover_all
    from aitopsy.transcripts_parallel import (
        RECOVERED,
        ChatFacts,
        bind_history,
        decode_chat,
        load_raws,
        plan_linked_batches,
        read_records,
    )

    if scan_ctx is not None:
        adapters = scan_ctx.adapters
        found = scan_ctx.found
        path_filter = scan_ctx.path_filter
        report = scan_ctx.report
    else:
        adapters = {k: v for k, v in discover_all().items() if k in sources}
        found = discovery_roots(config, roots)
        path_filter = configured_filter(found, config)  # what decides isolation, in any mode
    everything = PathFilter(include=path_filter.include, restricted=None,
                            anchors=path_filter.anchors)
    if scan_ctx is None:
        # In hidden mode the stores are found and read without the exclusions; a conversation
        # the exclusions would have changed in any way is isolated below.
        report = scan(found, adapters.values(), config=config,
                      path_filter=everything if isolated in ("hidden", "open") else None)
    matcher = matcher_for(config)
    if report.truncated or report.issues:
        summary.complete = False
        summary.issues.extend(f"discovery: {i.code}" for i in report.issues)
    ready = []
    for rank, cand in enumerate(report.candidates):
        if cand.status is StoreStatus.READY:
            ready.append((rank, cand, adapters[cand.adapter_id]))
        elif (
            cand.adapter_id == "antigravity"
            and cand.kind in ("protobuf_dir", "protobuf")
            and cand.status is StoreStatus.DETECTED_UNSUPPORTED
        ):
            summary.issues.append(
                "antigravity: protobuf store skipped (optional [protobuf] extra not installed)"
            )
        elif cand.status is not StoreStatus.EMPTY:
            summary.complete = False
            summary.issues.append(f"{cand.adapter_id}: store {cand.status.value}")

    has_filters = bool(path_filter.exclude or path_filter.restricted is not None)
    reading_filter = everything if isolated in ("hidden", "open") else None
    if reading_filter is not None:
        for adapter in adapters.values():
            adapter.set_path_filter(reading_filter)
    want_digest = run_cache is not None
    prior = run_cache.prior if run_cache is not None else {}
    started_ns = run_cache.started_ns if run_cache is not None else 0
    snap_seq = [0]

    def snapshot(cand: Any, adapter: Any, where: str, rels: Iterable[str] | None = None,
                 ) -> tuple[Any, Any] | None:
        snap_seq[0] += 1
        target = scratch / where / str(snap_seq[0])
        try:
            spec = dataclasses.replace(
                adapter.snapshot_spec(cand, str(target)), verify_quick_check=False,
            )
            if rels is None:
                snap = adapter.take_snapshot(spec)
                return snap, adapter.manifest(snap)
            snap = adapter.freeze_members(spec, rels)
            return snap, adapter.list_chats(snap)
        except (AitopsyError, OSError, ValueError) as exc:
            summary.complete = False
            summary.issues.append(f"{cand.adapter_id}: snapshot failed ({type(exc).__name__})")
            return None

    def opaque_diagnostics(cand: Any, unread: Sequence[str]) -> bool:
        # Undecodable blobs have no chat references in either snapshot. Filesystem
        # failures still leave the source unsettled.
        return (cand.adapter_id == "antigravity"
                and cand.kind in ("protobuf_dir", "protobuf")
                and all(": filesystem error (" not in str(u) for u in unread))

    def unsettled_metadata(store_id: str | None = None) -> None:
        # An empty link list or exclusion digest after a read failure is not a
        # source fact. Omit only that store from the saved source cache until a
        # healthy retry while preserving unrelated healthy stores.
        summary.complete = False
        if run_cache is not None and store_id:
            run_cache.unsettled_stores.add(store_id)

    def strict_for(cand: Any, adapter: Any, rels: Sequence[str] | None = None,
                   ) -> dict[str, str] | None:
        """What each chat reads as with the exclusions in force (``None``: as read).

        In hidden mode the stores are read without them, and a chat that reads
        differently is isolated. SQLite stores have no file-level exclusions inside the
        DB, so when the filter admits the DB itself (or there are no exclusions at all)
        the strict view is the full one and no second copy is made.
        """
        if isolated != "hidden":
            return None
        if not has_filters or (cand.kind == "sqlite" and path_filter.allows(cand.path)):
            return None
        digests: dict[str, str] = {}
        if not path_filter.allows(cand.path):
            return digests
        adapter.set_path_filter(path_filter)
        try:
            taken = snapshot(cand, adapter, "strict", rels)
            if taken is None:
                unsettled_metadata(cand.store_id)
                return digests
            snap, listing = taken
            refs, unread = (listing.chats, listing.unreadable) if rels is None else listing
            if unread and not opaque_diagnostics(cand, unread):
                unsettled_metadata(cand.store_id)
                summary.issues.append(f"{cand.adapter_id}: incomplete strict snapshot")
            if hasattr(adapter, "open_snapshot_cache"):
                adapter.open_snapshot_cache(snap)
            for ref in refs:
                if str(ref.native_id).startswith("history:"):
                    continue
                observed = read_records(adapter, snap, ref, config)
                if observed is None:
                    unsettled_metadata(cand.store_id)
                    summary.issues.append(f"{cand.adapter_id}: strict chat read failed")
                else:
                    digests[str(ref.native_id)] = digest_records(observed[0], ref)
        finally:
            if hasattr(adapter, "close_snapshot_cache"):
                adapter.close_snapshot_cache()
            adapter.set_path_filter(everything)  # hidden mode reads without exclusions
            if (scratch / "strict").exists():
                _discard(scratch / "strict")
        return digests

    # Pass 1: read each store once (one store at a time, cutting peak /tmp disk), decode
    # every needed chat once, and plan its batches; raws stay in RAM up to _IN_MEM_BUDGET
    # (128 MB) before spilling to _raw_spill/.
    _IN_MEM_BUDGET = 128 * 1024 * 1024
    backstop = BackstopTracker()
    links: list[tuple[tuple[str, str], tuple[str, str]]] = []
    wrapper_links: list[tuple[tuple[str, str], str]] = []
    copy_links: list[tuple[tuple[str, str], tuple[str, str]]] = []
    batches: list[_Batch] = []
    stores: list[StoreEntry] = []
    ram_bytes = 0
    use_spill = False
    raw_spill_dir = scratch / "_raw_spill"
    spill_seq = [0]

    def _ensure_raw_spill() -> None:
        nonlocal use_spill
        if use_spill:
            return
        use_spill = True
        raw_spill_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(raw_spill_dir, 0o700)
        for b in batches:
            if isinstance(b.payload, list) and b.payload:
                b.payload = _spill_list(b.payload)

    def _spill_list(raws: list[RawConversation]) -> Path:
        spill_seq[0] += 1
        sp = raw_spill_dir / f"g{spill_seq[0]}.pkl"
        with sp.open("wb") as fh:
            pickle.dump(raws, fh, pickle.HIGHEST_PROTOCOL)
        return sp

    def _payload_of(raws: list[Any]) -> Any:
        """A batch payload: per-chat spill files stay files; RAM raws obey the budget."""
        nonlocal ram_bytes
        if raws and all(isinstance(r, Path) for r in raws):
            return tuple(raws)
        if any(isinstance(r, Path) for r in raws):  # mixed: load the spilled ones
            raws = [load_raws(r)[0] if isinstance(r, Path) else r for r in raws]
        ram_bytes += sum(sum(len(t.text) for t in r.turns) + 2048 for r in raws)
        if not use_spill and ram_bytes > _IN_MEM_BUDGET:
            _ensure_raw_spill()
        return _spill_list(raws) if use_spill else raws

    def _drop_payload(payload: Any) -> None:
        if isinstance(payload, Path):
            with contextlib.suppress(OSError):
                payload.unlink(missing_ok=True)
        elif isinstance(payload, tuple):
            for p in payload:
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)

    def _decode_all(rank: int, cand: Any, adapter: Any, snap: Any,
                    todo: list[tuple[int, Any, str]], strict_map: dict[str, str] | None,
                    ) -> dict[int, tuple[ChatFacts, Any]]:
        """Decode ``(position, ref, member)`` in parallel chunks (raws spilled per chat)."""
        from concurrent.futures import ProcessPoolExecutor

        from aitopsy import transcripts_parallel as tpar

        if hasattr(adapter, "close_snapshot_cache"):
            adapter.close_snapshot_cache()
        _ensure_raw_spill()
        refs = [ref for _p, ref, _m in todo]
        chunk_sz = max(16, min(128, len(refs) // (workers * 3) or 16))
        chunks = [(c_i, refs[pos : pos + chunk_sz])
                  for c_i, pos in enumerate(range(0, len(refs), chunk_sz))]
        with ProcessPoolExecutor(
            max_workers=min(workers, len(chunks)),
            mp_context=tpar.mp_context(),
            initializer=tpar._init_pass1_worker,
            initargs=(cand.adapter_id, snap, cand, rank, config, isolated, detail,
                      has_filters, strict_map, raw_spill_dir, want_digest),
        ) as pool:
            results = sorted(pool.map(tpar._pass1_decode_chunk, chunks), key=lambda r: r[0])
        flat = [item for _c, items in results for item in items]
        out: dict[int, tuple[ChatFacts, Any]] = {}
        for (pos, _ref, member), (facts, spill) in zip(todo, flat, strict=True):
            facts.member = member
            out[pos] = (facts, spill)
        return out

    def _store_sig(cand: Any, adapter: Any) -> list[Any] | None:
        sig = scan_ctx.sig_by_store.get(cand.store_id) if scan_ctx is not None else None
        if sig is None:
            sig = _fast_store_sig(cand.path, cand.kind, admit=adapter.member_filter(cand.path))
        newest = 0 if sig is None else (sig[3] if sig[0] == "dir" else max(sig[2], sig[4]))
        if sig is None or started_ns - int(newest or 0) < _RECENT_NS:
            return None  # still changing: never trusted by the next run
        return sig

    def member_links(adapter: Any, snap: Any, rel: str, store_id: str) -> list[list[str]]:
        try:
            found_links = adapter.member_links(snap, rel)
            return [[str(e.get("src_native_id")), str(e.get("dst_native_id")), str(e.get("kind"))]
                    for e in found_links if isinstance(e, Mapping)]
        except (AitopsyError, OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            unsettled_metadata(store_id)
            summary.issues.append(f"{adapter.adapter_id}: links could not be read")
            return []

    def read_store(rank: int, cand: Any, adapter: Any) -> StoreEntry | None:
        """Pass 1 of one store; its chats' facts in manifest order and its batches."""
        aid = cand.adapter_id
        old = prior.get(cand.store_id)
        if old is not None and (old.adapter_id, old.path, old.kind) != (aid, cand.path,
                                                                       cand.kind):
            old = None
        member_mode = run_cache is not None and adapter.supports_member_mode(cand)
        # A Codex rollout comes entirely from its own member. Apply the strict
        # walk's path checks to that frozen member, not the digest of a second
        # live snapshot: an intervening append is not a source exclusion.
        check_rollout = aid == "codex" and cand.kind == "dir" and isolated == "hidden"
        admit = path_filter.member_admitter(cand.path) if check_rollout else None
        store_allowed = not check_rollout or path_filter.allows(cand.path)
        entry = StoreEntry(cand.store_id, aid, cand.path, cand.kind,
                           "member" if member_mode else "whole", None)
        snap: Any = None
        todo: list[tuple[int, Any, str]] = []  # (position, ref, member) to decode
        plan: list[tuple[Any, ChatFacts | None, str]] = []  # (ref, cached facts, member)
        edges: list[list[str]] = []
        index_hints: dict[str, str] = {}
        plan_fps: dict[int, str] = {}
        member_unread = False
        grouped_members = False
        cur_by_group: dict[str, list[str]] = {}
        if not member_mode:
            sig = _store_sig(cand, adapter) if run_cache is not None else None
            if old is not None and old.mode == "whole" and old.sig is not None \
                    and old.sig == sig:
                old.dirty = False
                if run_cache is not None:
                    run_cache.stores_reused += 1
                return old  # unchanged: nothing is read
            entry.sig = sig
            strict_map = None if check_rollout else strict_for(cand, adapter)
            taken = snapshot(cand, adapter, "all")
            if taken is None:
                return None
            snap, manifest = taken
            if aid == "codex" and cand.kind == "sqlite":
                # Even a titleless row can identify a history thread. Inspect all
                # index rows so two conflicting paths never become a first-row win.
                for sid, cwd, _origin in adapter.thread_facts(snap):
                    if cwd:
                        cwd = _plain_drive_path(cwd)
                        key = f"thread:{sid}"
                        if index_hints.setdefault(key, cwd) != cwd:
                            index_hints[key] = ""
            unread = manifest.unreadable
            if unread:
                if opaque_diagnostics(cand, unread):
                    entry.opaque += len(unread)
                    entry.notes.append(
                        f"antigravity: {len(unread)} opaque/diagnostic protobuf blob(s) skipped"
                    )
                else:
                    entry.sig = None
                    summary.unreadable += len(unread)
                    summary.complete = False
                    summary.issues.append(f"{aid}: {len(unread)} unreadable chat(s)")
            if hasattr(adapter, "open_snapshot_cache"):
                adapter.open_snapshot_cache(snap)
            holder = type("_Issues", (), {"issues": []})()
            for src, dst, lkind in plinks.collect_links(adapter, snap, holder):
                edges.append([src, dst, lkind])
            if holder.issues:
                entry.sig = None
                unsettled_metadata(cand.store_id)
                summary.issues.append(f"{aid}: links could not be read")
            sql_fps: dict[str, str] | None = None
            old_by_id: dict[tuple[str, str], tuple[ChatFacts, str]] = {}
            if run_cache is not None and cand.kind == "sqlite":
                sql_fps = adapter.sqlite_chat_fingerprints(snap)
                if (sql_fps is not None and old is not None and old.mode == "whole"
                        and old.chat_fps and strict_map is None and not index_hints):
                    old_by_id = {
                        (f.native_id, f.locator): (f, old.chat_fps.get(pos, ""))
                        for pos, f in enumerate(old.chats)
                    }
            for ref in manifest.chats:
                if str(ref.native_id).startswith("history:"):
                    entry.prompt_logs += 1  # a log of prompts, not a conversation
                    continue
                fp = sql_fps.get(str(ref.native_id), "") if sql_fps is not None else ""
                if fp:
                    plan_fps[len(plan)] = fp
                hit = old_by_id.get((str(ref.native_id), str(ref.locator)))
                if (fp and hit is not None and hit[1] == fp
                        and hit[0].state != "unreadable" and not hit[0].refused):
                    plan.append((ref, hit[0], ""))
                    retained_snaps.setdefault(cand.store_id, (snap, manifest))
                else:
                    plan.append((ref, None, ""))
        else:
            mstats = scan_ctx.member_stats.get(cand.store_id) if scan_ctx is not None else None
            if mstats is not None:
                listing = [(rel, path) for rel, path, _st in mstats]
                stats = {rel: st for rel, _path, st in mstats}
            else:
                try:
                    listing = adapter.list_members(cand.path)
                    stats = {rel: os.stat(path) for rel, path in listing}
                except OSError as exc:
                    summary.complete = False
                    summary.issues.append(f"{aid}: snapshot failed ({type(exc).__name__})")
                    return None
            old_members = old.members if old is not None and old.mode == "member" else {}
            cached = {(f.member, f.native_id): f for f in old.chats} \
                if old is not None and old.mode == "member" else {}
            grouped_members = any(adapter.member_group(rel) is not None for rel, _p in listing)
            if grouped_members:
                def _grp(rel: str) -> str:
                    return adapter.member_group(rel) or rel

                old_by_group: dict[str, set[str]] = {}
                for orel in old_members:
                    old_by_group.setdefault(_grp(orel), set()).add(orel)
                for rel, _p in listing:
                    cur_by_group.setdefault(_grp(rel), []).append(rel)
                dirty_groups = {
                    g for g, grels in cur_by_group.items()
                    if set(grels) != old_by_group.get(g) or any(
                        (m := old_members.get(r)) is None or not _member_matches(m, stats[r])
                        for r in grels
                    )
                }
                changed = [rel for rel, _p in listing if _grp(rel) in dirty_groups]
            else:
                dirty_groups = set()
                changed = [rel for rel, _p in listing
                           if (m := old_members.get(rel)) is None
                           or not _member_matches(m, stats[rel])]
            fresh_refs: dict[str, list[Any]] = {}
            strict_map: dict[str, str] | None = None
            if changed:
                strict_map = None if check_rollout else strict_for(cand, adapter, changed)
                taken = snapshot(cand, adapter, "all", changed)
                if taken is None:
                    return None
                snap, (refs, unread) = taken
                if unread:
                    member_unread = True
                    summary.unreadable += len(unread)
                    summary.complete = False
                    summary.issues.append(f"{aid}: {len(unread)} unreadable chat(s)")
                for ref in refs:
                    fresh_refs.setdefault(str(ref.locator), []).append(ref)
                if hasattr(adapter, "open_snapshot_cache"):
                    adapter.open_snapshot_cache(snap)
                if run_cache is not None:
                    run_cache.members_read += len(dirty_groups) if grouped_members else len(changed)
            changed_set = set(changed)
            entry.dirty = bool(changed) or len(listing) != len(old_members)
            unique: dict[str, tuple[Any, str]] = {}
            if grouped_members:
                path_by_rel = {rel: _p for rel, _p in listing}
                for g, grels in sorted(cur_by_group.items()):
                    if g in dirty_groups:
                        member_refs = fresh_refs.get(g, [])
                        for pos_r, rel in enumerate(grels):
                            st_rel = stats[rel]
                            steady = _steady(path_by_rel[rel], st_rel)
                            recent = started_ns - st_rel.st_mtime_ns < _RECENT_NS
                            settled = steady and not recent and not member_unread
                            entry.members[rel] = MemberEntry(
                                rel, st_rel.st_size if settled else -1,
                                st_rel.st_mtime_ns,
                                [[str(r.native_id), str(r.locator), r.title, r.project_hint]
                                 for r in member_refs] if pos_r == 0 else [],
                                identity=_file_identity(st_rel),
                            )
                    else:
                        member_refs = []
                        for rel in grels:
                            entry.members[rel] = old_members[rel]
                            member_refs.extend(
                                NativeChatRef(store_id=cand.store_id, snapshot_id="", native_id=n,
                                              locator=loc, title=title, project_hint=hint)
                                for n, loc, title, hint in old_members[rel].refs
                            )
                    for ref in member_refs:
                        unique.setdefault(str(ref.native_id), (ref, g))
            else:
                for rel, _p in listing:
                    st_rel = stats[rel]
                    if rel in changed_set:
                        member_refs = fresh_refs.get(rel, [])
                        steady = _steady(_p, st_rel)
                        recent = started_ns - st_rel.st_mtime_ns < _RECENT_NS
                        settled = steady and not recent and not member_unread
                        entry.members[rel] = MemberEntry(
                            rel, st_rel.st_size if settled else -1,
                            st_rel.st_mtime_ns,
                            [[str(r.native_id), str(r.locator), r.title, r.project_hint]
                             for r in member_refs],
                            member_links(adapter, snap, rel, cand.store_id),
                            identity=_file_identity(st_rel),
                        )
                    else:
                        entry.members[rel] = old_members[rel]
                        member_refs = [
                            NativeChatRef(store_id=cand.store_id, snapshot_id="", native_id=n,
                                          locator=loc, title=title, project_hint=hint)
                            for n, loc, title, hint in old_members[rel].refs
                        ]
                    for ref in member_refs:
                        native = str(ref.native_id)
                        prev = unique.get(native)
                        # Match CodexAdapter.list_chats: a placeholder loses to a real rollout.
                        if prev is None or (
                            aid == "codex" and not stats[prev[1]].st_size and st_rel.st_size
                        ):
                            unique[native] = (ref, rel)
                    edges.extend(entry.members[rel].links)
            for ref, rel in sorted(unique.values(), key=lambda rr: adapter.manifest_order(rr[0])):
                if str(ref.native_id).startswith("history:"):
                    entry.prompt_logs += 1
                elif rel in (dirty_groups if grouped_members else changed_set):
                    plan.append((ref, None, rel))
                elif (facts := cached.get((rel, str(ref.native_id)))) is not None:
                    plan.append((ref, facts, rel))
                else:
                    raise _CacheStale  # a chat the last run never read (a copy it shadowed)
        entry.links = edges
        for src, dst, lkind in edges:
            links.append(((aid, src), (aid, dst)))
            if lkind in _COPY_LINK_KINDS:
                copy_links.append(((aid, src), (aid, dst)))
            if lkind == "wrapper":
                wrapper_links.append(((aid, src), dst))

        todo = [(pos, ref, member) for pos, (ref, facts, member) in enumerate(plan)
                if facts is None]
        decoded: dict[int, tuple[ChatFacts, Any]] = {}
        if workers > 1 and len(todo) >= 48:
            decoded = _decode_all(rank, cand, adapter, snap, todo, strict_map)
        open_raws: dict[int, Any] = {}
        readable_items: list[tuple[int, ChatFacts]] = []
        store_ram_bytes = 0

        def close(grp: list[int]) -> None:
            if all(p in open_raws for p in grp):
                batches.append(_Batch(entry, rank, grp, _payload_of(
                    [open_raws.pop(p) for p in grp])))
            else:  # the cache stands for the others: kept in case the batch is redone
                batches.append(_Batch(entry, rank, grp, partial={
                    p: open_raws.pop(p) for p in grp if p in open_raws}))

        for pos, (ref, facts, member) in enumerate(plan):
            raw: Any = None
            if facts is None:
                if pos in decoded:
                    facts, raw = decoded.pop(pos)
                else:
                    facts, raw = decode_chat(
                        adapter, aid, snap, cand, rank, ref, config, isolated=isolated,
                        detail=detail, has_filters=has_filters, strict_digests=strict_map,
                        want_digest=want_digest, member=member,
                    )
            if facts.native_id in index_hints:
                facts.project_hint = index_hints[facts.native_id]
            if check_rollout:
                parts = facts.locator.split("/")
                facts.refused = not store_allowed or (
                    admit is not None and any(
                        not admit("/".join(parts[:n])) for n in range(1, len(parts) + 1)
                    )
                )
            if pos in plan_fps and facts.state != "unreadable":
                entry.chat_fps[pos] = plan_fps[pos]
            entry.chats.append(facts)
            if facts.state == "unreadable":
                if entry.mode == "member":
                    bad_rels = (cur_by_group.get(facts.member, []) if grouped_members
                                else [facts.member])
                    for bad_rel in bad_rels:
                        if bad_rel in entry.members:
                            entry.members[bad_rel].size = -1
                else:
                    entry.sig = None
                if facts.gap_candidate:
                    summary.codex_gap_candidates.append(facts.gap_candidate)
                summary.unreadable += 1
                summary.complete = False
                summary.issues.append(f"{aid}: unreadable chat record")
                continue
            if not facts.readable:
                continue
            if raw is not None:
                if not isinstance(raw, Path):
                    if use_spill:
                        raw = _spill_list([raw])
                    else:
                        store_ram_bytes += facts.rbytes
                        if ram_bytes + store_ram_bytes > _IN_MEM_BUDGET:
                            _ensure_raw_spill()
                            for open_pos, open_raw in list(open_raws.items()):
                                if not isinstance(open_raw, Path):
                                    open_raws[open_pos] = _spill_list([open_raw])
                            raw = _spill_list([raw])
                open_raws[pos] = raw
            readable_items.append((pos, facts))
        for grp in plan_linked_batches(readable_items, edges):
            close(grp)
        return entry

    def materialize_raws(entry: StoreEntry, rank: int, positions: Sequence[int],
                         ) -> dict[int, RawConversation]:
        """Read again chats the cache stands for (a batch of them must be normalized)."""
        if not positions:
            return {}
        cand = next(c for _r, c, _a in ready if c.store_id == entry.store_id)
        adapter = adapters[entry.adapter_id]
        want = {pos: entry.chats[pos] for pos in positions}
        if entry.mode == "member":
            want_members = {f.member for f in want.values()}
            if any(adapter.member_group(r) is not None for r in entry.members):
                rels = sorted(
                    r for r in entry.members if (adapter.member_group(r) or r) in want_members
                )
            else:
                rels = sorted(want_members)
        else:
            rels = None
        retained = retained_snaps.get(entry.store_id) if entry.mode == "whole" else None
        if retained is not None:
            snap, listing = retained
        else:
            taken = snapshot(cand, adapter, "again", rels)
            if taken is None:
                raise _CacheStale
            snap, listing = taken
        refs = listing.chats if rels is None else listing[0]
        by_key = {(str(r.locator) if rels is not None else "", str(r.native_id)): r
                  for r in refs}
        out: dict[int, RawConversation] = {}
        if hasattr(adapter, "open_snapshot_cache"):
            adapter.open_snapshot_cache(snap)
        try:
            for pos, f in want.items():
                ref = by_key.get((f.member, f.native_id))
                if ref is None:
                    raise _CacheStale
                facts, raw = decode_chat(
                    adapter, entry.adapter_id, snap, cand, rank, ref, config,
                    isolated=isolated, detail=detail, has_filters=has_filters,
                    strict_digests=None, want_digest=True, member=f.member,
                )
                if raw is None or facts.digest != f.digest:
                    raise _CacheStale  # the source moved since this run's Pass 1
                out[pos] = raw
        finally:
            if hasattr(adapter, "close_snapshot_cache"):
                adapter.close_snapshot_cache()
            if (scratch / "again").exists():
                _discard(scratch / "again")
        if run_cache is not None:
            run_cache.reread += len(out)
        return out

    known: dict[str, bool] = {}  # paths of tool calls already checked in this run
    retained_snaps: dict[str, tuple[Any, Any]] = {}
    try:
        for rank, cand, adapter in ready:
            try:
                entry = read_store(rank, cand, adapter)
            finally:
                if hasattr(adapter, "close_snapshot_cache"):
                    adapter.close_snapshot_cache()
                if (scratch / "all").exists():
                    if not retained_snaps:
                        _discard(scratch / "all")
                    else:
                        keep_paths = [Path(s.path).resolve() for s, _m in retained_snaps.values()]
                        for child in (scratch / "all").iterdir():
                            c_res = child.resolve()
                            if not any(kp.is_relative_to(c_res) for kp in keep_paths):
                                _discard(child)
            if entry is None:
                continue
            stores.append(entry)
            summary.stores += 1
            summary.prompt_logs += entry.prompt_logs
            summary.opaque_skipped += entry.opaque
            summary.issues.extend(entry.notes)
            if entry.mode == "whole" and not entry.dirty:  # reused whole: links still count
                for src, dst, lkind in entry.links:
                    links.append(((entry.adapter_id, src), (entry.adapter_id, dst)))
                    if lkind in _COPY_LINK_KINDS:
                        copy_links.append(((entry.adapter_id, src), (entry.adapter_id, dst)))
                    if lkind == "wrapper":
                        wrapper_links.append(((entry.adapter_id, src), dst))
                readable_items = [(pos, f) for pos, f in enumerate(entry.chats) if f.readable]
                batches.extend(
                    _Batch(entry, rank, grp)
                    for grp in plan_linked_batches(readable_items, entry.links)
                )
            for f in entry.chats:
                if f.readable:
                    summary.read += 1
                    if f.state == RECOVERED:
                        summary.recovered_codex_gaps += 1
                elif f.state == "empty":
                    summary.empty += 1
        # Every chat observed in store and manifest order, as a full read observes them.
        for entry in stores:
            for f in entry.chats:
                if f.readable:
                    backstop.replay_observations(f.obs)
        injected, repeated = backstop.hashes(), backstop.repeated()
        refused = frozenset(f.conv_id for e in stores for f in e.chats if f.refused)
        bindings = _codex_history_workspaces(stores)
        summary.resolved_history_workspaces = len(bindings)

        # Which batches the cache stands for, and which must be read again to normalize.
        if run_cache is not None:
            for b in batches:
                b.key = _batch_key(b.store, b.members, backstop, bindings)
                b.clean = b.key in run_cache.prior_batches
        again: dict[str, list[_Batch]] = {}
        for b in batches:
            if b.clean:
                _drop_payload(b.payload)
                for raw_or_path in b.partial.values():
                    _drop_payload(raw_or_path)
                b.payload, b.partial = None, {}
            elif b.payload is None:
                again.setdefault(b.store.store_id, []).append(b)
        for group in again.values():
            entry, rank = group[0].store, group[0].rank
            raws = materialize_raws(entry, rank, [p for b in group for p in b.members
                                                  if p not in b.partial])
            for b in group:
                b.payload = _payload_of([b.partial[p] if p in b.partial else raws[p]
                                         for p in b.members])
                b.partial = {}

        # Pass 2: normalize every batch the cache does not stand for. Spill to
        # scratch/_spill ONLY when the corpus exceeded _IN_MEM_BUDGET or workers ran.
        spill_dir = scratch / "_spill"
        if use_spill:
            spill_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(spill_dir, 0o700)
        dirty = [b for b in batches if not b.clean]
        if workers > 1 and use_spill and len(dirty) >= 4:
            from concurrent.futures import ProcessPoolExecutor

            from aitopsy import transcripts_parallel as tpar

            p2_tasks: list[tuple[int, str, Any]] = []
            for idx, b in enumerate(dirty):
                if isinstance(b.payload, list):
                    b.payload = _spill_list(b.payload) if b.payload else None
                if b.payload is not None:
                    p2_tasks.append((idx, b.store.adapter_id, b.payload))
                b.payload = None
            roots_strs = [str(r) for r in roots] if roots is not None else None
            with ProcessPoolExecutor(
                max_workers=min(workers, max(1, len(p2_tasks))),
                mp_context=tpar.mp_context(),
                initializer=tpar._init_pass2_worker,
                initargs=(config, roots_strs, injected, repeated, refused, spill_dir,
                          want_digest, bindings),
            ) as pool:
                p2_results = sorted(pool.map(tpar._pass2_normalize_group, p2_tasks),
                                    key=lambda r: r[0])
            for idx, convs_chunk, err_msg, seen_chunk in p2_results:
                if err_msg:
                    dirty[idx].failed = True
                    if run_cache is not None:
                        run_cache.batch_failed = True
                    summary.complete = False
                    summary.issues.append(err_msg)
                for ws, seen_entry in seen_chunk.items():
                    if ws in ws_seen and ws_seen[ws] != seen_entry:
                        ws_seen[ws] = None  # two workers saw this workspace differently
                    else:
                        ws_seen.setdefault(ws, seen_entry)
                dirty[idx].convs = convs_chunk
        else:
            conv_seq = [0]

            def _spill_path(_c_i: int) -> Path:
                conv_seq[0] += 1
                return spill_dir / f"{conv_seq[0]}.pkl"

            for b in dirty:
                raws = bind_history(load_raws(b.payload), bindings) if b.payload is not None else []
                b.payload = None
                if not raws:
                    continue
                try:
                    nbatch = normalize_batch(
                        raws, injected_hashes=injected, repeated_hashes=repeated,
                        segment_turns=config.sources.segment_turns,
                        hosts=False, secrets=False, skip_secret_scan=True)
                except (AitopsyError, ValueError) as exc:
                    b.failed = True
                    if run_cache is not None:
                        run_cache.batch_failed = True
                    summary.complete = False
                    summary.issues.append(f"{b.store.adapter_id}: {type(exc).__name__} in a group")
                    continue
                b.convs = _convs_of_batch(
                    nbatch, raws, b.store.adapter_id, matcher, path_filter, refused, known,
                    ws_seen, spill=_spill_path if use_spill else None, want_key=want_digest,
                )
        out: list[_Conv] = []
        for b in batches:
            if b.clean:
                assert run_cache is not None
                facts_list = run_cache.cache.batch(b.key)
                if facts_list is None:
                    raise _CacheStale
                b.convs = [
                    _conv_from_facts(f, matcher, path_filter, known, ws_seen) for f in facts_list
                ]
            for item in b.convs:
                item.batch_key = b.key
            out.extend(b.convs)
            if (
                run_cache is not None
                and not b.failed
                and b.store.store_id not in run_cache.unsettled_stores
            ):
                run_cache.batches[b.key] = None if b.clean else [_conv_facts(i) for i in b.convs]
    finally:
        for b in batches:
            _drop_payload(b.payload)
            for raw_or_path in b.partial.values():
                _drop_payload(raw_or_path)
        retained_snaps.clear()
        for adapter in adapters.values():
            if hasattr(adapter, "close_snapshot_cache"):
                adapter.close_snapshot_cache()
    if run_cache is not None:
        run_cache.stores = stores
        by_key = {b.key: b for b in batches if b.clean}

        def materialize(keys: set[str]) -> None:
            """Normalize again the clean batches ``keys`` and attach their payloads."""
            groups: dict[str, list[_Batch]] = {}
            for key in keys:
                if key in by_key:
                    groups.setdefault(by_key[key].store.store_id, []).append(by_key[key])
            for group in groups.values():
                entry, rank = group[0].store, group[0].rank
                raws_by_pos = materialize_raws(entry, rank, [p for b in group for p in b.members])
                for b in group:
                    raws = bind_history([raws_by_pos[p] for p in b.members], bindings)
                    nbatch = normalize_batch(
                        raws, injected_hashes=injected, repeated_hashes=repeated,
                        segment_turns=config.sources.segment_turns,
                        hosts=False, secrets=False, skip_secret_scan=True)
                    fresh = {c.conv_id: c for c in _convs_of_batch(
                        nbatch, raws, entry.adapter_id, matcher, path_filter, refused, {}, {})}
                    if set(fresh) != {c.conv_id for c in b.convs}:
                        raise _CacheStale
                    for item in b.convs:
                        new = fresh[item.conv_id]
                        item.conv, item.raws = new.conv, new.raws
                        item.primaries, item.occ_by_id = new.primaries, new.occ_by_id

        run_cache.materialize = materialize
    if (scratch / "all").exists():
        _discard(scratch / "all")
    return out, links, wrapper_links, copy_links




def _machine_label_ok(cand: str) -> bool:
    if (
        not _SAFE_MACHINE_LABEL_RE.fullmatch(cand)
        or cand.isdigit()
        or _DASHED_IPV4_RE.fullmatch(cand)
        or _WIN_RESERVED.match(cand)
    ):
        return False
    try:
        san = sanitize(cand, hosts=True, secrets=True).text
        return san == cand and not residual_findings(cand, hosts=True, secrets=True)
    except PolicyBlockedError:
        return False


def resolve_machine_label(machine: str | None) -> str:
    """Validate an explicit ``machine`` label or derive a clean default from the hostname."""
    if machine is not None:
        raw_machine = machine.strip()
        if not _machine_label_ok(raw_machine):
            raise UsageError(
                "machine must be a plain portable label (letters, digits, _ or -; "
                "no paths, dots, IPs, FQDNs, secrets, or reserved device names)"
            )
        return raw_machine
    short_host = (socket.gethostname() or "").strip().split(".", 1)[0]
    cand_machine = re.sub(r"[^A-Za-z0-9_-]+", "-", short_host).strip("-_")[:48]
    return cand_machine if _machine_label_ok(cand_machine) else "machine"


def export_transcripts(
    config: AitopsyConfig, out_dir: Path, *, roots: Sequence[Path] | None = None,
    hide_list: Path | None = None, time_zone: str | None = None, machine: str | None = None,
    sources: Sequence[str] = SOURCES, isolated: str | None = None,
    unknown_workspace: str | None = None, tool_paths: str | None = None,
    unknown_model: str | None = None,
    detail: str | None = None, explain: bool = False, force: bool = False,
    cache_dir: Path | None = None, require_warm: bool = False,
) -> dict[str, Any]:
    """Write the conversations of ``sources`` below ``out_dir``, replacing what is there.

    With ``cache_dir`` the run keeps what it learned below ``cache_dir/transcripts/`` and
    the next run re-reads and rebuilds only what changed (see
    :mod:`aitopsy.transcripts_cache`); its output is the same as without it. With
    ``require_warm`` a run that could not use that cache (none yet, the rules or the code
    changed, the last run was incomplete) or that finds another run writing does nothing
    and returns ``{"skipped": "cold" | "busy", ...}``. Every result carries
    ``generations`` (the published ``open``/``hidden`` generation, ``None`` when empty).
    """
    from aitopsy.sources import discover_all

    tcfg = config.transcripts
    eff_isolated = isolated if isolated is not None else tcfg.isolated
    eff_unknown = (
        unknown_workspace
        if unknown_workspace is not None
        else (tcfg.unknown_workspace if tcfg.unknown_workspace is not None else eff_isolated)
    )
    eff_tools = (
        tool_paths
        if tool_paths is not None
        else (tcfg.tool_paths if tcfg.tool_paths is not None else eff_isolated)
    )
    eff_detail = detail if detail is not None else tcfg.detail
    eff_model = unknown_model if unknown_model is not None else tcfg.unknown_model
    if eff_model not in (None, "hidden", "open"):
        raise UsageError("unknown_model must be hidden or open")
    for label, val in (
        ("isolated", eff_isolated),
        ("unknown_workspace", eff_unknown),
        ("tool_paths", eff_tools),
    ):
        if val not in ISOLATED_MODES:
            raise UsageError(f"{label} must be one of {', '.join(ISOLATED_MODES)}")
    if eff_detail not in DETAIL_MODES:
        raise UsageError(f"detail must be one of {', '.join(DETAIL_MODES)}")
    policy = IsolationPolicy(
        isolated=eff_isolated,
        unknown_workspace=eff_unknown,
        tool_paths=eff_tools,
        unknown_model=eff_model,
    )
    if not sources:
        raise UsageError("at least one --source adapter must be specified")
    known_sources = set(discover_all())
    unknown_sources = sorted(set(sources) - known_sources)
    if unknown_sources:
        raise UsageError(
            f"unknown source adapter(s): {', '.join(unknown_sources)} "
            f"(available: {', '.join(sorted(known_sources))})"
        )
    machine = resolve_machine_label(machine)
    out_dir = out_dir.expanduser()
    zone, zone_name = zone_for(time_zone)
    if hide_list is not None:
        read_hide_list(hide_list, required=True)  # fail before anything is touched
    if require_warm and cache_dir is None:
        raise UsageError("require_warm needs a cache_dir")
    if require_warm and not cache_file(cache_dir, out_dir, machine).is_file():
        return _skipped("cold", out_dir, machine)  # never even takes the lock
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock(out_dir, machine)
        lock.__enter__()
    except RetryableError:
        if require_warm:
            return _skipped("busy", out_dir, machine)
        raise
    try:
        # Read under the lock: the rules a run applies are those in force when it writes.
        file_rules = (
            read_hide_list(hide_list, required=True)
            if hide_list is not None
            else read_hide_list(out_dir / HIDE_LIST_NAME)
        )
        rules = merge_hide_rules(file_rules, tcfg)
        return _export(
            config, out_dir, roots, rules, zone, zone_name, machine, sources, policy, eff_detail,
            explain=explain, force=force, time_zone_arg=time_zone, cache_dir=cache_dir,
            require_warm=require_warm,
        )
    finally:
        lock.__exit__(None, None, None)


def _skipped(reason: str, out_dir: Path, machine: str) -> dict[str, Any]:
    """What a ``require_warm`` run returns when it does nothing."""
    return {"skipped": reason, "complete": False, "out": str(out_dir), "machine": machine,
            "generations": {OPEN: None, HIDDEN: None}}


def _file_identity(st: os.stat_result) -> str:
    """Distinguish replacements and in-place rewrites even with restored mtime.

    POSIX ctime is a metadata change clock. On Windows it can be creation time,
    so include it alongside the file index and volume, never as the only key.
    """
    return f"{st.st_dev}:{st.st_ino}:{st.st_ctime_ns}"


def _member_matches(member: MemberEntry, st: os.stat_result) -> bool:
    return (member.size == st.st_size and member.mtime_ns == st.st_mtime_ns
            and member.identity == _file_identity(st))


def _steady(path: Path, before: os.stat_result) -> bool:
    try:
        after = os.stat(path)
    except OSError:
        return False
    return (before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
            and _file_identity(before) == _file_identity(after))


def _fast_store_sig(
    path_str: str, kind: str, *, admit: Callable[[str], bool] | None = None
) -> list[Any] | None:
    """Fast stat-only signature for a discovered store (SQLite+WAL or directory tree)."""
    p = Path(path_str)
    try:
        if kind == "sqlite" or p.is_file():
            st = p.stat()
            wal = p.with_name(p.name + "-wal")
            wst = wal.stat() if wal.exists() else None
            return [
                "file",
                st.st_size,
                st.st_mtime_ns,
                wst.st_size if wst else 0,
                wst.st_mtime_ns if wst else 0,
                _file_identity(st),
                _file_identity(wst) if wst else None,
            ]
        if p.is_dir():
            return _fast_dir_sig_and_members(path_str, admit=admit, patterns=None)[0]
    except OSError:
        return None
    return None


def _code_policy_sig() -> str:
    """Stat digest of every Python module under ``aitopsy`` so any rule/adapter edit busts cache."""
    pkg_root = Path(__file__).resolve().parent
    root_prefix = os.path.join(pkg_root, "")
    h = hashlib.sha256()
    rows: list[tuple[str, int, int]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(pkg_root):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            # Keep trailing separators so the package root yields an empty relative prefix.
            dir_prefix = os.path.join(dirpath, "")
            rel_prefix = dir_prefix.removeprefix(root_prefix).replace(os.sep, "/")
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                rel = rel_prefix + fn
                try:
                    st = os.stat(dir_prefix + fn)
                    rows.append((rel, st.st_size, st.st_mtime_ns))
                except OSError:
                    rows.append((rel, -1, -1))
    except OSError:
        return ""
    rows.sort()
    for rel, sz, mt in rows:
        h.update(f"{rel}:{sz}:{mt}\n".encode())
    return h.hexdigest()[:32]


def _lane_md_stats(root: Path) -> list[list[Any]] | None:
    """Sorted ``[rel_posix, size, mtime_ns]`` for every non-telemetry file below ``root``."""
    rows: list[list[Any]] = []
    stack = [(str(root), "")]
    try:
        while stack:
            folder, prefix = stack.pop()
            # Check queued directories just before opening them. Only an absent root is empty.
            try:
                directory = os.lstat(folder)
            except FileNotFoundError:
                return None if prefix else []
            if not stat.S_ISDIR(directory.st_mode) or getattr(directory, "st_reparse_tag", 0):
                return None
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((entry.path, prefix + entry.name + "/"))
                        continue
                    st = os.lstat(entry.path)
                    if not stat.S_ISREG(st.st_mode) or not st.st_mode & 0o444:
                        return None
                    if not prefix and entry.name in _TELEMETRY_INTERNAL:
                        continue
                    rows.append([prefix + entry.name, st.st_size, st.st_mtime_ns])
    except OSError:
        return None
    rows.sort(key=lambda r: r[0])
    return rows


def _workspace_policy_state(workspaces: Iterable[str]) -> dict[str, list[Any]]:
    """Snapshot marker + git identity for observed workspaces so policy changes bust fast-path."""
    cache: dict[str, bool] = {}
    return {ws: _workspace_state_entry(ws, cache) for ws in sorted(set(workspaces))}


@dataclass(slots=True)
class _ScanContext:
    """Reusable single-pass discovery and stat snapshot shared by fast-path and Pass 1."""

    adapters: dict[str, Any]
    found: Any
    path_filter: PathFilter
    report: Any
    sig_by_store: dict[str, list[Any]]
    member_stats: dict[str, list[tuple[str, Path, os.stat_result]]]


def _fast_dir_sig_and_members(
    path_str: str,
    *,
    admit: Callable[[str], bool] | None,
    patterns: Sequence[str] | None,
) -> tuple[list[Any] | None, list[tuple[str, Path, os.stat_result]] | None]:
    """Compute dir fast-path sig and optionally collect matching member stats in one walk."""
    from aitopsy.snapshot.jsonl_freeze import rel_matches

    p = Path(path_str)
    if not p.is_dir():
        return None, None
    entries: list[tuple[str, int, int, str]] = []
    count = 0
    total_size = 0
    max_mtime = 0
    members: list[tuple[str, Path, os.stat_result]] | None = [] if patterns is not None else None
    stack: list[tuple[str, str]] = [(str(p), "")]
    try:
        while stack:
            dirpath, prefix = stack.pop()
            with os.scandir(dirpath) as it:
                for entry in it:
                    rel = prefix + entry.name
                    if admit is not None and not admit(rel):
                        continue
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((entry.path, rel + "/"))
                    elif entry.is_file(follow_symlinks=False):
                        fst = entry.stat(follow_symlinks=False)
                        count += 1
                        total_size += fst.st_size
                        entries.append((rel, fst.st_size, fst.st_mtime_ns, _file_identity(fst)))
                        if fst.st_mtime_ns > max_mtime:
                            max_mtime = fst.st_mtime_ns
                        if members is not None and rel_matches(rel, patterns):
                            members.append((rel, Path(entry.path), fst))
    except OSError:
        return None, None
    if members is not None:
        members.sort(key=lambda t: t[0])
    entries.sort()
    digest = hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
    return ["dir", count, total_size, max_mtime, digest], members


def _scan_mirror_state(
    config: AitopsyConfig,
    roots: Sequence[Path] | None,
    rules: HideRules,
    zone_name: str,
    machine: str,
    sources: Sequence[str],
    policy: IsolationPolicy,
    detail: str,
    *,
    collect_members: bool = False,
) -> tuple[str, list[dict[str, Any]] | None, _ScanContext]:
    """Discover stores once, compute fast-path fingerprint, and retain reusable stats."""
    from aitopsy.pipeline.ingest import discovery_roots
    from aitopsy.sources import discover_all

    adapters = {k: v for k, v in discover_all().items() if k in sources}
    found = discovery_roots(config, roots)
    path_filter = configured_filter(found, config)
    everything = PathFilter(
        include=path_filter.include, restricted=None, anchors=path_filter.anchors
    )
    report = scan(
        found,
        adapters.values(),
        config=config,
        path_filter=everything if policy.isolated in ("hidden", "open") else None,
    )
    sig_by_store: dict[str, list[Any]] = {}
    member_stats: dict[str, list[tuple[str, Path, os.stat_result]]] = {}
    ctx = _ScanContext(adapters, found, path_filter, report, sig_by_store, member_stats)
    if report.truncated or report.issues:
        return "", None, ctx
    store_sigs: list[dict[str, Any]] = []
    incomplete = False
    for cand in report.candidates:
        if cand.status is StoreStatus.EMPTY:
            continue
        if (
            cand.adapter_id == "antigravity"
            and cand.kind in ("protobuf_dir", "protobuf")
            and cand.status is StoreStatus.DETECTED_UNSUPPORTED
        ):
            continue
        if cand.status is not StoreStatus.READY:
            incomplete = True
            continue
        ad_obj = adapters.get(cand.adapter_id)
        admit = ad_obj.member_filter(cand.path) if ad_obj is not None else None
        want_members = (
            collect_members and ad_obj is not None
            and cand.kind != "sqlite" and ad_obj.supports_member_mode(cand)
        )
        if want_members:
            sig, mstats = _fast_dir_sig_and_members(
                cand.path, admit=admit, patterns=ad_obj.freeze_patterns
            )
            if mstats is not None:
                member_stats[cand.store_id] = mstats
        else:
            sig = _fast_store_sig(cand.path, cand.kind, admit=admit)
        if sig is None:
            incomplete = True
            continue
        sig_by_store[cand.store_id] = sig
        store_sigs.append({
            "adapter_id": cand.adapter_id,
            "path": cand.path,
            "kind": cand.kind,
            "sig": sig,
        })
    if incomplete:
        return "", None, ctx
    store_sigs.sort(key=lambda s: (s["adapter_id"], s["path"]))
    cfg = _rules_blob(config, path_filter, rules, zone_name, machine, sources, policy, detail)
    cfg_blob = json.dumps({**cfg, "stores": store_sigs}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(cfg_blob).hexdigest(), store_sigs, ctx


def _fast_mirror_fingerprint(
    config: AitopsyConfig,
    roots: Sequence[Path] | None,
    rules: HideRules,
    zone_name: str,
    machine: str,
    sources: Sequence[str],
    policy: IsolationPolicy,
    detail: str,
) -> tuple[str, list[dict[str, Any]] | None]:
    """Compute a deterministic config + store-stat fingerprint for incremental fast-path."""
    fp, sigs, _ctx = _scan_mirror_state(
        config, roots, rules, zone_name, machine, sources, policy, detail
    )
    return fp, sigs


def _rules_blob(
    config: AitopsyConfig, path_filter: PathFilter, rules: HideRules, zone_name: str,
    machine: str, sources: Sequence[str], policy: IsolationPolicy, detail: str,
) -> dict[str, Any]:
    """Everything a run's decisions depend on besides the stores themselves."""
    return {
        "v": 2,
        "version": __version__,
        "code_sig": _code_policy_sig(),
        "machine": machine,
        "zone": zone_name,
        "detail": detail,
        "sources": sorted(sources),
        "isolated": policy.isolated,
        "unknown_workspace": policy.unknown_workspace,
        "unknown_model": policy.unknown_model,
        "recover_codex_gaps": sorted(config.transcripts.recover_codex_gaps),
        "tool_paths": policy.tool_paths,
        "rules_patterns": list(rules.patterns),
        "rules_models": list(rules.models),
        "rules_sources": list(rules.sources),
        "include": list(path_filter.include),
        "exclude": list(config.sources.exclude),
        "restricted_terms": list(config.privacy.restricted_terms),
        "param_hosts": config.privacy.parameterize_hosts,
        "param_secrets": config.privacy.parameterize_secrets,
        "disabled_rules": sorted(config.privacy.disabled_rules),
        "scrub_hidden": config.transcripts.scrub_hidden,
        "segment_turns": config.sources.segment_turns,
    }


def _rules_fingerprint(
    config: AitopsyConfig, roots: Sequence[Path] | None, rules: HideRules, zone_name: str,
    machine: str, sources: Sequence[str], policy: IsolationPolicy, detail: str,
) -> str:
    """:func:`_rules_blob` digest, plus what the transcripts cache itself depends on.

    Cheap (no store is scanned): ``hook mirror --require-warm`` decides on it.
    """
    from aitopsy.pipeline.incremental import NORMALIZE_VERSION
    from aitopsy.pipeline.ingest import discovery_roots
    from aitopsy.transcripts_cache import CACHE_VERSION

    path_filter = configured_filter(discovery_roots(config, roots), config)
    blob = _rules_blob(config, path_filter, rules, zone_name, machine, sources, policy, detail)
    blob.update(cache=CACHE_VERSION, normalize=NORMALIZE_VERSION,
                roots=[str(r) for r in roots] if roots is not None else None)
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode("utf-8")).hexdigest()


def _try_fast_mirror_hit(
    out_dir: Path,
    machine: str,
    fingerprint: str,
    *,
    detail: str,
    zone_name: str,
    payload: Any = None,
    from_cache: bool = False,
) -> dict[str, Any] | None:
    """Return cached summary immediately when every store, policy state & output file matches.

    The signature is ``payload`` (``from_cache``: kept in the transcripts cache) or the
    legacy ``.transcripts-sig.<machine>.json`` of the output folder.
    """
    if not fingerprint:
        return None
    if from_cache:
        cached = payload
    else:
        sig_path = out_dir / f".transcripts-sig.{machine}.json"
        if not sig_path.is_file() or sig_path.is_symlink():
            return None
        try:
            cached = json.loads(sig_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    if not isinstance(cached, dict) or cached.get("fingerprint") != fingerprint:
        return None
    ws_state = cached.get("workspace_state")
    if not isinstance(ws_state, dict):
        return None
    if _workspace_policy_state(ws_state.keys()) != ws_state:
        return None
    open_root, hidden_root = out_dir / OPEN / machine, out_dir / HIDDEN / machine
    gen_open = cached.get("gen_open")
    gen_hidden = cached.get("gen_hidden")
    if cached.get("open_count", 0) > 0:
        if not isinstance(gen_open, str) or not generation_is_current(
            open_root, gen_open, lane=OPEN, machine=machine, detail=detail, zone_name=zone_name
        ):
            return None
    elif open_root.exists():
        return None
    if cached.get("hidden_count", 0) > 0:
        if not isinstance(gen_hidden, str) or not generation_is_current(
            hidden_root, gen_hidden, lane=HIDDEN, machine=machine, detail=detail,
            zone_name=zone_name,
        ):
            return None
    elif hidden_root.exists():
        return None
    cached_open_md = cached.get("open_md_stats")
    cached_hidden_md = cached.get("hidden_md_stats")
    if not isinstance(cached_open_md, list) or not isinstance(cached_hidden_md, list):
        return None
    if _lane_md_stats(open_root) != cached_open_md:
        return None
    if _lane_md_stats(hidden_root) != cached_hidden_md:
        return None
    res = cached.get("result")
    if not isinstance(res, dict):
        return None
    out = dict(res)
    out["written"] = {OPEN: 0, HIDDEN: 0}
    out["removed"] = 0
    out["unchanged"] = int(cached.get("total_files", 0))
    out["fast_path"] = True
    out["generations"] = {
        OPEN: gen_open if cached.get("open_count", 0) > 0 else None,
        HIDDEN: gen_hidden if cached.get("hidden_count", 0) > 0 else None,
    }
    return out


@dataclass(slots=True)
class _BuildEnv:
    """What every file of one run is built with."""

    zone: tzinfo
    zone_name: str
    machine: str
    detail: str
    rules: HideRules
    policy: IsolationPolicy
    scrub_hidden: bool
    hidden_hosts: bool
    hidden_secrets: bool
    disabled_rules: tuple[str, ...]


@dataclass(slots=True)
class _BuildSink:
    """Where built (or reused) files go, and what the run counts about them."""

    stage_md: dict[str, Path]
    writers: dict[str, Any]
    explain: bool = False
    md_digests: dict[str, dict[str, bytes]] = field(
        default_factory=lambda: {OPEN: {}, HIDDEN: {}})
    file_metas: list[_FileMeta] = field(default_factory=list)
    duplicates: int = 0
    empty: int = 0
    undated: int = 0
    excluded: Counter[str] = field(default_factory=Counter)
    hidden: Counter[str] = field(default_factory=Counter)
    explain_rows: dict[str, list[dict[str, str]]] = field(
        default_factory=lambda: {OPEN: [], HIDDEN: [], "not_written": []})
    records: list[tuple[str, str, str, dict[str, Any]]] | None = None  # to cache
    emitted: set[tuple[str, str]] = field(default_factory=set)
    reused: dict[str, set[str]] = field(default_factory=lambda: {OPEN: set(), HIDDEN: set()})
    built: int = 0


def _attempt(
    item: _Conv, variant: str, env: _BuildEnv, sink: _BuildSink,
    lookup: Callable[[_Conv, str], dict[str, Any] | None] | None,
    hydrate: Callable[[_Conv], None],
) -> dict[str, Any]:
    """The file of ``item`` in ``variant`` (``open``, ``hidden`` or ``mask``: hidden after
    a copy failed open masking): ``{"kind": "empty" | "mask" | "file", ...}``.

    A record ``lookup`` finds was built by an earlier run from the same inputs; otherwise
    the file is built now (the record then holds it under ``"_built"``).
    """
    if lookup is not None:
        found = lookup(item, variant)
        if found is not None:
            if sink.records is not None:
                sink.records.append((item.conv_id, variant, item.conv_key, found))
            return found
    hydrate(item)
    if variant == "mask":
        built, _ = _build(
            item, HIDDEN, env.zone, env.zone_name, env.machine, detail=env.detail,
            scrub_hidden=False, hidden_hosts=False, hidden_secrets=False,
            disabled_rules=env.disabled_rules,
        )
        mask_err = False
    else:
        built, mask_err = _build(
            item, variant, env.zone, env.zone_name, env.machine, detail=env.detail,
            scrub_hidden=env.scrub_hidden, hidden_hosts=env.hidden_hosts,
            hidden_secrets=env.hidden_secrets, disabled_rules=env.disabled_rules,
        )
    sink.built += 1
    if mask_err:
        rec: dict[str, Any] = {"kind": "mask"}
    elif built is None:
        rec = {"kind": "empty"}
    else:
        rec = {"kind": "file", "_built": built}
    if sink.records is not None and item.conv_key:
        sink.records.append((item.conv_id, variant, item.conv_key, rec))
    return rec


def _emit(item: _Conv, variant: str, rec: dict[str, Any], why: str, sink: _BuildSink) -> None:
    """Stage one file (or take it unchanged from the mirror) and account for it."""
    built: _File | None = rec.pop("_built", None)
    if built is not None:
        lane, rel = built.lane, built.rel
        sink.md_digests[lane][rel] = _write_staged_md(sink.stage_md[lane], rel, built.text)
        sink.writers[lane].add(built.telemetry)
        cid = built.telemetry.conv_id
        rec.update(
            lane=lane, rel=rel, cid=cid, md=sink.md_digests[lane][rel].hex(),
            item=sink.writers[lane].item_digests[cid], events=len(built.telemetry.events),
            project=built.project, harness=built.harness, delegated=built.delegated,
            excerpt=built.excerpt, days={d: list(v) for d, v in built.days.items()},
        )
        days: Mapping[str, tuple[str, int]] = built.days
    else:
        lane, rel = rec["lane"], rec["rel"]
        sink.md_digests[lane][rel] = bytes.fromhex(rec["md"])
        sink.writers[lane].keep(rec["cid"], rel, rec["item"], int(rec["events"]))
        sink.reused[lane].add(rel)
        days = {d: (str(v[0]), int(v[1])) for d, v in rec["days"].items()}
    if lane == HIDDEN:
        sink.hidden[why] += 1
    if sink.explain and len(sink.explain_rows[lane]) < 50:
        sink.explain_rows[lane].append({
            "conv_id": rec["cid"], "reason": why if lane == HIDDEN else "open",
            "harness": rec["harness"],
        })
    if not days:
        sink.undated += 1
    sink.file_metas.append(_FileMeta(
        lane=lane, rel=rel, project=rec["project"], harness=rec["harness"],
        delegated=bool(rec["delegated"]), excerpt=rec["excerpt"], days=dict(days),
    ))
    sink.emitted.add((item.conv_id, variant))


def _build_group(
    items: Sequence[_Conv], env: _BuildEnv, sink: _BuildSink, *,
    lookup: Callable[[_Conv, str], dict[str, Any] | None] | None,
    hydrate: Callable[[_Conv], None], release: Callable[[_Conv], None],
) -> None:
    """Build one copy group: a copy whose ``open/`` masking fails sends every open copy
    of the group to ``hidden/`` (``masking``), built again without hidden scrubbing."""
    tentative: list[tuple[_Conv, str, str, dict[str, Any]]] = []
    mask_failed = False
    for item in items:
        if item.copy_of is not None:
            sink.duplicates += 1
            release(item)
            continue
        lane, why = place(item, env.rules, env.policy)
        if lane is None:
            sink.excluded[why] += 1
            if sink.explain and len(sink.explain_rows["not_written"]) < 50:
                sink.explain_rows["not_written"].append({
                    "conv_id": item.conv_id or (item.conv.conv_id if item.conv else ""),
                    "reason": why or "open",
                    "harness": item.natives[0][0] if item.natives else "unknown",
                })
            release(item)
            continue
        rec = _attempt(item, lane, env, sink, lookup, hydrate)
        if rec["kind"] == "mask":
            item.mask_failed = True
            mask_failed = True
            tentative.append((item, lane, why, rec))
        elif rec["kind"] == "empty":
            sink.empty += 1
            release(item)
        else:
            tentative.append((item, lane, why, rec))
    for item, lane, why, rec in tentative:
        variant = lane
        if lane == OPEN and (mask_failed or item.mask_failed):
            rec = _attempt(item, "mask", env, sink, lookup, hydrate)
            if rec["kind"] != "file":
                sink.empty += 1
                release(item)
                continue
            variant, why = "mask", H_MASK
        _emit(item, variant, rec, why, sink)
        release(item)


def _export(config: AitopsyConfig, out_dir: Path, roots: Sequence[Path] | None,
            rules: HideRules, zone: tzinfo, zone_name: str, machine: str,
            sources: Sequence[str], policy: IsolationPolicy,
            detail: str = "prose", *, explain: bool = False,
            force: bool = False, time_zone_arg: str | None = None,
            cache_dir: Path | None = None, require_warm: bool = False) -> dict[str, Any]:
    from aitopsy.telemetry_incremental import SeedMismatchError

    git_identity.cache_clear()  # a checkout may have moved since an earlier run here
    sig_ok = (
        sanitize is _DEFAULT_SANITIZE
        and _telem_mod.sanitize is _telem_mod._DEFAULT_SANITIZE
    )
    cache: TranscriptCache | None = None
    rules_fp = ""
    if cache_dir is not None and sig_ok:
        rules_fp = _rules_fingerprint(config, roots, rules, zone_name, machine, sources, policy,
                                      detail)
        cache = _open_cache(cache_file(cache_dir, out_dir, machine))
    warm = cache is not None and cache.is_warm(rules_fp)
    if require_warm and not warm:
        if cache is not None:
            cache.close()
        return _skipped("cold", out_dir, machine)
    try:
        fast_fp = ""
        scan_ctx: _ScanContext | None = None
        if sig_ok:
            fast_fp, _, scan_ctx = _scan_mirror_state(
                config, roots, rules, zone_name, machine, sources, policy, detail,
                collect_members=cache is not None,
            )
            if not explain and not force:
                fast_hit = _try_fast_mirror_hit(
                    out_dir, machine, fast_fp, detail=detail, zone_name=zone_name,
                    payload=cache.json_meta("fast_sig") if warm and cache is not None else None,
                    from_cache=cache is not None,
                )
                if fast_hit is not None:
                    return fast_hit
        if cache is None:
            return _export_run(
                config, out_dir, roots, rules, zone, zone_name, machine, sources, policy,
                detail, explain=explain, time_zone_arg=time_zone_arg, sig_ok=sig_ok,
                fast_fp=fast_fp, run_cache=None, rules_fp=rules_fp, scan_ctx=scan_ctx,
            )
        prior: tuple[Any, ...] = ({}, set(), {})
        prior_warm = False
        if warm and not force and _prior_lanes_intact(
                cache, out_dir, machine, detail=detail, zone_name=zone_name):
            try:
                prior = (cache.load_stores(), cache.batch_keys(), cache.load_outputs())
                prior_warm = bool(prior[0])
            except (sqlite3.Error, ValueError, KeyError, TypeError, struct.error):
                prior = ({}, set(), {})
                prior_warm = False
        elif (not warm and not force and not require_warm
              and cache.has_warm_sources(rules_fp)):
            try:
                outputs = (
                    cache.load_outputs()
                    if _prior_lanes_intact(
                        cache, out_dir, machine, detail=detail, zone_name=zone_name
                    )
                    else {}
                )
                prior = (cache.load_stores(), cache.batch_keys(), outputs)
            except (sqlite3.Error, ValueError, KeyError, TypeError, struct.error):
                prior = ({}, set(), {})
        if require_warm and not prior_warm:
            return _skipped("cold", out_dir, machine)  # the mirror moved: no full run here
        cache.invalidate()  # until this run completes, the mirror may disagree with it
        with contextlib.suppress(OSError):  # the signature now lives in the cache
            (out_dir / f".transcripts-sig.{machine}.json").unlink(missing_ok=True)
        for attempt in range(2):
            run_cache = _RunCache(cache, *prior, time.time_ns(), warm=prior_warm)
            try:
                return _export_run(
                    config, out_dir, roots, rules, zone, zone_name, machine, sources, policy,
                    detail, explain=explain, time_zone_arg=time_zone_arg, sig_ok=sig_ok,
                    fast_fp=fast_fp, run_cache=run_cache, rules_fp=rules_fp,
                    scan_ctx=scan_ctx if attempt == 0 else None,
                )
            except _CacheStale:
                # A source moved while it was being read: the mirror is untouched. Try
                # once more, then decide everything again from the stores.
                if attempt == 0 and prior[0]:
                    continue
                if require_warm:
                    cache.revalidate()
                    return _skipped("busy", out_dir, machine)
            except SeedMismatchError:
                if require_warm:
                    return _skipped("cold", out_dir, machine)
            break
        return _export_run(
            config, out_dir, roots, rules, zone, zone_name, machine, sources, policy,
            detail, explain=explain, time_zone_arg=time_zone_arg, sig_ok=sig_ok,
            fast_fp=fast_fp, run_cache=_RunCache(cache, {}, set(), {}, time.time_ns()),
            rules_fp=rules_fp, scan_ctx=None,
        )
    finally:
        if cache is not None:
            cache.close()


def _open_cache(path: Path) -> TranscriptCache | None:
    """The transcripts cache at ``path``; an unreadable one is replaced by a new one."""
    for _ in range(2):
        try:
            cache = TranscriptCache(path)
            cache.meta()
            return cache
        except sqlite3.DatabaseError:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        except (OSError, sqlite3.Error):
            return None
    return None


def _prior_lanes_intact(cache: TranscriptCache, out_dir: Path, machine: str, *,
                        detail: str, zone_name: str) -> bool:
    """The mirror still holds exactly what the cached run published (else go cold)."""
    meta = cache.meta()
    stats = cache.json_meta("md_stats")
    if not isinstance(stats, dict):
        return False
    for lane in (OPEN, HIDDEN):
        root = out_dir / lane / machine
        gen = meta.get(f"gen_{lane}") or ""
        if gen:
            if not generation_is_current(root, gen, lane=lane, machine=machine, detail=detail,
                                         zone_name=zone_name):
                return False
        elif (root / TELEMETRY_DB_NAME).exists() or (root / TELEMETRY_MANIFEST_NAME).exists():
            return False
        if _lane_md_stats(root) != stats.get(lane):
            return False
    return True


def _export_run(config: AitopsyConfig, out_dir: Path, roots: Sequence[Path] | None,
                rules: HideRules, zone: tzinfo, zone_name: str, machine: str,
                sources: Sequence[str], policy: IsolationPolicy, detail: str, *,
                explain: bool, time_zone_arg: str | None, sig_ok: bool, fast_fp: str,
                run_cache: _RunCache | None, rules_fp: str,
                scan_ctx: _ScanContext | None = None) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    from aitopsy import transcripts_parallel as tpar
    from aitopsy.telemetry_incremental import SeededTelemetryWriter

    eff_workers = (
        tpar.resolve_workers(getattr(config.transcripts, "workers", 0))
        if sig_ok
        else 1
    )
    disabled_rules = tuple(sorted(set(getattr(config.privacy, "disabled_rules", ()) or ())))
    scrub_hidden = bool(getattr(config.transcripts, "scrub_hidden", True))
    hidden_hosts = bool(config.privacy.parameterize_hosts)
    hidden_secrets = bool(config.privacy.parameterize_secrets)
    env = _BuildEnv(zone, zone_name, machine, detail, rules, policy, scrub_hidden,
                    hidden_hosts, hidden_secrets, disabled_rules)
    open_root, hidden_root = out_dir / OPEN / machine, out_dir / HIDDEN / machine
    seeded = {
        lane: run_cache is not None and bool(run_cache.outputs)
        and bool(run_cache.cache.meta().get(f"gen_{lane}"))
        for lane in (OPEN, HIDDEN)
    }

    summary = Summary()
    scratch = Path(tempfile.mkdtemp(prefix="aitopsy-transcripts-"))
    discarded = False
    stage_dir: Path | None = None
    writers: dict[str, StreamingTelemetryWriter] = {}
    observed_workspaces: set[str] = set()
    placed_state: dict[str, list[Any] | None] = {}  # what placement saw, per workspace
    sink: _BuildSink | None = None
    try:
        convs, links, wrapper_links, copy_links = _collect(
            config, roots, sources, scratch, summary, policy.isolated,
            detail=detail, workers=eff_workers, ws_seen=placed_state, run_cache=run_cache,
            scan_ctx=scan_ctx,
        )
        private_src_set = frozenset(s.lower() for s in rules.sources)
        for item in convs:
            observed_workspaces.update(item.workspaces)
            item.listed = _listed(item, rules)
            item.source_private = bool(
                private_src_set and any(src.lower() in private_src_set for src, _ in item.natives)
            )
        # A listed session hides its sub-agents even when it can no longer be read itself.
        named = {key for pair in links for key in pair
                 if any(fnmatch.fnmatchcase(key[1], p) for p in rules.patterns)}
        related = {key for pair in links if named.intersection(pair) for key in pair}
        for item in convs:
            item.listed = item.listed or bool(related.intersection(item.natives))
        copy_groups = _spread(convs, links, wrapper_links, copy_links, policy)

        # Group conversations by copy_group so H_MASK propagates within each group while
        # streaming every built Markdown file + telemetry row directly to disk (O(1) RAM).
        group_by_idx: dict[int, list[int]] = {}
        for group in copy_groups:
            sorted_grp = sorted(group)
            for i in sorted_grp:
                group_by_idx[i] = sorted_grp

        # Sweep any stale staging folders left behind by a previous crashed/SIGKILLed run
        stage_prefix = f".telemetry-stage-{machine}-"
        for entry in list(out_dir.iterdir()):
            if entry.name.startswith(stage_prefix) and entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=stage_prefix, dir=out_dir))
        stage_md = {OPEN: stage_dir / "md" / OPEN, HIDDEN: stage_dir / "md" / HIDDEN}
        parallel_stage = eff_workers > 1 and sqlite3.threadsafety == 3
        for lane, lane_root in ((OPEN, open_root), (HIDDEN, hidden_root)):
            stage_db = stage_dir / f"{lane}-{TELEMETRY_DB_NAME}"
            threaded_finalize = parallel_stage and lane == HIDDEN
            writers[lane] = (
                SeededTelemetryWriter(stage_db, seed_db=lane_root / TELEMETRY_DB_NAME,
                                      lane=lane, machine=machine, detail=detail,
                                      zone_name=zone_name, threaded_finalize=threaded_finalize)
                if seeded[lane]
                else StreamingTelemetryWriter(stage_db, lane=lane, machine=machine,
                                              detail=detail, zone_name=zone_name,
                                              threaded_finalize=threaded_finalize)
            )
        sink = _BuildSink(stage_md, writers, explain=explain,
                          records=[] if run_cache is not None else None)
        convs_opt: list[_Conv | None] = list(convs)
        convs.clear()
        visited: set[int] = set()

        def _hydrate(it: _Conv) -> None:
            if it.conv is None and it.spill_path is not None:
                with it.spill_path.open("rb") as fh:
                    it.conv, it.raws, it.primaries, it.occ_by_id = pickle.load(fh)
            if it.conv is None:
                raise _CacheStale  # a cached conversation that was never materialized

        def _release(it: _Conv) -> None:
            if it.spill_path is not None:
                with contextlib.suppress(OSError):
                    it.spill_path.unlink(missing_ok=True)
                it.spill_path = None
            it.conv = None
            it.raws = []
            it.primaries = {}
            it.occ_by_id = {}

        ordered_groups: list[list[int]] = []
        for idx in range(len(convs_opt)):
            if idx in visited:
                continue
            grp_indices = group_by_idx.get(idx, [idx])
            for g_i in grp_indices:
                visited.add(g_i)
            ordered_groups.append(grp_indices)

        lookup: Callable[[_Conv, str], dict[str, Any] | None] | None = None
        if run_cache is not None and run_cache.outputs:
            outputs = run_cache.outputs

            def lookup(item: _Conv, variant: str) -> dict[str, Any] | None:
                hit = outputs.get((item.conv_id, variant))
                if hit is None or not item.conv_key or hit[0] != item.conv_key:
                    return None
                _key, published, rec = hit
                if rec.get("kind") == "file" and not (published and seeded[rec.get("lane")]):
                    return None
                return dict(rec)

            # Every conversation whose file must be built, and every open copy that may
            # have to be built again for ``hidden/``, is normalized again first (once).
            needed: set[str] = set()
            for grp_indices in ordered_groups:
                maybe_fail = False
                open_items: list[_Conv] = []
                for g_i in grp_indices:
                    item = convs_opt[g_i]
                    assert item is not None
                    if item.copy_of is not None:
                        continue
                    lane, _why = place(item, rules, policy)
                    if lane is None:
                        continue
                    hit = lookup(item, lane)
                    if hit is None and item.conv is None and item.spill_path is None:
                        needed.add(item.batch_key)
                    if lane == OPEN:
                        open_items.append(item)
                        maybe_fail = maybe_fail or hit is None or hit["kind"] == "mask"
                if maybe_fail:
                    for item in open_items:
                        if lookup(item, "mask") is None and item.conv is None \
                                and item.spill_path is None:
                            needed.add(item.batch_key)
            if needed:
                assert run_cache.materialize is not None
                run_cache.materialize(needed)
        elif run_cache is not None and run_cache.materialize is not None:
            needed = {
                it.batch_key for grp in ordered_groups for g_i in grp
                if (it := convs_opt[g_i]) is not None
                and it.conv is None and it.spill_path is None and it.batch_key
            }
            if needed:
                run_cache.materialize(needed)

        can_p3_parallel = (
            lookup is None
            and eff_workers > 1
            and len(ordered_groups) >= 16
            and all(
                convs_opt[g_i] is not None and convs_opt[g_i].spill_path is not None
                for grp in ordered_groups
                for g_i in grp
            )
        )
        if can_p3_parallel:
            shard_dir = stage_dir / "shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            n_batches = min(len(ordered_groups), eff_workers * 2)
            batches: list[tuple[int, list[list[_Conv]]]] = [
                (b_i, []) for b_i in range(n_batches)
            ]
            for g_pos, grp_indices in enumerate(ordered_groups):
                grp_items = [convs_opt[g_i] for g_i in grp_indices]
                for g_i in grp_indices:
                    convs_opt[g_i] = None
                batches[g_pos % n_batches][1].append(
                    [it for it in grp_items if it is not None]
                )
            batches = [(b_i, grps) for b_i, grps in batches if grps]
            with ProcessPoolExecutor(
                max_workers=min(eff_workers, len(batches)),
                mp_context=tpar.mp_context(),
                initializer=tpar._init_pass3_worker,
                initargs=(
                    time_zone_arg, zone_name, machine, detail, rules, policy,
                    stage_md[OPEN], stage_md[HIDDEN], shard_dir, True, True, scrub_hidden,
                    hidden_hosts, hidden_secrets, disabled_rules, explain,
                    sink.records is not None,
                ),
            ) as pool:
                p3_results = list(pool.map(tpar._pass3_build_batch, batches))
            p3_results.sort(key=lambda r: r["batch_id"])
            for res_b in p3_results:
                sink.duplicates += res_b["duplicates"]
                sink.empty += res_b["empty"]
                sink.undated += res_b["undated"]
                sink.excluded.update(res_b["excluded"])
                sink.hidden.update(res_b["hidden"])
                sink.md_digests[OPEN].update(res_b["md_digests"][OPEN])
                sink.md_digests[HIDDEN].update(res_b["md_digests"][HIDDEN])
                sink.file_metas.extend(res_b["file_metas"])
                sink.built += res_b["built"]
                sink.emitted.update(res_b["emitted"])
                if sink.records is not None:
                    sink.records.extend(res_b["records"])
                if explain:
                    for bkt in (OPEN, HIDDEN, "not_written"):
                        for row in res_b["explain_rows"][bkt]:
                            if len(sink.explain_rows[bkt]) < 50:
                                sink.explain_rows[bkt].append(row)
                for lane_key, shard_key in ((OPEN, "open_shard"), (HIDDEN, "hidden_shard")):
                    sinfo = res_b[shard_key]
                    if sinfo is not None:
                        s_path, s_digs, s_rels, s_convs, s_evs = sinfo
                        writers[lane_key].merge_shard(s_path, s_digs, s_rels, s_convs, s_evs)
                        with contextlib.suppress(OSError):
                            s_path.unlink(missing_ok=True)
        else:
            for grp_indices in ordered_groups:
                grp_items = [convs_opt[g_i] for g_i in grp_indices]
                for g_i in grp_indices:
                    convs_opt[g_i] = None
                _build_group([it for it in grp_items if it is not None], env, sink,
                             lookup=lookup, hydrate=_hydrate, release=_release)

        summary.duplicates += sink.duplicates
        summary.empty += sink.empty
        summary.undated += sink.undated
        summary.excluded.update(sink.excluded)
        summary.hidden.update(sink.hidden)
        md_digests, file_metas, explain_rows = sink.md_digests, sink.file_metas, sink.explain_rows
        reused = sink.reused
        days = 0
        for lane in (OPEN, HIDDEN):
            day_files = _day_files(file_metas, lane, machine, zone_name)
            for rel, text in day_files.items():
                md_digests[lane][rel] = _write_staged_md(stage_md[lane], rel, text)
            days += len(day_files) if lane == OPEN else 0

        frozen = not summary.complete
        gen_open, md_dig_open = compute_generation_digest_from_digests(
            lane=OPEN, machine=machine, detail=detail, zone_name=zone_name,
            md_digests=md_digests[OPEN], item_digests=writers[OPEN].item_digests,
        )
        gen_hidden, md_dig_hidden = compute_generation_digest_from_digests(
            lane=HIDDEN, machine=machine, detail=detail, zone_name=zone_name,
            md_digests=md_digests[HIDDEN], item_digests=writers[HIDDEN].item_digests,
        )
        open_current = (
            (not frozen)
            and writers[OPEN].conversations_count > 0
            and generation_is_current(
                open_root, gen_open, lane=OPEN, machine=machine, detail=detail, zone_name=zone_name
            )
        )
        hidden_current = writers[HIDDEN].conversations_count > 0 and generation_is_current(
            hidden_root, gen_hidden, lane=HIDDEN, machine=machine, detail=detail,
            zone_name=zone_name,
        )

        # Stage both databases before the mirror is touched: a seeded writer reads the
        # published database it reuses rows from, and a failure leaves the mirror as is.
        staged_open: tuple[Path, str, int] | None = None
        staged_hidden: tuple[Path, str, int] | None = None
        stage_open = not frozen and writers[OPEN].conversations_count > 0 and not open_current
        stage_hidden = writers[HIDDEN].conversations_count > 0 and not hidden_current
        if parallel_stage and stage_open and stage_hidden:
            # One owner per connection. The context joins hidden even if open fails.
            with ThreadPoolExecutor(max_workers=1) as executor:
                hidden_future = executor.submit(writers[HIDDEN].finalize, gen_hidden)
                staged_open = writers[OPEN].finalize(gen_open)
                staged_hidden = hidden_future.result()
        else:
            if stage_open:
                staged_open = writers[OPEN].finalize(gen_open)
            else:
                writers[OPEN].abort()
            if stage_hidden:
                staged_hidden = writers[HIDDEN].finalize(gen_hidden)
            else:
                writers[HIDDEN].abort()

        # First remove every withdrawn, outdated, or unsafe file/DB from open/ BEFORE publishing.
        if frozen:
            removed_open, changed_open = _prune_digests(
                open_root, md_digests[OPEN], changed=True, keep_telemetry=True,
                trusted=reused[OPEN],
            )
            open_safe = (
                removed_open == 0
                and changed_open == 0
                and frozen_open_db_is_safe_from_digests(
                    open_root,
                    machine=machine,
                    detail=detail,
                    zone_name=zone_name,
                    md_digests=md_digests[OPEN],
                    item_digests=writers[OPEN].digest_pairs(),
                )
            )
            if not open_safe:
                invalidate_lane_telemetry(open_root)
        else:
            open_safe = False
            if not open_current:
                invalidate_lane_telemetry(open_root)
            removed_open, _ = _prune_digests(
                open_root, md_digests[OPEN], changed=True, keep_telemetry=open_current,
                trusted=reused[OPEN],
            )
        if open_root.is_dir() and not any(open_root.iterdir()):
            with contextlib.suppress(OSError):
                open_root.rmdir()

        if not hidden_current:
            invalidate_lane_telemetry(hidden_root)
        removed_hidden, _ = _prune_digests(
            hidden_root, md_digests[HIDDEN], keep_telemetry=hidden_current
        )
        if hidden_root.is_dir() and not any(hidden_root.iterdir()):
            with contextlib.suppress(OSError):
                hidden_root.rmdir()
        removed = removed_open + removed_hidden

        def staged_only(lane: str) -> _StagedFiles:
            return _StagedFiles(stage_md[lane], {
                rel: d for rel, d in md_digests[lane].items() if rel not in reused[lane]})

        written_hidden, same_hidden = _fill(hidden_root, staged_only(HIDDEN))
        same_hidden += len(reused[HIDDEN])
        if staged_hidden is not None:
            publish_staged_telemetry(
                hidden_root, staged_hidden[0], lane=HIDDEN, machine=machine,
                detail=detail, zone_name=zone_name, generation=gen_hidden,
                md_digest=md_dig_hidden, db_sha256=staged_hidden[1],
                conversations_count=writers[HIDDEN].conversations_count,
                events_count=staged_hidden[2],
            )

        written_open, same_open = (
            (0, 0) if frozen else _fill(open_root, staged_only(OPEN))
        )
        if not frozen:
            same_open += len(reused[OPEN])
        if not frozen and staged_open is not None:
            publish_staged_telemetry(
                open_root, staged_open[0], lane=OPEN, machine=machine,
                detail=detail, zone_name=zone_name, generation=gen_open,
                md_digest=md_dig_open, db_sha256=staged_open[1],
                conversations_count=writers[OPEN].conversations_count,
                events_count=staged_open[2],
            )
    finally:
        for w in writers.values():
            w.abort()
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
        discarded = _discard(scratch)
        if not discarded:
            sys.stderr.write(f"aitopsy: temporary copies of the stores remain in {scratch}\n")
    if not discarded:
        summary.issues.append("temporary copies of the stores could not be deleted")

    open_count = writers[OPEN].conversations_count
    hidden_count = writers[HIDDEN].conversations_count
    result = {
        "out": str(out_dir), "machine": machine, "time_zone": zone_name, "detail": detail,
        "sources": list(sources), "complete": summary.complete, "open_frozen": frozen,
        "stores": summary.stores, "conversations_read": summary.read,
        "conversations": {OPEN: open_count, HIDDEN: hidden_count},
        "written": {OPEN: written_open, HIDDEN: written_hidden},
        "unchanged": same_hidden + same_open, "removed": removed,
        "hidden": dict(sorted(summary.hidden.items())),
        "not_written": dict(sorted(summary.excluded.items())),
        "duplicates": summary.duplicates, "empty": summary.empty,
        "prompt_logs_skipped": summary.prompt_logs, "unreadable": summary.unreadable,
        "recovered_codex_gaps": summary.recovered_codex_gaps,
        "pending_codex_gaps": len(summary.codex_gap_candidates),
        "resolved_history_workspaces": summary.resolved_history_workspaces,
        "open_unknown_workspaces": dict(Counter(
            f.harness for f in file_metas
            if f.lane == OPEN and is_unknown_compartment(f.project)
        )),
        "opaque_skipped": summary.opaque_skipped,
        "undated": summary.undated, "days": days,
        "hide_patterns": len(rules.patterns), "local_model_patterns": len(rules.models),
        "isolated": policy.isolated, "unknown_workspace": policy.unknown_workspace,
        "unknown_model": policy.unknown_model,
        "tool_paths": policy.tool_paths, "scratch_removed": discarded,
        "issues": summary.issues[:20],
        "generations": {OPEN: gen_open if open_count > 0 else None,
                        HIDDEN: gen_hidden if hidden_count > 0 else None},
    }
    if explain:
        result["explain"] = explain_rows
        result["codex_gap_candidates"] = summary.codex_gap_candidates
    if run_cache is not None:
        result["incremental"] = {
            "warm": run_cache.warm,
            "stores_reused": run_cache.stores_reused,
            "members_read": run_cache.members_read,
            "batches_reused": sum(1 for v in run_cache.batches.values() if v is None),
            "batches_normalized": sum(1 for v in run_cache.batches.values() if v is not None),
            "chats_read_again": run_cache.reread,
            "files_reused": len(reused[OPEN]) + len(reused[HIDDEN]),
            "files_built": sink.built if sink is not None else 0,
        }
    # The signature must record the marker/git state placement was decided on. If a marker
    # or checkout changed while the run was going (or two workers saw it differently), the
    # mirror may already be stale: write no signature, so the next run decides again.
    for ws in observed_workspaces - placed_state.keys():
        placed_state[ws] = None
    placed_stable = all(v is not None for v in placed_state.values()) and (
        _workspace_policy_state(placed_state.keys()) == placed_state
    )
    sig_payload: dict[str, Any] | None = None
    open_md_stats = _lane_md_stats(open_root)
    hidden_md_stats = _lane_md_stats(hidden_root)
    if (
        sig_ok
        and summary.complete
        and fast_fp
        and placed_stable
        and (open_count > 0 or hidden_count > 0)
        and open_md_stats is not None
        and hidden_md_stats is not None
    ):
        sig_payload = {
            "fingerprint": fast_fp,
            "gen_open": gen_open if open_count > 0 else None,
            "gen_hidden": gen_hidden if hidden_count > 0 else None,
            "open_count": open_count,
            "hidden_count": hidden_count,
            "total_files": len(md_digests[OPEN]) + len(md_digests[HIDDEN]),
            "workspace_state": placed_state,
            "open_md_stats": open_md_stats,
            "hidden_md_stats": hidden_md_stats,
            "result": {k: v for k, v in result.items() if k not in ("explain", "incremental")},
        }
    sig_path = out_dir / f".transcripts-sig.{machine}.json"
    if run_cache is not None:
        if (summary.complete and not frozen and discarded and sink is not None
                and open_md_stats is not None and hidden_md_stats is not None):
            assert sink.records is not None
            run_cache.cache.save(
                meta={
                    "rules_fp": rules_fp,
                    f"gen_{OPEN}": gen_open if open_count > 0 else "",
                    f"gen_{HIDDEN}": gen_hidden if hidden_count > 0 else "",
                    "md_stats": json.dumps({OPEN: open_md_stats, HIDDEN: hidden_md_stats}),
                    "fast_sig": json.dumps(sig_payload, sort_keys=True),
                },
                stores=run_cache.stores,
                batches=run_cache.batches,
                outputs=_cache_outputs(sink), result=result,
            )
        elif (sig_ok and discarded and not run_cache.batch_failed
              and rules_fp and run_cache.stores):
            settled_stores = [
                st for st in run_cache.stores if st.store_id not in run_cache.unsettled_stores
            ]
            if settled_stores:
                run_cache.cache.save_sources(
                    sources_fp=rules_fp, result=result,
                    stores=settled_stores,
                    batches=run_cache.batches,
                    preserve_outputs=(
                        frozen and open_safe and bool(run_cache.outputs)
                        and written_hidden == 0 and removed_hidden == 0
                        and staged_hidden is None
                    ),
                )
            else:
                run_cache.cache.record_export_status(result, run_cache.stores)
        else:
            run_cache.cache.record_export_status(result, run_cache.stores)
    elif sig_payload is not None:
        tmp_sig = out_dir / f".transcripts-sig.{machine}.json.part"
        with contextlib.suppress(OSError):
            tmp_sig.write_text(json.dumps(sig_payload, sort_keys=True), encoding="utf-8")
            os.replace(tmp_sig, sig_path)
    else:
        with contextlib.suppress(OSError):
            sig_path.unlink(missing_ok=True)
    return result


def _cache_outputs(sink: _BuildSink) -> list[tuple[str, str, str, bool, dict[str, Any]]]:
    """Every file decision of this run (built now or reused), for the next run."""
    assert sink.records is not None
    out: dict[tuple[str, str], tuple[str, bool, dict[str, Any]]] = {}
    for cid, variant, key, rec in sink.records:
        rec = {k: v for k, v in rec.items() if k != "_built"}
        if rec.get("kind") == "file" and "rel" not in rec:
            continue  # built, then superseded by its masking copy: nothing was published
        out[(cid, variant)] = (key, (cid, variant) in sink.emitted, rec)
    return [(cid, variant, key, pub, rec) for (cid, variant), (key, pub, rec) in out.items()]




__all__ = ["DETAIL_MODES", "HIDDEN", "ISOLATED_MODES", "MARKER", "OPEN", "SOURCES", "HideRules",
           "IsolationPolicy", "call_paths", "export_transcripts", "isolation_reason",
           "merge_hide_rules", "model_matches", "path_forms", "place", "read_hide_list",
           "run_lock", "zone_for"]
