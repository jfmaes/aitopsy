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
  one in which the owner typed ``/private``, one the hide list names, one whose store can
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
import errno
import fnmatch
import hashlib
import html
import json
import os
import posixpath
import re
import shlex
import shutil
import socket
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aitopsy import telemetry as _telem_mod
from aitopsy.config import AitopsyConfig
from aitopsy.discovery.roots import PathFilter, configured_filter
from aitopsy.discovery.scanner import scan
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, MessageKind
from aitopsy.domain.source import StoreStatus
from aitopsy.errors import AitopsyError, PolicyBlockedError, RetryableError, UsageError
from aitopsy.evidence.backstop import BackstopTracker
from aitopsy.evidence.normalization_types import NormalizedConversation, RawConversation
from aitopsy.evidence.normalize import normalize_batch
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.restricted import RestrictedMatcher, git_identity, matcher_for
from aitopsy.sources._base import digest_records
from aitopsy.telemetry import (
    DETAIL_MODES,
    TELEMETRY_DB_NAME,
    TELEMETRY_MANIFEST_NAME,
    ConversationTelemetry,
    build_telemetry_sqlite,
    compute_generation_digest,
    extract_conversation_telemetry,
    frozen_open_db_is_safe,
    generation_is_current,
    invalidate_lane_telemetry,
    publish_staged_telemetry,
    sanitize_telemetry_for_open,
)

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
H_MODEL, H_NO_MODEL, H_MARKER, H_LIST, H_ISOLATED, H_MASK, H_UNKNOWN, H_TOOLS = (
    "local_model", "model_unknown", "marker", "hide_list", "isolated", "masking",
    "unknown_workspace", "tool_paths")


@dataclass(frozen=True, slots=True)
class IsolationPolicy:
    """Lane policy per isolation category (workspace/key vs unknown_workspace vs tool_paths)."""

    isolated: str = "skip"
    unknown_workspace: str = "skip"
    tool_paths: str = "skip"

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
    opaque_skipped: int = 0
    undated: int = 0
    issues: list[str] = field(default_factory=list)
    complete: bool = True


@dataclass(frozen=True, slots=True)
class HideRules:
    """The hide list: patterns of conversations, and of models the owner runs."""

    patterns: tuple[str, ...] = ()
    models: tuple[str, ...] = ()


@dataclass(slots=True)
class _Conv:
    """One conversation read in this run and what decides its place."""

    conv: NormalizedConversation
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
    mask_failed: bool = False  # open/ sanitization failed to converge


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
    for line in text.splitlines():
        entry = line.split("#", 1)[0].strip()
        model = _MODEL_LINE.match(entry)
        if model:
            models.append(model[1].strip().lower())
        elif entry:
            patterns.append(entry)
    return HideRules(tuple(patterns), tuple(m for m in models if m))


def merge_hide_rules(base: HideRules, transcripts_cfg: Any) -> HideRules:
    """Merge ``[transcripts].hide`` and ``[transcripts].local_models`` additively with ``base``."""
    patterns: list[str] = []
    models: list[str] = []
    for raw in getattr(transcripts_cfg, "hide", ()) or ():
        entry = str(raw).strip()
        if not entry:
            continue
        model = _MODEL_LINE.match(entry)
        if model:
            val = model[1].strip().lower()
            if val:
                models.append(val)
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
    patterns.extend(base.patterns)
    models.extend(base.models)
    return HideRules(
        tuple(dict.fromkeys(patterns)),
        tuple(dict.fromkeys(m for m in models if m)),
    )


def _visible(event: CanonicalEvent) -> bool:
    return event.author in _SPEAKER and event.kind not in _UNSEEN_KINDS and bool(
        event.text.strip())


# -- where a conversation ran ----------------------------------------------------------
def path_forms(path: str) -> list[str]:
    """The spellings one location can be matched in: as written, with single forward
    slashes, as a WSL mount and as the drive path of that mount, absolute and not."""
    text = path.strip().replace("\\\\", "\\")
    seeds = [text]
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


def _covered(path: str, matcher: RestrictedMatcher, path_filter: PathFilter,
             known: dict[str, bool] | None = None) -> bool:
    """An exclusion or a restricted term covers ``path``; ``known`` remembers answers."""
    if known is not None and path in known:
        return known[path]
    answer = any(path_filter.excludes(form) or matcher.match_path(form)
                 for form in path_forms(path))
    if known is not None:
        known[path] = answer
    return answer


def _workspaces(raws: Iterable[RawConversation]) -> list[str]:
    """Every workspace the conversation's messages name, in first-seen order."""
    seen: dict[str, None] = {}
    for raw in raws:
        for value in (raw.cwd, *(t.transport.get("cwd") for t in raw.turns),
                      *(t.meta.get("cwd") for t in raw.turns)):
            if isinstance(value, str) and value.strip():
                seen.setdefault(value.strip())
    return list(seen)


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
    if refused:
        return R_FOLDER
    if not workspaces:
        return R_UNKNOWN  # nothing to check the exclusions against
    if matcher.match_key(conv.label.project_id):
        return R_KEY
    for workspace in workspaces:
        if any(path_filter.excludes(form) for form in path_forms(workspace)):
            return R_PATH
        if any(matcher.workspace_reason(form) is not None for form in path_forms(workspace)):
            return R_WORKSPACE
        main, _remotes = git_identity(workspace)  # a worktree of an excluded checkout
        if main and any(path_filter.excludes(form) for form in path_forms(main)):
            return R_WORKSPACE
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

    def _matches_tool_text(blob: str) -> bool:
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


def call_paths(text: str, workspaces: Sequence[str]) -> list[str]:
    """Everything in a tool call that may name a path: each argument whole (a path may
    hold spaces), each shell word of it, each bare token, and every relative one resolved
    against the workspaces the conversation names."""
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
        for workspace in workspaces:
            for form in path_forms(workspace):
                resolved.setdefault(posixpath.normpath(
                    posixpath.join(_SEPS.sub("/", form), plain)))
    return [*paths, *resolved]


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
        for turn in raw.turns:
            if _is_tool_turn(turn) or turn.kind in ("thinking", "meta"):
                continue
            is_reply = turn.role in ("assistant", "model", "gemini") or (
                (turn.transport or {}).get("author_kind") == AuthorKind.ASSISTANT.value
            )
            if not is_reply:
                continue
            found = [n for key in ("model", "modelID", "model_id")
                     for n in _model_names(turn.meta.get(key))]
            provider = [n for key in ("provider", "providerID")
                        for n in _model_names(turn.meta.get(key))]
            for name in (*found, *(f"{p}/{n}" for p in provider for n in found)):
                names.setdefault(name)
            if not found:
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
    by_id = {c.conv.conv_id: i for i, c in enumerate(convs)}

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
            isolated = max(
                (m.isolated for m in members if m.isolated),
                key=lambda r: _reason_rank(r, eff_policy),
                default=None,
            )
            best_mode_rank = _reason_rank(isolated, eff_policy)[0]
            marked = any(m.marked for m in members)
            listed = any(m.listed for m in members)
            models = list(dict.fromkeys(n for m in members for n in m.models))
            no_model = any(m.no_model for m in members)
            for member in members:
                cur_mode_rank = _reason_rank(member.isolated, eff_policy)[0]
                upgrade_iso = cur_mode_rank < best_mode_rank or (
                    cur_mode_rank == best_mode_rank
                    and member.isolated == R_UNKNOWN
                    and isolated not in (None, R_UNKNOWN)
                )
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
    mode = policy.mode_for(item.isolated) if item.isolated else None
    if item.isolated and mode != "open":
        if mode != "hidden":
            return None, item.isolated
        if item.isolated == R_UNKNOWN:
            return HIDDEN, H_UNKNOWN
        if item.isolated == R_TOOLS:
            return HIDDEN, H_TOOLS
        return HIDDEN, H_ISOLATED
    if any(model_matches(name, rules.models) for name in item.models):
        return HIDDEN, H_MODEL
    if item.no_model and (mode if item.isolated else policy.isolated) != "open":
        return HIDDEN, H_NO_MODEL
    if item.marked:
        return HIDDEN, H_MARKER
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
) -> tuple[str, dict[str, tuple[str, int]], datetime | None]:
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
    title_line = _WS.sub(" ", _excerpt(conv.events) or conv.conv_id).strip()
    head.extend(["---", "", f"# {title_line}", ""])
    return "\n".join(head), "\n".join(body), days, first


def _slug(text: str, *, limit: int = 48) -> str:
    cleaned = _SAFE.sub("-", text).strip("-.")[:limit] or "unknown"
    return f"_{cleaned}" if _WIN_RESERVED.match(cleaned) else cleaned


def _build(
    item: _Conv,
    lane: str,
    zone: tzinfo,
    zone_name: str,
    machine: str,
    *,
    detail: str = "prose",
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
            hosts=is_open,
            secrets=is_open,
        )
        if not has_visible and not any(
            ev.event_role in ("reasoning", "tool_call", "tool_result") and ev.text.strip()
            for ev in telem.events
        ):
            return None, False
        head_text, body_text, days, first = _render(
            conv, telem, item.workspaces, zone, zone_name, machine, detail=detail
        )
        raw_proj = conv.label.project_id or "unknown"
        raw_cid = conv.conv_id
        if is_open:
            raw_proj = sanitize(raw_proj, hosts=True, secrets=True).text
            raw_cid = sanitize(raw_cid, hosts=True, secrets=True).text
            if residual_findings(raw_proj, hosts=True, secrets=True) or residual_findings(
                raw_cid, hosts=True, secrets=True
            ):
                raise PolicyBlockedError("residual findings in open filename component")
        project = _slug(raw_proj, limit=32)
        cid_slug = _slug(raw_cid, limit=36)
        cid_tag = hashlib.sha256(conv.conv_id.encode("utf-8")).hexdigest()[:8]
        name = f"{project}_{cid_slug}-{cid_tag}.md"
        folder = f"{first:%Y/%m}" if first else "undated"
        stem = f"{first:%Y-%m-%d}_{name}" if first else name
        rel = "/".join(p for p in ("delegated" if delegated else "", folder, stem) if p)
        if is_open and residual_findings(rel, hosts=True, secrets=True):
            raise PolicyBlockedError("residual findings in open relative path")
        telem = dataclasses.replace(telem, rel_path=rel)
        if is_open:
            fast_ok = (
                item.pre_sanitized
                and sanitize is _DEFAULT_SANITIZE
                and _telem_mod.sanitize is _telem_mod._DEFAULT_SANITIZE
            )
            if fast_ok:
                clean_head = sanitize(head_text, hosts=True, secrets=True).text
                text = clean_head + body_text
                if residual_findings(text, hosts=True, secrets=True):
                    text = sanitize(text, hosts=True, secrets=True).text
                    if residual_findings(text, hosts=True, secrets=True):
                        raise PolicyBlockedError("residual findings in open markdown")
            else:
                text = sanitize(head_text + body_text, hosts=True, secrets=True).text
                if residual_findings(text, hosts=True, secrets=True):
                    raise PolicyBlockedError("residual findings in open markdown")
            telem = sanitize_telemetry_for_open(telem, text_pre_sanitized=fast_ok)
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


def _day_files(files: Sequence[_File], lane: str, machine: str, zone_name: str,
               ) -> dict[str, str]:
    """``days/<day>.md`` of ``lane``: the conversations active on each day."""
    by_day: dict[str, list[tuple[str, int, _File]]] = {}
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


def _fill(root: Path, wanted: Mapping[str, str]) -> tuple[int, int]:
    """Write what differs from what is there. Returns ``(written, unchanged)``."""
    written = unchanged = 0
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
def _collect(
    config: AitopsyConfig,
    roots: Sequence[Path] | None,
    sources: Sequence[str],
    scratch: Path,
    summary: Summary,
    isolated: str,
) -> tuple[
    list[_Conv],
    list[tuple[tuple[str, str], tuple[str, str]]],
    list[tuple[tuple[str, str], str]],
    list[tuple[tuple[str, str], tuple[str, str]]],
]:
    """Read every admitted store once per distinct snapshot view."""
    from aitopsy.pipeline import ingest_helpers as ihelp  # local: heavy imports
    from aitopsy.pipeline import links as plinks
    from aitopsy.pipeline.ingest import _conv_id, discovery_roots
    from aitopsy.sources import discover_all

    adapters = {k: v for k, v in discover_all().items() if k in sources}
    found = discovery_roots(config, roots)
    path_filter = configured_filter(found, config)  # what decides isolation, in any mode
    everything = PathFilter(include=path_filter.include, restricted=None,
                            anchors=path_filter.anchors)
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
        elif cand.status is not StoreStatus.EMPTY:
            summary.complete = False
            summary.issues.append(f"{cand.adapter_id}: store {cand.status.value}")

    def snapshot(cand: Any, adapter: Any, where: str) -> tuple[Any, Any] | None:
        try:
            spec = dataclasses.replace(
                adapter.snapshot_spec(cand, str(scratch / where)),
                verify_quick_check=False,
            )
            snap = adapter.take_snapshot(spec)
            return snap, adapter.manifest(snap)
        except (AitopsyError, OSError, ValueError) as exc:
            summary.complete = False
            summary.issues.append(f"{cand.adapter_id}: snapshot failed ({type(exc).__name__})")
            return None

    def records_of(adapter: Any, snap: Any, ref: Any) -> list[dict[str, Any]] | None:
        try:
            recs = list(adapter.read_chat(snap, ref))
        except (AitopsyError, OSError, ValueError, KeyError):
            return None
        if any(isinstance(r.get("meta"), Mapping) and r["meta"].get("unparseable") for r in recs):
            return None
        return recs

    # What each chat reads as with the exclusions in force. In hidden mode the stores are
    # then read without them, and a chat that reads differently is isolated.
    strict: dict[str, dict[str, str]] = {}
    if isolated == "hidden":
        for adapter in adapters.values():
            adapter.set_path_filter(path_filter)
        for _rank, cand, adapter in ready:
            digests: dict[str, str] = {}
            taken = snapshot(cand, adapter, "strict") if path_filter.allows(cand.path) else None
            for ref in taken[1].chats if taken else ():
                if str(ref.native_id).startswith("history:"):
                    continue
                records = records_of(adapter, taken[0], ref)
                if records is not None:
                    digests[str(ref.native_id)] = digest_records(records, ref)
            strict[cand.store_id] = digests
        for adapter in adapters.values():
            adapter.set_path_filter(everything)
    elif isolated == "open":
        for adapter in adapters.values():
            adapter.set_path_filter(everything)
    staged = []
    for rank, cand, adapter in ready:
        taken = snapshot(cand, adapter, "all")
        if taken is None:
            continue
        summary.stores += 1
        unread = taken[1].unreadable
        if unread:
            is_opaque_pb = (
                cand.adapter_id == "antigravity"
                and cand.kind in ("protobuf_dir", "protobuf")
                and all(": filesystem error (" not in str(u) for u in unread)
            )
            if is_opaque_pb:
                summary.opaque_skipped += len(unread)
                summary.issues.append(
                    f"antigravity: {len(unread)} opaque/diagnostic protobuf blob(s) skipped"
                )
            else:
                summary.unreadable += len(unread)
                summary.complete = False
                summary.issues.append(
                    f"{cand.adapter_id}: {len(unread)} unreadable chat(s)"
                )
        staged.append((rank, cand, adapter, *taken))
    refused: set[str] = set()

    def read(rank: int, cand: Any, adapter: Any, snap: Any, ref: Any) -> RawConversation | None:
        records = records_of(adapter, snap, ref)
        if records is None:
            return None
        try:
            raw, _model = ihelp.raw_conversation(
                _conv_id(adapter, cand.adapter_id, ref), snap.snapshot_id, cand, ref, records,
                config, rank, {}, [])
        except (AitopsyError, OSError, ValueError, KeyError):
            return None
        if isolated == "hidden" and strict[cand.store_id].get(
                str(ref.native_id)) != digest_records(records, ref):
            refused.add(raw.conv_id)
        return raw

    def chats(manifest: Any) -> dict[str, list[Any]]:
        """Chats grouped by workspace/project folder: copies and resumed sessions share one."""
        groups: dict[str, list[Any]] = {}
        for ref in manifest.chats:
            if str(ref.native_id).startswith("history:"):
                summary.prompt_logs += 1  # a log of prompts, not a conversation
                continue
            hint = str(ref.project_hint or "").strip()
            if hint and ("/" in hint or "\\" in hint):
                gkey = normalize_workspace_path(hint) or hint
            else:
                gkey = hint or str(ref.locator).strip("/").split("/", 1)[0]
            groups.setdefault(gkey, []).append(ref)
        return groups

    # Single-pass decode: observe recurring blocks across the corpus and keep decoded raws.
    backstop = BackstopTracker()
    links: list[tuple[tuple[str, str], tuple[str, str]]] = []
    wrapper_links: list[tuple[tuple[str, str], str]] = []
    copy_links: list[tuple[tuple[str, str], tuple[str, str]]] = []
    decoded_groups: list[tuple[Any, list[list[RawConversation]]]] = []
    for rank, cand, adapter, snap, manifest in staged:
        holder = type("_Issues", (), {"issues": []})()
        for src, dst, lkind in plinks.collect_links(adapter, snap, holder):
            links.append(((cand.adapter_id, src), (cand.adapter_id, dst)))
            if lkind in _COPY_LINK_KINDS:
                copy_links.append(((cand.adapter_id, src), (cand.adapter_id, dst)))
            if lkind == "wrapper":
                wrapper_links.append(((cand.adapter_id, src), dst))
        if holder.issues:
            summary.complete = False
            summary.issues.append(f"{cand.adapter_id}: links could not be read")
        groups = chats(manifest)
        store_raw_groups: list[list[RawConversation]] = []
        for refs in groups.values():
            group_raws: list[RawConversation] = []
            for ref in refs:
                raw = read(rank, cand, adapter, snap, ref)
                if raw is None:
                    summary.unreadable += 1
                    summary.complete = False
                    summary.issues.append(f"{cand.adapter_id}: unreadable chat record")
                elif not raw.turns:
                    summary.empty += 1
                else:
                    backstop.observe([raw])
                    group_raws.append(raw)
            summary.read += len(group_raws)
            if group_raws:
                store_raw_groups.append(group_raws)
        if store_raw_groups:
            decoded_groups.append((cand, store_raw_groups))

    injected, repeated = backstop.hashes(), backstop.repeated()
    known: dict[str, bool] = {}  # paths of tool calls already checked in this run
    pre_san = bool(config.privacy.parameterize_hosts and config.privacy.parameterize_secrets)
    out: list[_Conv] = []
    for cand, store_raw_groups in decoded_groups:
        for raws in store_raw_groups:
            try:
                batch = normalize_batch(
                    raws, injected_hashes=injected, repeated_hashes=repeated,
                    segment_turns=config.sources.segment_turns,
                    hosts=config.privacy.parameterize_hosts,
                    secrets=config.privacy.parameterize_secrets)
            except (AitopsyError, ValueError) as exc:
                summary.complete = False
                summary.issues.append(f"{cand.adapter_id}: {type(exc).__name__} in a group")
                continue
            by_id = {r.conv_id: r for r in raws}
            occ_by_id = {o.occurrence_id: o for o in batch.occurrences}
            primaries = dict(getattr(batch, "primary", None) or {})
            for conv in batch.conversations:
                mine = [by_id[c] for c in dict.fromkeys((conv.conv_id, *conv.source_conv_ids))
                        if c in by_id]
                workspaces = _workspaces(mine)
                models, missing = _models(mine)
                natives = [(cand.adapter_id, str(r.native_id)) for r in mine if r.native_id]
                out.append(_Conv(
                    conv=conv, workspaces=workspaces,
                    keys=sorted({k for k in (conv.conv_id, conv.label.project_id or "",
                                             *conv.source_conv_ids,
                                             *(n for _s, n in natives)) if k}),
                    natives=natives, models=models,
                    no_model=missing and cand.adapter_id not in _HOSTED_ONLY_STORES,
                    marked=_marked(conv, mine),
                    isolated=isolation_reason(
                        conv, workspaces, matcher, path_filter,
                        refused=any(r.conv_id in refused for r in mine),
                        known=known, raws=mine),
                    copy_of=conv.duplicate.lineage_of if conv.duplicate is not None else None,
                    fork_of=conv.lineage.of if conv.lineage is not None else None,
                    replies=_replies(conv),
                    raws=mine,
                    primaries=primaries,
                    occ_by_id=occ_by_id,
                    pre_sanitized=pre_san))
    return out, links, wrapper_links, copy_links


def export_transcripts(
    config: AitopsyConfig, out_dir: Path, *, roots: Sequence[Path] | None = None,
    hide_list: Path | None = None, time_zone: str | None = None, machine: str | None = None,
    sources: Sequence[str] = SOURCES, isolated: str | None = None,
    unknown_workspace: str | None = None, tool_paths: str | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """Write the conversations of ``sources`` below ``out_dir``, replacing what is there."""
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

    if machine is not None:
        raw_machine = machine.strip()
        if not _machine_label_ok(raw_machine):
            raise UsageError(
                "machine must be a plain portable label (letters, digits, _ or -; "
                "no paths, dots, IPs, FQDNs, secrets, or reserved device names)"
            )
        machine = raw_machine
    else:
        short_host = (socket.gethostname() or "").strip().split(".", 1)[0]
        cand_machine = re.sub(r"[^A-Za-z0-9_-]+", "-", short_host).strip("-_")[:48]
        machine = cand_machine if _machine_label_ok(cand_machine) else "machine"
    out_dir = out_dir.expanduser()
    zone, zone_name = zone_for(time_zone)
    if hide_list is not None:
        read_hide_list(hide_list, required=True)  # fail before anything is touched
    out_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(out_dir, machine):
        # Read under the lock: the rules a run applies are those in force when it writes.
        file_rules = (
            read_hide_list(hide_list, required=True)
            if hide_list is not None
            else read_hide_list(out_dir / HIDE_LIST_NAME)
        )
        rules = merge_hide_rules(file_rules, tcfg)
        return _export(
            config, out_dir, roots, rules, zone, zone_name, machine, sources, policy, eff_detail
        )


def _export(config: AitopsyConfig, out_dir: Path, roots: Sequence[Path] | None,
            rules: HideRules, zone: tzinfo, zone_name: str, machine: str,
            sources: Sequence[str], policy: IsolationPolicy,
            detail: str = "prose") -> dict[str, Any]:
    summary = Summary()
    scratch = Path(tempfile.mkdtemp(prefix="aitopsy-transcripts-"))
    discarded = False
    try:
        convs, links, wrapper_links, copy_links = _collect(
            config, roots, sources, scratch, summary, policy.isolated
        )
    finally:
        discarded = _discard(scratch)
        if not discarded:
            sys.stderr.write(f"aitopsy: temporary copies of the stores remain in {scratch}\n")
    if not discarded:
        summary.issues.append("temporary copies of the stores could not be deleted")
    for item in convs:
        item.listed = _listed(item, rules)
    # A listed session hides its sub-agents even when it can no longer be read itself.
    named = {key for pair in links for key in pair
             if any(fnmatch.fnmatchcase(key[1], p) for p in rules.patterns)}
    related = {key for pair in links if named.intersection(pair) for key in pair}
    for item in convs:
        item.listed = item.listed or bool(related.intersection(item.natives))
    copy_groups = _spread(convs, links, wrapper_links, copy_links, policy)

    # First build pass: resolve OPEN masking convergence and propagate H_MASK across copies/forks.
    tentative: dict[int, tuple[str, str, _File | None]] = {}
    for idx, item in enumerate(convs):
        if item.copy_of is not None:
            summary.duplicates += 1
            continue
        lane, why = place(item, rules, policy)
        if lane is None:
            summary.excluded[why] += 1
            continue
        built, mask_err = _build(item, lane, zone, zone_name, machine, detail=detail)
        if mask_err:
            item.mask_failed = True
            tentative[idx] = (OPEN, why, None)
        elif built is None:
            summary.empty += 1
        else:
            tentative[idx] = (lane, why, built)

    for group in copy_groups:
        if any(convs[i].mask_failed for i in group):
            for i in group:
                convs[i].mask_failed = True

    files: list[_File] = []
    for idx, (lane, why, built) in sorted(tentative.items()):
        item = convs[idx]
        if lane == OPEN and item.mask_failed:
            rebuilt, _ = _build(item, HIDDEN, zone, zone_name, machine, detail=detail)
            if rebuilt is None:
                summary.empty += 1
                continue
            built = rebuilt
            why = H_MASK
        assert built is not None
        if built.lane == HIDDEN:
            summary.hidden[why] += 1
        if not built.days:
            summary.undated += 1
        files.append(built)

    wanted: dict[str, dict[str, str]] = {OPEN: {}, HIDDEN: {}}
    telem_items: dict[str, list[ConversationTelemetry]] = {OPEN: [], HIDDEN: []}
    for built in files:
        wanted[built.lane][built.rel] = built.text
        telem_items[built.lane].append(built.telemetry)
    days = 0
    for lane in (OPEN, HIDDEN):
        day_files = _day_files(files, lane, machine, zone_name)
        wanted[lane].update(day_files)
        days += len(day_files) if lane == OPEN else 0

    open_root, hidden_root = out_dir / OPEN / machine, out_dir / HIDDEN / machine
    frozen = not summary.complete
    gen_open, md_dig_open = compute_generation_digest(
        lane=OPEN, machine=machine, detail=detail, zone_name=zone_name,
        wanted_md=wanted[OPEN], items=telem_items[OPEN],
    )
    gen_hidden, md_dig_hidden = compute_generation_digest(
        lane=HIDDEN, machine=machine, detail=detail, zone_name=zone_name,
        wanted_md=wanted[HIDDEN], items=telem_items[HIDDEN],
    )
    open_current = (
        (not frozen)
        and bool(telem_items[OPEN])
        and generation_is_current(
            open_root, gen_open, lane=OPEN, machine=machine, detail=detail, zone_name=zone_name
        )
    )
    hidden_current = bool(telem_items[HIDDEN]) and generation_is_current(
        hidden_root, gen_hidden, lane=HIDDEN, machine=machine, detail=detail, zone_name=zone_name
    )

    # First remove every withdrawn, outdated, or unsafe file/DB from open/ BEFORE staging writes.
    if frozen:
        removed_open, changed_open = _prune(
            open_root, wanted[OPEN], changed=True, keep_telemetry=True
        )
        if (
            removed_open > 0
            or changed_open > 0
            or not frozen_open_db_is_safe(
                open_root,
                machine=machine,
                detail=detail,
                zone_name=zone_name,
                wanted_md=wanted[OPEN],
                items=telem_items[OPEN],
            )
        ):
            invalidate_lane_telemetry(open_root)
    else:
        if not open_current:
            invalidate_lane_telemetry(open_root)
        removed_open, _ = _prune(
            open_root, wanted[OPEN], changed=True, keep_telemetry=open_current
        )
    if open_root.is_dir() and not any(open_root.iterdir()):
        with contextlib.suppress(OSError):
            open_root.rmdir()

    stage_dir = Path(tempfile.mkdtemp(prefix=f".telemetry-stage-{machine}-", dir=out_dir))
    try:
        staged_open: tuple[Path, str, int] | None = None
        staged_hidden: tuple[Path, str, int] | None = None
        if not frozen and telem_items[OPEN] and not open_current:
            open_stage_db = stage_dir / f"open-{TELEMETRY_DB_NAME}"
            sha_o, ev_o = build_telemetry_sqlite(
                open_stage_db, lane=OPEN, machine=machine, detail=detail,
                zone_name=zone_name, generation=gen_open, items=telem_items[OPEN],
            )
            staged_open = (open_stage_db, sha_o, ev_o)
        if telem_items[HIDDEN] and not hidden_current:
            hidden_stage_db = stage_dir / f"hidden-{TELEMETRY_DB_NAME}"
            sha_h, ev_h = build_telemetry_sqlite(
                hidden_stage_db, lane=HIDDEN, machine=machine, detail=detail,
                zone_name=zone_name, generation=gen_hidden, items=telem_items[HIDDEN],
            )
            staged_hidden = (hidden_stage_db, sha_h, ev_h)

        if not hidden_current:
            invalidate_lane_telemetry(hidden_root)
        removed_hidden, _ = _prune(hidden_root, wanted[HIDDEN], keep_telemetry=hidden_current)
        if hidden_root.is_dir() and not any(hidden_root.iterdir()):
            with contextlib.suppress(OSError):
                hidden_root.rmdir()
        removed = removed_open + removed_hidden

        written_hidden, same_hidden = _fill(hidden_root, wanted[HIDDEN])
        if staged_hidden is not None:
            publish_staged_telemetry(
                hidden_root, staged_hidden[0], lane=HIDDEN, machine=machine,
                detail=detail, zone_name=zone_name, generation=gen_hidden,
                md_digest=md_dig_hidden, db_sha256=staged_hidden[1],
                conversations_count=len(telem_items[HIDDEN]), events_count=staged_hidden[2],
            )

        written_open, same_open = (0, 0) if frozen else _fill(open_root, wanted[OPEN])
        if not frozen and staged_open is not None:
            publish_staged_telemetry(
                open_root, staged_open[0], lane=OPEN, machine=machine,
                detail=detail, zone_name=zone_name, generation=gen_open,
                md_digest=md_dig_open, db_sha256=staged_open[1],
                conversations_count=len(telem_items[OPEN]), events_count=staged_open[2],
            )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "out": str(out_dir), "machine": machine, "time_zone": zone_name, "detail": detail,
        "sources": list(sources), "complete": summary.complete, "open_frozen": frozen,
        "stores": summary.stores, "conversations_read": summary.read,
        "conversations": {OPEN: sum(1 for f in files if f.lane == OPEN),
                          HIDDEN: sum(1 for f in files if f.lane == HIDDEN)},
        "written": {OPEN: written_open, HIDDEN: written_hidden},
        "unchanged": same_hidden + same_open, "removed": removed,
        "hidden": dict(sorted(summary.hidden.items())),
        "not_written": dict(sorted(summary.excluded.items())),
        "duplicates": summary.duplicates, "empty": summary.empty,
        "prompt_logs_skipped": summary.prompt_logs, "unreadable": summary.unreadable,
        "opaque_skipped": summary.opaque_skipped,
        "undated": summary.undated, "days": days,
        "hide_patterns": len(rules.patterns), "local_model_patterns": len(rules.models),
        "isolated": policy.isolated, "unknown_workspace": policy.unknown_workspace,
        "tool_paths": policy.tool_paths, "scratch_removed": discarded,
        "issues": summary.issues[:20],
    }


__all__ = ["DETAIL_MODES", "HIDDEN", "ISOLATED_MODES", "MARKER", "OPEN", "SOURCES", "HideRules",
           "IsolationPolicy", "call_paths", "export_transcripts", "isolation_reason",
           "merge_hide_rules", "model_matches", "path_forms", "place", "read_hide_list",
           "run_lock", "zone_for"]
