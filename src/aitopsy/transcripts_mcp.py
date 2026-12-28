"""Read-only MCP server for exported Markdown transcripts (``aitopsy transcripts-mcp``).

Serves a single transcript lane directory (typically ``<out>/open``) over Streamable HTTP
(``POST /mcp`` gated by Cloudflare Zero Trust Access JWT) or stdio (``--stdio``).
Standard-library only.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TextIO
from urllib.parse import urlparse, urlsplit

from aitopsy import __version__
from aitopsy.cf_access import CfAccessVerifier, load_cf_access_config
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.telemetry import (
    EVENT_ROLES,
    INVOCATION_KINDS,
    query_event_probes,
    query_telemetry_events,
    summarize_telemetry_root,
)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "aitopsy-transcripts", "version": __version__}
MAX_BATCH_SIZE = 32
MAX_BODY_BYTES = 1_048_576  # 1 MiB
MAX_RESPONSE_BYTES = 262_144  # 256 KiB
SOCKET_TIMEOUT_S = 5.0
MCP_HTTP_BUDGET_S = 20.0
_HEAVY_TOOL_SEM = threading.BoundedSemaphore(4)
_HEAVY_TOOL_ACQUIRE_TIMEOUT_S = 1.0
_HEAVY_TOOLS = frozenset({"query_events", "summarize_telemetry",
                          "search_transcripts", "recall_evidence"})
MAX_SEARCH_LIMIT = 50
MAX_READ_LINES = 400
MAX_READ_CHARS = 32_000
MAX_SNIPPET_CHARS = 240
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_days",
        "description": (
            "List recent daily transcript index files (days/YYYY-MM-DD.md) across all synced "
            "machines, newest first. Use this to see what happened yesterday or on a given date."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "machine": {"type": "string", "description": "Optional machine name filter."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_transcripts",
        "description": (
            "Search exported Markdown transcripts by metadata (project, harness, machine, "
            "date range) and/or keywords. Returns matching relative paths, metadata, and "
            "line-numbered snippets. Use read_transcript to zoom into a hit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Space-separated search terms (all must match).",
                },
                "project": {
                    "type": "string",
                    "description": "Case-insensitive project substring filter.",
                },
                "harness": {
                    "type": "string",
                    "description": "Exact harness filter (e.g. claude_code, opencode).",
                },
                "machine": {"type": "string", "description": "Exact machine filter."},
                "date_from": {"type": "string", "description": "Inclusive YYYY-MM-DD start date."},
                "date_to": {"type": "string", "description": "Inclusive YYYY-MM-DD end date."},
                "include_delegated": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include sub-agent/delegated transcripts (default false).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_LIMIT,
                    "default": 15,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "read_transcript",
        "description": (
            "Read a window of lines from a transcript or daily summary file returned by "
            "list_days or search_transcripts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path returned by search_transcripts or list_days.",
                },
                "start_line": {"type": "integer", "minimum": 1, "default": 1},
                "num_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_READ_LINES,
                    "default": 120,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_events",
        "description": (
            "Query turn-level conversation telemetry across synced machines: filter by date "
            "range (local_day), FTS5 search terms, speaker/event_role (user, assistant, "
            "reasoning, tool_call, tool_result, peer_agent, system), model, invocation_kind "
            "(builtin_tool, mcp_tool, skill_invoke, plugin_hook, subagent_spawn), tool_name, "
            "skill_name, mcp_server, plugin_name, subagent_target, harness, project, or errors."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "FTS5/keyword terms in event text."},
                "date_from": {"type": "string", "description": "Inclusive YYYY-MM-DD event date."},
                "date_to": {"type": "string", "description": "Inclusive YYYY-MM-DD event date."},
                "event_role": {
                    "type": "string",
                    "enum": list(EVENT_ROLES),
                    "description": "Filter to one speaker/event role (e.g. reasoning, tool_call).",
                },
                "invocation_kind": {
                    "type": "string",
                    "enum": list(INVOCATION_KINDS),
                    "description": "Filter to one invocation category.",
                },
                "tool_name": {"type": "string", "description": "Exact tool name filter."},
                "skill_name": {"type": "string", "description": "Exact skill name filter."},
                "mcp_server": {"type": "string", "description": "Exact MCP server filter."},
                "plugin_name": {"type": "string", "description": "Exact plugin/hook name filter."},
                "subagent_target": {
                    "type": "string",
                    "description": "Case-insensitive subagent target/model substring.",
                },
                "model": {
                    "type": "string",
                    "description": "Case-insensitive model substring filter.",
                },
                "harness": {"type": "string", "description": "Exact harness filter."},
                "project": {
                    "type": "string",
                    "description": "Case-insensitive project substring filter.",
                },
                "machine": {"type": "string", "description": "Exact machine filter."},
                "conv_id": {"type": "string", "description": "Exact conversation id filter."},
                "is_error": {"type": "boolean", "description": "Filter tool error flag."},
                "include_delegated": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include delegated/sub-agent transcripts (default false).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_LIMIT,
                    "default": 20,
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 2000,
                    "default": 0,
                },
                "max_chars_per_event": {
                    "type": "integer",
                    "minimum": 100,
                    "maximum": 4000,
                    "default": 800,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "summarize_telemetry",
        "description": (
            "Aggregate telemetry facet counts across synced machines (roles, harnesses, "
            "models, skills, MCP servers/tools, plugins/hooks, subagents, tools, tool errors, "
            "token usage, and daily activity) over an optional date range or project filter."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "date_from": {"type": "string", "description": "Inclusive YYYY-MM-DD event date."},
                "date_to": {"type": "string", "description": "Inclusive YYYY-MM-DD event date."},
                "project": {
                    "type": "string",
                    "description": "Case-insensitive project substring filter.",
                },
                "harness": {"type": "string", "description": "Exact harness filter."},
                "machine": {"type": "string", "description": "Exact machine filter."},
                "model": {
                    "type": "string",
                    "description": "Case-insensitive model substring filter.",
                },
                "include_delegated": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include delegated/sub-agent transcripts (default false).",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 15,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "recall_transcripts",
        "description": (
            "Fast ranked episodic recall of relevant past conversations from telemetry.sqlite "
            "FTS5 (BM25 + project scope + recency + aggressive abstention). Returns bounded "
            "pointers and snippets so you can inspect full turns with read_transcript."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic or prompt to recall for."},
                "project": {"type": "string", "description": "Optional project scope filter."},
                "project_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "Restrict recall strictly to --project.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "default": 2,
                },
                "exclude_conv_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Conversation IDs to exclude (e.g. current session).",
                },
                "exclude_session_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Native harness session IDs to exclude.",
                },
                "explain": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include per-hit ranking diagnostics.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recall_evidence",
        "description": (
            "Find up to five conversation and turn IDs for earlier requests. "
            "Unscoped lookup within this lane. User-role matches may be quoted or automated. "
            "Check original context with query_events before relying on them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 512}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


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


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _as_opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


@dataclass(frozen=True, slots=True)
class TranscriptStore:
    """Read-only view over a single exported lane directory (e.g. ``<out>/open``)."""

    root: Path
    allowed_lane: str = "open"
    machine_dir_resolver: Callable[[], dict[str, Path]] | None = None

    def __post_init__(self) -> None:
        if self.allowed_lane not in ("open", "hidden"):
            raise UsageError(f"unsupported allowed_lane: {self.allowed_lane!r}")
        resolved = self.root.expanduser().resolve()
        if self.allowed_lane == "open":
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
        object.__setattr__(self, "root", resolved)

    def _resolve_machine_dirs(self) -> dict[str, Path] | None:
        if self.machine_dir_resolver is None:
            return None
        return self.machine_dir_resolver()

    def _safe_path(self, rel_path: str) -> tuple[Path, PurePosixPath]:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise UsageError("path must be a non-empty relative path")
        win = PureWindowsPath(rel_path)
        if (
            "\x00" in rel_path
            or rel_path.startswith(("/", "\\"))
            or Path(rel_path).is_absolute()
            or win.is_absolute()
            or bool(win.drive)
        ):
            raise UsageError("path must be relative to the transcripts root")
        raw_parts = [
            p for p in PurePosixPath(rel_path.replace("\\", "/")).parts if p not in ("", ".")
        ]
        if not raw_parts:
            raise UsageError("path must be a non-empty relative path")
        if any(p == ".." for p in raw_parts):
            raise UsageError("path escapes the transcripts root")
        if self.allowed_lane == "open" and any(
            p.lower() in ("hidden", "private") for p in raw_parts
        ):
            raise UsageError(f"transcript not found: {rel_path}")

        machine_dirs = self._resolve_machine_dirs()
        if machine_dirs is not None:
            mach = raw_parts[0]
            base_dir = machine_dirs.get(mach)
            if base_dir is None or len(raw_parts) < 2:
                raise UsageError(f"transcript not found: {rel_path}")
            base_resolved = base_dir.resolve()
            if not base_resolved.is_relative_to(self.root):
                raise UsageError("path escapes the transcripts root")
            cur = base_resolved
            for part in raw_parts[1:]:
                cur = cur / part
                if cur.is_symlink():
                    raise UsageError(f"transcript not found: {rel_path}")
            candidate = cur.resolve()
            if not candidate.is_relative_to(base_resolved):
                raise UsageError("path escapes the transcripts root")
            if candidate.suffix.lower() != ".md" or not candidate.is_file():
                raise UsageError(f"transcript not found: {rel_path}")
            return candidate, PurePosixPath(*raw_parts)

        cur = self.root
        for part in raw_parts:
            cur = cur / part
            if cur.is_symlink():
                raise UsageError(f"transcript not found: {rel_path}")
        candidate = cur.resolve()
        if not candidate.is_relative_to(self.root):
            raise UsageError("path escapes the transcripts root")
        if candidate.suffix.lower() != ".md" or not candidate.is_file():
            raise UsageError(f"transcript not found: {rel_path}")
        return candidate, PurePosixPath(candidate.relative_to(self.root).as_posix())

    def _iter_md(self) -> list[tuple[PurePosixPath, Path]]:
        if not self.root.is_dir():
            return []
        found: list[tuple[PurePosixPath, Path]] = []
        machine_dirs = self._resolve_machine_dirs()
        if machine_dirs is not None:
            for mach, gen_dir in sorted(machine_dirs.items(), key=lambda kv: kv[0].lower()):
                if not gen_dir.is_dir() or gen_dir.is_symlink():
                    continue
                base_resolved = gen_dir.resolve()
                if not base_resolved.is_relative_to(self.root):
                    continue
                for dirpath, dirnames, filenames in os.walk(base_resolved, followlinks=False):
                    base = Path(dirpath)
                    dirnames[:] = [
                        d
                        for d in dirnames
                        if not d.startswith(".")
                        and not (base / d).is_symlink()
                        and (self.allowed_lane != "open" or d.lower() not in ("hidden", "private"))
                    ]
                    for name in filenames:
                        if not name.lower().endswith(".md"):
                            continue
                        p = base / name
                        if p.is_symlink():
                            continue
                        resolved = p.resolve()
                        if resolved.is_relative_to(base_resolved):
                            rel = PurePosixPath(mach) / PurePosixPath(
                                resolved.relative_to(base_resolved).as_posix()
                            )
                            found.append((rel, resolved))
            return found

        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = [
                d
                for d in dirnames
                if not d.startswith(".")
                and not (base / d).is_symlink()
                and (self.allowed_lane != "open" or d.lower() not in ("hidden", "private"))
            ]
            for name in filenames:
                if not name.lower().endswith(".md"):
                    continue
                p = base / name
                if p.is_symlink():
                    continue
                resolved = p.resolve()
                if resolved.is_relative_to(self.root):
                    rel_p = PurePosixPath(resolved.relative_to(self.root).as_posix())
                    found.append((rel_p, resolved))
        return found

    def list_days(self, *, machine: str | None = None, limit: int = 30) -> dict[str, Any]:
        cap = max(1, min(_as_int(limit, "limit"), 100))
        rows: list[dict[str, str]] = []
        for rel, p in self._iter_md():
            parts = rel.parts
            if len(parts) == 3 and parts[1] == "days" and _DAY_RE.match(p.stem):
                mach = parts[0]
                if machine and mach.lower() != machine.lower():
                    continue
                rows.append({"day": p.stem, "machine": mach, "path": rel.as_posix()})
        rows.sort(key=lambda r: (r["day"], r["machine"]), reverse=True)
        return {"days": rows[:cap], "total": len(rows)}

    def search_transcripts(
        self,
        *,
        query: str | None = None,
        project: str | None = None,
        harness: str | None = None,
        machine: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_delegated: bool = False,
        limit: int = 15,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        cap = max(1, min(_as_int(limit, "limit"), MAX_SEARCH_LIMIT))
        terms = [t.lower() for t in (query or "").split() if t.strip()]
        proj_q = (project or "").strip().lower()
        harn_q = (harness or "").strip().lower()
        mach_q = (machine or "").strip().lower()
        matches: list[dict[str, Any]] = []
        truncated_by_budget = False

        for rel, p in self._iter_md():
            if deadline is not None and time.monotonic() >= deadline:
                truncated_by_budget = True
                break
            parts = rel.parts
            if len(parts) >= 2 and parts[1] == "days":
                continue
            if not include_delegated and "delegated" in parts:
                continue
            if mach_q and parts[0].lower() != mach_q:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            meta, title, body_start_line = _parse_header(text)
            if proj_q and proj_q not in meta.get("project", "").lower():
                continue
            if harn_q and meta.get("harness", "").lower() != harn_q:
                continue
            if not _matches_dates(meta, date_from, date_to):
                continue
            snippets: list[dict[str, Any]] = []
            if terms:
                lower_all = text.lower()
                if not all(t in lower_all for t in terms):
                    continue
                snippets = _extract_snippets(text, terms, start_after=body_start_line)
            matches.append({
                "path": rel.as_posix(),
                "title": title,
                "machine": meta.get("machine") or parts[0],
                "project": meta.get("project", "unknown"),
                "harness": meta.get("harness", "unknown"),
                "first_activity": meta.get("first_activity", "unknown"),
                "last_activity": meta.get("last_activity", "unknown"),
                "days": meta.get("days", []),
                "turns": meta.get("turns", ""),
                "snippets": snippets,
            })

        matches.sort(key=lambda m: (str(m["last_activity"]), m["path"]), reverse=True)
        out: dict[str, Any] = {"matches": matches[:cap], "total_matches": len(matches)}
        if truncated_by_budget:
            out["partial"] = True
        return out

    def read_transcript(
        self, *, path: str, start_line: int = 1, num_lines: int = 120
    ) -> dict[str, Any]:
        target, logical_rel = self._safe_path(path)
        start = max(1, _as_int(start_line, "start_line"))
        count = max(1, min(_as_int(num_lines, "num_lines"), MAX_READ_LINES))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        window = lines[start - 1 : start - 1 + count]
        rendered: list[str] = []
        used = 0
        truncated = (start - 1 + len(window)) < total
        for idx, line in enumerate(window, start=start):
            entry = f"{idx}: {line}"
            if used + len(entry) + 1 > MAX_READ_CHARS and rendered:
                truncated = True
                break
            rendered.append(entry)
            used += len(entry) + 1
        end_line = start + len(rendered) - 1 if rendered else start - 1
        return {
            "path": logical_rel.as_posix(),
            "start_line": start,
            "end_line": end_line,
            "total_lines": total,
            "truncated": truncated,
            "content": "\n".join(rendered),
        }

    def query_events(
        self,
        *,
        query: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        event_role: str | None = None,
        invocation_kind: str | None = None,
        tool_name: str | None = None,
        skill_name: str | None = None,
        mcp_server: str | None = None,
        plugin_name: str | None = None,
        subagent_target: str | None = None,
        model: str | None = None,
        harness: str | None = None,
        project: str | None = None,
        machine: str | None = None,
        conv_id: str | None = None,
        is_error: bool | None = None,
        include_delegated: bool = False,
        limit: int = 20,
        offset: int = 0,
        max_chars_per_event: int = 800,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        cap = max(1, min(_as_int(limit, "limit"), MAX_SEARCH_LIMIT))
        off = max(0, min(_as_int(offset, "offset"), 2000))
        chars = max(100, min(_as_int(max_chars_per_event, "max_chars_per_event"), 4000))
        inc_del = _as_bool(include_delegated, "include_delegated")
        err_flag = None if is_error is None else _as_bool(is_error, "is_error")
        return query_telemetry_events(
            self.root,
            query=_as_opt_str(query, "query"),
            date_from=_as_opt_str(date_from, "date_from"),
            date_to=_as_opt_str(date_to, "date_to"),
            event_role=_as_opt_str(event_role, "event_role"),
            invocation_kind=_as_opt_str(invocation_kind, "invocation_kind"),
            tool_name=_as_opt_str(tool_name, "tool_name"),
            skill_name=_as_opt_str(skill_name, "skill_name"),
            mcp_server=_as_opt_str(mcp_server, "mcp_server"),
            plugin_name=_as_opt_str(plugin_name, "plugin_name"),
            subagent_target=_as_opt_str(subagent_target, "subagent_target"),
            model=_as_opt_str(model, "model"),
            harness=_as_opt_str(harness, "harness"),
            project=_as_opt_str(project, "project"),
            machine=_as_opt_str(machine, "machine"),
            conv_id=_as_opt_str(conv_id, "conv_id"),
            is_error=err_flag,
            include_delegated=inc_del,
            limit=cap,
            offset=off,
            max_chars_per_event=chars,
            expected_lane=self.allowed_lane,
            machine_dirs=self._resolve_machine_dirs(),
            deadline=deadline,
        )

    def summarize_telemetry(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        project: str | None = None,
        harness: str | None = None,
        machine: str | None = None,
        model: str | None = None,
        include_delegated: bool = False,
        top_k: int = 15,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        k_cap = max(1, min(_as_int(top_k, "top_k"), 50))
        inc_del = _as_bool(include_delegated, "include_delegated")
        return summarize_telemetry_root(
            self.root,
            date_from=_as_opt_str(date_from, "date_from"),
            date_to=_as_opt_str(date_to, "date_to"),
            project=_as_opt_str(project, "project"),
            harness=_as_opt_str(harness, "harness"),
            machine=_as_opt_str(machine, "machine"),
            model=_as_opt_str(model, "model"),
            include_delegated=inc_del,
            top_k=k_cap,
            expected_lane=self.allowed_lane,
            machine_dirs=self._resolve_machine_dirs(),
            deadline=deadline,
        )


def _parse_header(text: str) -> tuple[dict[str, Any], str, int]:
    lines = text.splitlines()
    meta: dict[str, Any] = {}
    body_start = 1
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 40)):
            if lines[i].strip() == "---":
                body_start = i + 2
                break
            if ":" in lines[i]:
                k, v = lines[i].split(":", 1)
                key, val = k.strip(), v.strip()
                if key == "days" and val.startswith("[") and val.endswith("]"):
                    meta[key] = [d.strip() for d in val[1:-1].split(",") if d.strip()]
                else:
                    meta[key] = val
    title = ""
    for line in lines[max(0, body_start - 1) : body_start + 10]:
        if line.startswith("# "):
            title = line[2:].strip()[:200]
            break
    return meta, title, body_start


def _matches_dates(meta: dict[str, Any], date_from: str | None, date_to: str | None) -> bool:
    if not date_from and not date_to:
        return True
    days = meta.get("days")
    if not isinstance(days, list) or not days:
        first = str(meta.get("first_activity", ""))[:10]
        days = [first] if _DAY_RE.match(first) else []
    if not days:
        return False
    for day in days:
        if date_from and day < date_from:
            continue
        if date_to and day > date_to:
            continue
        return True
    return False


def _extract_snippets(text: str, terms: list[str], *, start_after: int) -> list[dict[str, Any]]:
    snippets: list[dict[str, Any]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if idx < start_after:
            continue
        low = line.lower()
        if any(t in low for t in terms):
            snippets.append({"line": idx, "text": line.strip()[:MAX_SNIPPET_CHARS]})
            if len(snippets) >= 3:
                break
    return snippets


def _valid_rpc_id(value: Any) -> bool:
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _handle_one_rpc(
    store: TranscriptStore,
    payload: Any,
    *,
    deadline: float | None = None,
    extra_tools: Sequence[dict[str, Any]] = (),
    extra_tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return _rpc_error(None, -32600, "Invalid Request")
    has_id = "id" in payload
    msg_id = payload.get("id")
    if has_id and not _valid_rpc_id(msg_id):
        return _rpc_error(None, -32600, "Invalid Request")
    method = payload.get("method")
    if not isinstance(method, str) or not method:
        return _rpc_error(msg_id if has_id else None, -32600, "Invalid Request")
    if not has_id:
        return None  # JSON-RPC 2.0 §4.1: notifications MUST NOT receive a response
    raw_params = payload.get("params")
    if raw_params is not None and not isinstance(raw_params, dict):
        return _rpc_error(msg_id, -32602, "Invalid params")
    params = raw_params or {}

    if method == "initialize":
        req_ver = params.get("protocolVersion")
        ver = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return _rpc_result(msg_id, {
            "protocolVersion": ver,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return _rpc_result(msg_id, {})
    if method == "tools/list":
        tools_out = list(TOOLS) + list(extra_tools) if extra_tools else TOOLS
        return _rpc_result(msg_id, {"tools": tools_out})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") if "arguments" in params else {}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _rpc_error(msg_id, -32602, "arguments must be an object")
        if deadline is not None and time.monotonic() >= deadline:
            return _rpc_error(msg_id, -32000, "Request time budget exceeded")
        acquired = False
        if name in _HEAVY_TOOLS:
            wait_s = _HEAVY_TOOL_ACQUIRE_TIMEOUT_S
            if deadline is not None:
                wait_s = max(0.0, min(wait_s, deadline - time.monotonic()))
            acquired = _HEAVY_TOOL_SEM.acquire(timeout=wait_s)
            if not acquired:
                return _rpc_error(msg_id, -32000, "Server busy: too many concurrent queries")
        try:
            if name == "list_days":
                data = store.list_days(
                    machine=args.get("machine"),
                    limit=args.get("limit", 30),
                )
            elif name == "search_transcripts":
                inc_del = args.get("include_delegated", False)
                if not isinstance(inc_del, bool):
                    raise ValueError("include_delegated must be a boolean")
                data = store.search_transcripts(
                    query=args.get("query"),
                    project=args.get("project"),
                    harness=args.get("harness"),
                    machine=args.get("machine"),
                    date_from=args.get("date_from"),
                    date_to=args.get("date_to"),
                    include_delegated=inc_del,
                    limit=args.get("limit", 15),
                    deadline=deadline,
                )
            elif name == "read_transcript":
                data = store.read_transcript(
                    path=args.get("path", ""),
                    start_line=args.get("start_line", 1),
                    num_lines=args.get("num_lines", 120),
                )
            elif name == "query_events":
                data = store.query_events(
                    query=args.get("query"),
                    date_from=args.get("date_from"),
                    date_to=args.get("date_to"),
                    event_role=args.get("event_role"),
                    invocation_kind=args.get("invocation_kind"),
                    tool_name=args.get("tool_name"),
                    skill_name=args.get("skill_name"),
                    mcp_server=args.get("mcp_server"),
                    plugin_name=args.get("plugin_name"),
                    subagent_target=args.get("subagent_target"),
                    model=args.get("model"),
                    harness=args.get("harness"),
                    project=args.get("project"),
                    machine=args.get("machine"),
                    conv_id=args.get("conv_id"),
                    is_error=args.get("is_error"),
                    include_delegated=args.get("include_delegated", False),
                    limit=args.get("limit", 20),
                    offset=args.get("offset", 0),
                    max_chars_per_event=args.get("max_chars_per_event", 800),
                    deadline=deadline,
                )
            elif name == "summarize_telemetry":
                data = store.summarize_telemetry(
                    date_from=args.get("date_from"),
                    date_to=args.get("date_to"),
                    project=args.get("project"),
                    harness=args.get("harness"),
                    machine=args.get("machine"),
                    model=args.get("model"),
                    include_delegated=args.get("include_delegated", False),
                    top_k=args.get("top_k", 15),
                    deadline=deadline,
                )
            elif name in ("recall_transcripts", "recall_evidence"):
                evidence = name == "recall_evidence"
                if evidence and set(args) != {"query"}:
                    raise ValueError("recall_evidence accepts only query")
                from aitopsy.recall import discover_lane_machine_dirs, recall_conversations

                q = args.get("query")
                if not isinstance(q, str) or not q.strip():
                    raise ValueError("query must be a non-empty string")
                if evidence and len(q) > 512:
                    raise ValueError("query exceeds 512 characters")
                machine_dirs = store._resolve_machine_dirs()
                mdirs = (discover_lane_machine_dirs(store.root) if machine_dirs is None
                         else machine_dirs)
                data = recall_conversations(
                    mdirs,
                    q,
                    allowed_lane=store.allowed_lane,
                    project=args.get("project") if isinstance(args.get("project"), str) else None,
                    project_only=bool(args.get("project_only", False)),
                    limit=5 if evidence else int(args.get("limit", 2)),
                    exclude_conv_ids={
                        str(c)
                        for c in (args.get("exclude_conv_ids") or [])
                        if isinstance(c, str)
                    },
                    exclude_session_ids={
                        str(s)
                        for s in (args.get("exclude_session_ids") or [])
                        if isinstance(s, str)
                    },
                    explain=bool(args.get("explain", False)),
                )
                if evidence:
                    from aitopsy.recall_evidence import evidence_hits, probes

                    events = []
                    partial = False
                    if data["hits"]:
                        for result in query_event_probes(
                            store.root, probes(q), expected_lane=store.allowed_lane,
                            machine_dirs=machine_dirs, deadline=deadline,
                        ):
                            partial |= bool(result.get("partial"))
                            events.extend(result["events"])
                    data = {
                        "hits": evidence_hits(q, data["hits"], events),
                        "abstained": data["abstained"],
                        "partial": partial,
                    }
            elif extra_tool_handler is not None and any(
                t.get("name") == name for t in extra_tools
            ):
                data = extra_tool_handler(str(name), args)
            else:
                return _rpc_error(msg_id, -32601, f"Unknown tool: {name}")
        except (UsageError, PolicyBlockedError, TypeError, ValueError) as exc:
            return _rpc_result(msg_id, {
                "content": [{"type": "text", "text": f"Error: {exc}"}],
                "isError": True,
            })
        finally:
            if acquired:
                _HEAVY_TOOL_SEM.release()
        return _rpc_result(msg_id, {
            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
            "isError": False,
        })
    return _rpc_error(msg_id, -32601, f"Method not found: {method}")


def handle_rpc(
    store: TranscriptStore,
    payload: Any,
    *,
    deadline: float | None = None,
    extra_tools: Sequence[dict[str, Any]] = (),
    extra_tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any] | list[Any] | None:
    """Process one JSON-RPC 2.0 MCP message or batch; returns ``None`` for notifications."""
    if isinstance(payload, list):
        if not payload or len(payload) > MAX_BATCH_SIZE:
            return _rpc_error(None, -32600, "Invalid Request")
        replies = [
            r
            for item in payload
            if (
                r := _handle_one_rpc(
                    store,
                    item,
                    deadline=deadline,
                    extra_tools=extra_tools,
                    extra_tool_handler=extra_tool_handler,
                )
            )
            is not None
        ]
        return replies or None
    return _handle_one_rpc(
        store,
        payload,
        deadline=deadline,
        extra_tools=extra_tools,
        extra_tool_handler=extra_tool_handler,
    )


def _rpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _rpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _serialize_bounded_rpc(body: dict[str, Any] | list[Any]) -> tuple[bytes, bool]:
    """Serialize ``body`` as UTF-8 JSON capped strictly at :data:`MAX_RESPONSE_BYTES`."""
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    if len(raw) <= MAX_RESPONSE_BYTES:
        return raw, False
    if isinstance(body, list):
        err_body: dict[str, Any] | list[Any] = [
            _rpc_error(
                item.get("id") if isinstance(item, dict) else None,
                -32000,
                "Batch response exceeds 256 KiB limit",
            )
            for item in body
        ]
    else:
        req_id = body.get("id") if isinstance(body, dict) else None
        err_body = _rpc_error(req_id, -32000, "Response exceeds 256 KiB limit")
    raw = json.dumps(err_body, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        fallback = _rpc_error(None, -32000, "Response exceeds 256 KiB limit")
        raw = json.dumps(fallback, ensure_ascii=False).encode("utf-8")
    return raw, True


def _host_only(header_value: str) -> str:
    val = header_value.strip().lower()
    if val.startswith("["):
        return val.split("]", 1)[0].lstrip("[")
    return val.split(":", 1)[0]


def make_http_server(
    store: TranscriptStore,
    host: str,
    port: int,
    *,
    cf_access: CfAccessVerifier | None = None,
    allowed_hosts: tuple[str, ...] = (),
    allow_unauthenticated_loopback: bool = False,
) -> ThreadingHTTPServer:
    """Create a Streamable HTTP MCP server gated by Cloudflare Zero Trust Access JWT."""
    if cf_access is None and not (allow_unauthenticated_loopback and host in _LOOPBACK_HOSTS):
        raise UsageError(
            "Cloudflare Access config required (--cf-access-config); refusing to "
            "start an unauthenticated HTTP MCP server"
        )
    extra_hosts = [h.strip().lower() for h in allowed_hosts if h.strip()]
    if cf_access is not None and cf_access.cfg.hostname:
        extra_hosts.append(cf_access.cfg.hostname)
    permitted_hosts = frozenset({*_LOOPBACK_HOSTS, host.lower(), *extra_hosts})

    class _Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(SOCKET_TIMEOUT_S)

        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet by default; never log JWTs or headers

        def _send_json(
            self,
            status: int,
            body: dict[str, Any] | list[Any] | None,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            if body is None:
                raw, exceeded = b"", False
            else:
                raw, exceeded = _serialize_bounded_rpc(body)
            if exceeded:
                status = HTTPStatus.OK
            self.send_response(status)
            if body is not None:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def _check_host_and_origin(self) -> bool:
            req_host = self.headers.get("Host", "")
            if not req_host or _host_only(req_host) not in permitted_hosts:
                self._send_json(HTTPStatus.MISDIRECTED_REQUEST, {"error": "invalid host"})
                return False
            origin = self.headers.get("Origin", "").strip()
            if origin:
                origin_host = (urlparse(origin).hostname or "").lower()
                if origin_host not in permitted_hosts:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden origin"})
                    return False
            return True

        def do_GET(self) -> None:
            if not self._check_host_and_origin():
                return
            if urlsplit(self.path).path == "/mcp":
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "POST /mcp only"})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_host_and_origin():
                return
            if urlsplit(self.path).path != "/mcp":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            if cf_access is not None:
                jwt_hdr = (self.headers.get("Cf-Access-Jwt-Assertion") or "").strip()
                if cf_access.verify(jwt_hdr) is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large or empty"}
                )
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.OK, _rpc_error(None, -32700, "Parse error"))
                return
            reply = handle_rpc(store, payload, deadline=time.monotonic() + MCP_HTTP_BUDGET_S)
            if reply is None:
                self._send_json(HTTPStatus.ACCEPTED, None)
            else:
                self._send_json(HTTPStatus.OK, reply)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_stdio(
    store: TranscriptStore,
    *,
    inp: TextIO | None = None,
    out: TextIO | None = None,
) -> int:
    """Serve newline-delimited UTF-8 JSON-RPC MCP requests over stdio (LF-framed)."""
    wrapped_in: io.TextIOWrapper | None = None
    wrapped_out: io.TextIOWrapper | None = None
    if inp is not None:
        reader: TextIO = inp
    elif hasattr(sys.stdin, "buffer"):
        wrapped_in = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
        reader = wrapped_in
    else:
        reader = sys.stdin

    if out is not None:
        writer: TextIO = out
    elif hasattr(sys.stdout, "buffer"):
        wrapped_out = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", newline="\n", write_through=True
        )
        writer = wrapped_out
    else:
        writer = sys.stdout

    try:
        for line in reader:
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                reply: dict[str, Any] | list[Any] | None = _rpc_error(None, -32700, "Parse error")
            else:
                reply = handle_rpc(store, payload, deadline=time.monotonic() + MCP_HTTP_BUDGET_S)
            if reply is not None:
                raw_reply, _ = _serialize_bounded_rpc(reply)
                writer.write(raw_reply.decode("utf-8") + "\n")
                writer.flush()
    finally:
        if wrapped_in is not None:
            wrapped_in.detach()
        if wrapped_out is not None:
            wrapped_out.detach()
    return 0


def run_transcripts_mcp(args: Any, _ctx: Any, *, err: TextIO | None = None) -> int:
    """CLI entry point for ``aitopsy transcripts-mcp``."""
    err_out = err if err is not None else sys.stderr
    root = Path(args.root).expanduser()
    if not root.is_dir():
        raise UsageError(f"transcripts directory not found: {root}")
    store = TranscriptStore(root)
    if getattr(args, "stdio", False):
        return serve_stdio(store)
    host = getattr(args, "host", "127.0.0.1")
    port = int(getattr(args, "port", 8110))
    allow_unauth = bool(getattr(args, "allow_unauthenticated_loopback", False))
    cf_access: CfAccessVerifier | None = None
    if not allow_unauth:
        cfg_file = Path(
            getattr(args, "cf_access_config", None) or "~/.config/aitopsy/cf-access.json"
        )
        cf_access = CfAccessVerifier(load_cf_access_config(cfg_file))
    allowed_hosts = tuple(getattr(args, "allowed_hosts", None) or ())
    server = make_http_server(
        store,
        host,
        port,
        cf_access=cf_access,
        allowed_hosts=allowed_hosts,
        allow_unauthenticated_loopback=allow_unauth,
    )
    err_out.write(
        f"aitopsy transcripts-mcp listening on http://{host}:{port}/mcp (root={store.root})\n"
    )
    err_out.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = [
    "TOOLS",
    "TranscriptStore",
    "handle_rpc",
    "make_http_server",
    "run_transcripts_mcp",
    "serve_stdio",
]
