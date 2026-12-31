"""Conversation telemetry, structured invocation taxonomy, and lane-isolated SQLite analytics.

Pure Python 3.11+ standard library only. Operates post-``normalize_batch`` so Stage-0
``turn_fingerprint``, ``material_meta``, ``SpanRef``, and board invariants ``I1``-``I18``
remain unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.errors import PolicyBlockedError, UsageError

if TYPE_CHECKING:
    from aitopsy.domain.evidence import CanonicalEvent, Occurrence
    from aitopsy.evidence.normalization_types import (
        NormalizedConversation,
        RawConversation,
        RawTurn,
    )


def sanitize(value: str, **kwargs: Any) -> Any:
    """Load writer-only masking policy on first use, keeping the local reader lightweight."""
    from aitopsy.policy.pii import sanitize as mask

    return mask(value, **kwargs)


_DEFAULT_SANITIZE = sanitize

TELEMETRY_APP_ID = 0x41545059  # "ATPY"
TELEMETRY_SCHEMA_VERSION = 1
TELEMETRY_DB_NAME = "telemetry.sqlite"
TELEMETRY_MANIFEST_NAME = ".telemetry.manifest.json"
DETAIL_MODES = ("prose", "full")
EVENT_ROLES = (
    "user",
    "assistant",
    "reasoning",
    "tool_call",
    "tool_result",
    "peer_agent",
    "system",
)
INVOCATION_KINDS = (
    "builtin_tool",
    "mcp_tool",
    "skill_invoke",
    "plugin_hook",
    "subagent_spawn",
)
BOARD_FACET_KEYS = (
    "model",
    "invocation_kind",
    "tool_name",
    "mcp_server",
    "skill_name",
    "plugin_name",
    "subagent_target",
)

_SQLITE_MAGIC = b"SQLite format 3\x00"
_SIDECARS = ("-wal", "-shm", "-journal")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_MACHINE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
_DASHED_IPV4_RE = re.compile(r"^\d{1,3}(?:-\d{1,3}){3}$")
_CALL_PREFIX_RE = re.compile(r"^([A-Za-z0-9_.:/-]{1,160})\((.*)\)\s*$", re.DOTALL)
_RAW_RECEIPT_RE = re.compile(r"; raw sha256:[0-9a-f]{16} chars \d+-\d+")
_SKILL_PATH_RE = re.compile(
    r"(?:^|[/\\])(?:skills[/\\](?P<skill>[A-Za-z0-9._-]{1,80})[/\\]SKILL\.md"
    r"|\.claude[/\\]commands[/\\](?P<cmd>[A-Za-z0-9._-]{1,80})\.md)$",
    re.IGNORECASE,
)
_CMD_TAG_RE = re.compile(r"<command-name>\s*/?([a-zA-Z][a-zA-Z0-9_:-]{1,63})\s*</command-name>")
_SLASH_CMD_RE = re.compile(r"^\s*/([a-zA-Z][a-zA-Z0-9_:-]{1,63})(?:\s|$)")
_HOOK_CMD_RE = re.compile(
    r"(?:^|[\s\"'=/\\])(?:\.claude[/\\]hooks|\.claude-plugin)[/\\]([A-Za-z0-9._-]{1,80})"
)
_READ_TOOLS = frozenset(
    {
        "Read",
        "read",
        "read_file",
        "view_file",
        "open_file",
        "cat",
    }
)
_READ_SHELL_RE = re.compile(
    r"^\s*(?:cat|head|tail|sed|less|bat|Get-Content)\b.*?(\S+(?:SKILL\.md|\.claude[/\\]commands[/\\]\S+\.md))",
    re.IGNORECASE,
)
_SUBAGENT_SPAWN_TOOLS = frozenset(
    {
        "Task",
        "Agent",
        "invoke_subagent",
        "spawn_agent",
        "delegate_task",
        "subagent",
    }
)
_SKILL_TOOLS = frozenset({"Skill", "use_skill", "activate_skill"})
_MCP_WRAPPER_TOOLS = frozenset({"call_mcp_tool", "read_resource", "list_resources"})
_PROSE_ONLY_STORES = frozenset({"aider", "vscode_chat", "generic_export"})
_BUILTIN_SLASH = frozenset(
    {
        "private",
        "help",
        "clear",
        "compact",
        "exit",
        "quit",
        "login",
        "logout",
        "status",
        "model",
        "models",
        "config",
        "cost",
        "doctor",
        "init",
        "memory",
        "permissions",
        "pr-comments",
        "review",
        "terminal-setup",
        "vim",
        "bug",
        "resume",
        "diff",
        "undo",
        "redo",
        "share",
        "new",
        "reset",
        "mcp",
        "hooks",
        "agents",
        "theme",
        "ide",
        "add-dir",
        "release-notes",
        "listen",
        "fast",
        # Common POSIX / Windows root path segments so `/home/...` never matches as a skill
        "home",
        "mnt",
        "tmp",
        "var",
        "etc",
        "usr",
        "opt",
        "dev",
        "proc",
        "sys",
        "root",
        "bin",
        "sbin",
        "lib",
        "lib64",
        "srv",
        "run",
        "Users",
        "Windows",
        "wsl",
        "Applications",
        "Volumes",
        "Library",
    }
)
_STATUS_MAP = {
    "completed": "completed",
    "complete": "completed",
    "done": "completed",
    "success": "succeeded",
    "succeeded": "succeeded",
    "ok": "succeeded",
    "error": "failed",
    "errored": "failed",
    "failed": "failed",
    "failure": "failed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "aborted": "cancelled",
    "interrupted": "cancelled",
    "timeout": "timeout",
    "timed_out": "timeout",
    "running": "incomplete",
    "in_progress": "incomplete",
    "pending": "incomplete",
    "incomplete": "incomplete",
}

def _fts5_supported() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _t USING fts5(x)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


FTS5_AVAILABLE = _fts5_supported()


@dataclass(frozen=True, slots=True)
class TelemetryEvent:
    turn_index: int
    ts_utc: str | None
    local_ts: str | None
    local_day: str | None
    event_role: str
    author_kind: str
    message_kind: str
    model: str | None
    model_observed: bool
    invocation_kind: str | None
    tool_name: str | None
    mcp_server: str | None
    skill_name: str | None
    plugin_name: str | None
    subagent_target: str | None
    tool_call_id: str | None
    command: str | None
    target_path: str | None
    exit_code: int | None
    is_error: bool | None
    tool_status: str | None
    err_sig: str | None
    char_len: int
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cache_read_tokens: int | None
    text: str


@dataclass(frozen=True, slots=True)
class ConversationTelemetry:
    conv_id: str
    rel_path: str
    title: str
    harness: str
    project: str
    workspace: str
    machine: str
    delegated: bool
    first_ts_utc: str | None
    last_ts_utc: str | None
    first_day: str | None
    last_day: str | None
    models: tuple[str, ...]
    skills: tuple[str, ...]
    mcp_servers: tuple[str, ...]
    plugins: tuple[str, ...]
    tools: tuple[str, ...]
    subagents: tuple[str, ...]
    user_turns: int
    assistant_turns: int
    reasoning_turns: int
    reasoning_chars: int
    tool_calls: int
    tool_errors: int
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cache_read_tokens: int | None
    events: tuple[TelemetryEvent, ...]


@dataclass(frozen=True, slots=True)
class _CallFacet:
    invocation_kind: str | None
    tool_name: str | None
    mcp_server: str | None
    skill_name: str | None
    plugin_name: str | None
    subagent_target: str | None
    model: str | None
    model_observed: bool


def zoned_instant(
    ts: str | None, zone: tzinfo
) -> tuple[datetime | None, str | None, str | None, str | None]:
    """Parse ``ts`` only when it carries an explicit UTC offset; return local & UTC forms."""
    if not isinstance(ts, str) or not ts.strip():
        return None, None, None, None
    try:
        stamp = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None, None, None, None
    if stamp.tzinfo is None:
        return None, None, None, None
    utc_dt = stamp.astimezone(UTC)
    # _SystemLocalZone resolves historical DST when astimezone() is called with no arg.
    local_dt = (
        stamp.astimezone() if type(zone).__name__ == "_SystemLocalZone" else stamp.astimezone(zone)
    )
    return (
        local_dt,
        utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        local_dt.isoformat(timespec="seconds"),
        local_dt.strftime("%Y-%m-%d"),
    )


def _cap_clean(
    value: Any, *, limit: int = 120, hosts: bool = True, secrets: bool = True
) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not hosts and not secrets:
        return cleaned[:limit].strip() or None
    masked = sanitize(cleaned, hosts=hosts, secrets=secrets).text.strip()
    if not masked:
        return None
    if len(masked) > limit:
        masked = sanitize(masked[:limit], hosts=hosts, secrets=secrets).text.strip()
    return masked or None


_MAX_SQL_TOKENS = 1 << 62


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_SQL_TOKENS:
        return value
    return None


def _parse_call_text(text: str) -> tuple[str | None, dict[str, Any]]:
    match = _CALL_PREFIX_RE.match(text.strip())
    if not match:
        return None, {}
    name, raw_args = match.group(1).strip(), match.group(2).strip()
    if raw_args.startswith("{") and raw_args.endswith("}"):
        with contextlib.suppress(ValueError, RecursionError):
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return name, parsed
    return name, {}


def _is_eligible_reasoning(event: CanonicalEvent, raw_turn: RawTurn | None) -> bool:
    """True only for positively verified assistant reasoning (never hidden non-thinking rows)."""
    from aitopsy.domain.evidence import AuthorKind, MessageKind

    if event.kind is not MessageKind.THINKING or event.author is not AuthorKind.ASSISTANT:
        return False
    if raw_turn is None:
        return False
    if raw_turn.role not in ("assistant", "model", "gemini"):
        return False
    rmeta = raw_turn.meta or {}
    if (
        rmeta.get("hidden")
        or (raw_turn.transport or {}).get("isMeta")
        or rmeta.get("genuine_thinking") is False
        or rmeta.get("unknown_block")
        or rmeta.get("unknown_step")
        or rmeta.get("truncated")
        or rmeta.get("unparseable")
    ):
        return False
    btypes = rmeta.get("block_types")
    type_labels = [
        *(
            [rmeta[k]]
            for k in ("content_type", "part_type", "item_type", "step_type")
            if isinstance(rmeta.get(k), str)
        ),
        *([[t] for t in btypes if isinstance(t, str)] if isinstance(btypes, list | tuple) else []),
    ]
    if any(
        re.sub(r"[^a-z0-9]", "", lbl[0].lower()).startswith("redacted") for lbl in type_labels
    ):
        return False
    if rmeta.get("genuine_thinking") is True:
        return True
    if isinstance(btypes, list | tuple) and any(
        str(t).lower() in ("thinking", "reasoning", "thought") for t in btypes
    ):
        return True
    return bool(
        rmeta.get("thinking") is True
        or rmeta.get("part_type") == "reasoning"
        or rmeta.get("item_type") == "reasoning"
    )


def _extract_subagent_target(args: Mapping[str, Any], raw_meta: Mapping[str, Any]) -> str | None:
    target = args.get("target")
    if isinstance(target, Mapping):
        prov = target.get("providerInstanceId") or target.get("provider")
        mdl = target.get("model")
        if isinstance(prov, str) and isinstance(mdl, str) and prov.strip() and mdl.strip():
            return f"{prov.strip()}/{mdl.strip()}"
        if isinstance(mdl, str) and mdl.strip():
            return mdl.strip()
    for key in (
        "subagent_type",
        "TypeName",
        "agent_type",
        "agentType",
        "model",
        "Model",
        "Role",
        "role",
        "name",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    child = raw_meta.get("child_thread_id")
    if isinstance(child, str) and child.strip():
        return child.strip()
    return None


def _skill_from_path(path: str | None) -> str | None:
    if not path:
        return None
    norm = path.strip().replace("\\", "/")
    match = _SKILL_PATH_RE.search(norm)
    if not match:
        return None
    return match.group("skill") or match.group("cmd")


def _classify_user_skill(event: CanonicalEvent, raw_turn: RawTurn | None) -> str | None:
    from aitopsy.domain.evidence import AuthorKind

    if event.author is not AuthorKind.HUMAN_TYPED:
        return None
    if raw_turn is not None and (
        (raw_turn.meta or {}).get("mixed_transport")
        or (raw_turn.meta or {}).get("pasted_contents")
        or (raw_turn.transport or {}).get("role_guess")
    ):
        return None
    text = event.text or ""
    tag = _CMD_TAG_RE.search(text)
    slug = tag.group(1) if tag else None
    if slug is None:
        lead = _SLASH_CMD_RE.match(text)
        if lead:
            first_token = text.lstrip().split(None, 1)[0]
            # Reject multi-segment paths like `/foo/bar` or `/foo.txt`
            if "/" in first_token[1:] or "\\" in first_token or "." in first_token:
                return None
            slug = lead.group(1)
    if not slug or slug in _BUILTIN_SLASH or slug.lower() in _BUILTIN_SLASH:
        return None
    return slug


def _classify_invocation(
    event: CanonicalEvent,
    raw_turn: RawTurn | None,
    harness: str,
    *,
    hosts: bool,
    secrets: bool,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
    """Return ``(invocation_kind, tool_name, mcp_server, skill, plugin, subagent_target)``."""
    from aitopsy.domain.evidence import AuthorKind

    rmeta = (raw_turn.meta if raw_turn else None) or {}
    bmeta = event.blocks[0].meta if event.blocks else {}

    # 1. Explicit hook / plugin markers on system/meta or tool records
    itype = str(rmeta.get("item_type") or "")
    hook_names = rmeta.get("hook_names")
    if itype == "hookPrompt":
        return "plugin_hook", None, None, None, "hookPrompt", None
    if isinstance(hook_names, list) and hook_names:
        hname = _cap_clean(str(hook_names[0]), limit=120, hosts=hosts, secrets=secrets)
        return "plugin_hook", None, None, None, hname or "hook", None
    subtype = str(rmeta.get("subtype") or "")
    if subtype.endswith("_hook_summary") or rmeta.get("hook_event_name"):
        pname = _cap_clean(
            str(rmeta.get("hook_event_name") or subtype), limit=120, hosts=hosts, secrets=secrets
        )
        return "plugin_hook", None, None, None, pname or "hook", None

    # 2. Typed human slash-skill invocation
    if event.author is AuthorKind.HUMAN_TYPED:
        user_skill = _classify_user_skill(event, raw_turn)
        if user_skill:
            clean_skill = _cap_clean(user_skill, limit=80, hosts=hosts, secrets=secrets)
            if clean_skill:
                return "skill_invoke", None, None, clean_skill, None, None
        return None, None, None, None, None, None

    # 3. Prose-only harnesses never infer tool calls from assistant prose
    is_tool_event = (
        event.author is AuthorKind.TOOL_CALL
        or (
            event.author is AuthorKind.TOOL_RESULT
            and bool(
                rmeta.get("tool")
                or bmeta.get("tool")
                or rmeta.get("command")
                or bmeta.get("command")
            )
        )
        or (
            event.author is AuthorKind.ASSISTANT
            and harness not in _PROSE_ONLY_STORES
            and bool(rmeta.get("tool") or bmeta.get("tool"))
        )
    )
    if not is_tool_event:
        if itype == "subAgentActivity":
            tgt = _cap_clean(rmeta.get("child_thread_id"), limit=120, hosts=hosts, secrets=secrets)
            return "subagent_spawn", "subagent", None, None, None, tgt
        return None, None, None, None, None, None

    parsed_name, args = _parse_call_text(event.text or "")
    raw_tool = str(bmeta.get("tool") or rmeta.get("tool") or parsed_name or "").strip()
    command = str(bmeta.get("command") or rmeta.get("command") or args.get("command") or "").strip()
    target_path = str(
        bmeta.get("path")
        or rmeta.get("path")
        or args.get("Path")
        or args.get("file_path")
        or args.get("path")
        or args.get("filePath")
        or ""
    ).strip()

    # Check MCP invocations first
    typed_mcp_srv = rmeta.get("mcp_server")
    if isinstance(typed_mcp_srv, str) and typed_mcp_srv.strip():
        srv = _cap_clean(typed_mcp_srv, limit=80, hosts=hosts, secrets=secrets)
        tname = _cap_clean(raw_tool or "mcp_tool", limit=120, hosts=hosts, secrets=secrets)
        sub_tgt = (
            _cap_clean(
                _extract_subagent_target(args, rmeta), limit=120, hosts=hosts, secrets=secrets
            )
            if (tname == "delegate_task")
            else None
        )
        return "mcp_tool", tname, srv, None, None, sub_tgt

    if itype == "mcpToolCall" and "." in raw_tool:
        srv_raw, tool_raw = raw_tool.split(".", 1)
        srv = _cap_clean(srv_raw, limit=80, hosts=hosts, secrets=secrets)
        tname = _cap_clean(tool_raw, limit=120, hosts=hosts, secrets=secrets)
        sub_tgt = (
            _cap_clean(
                _extract_subagent_target(args, rmeta), limit=120, hosts=hosts, secrets=secrets
            )
            if (tname == "delegate_task")
            else None
        )
        return "mcp_tool", tname, srv, None, None, sub_tgt

    if raw_tool.startswith("mcp__"):
        rest = raw_tool[len("mcp__") :]
        if "__" in rest:
            srv_raw, tool_raw = rest.split("__", 1)
        else:
            srv_raw, tool_raw = rest, "call"
        srv = _cap_clean(srv_raw, limit=80, hosts=hosts, secrets=secrets)
        tname = _cap_clean(tool_raw, limit=120, hosts=hosts, secrets=secrets)
        sub_tgt = (
            _cap_clean(
                _extract_subagent_target(args, rmeta), limit=120, hosts=hosts, secrets=secrets
            )
            if (tname == "delegate_task")
            else None
        )
        return "mcp_tool", tname, srv, None, None, sub_tgt

    if raw_tool in _MCP_WRAPPER_TOOLS:
        srv_arg = args.get("ServerName") or args.get("server_name") or args.get("server")
        tool_arg = args.get("ToolName") or args.get("tool_name") or raw_tool
        nested_args = args.get("Arguments") if isinstance(args.get("Arguments"), Mapping) else args
        if isinstance(srv_arg, str) and srv_arg.strip():
            srv = _cap_clean(srv_arg, limit=80, hosts=hosts, secrets=secrets)
            tname = _cap_clean(str(tool_arg), limit=120, hosts=hosts, secrets=secrets)
            sub_tgt = (
                _cap_clean(
                    _extract_subagent_target(nested_args, rmeta),
                    limit=120,
                    hosts=hosts,
                    secrets=secrets,
                )
                if (str(tool_arg) == "delegate_task")
                else None
            )
            return "mcp_tool", tname, srv, None, None, sub_tgt

    # Subagent spawns (strictly spawning, not status/send/kill)
    if (
        raw_tool in _SUBAGENT_SPAWN_TOOLS
        or (raw_tool == "swarm" and args.get("action") == "add")
        or (
            itype in ("subagent", "collabAgentToolCall")
            and raw_tool in ("subagent", "collab.spawn", "collab.call", "collab.spawn_agent")
        )
    ):
        tname = _cap_clean(raw_tool or "subagent", limit=120, hosts=hosts, secrets=secrets)
        tgt = _cap_clean(
            _extract_subagent_target(args, rmeta), limit=120, hosts=hosts, secrets=secrets
        )
        return "subagent_spawn", tname, None, None, None, tgt

    # Explicit Skill tool or SKILL.md read
    if raw_tool in _SKILL_TOOLS:
        sname = _cap_clean(
            args.get("skill") or args.get("name") or args.get("skill_name"),
            limit=80,
            hosts=hosts,
            secrets=secrets,
        )
        tname = _cap_clean(raw_tool, limit=120, hosts=hosts, secrets=secrets)
        if sname:
            return "skill_invoke", tname, None, sname, None, None

    if raw_tool in _READ_TOOLS and target_path:
        path_skill = _skill_from_path(target_path)
        if path_skill:
            sname = _cap_clean(path_skill, limit=80, hosts=hosts, secrets=secrets)
            tname = _cap_clean(raw_tool, limit=120, hosts=hosts, secrets=secrets)
            if sname:
                return "skill_invoke", tname, None, sname, None, None

    if command:
        shell_skill_m = _READ_SHELL_RE.search(command)
        if shell_skill_m:
            path_skill = _skill_from_path(shell_skill_m.group(1).strip("\"'`"))
            if path_skill:
                sname = _cap_clean(path_skill, limit=80, hosts=hosts, secrets=secrets)
                tname = _cap_clean(raw_tool or "shell", limit=120, hosts=hosts, secrets=secrets)
                if sname:
                    return "skill_invoke", tname, None, sname, None, None
        hook_m = _HOOK_CMD_RE.search(command)
        if hook_m:
            pname = _cap_clean(hook_m.group(1), limit=80, hosts=hosts, secrets=secrets)
            tname = _cap_clean(raw_tool or "shell", limit=120, hosts=hosts, secrets=secrets)
            if pname:
                return "plugin_hook", tname, None, None, pname, None

    tname = _cap_clean(
        raw_tool or ("shell" if command else "tool"), limit=120, hosts=hosts, secrets=secrets
    )
    return "builtin_tool", tname, None, None, None, None


def _turn_model(
    raw_turn: RawTurn | None, fallback: str | None, *, hosts: bool, secrets: bool
) -> tuple[str | None, bool]:
    rmeta = (raw_turn.meta if raw_turn else None) or {}
    raw_mdl = None
    for key in ("model", "modelID", "model_id"):
        val = rmeta.get(key)
        if isinstance(val, str) and val.strip():
            raw_mdl = val.strip()
            break
    if raw_mdl:
        prov = None
        for key in ("provider", "providerID"):
            pval = rmeta.get(key)
            if isinstance(pval, str) and pval.strip():
                prov = pval.strip()
                break
        combined = f"{prov}/{raw_mdl}" if (prov and "/" not in raw_mdl) else raw_mdl
        return _cap_clean(combined, limit=120, hosts=hosts, secrets=secrets), True
    if fallback:
        return _cap_clean(fallback, limit=120, hosts=hosts, secrets=secrets), False
    return None, False


def _pair_base_locator(locator: str | None) -> tuple[str, str] | None:
    if not locator:
        return None
    for in_suf, out_suf in (("#/input", "#/output"), ("#/state/input", "#/state/output")):
        if locator.endswith(in_suf):
            return locator[: -len(in_suf)], "call"
        if locator.endswith(out_suf):
            return locator[: -len(out_suf)], "result"
    return None


def _normalize_tool_status(bmeta: Mapping[str, Any], rmeta: Mapping[str, Any]) -> str | None:
    canonical_st = bmeta.get("tool_status")
    if isinstance(canonical_st, str) and canonical_st:
        return canonical_st
    raw_st = rmeta.get("tool_status") or rmeta.get("status")
    if isinstance(raw_st, str) and raw_st.strip():
        return _STATUS_MAP.get(raw_st.strip().lower(), "other")
    return None


def _resolve_raw_turns(
    conv: NormalizedConversation,
    raws: Sequence[RawConversation],
    primaries: Mapping[str, str],
    occ_by_id: Mapping[str, Occurrence],
) -> dict[str, RawTurn]:
    by_loc: dict[tuple[str, str], RawTurn] = {}
    for raw in raws:
        for turn in raw.turns:
            if turn.locator:
                by_loc.setdefault((raw.conv_id, turn.locator), turn)
    resolved: dict[str, RawTurn] = {}
    for event in conv.events:
        occ_id = primaries.get(event.event_id) or (
            event.occurrence_ids[0] if event.occurrence_ids else ""
        )
        occ = occ_by_id.get(occ_id)
        if occ is not None:
            found = by_loc.get((occ.conv_id, occ.locator))
            if found is not None:
                resolved[event.event_id] = found
    return resolved


def board_event_facets(
    batch: Any,
    raws: Sequence[RawConversation],
    *,
    hosts: bool = True,
    secrets: bool = True,
) -> dict[str, dict[str, str]]:
    """Extract sanitized optional board ``events.meta_json`` facets for one normalized batch."""
    from aitopsy.domain.evidence import AuthorKind, MessageKind
    from aitopsy.evidence.compaction import TOOL_ID_KEYS

    occ_by_id = {o.occurrence_id: o for o in getattr(batch, "occurrences", ()) or ()}
    primaries: Mapping[str, str] = getattr(batch, "primary", None) or {}
    by_raw_id = {r.conv_id: r for r in raws}
    out: dict[str, dict[str, str]] = {}

    for conv in getattr(batch, "conversations", ()) or ():
        mine = [
            by_raw_id[cid]
            for cid in dict.fromkeys((conv.conv_id, *conv.source_conv_ids))
            if cid in by_raw_id
        ]
        turn_map = _resolve_raw_turns(conv, mine, primaries, occ_by_id)
        calls_by_id: dict[str, _CallFacet] = {}
        reused_ids: set[str] = set()
        calls_by_pair: dict[str, _CallFacet] = {}
        pending_idless: _CallFacet | None = None

        for event in sorted(conv.events, key=lambda e: e.turn_index):
            raw_turn = turn_map.get(event.event_id)
            rmeta = (raw_turn.meta if raw_turn else None) or {}
            bmeta = event.blocks[0].meta if event.blocks else {}
            call_id = next(
                (str(bmeta[k]) for k in TOOL_ID_KEYS if isinstance(bmeta.get(k), str) and bmeta[k]),
                None,
            )
            pair_info = _pair_base_locator(raw_turn.locator if raw_turn else None)
            if rmeta.get("hidden"):
                if call_id:
                    reused_ids.add(call_id)
                pending_idless = None
                continue

            if event.author in (AuthorKind.ASSISTANT, AuthorKind.TOOL_CALL):
                mdl, mdl_obs = _turn_model(raw_turn, conv.model, hosts=hosts, secrets=secrets)
            elif event.author is AuthorKind.TOOL_RESULT:
                mdl, mdl_obs = _turn_model(raw_turn, None, hosts=hosts, secrets=secrets)
            else:
                mdl, mdl_obs = None, False

            inv_kind, tname, mcp_srv, sname, pname, sub_tgt = _classify_invocation(
                event, raw_turn, conv.harness or "", hosts=hosts, secrets=secrets
            )

            if event.author is AuthorKind.TOOL_CALL:
                cf = _CallFacet(inv_kind, tname, mcp_srv, sname, pname, sub_tgt, mdl, mdl_obs)
                if call_id:
                    if call_id in calls_by_id:
                        reused_ids.add(call_id)
                    calls_by_id[call_id] = cf
                    pending_idless = None
                else:
                    pending_idless = cf
                if pair_info and pair_info[1] == "call":
                    calls_by_pair[pair_info[0]] = cf
            elif event.author is AuthorKind.TOOL_RESULT:
                matched: _CallFacet | None = None
                if call_id:
                    if call_id not in reused_ids:
                        matched = calls_by_id.get(call_id)
                    pending_idless = None
                elif pair_info and pair_info[1] == "result":
                    matched = calls_by_pair.get(pair_info[0])
                    pending_idless = None
                elif pending_idless is not None:
                    matched = pending_idless
                    pending_idless = None
                if matched is not None:
                    inv_kind = matched.invocation_kind
                    tname = matched.tool_name
                    mcp_srv = matched.mcp_server
                    sname = matched.skill_name
                    pname = matched.plugin_name
                    sub_tgt = matched.subagent_target
                    if not mdl_obs and matched.model:
                        mdl = matched.model
                        mdl_obs = matched.model_observed
                if mdl is None:
                    mdl, mdl_obs = _turn_model(None, conv.model, hosts=hosts, secrets=secrets)
            elif event.kind is not MessageKind.THINKING:
                pending_idless = None

            facets: dict[str, str] = {}
            for k, v in (
                ("model", mdl if mdl_obs or mdl else None),
                ("invocation_kind", inv_kind),
                ("tool_name", tname),
                ("mcp_server", mcp_srv),
                ("skill_name", sname),
                ("plugin_name", pname),
                ("subagent_target", sub_tgt),
            ):
                if isinstance(v, str) and v:
                    facets[k] = v
            if facets:
                out[event.event_id] = facets
    return out


def extract_conversation_telemetry(
    conv: NormalizedConversation,
    raws: Sequence[RawConversation],
    *,
    primaries: Mapping[str, str],
    occ_by_id: Mapping[str, Occurrence],
    rel_path: str,
    title: str,
    workspace: str,
    machine: str,
    delegated: bool,
    zone: tzinfo,
    detail: str = "prose",
    hosts: bool = True,
    secrets: bool = True,
) -> ConversationTelemetry:
    """Build full structured telemetry for one conversation."""
    from aitopsy.domain.evidence import AuthorKind, MessageKind
    from aitopsy.evidence.compaction import TOOL_ID_KEYS

    if detail not in DETAIL_MODES:
        raise UsageError(f"detail must be one of {', '.join(DETAIL_MODES)}")
    turn_map = _resolve_raw_turns(conv, raws, primaries, occ_by_id)
    harness = conv.harness or "unknown"
    project = conv.label.project_id or "unknown"

    calls_by_id: dict[str, _CallFacet] = {}
    reused_ids: set[str] = set()
    calls_by_pair: dict[str, _CallFacet] = {}
    pending_idless: _CallFacet | None = None
    errored_call_ids: set[str] = set()

    models_seen: dict[str, None] = {}
    skills_seen: dict[str, None] = {}
    mcps_seen: dict[str, None] = {}
    plugins_seen: dict[str, None] = {}
    tools_seen: dict[str, None] = {}
    subagents_seen: dict[str, None] = {}

    user_turns = assistant_turns = reasoning_turns = reasoning_chars = 0
    tool_calls_count = tool_errors_count = 0
    tot_in = tot_out = tot_reason = tot_cache = 0
    has_in = has_out = has_reason = has_cache = False

    first_utc: str | None = None
    last_utc: str | None = None
    days_seen: set[str] = set()
    ev_out: list[TelemetryEvent] = []

    for event in sorted(conv.events, key=lambda e: e.turn_index):
        raw_turn = turn_map.get(event.event_id)
        rmeta = (raw_turn.meta if raw_turn else None) or {}
        bmeta = event.blocks[0].meta if event.blocks else {}

        _ldt, ts_utc, local_ts, local_day = zoned_instant(event.ts, zone)
        if ts_utc is not None:
            first_utc = first_utc or ts_utc
            last_utc = ts_utc
        if local_day is not None:
            days_seen.add(local_day)

        is_hidden_turn = bool(rmeta.get("hidden"))
        # Determine event_role with strict positive provenance for reasoning
        if is_hidden_turn:
            role = "system"
        elif event.kind is MessageKind.THINKING:
            role = "reasoning" if _is_eligible_reasoning(event, raw_turn) else "system"
        elif event.kind is MessageKind.META:
            role = "system"
        elif event.author in (AuthorKind.HUMAN_TYPED, AuthorKind.HUMAN_PASTED):
            role = "user"
        elif event.author is AuthorKind.PEER_AGENT:
            role = "peer_agent"
        elif event.author is AuthorKind.ASSISTANT:
            role = "assistant"
        elif event.author is AuthorKind.TOOL_CALL:
            role = "tool_call"
        elif event.author is AuthorKind.TOOL_RESULT:
            role = "tool_result"
        else:
            role = "system"

        raw_call_id = next(
            (str(bmeta[k]) for k in TOOL_ID_KEYS if isinstance(bmeta.get(k), str) and bmeta[k]),
            None,
        )
        if is_hidden_turn:
            if raw_call_id:
                clean_hid_id = _cap_clean(raw_call_id, limit=128, hosts=hosts, secrets=secrets)
                if clean_hid_id:
                    reused_ids.add(clean_hid_id)
            pending_idless = None
            mdl, mdl_obs = None, False
            call_id = None
            inv_kind = tname = mcp_srv = sname = pname = sub_tgt = None
            exit_code = None
            is_error = None
            tool_status = None
            err_sig = None
            command = None
            target_path = None
            raw_char_len = 0
            body_text = ""
        else:
            if role in ("assistant", "reasoning", "tool_call"):
                mdl, mdl_obs = _turn_model(raw_turn, conv.model, hosts=hosts, secrets=secrets)
            elif role == "tool_result":
                mdl, mdl_obs = _turn_model(raw_turn, None, hosts=hosts, secrets=secrets)
            else:
                mdl, mdl_obs = None, False

            call_id = (
                _cap_clean(raw_call_id, limit=128, hosts=hosts, secrets=secrets)
                if raw_call_id
                else None
            )
            pair_info = _pair_base_locator(raw_turn.locator if raw_turn else None)

            inv_kind, tname, mcp_srv, sname, pname, sub_tgt = _classify_invocation(
                event, raw_turn, harness, hosts=hosts, secrets=secrets
            )

            if role == "tool_call":
                tool_calls_count += 1
                cf = _CallFacet(inv_kind, tname, mcp_srv, sname, pname, sub_tgt, mdl, mdl_obs)
                if call_id:
                    if call_id in calls_by_id:
                        reused_ids.add(call_id)
                    calls_by_id[call_id] = cf
                    pending_idless = None
                else:
                    pending_idless = cf
                if pair_info and pair_info[1] == "call":
                    calls_by_pair[pair_info[0]] = cf
            elif role == "tool_result":
                matched: _CallFacet | None = None
                if call_id:
                    if call_id not in reused_ids:
                        matched = calls_by_id.get(call_id)
                    pending_idless = None
                elif pair_info and pair_info[1] == "result":
                    matched = calls_by_pair.get(pair_info[0])
                    pending_idless = None
                elif pending_idless is not None:
                    matched = pending_idless
                    pending_idless = None
                if matched is not None:
                    inv_kind = matched.invocation_kind
                    tname = matched.tool_name
                    mcp_srv = matched.mcp_server
                    sname = matched.skill_name
                    pname = matched.plugin_name
                    sub_tgt = matched.subagent_target
                    if not mdl_obs and matched.model:
                        mdl = matched.model
                        mdl_obs = matched.model_observed
                if mdl is None:
                    mdl, mdl_obs = _turn_model(None, conv.model, hosts=hosts, secrets=secrets)
            elif role != "reasoning":
                pending_idless = None

            if role == "system":
                if inv_kind == "plugin_hook":
                    tname = mcp_srv = sname = sub_tgt = None
                else:
                    inv_kind = tname = mcp_srv = sname = pname = sub_tgt = None
                call_id = None

            if mdl:
                models_seen.setdefault(mdl)

            # Record conversation-level distinct facets from calls and user/hook triggers
            if role != "tool_result":
                if sname:
                    skills_seen.setdefault(sname)
                if mcp_srv:
                    mcps_seen.setdefault(mcp_srv)
                if pname:
                    plugins_seen.setdefault(pname)
                if sub_tgt:
                    subagents_seen.setdefault(sub_tgt)
                if tname and role == "tool_call":
                    tools_seen.setdefault(f"{mcp_srv}:{tname}" if mcp_srv else tname)

            if role in ("tool_call", "tool_result"):
                exit_code = bmeta.get("exit_code")
                if not (isinstance(exit_code, int) and not isinstance(exit_code, bool)):
                    exit_code = None
                is_err_raw = bmeta.get("is_error")
                is_error = is_err_raw if isinstance(is_err_raw, bool) else None
                if is_error is None and event.kind is MessageKind.ERROR:
                    is_error = True
                tool_status = _normalize_tool_status(bmeta, rmeta)
                raw_err_sig = _cap_clean(
                    bmeta.get("err_sig"), limit=240, hosts=hosts, secrets=secrets
                )
                failed = bool(
                    is_error is True
                    or (exit_code is not None and exit_code != 0)
                    or (raw_err_sig and is_error is None and exit_code is None
                        and tool_status != "succeeded")
                    or tool_status in ("failed", "cancelled", "timeout")
                )
                if role == "tool_result" and failed:
                    if call_id:
                        if call_id not in errored_call_ids:
                            errored_call_ids.add(call_id)
                            tool_errors_count += 1
                    else:
                        tool_errors_count += 1
                if detail == "full":
                    err_sig = raw_err_sig
                    command = _cap_clean(
                        bmeta.get("command") or rmeta.get("command"),
                        limit=300,
                        hosts=hosts,
                        secrets=secrets,
                    )
                    target_path = _cap_clean(
                        bmeta.get("path") or rmeta.get("path"),
                        limit=300,
                        hosts=hosts,
                        secrets=secrets,
                    )
                else:
                    err_sig = None
                    command = None
                    target_path = None
            else:
                exit_code = None
                is_error = None
                tool_status = None
                err_sig = None
                command = None
                target_path = None

            raw_text = event.text or ""
            raw_char_len = 0 if role == "system" else len(raw_text)
            if role == "user" and raw_text.strip():
                user_turns += 1
            elif role == "assistant" and raw_text.strip():
                assistant_turns += 1
            elif role == "reasoning" and raw_text.strip():
                reasoning_turns += 1
                reasoning_chars += raw_char_len

            # Decide body eligibility
            if role in ("user", "assistant", "peer_agent"):
                body_text = raw_text
            elif detail == "full" and role in ("reasoning", "tool_call", "tool_result"):
                body_text = _RAW_RECEIPT_RE.sub("", raw_text) if role == "tool_result" else raw_text
            else:
                body_text = ""

        in_tok = None if is_hidden_turn else _nonneg_int(rmeta.get("input_tokens"))
        out_tok = None if is_hidden_turn else _nonneg_int(rmeta.get("output_tokens"))
        reason_tok = None if is_hidden_turn else _nonneg_int(rmeta.get("reasoning_tokens"))
        cache_tok = None if is_hidden_turn else _nonneg_int(rmeta.get("cache_read_tokens"))
        if in_tok is not None:
            tot_in = min(_MAX_SQL_TOKENS, tot_in + in_tok)
            has_in = True
        if out_tok is not None:
            tot_out = min(_MAX_SQL_TOKENS, tot_out + out_tok)
            has_out = True
        if reason_tok is not None:
            tot_reason = min(_MAX_SQL_TOKENS, tot_reason + reason_tok)
            has_reason = True
        if cache_tok is not None:
            tot_cache = min(_MAX_SQL_TOKENS, tot_cache + cache_tok)
            has_cache = True

        ev_out.append(
            TelemetryEvent(
                turn_index=event.turn_index,
                ts_utc=ts_utc,
                local_ts=local_ts,
                local_day=local_day,
                event_role=role,
                author_kind=event.author.value,
                message_kind=event.kind.value,
                model=mdl,
                model_observed=mdl_obs,
                invocation_kind=inv_kind,
                tool_name=tname,
                mcp_server=mcp_srv,
                skill_name=sname,
                plugin_name=pname,
                subagent_target=sub_tgt,
                tool_call_id=call_id,
                command=command,
                target_path=target_path,
                exit_code=exit_code,
                is_error=is_error,
                tool_status=tool_status,
                err_sig=err_sig,
                char_len=raw_char_len,
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=reason_tok,
                cache_read_tokens=cache_tok,
                text=body_text,
            )
        )

    sorted_days = sorted(days_seen)
    # The generic reader decodes two official providers. Keep its conservative
    # classification above and use its provider metadata only for the index label.
    if harness == "generic_export" and turn_map:
        provider = next(iter(turn_map.values())).meta.get("harness")
        if provider in ("gemini_export", "perplexity_export"):
            harness = provider
    return ConversationTelemetry(
        conv_id=conv.conv_id,
        rel_path=rel_path,
        title=title,
        harness=harness,
        project=project,
        workspace=workspace,
        machine=machine,
        delegated=delegated,
        first_ts_utc=first_utc,
        last_ts_utc=last_utc,
        first_day=sorted_days[0] if sorted_days else None,
        last_day=sorted_days[-1] if sorted_days else None,
        models=tuple(models_seen),
        skills=tuple(skills_seen),
        mcp_servers=tuple(mcps_seen),
        plugins=tuple(plugins_seen),
        tools=tuple(tools_seen),
        subagents=tuple(subagents_seen),
        user_turns=user_turns,
        assistant_turns=assistant_turns,
        reasoning_turns=reasoning_turns,
        reasoning_chars=reasoning_chars,
        tool_calls=tool_calls_count,
        tool_errors=tool_errors_count,
        input_tokens=tot_in if has_in else None,
        output_tokens=tot_out if has_out else None,
        reasoning_tokens=tot_reason if has_reason else None,
        cache_read_tokens=tot_cache if has_cache else None,
        events=tuple(ev_out),
    )


@lru_cache(maxsize=8192)
def _cached_strict_open(
    value: str, hosts: bool = True, secrets: bool = True, disabled: tuple[str, ...] = ()
) -> str:
    if disabled:
        return _DEFAULT_SANITIZE(
            value, hosts=hosts, secrets=secrets, disabled_rules=disabled
        ).text
    return _DEFAULT_SANITIZE(value, hosts=hosts, secrets=secrets).text


def _strict_open_str(
    value: str | None,
    *,
    hosts: bool = True,
    secrets: bool = True,
    disabled_rules: tuple[str, ...] = (),
) -> str | None:
    from aitopsy.policy.pii import residual_findings

    if value is None:
        return None
    if not value or (not hosts and not secrets):
        return value
    if sanitize is _DEFAULT_SANITIZE and len(value) <= 256:
        return _cached_strict_open(value, hosts, secrets, disabled_rules)
    if disabled_rules:
        san = sanitize(value, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)
    else:
        san = sanitize(value, hosts=hosts, secrets=secrets)
    cleaned = san.text
    # Default ``sanitize()`` only returns after its own zero-finding convergence pass, so a
    # second ``residual_findings()`` scan is only needed for custom/monkeypatched sanitizers.
    if sanitize is not _DEFAULT_SANITIZE:
        rem = (
            residual_findings(cleaned, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)
            if disabled_rules
            else residual_findings(cleaned, hosts=hosts, secrets=secrets)
        )
        if rem:
            raise PolicyBlockedError(
                "residual sensitive pattern remained in open telemetry field",
                details={"rule": "telemetry.open_residual"},
            )
    return cleaned


def _strict_open_req(
    value: str,
    *,
    hosts: bool = True,
    secrets: bool = True,
    disabled_rules: tuple[str, ...] = (),
) -> str:
    res = _strict_open_str(value, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)
    return res if res is not None else ""


def _strict_open_body(
    value: str,
    *,
    pre_sanitized: bool,
    hosts: bool = True,
    secrets: bool = True,
    disabled_rules: tuple[str, ...] = (),
) -> str:
    from aitopsy.policy.pii import residual_findings

    if not value or (not hosts and not secrets):
        return value
    if (
        pre_sanitized
        and sanitize is _DEFAULT_SANITIZE
        and not disabled_rules
        and not residual_findings(value, hosts=hosts, secrets=secrets)
    ):
        return value
    return _strict_open_req(value, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)


def sanitize_telemetry_for_open(
    item: ConversationTelemetry,
    *,
    text_pre_sanitized: bool = False,
    hosts: bool = True,
    secrets: bool = True,
    disabled_rules: tuple[str, ...] = (),
) -> ConversationTelemetry:
    """Enforce open-lane sanitization + zero residual findings on every ``open/`` field."""
    kw = {"hosts": hosts, "secrets": secrets, "disabled_rules": disabled_rules}
    clean_events: list[TelemetryEvent] = []
    for ev in item.events:
        clean_events.append(
            replace(
                ev,
                model=_strict_open_str(ev.model, **kw),
                invocation_kind=_strict_open_str(ev.invocation_kind, **kw),
                tool_name=_strict_open_str(ev.tool_name, **kw),
                mcp_server=_strict_open_str(ev.mcp_server, **kw),
                skill_name=_strict_open_str(ev.skill_name, **kw),
                plugin_name=_strict_open_str(ev.plugin_name, **kw),
                subagent_target=_strict_open_str(ev.subagent_target, **kw),
                tool_call_id=_strict_open_str(ev.tool_call_id, **kw),
                command=_strict_open_str(ev.command, **kw),
                target_path=_strict_open_str(ev.target_path, **kw),
                tool_status=_strict_open_str(ev.tool_status, **kw),
                err_sig=_strict_open_str(ev.err_sig, **kw),
                text=_strict_open_body(ev.text, pre_sanitized=text_pre_sanitized, **kw),
            )
        )
    return replace(
        item,
        conv_id=_strict_open_req(item.conv_id, **kw),
        rel_path=_strict_open_req(item.rel_path, **kw),
        title=_strict_open_req(item.title, **kw),
        harness=_strict_open_req(item.harness, **kw),
        project=_strict_open_req(item.project, **kw),
        workspace=_strict_open_req(item.workspace, **kw),
        machine=_strict_open_req(item.machine, **kw),
        models=tuple(_strict_open_req(v, **kw) for v in item.models if v),
        skills=tuple(_strict_open_req(v, **kw) for v in item.skills if v),
        mcp_servers=tuple(_strict_open_req(v, **kw) for v in item.mcp_servers if v),
        plugins=tuple(_strict_open_req(v, **kw) for v in item.plugins if v),
        tools=tuple(_strict_open_req(v, **kw) for v in item.tools if v),
        subagents=tuple(_strict_open_req(v, **kw) for v in item.subagents if v),
        events=tuple(clean_events),
    )


# -- SQLite + FTS5 generation publication ------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE conversations (
    conv_id TEXT PRIMARY KEY,
    rel_path TEXT NOT NULL,
    title TEXT NOT NULL,
    harness TEXT NOT NULL,
    project TEXT NOT NULL,
    workspace TEXT NOT NULL,
    machine TEXT NOT NULL,
    delegated INTEGER NOT NULL,
    first_ts_utc TEXT,
    last_ts_utc TEXT,
    first_day TEXT,
    last_day TEXT,
    models_json TEXT NOT NULL,
    skills_json TEXT NOT NULL,
    mcp_servers_json TEXT NOT NULL,
    plugins_json TEXT NOT NULL,
    tools_json TEXT NOT NULL,
    subagents_json TEXT NOT NULL,
    user_turns INTEGER NOT NULL,
    assistant_turns INTEGER NOT NULL,
    reasoning_turns INTEGER NOT NULL,
    reasoning_chars INTEGER NOT NULL,
    tool_calls INTEGER NOT NULL,
    tool_errors INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    cache_read_tokens INTEGER
);

CREATE TABLE events (
    rowid INTEGER PRIMARY KEY,
    conv_id TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    ts_utc TEXT,
    local_day TEXT,
    local_ts TEXT,
    event_role TEXT NOT NULL,
    author_kind TEXT NOT NULL,
    message_kind TEXT NOT NULL,
    model TEXT,
    model_observed INTEGER NOT NULL,
    invocation_kind TEXT,
    tool_name TEXT,
    mcp_server TEXT,
    skill_name TEXT,
    plugin_name TEXT,
    subagent_target TEXT,
    tool_call_id TEXT,
    command TEXT,
    target_path TEXT,
    exit_code INTEGER,
    is_error INTEGER,
    tool_status TEXT,
    err_sig TEXT,
    char_len INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    cache_read_tokens INTEGER,
    text TEXT NOT NULL
);

CREATE INDEX idx_conv_day ON conversations(first_day, last_day);
CREATE INDEX idx_conv_project ON conversations(project, harness);
CREATE INDEX idx_events_day_role ON events(local_day, event_role);
CREATE INDEX idx_events_role_model ON events(event_role, model);
CREATE INDEX idx_events_invocation ON events(invocation_kind, tool_name);
CREATE INDEX idx_events_skill ON events(skill_name) WHERE skill_name IS NOT NULL;
CREATE INDEX idx_events_mcp ON events(mcp_server, tool_name) WHERE mcp_server IS NOT NULL;
CREATE INDEX idx_events_plugin ON events(plugin_name) WHERE plugin_name IS NOT NULL;
CREATE INDEX idx_events_subagent ON events(subagent_target) WHERE subagent_target IS NOT NULL;
CREATE INDEX idx_events_conv_turn ON events(conv_id, turn_index);
CREATE INDEX idx_events_role_ts ON events(event_role, ts_utc DESC, conv_id ASC, turn_index DESC);
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _item_digest(item: ConversationTelemetry) -> str:
    h = hashlib.sha256()
    head = (
        item.conv_id,
        item.rel_path,
        item.title,
        item.harness,
        item.project,
        item.workspace,
        item.machine,
        item.delegated,
        item.first_ts_utc,
        item.last_ts_utc,
        item.first_day,
        item.last_day,
        item.models,
        item.skills,
        item.mcp_servers,
        item.plugins,
        item.tools,
        item.subagents,
        item.user_turns,
        item.assistant_turns,
        item.reasoning_turns,
        item.reasoning_chars,
        item.tool_calls,
        item.tool_errors,
        item.input_tokens,
        item.output_tokens,
        item.reasoning_tokens,
        item.cache_read_tokens,
    )
    h.update(json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    for ev in item.events:
        row = (
            ev.turn_index,
            ev.ts_utc,
            ev.local_ts,
            ev.local_day,
            ev.event_role,
            ev.author_kind,
            ev.message_kind,
            ev.model,
            ev.model_observed,
            ev.invocation_kind,
            ev.tool_name,
            ev.mcp_server,
            ev.skill_name,
            ev.plugin_name,
            ev.subagent_target,
            ev.tool_call_id,
            ev.command,
            ev.target_path,
            ev.exit_code,
            ev.is_error,
            ev.tool_status,
            ev.err_sig,
            ev.char_len,
            ev.input_tokens,
            ev.output_tokens,
            ev.reasoning_tokens,
            ev.cache_read_tokens,
            ev.text,
        )
        h.update(b"\x1e")
        h.update(json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def compute_generation_digest_from_digests(
    *,
    lane: str,
    machine: str,
    detail: str,
    zone_name: str,
    md_digests: Mapping[str, bytes],
    item_digests: Mapping[str, str],
) -> tuple[str, str]:
    """Streaming-friendly equivalent of :func:`compute_generation_digest`.

    Takes ``md_digests`` (``rel -> sha256_bytes``) and ``item_digests``
    (``conv_id -> _item_digest(item)``) so callers never hold full texts or
    telemetry objects in memory.
    """
    md_h = hashlib.sha256()
    for rel, digest_bytes in sorted(md_digests.items()):
        md_h.update(rel.encode("utf-8") + b"\x00")
        md_h.update(digest_bytes + b"\n")
    md_digest = md_h.hexdigest()

    gen_h = hashlib.sha256()
    meta = (TELEMETRY_SCHEMA_VERSION, lane, machine, detail, zone_name, FTS5_AVAILABLE, md_digest)
    gen_h.update(json.dumps(meta, separators=(",", ":")).encode("utf-8") + b"\n")
    for conv_id, idig in sorted(item_digests.items()):
        gen_h.update(conv_id.encode("utf-8") + b":" + idig.encode("utf-8") + b"\n")
    return gen_h.hexdigest(), md_digest


def compute_generation_digest(
    *,
    lane: str,
    machine: str,
    detail: str,
    zone_name: str,
    wanted_md: Mapping[str, str],
    items: Sequence[ConversationTelemetry],
) -> tuple[str, str]:
    """Return ``(generation_digest, markdown_digest)`` deterministically (no wall clock)."""
    return compute_generation_digest_from_digests(
        lane=lane,
        machine=machine,
        detail=detail,
        zone_name=zone_name,
        md_digests={
            rel: hashlib.sha256(text.encode("utf-8")).digest()
            for rel, text in wanted_md.items()
        },
        item_digests={item.conv_id: _item_digest(item) for item in items},
    )


def _remove_telemetry_artifacts(lane_root: Path) -> int:
    removed = 0
    if not lane_root.exists() and not lane_root.is_symlink():
        return 0
    for name in (
        TELEMETRY_MANIFEST_NAME,
        TELEMETRY_DB_NAME,
        *(TELEMETRY_DB_NAME + s for s in _SIDECARS),
    ):
        p = lane_root / name
        try:
            os.lstat(p)
        except FileNotFoundError:
            continue
        try:
            p.unlink()
        except FileNotFoundError:
            continue
        if name == TELEMETRY_DB_NAME:
            removed += 1
    return removed


def _valid_rollback_sqlite_header(path: Path) -> bool:
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 100:
            return False
        for suf in _SIDECARS:
            with contextlib.suppress(FileNotFoundError):
                os.lstat(str(path) + suf)
                return False
        with path.open("rb") as fh:
            head = fh.read(100)
    except OSError:
        return False
    if len(head) < 100 or head[:16] != _SQLITE_MAGIC:
        return False
    if head[18] == 2 or head[19] == 2:  # WAL mode forbidden in synced telemetry DB
        return False
    raw_page = int.from_bytes(head[16:18], "big")
    page = 65536 if raw_page == 1 else raw_page
    if not (512 <= page <= 65536 and not (page & (page - 1)) and st.st_size % page == 0):
        return False
    app_id = int.from_bytes(head[68:72], "big")
    user_ver = int.from_bytes(head[60:64], "big")
    return app_id == TELEMETRY_APP_ID and user_ver == TELEMETRY_SCHEMA_VERSION


def generation_is_current(
    lane_root: Path,
    expected_generation: str,
    *,
    lane: str | None = None,
    machine: str | None = None,
    detail: str | None = None,
    zone_name: str | None = None,
) -> bool:
    """True when ``lane_root`` already holds the exact verified generation (zero rewrite)."""
    manifest_path = lane_root / TELEMETRY_MANIFEST_NAME
    db_path = lane_root / TELEMETRY_DB_NAME
    try:
        if manifest_path.is_symlink() or db_path.is_symlink():
            return False
        mst = os.lstat(manifest_path)
        if not stat.S_ISREG(mst.st_mode) or mst.st_size > 65536:
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != TELEMETRY_SCHEMA_VERSION
        or manifest.get("generation") != expected_generation
    ):
        return False
    if lane is not None and manifest.get("lane") != lane:
        return False
    if machine is not None and manifest.get("machine") != machine:
        return False
    if detail is not None and manifest.get("detail") != detail:
        return False
    if zone_name is not None and manifest.get("time_zone") != zone_name:
        return False
    expected_sha = manifest.get("db_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    if not _valid_rollback_sqlite_header(db_path):
        return False
    try:
        if _sha256_file(db_path) != expected_sha:
            return False
    except OSError:
        return False
    try:
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return False
    try:
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA query_only = ON")
        meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    if meta_rows.get("generation") != expected_generation:
        return False
    if lane is not None and meta_rows.get("lane") != lane:
        return False
    return not (machine is not None and meta_rows.get("machine") != machine)


def _db_tuple_str(raw_json: Any) -> tuple[str, ...]:
    parsed = json.loads(str(raw_json))
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise ValueError("corrupt JSON array column")
    return tuple(parsed)


def frozen_open_db_is_safe_from_digests(
    open_root: Path,
    *,
    machine: str,
    detail: str,
    zone_name: str,
    md_digests: Mapping[str, bytes],
    item_digests: Mapping[str, tuple[str, str]],
) -> bool:
    """Streaming-friendly :func:`frozen_open_db_is_safe` using 32-byte SHA-256 digests."""
    if not item_digests or not md_digests or not open_root.is_dir():
        return False
    conn, _has_fts, reason = _open_validated_machine_db(open_root.parent, open_root)
    if conn is None or reason is not None:
        return False
    try:
        meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        if meta_rows.get("detail") != detail or meta_rows.get("time_zone") != zone_name:
            return False
        db_convs = conn.execute("SELECT * FROM conversations").fetchall()
        if not db_convs:
            return False
        for row in db_convs:
            cid = str(row["conv_id"])
            rel = str(row["rel_path"])
            cur = item_digests.get(cid)
            if cur is None or cur[0] != rel or rel not in md_digests:
                return False
            md_path = open_root / rel
            try:
                if (
                    not md_path.is_file()
                    or hashlib.sha256(md_path.read_bytes()).digest() != md_digests[rel]
                ):
                    return False
            except OSError:
                return False
            ev_rows = conn.execute(
                "SELECT * FROM events WHERE conv_id = ? ORDER BY turn_index ASC, rowid ASC",
                (cid,),
            ).fetchall()
            db_events = tuple(
                TelemetryEvent(
                    turn_index=int(er["turn_index"]),
                    ts_utc=er["ts_utc"],
                    local_ts=er["local_ts"],
                    local_day=er["local_day"],
                    event_role=str(er["event_role"]),
                    author_kind=str(er["author_kind"]),
                    message_kind=str(er["message_kind"]),
                    model=er["model"],
                    model_observed=bool(er["model_observed"]),
                    invocation_kind=er["invocation_kind"],
                    tool_name=er["tool_name"],
                    mcp_server=er["mcp_server"],
                    skill_name=er["skill_name"],
                    plugin_name=er["plugin_name"],
                    subagent_target=er["subagent_target"],
                    tool_call_id=er["tool_call_id"],
                    command=er["command"],
                    target_path=er["target_path"],
                    exit_code=er["exit_code"],
                    is_error=None if er["is_error"] is None else bool(er["is_error"]),
                    tool_status=er["tool_status"],
                    err_sig=er["err_sig"],
                    char_len=int(er["char_len"]),
                    input_tokens=er["input_tokens"],
                    output_tokens=er["output_tokens"],
                    reasoning_tokens=er["reasoning_tokens"],
                    cache_read_tokens=er["cache_read_tokens"],
                    text=str(er["text"]),
                )
                for er in ev_rows
            )
            db_item = ConversationTelemetry(
                conv_id=cid,
                rel_path=rel,
                title=str(row["title"]),
                harness=str(row["harness"]),
                project=str(row["project"]),
                workspace=str(row["workspace"]),
                machine=str(row["machine"]),
                delegated=bool(row["delegated"]),
                first_ts_utc=row["first_ts_utc"],
                last_ts_utc=row["last_ts_utc"],
                first_day=row["first_day"],
                last_day=row["last_day"],
                models=_db_tuple_str(row["models_json"]),
                skills=_db_tuple_str(row["skills_json"]),
                mcp_servers=_db_tuple_str(row["mcp_servers_json"]),
                plugins=_db_tuple_str(row["plugins_json"]),
                tools=_db_tuple_str(row["tools_json"]),
                subagents=_db_tuple_str(row["subagents_json"]),
                user_turns=int(row["user_turns"]),
                assistant_turns=int(row["assistant_turns"]),
                reasoning_turns=int(row["reasoning_turns"]),
                reasoning_chars=int(row["reasoning_chars"]),
                tool_calls=int(row["tool_calls"]),
                tool_errors=int(row["tool_errors"]),
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                reasoning_tokens=row["reasoning_tokens"],
                cache_read_tokens=row["cache_read_tokens"],
                events=db_events,
            )
            if _item_digest(db_item) != cur[1]:
                return False
        return True
    except (sqlite3.Error, ValueError, TypeError):
        return False
    finally:
        conn.close()


def frozen_open_db_is_safe(
    open_root: Path,
    *,
    machine: str,
    detail: str,
    zone_name: str,
    wanted_md: Mapping[str, str],
    items: Sequence[ConversationTelemetry],
) -> bool:
    """True when a frozen run's ``open/<MACHINE>/telemetry.sqlite`` holds zero stale rows."""
    return frozen_open_db_is_safe_from_digests(
        open_root,
        machine=machine,
        detail=detail,
        zone_name=zone_name,
        md_digests={
            rel: hashlib.sha256(text.encode("utf-8")).digest()
            for rel, text in wanted_md.items()
        },
        item_digests={it.conv_id: (it.rel_path, _item_digest(it)) for it in items},
    )


def _begin_staging(conn: sqlite3.Connection, *, build_fts: bool) -> None:
    # executescript commits any pending transaction first. Begin inside the
    # script so that the header, schema, FTS tables and data commit together.
    conn.executescript(
        f"BEGIN IMMEDIATE;\n"
        f"PRAGMA application_id = {TELEMETRY_APP_ID};\n"
        f"PRAGMA user_version = {TELEMETRY_SCHEMA_VERSION};\n" + _SCHEMA_SQL
    )
    if build_fts and FTS5_AVAILABLE:
        conn.execute(
            "CREATE VIRTUAL TABLE events_fts USING fts5("
            "text, content='events', content_rowid='rowid', tokenize='unicode61')"
        )


class StreamingTelemetryWriter:
    """Stream conversations & events directly into a staging SQLite DB (O(1) RAM per conv)."""

    def __init__(
        self,
        stage_db_path: Path,
        *,
        lane: str,
        machine: str,
        detail: str,
        zone_name: str,
        build_fts: bool = True,
        threaded_finalize: bool = False,
    ) -> None:
        self.stage_db_path = stage_db_path
        self.lane = lane
        self.machine = machine
        self.detail = detail
        self.zone_name = zone_name
        self.build_fts = build_fts
        self._threaded_finalize = threaded_finalize
        self.item_digests: dict[str, str] = {}
        self.rel_by_id: dict[str, str] = {}
        self.conversations_count = 0
        self.events_count = 0
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.stage_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.stage_db_path.exists():
            self.stage_db_path.unlink()
        # Only the hidden staging writer can transfer ownership after all writes.
        # Its caller joins the finalizer before touching the writer again.
        conn = sqlite3.connect(
            str(self.stage_db_path), isolation_level=None,
            check_same_thread=not self._threaded_finalize,
        )
        try:
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute("PRAGMA locking_mode = NORMAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            _begin_staging(conn, build_fts=self.build_fts)
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        return conn

    def add(self, c: ConversationTelemetry) -> None:
        """Stream one conversation and all its events to SQLite, keeping only its digest."""
        conn = self._ensure_open()
        self.item_digests[c.conv_id] = _item_digest(c)
        self.rel_by_id[c.conv_id] = c.rel_path
        self.conversations_count += 1
        conn.execute(
            "INSERT INTO conversations VALUES ("
            "?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                c.conv_id,
                c.rel_path,
                c.title,
                c.harness,
                c.project,
                c.workspace,
                c.machine,
                1 if c.delegated else 0,
                c.first_ts_utc,
                c.last_ts_utc,
                c.first_day,
                c.last_day,
                json.dumps(c.models, ensure_ascii=False),
                json.dumps(c.skills, ensure_ascii=False),
                json.dumps(c.mcp_servers, ensure_ascii=False),
                json.dumps(c.plugins, ensure_ascii=False),
                json.dumps(c.tools, ensure_ascii=False),
                json.dumps(c.subagents, ensure_ascii=False),
                c.user_turns,
                c.assistant_turns,
                c.reasoning_turns,
                c.reasoning_chars,
                c.tool_calls,
                c.tool_errors,
                c.input_tokens,
                c.output_tokens,
                c.reasoning_tokens,
                c.cache_read_tokens,
            ),
        )
        if c.events:
            self.events_count += len(c.events)
            conn.executemany(
                "INSERT INTO events ("
                "conv_id, rel_path, turn_index, ts_utc, local_day, local_ts, "
                "event_role, author_kind, message_kind, model, model_observed, "
                "invocation_kind, tool_name, mcp_server, skill_name, plugin_name, "
                "subagent_target, tool_call_id, command, target_path, exit_code, "
                "is_error, tool_status, err_sig, char_len, input_tokens, "
                "output_tokens, reasoning_tokens, cache_read_tokens, text"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        c.conv_id,
                        c.rel_path,
                        ev.turn_index,
                        ev.ts_utc,
                        ev.local_day,
                        ev.local_ts,
                        ev.event_role,
                        ev.author_kind,
                        ev.message_kind,
                        ev.model,
                        1 if ev.model_observed else 0,
                        ev.invocation_kind,
                        ev.tool_name,
                        ev.mcp_server,
                        ev.skill_name,
                        ev.plugin_name,
                        ev.subagent_target,
                        ev.tool_call_id,
                        ev.command,
                        ev.target_path,
                        ev.exit_code,
                        None if ev.is_error is None else (1 if ev.is_error else 0),
                        ev.tool_status,
                        ev.err_sig,
                        ev.char_len,
                        ev.input_tokens,
                        ev.output_tokens,
                        ev.reasoning_tokens,
                        ev.cache_read_tokens,
                        ev.text,
                    )
                    for ev in c.events
                ],
            )

    def digest_pairs(self) -> dict[str, tuple[str, str]]:
        return {cid: (self.rel_by_id[cid], dig) for cid, dig in self.item_digests.items()}

    def merge_shard(
        self,
        shard_path: Path,
        item_digests: Mapping[str, str],
        rel_by_id: Mapping[str, str],
        conversations_count: int,
        events_count: int,
    ) -> None:
        """Merge a completed worker shard SQLite DB into this writer via ``ATTACH``."""
        if conversations_count <= 0 or not shard_path.is_file():
            return
        conn = self._ensure_open()
        conn.execute("COMMIT")
        conn.execute("ATTACH DATABASE ? AS shard", (str(shard_path),))
        try:
            conn.execute("BEGIN")
            conn.execute("INSERT INTO conversations SELECT * FROM shard.conversations")
            conn.execute(
                "INSERT INTO events ("
                "conv_id, rel_path, turn_index, ts_utc, local_day, local_ts, "
                "event_role, author_kind, message_kind, model, model_observed, "
                "invocation_kind, tool_name, mcp_server, skill_name, plugin_name, "
                "subagent_target, tool_call_id, command, target_path, exit_code, "
                "is_error, tool_status, err_sig, char_len, input_tokens, "
                "output_tokens, reasoning_tokens, cache_read_tokens, text"
                ") SELECT "
                "conv_id, rel_path, turn_index, ts_utc, local_day, local_ts, "
                "event_role, author_kind, message_kind, model, model_observed, "
                "invocation_kind, tool_name, mcp_server, skill_name, plugin_name, "
                "subagent_target, tool_call_id, command, target_path, exit_code, "
                "is_error, tool_status, err_sig, char_len, input_tokens, "
                "output_tokens, reasoning_tokens, cache_read_tokens, text "
                "FROM shard.events"
            )
            conn.execute("COMMIT")
        finally:
            conn.execute("DETACH DATABASE shard")
            conn.execute("BEGIN")
        self.item_digests.update(item_digests)
        self.rel_by_id.update(rel_by_id)
        self.conversations_count += conversations_count
        self.events_count += events_count

    def finalize_shard(self) -> tuple[Path, dict[str, str], dict[str, str], int, int] | None:
        """Commit & close a worker shard (skips FTS5 rebuild & SHA-256 until parent merges)."""
        if self._closed or self._conn is None or self.conversations_count == 0:
            self.abort()
            return None
        conn = self._conn
        self._conn = None
        self._closed = True
        try:
            conn.execute("COMMIT")
        finally:
            conn.close()
        return (
            self.stage_db_path,
            self.item_digests,
            self.rel_by_id,
            self.conversations_count,
            self.events_count,
        )

    def finalize(self, generation: str) -> tuple[Path, str, int] | None:
        """Write meta, rebuild FTS5, commit, close, and return ``(path, sha256, events)``."""
        if self._closed or self._conn is None or self.conversations_count == 0:
            self.abort()
            return None
        conn = self._conn
        try:
            conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [
                    ("schema_version", str(TELEMETRY_SCHEMA_VERSION)),
                    ("lane", self.lane),
                    ("machine", self.machine),
                    ("detail", self.detail),
                    ("time_zone", self.zone_name),
                    ("generation", generation),
                    ("fts5", "1" if FTS5_AVAILABLE else "0"),
                ],
            )
            if FTS5_AVAILABLE:
                conn.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
                conn.execute(
                    "INSERT INTO events_fts(events_fts, rank) VALUES('integrity-check', 1)"
                )
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            self.abort()
            raise
        finally:
            conn.close()
            self._conn = None
            self._closed = True
        return self.stage_db_path, _sha256_file(self.stage_db_path), self.events_count

    def abort(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("ROLLBACK")
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()
            self._conn = None
        self._closed = True
        with contextlib.suppress(OSError):
            self.stage_db_path.unlink(missing_ok=True)


def invalidate_lane_telemetry(lane_root: Path) -> int:
    """Invalidate and remove a lane's telemetry manifest/DB before mutating published files."""
    return _remove_telemetry_artifacts(lane_root)


def build_telemetry_sqlite(
    stage_db_path: Path,
    *,
    lane: str,
    machine: str,
    detail: str,
    zone_name: str,
    generation: str,
    items: Sequence[ConversationTelemetry],
) -> tuple[str, int]:
    """Build a closed ``journal_mode=DELETE`` SQLite+FTS5 database at ``stage_db_path``."""
    stage_db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        stage_db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(str(stage_db_path))
    total_events = 0
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA locking_mode = NORMAL")
        conn.execute("PRAGMA synchronous = FULL")
        _begin_staging(conn, build_fts=True)
        with conn:
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("schema_version", str(TELEMETRY_SCHEMA_VERSION)),
                    ("lane", lane),
                    ("machine", machine),
                    ("detail", detail),
                    ("time_zone", zone_name),
                    ("generation", generation),
                    ("fts5", "1" if FTS5_AVAILABLE else "0"),
                ],
            )
            ordered = sorted(items, key=lambda c: c.conv_id)
            conn.executemany(
                "INSERT INTO conversations VALUES ("
                "?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        c.conv_id,
                        c.rel_path,
                        c.title,
                        c.harness,
                        c.project,
                        c.workspace,
                        c.machine,
                        1 if c.delegated else 0,
                        c.first_ts_utc,
                        c.last_ts_utc,
                        c.first_day,
                        c.last_day,
                        json.dumps(c.models, ensure_ascii=False),
                        json.dumps(c.skills, ensure_ascii=False),
                        json.dumps(c.mcp_servers, ensure_ascii=False),
                        json.dumps(c.plugins, ensure_ascii=False),
                        json.dumps(c.tools, ensure_ascii=False),
                        json.dumps(c.subagents, ensure_ascii=False),
                        c.user_turns,
                        c.assistant_turns,
                        c.reasoning_turns,
                        c.reasoning_chars,
                        c.tool_calls,
                        c.tool_errors,
                        c.input_tokens,
                        c.output_tokens,
                        c.reasoning_tokens,
                        c.cache_read_tokens,
                    )
                    for c in ordered
                ],
            )
            event_rows = []
            for c in ordered:
                for ev in c.events:
                    total_events += 1
                    event_rows.append(
                        (
                            c.conv_id,
                            c.rel_path,
                            ev.turn_index,
                            ev.ts_utc,
                            ev.local_day,
                            ev.local_ts,
                            ev.event_role,
                            ev.author_kind,
                            ev.message_kind,
                            ev.model,
                            1 if ev.model_observed else 0,
                            ev.invocation_kind,
                            ev.tool_name,
                            ev.mcp_server,
                            ev.skill_name,
                            ev.plugin_name,
                            ev.subagent_target,
                            ev.tool_call_id,
                            ev.command,
                            ev.target_path,
                            ev.exit_code,
                            None if ev.is_error is None else (1 if ev.is_error else 0),
                            ev.tool_status,
                            ev.err_sig,
                            ev.char_len,
                            ev.input_tokens,
                            ev.output_tokens,
                            ev.reasoning_tokens,
                            ev.cache_read_tokens,
                            ev.text,
                        )
                    )
            conn.executemany(
                "INSERT INTO events ("
                "conv_id, rel_path, turn_index, ts_utc, local_day, local_ts, "
                "event_role, author_kind, message_kind, model, model_observed, "
                "invocation_kind, tool_name, mcp_server, skill_name, plugin_name, "
                "subagent_target, tool_call_id, command, target_path, exit_code, "
                "is_error, tool_status, err_sig, char_len, input_tokens, "
                "output_tokens, reasoning_tokens, cache_read_tokens, text"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                event_rows,
            )
            if FTS5_AVAILABLE:
                conn.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
                conn.execute(
                    "INSERT INTO events_fts(events_fts, rank) VALUES('integrity-check', 1)"
                )
    finally:
        conn.close()
    return _sha256_file(stage_db_path), total_events


def harness_summary(db: Path, *, legacy: bool = False) -> dict[str, dict[str, Any]]:
    """Summarize a closed telemetry file. Limit work on older, external mirrors."""
    uri = db.absolute().as_uri() + "?mode=ro&immutable=1"
    with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as conn:
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA query_only = ON")
        activity = "COALESCE(last_ts_utc, first_ts_utc)"
        if legacy:
            _set_query_deadline(conn, 0.2)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1 << 20)
            columns = {r[1] for r in conn.execute("PRAGMA table_info(conversations)")}
            if {"last_activity", "started_at"} <= columns:
                activity = "COALESCE(last_activity, started_at)"
        rows = conn.execute(
            f"SELECT harness, COUNT(*), MAX({activity}) FROM conversations GROUP BY harness"
        )
        return {
            name: {"conversations": count, "latest_activity": stamp}
            for name, count, stamp in (rows.fetchmany(256) if legacy else rows)
        }


def publish_staged_telemetry(
    lane_root: Path,
    stage_db_path: Path,
    *,
    lane: str,
    machine: str,
    detail: str,
    zone_name: str,
    generation: str,
    md_digest: str,
    db_sha256: str,
    conversations_count: int,
    events_count: int,
) -> None:
    """Atomically publish closed ``stage_db_path`` and last-committed generation manifest."""
    harnesses = harness_summary(stage_db_path)
    lane_root.mkdir(parents=True, exist_ok=True)
    manifest_path = lane_root / TELEMETRY_MANIFEST_NAME
    db_path = lane_root / TELEMETRY_DB_NAME
    with contextlib.suppress(OSError):
        manifest_path.unlink(missing_ok=True)
    try:
        os.replace(stage_db_path, db_path)
    except OSError as exc:
        import errno
        import shutil

        if exc.errno != errno.EXDEV:
            raise
        part_db = db_path.with_name(db_path.name + ".part")
        try:
            shutil.copyfile(stage_db_path, part_db)
            os.replace(part_db, db_path)
        except BaseException:
            with contextlib.suppress(OSError):
                part_db.unlink(missing_ok=True)
            raise
        with contextlib.suppress(OSError):
            stage_db_path.unlink(missing_ok=True)
    manifest_data = (
        json.dumps(
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "lane": lane,
                "machine": machine,
                "detail": detail,
                "time_zone": zone_name,
                "generation": generation,
                "markdown_digest": md_digest,
                "db_sha256": db_sha256,
                "conversations": conversations_count,
                "harnesses": harnesses,
                "events": events_count,
                "fts5": FTS5_AVAILABLE,
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )
    tmp_manifest = lane_root / (TELEMETRY_MANIFEST_NAME + ".part")
    try:
        tmp_manifest.write_bytes(manifest_data)
        os.replace(tmp_manifest, manifest_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_manifest.unlink(missing_ok=True)
        raise


# -- Hardened read-only MCP query & aggregation engine ----------------------------------

_EXPECTED_TABLES = frozenset({"meta", "conversations", "events"})
_EXPECTED_CONV_COLS = frozenset(
    {
        "conv_id",
        "rel_path",
        "title",
        "harness",
        "project",
        "workspace",
        "machine",
        "delegated",
        "first_ts_utc",
        "last_ts_utc",
        "first_day",
        "last_day",
        "models_json",
        "skills_json",
        "mcp_servers_json",
        "plugins_json",
        "tools_json",
        "subagents_json",
        "user_turns",
        "assistant_turns",
        "reasoning_turns",
        "reasoning_chars",
        "tool_calls",
        "tool_errors",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cache_read_tokens",
    }
)
_EXPECTED_EVENT_COLS = frozenset(
    {
        "conv_id",
        "rel_path",
        "turn_index",
        "ts_utc",
        "local_day",
        "local_ts",
        "event_role",
        "author_kind",
        "message_kind",
        "model",
        "model_observed",
        "invocation_kind",
        "tool_name",
        "mcp_server",
        "skill_name",
        "plugin_name",
        "subagent_target",
        "tool_call_id",
        "command",
        "target_path",
        "exit_code",
        "is_error",
        "tool_status",
        "err_sig",
        "char_len",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cache_read_tokens",
        "text",
    }
)


def fts_phrase_query(query: str) -> str:
    """Turn arbitrary search text into safe double-quoted FTS5 phrase/token terms."""
    if "\x00" in query:
        raise UsageError("query must not contain NUL bytes")
    if len(query) > 512:
        raise UsageError("query exceeds 512 characters")
    terms = [t for t in query.split() if t]
    if not terms:
        raise UsageError("query must contain at least one search term")
    if len(terms) > 24:
        raise UsageError("query exceeds 24 search terms")
    return " ".join('"' + term.replace('"', '""') + '"' for term in terms)


def validate_day_arg(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _DAY_RE.match(value.strip()):
        raise UsageError(f"{name} must be YYYY-MM-DD")
    cleaned = value.strip()
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise UsageError(f"{name} is not a valid calendar date: {cleaned}") from exc
    return cleaned


def _open_validated_machine_db(
    root: Path,
    machine_dir: Path,
    *,
    expected_lane: str = "open",
    machine_name: str | None = None,
    deadline: float | None = None,
    fast_local: bool = False,
) -> tuple[sqlite3.Connection | None, bool, str | None]:
    """Return ``(conn, has_fts, skip_reason)`` for one machine folder (or generation dir)."""
    mach = machine_name if machine_name is not None else machine_dir.name
    if not _SAFE_MACHINE_RE.match(mach) or mach.isdigit() or _DASHED_IPV4_RE.fullmatch(mach):
        return None, False, f"{mach}: invalid machine folder name"
    if expected_lane not in ("open", "hidden"):
        return None, False, f"{mach}: unsupported expected lane"
    try:
        if machine_dir.is_symlink():
            return None, False, f"{mach}: symlinked machine folder refused"
        resolved_dir = machine_dir.resolve()
        if resolved_dir != Path(os.path.abspath(machine_dir)) or not resolved_dir.is_relative_to(
            root
        ):
            return None, False, f"{mach}: junction or path escape refused"
    except OSError:
        return None, False, f"{mach}: directory stat failed"

    manifest_path = resolved_dir / TELEMETRY_MANIFEST_NAME
    db_path = resolved_dir / TELEMETRY_DB_NAME
    if not db_path.exists() and not manifest_path.exists():
        return None, False, None  # machine simply has no telemetry DB yet (not an error)
    try:
        if manifest_path.is_symlink() or db_path.is_symlink():
            return None, False, f"{mach}: symlinked telemetry file refused"
        mst = os.lstat(manifest_path)
        dst = os.lstat(db_path)
    except FileNotFoundError:
        return None, False, f"{mach}: generation incomplete (sync in progress)"
    except OSError:
        return None, False, f"{mach}: telemetry stat failed"

    if not stat.S_ISREG(mst.st_mode) or not stat.S_ISREG(dst.st_mode) or mst.st_size > 65536:
        return None, False, f"{mach}: invalid telemetry file type"
    if not _valid_rollback_sqlite_header(db_path):
        return None, False, f"{mach}: invalid or non-DELETE SQLite header or sidecar present"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, False, f"{mach}: unreadable telemetry manifest"
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != TELEMETRY_SCHEMA_VERSION
        or manifest.get("lane") != expected_lane
        or manifest.get("machine") != mach
    ):
        return None, False, f"{mach}: manifest metadata mismatch"
    expected_sha = manifest.get("db_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return None, False, f"{mach}: missing manifest db_sha256"
    manifest_gen = manifest.get("generation")
    if not isinstance(manifest_gen, str) or len(manifest_gen) != 64:
        return None, False, f"{mach}: missing manifest generation"

    if not fast_local:
        try:
            actual_sha = _sha256_file(db_path)
        except OSError:
            return None, False, f"{mach}: failed hashing telemetry.sqlite"
        if actual_sha != expected_sha:
            return None, False, f"{mach}: generation digest mismatch (sync in progress)"

    if deadline is not None and time.monotonic() >= deadline:
        return None, False, f"{mach}: request time budget exceeded"
    return _connect_hardened(
        db_path,
        mach,
        expected_generation=manifest_gen,
        expected_lane=expected_lane,
        deadline=deadline,
        fast_local=fast_local,
    )


def _set_query_deadline(
    conn: sqlite3.Connection, timeout_s: float, *, outer_deadline: float | None = None
) -> bool:
    """Attach a bounded SQLite progress deadline. Returns False if already expired."""
    now = time.monotonic()
    deadline = now + timeout_s
    if outer_deadline is not None:
        deadline = min(deadline, outer_deadline)
    if deadline <= now:
        return False
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    return True


def _connect_hardened(
    db_path: Path,
    mach: str,
    *,
    expected_generation: str,
    expected_lane: str = "open",
    deadline: float | None = None,
    fast_local: bool = False,
) -> tuple[sqlite3.Connection | None, bool, str | None]:
    if deadline is not None and time.monotonic() >= deadline:
        return None, False, f"{mach}: request time budget exceeded"
    uri = f"{db_path.as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    except sqlite3.Error:
        return None, False, f"{mach}: sqlite open failed"
    try:
        if hasattr(conn, "enable_load_extension"):
            with contextlib.suppress(sqlite3.Error):
                conn.enable_load_extension(False)
        if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_ATTACHED"):
            with contextlib.suppress(sqlite3.Error):
                conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        if not _set_query_deadline(conn, 15.0, outer_deadline=deadline):
            conn.close()
            return None, False, f"{mach}: request time budget exceeded"
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 2000")
        if hasattr(sqlite3, "SQLITE_DBCONFIG_DEFENSIVE") and hasattr(conn, "setconfig"):
            with contextlib.suppress(Exception):
                conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)

        app_id = conn.execute("PRAGMA application_id").fetchone()[0]
        user_ver = conn.execute("PRAGMA user_version").fetchone()[0]
        if app_id != TELEMETRY_APP_ID or user_ver != TELEMETRY_SCHEMA_VERSION:
            conn.close()
            return None, False, f"{mach}: unexpected application_id or user_version"

        objs = conn.execute("SELECT type, name, sql FROM sqlite_master").fetchall()
        types_present = {str(r[0]) for r in objs}
        if types_present & {"trigger", "view"}:
            conn.close()
            return None, False, f"{mach}: triggers or views forbidden in telemetry.sqlite"
        tables = {str(r[1]) for r in objs if r[0] == "table"}
        if not (tables >= _EXPECTED_TABLES):
            conn.close()
            return None, False, f"{mach}: missing expected telemetry tables"
        conv_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(conversations)")}
        ev_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(events)")}
        if not (conv_cols >= _EXPECTED_CONV_COLS and ev_cols >= _EXPECTED_EVENT_COLS):
            conn.close()
            return None, False, f"{mach}: unexpected telemetry column layout"
        meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        if (
            meta_rows.get("lane") != expected_lane
            or meta_rows.get("machine") != mach
            or meta_rows.get("generation") != expected_generation
        ):
            conn.close()
            return None, False, f"{mach}: internal meta lane/machine/generation mismatch"
        if not fast_local:
            bad_conv = conn.execute(
                "SELECT 1 FROM conversations WHERE "
                "typeof(delegated) != 'integer' OR delegated NOT IN (0, 1) "
                "OR typeof(user_turns) != 'integer' "
                "OR typeof(assistant_turns) != 'integer' "
                "OR typeof(reasoning_turns) != 'integer' "
                "OR typeof(reasoning_chars) != 'integer' "
                "OR typeof(tool_calls) != 'integer' "
                "OR typeof(tool_errors) != 'integer' "
                "OR (input_tokens IS NOT NULL AND typeof(input_tokens) != 'integer') "
                "OR (output_tokens IS NOT NULL AND typeof(output_tokens) != 'integer') "
                "OR (reasoning_tokens IS NOT NULL AND typeof(reasoning_tokens) != 'integer') "
                "OR (cache_read_tokens IS NOT NULL AND typeof(cache_read_tokens) != 'integer') "
                "LIMIT 1"
            ).fetchone()
            bad_ev = conn.execute(
                "SELECT 1 FROM events WHERE "
                "typeof(turn_index) != 'integer' "
                "OR typeof(model_observed) != 'integer' OR model_observed NOT IN (0, 1) "
                "OR typeof(char_len) != 'integer' "
                "OR (exit_code IS NOT NULL AND typeof(exit_code) != 'integer') "
                "OR (is_error IS NOT NULL AND "
                "(typeof(is_error) != 'integer' OR is_error NOT IN (0, 1))) "
                "OR (input_tokens IS NOT NULL AND typeof(input_tokens) != 'integer') "
                "OR (output_tokens IS NOT NULL AND typeof(output_tokens) != 'integer') "
                "OR (reasoning_tokens IS NOT NULL AND typeof(reasoning_tokens) != 'integer') "
                "OR (cache_read_tokens IS NOT NULL AND typeof(cache_read_tokens) != 'integer') "
                "LIMIT 1"
            ).fetchone()
            if bad_conv is not None or bad_ev is not None:
                conn.close()
                return None, False, f"{mach}: corrupt integer column value"
        has_fts = "events_fts" in tables and FTS5_AVAILABLE
        conn.row_factory = sqlite3.Row
        return conn, has_fts, None
    except sqlite3.Error:
        conn.close()
        return None, False, f"{mach}: schema verification failed"


def _iter_machine_dbs(
    root: Path,
    machine_filter: str | None,
    *,
    expected_lane: str = "open",
    machine_dirs: dict[str, Path] | None = None,
    deadline: float | None = None,
    fast_local: bool = False,
) -> tuple[list[tuple[str, sqlite3.Connection, bool]], list[str]]:
    if not root.is_dir():
        return [], []
    opened: list[tuple[str, sqlite3.Connection, bool]] = []
    skipped: list[str] = []
    want = machine_filter.strip().lower() if machine_filter and machine_filter.strip() else None
    if machine_dirs is not None:
        for mach, entry in sorted(machine_dirs.items(), key=lambda kv: kv[0].lower()):
            if want and mach.lower() != want:
                continue
            if deadline is not None and time.monotonic() >= deadline:
                skipped.append(f"{mach}: request time budget exceeded")
                continue
            try:
                is_dir = entry.is_dir() and not entry.is_symlink()
            except OSError:
                skipped.append(f"{mach}: stat failed")
                continue
            if not is_dir:
                skipped.append(f"{mach}: committed generation directory missing")
                continue
            conn, has_fts, reason = _open_validated_machine_db(
                root,
                entry,
                expected_lane=expected_lane,
                machine_name=mach,
                deadline=deadline,
                fast_local=fast_local,
            )
            if reason:
                skipped.append(reason)
            elif conn is not None:
                opened.append((mach, conn, has_fts))
        return opened, skipped
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return [], ["root: directory listing failed"]
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            is_dir = entry.is_dir() and not entry.is_symlink()
        except OSError:
            skipped.append(f"{entry.name}: stat failed")
            continue
        if not is_dir:
            if entry.is_symlink():
                skipped.append(f"{entry.name}: symlinked machine folder refused")
            continue
        if want and entry.name.lower() != want:
            continue
        if deadline is not None and time.monotonic() >= deadline:
            skipped.append(f"{entry.name}: request time budget exceeded")
            continue
        conn, has_fts, reason = _open_validated_machine_db(
            root, entry, expected_lane=expected_lane, deadline=deadline, fast_local=fast_local
        )
        if reason:
            skipped.append(reason)
        elif conn is not None:
            opened.append((entry.name, conn, has_fts))
    return opened, skipped


def compute_markdown_digest(machine_dir: Path) -> str:
    """Recompute the deterministic ``markdown_digest`` over all ``*.md`` in ``machine_dir``."""
    md_h = hashlib.sha256()
    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(machine_dir, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and not (base / d).is_symlink()
        )
        for name in sorted(filenames):
            if not name.lower().endswith(".md"):
                continue
            p = base / name
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(machine_dir).as_posix()
            entries.append((rel, p))
    for rel, p in sorted(entries, key=lambda kv: kv[0]):
        md_h.update(rel.encode("utf-8") + b"\x00")
        md_h.update(hashlib.sha256(p.read_bytes()).digest() + b"\n")
    return md_h.hexdigest()


def validate_machine_telemetry_dir(
    root: Path,
    machine_dir: Path,
    *,
    expected_lane: str = "open",
    machine_name: str | None = None,
    verify_markdown_digest: bool = False,
) -> tuple[bool, str | None]:
    """Run full hardened SQLite + manifest validation on a machine/generation dir."""
    conn, _has_fts, reason = _open_validated_machine_db(
        root, machine_dir, expected_lane=expected_lane, machine_name=machine_name
    )
    if conn is not None:
        conn.close()
        if verify_markdown_digest:
            mp = machine_dir / TELEMETRY_MANIFEST_NAME
            try:
                manifest = json.loads(mp.read_text(encoding="utf-8"))
                expected_md = manifest.get("markdown_digest")
                actual_md = compute_markdown_digest(machine_dir)
            except (OSError, ValueError):
                return False, "failed verifying markdown_digest"
            if not isinstance(expected_md, str) or actual_md != expected_md:
                return False, "markdown_digest mismatch (tampered or extra .md files)"
        return True, None
    return False, reason or "telemetry.sqlite or .telemetry.manifest.json missing"


_STRICT_INT_EVENT_KEYS = frozenset(
    {"exit_code", "input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens"}
)


def _strict_sql_int(value: Any, *, allow_none: bool = False) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"corrupt integer column value: {value!r}")


# Only let a text signature decide when explicit success/failure data is absent.
# Keep in step with the result counter above, including older full-detail mirrors.
_FAILED_TOOL_RESULT = (
    "e.event_role = 'tool_result' "
    "AND (e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
    "OR (e.err_sig IS NOT NULL AND e.err_sig != '' AND e.is_error IS NULL "
    "AND e.exit_code IS NULL AND COALESCE(e.tool_status, '') != 'succeeded') "
    "OR e.tool_status IN ('failed', 'cancelled', 'timeout'))"
)


_VerifiedMachines = tuple[list[tuple[str, sqlite3.Connection, bool]], list[str]]


def query_event_probes(
    root: Path,
    probes: Sequence[dict[str, Any]],
    *,
    expected_lane: str,
    machine_dirs: dict[str, Path] | None,
    deadline: float | None,
) -> list[dict[str, Any]]:
    """Run independent evidence probes against one request's verified machine handles."""
    if not probes:
        return []
    machines = _iter_machine_dbs(
        root, None, expected_lane=expected_lane, machine_dirs=machine_dirs, deadline=deadline
    )
    try:
        return [
            query_telemetry_events(
                root, **probe, expected_lane=expected_lane, deadline=deadline, _verified=machines
            )
            for probe in probes
        ]
    finally:
        for _mach, conn, _fts in machines[0]:
            conn.close()


_FAST_COUNT_CAP = 2000
_ECHO_ROLES = frozenset({"user", "assistant", "peer_agent"})
_ECHO_WINDOW_S = 300.0


def _parse_utc_epoch(ts_utc: Any) -> float | None:
    if not isinstance(ts_utc, str) or not ts_utc:
        return None
    try:
        dt = datetime.fromisoformat(ts_utc.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.timestamp() if dt.tzinfo is not None else None


_EchoBuckets = dict[tuple[str, str, str, bytes], list[tuple[float, set[str], dict[str, Any]]]]


def _collapse_echo_hits(
    hits: list[dict[str, Any]], *, echo_window_s: float = _ECHO_WINDOW_S,
    buckets: _EchoBuckets | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Group only distinct harnesses close to the original, in one project and machine."""
    if buckets is None:
        buckets = {}
    out = []
    for hit in hits:
        digest = hit.pop("_echo_key", None)
        short = hit.pop("_short_echo", False)
        stamp = _parse_utc_epoch(hit.get("ts_utc")) if digest else None
        harness = hit.get("harness")
        if (stamp is None or hit["event_role"] not in _ECHO_ROLES
                or not harness or harness == "unknown"):
            out.append(hit)
            continue
        key = (hit["machine"], hit["project"], hit["event_role"], digest)
        groups = buckets.setdefault(key, [])
        window = min(60.0, echo_window_s) if short else echo_window_s
        for anchor, seen, representative in groups:
            if harness not in seen and abs(stamp - anchor) <= window:
                seen.add(harness)
                representative["echo_count"] = len(seen)
                representative["echo_harnesses"] = sorted(seen)
                break
        else:
            groups.append((stamp, {harness}, hit))
            out.append(hit)
    return out, len(hits) - len(out)


_EVENT_ORDER = "ORDER BY e.ts_utc DESC, e.conv_id ASC, e.turn_index DESC, e.rowid ASC"
_NULLABLE_EVENT_TEXT = (
    "ts_utc", "local_ts", "local_day", "model", "invocation_kind", "tool_name", "mcp_server",
    "skill_name", "plugin_name", "subagent_target", "tool_call_id", "command", "target_path",
    "tool_status", "err_sig",
)
_REQUIRED_EVENT_TEXT = ("conv_id", "rel_path", "event_role", "author_kind", "message_kind", "text")
_REQUIRED_CONV_TEXT = ("machine", "title", "project", "harness", "workspace")


def _event_hit(r: sqlite3.Row, mach: str, max_chars: int, dedupe: bool) -> dict[str, Any]:
    """Validate before clipping, grouping, or merging this machine with other results."""
    for key in (*_REQUIRED_EVENT_TEXT, *_REQUIRED_CONV_TEXT):
        if not isinstance(r[key], str):
            raise ValueError(f"corrupt text column: {key}")
    for key in _NULLABLE_EVENT_TEXT:
        if r[key] is not None and not isinstance(r[key], str):
            raise ValueError(f"corrupt optional text column: {key}")
    for key in ("delegated", "model_observed", "is_error"):
        if key == "is_error" and r[key] is None:
            continue
        if _strict_sql_int(r[key]) not in (0, 1):
            raise ValueError(f"corrupt boolean column: {key}")
    text = r["text"]
    entry: dict[str, Any] = {
        "machine": r["machine"] or mach,
        "path": f"{r['machine'] or mach}/{r['rel_path']}",
        "conv_id": r["conv_id"],
        "title": r["title"],
        "project": r["project"],
        "harness": r["harness"],
        "delegated": bool(r["delegated"]),
        "turn_index": _strict_sql_int(r["turn_index"]),
        "ts_utc": r["ts_utc"],
        "local_ts": r["local_ts"],
        "local_day": r["local_day"],
        "event_role": r["event_role"],
        "model": r["model"],
        "model_observed": bool(r["model_observed"]),
        "char_len": _strict_sql_int(r["char_len"]),
        "text": text[:max_chars],
        "text_truncated": len(text) > max_chars,
    }
    for key in _NULLABLE_EVENT_TEXT:
        if key not in entry and r[key] is not None:
            entry[key] = r[key]
    for key in _STRICT_INT_EVENT_KEYS:
        if r[key] is not None:
            entry[key] = _strict_sql_int(r[key])
    if r["is_error"] is not None:
        entry["is_error"] = bool(r["is_error"])
    if dedupe and r["event_role"] in _ECHO_ROLES:
        normalized = " ".join(text.split()).lower()
        if normalized:
            entry["_echo_key"] = hashlib.sha256(normalized.encode("utf-8")).digest()
            entry["_short_echo"] = len(normalized) < 24 or normalized.count(" ") < 3
    return entry


def _recent_fts_ids(
    conn: sqlite3.Connection, role: str, selection: str, params: list[Any], size: int,
) -> list[sqlite3.Row]:
    """Only trust a complete page from the bounded, ordered role-index prefix."""
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_events_role_ts'"
    ).fetchone():
        return []
    # Unary + keeps SQLite from restarting MATCH for each candidate rowid.
    # Intersect the FTS posting list with a bounded set of recent role-index
    # entries before fetching events. The full filters and order still apply.
    return conn.execute(
        f"SELECT e.rowid {selection} AND +fts.rowid IN ("
        f"SELECT e.rowid FROM events e INDEXED BY idx_events_role_ts "
        f"WHERE e.event_role = ? {_EVENT_ORDER} LIMIT ?) {_EVENT_ORDER} LIMIT ?",
        [*params, role, 2048, size],
    ).fetchall()


def _machine_hits(
    conn: sqlite3.Connection, mach: str, from_clause: str, where: str, params: list[Any],
    *, target: int, fast_local: bool, fts_role: str | None, dedupe: bool, max_chars: int,
) -> tuple[list[dict[str, Any]], int, bool, int]:
    """Refill in SQL order until this machine has a page plus a distinct lookahead."""
    selection = f"{from_clause}WHERE {where}"
    size = min(500, max(50, target * 2) if dedupe else target)
    ordered: list[sqlite3.Row] | None = None
    if fast_local:
        # Keep the narrow IDs from the capped count. OFFSET 0 prevents SQLite
        # flattening the subquery and sorting every match before the cap.
        sample = conn.execute(
            f"SELECT e.rowid FROM (SELECT e.rowid AS rowid, e.ts_utc, e.conv_id, "
            f"e.turn_index {selection} LIMIT ? OFFSET 0) AS e {_EVENT_ORDER}",
            [*params, _FAST_COUNT_CAP + 1],
        ).fetchall()
        count = len(sample)
        if count <= _FAST_COUNT_CAP:
            ordered = sample
    else:
        count = conn.execute(f"SELECT COUNT(*) {selection}", params).fetchone()[0]
    exact = not fast_local or count <= _FAST_COUNT_CAP
    hits: list[dict[str, Any]] = []
    buckets: _EchoBuckets = {}
    consumed = collapsed = 0
    while len(hits) < target and (not exact or consumed < count):
        if ordered is not None:
            ids = ordered[consumed:consumed + size]
        else:
            ids = []
            if not exact and not consumed and fts_role and size <= 200:
                ids = _recent_fts_ids(conn, fts_role, selection, params, size)
            if len(ids) < size:
                ids = conn.execute(
                    f"SELECT e.rowid {selection} {_EVENT_ORDER} LIMIT ? OFFSET ?",
                    [*params, size, consumed],
                ).fetchall()
        if not ids:
            break
        # Late materialization keeps event text out of the ORDER BY temp B-tree.
        rowids = [r[0] for r in ids]
        rows = {r["_id"]: r for r in conn.execute(
            f"SELECT e.rowid AS _id, e.*, c.title, c.harness, c.project, c.workspace, "
            f"c.machine, c.delegated FROM events e JOIN conversations c ON c.conv_id = e.conv_id "
            f"WHERE e.rowid IN ({','.join('?' * len(rowids))})", rowids,
        )}
        if len(rows) != len(rowids):
            raise ValueError("inconsistent telemetry event identities")
        batch = [_event_hit(rows[rid], mach, max_chars, dedupe) for rid in rowids]
        if dedupe:
            batch, removed = _collapse_echo_hits(batch, buckets=buckets)
            collapsed += removed
        hits.extend(batch)
        consumed += len(ids)
        if len(ids) < size:
            break
    return hits, count if exact else _FAST_COUNT_CAP, exact, collapsed


def query_telemetry_events(
    root: Path,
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
    errors_only: bool = False,
    include_delegated: bool = False,
    limit: int = 20,
    offset: int = 0,
    max_chars_per_event: int = 800,
    max_payload_bytes: int = 220_000,
    expected_lane: str = "open",
    machine_dirs: dict[str, Path] | None = None,
    deadline: float | None = None,
    _verified: _VerifiedMachines | None = None,
    fast_local: bool = False,
    dedupe: bool = False,
) -> dict[str, Any]:
    """Query event-level telemetry across all verified machine databases under ``root``.

    ``fast_local=True`` is reserved for local CLI reads (never untrusted MCP/server
    callers): it keeps all O(1) symlink/header/manifest/schema/meta checks and per-row
    integer checks while skipping the O(bytes) DB SHA-256 and O(rows) ``typeof`` scans,
    and caps ``COUNT(*)`` at :data:`_FAST_COUNT_CAP` when more rows exist.
    """
    d_from = validate_day_arg(date_from, "date_from")
    d_to = validate_day_arg(date_to, "date_to")
    if d_from and d_to and d_from > d_to:
        raise UsageError("date_from must not be after date_to")
    if event_role is not None and event_role not in EVENT_ROLES:
        raise UsageError(f"event_role must be one of {', '.join(EVENT_ROLES)}")
    if invocation_kind is not None and invocation_kind not in INVOCATION_KINDS:
        raise UsageError(f"invocation_kind must be one of {', '.join(INVOCATION_KINDS)}")
    fts_expr = fts_phrase_query(query) if (query is not None and query.strip()) else None
    raw_terms = [t.lower() for t in (query or "").split() if t] if fts_expr else []

    if _verified is None:
        opened, skipped = _iter_machine_dbs(
            root,
            machine,
            expected_lane=expected_lane,
            machine_dirs=machine_dirs,
            deadline=deadline,
            fast_local=fast_local,
        )
    else:
        opened, initial_skips = _verified
        skipped = initial_skips.copy()
    all_hits: list[dict[str, Any]] = []
    queried_machines: list[str] = []
    total_matching = 0
    total_exact = True
    duplicates_collapsed = 0
    target = offset + limit + 1

    try:
        for mach, conn, has_fts in opened:
            if not _set_query_deadline(conn, 15.0, outer_deadline=deadline):
                skipped.append(f"{mach}: request time budget exceeded")
                continue
            where: list[str] = ["1=1"]
            params: list[Any] = []
            if fts_expr and has_fts:
                from_clause = (
                    "FROM events_fts fts CROSS JOIN events e ON e.rowid = fts.rowid "
                    "JOIN conversations c ON c.conv_id = e.conv_id "
                )
                where.append("events_fts MATCH ?")
                params.append(fts_expr)
            else:
                from_clause = (
                    "FROM events e JOIN conversations c ON c.conv_id = e.conv_id "
                )
                if fts_expr:
                    for term in raw_terms:
                        where.append("INSTR(LOWER(e.text), ?) > 0")
                        params.append(term)
            if not include_delegated:
                where.append("c.delegated IS NOT 1" if fast_local else "c.delegated = 0")
            if d_from:
                where.append("e.local_day IS NOT NULL AND e.local_day >= ?")
                params.append(d_from)
            if d_to:
                where.append("e.local_day IS NOT NULL AND e.local_day <= ?")
                params.append(d_to)
            if event_role:
                where.append("e.event_role = ?")
                params.append(event_role)
            if invocation_kind:
                where.append("e.invocation_kind = ?")
                params.append(invocation_kind)
            if tool_name:
                where.append("LOWER(e.tool_name) = ?")
                params.append(tool_name.strip().lower())
            if skill_name:
                where.append("LOWER(e.skill_name) = ?")
                params.append(skill_name.strip().lower())
            if mcp_server:
                where.append("LOWER(e.mcp_server) = ?")
                params.append(mcp_server.strip().lower())
            if plugin_name:
                where.append("LOWER(e.plugin_name) = ?")
                params.append(plugin_name.strip().lower())
            if subagent_target:
                where.append("INSTR(LOWER(COALESCE(e.subagent_target, '')), ?) > 0")
                params.append(subagent_target.strip().lower())
            if model:
                where.append("INSTR(LOWER(COALESCE(e.model, '')), ?) > 0")
                params.append(model.strip().lower())
            if harness:
                where.append("LOWER(c.harness) = ?")
                params.append(harness.strip().lower())
            if project:
                where.append("INSTR(LOWER(c.project), ?) > 0")
                params.append(project.strip().lower())
            if conv_id:
                where.append("e.conv_id = ?")
                params.append(conv_id.strip())
            if is_error is not None:
                where.append("e.is_error = ?")
                params.append(1 if is_error else 0)
            if errors_only:
                where.append(_FAILED_TOOL_RESULT)

            where_sql = " AND ".join(where)
            try:
                m_hits, m_count, m_exact, collapsed = _machine_hits(
                    conn, mach, from_clause, where_sql, params, target=target,
                    fast_local=fast_local, fts_role=event_role if fts_expr and has_fts else None,
                    dedupe=dedupe, max_chars=max_chars_per_event,
                )
            except (sqlite3.Error, ValueError, TypeError, OverflowError):
                skipped.append(f"{mach}: query execution or row validation failed")
                continue

            queried_machines.append(mach)
            total_matching += m_count
            if not m_exact:
                total_exact = False
            duplicates_collapsed += collapsed
            all_hits.extend(m_hits)
    finally:
        if _verified is None:
            for _m, conn, _f in opened:
                conn.close()

    # Each machine has independent echo groups. SQLite puts even empty TEXT before NULL.
    all_hits.sort(key=lambda x: (x["machine"], x["conv_id"], -x["turn_index"]))
    all_hits.sort(key=lambda x: (x["ts_utc"] is not None, x["ts_utc"] or ""), reverse=True)
    window = all_hits[offset : offset + limit]
    response_truncated = False
    fitted: list[dict[str, Any]] = []
    running_bytes = 512
    for hit in window:
        item_bytes = len(json.dumps(hit, ensure_ascii=False).encode("utf-8")) + 4
        if fitted and running_bytes + item_bytes > max_payload_bytes:
            response_truncated = True
            break
        fitted.append(hit)
        running_bytes += item_bytes

    has_more = offset + len(fitted) < len(all_hits)
    out: dict[str, Any] = {
        "events": fitted,
        "returned": len(fitted),
        "offset": offset,
        "total_matches": total_matching,
        "has_more": has_more,
        "response_truncated": response_truncated,
        "machines_queried": queried_machines,
        "partial": bool(skipped),
        "skipped_machines": skipped,
    }
    if not total_exact:
        out["total_matches_exact"] = False
    if dedupe:
        out["deduped"] = True
        out["duplicates_collapsed"] = duplicates_collapsed
    return out


def _top_rows(counter: Counter[str], top_k: int, key_name: str) -> list[dict[str, Any]]:
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [{key_name: k, "count": v} for k, v in ordered]


# Validate the selected summary rows inside the existing aggregate scan, including
# the overflow fallback. No separate table walk is needed for local mirrors.
_BAD_SUMMARY_ROW = " OR ".join((
    "typeof(c.delegated) != 'integer' OR c.delegated NOT IN (0,1)",
    "typeof(e.model_observed) != 'integer' OR e.model_observed NOT IN (0,1)",
    "(e.is_error IS NOT NULL AND (typeof(e.is_error) != 'integer' OR e.is_error NOT IN (0,1)))",
    "typeof(e.turn_index) != 'integer' OR typeof(e.char_len) != 'integer'",
    *(f"typeof(e.{k}) NOT IN ('integer','null')" for k in sorted(_STRICT_INT_EVENT_KEYS)),
    *(f"typeof(e.{k}) NOT IN ('text','null')" for k in _NULLABLE_EVENT_TEXT),
    *(f"typeof(e.{k}) != 'text'" for k in _REQUIRED_EVENT_TEXT),
    *(f"typeof(c.{k}) != 'text'" for k in _REQUIRED_CONV_TEXT),
    *(f"typeof(c.{k}) NOT IN ('text','null')"
      for k in ("first_ts_utc", "last_ts_utc", "first_day", "last_day")),
))


def summarize_telemetry_root(
    root: Path,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
    project: str | None = None,
    harness: str | None = None,
    machine: str | None = None,
    model: str | None = None,
    include_delegated: bool = False,
    top_k: int = 15,
    expected_lane: str = "open",
    machine_dirs: dict[str, Path] | None = None,
    deadline: float | None = None,
    fast_local: bool = False,
) -> dict[str, Any]:
    """Aggregate telemetry facet counts across all verified machine DBs (aggregate-before-top-K)."""
    d_from = validate_day_arg(date_from, "date_from")
    d_to = validate_day_arg(date_to, "date_to")
    if d_from and d_to and d_from > d_to:
        raise UsageError("date_from must not be after date_to")

    opened, skipped = _iter_machine_dbs(
        root,
        machine,
        expected_lane=expected_lane,
        machine_dirs=machine_dirs,
        deadline=deadline,
        fast_local=fast_local,
    )
    queried_machines: list[str] = []
    by_role: Counter[str] = Counter()
    by_harness: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    by_invocation: Counter[str] = Counter()
    skills: Counter[str] = Counter()
    mcp_servers: Counter[str] = Counter()
    mcp_tools: Counter[str] = Counter()
    plugins: Counter[str] = Counter()
    subagents: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    tool_errors: Counter[str] = Counter()
    daily: dict[str, Counter[str]] = {}

    total_convs = 0
    total_events = 0
    reasoning_chars = 0
    tok_totals: Counter[str] = Counter()
    tok_events = 0

    try:
        for mach, conn, _has_fts in opened:
            if not _set_query_deadline(conn, 15.0, outer_deadline=deadline):
                skipped.append(f"{mach}: request time budget exceeded")
                continue
            where: list[str] = ["1=1"]
            params: list[Any] = []
            if not include_delegated:
                where.append("c.delegated IS NOT 1" if fast_local else "c.delegated = 0")
            if d_from:
                where.append("e.local_day IS NOT NULL AND e.local_day >= ?")
                params.append(d_from)
            if d_to:
                where.append("e.local_day IS NOT NULL AND e.local_day <= ?")
                params.append(d_to)
            if project:
                where.append("INSTR(LOWER(c.project), ?) > 0")
                params.append(project.strip().lower())
            if harness:
                where.append("LOWER(c.harness) = ?")
                params.append(harness.strip().lower())
            if model:
                where.append("INSTR(LOWER(COALESCE(e.model, '')), ?) > 0")
                params.append(model.strip().lower())
            where_sql = " AND ".join(where)
            from_where = (
                f"FROM events e JOIN conversations c ON c.conv_id = e.conv_id "
                f"WHERE {where_sql}"
            )

            m_by_role: Counter[str] = Counter()
            m_by_harness: Counter[str] = Counter()
            m_by_model: Counter[str] = Counter()
            m_by_invocation: Counter[str] = Counter()
            m_skills: Counter[str] = Counter()
            m_mcp_servers: Counter[str] = Counter()
            m_mcp_tools: Counter[str] = Counter()
            m_plugins: Counter[str] = Counter()
            m_subagents: Counter[str] = Counter()
            m_tools: Counter[str] = Counter()
            m_tool_errors: Counter[str] = Counter()
            m_daily: dict[str, Counter[str]] = {}
            m_tok_totals: Counter[str] = Counter()

            try:
                # 1. Core counts, token totals, and out-of-range token validation in SQL C.
                try:
                    agg = conn.execute(
                        f"SELECT COUNT(*), COUNT(DISTINCT e.conv_id), "
                        f"COALESCE(SUM(CASE WHEN e.event_role = 'reasoning' "
                        f"THEN e.char_len ELSE 0 END), 0), "
                        f"SUM(CASE WHEN e.input_tokens IS NOT NULL OR e.output_tokens IS NOT NULL "
                        f"OR e.reasoning_tokens IS NOT NULL OR e.cache_read_tokens IS NOT NULL "
                        f"THEN 1 ELSE 0 END), "
                        f"COALESCE(SUM(COALESCE(e.input_tokens, 0)), 0), "
                        f"COALESCE(SUM(COALESCE(e.output_tokens, 0)), 0), "
                        f"COALESCE(SUM(COALESCE(e.reasoning_tokens, 0)), 0), "
                        f"COALESCE(SUM(COALESCE(e.cache_read_tokens, 0)), 0), "
                        f"SUM(CASE WHEN {_BAD_SUMMARY_ROW} OR "
                        f"(e.input_tokens IS NOT NULL AND "
                        f"(e.input_tokens < 0 OR e.input_tokens > ?)) OR "
                        f"(e.output_tokens IS NOT NULL AND "
                        f"(e.output_tokens < 0 OR e.output_tokens > ?)) OR "
                        f"(e.reasoning_tokens IS NOT NULL AND "
                        f"(e.reasoning_tokens < 0 OR e.reasoning_tokens > ?)) OR "
                        f"(e.cache_read_tokens IS NOT NULL AND "
                        f"(e.cache_read_tokens < 0 OR e.cache_read_tokens > ?)) "
                        f"THEN 1 ELSE 0 END) "
                        f"{from_where}",
                        [_MAX_SQL_TOKENS] * 4 + params,
                    ).fetchone()
                    m_events = _strict_sql_int(agg[0]) or 0
                    m_conv_count = _strict_sql_int(agg[1]) or 0
                    m_rchars = _strict_sql_int(agg[2]) or 0
                    m_tok_events = _strict_sql_int(agg[3], allow_none=True) or 0
                    if _strict_sql_int(agg[8], allow_none=True):
                        raise ValueError("corrupt summary row")
                    for idx_tok, tkey in enumerate(
                        ("input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens"),
                        start=4,
                    ):
                        tval = _strict_sql_int(agg[idx_tok], allow_none=True) or 0
                        m_tok_totals[tkey] = min(_MAX_SQL_TOKENS, max(0, tval))
                except sqlite3.OperationalError as ovf_exc:
                    if "overflow" not in str(ovf_exc).lower():
                        raise
                    # Saturating fallback when 64-bit SUM() overflows near 2**63.
                    base_agg = conn.execute(
                        f"SELECT COUNT(*), COUNT(DISTINCT e.conv_id), "
                        f"COALESCE(SUM(CASE WHEN e.event_role = 'reasoning' "
                        f"THEN e.char_len ELSE 0 END), 0), "
                        f"MAX(CASE WHEN {_BAD_SUMMARY_ROW} THEN 1 ELSE 0 END) "
                        f"{from_where}",
                        params,
                    ).fetchone()
                    if _strict_sql_int(base_agg[3], allow_none=True):
                        raise ValueError("corrupt summary row") from None
                    m_events = _strict_sql_int(base_agg[0]) or 0
                    m_conv_count = _strict_sql_int(base_agg[1]) or 0
                    m_rchars = _strict_sql_int(base_agg[2]) or 0
                    m_tok_events = 0
                    tok_cur = conn.execute(
                        f"SELECT e.input_tokens, e.output_tokens, "
                        f"e.reasoning_tokens, e.cache_read_tokens "
                        f"{from_where} AND ("
                        f"e.input_tokens IS NOT NULL OR e.output_tokens IS NOT NULL "
                        f"OR e.reasoning_tokens IS NOT NULL OR e.cache_read_tokens IS NOT NULL)",
                        params,
                    )
                    for trow in tok_cur:
                        m_tok_events += 1
                        for idx_tok, tkey in enumerate(
                            (
                                "input_tokens",
                                "output_tokens",
                                "reasoning_tokens",
                                "cache_read_tokens",
                            )
                        ):
                            tval = _strict_sql_int(trow[idx_tok], allow_none=True)
                            if tval is not None:
                                if not (0 <= tval <= _MAX_SQL_TOKENS):
                                    raise ValueError("token column out of range") from None
                                m_tok_totals[tkey] = min(
                                    _MAX_SQL_TOKENS, m_tok_totals[tkey] + tval
                                )

                # 2. Facet GROUP BY queries (runs in SQLite C — orders of magnitude faster).
                for role_val, cnt in conn.execute(
                    f"SELECT e.event_role, COUNT(*) {from_where} GROUP BY e.event_role", params
                ):
                    m_by_role[str(role_val)] += int(cnt)
                for h_val, cnt in conn.execute(
                    f"SELECT COALESCE(c.harness, 'unknown'), COUNT(*) {from_where} "
                    f"GROUP BY COALESCE(c.harness, 'unknown')",
                    params,
                ):
                    m_by_harness[str(h_val)] += int(cnt)
                for mod_val, cnt in conn.execute(
                    f"SELECT e.model, COUNT(*) {from_where} "
                    f"AND e.model IS NOT NULL AND e.model != '' "
                    f"AND e.event_role IN ('assistant', 'reasoning', 'tool_call') "
                    f"GROUP BY e.model",
                    params,
                ):
                    m_by_model[str(mod_val)] += int(cnt)
                for inv_val, cnt in conn.execute(
                    f"SELECT e.invocation_kind, COUNT(*) {from_where} "
                    f"AND e.event_role != 'tool_result' "
                    f"AND e.invocation_kind IS NOT NULL AND e.invocation_kind != '' "
                    f"GROUP BY e.invocation_kind",
                    params,
                ):
                    m_by_invocation[str(inv_val)] += int(cnt)
                for sk_val, cnt in conn.execute(
                    f"SELECT e.skill_name, COUNT(*) {from_where} "
                    f"AND e.event_role != 'tool_result' "
                    f"AND e.skill_name IS NOT NULL AND e.skill_name != '' "
                    f"GROUP BY e.skill_name",
                    params,
                ):
                    m_skills[str(sk_val)] += int(cnt)
                for srv_val, tool_val, cnt in conn.execute(
                    f"SELECT e.mcp_server, e.tool_name, COUNT(*) {from_where} "
                    f"AND e.event_role != 'tool_result' "
                    f"AND e.mcp_server IS NOT NULL AND e.mcp_server != '' "
                    f"GROUP BY e.mcp_server, e.tool_name",
                    params,
                ):
                    srv = str(srv_val)
                    m_mcp_servers[srv] += int(cnt)
                    if tool_val:
                        m_mcp_tools[f"{srv}:{tool_val}"] += int(cnt)
                for pl_val, cnt in conn.execute(
                    f"SELECT e.plugin_name, COUNT(*) {from_where} "
                    f"AND e.event_role != 'tool_result' "
                    f"AND e.plugin_name IS NOT NULL AND e.plugin_name != '' "
                    f"GROUP BY e.plugin_name",
                    params,
                ):
                    m_plugins[str(pl_val)] += int(cnt)
                for sub_val, cnt in conn.execute(
                    f"SELECT e.subagent_target, COUNT(*) {from_where} "
                    f"AND e.event_role != 'tool_result' "
                    f"AND e.subagent_target IS NOT NULL AND e.subagent_target != '' "
                    f"GROUP BY e.subagent_target",
                    params,
                ):
                    m_subagents[str(sub_val)] += int(cnt)
                for srv_val, tool_val, cnt in conn.execute(
                    f"SELECT e.mcp_server, e.tool_name, COUNT(*) {from_where} "
                    f"AND e.event_role = 'tool_call' "
                    f"AND e.tool_name IS NOT NULL AND e.tool_name != '' "
                    f"GROUP BY e.mcp_server, e.tool_name",
                    params,
                ):
                    label = f"{srv_val}:{tool_val}" if srv_val else str(tool_val)
                    m_tools[label] += int(cnt)
                for srv_val, tool_val, cnt in conn.execute(
                    f"SELECT e.mcp_server, e.tool_name, COUNT(*) {from_where} "
                    f"AND {_FAILED_TOOL_RESULT} "
                    f"GROUP BY e.mcp_server, e.tool_name",
                    params,
                ):
                    label = (
                        f"{srv_val}:{tool_val}"
                        if (srv_val and tool_val)
                        else str(tool_val or "unknown")
                    )
                    m_tool_errors[label] += int(cnt)
                for day_val, role_val, cnt in conn.execute(
                    f"SELECT e.local_day, e.event_role, COUNT(*) {from_where} "
                    f"AND e.local_day IS NOT NULL AND e.local_day != '' "
                    f"GROUP BY e.local_day, e.event_role",
                    params,
                ):
                    bucket = m_daily.setdefault(str(day_val), Counter())
                    n_cnt = int(cnt)
                    bucket["events"] += n_cnt
                    bucket[str(role_val)] += n_cnt
            except (sqlite3.Error, ValueError, TypeError, OverflowError):
                skipped.append(f"{mach}: aggregation query or row validation failed")
                continue

            queried_machines.append(mach)
            by_role.update(m_by_role)
            by_harness.update(m_by_harness)
            by_model.update(m_by_model)
            by_invocation.update(m_by_invocation)
            skills.update(m_skills)
            mcp_servers.update(m_mcp_servers)
            mcp_tools.update(m_mcp_tools)
            plugins.update(m_plugins)
            subagents.update(m_subagents)
            tools.update(m_tools)
            tool_errors.update(m_tool_errors)
            for d_key, d_cnt in m_daily.items():
                daily.setdefault(d_key, Counter()).update(d_cnt)
            total_convs += m_conv_count
            total_events += m_events
            reasoning_chars += m_rchars
            for tkey, m_tval in m_tok_totals.items():
                tok_totals[tkey] = min(_MAX_SQL_TOKENS, tok_totals[tkey] + m_tval)
            tok_events += m_tok_events
    finally:
        for _m, conn, _f in opened:
            conn.close()

    daily_rows = [
        {
            "day": day,
            "events": counts["events"],
            "user": counts["user"],
            "assistant": counts["assistant"],
            "reasoning": counts["reasoning"],
            "tool_call": counts["tool_call"],
        }
        for day, counts in sorted(daily.items(), reverse=True)[:90]
    ]

    return {
        "conversations_matched": total_convs,
        "events_matched": total_events,
        "reasoning_chars": reasoning_chars,
        "token_usage": {
            "events_with_usage": tok_events,
            "input_tokens": tok_totals["input_tokens"],
            "output_tokens": tok_totals["output_tokens"],
            "reasoning_tokens": tok_totals["reasoning_tokens"],
            "cache_read_tokens": tok_totals["cache_read_tokens"],
        },
        "by_role": dict(sorted(by_role.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_harness": dict(sorted(by_harness.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_invocation_kind": dict(sorted(by_invocation.items(), key=lambda kv: (-kv[1], kv[0]))),
        "top_models": _top_rows(by_model, top_k, "model"),
        "top_skills": _top_rows(skills, top_k, "skill"),
        "top_mcp_servers": _top_rows(mcp_servers, top_k, "mcp_server"),
        "top_mcp_tools": _top_rows(mcp_tools, top_k, "mcp_tool"),
        "top_plugins": _top_rows(plugins, top_k, "plugin"),
        "top_subagents": _top_rows(subagents, top_k, "subagent_target"),
        "top_tools": _top_rows(tools, top_k, "tool"),
        "tool_error_breakdown": _top_rows(tool_errors, top_k, "tool"),
        "daily_activity": daily_rows,
        "machines_queried": queried_machines,
        "partial": bool(skipped),
        "skipped_machines": skipped,
    }


__all__ = [
    "BOARD_FACET_KEYS",
    "DETAIL_MODES",
    "EVENT_ROLES",
    "FTS5_AVAILABLE",
    "INVOCATION_KINDS",
    "TELEMETRY_APP_ID",
    "TELEMETRY_DB_NAME",
    "TELEMETRY_MANIFEST_NAME",
    "TELEMETRY_SCHEMA_VERSION",
    "ConversationTelemetry",
    "TelemetryEvent",
    "board_event_facets",
    "build_telemetry_sqlite",
    "compute_generation_digest",
    "extract_conversation_telemetry",
    "frozen_open_db_is_safe",
    "fts_phrase_query",
    "generation_is_current",
    "invalidate_lane_telemetry",
    "publish_staged_telemetry",
    "query_telemetry_events",
    "sanitize_telemetry_for_open",
    "summarize_telemetry_root",
    "validate_day_arg",
    "zoned_instant",
]
