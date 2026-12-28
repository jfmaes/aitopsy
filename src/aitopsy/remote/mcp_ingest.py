"""Opt-in MCP write ingestion (``log_conversation``) for ``aitopsy server``.

Allows authenticated assistants (cloud bots like Grok Bots, OpenAI Dots, Claude Duet,
Meta Muse, web chats, or local agents) to write or append bounded conversation
episodes/checkpoints into an isolated virtual machine (``mcp-<source>``) inside the
server's single lane.

Security & privacy invariants:
- Strictly opt-in (``--allow-mcp-ingest`` / ``[server].allow_mcp_ingest = true``).
- Cloudflare Access JWT writes require an additional explicit opt-in
  (``--allow-cf-mcp-ingest`` / ``[server].allow_cf_mcp_ingest = true``) on ``--lane open``.
- Every virtual machine is namespaced ``mcp-<source>`` and cannot overwrite a real
  host machine previously committed via CLI ``aitopsy push``.
- On ``--lane open``, fail-closed privacy screening rejects restricted/isolated terms
  (after stripping zero-width/format characters), restricted paths, ``/private`` markers,
  explicit secrets/PII in identifiers (``source``/``project``/``slug``/``model``), and
  non-convergent/residual secrets BEFORE any file is written. Auto-slugs are derived
  strictly from the post-sanitization title.
- Commits atomically through ``ServerLaneStore`` under the store's per-machine RWLock ->
  store RLock lock order, keeping ``mcp_state/<machine>.json`` generation-locked to the
  committed pointer and erased on ``withdraw_machine``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
import unicodedata
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.restricted import RestrictedMatcher, matcher_for
from aitopsy.remote.bundle import validate_machine_name
from aitopsy.remote.store import ServerLaneStore
from aitopsy.telemetry import (
    ConversationTelemetry,
    TelemetryEvent,
    build_telemetry_sqlite,
    compute_markdown_digest,
    publish_staged_telemetry,
    validate_machine_telemetry_dir,
)
from aitopsy.transcripts import MARKER as PRIVATE_MARKER_RE

MAX_TITLE_CHARS = 200
MAX_PROJECT_CHARS = 64
MAX_MODEL_CHARS = 120
MAX_SUMMARY_CHARS = 4_000
MAX_TURNS_PER_CALL = 100
MAX_CALL_TEXT_CHARS = 65_536
MAX_EPISODE_TURNS = 400
MAX_EPISODE_TEXT_CHARS = 131_072
MAX_EPISODES_PER_MACHINE = 1_000
MAX_MACHINE_TEXT_BYTES = 32 * 1024 * 1024
MAX_MCP_MACHINES_PER_LANE = 32

_SOURCE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}$")
_RESERVED_SEGMENTS = frozenset({"days", "delegated", "hidden", "private"})
_ALLOWED_ROLES = frozenset({"user", "assistant", "system"})

LOG_CONVERSATION_TOOL: dict[str, Any] = {
    "name": "log_conversation",
    "description": (
        "Log or update a conversation episode/checkpoint into this Aitopsy lane under a "
        "dedicated virtual machine (mcp-<source>). Ideal for cloud assistants and long-running "
        "bots (e.g. grok-bot, openai-dots, claude-duet, meta-muse) that have no local Stop hook. "
        "Use mode='upsert' to create/replace an episode or mode='append' to add new turns to an "
        "existing (source, day, slug) thread. NEVER submit secrets, credentials, or restricted/"
        "client data to the open lane (restricted content is refused server-side)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": (
                    "Lowercase assistant/bot identifier (e.g. 'grok-bot', 'openai-dots', "
                    "'claude-duet', 'meta-muse', 'chatgpt', 'claude'). Stored under mcp-<source>."
                ),
            },
            "title": {
                "type": "string",
                "description": (
                    "Concise title describing this conversation or checkpoint (<=200 chars)."
                ),
            },
            "slug": {
                "type": "string",
                "description": (
                    "Optional stable lowercase slug ([a-z0-9_-], <=64 chars) for idempotent "
                    "upserts/appends on the same day. Auto-derived from title when omitted."
                ),
            },
            "day": {
                "type": "string",
                "description": "Optional YYYY-MM-DD UTC date (defaults to today UTC).",
            },
            "project": {
                "type": "string",
                "description": "Optional topic/project slug (default 'general').",
            },
            "model": {
                "type": "string",
                "description": "Optional model identifier (e.g. 'grok-4', 'claude-duet').",
            },
            "summary": {
                "type": "string",
                "description": "Concise summary, key takeaways, or decisions (<=4000 chars).",
            },
            "turns": {
                "type": "array",
                "description": "Optional list of conversation turns (max 100 per call).",
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {"type": "string", "enum": ["user", "assistant", "system"]},
                        "text": {"type": "string"},
                        "ts": {
                            "type": "string",
                            "description": "Optional ISO-8601 UTC timestamp.",
                        },
                    },
                    "required": ["role", "text"],
                    "additionalProperties": False,
                },
            },
            "mode": {
                "type": "string",
                "enum": ["upsert", "append"],
                "default": "upsert",
                "description": (
                    "'upsert' creates or replaces (source, day, slug); 'append' appends new "
                    "turns to an existing episode for long-running continuous chats."
                ),
            },
        },
        "required": ["source", "title"],
        "additionalProperties": False,
    },
}


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _reject_surrogates(text: str, field: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise UsageError(f"{field} contains invalid UTF-8 surrogate characters") from exc


def _strip_format_chars(text: str) -> str:
    """Strip Unicode Cf (zero-width / bidi / format) characters."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _normalize_for_policy(text: str) -> str:
    """NFKD-decompose and strip format (Cf) + combining marks (Mn) for policy checks."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) not in ("Cf", "Mn"))


def _clean_line(text: str, *, max_len: int) -> str:
    cleaned = _strip_format_chars(text)
    cleaned = re.sub(r"[\x00-\x1f\x7f\u0085\u2028\u2029]+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_len]


def _escape_md_inline(text: str) -> str:
    """Escape Markdown link/bracket syntax so titles cannot inject links in day indexes."""
    return (
        text.replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _slugify(text: str, *, fallback_prefix: str = "ep") -> str:
    raw = re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")
    raw = re.sub(r"-{2,}", "-", raw)[:48].strip("-_")
    if not raw or not _SLUG_RE.match(raw) or raw in _RESERVED_SEGMENTS:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
        raw = f"{fallback_prefix}-{digest}"
    return raw


def _validate_day(raw_day: Any) -> str:
    if raw_day is None or raw_day == "":
        return datetime.now(tz=UTC).strftime("%Y-%m-%d")
    if not isinstance(raw_day, str) or not _DAY_RE.match(raw_day.strip()):
        raise UsageError("day must be YYYY-MM-DD")
    val = raw_day.strip()
    try:
        datetime.strptime(val, "%Y-%m-%d")
    except ValueError as exc:
        raise UsageError(f"invalid calendar date for day: {val!r}") from exc
    return val


def _validate_ts(raw_ts: Any, fallback_ts: str) -> str:
    if raw_ts is None or raw_ts == "":
        return fallback_ts
    if not isinstance(raw_ts, str):
        raise UsageError("turn ts must be an ISO-8601 string")
    _reject_surrogates(raw_ts, "turn.ts")
    val = raw_ts.strip()
    if len(val) > 64:
        raise UsageError("turn ts too long")
    try:
        parsed = datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError as exc:
        raise UsageError(f"invalid ISO-8601 turn ts: {val!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_project(raw_project: Any) -> str:
    if raw_project is None or raw_project == "":
        return "general"
    if not isinstance(raw_project, str):
        raise UsageError("project must be a string")
    _reject_surrogates(raw_project, "project")
    cleaned = _clean_line(raw_project, max_len=MAX_PROJECT_CHARS).lower()
    slug = re.sub(r"[^a-z0-9_-]+", "-", cleaned).strip("-_")[:MAX_PROJECT_CHARS]
    if not slug or not _SAFE_PROJECT_RE.match(slug) or slug in _RESERVED_SEGMENTS:
        raise UsageError(
            "project must be a safe non-reserved slug (lowercase letters, digits, -, _)"
        )
    return slug


def _reject_open_identifier_secrets(
    value: str,
    *,
    field: str,
    matcher: RestrictedMatcher,
    hosts: bool,
    secrets: bool,
) -> None:
    """Fail-closed check that identifiers (source/project/slug/model) hold no secrets/PII."""
    if not value:
        return
    policy_norm = _normalize_for_policy(value)
    if matcher.match_key(policy_norm) or matcher.confidential_hit(policy_norm):
        raise PolicyBlockedError(
            f"refused: {field} matches restricted policy for the open lane"
        )
    # Check both original-case and uppercased forms (catches lowercased AWS key IDs, etc.)
    for candidate in dict.fromkeys((_strip_format_chars(value), policy_norm, policy_norm.upper())):
        res = sanitize(candidate, hosts=hosts, secrets=secrets)
        if res.text != candidate or residual_findings(res.text, hosts=hosts, secrets=secrets):
            raise PolicyBlockedError(
                f"refused: {field} contains secrets or PII and cannot be used on the open lane"
            )


def _screen_open_text(
    text: str,
    *,
    matcher: RestrictedMatcher,
    hosts: bool,
    secrets: bool,
) -> str:
    if not text:
        return ""
    clean_for_check = _strip_format_chars(text)
    policy_norm = _normalize_for_policy(text)
    if PRIVATE_MARKER_RE.search(clean_for_check) or PRIVATE_MARKER_RE.search(policy_norm):
        raise PolicyBlockedError(
            "refused: content contains /private marker and cannot be logged to the open lane"
        )
    if (
        matcher.confidential_hit(policy_norm)
        or matcher.restricted_paths(policy_norm)[1] > 0
        or matcher.confidential_hit(clean_for_check)
        or matcher.restricted_paths(clean_for_check)[1] > 0
    ):
        raise PolicyBlockedError(
            "refused: content matches private or restricted policy for the open lane"
        )
    res = sanitize(clean_for_check, hosts=hosts, secrets=secrets)
    if residual_findings(res.text, hosts=hosts, secrets=secrets):
        raise PolicyBlockedError(
            "refused: residual secrets or PII remained after sanitization"
        )
    return res.text


def _screen_private_text(text: str, *, scrub: bool) -> str:
    if not text or not scrub:
        return text
    return sanitize(text, hosts=False, secrets=True).text


def _episode_text_len(ep: dict[str, Any]) -> int:
    total = len(str(ep.get("title") or "")) + len(str(ep.get("summary") or ""))
    for t in ep.get("turns") or []:
        total += len(str(t.get("text") or ""))
    return total


def _machine_text_bytes(episodes_by_id: dict[str, dict[str, Any]]) -> int:
    total = 0
    for ep in episodes_by_id.values():
        total += len(str(ep.get("title") or "").encode("utf-8"))
        total += len(str(ep.get("summary") or "").encode("utf-8"))
        for t in ep.get("turns") or []:
            total += len(str(t.get("text") or "").encode("utf-8"))
    return total


def _write_staged_state(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.staged.tmp"
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
    return tmp


def _render_conversation_md(ep: dict[str, Any], *, machine: str) -> str:
    conv_id = str(ep["conv_id"])
    harness = str(ep["harness"])
    project = str(ep["project"])
    day = str(ep["day"])
    title = _escape_md_inline(str(ep["title"]))
    model = str(ep.get("model") or "")
    first_ts = str(ep["first_ts"])
    last_ts = str(ep["last_ts"])
    summary = str(ep.get("summary") or "").strip()
    turns = list(ep.get("turns") or [])

    lines = [
        "---",
        f"conv_id: {conv_id}",
        f"harness: {harness}",
        f"project: {project}",
        f"machine: {machine}",
        f"days: [{day}]",
        f"first_activity: {first_ts}",
        f"last_activity: {last_ts}",
        f"turns: {len(turns)}",
        "source: mcp_ingest",
    ]
    if model:
        lines.append(f"model: {model}")
    lines.extend(["---", "", f"# {title}", ""])
    if summary:
        lines.extend(["## Summary", "", summary, ""])
    if turns:
        lines.extend(["## Conversation", ""])
        for idx, t in enumerate(turns, start=1):
            role = str(t["role"]).capitalize()
            ts = str(t.get("ts") or last_ts)
            body = str(t["text"]).rstrip()
            lines.append(f"### {idx}. {role} ({ts})")
            lines.append("")
            lines.append(body)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _render_day_md(day: str, machine: str, episodes: list[dict[str, Any]]) -> str:
    lines = [
        "---",
        f"day: {day}",
        f"machine: {machine}",
        f"conversations: {len(episodes)}",
        "source: mcp_ingest",
        "---",
        "",
        f"# {day} ({machine})",
        "",
    ]
    for ep in sorted(episodes, key=lambda e: (str(e["last_ts"]), str(e["conv_id"])), reverse=True):
        rel = str(ep["rel_path"])
        title = _escape_md_inline(str(ep["title"]))
        proj = str(ep["project"])
        turns = len(ep.get("turns") or [])
        lines.append(f"- [{title}](../{rel}) — `{proj}` ({turns} turns)")
    lines.append("")
    return "\n".join(lines)


def _episode_to_telemetry(ep: dict[str, Any], *, machine: str) -> ConversationTelemetry:
    conv_id = str(ep["conv_id"])
    rel_path = str(ep["rel_path"])
    title = str(ep["title"])
    harness = str(ep["harness"])
    project = str(ep["project"])
    day = str(ep["day"])
    model = str(ep.get("model") or "").strip() or None
    first_ts = str(ep["first_ts"])
    last_ts = str(ep["last_ts"])
    summary = str(ep.get("summary") or "").strip()
    turns = list(ep.get("turns") or [])

    events: list[TelemetryEvent] = []
    turn_idx = 0
    user_turns = 0
    assistant_turns = 0

    if summary:
        events.append(
            TelemetryEvent(
                turn_index=turn_idx,
                ts_utc=last_ts,
                local_ts=last_ts,
                local_day=day,
                event_role="assistant",
                author_kind="assistant",
                message_kind="assistant_text",
                model=model,
                model_observed=bool(model),
                invocation_kind=None,
                tool_name=None,
                mcp_server=None,
                skill_name=None,
                plugin_name=None,
                subagent_target=None,
                tool_call_id=None,
                command=None,
                target_path=None,
                exit_code=None,
                is_error=None,
                tool_status=None,
                err_sig=None,
                char_len=len(summary),
                input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                cache_read_tokens=None,
                text=summary,
            )
        )
        turn_idx += 1
        if not turns:
            assistant_turns += 1

    for t in turns:
        role = str(t["role"])
        ts = str(t.get("ts") or last_ts)
        text = str(t["text"])
        if role == "user":
            author_kind = "user"
            msg_kind = "user_prompt"
            user_turns += 1
        elif role == "assistant":
            author_kind = "assistant"
            msg_kind = "assistant_text"
            assistant_turns += 1
        else:
            author_kind = "system"
            msg_kind = "system_note"
        events.append(
            TelemetryEvent(
                turn_index=turn_idx,
                ts_utc=ts,
                local_ts=ts,
                local_day=day,
                event_role=role,
                author_kind=author_kind,
                message_kind=msg_kind,
                model=model if role == "assistant" else None,
                model_observed=bool(model and role == "assistant"),
                invocation_kind=None,
                tool_name=None,
                mcp_server=None,
                skill_name=None,
                plugin_name=None,
                subagent_target=None,
                tool_call_id=None,
                command=None,
                target_path=None,
                exit_code=None,
                is_error=None,
                tool_status=None,
                err_sig=None,
                char_len=len(text),
                input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                cache_read_tokens=None,
                text=text,
            )
        )
        turn_idx += 1

    models = (model,) if model else ()
    return ConversationTelemetry(
        conv_id=conv_id,
        rel_path=rel_path,
        title=title,
        harness=harness,
        project=project,
        workspace="",
        machine=machine,
        delegated=False,
        first_ts_utc=first_ts,
        last_ts_utc=last_ts,
        first_day=day,
        last_day=day,
        models=models,
        skills=(),
        mcp_servers=(),
        plugins=(),
        tools=(),
        subagents=(),
        user_turns=user_turns,
        assistant_turns=assistant_turns,
        reasoning_turns=0,
        reasoning_chars=0,
        tool_calls=0,
        tool_errors=0,
        input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        cache_read_tokens=None,
        events=tuple(events),
    )


def ingest_mcp_conversation(
    store: ServerLaneStore,
    args: dict[str, Any],
    *,
    config: AitopsyConfig | None = None,
    authorize_machine: Callable[[str], None] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Validate, screen, store, and atomically commit one MCP ``log_conversation`` call."""
    if not isinstance(args, dict):
        raise UsageError("arguments must be a JSON object")
    if deadline is not None and time.monotonic() >= deadline:
        raise UsageError("request time budget exceeded")

    unknown = set(args.keys()) - set(LOG_CONVERSATION_TOOL["inputSchema"]["properties"].keys())
    if unknown:
        raise UsageError(f"unknown argument(s): {', '.join(sorted(unknown))}")

    raw_source = args.get("source")
    if not isinstance(raw_source, str):
        raise UsageError(
            "source must be a lowercase slug ([a-z0-9][a-z0-9_-]{0,31}, e.g. 'grok-bot')"
        )
    _reject_surrogates(raw_source, "source")
    if not _SOURCE_RE.match(raw_source.strip().lower()):
        raise UsageError(
            "source must be a lowercase slug ([a-z0-9][a-z0-9_-]{0,31}, e.g. 'grok-bot')"
        )
    source = raw_source.strip().lower()
    machine = validate_machine_name(f"mcp-{source}")

    if authorize_machine is not None:
        authorize_machine(machine)

    raw_title = args.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise UsageError("title must be a non-empty string")
    _reject_surrogates(raw_title, "title")
    title = _clean_line(raw_title, max_len=MAX_TITLE_CHARS)
    if not title:
        raise UsageError("title must contain printable characters")

    day = _validate_day(args.get("day"))
    raw_project = args.get("project")
    raw_project_str = raw_project.strip() if isinstance(raw_project, str) else ""
    project = _normalize_project(raw_project)

    raw_slug = args.get("slug")
    raw_slug_str = raw_slug.strip() if isinstance(raw_slug, str) else ""
    explicit_slug: str | None = None
    if raw_slug is not None and raw_slug != "":
        if not isinstance(raw_slug, str):
            raise UsageError("slug must be a string")
        _reject_surrogates(raw_slug, "slug")
        cand = raw_slug_str.lower()
        if not _SLUG_RE.match(cand):
            raise UsageError("slug must match [a-z0-9][a-z0-9_-]{0,63}")
        if cand in _RESERVED_SEGMENTS:
            raise UsageError(f"slug {cand!r} is reserved")
        explicit_slug = cand

    raw_model = args.get("model")
    model = ""
    if raw_model is not None and raw_model != "":
        if not isinstance(raw_model, str):
            raise UsageError("model must be a string")
        _reject_surrogates(raw_model, "model")
        model = raw_model.strip()
        if not _SAFE_MODEL_RE.match(model):
            raise UsageError(
                "model must contain only safe identifier characters ([A-Za-z0-9._:/-])"
            )

    raw_mode = args.get("mode", "upsert")
    if raw_mode not in ("upsert", "append"):
        raise UsageError("mode must be 'upsert' or 'append'")
    mode = str(raw_mode)

    raw_summary = args.get("summary")
    summary = ""
    if raw_summary is not None:
        if not isinstance(raw_summary, str):
            raise UsageError("summary must be a string")
        _reject_surrogates(raw_summary, "summary")
        if len(raw_summary) > MAX_SUMMARY_CHARS:
            raise UsageError(f"summary exceeds {MAX_SUMMARY_CHARS} characters")
        summary = raw_summary.strip()

    now_ts = _utc_now_iso()
    raw_turns = args.get("turns")
    turns: list[dict[str, str]] = []
    if raw_turns is not None:
        if not isinstance(raw_turns, list):
            raise UsageError("turns must be an array")
        if len(raw_turns) > MAX_TURNS_PER_CALL:
            raise UsageError(f"turns exceeds maximum of {MAX_TURNS_PER_CALL} per call")
        for item in raw_turns:
            if not isinstance(item, dict):
                raise UsageError("each turn must be an object with role and text")
            extra_t = set(item.keys()) - {"role", "text", "ts"}
            if extra_t:
                raise UsageError(f"unknown turn field(s): {', '.join(sorted(extra_t))}")
            role = item.get("role")
            if role not in _ALLOWED_ROLES:
                raise UsageError("turn role must be 'user', 'assistant', or 'system'")
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise UsageError("turn text must be a non-empty string")
            _reject_surrogates(text, "turn.text")
            ts = _validate_ts(item.get("ts"), now_ts)
            turns.append({"role": str(role), "text": text, "ts": ts})

    if not summary and not turns:
        raise UsageError("provide at least a non-empty summary or one turn")

    total_call_chars = len(title) + len(summary) + sum(len(t["text"]) for t in turns)
    if total_call_chars > MAX_CALL_TEXT_CHARS:
        raise UsageError(
            f"payload text ({total_call_chars} chars) exceeds limit of {MAX_CALL_TEXT_CHARS}"
        )

    cfg = config or AitopsyConfig()
    is_open = store.manifest_lane == "open"
    if is_open:
        matcher = matcher_for(cfg)
        hosts = bool(cfg.privacy.parameterize_hosts)
        secrets = bool(cfg.privacy.parameterize_secrets)
        _reject_open_identifier_secrets(
            raw_source.strip(), field="source", matcher=matcher, hosts=hosts, secrets=secrets
        )
        _reject_open_identifier_secrets(
            source, field="source", matcher=matcher, hosts=hosts, secrets=secrets
        )
        if raw_project_str:
            _reject_open_identifier_secrets(
                raw_project_str, field="project", matcher=matcher, hosts=hosts, secrets=secrets
            )
        _reject_open_identifier_secrets(
            project, field="project", matcher=matcher, hosts=hosts, secrets=secrets
        )
        if explicit_slug is not None:
            _reject_open_identifier_secrets(
                raw_slug_str, field="slug", matcher=matcher, hosts=hosts, secrets=secrets
            )
            _reject_open_identifier_secrets(
                explicit_slug, field="slug", matcher=matcher, hosts=hosts, secrets=secrets
            )
        if model:
            _reject_open_identifier_secrets(
                model, field="model", matcher=matcher, hosts=hosts, secrets=secrets
            )
        title = _clean_line(
            _screen_open_text(title, matcher=matcher, hosts=hosts, secrets=secrets),
            max_len=MAX_TITLE_CHARS,
        )
        if not title:
            raise PolicyBlockedError("refused: title empty after sanitization")
        summary = _screen_open_text(summary, matcher=matcher, hosts=hosts, secrets=secrets)
        screened_turns: list[dict[str, str]] = []
        for t in turns:
            st = _screen_open_text(t["text"], matcher=matcher, hosts=hosts, secrets=secrets)
            screened_turns.append({"role": t["role"], "text": st, "ts": t["ts"]})
        turns = screened_turns
        # Derive auto-slug strictly from the screened title and verify it carries no secrets
        slug = explicit_slug if explicit_slug is not None else _slugify(title)
        _reject_open_identifier_secrets(
            slug, field="slug", matcher=matcher, hosts=hosts, secrets=secrets
        )
    else:
        scrub = bool(cfg.transcripts.scrub_hidden)
        title = _clean_line(_screen_private_text(title, scrub=scrub), max_len=MAX_TITLE_CHARS)
        summary = _screen_private_text(summary, scrub=scrub)
        if model:
            model = _clean_line(_screen_private_text(model, scrub=scrub), max_len=MAX_MODEL_CHARS)
        turns = [
            {"role": t["role"], "text": _screen_private_text(t["text"], scrub=scrub), "ts": t["ts"]}
            for t in turns
        ]
        slug = explicit_slug if explicit_slug is not None else _slugify(title)

    conv_id = f"mcp-{source}-{day}-{slug}"
    rel_path = f"{project}/{day}__{slug}.md"

    with store.machine_write_lock(machine):
        if deadline is not None and time.monotonic() >= deadline:
            raise UsageError("request time budget exceeded")

        existing_ptr = store.get_pointer(machine)
        state_path = store.mcp_state_path(machine)

        # Strictly refuse overwriting any active non-MCP (CLI-pushed) machine
        if (
            existing_ptr is not None
            and existing_ptr.get("status") == "active"
            and existing_ptr.get("origin") != "mcp_ingest"
        ):
            raise UsageError(
                f"machine {machine!r} is managed by CLI push; refusing MCP overwrite"
            )

        # Cap total distinct active MCP virtual machines per lane
        is_existing_active_mcp = (
            existing_ptr is not None
            and existing_ptr.get("status") == "active"
            and existing_ptr.get("origin") == "mcp_ingest"
        )
        if not is_existing_active_mcp:
            active_mcp_machines = [
                p
                for p in store.list_machines()
                if p.get("status") == "active" and p.get("origin") == "mcp_ingest"
            ]
            if len(active_mcp_machines) >= MAX_MCP_MACHINES_PER_LANE:
                raise UsageError(
                    f"lane reached maximum MCP virtual machines ({MAX_MCP_MACHINES_PER_LANE})"
                )

        episodes_by_id: dict[str, dict[str, Any]] = {}
        if is_existing_active_mcp:
            if not state_path.is_file() or state_path.is_symlink():
                raise UsageError(
                    f"mcp ingest state missing for active machine {machine!r}; refusing silent drop"
                )
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise UsageError(f"corrupt mcp ingest state for {machine}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise UsageError(f"invalid mcp ingest state for {machine}")
            if loaded.get("generation") != existing_ptr.get("generation"):
                raise UsageError(
                    f"mcp ingest state generation mismatch for {machine!r}; refusing silent drift"
                )
            raw_eps = loaded.get("episodes")
            if not isinstance(raw_eps, dict):
                raise UsageError(f"invalid episodes table in mcp ingest state for {machine}")
            episodes_by_id = {
                str(k): dict(v) for k, v in raw_eps.items() if isinstance(v, dict)
            }
        else:
            # Withdrawn or never-committed machine: discard any orphaned stale state file
            if state_path.exists() and not state_path.is_symlink():
                with contextlib.suppress(OSError):
                    state_path.unlink()

        prev = episodes_by_id.get(conv_id)
        if prev is None and len(episodes_by_id) >= MAX_EPISODES_PER_MACHINE:
            raise UsageError(
                f"virtual machine {machine!r} reached max episodes ({MAX_EPISODES_PER_MACHINE})"
            )

        if mode == "append" and prev is not None:
            keep_project = (
                str(prev.get("project") or project)
                if (args.get("project") is None or args.get("project") == "")
                else project
            )
            keep_rel_path = f"{keep_project}/{day}__{slug}.md"
            merged_turns = list(prev.get("turns") or []) + turns
            merged_summary = summary or str(prev.get("summary") or "")
            merged_title = title or str(prev.get("title") or "")
            merged_model = model or str(prev.get("model") or "")
            first_ts = str(prev.get("first_ts") or now_ts)
            all_ts = [first_ts, now_ts, *(t["ts"] for t in merged_turns)]
            last_ts = max(all_ts)
            ep_obj: dict[str, Any] = {
                "conv_id": conv_id,
                "rel_path": keep_rel_path,
                "harness": f"mcp_{source}",
                "project": keep_project,
                "day": day,
                "slug": slug,
                "title": merged_title,
                "model": merged_model,
                "summary": merged_summary,
                "turns": merged_turns,
                "first_ts": first_ts,
                "last_ts": last_ts,
            }
            rel_path = keep_rel_path
            if len(merged_turns) > MAX_EPISODE_TURNS:
                raise UsageError(
                    f"episode {conv_id!r} would exceed {MAX_EPISODE_TURNS} turns; use a new slug"
                )
            if _episode_text_len(ep_obj) > MAX_EPISODE_TEXT_CHARS:
                raise UsageError(
                    f"episode {conv_id!r} would exceed {MAX_EPISODE_TEXT_CHARS} chars; "
                    "use a new slug"
                )
            action = "appended"
        else:
            ts_candidates = [t["ts"] for t in turns] or [now_ts]
            ep_obj = {
                "conv_id": conv_id,
                "rel_path": rel_path,
                "harness": f"mcp_{source}",
                "project": project,
                "day": day,
                "slug": slug,
                "title": title,
                "model": model,
                "summary": summary,
                "turns": turns,
                "first_ts": min(ts_candidates),
                "last_ts": max([*ts_candidates, now_ts]),
            }
            action = "updated" if prev is not None else "created"

        episodes_by_id[conv_id] = ep_obj
        if _machine_text_bytes(episodes_by_id) > MAX_MACHINE_TEXT_BYTES:
            raise UsageError(
                f"virtual machine {machine!r} exceeds total text budget "
                f"({MAX_MACHINE_TEXT_BYTES} bytes)"
            )

        stage_dir = store.staging_dir / f"{machine}-mcp-{uuid.uuid4().hex}"
        staged_state_tmp: Path | None = None
        try:
            stage_dir.mkdir(parents=True, exist_ok=False)
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(stage_dir, 0o700)

            by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
            telemetry_items: list[ConversationTelemetry] = []
            for ep in sorted(episodes_by_id.values(), key=lambda e: str(e["conv_id"])):
                ep_rel = Path(str(ep["rel_path"]))
                ep_path = stage_dir / ep_rel
                ep_path.parent.mkdir(parents=True, exist_ok=True)
                ep_path.write_text(_render_conversation_md(ep, machine=machine), encoding="utf-8")
                by_day[str(ep["day"])].append(ep)
                telemetry_items.append(_episode_to_telemetry(ep, machine=machine))

            days_dir = stage_dir / "days"
            days_dir.mkdir(parents=True, exist_ok=True)
            for d_key, d_eps in sorted(by_day.items()):
                (days_dir / f"{d_key}.md").write_text(
                    _render_day_md(d_key, machine, d_eps), encoding="utf-8"
                )

            if deadline is not None and time.monotonic() >= deadline:
                raise UsageError("request time budget exceeded")

            md_digest = compute_markdown_digest(stage_dir)
            gen_seed = json.dumps(
                {
                    "v": 1,
                    "lane": store.manifest_lane,
                    "machine": machine,
                    "md_digest": md_digest,
                    "episodes": len(telemetry_items),
                },
                sort_keys=True,
            ).encode("utf-8")
            generation = hashlib.sha256(gen_seed).hexdigest()

            stage_db = stage_dir / ".telemetry.stage.sqlite"
            db_sha, events_count = build_telemetry_sqlite(
                stage_db,
                lane=store.manifest_lane,
                machine=machine,
                detail="prose",
                zone_name="UTC",
                generation=generation,
                items=telemetry_items,
            )
            publish_staged_telemetry(
                stage_dir,
                stage_db,
                lane=store.manifest_lane,
                machine=machine,
                detail="prose",
                zone_name="UTC",
                generation=generation,
                md_digest=md_digest,
                db_sha256=db_sha,
                conversations_count=len(telemetry_items),
                events_count=events_count,
            )

            ok, reason = validate_machine_telemetry_dir(
                store.root,
                stage_dir,
                expected_lane=store.manifest_lane,
                machine_name=machine,
                verify_markdown_digest=True,
            )
            if not ok:
                raise UsageError(f"staged MCP ingest failed verification: {reason}")

            # Stage and fsync generation-locked state BEFORE pointer swap
            staged_state_tmp = _write_staged_state(
                state_path,
                {
                    "v": 1,
                    "machine": machine,
                    "lane": store.lane,
                    "generation": generation,
                    "updated_at": now_ts,
                    "episodes": episodes_by_id,
                },
            )

            commit_res = store.commit_staged_generation_locked(
                machine,
                generation,
                stage_dir,
                origin="mcp_ingest",
            )
            os.replace(staged_state_tmp, state_path)
            staged_state_tmp = None
        finally:
            if staged_state_tmp is not None and staged_state_tmp.exists():
                with contextlib.suppress(OSError):
                    staged_state_tmp.unlink()
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "ok": True,
        "action": action,
        "lane": store.lane,
        "machine": machine,
        "conv_id": conv_id,
        "path": f"{machine}/{rel_path}",
        "day_path": f"{machine}/days/{day}.md",
        "turns": len(ep_obj["turns"]),
        "total_episodes": len(episodes_by_id),
        "generation": commit_res["generation"],
    }


__all__ = [
    "LOG_CONVERSATION_TOOL",
    "MAX_CALL_TEXT_CHARS",
    "MAX_EPISODES_PER_MACHINE",
    "MAX_EPISODE_TEXT_CHARS",
    "MAX_EPISODE_TURNS",
    "MAX_MACHINE_TEXT_BYTES",
    "MAX_MCP_MACHINES_PER_LANE",
    "MAX_TURNS_PER_CALL",
    "ingest_mcp_conversation",
]
