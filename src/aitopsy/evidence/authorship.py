"""Transport-first deterministic authorship classification.

Decision order (first decisive rule wins):

1. Explicit transport ``author_kind`` (adapters that know the envelope).
2. Role envelope (assistant / tool call / tool result / system).
3. Transport flags (``is_meta``, hook events, sidechain/delegation ids, paste metadata).
4. Markup rules over ``user``-role text: harness wrappers (``<system-reminder>``,
   hook output, injected ``AGENTS.md``/``CLAUDE.md``/``SKILL.md`` blocks or known
   injected hashes), then *peer markers* on the residual text -- the T3 peer banner,
   delegation prompts, headless ``TRANSCRIPT:`` distiller inputs and synthetic stress-
   harness task wrappers are ``peer_agent``, never ``human_typed`` (also when a paste
   flag decided the turn) -- then typed-vs-pasted heuristics on the residual human text.

:func:`is_genuine_paste` tells a user's own pasted prose (a bio, notes, a spec) apart
from pasted logs/pages/directives: genuine pastes rank above assistant text when
identity/preference claims are corroborated.

When transport says ``human_typed`` the text is never reinterpreted, so a user
literally quoting ``<system-reminder>`` stays human-authored. Injected spans are
reported as raw character offsets; the raw text itself is never altered here.

Untrusted provenance (``untrusted_export`` / ``trust == "untrusted"`` in transport,
set for user-supplied exports) can never yield ``human_typed``: such turns are
capped at ``human_pasted`` so a crafted export cannot masquerade as a locally typed
terminal instruction that later becomes a rule.

Recurrence never creates authority. ``injected_hashes`` are recurring *boilerplate*
blocks (seen inside mixed messages or with an automation signal) and are stripped as
harness context. ``repeated_hashes`` are recurring *standalone* prompts with no other
automation signal: frequency alone cannot tell a user's own repeated request from an
unmarked harness echo, so such a turn stays visible but is capped at ``human_pasted``
(rule ``backstop.repeated_prompt``) unless the transport explicitly attests typed input.
:func:`automation_signal` names the signals that make a recurring block boilerplate.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import AuthorKind

PASTE_MIN_CHARS = 12_000
PASTE_MIN_LINES = 160
FENCE_PASTE_MIN_CHARS = 1500
LOGLIKE_MIN_LINES = 8
LOGLIKE_FRACTION = 0.45
BACKSTOP_MIN_SESSIONS = 5

_ROLE_MAP = {
    "assistant": AuthorKind.ASSISTANT,
    "model": AuthorKind.ASSISTANT,
    "ai": AuthorKind.ASSISTANT,
    "tool_call": AuthorKind.TOOL_CALL,
    "tool_use": AuthorKind.TOOL_CALL,
    "function_call": AuthorKind.TOOL_CALL,
    "tool": AuthorKind.TOOL_RESULT,
    "tool_result": AuthorKind.TOOL_RESULT,
    "function": AuthorKind.TOOL_RESULT,
    "function_call_output": AuthorKind.TOOL_RESULT,
    "system": AuthorKind.SYSTEM,
    "developer": AuthorKind.HARNESS_INJECTED,
}
_HUMAN_ROLES = frozenset({"user", "human"})
_INJECTED_SOURCES = frozenset(
    {"hook", "harness", "system_reminder", "command_output", "injected", "compaction", "meta"}
)
_PEER_SOURCES = frozenset({"peer", "peer_agent", "subagent", "delegation", "orchestrator"})
_PASTE_SOURCES = frozenset({"paste", "pasted", "clipboard", "attachment"})
_TYPED_SOURCES = frozenset({"keyboard", "typed", "user_input", "composer"})

INJECTED_TAGS = (
    "system-reminder",
    "user-prompt-submit-hook",
    "task-notification",
    "local-command-stdout",
    "local-command-stderr",
    "command-name",
    "command-message",
    "command-args",
    "user_instructions",
    "environment_context",
    "INSTRUCTIONS",
    "EXTREMELY_IMPORTANT",
    "t3_code_instructions",
    "runtime_info",
    "workspace_folders",
    "ADDITIONAL_METADATA",
    "USER_SETTINGS_CHANGE",
    "user_information",
    "conversation_transcript",
    "mcp_servers",
    "cli_overrides",
    "subagents",
    "skills",
    "artifacts",
    "identity",
    "messaging",
    "guidelines",
)
_USER_REQ_WRAPPER_RE = re.compile(r"</?USER_REQUEST>\s*", re.IGNORECASE)
_TAG_RE = re.compile(
    r"<(" + "|".join(re.escape(t) for t in INJECTED_TAGS) + r")(?:\s[^>]*)?>[\s\S]*?(?:</\1>|\Z)",
    re.IGNORECASE,
)
_INSTRUCTION_FILE_RE = re.compile(
    r"(?m)^(?:Contents of [^\n]*?(?:AGENTS|CLAUDE|SKILL|GEMINI)\.md[^\n]*|"
    r"# (?:AGENTS|CLAUDE|SKILL)\.md instructions for [^\n]*)\n"
    r"[\s\S]*?(?=\n\s*\n|\n?</|\Z)"
)
_HOOK_LINE_RE = re.compile(r"(?m)^[A-Za-z]+ hook (?:additional context|feedback|output)[^\n]*$")
T3_PEER_BANNER_RE = re.compile(
    r"\[T3 Code: the agent in T3 thread [^\]\n]{1,200} sent this message, not the user\.\]"
)
_HISTORY_RE = re.compile(
    r"(?im)^[ \t]*(?:context handoff(?: \([^)\n]{1,64}\))?\s*:|provider context handoff\.|"
    r"\[historical (?:user|assistant|system|developer);|"
    r"this session is being continued from a previous conversation that ran out of context)"
)
_TRANSCRIPT_TAG = re.compile(r"<conversation_transcript(?:\s|>)", re.I)
_DELEGATION_RE = re.compile(
    r"(?im)^\s*(?:act as (?:the|an?) [\w \-/]{0,60}sub-?agent\b|"
    r"you are (?:the|an?) [\w \-/]{0,60}(?:sub-?agent|builder|worker)\b[^\n]*(?:task|wave)|"
    r"#+\s*(?:subagent|delegated) task\b)"
)
_HEADLESS_TRANSCRIPT_RE = re.compile(
    r"(?m)^[ \t]*(?:CONVERSATION |SESSION |CHAT )?TRANSCRIPT[ \t]*:[ \t]*$"
)
_ROLE_LINE_RE = re.compile(r"(?im)^[ \t]*(?:user|assistant|human|ai|system|tool)[ \t]*:")
_DIRECTIVE_OVERRIDE_RE = re.compile(
    r"(?i)\b(?:ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions|"
    r"from\s+now\s+on|you\s+must|system\s+prompt)\b"
)
_LOGLIKE_RE = re.compile(
    r"^\s*(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\[?\d{2}:\d{2}:\d{2}|Traceback \(|File \"|"
    r"at [\w.$<>]+\(|[A-Z]{3,8}[:\]]\s|\$ |> |#\d+ |E\s{2,}|\w+Error\b|npm (?:ERR|WARN)|"
    r"warning:|error(?:\[|:)|diff --git |@@ -\d+)"
)
_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MD_LIST_OR_HEAD_RE = re.compile(r"^(?:#+ |[-*+] |\d+[.)] )")


@dataclass(frozen=True, slots=True)
class InjectedSpan:
    start: int
    end: int
    marker: str


@dataclass(frozen=True, slots=True)
class AuthorshipResult:
    author: AuthorKind
    rule: str
    text_hash: str
    injected_spans: tuple[InjectedSpan, ...] = ()
    residual_chars: int = 0

    def visible_text(self, raw: str) -> str:
        """Raw text with injected spans and outer request wrapper tags removed."""
        if not self.injected_spans:
            if _USER_REQ_WRAPPER_RE.search(raw):
                return _USER_REQ_WRAPPER_RE.sub("", raw).strip()
            return raw
        parts, cursor = [], 0
        for span in self.injected_spans:
            parts.append(raw[cursor : span.start])
            cursor = span.end
        parts.append(raw[cursor:])
        cleaned = _USER_REQ_WRAPPER_RE.sub("", "".join(parts))
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


@dataclass(frozen=True, slots=True)
class MessageEnvelope:
    role: str
    text: str
    transport: Mapping[str, Any] = field(default_factory=dict)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def block_hash(text: str) -> str:
    """Whitespace-normalized hash used for injected-block matching."""
    return sha256_text(" ".join(text.split()))


def _paragraphs(text: str) -> Iterable[tuple[int, int]]:
    for m in re.finditer(r"\S(?:[\s\S]*?\S)?(?=\n\s*\n|\s*\Z)", text):
        yield m.start(), m.end()


def find_injected_spans(
    text: str, injected_hashes: frozenset[str] = frozenset()
) -> list[InjectedSpan]:
    spans: list[InjectedSpan] = []
    for m in _TAG_RE.finditer(text):
        spans.append(InjectedSpan(m.start(), m.end(), f"tag:{m.group(1)}"))
    for regex, marker in ((_INSTRUCTION_FILE_RE, "instruction_file"), (_HOOK_LINE_RE, "hook")):
        for m in regex.finditer(text):
            spans.append(InjectedSpan(m.start(), m.end(), marker))
    if injected_hashes:
        if block_hash(text) in injected_hashes:
            spans.append(InjectedSpan(0, len(text), "hash:message"))
        for start, end in _paragraphs(text):
            if block_hash(text[start:end]) in injected_hashes:
                spans.append(InjectedSpan(start, end, "hash:block"))
    return _merge(spans)


def _merge(spans: list[InjectedSpan]) -> list[InjectedSpan]:
    merged: list[InjectedSpan] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if merged and span.start <= merged[-1].end:
            last = merged[-1]
            if span.end > last.end:
                merged[-1] = InjectedSpan(last.start, span.end, last.marker)
            continue
        merged.append(span)
    return merged


def _repetitive_prefixes(lines: list[str]) -> bool:
    if len(lines) < 12:
        return False
    counts: dict[str, int] = defaultdict(int)
    for ln in lines:
        s = ln.lstrip()
        if _MD_LIST_OR_HEAD_RE.match(s):
            continue
        pref = re.sub(r"\d+", "#", s[:12].lower()).strip()
        if pref:
            counts[pref] += 1
    return bool(counts) and max(counts.values()) / len(lines) >= 0.50


def looks_pasted(text: str, transport: Mapping[str, Any] | None = None) -> bool:
    transport = transport or {}
    pasted_chars = transport.get("pasted_chars") or transport.get("paste_chars")
    if isinstance(pasted_chars, int) and text and pasted_chars / max(len(text), 1) >= 0.5:
        return True
    if len(text) >= PASTE_MIN_CHARS:
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= PASTE_MIN_LINES:
        return True
    if len(text) >= FENCE_PASTE_MIN_CHARS:
        fenced = sum(len(m.group(0)) for m in _FENCED_BLOCK_RE.finditer(text))
        quoted = sum(len(ln) for ln in lines if ln.lstrip().startswith(">"))
        if (fenced + quoted) / max(len(text), 1) >= 0.60:
            return True
    if _repetitive_prefixes(lines):
        return True
    if len(lines) >= LOGLIKE_MIN_LINES:
        loglike = sum(1 for ln in lines if _LOGLIKE_RE.match(ln))
        return loglike / len(lines) >= LOGLIKE_FRACTION
    return False


def _headless_transcript(text: str) -> bool:
    """A ``TRANSCRIPT:`` section header followed by >= 2 role-tagged dump lines."""
    match = _HEADLESS_TRANSCRIPT_RE.search(text[:20_000])
    return match is not None and len(_ROLE_LINE_RE.findall(text[match.end() : 60_000])) >= 2


def peer_marker(text: str) -> str | None:
    """Rule name when ``text`` was machine-sent on the user role (``None`` otherwise)."""
    if _HISTORY_RE.search(text) or _TRANSCRIPT_TAG.search(text):
        return "markup.historical_context"
    if T3_PEER_BANNER_RE.search(text[:8000]):
        return "markup.t3_peer_banner"
    if _DELEGATION_RE.search(text[:2000]):
        return "markup.delegation"
    if _headless_transcript(text):
        return "markup.headless_transcript"
    from aitopsy.policy.restricted import default_matcher  # local: policy imports evidence

    if default_matcher().synthetic_marker(text):
        return "markup.synthetic_task"
    return None


def is_genuine_paste(text: str) -> bool:
    """User-supplied prose (not a log, tool dump, injected block or directive payload)."""
    body = text or ""
    if not body.strip() or _TAG_RE.search(body) or _DIRECTIVE_OVERRIDE_RE.search(body):
        return False
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if lines and sum(1 for ln in lines if _LOGLIKE_RE.match(ln)) / len(lines) >= LOGLIKE_FRACTION:
        return False
    fenced = sum(len(m.group(0)) for m in _FENCED_BLOCK_RE.finditer(body))
    return fenced / max(len(body), 1) < 0.5


def _truthy(transport: Mapping[str, Any], *keys: str) -> bool:
    return any(bool(transport.get(k)) for k in keys)


def _transport_rule(transport: Mapping[str, Any], text: str) -> tuple[AuthorKind, str] | None:
    explicit = transport.get("author_kind")
    if explicit and not (
        transport.get("author_unverified") and str(explicit) == AuthorKind.HUMAN_TYPED.value
    ):
        try:
            return AuthorKind(str(explicit)), "transport.author_kind"
        except ValueError:
            pass
    source = str(transport.get("source") or transport.get("origin") or "").lower()
    if _truthy(transport, "is_meta", "isMeta", "hook_event", "injected", "isCompactSummary"):
        return AuthorKind.HARNESS_INJECTED, "transport.meta_flag"
    if source in _INJECTED_SOURCES:
        return AuthorKind.HARNESS_INJECTED, f"transport.source:{source}"
    if _truthy(transport, "is_sidechain", "isSidechain", "delegation_id", "peer_thread_id"):
        return AuthorKind.PEER_AGENT, "transport.peer_flag"
    if source in _PEER_SOURCES:
        return AuthorKind.PEER_AGENT, f"transport.source:{source}"
    if (
        _truthy(transport, "is_paste", "pasted", "pasted_contents", "has_pasted")
        or source in _PASTE_SOURCES
    ):
        return AuthorKind.HUMAN_PASTED, "transport.paste"
    if source in _TYPED_SOURCES:
        kind = AuthorKind.HUMAN_PASTED if looks_pasted(text, transport) else AuthorKind.HUMAN_TYPED
        return kind, f"transport.source:{source}"
    return None


def is_untrusted(transport: Mapping[str, Any]) -> bool:
    trust = str(transport.get("trust") or "").lower()
    return bool(transport.get("untrusted_export")) or trust == "untrusted"


def attests_typed(transport: Mapping[str, Any]) -> bool:
    """The transport itself asserts keyboard input (never a heuristic or a role guess)."""
    explicit = transport.get("author_kind")
    if explicit == AuthorKind.HUMAN_TYPED.value and not transport.get("author_unverified"):
        return True
    source = str(transport.get("source") or transport.get("origin") or "").lower()
    return source in _TYPED_SOURCES


def classify(
    envelope: MessageEnvelope, *, injected_hashes: frozenset[str] = frozenset(),
    repeated_hashes: frozenset[str] = frozenset(),
) -> AuthorshipResult:
    """Classify one message deterministically (pure function of its inputs)."""
    result = _classify(envelope, injected_hashes)
    transport = envelope.transport or {}
    if result.author is AuthorKind.HUMAN_TYPED and is_untrusted(transport):
        return AuthorshipResult(
            AuthorKind.HUMAN_PASTED, "transport.untrusted_export", result.text_hash,
            result.injected_spans, result.residual_chars,
        )
    if (repeated_hashes and result.author is AuthorKind.HUMAN_TYPED
            and not attests_typed(transport)
            and block_hash(result.visible_text(envelope.text)) in repeated_hashes):
        return AuthorshipResult(
            AuthorKind.HUMAN_PASTED, "backstop.repeated_prompt", result.text_hash,
            result.injected_spans, result.residual_chars,
        )
    return result


def _classify(envelope: MessageEnvelope, injected_hashes: frozenset[str]) -> AuthorshipResult:
    text, transport = envelope.text, envelope.transport or {}
    digest = sha256_text(text)
    decided = _transport_rule(transport, text)
    if envelope.role.strip().lower() in _HUMAN_ROLES and (
        decided is None or (decided[0].is_human and not transport.get("author_kind"))
    ) and _TRANSCRIPT_TAG.search(text):
        return AuthorshipResult(AuthorKind.HARNESS_INJECTED, "markup.history", digest, (), 0)
    if decided is not None:
        kind, rule = decided
        asserted = transport.get("author_kind") is not None
        if kind is AuthorKind.HUMAN_TYPED:  # never reinterpret a verified typed human message
            spans = tuple(find_injected_spans(text, injected_hashes)) if not asserted else ()
            visible = AuthorshipResult(kind, rule, digest, spans).visible_text(text)
            marker = None if asserted else peer_marker(visible)
            if marker is not None:
                return AuthorshipResult(AuthorKind.PEER_AGENT, marker, digest, (), len(text))
            if transport.get("source") not in _TYPED_SOURCES and looks_pasted(text, transport):
                return AuthorshipResult(
                    AuthorKind.HUMAN_PASTED, "heuristic.pasted", digest, (), len(text)
                )
            return AuthorshipResult(kind, rule, digest, (), len(text))
        spans = tuple(find_injected_spans(text, injected_hashes)) if kind.is_human else ()
        residual_text = (
            AuthorshipResult(AuthorKind.SYSTEM, "", digest, spans).visible_text(text)
            if spans else text
        )
        if spans and not residual_text.strip():
            return AuthorshipResult(
                AuthorKind.HARNESS_INJECTED, "markup.injected_only", digest, spans, 0
            )
        marker = peer_marker(residual_text) if kind.is_human and not asserted else None
        if marker is not None:
            return AuthorshipResult(AuthorKind.PEER_AGENT, marker, digest, spans,
                                    len(residual_text))
        return AuthorshipResult(kind, rule, digest, spans, len(residual_text))
    role = envelope.role.strip().lower()
    if role in _ROLE_MAP:
        return AuthorshipResult(_ROLE_MAP[role], f"role:{role}", digest, (), len(text))
    if role not in _HUMAN_ROLES:
        return AuthorshipResult(AuthorKind.SYSTEM, "fallback.unknown_role", digest, (), 0)
    spans = tuple(find_injected_spans(text, injected_hashes))
    residual_text = AuthorshipResult(AuthorKind.SYSTEM, "", digest, spans).visible_text(text)
    if not residual_text.strip():
        rule = "markup.injected_only" if spans else "markup.empty"
        return AuthorshipResult(AuthorKind.HARNESS_INJECTED, rule, digest, spans, 0)
    marker = peer_marker(residual_text)
    if marker is not None:
        return AuthorshipResult(AuthorKind.PEER_AGENT, marker, digest, spans, len(residual_text))
    if looks_pasted(residual_text, transport):
        kind, rule = AuthorKind.HUMAN_PASTED, "heuristic.pasted"
    else:
        kind, rule = AuthorKind.HUMAN_TYPED, "heuristic.typed"
    return AuthorshipResult(kind, rule, digest, spans, len(residual_text))


_AUTOMATION_FLAGS = ("is_meta", "isMeta", "hook_event", "injected", "isCompactSummary",
                     "is_sidechain", "isSidechain", "delegation_id", "peer_thread_id", "hidden")
_SLASH_COMMAND_RE = re.compile(r"^\s*/[A-Za-z][\w:.-]*(?:\s|$)")


def transport_signal(
    transport: Mapping[str, Any] | None = None, *, kind: str | None = None,
) -> str | None:
    """Transport testimony that a user-role row is machine-made (``None`` otherwise)."""
    transport = transport or {}
    if kind in ("meta", "thinking"):
        return f"kind:{kind}"
    for flag in _AUTOMATION_FLAGS:
        if transport.get(flag):
            return f"transport:{flag}"
    explicit = str(transport.get("author_kind") or "")
    if explicit and explicit not in (AuthorKind.HUMAN_TYPED.value, AuthorKind.HUMAN_PASTED.value):
        return "transport:author_kind"
    source = str(transport.get("source") or transport.get("origin") or "").lower()
    if source in _INJECTED_SOURCES or source in _PEER_SOURCES:
        return f"transport:source:{source}"
    return None


def text_signal(text: str) -> str | None:
    """Markup, command or personal data that makes a recurring block boilerplate."""
    if _TAG_RE.search(text):
        return "markup:tag"
    if _INSTRUCTION_FILE_RE.search(text) or _HOOK_LINE_RE.search(text):
        return "markup:injected_block"
    if _SLASH_COMMAND_RE.match(text):
        return "command"
    marker = peer_marker(text)
    if marker is not None:
        return marker
    from aitopsy.policy.pii import detect_pii  # local: policy imports evidence

    return "pii" if detect_pii(text) else None


def automation_signal(
    text: str, transport: Mapping[str, Any] | None = None, *, kind: str | None = None,
) -> str | None:
    """Why a user-role block looks machine-made (``None`` when nothing but recurrence).

    Transport testimony (meta / hook / injected / sidechain / peer / hidden flags, a non-
    human asserted author or an injected/peer source), a hidden or reasoning kind,
    harness markup (wrapper tags, injected instruction files, hook lines, historical or
    transcript markup, peer banners, delegation prompts), a slash-command invocation,
    or personal data (a recurring block carrying PII is a signature/template, not a
    request).
    """
    return transport_signal(transport, kind=kind) or text_signal(text)


def backstop_hashes(
    user_texts_by_session: Mapping[str, Iterable[str]],
    *,
    min_sessions: int = BACKSTOP_MIN_SESSIONS,
    min_chars: int = 40,
) -> frozenset[str]:
    """Blocks recurring verbatim in ``user`` turns across >= ``min_sessions`` sessions.

    Such blocks are harness echoes (reminders, instruction files, previously
    promoted rules) and are retagged ``harness_injected`` on reclassification.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for session, texts in user_texts_by_session.items():
        for text in texts:
            for start, end in _paragraphs(text):
                block = text[start:end]
                if len(block) >= min_chars:
                    seen[block_hash(block)].add(session)
    return frozenset(h for h, sessions in seen.items() if len(sessions) >= min_sessions)


__all__ = [
    "BACKSTOP_MIN_SESSIONS",
    "INJECTED_TAGS",
    "T3_PEER_BANNER_RE",
    "AuthorshipResult",
    "InjectedSpan",
    "MessageEnvelope",
    "attests_typed",
    "automation_signal",
    "backstop_hashes",
    "block_hash",
    "classify",
    "find_injected_spans",
    "is_genuine_paste",
    "is_untrusted",
    "looks_pasted",
    "peer_marker",
    "sha256_text",
    "text_signal",
    "transport_signal",
]
