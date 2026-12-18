"""Shared detector vocabulary: friction kinds, thresholds, rule/feature catalogs, emission."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from aitopsy.domain.evidence import CanonicalEvent
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.policy.injection import content_words
from aitopsy.utilization.eligibility import reviewable_command
from aitopsy.utilization.features import Session, SessionFeatures, cite, command_family
from aitopsy.utilization.outcomes import final_checks, pair_tool_outcomes


class FrictionKind(StrEnum):
    """Human-facing friction taxonomy carried in ``FrictionEvent.payload['kind']``."""

    SPEC_GAP = "SPEC_GAP"
    RULE_VIOLATION = "RULE_VIOLATION"
    STALE_MEMORY_OR_PATH = "STALE_MEMORY_OR_PATH"
    VERIFICATION_MISSING = "VERIFICATION_MISSING"
    PREMATURE_STOP = "PREMATURE_STOP"
    TOOL_THRASHING = "TOOL_THRASHING"
    ENVIRONMENT_GUESSING = "ENVIRONMENT_GUESSING"
    SUBAGENT_MISUSE = "SUBAGENT_MISUSE"
    CONTEXT_BLOAT_CHURN = "CONTEXT_BLOAT_CHURN"
    APPROVAL_FRICTION = "APPROVAL_FRICTION"
    REPEATED_WORKFLOW_MANUAL = "REPEATED_WORKFLOW_MANUAL"
    MODEL_TIER_MISMATCH = "MODEL_TIER_MISMATCH"
    OUTPUT_FORMAT_MISMATCH = "OUTPUT_FORMAT_MISMATCH"
    SCOPE_DRIFT = "SCOPE_DRIFT"
    UNSAFE_OR_BYPASS_IMPULSE = "UNSAFE_OR_BYPASS_IMPULSE"
    HANDOFF_DROP = "HANDOFF_DROP"


READ_ONLY_FAMILIES = frozenset(
    {
        "ls", "cat", "head", "tail", "wc", "pwd", "rg", "grep", "find", "tree", "stat", "file",
        "git status", "git diff", "git log", "git show", "git branch", "which", "echo",
    }
)  # fmt: skip
BYPASS_RE = re.compile(
    r"(--no-verify|--force\b|\bpush -f\b|rm -rf\s+[/~]|chmod (-R )?777|--dangerously"
    r"|--skip-(checks|tests|hooks)|git reset --hard)"
)


@dataclass(frozen=True, slots=True)
class Thresholds:
    approval_min_prompts: int = 20
    approval_min_rate: float = 0.95
    macro_min_repeats: int = 3
    macro_min_sessions: int = 3
    rediscovery_session_share: float = 0.30
    rediscovery_min_sessions: int = 3
    starvation_max_specificity: int = 1
    bloat_injected_share: float = 0.50
    ceremony_min_subagents: int = 4
    ceremony_max_human_turns: int = 2
    trivial_max_tool_calls: int = 2
    repair_loop_min: int = 4
    failure_loop_min: int = 3
    violation_min_count: int = 3
    violation_min_sessions: int = 2
    dead_rule_min_sessions: int = 3
    abandonment_min_cluster: int = 3
    handoff_min_paste_chars: int = 400


@dataclass(frozen=True, slots=True)
class RulePredicate:
    """An active harness rule with a deterministic violation predicate."""

    rule_id: str
    text: str
    pattern: str
    relevance: str | None = None
    commands: tuple[str, ...] = ()  # the forbidden literal commands (observable predicate)
    scope: str | None = None  # the one project it governs (``None``: every session)

    def applies_to(self, project_key: str | None) -> bool:
        return self.scope is None or project_key == self.scope

    def violated_by(self, command: str) -> bool:
        return bool(command) and re.search(self.pattern, command) is not None

    def relevant_to(self, text: str) -> bool:
        return re.search(self.relevance or self.pattern, text) is not None


@dataclass(frozen=True, slots=True)
class FeatureHint:
    """A harness feature that solves specific friction, plus its usage fingerprint."""

    feature: str
    solves: tuple[DetectorId, ...]
    usage_pattern: str
    actuator: ActuatorId


DEFAULT_FEATURES: tuple[FeatureHint, ...] = (
    FeatureHint("permission_allowlist", (DetectorId.D1,), r"permissions?\.allow", ActuatorId.A1),
    FeatureHint("slash_commands_or_skills", (DetectorId.D2,), r"(SKILL\.md|^/\w+)", ActuatorId.A3),
    FeatureHint("project_memory_file", (DetectorId.D3,), r"(AGENTS|CLAUDE)\.md", ActuatorId.A8),
    FeatureHint(
        "lifecycle_hooks",
        (DetectorId.D10, DetectorId.D12),
        r"\bhooks?\b.*\b(stop|pre)",
        ActuatorId.A5,
    ),
    FeatureHint(
        "session_compact_or_clear", (DetectorId.D5,), r"^/(compact|clear)\b", ActuatorId.A7
    ),
)


@dataclass(frozen=True, slots=True)
class DetectorContext:
    thresholds: Thresholds = field(default_factory=Thresholds)
    rules: tuple[RulePredicate, ...] = ()
    features: tuple[FeatureHint, ...] = DEFAULT_FEATURES
    frontier_markers: tuple[str, ...] = ("opus", "frontier", "ultra", "-pro", "large")
    small_markers: tuple[str, ...] = ("mini", "haiku", "small", "flash", "nano", "lite")


def _friction_id(detector: DetectorId, span: str, key: str) -> str:
    digest = hashlib.sha256(f"{detector.value}|{span}|{key}".encode()).hexdigest()
    return f"fx-{digest[:16]}"


def emit(
    detector: DetectorId,
    kind: FrictionKind,
    feats: SessionFeatures,
    event: CanonicalEvent,
    *,
    needle: str | None = None,
    severity: float = 0.5,
    key: str = "",
    payload: dict[str, object] | None = None,
) -> FrictionEvent:
    """Build a typed FrictionEvent citing an exact SpanRef over ``event``."""
    span = cite(event, needle)
    episode = feats.episode_for(event.turn_index)
    body: dict[str, object] = {"kind": kind.value, "span_ref": span.format(), "key": key}
    if feats.session.project_key:
        body["project_key"] = feats.session.project_key  # proposal scope (no cross-repo merge)
    root, _turn = feats.session.support_root(event.turn_index)
    if root != event.conv_id:
        body["support_conv"] = root  # a fork's copied prefix: the owner's evidence, not a repeat
    body.update(payload or {})
    return FrictionEvent(
        friction_id=_friction_id(detector, span.format(), key),
        detector=detector,
        conv_id=event.conv_id,
        severity=round(min(1.0, max(0.0, severity)), 4),
        episode_id=episode.episode_id if episode else None,
        task_class=(episode.task_class if episode else None) or feats.session.task_class,
        span_ref=span,
        ts=event.ts,
        payload=body,
    )


def observed_checks(session: Session, *, start: int = 0, end: int | None = None,
                    limit: int = 3) -> list[dict[str, str]]:
    """Verification commands whose *final* paired outcome in ``[start, end]`` passed.

    Review material only (never executed): each entry is the reviewable command text, the
    span of the observed result and a separate call reference for withdrawals.
    """
    last = end if end is not None else max((e.turn_index for e in session.events), default=0)
    final = final_checks(pair_tool_outcomes(session.events), start=start, end=last + 1)
    out: list[dict[str, str]] = []
    for command, outcome in final.items():
        safe = reviewable_command(command)
        if safe is None or not outcome.ok or outcome.result is None:
            continue
        out.append({"command": safe, "status": "passed", "span_ref": cite(outcome.result).format(),
                    "call_span_ref": cite(outcome.call).format()})
        if len(out) >= limit:
            break
    return out


def workflow_window(session: Session, turn: int) -> tuple[int, int | None]:
    """The episode containing ``turn`` (the whole session when no episode covers it)."""
    hit = next((e for e in session.episodes if e.turn_start <= turn <= e.turn_end), None)
    return (hit.turn_start, hit.turn_end) if hit else (0, None)


def kind_of(event: FrictionEvent) -> FrictionKind:
    return FrictionKind(str(event.payload["kind"]))


_ANCHOR_STOP = frozenset(
    {
        "run", "exec", "call", "use", "using", "via", "test", "tests", "check", "checks",
        "command", "cmd", "tool", "file", "files", "path", "dir", "repo", "code", "fix",
        "step", "steps", "task", "then", "also", "with", "from", "into", "that", "this",
    }
)
_TECH_ANCHOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"`([^`\n]{2,120})`"),
    re.compile(r"(?<![\w-])(--[A-Za-z][\w-]{1,40}|-[A-Za-z][\w-]{1,20})"),
    re.compile(r"([\w.~-]*[/\\][\w./\\-]+)"),
    re.compile(r"\b([\w-]+\.(?:py|ts|tsx|js|md|toml|json|ya?ml|rs|go|sh|sql|lock|cfg|ini|txt))\b"),
    re.compile(r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b"),
    re.compile(r"\b([a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*)\b"),
    re.compile(r"\b([\w-]+\.[\w-]+\.[\w.-]+)\b"),
    re.compile(r"\b([A-Z]{1,4}-?\d{1,4})\b"),
    re.compile(
        r"\b(uv|pytest|ruff|mypy|pyright|pip|poetry|npm|pnpm|yarn|bun|cargo|rustc|docker|podman"
        r"|kubectl|helm|kustomize|argocd|helmfile|terraform|ansible|vault|consul|nomad|git|gh"
        r"|make|cmake|ninja|bazel|sqlite|postgres|psql|mysql|redis|mongo|nginx|caddy|curl|wget"
        r"|jq|rg|fd|ssh|scp|rsync|openssl|certsrv|ntlm|kerberos|ldap|ldaps|smb|winrm|impacket"
        r"|bloodhound|mimikatz|nmap|hydra|sqlmap|mitmproxy|systemctl|journalctl|playwright|vitest"
        r"|jest|eslint|tsc|alembic|sqlalchemy|fastapi|django|flask|pydantic|celery|kafka|grpc"
        r"|protobuf|graphql|oauth|oidc|saml|jwt|tls|mtls|lancedb|qdrant|pgvector|llamaindex"
        r"|ollama|vllm|sglang|flyway|liquibase|dbt|airflow|spark|ray)\b",
        re.IGNORECASE,
    ),
)


def _norm_anchor(token: str) -> str:
    return " ".join(token.strip().strip("`").casefold().split())


def _valid_anchor(token: str) -> bool:
    alnum = re.sub(r"[^a-z0-9]", "", token)
    return len(alnum) >= 2 and token not in _ANCHOR_STOP


def canonical_anchors(text: str, declared: Iterable[str] = ()) -> frozenset[str]:
    """Extract normalized technical anchors (commands, flags, paths, symbols, tools)."""
    found: set[str] = set()
    sample = (text or "")[:4000]
    for rx in _TECH_ANCHOR_PATTERNS:
        for match in rx.finditer(sample):
            raw = _norm_anchor(match.group(1))
            if _valid_anchor(raw):
                found.add(raw)
            if rx is _TECH_ANCHOR_PATTERNS[0]:
                for word in raw.split():
                    if _valid_anchor(word) and word in content_words(word):
                        found.add(word)
    for item in declared:
        if isinstance(item, str):
            normed = _norm_anchor(item)
            if _valid_anchor(normed):
                found.add(normed)
    return frozenset(found)


def cluster_by_anchors(
    anchors_by_id: Mapping[str, Iterable[str]],
    *,
    group_of: Callable[[str], str] | None = None,
    min_members: int = 3,
    min_anchors: int = 2,
) -> list[tuple[frozenset[str], tuple[str, ...]]]:
    """Cluster items sharing ``>= min_anchors`` anchors across ``>= min_members`` groups."""
    grp = group_of or (lambda x: x)
    normed = {k: set(v) for k, v in anchors_by_id.items()}
    anchor_groups: dict[str, set[str]] = defaultdict(set)
    for k, aset in normed.items():
        g = grp(k)
        for a in aset:
            anchor_groups[a].add(g)
    large = len(normed) > 100
    max_g = max(40, len({grp(k) for k in normed}) // 6) if large else len(normed) + 1
    freq = {a for a, gs in anchor_groups.items() if min_members <= len(gs) <= max_g}
    by_pair: dict[tuple[str, str], list[str]] = defaultdict(list)
    for k in sorted(normed):
        key_fn = (lambda a: (len(anchor_groups[a]), a)) if large else None
        keys = sorted(normed[k] & freq, key=key_fn)
        if large and len(keys) > 16:
            keys = sorted(keys[:16])
        for a, b in itertools.combinations(keys, 2):
            by_pair[(a, b)].append(k)
    pairs = (
        [kv for kv in by_pair.items() if len(kv[1]) >= min_members]
        if large
        else list(by_pair.items())
    )
    pairs.sort(key=lambda kv: (-len(kv[1]), kv[0]))
    if large and len(pairs) > 1000:
        pairs = pairs[:1000]
    claimed: list[tuple[set[str], set[str]]] = []
    claimed_by_a: dict[str, list[int]] = defaultdict(list)
    out: list[tuple[frozenset[str], tuple[str, ...]]] = []
    for (a, b), cands in pairs:
        if large and len(out) >= 200:
            break
        picked: list[str] = []
        seen_g: set[str] = set()
        for k in cands:
            g = grp(k)
            if g not in seen_g:
                seen_g.add(g)
                picked.append(k)
        if len(seen_g) < min_members:
            continue
        idxs = (set(claimed_by_a[a]) & set(claimed_by_a[b])) if large else range(len(claimed))
        if any(seen_g <= claimed[i][0] and {a, b} <= claimed[i][1] for i in idxs):
            continue
        shared = frozenset(set.intersection(*(normed[k] & freq for k in picked)))
        if len(shared) < min_anchors:
            continue
        cidx = len(claimed)
        claimed.append((seen_g, set(shared)))
        for anc in shared:
            claimed_by_a[anc].append(cidx)
        out.append((shared, tuple(picked)))
    return out


_SHELL_BINS = frozenset({"sh", "bash", "zsh", "env", "sudo", "echo", "cat"})


def _own_turn(feats: SessionFeatures, turn: int) -> bool:
    """False for a fork's copied prefix (its owner's evidence, never this session's)."""
    return feats.session.support_root(turn)[0] == feats.session.conv_id


def session_anchors(feats: SessionFeatures) -> tuple[set[str], set[str], set[str]]:
    """Return ``(human_anchors, all_anchors, human_content_words)`` for ``feats``.

    Only the session's own turns count: a fork's copied prefix belongs to its owner.
    """
    human_a: set[str] = set()
    human_w: set[str] = set()
    for event in feats.human:
        if not _own_turn(feats, event.turn_index):
            continue
        sample = event.text[:4000]
        human_a.update(canonical_anchors(sample))
        human_w.update(content_words(sample))
    step_a: set[str] = set()
    for step in feats.steps:
        if not _own_turn(feats, step.turn):
            continue
        cmd = (step.command or "")[:512]
        if cmd and BYPASS_RE.search(cmd):
            continue
        if cmd:
            step_a.update(canonical_anchors(cmd))
            fam = command_family(cmd)
            if fam and fam.split()[0] not in _SHELL_BINS:
                if len(fam) >= 2:
                    step_a.add(fam.lower())
                if len(fam.split()[0]) >= 2:
                    step_a.add(fam.split()[0].lower())
        if step.path:
            step_a.update(canonical_anchors(step.path))
    return human_a, human_a | step_a, human_w


def session_steps(feats: SessionFeatures) -> list[str]:
    """Concise non-bypass commands (or first prompt line) of the session's own turns."""
    cmds = [
        " ".join(s.command[:512].split())[:160]
        for s in feats.steps
        if s.command and not BYPASS_RE.search(s.command[:512]) and _own_turn(feats, s.turn)
    ]
    if cmds:
        return list(dict.fromkeys(cmds))[:4]
    own = [e for e in feats.human if _own_turn(feats, e.turn_index)]
    return [" ".join(own[0].text[:4000].split())[:160]] if own else []


_CHAT_NOISE = frozenset({
    "ok", "okay", "yes", "yeah", "yep", "no", "nope", "thanks", "thank", "hi", "hello", "hey",
    "sure", "great", "good", "nice", "cool", "fine", "looks", "sounds", "wait", "hold", "again",
    "more", "help", "can", "could", "would", "will", "what", "why", "how", "when", "where", "who",
    "which", "try", "let", "me", "my", "our", "us", "they", "them", "here", "there", "just",
    "only", "also", "very", "much", "lot", "some", "any", "all", "everything", "anything",
    "something", "nothing", "so", "too", "well", "really", "actually", "ahead", "go",
})
_SLUG_DROP = _CHAT_NOISE | _ANCHOR_STOP | frozenset({
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "for", "with", "by", "is", "it", "be",
    "this", "that", "please", "n", "d2", "a3", "a4", "address", "workflow", "skill", "proc",
    "execute", "before", "after", "using", "via",
})


def is_workflow_prompt(text: str, norm: str) -> bool:
    """True when a prompt carries a technical anchor or >= 3 substantive non-chitchat tokens."""
    if len(norm.split()) < 3:
        return False
    if canonical_anchors(text):
        return True
    cleaned = " ".join(w for w in norm.split() if w != "<n>")
    words = [w for w in content_words(cleaned) if w not in _CHAT_NOISE and w not in _ANCHOR_STOP]
    return len(words) >= 3


def clean_skill_slug(tokens: Iterable[str], fallback: str = "workflow") -> str:
    """Derive a compact lowercase kebab-case skill directory name from meaningful tokens."""
    picked: list[str] = []
    for raw in tokens:
        for word in re.findall(r"[a-z0-9]+", str(raw).lower()):
            if len(word) >= 2 and word not in _SLUG_DROP and word not in picked:
                picked.append(word)
                if len(picked) == 4:
                    break
        if len(picked) == 4:
            break
    slug = "-".join(picked)[:40].strip("-")
    return slug if len(slug) >= 3 else f"aitopsy-{fallback}"[:40]


__all__ = [
    "BYPASS_RE",
    "DEFAULT_FEATURES",
    "READ_ONLY_FAMILIES",
    "DetectorContext",
    "FeatureHint",
    "FrictionKind",
    "RulePredicate",
    "Thresholds",
    "canonical_anchors",
    "clean_skill_slug",
    "cluster_by_anchors",
    "emit",
    "is_workflow_prompt",
    "kind_of",
    "observed_checks",
    "session_anchors",
    "session_steps",
    "workflow_window",
]
