"""Pure, deterministic Tier-0 feature extraction over normalized session telemetry.

No LLM calls, no I/O. Input is a :class:`Session` of ``CanonicalEvent`` records
(plus optional ``Episode`` bounds). Tool calls follow a small envelope convention
carried on the first content block's ``meta``:

``tool``       normalized tool family (``bash``, ``read``, ``edit``, ``grep``, ``task`` ...)
``command``    shell command text (``bash``-like tools)
``path``       file path for read/edit tools
``approval``   ``"approved"`` / ``"denied"`` when the harness asked for permission
``exit_code``  integer exit status (may instead live on the following TOOL_RESULT)
``compaction`` ``True`` on harness-injected compaction summaries

A call is paired with *its own* result through the harness's typed call id
(:mod:`aitopsy.utilization.outcomes`), never with whatever result happens to follow it, and
each :class:`ToolStep` carries the classified outcome. Reasoning, ``meta`` and hidden
assistant turns are agent activity but never a completion claim.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from aitopsy.domain.artifact import CorrectionType
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, Episode, MessageKind, SpanRef
from aitopsy.utilization.outcomes import OutcomeStatus, is_verification, pair_tool_outcomes

READ_TOOLS = frozenset({"read", "view", "cat", "open", "read_file"})
SEARCH_TOOLS = frozenset({"grep", "glob", "search", "find", "ls", "rg"})
EDIT_TOOLS = frozenset({"edit", "write", "multiedit", "apply_patch", "patch", "str_replace"})
SUBAGENT_TOOLS = frozenset({"task", "agent", "subagent", "spawn_agent", "delegate"})
EARLY_WINDOW = 10

DONE_CLAIM_RE = re.compile(
    r"(all (tests|checks) (now )?pass(ed|ing)?|\b(it'?s|is|now) (done|fixed|complete|working)\b"
    r"|task (is )?complete|everything (works|passes))",
    re.IGNORECASE,
)
_CORRECTIONS: tuple[tuple[CorrectionType, re.Pattern[str]], ...] = (
    (
        CorrectionType.FALSE_DONE,
        re.compile(
            r"(still (fails|failing|broken|doesn'?t work|not working)"
            r"|did you (actually )?(run|test)|it'?s (still )?not (fixed|working)"
            r"|tests? (are )?still fail)",
            re.IGNORECASE,
        ),
    ),
    (
        CorrectionType.WRONG_ENV_ASSUMPTION,
        re.compile(
            r"(wrong (env|environment|shell|os|python|venv|machine)|i'?m on (windows|mac|linux|wsl)"
            r"|we use (uv|pnpm|poetry|yarn|bun|podman)|(isn'?t|not) installed here"
            r"|that path doesn'?t exist)",
            re.IGNORECASE,
        ),
    ),
    (
        CorrectionType.SCOPE_CREEP,
        re.compile(
            r"(didn'?t ask (you )?(to|for)|only (change|touch|edit)|out of scope"
            r"|why did you (change|touch|edit)|leave .{1,40} alone)",
            re.IGNORECASE,
        ),
    ),
    (
        CorrectionType.STYLE_VIOLATION,
        re.compile(
            r"(wrong format|(i (said|asked for)|should (be|have been)|not) (as )?"
            r"(json|a table|markdown|yaml|bullets?)\b|(way )?too (long|verbose)\b"
            r"|(i said )?no (markdown|bullets|emojis)\b|re-?format (it )?(as|like))",
            re.IGNORECASE,
        ),
    ),
    (
        CorrectionType.MISREAD_INTENT,
        re.compile(
            r"(not what i (asked|meant|wanted)|that'?s not what|you misunderstood|\bi meant\b"
            r"|no,? i (said|asked))",
            re.IGNORECASE,
        ),
    ),
)
_GENERIC_CORRECTION_RE = re.compile(
    r"^\s*(no[,.!]|nope\b|wrong\b|that'?s (wrong|incorrect)|undo (that|this|it)\b"
    r"|revert (that|it)\b)",
    re.I,
)
# Lines that look pasted (logs, tracebacks, shell transcripts) are never read as corrections.
_PASTED_LINE_RE = re.compile(
    r"^\s*(```|\[?\d{4}-\d\d-\d\d|Traceback \(most recent|File \"|at \S+\(|E\s{2,}|>>>|\$ "
    r"|(ERROR|WARN(ING)?|INFO|DEBUG|FATAL|FAILED|PANIC)\b[:\[ ])"
)  # case-sensitive: log levels / pytest "E   " lines, not a typed "failed again"
CORRECTION_HEAD_LINES = 3
CORRECTION_HEAD_CHARS = 400
CONTINUE_RE = re.compile(
    r"(you stopped|keep going|^\s*continue\b|not finished|you didn'?t finish|finish the)", re.I
)
COMPACTION_RE = re.compile(r"(conversation (was )?(compacted|summari[sz]ed)|context window)", re.I)
NO_SUCH_PATH_RE = re.compile(r"(no such file or directory|cannot find|path not found)", re.I)
_SPECIFIC_TOKEN_RE = re.compile(
    r"(`[^`]+`|--?[a-zA-Z][\w-]*|[\w.-]*[/\\][\w./\\-]+|\b\w+\.(py|ts|js|md|toml|json|ya?ml|rs|go)\b"
    r"|\b[a-z]+_[a-z_]+\b|\b[A-Z][a-z]+[A-Z]\w*\b|\b\w*(Error|Exception)\b|:\d+\b)"
)
_FAMILY_SUBCOMMAND = frozenset(
    {"git", "npm", "pnpm", "yarn", "uv", "cargo", "docker", "kubectl", "go"}
)


def normalize_command(command: str) -> str:
    return " ".join(command.strip().split())


def command_family(command: str) -> str:
    tokens = [t for t in normalize_command(command).split() if "=" not in t or t.startswith("-")]
    if tokens and tokens[0] == "sudo":
        tokens = tokens[1:]
    if not tokens:
        return ""
    if tokens[0] in _FAMILY_SUBCOMMAND and len(tokens) > 1 and not tokens[1].startswith("-"):
        return f"{tokens[0]} {tokens[1]}"
    return tokens[0]


def normalize_prompt(text: str) -> str:
    lowered = re.sub(r"\d+", "<n>", text.lower())
    return " ".join(re.sub(r"[^\w<>\s/.-]", " ", lowered).split())


def prompt_specificity(text: str) -> int:
    """Count literal identifiers (paths, flags, symbols, errors, line refs) in a prompt."""
    return len(_SPECIFIC_TOKEN_RE.findall(text))


def typed_head(text: str) -> str:
    """The typed opening of a human turn: stops at the first pasted-looking line."""
    head: list[str] = []
    for line in text.splitlines():
        if _PASTED_LINE_RE.match(line):
            break
        if line.strip():
            head.append(line)
        if len(head) >= CORRECTION_HEAD_LINES:
            break
    return "\n".join(head)[:CORRECTION_HEAD_CHARS]


def classify_correction(text: str) -> CorrectionType | None:
    """Classify the typed head of a human turn (pasted logs/tracebacks are ignored)."""
    head = typed_head(text)
    if not head:
        return None
    for ctype, pattern in _CORRECTIONS:
        if pattern.search(head):
            return ctype
    return CorrectionType.OTHER if _GENERIC_CORRECTION_RE.search(head) else None


def _meta(event: CanonicalEvent) -> dict[str, object]:
    return dict(event.blocks[0].meta) if event.blocks else {}


def cite(event: CanonicalEvent, needle: str | None = None) -> SpanRef:
    """Exact SpanRef over ``needle`` inside ``event.text`` (whole turn when absent)."""
    text = event.text
    start, end = 0, len(text)
    if needle:
        idx = text.find(needle)
        if idx >= 0:
            start, end = idx, idx + len(needle)
    return SpanRef.from_text(event.conv_id, event.turn_index, event.turn_index, text, start, end)


@dataclass(frozen=True, slots=True)
class Session:
    """One normalized conversation plus the context needed for Tier-0 analysis."""

    conv_id: str
    events: tuple[CanonicalEvent, ...]
    episodes: tuple[Episode, ...] = ()
    project_key: str | None = None
    harness: str | None = None
    model: str | None = None
    effort: str | None = None
    day: str | None = None
    task_class: str | None = None
    # Independence (G's lineage): ``((owner, copied_turns), ...)`` from the immediate owner
    # outwards, ``copied_turns`` non-increasing. A turn below an owner's ``copied_turns`` is
    # the very same evidence as that owner's turn (a fork's copied prefix), not a repeat.
    copy_chain: tuple[tuple[str, int], ...] = ()
    workspace: str | None = None  # recorded workspace directory, when it still exists

    def support_root(self, turn: int) -> tuple[str, int]:
        """``(conv, turn)`` independently owning the evidence at ``turn`` of this session."""
        root = (self.conv_id, turn)
        for owner, copied in self.copy_chain:
            if not 0 <= turn < copied:
                break
            root = (owner, turn)
        return root


@dataclass(frozen=True, slots=True)
class ToolStep:
    index: int
    event: CanonicalEvent
    tool: str
    command: str
    path: str | None
    approval: str | None
    failed: bool
    error_text: str = ""
    status: str = OutcomeStatus.UNKNOWN.value  # classified outcome of the paired result
    result: CanonicalEvent | None = None

    @property
    def turn(self) -> int:
        return self.event.turn_index


@dataclass(frozen=True, slots=True)
class Correction:
    event: CanonicalEvent
    kind: CorrectionType


@dataclass(slots=True)
class SessionFeatures:
    session: Session
    human: list[CanonicalEvent] = field(default_factory=list)
    assistant: list[CanonicalEvent] = field(default_factory=list)
    injected: list[CanonicalEvent] = field(default_factory=list)
    steps: list[ToolStep] = field(default_factory=list)
    corrections: list[Correction] = field(default_factory=list)
    continue_nudges: list[CanonicalEvent] = field(default_factory=list)
    done_claims: list[CanonicalEvent] = field(default_factory=list)
    compactions: list[CanonicalEvent] = field(default_factory=list)
    missing_paths: list[ToolStep] = field(default_factory=list)
    first_prompt_specificity: int = 0
    injected_share: float = 0.0
    turns_to_first_verification: int | None = None
    reread_churn: int = 0

    @property
    def verification_steps(self) -> list[ToolStep]:
        """Steps that run a verification (the shared reader D10, skills and lessons use)."""
        return [s for s in self.steps if is_verification(s.command)]

    @property
    def early_reads(self) -> tuple[str, ...]:
        early = self.steps[:EARLY_WINDOW]
        return tuple(dict.fromkeys(s.path for s in early if s.tool in READ_TOOLS and s.path))

    @property
    def subagent_steps(self) -> list[ToolStep]:
        return [s for s in self.steps if s.tool in SUBAGENT_TOOLS]

    @property
    def approvals(self) -> list[ToolStep]:
        return [s for s in self.steps if s.approval in ("approved", "denied")]

    def repeated_failures(self) -> dict[str, list[ToolStep]]:
        grouped: dict[str, list[ToolStep]] = defaultdict(list)
        for step in self.steps:
            if step.failed and step.command:
                grouped[normalize_command(step.command)].append(step)
        return dict(grouped)

    def first_index(self, tools: frozenset[str]) -> int | None:
        return next((s.index for s in self.steps if s.tool in tools), None)

    def corrections_after(self, turn: int) -> list[Correction]:
        return [c for c in self.corrections if c.event.turn_index > turn]

    def episode_for(self, turn: int) -> Episode | None:
        return next((e for e in self.session.episodes if e.turn_start <= turn <= e.turn_end), None)


def _tool_steps(events: tuple[CanonicalEvent, ...]) -> list[ToolStep]:
    steps: list[ToolStep] = []
    for outcome in pair_tool_outcomes(events):
        event = outcome.call
        meta = _meta(event)
        tool = str(meta.get("tool", "bash")).lower()
        command = str(meta.get("command") or (event.text if tool not in READ_TOOLS else ""))
        path = meta.get("path")
        steps.append(
            ToolStep(
                index=len(steps),
                event=event,
                tool=tool,
                command=command,
                path=str(path) if path else None,
                approval=str(meta["approval"]) if meta.get("approval") else None,
                failed=outcome.failed,
                error_text=outcome.result.text if outcome.failed and outcome.result else "",
                status=outcome.status.value,
                result=outcome.result,
            )
        )
    return steps


def _concealed(event: CanonicalEvent) -> bool:
    """Reasoning, ``meta`` or a hidden/truncated turn: never a claim anyone made."""
    if event.kind in (MessageKind.THINKING, MessageKind.META):
        return True
    meta = _meta(event)
    return any(meta.get(flag) is True for flag in ("hidden", "truncated", "thinking"))


def extract_features(session: Session) -> SessionFeatures:
    """Deterministically compute every Tier-0 feature for one session."""
    feats = SessionFeatures(session=session)
    events = tuple(sorted(session.events, key=lambda e: e.turn_index))
    total_chars = injected_chars = 0
    agent_acted = False  # a correction needs something to correct: bare requests never count
    for event in events:
        total_chars += len(event.text)
        if event.author.is_human:
            feats.human.append(event)
            typed = event.author is AuthorKind.HUMAN_TYPED
            correction = classify_correction(event.text) if typed and agent_acted else None
            if correction is not None:
                feats.corrections.append(Correction(event, correction))
            if CONTINUE_RE.search(event.text):
                feats.continue_nudges.append(event)
        elif event.author in (AuthorKind.TOOL_CALL, AuthorKind.PEER_AGENT):
            agent_acted = True
        elif event.author is AuthorKind.ASSISTANT:
            agent_acted = True
            if _concealed(event):
                continue  # hidden reasoning never claims (or confirms) anything
            feats.assistant.append(event)
            if DONE_CLAIM_RE.search(event.text):
                feats.done_claims.append(event)
        elif event.author in (AuthorKind.HARNESS_INJECTED, AuthorKind.SYSTEM):
            feats.injected.append(event)
            injected_chars += len(event.text)
            if _meta(event).get("compaction") is True or COMPACTION_RE.search(event.text):
                feats.compactions.append(event)
    feats.steps = _tool_steps(events)
    feats.missing_paths = [s for s in feats.steps if NO_SUCH_PATH_RE.search(s.error_text)]
    feats.injected_share = injected_chars / total_chars if total_chars else 0.0
    if feats.human:
        feats.first_prompt_specificity = prompt_specificity(feats.human[0].text)
        verify = feats.verification_steps
        if verify:
            feats.turns_to_first_verification = verify[0].turn - feats.human[0].turn_index
    reads = Counter(s.path for s in feats.steps if s.tool in READ_TOOLS and s.path)
    feats.reread_churn = sum(count - 1 for count in reads.values() if count > 1)
    return feats


def tier0_metrics(feats: SessionFeatures) -> dict[str, float]:
    """Flat numeric summary suitable for ``telemetry_metrics`` rows and reports."""
    repeated = feats.repeated_failures()
    return {
        "human_turns": float(len(feats.human)),
        "tool_calls": float(len(feats.steps)),
        "turns_to_first_verification": float(
            -1 if feats.turns_to_first_verification is None else feats.turns_to_first_verification
        ),
        "repeated_identical_failures": float(sum(len(v) for v in repeated.values() if len(v) > 1)),
        "permission_pauses": float(len(feats.approvals)),
        "first_prompt_specificity": float(feats.first_prompt_specificity),
        "corrections": float(len(feats.corrections)),
        "reread_churn": float(feats.reread_churn),
        "compactions": float(len(feats.compactions)),
        "injected_share": round(feats.injected_share, 4),
        "subagent_fanout": float(len(feats.subagent_steps)),
        "done_claims": float(len(feats.done_claims)),
        "missing_path_errors": float(len(feats.missing_paths)),
    }


__all__ = [
    "Correction",
    "Session",
    "SessionFeatures",
    "ToolStep",
    "cite",
    "classify_correction",
    "command_family",
    "extract_features",
    "normalize_command",
    "normalize_prompt",
    "prompt_specificity",
    "tier0_metrics",
    "typed_head",
]
