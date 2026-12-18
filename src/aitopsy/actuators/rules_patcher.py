"""Line-budgeted rule patches for ``AGENTS.md`` / ``CLAUDE.md`` (repo or global scope).

aitopsy owns exactly one managed block per scope inside the target file; user text
outside the block is never touched. The block (markers included) must stay within
``max_lines`` (default ``150``). When new rules do not fit, the lowest-priority ones
are trimmed and *dead* managed rules (zero observed relevance hits) are suggested for
displacement; with ``displace_dead=True`` they are retired to make room first.
Suggestions are also emitted when the block approaches the cap (``>= 80%``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from aitopsy.actuators.diffing import (
    CompiledPatch,
    build_patch_set,
    estimate_tokens,
    file_patch,
    read_managed_block,
    upsert_managed_block,
)
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import ActuatorId
from aitopsy.errors import UsageError

MAX_MANAGED_LINES = 150
APPROACH_FRACTION = 0.80
_RULE_HEAD = re.compile(r"^- \[(?P<id>[A-Za-z0-9_.:-]+)\] (?P<text>.*)$")
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


@dataclass(frozen=True, slots=True)
class RuleBlock:
    rule_id: str
    lines: tuple[str, ...]
    priority: float = 0.0
    evidence: tuple[SpanRef, ...] = ()

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.rule_id):
            raise UsageError(f"invalid rule id {self.rule_id!r}")
        if not self.lines or any("\n" in ln or not ln.strip() for ln in self.lines):
            raise UsageError(f"rule {self.rule_id} needs non-empty single-line entries")

    def render(self) -> list[str]:
        head = f"- [{self.rule_id}] {self.lines[0].strip()}"
        return [head, *(f"  {ln.strip()}" for ln in self.lines[1:])]


@dataclass(frozen=True, slots=True)
class Displacement:
    rule_id: str
    lines: int
    reason: str


@dataclass(frozen=True, slots=True)
class RulesPatchResult:
    compiled: CompiledPatch
    managed_lines: int
    max_lines: int
    added: tuple[str, ...]
    trimmed: tuple[str, ...]
    retired: tuple[str, ...]
    displacement: tuple[Displacement, ...]

    @property
    def changed(self) -> bool:
        return bool(self.compiled.patch_set.patches)


def read_target_text(path: str | Path) -> str | None:
    """Exact on-disk text (``None`` when absent): no newline translation, so a CRLF file
    hashes to the same ``base_hash`` the apply engine computes from its raw bytes."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        return target.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UsageError(f"{target.name} is not UTF-8; refusing to patch it") from exc


def stable_rule_id(intent: str, prefix: str = "aitopsy") -> str:
    """Deterministic rule id from the rule's normalized intent (never a block index)."""
    norm = " ".join(re.sub(r"[^\w`./:-]+", " ", intent.lower()).split())
    return f"{prefix}-{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:10]}"


def _uses_crlf(text: str) -> bool:
    """True only for *pure* CRLF files (mixed files keep LF-only insertions)."""
    return "\r\n" in text and text.replace("\r\n", "\n").replace("\n", "\r\n") == text


def parse_managed_rules(body: str | None) -> list[RuleBlock]:
    rules: list[RuleBlock] = []
    current: tuple[str, list[str]] | None = None
    for line in (body or "").splitlines():
        head = _RULE_HEAD.match(line)
        if head:
            if current:
                rules.append(RuleBlock(current[0], tuple(current[1])))
            current = (head["id"], [head["text"]])
        elif current and line.startswith("  ") and line.strip():
            current[1].append(line.strip())
    if current:
        rules.append(RuleBlock(current[0], tuple(current[1])))
    return rules


def _block_lines(rules: Sequence[RuleBlock]) -> int:
    return (2 + sum(len(r.render()) for r in rules)) if rules else 0


def patch_rules(
    target: str,
    current_text: str | None,
    rules: Sequence[RuleBlock],
    *,
    proposal_id: str,
    scope: str = "repo",
    max_lines: int = MAX_MANAGED_LINES,
    usage: Mapping[str, int] | None = None,
    retire: Sequence[str] = (),
    displace_dead: bool = False,
    actuator: ActuatorId = ActuatorId.A2,
) -> RulesPatchResult:
    """Merge ``rules`` into the managed block of ``target`` within the line budget."""
    if not target.endswith(".md"):
        raise UsageError(f"rules patches target Markdown instruction files, got {target!r}")
    if scope not in ("repo", "global"):
        raise UsageError("scope must be 'repo' or 'global'")
    if not 0 < max_lines <= MAX_MANAGED_LINES:
        raise UsageError(f"max_lines must be within 1..{MAX_MANAGED_LINES}")
    block_id = f"{scope}-rules"
    crlf = _uses_crlf(current_text or "")
    old = (current_text or "").replace("\r\n", "\n") if crlf else (current_text or "")
    usage = usage or {}
    new_ids = {r.rule_id for r in rules}
    existing = [
        r
        for r in parse_managed_rules(read_managed_block(old, block_id))
        if r.rule_id not in new_ids
    ]
    retired = [r.rule_id for r in existing if r.rule_id in set(retire)]
    kept = [r for r in existing if r.rule_id not in set(retire)]
    dead = sorted(
        (r for r in kept if usage.get(r.rule_id, 0) == 0),
        key=lambda r: (-len(r.render()), r.rule_id),
    )
    ordered = sorted(rules, key=lambda r: (-r.priority, r.rule_id))
    if displace_dead and _block_lines(kept + ordered) > max_lines:
        for victim in dead:
            if _block_lines(kept + ordered) <= max_lines:
                break
            kept.remove(victim)
            retired.append(victim.rule_id)
    added: list[RuleBlock] = []
    trimmed: list[str] = []
    for rule in ordered:
        if _block_lines([*kept, *added, rule]) <= max_lines:
            added.append(rule)
        else:
            trimmed.append(rule.rule_id)
    final = kept + added
    total = _block_lines(final)
    suggestions: tuple[Displacement, ...] = ()
    if trimmed or total >= APPROACH_FRACTION * max_lines:
        reason = "over budget" if trimmed else "approaching line cap"
        suggestions = tuple(
            Displacement(r.rule_id, len(r.render()), f"{reason}: no relevance hits observed")
            for r in dead
            if r in kept
        )
    body = "\n".join(line for rule in final for line in rule.render())
    new = upsert_managed_block(old, block_id, body)
    if crlf:  # keep the file's own line endings so user bytes stay byte-identical
        old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
    patches = () if new == old else (file_patch(target, current_text, new),)
    delta = estimate_tokens(new) - estimate_tokens(old)
    notes = [f"managed block {block_id}: {total}/{max_lines} lines"]
    notes += [f"trimmed {rid} (line budget)" for rid in trimmed]
    notes += [f"suggest displacing dead rule {d.rule_id} ({d.lines} lines)" for d in suggestions]
    compiled = CompiledPatch(
        actuator=actuator,
        patch_set=build_patch_set(proposal_id, patches, context_token_delta=delta),
        notes=tuple(notes),
    )
    return RulesPatchResult(
        compiled=compiled,
        managed_lines=total,
        max_lines=max_lines,
        added=tuple(r.rule_id for r in added),
        trimmed=tuple(trimmed),
        retired=tuple(retired),
        displacement=suggestions,
    )


__all__ = [
    "APPROACH_FRACTION",
    "MAX_MANAGED_LINES",
    "Displacement",
    "RuleBlock",
    "RulesPatchResult",
    "parse_managed_rules",
    "patch_rules",
    "read_target_text",
    "stable_rule_id",
]
