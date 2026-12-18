"""Proof-based conversation duplicates: exact equivalence, strict prefixes, shared forks.

A whole conversation leaves the extraction denominator only on *proof*. Every turn is
compared by :func:`turn_fingerprint` -- author kind (never a coarse role bucket), message
kind, case-sensitive text (only line endings and outer whitespace are normalized), the
real command bound to a tool call and the material outcome metadata (``exit_code`` with
an explicit ``0`` distinct from absent, ``is_error``, ``truncated``, ``hidden`` and the
bounded ``tool_status`` category). Within one *dedup class* (same compartment, same
privacy lane, same trust):

* an identical turn sequence -> ``EXCLUDED_DUPLICATE_LINEAGE`` of one deterministic keeper;
* a strict prefix of a longer kept sequence -> ``EXCLUDED_DUPLICATE_PREFIX`` of it.

A trusted local conversation of unknown provenance may additionally be proven a copy of a
trusted *named* session (the named copy keeps the evidence; never the reverse). Nothing
else is ever excluded: similarity (shingles, proximity, thresholds) is never a proof, so a
fork, a one-turn interior change, a changed role, trust, lane, negation, code case or tool
outcome always keeps its own conversation.

A kept conversation that opens with a run of turns proven equivalent to a better-ranked
kept conversation records a :class:`PrefixOverlap` (plus a ``fork`` edge): its unique
remainder stays available while consumers can tell the copied prefix is not independent
support (:meth:`PrefixOverlap.segments` lists the segments wholly inside the copy).

All comparisons are hash-indexed: ``O(total turns)`` digests plus an ``O(log n)`` search
per conversation -- never pairwise.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from aitopsy.domain.coverage import LedgerState
from aitopsy.evidence.lineage_links import is_unknown, is_untrusted_store
from aitopsy.evidence.status import tool_status_category

# Lower number = preferred primary copy (richest transport metadata first).
STORE_PRECEDENCE = {
    **dict.fromkeys(("claude_code", "codex", "opencode"), 0),
    **dict.fromkeys(("cursor", "cowork", "antigravity", "vscode_chat", "gemini_cli", "aider"), 1),
    **dict.fromkeys(("t3", "t3_code"), 2),
    **dict.fromkeys(("chatgpt_export", "claude_export", "grok_export", "gemini_export",
                     "perplexity_export"), 3),
    "generic_export": 4,
}
# Outcome/visibility testimony that makes two otherwise equal turns different evidence.
MATERIAL_META_KEYS = ("exit_code", "is_error", "truncated", "hidden", "tool_status")
_FLAG_KEYS = ("is_error", "truncated", "hidden")
REASON_IDENTICAL = "identical turns"
REASON_PREFIX = "strict prefix re-snapshot"
REASON_FORK = "shared prefix"


def exact_text(text: str) -> str:
    """Case- and interior-whitespace-preserving text (line endings, outer blanks only)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def material_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Typed outcome metadata that participates in equivalence (``0`` is not absent)."""
    if not meta:
        return {}
    out: dict[str, Any] = {}
    code = meta.get("exit_code")
    if isinstance(code, int) and not isinstance(code, bool):
        out["exit_code"] = code
    for key in _FLAG_KEYS:
        value = meta.get(key)
        if isinstance(value, bool):
            out[key] = value
    category = tool_status_category(meta.get("tool_status"))
    if category is not None:
        out["tool_status"] = category
    return out


def _observation_time(stamp: str) -> str:
    """Keep distinct occurrences apart and normalize equivalent timestamp encodings."""
    try:
        at = datetime.fromisoformat(stamp)
        if at.tzinfo is not None:
            at = at.astimezone(UTC)
        return at.isoformat()
    except (ValueError, OverflowError):
        return stamp


def turn_fingerprint(
    author: Any, kind: Any, text: str, meta: Mapping[str, Any] | None = None,
    *, observed_at: str | None = None,
) -> str:
    """Strict identity of one canonical turn for duplicate proofs (see module doc)."""
    author_v = getattr(author, "value", author)
    kind_v = getattr(kind, "value", kind)
    parts = [str(author_v), str(kind_v), exact_text(text),
             json.dumps(material_meta(meta), sort_keys=True, separators=(",", ":"))]
    if isinstance(observed_at, str) and observed_at:
        parts.append("time:" + _observation_time(observed_at))
    command = (meta or {}).get("command")
    if isinstance(command, str) and command:
        parts.append("cmd:" + command)  # another command is another tool use
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def prefix_digests(turn_hashes: Sequence[str]) -> list[str]:
    """Chained digests: element ``i`` identifies the first ``i + 1`` turns exactly."""
    out: list[str] = []
    state = b"aitopsy.lineage.v2"
    for turn in turn_hashes:
        state = hashlib.sha256(state + b"\x00" + turn.encode("utf-8")).digest()
        out.append(state.hex()[:40])
    return out


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    conv_id: str
    store_kind: str
    turn_hashes: tuple[str, ...]  # :func:`turn_fingerprint` per canonical turn, in order
    native_id: str | None = None
    is_export: bool = False
    snapshot_rank: int = 0  # higher = newer snapshot of the same export
    compartment: str | None = None  # TaintLabel.compartment of the canonical session
    trusted: bool | None = None  # None: trusted unless an export store
    lane: str | None = None  # privacy lane of the canonical session

    @property
    def is_trusted(self) -> bool:
        if self.trusted is not None:
            return self.trusted
        return not (self.is_export or is_untrusted_store(self.store_kind))


@dataclass(frozen=True, slots=True)
class DuplicateDisposition:
    conv_id: str
    state: LedgerState
    lineage_of: str
    reason: str


@dataclass(frozen=True, slots=True)
class PrefixOverlap:
    """A kept conversation whose first ``shared_turns`` turns equal ``of``'s first turns."""

    of: str
    shared_turns: int
    reason: str = REASON_FORK

    def segments(self, segment_turns: int) -> tuple[int, ...]:
        """Segment indices lying wholly inside the shared (copied) prefix."""
        size = max(1, int(segment_turns))
        return tuple(range(self.shared_turns // size))

    def to_meta(self) -> dict[str, Any]:
        return {"of": self.of, "shared_turns": self.shared_turns, "reason": self.reason}

    @classmethod
    def from_meta(cls, raw: Any) -> PrefixOverlap | None:
        if not isinstance(raw, Mapping):
            return None
        of, shared = raw.get("of"), raw.get("shared_turns")
        if not isinstance(of, str) or not of or isinstance(shared, bool):
            return None
        if not isinstance(shared, int) or shared < 1:
            return None
        return cls(of, shared, str(raw.get("reason") or REASON_FORK))


@dataclass(slots=True)
class LineageProof:
    duplicates: dict[str, DuplicateDisposition] = field(default_factory=dict)
    overlaps: dict[str, PrefixOverlap] = field(default_factory=dict)


def keeper_rank(c: ConversationSummary) -> tuple[int, int, int, str]:
    return (
        STORE_PRECEDENCE.get(c.store_kind, 2),
        -len(c.turn_hashes),
        -c.snapshot_rank,
        c.conv_id,
    )


def _class(c: ConversationSummary) -> tuple[str | None, str | None, bool]:
    return (c.compartment, c.lane, c.is_trusted)


def _adoptable(c: ConversationSummary) -> bool:
    """Trusted unknown provenance may be proven a copy of a trusted named session."""
    return c.is_trusted and is_unknown(c.compartment)


def _named_trusted(c: ConversationSummary) -> bool:
    return c.is_trusted and not is_unknown(c.compartment)


def prove_duplicates(convs: Sequence[ConversationSummary]) -> LineageProof:
    """Exact/prefix duplicate dispositions and fork overlaps (keepers are absent)."""
    # Named sessions are indexed before adoptable unknown copies so a copy without
    # provenance can never become the keeper that swallows a named session.
    ordered = sorted(convs, key=lambda c: (_adoptable(c), keeper_rank(c)))
    chains = {c.conv_id: prefix_digests(c.turn_hashes) for c in ordered if c.turn_hashes}
    proof = LineageProof()
    exact: dict[tuple[Any, ...], ConversationSummary] = {}
    named: dict[tuple[str | None, str], ConversationSummary] = {}
    kept: list[ConversationSummary] = []
    for c in ordered:
        chain = chains.get(c.conv_id)
        if not chain:
            continue  # empty chats are never duplicates of anything
        key = (_class(c), chain[-1])
        keep = exact.get(key) or (named.get((c.lane, chain[-1])) if _adoptable(c) else None)
        if keep is not None:
            proof.duplicates[c.conv_id] = DuplicateDisposition(
                c.conv_id, LedgerState.EXCLUDED_DUPLICATE_LINEAGE, keep.conv_id, REASON_IDENTICAL
            )
            continue
        exact[key] = c
        if _named_trusted(c):
            named.setdefault((c.lane, chain[-1]), c)
        kept.append(c)
    # Strict prefixes: index every *proper* prefix of every kept sequence once.
    container: dict[tuple[Any, ...], ConversationSummary] = {}
    named_container: dict[tuple[str | None, str], ConversationSummary] = {}
    for c in kept:
        cls, trusted_named = _class(c), _named_trusted(c)
        for digest in chains[c.conv_id][:-1]:
            container.setdefault((cls, digest), c)
            if trusted_named:
                named_container.setdefault((c.lane, digest), c)
    survivors: list[ConversationSummary] = []
    prefix_of: dict[str, str] = {}
    for c in kept:
        full = chains[c.conv_id][-1]
        owner = container.get((_class(c), full))
        if owner is None and _adoptable(c):
            owner = named_container.get((c.lane, full))
        if owner is None:
            survivors.append(c)
        else:
            prefix_of[c.conv_id] = owner.conv_id
    for cid, owner_id in prefix_of.items():
        while owner_id in prefix_of:  # A < B < C: point at the longest surviving container
            owner_id = prefix_of[owner_id]
        proof.duplicates[cid] = DuplicateDisposition(
            cid, LedgerState.EXCLUDED_DUPLICATE_PREFIX, owner_id, REASON_PREFIX
        )
    for cid, dup in list(proof.duplicates.items()):
        if dup.state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE and dup.lineage_of in prefix_of:
            proof.duplicates[cid] = DuplicateDisposition(
                cid, LedgerState.EXCLUDED_DUPLICATE_PREFIX,
                proof.duplicates[dup.lineage_of].lineage_of, REASON_PREFIX,
            )
    proof.overlaps = _fork_overlaps(survivors, chains)
    return proof


def _fork_overlaps(
    survivors: Sequence[ConversationSummary], chains: Mapping[str, list[str]]
) -> dict[str, PrefixOverlap]:
    """Longest leading run each kept chat shares with a better-ranked kept chat."""
    best: dict[tuple[Any, ...], str] = {}
    for c in survivors:  # rank order: the first registrant of a prefix owns it
        cls = _class(c)
        for digest in chains[c.conv_id]:
            best.setdefault((cls, digest), c.conv_id)
    out: dict[str, PrefixOverlap] = {}
    for c in survivors:
        cls, chain = _class(c), chains[c.conv_id]

        def owner(length: int, cls: Any = cls, chain: list[str] = chain) -> str:
            return best[(cls, chain[length - 1])]

        lo, hi = 0, len(chain)
        while lo < hi:  # "a better-ranked chat shares the first L turns" is monotone in L
            mid = (lo + hi + 1) // 2
            if owner(mid) != c.conv_id:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            out[c.conv_id] = PrefixOverlap(owner(lo), lo)
    return out


def detect_duplicate_conversations(
    convs: Sequence[ConversationSummary],
) -> dict[str, DuplicateDisposition]:
    """Map *proven* duplicate conv ids to their exclusion state; keepers are absent."""
    return prove_duplicates(convs).duplicates


__all__ = [
    "MATERIAL_META_KEYS",
    "STORE_PRECEDENCE",
    "ConversationSummary",
    "DuplicateDisposition",
    "LineageProof",
    "PrefixOverlap",
    "detect_duplicate_conversations",
    "exact_text",
    "keeper_rank",
    "material_meta",
    "prefix_digests",
    "prove_duplicates",
    "turn_fingerprint",
]
