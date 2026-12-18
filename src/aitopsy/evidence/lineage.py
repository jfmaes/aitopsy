"""Three-tier identity collapse: ``Occurrence -> CanonicalEvent -> Episode``.

* Message level (:mod:`.lineage_turns`): observations from T3 ``orchestration_events``,
  Claude Code / Codex / OpenCode session stores, and browser exports are joined inside
  the session key planned by :mod:`.lineage_links` (explicit ``wrapper`` links, trusted
  shared provider-session / delegation ids) only when they are *proven* copies of one
  turn: same author class, visibility, case-sensitive text up to formatting, command and
  a non-conflicting typed status. Explicitly wrapped sessions also fold a provably
  harmless wrapper drift (formatting, a uniform decoration, a shorter mirror) onto the
  native turn. Every source ``Occurrence`` stays back-linked; exactly one
  ``CanonicalEvent`` exists per proven physical turn.
* Conversation level (fallback, compartment-scoped, :mod:`.lineage_proof`): only a
  *proven* copy leaves the denominator -- an identical turn sequence becomes
  ``EXCLUDED_DUPLICATE_LINEAGE``, a strict prefix re-snapshot
  ``EXCLUDED_DUPLICATE_PREFIX``. Similarity is never a proof: forks, interior edits,
  changed roles, trust, case or tool outcomes stay; a fork records its copied prefix
  (``fork`` edge + :class:`PrefixOverlap`) instead of being dropped.
* Thread level: ``/tmp`` or delegated subagent worker threads fold into their
  parent unless they hold unresolved work or a failure->fix chain.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent
from aitopsy.evidence.lineage_proof import (
    STORE_PRECEDENCE,
    ConversationSummary,
    DuplicateDisposition,
    LineageProof,
    PrefixOverlap,
    detect_duplicate_conversations,
    prove_duplicates,
    turn_fingerprint,
)
from aitopsy.evidence.lineage_turns import (
    Edge,
    LineageResult,
    ObservedTurn,
    author_bucket,
    collapse_occurrences,
    copy_text,
    norm_text,
    obs_bucket,
    text_key,
)

SHINGLE_K = 3
_TEMP_DIR_RE = re.compile(r"(?i)(?:^|[/\\])(?:tmp|temp|var[/\\]folders)(?:[/\\]|$)")


# -- conversation-level duplicate dispositions ---------------------------------------
# Proofs live in :mod:`.lineage_proof` (re-exported here). Shingle similarity below is
# kept only as an advisory measure: it never excludes a conversation.


def shingles(hashes: Sequence[str], k: int = SHINGLE_K) -> frozenset[tuple[str, ...]]:
    if len(hashes) < k:
        return frozenset({tuple(hashes)}) if hashes else frozenset()
    return frozenset(tuple(hashes[i : i + k]) for i in range(len(hashes) - k + 1))


def shingle_similarity(a: Sequence[str], b: Sequence[str], k: int = SHINGLE_K) -> float:
    """Advisory containment of the shorter conversation's shingles (never a proof)."""
    sa, sb = shingles(a, k), shingles(b, k)
    if not sa or not sb:
        return 0.0
    small, large = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    return len(small & large) / len(small)


def shared_prefix_turns(a: Sequence[str], b: Sequence[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def prefix_segment_exclusions(
    fork: Sequence[str], parent: Sequence[str], segment_turns: int = 50
) -> list[int]:
    """Segment indices of ``fork`` lying wholly inside its shared prefix with ``parent``."""
    shared = shared_prefix_turns(fork, parent)
    return [
        idx
        for idx, start in enumerate(range(0, len(fork), segment_turns))
        if min(start + segment_turns, len(fork)) <= shared
    ]


def lineage_edges(dispositions: dict[str, DuplicateDisposition]) -> list[Edge]:
    kinds = {
        LedgerState.EXCLUDED_DUPLICATE_PREFIX: "prefix_of",
        LedgerState.EXCLUDED_DUPLICATE_LINEAGE: "lineage",
    }
    return [Edge(d.conv_id, d.lineage_of, kinds[d.state]) for d in dispositions.values()]


def overlap_edges(overlaps: dict[str, PrefixOverlap]) -> list[Edge]:
    """``fork`` edges from a kept conversation to the owner of its copied prefix."""
    return [Edge(cid, o.of, "fork") for cid, o in sorted(overlaps.items()) if cid != o.of]


# -- subagent thread folding ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThreadInfo:
    thread_id: str
    parent_thread_id: str | None
    cwd: str | None = None
    has_unresolved: bool = False
    has_failure_fix_chain: bool = False


def is_temp_worker(thread: ThreadInfo) -> bool:
    return bool(thread.cwd and _TEMP_DIR_RE.search(thread.cwd))


def fold_subagent_threads(threads: Sequence[ThreadInfo]) -> dict[str, str]:
    """``{child_thread_id: root_parent_thread_id}`` for threads folded into a parent."""
    by_id = {t.thread_id: t for t in threads}
    folded: dict[str, str] = {}
    for t in threads:
        if not t.parent_thread_id or t.parent_thread_id not in by_id:
            continue
        if t.has_unresolved or t.has_failure_fix_chain or not is_temp_worker(t):
            continue
        root, seen = t.parent_thread_id, {t.thread_id}
        while root in folded and root not in seen:
            seen.add(root)
            root = folded[root]
        folded[t.thread_id] = root
    # Re-resolve chains whose parents were folded later in iteration order.
    for child, parent in list(folded.items()):
        seen = {child}
        while parent in folded and parent not in seen:
            seen.add(parent)
            parent = folded[parent]
        folded[child] = parent
    return folded


def has_failure_fix_chain(events: Sequence[CanonicalEvent], err_sigs: Sequence[str | None]) -> bool:
    """A failing tool result later followed by a clean tool result."""
    failed = False
    for event, sig in zip(events, err_sigs, strict=True):
        if event.author is not AuthorKind.TOOL_RESULT:
            continue
        if sig:
            failed = True
        elif failed:
            return True
    return False


__all__ = [
    "STORE_PRECEDENCE",
    "ConversationSummary",
    "DuplicateDisposition",
    "Edge",
    "LineageProof",
    "LineageResult",
    "ObservedTurn",
    "PrefixOverlap",
    "ThreadInfo",
    "author_bucket",
    "collapse_occurrences",
    "copy_text",
    "detect_duplicate_conversations",
    "fold_subagent_threads",
    "has_failure_fix_chain",
    "is_temp_worker",
    "lineage_edges",
    "norm_text",
    "obs_bucket",
    "overlap_edges",
    "prefix_segment_exclusions",
    "prove_duplicates",
    "shared_prefix_turns",
    "shingle_similarity",
    "shingles",
    "text_key",
    "turn_fingerprint",
]
