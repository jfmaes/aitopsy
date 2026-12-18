"""Proof for adapter alias hints: an unverified id is never proof of redundancy.

Some adapters know that one native conversation is a lower-precedence *alias* of another
(an Antigravity ``conversations/<id>.db`` trajectory next to a brain transcript with the
same id) and emit a ``superseded_by`` hint. The hint only nominates a candidate pair; the
alias leaves the denominator only when its visible human/assistant prose is *proven* to
add nothing:

* equal prose sequences -> ``EXCLUDED_DUPLICATE_LINEAGE`` of the target;
* the alias prose is a strict prefix of the target's -> ``EXCLUDED_DUPLICATE_PREFIX``.

Prose is compared per turn on (human / assistant, exact case-sensitive text). Human trust
labels are not compared: an alias decoded without a schema cannot attest typed authorship,
and skipping it never upgrades anything. Reasoning, metadata, system and tool rows are not
compared because they are never quotable evidence. The pair must share a privacy lane and
a compatible scope: the same compartment, or an alias of unknown provenance next to a
named target. A named alias is never excluded in favour of another compartment.

Anything else keeps the alias: a malformed, empty or missing target, a later correction
only the alias holds, or diverging prose. The kept alias records the unverified relation
(``alias`` metadata) and, when its leading prose is a proven copy of the target's, a
:class:`~aitopsy.evidence.lineage_proof.PrefixOverlap` so the copied prefix is not counted
as independent support. The alias is never re-homed into the target's workspace.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, MessageKind
from aitopsy.evidence.lineage_links import is_unknown
from aitopsy.evidence.lineage_proof import DuplicateDisposition, PrefixOverlap, turn_fingerprint
from aitopsy.policy.taint import TaintLabel

REASON_ALIAS_COPY = "verified alias copy"
REASON_ALIAS_PREFIX = "verified alias prefix"
REASON_ALIAS_SHARED = "alias prose copy (unverified id)"
_PROSE_KINDS = frozenset({MessageKind.TEXT, MessageKind.CODE, MessageKind.DIFF})


@dataclass(frozen=True, slots=True)
class AliasHint:
    alias: str  # canonical session id of the hinted alias
    target: str  # canonical session id (or raw id when absent) of the hinted target


@dataclass(slots=True)
class AliasVerdicts:
    duplicates: dict[str, DuplicateDisposition] = field(default_factory=dict)
    overlaps: dict[str, PrefixOverlap] = field(default_factory=dict)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)


def prose(events: Sequence[CanonicalEvent]) -> list[tuple[int, str]]:
    """``(turn index, fingerprint)`` of every visible human / assistant prose turn."""
    out: list[tuple[int, str]] = []
    for event in events:
        if event.kind not in _PROSE_KINDS:
            continue
        if event.author.is_human:
            who = "human"
        elif event.author is AuthorKind.ASSISTANT:
            who = "assistant"
        else:
            continue
        out.append((event.turn_index, turn_fingerprint(who, "prose", event.text)))
    return out


def _scope_ok(alias: TaintLabel, target: TaintLabel) -> bool:
    if alias.lane is not target.lane:
        return False
    a, t = alias.project_id, target.project_id
    return a == t or (is_unknown(a) and not is_unknown(t))


def prove_aliases(
    hints: Sequence[AliasHint],
    convs: Mapping[str, tuple[Sequence[CanonicalEvent], TaintLabel]],
    duplicates: Mapping[str, DuplicateDisposition],
) -> AliasVerdicts:
    """Verdicts for hinted aliases not already proven duplicates of something else."""
    out = AliasVerdicts()
    for hint in sorted(set(hints), key=lambda h: (h.alias, h.target)):
        if hint.alias == hint.target or hint.alias in duplicates or hint.alias in out.records:
            continue
        record: dict[str, Any] = {"of": hint.target, "verified": False}
        out.records[hint.alias] = record
        target = hint.target
        if target in duplicates:  # point at the copy that keeps the evidence
            target = duplicates[target].lineage_of
        record["of"] = target
        if hint.alias not in convs or target not in convs:
            record["relation"] = "target_unavailable"
            continue
        (a_events, a_label), (t_events, t_label) = convs[hint.alias], convs[target]
        if not _scope_ok(a_label, t_label):
            record["relation"] = "incompatible_scope"
            continue
        mine, theirs = prose(a_events), prose(t_events)
        a_fp, t_fp = [fp for _i, fp in mine], [fp for _i, fp in theirs]
        if a_fp and a_fp == t_fp:
            state, reason, relation = (LedgerState.EXCLUDED_DUPLICATE_LINEAGE,
                                       REASON_ALIAS_COPY, "copy")
        elif a_fp and len(a_fp) < len(t_fp) and t_fp[: len(a_fp)] == a_fp:
            state, reason, relation = (LedgerState.EXCLUDED_DUPLICATE_PREFIX,
                                       REASON_ALIAS_PREFIX, "prefix")
        else:
            shared = 0
            for x, y in zip(a_fp, t_fp, strict=False):
                if x != y:
                    break
                shared += 1
            record["relation"] = (
                "extends" if t_fp and a_fp[: len(t_fp)] == t_fp else
                "diverges" if shared else "unrelated")
            record["shared_prose_turns"] = shared
            if shared:
                out.overlaps[hint.alias] = PrefixOverlap(
                    target, mine[shared - 1][0] + 1, REASON_ALIAS_SHARED)
            continue
        record.update(verified=True, relation=relation)
        out.duplicates[hint.alias] = DuplicateDisposition(hint.alias, state, target, reason)
    return out


__all__ = [
    "REASON_ALIAS_COPY",
    "REASON_ALIAS_PREFIX",
    "REASON_ALIAS_SHARED",
    "AliasHint",
    "AliasVerdicts",
    "prose",
    "prove_aliases",
]
