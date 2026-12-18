"""Founding-role history for ``R1`` Project Fold (profile facts, any person or company).

A founding role is a disputed class of profile fact: an explicit, typed denial ("I never
co-founded X.") must retire every earlier affirmation it clearly covers ("I co-founded X
in 2018.", "I was the co-founder of X.", "I co-founded the startup X Inc. as CTO.") and an
affirmation must never come back once such a denial is current, whichever order the two
were imported in. :func:`role_op` decides the Fold op of an identity candidate against the
active decisions of its compartment with the shared policy
(:func:`aitopsy.policy.identity.role_declaration` / :func:`~aitopsy.policy.identity.
role_relation`):

* a plain typed denial ``contradicts`` an affirmation it covers -> ``SUPERSEDE`` it (the
  remaining covered heads of a legacy board are retired by :func:`retire_more`); a denial
  retires a covered affirmation even when the affirmation is newer, because recency alone
  never grants a disputed role authority (an older denial imported late converges to the
  same state as the in-order import);
* an affirmation covered by a current denial is kept as reviewable history: a targetless
  ``NOOP`` with ``reason = stale_restatement`` when it is older than the denial (a late
  re-import), else ``reason = contested_role`` (a reversal needs review, never recency);
* an uncertain relation (a denial of another founding scope, a denial dated differently
  from an undated affirmation, a compound statement naming the organization) is a
  ``contested_role`` history op in either direction: nothing is retired, nothing new is
  promoted;
* an equivalent declaration of the same polarity is a ``NOOP`` into it (repeated evidence,
  across case, Unicode, apostrophes and wording) when it may join that record; another
  qualifier or scope of the same polarity is an update of the record of its compartment
  (``SUPERSEDE`` when newer, ``stale_restatement`` when older).

Organizations bind on the whole name: "X Health" and "X" are unrelated, a descriptor ("the
startup X"), a legal form ("X Inc.") or a parenthetical is not part of the name, and a
compound statement binds only through an exactly named, capitalized organization. Unknown
provenance relates only within one conversation. A candidate whose authorship is not typed
never retires nor joins a typed role record (``authority_hold``). Nothing here reads
person-specific data: deployment holds stay in :mod:`aitopsy.policy.identity` digests.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aitopsy.domain.artifact import FoldOpKind
from aitopsy.pipeline.fold_checks import (
    _id,
    authority_hold,
    cand_floor,
    kind_group,
    row_get,
)
from aitopsy.pipeline.fold_index import (
    DecMeta,
    FoldIndex,
    as_meta,
    compatible,
    lane_rank,
    norm_ts,
)
from aitopsy.pipeline.fold_semantics import signature
from aitopsy.policy.identity import (
    RoleClaim,
    direct_self_report,
    named_organizations,
    role_declaration,
    role_mentions,
    role_relation,
)
from aitopsy.policy.taint import is_unknown_compartment

CONTESTED_REASON = "contested_role"
STALE_REASON = "stale_restatement"
_COVERS = {"co": frozenset({"co"}), "sole": frozenset({"sole"}),
           "any": frozenset({"co", "sole"})}
_FOUNDING = frozenset({"co", "sole"})


def declaration(text: str) -> RoleClaim | None:
    """The plain role declaration of ``text``; a denial must also be a direct self-report."""
    claim = role_declaration(text)
    if claim is not None and claim.negative and not direct_self_report(text, text, text):
        return None
    return claim


def _mentions(text: str, subject: str) -> tuple[frozenset[str], bool] | None:
    """``(asserted founding scopes, denies a role)`` of a compound ``text`` naming ``subject``.

    ``None`` when ``text`` does not name exactly that organization, or mentions neither a
    founding role it asserts nor a role it denies (employment, or another venture verb such
    as "built its team", is a different relationship).
    """
    if subject not in named_organizations(text):
        return None
    asserted, denied = role_mentions(text)
    founding = asserted & _FOUNDING
    return (founding, denied) if founding or denied else None


def relate(claim: str, mine: RoleClaim | None, statement: str) -> str | None:
    """Relation of a candidate (``claim``/``mine``) to one active ``statement``.

    ``same``/``restate``/``contradicts``/``contested`` as :func:`role_relation`, where a
    compound statement on either side can only be ``contradicts`` (a clear, unqualified
    denial covering a founding role the compound asserts) or ``contested``.
    """
    theirs = declaration(statement)
    if mine is not None and theirs is not None:
        return role_relation(mine, theirs)
    if mine is not None:
        seen, plain = _mentions(statement, mine.subject), mine
    elif theirs is not None:
        seen, plain = _mentions(claim, theirs.subject), theirs
    else:
        return None
    if seen is None:
        return None
    asserted, denied = seen
    if plain.negative:
        if asserted & _COVERS[plain.scope] and not plain.qualifiers:
            return "contradicts"
        return "contested" if asserted else None
    return "contested" if denied else None


def same_compartment(meta: DecMeta | None, project: Any, conv: Any) -> bool:
    """Unknown provenance relates only within one conversation."""
    return not (is_unknown_compartment(project) and meta is not None and meta.convs
                and conv not in meta.convs)


def _older(mine: str | None, meta: DecMeta | None) -> bool:
    return bool(mine and meta is not None and meta.last_ts and mine < meta.last_ts)


def related_roles(cand: Any, index: FoldIndex, dec_meta: Mapping[str, Any]
                  ) -> list[tuple[Any, DecMeta | None, str]]:
    """``(entry, meta, relation)`` of every active decision a role candidate relates to.

    Most recent first; profile facts compare by organization, not by subject words.
    """
    claim = str(cand["claim"])
    mine = declaration(claim)
    if mine is None and not named_organizations(claim):
        return []
    project, conv = row_get(cand, "project_key"), row_get(cand, "conv_id")
    out: list[tuple[Any, DecMeta | None, str]] = []
    for entry in index.related(signature(claim), cue=True, everything=True):
        if len(entry.subs) > 1:
            continue  # a legacy multi-fact record is never a role declaration
        meta = as_meta(dec_meta.get(entry.did))
        if not same_compartment(meta, project, conv):
            continue
        rel = relate(claim, mine, entry.statement)
        if rel is not None:
            out.append((entry, meta, rel))
    return out


def role_op(cand: Any, index: FoldIndex, dec_meta: Mapping[str, Any],
            base: Mapping[str, Any]) -> dict[str, Any] | None:
    """The Fold op of an identity candidate with a role history, else ``None``.

    ``None`` leaves the candidate to the ordinary identity path (an exact repeat is a
    ``NOOP``, anything else an ``ADD_DECISION``).
    """
    related = related_roles(cand, index, dec_meta)
    if not related:
        return None
    claim = str(cand["claim"])
    mine = declaration(claim)
    stamp = norm_ts(row_get(cand, "ts"))
    new_id = _id("dr_", cand["candidate_id"])

    def history(reason: str) -> dict[str, Any]:
        return {**base, "kind": FoldOpKind.NOOP.value, "target_id": None, "reason": reason}

    for _entry, meta, rel in related:  # authority first: never retire nor join typed records
        hold = authority_hold(cand, meta)
        if hold is not None and rel != "contested":
            return history(hold)
    by_rel: dict[str, list[tuple[Any, DecMeta | None]]] = {}
    for entry, meta, rel in related:
        by_rel.setdefault(rel, []).append((entry, meta))
    negative = mine.negative if mine is not None else None
    if negative is True and "contradicts" in by_rel:
        entry, _meta = by_rel["contradicts"][0]
        return {**base, "kind": FoldOpKind.SUPERSEDE.value, "target_id": entry.did,
                "new_id": new_id}
    if negative is not True and "contradicts" in by_rel:
        # A current denial covers this affirmation: an older one is a late re-import, a
        # newer one a reversal that recency alone never makes current.
        older = any(_older(stamp, meta) for _entry, meta in by_rel["contradicts"])
        return history(STALE_REASON if older else CONTESTED_REASON)
    for entry, meta in by_rel.get("same", ()):
        if _joins(cand, meta):  # repeated evidence of a current declaration
            return {**base, "kind": FoldOpKind.NOOP.value, "target_id": entry.did}
    if "contested" in by_rel:
        return history(CONTESTED_REASON)
    if mine is None:
        return None
    # Another qualifier or scope of the same polarity updates the record of its own
    # compartment (kind group and bucket), exactly like an ordinary value update; an
    # equivalent declaration that may not join (another kind, a stricter lane) is its own.
    group, bucket = kind_group(row_get(cand, "kind")), row_get(cand, "bucket")
    project, conv = row_get(cand, "project_key"), row_get(cand, "conv_id")
    for entry, meta in by_rel.get("restate", ()):
        if not compatible(meta, group, bucket, project, conv):
            continue
        if _older(stamp, meta):
            return history(STALE_REASON)
        return {**base, "kind": FoldOpKind.SUPERSEDE.value, "target_id": entry.did,
                "new_id": new_id}
    return None


def _joins(cand: Any, meta: DecMeta | None) -> bool:
    """An equivalent declaration merges only into the same compartment and kind."""
    if meta is None:
        return False
    if (meta.kind_group, set(meta.buckets)) != (kind_group(row_get(cand, "kind")),
                                                 {row_get(cand, "bucket")}):
        return False
    # Stricter evidence never joins a more permissive record.
    return not (row_get(cand, "src_lane") is not None and meta.floor
                and lane_rank(cand_floor(cand)) > lane_rank(meta.floor))


def retire_more(cand: Any, op: Mapping[str, Any], index: FoldIndex,
                dec_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Further ``SUPERSEDE`` ops for every other affirmation a denial clearly covers.

    Only after ``op`` (the denial's own ``SUPERSEDE``) was applied: a legacy board can hold
    several heads of one role ("I co-founded X." and "I co-founded X in 2018."), and a
    denial must not leave any of them current. Each retirement gets its own record.
    """
    if op.get("kind") != FoldOpKind.SUPERSEDE.value or not op.get("new_id"):
        return []
    mine = declaration(str(cand["claim"]))
    if mine is None or not mine.negative:
        return []
    out: list[dict[str, Any]] = []
    for entry, meta, rel in related_roles(cand, index, dec_meta):
        if rel != "contradicts" or entry.did == op.get("new_id"):
            continue
        if authority_hold(cand, meta) is not None:
            continue
        out.append({"candidate_ids": [cand["candidate_id"]], "span_refs": [cand["span_ref"]],
                    "text": op.get("text"), "kind": FoldOpKind.SUPERSEDE.value,
                    "target_id": entry.did,
                    "new_id": _id("dr_", cand["candidate_id"], entry.did)})
    return out


__all__ = [
    "CONTESTED_REASON",
    "STALE_REASON",
    "declaration",
    "relate",
    "related_roles",
    "retire_more",
    "role_op",
    "same_compartment",
]
