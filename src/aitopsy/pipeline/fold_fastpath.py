"""Deterministic Fold decisions, context bounding, and partial-proposal salvage for R1.

:func:`deterministic_op` relates a candidate to the active decisions of its compartment
with :func:`~aitopsy.pipeline.fold_semantics.relation` before any similarity shortcut:

* ``SAME`` (no changed value, outcome or polarity; the same subject) -> ``NOOP`` into the
  most recent such decision whose floor lane is at least as strict as the candidate's
  (stricter evidence never joins a more permissive record: it gets its own decision);
* ``UPDATE`` ("timeout is 30s" vs "timeout is 60s", "always X" vs "never X") or an explicit
  replacement cue / correction naming the replaced subject -> ``SUPERSEDE``, unless the
  candidate is older than the target's latest evidence (a stale restatement is folded as a
  targetless, historical ``NOOP`` with ``reason = stale_restatement``) or only an assistant
  states it against a human-typed decision (``reason = unconfirmed_contradiction``), or the
  authorship of either side can no longer be classified (``reason = unclassified_authority``;
  see :func:`~aitopsy.pipeline.fold_checks.authority_hold`);
* anything else -> ``ADD_DECISION``. A substituted subject word ("pool timeout" vs
  "read timeout", another file) is a distinct fact, never a merge or a replacement.

A profile candidate with a founding-role history is decided by
:func:`~aitopsy.pipeline.fold_roles.role_op` (an explicit denial retires what it clearly
covers; an affirmation a current denial covers is history). A reported fix resolves only
the open mystery it is grounded on (:func:`~aitopsy.pipeline.fold_mysteries.
resolution_targets`: subject, chronology, scope and a unique best binding); a fix that
binds to none is still folded as a decision, never as a new mystery.

Legacy multi-bullet records are compared bullet by bullet; an update to one bullet rewrites
only that line, so the record's unrelated facts survive. Candidate lookups go through a
:class:`~aitopsy.pipeline.fold_index.FoldIndex` instead of scanning every decision.
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from aitopsy.domain.artifact import FoldOpKind
from aitopsy.pipeline.fold_checks import (
    UNCLASSIFIED_REASON,
    UNCONFIRMED_REASON,
    _id,
    authority_hold,
    cand_floor,
    candidate_statement,
    carries_record,
    check_op,
    enrich,
    kind_group,
    merged_authority,
    row_get,
    rows_meta,
)
from aitopsy.pipeline.fold_index import (
    DecMeta,
    FoldIndex,
    as_meta,
    compatible,
    identity_claim,
    lane_rank,
    norm_ts,
)
from aitopsy.pipeline.fold_mysteries import (
    OPEN_CUE,
    RESOLVE_CUE,
    is_resolution,
    opened,
    resolution_targets,
)
from aitopsy.pipeline.fold_roles import role_op, same_compartment
from aitopsy.pipeline.fold_semantics import (
    Relation,
    bullets,
    cue_grounded,
    relation,
    signature,
)
from aitopsy.pipeline.validators import claim_anchors, norm
from aitopsy.policy.injection import content_words
from aitopsy.policy.taint import is_unknown_compartment

SUPERSEDE_RE = re.compile(
    r"(?i)\b(instead of|no longer|switch(?:ed)? (?:to|from)|replac(?:e|ed|es|ing)\b|now use"
    r"|deprecat(?:e|ed)|migrat(?:e|ed) (?:to|from)|rather than|stop using|moved to)"
)
MYSTERY_RE = OPEN_CUE  # one definition, shared with the mystery binding
RESOLVE_RE = RESOLVE_CUE
VALUE_RE = re.compile(
    r"(?i)(?<![\w.])(?:v?\d+(?:\.\d+)*(?:[a-z%]{1,5})?|`[^`\n]{1,60}`|\"[^\"\n]{1,60}\")(?![\w.])"
)
SAME_SUBJECT = 0.5
SAME_SUBJECT_UNANCHORED = 0.75  # a value edit may replace the only shared anchor
CUE_SUBJECT = 0.5
STALE_REASON = "stale_restatement"


def polarity_flip(new: str, old: str) -> bool:
    """Same subject, opposite negation parity ("always X" vs "never X")."""
    a, b = signature(new), signature(old)
    return a.polarity != b.polarity and relation(a, b) is Relation.UPDATE


def value_change(new: str, old: str, *, threshold: float = SAME_SUBJECT) -> bool:
    """Same subject, a changed value literal (number, unit, version, quoted value)."""
    del threshold
    a, b = signature(new), signature(old)
    return a.values != b.values and relation(a, b) is Relation.UPDATE


def anchor_set(text: str, declared: Sequence[str] = ()) -> frozenset[str]:
    return _anchor_set(text, tuple(a for a in declared if isinstance(a, str)))


@functools.lru_cache(maxsize=65536)
def _anchor_set(text: str, declared: tuple[str, ...]) -> frozenset[str]:
    return frozenset(norm(a.strip("`")) for a in claim_anchors(text, declared))


def text_sig(text: str) -> tuple[frozenset[str], frozenset[str]]:
    return signature(text).anchors, content_words(text)


def jaccard_words(wa: frozenset[str], wb: frozenset[str]) -> float:
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def bound_state(
    cands: Sequence[Any],
    decisions: Sequence[Any],
    mysteries: Sequence[Any],
    *,
    max_dec: int = 40,
    max_mys: int = 20,
) -> tuple[list[Any], list[Any]]:
    """Bound active Fold context to top overlap + recent entries (O(1) prompt size)."""
    dec_list = list(decisions)
    mys_list = list(mysteries)
    if len(dec_list) <= max_dec and len(mys_list) <= max_mys:
        return dec_list, mys_list
    q_anc: set[str] = set()
    q_words: set[str] = set()
    for c in cands:
        raw_anc = row_get(c, "anchors_json")
        declared = json.loads(raw_anc) if isinstance(raw_anc, str) and raw_anc else ()
        q_anc.update(anchor_set(str(c["claim"]), declared))
        q_words.update(content_words(str(c["claim"])))
    dec_list = _rank_window(dec_list, "statement", q_anc, q_words, max_dec, recent_n=8)
    mys_list = _rank_window(mys_list, "question", q_anc, q_words, max_mys, recent_n=4)
    return dec_list, mys_list


def _rank_window(
    items: list[Any],
    field: str,
    q_anc: set[str],
    q_words: set[str],
    cap: int,
    *,
    recent_n: int,
) -> list[Any]:
    if len(items) <= cap:
        return items
    tail = min(recent_n, cap)
    keep_idx = set(range(len(items) - tail, len(items)))
    scored: list[tuple[int, int]] = []
    for idx, row in enumerate(items[:-tail]):
        anc, wrd = text_sig(str(row[field]))
        sc = 4 * len(q_anc & anc) + len(q_words & wrd)
        if sc > 0:
            scored.append((sc, idx))
    scored.sort(key=lambda kv: (-kv[0], -kv[1]))
    for _, idx in scored[: cap - tail]:
        keep_idx.add(idx)
    return [items[i] for i in sorted(keep_idx)]


def apply_in_memory(
    op: dict[str, Any],
    decisions: list[Any],
    mysteries: list[Any],
    dec_meta: dict[str, Any],
    *,
    index: FoldIndex | None = None,
    rows: Sequence[Any] = (),
) -> None:
    """Mirror ``apply_op`` state changes on in-memory decision/mystery lists (and index)."""
    kind = op.get("kind")
    if kind == "SUPERSEDE" and op.get("target_id"):
        decisions[:] = [d for d in decisions if d["decision_id"] != op["target_id"]]
        if index is not None:
            index.remove(op["target_id"])
    if kind in ("ADD_DECISION", "SUPERSEDE") and op.get("new_id"):
        decisions.append({"decision_id": op["new_id"], "statement": op["text"],
                          "span_refs_json": json.dumps(sorted(op.get("span_refs") or []))})
        base = rows_meta(rows) if rows else None
        meta = DecMeta(
            str(op.get("kind_group") or "synthesis"),
            frozenset(op.get("buckets") or ()),
            op.get("floor_lane") or (base.floor if base else None),
            base.convs if base else frozenset(),
            base.last_ts if base else None,
            base.human if base else None,
            base.drift if base else False,
        )
        if rows and carries_record(op, rows):
            # A line rewrite keeps the record's other facts, and so their authorship.
            meta = merged_authority(meta, as_meta(dec_meta.get(op.get("target_id"))))
        dec_meta[op["new_id"]] = meta
        if index is not None:
            index.add(op["new_id"], str(op["text"]), op.get("span_refs") or ())
    elif kind == "NOOP" and op.get("target_id"):
        if index is not None:
            index.merge_spans(op["target_id"], op.get("span_refs") or ())
        old = as_meta(dec_meta.get(op["target_id"])) if rows else None
        if old is not None:
            fresh = rows_meta(rows)
            stamps = [t for t in (old.last_ts, fresh.last_ts) if t]
            dec_meta[op["target_id"]] = merged_authority(old._replace(
                convs=old.convs | fresh.convs if old.convs else old.convs,
                last_ts=max(stamps) if stamps else None), fresh)
    elif kind == "OPEN_MYSTERY" and op.get("new_id"):
        mysteries.append({"mystery_id": op["new_id"], "question": op["text"],
                          **(opened(rows) if rows else {})})
    elif kind == "RESOLVE_MYSTERY" and op.get("target_id"):
        mysteries[:] = [m for m in mysteries if m["mystery_id"] != op["target_id"]]


def _track_sets(op: dict[str, Any], active: set[str], open_ids: set[str]) -> None:
    kind = op.get("kind")
    if kind == "SUPERSEDE" and op.get("target_id"):
        active.discard(op["target_id"])
    if kind in ("ADD_DECISION", "SUPERSEDE") and op.get("new_id"):
        active.add(op["new_id"])
    elif kind == "OPEN_MYSTERY" and op.get("new_id"):
        open_ids.add(op["new_id"])
    elif kind == "RESOLVE_MYSTERY" and op.get("target_id"):
        open_ids.discard(op["target_id"])


def _single_valid_op(
    op: Any,
    refs: dict[str, str],
    used: set[str],
    active: set[str],
    open_ids: set[str],
    remap: dict[str, str],
    by_id: Mapping[str, sqlite3.Row],
    decisions: Sequence[Any] = (),
    *,
    mysteries: Sequence[Any] = (),
    dec_meta: Mapping[str, Any] | None = None,
    index: FoldIndex | None = None,
) -> dict[str, Any] | None:
    statements = {d["decision_id"]: row_get(d, "statement") or "" for d in decisions}
    questions = {m["mystery_id"]: row_get(m, "question") or "" for m in mysteries}
    return check_op(op, refs=refs, by_id=by_id, active=active, open_ids=open_ids, remap=remap,
                    statements=statements, questions=questions, dec_meta=dec_meta, used=used,
                    index=index, mysteries=[m for m in mysteries if m["mystery_id"] in open_ids])


def salvage_proposal(
    ops: Any,
    cands: Sequence[sqlite3.Row],
    decisions: Sequence[Any],
    mysteries: Sequence[Any],
    *,
    by_id: Mapping[str, sqlite3.Row],
    dec_meta: Mapping[str, Any],
    det_op_fn: Callable[..., dict[str, Any]],
    index: FoldIndex | None = None,
) -> list[dict[str, Any]] | None:
    """Keep valid LLM ops and fill invalid/omitted gaps deterministically in chronological order."""
    if not isinstance(ops, list) or not ops:
        return None
    pos = {c["candidate_id"]: idx for idx, c in enumerate(cands)}
    refs = {c["candidate_id"]: c["span_ref"] for c in cands}
    decs, myss, meta = list(decisions), list(mysteries), dict(dec_meta)
    work = index.clone() if index is not None else FoldIndex(decs)
    active = {d["decision_id"] for d in decs}
    open_ids = {m["mystery_id"] for m in myss}
    remap: dict[str, str] = {}
    used: set[str] = set()
    out: list[dict[str, Any]] = []
    llm_kept = 0

    def _rows(op: dict[str, Any]) -> list[Any]:
        return [by_id[c] for c in op["candidate_ids"] if c in by_id]

    def _flush_before(limit_idx: int) -> None:
        for cand in cands[:limit_idx]:
            cid = cand["candidate_id"]
            if cid in used:
                continue
            det = enrich(det_op_fn(cand, decs, myss, dec_meta=meta, index=work), by_id)
            used.add(cid)
            _track_sets(det, active, open_ids)
            apply_in_memory(det, decs, myss, meta, index=work, rows=_rows(det))
            out.append(det)

    for raw in ops:
        norm_op = _single_valid_op(raw, refs, used, active, open_ids, remap, by_id, decs,
                                   mysteries=myss, dec_meta=meta, index=work)
        if norm_op is None:
            continue
        _flush_before(min(pos[c] for c in norm_op["candidate_ids"]))
        norm_op = _single_valid_op(raw, refs, used, active, open_ids, remap, by_id, decs,
                                   mysteries=myss, dec_meta=meta, index=work)
        if norm_op is None:
            continue
        enriched = enrich(norm_op, by_id)
        used.update(enriched["candidate_ids"])
        _track_sets(enriched, active, open_ids)
        apply_in_memory(enriched, decs, myss, meta, index=work, rows=_rows(enriched))
        out.append(enriched)
        llm_kept += 1
    if llm_kept == 0:
        return None
    _flush_before(len(cands))
    return out


def _rewrite(entry_statement: str, part: int, stmt: str) -> str:
    parts = bullets(entry_statement)
    if len(parts) <= 1:
        return stmt
    parts[part] = " ".join(stmt.split())
    return "\n".join(f"- {p}" for p in parts)


def deterministic_op(
    cand: sqlite3.Row | dict,
    decisions: Sequence[Any],
    mysteries: Sequence[Any],
    *,
    dec_meta: Mapping[str, Any] | None = None,
    index: FoldIndex | None = None,
) -> dict[str, Any]:
    """Decide one fold op for ``cand`` against the current project state."""
    claim = str(cand["claim"])
    stmt = candidate_statement(cand)
    base = {"candidate_ids": [cand["candidate_id"]], "span_refs": [cand["span_ref"]], "text": stmt}
    c_grp = kind_group(row_get(cand, "kind"))
    c_bucket = row_get(cand, "bucket")
    idx = index if index is not None else FoldIndex(decisions)
    metas = dec_meta or {}
    project, conv = row_get(cand, "project_key"), row_get(cand, "conv_id")
    if identity_claim(claim):
        held = role_op(cand, idx, metas, base)
        if held is not None:
            return held
        for entry in idx.related(signature(claim), cue=True, everything=True):
            meta = as_meta(metas.get(entry.did))
            if entry.statement == claim and meta is not None and (
                    meta.kind_group, set(meta.buckets)) == (c_grp, {c_bucket}) and (
                    same_compartment(meta, project, conv)):
                return {**base, "kind": FoldOpKind.NOOP.value, "target_id": entry.did}
        return {**base, "kind": FoldOpKind.ADD_DECISION.value,
                "new_id": _id("dr_", cand["candidate_id"])}
    if RESOLVE_RE.search(claim):
        targets = resolution_targets(cand, mysteries, unknown=is_unknown_compartment(project))
        if targets:
            return {**base, "kind": FoldOpKind.RESOLVE_MYSTERY.value, "target_id": targets[0]}
        if is_resolution(claim):
            # A grounded fix that closes no open problem is knowledge, not a new mystery.
            return decision_op(cand, decisions, dec_meta=dec_meta, index=idx)
    if MYSTERY_RE.search(claim):
        return {**base, "kind": FoldOpKind.OPEN_MYSTERY.value,
                "new_id": _id("my_", cand["candidate_id"])}
    return decision_op(cand, decisions, dec_meta=dec_meta, index=idx)


def _cand_anchors(cand: sqlite3.Row | dict) -> frozenset[str]:
    raw_anchors = row_get(cand, "anchors_json")
    try:
        declared = json.loads(raw_anchors) if isinstance(raw_anchors, str) and raw_anchors else []
    except ValueError:
        declared = []
    return anchor_set(str(cand["claim"]), declared if isinstance(declared, list) else [])


def decision_op(
    cand: sqlite3.Row | dict,
    decisions: Sequence[Any],
    *,
    dec_meta: Mapping[str, Any] | None = None,
    index: FoldIndex | None = None,
) -> dict[str, Any]:
    """``NOOP`` / ``SUPERSEDE`` / ``ADD_DECISION`` of ``cand`` against the active decisions.

    Also folds the knowledge of a candidate that resolved a mystery (its cause and fix stay
    retrievable as a decision of their own).
    """
    claim = str(cand["claim"])
    stmt = candidate_statement(cand)
    anchors = _cand_anchors(cand)
    base = {"candidate_ids": [cand["candidate_id"]], "span_refs": [cand["span_ref"]], "text": stmt}
    c_grp = kind_group(row_get(cand, "kind"))
    c_bucket = row_get(cand, "bucket")
    project = row_get(cand, "project_key")
    conv = row_get(cand, "conv_id")
    idx = index if index is not None else FoldIndex(decisions)
    metas = dec_meta or {}
    sig = signature(claim)
    cue = bool(SUPERSEDE_RE.search(claim) or row_get(cand, "correction"))
    floor = cand_floor(cand) if row_get(cand, "src_lane") is not None else None
    mine = norm_ts(row_get(cand, "ts"))
    for entry in idx.related(sig, cue=cue, cue_anchors=anchors):
        meta = as_meta(metas.get(entry.did))
        if entry.identity or not compatible(meta, c_grp, c_bucket, project, conv):
            continue
        for part, sub in enumerate(entry.subs):
            rel = relation(sig, sub)
            if rel is Relation.SAME:
                if meta is not None and meta.floor and floor and (
                        lane_rank(floor) > lane_rank(meta.floor)):
                    break  # stricter evidence never joins a more permissive record
                return {**base, "kind": FoldOpKind.NOOP.value, "target_id": entry.did}
            if rel is Relation.UPDATE or (cue and cue_grounded(claim, sig, sub, anchors)):
                hold = authority_hold(cand, meta)
                if hold is not None:
                    # An assistant-only contradiction never replaces (nor competes with) the
                    # operator's typed instruction, and unclassifiable authorship is never
                    # trusted over it: the candidate is kept as reviewable history.
                    return {**base, "kind": FoldOpKind.NOOP.value, "target_id": None,
                            "reason": hold}
                if meta is not None and meta.last_ts and mine and mine < meta.last_ts:
                    return {**base, "kind": FoldOpKind.NOOP.value, "target_id": None,
                            "reason": STALE_REASON}
                op = {**base, "kind": FoldOpKind.SUPERSEDE.value, "target_id": entry.did,
                      "new_id": _id("dr_", cand["candidate_id"])}
                if len(entry.subs) > 1:
                    op["text"] = _rewrite(entry.statement, part, stmt)
                    op["span_refs"] = sorted({*entry.spans, cand["span_ref"]})
                    if meta is not None and meta.floor:
                        op["floor_hint"] = meta.floor
                return op
    return {**base, "kind": FoldOpKind.ADD_DECISION.value,
            "new_id": _id("dr_", cand["candidate_id"])}


__all__ = [
    "CUE_SUBJECT",
    "MYSTERY_RE",
    "RESOLVE_RE",
    "STALE_REASON",
    "SUPERSEDE_RE",
    "UNCLASSIFIED_REASON",
    "UNCONFIRMED_REASON",
    "VALUE_RE",
    "anchor_set",
    "apply_in_memory",
    "bound_state",
    "decision_op",
    "deterministic_op",
    "jaccard_words",
    "polarity_flip",
    "salvage_proposal",
    "text_sig",
    "value_change",
]
