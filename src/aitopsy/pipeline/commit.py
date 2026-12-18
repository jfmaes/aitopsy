"""Atomic commit of one validated ``map.v1`` submission (ledger, candidates, episodes).

Everything happens under one ``BEGIN IMMEDIATE`` guarded by the live lease token, so
a superseded worker can never commit. A ``map_tail`` reslice answering ``NO_SIGNAL``
never downgrades a unit whose head pass already minted signal candidates: the unit
stays ``MAPPED_SIGNAL``. The same transaction writes the unit receipts, the pruned
candidates and the per-turn omissions (:mod:`aitopsy.pipeline.map_receipts`), so the
ledger, the candidates and the account of what was dropped commit or roll back together.

Given the suppression stamp the submission was validated under (``withdrawal_stamp``),
the transaction first re-reads it under the writer lock: evidence withdrawn in between
aborts the commit (:class:`~aitopsy.pipeline.withdrawal.WithdrawalChanged`, retryable)
so the caller re-renders and re-validates instead of saving words withdrawn meanwhile.

Two versions of one claim (same run, cited span and claim, hence the same established
candidate id) are consolidated, never silently dropped: within one submission, and
against the row an earlier pack of the same run (a head pass, a tail reslice) already
committed. The result does not depend on row order: the bucket with the strictest
configured floor (``bucket_floors``; the built-in floors when the caller passes none),
the strictest explicit ``recommended_lane``, the least promoted kind, the union of the
anchors and one deterministic choice of each optional text field (an earlier pack's text
is kept). A committed row's classification is only ever tightened, never loosened. A
single version is stored exactly as before. The reply lists each consolidation
(``consolidated``: unit, candidate id,
version count and the fields that disagreed -- ids and field names only), while the unit
receipt still counts every accepted classification the worker submitted.

A candidate the validator pruned leaves no row and no text, but the restriction it
requested for the evidence it located (``UnitDecision.protections``: an explicit lane or
its bucket's floor under the same floors) raises the ``recommended_lane`` of every
surviving candidate of the unit citing overlapping characters; disjoint excerpts of the
same turn are untouched. The same transaction records that restriction, text-free, in
``evidence_restrictions`` (verified span, run/conversation/segment/project scope, explicit
lane, bucket and that bucket's floor under the same floors), so notes of other runs citing
those characters are restricted too (:mod:`aitopsy.pipeline.classification`).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import epoch_now, immediate, utc_now_iso
from aitopsy.board.ledger import transition_segment
from aitopsy.config import DEFAULT_BUCKET_FLOORS
from aitopsy.domain.artifact import MAX_VERBATIM_CHARS
from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState, WorkUnit
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import LeaseError
from aitopsy.pipeline import map_receipts, withdrawal
from aitopsy.pipeline.classification import overlaps
from aitopsy.pipeline.delivery import KIND_MAP, KIND_PRECEDENCE
from aitopsy.pipeline.pack_builder import TAIL_KIND, requeue_tail
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validator_episodes import WITHHELD_INTENT
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import lane_of

if TYPE_CHECKING:
    from aitopsy.pipeline.validators import UnitDecision, Validation

_TEXT_FIELDS = ("rationale", "task_class", "correction", "sensitivity_reason")
_COLUMNS = ("kind", "recommended_lane", "bucket", "anchors_json", *_TEXT_FIELDS)


def _event_ts(conn: sqlite3.Connection, conv_id: str, turn: int) -> str | None:
    row = conn.execute(
        "SELECT ts FROM events WHERE conv_id = ? AND turn_index = ?", (conv_id, turn)
    ).fetchone()
    return row[0] if row else None


def _has_signal(conn: sqlite3.Connection, run_id: str, view: UnitView) -> bool:
    return conn.execute(
        "SELECT 1 FROM candidates WHERE run_id = ? AND conv_id = ? AND segment_idx = ? LIMIT 1",
        (run_id, view.conv_id, view.segment_idx),
    ).fetchone() is not None


def _kind_rank(kind: Any) -> int:
    mapped = KIND_MAP.get(str(kind), str(kind))
    return KIND_PRECEDENCE.index(mapped) if mapped in KIND_PRECEDENCE else len(KIND_PRECEDENCE)


def _bucket_rank(bucket: Any, floors: Mapping[str, str]) -> int:
    floor = floors.get(str(bucket)) if bucket else None
    return lane_of(floor).rank if floor else -1


def _version(cand: Any) -> dict[str, Any]:
    """The storable classification of one minted candidate (sanitized like the row)."""
    return {
        "kind": cand.kind, "recommended_lane": cand.recommended_lane, "bucket": cand.bucket,
        "anchors": list(cand.anchors), "task_class": cand.task_class,
        "correction": cand.correction,
        "sensitivity_reason": (sanitize(cand.sensitivity_reason).text[:240]
                               if cand.sensitivity_reason else None),
        "rationale": sanitize(cand.rationale).text[:400] if cand.rationale else None,
    }


def _row_version(row: Any) -> dict[str, Any]:
    try:
        anchors = json.loads(row["anchors_json"] or "[]")
    except (TypeError, ValueError):
        anchors = []
    return {"kind": row["kind"], "recommended_lane": row["recommended_lane"],
            "bucket": row["bucket"],
            "anchors": [a for a in anchors if isinstance(a, str)] if isinstance(anchors, list)
            else [], **{k: row[k] for k in _TEXT_FIELDS}}


def consolidate(versions: Sequence[Mapping[str, Any]], floors: Mapping[str, str]
                ) -> tuple[dict[str, Any], list[str]]:
    """One classification for several versions of the same claim, independent of order.

    Returns ``(merged, conflicts)``: the strictest configured bucket floor (then the
    name), the strictest explicit recommended lane, the least promoted kind, the union
    of anchors and, per optional text field, the first distinct value in sorted order;
    ``conflicts`` names every field the versions disagreed on.
    """
    canon = sorted(versions, key=lambda v: json.dumps(v, sort_keys=True, default=str))
    conflicts = sorted(k for k in ("kind", "recommended_lane", "bucket", *_TEXT_FIELDS)
                       if len({json.dumps(v.get(k)) for v in canon}) > 1)
    if len({json.dumps(sorted(v.get("anchors") or [])) for v in canon}) > 1:
        conflicts.append("anchors")
    buckets = sorted({str(v["bucket"]) for v in canon if v.get("bucket")},
                     key=lambda b: (-_bucket_rank(b, floors), b))
    lanes = [lane_of(v["recommended_lane"]) for v in canon if v.get("recommended_lane")]
    kinds = sorted({str(v["kind"]) for v in canon if v.get("kind")},
                   key=lambda k: (_kind_rank(k), k))
    merged: dict[str, Any] = {
        "kind": kinds[0] if kinds else canon[0].get("kind"),
        "recommended_lane": max(lanes, key=lambda lane: lane.rank).value if lanes else None,
        "bucket": buckets[0] if buckets else None,
        "anchors": list(dict.fromkeys(a for v in canon for a in v.get("anchors") or [])),
    }
    for key in _TEXT_FIELDS:
        values = sorted({str(v[key]) for v in canon if v.get(key)})
        merged[key] = values[0] if values else None
    return merged, sorted(set(conflicts))


def _protected(cand: Any, protections: Sequence[tuple[SpanRef, str | None, str | None]],
               floors: Mapping[str, str]) -> Any:
    """``cand`` with the strictest restriction a pruned sibling placed on its evidence.

    Only overlapping characters count; the lane is raised, never lowered, and the kind
    and bucket are never borrowed.
    """
    votes = [lane_of(value) for span, lane, bucket in protections
             if overlaps(cand.span_ref, span)
             for value in (lane, floors.get(bucket) if bucket else None) if value]
    if not votes:
        return cand
    own = max(_bucket_rank(cand.bucket, floors),
              lane_of(cand.recommended_lane).rank if cand.recommended_lane else -1,
              PrivacyLane.CLOUD.rank)
    strictest = PrivacyLane.strictest(*votes)
    return replace(cand, recommended_lane=strictest.value) if strictest.rank > own else cand


def _record_restrictions(
    conn: sqlite3.Connection, run_id: str, view: UnitView, decision: UnitDecision, now: str,
    floors: Mapping[str, str] | None = None,
) -> int:
    """Keep each pruned candidate's restriction on its verified excerpt; returns new rows.

    Only the span, the scope, the explicit lane, the bucket and that bucket's floor under
    ``floors`` (the built-in floors when ``None``) are stored -- never claim or quote text.
    """
    rank_floors = DEFAULT_BUCKET_FLOORS if floors is None else floors
    added = 0
    for span, lane, bucket in decision.protections:
        ref = span.format()
        floor = rank_floors.get(bucket) if bucket else None
        key = "\x00".join((run_id, str(view.project_key), ref, lane or "", bucket or "",
                           floor or ""))
        rid = "er_" + hashlib.sha256(key.encode()).hexdigest()[:20]
        added += conn.execute(
            "INSERT OR IGNORE INTO evidence_restrictions (restriction_id, run_id, conv_id, "
            "segment_idx, project_key, span_ref, recommended_lane, bucket, floor_lane, "
            "created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rid, run_id, span.conv_id, view.segment_idx, view.project_key, ref, lane, bucket,
             floor, now),
        ).rowcount
    return added


def _insert_candidates(
    conn: sqlite3.Connection, run_id: str, view: UnitView, decision: UnitDecision, now: str,
    floors: Mapping[str, str] | None = None, merged_out: list[dict[str, Any]] | None = None,
) -> int:
    """Insert (or consolidate) the unit's candidates; returns the number of new rows.

    Every consolidation is appended to ``merged_out`` (ids and field names only).
    """
    rank_floors = DEFAULT_BUCKET_FLOORS if floors is None else floors
    merged_out = [] if merged_out is None else merged_out
    groups: dict[str, list[tuple[Any, str, str]]] = {}
    for cand in (_protected(c, decision.protections, rank_floors) if decision.protections
                 else c for c in decision.candidates):
        ref = cand.span_ref.format()
        claim = sanitize(cand.claim).text
        cid = "cd_" + hashlib.sha256(f"{run_id}\x00{ref}\x00{claim}".encode()).hexdigest()[:20]
        groups.setdefault(cid, []).append((cand, ref, claim))
    added = 0
    for cid, items in groups.items():
        cand, ref, claim = items[0]
        versions = [_version(c) for c, _ref, _claim in items]
        existing = conn.execute(
            f"SELECT {', '.join(_COLUMNS)} FROM candidates WHERE candidate_id = ?", (cid,),
        ).fetchone()
        if existing is not None:
            versions.append(_row_version(existing))
        if len(versions) == 1:
            merged, conflicts = versions[0], []
        else:
            merged, conflicts = consolidate(versions, rank_floors)
        if existing is not None:
            for key in _TEXT_FIELDS:  # text an earlier pack committed is kept
                merged[key] = existing[key] or merged[key]
        if existing is None:
            conn.execute(
                "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, "
                "kind, claim, quote, span_ref, anchors_json, task_class, correction, "
                "project_key, ts, created_at, recommended_lane, bucket, sensitivity_reason, "
                "rationale) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cid, run_id, view.conv_id, view.segment_idx, merged["kind"], claim,
                 cand.quote, ref, json.dumps(merged["anchors"]), merged["task_class"],
                 merged["correction"], view.project_key,
                 _event_ts(conn, view.conv_id, cand.span_ref.turn_start), now,
                 merged["recommended_lane"], merged["bucket"], merged["sensitivity_reason"],
                 merged["rationale"]),
            )
            added += 1
        elif merged != _row_version(existing):
            # The same claim, committed by an earlier pack of this run: only tightened.
            conn.execute(
                "UPDATE candidates SET kind = ?, recommended_lane = ?, bucket = ?, "
                "anchors_json = ?, rationale = ?, task_class = ?, correction = ?, "
                "sensitivity_reason = ? WHERE candidate_id = ?",
                (merged["kind"], merged["recommended_lane"], merged["bucket"],
                 json.dumps(merged["anchors"]), merged["rationale"], merged["task_class"],
                 merged["correction"], merged["sensitivity_reason"], cid),
            )
        if len(versions) > 1:
            merged_out.append({"unit": view.unit_id, "candidate_id": cid,
                               "versions": len(versions), "existing": existing is not None,
                               "conflicts": conflicts})
    return added


def _episode_text(value: str) -> str | None:
    """Keep the entire checked statement, including any final exception."""
    text = sanitize(value).text
    return text if len(text) <= MAX_VERBATIM_CHARS else None


def _insert_episodes(
    conn: sqlite3.Connection, run_id: str, pack_id: str, view: UnitView, decision: UnitDecision
) -> None:
    last = view.turn_end - 1
    for ep in decision.episodes:
        start, end = max(view.turn_start, int(ep["turn_start"])), min(last, int(ep["turn_end"]))
        if start > end:
            continue
        intent = _episode_text(str(ep["intent"])) or WITHHELD_INTENT
        outcome = ep.get("outcome", "unknown")
        corrections = [text for c in ep.get("corrections") or []
                       if isinstance(c, str) and (text := _episode_text(c))]
        task_class = ep.get("task_class") if isinstance(ep.get("task_class"), str) else None
        gist = _episode_text(str(ep["gist"])) if ep.get("gist") else None
        bucket = str(ep["bucket"]) if ep.get("bucket") else None
        eid = hashlib.sha256(f"{view.conv_id}\x00{start}\x00{end}\x00{run_id}:map".encode())
        conn.execute(
            "INSERT OR IGNORE INTO episodes (episode_id, conv_id, turn_start, turn_end, "
            "intent, outcome, task_class, run_id, metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (eid.hexdigest()[:24], view.conv_id, start, end, intent, outcome, task_class,
             run_id, json.dumps({"source": "map", "pack": pack_id, "corrections": corrections})),
        )
        conn.execute(
            "INSERT OR REPLACE INTO episode_annotations (run_id, conv_id, segment_idx, "
            "turn_start, turn_end, intent, outcome, task_class, corrections_json, gist, bucket) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, view.conv_id, view.segment_idx, start, end, intent, outcome, task_class,
             json.dumps(corrections), gist, bucket),
        )


def commit_submission(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    views: Sequence[UnitView],
    result: Validation,
    payload_hash: str,
    *,
    withdrawal_stamp: tuple[int, ...] | None = None,
    bucket_floors: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Atomically commit a validated submission: ledger, candidates, episodes, reslices.

    ``bucket_floors`` (the configured ``privacy.bucket_floors``) ranks buckets when two
    versions of one claim disagree; without it the built-in floors rank them.
    """
    run_id, pack_id = row["run_id"], row["pack_id"]
    by_unit = {v.unit_id: v for v in views}
    out: dict[str, Any] = {"states": {}, "candidates": 0, "resliced": [], "tail_packs": [],
                           "preserved_signal": [], "consolidated": []}
    now = utc_now_iso()
    with immediate(conn):
        live = conn.execute("SELECT * FROM work_packs WHERE pack_id = ?", (pack_id,)).fetchone()
        if live["state"] != "LEASED" or live["lease_token"] != row["lease_token"] or float(
            live["lease_until"] or 0
        ) < epoch_now():
            raise LeaseError("lease is no longer held; re-claim it", details={"pack": pack_id})
        if withdrawal_stamp is not None and withdrawal.stamp(conn) != tuple(withdrawal_stamp):
            raise withdrawal.WithdrawalChanged()
        for unit, decision in sorted(result.decisions.items()):
            view = by_unit[unit]
            out["candidates"] += _insert_candidates(conn, run_id, view, decision, now,
                                                    bucket_floors, out["consolidated"])
            if decision.protections:
                _record_restrictions(conn, run_id, view, decision, now, bucket_floors)
            if decision.reslice:
                transition_segment(conn, run_id, view.conv_id, view.segment_idx,
                                   LedgerState.PENDING, expected=LedgerState.LEASED,
                                   reason="lazy-tail reslice")
                tail = requeue_tail(conn, run_id, WorkUnit(view.conv_id, view.segment_idx))
                out["resliced"].append(unit)
                out["tail_packs"].append(tail)
                out["states"][unit] = LedgerState.PENDING.value
            else:
                state, verdict = decision.state, decision.verdict
                if (row["kind"] == TAIL_KIND and state is LedgerState.MAPPED_NO_SIGNAL
                        and _has_signal(conn, run_id, view)):
                    state, verdict = LedgerState.MAPPED_SIGNAL, KnowledgeVerdict.SIGNAL
                    out["preserved_signal"].append(unit)
                transition_segment(conn, run_id, view.conv_id, view.segment_idx, state,
                                   expected=LedgerState.LEASED, verdict=verdict,
                                   pack_id=pack_id,
                                   reason=",".join(decision.gist_terms)[:240] or None)
                out["states"][unit] = state.value
            _insert_episodes(conn, run_id, pack_id, view, decision)
        out.update(map_receipts.record_committed(
            conn, row, [by_unit[u] for u in sorted(result.decisions) if u in by_unit], result,
            out["states"], out["resliced"]))
        conn.execute(
            "UPDATE work_packs SET state = 'DONE', submit_hash = ?, lease_until = NULL, "
            "updated_at = ? WHERE pack_id = ?",
            (payload_hash, now, pack_id),
        )
    return out


__all__ = ["commit_submission", "consolidate"]
