"""Provenance-proven taint label of one decision or compiled artifact (shared with MCP).

:func:`subject_label` returns the subject's :class:`TaintLabel` only when provenance
establishes exactly one *named* project compartment and an effective lane, joining
(monotone, never downgrading):

* every contributing Fold op (``ADD_DECISION``/``SUPERSEDE`` minting it and every
  ``NOOP`` merged into it): its kernel ``floor_lane`` and ``buckets``;
* every contributing candidate (by id and by span ref): its source lane, its
  validated ``recommended_lane`` and its project key;
* the configured ``privacy.bucket_floors`` floor of the dominant bucket;
* every verified span ref (resolved and digest-checked against the projection when
  one is supplied, ``artifact_evidence.verified = 1`` rows for artifacts).

Anything ambiguous -- an unknown or mixed compartment, no lane evidence, no verified
ref -- yields ``None``; callers must then refuse to scope by guessing (titles, text).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.policy.taint import TaintLabel, is_unknown_compartment, join_lanes, lane_of


def _artifact_id_for(project: str, decision_id: str) -> str:
    # Mirrors aitopsy.pipeline.compile.artifact_id_for (kept local: evidence must not
    # import the pipeline layer).
    return "ar_" + hashlib.sha256(f"{project}\x00{decision_id}".encode()).hexdigest()[:20]


def _fold_inputs(conn: sqlite3.Connection, project: str, decision_id: str
                 ) -> tuple[list[str], list[str], list[str]]:
    cids: list[str] = []
    lanes: list[str] = []
    buckets: list[str] = []
    for (raw,) in conn.execute(
        "SELECT payload_json FROM project_folds WHERE project_key = ? AND ("
        "(new_id = ? AND op_kind IN ('ADD_DECISION', 'SUPERSEDE')) OR "
        "(target_id = ? AND op_kind = 'NOOP'))",
        (project, decision_id, decision_id),
    ):
        try:
            payload = json.loads(raw or "{}")
        except ValueError:
            continue
        cids.extend(str(c) for c in payload.get("candidate_ids") or [] if c)
        if payload.get("floor_lane"):
            lanes.append(str(payload["floor_lane"]))
        buckets.extend(str(b) for b in payload.get("buckets") or [] if b)
    return cids, lanes, buckets


def _candidates(conn: sqlite3.Connection, refs: Iterable[str], cids: Iterable[str]
                ) -> list[sqlite3.Row]:
    from aitopsy.pipeline.delivery import contributing_candidates

    return contributing_candidates(conn, refs, cids)


def _verified_lanes(proj: sqlite3.Connection | None, refs: Iterable[str], project: str
                    ) -> tuple[int, list[PrivacyLane]]:
    if proj is None:
        return 0, []
    from aitopsy.evidence.projection import resolve_span_ref

    ok, lanes = 0, []
    for ref in refs:
        try:
            span = resolve_span_ref(proj, ref, project_id=project, lane=PrivacyLane.PRIVATE)
        except (AitopsyError, sqlite3.Error, ValueError):
            continue
        ok += 1
        lanes.append(span.privacy_lane)
    return ok, lanes


def _bucket_floor(config: AitopsyConfig, buckets: list[str]) -> list[PrivacyLane]:
    from aitopsy.pipeline.delivery import bucket_floor, dominant_bucket

    out: list[PrivacyLane] = []
    for bucket in set(buckets):
        if bucket not in config.privacy.buckets:
            out.append(PrivacyLane.PRIVATE)  # unknown buckets floor at private
    dominant = dominant_bucket(config, buckets)
    floor = bucket_floor(config, dominant)
    if floor is not None:
        out.append(floor)
    return out


def decision_label(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, config: AitopsyConfig,
    decision_id: str,
) -> TaintLabel | None:
    row = conn.execute(
        "SELECT project_key, span_refs_json FROM decision_records WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    if row is None:
        return None
    project = str(row[0] or "")
    if not project or is_unknown_compartment(project):
        return None
    try:
        refs = [str(r) for r in json.loads(row[1] or "[]") if r]
    except ValueError:
        return None
    cids, fold_lanes, buckets = _fold_inputs(conn, project, decision_id)
    from aitopsy.pipeline.classification import evidence_floor
    cands = _candidates(conn, refs, cids)
    if any(c["project_key"] not in (None, project) for c in cands):
        return None
    lanes: list[Any] = list(fold_lanes)
    if shared := evidence_floor(conn, config, refs, project):
        lanes.append(shared)
    lanes += [c["src_lane"] for c in cands if c["src_lane"]]
    lanes += [c["recommended_lane"] for c in cands if c["recommended_lane"]]
    buckets += [str(c["bucket"]) for c in cands if c["bucket"]]
    lanes += _bucket_floor(config, buckets)
    if proj is not None:
        verified, ref_lanes = _verified_lanes(proj, refs, project)
        if not verified:
            return None
        lanes += ref_lanes
    elif not refs:
        return None
    if not lanes:
        return None
    return TaintLabel(join_lanes(*(lane_of(v) for v in lanes)), project)


def _owning_decision(conn: sqlite3.Connection, project: str, artifact_id: str) -> str | None:
    for (did,) in conn.execute(
        "SELECT decision_id FROM decision_records WHERE project_key = ?", (project,)
    ):
        if _artifact_id_for(project, str(did)) == artifact_id:
            return str(did)
    return None


def artifact_label(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, config: AitopsyConfig,
    artifact_id: str,
) -> TaintLabel | None:
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(artifacts)")}
    if "project_key" not in cols:
        return None
    row = conn.execute(
        "SELECT project_key, privacy_lane, bucket FROM artifacts WHERE artifact_id = ?",
        (artifact_id,),
    ).fetchone()
    if row is None:
        return None
    project = str(row[0] or "")
    if not project or is_unknown_compartment(project):
        return None
    refs = [str(r[0]) for r in conn.execute(
        "SELECT DISTINCT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1 "
        "ORDER BY span_ref", (artifact_id,))]
    if not refs:
        return None
    lanes: list[Any] = [row[1]]
    from aitopsy.pipeline.classification import evidence_floor

    if shared := evidence_floor(conn, config, refs, project):
        lanes.append(shared)
    lanes += _bucket_floor(config, [str(row[2])] if row[2] else [])
    cands = _candidates(conn, refs, ())
    if any(c["project_key"] not in (None, project) for c in cands):
        return None
    lanes += [c["src_lane"] for c in cands if c["src_lane"]]
    lanes += [c["recommended_lane"] for c in cands if c["recommended_lane"]]
    owner = _owning_decision(conn, project, artifact_id)
    if owner is not None:
        dec = decision_label(conn, proj, config, owner)
        if dec is None or dec.project_id != project:
            return None
        lanes.append(dec.lane)
    if proj is not None:
        verified, ref_lanes = _verified_lanes(proj, refs, project)
        if not verified:
            return None
        lanes += ref_lanes
    return TaintLabel(join_lanes(*(lane_of(v) for v in lanes)), project)


def subject_label(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, config: AitopsyConfig,
    kind: str, target_id: str,
) -> TaintLabel | None:
    """Proven label of ``kind`` (``decision``/``artifact``) ``target_id``, else ``None``."""
    try:
        if kind == "decision":
            return decision_label(conn, proj, config, target_id)
        if kind == "artifact":
            return artifact_label(conn, proj, config, target_id)
    except sqlite3.Error:
        return None
    return None


__all__ = ["artifact_label", "decision_label", "subject_label"]
