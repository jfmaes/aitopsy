"""``R3`` raw ``SpanRef`` pullback compiler, semantic routing, and outbox enqueue.

Artifacts are compiled only from *verified* pulled-back spans: each ``ACTIVE`` decision
from this run's fold resolves its ``SpanRef`` s against the projection (digest checked)
and embeds the verbatim text. Bodies are rescanned for residual secrets before they are
stored (``I7``) and carry an honest ``synthesized_code_share`` (``I4``; see
:mod:`aitopsy.pipeline.provenance`). Each artifact records its ``project_key``; its kind,
bucket and rationale come from the decision's *own* claims, while its lane is the
monotone :func:`~aitopsy.pipeline.delivery.effective_lane` over its own claims *and*
every claim citing an overlapping excerpt (:mod:`aitopsy.pipeline.classification`): a
note never borrows another note's category, yet shared words keep the strictest
classification any of their sources declared. A recompile never lowers the lane a live
copy already carries. An immutable versioned ``delivery.v1``
envelope is written to the object store and enqueued (by its hash) to the matching
``[[sink.routes]]`` route with SHA-256 idempotency keys.

Reclassification: when this run's claims restrict text that an older live artifact cites
above the lane it was compiled for, a copy that never left the queue is recompiled in
place at the stricter lane (its looser queued writes are cancelled); a copy already
attempted or delivered is withdrawn at once and its decision is recompiled by a later
compile once every withdrawal is confirmed (``reclassify_pending``), so no delivered row
ever disagrees with its artifact's lane (``I6``). An older memory map (or a copy without an
active decision) that cites such text cannot be recompiled: every copy is withdrawn. These
urgent withdrawals are recorded for the restricting run in the same transaction
(``outbox_privacy_retracts``), so ``sync --run`` of either that run or the copy's own run
confirms the deletion, and no ordinary supersession wait holds them back.

Tombstones are final. A decision or artifact retracted by liveness, suppressed by the
operator (by id, by evidence digest, or because its evidence overlaps an
evidence suppression) is never re-published, and suppressed spans are never pulled back
into a new artifact. A ``RETRACTED`` artifact row is never flipped back to ``VERIFIED``.
With routes configured, an artifact no route accepts is held (``held_unrouted``) instead
of falling back to the unrouted default sink, and a re-route retracts the destinations
the artifact left.

Project Fold is the authority on current knowledge: every ``ACTIVE`` decision of the run
is compiled. Store-diff verdicts are advisory (``advisory_existing`` + the outcome
detail) and feed violation proposals, but never veto a decision. Every decision gets a
durable outcome (``decision_outcomes``, schema v10): ``DELIVERABLE`` with its artifact and
outbox row, or ``HELD``/``SUPPRESSED`` with a stable reason code.

Supersession precedence (only this run's ``SUPERSEDE`` ops, and their chains, are
touched): a superseded decision's live artifact is withdrawn (status + ``RETRACT`` enqueue
in one writer transaction) and linked to its replacement. An ordinary update waits
(``WAIT``) until the replacement committed at the same destination; a denial (polarity
flip, profile correction), a stricter replacement, a suppressed, liveness-retracted or
secret-blocked replacement withdraws it at once (``IMMEDIATE``). While the replacement is
held for a quality reason (grounding, unverified evidence, synthesized-code cap, no route)
the old copy stays live and is recorded as ``RETAINED``.

Auxiliary copies follow their evidence. This run's memory maps leave out every episode
that would republish a superseded fact (:class:`~aitopsy.pipeline.gist_rollup.StaleEvidence`),
and an earlier map that still cites a superseded decision's turn or restates its fact
(:func:`~aitopsy.pipeline.gist_rollup.stale_dependency`) is withdrawn with the decision's
own copy, under the same precedence and linked to the supersession (so ``sync --run``
carries it and I16 accepts the withdrawal on that exact proof). A map that depends on
several replaced decisions takes the strongest precedence among them (``IMMEDIATE`` over
``WAIT`` over ``RETAIN``). A map that was never enqueued has no copy anywhere and is left
untouched.

Mandatory over wait, also for withdrawals already queued: when this run's supersession
makes a mandatory cause apply to a copy an earlier run queued as ``WAIT`` (the chain now
ends in a denial, a privacy increase, a withdrawn or hard-held replacement, or a map also
summarizes a decision this run denies), that queued withdrawal becomes ``IMMEDIATE``
(:func:`aitopsy.board.outbox.escalate_link`). Nothing ever moves from ``IMMEDIATE`` back to
``WAIT``, and an existing unlinked withdrawal (suppression, liveness, a privacy or routing
hold) is only ever linked as ``IMMEDIATE``.

Long histories: supersession chains are walked without a hop cap, once per run (memoized
heads, one shared visited set for the backward walk), so the cost follows the real chain
and a malformed or cyclic chain cannot loop.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from aitopsy.board import liveness_store as lstore
from aitopsy.board import outbox
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore, json_hash
from aitopsy.board.suppressions import SuppressionIndex, evidence_digest
from aitopsy.config import AitopsyConfig
from aitopsy.domain.artifact import MAX_SYNTHESIZED_CODE_SHARE
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError
from aitopsy.evidence.grounding import (
    checked_text,
    cited_span,
    grounded_statement,
    statement_support,
)
from aitopsy.evidence.projection import ResolvedSpan
from aitopsy.paths import AppPaths
from aitopsy.pipeline import classification, delivery
from aitopsy.pipeline import provenance as prov_mod
from aitopsy.pipeline.fold_semantics import signature
from aitopsy.pipeline.gist_rollup import rollup_project_memory_maps, stale_dependency
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.tier0 import persist_proposals, run_tier0_report, violation_events
from aitopsy.policy.identity import identity_claim, safe_synthesis
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.taint import lane_of

ARTIFACT_KINDS = delivery.ARTIFACT_KINDS
# Advisory only: an existing equivalent is reported, never a reason to skip a decision.
SKIP_VERDICTS = frozenset({"REINFORCES", "COVERED_BUT_VIOLATED"})
OUTCOMES_TABLE = "decision_outcomes"
# Holds of a replacement that make withdrawing the superseded copy mandatory.
_HARD_HOLDS = frozenset({"blocked_secret", "suppressed", "liveness_retracted",
                         "artifact_tombstoned"})


@dataclass(frozen=True, slots=True)
class Outcome:
    """What compile did with one decision (persisted to ``decision_outcomes``)."""

    outcome: str
    reason: str
    artifact_id: str | None = None
    lane: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def artifact_id_for(project: str, decision_id: str) -> str:
    return outbox.decision_artifact_id(project, decision_id)


def render_body(
    title: str,
    statement: str,
    pulled: list[tuple[str, str]],
    rationales: list[str] | None = None,
    *,
    header: str | None = None,
) -> str:
    """Markdown body; ``header`` (the provenance stamp) repeats under the H1 and every H2."""
    stamp = [header, ""] if header else []
    parts = [f"# {title}", "", *stamp, prov_mod.display_statement(statement), ""]
    if rationales:
        parts += ["## Thinking & Rationale", "", *stamp, *(f"- {r}" for r in rationales), ""]
    parts += ["## Evidence (verbatim pullback)", "", *stamp]
    for ref, text in pulled:
        parts += [f"- `{ref}`", "", "```text", text, "```", ""]
    return "\n".join(parts)


def _render(
    title: str, statement: str, pulled: list[tuple[str, str]],
    rationales: list[str] | None = None,
) -> str:
    """Legacy (unstamped) body layout, kept for callers that render without provenance."""
    return render_body(title, statement, pulled, rationales)


def _decisions(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        f"SELECT d.*, f.payload_json FROM {lstore.active_source(conn)} d JOIN project_folds f "
        "ON f.new_id = d.decision_id AND f.op_kind IN ('ADD_DECISION', 'SUPERSEDE') "
        "WHERE f.run_id = ? AND d.status = 'ACTIVE' ORDER BY f.project_key, f.seq",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _replace_unsent_map_refs(
    conn: sqlite3.Connection, aid: str, run_id: str, refs: list[str],
) -> None:
    """Keep the rendered evidence and unsent deliveries together on a retry.

    The caller holds the writer lock. A retry of a failed run can omit an
    optional decision from its overview. An earlier envelope must never be
    claimed against a smaller set of evidence. Preserve the previous proof
    whenever a write may have reached a destination. Cancellation keeps the
    old envelope and its idempotency key available for replay.
    """
    obsolete = {ref for ref, in conn.execute(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id=? "
        "AND role='pullback' AND verified=1", (aid,),
    )} - set(refs)
    if not obsolete:
        return
    writes = delivery.unsent_map_writes(conn, aid, run_id)
    if writes is None:
        return
    for oid in writes:
        if not outbox.cancel_upsert(conn, oid, reason="map recompiled"):
            raise RuntimeError("could not retire the earlier memory map delivery")
    conn.executemany(
        "DELETE FROM artifact_evidence WHERE artifact_id=? AND span_ref=? "
        "AND role='pullback' AND verified=1", ((aid, ref) for ref in obsolete),
    )


def _upsert_artifact(
    conn: sqlite3.Connection, aid: str, meta: dict[str, Any], run_id: str, refs: list[str],
) -> tuple[bool, int]:
    """Insert/update one artifact; any body/lane/bucket/kind change bumps the version.

    A ``RETRACTED`` row is a tombstone: it is never flipped back to ``VERIFIED``.
    """
    now = utc_now_iso()
    old = conn.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
    if old is not None and old["status"] == "RETRACTED":
        return False, int(old["version"])
    fields = ("body_hash", "privacy_lane", "bucket", "kind", "project_key")
    if old is not None and all(old[k] == meta[k] for k in fields):
        return False, int(old["version"])
    share = float(meta.get("synthesized_code_share") or 0.0)
    if old is None:
        conn.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "synthesized_code_share, run_id, created_at, updated_at, bucket, project_key) "
            "VALUES (?, ?, ?, ?, ?, 'VERIFIED', ?, ?, ?, ?, ?, ?)",
            (aid, meta["kind"], meta["title"], meta["body_hash"], meta["privacy_lane"], share,
             run_id, now, now, meta["bucket"], meta["project_key"]),
        )
    else:
        if aid.startswith("ar_mm_") and meta["kind"] == "memory_map" and refs:
            _replace_unsent_map_refs(conn, aid, run_id, refs)
        conn.execute(
            "UPDATE artifacts SET kind = ?, title = ?, body_hash = ?, privacy_lane = ?, "
            "bucket = ?, project_key = ?, status = 'VERIFIED', version = version + 1, "
            "synthesized_code_share = ?, run_id = ?, updated_at = ? WHERE artifact_id = ?",
            (meta["kind"], meta["title"], meta["body_hash"], meta["privacy_lane"],
             meta["bucket"], meta["project_key"], share, run_id, now, aid),
        )
    conn.executemany(
        "INSERT OR IGNORE INTO artifact_evidence (artifact_id, span_ref, role, verified) "
        "VALUES (?, ?, 'pullback', 1)",
        [(aid, ref) for ref in refs],
    )
    row = conn.execute("SELECT version FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
    return True, int(row[0])


def _pull(
    proj: sqlite3.Connection, refs: list[str], project: str, stats: Counter[str],
    *, conn: sqlite3.Connection, run_id: str, spans: list[ResolvedSpan],
) -> tuple[list[tuple[str, str]], list[PrivacyLane]]:
    pulled: list[tuple[str, str]] = []
    lanes: list[PrivacyLane] = []
    for ref in refs:
        try:
            span = cited_span(conn, proj, run_id, ref, project)
        except PolicyBlockedError:
            stats["held_grounding"] += 1
            return [], []
        except AitopsyError:
            stats["unresolved_spans"] += 1
            continue
        pulled.append((ref, span.text))
        lanes.append(span.privacy_lane)
        spans.append(span)
    return pulled, lanes


def _held(stats: Counter[str], key: str, outcome: str = "HELD", reason: str | None = None,
          aid: str | None = None, **detail: Any) -> Outcome:
    stats[key] += 1
    return Outcome(outcome, reason or key, aid, detail.pop("lane", None), detail)


def _cancel_looser(conn: sqlite3.Connection, aid: str, lane: PrivacyLane) -> int:
    """Cancel queued, never attempted writes of ``aid`` labeled below ``lane``."""
    cancelled = 0
    for oid, queued in conn.execute(
        "SELECT outbox_id, privacy_lane FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "AND state IN ('PENDING', 'FAILED_RETRYABLE') ORDER BY outbox_id", (aid,),
    ).fetchall():
        if lane_of(queued).rank < lane.rank:
            cancelled += int(outbox.cancel_upsert(conn, int(oid), reason="reclassified"))
    return cancelled


def _compile_decision(
    conn: sqlite3.Connection, proj: sqlite3.Connection, store: ObjectStore,
    config: AitopsyConfig, run_id: str, dec: dict[str, Any], stats: Counter[str],
    *, paths: AppPaths | None = None, suppressed: SuppressionIndex | None = None,
    membership: classification.Membership | None = None,
    index: classification.EvidenceIndex | None = None,
) -> Outcome:
    payload = classification.payload_of(dec["payload_json"])
    project, refs = dec["project_key"], json.loads(dec["span_refs_json"])
    sidx = suppressed if suppressed is not None else SuppressionIndex.load(conn)
    aid = artifact_id_for(project, dec["decision_id"])
    if sidx.blocks_target("decision", dec["decision_id"]) or sidx.blocks_target("artifact", aid):
        return _held(stats, "suppressed", "SUPPRESSED", aid=aid)
    kept_refs = sidx.keep_refs(refs)
    if len(kept_refs) != len(refs):
        return _held(stats, "suppressed", "SUPPRESSED", "suppressed_evidence", aid)
    spans: list[ResolvedSpan] = []
    refused = stats["held_grounding"]
    pulled, span_lanes = _pull(proj, kept_refs, project, stats, conn=conn, run_id=run_id,
                               spans=spans)
    if not pulled or len(pulled) != len(kept_refs):
        stats["unverified"] += 1
        policy = stats["held_grounding"] > refused  # the grounding policy refused a span
        return Outcome("HELD", "held_grounding" if policy else "unverified_evidence", aid)
    if sidx.blocks_digest(evidence_digest(r for r, _ in pulled)):
        return _held(stats, "suppressed", "SUPPRESSED", "suppressed_digest", aid)
    if not grounded_statement(dec["statement"], spans):
        return _held(stats, "held_grounding", aid=aid)
    profile = identity_claim(dec["statement"])
    known = [*span_lanes, *((PrivacyLane.PRIVATE,) if profile else ())]
    prior = conn.execute("SELECT privacy_lane, status FROM artifacts WHERE artifact_id = ?",
                         (aid,)).fetchone()
    prior_lane = (lane_of(prior[0]) if prior is not None and prior[1] in classification.LIVE
                  else None)
    if prior_lane is not None:
        known.append(prior_lane)  # a known effective restriction is never lowered
    member = membership if membership is not None else classification.membership_of(
        conn, project, dec["decision_id"], payload)
    cls = classification.classify(
        config, statement=dec["statement"], membership=member, spans=spans, project=project,
        index=index if index is not None else classification.EvidenceIndex(conn),
        extra_lanes=known)
    bucket, lane = cls.bucket, cls.lane
    if cls.shared:
        stats["shared_evidence"] += 1
    san_kw, res_kw = delivery.scrub_kwargs(config, lane)
    try:
        literal = sanitize(dec["statement"], **san_kw).text
        statement = prov_mod.neutralize(literal)
        clean_pulled = [(ref, prov_mod.neutralize(sanitize(text, **san_kw).text))
                        for ref, text in pulled]
        rationales: list[str] = []
        for c in cls.rationale_claims:  # this decision's own claims, never a sharer's
            raw_r = c.get("rationale")
            if (isinstance(raw_r, str) and raw_r.strip() and not profile
                    and not identity_claim(raw_r)
                    and safe_synthesis(raw_r, (text for _, text in pulled))
                    and statement_support(raw_r, spans).supported):
                sr = prov_mod.neutralize(sanitize(raw_r.strip(), **san_kw).text)
                if sr not in rationales and sr not in statement:
                    rationales.append(sr)
    except PolicyBlockedError:
        return _held(stats, "blocked_secret", aid=aid, lane=lane.value)
    evidence_texts = [text for _, text in clean_pulled]
    (statement, *rationales), share = prov_mod.cap_synthesized([statement, *rationales],
                                                              evidence_texts)
    if share > MAX_SYNTHESIZED_CODE_SHARE:
        return _held(stats, "synthesized_code_cap", aid=aid, lane=lane.value)
    date, harness = prov_mod.evidence_context(conn, [r for r, _ in pulled], spans=spans)
    # Authorship caps the tier; only a verbatim, plainly asserted typed sentence is
    # human_verified (a supported paraphrase of typed turns is chat_extract).
    tier = prov_mod.evidence_tier(prov_mod.display_statement(statement), spans)
    if tier == "human_verified" and checked_text(prov_mod.neutralize(literal), spans) != literal:
        # The wire bytes read alike, but a worker's "(" is not the typed "[" it renders as.
        tier = "chat_extract"
    prov = prov_mod.Provenance(tier, project, date, harness)
    title = prov_mod.statement_title(statement, prov)
    try:
        header = sanitize(prov.header(), **san_kw).text
    except PolicyBlockedError:
        return _held(stats, "blocked_secret", aid=aid, lane=lane.value)
    body = render_body(title, statement, clean_pulled, rationales=rationales, header=header)
    if residual_findings(title, **res_kw) or residual_findings(body, **res_kw):
        return _held(stats, "blocked_secret", aid=aid, lane=lane.value)
    meta = {"kind": cls.kind, "title": title,
            "body_hash": store.put_text(body, kind="artifact"), "privacy_lane": lane.value,
            "bucket": bucket, "project_key": project, "synthesized_code_share": share}
    with immediate(conn):  # writer lock: a tombstone can never be republished
        if lstore.is_retracted(conn, project, "decision", dec["decision_id"]) or (
            lstore.is_retracted(conn, project, "artifact", aid)
        ):
            return _held(stats, "liveness_retracted", "SUPPRESSED", aid=aid, lane=lane.value)
        changed, version = _upsert_artifact(conn, aid, meta, run_id, [r for r, _ in pulled])
        tomb = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                            (aid,)).fetchone()
        if (changed and prior_lane is not None and lane.rank > prior_lane.rank
                and (cancelled := _cancel_looser(conn, aid, lane))):
            stats["reclassified_cancelled"] += cancelled  # never sent below the new lane
    if tomb is not None and tomb[0] == "RETRACTED":
        return _held(stats, "artifact_tombstoned", "SUPPRESSED", aid=aid, lane=lane.value)
    stats["compiled" if changed else "unchanged"] += 1
    doc = {"artifact_id": aid, "version": version, "kind": meta["kind"], "project_key": project,
           "lane": lane.value, "bucket": bucket, "title": title, "body": body,
           "provenance": prov.as_dict()}
    status, oid = delivery.enqueue_delivery_result(conn, store, config, paths, doc, lane, stats)
    if status in ("held_unrouted", "held_private"):
        return Outcome("HELD", status, aid, lane.value, {"version": version})
    return Outcome("DELIVERABLE", status, aid, lane.value,
                   {"version": version, "outbox_id": oid, "changed": changed})


def record_outcome(conn: sqlite3.Connection, run_id: str, project: str, decision_id: str,
                   result: Outcome) -> None:
    """Persist one decision outcome (no-op on boards that predate schema v10)."""
    if not lstore.has_object(conn, OUTCOMES_TABLE):
        return
    detail = {k: v for k, v in result.detail.items() if v is not None}
    if result.lane:
        detail["lane"] = result.lane
    with immediate(conn):
        conn.execute(
            f"INSERT OR REPLACE INTO {OUTCOMES_TABLE} (run_id, project_key, decision_id, "
            "artifact_id, outcome, reason, detail_json, recorded_at) VALUES (?,?,?,?,?,?,?,?)",
            (run_id, project, decision_id, result.artifact_id, result.outcome, result.reason,
             json.dumps(detail, sort_keys=True), utc_now_iso()),
        )


def _advisory(cids: list[str], verdicts: dict[str, Any]) -> dict[str, Any] | None:
    found = [verdicts.get(c) for c in cids]
    if not cids or not all(v and v.get("verdict") in SKIP_VERDICTS for v in found):
        return None
    first = found[0] or {}
    return {"verdict": first.get("verdict"), "target_source": first.get("target_source"),
            "target": first.get("target")}


def compile_run(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    run_id: str,
    diff: dict[str, Any],
) -> dict[str, Any]:
    """Compile every active decision, enqueue routed deliveries, withdraw superseded ones."""
    store = ObjectStore(conn, paths.objects_dir)
    verdicts = diff.get("verdicts", {})
    stats: Counter[str] = Counter()
    sidx = SuppressionIndex.load(conn)
    from aitopsy.evidence.projection_history import clear_memo

    outcomes: dict[str, Outcome] = {}
    proj = open_run_projection(paths)
    try:
        decisions = _decisions(conn, run_id)
        members = classification.load_memberships(conn, [
            (d["project_key"], d["decision_id"], classification.payload_of(d["payload_json"]))
            for d in decisions])
        index = classification.EvidenceIndex(conn)
        for dec in decisions:
            cids = json.loads(dec["payload_json"]).get("candidate_ids", [])
            advisory = _advisory(cids, verdicts)
            if advisory is not None:
                stats["advisory_existing"] += 1
            result = _compile_decision(conn, proj, store, config, run_id, dec, stats,
                                       paths=paths, suppressed=sidx,
                                       membership=members.get(dec["decision_id"]), index=index)
            if advisory is not None:
                result = Outcome(result.outcome, result.reason, result.artifact_id, result.lane,
                                 {**result.detail, "advisory": advisory})
            outcomes[dec["decision_id"]] = result
            record_outcome(conn, run_id, dec["project_key"], dec["decision_id"], result)
        rollup_project_memory_maps(
            conn, proj, store, config, run_id, stats, upsert_fn=_upsert_artifact, paths=paths,
            suppressed=sidx,
        )
        stats.update(_retract_superseded(conn, run_id, outcomes, store=store))
        stats.update(_reclassify_older(conn, proj, store, config, paths, run_id, outcomes,
                                       sidx=sidx, index=index))
    finally:
        clear_memo(proj)
        proj.close()
    # The operator's restrictions gate rule proposals too (before any rule file is read).
    proposals = persist_proposals(conn, violation_events(diff, store, config=config))
    return {"artifacts": dict(stats), "violation_proposals": proposals,
            "sink_id": config.sink.kind,
            "routes": sorted(r.route_id for r in config.sink_routes)}


def _chain_back(conn: sqlite3.Connection, project: str, start: str, *,
                seen: set[str] | None = None) -> list[str]:
    """``start`` and its predecessors still owning a live (or never compiled) artifact.

    No hop cap: every decision of the real chain is visited once, and a caller passing
    the same ``seen`` set across one run never walks a decision twice (so a run with many
    successive updates costs one pass over its chain). A cycle cannot repeat a node.
    """
    visited = set() if seen is None else seen
    if start in visited:
        return []
    visited.add(start)
    out: list[str] = []
    queue: deque[str] = deque([start])
    while queue:
        did = queue.popleft()
        out.append(did)
        art = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                           (artifact_id_for(project, did),)).fetchone()
        if art is not None and art[0] == "RETRACTED":
            continue  # withdrawn earlier together with its own predecessors
        for (prev,) in conn.execute(
            "SELECT decision_id FROM decision_records WHERE superseded_by = ? "
            "AND project_key = ?", (did, project),
        ):
            if prev not in visited:
                visited.add(prev)
                queue.append(prev)
    return out


def _statement(conn: sqlite3.Connection, decision_id: str) -> str:
    row = conn.execute("SELECT statement FROM decision_records WHERE decision_id = ?",
                       (decision_id,)).fetchone()
    return str(row[0]) if row else ""


def _precedence(conn: sqlite3.Connection, old: str, old_lane: str, head: str,
                result: Outcome | None) -> str:
    """``WAIT`` / ``IMMEDIATE`` withdrawal of ``old``'s copy, or ``RETAIN`` it."""
    if conn.execute(
        f"SELECT 1 FROM {lstore.active_source(conn)} WHERE decision_id = ? AND status = 'ACTIVE'",
        (head,),
    ).fetchone() is None:
        return "IMMEDIATE"  # the replacement itself is withdrawn or tombstoned
    old_text, new_text = _statement(conn, old), _statement(conn, head)
    if identity_claim(old_text) or identity_claim(new_text) or (
            signature(old_text).polarity != signature(new_text).polarity):
        return "IMMEDIATE"  # a correction that denies the old statement
    if result and result.lane and lane_of(result.lane).rank > lane_of(old_lane).rank:
        # A privacy increase also takes effect on routes that accept both lanes.
        return "IMMEDIATE"
    if result is None or result.outcome == "DELIVERABLE":
        return "WAIT"
    if result.outcome == "SUPPRESSED" or result.reason in _HARD_HOLDS:
        return "IMMEDIATE"
    return "RETAIN"


def _retract_superseded(conn: sqlite3.Connection, run_id: str | None = None,
                        outcomes: dict[str, Outcome] | None = None, *,
                        store: ObjectStore | None = None) -> Counter[str]:
    """Withdraw (or retain) the artifacts this run's supersessions replaced.

    With ``store`` it also withdraws earlier memory maps that depend on what was replaced.
    """
    stats: Counter[str] = Counter()
    outcomes = outcomes or {}
    if run_id is None:
        rows = conn.execute(
            "SELECT f.project_key, f.target_id, f.new_id, f.run_id FROM project_folds f "
            "WHERE f.op_kind = 'SUPERSEDE' AND f.target_id IS NOT NULL ORDER BY f.project_key, "
            "f.seq").fetchall()
    else:
        rows = conn.execute(
            "SELECT project_key, target_id, new_id, run_id FROM project_folds WHERE run_id = ? "
            "AND op_kind = 'SUPERSEDE' AND target_id IS NOT NULL ORDER BY project_key, seq",
            (run_id,)).fetchall()
    memo: dict[str, str] = {}  # chain heads, resolved once for the whole run
    seen: set[str] = set()  # every decision is walked back at most once
    heads: dict[str, set[str]] = {}
    replaced: list[tuple[str, str, str, str]] = []
    for project, target, new_id, op_run in rows:
        head = outbox.chain_head(conn, str(new_id), memo=memo)
        heads.setdefault(str(project), set()).add(head)
        for old in _chain_back(conn, str(project), str(target), seen=seen):
            stats.update(_withdraw(conn, str(op_run or run_id or ""), str(project), old, head,
                                   outcomes.get(head)))
            replaced.append((str(project), old, head, str(op_run or run_id or "")))
    if store is not None and replaced:
        stats.update(_withdraw_stale_maps(conn, store, run_id, replaced, outcomes))
    stats.update(_escalate_waiting(conn, heads, outcomes, memo))
    return stats


def _escalate_waiting(conn: sqlite3.Connection, heads: dict[str, set[str]],
                      outcomes: dict[str, Outcome], memo: dict[str, str]) -> Counter[str]:
    """Mandatory over wait for ordinary withdrawals earlier runs already queued.

    A ``WAIT`` withdrawal still in the queue whose supersession chain now ends at one of
    this run's heads is judged again against that head, with the lane of the copy it
    withdraws. A mandatory cause (a denial, a privacy increase, a withdrawn or hard-held
    replacement) makes it ``IMMEDIATE``; anything else leaves it waiting. Only queued
    links of the touched projects are read, so the cost follows the live work.
    """
    stats: Counter[str] = Counter()
    if not heads or not lstore.has_object(conn, outbox.SUCCESSORS):
        return stats
    for project in sorted(heads):
        for oid, old, successor, lane in conn.execute(
            "SELECT s.outbox_id, s.decision_id, s.successor_id, o.privacy_lane "
            f"FROM {outbox.SUCCESSORS} s JOIN sink_outbox o ON o.outbox_id = s.outbox_id "
            "WHERE s.project_key = ? AND s.mode = 'WAIT' AND o.op = 'RETRACT' "
            "AND o.state IN ('PENDING', 'FAILED_RETRYABLE', 'IN_FLIGHT') ORDER BY s.outbox_id",
            (project,),
        ).fetchall():
            head = outbox.chain_head(conn, str(successor), memo=memo)
            if head not in heads[project] or _precedence(
                    conn, str(old), str(lane), head, outcomes.get(head)) != "IMMEDIATE":
                continue
            with immediate(conn):
                if outbox.escalate_link(conn, int(oid), decision_id=str(old),
                                        successor_id=head):
                    stats["withdrawals_escalated"] += 1
    return stats


def _refs(raw: Any) -> list[str]:
    try:
        got = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [str(r) for r in got if isinstance(r, str)] if isinstance(got, list) else []


_STRENGTH = {"RETAIN": 0, "WAIT": 1, "IMMEDIATE": 2}


def _stale_map_rows(conn: sqlite3.Connection, project: str,
                    run_id: str | None) -> list[sqlite3.Row]:
    """Earlier maps of ``project`` with a live delivery, or a queued ordinary withdrawal."""
    live = ("(a.status IN ('VERIFIED', 'PUBLISHED') AND EXISTS (SELECT 1 FROM sink_outbox o "
            "WHERE o.artifact_id = a.artifact_id AND o.op = 'UPSERT'))")
    queued = ""
    if lstore.has_object(conn, outbox.SUCCESSORS):
        queued = (" OR (a.status = 'RETRACTED' AND EXISTS (SELECT 1 FROM sink_outbox o "
                  f"JOIN {outbox.SUCCESSORS} s ON s.outbox_id = o.outbox_id "
                  "WHERE o.artifact_id = a.artifact_id AND o.op = 'RETRACT' "
                  "AND s.mode = 'WAIT' AND o.state IN ('PENDING', 'FAILED_RETRYABLE', "
                  "'IN_FLIGHT')))")
    return conn.execute(
        "SELECT a.artifact_id, a.privacy_lane, a.body_hash, a.status FROM artifacts a "
        "WHERE a.project_key = ? AND a.kind = 'memory_map' AND (? IS NULL OR a.run_id IS NOT ?) "
        f"AND ({live}{queued}) ORDER BY a.artifact_id", (project, run_id, run_id),
    ).fetchall()


def _withdraw_stale_maps(conn: sqlite3.Connection, store: ObjectStore, run_id: str | None,
                         replaced: list[tuple[str, str, str, str]],
                         outcomes: dict[str, Outcome]) -> Counter[str]:
    """Withdraw earlier memory maps that still summarize what a supersession replaced.

    One pass per project over its live, enqueued maps (never one scan per decision): a map
    depending on a replaced decision is withdrawn under that decision's precedence
    (``WAIT`` behind the replacement, ``IMMEDIATE`` for a denial, privacy increase or hard
    hold), or kept while the replacement is held for quality (``RETAIN``). A map that
    depends on several replaced decisions takes the strongest precedence among them. A map
    an earlier run already queued for an ordinary withdrawal is made ``IMMEDIATE`` when it
    also summarizes a decision this run withdraws for a mandatory cause.
    """
    stats: Counter[str] = Counter()
    by_project: dict[str, list[tuple[str, str, str, str, list[str]]]] = {}
    for project, old, head, op_run in replaced:
        row = conn.execute("SELECT statement, span_refs_json FROM decision_records "
                           "WHERE decision_id = ?", (old,)).fetchone()
        if row is not None:
            by_project.setdefault(project, []).append(
                (old, head, op_run, str(row[0] or ""), _refs(row[1])))
    for project, causes in by_project.items():
        for aid, lane, body_hash, status in _stale_map_rows(conn, project, run_id):
            refs = [str(r[0]) for r in conn.execute(
                "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1 "
                "ORDER BY span_ref", (aid,))]
            try:
                body = store.get_text(str(body_hash))
            except (AitopsyError, OSError, ValueError):
                body = ""
            chosen: tuple[str, tuple[str, str, str, str, list[str]]] | None = None
            for cause in causes:
                if not stale_dependency(refs, body, cause[4], cause[3]):
                    continue
                mode = _precedence(conn, cause[0], str(lane), cause[1], outcomes.get(cause[1]))
                if chosen is None or _STRENGTH[mode] > _STRENGTH[chosen[0]]:
                    chosen = (mode, cause)
                if mode == "IMMEDIATE":
                    break
            if chosen is None:
                continue
            mode, (old, head, op_run, _text, _refs_of) = chosen
            if status == "RETRACTED":  # already queued as WAIT by an earlier run
                if mode == "IMMEDIATE" and _escalate_copies(conn, str(aid), old, head):
                    stats["stale_maps_escalated"] += 1
                continue
            if mode == "RETAIN":
                stats["maps_retained"] += 1
                continue
            _retract_copies(conn, op_run, project, str(aid), str(lane), old, head, mode)
            stats["stale_maps_withdrawn"] += 1
    return stats


def _escalate_copies(conn: sqlite3.Connection, aid: str, old: str, head: str) -> int:
    """Make every queued ``WAIT`` withdrawal of ``aid`` mandatory, naming ``old -> head``."""
    changed = 0
    with immediate(conn):
        for (oid,) in conn.execute(
            f"SELECT s.outbox_id FROM {outbox.SUCCESSORS} s JOIN sink_outbox o "
            "ON o.outbox_id = s.outbox_id WHERE o.artifact_id = ? AND o.op = 'RETRACT' "
            "AND s.mode = 'WAIT' AND o.state IN ('PENDING', 'FAILED_RETRYABLE', 'IN_FLIGHT') "
            "ORDER BY s.outbox_id", (aid,),
        ).fetchall():
            changed += int(outbox.escalate_link(conn, int(oid), decision_id=old,
                                                successor_id=head))
    return changed


def _retract_copies(conn: sqlite3.Connection, run_id: str, project: str, aid: str, lane: str,
                    old: str, head: str, mode: str) -> None:
    """Tombstone ``aid`` and enqueue a linked ``RETRACT`` at each destination it reached.

    A withdrawal that already existed for the same delivery (queued by a mandatory cause)
    is linked ``IMMEDIATE`` and is never turned into a ``WAIT``.
    """
    with immediate(conn):
        conn.execute(
            "UPDATE artifacts SET status = 'RETRACTED', updated_at = ? WHERE artifact_id = ?",
            (utc_now_iso(), aid),
        )
        for row in conn.execute(
            "SELECT sink_id, route_id, payload_hash FROM sink_outbox WHERE artifact_id = ? "
            "AND op = 'UPSERT' AND outbox_id IN (SELECT MAX(outbox_id) FROM sink_outbox "
            "WHERE artifact_id = ? AND op = 'UPSERT' GROUP BY sink_id, route_id)",
            (aid, aid),
        ).fetchall():
            item, created = outbox.enqueue(
                conn, row["sink_id"], aid, row["payload_hash"], op=outbox.OutboxOp.RETRACT,
                lane=lane, route_id=row["route_id"])
            outbox.link_successor(conn, item.outbox_id, run_id=run_id, project=project,
                                  decision_id=old, successor_id=head, wait=mode == "WAIT",
                                  fresh=created)


def _withdraw(conn: sqlite3.Connection, run_id: str, project: str, old: str, head: str,
              result: Outcome | None) -> Counter[str]:
    stats: Counter[str] = Counter()
    aid = artifact_id_for(project, old)
    art = conn.execute("SELECT privacy_lane, status FROM artifacts WHERE artifact_id = ?",
                       (aid,)).fetchone()
    if art is None or art["status"] == "RETRACTED":
        return stats
    mode = _precedence(conn, old, str(art["privacy_lane"]), head, result)
    if mode == "RETAIN":
        record_outcome(conn, run_id, project, old, Outcome(
            "RETAINED", "awaiting_replacement", aid, str(art["privacy_lane"]),
            {"successor": head, "hold": result.reason if result else None}))
        stats["retained"] += 1
        return stats
    _retract_copies(conn, run_id, project, aid, str(art["privacy_lane"]), old, head, mode)
    stats["retracted"] += 1
    if mode == "IMMEDIATE":
        stats["retracted_immediate"] += 1
    return stats


RECLASSIFY_PENDING = "reclassify_pending"


def _delivered(conn: sqlite3.Connection, aid: str) -> bool:
    """Some write of ``aid`` may have reached a destination and is not yet withdrawn."""
    return conn.execute(
        "SELECT 1 FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "AND state <> 'RETRACTED' AND (state IN ('IN_FLIGHT', 'COMMITTED') OR attempts > 0) "
        "LIMIT 1", (aid,),
    ).fetchone() is not None


def _owner(conn: sqlite3.Connection, project: str, aid: str,
           art_run: str | None) -> tuple[str, str] | None:
    """``(decision_id, run_id)`` whose compile produced decision artifact ``aid``."""
    if lstore.has_object(conn, OUTCOMES_TABLE):
        for did, rid in conn.execute(
            f"SELECT decision_id, run_id FROM {OUTCOMES_TABLE} WHERE artifact_id = ? "
            "AND project_key = ? ORDER BY recorded_at DESC, run_id DESC", (aid, project),
        ).fetchall():
            if artifact_id_for(project, str(did)) == aid:
                return str(did), str(rid)
    if art_run:
        for (did,) in conn.execute(
            "SELECT new_id FROM project_folds WHERE run_id = ? AND project_key = ? "
            "AND op_kind IN ('ADD_DECISION', 'SUPERSEDE') ORDER BY seq", (art_run, project),
        ).fetchall():
            if did and artifact_id_for(project, str(did)) == aid:
                return str(did), str(art_run)
    return None


def _active_decision(conn: sqlite3.Connection, decision_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        f"SELECT d.*, f.payload_json FROM {lstore.active_source(conn)} d JOIN project_folds f "
        "ON f.new_id = d.decision_id AND f.project_key = d.project_key "
        "AND f.op_kind IN ('ADD_DECISION', 'SUPERSEDE') "
        "WHERE d.decision_id = ? AND d.status = 'ACTIVE' ORDER BY f.seq LIMIT 1",
        (decision_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _withdraw_all(conn: sqlite3.Connection, store: ObjectStore, aid: str, lane: str,
                  stats: Counter[str], run_id: str) -> None:
    """Cancel unsent writes and retract every attempted copy of ``aid`` (never waits).

    The withdrawals are recorded for ``run_id`` (the restricting run) in the same
    transaction, so ``sync --run`` of that run confirms the deletion at once.
    """
    from aitopsy.sinks.ownership import Owners

    with immediate(conn):
        cancelled, retracted = outbox.retire_routes(conn, aid, lane, reason="reclassified",
                                                    owner_of=Owners(store), run_id=run_id)
    stats["reclassify_cancelled"] += cancelled
    stats["reclassify_retracts"] += retracted


def _under_classified(
    conn: sqlite3.Connection, proj: sqlite3.Connection, config: AitopsyConfig, run_id: str,
    skip: set[str],
) -> dict[str, tuple[PrivacyLane, sqlite3.Row]]:
    """Older live artifacts citing text this run's claims restrict above their lane.

    One indexed prefix range over ``artifact_evidence.span_ref`` per restricted
    conversation of the run; a candidate counts when it overlaps the cited excerpt in the
    revision the artifact cites (its digest verifies against that turn's text).
    """
    from aitopsy.evidence.projection_history import resolve_run_span

    need: dict[str, tuple[PrivacyLane, sqlite3.Row]] = {}
    contexts: dict[tuple[str, str], str | None] = {}

    def context(art_run: str, ref: str, project: str) -> str | None:
        key = (art_run, ref)
        if key not in contexts:
            try:
                contexts[key] = resolve_run_span(conn, proj, art_run, ref, project_key=project,
                                                 lane=PrivacyLane.PRIVATE).context or None
            except (AitopsyError, ValueError, sqlite3.Error):
                contexts[key] = None  # unknown revision: keep the restriction
        return contexts[key]

    for conv, entries in sorted(classification.run_floors(conn, config, run_id).items()):
        top = max(floor.rank for _span, _row, floor in entries)
        lo, hi = classification.conversation_bounds(conv)
        for art in conn.execute(
            "SELECT e.artifact_id, e.span_ref, a.privacy_lane, a.project_key, a.run_id, "
            "a.kind, a.bucket FROM artifact_evidence e JOIN artifacts a "
            "ON a.artifact_id = e.artifact_id WHERE e.span_ref >= ? AND e.span_ref < ? "
            "AND e.verified = 1 AND a.status IN ('VERIFIED', 'PUBLISHED') "
            "ORDER BY e.artifact_id, e.span_ref", (lo, hi),
        ).fetchall():
            aid, ref, project = str(art["artifact_id"]), str(art["span_ref"]), art["project_key"]
            current = lane_of(art["privacy_lane"])
            if aid in skip or art["run_id"] == run_id or top <= current.rank:
                continue
            span = classification.parse_span(ref)
            if span is None or span.conv_id != conv:
                continue
            for cspan, row, floor in entries:
                if floor.rank <= current.rank or row.get("project_key") != project:
                    continue
                if not classification.overlaps(span, cspan):
                    continue
                exact = span.turn_start == span.turn_end == cspan.turn_start == cspan.turn_end
                text = context(str(art["run_id"] or ""), ref, str(project)) if exact else None
                if text is not None and not cspan.verify(text):
                    continue  # minted against another revision of this turn
                prev = need.get(aid)
                need[aid] = (floor if prev is None else PrivacyLane.strictest(prev[0], floor),
                             art)
    return need


def _reclassify_older(
    conn: sqlite3.Connection, proj: sqlite3.Connection, store: ObjectStore,
    config: AitopsyConfig, paths: AppPaths, run_id: str, outcomes: dict[str, Outcome], *,
    sidx: SuppressionIndex, index: classification.EvidenceIndex,
) -> Counter[str]:
    """Never leave an older copy below a restriction this run's claims put on its text.

    A decision artifact that never left the queue is recompiled in place (its own run and
    evidence; the stricter lane comes from the sharers) and its looser queued writes are
    cancelled. One that may have been delivered is withdrawn at once and its decision is
    recorded ``HELD``/``reclassify_pending`` for its own run; once every withdrawal is
    confirmed a later compile recompiles it at the stricter lane. A memory map (or a copy
    without an active decision) cannot be recompiled: every copy is withdrawn.
    """
    stats: Counter[str] = Counter()
    skip = {o.artifact_id for o in outcomes.values() if o.artifact_id}
    for aid, (required, art) in sorted(_under_classified(conn, proj, config, run_id,
                                                          skip).items()):
        project, current = str(art["project_key"]), str(art["privacy_lane"])
        owner = (None if art["kind"] == "memory_map" else
                 _owner(conn, project, aid, art["run_id"]))
        dec = _active_decision(conn, owner[0]) if owner is not None else None
        if owner is None or dec is None:
            _withdraw_all(conn, store, aid, current, stats, run_id)
            stats["reclassify_withdrawn"] += 1
            continue
        did, owner_run = owner
        if _delivered(conn, aid):
            _withdraw_all(conn, store, aid, current, stats, run_id)
            record_outcome(conn, owner_run, project, did, Outcome(
                "HELD", RECLASSIFY_PENDING, aid, current,
                {"required_lane": required.value, "by_run": run_id}))
            stats[RECLASSIFY_PENDING] += 1
            continue
        stats.update(_recompile(conn, proj, store, config, paths, owner_run, dec, run_id,
                                sidx=sidx, index=index))
    for did, owner_run, project, aid in conn.execute(
        f"SELECT decision_id, run_id, project_key, artifact_id FROM {OUTCOMES_TABLE} "
        "WHERE outcome = 'HELD' AND reason = ? ORDER BY run_id, decision_id",
        (RECLASSIFY_PENDING,),
    ).fetchall() if lstore.has_object(conn, OUTCOMES_TABLE) else ():
        if not aid or _delivered(conn, str(aid)) or str(aid) in skip:
            continue  # a withdrawal is still unconfirmed
        dec = _active_decision(conn, str(did))
        if dec is not None and dec["project_key"] == project:
            stats.update(_recompile(conn, proj, store, config, paths, str(owner_run), dec,
                                    run_id, sidx=sidx, index=index))
    return stats


def _recompile(
    conn: sqlite3.Connection, proj: sqlite3.Connection, store: ObjectStore,
    config: AitopsyConfig, paths: AppPaths, owner_run: str, dec: dict[str, Any], run_id: str,
    *, sidx: SuppressionIndex, index: classification.EvidenceIndex,
) -> Counter[str]:
    """Recompile an older decision in place (its own run) and re-record its outcome."""
    stats: Counter[str] = Counter()
    result = _compile_decision(conn, proj, store, config, owner_run, dec, stats, paths=paths,
                               suppressed=sidx, index=index)
    record_outcome(conn, owner_run, dec["project_key"], dec["decision_id"], Outcome(
        result.outcome, result.reason, result.artifact_id, result.lane,
        {**result.detail, "reclassified_by": run_id}))
    out: Counter[str] = Counter({f"reclassify_{k}": v for k, v in stats.items()})
    out["reclassified"] += 1
    return out


def artifact_document(conn: sqlite3.Connection, store: ObjectStore, aid: str) -> dict[str, Any]:
    """``artifact.v1`` view of one artifact (used by schema conformity checks and sinks)."""
    row = conn.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
    evidence = conn.execute(
        "SELECT span_ref, role, verified FROM artifact_evidence WHERE artifact_id = ? "
        "ORDER BY span_ref, role",
        (aid,),
    ).fetchall()
    return {
        "schema": "artifact.v1", "artifact_id": aid, "kind": row["kind"], "title": row["title"],
        "body_hash": row["body_hash"], "privacy_lane": row["privacy_lane"],
        "bucket": row["bucket"], "project_key": row["project_key"],
        "status": row["status"], "version": int(row["version"]),
        "evidence": [{"span_ref": e[0], "role": e[1], "verified": bool(e[2])} for e in evidence],
        "synthesized_code_share": float(row["synthesized_code_share"]),
        "meta": {"payload_hash": json_hash(store.get_text(row["body_hash"]))},
    }


__all__ = [
    "Outcome",
    "artifact_document",
    "artifact_id_for",
    "compile_run",
    "record_outcome",
    "render_body",
    "run_tier0_report",
]
