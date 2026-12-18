"""Zero-LLM Tier-0 utilization report (fused with Tier-1 Map semantics when available)
and ``COVERED_BUT_VIOLATED`` friction proposals.

Proposals are ranked over canonical utilization scopes (:mod:`aitopsy.utilization.project_scope`)
and persisted idempotently: a new proposal is inserted, and an ``OPEN`` one is refreshed in
place (``project_key``, ``privacy_lane``, ``rank_score``, ``evidence_json``,
``observation_spec_json``) so a recompute never leaves stale scope or evidence behind.
Proposals in any other status are history and are never rewritten. Equivalent skill
proposals consolidate onto one keeper (an id already on the board first); an ``OPEN`` row
of an absorbed duplicate is superseded, an applied one is never touched.

Withdrawn, personal or non-user evidence never becomes a ``COVERED_BUT_VIOLATED`` rule
patch: :func:`violation_events` skips suppressed/restricted spans, personal claims and
candidates whose cited turns the user did not type, and every stored patch document records
the evidence it was compiled from (``evidence``) so a reader can withdraw it later. Run-time
compilation passes the operator's own config, so its restrictions apply as well: a verdict
whose evidence, project, claim or target rule file is restricted is skipped before that
file is read or any patch is made.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aitopsy.actuators import RuleBlock, patch_rules
from aitopsy.actuators.rules_patcher import read_target_text
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.interventions import create_proposal, record_friction
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.change import PatchSet
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.errors import AitopsyError
from aitopsy.paths import AppPaths
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.store_diff import plan_roots
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import is_unknown_compartment, join_lanes, lane_of
from aitopsy.utilization import (
    DetectorContext,
    extract_features,
    load_board_sessions,
    load_workspace_rule_predicates,
    rank_proposals,
    run_detectors,
    tier0_metrics,
)
from aitopsy.utilization.board_sessions import scan_roots, workspace_dirs
from aitopsy.utilization.customization_audit import customization_events
from aitopsy.utilization.project_scope import ScopeResolver
from aitopsy.utilization.scoring import RankedProposal, scope_of


def _merge_unique(base: list[FrictionEvent], extra: list[FrictionEvent]) -> list[FrictionEvent]:
    seen = {e.friction_id for e in base}
    return [*base, *(e for e in extra if e.friction_id not in seen)]


def proposal_scope(
    conn: sqlite3.Connection, ranked: RankedProposal, events: list[FrictionEvent]
) -> tuple[str | None, str | None]:
    """``(project_key, privacy_lane)`` of the *full* contributing group, else ``(None, None)``.

    Scope is established only from the conversations' own provenance: every
    contributing conversation must be known and share one named project (and agree
    with any detector-declared scope); mixed or unscoped groups stay ``NULL``.
    """
    evidence_ids = set(ranked.friction_ids)
    conv_ids = sorted(set(ranked.conv_ids) or {
        e.conv_id for e in events if e.friction_id in evidence_ids})
    if not conv_ids:
        return None, None
    rows: list[sqlite3.Row] = []
    for i in range(0, len(conv_ids), 400):
        batch = conv_ids[i : i + 400]
        marks = ",".join("?" for _ in batch)
        rows.extend(conn.execute(
            "SELECT conv_id, project_key, privacy_lane FROM conversations "
            f"WHERE conv_id IN ({marks})",
            batch,
        ).fetchall())
    if len(rows) != len(conv_ids):
        return None, None
    projects = {r["project_key"] for r in rows}
    if len(projects) != 1 or is_unknown_compartment(next(iter(projects))):
        return None, None
    project = str(next(iter(projects)))
    declared = {scope_of(e) for e in events if e.friction_id in evidence_ids}
    if declared - {"global", project}:
        return None, None
    return project, join_lanes(*(lane_of(r["privacy_lane"]) for r in rows)).value


def _refresh_open(conn: sqlite3.Connection, ranked: RankedProposal, project: str | None,
                  lane: str | None, spec: dict | None) -> bool:
    """Update an ``OPEN`` proposal's scope/score/evidence/spec in place."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(utilization_proposals)")}
    sets = ["rank_score = ?", "evidence_json = ?", "updated_at = ?"]
    params: list[Any] = [ranked.score,
                         json.dumps([str(s) for s in ranked.proposal.evidence]), utc_now_iso()]
    if {"project_key", "privacy_lane", "observation_spec_json"} <= cols:
        sets += ["project_key = ?", "privacy_lane = ?", "observation_spec_json = ?"]
        params += [project, lane, json.dumps(spec, sort_keys=True) if spec else None]
    with immediate(conn):
        cur = conn.execute(
            f"UPDATE utilization_proposals SET {', '.join(sets)} "
            "WHERE proposal_id = ? AND status = 'OPEN'", (*params, ranked.proposal.proposal_id),
        )
    return cur.rowcount == 1


def _supersede_absorbed(conn: sqlite3.Connection, ids: set[str]) -> int:
    """``OPEN`` duplicates folded into a keeper become history (never applied rows)."""
    changed = 0
    if not ids:
        return 0
    with immediate(conn):
        for pid in sorted(ids):
            changed += conn.execute(
                "UPDATE utilization_proposals SET status = 'SUPERSEDED', updated_at = ? "
                "WHERE proposal_id = ? AND status = 'OPEN' AND proposal_id NOT IN "
                "(SELECT proposal_id FROM interventions)", (utc_now_iso(), pid),
            ).rowcount
    return changed


def persist_proposals(conn: sqlite3.Connection, events: list[FrictionEvent]) -> list[dict]:
    positions: dict[str, list[int]] = defaultdict(list)
    for pos, event in enumerate(events):
        record_friction(conn, event)
        positions[event.friction_id].append(pos)
    out = []
    resolver = ScopeResolver.from_board(conn)
    existing = {str(r[0]) for r in conn.execute(
        "SELECT proposal_id FROM utilization_proposals WHERE status <> 'SUPERSEDED'")}
    ranking = rank_proposals(events, scope_resolver=resolver, prefer=existing)
    _supersede_absorbed(conn, {pid for r in ranking for pid in r.absorbed})
    for ranked in ranking:
        proposal = ranked.proposal
        # Preserve source order and all contributors even if two rows share an ID.
        indices = sorted(pos for fid in set(ranked.friction_ids) for pos in positions[fid])
        members = [events[pos] for pos in indices]
        patch = next((e.payload["patch_hash"] for e in members if e.payload.get("patch_hash")),
                     None)
        if patch:
            proposal = dataclasses.replace(proposal, patch_hash=str(patch))
        exists = conn.execute(
            "SELECT status FROM utilization_proposals WHERE proposal_id = ?",
            (proposal.proposal_id,),
        ).fetchone()
        if proposal.evidence and (exists is None or exists[0] == "OPEN"):
            project, lane = proposal_scope(conn, ranked, members)
            spec = dict(ranked.observation_spec or {}) or None
            if spec is not None:
                spec["project_key"] = project
            if exists is None:
                create_proposal(conn, proposal, rank_score=ranked.score, project_key=project,
                                privacy_lane=lane, observation_spec=spec)
            else:
                _refresh_open(conn, ranked, project, lane, spec)
        out.append({"proposal_id": proposal.proposal_id, "title": proposal.title,
                    "detector": proposal.detector.value, "actuator": proposal.actuator.value,
                    "score": ranked.score, "patch_hash": proposal.patch_hash})
    return out


def _fuse_tier1(
    conn: sqlite3.Connection, sessions: list, events: list[FrictionEvent], run_id: str,
    config: AitopsyConfig | None = None,
) -> list[FrictionEvent]:
    """Tier-0 events plus Tier-1 Map semantics (``utilization.tier1_bridge``) when present."""
    try:
        from aitopsy.utilization.tier1_bridge import fuse_tier1_events
    except ImportError:
        return events
    try:
        fused = fuse_tier1_events(conn, sessions, tier0=events, run_id=run_id,
                                  scope_resolver=ScopeResolver.from_board(conn), config=config)
    except (AitopsyError, sqlite3.Error, TypeError, ValueError, KeyError):
        return events
    return list(fused) if len(fused) >= len(events) else events


def _claim_key(claim: Any) -> str:
    return " ".join(str(claim or "").lower().split())


def _patched_violations(conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    """Candidate ids + claims already covered by a patch-carrying ``COVERED_BUT_VIOLATED`` D12."""
    cids: set[str] = set()
    claims: set[str] = set()
    for (raw,) in conn.execute(
        "SELECT payload_json FROM friction_events WHERE detector_id = 'D12'"
    ):
        try:
            payload = json.loads(raw or "{}")
        except ValueError:
            continue
        if payload.get("kind") != "RULE_VIOLATION" or not payload.get("patch_hash"):
            continue
        if payload.get("candidate_id"):
            cids.add(str(payload["candidate_id"]))
        if payload.get("claim"):
            claims.add(_claim_key(payload["claim"]))
    return cids, claims


def _drop_covered(conn: sqlite3.Connection, events: list[FrictionEvent]) -> list[FrictionEvent]:
    """Tier-1 rule events whose claim a patched D12 proposal already covers (no duplicates)."""
    cids, claims = _patched_violations(conn)
    if not cids and not claims:
        return events
    return [
        e for e in events
        if e.payload.get("source") != "tier1" or e.payload.get("patch_hash") or not (
            str(e.payload.get("candidate_id") or "") in cids
            or _claim_key(e.payload.get("claim")) in claims
        )
    ]


def run_tier0_report(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *, run_id: str | None = None
) -> dict[str, Any]:
    """Zero-LLM Tier-0 utilization metrics + detector proposals (persisted, idempotent)."""
    proj = open_run_projection(paths)
    try:
        sessions = load_board_sessions(conn, proj, run_id=run_id, config=config)
    finally:
        proj.close()
    corpus = [extract_features(s) for s in sessions]
    totals: Counter[str] = Counter()
    for feats in corpus:
        totals.update(tier0_metrics(feats))
    store = ObjectStore(conn, overflow_dir=paths.objects_dir)
    matcher = matcher_for(config)  # the operator's restrictions: never read, never scanned
    roots = scan_roots([
        Path.cwd(),
        *(Path(r).expanduser() for r in config.sources.roots),
        *(Path(r).expanduser() for r in (plan_roots(conn, run_id) if run_id else ())),
        *workspace_dirs(conn, matcher=matcher),
    ], matcher)
    rules = load_workspace_rule_predicates(roots, conn=conn, store=store, matcher=matcher)
    events = run_detectors(corpus, DetectorContext(rules=rules))
    custom = customization_events(roots, corpus)
    if custom:
        events = _merge_unique(events, custom)
    tier1 = 0
    if run_id is not None:
        fused = _drop_covered(conn, _fuse_tier1(conn, sessions, events, run_id, config))
        tier1, events = max(0, len(fused) - len(events)), fused
    proposals = persist_proposals(conn, events)
    n = max(1, len(sessions))
    return {
        "run_id": run_id,
        "sessions": len(sessions),
        "rules": len(rules),
        "metrics": {k: round(v / n, 4) for k, v in sorted(totals.items())},
        "friction_events": len(events),
        "customization_events": len(custom),
        "tier1_events": tier1,
        "proposals": proposals,
        "llm_calls": 0,
    }


def _store_patch_set(store: ObjectStore, patch_set: PatchSet, root: str,
                     evidence: list[str] | None = None) -> str:
    doc = {
        "format": "aitopsy.patchset.v1",
        "patch_set_id": patch_set.patch_set_id,
        "proposal_id": patch_set.proposal_id,
        "context_token_delta": patch_set.context_token_delta,
        "root": root,
        "evidence": sorted(set(evidence or ())),
        "patches": [
            {
                "target": p.target,
                "op": p.op.value,
                "base_hash": p.base_hash,
                "new_hash": p.new_hash,
                "unified_diff": p.unified_diff,
            }
            for p in patch_set.patches
        ],
    }
    return store.put_json(doc, kind="patchset")


def _target_restricted(v: dict[str, Any], matcher: Any) -> bool:
    """The verdict's project, claim or instruction file names a restricted workspace.

    Judged before the file is read: its path tokens, then the git identity (linked
    worktree, remotes) of the checkout holding it. An unknowable identity is restricted.
    """
    from aitopsy.mcp.guard import names_restricted
    from aitopsy.mcp.scope import git_worktree_root

    project = v.get("project_key")
    if (project and matcher.match_key(str(project))) or names_restricted(
            matcher, str(v.get("claim") or "")):
        return True
    raw = v.get("target_path")
    if not raw:
        return False
    try:
        path = Path(str(raw))
        if matcher.match_path(str(path)):
            return True
        root = git_worktree_root(path.parent)
        return root is not None and matcher.workspace_reason(str(root)) is not None
    except (OSError, ValueError, RuntimeError):
        return True


def _violation_ineligible(conn: sqlite3.Connection | None, cid: str, v: dict[str, Any],
                         guard: Any) -> str | None:
    """Why a ``COVERED_BUT_VIOLATED`` verdict may not become a rule patch (``None``: may)."""
    from aitopsy.utilization.eligibility import ineligible_reason

    bucket: Any = None
    authors: list[str] | None = None
    if conn is not None:
        if guard is not None and guard.ref_blocked(conn, v["span_ref"]):
            return "evidence_withdrawn"
        row = conn.execute("SELECT bucket FROM candidates WHERE candidate_id = ?",
                           (cid,)).fetchone() if _has_column(conn, "candidates", "bucket") else None
        bucket = row[0] if row is not None else None
        span = SpanRef.parse(v["span_ref"])
        authors = [str(r[0]) for r in conn.execute(
            "SELECT author_kind FROM events WHERE conv_id = ? AND turn_index BETWEEN ? AND ?",
            (span.conv_id, span.turn_start, span.turn_end))]
        if not authors:
            authors = None  # no board events at all (a detached diff): authorship unknown
        elif len(authors) != span.turn_end - span.turn_start + 1:
            authors = []  # a partly missing span is never a user instruction
    return ineligible_reason(str(v.get("claim") or ""), bucket=bucket, authors=authors)


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return column in {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def violation_events(diff: dict[str, Any], store: ObjectStore, *,
                     config: AitopsyConfig | None = None) -> list[FrictionEvent]:
    """``COVERED_BUT_VIOLATED`` claims become D12 friction with an A2 rules patch preview.

    The rule id is scoped to the instruction *file* (its store-diff item id carries a path
    digest), so same-named files in different workspaces never collide. ``config`` carries
    the operator's restrictions (``[privacy].restricted_terms``; without it only the
    built-in floor applies): withdrawn or restricted evidence, and a restricted project,
    claim or target file, is skipped before the target is read or a patch is created.
    """
    from aitopsy.mcp.guard import EvidenceGuard

    events = []
    conn = getattr(store, "conn", None)
    guard = EvidenceGuard.load(conn, config, "") if conn is not None else None
    matcher = guard.matcher if guard is not None else matcher_for(config)
    for cid, v in sorted(diff.get("verdicts", {}).items()):
        if v["verdict"] != "COVERED_BUT_VIOLATED":
            continue
        if _violation_ineligible(conn, cid, v, guard) is not None:
            continue  # withdrawn, personal or not typed by the user: never a rule patch
        if _target_restricted(v, matcher):
            continue  # restricted: its rule file is never read, no patch is made
        span = SpanRef.parse(v["span_ref"])
        rule_id = "aitopsy-" + hashlib.sha256(str(v["target"]).encode()).hexdigest()[:10]
        payload: dict[str, Any] = {
            "rule_id": rule_id, "kind": "RULE_VIOLATION", "verdict": "COVERED_BUT_VIOLATED",
            "escalation": "emphasized_rule", "span_ref": span.format(),
            "candidate_id": cid, "claim": str(v.get("claim") or "")[:300],
        }
        target = v.get("target_path")
        if target and str(target).endswith(".md"):
            target_path = Path(str(target))
            try:
                current = read_target_text(target_path)  # CRLF-safe: base_hash == raw bytes
                if current is None:
                    raise FileNotFoundError(str(target_path))
                result = patch_rules(
                    target_path.name, current,
                    [RuleBlock(rule_id, (f"IMPORTANT: {v['claim']}"[:300],), 1.0, (span,))],
                    proposal_id=f"cbv-{rule_id}",
                )
                payload["patch_hash"] = _store_patch_set(
                    store, result.compiled.patch_set, str(target_path.resolve().parent),
                    [span.format()],
                )
            except (AitopsyError, OSError, ValueError):
                pass
        events.append(FrictionEvent(
            "fx_" + hashlib.sha256(f"D12:{cid}".encode()).hexdigest()[:20], DetectorId.D12,
            v["conv_id"], 0.8, span_ref=span, payload=payload,
        ))
    return events


__all__ = ["persist_proposals", "proposal_scope", "run_tier0_report", "violation_events"]
