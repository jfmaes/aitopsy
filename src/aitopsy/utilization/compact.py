"""``aitopsy proposals compact``: shrink the ``OPEN`` proposal backlog to actionable items.

Steps (``dry_run`` reports every decision without writing):

1. **recompute** the Tier-0 (+ fused Tier-1) proposals with canonical utilization scopes,
   corpus-wide ``D16`` valuation and the ``A3``/``A4`` repetition gate (new canonical
   proposals are inserted, surviving ``OPEN`` rows refreshed in place);
2. **supersede** ``OPEN`` proposals that are: rooted in restricted / sub-agent scopes;
   rooted only in throwaway scratch scopes; 1-off ``A3``/``A4`` skills/commands (``< 3``
   sessions or ``< 3`` episodes, ``D16`` and merges exempt); unclustered Tier-1
   ``skill``/``workflow`` claims; ``D12`` workspace-rule violations whose "command" was
   prose (no executable structure, no longer extracted); exact duplicates of a better
   proposal of the same canonical group / detector / actuator / pattern (user-scoped
   ``GLOBAL_PAIRS`` group across projects);
3. **friction noise**: friction events of restricted scopes that no surviving proposal
   cites are deleted;
4. **preview check**: every remaining ``OPEN`` proposal is compiled against its target and
   previewed (never stored, never written); a proposal that cannot compile against a
   *known* root (stored patch root, evidence ``target_root``, or a user-scoped actuator
   rooted at home) is superseded; compile failures against the caller's working
   directory are only reported (``unrooted``); preview conflicts are reported.

Rows are only ever moved ``OPEN -> SUPERSEDED`` (never deleted), proposals referenced by
an intervention are never touched, and ``evidence_json`` is never rewritten, so the
``I10`` proposal.v1 conformity check and every intervention reference stay intact.

A withdrawn proposal (:mod:`aitopsy.utilization.proposal_guard`: suppressed, restricted,
concealed or personal evidence) is never judged, kept as a duplicate keeper or compiled
for the preview check -- it stays out of every selection. Support is counted over
independent conversations (a fork's copied prefix is its owner's evidence).
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.paths import AppPaths
from aitopsy.utilization.eligibility import support_conv
from aitopsy.utilization.project_scope import EPHEMERAL, EXCLUDED, ScopeResolver
from aitopsy.utilization.rule_sources import is_executable, load_workspace_rule_predicates
from aitopsy.utilization.scoring import (
    GLOBAL_PAIRS,
    MIN_SUPPORT_EPISODES,
    MIN_SUPPORT_SESSIONS,
    SUPPORTED_ACTUATORS,
    pattern_key,
    scope_of,
)

_WORKSPACE_RULE_RE = re.compile(r"^(?:ws|ar)-[0-9a-f]{10}$")


def _literals(pattern: str) -> list[str]:
    """Literal commands back out of a :func:`rule_sources.command_pattern` regex."""
    body = re.sub(r"^\(\?<!(?:\\.|[^)])*\)", "", pattern or "")
    if body.startswith("(?:") and body.endswith(")"):
        body = body[3:-1]
    out = []
    for alt in body.split("|"):
        alt = re.sub(r"^\(\?<!\[\\w-\]\)|\(\?!\[\\w-\]\)$", "", alt).replace(r"\s+", " ")
        out.append(re.sub(r"\\(.)", r"\1", alt).strip())
    return [a for a in out if a]


class _Backlog:
    def __init__(self, conn: sqlite3.Connection, ctx: Any, resolver: ScopeResolver) -> None:
        from aitopsy.commands.proposal_compile import evidence_events
        from aitopsy.utilization.proposal_guard import ProposalGuard

        self.conn = conn
        guard = ProposalGuard.load(conn, getattr(ctx, "config", None),
                                   getattr(getattr(ctx, "paths", None), "objects_dir", None))
        rows = conn.execute(
            "SELECT * FROM utilization_proposals WHERE status = 'OPEN' "
            "ORDER BY rank_score DESC, created_at, proposal_id"
        ).fetchall()
        self.withdrawn = [str(r["proposal_id"]) for r in rows if not guard.visible(r)]
        self.rows = [r for r in rows if str(r["proposal_id"]) not in set(self.withdrawn)]
        self.events: dict[str, list[FrictionEvent]] = {  # one resolver for the whole backlog
            str(r["proposal_id"]): evidence_events(conn, r, resolver) for r in self.rows
        }
        self.pinned = {str(r[0]) for r in conn.execute(
            "SELECT DISTINCT proposal_id FROM interventions")}


def _support(events: list[FrictionEvent]) -> tuple[int, int]:
    sessions = len({support_conv(e.payload, e.conv_id) for e in events})
    episodes = len({
        str(e.payload.get("support_episode") or "") or e.episode_id
        or f"{support_conv(e.payload, e.conv_id)}:{e.span_ref.turn_start if e.span_ref else -1}"
        for e in events
    })
    return sessions, episodes


def _reason(row: sqlite3.Row, events: list[FrictionEvent], resolver: ScopeResolver,
            valid_rules: set[str]) -> str | None:
    """Why an ``OPEN`` proposal is not actionable (``None`` = keep)."""
    if not events:
        return None  # nothing to judge it by: keep (the preview check still runs)
    scopes = {resolver(scope_of(e)) if scope_of(e) != "global" else None for e in events}
    if EXCLUDED in scopes:
        return "excluded_scope"
    if scopes and scopes <= {EPHEMERAL}:
        return "ephemeral_scope"
    detector, actuator = DetectorId(row["detector_id"]), ActuatorId(row["actuator_id"])
    payloads = [e.payload for e in events]
    tier1_claims = [p for p in payloads if p.get("source") == "tier1"
                    and p.get("candidate_kind") in ("skill", "workflow")]
    if tier1_claims and not any(str(p.get("rule_id", "")).startswith("proc-")
                                for p in tier1_claims):
        return "unclustered_tier1"
    merge = any(p.get("merge_skills") or p.get("action") == "MERGE" for p in payloads)
    if actuator in SUPPORTED_ACTUATORS and detector is not DetectorId.D16 and not merge:
        sessions, episodes = _support(events)
        if sessions < MIN_SUPPORT_SESSIONS or episodes < MIN_SUPPORT_EPISODES:
            return "unsupported_one_off"
    if detector is DetectorId.D12:
        for p in payloads:
            rid = str(p.get("rule_id") or "")
            if _WORKSPACE_RULE_RE.match(rid) and rid not in valid_rules and not any(
                is_executable(lit) for lit in
                (p.get("rule_commands") or _literals(str(p.get("pattern") or "")))
            ):
                return "non_executable_rule"
    return None


def _group_key(events: list[FrictionEvent], row: sqlite3.Row, resolver: ScopeResolver
               ) -> tuple[str, ...]:
    detector, actuator = DetectorId(row["detector_id"]), ActuatorId(row["actuator_id"])
    keys = sorted({pattern_key(e) for e in events}) or [str(row["opportunity_predicate"])]
    if (detector, actuator) in GLOBAL_PAIRS:
        scope = "global"
    else:
        scopes = sorted({str(resolver(scope_of(e)) or "global") for e in events}) or ["global"]
        scope = "|".join(scopes)
    return (scope, detector.value, actuator.value, *keys)


def _preview(ctx: Any, conn: sqlite3.Connection, row: sqlite3.Row,
             events: list[FrictionEvent]) -> tuple[bool | None, str, bool]:
    """``(ok, detail, rooted)``: ``ok is None`` = cannot compile; ``rooted`` = the target
    root is known (stored patch, evidence ``target_root``, or a user-scoped actuator)
    rather than the caller's working directory."""
    from aitopsy.actuators import apply_engine
    from aitopsy.actuators.compiler_registry import compile_proposal
    from aitopsy.commands.proposal_compile import USER_SCOPED, default_root
    from aitopsy.commands.proposals_apply import patch_set_from_doc

    actuator = ActuatorId(row["actuator_id"])
    rooted = actuator in USER_SCOPED
    try:
        if row["patch_hash"]:
            store = ObjectStore(conn, overflow_dir=ctx.paths.objects_dir)
            patch_set, doc_root = patch_set_from_doc(store.get_json(row["patch_hash"]))
            rooted = rooted or bool(doc_root)
            root = Path(doc_root).expanduser() if doc_root else default_root(actuator, None)
        else:
            ev_root = next((str(e.payload["target_root"]) for e in events
                            if e.payload.get("target_root")), None)
            known = bool(ev_root and Path(ev_root).expanduser().is_dir())
            rooted = rooted or known
            root = Path(str(ev_root)).expanduser() if known else default_root(actuator, None)
            patch_set = compile_proposal(dict(row), evidence=events, target_root=root).patch_set
        result = apply_engine.preview(patch_set, root=root)
    except Exception as exc:  # any compile failure means the proposal is not applicable
        return None, f"{type(exc).__name__}: {exc}"[:200], rooted
    return bool(result.ok), ";".join(result.conflicts)[:200], rooted


def _supersede(conn: sqlite3.Connection, ids: list[str]) -> int:
    changed = 0
    with immediate(conn):
        for pid in ids:
            cur = conn.execute(
                "UPDATE utilization_proposals SET status = 'SUPERSEDED', updated_at = ? "
                "WHERE proposal_id = ? AND status = 'OPEN'", (utc_now_iso(), pid))
            changed += cur.rowcount
    return changed


def _restricted_friction(conn: sqlite3.Connection, resolver: ScopeResolver,
                         cited: set[str]) -> list[str]:
    import json

    doomed: list[str] = []
    for fid, raw, ref in conn.execute(
        "SELECT friction_id, payload_json, span_ref FROM friction_events"
    ):
        try:
            payload = json.loads(raw or "{}")
        except ValueError:
            continue
        project = payload.get("project_key") or payload.get("scope")
        if project and resolver(str(project)) == EXCLUDED and str(ref or "") not in cited:
            doomed.append(str(fid))
    return doomed


def compact_proposals(
    conn: sqlite3.Connection,
    ctx: Any,
    *,
    dry_run: bool = False,
    preview_check: bool = True,
    recompute: bool = True,
) -> dict[str, Any]:
    """Compact the ``OPEN`` backlog; ``ctx`` carries ``paths``/``config`` (CLI context)."""
    import json

    paths: AppPaths = ctx.paths
    config: AitopsyConfig = ctx.config
    report: dict[str, Any] = {"dry_run": dry_run}
    report["open_before"] = int(conn.execute(
        "SELECT COUNT(*) FROM utilization_proposals WHERE status = 'OPEN'").fetchone()[0])
    if recompute and not dry_run:
        from aitopsy.commands._common import latest_run_id
        from aitopsy.pipeline.tier0 import run_tier0_report

        tier0 = run_tier0_report(conn, paths, config, run_id=latest_run_id(conn))
        report["recomputed"] = {"sessions": tier0["sessions"],
                                "proposals": len(tier0["proposals"])}
    resolver = ScopeResolver.from_board(conn)
    backlog = _Backlog(conn, ctx, resolver)
    store = ObjectStore(conn, overflow_dir=paths.objects_dir)
    roots = [Path.cwd(), *(Path(r).expanduser() for r in config.sources.roots)]
    valid_rules = {p.rule_id for p in load_workspace_rule_predicates(roots, conn=conn,
                                                                    store=store)}
    reasons: dict[str, str] = {}
    for row in backlog.rows:
        pid = str(row["proposal_id"])
        if pid in backlog.pinned:
            continue
        why = _reason(row, backlog.events[pid], resolver, valid_rules)
        if why:
            reasons[pid] = why
    groups: dict[tuple[str, ...], list[sqlite3.Row]] = defaultdict(list)
    for row in backlog.rows:
        pid = str(row["proposal_id"])
        if pid not in reasons:
            groups[_group_key(backlog.events[pid], row, resolver)].append(row)
    for members in groups.values():
        keeper = members[0]  # rows are ordered best-first (rank, then age)
        for row in members[1:]:
            if str(row["proposal_id"]) not in backlog.pinned:
                reasons[str(row["proposal_id"])] = f"duplicate_of:{keeper['proposal_id']}"
    preview: dict[str, Any] = {"checked": 0, "ok": 0, "conflicts": [], "failed": [],
                               "unrooted": []}
    if preview_check:
        for row in backlog.rows:
            pid = str(row["proposal_id"])
            if pid in reasons:
                continue
            ok, detail, rooted = _preview(ctx, conn, row, backlog.events[pid])
            preview["checked"] += 1
            if ok is None and not rooted:
                # compiled against the caller's cwd: inconclusive, never a reason to drop
                preview["unrooted"].append({"proposal_id": pid, "error": detail})
            elif ok is None:
                preview["failed"].append({"proposal_id": pid, "error": detail})
                if pid not in backlog.pinned:
                    reasons[pid] = "preview_failed"
            elif ok:
                preview["ok"] += 1
            else:
                preview["conflicts"].append({"proposal_id": pid, "conflicts": detail})
    cited = {str(s) for r in conn.execute(
        "SELECT evidence_json FROM utilization_proposals WHERE status <> 'SUPERSEDED'")
        for s in json.loads(r[0] or "[]")} - {
        str(s) for pid in reasons for r in conn.execute(
            "SELECT evidence_json FROM utilization_proposals WHERE proposal_id = ?", (pid,))
        for s in json.loads(r[0] or "[]")}
    friction = _restricted_friction(conn, resolver, cited)
    counts = Counter(r.split(":", 1)[0] for r in reasons.values())
    if not dry_run:
        report["superseded_applied"] = _supersede(conn, sorted(reasons))
        with immediate(conn):
            for fid in friction:
                conn.execute("DELETE FROM friction_events WHERE friction_id = ?", (fid,))
    report.update({
        "superseded": dict(sorted(counts.items())),
        "superseded_ids": dict(sorted(reasons.items())[:200]),
        "withdrawn": len(backlog.withdrawn),  # left alone: never selected, never compiled
        "friction_deleted": len(friction),
        "preview": preview,
        "open_after": int(conn.execute(
            "SELECT COUNT(*) FROM utilization_proposals WHERE status = 'OPEN'").fetchone()[0]),
    })
    return report


__all__ = ["compact_proposals"]
