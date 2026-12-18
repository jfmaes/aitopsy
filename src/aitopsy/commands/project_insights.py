"""Project & AI-usage intelligence aggregation for ``aitopsy report --full``.

Every channel honours withdrawal and the operator's current restrictions
(:mod:`aitopsy.commands.report_scope`): suppressed or restricted conversations are not
counted; a restricted project -- its key or a workspace its conversations recorded --
gets no digest, count line, proposal or customization finding, and its workspace is never
scanned; an active decision or open question is listed only while the evidence it cites
still proves it (anything else is withheld under a fixed reason code, never deleted); and
a proposal resting on withdrawn, concealed or personal evidence
(:mod:`aitopsy.utilization.proposal_guard`) appears in no project digest or skill table.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.liveness_store import active_source
from aitopsy.commands._common import latest_run_id
from aitopsy.commands.report_scope import (
    EXAMINED,
    KnowledgeProof,
    ReportView,
    proof_projection,
    proven,
)
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.store_diff import plan_roots
from aitopsy.utilization.board_sessions import (
    event_meta,
    load_board_sessions,
    scan_roots,
    workspace_dirs,
)
from aitopsy.utilization.customization_audit import audit_customizations
from aitopsy.utilization.features import Session
from aitopsy.utilization.proposal_guard import ProposalGuard

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

_EXCL = "('EXCLUDED_DUPLICATE_LINEAGE', 'EXCLUDED_DUPLICATE_PREFIX', 'EXCLUDED_USER')"


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone() is not None


def _active_convs(conn: sqlite3.Connection, run_id: str | None) -> list[dict[str, Any]]:
    cols = _cols(conn, "conversations")
    fields = ["c.conv_id", "c.project_key", "c.turn_count"]
    fields.extend(f"c.{c}" for c in ("harness", "model", "started_at") if c in cols)
    sql = f"SELECT {', '.join(fields)} FROM conversations c"
    params: tuple[Any, ...] = ()
    if run_id is not None:
        sql += (
            f" LEFT JOIN chat_ledger l ON l.conv_id = c.conv_id AND l.run_id = ? "
            f"WHERE l.state IS NULL OR l.state NOT IN {_EXCL}"
        )
        params = (run_id,)
    return [dict(r) for r in conn.execute(sql + " ORDER BY c.conv_id", params)]


def _ai_usage(
    conn: sqlite3.Connection, convs: list[dict[str, Any]], run_id: str | None
) -> dict[str, Any]:
    d_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"D8": 0, "D9": 0})
    for cid, det, cnt in conn.execute(
        "SELECT conv_id, detector_id, COUNT(*) FROM friction_events "
        "WHERE detector_id IN ('D8', 'D9') GROUP BY conv_id, detector_id"
    ):
        d_counts[str(cid)][str(det)] = int(cnt)
    by_harness: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    by_day: dict[str, dict[str, int]] = {}
    for c in convs:
        turns = int(c.get("turn_count") or 0)
        h = str(c.get("harness") or "unknown")
        m = str(c.get("model") or "unknown")
        day = str(c["started_at"])[:10] if c.get("started_at") else "unknown"
        for target, key in ((by_harness, h), (by_day, day)):
            entry = target.setdefault(key, {"sessions": 0, "turns": 0})
            entry["sessions"] += 1
            entry["turns"] += turns
        bm = by_model.setdefault(m, {"sessions": 0, "turns": 0, "d8": 0, "d9": 0})
        bm["sessions"] += 1
        bm["turns"] += turns
        bm["d8"] += d_counts[c["conv_id"]]["D8"]
        bm["d9"] += d_counts[c["conv_id"]]["D9"]
    counted = {str(c["conv_id"]) for c in convs}  # withdrawn conversations are not counted
    eps: dict[tuple[str, int], tuple[str, str]] = {
        (str(r["conv_id"]), int(r["turn_start"])): (
            str(r["task_class"] or "unclassified"), str(r["outcome"] or "unknown")
        )
        for r in conn.execute("SELECT conv_id, turn_start, outcome, task_class FROM episodes")
        if str(r["conv_id"]) in counted
    }
    if _has_table(conn, "episode_annotations"):
        sql = "SELECT conv_id, turn_start, outcome, task_class FROM episode_annotations"
        params = (run_id,) if run_id is not None else ()
        for r in conn.execute(sql + (" WHERE run_id = ?" if run_id is not None else ""), params):
            if str(r["conv_id"]) not in counted:
                continue
            key = (str(r["conv_id"]), int(r["turn_start"]))
            ptc, pout = eps.get(key, ("unclassified", "unknown"))
            eps[key] = (str(r["task_class"] or ptc), str(r["outcome"] or pout))
    by_task: dict[str, dict[str, int]] = {}
    for tc, out in eps.values():
        bt = by_task.setdefault(
            tc, {"episodes": 0, "resolved": 0, "partial": 0, "abandoned": 0, "unknown": 0}
        )
        bt["episodes"] += 1
        bt[out if out in bt else "unknown"] += 1
    return {
        "by_harness": dict(sorted(by_harness.items())),
        "by_model": dict(sorted(by_model.items())),
        "by_task_class": dict(sorted(by_task.items())),
        "by_day": dict(sorted(by_day.items())),
    }


def _projects(conn: sqlite3.Connection, convs: list[dict[str, Any]], guard: ProposalGuard,
              view: ReportView, proof: KnowledgeProof) -> dict[str, Any]:
    """Per-project digest of everything still eligible; a restricted project is left out.

    Active decisions and open questions are re-proven against the evidence they cite
    (:class:`~aitopsy.commands.report_scope.KnowledgeProof`); each one that is not is
    counted under ``withheld`` by reason code instead of being shown.
    """
    has_art_proj = "project_key" in _cols(conn, "artifacts")
    keys: set[str] = {str(c["project_key"]) for c in convs if c.get("project_key")}
    queries = [
        "SELECT DISTINCT project_key FROM decision_records WHERE project_key IS NOT NULL",
        "SELECT DISTINCT project_key FROM open_mysteries WHERE project_key IS NOT NULL",
    ]
    if has_art_proj:
        queries.append("SELECT DISTINCT project_key FROM artifacts WHERE project_key IS NOT NULL")
    for sql in queries:
        keys.update(str(r[0]) for r in conn.execute(sql))
    if not keys and convs:
        keys.add("unassigned")
    out: dict[str, Any] = {}
    for pk in sorted(keys):
        if view.project_hidden(pk):
            view.withheld["projects"] += 1
            continue
        p_convs = [c for c in convs if (c.get("project_key") or "unassigned") == pk]
        decisions, held_decisions = proven(conn.execute(
            f"SELECT decision_id, project_key, statement, span_refs_json FROM "
            f"{active_source(conn)} WHERE project_key = ? AND status = 'ACTIVE' "
            "ORDER BY created_at, decision_id LIMIT ?", (pk, EXAMINED),
        ), proof.decision)
        mysteries, held_mysteries = proven(conn.execute(
            "SELECT mystery_id, project_key, question, span_refs_json FROM open_mysteries "
            "WHERE project_key = ? AND status = 'OPEN' ORDER BY created_at, mystery_id "
            "LIMIT ?", (pk, EXAMINED),
        ), proof.mystery)
        art_cnt = conn.execute(
            "SELECT COUNT(*) FROM artifacts WHERE project_key = ? AND status <> 'RETRACTED'", (pk,)
        ).fetchone()[0] if has_art_proj else 0
        props: list[dict[str, Any]] = []
        for r in conn.execute(
            "SELECT * FROM utilization_proposals WHERE status IN ('OPEN', 'ACCEPTED') "
            "AND title LIKE ? ORDER BY rank_score DESC, proposal_id", (f"%[{pk}]%",),
        ):
            if view.proposal_hidden(r, guard):
                continue
            props.append({k: r[k] for k in ("proposal_id", "detector_id", "actuator_id",
                                            "title", "rank_score", "status")})
            if len(props) >= 5:
                break
        withheld = {name: held for name, held in (("active_decisions", held_decisions),
                                                  ("open_mysteries", held_mysteries)) if held}
        out[pk] = {
            "sessions": len(p_convs),
            "harnesses": sorted({str(c["harness"]) for c in p_convs if c.get("harness")}),
            "models": sorted({str(c["model"]) for c in p_convs if c.get("model")}),
            "active_decisions": decisions, "open_mysteries": mysteries,
            "artifacts_count": int(art_cnt), "top_proposals": props, "withheld": withheld,
        }
    return out


def _reuse_and_skills(conn: sqlite3.Connection, guard: ProposalGuard,
                      view: ReportView) -> dict[str, Any]:
    cols = _cols(conn, "artifacts")
    bcol = "bucket" if "bucket" in cols else "NULL AS bucket"
    pcol = "project_key" if "project_key" in cols else "NULL AS project_key"
    rows = [r for r in conn.execute(
        f"SELECT kind, {bcol}, {pcol} FROM artifacts WHERE status <> 'RETRACTED'"
    ) if not view.project_hidden(r[2])]
    skill_props: list[dict[str, Any]] = []
    for r in conn.execute(
        "SELECT * FROM utilization_proposals WHERE detector_id = 'D2' "
        "OR actuator_id IN ('A3', 'A4') ORDER BY rank_score DESC, proposal_id"
    ):
        if view.proposal_hidden(r, guard):
            continue  # withdrawn or restricted evidence never reaches the skill table
        refs = [str(x) for x in json.loads(r["evidence_json"] or "[]")]
        eps = 0
        if refs:
            marks = ", ".join("?" for _ in refs)
            ep_rows = conn.execute(
                f"SELECT conv_id, episode_id, span_ref FROM friction_events "
                f"WHERE detector_id = ? AND span_ref IN ({marks})",
                (r["detector_id"], *refs),
            ).fetchall()
            eps = len({er["episode_id"] or f"{er['conv_id']}:{er['span_ref']}" for er in ep_rows})
        skill_props.append({
            "proposal_id": r["proposal_id"], "detector_id": r["detector_id"],
            "actuator_id": r["actuator_id"], "title": r["title"], "status": r["status"],
            "rank_score": r["rank_score"],
            "evidence_count": len(refs), "episodes": eps or len(refs),
        })
    return {
        "artifacts_total": len(rows),
        "artifacts_by_kind": dict(sorted(Counter(str(r[0]) for r in rows).items())),
        "artifacts_by_bucket": dict(
            sorted(Counter(str(r[1] or "unbucketed") for r in rows).items())
        ),
        "skill_proposals": skill_props,
    }


def _stub_sessions(conn: sqlite3.Connection, convs: list[dict[str, Any]]) -> list[Session]:
    has_meta = "meta_json" in _cols(conn, "events")
    out: list[Session] = []
    for c in convs:
        cid = c["conv_id"]
        evs = tuple(
            CanonicalEvent(
                str(e["event_id"]), cid, int(e["turn_index"]), AuthorKind(e["author_kind"]),
                MessageKind(e["message_kind"]),
                (ContentBlock(MessageKind(e["message_kind"]), "",
                              meta=event_meta(e["meta_json"]) if has_meta else {}),),
                e["ts"],
            )
            for e in conn.execute(
                "SELECT * FROM events WHERE conv_id = ? ORDER BY turn_index", (cid,)
            )
        )
        out.append(Session(
            cid, evs, project_key=c.get("project_key"), harness=c.get("harness"),
            model=c.get("model"), day=str(c["started_at"])[:10] if c.get("started_at") else None,
        ))
    return out


_FINDINGS = (("skills", "skill"), ("mcp_servers", "mcp"), ("plugins", "plugin"))


def _visible_audit(audit: dict[str, Any], view: ReportView) -> dict[str, Any]:
    """Customization findings minus any naming a restricted workspace, path or term.

    Restricted roots were never scanned; this catches an unrestricted root's file that
    names one, and every recommendation about a finding that was left out.
    """
    out = dict(audit)
    dropped: dict[str, set[str]] = defaultdict(set)
    for key, kind in _FINDINGS:
        kept = []
        for item in audit.get(key) or ():
            if view.value_hit(item):
                dropped[kind].add(str(item.get("name")))
            else:
                kept.append(item)
        out[key] = kept
    recs = [r for r in audit.get("recommendations") or ()
            if not view.value_hit(r) and not set(map(str, r.get("targets") or ())) & dropped[
                str(r.get("target_type"))]]
    view.drop(sum(len(names) for names in dropped.values())
              + len(audit.get("recommendations") or ()) - len(recs))
    out["recommendations"] = recs
    return out


def collect_insights(
    conn: sqlite3.Connection, *, ctx: CommandContext | None = None,
    view: ReportView | None = None,
) -> dict[str, Any]:
    """Build ``ai_usage``, ``projects``, ``reuse_and_skills``, and ``customization_hygiene``.

    ``view`` is the report's :class:`~aitopsy.commands.report_scope.ReportView` (loaded from
    ``ctx`` when omitted): the operator's restrictions and every recorded withdrawal.
    """
    run_id = latest_run_id(conn)
    config = ctx.config if ctx else None
    objects = ctx.paths.objects_dir if ctx else None
    view = view if view is not None else ReportView.load(conn, config, objects)
    guard = ProposalGuard.load(conn, config, objects)
    convs = [c for c in _active_convs(conn, run_id)
             if not view.conversation_hidden(str(c["conv_id"]))]
    roots = scan_roots([
        Path.cwd(),
        *(Path(r).expanduser() for r in (ctx.config.sources.roots if ctx else ())),
        *(Path(r).expanduser() for r in (plan_roots(conn, run_id) if run_id else ())),
        *workspace_dirs(conn, matcher=view.matcher),
    ], view.matcher)
    proj_path = ctx.paths.state_dir / "projection.sqlite" if ctx else None
    if proj_path is not None and proj_path.is_file():
        proj = open_projection(proj_path)
        try:
            sessions = load_board_sessions(conn, proj, run_id=run_id, config=config)
        finally:
            proj.close()
    else:
        sessions = _stub_sessions(conn, convs)
    sessions = [s for s in sessions if not view.conversation_hidden(s.conv_id)]
    audit = _visible_audit(audit_customizations(roots, sessions), view)
    actions = Counter(r["action"] for r in audit["recommendations"])
    with proof_projection(proj_path) as proof_proj:
        projects = _projects(conn, convs, guard, view, KnowledgeProof(view, proof_proj))
    return {
        "ai_usage": _ai_usage(conn, convs, run_id), "projects": projects,
        "reuse_and_skills": _reuse_and_skills(conn, guard, view),
        "customization_hygiene": {
            **audit,
            "summary": {
                "skills": len(audit["skills"]), "mcp_servers": len(audit["mcp_servers"]),
                "plugins": len(audit["plugins"]),
                "recommendations_by_action": dict(sorted(actions.items())),
            },
        },
    }


__all__ = ["collect_insights"]
