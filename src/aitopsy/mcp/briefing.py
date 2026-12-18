"""``aitopsy_repo_briefing`` and ``aitopsy_record_feedback`` for the bound project.

Every list is filtered to the bound project and permitted lanes *before* it is
ranked or truncated. Subjects without provable single-project provenance are
skipped (fail closed), as is anything resting on suppressed or restricted evidence:
the :class:`~aitopsy.mcp.guard.EvidenceGuard` is re-read on every call. A question or
proposal title derived from reasoning, ``meta``, hidden or truncated turns is never
offered, and one that states or denies something personal (the shared identity policy)
is offered only to a ``private`` binding.

An open question is offered only as an owner report would show it: re-proven by the
shared :class:`~aitopsy.commands.report_scope.KnowledgeProof` (strict) against its own
frozen sources -- every citation in this project, pinned by the run whose fold op cited
it, visible, undisputed and still supporting the question, and the minting
``OPEN_MYSTERY`` op recording this exact text -- at an admissible effective lane, and
whole (a question is never cut short) or not at all. Feedback never
touches Beta posteriors or retractions: it is
one idempotent ``agent_feedback`` row written in a fresh ``BEGIN IMMEDIATE``
transaction that re-checks authorization.
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import canonical_json, sha256_hex
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.mcp.guard import (
    DecisionLedger,
    EvidenceGuard,
    bucket_lanes,
    config_floors,
    names_restricted,
    personal_turn,
)
from aitopsy.mcp.spans import clip
from aitopsy.mcp.tools import MAX_NOTE, ToolContext, ToolUnavailable
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.taint import lane_of
from aitopsy.utilization.proposal_guard import ProposalGuard

MYSTERIES = 10
ALERTS = 10
PROPOSALS = 5
WINDOW_DAYS = 30
TEXT_CHARS = 512
_LANES = {lane.value: lane for lane in PrivacyLane}


def _has(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone()
    return row is not None


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _permitted(ctx: ToolContext, value: Any) -> PrivacyLane | None:
    lane = _LANES.get(str(value)) if value is not None else None
    return lane if lane is not None and lane.rank <= ctx.binding.max_lane.rank else None


def _label(ctx: ToolContext, kind: str, target_id: str,
           conn: sqlite3.Connection | None = None) -> PrivacyLane | None:
    """Lane of a decision/artifact proven to belong to the bound project, else ``None``."""
    try:
        from aitopsy.evidence.subject_scope import subject_label
    except ImportError:  # pragma: no cover - kernels without subject provenance fail closed
        return None
    label = subject_label(conn or ctx.require_board(), ctx.projection, ctx.config, kind,
                          target_id)
    if label is None or label.project_id != ctx.binding.project_key:
        return None
    return _permitted(ctx, label.lane.value)


def _subject_current(ctx: ToolContext, row: sqlite3.Row) -> bool:
    """False when the alert's subject changed since it was checked (or is unknowable)."""
    try:
        from aitopsy.pipeline.liveness import load_subject, subject_hash
    except ImportError:  # pragma: no cover
        return False
    try:
        sub = load_subject(ctx.require_board(), ctx.projection, ctx.binding.project_key,
                           str(row["target_kind"]), str(row["target_id"]))
        return sub is not None and subject_hash(sub) == row["subject_hash"]
    except (AitopsyError, sqlite3.Error, ValueError, KeyError, TypeError):
        return False


def _span_scope(ctx: ToolContext, refs: list[Any],
                conn: sqlite3.Connection | None = None) -> PrivacyLane | None:
    """Strictest lane when every ref's conversation is in the bound project, else ``None``."""
    board = conn or ctx.require_board()
    lanes: list[PrivacyLane] = []
    for raw in refs:
        try:
            conv = SpanRef.parse(str(raw)).conv_id
        except AitopsyError:
            return None
        row = board.execute("SELECT project_key, privacy_lane FROM conversations "
                            "WHERE conv_id = ?", (conv,)).fetchone()
        if row is None or row["project_key"] != ctx.binding.project_key:
            return None
        lanes.append(lane_of(row["privacy_lane"]))
    if not lanes:
        return None
    return _permitted(ctx, PrivacyLane.strictest(*lanes).value)


def _shown(ctx: ToolContext, text: Any, lane: PrivacyLane) -> PrivacyLane | None:
    """``lane`` for displayed text, ``private`` for a personal statement, else ``None``."""
    if not personal_turn(str(text or "")):
        return lane
    return PrivacyLane.PRIVATE if ctx.binding.max_lane is PrivacyLane.PRIVATE else None


def _refs(raw: Any) -> list[str] | None:
    try:
        refs = json.loads(raw or "[]")
    except ValueError:
        return None
    return [str(r) for r in refs] if isinstance(refs, list) else None


def _question_lane(ctx: ToolContext, board: sqlite3.Connection, proof: Any,
                   ledger: DecisionLedger) -> PrivacyLane | None:
    """Effective lane of a proven question, ``None`` when unknown or above the reader.

    The strictest of its folded floor (required), today's floors of its buckets, every
    cited conversation's lane, each citation's frozen and live lane, and the floor of every
    decision citing the same turns (shared evidence behind private knowledge is private).
    """
    fold = proof.fold
    floor = _LANES.get(str(fold.floor)) if fold is not None and fold.floor else None
    if floor is None:
        return None  # nothing folded says who may read it: fail closed
    lanes = [floor, *bucket_lanes(list(fold.buckets), *config_floors(ctx.config))]
    scope = _span_scope(ctx, [span.span_ref.format() for span in proof.spans], board)
    if scope is None:
        return None
    lanes.append(scope)
    for span in proof.spans:
        ref = span.span_ref
        shared = ledger.lane(ref.conv_id, ref.turn_start, ref.turn_end)
        lanes.extend((span.privacy_lane, *((shared,) if shared is not None else ())))
    return _permitted(ctx, PrivacyLane.strictest(*lanes).value)


def _mysteries(ctx: ToolContext, lanes: list[PrivacyLane],
               guard: EvidenceGuard) -> list[dict[str, Any]]:
    """Open questions an owner report would show, at most :data:`MYSTERIES`.

    At most ``EXAMINED`` rows are re-proven (bounded proof work), each reading only the
    conversations, fold ops and pins it cites plus the bound project's decision floors.
    """
    from aitopsy.commands.report_scope import EXAMINED, GuardScope, KnowledgeProof

    board, out = ctx.require_board(), []
    proof = KnowledgeProof(GuardScope(board, guard), ctx.projection, strict=True)
    ledger: DecisionLedger | None = None
    for row in board.execute(
        "SELECT mystery_id, project_key, question, created_at, span_refs_json "
        "FROM open_mysteries WHERE project_key = ? AND status = 'OPEN' "
        "ORDER BY created_at, mystery_id LIMIT ?", (ctx.binding.project_key, EXAMINED),
    ):
        proved = proof.question(row)
        if proved.reason is not None:
            continue
        if ledger is None:
            ledger = DecisionLedger.load(board, ctx.binding.project_key, ctx.config)
        lane = _question_lane(ctx, board, proved, ledger)
        if lane is not None and (proved.personal or personal_turn(row["question"])):
            lane = PrivacyLane.PRIVATE if ctx.binding.max_lane is PrivacyLane.PRIVATE else None
        text, cut = clip(str(row["question"]), TEXT_CHARS)
        if lane is None or cut or names_restricted(guard.matcher, str(row["question"])):
            continue  # a condition cut off would ask a different question
        lanes.append(lane)
        out.append({"id": row["mystery_id"], "question": text, "created_at": row["created_at"]})
        if len(out) >= MYSTERIES:
            break
    return out


def _subject_blocked(board: sqlite3.Connection, guard: EvidenceGuard, kind: str,
                     target_id: str) -> bool:
    """A suppressed decision/artifact, or one citing suppressed or restricted evidence."""
    if guard.target_blocked(kind, target_id):
        return True
    if kind == "decision":
        row = board.execute("SELECT span_refs_json FROM decision_records WHERE decision_id = ?",
                            (target_id,)).fetchone()
        refs = _refs(row[0]) if row is not None else None
    elif kind == "artifact":
        refs = [str(r[0]) for r in board.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (target_id,))]
    else:
        return True
    return refs is None or guard.refs_blocked(board, refs)


def _alerts(ctx: ToolContext, lanes: list[PrivacyLane],
            guard: EvidenceGuard) -> list[dict[str, Any]]:
    board, out = ctx.require_board(), []
    if not _has(board, "liveness_checks"):
        return out
    retract = "liveness_retractions" if _has(board, "liveness_retractions") else None
    rows = board.execute(
        "SELECT c.* FROM liveness_checks c WHERE c.project_key = ? AND NOT EXISTS ("
        "SELECT 1 FROM liveness_checks n WHERE n.project_key = c.project_key "
        "AND n.target_kind = c.target_kind AND n.target_id = c.target_id "
        "AND (n.checked_at > c.checked_at OR (n.checked_at = c.checked_at "
        "AND n.check_id > c.check_id))) ORDER BY c.checked_at DESC, c.check_id DESC",
        (ctx.binding.project_key,),
    )
    for row in rows:
        if row["status"] not in ("STALE_DRIFT", "PARTIAL_DRIFT") or not _subject_current(
            ctx, row
        ):
            continue
        if retract and board.execute(
            f"SELECT 1 FROM {retract} WHERE project_key = ? AND target_kind = ? "
            "AND target_id = ?", (row["project_key"], row["target_kind"], row["target_id"])
        ).fetchone():
            continue
        if _subject_blocked(board, guard, str(row["target_kind"]), str(row["target_id"])):
            continue
        subject = _label(ctx, str(row["target_kind"]), str(row["target_id"]))
        lane = _permitted(ctx, row["privacy_lane"])
        if subject is None or lane is None:
            continue
        lanes.extend((subject, lane))
        out.append({"target_kind": row["target_kind"], "target_id": row["target_id"],
                    "status": row["status"], "missing": row["missing_n"],
                    "checked_at": row["checked_at"]})
        if len(out) >= ALERTS:
            break
    return out


def _proposal_lane(ctx: ToolContext, row: sqlite3.Row, cols: set[str],
                   conn: sqlite3.Connection | None = None) -> PrivacyLane | None:
    try:
        refs = json.loads(row["evidence_json"] or "[]")
    except ValueError:
        return None
    by_spans = _span_scope(ctx, refs if isinstance(refs, list) else [], conn)
    if "project_key" not in cols:  # v6: only provable single-project provenance passes
        return by_spans
    if row["project_key"] != ctx.binding.project_key or by_spans is None:
        return None
    declared = _permitted(ctx, row["privacy_lane"]) if "privacy_lane" in cols else by_spans
    return None if declared is None else PrivacyLane.strictest(declared, by_spans)


def _proposals(ctx: ToolContext, lanes: list[PrivacyLane],
               guard: EvidenceGuard) -> list[dict[str, Any]]:
    board, out = ctx.require_board(), []
    cols = _cols(board, "utilization_proposals")
    proposals = ProposalGuard.load(board, ctx.config, ctx.paths.objects_dir)
    scoped = " AND project_key = ?" if "project_key" in cols else ""
    params = (ctx.binding.project_key,) if scoped else ()
    for row in board.execute(
        "SELECT * FROM utilization_proposals WHERE status IN ('OPEN', 'ACCEPTED')"
        f"{scoped} ORDER BY rank_score DESC, proposal_id", params
    ):
        refs = _refs(row["evidence_json"])
        if refs is None or guard.refs_blocked(board, refs) or guard.refs_hidden(board, refs):
            continue
        lane = _proposal_lane(ctx, row, cols)
        if lane is None or not proposals.visible(row):
            continue
        lane = _shown(ctx, row["title"], lane)
        if lane is None:
            continue
        lanes.append(lane)
        out.append({"id": row["proposal_id"], "title": clip(row["title"], TEXT_CHARS)[0],
                    "status": row["status"], "actuator_id": row["actuator_id"],
                    "rank_score": float(row["rank_score"])})
        if len(out) >= PROPOSALS:
            break
    return out


def _is_violation(row: sqlite3.Row) -> bool:
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except ValueError:
        return False
    if not isinstance(payload, dict):
        return False
    if "COVERED_BUT_VIOLATED" in (payload.get("verdict"), payload.get("coverage")):
        return True
    return row["detector_id"] == "D12" and payload.get("kind") == "RULE_VIOLATION"


def _violations(ctx: ToolContext, lanes: list[PrivacyLane], now: datetime,
                guard: EvidenceGuard) -> dict[str, int]:
    board = ctx.require_board()
    start = now - timedelta(days=WINDOW_DAYS)
    events, sessions = 0, set()
    for row in board.execute(
        "SELECT f.detector_id, f.conv_id, f.ts, f.payload_json, f.span_ref, v.privacy_lane "
        "FROM friction_events f JOIN conversations v ON v.conv_id = f.conv_id "
        "WHERE v.project_key = ? AND f.ts IS NOT NULL", (ctx.binding.project_key,)
    ):
        if guard.conversation_blocked(board, str(row["conv_id"])) or (
            row["span_ref"] and guard.ref_blocked(board, row["span_ref"])
        ):
            continue
        lane = _permitted(ctx, row["privacy_lane"])
        try:
            ts = datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00"))
        except ValueError:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        if lane is None or not start <= ts <= now or not _is_violation(row):
            continue
        lanes.append(lane)
        events += 1
        sessions.add(row["conv_id"])
    return {"days": WINDOW_DAYS, "events": events, "sessions": len(sessions)}


def repo_briefing(ctx: ToolContext) -> tuple[dict[str, Any], PrivacyLane]:
    lanes: list[PrivacyLane] = []
    now = datetime.now(UTC)
    guard = EvidenceGuard.load(ctx.require_board(), ctx.config, ctx.binding.project_key)
    if guard.project_blocked():
        raise ToolUnavailable
    payload = {
        "project_key": ctx.binding.project_key,
        "open_mysteries": _mysteries(ctx, lanes, guard),
        "stale_alerts": _alerts(ctx, lanes, guard),
        "utilization_proposals": _proposals(ctx, lanes, guard),
        "covered_but_violated": _violations(ctx, lanes, now, guard),
    }
    return payload, PrivacyLane.strictest(*lanes) if lanes else PrivacyLane.CLOUD


# -- feedback ---------------------------------------------------------------------------
def _target(ctx: ToolContext, conn: sqlite3.Connection, target_id: str
            ) -> tuple[str, PrivacyLane]:
    """``(kind, lane)`` of the single in-scope subject named ``target_id``."""
    guard = EvidenceGuard.load(conn, ctx.config, ctx.binding.project_key)
    if guard.project_blocked():
        raise ToolUnavailable
    found: list[tuple[str, PrivacyLane]] = []
    row = conn.execute(
        "SELECT p.* FROM interventions i JOIN utilization_proposals p USING (proposal_id) "
        "WHERE i.intervention_id = ?", (target_id,)).fetchone()
    if row is not None:
        refs = _refs(row["evidence_json"])
        lane = _proposal_lane(ctx, row, _cols(conn, "utilization_proposals"), conn)
        if (lane is not None and refs is not None and not guard.refs_blocked(conn, refs)
                and not guard.refs_hidden(conn, refs)
                and ProposalGuard.load(conn, ctx.config, ctx.paths.objects_dir).visible(row)):
            found.append(("intervention", lane))
    if conn.execute("SELECT 1 FROM decision_records WHERE decision_id = ? AND project_key = ?",
                    (target_id, ctx.binding.project_key)).fetchone():
        lane = _label(ctx, "decision", target_id, conn)
        if lane is not None and not _subject_blocked(conn, guard, "decision", target_id):
            found.append(("decision", lane))
    art = conn.execute("SELECT project_key, privacy_lane, status FROM artifacts "
                       "WHERE artifact_id = ?", (target_id,)).fetchone()
    if art is not None and art["project_key"] == ctx.binding.project_key and art["status"] in (
        "VERIFIED", "PUBLISHED"
    ):
        lane = _label(ctx, "artifact", target_id, conn)
        declared = _permitted(ctx, art["privacy_lane"])
        if (lane is not None and declared is not None
                and not _subject_blocked(conn, guard, "artifact", target_id)):
            found.append(("artifact", PrivacyLane.strictest(lane, declared)))
    if len(found) != 1:
        raise ToolUnavailable  # missing, unauthorized, and ambiguous look identical
    return found[0]


def clean_note(note: str) -> str:
    text = unicodedata.normalize("NFC", note).strip()
    text = sanitize(text, hosts=True, secrets=True).text[:MAX_NOTE].strip()
    if residual_findings(text, hosts=True, secrets=True):
        raise ToolUnavailable
    return text


def record_feedback(ctx: ToolContext, target_id: str, verdict: str, note: str
                    ) -> tuple[dict[str, Any], PrivacyLane]:
    clean = clean_note(note)
    kind, lane = _target(ctx, ctx.require_board(), target_id)
    lane = PrivacyLane.strictest(lane, ctx.binding.max_lane)
    project = ctx.binding.project_key
    feedback_id = sha256_hex(canonical_json(
        [project, lane.value, kind, target_id, verdict, clean]))
    recorded = False
    conn = ctx.open_board_rw()
    if conn is None:
        raise ToolUnavailable
    try:
        if _has(conn, "agent_feedback"):
            with immediate(conn):
                if _target(ctx, conn, target_id)[0] != kind:
                    raise ToolUnavailable
                cur = conn.execute(
                    "INSERT OR IGNORE INTO agent_feedback (feedback_id, project_key, "
                    "privacy_lane, target_kind, target_id, verdict, note, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (feedback_id, project, lane.value, kind, target_id, verdict, clean,
                     (ctx.clock or utc_now_iso)()),
                )
                recorded = cur.rowcount == 1
    finally:
        conn.close()
    return {"feedback_id": feedback_id, "target_id": target_id, "verdict": verdict,
            "recorded": recorded}, lane


__all__ = ["clean_note", "record_feedback", "repo_briefing"]
