"""Read-only review of what one frozen run did not turn into knowledge (``review-loss``).

Every number answers "where did material of this run go?" without returning transcript
text, claims, prompts or terms. Nothing is created, migrated or written: the board and the
projection are opened read-only and older boards (schema ``009`` included) are read in
place. Tables a board does not have yet count as zero and are flagged (for example
``receipts_available = 0`` before migration ``012``).

Denominators (each group partitions its own total):

* **segments** -- the run's frozen 50-turn units by terminal (or still pending) state;
* **decisions without a document** -- one ``missing_decision_*`` reason each, the first
  that applies: a live restriction, an evidence or target suppression (or a recorded
  ``SUPPRESSED`` compile outcome), a withdrawn (retracted or archived) document, a recorded
  ``HELD`` compile outcome, a draft, else ``unexplained``;
* **documents** -- artifacts the run compiled: withdrawn, draft, restricted, suppressed,
  unreadable, passing today's support check (``documents_deliverable``), or *held* (kept,
  not deleted, not delivered) by the current grounding review, with one ``held_*`` reason
  each. ``documents_deliverable`` is a wording check only: ``delivery_*``
  (:mod:`aitopsy.pipeline.loss_delivery`) splits it by what the board proves about the
  delivery of each document's current version (receipted, queued, unconfirmed, held,
  unrouted);
* **leads** -- one outcome per held document (:mod:`aitopsy.pipeline.loss_leads`): a
  verified visible lead, a review-only paraphrase (:mod:`aitopsy.pipeline.loss_paraphrase`),
  a near miss rejected on wording, no visible match, no visible turn, no frozen version,
  blocked, skipped (profile, memory map, non-technical) or not applicable to the hold
  reason;
* **turns** -- the run's pinned turns by author; ``turns_reasoning`` counts private
  reasoning turns separately (any author).

A hold is not a deletion and the counts are not a recall rate: they say what the current
policy withholds and what an operator can still review. ``--limit 0`` returns only
:data:`COUNTERS` (fixed integer keys); a positive limit adds bounded, opaque examples
(document, decision and unit ids, codes, visible SpanRefs) and exact commands, one page at
a time (``offset`` / ``next_offset``) in a fixed order. Restricted, suppressed and withdrawn
material is counted but never listed, and no example names it (nor the units it came from).
"""

from __future__ import annotations

import itertools
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from aitopsy.board import liveness_store as lstore
from aitopsy.board.objects import ObjectStore
from aitopsy.board.suppressions import SuppressionIndex, artifact_evidence_refs
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError, PolicyBlockedError
from aitopsy.evidence.grounding import review_artifact
from aitopsy.mcp.guard import EvidenceGuard, personal_turn
from aitopsy.paths import AppPaths
from aitopsy.pipeline import provenance
from aitopsy.pipeline.loss_delivery import DeliveryLedger
from aitopsy.pipeline.loss_leads import LEAD_RULES, FrozenUnits, find_lead
from aitopsy.pipeline.loss_paraphrase import OUTCOME as PARAPHRASE
from aitopsy.pipeline.loss_paraphrase import TurnCache
from aitopsy.policy.restricted import RestrictedMatcher, matcher_for
from aitopsy.policy.taint import lane_of

SCHEMA = "review-loss.v1"
DEFAULT_LIMIT = 20
MAX_LIMIT = 200
MAX_OFFSET = 10_000_000
_CHUNK = 400

SEGMENT_COUNTERS = (
    "segments_total", "segments_mapped_signal", "segments_mapped_no_signal",
    "segments_tool_only", "segments_hidden_only", "segments_empty", "segments_duplicate",
    "segments_excluded_user", "segments_private_deferred", "segments_budget_deferred",
    "segments_quarantined", "segments_unparseable", "segments_pending", "segments_other",
)
RECEIPT_COUNTERS = (
    "receipts_available", "segments_mapped_incomplete", "units_retry", "units_quarantined",
    "units_resliced", "candidates_submitted", "candidates_accepted", "candidates_pruned",
    "pruned_quote", "pruned_claim", "pruned_injection", "pruned_profile", "pruned_support",
    "pruned_other", "turns_profile_withheld", "turns_elided", "turns_incomplete",
)
FOLD_COUNTERS = (
    "candidates_total", "candidates_folded", "candidates_not_folded",
    "fold_history_stale_restatement", "fold_history_unconfirmed_contradiction",
    "fold_history_unclassified_authority", "fold_history_contested_role", "fold_history_other",
    "decisions_active", "decisions_without_document",
    # Partition of decisions_without_document, first applicable reason (see _gap).
    "missing_decision_restricted", "missing_decision_suppressed", "missing_decision_withdrawn",
    "missing_decision_held", "missing_decision_draft", "missing_decision_unexplained",
)
GAPS = ("restricted", "suppressed", "withdrawn", "held", "draft", "unexplained")
# Gaps that may be listed: the others are intentional and must not be named anywhere.
_LISTED_GAPS = frozenset({"held", "draft", "unexplained"})
DOCUMENT_COUNTERS = (
    "documents_total", "documents_withdrawn", "documents_draft", "documents_restricted",
    "documents_suppressed", "documents_unreadable", "documents_deliverable", "documents_held",
    "held_reasoning", "held_multi_turn", "held_non_quotable", "held_contested",
    "held_unsupported", "held_unresolved", "held_lane", "held_profile", "held_no_evidence",
    "held_uncited_host", "held_other",
)
SUPPORT_COUNTERS = (
    "unsupported_section_statement", "unsupported_section_rationale",
    "unsupported_section_summary", "unsupported_section_other",
    "unsupported_reason_unrelated", "unsupported_reason_value", "unsupported_reason_subject",
    "unsupported_reason_polarity", "unsupported_reason_outcome", "unsupported_reason_uncertain",
    "unsupported_reason_scope", "unsupported_reason_other",
)
_SUPPORT_GROUPS = {
    "unrelated": ("unrelated", "empty_evidence"),
    "value": ("literal", "operator"),
    "subject": ("value_binding", "subject", "identifier", "name", "role"),
    "polarity": ("polarity",),
    "outcome": ("outcome", "outcome_conflict", "state"),
    "uncertain": ("question", "hedged", "retracted", "modality"),
    "scope": ("direction", "condition"),
}
LEAD_COUNTERS = (
    "leads_verified", "leads_paraphrase_review", "leads_rejected_wording",
    "leads_no_visible_match", "leads_no_visible_turn", "leads_unpinned", "leads_blocked",
    "leads_skipped_profile", "leads_skipped_memory_map", "leads_skipped_nontechnical",
    "leads_not_applicable", "lead_support_spans",
)
# Partition of documents_deliverable (a support check) by delivery proof on the board.
DELIVERY_COUNTERS = (
    "delivery_receipted", "delivery_queued", "delivery_unconfirmed", "delivery_held",
    "delivery_unrouted",
)
TURN_COUNTERS = (
    "conversations_total", "conversations_pinned", "conversations_suppressed",
    "turns_total", "turns_human_typed", "turns_human_pasted", "turns_assistant",
    "turns_tool_call", "turns_tool_result", "turns_harness_injected", "turns_peer_agent",
    "turns_system", "turns_other", "turns_reasoning",
)
COUNTERS: tuple[str, ...] = (*SEGMENT_COUNTERS, *RECEIPT_COUNTERS, *FOLD_COUNTERS,
                             *DOCUMENT_COUNTERS, *SUPPORT_COUNTERS, *LEAD_COUNTERS,
                             *TURN_COUNTERS, *DELIVERY_COUNTERS)

_STATES = {
    "MAPPED_SIGNAL": "segments_mapped_signal", "MAPPED_NO_SIGNAL": "segments_mapped_no_signal",
    "EXCLUDED_DUPLICATE_LINEAGE": "segments_duplicate",
    "EXCLUDED_DUPLICATE_PREFIX": "segments_duplicate",
    "EXCLUDED_USER": "segments_excluded_user",
    "EXCLUDED_PRIVATE_DEFERRED": "segments_private_deferred",
    "EXCLUDED_BUDGET_DEFERRED": "segments_budget_deferred",
    "QUARANTINED": "segments_quarantined", "UNPARSEABLE": "segments_unparseable",
    "PENDING": "segments_pending", "LEASED": "segments_pending",
    "RETRY_PENDING": "segments_pending",
}
_HOLDS = {
    "grounding.thinking": "held_reasoning", "grounding.multi_turn": "held_multi_turn",
    "grounding.source": "held_non_quotable", "grounding.contested": "held_contested",
    "grounding.unsupported": "held_unsupported", "grounding.unresolved": "held_unresolved",
    "grounding.lane": "held_lane", "grounding.profile": "held_profile",
    "grounding.profile_render": "held_profile", "grounding.no_evidence": "held_no_evidence",
    "grounding.uncited_host": "held_uncited_host",
}
_PRUNED = (("quote", "pruned_quote"), ("claim", "pruned_claim"), ("kind", "pruned_claim"),
           ("anchor", "pruned_claim"), ("injection", "pruned_injection"),
           ("promotion", "pruned_injection"), ("profile", "pruned_profile"),
           ("host", "pruned_profile"), ("support", "pruned_support"))
_FOLD_REASONS = {
    "stale_restatement": "fold_history_stale_restatement",
    "unconfirmed_contradiction": "fold_history_unconfirmed_contradiction",
    "unclassified_authority": "fold_history_unclassified_authority",
    "contested_role": "fold_history_contested_role",
}
_AUTHORS = {
    "human_typed": "turns_human_typed", "human_pasted": "turns_human_pasted",
    "assistant": "turns_assistant", "tool_call": "turns_tool_call",
    "tool_result": "turns_tool_result", "harness_injected": "turns_harness_injected",
    "peer_agent": "turns_peer_agent", "system": "turns_system",
}
# Units listed as examples, most actionable first.
_UNIT_EXAMPLES = ("QUARANTINED", "UNPARSEABLE", "RETRY_PENDING", "PENDING", "LEASED",
                  "EXCLUDED_PRIVATE_DEFERRED", "EXCLUDED_BUDGET_DEFERRED", "tool_only",
                  "hidden_only")


def _has(conn: sqlite3.Connection | None, name: str) -> bool:
    return conn is not None and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _segment_reason(state: str, reason: str | None) -> str:
    text = str(reason or "")
    if state == "EXCLUDED_EMPTY":
        if text.startswith("tool_only:"):
            return "tool_only"
        if text.startswith("hidden_only:"):
            return "hidden_only"
        return "empty"
    return state


def _segments(conn: sqlite3.Connection, run_id: str, counts: Counter[str]) -> None:
    for state, reason, n in conn.execute(
        "SELECT state, CASE WHEN reason LIKE 'tool_only:%' THEN 'tool_only:' "
        "WHEN reason LIKE 'hidden_only:%' THEN 'hidden_only:' ELSE '' END, COUNT(*) "
        "FROM segment_ledger WHERE run_id = ? GROUP BY 1, 2", (run_id,),
    ):
        code = _segment_reason(str(state), reason)
        key = {"tool_only": "segments_tool_only", "hidden_only": "segments_hidden_only",
               "empty": "segments_empty"}.get(code) or _STATES.get(code, "segments_other")
        counts[key] += int(n)
        counts["segments_total"] += int(n)


def _receipts(conn: sqlite3.Connection, run_id: str, counts: Counter[str]) -> bool:
    """Map submit receipts (migration ``012``); ``False`` on boards that predate them."""
    from aitopsy.pipeline.map_receipts import has_receipts, omission_summary

    if not has_receipts(conn):
        return False
    summary = omission_summary(conn, run_id)
    counts["receipts_available"] = 1
    units = summary.get("units") or {}
    counts["units_retry"] = int(units.get("RETRY", 0))
    counts["units_quarantined"] = int(units.get("QUARANTINED", 0))
    counts["units_resliced"] = int(units.get("RESLICED", 0))
    cands = summary.get("candidates") or {}
    counts["candidates_submitted"] = int(cands.get("submitted", 0))
    counts["candidates_accepted"] = int(cands.get("accepted", 0))
    counts["candidates_pruned"] = int(cands.get("pruned", 0))
    for reason, n in (summary.get("pruned_by_reason") or {}).items():
        family = str(reason).split(".", 1)[0]
        key = next((k for prefix, k in _PRUNED if family == prefix), "pruned_other")
        counts[key] += int(n)
    turns = summary.get("turns") or {}
    for reason, key in (("profile_withheld", "turns_profile_withheld"),
                        ("elided", "turns_elided"), ("incomplete", "turns_incomplete")):
        counts[key] = int((turns.get(reason) or {}).get("turns", 0))
    counts["segments_mapped_incomplete"] = int(conn.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT conv_id, segment_idx FROM map_unit_receipts "
        "WHERE run_id = ? AND outcome IN ('COMMITTED', 'RESLICED') AND (withheld_turns > 0 "
        "OR elided_turns > 0 OR incomplete_turns > 0))", (run_id,)).fetchone()[0])
    return True


class _Withheld:
    """What no example may name: restricted, suppressed or withdrawn material.

    Shared by every example kind, so a unit, a pruned candidate or a decision never points
    at a restricted project or workspace, a suppressed conversation or turn range, or a
    conversation that a restricted, suppressed or withdrawn decision cites.
    """

    def __init__(self, conn: sqlite3.Connection, config: AitopsyConfig) -> None:
        self.conn = conn
        self.guard = EvidenceGuard.load(conn, config, "")
        self.matcher: RestrictedMatcher = self.guard.matcher
        self.convs: set[str] = set()
        self._restricted: dict[str, bool] = {}
        self._conversations = _has(conn, "conversations")
        self._workspaces = self._conversations and "metadata_json" in _columns(
            conn, "conversations")

    def restricted_conv(self, conv: str) -> bool:
        """The conversation's recorded project or workspace is restricted today."""
        if conv not in self._restricted:
            blocked = False
            if self._conversations:
                workspace = ("json_extract(metadata_json, '$.workspace_dir')"
                             if self._workspaces else "NULL")
                row = self.conn.execute(
                    f"SELECT project_key, {workspace} FROM conversations WHERE conv_id = ?",
                    (conv,)).fetchone()
                if row is not None:
                    blocked = bool(row[0] and self.matcher.match_key(str(row[0])))
                    if not blocked and isinstance(row[1], str) and row[1].strip():
                        blocked = self.matcher.workspace_reason(row[1], check_git=False) \
                            is not None
            self._restricted[conv] = blocked
        return self._restricted[conv]

    def unit(self, conv: str, start: Any, end: Any, pinned: Any) -> bool:
        """``True`` when an example may not name this unit (``[start, end)`` turns)."""
        if conv in self.convs or (pinned and self.matcher.match_key(str(pinned))):
            return True
        if self.guard.conversation_blocked(self.conn, conv):
            return True
        if start is None or end is None:
            return bool(self.guard.index.ranges.get(conv))
        first = int(start)
        return self.guard.turns_blocked(conv, first, max(first, int(end) - 1))


def _conversations_of(refs: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for raw in refs:
        try:
            out.add(SpanRef.parse(raw).conv_id)
        except (AitopsyError, ValueError, TypeError, AttributeError):
            continue
    return out


def _outcome(conn: sqlite3.Connection, run_id: str, did: str, project: str,
             aid: str) -> str | None:
    """The compile outcome recorded for exactly this run, decision and project."""
    if not _has(conn, "decision_outcomes"):
        return None
    row = conn.execute(
        "SELECT outcome, artifact_id FROM decision_outcomes WHERE run_id = ? AND "
        "decision_id = ? AND project_key = ?", (run_id, did, project)).fetchone()
    if row is None or (row[1] is not None and str(row[1]) != aid):
        return None
    return str(row[0])


def _gap(conn: sqlite3.Connection, run_id: str, did: str, project: str, refs: list[str],
         aid: str, status: str | None, *, sidx: SuppressionIndex, withheld: _Withheld) -> str:
    """Why an active decision has no live document: the first reason that applies.

    Live restrictions and suppressions (of its evidence, of the decision or its document,
    or a ``SUPPRESSED`` compile outcome) come first, then a withdrawn (retracted or
    archived) document, a ``HELD`` compile outcome of this run, a draft, and finally
    ``unexplained``: no recorded reason. Nothing is inferred from missing data.
    """
    if withheld.matcher.match_key(project) or any(
            withheld.restricted_conv(conv) for conv in _conversations_of(refs)):
        return "restricted"
    outcome = _outcome(conn, run_id, did, project, aid)
    if (outcome == "SUPPRESSED" or sidx.blocks_target("decision", did)
            or sidx.blocks_target("artifact", aid) or sidx.blocks_evidence(refs)
            or lstore.is_retracted(conn, project, "decision", did)
            or lstore.is_retracted(conn, project, "artifact", aid)):
        return "suppressed"
    if status in ("RETRACTED", "ARCHIVED"):
        return "withdrawn"
    if outcome == "HELD":
        return "held"
    if status == "DRAFT":
        return "draft"
    return "unexplained"


def _refs(raw: Any) -> list[str]:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return sorted({str(r) for r in value if isinstance(r, str) and r}) if isinstance(
        value, list) else []


def _fold(conn: sqlite3.Connection, run_id: str, counts: Counter[str], *,
          sidx: SuppressionIndex, withheld: _Withheld) -> list[dict[str, Any]]:
    """Candidate, fold-history and decision counts; decisions lacking a document."""
    counts["candidates_total"] = int(conn.execute(
        "SELECT COUNT(*) FROM candidates WHERE run_id = ?", (run_id,)).fetchone()[0])
    if not _has(conn, "project_folds"):
        counts["candidates_not_folded"] = counts["candidates_total"]
        return []
    counts["candidates_folded"] = int(conn.execute(
        "SELECT COUNT(*) FROM candidates c WHERE c.run_id = ? AND c.candidate_id IN ("
        "SELECT j.value FROM project_folds f, json_each(CASE WHEN json_valid(f.payload_json) "
        "THEN f.payload_json ELSE '{}' END, '$.candidate_ids') j WHERE f.run_id = ?)",
        (run_id, run_id)).fetchone()[0])
    counts["candidates_not_folded"] = counts["candidates_total"] - counts["candidates_folded"]
    for reason, n in conn.execute(
        "SELECT CASE WHEN json_valid(payload_json) THEN json_extract(payload_json, '$.reason') "
        "END, COUNT(*) FROM project_folds WHERE run_id = ? AND op_kind = 'NOOP' GROUP BY 1",
        (run_id,),
    ):
        key = _FOLD_REASONS.get(str(reason or ""), "fold_history_other")
        counts[key] += int(n)
    source = "active_decisions" if _has(conn, "active_decisions") else "decision_records"
    from aitopsy.board.outbox import decision_artifact_id

    missing: list[dict[str, Any]] = []
    rows = conn.execute(
        f"SELECT DISTINCT d.decision_id, d.project_key, d.span_refs_json FROM {source} d "
        "JOIN project_folds f ON f.new_id = d.decision_id AND f.op_kind IN "
        "('ADD_DECISION', 'SUPERSEDE') WHERE f.run_id = ? AND d.status = 'ACTIVE' "
        "ORDER BY d.project_key, d.decision_id", (run_id,)).fetchall()
    for did, project, raw_refs in rows:
        counts["decisions_active"] += 1
        did, project = str(did), str(project)
        aid = decision_artifact_id(project, did)
        art = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                           (aid,)).fetchone()
        status = str(art[0]) if art is not None else None
        if status in ("VERIFIED", "PUBLISHED"):
            continue  # a live document (it may still fail today's support review)
        counts["decisions_without_document"] += 1
        refs = _refs(raw_refs)
        gap = _gap(conn, run_id, did, project, refs, aid, status, sidx=sidx,
                   withheld=withheld)
        counts[f"missing_decision_{gap}"] += 1
        if gap in _LISTED_GAPS:
            missing.append({"kind": "decision", "decision": did, "project_key": project,
                            "reason": "no_active_document", "gap": gap})
        else:  # never named, nor the units of its evidence
            withheld.convs.update(_conversations_of(refs))
    return missing


def _turns(conn: sqlite3.Connection, proj: sqlite3.Connection | None, run_id: str,
           counts: Counter[str]) -> None:
    counts["conversations_total"] = int(conn.execute(
        "SELECT COUNT(*) FROM chat_ledger WHERE run_id = ?", (run_id,)).fetchone()[0])
    if _has(conn, "evidence_suppressions"):
        counts["conversations_suppressed"] = int(conn.execute(
            "SELECT COUNT(DISTINCT s.conv_id) FROM evidence_suppressions s JOIN chat_ledger c "
            "ON c.conv_id = s.conv_id WHERE c.run_id = ? AND s.turn_start = -1",
            (run_id,)).fetchone()[0])
    if not _has(conn, "run_evidence_pins"):
        return
    pins = [str(r[0]) for r in conn.execute(
        "SELECT DISTINCT pin_hash FROM run_evidence_pins WHERE run_id = ?", (run_id,))]
    counts["conversations_pinned"] = int(conn.execute(
        "SELECT COUNT(*) FROM run_evidence_pins WHERE run_id = ?", (run_id,)).fetchone()[0])
    if not pins or not _has(proj, "projection_evidence_turns"):
        return
    assert proj is not None
    for start in range(0, len(pins), _CHUNK):
        chunk = pins[start:start + _CHUNK]
        marks = ",".join("?" * len(chunk))
        for author, kind, n in proj.execute(
            "SELECT json_extract(turn_json, '$.author_kind'), "
            "json_extract(turn_json, '$.message_kind'), COUNT(*) FROM projection_evidence_turns "
            f"WHERE pin_hash IN ({marks}) AND json_valid(turn_json) GROUP BY 1, 2", chunk,
        ):
            counts["turns_total"] += int(n)
            counts[_AUTHORS.get(str(author), "turns_other")] += int(n)
            if str(kind) == "thinking":
                counts["turns_reasoning"] += int(n)


def _documents(conn: sqlite3.Connection, proj: sqlite3.Connection | None, paths: AppPaths,
               config: AitopsyConfig, run_id: str, counts: Counter[str], *,
               sidx: SuppressionIndex,
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Grounding review of every compiled document plus one lead outcome per held one.

    Returns the verified leads, the review-only paraphrase leads and the other held
    documents (each sorted by document id). Every document passing today's support check
    also gets exactly one ``delivery_*`` code.
    """
    store = ObjectStore(conn, paths.objects_dir)
    matcher = matcher_for(config)
    ledger = DeliveryLedger(conn, store, config, paths, run_id)
    leads: list[dict[str, Any]] = []
    paraphrases: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    pending: list[tuple[str, str, str, str, str, str, list[str], bool]] = []
    for art in conn.execute(
        "SELECT * FROM artifacts WHERE run_id = ? ORDER BY artifact_id", (run_id,)
    ).fetchall():
        counts["documents_total"] += 1
        status = str(art["status"])
        aid, project = str(art["artifact_id"]), str(art["project_key"] or "")
        if status in ("RETRACTED", "ARCHIVED"):
            counts["documents_withdrawn"] += 1
            continue
        if status not in ("VERIFIED", "PUBLISHED"):
            counts["documents_draft"] += 1
            continue
        if project and matcher.match_key(project):
            counts["documents_restricted"] += 1
            continue
        refs = artifact_evidence_refs(conn, aid)
        if (sidx.blocks_target("artifact", aid) or sidx.blocks_evidence(refs)
                or lstore.is_retracted(conn, project, "artifact", aid)):
            counts["documents_suppressed"] += 1
            continue
        try:
            body = store.get_text(str(art["body_hash"]))
        except (AitopsyError, OSError, UnicodeDecodeError):
            counts["documents_unreadable"] += 1
            continue
        lane = lane_of(art["privacy_lane"])
        try:
            review_artifact(conn, proj, aid, str(art["title"]), body, lane, config=config,
                            suppressed=sidx, restamping=True)
        except PolicyBlockedError as exc:
            rule = str(exc.details.get("rule") or "grounding.unsupported")
            counts["documents_held"] += 1
            counts[_HOLDS.get(rule, "held_other")] += 1
            section = ""
            if rule == "grounding.unsupported":
                section = str(exc.details.get("section"))
                if section not in ("statement", "rationale", "summary"):
                    section = "other"
                reason = str(exc.details.get("support"))
                group = next((name for name, codes in _SUPPORT_GROUPS.items()
                              if reason in codes), "other")
                counts[f"unsupported_section_{section}"] += 1
                counts[f"unsupported_reason_{group}"] += 1
            code = _HOLDS.get(rule, "held_other")[len("held_"):]
            if rule in LEAD_RULES:
                statement = provenance.body_statement(body)
                # A statement that failed its own support check is never restated into a
                # lead; one held only for its rationale is (the rationale is never read).
                restate = rule != "grounding.unsupported" or section == "rationale"
                # Only the generated title and statement are read: never the evidence block.
                pending.append((aid, project, code, statement, f"{art['title']}\n{statement}",
                                lane.value, refs, restate))
            else:
                counts["leads_not_applicable"] += 1
                held.append({"kind": "held", "document": aid, "hold": code,
                             "lead": "not_applicable"})
            continue
        except (AitopsyError, ValueError, KeyError, sqlite3.Error):  # unreadable evidence
            counts["documents_held"] += 1
            counts["held_other"] += 1
            counts["leads_not_applicable"] += 1
            held.append({"kind": "held", "document": aid, "hold": "other",
                         "lead": "not_applicable"})
            continue
        counts["documents_deliverable"] += 1  # wording only: delivery is classified apart
        counts[f"delivery_{ledger.classify(art)}"] += 1
    if pending:
        units = FrozenUnits(conn, proj, run_id)
        guards: dict[str, EvidenceGuard] = {}
        spans: set[str] = set()
        cache = TurnCache()
        # One conversation at a time: each frozen version is read and verified once.
        pending.sort(key=lambda p: (min(p[6]) if p[6] else "", p[0]))
        for aid, project, code, statement, document, lane, refs, restate in pending:
            guard = guards.get(project)
            if guard is None:
                guard = guards[project] = EvidenceGuard.load(conn, config, project)
            lead = find_lead(units, guard, aid=aid, statement=statement, document=document,
                             lane=lane_of(lane), cited=refs, personal=personal_turn,
                             paraphrase=restate, project=project, cache=cache)
            counts[f"leads_{lead.outcome}"] += 1
            if lead.outcome == "verified":
                spans.update(lead.refs)  # exact matches only
                leads.append({"kind": "lead", "document": aid, "hold": code,
                              "lead": "verified", "support": list(lead.refs),
                              "support_authors": list(lead.authors), "project_key": project})
            elif lead.outcome == PARAPHRASE:
                paraphrases.append({"kind": "lead", "document": aid, "hold": code,
                                    "lead": PARAPHRASE, "review_only": True,
                                    "support": list(lead.refs),
                                    "support_authors": list(lead.authors),
                                    "project_key": project})
            else:
                held.append({"kind": "held", "document": aid, "hold": code,
                             "lead": lead.outcome})
        counts["lead_support_spans"] = len(spans)
    for group in (leads, paraphrases, held):
        group.sort(key=lambda e: e["document"])
    return leads, paraphrases, held


def _pinned(conn: sqlite3.Connection, alias: str = "") -> str:
    """The segment's pinned project column, or ``NULL`` on boards without it."""
    return f"{alias}pinned_project" if "pinned_project" in _columns(
        conn, "segment_ledger") else "NULL"


def _unit_examples(conn: sqlite3.Connection, run_id: str,
                   withheld: _Withheld) -> Iterator[dict[str, Any]]:
    """Units most actionable first, streamed in a fixed order (never a withheld one)."""
    pinned = _pinned(conn)
    for code in _UNIT_EXAMPLES:
        head = (f"SELECT conv_id, segment_idx, state, reason, turn_start, turn_end, {pinned} "
                "FROM segment_ledger WHERE run_id = ? ")
        if code in ("tool_only", "hidden_only"):
            rows = conn.execute(head + "AND state = 'EXCLUDED_EMPTY' AND reason LIKE ? "
                                "ORDER BY conv_id, segment_idx", (run_id, f"{code}:%"))
        else:
            rows = conn.execute(head + "AND state = ? ORDER BY conv_id, segment_idx",
                                (run_id, code))
        for conv, seg, state, reason, start, end, project in rows:
            if withheld.unit(str(conv), start, end, project):
                continue
            yield {"kind": "unit", "unit": f"{conv}/{int(seg)}", "state": str(state),
                   "reason": _segment_reason(str(state), reason).lower()}


def _pruned_examples(conn: sqlite3.Connection, run_id: str,
                     withheld: _Withheld) -> Iterator[dict[str, Any]]:
    if not _has(conn, "map_candidate_omissions"):
        return
    pinned = _pinned(conn, "s.")
    for conv, seg, idx, check, reason, start, end, project in conn.execute(
        "SELECT o.conv_id, o.segment_idx, o.candidate_index, o.check_code, o.reason, "
        f"s.turn_start, s.turn_end, {pinned} FROM map_candidate_omissions o "
        "LEFT JOIN segment_ledger s ON s.run_id = o.run_id AND s.conv_id = o.conv_id "
        "AND s.segment_idx = o.segment_idx WHERE o.run_id = ? "
        "ORDER BY o.conv_id, o.segment_idx, o.candidate_index", (run_id,),
    ):
        if withheld.unit(str(conv), start, end, project):
            continue
        yield {"kind": "pruned", "unit": f"{conv}/{int(seg)}", "candidate": int(idx),
               "check": str(check), "reason": str(reason)}


def _page(groups: Iterable[Iterable[dict[str, Any]]], offset: int,
          limit: int) -> tuple[list[dict[str, Any]], bool]:
    """``limit`` examples after ``offset`` of the groups in order, and whether more follow.

    Lists are sliced, streamed groups are read only as far as the page needs (plus one
    example to know that another page exists), so later pages cost no extra memory.
    """
    page: list[dict[str, Any]] = []
    skip = offset
    for group in groups:
        if isinstance(group, list):
            if skip >= len(group):
                skip -= len(group)
                continue
            items: Iterator[dict[str, Any]] = itertools.islice(group, skip, None)
            skip = 0
        else:
            items = iter(group)
        for item in items:
            if skip:
                skip -= 1
                continue
            if len(page) >= limit:
                return page, True
            page.append(item)
    return page, False


_ACTIONS: dict[str, tuple[str, str]] = {
    "leads_verified": (
        "held documents whose own statement is said verbatim by a visible turn of the same "
        "frozen unit; reopen the support, then decide whether to re-ingest it",
        "aitopsy show <span_ref> --run {run} --project <project_key>"),
    "leads_paraphrase_review": (
        "review only, not verified: held documents whose statement one independent visible "
        "excerpt of the same frozen unit restates with the same words, values and qualifiers "
        "(a conservative lexical match, not a proof of meaning or truth); the document stays "
        "held, so reopen each excerpt and decide yourself",
        "aitopsy show <span_ref> --run {run} --project <project_key>"),
    "documents_held": (
        "kept but not delivered: the current grounding review cannot re-prove their wording "
        "(not a deletion and not a hallucination rate)",
        "aitopsy re-envelope --dry-run --run {run}"),
    "decisions_without_document": (
        "active decisions of this run without a live document; missing_decision_* gives one "
        "reason each (restricted, suppressed and withdrawn ones are intentional and never "
        "listed; held, draft and unexplained ones, the last without any recorded reason, "
        "are listed as examples)",
        "aitopsy verify --level all --run {run}"),
    "delivery_queued": (
        "documents that pass today's support check and wait in the outbox for a configured "
        "route; nothing has received them yet",
        "aitopsy sync --run {run}"),
    "delivery_unconfirmed": (
        "documents whose latest committed delivery has no committed receipt for their "
        "current version (missing, asynchronous, another version or another destination); "
        "missing proof is never counted as delivered",
        ""),
    "delivery_held": (
        "documents that pass the support check but whose delivery is held (a guard, no "
        "route, or a private document without a private destination or project)",
        ""),
    "delivery_unrouted": (
        "documents that pass the support check with no delivery of their current version "
        "queued (none, only withdrawn or retired destinations, or a route that no longer "
        "exists)",
        ""),
    "segments_pending": (
        "units without a terminal outcome yet", "aitopsy run --plan {run} --resume"),
    "segments_quarantined": (
        "units that failed validation repeatedly; review the failing checks",
        "aitopsy verify --level all --run {run}"),
    "segments_unparseable": (
        "conversations the adapter could not read", "aitopsy doctor"),
    "segments_private_deferred": (
        "units held for a private reader; approve a private worker lane, then plan again",
        "aitopsy next"),
    "segments_budget_deferred": (
        "units over the token budget; plan again with a larger --budget",
        "aitopsy plan-run --budget <tokens>"),
    "segments_tool_only": (
        "units with only tool traffic; their observed check outcomes stay reviewable",
        "aitopsy lessons --project <project_key>"),
    "segments_hidden_only": (
        "units whose only prose is private reasoning or hidden rows; nothing visible to map",
        ""),
    "segments_mapped_no_signal": (
        "units the worker mapped without durable knowledge (a stratified audit samples them)",
        "aitopsy verify --level all --run {run}"),
    "candidates_pruned": (
        "candidates rejected at submit while valid siblings were kept (codes only)",
        "aitopsy review-loss --run {run} --limit 50"),
    "segments_mapped_incomplete": (
        "mapped units in which some turns were withheld, elided or incomplete for the reader",
        "aitopsy review-loss --run {run} --limit 50"),
    "turns_harness_injected": (
        "turns classified as harness or repeated boilerplate are never quotable; restate an "
        "instruction you still want once, in a new session or a project file",
        ""),
}


def actions(counts: Mapping[str, int], run_id: str) -> list[dict[str, Any]]:
    out = []
    for code, (meaning, command) in _ACTIONS.items():
        if counts.get(code):
            item: dict[str, Any] = {"reason": code, "count": int(counts[code]),
                                    "meaning": meaning}
            if command:
                item["next"] = command.format(run=run_id)
            out.append(item)
    return out


def review_loss(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection | None,
    paths: AppPaths,
    config: AitopsyConfig,
    run_id: str,
    *,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """The closed counters (and, for ``limit > 0``, one page of opaque examples) of one run.

    Examples come in one fixed order -- verified leads, review-only paraphrase leads, other
    held documents, units, pruned candidates, decisions without a document -- each group
    sorted by id; ``offset`` skips that many and ``next_offset`` names the next page, so
    pages are disjoint and together list every example exactly once.
    """
    counts: Counter[str] = Counter(dict.fromkeys(COUNTERS, 0))
    sidx = SuppressionIndex.load(conn)
    withheld = _Withheld(conn, config)
    _segments(conn, run_id, counts)
    receipts = _receipts(conn, run_id, counts)
    missing = _fold(conn, run_id, counts, sidx=sidx, withheld=withheld)
    _turns(conn, proj, run_id, counts)
    leads, paraphrases, held = _documents(conn, proj, paths, config, run_id, counts,
                                          sidx=sidx)
    unknown = set(counts) - set(COUNTERS)
    if unknown:  # pragma: no cover - a programming error, never a data condition
        raise AssertionError(f"unexpected counters {sorted(unknown)}")
    values = {k: int(counts[k]) for k in COUNTERS}
    out: dict[str, Any] = {"schema": SCHEMA, "ok": True, "limit": max(0, int(limit)),
                           "counts": values}
    if limit <= 0:
        return out  # counts only: no identifiers, codes from data, text or commands
    start = min(max(0, int(offset)), MAX_OFFSET)
    groups: tuple[Iterable[dict[str, Any]], ...] = (
        leads, paraphrases, held, _unit_examples(conn, run_id, withheld),
        _pruned_examples(conn, run_id, withheld) if receipts else (), missing)
    page, more = _page(groups, start, int(limit))
    examples = [{**item, "open": [
        f"aitopsy show {ref} --run {run_id} --project {item['project_key']}"
        for ref in item["support"]]} if item["kind"] == "lead" else item for item in page]
    out.update({
        "run_id": run_id, "offset": start, "examples": examples, "examples_truncated": more,
        "actions": actions(values, run_id),
        "notes": [
            "held documents are kept, not deleted; counts are not a recall rate",
            "examples carry ids, reason codes and visible SpanRefs only; restricted, "
            "suppressed and withdrawn material is counted but never listed",
            "documents_deliverable is a support and wording check only; delivery_* says what "
            "the board proves about delivery (a receipt is not remote presence or search)",
        ],
    })
    if values["leads_paraphrase_review"]:
        out["notes"].append(
            "paraphrase_review leads are review-only lexical matches, not verified support: "
            "their documents stay held until a person decides")
    if more:
        out["next_offset"] = start + len(page)
    if not receipts:
        out["notes"].append("this board predates Map submit receipts (migration 012): "
                            "pruned and withheld counts are not available for this run")
    return out


__all__ = ["COUNTERS", "DEFAULT_LIMIT", "DELIVERY_COUNTERS", "GAPS", "MAX_LIMIT", "MAX_OFFSET",
           "SCHEMA", "actions", "review_loss"]
