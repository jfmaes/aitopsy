"""Withdrawals an older build may have left on shifted turns (migration ``013``).

Builds before migration 013 -- 0.1.0 (schema 008/009) and the 0.2.0 candidates (schema
010-012) -- replaced a re-imported conversation's recorded events in place and never moved a
recorded turn range. On a board they last refreshed, a withdrawal can therefore name the turns
of an earlier version of its conversation: an ``evidence_suppressions`` range, or a SpanRef
of a suppressed decision or of a suppressed artifact's verified evidence -- the citations
:class:`~aitopsy.board.suppressions.SuppressionIndex` blocks (memory-map rollups excluded, so
a retracted rollup never revokes its other citations). Today's events cannot tell which
turns were meant, and the withdrawn text may now sit at another, unblocked position.

A conversation with such a withdrawal is *in doubt* by the comparison ``carry-withdrawals``
applies to an older source, with the same statements (:mod:`aitopsy.board.carry_source`):
some run froze it, or one of its segments, at a source revision other than the one its
events carry today. When that history is not readable from real tables, every such
conversation is in doubt. One the owner already withheld whole needs nothing more. An
append by an older build cannot be told from a shift, so it is held too (deliberately
conservative); a conversation that kept one revision keeps its exact ranges.

* :func:`record` is migration 013's first step, inside its writer transaction and before its
  statements: one whole-conversation block per conversation in doubt, with the withdrawal's
  reason (the first in sort order when several apply) and :data:`COHORT`. Rows are only
  added (:func:`~aitopsy.board.suppressions.record_evidence`); the owner's ranges,
  tombstones, pins, events, decisions, artifacts and runs are never changed.
* Migration 013's index (:data:`~aitopsy.board.carry_source.UPGRADE_INDEX`), together with
  every 0.2.0 table, marks an upgraded board (:func:`upgraded`, judged as carry judges a
  source). Its build keeps each withdrawal on its evidence when it re-reads a conversation
  (:mod:`aitopsy.pipeline.withdrawal_refresh`), so nothing is judged again there: a later
  append never holds a conversation.
* A board without it -- read-only commands never migrate -- gets the very same holds in
  memory: :meth:`SuppressionIndex.load <aitopsy.board.suppressions.SuppressionIndex.load>`
  adds :func:`pending` to its ranges, so search, show and every other reader withhold those
  conversations and still serve unrelated ones. Nothing is written or created for this.

Query failures propagate: they are never taken for "nothing in doubt".
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from aitopsy.board import carry_source as cs
from aitopsy.board import suppressions as sup
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import UsageError

COHORT = "upgrade-withdrawals:conservative"
FALLBACK_REASON = "OPERATOR_RETRACT"
BATCH = 500  # conversations per revision read (one json_each array each)
# The withdrawals SuppressionIndex honors, with their reasons (no text, title or project).
_BLOCKS = "SELECT conv_id, turn_start, reason FROM evidence_suppressions"
_DECISION_REFS = (
    "SELECT s.reason, d.span_refs_json FROM decision_records d "
    "JOIN artifact_suppressions s ON s.target_kind = 'decision' "
    "AND s.target_id = d.decision_id AND s.project_key = d.project_key")
_ARTIFACT_REFS = (
    "SELECT s.reason, e.span_ref FROM artifact_suppressions s "
    "JOIN artifact_evidence e ON e.artifact_id = s.target_id "
    "WHERE s.target_kind = 'artifact' AND e.verified = 1 "
    "AND substr(s.target_id, 1, 6) <> 'ar_mm_'")
_FEATURES = json.dumps([*cs.CURRENT_TABLES, cs.UPGRADE_INDEX, *cs.REVISION_COLUMNS])


def _kinds(conn: sqlite3.Connection) -> dict[str, str]:
    """Schema metadata only: ``name -> type`` of the objects this module depends on."""
    return {str(name): str(kind) for name, kind in conn.execute(cs.SOURCE_SQL["tables"],
                                                                (_FEATURES,))}


def _is_upgraded(kinds: dict[str, str]) -> bool:
    return kinds.get(cs.UPGRADE_INDEX) == "index" and all(
        kinds.get(table) == "table" for table in cs.CURRENT_TABLES)


def upgraded(conn: sqlite3.Connection) -> bool:
    """Migration 013 upgraded this board: its index and every 0.2.0 table exist as such."""
    return _is_upgraded(_kinds(conn))


def _reason(value: Any) -> str:
    return value if isinstance(value, str) and value in sup.REASONS else FALLBACK_REASON


def _refs(raw: Any) -> list[Any]:
    try:
        refs = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return refs if isinstance(refs, list) else []


def _ranged(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """Conversations with a withdrawn turn range and no whole block, with their reasons."""
    whole: set[str] = set()
    ranged: dict[str, set[str]] = defaultdict(set)

    def cited(raw: Any, reason: Any) -> None:
        try:
            ref = SpanRef.parse(str(raw))
        except (UsageError, ValueError, TypeError, AttributeError):
            return  # a malformed ref cites no turn (as for every worker)
        ranged[ref.conv_id].add(_reason(reason))

    for conv_id, start, reason in conn.execute(_BLOCKS):
        if start == sup.WHOLE_CONVERSATION:
            whole.add(str(conv_id))
        else:
            ranged[str(conv_id)].add(_reason(reason))
    for reason, raw in conn.execute(_DECISION_REFS):
        for one in _refs(raw):
            cited(one, reason)
    for reason, raw in conn.execute(_ARTIFACT_REFS):
        cited(raw, reason)
    return {conv: reasons for conv, reasons in ranged.items() if conv not in whole}


def _revised(conn: sqlite3.Connection, convs: Sequence[str], kinds: dict[str, str]
             ) -> set[str]:
    """``convs`` with another recorded revision (all of them if history is unreadable)."""
    for table, needed in cs.REVISION_COLUMNS.items():
        if kinds.get(table) != "table" or not set(needed) <= {
                str(row[0]) for row in conn.execute(cs.SOURCE_SQL["columns"], (table,))}:
            return set(convs)  # a view, a missing table or column: no trusted history
    found: set[str] = set()
    for name in ("pin_revisions", "segment_revisions"):
        for lo in range(0, len(convs), BATCH):
            batch = json.dumps(list(convs[lo:lo + BATCH]))
            found.update(str(row[0]) for row in conn.execute(cs.SOURCE_SQL[name], (batch,)))
    return found


def _in_doubt(conn: sqlite3.Connection, kinds: dict[str, str] | None) -> dict[str, str]:
    if not sup.has_suppressions(conn):
        return {}
    ranged = _ranged(conn)
    if not ranged:
        return {}
    convs = sorted(ranged)
    doubt = _revised(conn, convs, _kinds(conn) if kinds is None else kinds)
    return {conv: min(ranged[conv]) for conv in convs if conv in doubt}


def in_doubt(conn: sqlite3.Connection) -> dict[str, str]:
    """``conv_id -> reason`` of every conversation in doubt, whether upgraded or not."""
    return _in_doubt(conn, None)


def pending(conn: sqlite3.Connection) -> dict[str, str]:
    """What migration 013 records on this board: nothing once it is upgraded."""
    if not sup.has_suppressions(conn):
        return {}
    kinds = _kinds(conn)
    return {} if _is_upgraded(kinds) else _in_doubt(conn, kinds)


def record(conn: sqlite3.Connection) -> int:
    """Migration 013's step: hold every conversation in doubt whole; returns rows added.

    Runs inside the caller's writer transaction (the migration's own), so the holds commit or
    roll back with the migration.
    """
    return sum(
        int(sup.record_evidence(conn, conv, sup.WHOLE_CONVERSATION, sup.WHOLE_CONVERSATION,
                                reason=reason, cohort=COHORT))
        for conv, reason in sorted(in_doubt(conn).items()))


__all__ = ["BATCH", "COHORT", "FALLBACK_REASON", "in_doubt", "pending", "record", "upgraded"]
