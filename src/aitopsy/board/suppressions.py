"""Durable operator suppressions (migration ``008``): target tombstones and evidence blocks.

* ``artifact_suppressions`` tombstones one decision or artifact *by id* and records the
  ``evidence_digest`` (SHA-256 over its sorted, de-duplicated SpanRefs) it was suppressed
  with, so a later remap that mints a new id for the same evidence is blocked as well.
  Artifact tombstones also keep ``prior_status``/``artifact_version``/``body_hash`` and
  the liveness-style ``evidence_hash`` over ``(span_ref, role, verified)`` rows: the
  proof the I16 verifier needs to accept a suppressed ``memory_map``.
* ``evidence_suppressions`` blocks raw evidence: an inclusive turn range of one
  conversation, or the whole conversation (``turn_start = turn_end = -1``).

Readers degrade gracefully on boards that predate ``008`` (nothing is suppressed).
:class:`SuppressionIndex` snapshots every block once for hot compile loops. On a board that
migration ``013`` has not upgraded yet (read-only commands never migrate), it also withholds
whole, in memory only, each conversation an older build may have shifted under a withdrawal:
the same holds that migration records (:mod:`aitopsy.board.withdrawal_upgrade`).

A suppressed citation withdraws the characters it cites, not just its own SpanRef string.
The evidence of a note, a queued write or a compiled decision is judged by
:meth:`SuppressionIndex.blocks_evidence` / :meth:`~SuppressionIndex.keep_refs`
(:meth:`~SuppressionIndex.blocks_cited` per citation), which also withhold a citation that
contains, lies inside or partly overlaps that passage in the same message, or in a
whole-turn repeat of the message proven by the same full-turn digest in the same
conversation (:mod:`aitopsy.board.cited_passages`, read per conversation on first use).
:meth:`SuppressionIndex.blocks_ref`, the gate a raw reader passes a single requested span
through first, keeps its exact-citation and turn-range meaning: raw readers apply the
version-aware passage proof (:mod:`aitopsy.evidence.withdrawn_passages`) after their own
lane, project and role rules, which keep their refusals. Only the recorded withdrawal is
authoritative: an overlapping note gets no tombstone of its own, so the other words it cites
never become a withdrawal.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from aitopsy.board.cited_passages import CitedPassages
from aitopsy.board.cited_passages import parse as _span
from aitopsy.board.connection import utc_now_iso
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import UsageError

REASONS = (
    "TIER0_COMPLIANCE",
    "PROJECT_STOPPED",
    "BIO_CORRECTION",
    "NOISE_COHORT",
    "OPERATOR_RETRACT",
)
WHOLE_CONVERSATION = -1
TARGET_KINDS = ("decision", "artifact")


def has_suppressions(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('artifact_suppressions', 'evidence_suppressions')"
    ).fetchone()
    return bool(row and int(row[0]) == 2)


def evidence_digest(refs: Iterable[str]) -> str:
    """Remap-stable digest of an evidence set (sorted, de-duplicated SpanRef strings)."""
    material = json.dumps(sorted({str(r) for r in refs if r}), separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def artifact_evidence_refs(conn: sqlite3.Connection, artifact_id: str) -> list[str]:
    return sorted({
        str(r[0]) for r in conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1",
            (artifact_id,),
        )
    })


def _check_reason(reason: str) -> str:
    value = str(reason or "").strip().upper()
    if value not in REASONS:
        raise ValueError(f"unknown suppression reason {reason!r}; one of {', '.join(REASONS)}")
    return value


def record_target(
    conn: sqlite3.Connection,
    *,
    project_key: str,
    target_kind: str,
    target_id: str,
    reason: str,
    prior_status: str,
    cohort: str = "",
    artifact_version: int | None = None,
    body_hash: str | None = None,
    evidence_hash: str | None = None,
    evidence_digest: str | None = None,
) -> bool:
    """Insert one target tombstone (call inside the caller's writer transaction)."""
    if target_kind not in TARGET_KINDS:
        raise ValueError(f"invalid suppression target kind {target_kind!r}")
    if conn.execute(
        "SELECT 1 FROM artifact_suppressions WHERE project_key = ? AND target_kind = ? "
        "AND target_id = ?", (project_key, target_kind, target_id),
    ).fetchone() is not None:
        return False  # idempotent; a malformed tombstone still fails its CHECK loudly
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
        "cohort, reason, prior_status, artifact_version, body_hash, evidence_hash, "
        "evidence_digest, suppressed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (project_key, target_kind, target_id, cohort or "", _check_reason(reason),
         prior_status, artifact_version, body_hash, evidence_hash, evidence_digest,
         utc_now_iso()),
    )
    return True


# Blocks a rule records as a precaution, not because somebody withdrew those turns
# (:mod:`aitopsy.pipeline.codex_binding`). The table holds one row per range, so a
# withdrawal of exactly such a range would otherwise leave no trace: it takes the row over.
PRECAUTION_COHORTS = frozenset({"codex-thread-owner", "codex-links-unread", "codex-undo"})


def record_evidence(
    conn: sqlite3.Connection,
    conv_id: str,
    turn_start: int = WHOLE_CONVERSATION,
    turn_end: int = WHOLE_CONVERSATION,
    *,
    reason: str,
    cohort: str = "",
    copied_at: str | None = None,
) -> bool:
    """Block an inclusive turn range (or, with ``-1/-1``, the whole conversation).

    Set ``copied_at`` only when persisting a block already effective on a proven
    copy. Preserve the time of the original withdrawal for outstanding leases.
    """
    start, end = int(turn_start), int(turn_end)
    if (start, end) != (WHOLE_CONVERSATION, WHOLE_CONVERSATION) and not 0 <= start <= end:
        raise ValueError(f"invalid evidence range {start}-{end} for {conv_id}")
    held = conn.execute(
        "SELECT cohort FROM evidence_suppressions WHERE conv_id = ? AND turn_start = ? "
        "AND turn_end = ?", (conv_id, start, end),
    ).fetchone()
    if held is not None:
        if str(held[0] or "") not in PRECAUTION_COHORTS or (cohort or "") in PRECAUTION_COHORTS:
            return False
        # a precaution over the same range: it becomes this withdrawal, recorded as made
        conn.execute(
            "UPDATE evidence_suppressions SET cohort = ?, reason = ?, suppressed_at = ? "
            "WHERE conv_id = ? AND turn_start = ? AND turn_end = ?",
            (cohort or "", _check_reason(reason), copied_at or utc_now_iso(), conv_id, start, end))
        return True
    conn.execute(
        "INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, cohort, "
        "reason, suppressed_at) VALUES (?, ?, ?, ?, ?, ?)",
        (conv_id, start, end, cohort or "", _check_reason(reason), copied_at or utc_now_iso()),
    )
    return True


def target_suppressed(conn: sqlite3.Connection, project: str | None, kind: str,
                      target_id: str) -> bool:
    if not has_suppressions(conn):
        return False
    sql = "SELECT 1 FROM artifact_suppressions WHERE target_kind = ? AND target_id = ?"
    params: tuple[str, ...] = (kind, target_id)
    if project is not None:
        sql += " AND project_key = ?"
        params = (*params, project)
    return conn.execute(sql + " LIMIT 1", params).fetchone() is not None


def suppressed_target_ids(conn: sqlite3.Connection, kind: str) -> set[str]:
    if not has_suppressions(conn):
        return set()
    return {str(r[0]) for r in conn.execute(
        "SELECT target_id FROM artifact_suppressions WHERE target_kind = ?", (kind,))}


def evidence_ranges(conn: sqlite3.Connection) -> dict[str, list[tuple[int, int]]]:
    ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
    if not has_suppressions(conn):
        return {}
    for conv_id, start, end in conn.execute(
        "SELECT conv_id, turn_start, turn_end FROM evidence_suppressions ORDER BY conv_id"
    ):
        ranges[str(conv_id)].append((int(start), int(end)))
    return dict(ranges)


def covered(ranges: dict[str, list[tuple[int, int]]], ref: SpanRef | str) -> bool:
    """True when ``ref`` intersects any suppressed range of its conversation."""
    try:
        span = ref if isinstance(ref, SpanRef) else SpanRef.parse(str(ref))
    except Exception:  # malformed legacy refs are never treated as suppressed
        return False
    for start, end in ranges.get(span.conv_id, ()):
        if start == WHOLE_CONVERSATION or (span.turn_start <= end and span.turn_end >= start):
            return True
    return False


def refs_wholly_covered(conn: sqlite3.Connection, refs: Iterable[str]) -> bool:
    found = [r for r in refs if r]
    if not found:
        return False
    ranges = evidence_ranges(conn)
    return bool(ranges) and all(covered(ranges, r) for r in found)


def _intersects_block(conn: sqlite3.Connection, refs: Iterable[str]) -> bool:
    """Check only the cited conversations on per-document operations."""
    if not has_suppressions(conn):
        return False
    refs = list(refs)
    for raw in refs:
        try:
            ref = SpanRef.parse(raw)
        except (UsageError, ValueError, TypeError, AttributeError):
            return True
        if conn.execute(
            "SELECT 1 FROM evidence_suppressions WHERE conv_id=? "
            "AND (turn_start=-1 OR (turn_start<=? AND turn_end>=?)) LIMIT 1",
            (ref.conv_id, ref.turn_end, ref.turn_start),
        ).fetchone():
            return True
    from aitopsy.board.withdrawal_copies import intersects  # a proven copy of a blocked turn

    return intersects(conn, refs)


def decision_evidence_suppressed(conn: sqlite3.Connection, decision_id: str) -> bool:
    row = conn.execute(
        "SELECT span_refs_json FROM decision_records WHERE decision_id = ?", (decision_id,)
    ).fetchone()
    if row is None:
        return False
    try:
        refs = [str(r) for r in json.loads(row[0] or "[]") if r]
    except ValueError:
        return False
    return _intersects_block(conn, refs)


def artifact_evidence_suppressed(conn: sqlite3.Connection, artifact_id: str) -> bool:
    return _intersects_block(conn, artifact_evidence_refs(conn, artifact_id))


@dataclass(slots=True)
class SuppressionIndex:
    """One snapshot of every block (built once per compile pass).

    ``passages`` locates the characters ``span_refs`` cite (:mod:`aitopsy.board.cited_passages`):
    :meth:`load` binds it to the board it read, so the first question about a conversation
    reads that conversation's recorded digests once; an index built by hand knows the cited
    positions only.
    """

    ranges: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    span_refs: frozenset[str] = frozenset()
    digests: frozenset[str] = frozenset()
    targets: frozenset[tuple[str, str]] = frozenset()
    passages: CitedPassages | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.passages is None:
            self.passages = CitedPassages(self.span_refs)

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> SuppressionIndex:
        if not has_suppressions(conn):
            return cls()
        # A rollup can be retracted because of one episode. Its other citations
        # are not individually revoked. The exact map digest stays suppressed.
        refs = {str(r[0]) for r in conn.execute(
            "SELECT e.span_ref FROM artifact_suppressions s JOIN artifact_evidence e "
            "ON e.artifact_id=s.target_id WHERE s.target_kind='artifact' AND e.verified=1 "
            "AND substr(s.target_id,1,6)<>'ar_mm_'"
        )}
        for (raw,) in conn.execute(
            "SELECT d.span_refs_json FROM decision_records d JOIN artifact_suppressions s "
            "ON s.target_kind = 'decision' AND s.target_id = d.decision_id "
            "AND s.project_key = d.project_key"
        ):
            try:
                refs.update(str(r) for r in json.loads(raw or "[]") if r)
            except ValueError:
                continue
        digests = frozenset(str(r[0]) for r in conn.execute(
            "SELECT evidence_digest FROM artifact_suppressions WHERE evidence_digest IS NOT NULL"))
        targets = frozenset((str(r[0]), str(r[1])) for r in conn.execute(
            "SELECT target_kind, target_id FROM artifact_suppressions"))
        ranges = evidence_ranges(conn)
        # Not upgraded by migration 013 yet: hold whole what it will record (module doc).
        from aitopsy.board.withdrawal_upgrade import pending  # builds on this module

        for conv_id in pending(conn):
            ranges.setdefault(conv_id, []).append((WHOLE_CONVERSATION, WHOLE_CONVERSATION))
        # Proven copies (forks, copied prefixes, duplicates) of withdrawn turns, in memory.
        from aitopsy.board.withdrawal_copies import extend_index  # builds on this module

        extend_index(conn, ranges, refs)
        cited = frozenset(refs)
        return cls(ranges, cited, digests, targets, CitedPassages(cited, conn))

    @property
    def empty(self) -> bool:
        return not (self.ranges or self.span_refs or self.digests or self.targets)

    def blocks_ref(self, ref: str) -> bool:
        """``ref`` is a suppressed citation or touches a withdrawn turn range (the raw
        reader's first gate; :meth:`blocks_cited` judges a note's citation)."""
        return ref in self.span_refs or covered(self.ranges, ref)

    def blocks_cited(self, ref: str) -> bool:
        """A note citing ``ref`` is withdrawn: :meth:`blocks_ref`, or ``ref`` returns a
        character of a suppressed citation's passage (:meth:`overlaps_cited`)."""
        if ref in self.span_refs:
            return True
        span = _span(ref)
        if span is None:
            return False  # malformed legacy refs are never treated as suppressed
        return covered(self.ranges, span) or self._overlaps(span)

    def overlaps_cited(self, ref: str) -> bool:
        """``ref`` is a suppressed citation or returns a character of one's passage: it
        contains, lies inside or partly overlaps it (half-open), in the cited message or in
        a whole-turn repeat of it in the same chat. Turn-range blocks are not consulted."""
        if ref in self.span_refs:
            return True
        span = _span(ref)
        return span is not None and self._overlaps(span)

    def _overlaps(self, span: SpanRef) -> bool:
        passages = self.passages
        return passages is not None and passages.overlaps(span)

    def blocks_target(self, kind: str, target_id: str) -> bool:
        return (kind, target_id) in self.targets

    def blocks_digest(self, digest: str) -> bool:
        return digest in self.digests

    def blocks_evidence(self, refs: list[str]) -> bool:
        """A note citing ``refs`` is withdrawn (its evidence digest, or any
        :meth:`blocks_cited` citation)."""
        return bool(refs) and (
            self.blocks_digest(evidence_digest(refs)) or any(self.blocks_cited(r) for r in refs)
        )

    def keep_refs(self, refs: Iterable[str]) -> list[str]:
        """``refs`` minus every withdrawn citation (:meth:`blocks_cited`, order kept)."""
        return [r for r in refs if not self.blocks_cited(r)]


__all__ = [
    "REASONS",
    "TARGET_KINDS",
    "WHOLE_CONVERSATION",
    "SuppressionIndex",
    "artifact_evidence_refs",
    "artifact_evidence_suppressed",
    "covered",
    "decision_evidence_suppressed",
    "evidence_digest",
    "evidence_ranges",
    "has_suppressions",
    "record_evidence",
    "record_target",
    "refs_wholly_covered",
    "suppressed_target_ids",
    "target_suppressed",
]
