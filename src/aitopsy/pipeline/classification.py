"""Membership versus privacy of compiled knowledge: what a decision *is* vs who may read it.

**Membership.** What a reader is shown about a decision -- its kind, bucket and rationale --
belongs to the decision's own claims: the candidates its creating Fold op
(``ADD_DECISION`` / ``SUPERSEDE``) minted it from. Candidates a ``NOOP`` merged into it
restate the same statement: they corroborate it and may tighten its bucket (a stricter
configured floor is preferred on equal statements), but never change its kind, statement
or rationale. A claim that merely cites the same words is never a member.

**Privacy.** Any candidate -- of any run, claim or kind -- whose excerpt overlaps one of
the decision's cited excerpts marks that text as protected, so the decision inherits the
strictest of those *sharers'* configured bucket floors, recommended lanes and source
(pin/turn) lanes, next to its own members', its Fold floors and its resolved span lanes.
Overlap is scoped by conversation, project, immutable revision and actual span: two
excerpts of one turn overlap only when their character ranges intersect, and a sharer
minted against another revision of that turn counts only while its digest still verifies
against the cited revision's text. A sharer that cannot be placed exactly (a legacy
multi-turn ref, or a decision ref without resolved text) is kept conservatively at turn
granularity. A bucket that has left the configured list requires a private reader.
Combining restrictions always keeps the strictest one. A pruned candidate's recorded
restriction (``evidence_restrictions``: span, scope, lane, bucket and the floor recorded
at commit, never text) overlapping a cited excerpt under the same scope and revision rules
adds its lane too, but it is never a member, a sharer or an id; a board without that
table (before schema 014) simply has none.

Cost: candidates of one conversation are read once per pass with an indexed prefix range
over ``candidates.span_ref`` (``idx_candidates_span_ref``) and kept per turn in a bounded
LRU, and NOOP members are read in ``IN`` batches over ``project_folds.target_id``, so the
compile loop never scans the candidate table per decision.
"""

from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.pipeline import delivery
from aitopsy.policy.taint import lane_of

CHUNK = 900
CONVERSATION_CACHE = 512
LIVE = ("VERIFIED", "PUBLISHED")

CANDIDATE_SQL = (
    "SELECT c.candidate_id, c.run_id, c.conv_id, c.segment_idx, c.kind, c.claim, "
    "c.recommended_lane, c.bucket, c.rationale, c.project_key, c.span_ref, "
    "COALESCE(s.pinned_lane, v.privacy_lane) AS src_lane FROM candidates c "
    "LEFT JOIN segment_ledger s ON s.run_id = c.run_id AND s.conv_id = c.conv_id "
    "AND s.segment_idx = c.segment_idx LEFT JOIN conversations v ON v.conv_id = c.conv_id "
)

RESTRICTIONS = "evidence_restrictions"
RESTRICTION_SQL = (
    "SELECT r.run_id, r.conv_id, r.segment_idx, r.project_key, r.span_ref, "
    "r.recommended_lane, r.bucket, r.floor_lane FROM evidence_restrictions r "
)

Claim = dict[str, Any]


def has_restrictions(conn: sqlite3.Connection) -> bool:
    """The board records pruned candidates' restrictions (schema 014; older boards do not)."""
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        (RESTRICTIONS,)).fetchone() is not None


def restriction_lanes(config: AitopsyConfig, row: Mapping[str, Any]) -> list[PrivacyLane]:
    """Explicit lane, recorded bucket floor and current configured floor of one record.

    The floor recorded at commit is kept, so a later, looser configuration never lowers
    the record; a stricter one (or a bucket that has left the list) raises it.
    """
    lanes = [lane_of(row[k]) for k in ("recommended_lane", "floor_lane") if row.get(k)]
    floor = delivery.bucket_floor(config, row.get("bucket"))
    if floor is not None:
        lanes.append(floor)
    return lanes


def rows_of(cur: sqlite3.Cursor) -> list[Claim]:
    """Rows as plain dicts, whatever the connection's row factory."""
    names = [d[0] for d in cur.description or ()]
    return [dict(zip(names, tuple(row), strict=True)) for row in cur.fetchall()]


def parse_span(raw: Any) -> SpanRef | None:
    if isinstance(raw, SpanRef):
        return raw
    try:
        return SpanRef.parse(str(raw))
    except (AitopsyError, ValueError, TypeError):
        return None


def conversation_bounds(conv_id: str) -> tuple[str, str]:
    """Half-open ``span_ref`` range of every ref of ``conv_id`` (``conv:`` .. ``conv;``)."""
    return conv_id + ":", conv_id + ";"


def payload_of(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _ids(payload: Mapping[str, Any]) -> list[str]:
    got = payload.get("candidate_ids")
    return [str(c) for c in got if c] if isinstance(got, list) else []


def _strs(value: Any) -> list[str]:
    return [str(v) for v in value if v] if isinstance(value, list) else []


def candidates_by_id(conn: sqlite3.Connection, cids: Iterable[str]) -> dict[str, Claim]:
    ordered = sorted({str(c) for c in cids if c})
    out: dict[str, Claim] = {}
    for start in range(0, len(ordered), CHUNK):
        chunk = ordered[start:start + CHUNK]
        marks = ",".join("?" * len(chunk))
        for row in rows_of(conn.execute(
                CANDIDATE_SQL + f"WHERE c.candidate_id IN ({marks})", chunk)):
            out[str(row["candidate_id"])] = row
    return out


def claim_lanes(config: AitopsyConfig, row: Mapping[str, Any]) -> list[PrivacyLane]:
    """Source (pin/turn) lane, recommended lane and configured bucket floor of one claim."""
    lanes = [lane_of(row[k]) for k in ("src_lane", "recommended_lane") if row.get(k)]
    floor = delivery.bucket_floor(config, row.get("bucket"))
    if floor is not None:
        lanes.append(floor)
    return lanes


def claim_floor(config: AitopsyConfig, row: Mapping[str, Any]) -> PrivacyLane:
    lanes = claim_lanes(config, row)
    return PrivacyLane.strictest(*lanes) if lanes else PrivacyLane.CLOUD


@dataclass(slots=True)
class Membership:
    """A decision's own claims, its NOOP-merged restatements and its Fold op metadata."""

    own: list[Claim] = field(default_factory=list)
    merged: list[Claim] = field(default_factory=list)
    floors: list[str] = field(default_factory=list)
    buckets: list[str] = field(default_factory=list)
    own_ids: list[str] = field(default_factory=list)


def load_memberships(
    conn: sqlite3.Connection, decisions: Sequence[tuple[str, str, Mapping[str, Any]]],
) -> dict[str, Membership]:
    """``decision_id -> Membership`` for ``(project, decision_id, creating payload)``.

    NOOP ops are read in ``IN`` batches over the indexed ``target_id`` and candidates in
    ``IN`` batches by id, so the cost follows the run's decisions, not the board.
    """
    out: dict[str, Membership] = {}
    projects: dict[str, str] = {}
    noop_ids: dict[str, list[str]] = defaultdict(list)
    for project, did, payload in decisions:
        member = Membership(own_ids=_ids(payload))
        if payload.get("floor_lane"):
            member.floors.append(str(payload["floor_lane"]))
        member.buckets.extend(_strs(payload.get("buckets")))
        out[str(did)] = member
        projects[str(did)] = str(project)
    ordered = sorted(out)
    for start in range(0, len(ordered), CHUNK):
        chunk = ordered[start:start + CHUNK]
        marks = ",".join("?" * len(chunk))
        for target, project, raw in conn.execute(
            "SELECT target_id, project_key, payload_json FROM project_folds "
            f"WHERE op_kind = 'NOOP' AND target_id IN ({marks}) ORDER BY project_key, seq",
            chunk,
        ).fetchall():
            if projects.get(str(target)) != str(project):
                continue
            payload = payload_of(raw)
            noop_ids[str(target)].extend(_ids(payload))
            member = out[str(target)]
            if payload.get("floor_lane"):
                member.floors.append(str(payload["floor_lane"]))
            member.buckets.extend(_strs(payload.get("buckets")))
    rows = candidates_by_id(conn, [c for m in out.values() for c in m.own_ids]
                            + [c for ids in noop_ids.values() for c in ids])
    for did, member in out.items():
        own = dict.fromkeys(member.own_ids)
        member.own = [rows[c] for c in own if c in rows]
        member.merged = [rows[c] for c in dict.fromkeys(noop_ids.get(did, ()))
                         if c in rows and c not in own]
    return out


def membership_of(conn: sqlite3.Connection, project: str, decision_id: str,
                  payload: Mapping[str, Any] | None = None) -> Membership:
    """One decision's membership (its creating payload is read when not supplied)."""
    if payload is None:
        row = conn.execute(
            "SELECT payload_json FROM project_folds WHERE new_id = ? AND project_key = ? "
            "AND op_kind IN ('ADD_DECISION', 'SUPERSEDE') ORDER BY seq LIMIT 1",
            (decision_id, project),
        ).fetchone()
        payload = payload_of(row[0]) if row is not None else {}
    return load_memberships(conn, [(project, decision_id, payload)])[decision_id]


def overlaps(ref: SpanRef, other: SpanRef, context: str | None = None) -> bool:
    """``other`` covers text of ``ref`` (same conversation; see the module docstring).

    Two single-turn excerpts of the same turn overlap only when their character ranges
    intersect and, given ``context`` (the cited revision's text of that turn), only
    while ``other``'s digest verifies against it. Anything else is compared by turns.
    """
    if ref.conv_id != other.conv_id:
        return False
    if not (other.turn_start <= ref.turn_end and ref.turn_start <= other.turn_end):
        return False
    if not (ref.turn_start == ref.turn_end == other.turn_start == other.turn_end):
        return True  # cannot be placed by characters: conservative, by turn
    if not (other.char_start < ref.char_end and ref.char_start < other.char_end):
        return False
    return context is None or other.verify(context)


@dataclass(slots=True)
class _Conversation:
    single: dict[int, list[tuple[SpanRef, Claim]]] = field(default_factory=dict)
    multi: list[tuple[SpanRef, Claim]] = field(default_factory=list)
    restrictions: list[tuple[SpanRef, Claim]] = field(default_factory=list)

    def near(self, ref: SpanRef) -> Iterator[tuple[SpanRef, Claim]]:
        lo, hi = ref.turn_start, ref.turn_end
        if hi - lo + 1 <= len(self.single):
            turns: Iterable[int] = range(lo, hi + 1)
        else:
            turns = sorted(t for t in self.single if lo <= t <= hi)
        for turn in turns:
            yield from self.single.get(turn, ())
        for span, row in self.multi:
            if span.turn_start <= hi and lo <= span.turn_end:
                yield span, row


class EvidenceIndex:
    """Candidates of each cited conversation (any run), loaded once per pass."""

    def __init__(self, conn: sqlite3.Connection, *, capacity: int = CONVERSATION_CACHE) -> None:
        self.conn = conn
        self.capacity = max(1, int(capacity))
        self.loads = 0
        self._convs: OrderedDict[str, _Conversation] = OrderedDict()
        self._restricted: bool | None = None

    def conversation(self, conv_id: str) -> _Conversation:
        hit = self._convs.get(conv_id)
        if hit is not None:
            self._convs.move_to_end(conv_id)
            return hit
        lo, hi = conversation_bounds(conv_id)
        conv = _Conversation()
        for row in rows_of(self.conn.execute(
            CANDIDATE_SQL + "WHERE c.span_ref >= ? AND c.span_ref < ? AND c.conv_id = ? "
            "ORDER BY c.candidate_id", (lo, hi, conv_id),
        )):
            span = parse_span(row["span_ref"])
            if span is None or span.conv_id != conv_id:
                continue
            if span.turn_start == span.turn_end:
                conv.single.setdefault(span.turn_start, []).append((span, row))
            else:
                conv.multi.append((span, row))
        if self._restricted is None:
            self._restricted = has_restrictions(self.conn)
        if self._restricted:
            conv.restrictions = conversation_restrictions(self.conn, conv_id)
        self.loads += 1
        self._convs[conv_id] = conv
        while len(self._convs) > self.capacity:
            self._convs.popitem(last=False)
        return conv

    def sharers(self, ref: SpanRef, project: str | None,
                context: str | None = None) -> list[Claim]:
        """Candidates of ``project`` whose excerpt overlaps ``ref`` (one revision)."""
        out: list[Claim] = []
        for span, row in self.conversation(ref.conv_id).near(ref):
            if row.get("project_key") == project and overlaps(ref, span, context):
                out.append(row)
        return out

    def exact(self, ref: SpanRef, project: str | None) -> list[Claim]:
        """Candidates of ``project`` citing exactly ``ref``."""
        text = ref.format()
        return [row for span, row in self.conversation(ref.conv_id).near(ref)
                if row.get("project_key") == project and span.format() == text]

    def restrictions(self, ref: SpanRef, project: str | None,
                     context: str | None = None) -> list[Claim]:
        """Pruned candidates' restrictions of ``project`` overlapping ``ref`` (one revision).

        Never candidates: they add a lane, not a member, a sharer or an id.
        """
        return [row for span, row in self.conversation(ref.conv_id).restrictions
                if row.get("project_key") == project and overlaps(ref, span, context)]


def conversation_restrictions(conn: sqlite3.Connection, conv_id: str
                              ) -> list[tuple[SpanRef, Claim]]:
    """``(span, record)`` of ``conv_id``'s restrictions (indexed prefix range on span_ref)."""
    lo, hi = conversation_bounds(conv_id)
    out = []
    for row in rows_of(conn.execute(
        RESTRICTION_SQL + "WHERE r.span_ref >= ? AND r.span_ref < ? AND r.conv_id = ? "
        "ORDER BY r.span_ref, r.run_id", (lo, hi, conv_id),
    )):
        span = parse_span(row["span_ref"])
        if span is not None and span.conv_id == conv_id:
            out.append((span, row))
    return out


def _statement_claims(statement: str, rows: Iterable[Claim]) -> list[Claim]:
    """Legacy fallback: exact-ref candidates whose claim *is* the decision statement."""
    text = statement.strip()
    out = []
    for row in rows:
        claim = str(row.get("claim") or "").strip()
        if claim and (text == claim or text.startswith(claim + "\n")):
            out.append(row)
    return out


@dataclass(frozen=True, slots=True)
class Classification:
    """Kind, bucket and lane of one decision plus the claims that fed each part."""

    kind: str
    bucket: str | None
    lane: PrivacyLane
    own: tuple[Claim, ...]
    merged: tuple[str, ...]
    shared: tuple[str, ...]

    @property
    def rationale_claims(self) -> tuple[Claim, ...]:
        return self.own


def classify(
    config: AitopsyConfig, *, statement: str, membership: Membership, spans: Sequence[Any],
    project: str | None, index: EvidenceIndex, extra_lanes: Iterable[PrivacyLane] = (),
) -> Classification:
    """Kind/bucket from the decision's own claims; lane from members *and* sharers.

    ``spans`` are the decision's resolved, digest-checked spans
    (:class:`~aitopsy.evidence.projection.ResolvedSpan`, whose ``context`` is the cited
    revision's turn text). ``extra_lanes`` joins known restrictions (a profile statement,
    the lane an existing copy already carries) that may never be lowered.
    """
    own = list(membership.own)
    if not own and not membership.own_ids:
        seen: dict[str, Claim] = {}
        for span in spans:
            for row in index.exact(span.span_ref, project):
                seen.setdefault(str(row["candidate_id"]), row)
        own = _statement_claims(statement, [seen[k] for k in sorted(seen)])
    kind = delivery.artifact_kind(r.get("kind") for r in own)
    bucket = delivery.dominant_bucket(config, [
        *(r.get("bucket") for r in own), *(r.get("bucket") for r in membership.merged),
        *membership.buckets])
    lanes: list[PrivacyLane] = list(extra_lanes)
    lanes += [span.privacy_lane for span in spans]
    lanes += [lane_of(v) for v in membership.floors]
    members = {str(r["candidate_id"]) for r in (*own, *membership.merged)}
    for row in (*own, *membership.merged):
        lanes += claim_lanes(config, row)
    shared: dict[str, Claim] = {}
    for span in spans:
        ref = span.span_ref
        context = getattr(span, "context", "") or None
        if ref.turn_start != ref.turn_end:
            context = None
        for row in index.sharers(ref, project, context):
            cid = str(row["candidate_id"])
            if cid not in members:
                shared.setdefault(cid, row)
        for row in index.restrictions(ref, project, context):
            lanes += restriction_lanes(config, row)
    for row in shared.values():
        lanes += claim_lanes(config, row)
    lane = delivery.effective_lane(config, bucket=bucket, lanes=lanes)
    return Classification(kind, bucket, lane, tuple(own),
                          tuple(sorted(str(r["candidate_id"]) for r in membership.merged)),
                          tuple(sorted(shared)))


def evidence_floor(
    conn: sqlite3.Connection, config: AitopsyConfig, refs: Iterable[str], project: str | None,
    *, index: EvidenceIndex | None = None,
) -> PrivacyLane | None:
    """Strictest restriction of ``project``'s claims citing text that overlaps ``refs``.

    For readers of an already compiled copy (a delivered artifact's citations): a copy
    compiled before its words were restricted is read at the stricter lane. Only the
    refs' coordinates are compared (no revision text is read), which can only keep more.
    ``None`` when no claim of the project cites any of that text.
    """
    found = index if index is not None else EvidenceIndex(conn)
    lanes: list[PrivacyLane] = []
    for raw in refs:
        span = parse_span(raw)
        if span is not None:
            for row in found.sharers(span, project):
                lanes += claim_lanes(config, row)
            for row in found.restrictions(span, project):
                lanes += restriction_lanes(config, row)
    return PrivacyLane.strictest(*lanes) if lanes else None


def current_lane(
    conn: sqlite3.Connection, config: AitopsyConfig, refs: Iterable[str], project: str | None,
    stored: PrivacyLane, bucket: str | None, *, index: EvidenceIndex | None = None,
) -> PrivacyLane:
    """Recheck a compiled note against the current policy and overlapping claims."""
    if stored is PrivacyLane.PRIVATE:
        return stored
    own = delivery.bucket_floor(config, bucket)
    shared = evidence_floor(conn, config, refs, project, index=index)
    return PrivacyLane.strictest(stored, own or stored, shared or stored)


def run_floors(conn: sqlite3.Connection, config: AitopsyConfig, run_id: str
               ) -> dict[str, list[tuple[SpanRef, Claim, PrivacyLane]]]:
    """``conv -> [(span, candidate, floor)]`` of this run's claims restricted above cloud."""
    out: dict[str, list[tuple[SpanRef, Claim, PrivacyLane]]] = defaultdict(list)
    for row in rows_of(conn.execute(CANDIDATE_SQL + "WHERE c.run_id = ? ORDER BY c.candidate_id",
                                    (run_id,))):
        floor = claim_floor(config, row)
        span = parse_span(row["span_ref"])
        if span is None or floor is PrivacyLane.CLOUD:
            continue
        out[span.conv_id].append((span, row, floor))
    if has_restrictions(conn):  # the run's pruned candidates' records (never candidates)
        for row in rows_of(conn.execute(
                RESTRICTION_SQL + "WHERE r.run_id = ? ORDER BY r.restriction_id", (run_id,))):
            lanes = restriction_lanes(config, row)
            span = parse_span(row["span_ref"])
            floor = PrivacyLane.strictest(*lanes) if lanes else PrivacyLane.CLOUD
            if span is not None and floor is not PrivacyLane.CLOUD:
                out[span.conv_id].append((span, row, floor))
    return dict(out)


def turn_floors(conn: sqlite3.Connection, conv_id: str, bucket_floors: Mapping[str, str],
                project: str | None) -> list[tuple[int, int, PrivacyLane]]:
    """``(turn_start, turn_end, floor)`` of every candidate of ``conv_id`` above cloud.

    For readers that can only place text by turns (episode rollups); bucket floors come
    from the caller so a verifier without a full config judges the same way.
    """
    lo, hi = conversation_bounds(conv_id)
    out: list[tuple[int, int, PrivacyLane]] = []
    rows = rows_of(conn.execute(
        CANDIDATE_SQL + "WHERE c.span_ref >= ? AND c.span_ref < ? AND c.conv_id = ?",
        (lo, hi, conv_id),
    ))
    if has_restrictions(conn):  # pruned candidates' records count like claims
        rows += [row for _span, row in conversation_restrictions(conn, conv_id)]
    for row in rows:
        if project is not None and row.get("project_key") != project:
            continue
        span = parse_span(row["span_ref"])
        if span is None or span.conv_id != conv_id:
            continue
        lanes = [lane_of(row[k]) for k in ("src_lane", "recommended_lane", "floor_lane")
                 if row.get(k)]
        floor = bucket_floors.get(str(row.get("bucket") or ""))
        if floor:
            lanes.append(lane_of(floor))
        lane = PrivacyLane.strictest(*lanes) if lanes else PrivacyLane.CLOUD
        if lane is not PrivacyLane.CLOUD:
            out.append((span.turn_start, span.turn_end, lane))
    return out


__all__ = [
    "CANDIDATE_SQL",
    "Classification",
    "EvidenceIndex",
    "Membership",
    "candidates_by_id",
    "claim_floor",
    "claim_lanes",
    "classify",
    "conversation_bounds",
    "conversation_restrictions",
    "current_lane",
    "evidence_floor",
    "has_restrictions",
    "load_memberships",
    "membership_of",
    "overlaps",
    "parse_span",
    "payload_of",
    "restriction_lanes",
    "rows_of",
    "run_floors",
    "turn_floors",
]
