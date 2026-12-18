"""Episode & decision trajectory compilation into ``ArtifactKind.MEMORY_MAP`` artifacts.

Rollups are planned strictly per ``(project_key, period, bucket, lane)``: one map never
mixes projects, buckets or lanes, so a ``cloud`` map can never carry a ``local_only``
episode. An episode's lane also joins the restriction of every claim of its project on
its turns (configured bucket floor, recommended and source lane, any run;
:func:`~aitopsy.pipeline.classification.turn_floors`), so a summary never republishes
protected words below the lane their own claim needs. Named projects roll up over the
whole run (``period = "all"``); unknown provenance (``__unknown__:<store>``) rolls up
per calendar month and never pulls in the store-wide, unscoped decision log. Episodes of
``NO_SIGNAL`` units (routine work) and episodes whose turns are suppressed by the
operator are skipped, and a suppressed map is never re-published. Each map ID includes
``v2:<run_id>:...`` to avoid reusing a remote document key retired under an earlier scheme.

:func:`plan_rollup_groups` is shared with the ``I16`` verifier so the verifier demands a
memory map exactly when this compiler would have produced one.

Each bullet is bound to evidence inside its own episode: the most relevant window of an
eligible turn (typed, pasted, assistant or tool output, never thinking) that passes the
summary support check (:mod:`aitopsy.policy.support`). The map pulls back exactly that
window as a byte-verified sub-span, so a greeting or an unrelated early turn can never
stand in for a later assertion. A ``resolved`` label without a reported result in the
window is rendered ``unknown``. When more than :data:`_MAX_BULLETS` episodes qualify,
the terminal episodes and every corrected episode are kept, and the rest are chosen
for novelty; the header states how many supported episodes were left out.

A summary never republishes a replaced fact as current (:class:`StaleEvidence`): an
episode whose cited window shares a turn with evidence only superseded decisions stand
on (the same ref, an overlapping ref, or the turn the stale quote was cut from), or whose
gist restates a superseded statement no active decision restates, is left out of the map
(in the run that superseded it as in any later one), and I16 judges groups the same way.
Earlier maps that already carry such a bullet are withdrawn by the compiler with the
supersession (:func:`stale_dependency`).

The rendered map is checked before it is written, exactly as delivery and I18 check the
stored map (:func:`~aitopsy.evidence.grounding.body_support` over every citation the stored
version carries, including those an earlier version keeps because a write of it may have
reached a destination). A map that passes is written unchanged. Otherwise an episode
whose rendered line no single cited span supports is left out (the map stays while enough
episodes remain), and the optional key decisions return newest first, each only while the
whole map with its evidence still passes. A decision left out keeps its own cited note,
and its otherwise unused evidence is not pulled back.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.board import liveness_store as lstore
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.board.suppressions import SuppressionIndex, evidence_digest
from aitopsy.config import AitopsyConfig
from aitopsy.domain.artifact import MAX_SYNTHESIZED_CODE_SHARE, MAX_VERBATIM_CHARS, ArtifactKind
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError
from aitopsy.evidence.grounding import (
    body_support,
    checked_text,
    cited_span,
    grounded_statement,
    map_line_claim,
    span_evidence,
    withdrawn_repeat,
)
from aitopsy.evidence.projection import ResolvedSpan
from aitopsy.evidence.projection_history import pin_row, pinned_turn_range
from aitopsy.evidence.withdrawn_repeats import Repeats, proofs
from aitopsy.paths import AppPaths
from aitopsy.pipeline import classification, delivery
from aitopsy.pipeline import provenance as prov_mod
from aitopsy.pipeline.fold_index import FoldIndex
from aitopsy.pipeline.fold_semantics import Relation, relation, signature
from aitopsy.policy.identity import identity_claim, safe_synthesis
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.support import Evidence, check_support, success_evidence
from aitopsy.policy.support_lex import analyse, overlap_hint, scored_windows
from aitopsy.policy.support_tags import episode_task, split_episode_tag
from aitopsy.policy.taint import UNKNOWN_PROJECT, lane_of

MIN_PROJECT_EPISODES = 2
MIN_UNKNOWN_EPISODES = 3
ROLLUP_ID_SCHEME = "v2"
_MAX_BULLETS = 24
_TERMINAL_BULLETS = 6
_WINDOW_CHARS = MAX_VERBATIM_CHARS
_TURNS_CHECKED = 8  # most overlapping eligible turns per episode that get the full check
# Evidence authors a summary may cite, most trusted first. Tool output can report an
# observed result; it never grants instruction authority (maps are never directives).
_EPISODE_AUTHORS = {"human_typed": 0, "human_pasted": 1, "assistant": 2, "tool_result": 3}


def _summary_text(line: str) -> str:
    """A bullet without its "- " and the renderer's exact tag; any other bracket stays."""
    tagged = split_episode_tag(line)
    return (tagged[1] if tagged else line.lstrip()[2:]).strip()


def _refs_of(raw: Any) -> list[str]:
    try:
        got = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [str(r) for r in got if isinstance(r, str)] if isinstance(got, list) else []


def _turns(ref: str) -> tuple[str, int, int] | None:
    try:
        span = SpanRef.parse(ref)
    except (AitopsyError, ValueError):
        return None
    return span.conv_id, span.turn_start, span.turn_end


def shares_turn(refs: Sequence[str], others: Sequence[str]) -> bool:
    """Some ref of ``refs`` shares a cited turn with some ref of ``others``."""
    ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ref in others:
        got = _turns(ref)
        if got:
            ranges[got[0]].append((got[1], got[2]))
    for ref in refs:
        got = _turns(ref)
        if got and any(a <= got[2] and got[1] <= b for a, b in ranges.get(got[0], ())):
            return True
    return False


def _restates(text: str, index: FoldIndex) -> bool:
    sig = signature(text)
    return any(relation(sig, sub) is Relation.SAME
               for entry in index.related(sig) for sub in entry.subs)


def summary_lines(body: str) -> list[str]:
    """The synthesized bullets of a memory map (episode and key-decision lines)."""
    sections = prov_mod.body_sections(body)
    lines = [*sections.get("", []), *sections.get("key decisions", [])]
    return [_summary_text(ln) for ln in lines if ln.lstrip().startswith("- ")]


class StaleEvidence:
    """Evidence and statements that only the superseded decisions of a project stand on.

    ``covers`` is true for a ref sharing a turn with a superseded decision's evidence that
    no active decision cites; ``restates`` for text that is the ``SAME`` fact as a superseded
    statement and not the ``SAME`` as any active one (a value changed back is current).
    Loaded once per project (one pass over its decision records).
    """

    def __init__(self, superseded: Sequence[dict[str, Any]],
                 active: Sequence[dict[str, Any]]) -> None:
        live = {ref for d in active for ref in _refs_of(d.get("span_refs_json"))}
        self._ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for dec in superseded:
            for ref in _refs_of(dec.get("span_refs_json")):
                got = _turns(ref) if ref not in live else None
                if got:
                    self._ranges[got[0]].append((got[1], got[2]))
        self._superseded, self._active = list(superseded), list(active)
        self._index: tuple[FoldIndex, FoldIndex] | None = None

    @classmethod
    def load(cls, conn: sqlite3.Connection, project: str) -> StaleEvidence:
        old: list[dict[str, Any]] = []
        live: list[dict[str, Any]] = []
        for did, status, statement, raw in conn.execute(
            "SELECT decision_id, status, statement, span_refs_json FROM decision_records "
            "WHERE project_key = ? ORDER BY created_at, decision_id", (project,),
        ):
            item = {"decision_id": str(did), "statement": str(statement or ""),
                    "span_refs_json": raw}
            (old if status == "SUPERSEDED" else live).append(item)
        return cls(old, live)

    def __bool__(self) -> bool:
        return bool(self._superseded)

    def covers(self, ref: SpanRef) -> bool:
        return any(a <= ref.turn_end and ref.turn_start <= b
                   for a, b in self._ranges.get(ref.conv_id, ()))

    def restates(self, text: str) -> bool:
        if not self._superseded or not text.strip():
            return False
        if self._index is None:
            self._index = (FoldIndex(self._superseded), FoldIndex(self._active))
        old, live = self._index
        return _restates(text, old) and not _restates(text, live)


def stale_dependency(refs: Sequence[str], body: str, cause_refs: Sequence[str],
                     cause_statement: str) -> bool:
    """An auxiliary copy (``refs`` + rendered ``body``) depends on a superseded decision.

    It cites a turn the superseded decision's evidence was cut from (same or overlapping
    ref, or its citation context), or one of its bullets restates the superseded fact.
    Shared by the compiler's withdrawal and the I16 proof that accepts it.
    """
    if shares_turn(refs, cause_refs):
        return True
    if not cause_statement.strip():
        return False
    index = FoldIndex([{"decision_id": "cause", "statement": cause_statement}])
    return any(_restates(line, index) for line in summary_lines(body) if line)


def _rollup_id(key: str) -> str:
    return "ar_mm_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:18]


def rollup_id_for(run_id: str, project: str, period: str, bucket: str, lane: str) -> str:
    return _rollup_id(f"{ROLLUP_ID_SCHEME}:{run_id}:{project}:{period}:{bucket}:{lane}")


@dataclass(frozen=True, slots=True)
class RollupGroup:
    project_key: str
    period: str
    bucket: str
    lane: str
    rows: tuple[sqlite3.Row, ...]

    @property
    def unknown(self) -> bool:
        return self.project_key.startswith(UNKNOWN_PROJECT)

    @property
    def gists(self) -> int:
        return sum(1 for r in self.rows if str(r["gist"] or "").strip())

    @property
    def qualifies(self) -> bool:
        if self.unknown:
            return len(self.rows) >= MIN_UNKNOWN_EPISODES
        need = MIN_PROJECT_EPISODES if self.gists >= 2 else 3
        return len(self.rows) >= need


def _bucket_for(buckets: Sequence[str], raw: Any, project: str) -> str:
    if raw in buckets:
        return str(raw)
    if project.startswith(UNKNOWN_PROJECT) and "personal" in buckets:
        return "personal"
    return "engineering" if "engineering" in buckets else str(buckets[0])


def plan_rollup_groups(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    buckets: Sequence[str],
    bucket_floors: dict[str, str] | None = None,
    suppressed: SuppressionIndex | None = None,
) -> list[RollupGroup]:
    """Every ``(project, period, bucket, lane)`` group of this run's eligible episodes."""
    rows = conn.execute(
        "SELECT ea.*, COALESCE(p.project_key, s.pinned_project, v.project_key, ?) AS pk, "
        "v.privacy_lane, s.pinned_lane, p.privacy_lane AS frozen_lane, v.harness, "
        "v.started_at, s.knowledge_verdict FROM episode_annotations ea "
        "JOIN conversations v ON v.conv_id = ea.conv_id "
        "LEFT JOIN segment_ledger s ON s.run_id = ea.run_id AND s.conv_id = ea.conv_id "
        "AND s.segment_idx = ea.segment_idx "
        "LEFT JOIN run_evidence_pins p ON p.run_id=ea.run_id AND p.conv_id=ea.conv_id "
        "WHERE ea.run_id = ? ORDER BY COALESCE(v.started_at, ''), ea.conv_id, ea.segment_idx, "
        "ea.turn_start, ea.turn_end",
        (UNKNOWN_PROJECT, run_id),
    ).fetchall()
    if not rows:
        return []
    cand_buckets = {
        (r["conv_id"], int(r["segment_idx"])): r["bucket"]
        for r in conn.execute(
            "SELECT conv_id, segment_idx, MIN(bucket) AS bucket FROM candidates "
            "WHERE run_id = ? AND bucket IS NOT NULL GROUP BY conv_id,segment_idx "
            "HAVING COUNT(DISTINCT bucket)=1", (run_id,)
        )
    }
    sidx = suppressed if suppressed is not None else SuppressionIndex.load(conn)
    floors = bucket_floors or {}
    claimed: dict[tuple[str, str], list[tuple[int, int, PrivacyLane]]] = {}
    groups: dict[tuple[str, str, str, str], list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        if r["knowledge_verdict"] == "NO_SIGNAL":
            continue  # routine work: its gist is not durable knowledge
        if sidx.ranges and _episode_suppressed(sidx, r):
            continue
        pk = str(r["pk"] or UNKNOWN_PROJECT)
        bucket = _bucket_for(
            buckets, r["bucket"] or cand_buckets.get((r["conv_id"], int(r["segment_idx"]))), pk)
        lanes = [lane_of(r["privacy_lane"])]
        lanes.extend(lane_of(r[k]) for k in ("pinned_lane", "frozen_lane") if r[k])
        if floors.get(bucket):
            lanes.append(lane_of(floors[bucket]))
        # A summary of turns a claim restricted (any run of this project: its bucket floor,
        # recommended or source lane) is restricted alike, even when that claim's own
        # category differs. Turn granularity: a bullet's window is chosen later.
        key = (str(r["conv_id"]), pk)
        if key not in claimed:
            claimed[key] = classification.turn_floors(conn, key[0], floors, pk)
        lanes.extend(lane for lo, hi, lane in claimed[key]
                     if lo <= int(r["turn_end"]) and hi >= int(r["turn_start"]))
        lane = PrivacyLane.strictest(*lanes).value
        period = (str(r["started_at"] or "")[:7] or "undated") if pk.startswith(
            UNKNOWN_PROJECT) else "all"
        groups[(pk, period, bucket, lane)].append(r)
    return [RollupGroup(pk, period, bucket, lane, tuple(grp))
            for (pk, period, bucket, lane), grp in sorted(groups.items())]


def _episode_suppressed(sidx: SuppressionIndex, row: sqlite3.Row) -> bool:
    for start, end in sidx.ranges.get(str(row["conv_id"]), ()):
        if start == -1 or (int(row["turn_start"]) <= end and int(row["turn_end"]) >= start):
            return True
    return False


def _episode_turns(conn: sqlite3.Connection, proj: sqlite3.Connection, row: sqlite3.Row
                   ) -> list[Any]:
    conv, start, end = row["conv_id"], row["turn_start"], row["turn_end"]
    pin = pin_row(conn, row["run_id"], conv)
    if pin:
        return list(pinned_turn_range(proj, str(pin[0]), start, end, binding=(pin, conv)))
    return proj.execute(
        "SELECT span_ref,author_kind,message_kind,turn_index FROM projection_turns "
        "WHERE conv_id=? AND turn_index BETWEEN ? AND ? ORDER BY turn_index", (conv, start, end)
    ).fetchall()


def _window_span(conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str,
                 span: ResolvedSpan, lo: int, hi: int, project: str) -> ResolvedSpan | None:
    """Byte-verified sub-span ``span.text[lo:hi]`` (the whole span when it is the window)."""
    if lo == 0 and hi >= len(span.text):
        return span
    ref = span.span_ref
    joined = span.context or span.text
    base = ref.char_start if span.context else 0
    try:
        sub = SpanRef.from_text(ref.conv_id, ref.turn_start, ref.turn_end, joined,
                                base + lo, base + hi)
        return cited_span(conn, proj, run_id, sub.format(), project)
    except (AitopsyError, ValueError):
        return None


def episode_support(
    conn: sqlite3.Connection, proj: sqlite3.Connection, row: sqlite3.Row, project: str,
    sidx: SuppressionIndex, *, stale: StaleEvidence | None = None,
    repeats: Callable[[str], Repeats] | None = None,
) -> tuple[ResolvedSpan, str] | None:
    """The best supported window inside this exact episode, never a nearby greeting.

    Every eligible turn of the episode is considered. A window must pass the summary
    support check (values, polarity, mood, outcome, two shared content words); among
    supported windows the most relevant wins, then the later turn, then the more
    trusted author. Returns ``(verified sub-span, rendered bullet)``. With ``stale``, an
    episode whose window shares a turn with superseded-only evidence, or whose gist
    restates a superseded fact, is not summarized (``None``).
    """
    gist = str(row["gist"] or row["intent"] or "").strip()
    outcome = str(row["outcome"] or "unknown")
    task = episode_task(row["task_class"])  # never a free-form label
    if not gist or identity_claim(gist) or identity_claim(f"- [{outcome}/{task}] {gist}"):
        return None
    best: tuple[tuple[int, int, int], ResolvedSpan, int, int] | None = None
    stems = analyse(gist).stems()
    need = min(2, len(stems))
    eligible: list[tuple[int, int, str, ResolvedSpan]] = []
    for turn in _episode_turns(conn, proj, row):
        author = str(turn["author_kind"])
        if author not in _EPISODE_AUTHORS or turn["message_kind"] == "thinking":
            continue
        ref = str(turn["span_ref"])
        if sidx.blocks_ref(ref):
            continue
        try:
            span = cited_span(conn, proj, row["run_id"], ref, project)
        except AitopsyError:
            continue
        low = span.text.casefold()
        if (need and sum(1 for st in stems if st in low) < need) or identity_claim(span.text) or (
                not safe_synthesis(gist, [span.text])):
            continue
        eligible.append((overlap_hint(gist, span.text), int(turn["turn_index"]), author, span))
    eligible.sort(key=lambda item: (-item[0], -item[1]))
    for _hint, turn_index, author, span in eligible[:_TURNS_CHECKED]:
        context = span.context or span.text
        base = span.span_ref.char_start if span.context else 0
        for lo, hi, score in scored_windows(gist, span.text, limit=3, max_chars=_WINDOW_CHARS):
            item = Evidence(span.text[lo:hi], context=context, offset=base + lo, author=author)
            if not check_support(gist, [item], summary=True):
                continue
            rank = (score, turn_index, -_EPISODE_AUTHORS[author])
            if best is None or rank > best[0]:
                best = (rank, span, lo, hi)
            break
    if best is None:
        return None
    _rank, span, lo, hi = best
    window = _window_span(conn, proj, row["run_id"], span, lo, hi, project)
    # Test the cited characters, not the whole input message. An independent
    # sentence can still support a bullet beside a withdrawn passage. Check
    # the version that supported the episode as well as today's positions.
    if window is None or sidx.blocks_cited(window.span_ref.format()):
        return None
    if withdrawn_repeat(conn, proj, row["run_id"], [window],
                        repeats or proofs(conn, proj, sidx.ranges, sidx.span_refs)):
        return None
    if stale and (stale.covers(window.span_ref) or stale.restates(gist)):
        return None  # it would republish a replaced fact as current
    label = outcome
    if outcome == "resolved" and not (success_evidence(gist) and success_evidence(window.text)):
        label = "unknown"  # an adjacent success cannot resolve a request
    return window, f"- [{label}/{task}] {gist}"


def _corrected(row: sqlite3.Row) -> bool:
    try:
        return bool(json.loads(row["corrections_json"] or "[]"))
    except (ValueError, TypeError, IndexError, KeyError):
        return False


def select_bullets(hits: Sequence[tuple[sqlite3.Row, ResolvedSpan, str]],
                   limit: int = _MAX_BULLETS) -> list[int]:
    """Chronological indexes of the bullets to keep when more than ``limit`` qualify.

    Terminal episodes (the latest conclusions) and corrected episodes always stay; the
    remaining budget goes to the most novel gists so a long history keeps its range.
    """
    count = len(hits)
    if count <= limit:
        return list(range(count))
    keep = set(range(max(0, count - _TERMINAL_BULLETS), count))
    keep |= {idx for idx, (row, _span, _bullet) in enumerate(hits) if _corrected(row)}
    if len(keep) > limit:
        return sorted(keep)[-limit:]
    words = [analyse(bullet).stems() for _row, _span, bullet in hits]

    def overlap(idx: int) -> float:
        def jaccard(other: int) -> float:
            union = words[idx] | words[other]
            return len(words[idx] & words[other]) / len(union) if union else 1.0
        return max((jaccard(other) for other in keep), default=0.0)

    while len(keep) < limit:
        rest = [idx for idx in range(count) if idx not in keep]
        keep.add(min(rest, key=lambda idx: (overlap(idx), idx)))
    return sorted(keep)


def _decision_floors(conn: sqlite3.Connection, pk: str, did: str,
                     bucket: str | None) -> list[PrivacyLane]:
    lanes: list[PrivacyLane] = []
    for (raw,) in conn.execute(
        "SELECT payload_json FROM project_folds WHERE project_key = ? AND ((new_id = ? AND "
        "op_kind IN ('ADD_DECISION', 'SUPERSEDE')) OR (target_id = ? AND op_kind = 'NOOP'))",
        (pk, did, did),
    ):
        try:
            payload = json.loads(raw or "{}")
            if bucket and set(payload.get("buckets") or []) != {bucket}:
                return []
            floor = payload.get("floor_lane")
        except (ValueError, AttributeError, TypeError):
            return []
        lanes.append(lane_of(floor) if floor else PrivacyLane.PRIVATE)
    return lanes


@dataclass(frozen=True, slots=True)
class _Decision:
    """One provable key decision: its bullet, cited refs, verified spans and Fold floors."""

    bullet: str
    refs: tuple[str, ...]
    spans: tuple[ResolvedSpan, ...]
    floors: tuple[PrivacyLane, ...]


def provable_decisions(
    conn: sqlite3.Connection, proj: sqlite3.Connection, pk: str, limit: int = 6,
    *, suppressed: SuppressionIndex | None = None, bucket: str | None = None,
    authors: list[str] | None = None, run_id: str | None = None,
    lane: PrivacyLane = PrivacyLane.PRIVATE, pulled: list[tuple[str, str]] | None = None,
    verified: list[ResolvedSpan] | None = None,
    repeats: Callable[[str], Repeats] | None = None,
) -> tuple[list[str], list[str], list[PrivacyLane]]:
    """Active-head bullets backed by verified evidence: ``(bullets, refs, lane floors)``.

    A decision whose span refs cannot be resolved and digest-checked is omitted (as is
    any suppressed span), and every kept decision contributes its verified refs and Fold
    floor lanes so the memory map can never be routed below its strictest decision.
    Unknown-provenance compartments have no project log: they never get decisions.
    """
    if pk.startswith(UNKNOWN_PROJECT) or limit < 1:
        return [], [], []
    sidx = suppressed if suppressed is not None else SuppressionIndex.load(conn)
    if repeats is None:
        repeats = proofs(conn, proj, sidx.ranges, sidx.span_refs)
    bullets: list[str] = []
    refs: list[str] = []
    lanes: list[PrivacyLane] = []
    for item in _decisions(conn, proj, pk, limit, sidx=sidx, bucket=bucket, run_id=run_id,
                           lane=lane, repeats=repeats):
        if verified is not None:
            verified.extend(item.spans)
        if authors is not None:
            authors.extend(a.value for span in item.spans for a in span.author_kinds)
        bullets.append(item.bullet)
        for ref, span in zip(item.refs, item.spans, strict=True):
            if ref not in refs:
                refs.append(ref)
                if pulled is not None and all(ref != r for r, _ in pulled):
                    pulled.append((ref, span.text))
        lanes.extend(s.privacy_lane for s in item.spans)
        lanes.extend(item.floors)
    return bullets, refs, lanes


def _decisions(
    conn: sqlite3.Connection, proj: sqlite3.Connection, pk: str, limit: int, *,
    sidx: SuppressionIndex, bucket: str | None, run_id: str | None, lane: PrivacyLane,
    repeats: Callable[[str], Repeats],
) -> list[_Decision]:
    """The ``limit`` newest provable decisions, one by one (see :func:`provable_decisions`)."""
    found: list[_Decision] = []
    if pk.startswith(UNKNOWN_PROJECT) or limit < 1:
        return found
    for did, stmt, raw_refs, run in conn.execute(
        "SELECT d.decision_id,d.statement,d.span_refs_json,f.run_id "
        f"FROM {lstore.active_source(conn)} d JOIN project_folds f ON f.new_id=d.decision_id "
        "AND f.project_key=d.project_key AND f.op_kind IN ('ADD_DECISION','SUPERSEDE') "
        "WHERE d.project_key=? AND d.status='ACTIVE' AND (? IS NULL OR f.run_id=?) "
        "ORDER BY d.created_at DESC,d.decision_id", (pk, run_id, run_id),
    ):
        # A word boundary can still remove a condition or reverse a decision.
        # Keep a complete bullet or leave this row and its references out.
        text = " ".join(str(stmt).split())
        if len(text) > MAX_VERBATIM_CHARS:
            continue
        floors = _decision_floors(conn, pk, did, bucket)
        if (not floors or any(f.rank > lane.rank for f in floors) or identity_claim(stmt)
                or sidx.blocks_target("decision", did)):
            continue
        try:
            cited = [str(r) for r in json.loads(raw_refs or "[]") if r]
            if (not cited or sidx.keep_refs(cited) != cited
                    or sidx.blocks_digest(evidence_digest(cited))):
                continue
            spans = [cited_span(conn, proj, run, ref, pk) for ref in cited]
        except (AitopsyError, ValueError):
            continue
        if (withdrawn_repeat(conn, proj, run, spans, repeats)
                or any(s.privacy_lane.rank > lane.rank for s in spans)
                or not grounded_statement(stmt, spans)):
            continue
        if run_id is not None and any(not conn.execute(
            "SELECT 1 FROM segment_ledger WHERE run_id=? AND conv_id=? AND turn_start<=? "
            "AND turn_end>? AND state IN ('MAPPED_SIGNAL','MAPPED_NO_SIGNAL') LIMIT 1",
            (run_id, span.span_ref.conv_id, span.span_ref.turn_start, span.span_ref.turn_end),
        ).fetchone() for span in spans):
            continue
        found.append(_Decision(f"- {text}", tuple(cited), tuple(spans), tuple(floors)))
        if len(found) >= limit:
            break
    return found


def _render(
    title: str, header: str, group: RollupGroup, bullets: list[str], dec_bullets: list[str],
    pulled: list[tuple[str, str]], supported: int | None = None,
) -> str:
    count = f"{len(bullets)} of {supported}" if supported and supported > len(bullets) else (
        str(len(bullets)))
    lines = [f"# {title}", "", header, "",
             f"Episodes distilled: {count} (bucket: {group.bucket})", "", *bullets]
    if dec_bullets:
        lines.extend(["", "## Key Decisions", "", header, "", *dec_bullets])
    lines.extend(["", "## Evidence (verbatim pullback)", "", header, ""])
    for ref_str, txt in pulled:
        lines.extend([f"- `{ref_str}`", "", "```text", txt, "```", ""])
    return "\n".join(lines)


def rollup_project_memory_maps(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    store: ObjectStore,
    config: AitopsyConfig,
    run_id: str,
    stats: Counter[str],
    *,
    upsert_fn: Any,
    paths: AppPaths | None = None,
    suppressed: SuppressionIndex | None = None,
) -> int:
    """Compile chronological episode-gist ``memory_map`` artifacts per rollup group."""
    sidx = suppressed if suppressed is not None else SuppressionIndex.load(conn)
    repeats = proofs(conn, proj, sidx.ranges, sidx.span_refs)
    created_maps = 0
    stale: dict[str, StaleEvidence] = {}
    for group in plan_rollup_groups(
        conn, run_id, buckets=config.privacy.buckets,
        bucket_floors=dict(config.privacy.bucket_floors), suppressed=sidx,
    ):
        if not group.qualifies:
            continue
        if group.project_key not in stale:
            stale[group.project_key] = StaleEvidence.load(conn, group.project_key)
        created_maps += int(_compile_group(conn, proj, store, config, run_id, group, stats,
                                           upsert_fn=upsert_fn, paths=paths, sidx=sidx,
                                           stale=stale[group.project_key], repeats=repeats))
    return created_maps


_Hit = tuple[sqlite3.Row, ResolvedSpan, str]  # (episode row, verified window, bullet)


@dataclass(frozen=True, slots=True)
class _Draft:
    """A rendered map: what is stored, and every span its stored version will cite."""

    title: str
    body: str
    lane: PrivacyLane
    share: float
    prov: prov_mod.Provenance
    evidence: list[str]  # this version's pulled-back refs
    spans: list[ResolvedSpan]  # all stored refs, sorted (as delivery and I18 read them)
    bucket: str


def _kept_evidence(conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str,
                   aid: str, project: str) -> dict[str, ResolvedSpan] | None:
    """Earlier citations the stored version of this map keeps (``None``: one fails to resolve).

    A retry replaces a map's citations only while no write of it can have reached a
    destination (:func:`~aitopsy.pipeline.delivery.retained_map_refs`, the same test the
    compiler applies when it stores the map). The rest stay, so a later withdrawal still
    reaches that version, and delivery and I18 judge the stored map on them too. A new
    map keeps none.
    """
    kept: dict[str, ResolvedSpan] = {}
    for ref in sorted(delivery.retained_map_refs(conn, aid, run_id)):
        try:
            kept[ref] = cited_span(conn, proj, run_id, ref, project)
        except (AitopsyError, ValueError, KeyError):
            return None
    return kept


def _draft(
    conn: sqlite3.Connection, config: AitopsyConfig, group: RollupGroup,
    sidx: SuppressionIndex, episodes: Sequence[_Hit], decisions: Sequence[_Decision],
    earlier: dict[str, ResolvedSpan], supported: int,
) -> _Draft | str:
    """Render the map from ``episodes`` and key ``decisions`` (or the stats key of a hold).

    ``earlier`` holds the citations the stored version keeps (:func:`_kept_evidence`): they
    count for its lane, stamp and support check exactly as delivery and I18 count them.
    """
    pk, bucket = group.project_key, group.bucket
    authors: list[str] = []
    pulled: list[tuple[str, str]] = []
    verified: list[ResolvedSpan] = []
    lanes: list[PrivacyLane] = []
    cited = dict(earlier)
    for _row, span, _bullet in episodes:
        ref = span.span_ref.format()
        verified.append(span)
        pulled.append((ref, span.text))
        cited[ref] = span
        authors.extend(a.value for a in span.author_kinds)
        lanes.append(span.privacy_lane)
    lanes.append(lane_of(group.lane))
    for item in decisions:
        verified.extend(item.spans)
        authors.extend(a.value for span in item.spans for a in span.author_kinds)
        for ref, span in zip(item.refs, item.spans, strict=True):
            cited[ref] = span
            if all(ref != r for r, _ in pulled):
                pulled.append((ref, span.text))
        lanes.extend(span.privacy_lane for span in item.spans)
        lanes.extend(item.floors)
    for span in earlier.values():
        authors.extend(a.value for a in span.author_kinds)
        lanes.append(span.privacy_lane)
    lane = delivery.effective_lane(config, bucket=bucket, lanes=lanes)
    san_kw, res_kw = delivery.scrub_kwargs(config, lane)
    label = pk.split(":", 1)[0] if group.unknown else pk
    period_tag = f" ({group.period})" if group.period != "all" else ""
    try:
        clean_pulled = [(ref, prov_mod.neutralize(sanitize(txt, **san_kw).text))
                        for ref, txt in pulled]
        synth = [prov_mod.neutralize(sanitize("\n".join(b for _r, _s, b in episodes),
                                              **san_kw).text),
                 prov_mod.neutralize(sanitize("\n".join(d.bullet for d in decisions),
                                              **san_kw).text)]
    except PolicyBlockedError:
        return "blocked_secret"
    (gist_text, dec_text), share = prov_mod.cap_synthesized(synth, [t for _, t in clean_pulled])
    if share > MAX_SYNTHESIZED_CODE_SHARE:
        return "synthesized_code_cap"
    evidence = list(dict(pulled))
    if sidx.blocks_digest(evidence_digest(evidence)):
        return "suppressed"
    date, harness = prov_mod.evidence_context(conn, evidence, spans=verified)
    tier = prov_mod.chat_tier(authors)
    # Episode descriptions are summaries, never verbatim human assertions.
    if tier == "human_verified":
        tier = "chat_extract"
    prov = prov_mod.Provenance(tier, pk, date, harness)
    try:
        title = prov_mod.stamp_title(
            sanitize(f"Memory map: {label}{period_tag} [{bucket}]", **san_kw).text, prov)
        header = sanitize(prov.header(), **san_kw).text
    except PolicyBlockedError:
        return "blocked_secret"
    body = _render(title, header, group, gist_text.splitlines() if gist_text else [],
                   dec_text.splitlines() if dec_text else [], clean_pulled,
                   supported=supported)
    if residual_findings(title, **res_kw) or residual_findings(body, **res_kw):
        return "blocked_secret"
    return _Draft(title, body, lane, share, prov, evidence,
                  [cited[ref] for ref in sorted({*evidence, *earlier})], bucket)


def _publishable(draft: _Draft) -> bool:
    """The stored map passes the support check delivery and I18 apply to it, unchanged."""
    return bool(body_support(draft.body, draft.spans, memory_map=True, bucket=draft.bucket))


def _unproven_lines(draft: _Draft, count: int) -> set[int]:
    """Positions of episode bullets whose rendered line no single cited span supports.

    The per-line test :func:`~aitopsy.evidence.grounding.body_support` applies to episode
    bullets. Empty when the rendered lines do not match the ``count`` bullets one to one.
    """
    lines = [ln for ln in prov_mod.body_sections(draft.body).get("", [])
             if ln.lstrip().startswith("- ")]
    if len(lines) != count:
        return set()
    evidence = [span_evidence(span) for span in draft.spans]
    claims = (checked_text(map_line_claim(line) or line, draft.spans) for line in lines)
    return {idx for idx, claim in enumerate(claims)
            if not any(check_support(claim, [item], summary=True) for item in evidence)}


def _settle(
    build: Callable[[Sequence[_Hit], Sequence[_Decision]], _Draft | str], group: RollupGroup,
    chosen: Sequence[_Hit], decisions: Sequence[_Decision],
) -> tuple[_Draft | str, int, int]:
    """``(map or hold reason, episodes left out, key decisions left out)``.

    The full map is kept when it passes. Otherwise episodes whose rendered line cannot be
    proven are left out while the rest still qualifies, and each optional key decision,
    newest first, returns only if the whole rendered map with its evidence still passes:
    one more render and check per decision, never a wider search.
    """
    draft = build(chosen, decisions)
    if isinstance(draft, str) or _publishable(draft):
        return draft, 0, 0
    episodes = list(chosen)
    while True:
        draft = build(episodes, ())
        if isinstance(draft, str):
            return draft, 0, 0
        if _publishable(draft):
            break
        bad = _unproven_lines(draft, len(episodes))
        episodes = [hit for idx, hit in enumerate(episodes) if idx not in bad]
        rows = tuple(row for row, _span, _bullet in episodes)
        if not bad or not RollupGroup(group.project_key, group.period, group.bucket,
                                      group.lane, rows).qualifies:
            return "held_grounding", 0, 0
    kept: list[_Decision] = []
    for item in decisions:
        trial = build(episodes, [*kept, item])
        if not isinstance(trial, str) and _publishable(trial):
            kept.append(item)
            draft = trial
    return draft, len(chosen) - len(episodes), len(decisions) - len(kept)


def _compile_group(
    conn: sqlite3.Connection, proj: sqlite3.Connection, store: ObjectStore,
    config: AitopsyConfig, run_id: str, group: RollupGroup, stats: Counter[str],
    *, upsert_fn: Any, paths: AppPaths | None, sidx: SuppressionIndex,
    stale: StaleEvidence | None = None, repeats: Callable[[str], Repeats] | None = None,
) -> bool:
    pk, bucket = group.project_key, group.bucket
    aid = rollup_id_for(run_id, pk, group.period, bucket, group.lane)
    if sidx.blocks_target("artifact", aid):
        stats["suppressed"] += 1
        return False
    hits: list[_Hit] = []
    for row in group.rows:
        hit = episode_support(conn, proj, row, pk, sidx, stale=stale, repeats=repeats)
        if hit is not None:
            hits.append((row, *hit))
    supported = tuple(row for row, _span, _bullet in hits)
    if not RollupGroup(pk, group.period, bucket, group.lane, supported).qualifies:
        stats["held_grounding"] += 1
        return False
    earlier = _kept_evidence(conn, proj, run_id, aid, pk)
    if earlier is None:
        stats["held_grounding"] += 1
        return False
    chosen = [hits[idx] for idx in select_bullets(hits)]
    decisions = _decisions(
        conn, proj, pk, 6, sidx=sidx, bucket=bucket, run_id=run_id, lane=lane_of(group.lane),
        repeats=repeats or proofs(conn, proj, sidx.ranges, sidx.span_refs))

    def build(episodes: Sequence[_Hit], items: Sequence[_Decision]) -> _Draft | str:
        # An episode left out here is unproven: it no longer counts as supported.
        shown = len(hits) - (len(chosen) - len(episodes))
        return _draft(conn, config, group, sidx, episodes, items, earlier, shown)

    draft, episodes_out, decisions_out = _settle(build, group, chosen, decisions)
    if isinstance(draft, str):
        stats[draft] += 1
        return False
    lane = draft.lane
    meta = {"kind": ArtifactKind.MEMORY_MAP.value, "title": draft.title,
            "body_hash": store.put_text(draft.body, kind="artifact"), "privacy_lane": lane.value,
            "bucket": bucket, "project_key": pk, "synthesized_code_share": draft.share}
    doc = {"artifact_id": aid, "version": 0, "kind": ArtifactKind.MEMORY_MAP.value,
           "project_key": pk, "lane": lane.value, "bucket": bucket, "title": draft.title,
           "body": draft.body, "provenance": draft.prov.as_dict()}
    dest = delivery.resolve_destination(config, lane, bucket, doc)
    if dest is not None and delivery.held_private(config, paths, lane, sink_id=dest[0],
                                                  route_id=dest[1], document=doc):
        stats["held_private"] += 1
        return False
    with immediate(conn):
        if lstore.is_retracted(conn, pk, "artifact", aid):
            stats["liveness_retracted"] += 1
            return False
        # A concurrent claim can make an old citation necessary after the draft
        # was stamped. Recheck under the writer lock and leave that version
        # untouched until a retry can account for the additional evidence.
        if delivery.retained_map_refs(conn, aid, run_id) != earlier.keys():
            stats["held_grounding"] += 1
            return False
        changed, version = upsert_fn(conn, aid, meta, run_id, draft.evidence)
    stats["memory_maps_compiled" if changed else "unchanged"] += 1
    stats.update({key: count for key, count in (("map_episodes_withheld", episodes_out),
                                                ("map_decisions_withheld", decisions_out))
                  if count})
    doc["version"] = version
    delivery.enqueue_delivery(conn, store, config, paths, doc, lane, stats)
    return True


__all__ = [
    "MIN_PROJECT_EPISODES",
    "MIN_UNKNOWN_EPISODES",
    "ROLLUP_ID_SCHEME",
    "RollupGroup",
    "StaleEvidence",
    "episode_support",
    "plan_rollup_groups",
    "provable_decisions",
    "rollup_id_for",
    "rollup_project_memory_maps",
    "select_bullets",
    "shares_turn",
    "stale_dependency",
    "summary_lines",
]
