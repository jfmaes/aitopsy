"""``fold.v1`` proposal validation and kernel-side op enrichment.

The kernel never trusts LLM-chosen ids, targets or evidence: new ids are re-minted
from the covered candidate ids, ``SUPERSEDE``/``NOOP``/``RESOLVE_MYSTERY`` targets must
be live records of *this* project, cited span refs must belong to the op's own input
candidates, and every applied op carries the union of its candidates' span refs plus
the strictest floor lane (source lane and recommended lane) of its inputs.

Proposed ops are also checked against the statements they touch (:func:`check_op`, shared
by full and partial proposals): a ``NOOP`` must cover candidates that are the ``SAME`` as
its target in a compatible compartment (kind group, bucket, a lane no stricter than the
target's, one conversation for unknown provenance), a model may not drop a candidate with
a targetless ``NOOP``, a ``SUPERSEDE`` must be an ``UPDATE`` of its target or an explicit
replacement cue that shares an anchor, an older restatement never supersedes newer
evidence, a merge never joins conflicting facts or different compartments, and a model
text must keep every candidate literal without inventing any
(:func:`~aitopsy.pipeline.fold_semantics.text_preserves`). A proposed ``ADD_DECISION``
must be what the deterministic folder decides for each of its candidates (no restatement,
update, correction, stale restatement or authority hold against an active decision), so
a model can never keep two contradictory values current; a proposed ``OPEN_MYSTERY``
must read as an open question under the same rule, so a definite decision is never
hidden as a mystery. A proposed ``RESOLVE_MYSTERY`` must report a fix and target exactly a
problem the deterministic binding selects for each of its candidates
(:func:`~aitopsy.pipeline.fold_mysteries.resolution_targets`: subject, chronology, scope,
a unique best binding), so a model-chosen target id or a shared file alone never closes
another problem. A proposed profile ``ADD_DECISION`` must also be what the deterministic
role history decides (:mod:`aitopsy.pipeline.fold_roles`), so a denied founding role is
never promoted on the proposed path either. Malformed ops of any JSON shape are rejected,
never raised.

Authority is immutable evidence, not live metadata: who typed a cited turn is read from
the frozen evidence of the run whose candidate cited it (:class:`AuthorityReader`), for
the candidates being folded and for every candidate that created or fed an existing
decision, so a later re-import that rewrites ``events`` (or a turn's role) can never
downgrade a typed instruction. The Fold log itself is unchanged (no new payload field).
Authorship that can no longer be classified (the source changed and its pin is
unreadable) is handled conservatively: a candidate that is not proven typed never
replaces such a decision; it is kept as history with ``reason = unclassified_authority``.

Cross-run repeats: a candidate that exactly repeats previously folded evidence of the
same project (same verified span ref, normalized claim, kind, bucket and effective
floor lane) is recorded as a ``NOOP`` -- targeting the decision that evidence fed when
it is still the active head, else targetless (historical mystery, superseded or
liveness-retracted head) -- so re-ingesting history never mints duplicate decisions
nor resurrects a superseded or retracted claim.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from aitopsy.board.connection import utc_now_iso
from aitopsy.board.liveness_store import active_decision_ids
from aitopsy.domain.artifact import FoldOpKind
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_history import historical_authors
from aitopsy.pipeline.fold_index import (
    DecMeta,
    FoldIndex,
    as_meta,
    compatible,
    lane_rank,
    norm_ts,
)
from aitopsy.pipeline.fold_semantics import (
    Relation,
    bullets,
    cue_grounded,
    merge_conflicts,
    relation,
    signature,
    text_preserves,
)
from aitopsy.pipeline.validators import norm
from aitopsy.policy.identity import identity_claim, safe_synthesis
from aitopsy.policy.support import check_support, fold_evidence, fold_text_support
from aitopsy.policy.taint import UNKNOWN_PROJECT, is_unknown_compartment, lane_of

_NEW_ID_KINDS = {"ADD_DECISION": "dr_", "SUPERSEDE": "dr_", "OPEN_MYSTERY": "my_"}
_PAYLOAD_KEYS = ("candidate_ids", "span_refs", "text", "floor_lane", "buckets", "kind_group",
                 "reason")
HUMAN_KEY = "human_typed"
DRIFT_KEY = "authority_drift"
UNCONFIRMED_REASON = "unconfirmed_contradiction"
UNCLASSIFIED_REASON = "unclassified_authority"


def _id(prefix: str, *parts: object) -> str:
    return prefix + hashlib.sha256("\x00".join(map(str, parts)).encode()).hexdigest()[:20]


def supported_op(kind: FoldOpKind, text: Any, rows: list[Any], target_text: str = "") -> bool:
    """Profile candidates are folded deterministically. Keep them out of fuzzy merges."""
    if identity_claim(target_text):
        return False
    if any(identity_claim(str(row_get(row, "claim") or "")) for row in rows):
        return (kind is FoldOpKind.ADD_DECISION and len(rows) == 1
                and text == rows[0]["claim"])
    if not isinstance(text, str):
        return True
    if identity_claim(text):
        return False
    sources = (str(row_get(row, key) or "") for row in rows for key in ("claim", "quote"))
    # One support policy for every Fold path (full proposal, salvage, accelerated prefix):
    # a model text keeps the values and polarity of its own input candidates' quotes.
    return safe_synthesis(text, sources) and fold_text_support(kind.value, text, rows).supported


def row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    keys = row.keys() if hasattr(row, "keys") else ()
    return row[key] if key in keys else default


def kind_group(kind: str | None) -> str:
    if kind in ("rule", "policy", "guardrail", "hook", "config_patch", "preference"):
        return "directive"
    return "synthesis"


def cand_floor(row: Any) -> str:
    """Strictest of a candidate's source lane and recommended lane."""
    lanes = [lane_of(row_get(row, "src_lane"))]
    if row_get(row, "recommended_lane"):
        lanes.append(lane_of(row_get(row, "recommended_lane")))
    return PrivacyLane.strictest(*lanes).value


def rows_meta(rows: Sequence[Any]) -> DecMeta:
    """Compartment metadata a decision minted from ``rows`` will carry."""
    groups = {kind_group(row_get(r, "kind")) for r in rows}
    floors = [lane_of(cand_floor(r)) for r in rows]
    stamps = [t for t in (norm_ts(row_get(r, "ts")) for r in rows) if t]
    human = [row_get(r, HUMAN_KEY) for r in rows if row_get(r, HUMAN_KEY) is not None]
    typed = any(human) if human else None
    return DecMeta(
        "directive" if "directive" in groups else "synthesis",
        frozenset(str(r["bucket"]) for r in rows if row_get(r, "bucket")),
        PrivacyLane.strictest(*floors).value if floors else None,
        frozenset(str(row_get(r, "conv_id")) for r in rows if row_get(r, "conv_id")),
        max(stamps) if stamps else None,
        typed,
        typed is not True and any(bool(row_get(r, DRIFT_KEY)) for r in rows),
    )


class AuthorityReader:
    """Who typed each cited turn, exactly as the citing run froze it.

    A re-import rewrites ``events`` (it can even flip a turn's role), so authority never
    rests on the live table alone:

    1. while the conversation is provably still at the revision the run froze
       (``run_evidence_pins.source_revision``, else ``segment_ledger.source_rev``, equals
       ``conversations.snapshot_id``; a legacy run that froze no revision counts as
       unchanged) the board's ``events`` *are* that frozen version;
    2. once the source changed, the run's content-addressed evidence pin (the
       projection's digest-verified frozen turns) is read when a projection is available;
    3. otherwise, when the board holds a rewritten transcript, the authorship is
       *unclassified* (``drift``) and the caller treats it conservatively instead of
       trusting the rewritten roles; with no transcript at all (a partial or scratch
       board) it is simply unknown, as before.

    Lookups are batched per Fold state load (:meth:`prefetch`) and memoized per
    ``(run, conversation)`` for the reader's lifetime.
    """

    def __init__(self, conn: sqlite3.Connection, proj: sqlite3.Connection | None = None
                 ) -> None:
        self.conn, self.proj = conn, proj
        self._turns: dict[tuple[str, str], tuple[Mapping[int, str] | None, bool]] = {}
        self._frozen: dict[tuple[str, str], tuple[bool, str | None]] = {}
        self._live: dict[str, str | None] = {}
        self._pins = _has_table(conn, "run_evidence_pins")

    def prefetch(self, needs: Iterable[tuple[Any, Any]]) -> None:
        """Batch the revision checks and event reads for ``(run_id, span_ref)`` pairs."""
        wanted: dict[tuple[str, str], tuple[int, int]] = {}
        for run_id, span_ref in needs:
            try:
                ref = SpanRef.parse(str(span_ref))
            except AitopsyError:
                continue
            key = (str(run_id or ""), ref.conv_id)
            if key in self._turns:
                continue
            low, high = wanted.get(key, (ref.turn_start, ref.turn_end))
            wanted[key] = (min(low, ref.turn_start), max(high, ref.turn_end))
        if not wanted:
            return
        self._load_revisions(wanted)
        ranges: dict[str, tuple[int, int]] = {}
        for (run_id, conv), (low, high) in wanted.items():
            if self._changed(run_id, conv):
                self._turns[(run_id, conv)] = self._pinned(run_id, conv)
                continue
            lo, hi = ranges.get(conv, (low, high))
            ranges[conv] = (min(lo, low), max(hi, high))
        events: dict[str, dict[int, str]] = {}
        for conv, (low, high) in ranges.items():
            events[conv] = {int(t): str(a) for t, a in self.conn.execute(
                "SELECT turn_index, author_kind FROM events WHERE conv_id = ? "
                "AND turn_index BETWEEN ? AND ?", (conv, low, high))}
        for (run_id, conv), _bounds in wanted.items():
            if (run_id, conv) not in self._turns:
                self._turns[(run_id, conv)] = (events.get(conv) or None, False)

    def turns(self, run_id: Any, conv_id: str) -> tuple[Mapping[int, str] | None, bool]:
        """``(turn -> author_kind, unclassified)`` of ``conv_id`` as ``run_id`` froze it."""
        key = (str(run_id or ""), conv_id)
        got = self._turns.get(key)
        if got is None:
            self._load_revisions({key: (0, 0)})
            if self._changed(*key):
                got = self._pinned(*key)
            else:
                found = {int(t): str(a) for t, a in self.conn.execute(
                    "SELECT turn_index, author_kind FROM events WHERE conv_id = ?", (conv_id,))}
                got = (found or None, False)
            self._turns[key] = got
        return got

    def cites(self, run_id: Any, span_ref: Any) -> tuple[bool | None, bool]:
        """``(typed, unclassified)`` for one cited span: ``typed`` is ``None`` when unknown."""
        try:
            ref = SpanRef.parse(str(span_ref))
        except AitopsyError:
            return None, False
        authors, drift = self.turns(run_id, ref.conv_id)
        if drift:
            return None, True
        kinds = [authors[t] for t in range(ref.turn_start, ref.turn_end + 1)
                 if authors and t in authors]
        return (("human_typed" in kinds) if kinds else None), False

    def _load_revisions(self, keys: Mapping[tuple[str, str], Any]) -> None:
        todo = [k for k in keys if k not in self._frozen]
        by_run: dict[str, list[str]] = {}
        for run_id, conv in todo:
            by_run.setdefault(run_id, []).append(conv)
        for run_id, convs in by_run.items():
            pinned: dict[str, str] = {}
            segments: dict[str, str | None] = {}
            for start in range(0, len(convs), 400):
                chunk = convs[start:start + 400]
                marks = ",".join("?" * len(chunk))
                if self._pins and run_id:
                    pinned.update((str(c), str(r)) for c, r in self.conn.execute(
                        f"SELECT conv_id, source_revision FROM run_evidence_pins "
                        f"WHERE run_id = ? AND conv_id IN ({marks})", (run_id, *chunk)))
                rest = [c for c in chunk if c not in pinned]
                if rest and run_id:
                    marks = ",".join("?" * len(rest))
                    try:
                        for conv, low, high in self.conn.execute(
                            f"SELECT conv_id, MIN(source_rev), MAX(source_rev) FROM "
                            f"segment_ledger WHERE run_id = ? AND conv_id IN ({marks}) "
                            "GROUP BY conv_id", (run_id, *rest),
                        ):
                            segments[str(conv)] = None if low is None or low != high else str(low)
                    except sqlite3.Error:
                        pass  # a pre-v5 ledger froze no revision
            for conv in convs:
                if conv in pinned:
                    self._frozen[(run_id, conv)] = (True, pinned[conv])
                else:
                    self._frozen[(run_id, conv)] = (False, segments.get(conv))
        unseen = sorted({conv for _run, conv in todo if conv not in self._live})
        for start in range(0, len(unseen), 400):
            chunk = unseen[start:start + 400]
            marks = ",".join("?" * len(chunk))
            found = {str(c): (None if s is None else str(s)) for c, s in self.conn.execute(
                f"SELECT conv_id, snapshot_id FROM conversations WHERE conv_id IN ({marks})",
                chunk)}
            for conv in chunk:
                self._live[conv] = found.get(conv)

    def _changed(self, run_id: str, conv_id: str) -> bool:
        """The conversation was re-imported since ``run_id`` froze it (or vanished)."""
        _pinned, revision = self._frozen.get((run_id, conv_id), (False, None))
        if revision is None:
            return False  # nothing frozen to compare: legacy rows keep live events
        return self._live.get(conv_id) != revision

    def _pinned(self, run_id: str, conv_id: str) -> tuple[Mapping[int, str] | None, bool]:
        has_pin = self._frozen.get((run_id, conv_id), (False, None))[0]
        if has_pin and self.proj is not None:
            try:
                frozen = historical_authors(self.conn, self.proj, run_id, conv_id)
            except (AitopsyError, sqlite3.Error, ValueError, KeyError, TypeError):
                frozen = None  # the frozen evidence is unreadable: unclassifiable
            if frozen is not None:
                return frozen, False
        rewritten = self.conn.execute("SELECT 1 FROM events WHERE conv_id = ? LIMIT 1",
                                      (conv_id,)).fetchone() is not None
        return None, rewritten


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') "
                        "AND name = ?", (name,)).fetchone() is not None


def with_authority(conn: sqlite3.Connection, rows: Sequence[Any], *,
                   reader: AuthorityReader | None = None) -> list[dict[str, Any]]:
    """Candidate rows as dicts carrying ``human_typed``: does a typed human turn back them?

    Read from the candidate's own run's frozen evidence (:class:`AuthorityReader`).
    ``None`` when the cited turns are not on the board (synthetic or partial boards), so a
    missing transcript never blocks a supersession it could not judge; ``authority_drift``
    marks a candidate whose source changed since its run froze it (unclassifiable).
    """
    reader = reader if reader is not None else AuthorityReader(conn)
    reader.prefetch((row_get(row, "run_id"), row_get(row, "span_ref")) for row in rows)
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item[HUMAN_KEY], item[DRIFT_KEY] = reader.cites(row_get(row, "run_id"),
                                                        row_get(row, "span_ref"))
        out.append(item)
    return out


def authority_hold(row: Any, meta: DecMeta | None) -> str | None:
    """Why ``row`` may not replace the decision described by ``meta`` (``None``: it may).

    A typed candidate always may. An assistant-only candidate never replaces a decision a
    human typed (``unconfirmed_contradiction``), and neither it nor a candidate whose own
    authorship is unclassifiable replaces a decision whose authorship is unclassifiable
    or typed (``unclassified_authority``). Unknown authorship on a board without
    transcripts blocks nothing it could not judge.
    """
    if meta is None:
        return None
    mine = row_get(row, HUMAN_KEY)
    if mine is True:
        return None
    drifted = mine is None and bool(row_get(row, DRIFT_KEY))
    if mine is False and meta.human is True:
        return UNCONFIRMED_REASON
    if (mine is False or drifted) and (meta.human is True or meta.drift):
        return UNCLASSIFIED_REASON
    return None


def outranks(row: Any, meta: DecMeta | None) -> bool:
    """``False`` when ``row`` may not replace the decision ``meta`` describes."""
    return authority_hold(row, meta) is None


def carries_record(op: Mapping[str, Any], rows: Sequence[Any]) -> bool:
    """A ``SUPERSEDE`` that rewrites one line of a record keeps the record's evidence."""
    own = {str(row_get(r, "span_ref")) for r in rows}
    return op.get("kind") == FoldOpKind.SUPERSEDE.value and bool(
        set(op.get("span_refs") or ()) - own)


def merged_authority(meta: DecMeta, other: DecMeta | None) -> DecMeta:
    """``meta`` joined with the authorship of evidence it carries from ``other``."""
    if other is None:
        return meta
    typed = True if (meta.human or other.human) else (
        False if False in (meta.human, other.human) else None)
    return meta._replace(human=typed, drift=typed is not True and (meta.drift or other.drift))


def _shape_ok(op: Any) -> bool:
    """Every field has the JSON type ``fold.v1`` allows (no hashing of lists, no crashes)."""
    if not isinstance(op, dict):
        return False
    kind = op.get("kind")
    if not isinstance(kind, str) or kind not in FoldOpKind.__members__:
        return False
    cids = op.get("candidate_ids")
    if not isinstance(cids, list) or not cids or not all(isinstance(c, str) for c in cids):
        return False
    spans = op.get("span_refs")
    if spans is not None and (not isinstance(spans, list)
                              or not all(isinstance(s, str) for s in spans)):
        return False
    return all(op.get(k) is None or isinstance(op.get(k), str)
               for k in ("target_id", "new_id", "text"))


def _same_as(claim: str, target: str) -> bool:
    sig = signature(claim)
    return any(relation(sig, signature(b)) is Relation.SAME for b in bullets(target))


def _supersedes(row: Any, target: str) -> bool:
    from aitopsy.pipeline.fold_fastpath import SUPERSEDE_RE, anchor_set

    claim = str(row_get(row, "claim") or "")
    sig = signature(claim)
    cue = bool(SUPERSEDE_RE.search(claim) or row_get(row, "correction"))
    anchors = anchor_set(claim, _declared(row))
    for part in bullets(target):
        other = signature(part)
        rel = relation(sig, other)
        if rel is Relation.UPDATE:
            return True
        if cue and rel is not Relation.SAME and cue_grounded(claim, sig, other, anchors):
            return True
    return False


def _declared(row: Any) -> list[str]:
    raw = row_get(row, "anchors_json")
    try:
        got = json.loads(raw) if isinstance(raw, str) and raw else []
    except ValueError:
        return []
    return [a for a in got if isinstance(a, str)] if isinstance(got, list) else []


def _project_of(rows: Sequence[Any]) -> str | None:
    keys = {row_get(r, "project_key") for r in rows}
    return next(iter(keys)) if len(keys) == 1 else None


def _fits(row: Any, meta: DecMeta | None, *, merge: bool) -> bool:
    if meta is None:
        return True
    if not compatible(meta, kind_group(row_get(row, "kind")), row_get(row, "bucket"),
                      row_get(row, "project_key"), row_get(row, "conv_id")):
        return False
    return not (merge and meta.floor and lane_rank(cand_floor(row)) > lane_rank(meta.floor))


def _stale(row: Any, meta: DecMeta | None) -> bool:
    mine = norm_ts(row_get(row, "ts"))
    return bool(meta and meta.last_ts and mine and mine < meta.last_ts)


def check_op(
    op: Any,
    *,
    refs: Mapping[str, str],
    by_id: Mapping[str, Any],
    active: set[str],
    open_ids: set[str],
    remap: dict[str, str],
    statements: Mapping[str, str],
    questions: Mapping[str, str] | None = None,
    dec_meta: Mapping[str, Any] | None = None,
    used: set[str] | None = None,
    index: FoldIndex | Sequence[FoldIndex] | None = None,
    mysteries: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Validated, kernel-reminted copy of one proposed op, or ``None``.

    ``index`` holds the active decisions (one index, or the base plus an overlay of the
    decisions the proposal added so far); built from ``statements`` when absent.
    ``mysteries`` are the open mysteries with their opening evidence (built from
    ``questions`` when absent) for binding a proposed resolution.
    """
    if not _shape_ok(op):
        return None
    kind = FoldOpKind(op["kind"])
    cids, spans = op["candidate_ids"], op.get("span_refs") or []
    if len(cids) != len(set(cids)) or any(c not in refs for c in cids):
        return None
    if used is not None and any(c in used for c in cids):
        return None
    if not set(spans) <= {refs[c] for c in cids}:
        return None
    raw_target = op.get("target_id")
    target = remap.get(raw_target, raw_target) if raw_target is not None else None
    if kind in (FoldOpKind.SUPERSEDE, FoldOpKind.NOOP) and target is not None and (
        target not in active
    ):
        return None
    if kind is FoldOpKind.SUPERSEDE and target is None:
        return None
    if kind is FoldOpKind.RESOLVE_MYSTERY and target not in open_ids:
        return None
    text = op.get("text")
    rows = [by_id[c] for c in cids]
    target_text = str(statements.get(target, "") or "") if target else ""
    if not supported_op(kind, text, rows, target_text if kind is not FoldOpKind.RESOLVE_MYSTERY
                        else ""):
        return None
    if not _semantics_ok(kind, text, rows, target, target_text, questions or {},
                         as_meta((dec_meta or {}).get(target)) if target else None,
                         mysteries=mysteries):
        return None
    if not _deterministic_kind(kind, rows, statements, active, dec_meta, index):
        return None
    new_id = None
    if kind.value in _NEW_ID_KINDS:
        if not isinstance(text, str) or not text.strip():
            return None
        new_id = _id(_NEW_ID_KINDS[kind.value], *sorted(cids))
        if isinstance(op.get("new_id"), str):
            remap[op["new_id"]] = new_id
    return {"kind": kind.value, "candidate_ids": list(cids), "span_refs": list(spans),
            "text": text if isinstance(text, str) else None, "target_id": target,
            "new_id": new_id}


def _deterministic_kind(kind: FoldOpKind, rows: Sequence[Any], statements: Mapping[str, str],
                        active: set[str], dec_meta: Mapping[str, Any] | None,
                        index: FoldIndex | Sequence[FoldIndex] | None) -> bool:
    """A proposed ADD or OPEN_MYSTERY is the deterministic outcome of each candidate.

    An ADD candidate must neither restate, update, correct, restate stale history against,
    nor be held by the authority of any active decision of its compartment (exactly
    :func:`~aitopsy.pipeline.fold_fastpath.decision_op`); an OPEN_MYSTERY candidate must
    read as an open question (``MYSTERY_RE``).
    """
    from aitopsy.pipeline.fold_fastpath import MYSTERY_RE, decision_op

    if kind not in (FoldOpKind.ADD_DECISION, FoldOpKind.OPEN_MYSTERY):
        return True
    claims = [str(row_get(r, "claim") or "") for r in rows]
    if index is None:
        indexes: Sequence[FoldIndex] = (FoldIndex(
            {"decision_id": d, "statement": statements.get(d, "")} for d in sorted(active)),)
    else:
        indexes = (index,) if isinstance(index, FoldIndex) else tuple(index)
    if any(identity_claim(c) for c in claims):
        # Profile facts are pinned to their exact single-candidate op; an ADD must also be
        # what the deterministic role history decides (never a denied or contested role).
        if kind is not FoldOpKind.ADD_DECISION:
            return True
        from aitopsy.pipeline.fold_fastpath import deterministic_op

        return all(deterministic_op(r, (), (), dec_meta=dec_meta, index=idx)["kind"]
                   == FoldOpKind.ADD_DECISION.value for idx in indexes for r in rows)
    if kind is FoldOpKind.OPEN_MYSTERY:
        return all(MYSTERY_RE.search(c) for c in claims)
    return all(decision_op(r, (), dec_meta=dec_meta, index=idx)["kind"]
               == FoldOpKind.ADD_DECISION.value for idx in indexes for r in rows)


def _semantics_ok(kind: FoldOpKind, text: Any, rows: Sequence[Any], target: str | None,
                  target_text: str, questions: Mapping[str, str],
                  meta: DecMeta | None, *,
                  mysteries: Sequence[Mapping[str, Any]] | None = None) -> bool:
    claims = [str(row_get(r, "claim") or "") for r in rows]
    if any(identity_claim(c) for c in claims):
        return True  # supported_op already pinned profile ops to their exact claim
    if len(rows) > 1:
        first = rows_meta(rows[:1])
        merged = rows_meta(rows)
        if (merged.kind_group != first.kind_group or len(merged.buckets) > 1
                or len({cand_floor(r) for r in rows}) > 1 or merge_conflicts(claims)
                or (is_unknown_compartment(_project_of(rows)) and len(merged.convs) > 1)):
            return False  # never join conflicting facts or different compartments
    if kind is FoldOpKind.NOOP:
        if target is None:
            return False  # a model may not silently drop a candidate
        return all(_fits(r, meta, merge=True) and _same_as(c, target_text)
                   for r, c in zip(rows, claims, strict=True))
    if kind is FoldOpKind.SUPERSEDE:
        if len(bullets(target_text)) > 1:
            return False  # a model text would drop the record's unrelated facts
        if not all(_fits(r, meta, merge=False) and not _stale(r, meta) and outranks(r, meta)
                   and _supersedes(r, target_text) for r in rows):
            return False
    if kind is FoldOpKind.RESOLVE_MYSTERY:
        from aitopsy.pipeline.fold_mysteries import resolution_targets

        if mysteries is None:
            mysteries = [{"mystery_id": m, "question": q} for m, q in questions.items()]
        unknown = is_unknown_compartment(_project_of(rows))
        return bool(target) and all(
            target in resolution_targets(r, mysteries, unknown=unknown) for r in rows)
    if kind in (FoldOpKind.ADD_DECISION, FoldOpKind.SUPERSEDE, FoldOpKind.OPEN_MYSTERY):
        sources = [str(row_get(r, k) or "") for r in rows for k in ("quote", "rationale")]
        return isinstance(text, str) and text_preserves(text, claims, sources)
    return True


def valid_proposal(
    ops: Any, cands: Sequence[sqlite3.Row], decisions: Sequence[Any], mysteries: Sequence[Any],
    *, dec_meta: Mapping[str, Any] | None = None, index: FoldIndex | None = None,
) -> list[dict[str, Any]] | None:
    """Validated, kernel-reminted copy of an LLM proposal (``None`` -> deterministic).

    ``index`` (the caller's active-decision index) is only read: decisions the proposal
    adds are checked through a small overlay, and a decision it supersedes is still
    compared (a candidate related to it is related to its successor's subject as well).
    """
    if not isinstance(ops, list):
        return None
    base = index if index is not None else FoldIndex(decisions)
    added = FoldIndex()
    refs = {c["candidate_id"]: c["span_ref"] for c in cands}
    by_id = {c["candidate_id"]: c for c in cands}
    statements = {d["decision_id"]: row_get(d, "statement") or "" for d in decisions}
    questions = {m["mystery_id"]: row_get(m, "question") or "" for m in mysteries}
    open_list = [dict(m) for m in mysteries]
    meta: dict[str, Any] = dict(dec_meta or {})
    seen: list[str] = []
    active = {d["decision_id"] for d in decisions}
    open_ids = {m["mystery_id"] for m in mysteries}
    remap: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for op in ops:
        got = check_op(op, refs=refs, by_id=by_id, active=active, open_ids=open_ids,
                       remap=remap, statements=statements, questions=questions,
                       dec_meta=meta, used=set(seen), index=(base, added),
                       mysteries=[m for m in open_list if m["mystery_id"] in open_ids])
        if got is None:
            return None
        kind = FoldOpKind(got["kind"])
        if got["new_id"]:
            if kind is FoldOpKind.OPEN_MYSTERY:
                from aitopsy.pipeline.fold_mysteries import opened

                questions[got["new_id"]] = got["text"]
                open_list.append({"mystery_id": got["new_id"], "question": got["text"],
                                  **opened(by_id[c] for c in got["candidate_ids"])})
            else:
                statements[got["new_id"]] = got["text"]
                meta[got["new_id"]] = rows_meta([by_id[c] for c in got["candidate_ids"]])
                added.add(got["new_id"], str(got["text"]), got["span_refs"])
        if kind is FoldOpKind.SUPERSEDE:
            active.discard(got["target_id"])
            active.add(got["new_id"])
            added.remove(got["target_id"])
        elif kind is FoldOpKind.ADD_DECISION:
            active.add(got["new_id"])
        elif kind is FoldOpKind.OPEN_MYSTERY:
            open_ids.add(got["new_id"])
        elif kind is FoldOpKind.RESOLVE_MYSTERY:
            open_ids.discard(got["target_id"])
        seen.extend(got["candidate_ids"])
        out.append(got)
    if sorted(seen) != sorted(refs) or len(seen) != len(set(seen)):
        return None
    return out


def decision_meta_map(conn: sqlite3.Connection, project: str, *,
                      reader: AuthorityReader | None = None) -> dict[str, DecMeta]:
    """Map ``decision_id -> DecMeta`` from fold payloads and contributing candidates.

    Authorship comes from the frozen evidence of the runs whose candidates created or fed
    each decision (:class:`AuthorityReader`), never from whatever a later re-import left in
    ``events``. A line rewrite of a multi-fact record keeps that record's authorship.
    """
    rows = conn.execute(
        "SELECT op_kind, new_id, target_id, payload_json FROM project_folds "
        "WHERE project_key = ? ORDER BY seq",
        (project,),
    ).fetchall()
    creates: dict[str, dict[str, Any]] = {}
    feeds: dict[str, list[str]] = {}
    carried: list[tuple[str, str, dict[str, Any]]] = []  # (new, target, payload) rewrites
    for op_kind, new_id, target_id, raw in rows:
        try:
            payload = json.loads(raw or "{}")
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        cids = [str(c) for c in (payload.get("candidate_ids") or []) if c]
        if op_kind in ("ADD_DECISION", "SUPERSEDE") and new_id:
            creates[str(new_id)] = payload
            feeds.setdefault(str(new_id), []).extend(cids)
            if op_kind == "SUPERSEDE" and target_id:
                carried.append((str(new_id), str(target_id), payload))
        elif op_kind == "NOOP" and target_id:
            feeds.setdefault(str(target_id), []).extend(cids)
    info = _candidate_info(conn, {c for cids in feeds.values() for c in cids})
    unknown = is_unknown_compartment(project)
    auth = _authority(info, feeds, reader or AuthorityReader(conn))
    for did, target, payload in carried:
        own = {info[c][4] for c in payload.get("candidate_ids") or () if c in info}
        if did in auth and target in auth and set(payload.get("span_refs") or ()) - own:
            auth[did] = _join_authority(auth[did], auth[target])
    out: dict[str, DecMeta] = {}
    for did, payload in creates.items():
        own = [str(c) for c in (payload.get("candidate_ids") or []) if c]
        grp = str(payload.get("kind_group") or "")
        if not grp:
            kinds = [info[c][0] for c in own if c in info]
            grp = kind_group(kinds[0]) if kinds else "synthesis"
        stamps = [info[c][2] for c in feeds.get(did, []) if c in info and info[c][2]]
        convs = frozenset(info[c][1] for c in feeds.get(did, []) if c in info) if unknown else (
            frozenset())
        typed, drift = auth.get(did, (None, False))
        out[did] = DecMeta(
            grp or "synthesis",
            frozenset(str(b) for b in (payload.get("buckets") or []) if b),
            str(payload["floor_lane"]) if payload.get("floor_lane") else None,
            convs, max(stamps) if stamps else None, typed, drift,
        )
    return out


def _join_authority(a: tuple[bool | None, bool], b: tuple[bool | None, bool]
                    ) -> tuple[bool | None, bool]:
    typed = True if (a[0] or b[0]) else (False if False in (a[0], b[0]) else None)
    return typed, typed is not True and (a[1] or b[1])


def _authority(info: Mapping[str, tuple[Any, ...]], feeds: Mapping[str, list[str]],
               reader: AuthorityReader) -> dict[str, tuple[bool | None, bool]]:
    """``decision -> (typed, unclassified)`` over the frozen evidence of its feeding candidates."""
    reader.prefetch((info[c][3], info[c][4]) for cids in feeds.values() for c in cids
                    if c in info)
    out: dict[str, tuple[bool | None, bool]] = {}
    for did, cids in feeds.items():
        state: tuple[bool | None, bool] = (None, False)
        for cid in cids:
            if state[0] is True:
                break
            if cid in info:
                state = _join_authority(state, reader.cites(info[cid][3], info[cid][4]))
        out[did] = state
    return out


def _candidate_info(conn: sqlite3.Connection, cids: set[str]
                    ) -> dict[str, tuple[str | None, str, str | None, str, str]]:
    """``candidate_id -> (kind, conv_id, normalized ts, run_id, span_ref)`` in ``IN`` batches."""
    out: dict[str, tuple[str | None, str, str | None, str, str]] = {}
    ordered = sorted(cids)
    for start in range(0, len(ordered), 900):
        chunk = ordered[start:start + 900]
        marks = ",".join("?" * len(chunk))
        for cid, kind, conv, ts, run, ref in conn.execute(
            f"SELECT candidate_id, kind, conv_id, ts, run_id, span_ref FROM candidates "
            f"WHERE candidate_id IN ({marks})", chunk,
        ):
            out[str(cid)] = (kind, str(conv), norm_ts(ts), str(run or ""), str(ref or ""))
    return out


def candidate_statement(cand: Any) -> str:
    claim = str(cand["claim"]).strip()
    try:
        rat = cand["rationale"]
    except (KeyError, IndexError, TypeError):
        rat = None
    if (isinstance(rat, str) and rat.strip() and rat.strip() not in claim
            and not identity_claim(claim) and not identity_claim(rat)
            and safe_synthesis(rat, [claim, str(row_get(cand, "quote") or "")])
            and check_support(rat, fold_evidence([cand])).supported):
        return f"{claim}\n\nRationale: {rat.strip()}"
    return claim


def enrich(op: dict[str, Any], by_id: Mapping[str, Any]) -> dict[str, Any]:
    """Union contributing span refs and carry the strictest floor lane + buckets + kind_group.

    ``floor_hint`` (a superseded multi-fact record's floor kept by its rewrite) joins the
    floor and is dropped from the op.
    """
    rows = [by_id[c] for c in op["candidate_ids"] if c in by_id]
    spans = sorted(set(op.get("span_refs") or []) | {r["span_ref"] for r in rows})
    lanes = [lane_of(row_get(r, "src_lane")) for r in rows]
    lanes += [lane_of(r["recommended_lane"]) for r in rows if row_get(r, "recommended_lane")]
    hint = op.get("floor_hint")
    if hint:
        lanes.append(lane_of(hint))
    floor = PrivacyLane.strictest(*lanes).value if lanes else PrivacyLane.LOCAL_ONLY.value
    buckets = sorted({r["bucket"] for r in rows if row_get(r, "bucket")})
    groups = {kind_group(row_get(r, "kind")) for r in rows}
    grp = "directive" if "directive" in groups else "synthesis"
    out = {**op, "span_refs": spans, "floor_lane": floor, "buckets": buckets, "kind_group": grp}
    out.pop("floor_hint", None)
    return out


def apply_op(
    conn: sqlite3.Connection, run_id: str, project: str, seq: int, op: dict,
    *, created_at: str | None = None,
) -> None:
    """Apply one op at ``seq`` (``created_at`` reproduces a recorded timestamp on replay)."""
    now = created_at or utc_now_iso()
    kind = FoldOpKind(op["kind"])
    spans = json.dumps(sorted(set(op.get("span_refs") or [])))
    if kind in (FoldOpKind.ADD_DECISION, FoldOpKind.SUPERSEDE):
        conn.execute(
            "INSERT INTO decision_records (decision_id, project_key, statement, span_refs_json, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (op["new_id"], project, op["text"], spans, now),
        )
    if kind is FoldOpKind.SUPERSEDE:
        conn.execute(
            "UPDATE decision_records SET status = 'SUPERSEDED', superseded_by = ? "
            "WHERE decision_id = ? AND status = 'ACTIVE' AND project_key = ?",
            (op["new_id"], op["target_id"], project),
        )
        conn.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, kind, created_at) "
            "VALUES (?, ?, 'supersedes', ?)",
            (op["new_id"], op["target_id"], now),
        )
    elif kind is FoldOpKind.OPEN_MYSTERY:
        conn.execute(
            "INSERT INTO open_mysteries (mystery_id, project_key, question, span_refs_json, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (op["new_id"], project, op["text"], spans, now),
        )
    elif kind is FoldOpKind.RESOLVE_MYSTERY:
        conn.execute(
            "UPDATE open_mysteries SET status = 'RESOLVED', resolved_by = ? WHERE mystery_id = ? "
            "AND project_key = ?",
            (op["candidate_ids"][0], op["target_id"], project),
        )
    elif kind is FoldOpKind.NOOP and op.get("target_id"):
        row = conn.execute(
            "SELECT span_refs_json FROM decision_records WHERE decision_id = ? AND project_key = ?",
            (op["target_id"], project),
        ).fetchone()
        if row is not None:
            merged = sorted(set(json.loads(row[0])) | set(op.get("span_refs") or []))
            conn.execute(
                "UPDATE decision_records SET span_refs_json = ? WHERE decision_id = ?",
                (json.dumps(merged), op["target_id"]),
            )
    payload = {k: op.get(k) for k in _PAYLOAD_KEYS if op.get(k)}
    conn.execute(
        "INSERT INTO project_folds (project_key, seq, run_id, op_kind, target_id, new_id, "
        "payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (project, seq, run_id, kind.value, op.get("target_id"), op.get("new_id"),
         json.dumps(payload, sort_keys=True), now),
    )


def _floor(row: Any) -> str:
    return enrich({"candidate_ids": [row["candidate_id"]], "span_refs": []},
                  {row["candidate_id"]: row})["floor_lane"]


def _repeat_key(row: Any) -> tuple[Any, ...]:
    return (row["span_ref"], norm(str(row["claim"])), row_get(row, "kind"),
            row_get(row, "bucket"), _floor(row))


def fold_targets(conn: sqlite3.Connection, project: str) -> dict[str, tuple[str, str | None]]:
    """``candidate_id -> (op_kind, decision_id fed)`` for every folded candidate of a project."""
    out: dict[str, tuple[str, str | None]] = {}
    for op_kind, new_id, target_id, raw in conn.execute(
        "SELECT op_kind, new_id, target_id, payload_json FROM project_folds "
        "WHERE project_key = ? ORDER BY seq", (project,),
    ):
        try:
            cids = json.loads(raw or "{}").get("candidate_ids") or []
        except (ValueError, AttributeError):
            continue
        fed = new_id if op_kind in ("ADD_DECISION", "SUPERSEDE") else (
            target_id if op_kind == "NOOP" else None)
        for cid in cids:
            if out.get(str(cid), (None, None))[1] is None:
                out[str(cid)] = (str(op_kind), fed)  # a resolution's decision wins
    return out


def _fold_targets(conn: sqlite3.Connection, project: str, cids: list[str]
                  ) -> dict[str, tuple[str, str | None]]:
    """``candidate_id -> (op_kind, decision_id fed)`` for already-folded candidates."""
    wanted = set(cids)
    if not wanted:
        return {}
    return {c: v for c, v in fold_targets(conn, project).items() if c in wanted}


def repeat_ops(
    conn: sqlite3.Connection, project: str, cands: Sequence[Any], by_id: Mapping[str, Any],
    *, folded: Mapping[str, tuple[str, str | None]] | None = None,
    active: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """``NOOP`` ops for candidates exactly repeating previously folded evidence.

    ``folded`` (``candidate_id -> (op_kind, decision fed)``) and ``active`` let a caller
    that already holds the project's fold state skip re-reading the whole fold log.
    """
    refs = sorted({str(c["span_ref"]) for c in cands})
    if not refs:
        return {}
    mine = {c["candidate_id"] for c in cands}
    prior: list[Any] = []
    for start in range(0, len(refs), 400):
        chunk = refs[start:start + 400]
        marks = ",".join("?" * len(chunk))
        prior.extend(r for r in conn.execute(
            "SELECT c.*, COALESCE(s.pinned_lane, v.privacy_lane, 'local_only') AS src_lane "
            "FROM candidates c LEFT JOIN segment_ledger s ON s.run_id = c.run_id "
            "AND s.conv_id = c.conv_id AND s.segment_idx = c.segment_idx "
            "LEFT JOIN conversations v ON v.conv_id = c.conv_id "
            f"WHERE c.span_ref IN ({marks}) AND COALESCE(c.project_key, ?) = ?",
            (*chunk, UNKNOWN_PROJECT, project),
        ) if r["candidate_id"] not in mine)
    prior.sort(key=lambda r: (norm_ts(r["ts"]) or "", r["candidate_id"]))
    targets = (folded if folded is not None
               else _fold_targets(conn, project, [r["candidate_id"] for r in prior]))
    keyed: dict[tuple[Any, ...], tuple[str, str | None]] = {}
    for row in prior:
        if row["candidate_id"] in targets:
            keyed.setdefault(_repeat_key(row), targets[row["candidate_id"]])
    if not keyed:
        return {}
    live = active if active is not None else active_decision_ids(conn, project)
    out: dict[str, dict[str, Any]] = {}
    for cand in cands:
        hit = keyed.get(_repeat_key(cand))
        if hit is None:
            continue
        target = hit[1] if hit[1] in live else None
        op = {"kind": FoldOpKind.NOOP.value, "candidate_ids": [cand["candidate_id"]],
              "span_refs": [cand["span_ref"]], "text": candidate_statement(cand),
              "target_id": target, "new_id": None}
        out[cand["candidate_id"]] = enrich(op, by_id)
    return out


__all__ = [
    "DRIFT_KEY",
    "HUMAN_KEY",
    "UNCLASSIFIED_REASON",
    "UNCONFIRMED_REASON",
    "AuthorityReader",
    "apply_op",
    "authority_hold",
    "cand_floor",
    "candidate_statement",
    "carries_record",
    "check_op",
    "decision_meta_map",
    "enrich",
    "fold_targets",
    "kind_group",
    "merged_authority",
    "outranks",
    "repeat_ops",
    "row_get",
    "rows_meta",
    "supported_op",
    "valid_proposal",
    "with_authority",
]
