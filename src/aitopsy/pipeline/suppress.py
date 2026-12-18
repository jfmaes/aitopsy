"""Operator suppression engine behind ``aitopsy suppress``.

One suppression makes a decision, an artifact, or a span of raw evidence permanently
unpublishable, and retracts whatever was already delivered -- atomically, per batch, in
one ``BEGIN IMMEDIATE`` writer transaction:

1. ``artifact_suppressions`` tombstones (by id *and* evidence digest, with the version /
   body / evidence proof ``I16`` checks) and ``evidence_suppressions`` blocks;
2. ``artifacts.status = 'RETRACTED'`` (``decision_records`` / ``project_folds`` are never
   touched: they stay replayable and are hidden through ``active_decisions``);
3. the outbox: never-attempted ``PENDING`` UPSERTs are cancelled; attempted ones
   (``FAILED_RETRYABLE``, or ``PENDING`` with ``attempts > 0``) may have landed, so they
   are cancelled *and* retracted; ``IN_FLIGHT`` / ``COMMITTED`` destinations get exactly
   one ``RETRACT`` per ``(sink_id, route_id)``, reusing that destination's own UPSERT
   payload (latest ``COMMITTED`` first) so ``replay --verify``'s envelope-reuse check
   and ``I6``'s idempotency/lane checks hold. Cancelled rows are kept, never deleted.

Evidence suppressions also tombstone every artifact whose verified evidence touches the
blocked range (its body embeds the suppressed text). ``backfill_retracted`` adds proof
tombstones to artifacts that are ``RETRACTED`` without any tombstone (ad-hoc retractions
that the compiler would otherwise have been free to republish).

A proven copy of a blocked turn (a fork, a copied prefix or a duplicate,
:mod:`aitopsy.board.withdrawal_copies`) is the same evidence: artifacts and memory maps
citing the copy are tombstoned and retracted as well. Only the requested blocks are
recorded; readers and workers withhold the copies from the live index.

Overlapping notes. A suppressed citation withdraws the characters it cites
(:mod:`aitopsy.board.cited_passages`): another live note whose verified evidence contains,
lies inside or partly overlaps that passage -- in the same message, in a whole-turn repeat
of it proven by the same full-turn digest in the same chat, or in a proven copy the index
re-addresses the citation to -- is withheld by every reader. After the tombstones are
recorded, :func:`suppress` reads the index once more and retires such notes' deliveries on
the same path as its own targets (:func:`aitopsy.board.outbox.retire_routes`: unsent writes
cancelled, a ``RETRACT`` for every destination that may hold a copy), in batches of
``BATCH_SIZE`` writer transactions. They get no tombstone and keep their status: the
requested withdrawal stays the only authoritative record, so the other words such a note
cites never become a withdrawal (``show`` still opens them) and a later compile holds the
note as ``suppressed_evidence``. Only the cited conversations and their proven copies are
read, through the ``span_ref`` index of ``artifact_evidence``. A rollup-only suppression
withdraws no citation and retires nothing more; ``--no-cascade`` also leaves overlapping
memory maps queued. A repeated request retires what an earlier build left queued or
delivered and is otherwise a no-op; ``--dry-run`` counts the overlapping notes of the cited
conversations (``overlapping_copies``) without writing.

Same-chat repeats. Readers also withhold a note whose citation repeats this request's
withdrawn text elsewhere in the same chat, live or in the version the note's run pinned
(:meth:`~aitopsy.evidence.withdrawn_repeats.Repeats.cited_repeat`): a whole-turn repeat of a
withdrawn range, or the passage of a suppressed citation inside a repeat of its message, even
after a later import edited the original. The same pass retires such notes, judged with the
request's own ranges and citations only (and their proven copies): a withdrawal recorded
earlier, or written without ``suppress``, is not a request to clean a destination. A passage
is retired like an overlap. A note held only by a full-turn range repeat is retired only
when a copy may already sit at, or be on its way to, a destination: a write that was never
attempted stays queued and the delivery review reports it ``blocked``. What cannot be proven
-- a refused conversation, an unreadable pin, no projection (``projection``: the live one,
read-only, given by the command) -- is never retired; readers and the delivery review still
hold it. ``--dry-run`` counts by the same rules.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from aitopsy.board import outbox
from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.cited_passages import CitedPassages
from aitopsy.board.cited_passages import parse as parse_span
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence.withdrawn_repeats import PASSAGE, REPEAT, UNPROVEN, Repeats, proofs
from aitopsy.pipeline.liveness_retract import evidence_hash

_RANGE_RE = re.compile(r"^(?P<conv>.+):(?P<start>\d+)-(?P<end>\d+)$")
BATCH_SIZE = 200
_LIVE = ("VERIFIED", "PUBLISHED")


@dataclass(slots=True)
class SuppressRequest:
    ids: list[str] = field(default_factory=list)
    conv_ids: list[str] = field(default_factory=list)
    ranges: list[str] = field(default_factory=list)  # "<conv_id>:<turn_start>-<turn_end>"
    cohort: str = ""
    reason: str = "OPERATOR_RETRACT"
    backfill_retracted: bool = False
    cascade_maps: bool = True  # memory maps citing suppressed evidence embed it too
    dry_run: bool = False


@dataclass(slots=True)
class _Target:
    kind: str
    target_id: str
    project_key: str


def parse_range(text: str) -> tuple[str, int, int]:
    """``conv:12-14`` -> ``("conv", 12, 14)`` (inclusive SpanRef turns)."""
    match = _RANGE_RE.match(text.strip())
    if match is None:
        raise UsageError(f"evidence range {text!r} must look like <conv_id>:<start>-<end>")
    start, end = int(match["start"]), int(match["end"])
    if end < start:
        raise UsageError(f"evidence range {text!r} ends before it starts")
    return match["conv"], start, end


def read_ids(values: Iterable[str]) -> list[str]:
    """Ids from ``--ids`` values / ``--ids-file`` lines (commas, whitespace, ``#`` comments)."""
    out: list[str] = []
    for value in values:
        for line in str(value).splitlines():
            body = line.split("#", 1)[0]
            out.extend(tok for tok in re.split(r"[\s,]+", body) if tok)
    return list(dict.fromkeys(out))


def select_conv_ids(conn: sqlite3.Connection, sql: str) -> list[str]:
    """Run one read-only ``SELECT`` / ``WITH`` query; its first column is a conv id list."""
    text = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", text) or ";" in text:
        raise UsageError("--sql-conv-ids takes exactly one SELECT/WITH statement")
    previous = conn.execute("PRAGMA query_only").fetchone()[0]
    conn.execute("PRAGMA query_only = ON")
    try:
        rows = conn.execute(text).fetchall()
    except sqlite3.Error as exc:
        raise UsageError(f"--sql-conv-ids query failed: {exc}") from exc
    finally:
        if not previous:
            conn.execute("PRAGMA query_only = OFF")
    return list(dict.fromkeys(str(r[0]) for r in rows if r and r[0] is not None))


def _resolve_ids(conn: sqlite3.Connection, ids: Sequence[str]) -> tuple[list[_Target], list[str]]:
    from aitopsy.pipeline.compile import artifact_id_for

    targets: list[_Target] = []
    unknown: list[str] = []
    for tid in ids:
        art = conn.execute(
            "SELECT project_key FROM artifacts WHERE artifact_id = ?", (tid,)
        ).fetchone()
        if art is not None:
            targets.append(_Target("artifact", tid, str(art[0] or "")))
            continue
        dec = conn.execute(
            "SELECT project_key FROM decision_records WHERE decision_id = ?", (tid,)
        ).fetchone()
        if dec is None:
            unknown.append(tid)
            continue
        targets.append(_Target("decision", tid, str(dec[0])))
        owned = artifact_id_for(str(dec[0]), tid)
        if conn.execute("SELECT 1 FROM artifacts WHERE artifact_id = ?", (owned,)).fetchone():
            targets.append(_Target("artifact", owned, str(dec[0])))
    requested = {t.target_id for t in targets if t.kind == "artifact"
                 and not t.target_id.startswith("ar_mm_")}
    if requested:
        # The id is derived from the decision; invert it once per request, never per id.
        for did, project in conn.execute("SELECT decision_id, project_key FROM decision_records"):
            if artifact_id_for(project, did) in requested:
                targets.append(_Target("decision", did, project))
    unique = {(t.kind, t.target_id): t for t in targets}
    return list(unique.values()), unknown


def _evidence_touched(conn: sqlite3.Connection, blocks: dict[str, list[tuple[int, int]]]
                      ) -> list[_Target]:
    """Resolve all touched artifacts in one pass, regardless of the cohort size."""
    found: dict[str, _Target] = {}
    for aid, ref, project in conn.execute(
        "SELECT e.artifact_id,e.span_ref,a.project_key FROM artifact_evidence e "
        "JOIN artifacts a ON a.artifact_id=e.artifact_id WHERE e.verified=1"
    ):
        if sup.covered(blocks, ref):
            found[str(aid)] = _Target("artifact", str(aid), str(project or ""))
    return list(found.values())


def _target_refs(conn: sqlite3.Connection, target: _Target) -> set[str]:
    if target.kind == "artifact":
        return set(sup.artifact_evidence_refs(conn, target.target_id))
    row = conn.execute("SELECT span_refs_json FROM decision_records WHERE decision_id = ?",
                       (target.target_id,)).fetchone()
    try:
        return {str(r) for r in json.loads(row[0] or "[]") if r} if row else set()
    except ValueError:
        return set()


def _cascade_maps(
    conn: sqlite3.Connection, targets: Sequence[_Target],
    blocks: dict[str, list[tuple[int, int]]],
) -> list[_Target]:
    """A map can quote the opening turn of a suppressed episode, not its later claim."""
    affected = {cid: list(ranges) for cid, ranges in blocks.items()}
    for target in targets:
        for raw in _target_refs(conn, target):
            try:
                ref = SpanRef.parse(raw)
            except UsageError:
                continue
            affected.setdefault(ref.conv_id, []).append((ref.turn_start, ref.turn_end))
    if not affected:
        return []
    episodes: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for run, cid, lo, hi in conn.execute(
        "SELECT run_id,conv_id,turn_start,turn_end FROM episode_annotations"
    ):
        if any(start == -1 or (start <= hi and end >= lo)
               for start, end in affected.get(cid, ())):
            episodes.setdefault((run, cid), []).append((lo, hi))
    found: dict[str, _Target] = {}
    for aid, project, run, raw in conn.execute(
        "SELECT a.artifact_id,a.project_key,a.run_id,e.span_ref FROM artifacts a "
        "JOIN artifact_evidence e ON a.artifact_id=e.artifact_id "
        "WHERE a.kind='memory_map' AND e.verified=1"
    ):
        try:
            ref = SpanRef.parse(raw)
        except UsageError:
            continue
        if sup.covered(affected, ref) or any(
            lo <= ref.turn_end and hi >= ref.turn_start
            for lo, hi in episodes.get((run, ref.conv_id), ())
        ):
            found[aid] = _Target("artifact", aid, str(project or ""))
    return list(found.values())


def _with_copies(conn: sqlite3.Connection, blocks: dict[str, list[tuple[int, int]]],
                 targets: Sequence[_Target] = ()) -> dict[str, list[tuple[int, int]]]:
    """``blocks`` plus the turns of proven copies of them and of ``targets``' citations."""
    sources = {cid: list(ranges) for cid, ranges in blocks.items()}
    for target in targets:
        for raw in _target_refs(conn, target):
            try:
                ref = SpanRef.parse(raw)
            except UsageError:
                continue
            sources.setdefault(ref.conv_id, []).append((ref.turn_start, ref.turn_end))
    merged = {cid: list(ranges) for cid, ranges in blocks.items()}
    for cid, ranges in copied.carried_ranges(conn, sources).items():
        merged[cid] = list(dict.fromkeys([*merged.get(cid, []), *ranges]))
    return merged


def _citations(conn: sqlite3.Connection, targets: Sequence[_Target]) -> set[str]:
    """The SpanRefs ``targets`` make the index withhold (memory-map rollups excluded)."""
    found: set[str] = set()
    for target in targets:
        if target.kind == "artifact" and target.target_id.startswith("ar_mm_"):
            continue  # a rollup is withdrawn by its own id; its sources stay available
        found |= _target_refs(conn, target)
    return found


def _probe(conn: sqlite3.Connection, cited: set[str]) -> sup.SuppressionIndex:
    """The index as it will read once ``cited`` is recorded (a dry run records nothing)."""
    base = sup.SuppressionIndex.load(conn)
    refs = base.span_refs | frozenset(cited)
    return replace(base, span_refs=refs, passages=CitedPassages(refs, conn))


@dataclass(slots=True)
class _Repeated:
    """Same-chat repeats of one request's own withdrawals, proven as every reader proves them.

    ``proof`` answers per conversation (:func:`~aitopsy.evidence.withdrawn_repeats.proofs`,
    nothing read for a conversation without one of the request's withdrawals); ``convs`` are
    the conversations holding them; ``versions`` keeps each pin's answer for this pass.
    """

    proof: Callable[[str], Repeats]
    convs: frozenset[str]
    proj: sqlite3.Connection | None
    versions: dict[tuple[str, str], Repeats] = field(default_factory=dict)

    def why(self, conn: sqlite3.Connection, run_id: object, span: SpanRef) -> str | None:
        """Why readers withhold a note of ``run_id`` citing ``span`` (``None``: they do not)."""
        try:
            held = self.proof(span.conv_id)
            if held.empty:
                return None
            return held.cited_repeat(conn, self.proj, str(run_id) if run_id else None, span,
                                     versions=self.versions)
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            return UNPROVEN  # an unreadable pin holds a send; it proves nothing about a copy


def _repeated(conn: sqlite3.Connection, proj: sqlite3.Connection | None,
              index: sup.SuppressionIndex, cited: set[str],
              ranges: dict[str, list[tuple[int, int]]], copies: Iterable[str]
              ) -> _Repeated | None:
    """The request's own withdrawals for the same-chat repeat proof (``None``: none).

    ``ranges``: the requested turn ranges with their proven copies; ``cited``: the requested
    targets' citations, plus the same citations ``index`` re-addresses to the proven copies
    in ``copies``. Only those conversations' suppressed citations are parsed.
    """
    own = [span for span in map(parse_span, cited) if span is not None]
    refs = {str(r) for r in cited}
    where = set(copies) - {span.conv_id for span in own}
    if own and where:
        places = {(s.turn_start, s.turn_end, s.char_start, s.char_end, s.digest) for s in own}
        for raw in index.span_refs:
            if str(raw).strip().rsplit(":", 1)[0] not in where:
                continue
            span = parse_span(raw)
            if span is not None and (span.turn_start, span.turn_end, span.char_start,
                                     span.char_end, span.digest) in places:
                refs.add(str(raw))
    if not refs and not ranges:
        return None
    convs = set(ranges) | {span.conv_id for span in map(parse_span, refs) if span is not None}
    return _Repeated(proofs(conn, proj, ranges, frozenset(refs)), frozenset(convs), proj)


def _may_hold(conn: sqlite3.Connection, aid: str) -> bool:
    """A write of ``aid`` may sit at a destination or still land there (in flight, receipted
    or attempted) and is not withdrawn yet."""
    return conn.execute(
        "SELECT 1 FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "AND state <> 'RETRACTED' AND (state IN ('IN_FLIGHT', 'COMMITTED') OR attempts > 0) "
        "LIMIT 1", (aid,),
    ).fetchone() is not None


def _overlapping(conn: sqlite3.Connection, index: sup.SuppressionIndex, convs: Iterable[str],
                 skip: set[str], *, maps: bool, repeats: _Repeated | None = None) -> list[str]:
    """Live, unsuppressed artifacts that return a passage or text this request withdraws.

    One range read of the ``artifact_evidence`` ``span_ref`` index per conversation. In
    ``convs`` (the cited chats and their proven copies) each verified citation is judged by
    :meth:`~aitopsy.board.suppressions.SuppressionIndex.overlaps_cited` (turn-range blocks
    were already resolved to their own targets). In ``repeats.convs`` a citation the
    request's same-chat repeat proof withholds (:meth:`_Repeated.why`) is retired as well: a
    :data:`~aitopsy.evidence.withdrawn_repeats.PASSAGE` always, a full-turn ``REPEAT`` of a
    withdrawn range only while a copy may be at a destination (:func:`_may_hold`), an
    ``UNPROVEN`` one never.
    """
    found: set[str] = set()
    ranged: set[str] = set()
    cited = set(convs)
    scope = cited | (repeats.convs if repeats is not None else frozenset())
    for conv in sorted(scope):
        for aid, raw, status, kind, run in conn.execute(
            "SELECT e.artifact_id, e.span_ref, a.status, a.kind, a.run_id "
            "FROM artifact_evidence e JOIN artifacts a ON a.artifact_id = e.artifact_id "
            "WHERE e.span_ref >= ? AND e.span_ref < ? AND e.verified = 1",
            (conv + ":", conv + ";"),
        ).fetchall():
            aid = str(aid)
            if aid in found or aid in skip or str(status) not in _LIVE:
                continue
            if not maps and (kind == "memory_map" or aid.startswith("ar_mm_")):
                continue  # --no-cascade: memory maps keep their deliveries
            span = parse_span(raw)
            if span is None or span.conv_id != conv or index.blocks_target("artifact", aid):
                continue
            if conv in cited and index.overlaps_cited(str(raw)):
                found.add(aid)
            elif repeats is not None and conv in repeats.convs:
                why = repeats.why(conn, run, span)
                if why == PASSAGE:
                    found.add(aid)
                elif why == REPEAT:
                    ranged.add(aid)
    found |= {aid for aid in ranged - found if _may_hold(conn, aid)}
    return sorted(found)


def _retire_overlapping(conn: sqlite3.Connection, found: Sequence[str], req: SuppressRequest,
                        stats: Counter[str], batch_size: int) -> None:
    """Retire every delivery of ``found`` (no tombstone; liveness re-read in each batch)."""
    size = max(1, batch_size)
    for i in range(0, len(found), size):
        with immediate(conn):
            for aid in found[i : i + size]:
                art = conn.execute("SELECT status, privacy_lane FROM artifacts "
                                   "WHERE artifact_id = ?", (aid,)).fetchone()
                if art is None or str(art["status"]) not in _LIVE or sup.target_suppressed(
                        conn, None, "artifact", aid):
                    continue
                cancelled, enqueued = outbox.retire_routes(
                    conn, aid, str(art["privacy_lane"]), reason=f"suppressed:{req.reason}:overlap")
                stats["overlap_outbox_cancelled"] += cancelled
                stats["overlap_retracts_enqueued"] += enqueued
                stats["overlapping_copies_retired"] += int(bool(cancelled or enqueued))


def _untombstoned_retracted(conn: sqlite3.Connection) -> list[_Target]:
    """``RETRACTED`` artifacts with no liveness / suppression tombstone and no supersession."""
    from aitopsy.pipeline.compile import artifact_id_for

    superseded = {
        artifact_id_for(str(r[1]), str(r[0])) for r in conn.execute(
            "SELECT decision_id, project_key FROM decision_records WHERE status = 'SUPERSEDED'")
    }
    rows = conn.execute(
        "SELECT a.artifact_id, a.project_key FROM artifacts a WHERE a.status = 'RETRACTED' "
        "AND NOT EXISTS (SELECT 1 FROM artifact_suppressions s WHERE s.target_kind = 'artifact' "
        "AND s.target_id = a.artifact_id) AND NOT EXISTS (SELECT 1 FROM liveness_retractions r "
        "WHERE r.target_kind = 'artifact' AND r.target_id = a.artifact_id) "
        "ORDER BY a.artifact_id"
    ).fetchall()
    return [_Target("artifact", str(r[0]), str(r[1] or "")) for r in rows
            if str(r[0]) not in superseded]


def _suppress_artifact(conn: sqlite3.Connection, target: _Target, req: SuppressRequest,
                       stats: Counter[str], *, backfill: bool = False) -> None:
    art = conn.execute(
        "SELECT status, version, body_hash, privacy_lane, project_key FROM artifacts "
        "WHERE artifact_id = ?", (target.target_id,)
    ).fetchone()
    if art is None:
        stats["unknown"] += 1
        return
    project = str(art["project_key"] or target.project_key)
    if sup.target_suppressed(conn, None, "artifact", target.target_id):
        stats["already_suppressed"] += 1
        return
    status = str(art["status"])
    # Compile only ever creates VERIFIED rows, so a RETRACTED row was VERIFIED before.
    prior = "VERIFIED" if status == "RETRACTED" else status
    refs = sup.artifact_evidence_refs(conn, target.target_id)
    sup.record_target(
        conn, project_key=project, target_kind="artifact", target_id=target.target_id,
        reason=req.reason, cohort=req.cohort, prior_status=prior,
        artifact_version=int(art["version"]), body_hash=str(art["body_hash"]),
        evidence_hash=evidence_hash(conn, target.target_id),
        evidence_digest=sup.evidence_digest(refs) if refs else None,
    )
    if status != "RETRACTED":
        conn.execute("UPDATE artifacts SET status = 'RETRACTED', updated_at = ? "
                     "WHERE artifact_id = ?", (utc_now_iso(), target.target_id))
    stats["artifacts_backfilled" if backfill else "artifacts_suppressed"] += 1
    cancelled, enqueued = outbox.retire_routes(
        conn, target.target_id, str(art["privacy_lane"]), reason=f"suppressed:{req.reason}")
    stats["outbox_cancelled"] += cancelled
    stats["retracts_enqueued"] += enqueued


def _suppress_decision(conn: sqlite3.Connection, target: _Target, req: SuppressRequest,
                       stats: Counter[str]) -> None:
    dec = conn.execute(
        "SELECT status, span_refs_json FROM decision_records WHERE decision_id = ?",
        (target.target_id,),
    ).fetchone()
    if dec is None:
        stats["unknown"] += 1
        return
    try:
        refs = [str(r) for r in json.loads(dec["span_refs_json"] or "[]") if r]
    except ValueError:
        refs = []
    created = sup.record_target(
        conn, project_key=target.project_key, target_kind="decision",
        target_id=target.target_id, reason=req.reason, cohort=req.cohort,
        prior_status=str(dec["status"]),
        evidence_digest=sup.evidence_digest(refs) if refs else None,
    )
    stats["decisions_suppressed" if created else "already_suppressed"] += 1


def _apply_batch(conn: sqlite3.Connection, targets: Sequence[_Target], req: SuppressRequest,
                 stats: Counter[str], *, backfill: bool = False) -> None:
    with immediate(conn):
        for target in targets:
            if target.kind == "decision":
                _suppress_decision(conn, target, req, stats)
            else:
                _suppress_artifact(conn, target, req, stats, backfill=backfill)


def suppress(conn: sqlite3.Connection, req: SuppressRequest, *,
             batch_size: int = BATCH_SIZE,
             projection: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Apply one suppression request (atomic per batch); see the module docstring.

    ``projection`` (the live projection, read-only) proves same-chat repeats in the version
    a note's run pinned; without it only current positions are proven.
    """
    if not sup.has_suppressions(conn):
        raise UsageError("the board predates migration 008; run any command to migrate it")
    reason = str(req.reason or "").strip().upper()
    if reason not in sup.REASONS:
        raise UsageError(f"--reason must be one of {', '.join(sup.REASONS)}")
    req.reason = reason
    targets, unknown = _resolve_ids(conn, req.ids)
    blocks: dict[str, list[tuple[int, int]]] = {}
    for conv_id in req.conv_ids:
        blocks.setdefault(conv_id, []).append((sup.WHOLE_CONVERSATION, sup.WHOLE_CONVERSATION))
    for text in req.ranges:
        conv_id, start, end = parse_range(text)
        blocks.setdefault(conv_id, []).append((start, end))
    if blocks:
        from aitopsy.pipeline.persist import expand_relocated_blocks

        expand_relocated_blocks(conn, blocks)
    withdrawn = _with_copies(conn, blocks) if blocks else {}  # requested, on proven copies too
    touched = _evidence_touched(conn, withdrawn) if blocks else []
    seen = {(t.kind, t.target_id) for t in targets}
    targets += [t for t in touched if (t.kind, t.target_id) not in seen]
    seen |= {(t.kind, t.target_id) for t in touched}
    reach = _with_copies(conn, blocks, targets)  # the blocks and citations on proven copies
    cascaded = [t for t in (_cascade_maps(conn, targets, reach) if req.cascade_maps else [])
                if (t.kind, t.target_id) not in seen]
    targets += cascaded
    cited = _citations(conn, targets)
    # Where an overlapping note can cite these passages: their chats and proven copies.
    convs = {span.conv_id for span in map(parse_span, cited) if span is not None}
    convs |= set(reach) if convs else set()
    skip = {t.target_id for t in targets if t.kind == "artifact"}
    backfill = _untombstoned_retracted(conn) if req.backfill_retracted else []
    stats: Counter[str] = Counter()
    report: dict[str, Any] = {
        "dry_run": req.dry_run, "reason": reason, "cohort": req.cohort,
        "targets": {"decision": sum(1 for t in targets if t.kind == "decision"),
                    "artifact": sum(1 for t in targets if t.kind == "artifact")},
        "evidence_blocks": sum(len(v) for v in blocks.values()),
        "cascaded_memory_maps": len(cascaded),
        "backfill_candidates": len(backfill), "unknown_ids": unknown,
    }
    if req.dry_run:
        found: list[str] = []
        if convs or withdrawn:
            probe = _probe(conn, cited)
            found = _overlapping(conn, probe, convs, skip, maps=req.cascade_maps,
                                 repeats=_repeated(conn, projection, probe, cited, withdrawn,
                                                   reach))
        return {**report, "overlapping_copies": len(found), "applied": {}}
    if blocks:
        with immediate(conn):
            for conv_id, spans in sorted(blocks.items()):
                for start, end in spans:
                    created = sup.record_evidence(conn, conv_id, start, end, reason=reason,
                                                  cohort=req.cohort)
                    stats["evidence_blocks_recorded"] += int(created)
    for i in range(0, len(targets), max(1, batch_size)):
        _apply_batch(conn, targets[i : i + batch_size], req, stats)
    # What every reader withholds now (copies re-addressed): retire overlapping deliveries.
    found = []
    if convs or withdrawn:
        index = sup.SuppressionIndex.load(conn)
        found = _overlapping(conn, index, convs, skip, maps=req.cascade_maps,
                             repeats=_repeated(conn, projection, index, cited, withdrawn, reach))
    report["overlapping_copies"] = len(found)
    _retire_overlapping(conn, found, req, stats, batch_size)
    for i in range(0, len(backfill), max(1, batch_size)):
        _apply_batch(conn, backfill[i : i + batch_size], req, stats, backfill=True)
    return {**report, "applied": dict(sorted(stats.items()))}


__all__ = [
    "BATCH_SIZE",
    "SuppressRequest",
    "parse_range",
    "read_ids",
    "select_conv_ids",
    "suppress",
]
