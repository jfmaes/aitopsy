"""Keep withdrawals on their evidence when a recorded conversation is read again.

A refresh replaces the recorded events of a known conversation
(:func:`aitopsy.pipeline.persist.persist_batch`), but withdrawals name turn *positions*:
``evidence_suppressions`` ranges, and the SpanRefs of suppressed decisions and artifacts
that :class:`~aitopsy.board.suppressions.SuppressionIndex` blocks (memory-map rollups
excluded, as there and in :mod:`aitopsy.pipeline.withdrawal`). A transcript that now
inserts, removes or reorders turns would leave such a withdrawal on other text and offer
the withdrawn turn to workers again at its new position.

:meth:`RefreshGuard.capture` reads the exact event digests of every withdrawn turn of a
refreshed conversation *before* its recorded events are replaced, and
:meth:`RefreshGuard.apply` anchors them in the new events inside the same writer
transaction with :func:`aitopsy.pipeline.carry_withdrawals.anchor`: by ``events.text_hash``,
else by ``events.object_hash`` (the digest of the unsanitized source text, so a privacy or
authorship setting that only re-renders an unchanged message is no change), else turn by
turn when the withdrawn turns of one range now lie apart.

* The same digests at the same positions: nothing is written (an append, a repeated scan).
* The same turns elsewhere: a block is added at each new position outside the original
  range, with the withdrawal's reason and the cohort :data:`COHORT`.
* No exact occurrence -- an edited, split or deleted withdrawn turn, or a recorded turn
  without a digest: the conversation is withheld whole (:data:`CONSERVATIVE_COHORT`, the
  withdrawal's reason), failing closed. A similar, adjacent or same-position turn is never
  chosen instead, and an echo of the old words could no longer be recognized.

A block carried onto this conversation from a proven copy of the same turns
(:mod:`aitopsy.board.withdrawal_copies`) is anchored the same way and recorded wherever
its turns now are, moved or not (cohort :data:`COPY_COHORT`, issue ``withdrawal_copied``):
the refresh rewrites the conversation's own copy record -- a session re-read without the
session it copies records no link -- and neither that nor a shift may hide the copy again.
A carried block whose turns are no longer in the conversation adds nothing: the copy is
gone (a re-export that now shows another branch), the withdrawal stays on the conversation
that records it, and any copy proven later is carried again. A hold over a stale recorded
link is judged again on each read and never recorded. The carried blocks of the whole batch
are read once, before any of its events change.

**Copies outside the batch.** A withdrawal also holds the proven copies of its turns, through
the relations :mod:`aitopsy.board.withdrawal_copies` follows (recorded links and anchored
export prefixes, either way and along chains), and a copy this batch does not read again
keeps every turn. The conversation holding the relation may lose it here: a session read
again without the session it copies proves no link, and a prepended or edited message ends
the copied prefix. So the guard pins, before any event of the batch changes, what is
carried onto every conversation of the batch's closures
(:meth:`~aitopsy.board.withdrawal_copies.CopyView.reach`), and :meth:`RefreshGuard.finish`
-- once every event and link of the batch is written -- records on each copy outside the
batch every proven block it no longer receives, by a recorded row or a proven carried block
covering the same turns (cohort :data:`PEER_COHORT`, issue ``withdrawal_kept_on_copy``).
The block keeps its reason and its original ``suppressed_at``: the turns stay withheld just
as they were, and a lease rendered after the withdrawal is not taken for stale. A carried
citation becomes the turn range it cites (as a moved citation does above). A hold over an
unproven link is never recorded (it is judged again on each read), and a block the copy
still receives adds nothing.

**A kept link.** A refreshed conversation whose recorded link names a conversation outside
the batch keeps that link when the batch proves no relation of its own and the copied turns
are unchanged -- an append or a repeated scan (:meth:`RefreshGuard.relink`): the recorded
``metadata.lineage`` again, or for a recorded duplicate its copied turns as a prefix link.
Never across compartments, never closing a chain of links back onto the conversation, and
never when a copied turn changed, moved or lost its digest; so a later withdrawal on either
side still reaches the shared turns, and nothing else.

Rows are only ever added, through the idempotent
:func:`aitopsy.board.suppressions.record_evidence` (a copy's row through the same check, with
the carried block's time): no block is moved, narrowed or deleted, because the frozen
evidence of earlier runs (pins) still cites the original positions. A whole-conversation
block needs no anchoring. No text is read or stored, only digests the board already holds,
so a replay with no change writes nothing and a rolled-back refresh leaves no block or link
behind. Each conversation that gained a block is reported as an ingest issue
(``withdrawal_moved``, ``withdrawal_held_whole``, ``withdrawal_copied`` or
``withdrawal_kept_on_copy``) naming only its id and a count.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.evidence.lineage_proof import REASON_FORK
from aitopsy.pipeline import withdrawal
from aitopsy.pipeline.carry_withdrawals import anchor
from aitopsy.pipeline.native_copies import MAX_CHAIN

COHORT = "refresh-withdrawals"
CONSERVATIVE_COHORT = "refresh-withdrawals:conservative"
COPY_COHORT = "refresh-withdrawals:copy"
PEER_COHORT = "refresh-withdrawals:peer"
KEPT_ON_COPY = "withdrawal_kept_on_copy"
FALLBACK_REASON = "OPERATOR_RETRACT"
EVENT_SQL = ("SELECT turn_index, text_hash, object_hash FROM events WHERE conv_id = ? "
             "ORDER BY turn_index")
ROW_SQL = "SELECT turn_start, turn_end FROM evidence_suppressions WHERE conv_id = ?"
_LINK_SQL = "SELECT conv_id, turn_count, metadata_json FROM conversations WHERE conv_id IN ({})"
_META_SQL = "SELECT project_key, turn_count, metadata_json FROM conversations WHERE conv_id = ?"
_CLAIMED_SQL = ("SELECT turn_index, author_kind, text_hash, ts FROM events WHERE conv_id = ? "
                "AND turn_index < ? ORDER BY turn_index")
_IN = 400  # conversations per IN (...) list

Span = tuple[int, int]
Ident = tuple[str, str, str | None]  # (role, events.text_hash, ts): a turn as copies prove it
_Sequence = tuple[list[str | None], dict[str, list[int]]]


@dataclass(frozen=True, slots=True)
class Withdrawn:
    """One withdrawn range of recorded turns, clipped to the turns the board recorded."""

    start: int
    end: int
    reason: str
    copy: bool = False  # carried from a proven copy of these turns (not recorded here)


@dataclass(frozen=True, slots=True)
class Recorded:
    """A conversation's withdrawn ranges and turn digests, read before its refresh."""

    conv_id: str
    ranges: tuple[Withdrawn, ...]
    text: Mapping[int, str]  # turn -> events.text_hash
    raw: Mapping[int, str]  # turn -> events.object_hash (digest of the unsanitized text)


@dataclass(frozen=True, slots=True)
class Outcome:
    """The blocks :meth:`RefreshGuard.apply` added for one refreshed conversation."""

    conv_id: str
    added: tuple[Span, ...] = ()
    whole: bool = False
    copied: tuple[Span, ...] = ()  # of ``added``: blocks carried from a proven copy


@dataclass(frozen=True, slots=True)
class Link:
    """A copy relation a conversation recorded before its refresh, and the turns it claims."""

    of: str
    record: Mapping[str, Any]  # the ``metadata.lineage`` it is recorded as again
    claimed: tuple[Ident, ...]  # its turns ``0 .. shared_turns - 1`` as they were recorded


def _meta(raw: Any) -> dict[str, Any] | None:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _counted(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _relation(conv: str, raw: Any, turns: Any) -> dict[str, Any] | None:
    """The copy relation ``conv``'s metadata records, as a ``lineage`` record (else ``None``).

    The records :mod:`aitopsy.board.withdrawal_copies` follows: ``lineage`` as it is, and a
    ``duplicate`` as the prefix of the turns it recorded (its claim there).
    """
    meta = _meta(raw) or {}
    lineage, duplicate = meta.get("lineage"), meta.get("duplicate")
    if isinstance(lineage, Mapping):
        of, shared = lineage.get("of"), lineage.get("shared_turns")
        if isinstance(of, str) and of and of != conv and _counted(shared):
            return dict(lineage)
    if isinstance(duplicate, Mapping):
        of = duplicate.get("of")
        if isinstance(of, str) and of and of != conv and _counted(turns):
            return {"of": of, "shared_turns": int(turns),
                    "reason": str(duplicate.get("reason") or REASON_FORK)}
    return None


def _identity(author: Any, digest: Any, ts: Any) -> Ident | None:
    """A turn as :mod:`aitopsy.board.withdrawal_copies` proves copies (``None``: unprovable)."""
    role = copied.ROLES.get(str(author))
    if role is None or not isinstance(digest, str) or not digest:
        return None
    return (role, digest, ts if isinstance(ts, str) and ts else None)


def _claimed(conn: sqlite3.Connection, conv_id: str, count: int) -> tuple[Ident, ...] | None:
    """The first ``count`` recorded turns of ``conv_id`` (``None``: a gap or unprovable turn)."""
    out: list[Ident] = []
    for index, author, digest, ts in conn.execute(_CLAIMED_SQL, (conv_id, count)):
        ident = _identity(author, digest, ts)
        if index != len(out) or ident is None:
            return None
        out.append(ident)
    return tuple(out) if len(out) == count else None


def links_before(conn: sqlite3.Connection, conv_ids: Iterable[str],
                 rewritten: Iterable[str]) -> dict[str, Link]:
    """The copy relations ``conv_ids`` record to a conversation outside ``rewritten``.

    Read before the batch ``rewritten`` replaces anything (a copy it reads again is proven
    afresh by normalization, so a relation to it is never kept). Each comes with the turns
    it claims; a claimed turn without a provable digest keeps nothing.
    """
    batch = frozenset(str(c) for c in rewritten)
    ids = sorted({str(c) for c in conv_ids})
    found: dict[str, dict[str, Any]] = {}
    for lo in range(0, len(ids), _IN):
        chunk = ids[lo:lo + _IN]
        for conv, turns, raw in conn.execute(_LINK_SQL.format(",".join("?" * len(chunk))),
                                             chunk):
            record = _relation(str(conv), raw, turns)
            if record is not None and record["of"] not in batch:
                found[str(conv)] = record
    out: dict[str, Link] = {}
    for conv, record in sorted(found.items()):
        claimed = _claimed(conn, conv, int(record["shared_turns"]))
        if claimed is not None:
            out[conv] = Link(str(record["of"]), record, claimed)
    return out


def _leads_to(conn: sqlite3.Connection, start: str, target: str) -> bool:
    """``start``'s recorded relations reach ``target`` (or run on too long to tell)."""
    conv: str | None = start
    for _ in range(MAX_CHAIN):
        if conv is None:
            return False
        if conv == target:
            return True
        row = conn.execute(_META_SQL, (conv,)).fetchone()
        record = _relation(conv, row[2], row[1]) if row is not None else None
        conv = str(record["of"]) if record is not None else None
    return True


def _still(now: copied.Copy, was: copied.Copy) -> bool:
    """``now`` withholds at least the turns ``was`` did (a range covers a citation)."""
    return (not now.doubt and now.start <= was.start and was.end <= now.end
            and (now.ref is None or now.ref == was.ref))


def _turns(conn: sqlite3.Connection, conv_id: str
           ) -> tuple[list[int], dict[int, str], dict[int, str]]:
    """Recorded turn indexes plus their text and source digests (absent: no digest)."""
    indexes: list[int] = []
    text: dict[int, str] = {}
    raw: dict[int, str] = {}
    for index, text_hash, object_hash in conn.execute(EVENT_SQL, (conv_id,)):
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            continue
        indexes.append(index)
        if isinstance(text_hash, str) and text_hash:
            text[index] = text_hash
        if isinstance(object_hash, str) and object_hash:
            raw[index] = object_hash
    return indexes, text, raw


def _sequence(found: Mapping[int, str], length: int) -> _Sequence:
    seq: list[str | None] = [None] * length
    for index, digest in found.items():
        seq[index] = digest
    positions: dict[str, list[int]] = defaultdict(list)
    for index, digest in enumerate(seq):
        if digest is not None:
            positions[digest].append(index)
    return seq, dict(positions)


def locate(pairs: Sequence[tuple[Mapping[int, str], _Sequence]], start: int, end: int
           ) -> list[Span] | None:
    """New spans holding the exact recorded turns ``start..end`` (``None``: fail closed).

    ``pairs`` are ``(recorded digests, new sequence)`` per digest kind, most exact first.
    A range whose turns no longer lie together is anchored turn by turn; one turn without
    an exact occurrence fails the whole range.
    """
    for old, (seq, positions) in pairs:
        if old:
            found = anchor(old, seq, positions, start, end)
            if found is not None:
                return found
    if start == end:
        return None
    spans: list[Span] = []
    for turn in range(start, end + 1):
        one = locate(pairs, turn, turn)
        if one is None:
            return None
        spans.extend(one)
    return list(dict.fromkeys(spans))


def _covered(rows: Iterable[Span], span: Span) -> bool:
    """Every turn of ``span`` lies inside a recorded evidence block."""
    ranges = list(rows)
    if any(start == sup.WHOLE_CONVERSATION for start, _ in ranges):
        return True
    return all(any(a <= turn <= b for a, b in ranges) for turn in range(span[0], span[1] + 1))


def _reason(value: str) -> str:
    reason = str(value or "").strip().upper()
    return reason if reason in sup.REASONS else FALLBACK_REASON


class RefreshGuard:
    """Withdrawals of one persisted batch; see the module docstring.

    Built inside the writer transaction that replaces the batch's events. Only the batch's
    conversations that carry a withdrawal are read (one indexed lookup otherwise), the
    closures of their compartments that hold one, and the relations the batch recorded.
    """

    __slots__ = ("_batch", "_copies", "_links", "_peers", "_targets", "conn")

    def __init__(self, conn: sqlite3.Connection, conv_ids: Iterable[str]) -> None:
        self.conn = conn
        batch = sorted({str(c) for c in conv_ids})
        self._batch = frozenset(batch)
        # Carried blocks as of before any event of the batch changes (a copy refreshed
        # after its source in the same batch must not be judged against the new source).
        self._copies = copied.view(conn)
        self._targets = withdrawal.conversations_with_blocks(conn, batch, copies=self._copies)
        # Proven blocks the batch's closures carry onto copies it does not read again, and the
        # relations the batch recorded: read before anything changes (module doc).
        self._peers: dict[str, tuple[copied.Copy, ...]] = {}
        for conv, found in self._copies.reach(conn, batch).items():
            proven = tuple(c for c in found if not c.doubt)
            if conv not in self._batch and proven:
                self._peers[conv] = proven
        self._links = links_before(conn, batch, self._batch)

    def capture(self, conv_id: str) -> Recorded | None:
        """Read the withdrawn turns of ``conv_id`` before its recorded events change."""
        if conv_id not in self._targets:
            return None
        current = withdrawal.for_conversation(self.conn, conv_id, copies=self._copies)
        if current.empty or current.whole:
            return None  # nothing withdrawn, or every position already is
        indexes, text, raw = _turns(self.conn, conv_id)
        if not indexes:
            return None  # first observation or a placeholder: no recorded text can move
        last = max(indexes)
        # A hold over a stale recorded link is judged again on every read, never recorded.
        doubtful = {(c.start, c.end) for c in self._copies.of(self.conn, conv_id) if c.doubt}
        ranges: dict[Withdrawn, None] = {}
        for block in current.blocks:
            carried = bool(getattr(block, "copy", False))
            if carried and (block.start, block.end) in doubtful:
                continue
            start, end = int(block.start), min(int(block.end), last)
            if 0 <= start <= end:  # a range past the recorded turns names no text
                ranges[Withdrawn(start, end, _reason(block.reason), carried)] = None
        if not ranges:
            return None
        return Recorded(conv_id, tuple(ranges), text, raw)

    def apply(self, held: Recorded | None, result: Any = None) -> Outcome | None:
        """Anchor ``held`` in the conversation's new events and add the blocks it needs."""
        if held is None:
            return None
        indexes, text, raw = _turns(self.conn, held.conv_id)
        length = max(indexes, default=-1) + 1
        pairs = ((held.text, _sequence(text, length)), (held.raw, _sequence(raw, length)))
        rows = [(int(a), int(b)) for a, b in self.conn.execute(ROW_SQL, (held.conv_id,))]
        if any(start == sup.WHOLE_CONVERSATION for start, _ in rows):
            return None
        failed: list[str] = []
        planned: dict[Span, set[str]] = {}
        own: set[Span] = set()  # planned for a block this conversation records itself
        for rng in held.ranges:
            found = locate(pairs, rng.start, rng.end)
            if found is None:
                if not rng.copy:  # a copy that left this conversation is not doubt about it
                    failed.append(rng.reason)
                continue
            for span in found:  # a carried block is recorded even where it did not move
                if rng.copy or not (rng.start <= span[0] and span[1] <= rng.end):
                    planned.setdefault(span, set()).add(rng.reason)
                    if not rng.copy:
                        own.add(span)
        outcome: Outcome | None = None
        if failed:
            if sup.record_evidence(self.conn, held.conv_id, sup.WHOLE_CONVERSATION,
                                   sup.WHOLE_CONVERSATION, reason=min(failed),
                                   cohort=CONSERVATIVE_COHORT):
                outcome = Outcome(held.conv_id, whole=True)
        else:
            added: list[Span] = []
            copied_spans: list[Span] = []
            for span, reasons in sorted(planned.items()):
                if _covered(rows, span):
                    continue
                if sup.record_evidence(self.conn, held.conv_id, span[0], span[1],
                                       reason=min(reasons),
                                       cohort=COHORT if span in own else COPY_COHORT):
                    added.append(span)
                    rows.append(span)
                    if span not in own:
                        copied_spans.append(span)
            if added:
                outcome = Outcome(held.conv_id, tuple(added), copied=tuple(copied_spans))
        if outcome is not None:
            _report(result, outcome)
        return outcome

    def relink(self, conv_id: str) -> Mapping[str, Any] | None:
        """Record again the copy relation ``conv_id`` held before this batch (module doc:
        A kept link). Call once its new events and metadata are written.

        Returns the ``metadata.lineage`` recorded, ``None`` when nothing is recorded.
        """
        kept = self._links.get(conv_id)
        if kept is None:
            return None
        row = self.conn.execute(_META_SQL, (conv_id,)).fetchone()
        meta = _meta(row[2]) if row is not None and row[0] else None
        if meta is None or meta.get("lineage") is not None or meta.get("duplicate") is not None:
            return None  # no compartment, or the batch proved a relation of its own
        other = self.conn.execute(_META_SQL, (kept.of,)).fetchone()
        if other is None or other[0] != row[0]:
            return None  # gone, or in another compartment, where no link is ever followed
        if _claimed(self.conn, conv_id, len(kept.claimed)) != kept.claimed:
            return None  # a copied turn changed, moved or lost its digest
        if _leads_to(self.conn, kept.of, conv_id):
            return None  # the copy's own relations lead back here: never a cycle
        meta["lineage"] = dict(kept.record)
        self.conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
                          (json.dumps(meta, sort_keys=True), conv_id))
        return meta["lineage"]

    def finish(self, result: Any = None) -> dict[str, tuple[Span, ...]]:
        """Record on each copy outside the batch the proven blocks it no longer receives.

        Call once every event and relation of the batch is written, in the same writer
        transaction (module doc: Copies outside the batch). Returns the spans recorded by
        copy; the copies that gained one are reported as ``withdrawal_kept_on_copy``.
        """
        if not self._peers:
            return {}
        after = copied.view(self.conn)  # inside the writer transaction: read now, never kept
        out: dict[str, tuple[Span, ...]] = {}
        for conv in sorted(self._peers):
            rows = [(int(a), int(b)) for a, b in self.conn.execute(ROW_SQL, (conv,))]
            now = after.of(self.conn, conv)
            lost: dict[Span, list[copied.Copy]] = defaultdict(list)
            for was in self._peers[conv]:
                if not any(_still(c, was) for c in now):
                    lost[(was.start, was.end)].append(was)
            added: list[Span] = []
            for span, blocks in sorted(lost.items()):  # each keeps its own reason and time
                if _covered(rows, span):
                    continue  # the copy's own rows already hold these turns
                stamp = min((b.at for b in blocks if b.at), default=None)
                if 0 <= span[0] <= span[1] and sup.record_evidence(
                    self.conn, conv, *span, reason=min(_reason(b.reason) for b in blocks),
                    cohort=PEER_COHORT, copied_at=stamp,
                ):
                    added.append(span)
            if added:
                out[conv] = tuple(added)
                _report_kept(result, conv, len(added))
        return out


def _report_kept(result: Any, conv_id: str, count: int) -> None:
    issues = getattr(result, "issues", None)
    if isinstance(issues, list):
        issues.append({"code": KEPT_ON_COPY, "conv_id": conv_id, "blocks": count,
                       "message": "a changed copy of these turns no longer carries its "
                                  "withdrawal here; the withdrawn turns are now recorded on "
                                  "this conversation"})


def _report(result: Any, outcome: Outcome) -> None:
    issues = getattr(result, "issues", None)
    if not isinstance(issues, list):
        return
    if outcome.whole:
        issues.append({"code": "withdrawal_held_whole", "conv_id": outcome.conv_id,
                       "message": "a withdrawn turn changed or disappeared in this refresh; "
                                  "the conversation is withheld whole"})
        return
    moved = len(outcome.added) - len(outcome.copied)
    if moved:
        issues.append({"code": "withdrawal_moved", "conv_id": outcome.conv_id,
                       "blocks": moved,
                       "message": "withdrawn turns moved in this refresh; the withdrawal "
                                  "now also covers their new positions"})
    if outcome.copied:
        issues.append({"code": "withdrawal_copied", "conv_id": outcome.conv_id,
                       "blocks": len(outcome.copied),
                       "message": "turns withdrawn in a proven copy of this conversation are "
                                  "now recorded on it as well"})


__all__ = [
    "COHORT",
    "CONSERVATIVE_COHORT",
    "COPY_COHORT",
    "KEPT_ON_COPY",
    "PEER_COHORT",
    "Link",
    "Outcome",
    "Recorded",
    "RefreshGuard",
    "Withdrawn",
    "links_before",
    "locate",
]
