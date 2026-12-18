"""Full-turn verbatim repeats of a withdrawn turn inside the same conversation (read-only).

A withdrawal names *positions* of one conversation: an ``evidence_suppressions`` turn range
(with the ranges :mod:`aitopsy.board.withdrawal_copies` carries onto proven copies), or the
SpanRefs that suppressed decisions and artifacts cite (memory-map rollups excluded, exactly
as :class:`~aitopsy.board.suppressions.SuppressionIndex` selects them, copies included). The
same words can be recorded again later in that chat -- pasted back, sent twice, quoted whole
by the assistant -- at a position no withdrawal names. Readers withhold that turn as well:

* **What repeats.** A turn whose complete text has the SHA-256 digest of a withdrawn turn of
  the *same* conversation, whoever wrote it. Only whole turns are compared: a partial quote,
  a paraphrase or the same words in another conversation are never matched here (the
  worker's echo rule and the proven-copy rule apply on their own). A withdrawn range
  withholds every repeat of its turns; a suppressed citation withholds the same citation
  re-addressed to a repeat of all its turns, and readers that block citations at turn grain
  also withhold the repeated turns (:attr:`Repeats.cited_digests`). Empty text never
  repeats anything.
* **Proof.** A withdrawn turn's digest is taken from the live projection only while that row
  is the board's event at the position (:func:`~aitopsy.evidence.projection_identity.matches`:
  the same event id and full-text digest). A stored digest that is malformed, or well-shaped
  but not the digest of that text, a position only one of the two stores holds, or an
  unreadable projection cannot show what was withdrawn: the conversation is then
  :attr:`Repeats.refused` -- withheld whole -- rather than served on a weaker proof. A
  board-only caller (no projection) still refuses any stored value that is not a full
  digest. A board without an ``events`` table (a minimal legacy table) proves nothing, so
  only its frozen versions are compared.
* **Versions.** Positions are the board's current ones (:meth:`Repeats.blocks`). A frozen
  version (a run's pin) is compared by digest: it adds the digests its own turns hold at the
  withdrawn positions (:meth:`Repeats.version`), so a pinned repeat of a pinned withdrawn
  turn is withheld, as is any pinned turn holding the current withdrawn text. A compiled
  note or queued write is judged both ways (:meth:`Repeats.withholds_cited`): at current
  positions and in the version its own run pinned, even after a later import edited the
  live copy. In that pin a citation containing, inside or partly overlapping a suppressed
  citation's passage, in the cited message or a whole-turn repeat of it, is withheld as
  ``show --run`` withholds it (:meth:`Repeats.cited_repeat`, which also tells a range
  repeat from a passage and from what cannot be proven).
* **Cost.** Nothing is read for a conversation without a withdrawal. Otherwise one read of
  the conversation's board digests (no text) and one projection read per merged withdrawn
  interval (the text of withdrawn turns only). A suppressed citation also needs the
  corresponding intervals of each distinct pin, so an edit cannot orphan its original
  words; a note citing a turn that holds a cited message reads its own pin's cited
  positions once more. A caller keeps an answer for one request
  (:meth:`aitopsy.mcp.guard.EvidenceGuard.repeats`, :func:`proofs`), never across a board
  change.
"""

from __future__ import annotations

import bisect
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType

from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection_identity import (
    matches,
    recorded_digest,
    recorded_events,
    text_digest,
)
from aitopsy.evidence.withdrawn_passages import EMPTY_TEXT, locate, pinned_texts, traced

WHOLE = -1  # ``turn_start`` of a whole-conversation withdrawal
_SLICE = 400  # positions per projection read
# Why a citation is withheld (:meth:`Repeats.cited_repeat`).
REPEAT = "repeat"  # a cited turn holds the complete text of a range-withdrawn turn
PASSAGE = "passage"  # it returns a character of a suppressed citation's passage
UNPROVEN = "unproven"  # what was withdrawn cannot be proven: withheld, never proof of a copy

Key = tuple[tuple[str, ...], int, int, str]  # (turn digests, char_start, char_end, hash8)


def _merged(spans: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def _key(ref: SpanRef, digests: Mapping[int, str]) -> Key | None:
    """The citation ``ref`` keyed by the digests of all its turns (``None``: one is missing)."""
    found = [digests.get(i) for i in range(ref.turn_start, ref.turn_end + 1)]
    if any(d is None for d in found):
        return None
    return tuple(str(d) for d in found), ref.char_start, ref.char_end, ref.digest


@dataclass(frozen=True, slots=True)
class Repeats:
    """What the same-chat repeat rule withholds in one conversation (see the module doc)."""

    refused: bool = False  # what was withdrawn cannot be proven: withhold the conversation
    ranges: tuple[tuple[int, int], ...] = ()  # withdrawn turn ranges (no whole block)
    refs: tuple[SpanRef, ...] = ()  # suppressed citations of this conversation
    digests: frozenset[str] = frozenset()  # proven digests of turns in withdrawn ranges
    cited_digests: frozenset[str] = frozenset()  # proven digests of cited turns
    spans: frozenset[Key] = frozenset()  # suppressed citations keyed by their turns' digests
    repeated: tuple[int, ...] = ()  # current positions holding a range-withdrawn text
    readdressed: frozenset[str] = frozenset()  # current SpanRefs repeating a citation

    @property
    def empty(self) -> bool:
        """Nothing in this conversation is withdrawn at a position (nothing to compare)."""
        return not (self.refused or self.ranges or self.refs)

    def withdrawn(self, turn: int) -> bool:
        """``turn`` lies in a withdrawn range (a position of any version)."""
        return any(a <= turn <= b for a, b in self.ranges)

    def cites(self, turn: int) -> bool:
        """A suppressed citation includes ``turn`` (a position of any version)."""
        return any(r.turn_start <= turn <= r.turn_end for r in self.refs)

    def intervals(self) -> tuple[tuple[int, int], ...]:
        """Merged positions of every withdrawn range and suppressed citation."""
        return _merged([*self.ranges, *((r.turn_start, r.turn_end) for r in self.refs)])

    # -- current board positions --------------------------------------------------------
    def blocks(self, span: SpanRef) -> bool:
        """``span`` (current positions) touches a repeat or re-addresses a citation.

        Also ``True`` for every span of a refused conversation.
        """
        if self.refused:
            return True
        at = bisect.bisect_left(self.repeated, span.turn_start)
        if at < len(self.repeated) and self.repeated[at] <= span.turn_end:
            return True
        return bool(self.readdressed) and span.format() in self.readdressed

    # -- digests (any version: live, frozen or pinned) ------------------------------------
    def withholds(self, digest: str) -> bool:
        """A turn with this full-text digest repeats a range-withdrawn turn (or refused)."""
        return self.refused or digest in self.digests

    def withholds_turn(self, digest: str) -> bool:
        """:meth:`withholds`, or the turn repeats a cited turn (turn-grain readers)."""
        return self.refused or digest in self.digests or digest in self.cited_digests

    def withholds_span(self, span: SpanRef, digests: Sequence[str]) -> bool:
        """A span whose turns have ``digests`` repeats withdrawn text or a whole citation."""
        return self._frozen(span, digests) is not None

    def _frozen(self, span: SpanRef, digests: Sequence[str]) -> str | None:
        """:meth:`withholds_span` with its reason (see :meth:`cited_repeat`)."""
        if self.refused:
            return UNPROVEN
        if any(d in self.digests for d in digests):
            return REPEAT
        if (tuple(digests), span.char_start, span.char_end, span.digest) in self.spans:
            return PASSAGE
        return None

    def at_pin(self, proj: sqlite3.Connection, pin: sqlite3.Row, conv_id: str) -> Repeats:
        """Include what the same withdrawn positions held in this verified run."""
        from aitopsy.evidence.projection_history import pinned_turn_range

        if self.refused or self.empty:
            return self
        last = int(pin[4]) - 1
        found: dict[int, str] = {}
        for start, end in self.intervals():
            if start <= last:
                for turn in pinned_turn_range(proj, str(pin[0]), start, min(end, last),
                                              binding=(pin, conv_id)):
                    found[int(turn["turn_index"])] = str(turn["text_hash"])
        return self.version(found)

    def version(self, digests: Mapping[int, str]) -> Repeats:
        """These repeats plus one frozen version's own withdrawn turns.

        ``digests`` holds that version's verified full-text digests by position (at least
        at :meth:`intervals`); the current ranges and citations apply to it by position,
        as every frozen reader applies them.
        """
        if self.refused or not (self.ranges or self.refs):
            return self
        held = {d for i, d in digests.items() if self.withdrawn(i)} - {EMPTY_TEXT}
        cited = {d for i, d in digests.items() if self.cites(i)} - {EMPTY_TEXT}
        keys = {k for k in (_key(r, digests) for r in self.refs) if k is not None}
        return replace(self, digests=self.digests | held,
                       cited_digests=self.cited_digests | cited, spans=self.spans | keys)

    def withholds_cited(self, board: sqlite3.Connection, proj: sqlite3.Connection | None,
                        run_id: str | None, span: SpanRef,
                        digests: Sequence[str] | None = None, *,
                        versions: dict[tuple[str, str], Repeats] | None = None) -> bool:
        """A citation of ``run_id`` repeats withdrawn text, live or as that run froze it.

        For a compiled note or a queued write, which cite the version their run pinned:
        current positions first (:meth:`blocks`, so also a refused conversation), then the
        run's pin of the conversation (:meth:`at_pin`) compared through
        :meth:`withholds_span` with ``digests``, the full-text digests of the cited turns
        as that version holds them (the whole ``context`` of an already resolved span),
        and by the passage of a suppressed citation the cited turns return in that pin
        (:meth:`cited_repeat`, which gives the reason). Without ``digests`` they are read
        from the pin. A run that pinned nothing leaves only the current proof (and
        ``digests``, if given). ``versions`` keeps the :meth:`at_pin` answers of one
        request by ``(conversation, pin)``; the caller drops it with the request. Nothing is
        read for a conversation without a withdrawal. A pinned version that cannot be read
        raises (the caller withholds); one that holds fewer turns than cited withholds.
        """
        return self.cited_repeat(board, proj, run_id, span, digests,
                                 versions=versions) is not None

    def cited_repeat(self, board: sqlite3.Connection, proj: sqlite3.Connection | None,
                     run_id: str | None, span: SpanRef, digests: Sequence[str] | None = None,
                     *, versions: dict[tuple[str, str], Repeats] | None = None) -> str | None:
        """Why :meth:`withholds_cited` withholds a citation of ``run_id`` (``None``: it does not).

        * :data:`REPEAT`: a cited turn holds the complete text of a range-withdrawn turn, at
          a current position or in the run's pin.
        * :data:`PASSAGE`: the citation re-addresses a suppressed citation to a whole repeat
          of its turns, or, in the run's pin, returns a character of a suppressed citation's
          passage -- it contains, lies inside or partly overlaps it (half-open) -- in the
          cited message or in a whole-turn repeat of it. The passage is located as that pin
          holds the message and as every pin whose text verifies the citation froze it
          (:func:`~aitopsy.evidence.withdrawn_passages.locate`, the proof ``show --run``
          applies to the same span), so an import that later edited the original cannot
          orphan its repeat. Only a span holding a turn with the full-text digest of a cited
          turn (any version) is located: one read of the pin's cited positions, plus the
          cited turns' text when ``digests`` were given.
        * :data:`UNPROVEN`: what was withdrawn cannot be proven (a refused conversation, no
          projection to read the pin, a pin holding fewer turns than cited). The citation is
          withheld, but nothing about it is proven: never a reason to remove a copy.

        A pin that cannot be read raises, as for :meth:`withholds_cited`.
        """
        if self.empty:
            return None
        if self.refused:
            return UNPROVEN
        at = bisect.bisect_left(self.repeated, span.turn_start)
        if at < len(self.repeated) and self.repeated[at] <= span.turn_end:
            return REPEAT
        if self.readdressed and span.format() in self.readdressed:
            return PASSAGE
        from aitopsy.evidence.projection_history import pin_row, pinned_turn_range

        pin = pin_row(board, str(run_id), span.conv_id) if run_id else None
        if pin is None:
            return None if digests is None else self._frozen(span, digests)
        if proj is None:
            return UNPROVEN  # a frozen version nobody can read proves nothing
        width = span.turn_end - span.turn_start + 1
        texts: list[str] | None = None
        if digests is None:
            turns = pinned_turn_range(proj, str(pin[0]), span.turn_start, span.turn_end,
                                      binding=(pin, span.conv_id))
            if len(turns) != width:
                return UNPROVEN
            digests = [str(turn["text_hash"]) for turn in turns]
            texts = [str(turn["text"]) for turn in turns]
        key = (span.conv_id, str(pin[0]))
        held = versions.get(key) if versions is not None else None
        if held is None:
            held = self.at_pin(proj, pin, span.conv_id)
            if versions is not None:
                versions[key] = held
        why = held._frozen(span, digests)
        if why is not None:
            return why
        if not held.refs or held.cited_digests.isdisjoint(digests):
            return None  # no cited turn holds the text of a suppressed citation's message
        if texts is None:
            turns = pinned_turn_range(proj, str(pin[0]), span.turn_start, span.turn_end,
                                      binding=(pin, span.conv_id))
            if len(turns) != width:
                return UNPROVEN
            texts = [str(turn["text"]) for turn in turns]
        found = locate(held, pinned_texts(proj, pin, span.conv_id, held.refs))
        return PASSAGE if found.overlaps(span, texts) else None


EMPTY = Repeats()
PROVEN_KEPT = 8192  # conversations one request keeps a proof of (bounded)


@lru_cache(maxsize=8)
def cited_by(refs: frozenset[str]) -> Mapping[str, tuple[SpanRef, ...]]:
    """The suppressed citations of an index, by conversation (malformed ones cite nothing).

    Keyed by the index's immutable set, so a reader that keeps one index across calls
    parses it once.
    """
    out: dict[str, list[SpanRef]] = defaultdict(list)
    for raw in refs:
        try:
            span = SpanRef.parse(raw)
        except Exception:  # a malformed legacy ref cites no turn
            continue
        out[span.conv_id].append(span)
    return MappingProxyType({conv: tuple(sorted(found, key=lambda s: s.format()))
                             for conv, found in out.items()})


def _projected(proj: sqlite3.Connection, conv_id: str, intervals: Sequence[tuple[int, int]]
               ) -> dict[int, tuple[object, str]]:
    """``turn -> (event_id, text)`` of the projected rows inside ``intervals``."""
    out: dict[int, tuple[object, str]] = {}
    for a, b in intervals:
        for idx, event_id, text in proj.execute(
            "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? "
            "AND turn_index BETWEEN ? AND ?", (conv_id, a, b),
        ):
            out[int(idx)] = (event_id, str(text))
    return out


def prove(board: sqlite3.Connection, proj: sqlite3.Connection | None, conv_id: str,
          ranges: Iterable[tuple[int, int]], refs: Iterable[SpanRef]) -> Repeats:
    """The repeats of ``conv_id``'s withdrawn turns as ``board`` (and ``proj``) read now.

    ``ranges`` are the conversation's withdrawn turn ranges and ``refs`` its suppressed
    citations, as one :class:`~aitopsy.board.suppressions.SuppressionIndex` holds them.
    """
    spans = tuple(sorted({(int(a), int(b)) for a, b in ranges}))
    cited = tuple(sorted(set(refs), key=lambda s: s.format()))
    if any(a == WHOLE for a, _b in spans):  # withdrawn whole: nothing of it is shown
        return Repeats(refused=True, ranges=tuple(s for s in spans if s[0] != WHOLE), refs=cited)
    base = Repeats(ranges=spans, refs=cited)
    if base.empty:
        return base
    events = recorded_events(board, conv_id)
    if events is None:
        return traced(board, proj, conv_id, base)  # legacy board with only frozen evidence
    intervals = base.intervals()
    refused = replace(base, refused=True)
    rows: dict[int, tuple[object, str]] | None = None
    if proj is not None:
        try:
            rows = {}
            for at in range(0, len(intervals), _SLICE):
                rows.update(_projected(proj, conv_id, intervals[at:at + _SLICE]))
        except sqlite3.Error:
            return refused  # the projection cannot be read: nothing withdrawn is proven
    proven: dict[int, str] = {}
    held = {i for i in events if any(a <= i <= b for a, b in intervals)}
    for turn in sorted(held | set(rows or ())):
        event = events.get(turn)
        if rows is None:  # a board-only caller: the stored value must at least be a digest
            if event is None or event.get("text_hash") is None:
                continue  # nothing recorded there, or a legacy table without digests
            digest = recorded_digest(event.get("text_hash"))
            if digest is None:
                return refused
            proven[turn] = digest
            continue
        row = rows.get(turn)
        if event is None or row is None or not matches(event, row[0], row[1]):
            return refused  # one store only, another event, other text or a damaged digest
        proven[turn] = text_digest(row[1])
    # A decision may be withdrawn after its source was edited. Bind the original
    # messages once for all readers, including the ones that display whole steps.
    proof = traced(board, proj, conv_id, base.version(proven))
    if proof.refused:
        return proof
    current: dict[int, str] = {}
    for turn, event in events.items():
        stored = recorded_digest(event.get("text_hash"))
        if stored is not None:
            current[turn] = stored
    repeated = tuple(sorted(i for i, d in current.items() if d in proof.digests))
    readdressed: set[str] = set()
    if proof.spans:
        starts: dict[str, list[int]] = defaultdict(list)
        for turn, digest in sorted(current.items()):
            starts[digest].append(turn)
        for found, c_start, c_end, hash8 in proof.spans:
            for first in starts.get(found[0], ()):
                if all(current.get(first + k) == d for k, d in enumerate(found)):
                    readdressed.add(SpanRef(conv_id, first, first + len(found) - 1, c_start,
                                            c_end, hash8).format())
    return replace(proof, repeated=repeated, readdressed=frozenset(readdressed))


def proofs(board: sqlite3.Connection, proj: sqlite3.Connection | None,
           ranges: Mapping[str, Sequence[tuple[int, int]]], span_refs: Iterable[str]
           ) -> Callable[[str], Repeats]:
    """:func:`prove` per conversation for one request, from one suppression snapshot.

    ``ranges`` and ``span_refs`` are a
    :class:`~aitopsy.board.suppressions.SuppressionIndex`'s (memory-map rollups already
    excluded from its citations). The answer for a conversation is kept for the lifetime
    of the returned callable only (at most :data:`PROVEN_KEPT`), which belongs to one
    request, exactly like :meth:`aitopsy.mcp.guard.EvidenceGuard.repeats`; nothing is
    read for a conversation without a withdrawal.
    """
    refs = span_refs if isinstance(span_refs, frozenset) else frozenset(span_refs)
    cited = cited_by(refs) if refs else MappingProxyType({})
    known: dict[str, Repeats] = {}

    def repeats(conv_id: str) -> Repeats:
        found = known.get(conv_id)
        if found is None:
            spans, refs_of = ranges.get(conv_id, ()), cited.get(conv_id, ())
            if not spans and not refs_of:
                return EMPTY
            found = prove(board, proj, conv_id, spans, refs_of)
            if len(known) >= PROVEN_KEPT:
                del known[next(iter(known))]
            known[conv_id] = found
        return found

    return repeats


__all__ = ["EMPTY", "EMPTY_TEXT", "PASSAGE", "PROVEN_KEPT", "REPEAT", "UNPROVEN", "Repeats",
           "cited_by", "proofs", "prove"]
