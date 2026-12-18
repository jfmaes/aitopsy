"""Character passages of suppressed citations at board positions (read-only, no text).

A suppressed decision or artifact withdraws the passage its SpanRef cites, often one sentence
of a longer message. :class:`~aitopsy.board.suppressions.SuppressionIndex` blocks that exact
citation; :class:`CitedPassages` lets the same index also withdraw every *other* note
citation that returns a character of the passage -- one that contains it, lies inside it or
partly overlaps it, in the same message or in a whole-turn repeat of that message in the same
conversation (:meth:`~aitopsy.board.suppressions.SuppressionIndex.blocks_evidence`,
``keep_refs`` and ``blocks_cited``). Readers of notes, the compiler, the delivery review and
:mod:`aitopsy.pipeline.suppress` ask those, so a longer note that cites the withdrawn sentence
together with an independent one is withheld wherever it is listed, queued or delivered,
while a note citing only the independent sentence stays available. A raw read of a single
span keeps the index's exact gate and the version-aware proof of
:mod:`aitopsy.evidence.withdrawn_passages`, applied after the reader's own rules.

* **Passages.** A citation names turns ``turn_start..turn_end`` and a half-open range
  ``[char_start, char_end)`` over their text joined with ``"\\n"``, cut per turn exactly as
  :func:`aitopsy.evidence.withdrawn_passages.cut` cuts it (a separator belongs to neither
  turn; :func:`cut` repeats it here because the board never imports the evidence layer). A
  single-turn citation's passage is its own range at its own position. A citation of several
  turns is cut with the lengths the board records (``events.char_len``) when every cited turn
  records one and the range fits them; otherwise every cited turn is withheld whole. An empty
  citation withdraws nothing. Positions are the board's current ones, as for every other block
  of the index; readers of another version (a run's pin) apply the version-aware proofs of
  :mod:`aitopsy.evidence.withdrawn_passages` and :mod:`aitopsy.evidence.withdrawn_repeats`
  on top of this.
* **Repeats.** A turn whose complete text has the SHA-256 digest (``events.text_hash``) of a
  cited turn of the *same* conversation holds the same characters, so the same ranges are
  withdrawn at that position. Only full, well-formed digests of non-empty turns are compared:
  the same words in another conversation, inside other text, or a damaged digest never extend
  a withdrawal (the readers' same-chat repeat proof refuses such a conversation on its own).
  Other conversations are reached only through the proven copies the index already
  re-addresses citations to (:func:`aitopsy.board.withdrawal_copies.extend_index`).
* **Overlap.** A SpanRef overlaps when, in one of its turns, its range meets a withdrawn range.
  Both are half-open, so adjacent ranges never meet and an empty range meets nothing. A span
  of several turns is cut with the recorded lengths; when one of them is not recorded, the
  span is taken to reach each of its later turns whole (withheld rather than guessed).
* **Cost.** Nothing is read for an index without suppressed citations, nor for a conversation
  none of them names. Otherwise the first question about a conversation reads its recorded
  digests and lengths once (one indexed read, no text) and keeps the answer for the lifetime
  of the index -- one request, compile pass or sync view -- for at most :data:`KEPT`
  conversations; nothing is kept across indexes. Events that cannot be read withhold every
  span of the conversation (fail closed). A board without an ``events`` table proves no
  repeat and no length: single-turn passages stay exact, others are withheld whole.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from aitopsy.domain.evidence import SpanRef

Range = tuple[int, int]  # half-open character offsets inside one turn
WHOLE: Range = (0, 1 << 62)  # every character of a turn
KEPT = 8192  # conversations one index keeps an answer for (bounded)
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()  # an empty turn holds nothing to repeat
_DIGEST = re.compile(r"[0-9a-f]{64}")


def cut(span: SpanRef, lengths: Sequence[int]) -> dict[int, Range]:
    """``span``'s half-open range per turn, over turns of ``lengths`` characters joined with
    ``"\\n"`` (the separator belongs to neither turn); turns it does not reach are left out."""
    out: dict[int, Range] = {}
    offset = 0
    for k, size in enumerate(lengths):
        lo, hi = max(span.char_start - offset, 0), min(span.char_end - offset, size)
        if lo < hi:
            out[span.turn_start + k] = (lo, hi)
        offset += size + 1
    return out


def _meet(lo: int, hi: int, ranges: Iterable[Range]) -> bool:
    return any(max(lo, a) < min(hi, b) for a, b in ranges)


def _merged(ranges: Iterable[Range], gap: int = 0) -> tuple[Range, ...]:
    """Sorted, merged intervals; ``gap=1`` also joins adjacent inclusive turn intervals."""
    out: list[list[int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def parse(raw: object) -> SpanRef | None:
    """``raw`` as a SpanRef (``None``: malformed, never matched by overlap)."""
    try:
        return raw if isinstance(raw, SpanRef) else SpanRef.parse(str(raw))
    except Exception:  # a malformed legacy ref names no position
        return None


def _sizes(lengths: Mapping[int, int], first: int, last: int) -> list[int] | None:
    """The recorded lengths of turns ``first..last`` (``None``: one is not recorded).

    Bounded by what the board records: a span naming more turns than that is never
    expanded turn by turn, whatever its declared width.
    """
    if last - first >= len(lengths):
        return None
    sizes = [lengths.get(turn) for turn in range(first, last + 1)]
    return None if any(size is None for size in sizes) else [int(s) for s in sizes if s is not None]


@dataclass(frozen=True, slots=True)
class Held:
    """The withdrawn ranges of one conversation, by current board position."""

    refused: bool = False  # its events could not be read: every span is withheld
    ranges: Mapping[int, tuple[Range, ...]] = field(  # exact (and repeated) ranges
        default_factory=lambda: MappingProxyType({}))
    whole: tuple[tuple[int, int], ...] = ()  # inclusive turn intervals withheld whole
    lengths: Mapping[int, int] = field(  # recorded turn lengths (only those known)
        default_factory=lambda: MappingProxyType({}))

    def _at(self, turn: int) -> tuple[Range, ...]:
        found = self.ranges.get(turn, ())
        if any(a <= turn <= b for a, b in self.whole):
            return (*found, WHOLE)
        return found

    def overlaps(self, span: SpanRef) -> bool:
        """``span`` returns a character of a withdrawn passage (see the module doc)."""
        if self.refused:
            return True
        if not (self.ranges or self.whole) or span.char_start >= span.char_end:
            return False
        first, last = span.turn_start, span.turn_end
        if first == last:
            return _meet(span.char_start, span.char_end, self._at(first))
        sizes = _sizes(self.lengths, first, last)
        if sizes is not None:  # every turn of the span is recorded: cut it exactly
            return any(_meet(lo, hi, self._at(turn))
                       for turn, (lo, hi) in cut(span, sizes).items())
        # a length is not recorded: the span may reach each of its later turns whole
        if any(a <= last and b >= first for a, b in self.whole):
            return True
        return any(_meet(span.char_start if turn == first else 0, WHOLE[1], found)
                   for turn, found in self.ranges.items() if first <= turn <= last)


NOTHING = Held()
REFUSED = Held(refused=True)


def _events(conn: sqlite3.Connection, conv_id: str) -> list[tuple[int, object, object]] | None:
    """``(position, stored digest, recorded length)`` of every recorded turn of ``conv_id``.

    ``None`` when the board has no ``events`` table (or no position column): nothing can be
    compared there. A column an older hand-built table lacks is read as ``NULL``.
    """
    sql = "SELECT turn_index, text_hash, char_len FROM events WHERE conv_id = ?"
    try:
        rows = conn.execute(sql, (conv_id,)).fetchall()
    except sqlite3.OperationalError:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(events)")}
        if not {"conv_id", "turn_index"} <= cols:
            return None
        digest = "text_hash" if "text_hash" in cols else "NULL"
        size = "char_len" if "char_len" in cols else "NULL"
        rows = conn.execute(f"SELECT turn_index, {digest}, {size} FROM events "
                            "WHERE conv_id = ?", (conv_id,)).fetchall()
    return [(int(r[0]), r[1], r[2]) for r in rows]


def prove(conn: sqlite3.Connection | None, conv_id: str, cited: Sequence[SpanRef]) -> Held:
    """Where ``conv_id`` holds the passages of its suppressed citations ``cited``.

    With ``conn`` (the board), multi-turn citations are cut with the recorded lengths and
    whole-turn repeats are found by digest; without it (an index built by hand) only the
    citations' own positions are known.
    """
    rows: list[tuple[int, object, object]] | None = None
    if conn is not None:
        try:
            rows = _events(conn, conv_id)
        except (sqlite3.Error, TypeError, ValueError):
            return REFUSED  # nothing withdrawn here can be located: withhold the chat
    digests: dict[int, str] = {}
    lengths: dict[int, int] = {}
    for turn, stored, size in rows or ():
        if not isinstance(stored, str) or _DIGEST.fullmatch(stored) is None:
            continue  # a damaged or missing digest proves no text and no length
        digests[turn] = stored
        if isinstance(size, int) and (size > 0 or stored == EMPTY_DIGEST):
            lengths[turn] = size  # ``0`` with another digest: never recorded (legacy)
    found: dict[int, list[Range]] = defaultdict(list)
    spans: list[tuple[int, int]] = []  # cited turns that are withheld whole
    for ref in cited:
        if ref.char_start >= ref.char_end:
            continue  # an empty citation withdraws nothing
        if ref.turn_start == ref.turn_end:
            found[ref.turn_start].append((ref.char_start, ref.char_end))
            continue
        sizes = _sizes(lengths, ref.turn_start, ref.turn_end)
        if sizes is not None and sum(sizes) + len(sizes) - 1 >= ref.char_end:
            for turn, piece in cut(ref, sizes).items():
                found[turn].append(piece)
        else:  # the recorded turns cannot place the range: withhold each cited turn whole
            spans.append((ref.turn_start, ref.turn_end))
    whole = _merged(spans, gap=1)
    same: dict[str, list[Range]] = defaultdict(list)
    for turn, digest in digests.items():  # recorded turns only, never a declared width
        if digest == EMPTY_DIGEST:
            continue
        pieces = found.get(turn, [])
        if any(a <= turn <= b for a, b in whole):
            pieces = [*pieces, WHOLE]
        same[digest].extend(pieces)
    if any(same.values()):  # the same complete text elsewhere in this chat: same characters
        for turn, digest in digests.items():
            if same.get(digest):
                found[turn].extend(same[digest])
    ranges = {turn: _merged(pieces) for turn, pieces in found.items() if pieces}
    return Held(False, MappingProxyType(ranges), whole, MappingProxyType(lengths))


class CitedPassages:
    """The passages of one index's suppressed citations, proven per conversation on demand.

    ``refs`` are the index's suppressed citations (memory-map rollups already excluded,
    proven copies included); ``conn`` the board the index was read from (``None``: positions
    only). An answer is kept for this object's lifetime only (see the module doc).
    """

    __slots__ = ("_by_conv", "_conn", "_known", "_raw")

    def __init__(self, refs: Iterable[str] = (), conn: sqlite3.Connection | None = None
                 ) -> None:
        self._raw = refs if isinstance(refs, frozenset) else frozenset(refs)
        self._conn = conn
        self._by_conv: dict[str, list[str]] | None = None
        self._known: dict[str, Held] = {}

    def __bool__(self) -> bool:
        return bool(self._raw)

    def _cited(self, conv_id: str) -> list[str]:
        """The raw citations naming ``conv_id`` (grouped once, without parsing them all)."""
        if self._by_conv is None:
            grouped: dict[str, list[str]] = defaultdict(list)
            for raw in self._raw:
                # ``conv:t0-t1#c0-c1@hash8``: the id is everything before the last ``:``
                grouped[str(raw).strip().rsplit(":", 1)[0]].append(str(raw))
            self._by_conv = dict(grouped)
        return self._by_conv.get(conv_id, [])

    def held(self, conv_id: str) -> Held:
        """The withdrawn ranges of ``conv_id`` (read at most once per object)."""
        known = self._known.get(conv_id)
        if known is None:
            spans = [span for span in map(parse, self._cited(conv_id))
                     if span is not None and span.conv_id == conv_id]
            known = prove(self._conn, conv_id, spans) if spans else NOTHING
            if len(self._known) >= KEPT:
                del self._known[next(iter(self._known))]
            self._known[conv_id] = known
        return known

    def overlaps(self, span: SpanRef) -> bool:
        """``span`` returns a character of a suppressed citation's passage."""
        if not self._raw or not self._cited(span.conv_id):
            return False
        return self.held(span.conv_id).overlaps(span)


__all__ = ["EMPTY_DIGEST", "KEPT", "NOTHING", "REFUSED", "WHOLE", "CitedPassages", "Held",
           "cut", "parse", "prove"]
