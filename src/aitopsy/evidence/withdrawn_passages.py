"""Withdrawn passages inside larger or overlapping raw reads (read-only).

A suppressed decision or artifact withdraws the passage its SpanRef cites, often one sentence
of a longer message. :mod:`aitopsy.evidence.withdrawn_repeats` withholds that exact citation,
the same citation re-addressed to a whole repeat of its turns and, for turn-grain readers, the
repeated turns. A raw reader that returns a *larger* or *overlapping* span, the full message,
or a repeat of that message read with another character range would still show the passage.
This module answers, for one served version of one conversation (the live projection or a
run's pin), whether a span returns any character of a withdrawn passage.

* **Located passages.** A suppressed citation
  (:attr:`~aitopsy.evidence.withdrawn_repeats.Repeats.refs`: the index's citations of this
  conversation, copies re-addressed by :mod:`aitopsy.board.withdrawal_copies` included,
  memory-map rollups excluded) names turns ``turn_start..turn_end`` and a half-open range
  ``[char_start, char_end)`` over their text joined with ``"\\n"``. Where the served version
  holds all of those turns and the range still verifies the citation's digest, the passage is
  exactly that range, cut per turn (:func:`cut`: a separator belongs to neither turn). Anything
  else -- other text at those positions now, or a version without one of the turns -- withholds
  the version's turns at those positions whole: the passage may sit at another offset, and
  words are never searched for.
* **Repeats.** A turn whose full text has the SHA-256 digest of a located cited turn holds the
  same characters, so the same ranges are withheld wherever that text appears in the
  conversation, whoever wrote it and whatever range a reader asks for. Cited turns as other
  versions hold them (:attr:`~aitopsy.evidence.withdrawn_repeats.Repeats.spans` and
  :attr:`~aitopsy.evidence.withdrawn_repeats.Repeats.cited_digests`: current positions, a
  pin's through ``version``/``at_pin``, and every pin whose text verifies the citation,
  :func:`traced`) are compared the same way: a single-turn citation is verified again on the
  repeated text itself; when that fails, a turn of a citation of several turns, and a cited
  turn no citation keys, are withheld whole (their offsets depend on turns this version may
  not hold). Only whole turns of the same conversation are compared, by digest: the same
  words in another conversation, or inside other text, are never matched.
* **Overlap.** A requested span overlaps when, in one of its turns, its range meets a withdrawn
  range. Both are half-open, so adjacent ranges never meet and an empty one meets nothing. A
  refused repeat proof (:attr:`~aitopsy.evidence.withdrawn_repeats.Repeats.refused`) withholds
  every span, and so does a span whose text the caller cannot give.
* **Cost.** Nothing is read or computed for a conversation without a suppressed citation.
  Otherwise the caller gives the version's text at the cited positions -- one bounded read per
  merged cited interval (:func:`live_texts`, :func:`pinned_texts`), never the whole
  conversation, or the turns it already holds -- plus one digest per requested turn, and
  :func:`traced` reads the same intervals of each distinct pin of that conversation (a pin's
  full digest check is remembered per connection). Answers are kept for one request only
  (:meth:`aitopsy.mcp.guard.EvidenceGuard.passages`); no reader loads the whole board or the
  withdrawal history per item.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from aitopsy.domain.evidence import SpanRef, hash8
from aitopsy.evidence.projection_identity import matches, text_digest

if TYPE_CHECKING:
    from aitopsy.evidence.withdrawn_repeats import Repeats

EMPTY_TEXT = text_digest("")  # empty turns carry no passage
Range = tuple[int, int]  # half-open character offsets inside one turn
WHOLE: Range = (0, 1 << 62)  # every character of a turn

# (first position, last position, exact ranges by position; ``None``: every turn whole)
_Located = tuple[int, int, Mapping[int, Range] | None]
_Check = tuple[int, int, str]  # a single-turn citation's (char_start, char_end, hash8)


def cut(span: SpanRef, lengths: Sequence[int]) -> dict[int, Range]:
    """``span``'s half-open character range per turn, over turns of ``lengths`` characters
    joined with ``"\\n"`` (the separator belongs to neither turn). Turns the range does not
    reach are left out."""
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


@dataclass(frozen=True, slots=True)
class Passages:
    """Where one served version of one conversation holds withdrawn passages."""

    refused: bool = False  # the repeat proof failed: every span is withheld
    located: tuple[_Located, ...] = ()  # cited positions of this version
    same: Mapping[str, tuple[Range, ...]] = field(
        default_factory=lambda: MappingProxyType({}))  # full-text digest -> ranges
    checks: Mapping[str, tuple[_Check, ...]] = field(
        default_factory=lambda: MappingProxyType({}))  # digest -> citations to verify on it

    @property
    def empty(self) -> bool:
        """Nothing of this conversation is withheld by a suppressed citation."""
        return not (self.refused or self.located or self.same or self.checks)

    def ranges(self, turn: int, text: str) -> list[Range]:
        """The withdrawn ranges of the version's turn ``turn`` holding ``text``."""
        found: list[Range] = []
        for first, last, exact in self.located:
            if first <= turn <= last:
                if exact is None:
                    found.append(WHOLE)
                elif turn in exact:
                    found.append(exact[turn])
        if self.same or self.checks:
            digest = text_digest(text)
            found += self.same.get(digest, ())
            for lo, hi, digest8 in self.checks.get(digest, ()):
                exact_here = hi <= len(text) and hash8(text[lo:hi]) == digest8
                found.append((lo, hi) if exact_here else WHOLE)
        return found

    def holds(self, turn: int, text: str) -> bool:
        """The whole turn holds a character of a withdrawn passage (turn-grain readers)."""
        if self.refused:
            return True
        return not self.empty and _meet(0, len(text), self.ranges(turn, text))

    def overlaps(self, span: SpanRef, texts: Sequence[str]) -> bool:
        """``span`` -- over ``texts``, this version's full text of each of its turns --
        returns a character of a withdrawn passage (always for a refused proof, and for a
        span whose turns' text is not all given)."""
        if self.refused:
            return True
        if self.empty:
            return False
        if len(texts) != span.turn_end - span.turn_start + 1:
            return True
        for turn, (lo, hi) in cut(span, [len(t) for t in texts]).items():
            if _meet(lo, hi, self.ranges(turn, texts[turn - span.turn_start])):
                return True
        return False


NOTHING = Passages()
REFUSED = Passages(refused=True)


def locate(held: Repeats, texts: Mapping[int, str] | None) -> Passages:
    """Where one served version holds the passages of ``held``'s suppressed citations.

    ``held`` is the conversation's repeat proof, extended with the served version where the
    caller has it (``version``/``at_pin``). ``texts`` is the version's full text by position,
    at least at every cited position the version holds; ``None`` when the caller cannot read
    it, which withholds every cited position whole.
    """
    if held.refused:
        return REFUSED
    if not held.refs:
        return NOTHING
    located: list[_Located] = []
    same: dict[str, list[Range]] = defaultdict(list)
    checks: dict[str, list[_Check]] = defaultdict(list)
    own_keys: set[tuple[tuple[str, ...], int, int, str]] = set()
    for ref in held.refs:
        width = ref.turn_end - ref.turn_start + 1
        if texts is not None and width <= len(texts):
            own = [texts.get(t) for t in range(ref.turn_start, ref.turn_end + 1)]
            if all(t is not None for t in own):
                held_turns = [str(t) for t in own]
                own_keys.add((tuple(text_digest(t) for t in held_turns), ref.char_start,
                               ref.char_end, ref.digest))
                if ref.verify("\n".join(held_turns)):
                    exact = cut(ref, [len(t) for t in held_turns])
                    located.append((ref.turn_start, ref.turn_end, MappingProxyType(exact)))
                    for turn, found in exact.items():
                        digest = text_digest(held_turns[turn - ref.turn_start])
                        if digest != EMPTY_TEXT:
                            same[digest].append(found)
                    continue
        # other text there now, or a version without all of these turns: withhold them whole
        located.append((ref.turn_start, ref.turn_end, None))
        for turn, text in (texts or {}).items():
            if ref.turn_start <= turn <= ref.turn_end:
                digest = text_digest(text)
                if digest != EMPTY_TEXT:
                    same[digest].append(WHOLE)
    keyed: set[str] = set()
    for key in held.spans:  # the cited turns as other versions hold them
        digests, lo, hi, digest8 = key
        keyed.update(digests)
        if key in own_keys:
            continue  # this version's own citation, located above
        if len(digests) == 1:
            checks[digests[0]].append((lo, hi, digest8))
        else:
            for digest in digests:
                same[digest].append(WHOLE)
    for digest in held.cited_digests - keyed:  # a cited turn no citation keys
        same[digest].append(WHOLE)
    same.pop(EMPTY_TEXT, None)
    checks.pop(EMPTY_TEXT, None)
    return Passages(False, tuple(located),
                    MappingProxyType({k: tuple(v) for k, v in same.items()}),
                    MappingProxyType({k: tuple(v) for k, v in checks.items()}))


def _intervals(refs: Iterable[SpanRef], last: int | None = None) -> list[tuple[int, int]]:
    """Merged cited positions (up to ``last``, a version's final position)."""
    out: list[list[int]] = []
    for a, b in sorted((r.turn_start, r.turn_end) for r in refs):
        if last is not None:
            if a > last:
                continue
            b = min(b, last)
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def live_texts(board: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str,
               refs: Iterable[SpanRef]) -> dict[int, str] | None:
    """The live projected text at ``refs``' positions, each still the board's event there.

    ``None`` when a projected row is not the event the board records at its position (an
    interrupted or running import): nothing about the passage can be shown then. A position
    neither store holds is left out. One read of each store per merged interval.
    """
    intervals = _intervals(refs)
    if not intervals:
        return {}
    cols = {str(r[1]) for r in board.execute("PRAGMA table_info(events)")}
    digest = "text_hash" if "text_hash" in cols else "NULL AS text_hash"
    out: dict[int, str] = {}
    for a, b in intervals:
        events = {int(idx): {"event_id": event, "text_hash": stored}
                  for idx, event, stored in board.execute(
                      f"SELECT turn_index, event_id, {digest} FROM events WHERE conv_id = ? "
                      "AND turn_index BETWEEN ? AND ?", (conv_id, a, b))}
        for idx, event_id, text in proj.execute(
            "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? "
            "AND turn_index BETWEEN ? AND ?", (conv_id, a, b),
        ):
            if not matches(events.get(int(idx)), event_id, text):
                return None
            out[int(idx)] = str(text)
    return out


def traced(board: sqlite3.Connection, proj: sqlite3.Connection | None, conv_id: str,
           held: Repeats) -> Repeats:
    """``held`` plus the cited turns as every frozen version of the conversation holds them.

    A citation names the text it was minted on, which its run froze (a pin); the version a
    reader serves may have edited or moved that turn since, while a verbatim copy of the
    original message still sits at another position. Each distinct pin whose text verifies
    a suppressed citation at that citation's own positions adds those turns' digests
    (:meth:`~aitopsy.evidence.withdrawn_repeats.Repeats.version`), so :func:`locate` also
    withholds whole-turn repeats of the cited message as any version held it. A pin that
    cannot be read refuses the conversation; a board without pins adds nothing. Nothing is
    read without a suppressed citation or a projection; otherwise one indexed read of the
    conversation's pins and, per distinct pin, one read of each merged cited interval.
    """
    from aitopsy.errors import AitopsyError

    if held.refused or not held.refs or proj is None:
        return held
    try:
        pins = board.execute(
            "SELECT DISTINCT pin_hash, source_revision, project_key, privacy_lane, turn_count "
            "FROM run_evidence_pins WHERE conv_id = ? ORDER BY pin_hash", (conv_id,)).fetchall()
    except sqlite3.Error:
        # A legacy board may have no pins table. A table we cannot read could
        # contain the only surviving copy of a withdrawn message.
        try:
            if not board.execute(
                "SELECT 1 FROM sqlite_master WHERE name='run_evidence_pins'"
            ).fetchone():
                return held
        except sqlite3.Error:
            pass
        return replace(held, refused=True)
    for pin in pins:
        try:
            frozen = pinned_texts(proj, pin, conv_id, held.refs)
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            return replace(held, refused=True)  # a frozen version nobody can read
        digests: dict[int, str] = {}
        for ref in held.refs:
            own = [frozen.get(t) for t in range(ref.turn_start, ref.turn_end + 1)]
            if all(t is not None for t in own) and ref.verify("\n".join(map(str, own))):
                digests.update((ref.turn_start + k, text_digest(str(t)))
                               for k, t in enumerate(own))
        if digests:
            held = held.version(digests)
    return held


def pinned_texts(proj: sqlite3.Connection, pin: sqlite3.Row, conv_id: str,
                 refs: Iterable[SpanRef]) -> dict[int, str]:
    """The text a verified run pin holds at ``refs``' positions (only those it holds).

    ``pin`` is the board's ``run_evidence_pins`` row (hash, revision, project, lane, turn
    count); the version is verified and bound to it exactly as every frozen reader reads it
    (:func:`~aitopsy.evidence.projection_history.pinned_turn_range`). A pin that cannot be
    read raises: the caller withholds.
    """
    from aitopsy.evidence.projection_history import pinned_turn_range

    out: dict[int, str] = {}
    for a, b in _intervals(refs, int(pin[4]) - 1):
        for turn in pinned_turn_range(proj, str(pin[0]), a, b, binding=(pin, conv_id)):
            out[int(turn["turn_index"])] = str(turn["text"])
    return out


__all__ = ["EMPTY_TEXT", "NOTHING", "REFUSED", "WHOLE", "Passages", "cut", "live_texts", "locate",
           "pinned_texts", "traced"]
