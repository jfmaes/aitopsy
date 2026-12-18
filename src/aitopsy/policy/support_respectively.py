"""Two coordinated lists linked by "respectively" pair their members in order.

"Send Ana and Ravi the agenda and the minutes, respectively" says that Ana gets the agenda
and Ravi the minutes. Every word of "Send Ana the minutes" is cited, yet the sentence never
says it. This module reads that structure and nothing else: one sentence holding exactly
two lists joined by "and", of the same length, with "respectively" after the second one.
Equivalent markers pair the same way: "(respectively)", "[respectively]", "resp.",
"correspondingly", "in that order", "in this order" and "in the same order"; each of them
must directly follow the second list, so a single list "in that order" stays a sequence.
When the sentence splitter ends a cited sentence at "resp.", the two whole pieces of that
quotation are read as one sentence; a clipped piece is never joined.

The statement is aligned with that sentence word by word, on stems, without articles or
a polite "please" (so "The database receives 3 GB" lines up with "The web server and
database receive 3 GB and 9 GB"). Two readings exist (:func:`pair`, :func:`project`):

* the statement names one member of each list. When they are partners, the cited sentence
  is replaced by that one pair, built only from its own words ("Send Ana the agenda in
  src/orders.py."), and the ordinary support check compares the statement with it, so a
  faithful shortening keeps every other check. When they are not, the sentence pairs them
  otherwise and is set aside: it lends the statement nothing, and only other evidence
  that states the pairing itself can support it;
* the statement repeats both lists with "respectively". Reordered together ("Send Ravi
  and Ana the minutes and the agenda, respectively") the pairs are kept and the sentence
  is compared as usual; reordered apart, or with a member the sentence does not list,
  the pairing is not the cited one and the sentence is set aside.

Nothing is admitted here. A clipped quote is never widened. When the wording, list
structure or reading budget prevents an alignment, the full original remains quotable.
A different claim needs independent evidence. This includes dropping the word that
specifies the pairing. Alignment uses at most ``_MAX_TOKENS`` words and ``_BUDGET`` steps.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple, Protocol, TypeVar

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_tags as tags

_MAX_TOKENS = 48
_BUDGET = 20000
_WORD = "respectively"
# Equivalent markers: "respectively", "resp.", "correspondingly", "in that/this/the same
# order", each optionally in parentheses or brackets. Never inside a path or identifier.
# Only the bare word may stand anywhere; any other marker must follow the second list.
_PHRASE = (r"respectively|resp\.|correspondingly"
           r"|in\s+(?:that|this|the\s+same)\s+order(?!\s+(?:of|to|for|that)\b)")
_MARKER = re.compile(
    rf"(?<![\w/\\.`'-])(?:\(\s*(?:{_PHRASE})\s*\)|\[\s*(?:{_PHRASE})\s*\]|(?:{_PHRASE}))"
    r"(?![\w/\\`'-]|\.\w)", re.I)
_PIECE = re.compile(r"[^\s,;:!?]+|[,;:!?]")
_END = frozenset(".!?")
_STOPS = frozenset({";", ":", ".", "!", "?"})
_SEPARATORS = frozenset({",", "and"})
# Read past: articles and other light determiners ("the", "their") and a polite opener.
_LIGHT = slots._LIGHT | {"please", "kindly"}
# A list member never starts or ends on a preposition or quantifier ("the lamps on").
_EDGES = slots._PREPOSITIONS | slots._QUANTIFIERS


class _Token(NamedTuple):
    text: str  # casefolded surface
    key: str  # what the alignment compares: the stem of a word, else the surface
    start: int
    end: int


Span = tuple[int, int]


def _tokens(text: str) -> tuple[_Token, ...]:
    """Words and separators past light words; a closing period is its own token."""
    out: list[_Token] = []
    for m in _PIECE.finditer(text):
        word, start, end = m.group(), m.start(), m.end()
        while len(word) > 1 and word[-1] in _END:
            word, end = word[:-1], end - 1
        folded = lex.fold(word)
        if folded not in _LIGHT:
            key = folded if folded in _SEPARATORS or folded in _STOPS else lex.stem(folded)
            out.append(_Token(folded, key, start, end))
        if end < m.end():
            out.append(_Token(text[end:m.end()], text[end:m.end()], end, m.end()))
    return tuple(out)


def _marked(text: str) -> bool:
    return _MARKER.search(text) is not None


def _without_word(text: str) -> tuple[str, int | None] | None:
    """``text`` without its one ordering marker (and the commas around it), and where
    the second list must end (``None``: anywhere, for a bare "respectively"); else
    ``None``."""
    found = list(_MARKER.finditer(text))
    if len(found) != 1:
        return None
    lo, hi = found[0].start(), found[0].end()
    while lo and text[lo - 1].isspace():
        lo -= 1
    if not lo:
        return None
    if text[lo - 1] == ",":
        lo -= 1
        rest = text[hi:]
        if rest.lstrip().startswith(","):
            hi += len(rest) - len(rest.lstrip()) + 1
    bare = found[0].group().casefold() == _WORD
    return text[:lo] + text[hi:], None if bare else lo


def _members(toks: Sequence[_Token], a: int, b: int) -> list[Span] | None:
    """Members of the list ``toks[a:b]``: "X, Y and Z" (an Oxford comma allowed)."""
    out: list[Span] = []
    start = a
    joined = False
    for k in range(a, b + 1):
        word = toks[k].text if k < b else None
        if word is not None and word not in _SEPARATORS:
            if word in _STOPS:
                return None  # a clause or sentence break inside the list
            continue
        if joined and word is not None:
            return None  # a separator after the final "and"
        if k > start:
            out.append((start, k))
        elif not (word == "and" and k > a and toks[k - 1].text == ","):
            return None  # an empty member, except ", and"
        joined = joined or word == "and"
        start = k + 1
    if not joined or len(out) < 2 or any(
            toks[s].text in _EDGES or toks[e - 1].text in _EDGES for s, e in out):
        return None
    return out


class _Source(NamedTuple):
    text: str  # the normalized sentence without its marker
    toks: tuple[_Token, ...]
    ands: tuple[int, int]
    end: int | None  # the token the second list must end at, or ``None`` (anywhere)


@lru_cache(maxsize=1024)
def _source(sentence: str) -> _Source | None:
    cut = _without_word(lex.normalize(sentence))
    if cut is None:
        return None
    text, lo = cut
    toks = _tokens(text)
    ands = tuple(k for k, t in enumerate(toks) if t.text == "and")
    if len(toks) > _MAX_TOKENS or len(ands) != 2:
        return None
    end = None if lo is None else sum(t.start < lo for t in toks)
    if end is not None and end <= ands[1]:
        return None  # the phrase does not follow a second list
    return _Source(text, toks, (ands[0], ands[1]), end)


class _Lists(NamedTuple):
    bounds: tuple[int, int, int, int]  # first list toks[a1:b1], second toks[a2:b2]
    first: list[Span]
    second: list[Span]


class _Exhausted(Exception):
    """The alignment budget ran out: no reading."""


def _splits(src: _Source, mine: Sequence[str]) -> Iterator[_Lists]:
    """Every split of ``src`` into prefix, first list, middle, second list and rest whose
    prefix the statement keys ``mine`` repeat, with two lists of the same length. Raises
    :class:`_Exhausted` after ``_BUDGET`` steps."""
    keys = [t.key for t in src.toks]
    (k1, k2), n, m = src.ands, len(keys), len(mine)
    ends = range(k2 + 2, n + 1) if src.end is None else (src.end,)
    budget = _BUDGET
    for a1 in range(k1):
        if a1 >= m or (a1 and keys[a1 - 1] != mine[a1 - 1]):
            return
        for b1 in range(k1 + 2, k2):
            first = _members(src.toks, a1, b1)
            if first is None:
                continue
            for a2 in range(b1, k2):
                for b2 in ends:
                    budget -= 1
                    if budget < 0:
                        raise _Exhausted
                    second = _members(src.toks, a2, b2)
                    if second is not None and len(second) == len(first):
                        yield _Lists((a1, b1, a2, b2), first, second)


def _key(toks: Sequence[_Token], span: Span) -> tuple[str, ...]:
    return tuple(t.key for t in toks[span[0]:span[1]])


class _Reading(NamedTuple):
    src: _Source
    lists: _Lists
    pair: int  # the first-list member the statement names, or -1 (both lists repeated)
    crossed: bool  # the statement pairs the members otherwise

    def pair_text(self) -> str:
        """The sentence restricted to its ``pair``-th pair, in its own words."""
        toks, text = self.src.toks, self.src.text
        (a1, b1, a2, b2), i = self.lists.bounds, self.pair
        (s1, e1), (s2, e2) = self.lists.first[i], self.lists.second[i]
        return "".join((text[:toks[a1].start], text[toks[s1].start:toks[e1 - 1].end],
                        text[toks[b1 - 1].end:toks[a2].start],
                        text[toks[s2].start:toks[e2 - 1].end], text[toks[b2 - 1].end:]))


def _one_pair(src: _Source, mine: Sequence[str]) -> _Reading | None:
    """The statement keeps the frame and names one member of each list (the words after
    the second list may be left out)."""
    keys = [t.key for t in src.toks]
    m = len(mine)
    found: list[tuple[bool, int, _Lists]] = []
    for lists in _splits(src, mine):
        a1, b1, a2, b2 = lists.bounds
        for i, span in enumerate(lists.first):
            mid = a1 + span[1] - span[0]
            q = mid + a2 - b1
            if tuple(mine[a1:mid]) != _key(src.toks, span) or mine[mid:q] != keys[b1:a2]:
                continue
            for j, other in enumerate(lists.second):
                r = q + other[1] - other[0]
                if tuple(mine[q:r]) == _key(src.toks, other) and mine[r:] == keys[b2:b2 + m - r]:
                    found.append((i != j, i, lists))
    if not found:
        return None
    # A traded pair in any reading wins (an ambiguous pairing lends nothing); among
    # readings, the tightest lists.
    crossed = [row for row in found if row[0]]
    _c, i, lists = min(crossed or found, key=lambda row: (
        row[2].bounds[1] - row[2].bounds[0] + row[2].bounds[3] - row[2].bounds[2]))
    return _Reading(src, lists, i, bool(crossed))


def _order(toks: Sequence[_Token], span: Span, own: Sequence[_Token], members: Sequence[Span]
           ) -> list[int] | None:
    """Which cited member each member of the restated list ``own[span]`` is, or ``None``."""
    said = _members(own, *span)
    if said is None or len(said) != len(members):
        return None
    cited = [_key(toks, s) for s in members]
    out = [cited.index(_key(own, s)) if _key(own, s) in cited else -1 for s in said]
    return out if -1 not in out and len(set(out)) == len(out) else None


def _both_lists(src: _Source, own: tuple[_Token, ...]) -> _Reading | None:
    """The statement repeats both lists with "respectively" around the same frame."""
    mine = [t.key for t in own]
    keys = [t.key for t in src.toks]
    if mine == keys or len(mine) != len(keys):
        return None  # the sentence itself, or another frame
    kept: _Lists | None = None
    altered: _Lists | None = None
    for lists in _splits(src, mine):
        a1, b1, a2, b2 = lists.bounds
        if mine[b1:a2] != keys[b1:a2] or mine[b2:] != keys[b2:]:
            continue
        first = _order(src.toks, (a1, b1), own, lists.first)
        second = _order(src.toks, (a2, b2), own, lists.second)
        if first is not None and first == second:
            kept = kept or lists
        else:
            altered = altered or lists
    if kept is not None:
        return _Reading(src, kept, -1, False)
    return None if altered is None else _Reading(src, altered, -1, True)


def _read(statement: str, sentence: str) -> _Reading | None:
    src = _source(sentence)
    if src is None:
        return None
    own = lex.normalize(statement)
    try:
        if _marked(own):
            full = _without_word(own)
            return None if full is None else _both_lists(src, _tokens(full[0]))
        mine = [t.key for t in _tokens(own)]
        while mine and mine[-1] in _END:
            mine.pop()
        return _one_pair(src, mine)
    except _Exhausted:
        return None


def pair(statement: str, source: str) -> str | None:
    """The pair of ``source`` that ``statement`` must restate, or ``None`` (no reading).

    "Send Ana the minutes" against "Send Ana and Ravi the agenda and the minutes,
    respectively in src/orders.py." gives "Send Ana the agenda in src/orders.py.".
    """
    read = _read(statement, source)
    return None if read is None or read.pair < 0 else read.pair_text()


class _Cand(Protocol):
    """A cited sentence: a frozen dataclass with these fields (and others it keeps)."""

    @property
    def sentence(self) -> lex.Sentence: ...
    @property
    def lo(self) -> int: ...
    @property
    def hi(self) -> int: ...
    @property
    def paraphrase(self) -> bool: ...
    @property
    def item(self) -> int: ...


C = TypeVar("C", bound=_Cand)


def project(statement: str, cands: Sequence[C]) -> list[C] | None:
    """``cands`` with each whole "respectively" sentence the statement restates replaced
    by the one pair it must restate, and each one whose pairing it trades set aside;
    ``None`` when nothing changes.

    ``lo``/``hi`` are the cited range in ``sentence.text``; every other field of a
    candidate (its evidence item, retraction, leading tag) is kept.
    """
    if not any(_marked(c.sentence.text) for c in cands):
        return None
    out: list[C] = []
    changed = False
    own = lex.normalize(statement).rstrip(" .!?")
    k = 0
    while k < len(cands):
        cand = cands[k]
        k += 1
        # _units already removed the statement's bullet. Compare the same
        # words here, keeping the original offsets for the quotation check.
        original = cand.sentence.text
        text = tags.BULLET_RE.sub("", original)
        if not _marked(text) or own == text.rstrip(" .!?"):
            out.append(cand)
            continue
        whole = _whole(cand)
        rest = cands[k] if k < len(cands) else None
        if whole and rest is not None and own != rest.sentence.text.rstrip(" .!?"):
            joined = _rejoined(text, cand, rest)
            read = None if joined is None else _read(statement, joined)
            if read is not None:
                # The sentence splitter ended the sentence at "resp.": read it whole.
                k += 1
                changed = True
                if not read.crossed and read.pair >= 0:
                    sentence = lex.analyse(read.pair_text(), evidence=True)
                    out.append(replace(cand, sentence=sentence, lo=0, hi=len(sentence.text)))
                elif not read.crossed:
                    out.extend((cand, rest))
                continue
        read = _read(statement, text)
        if read is None or read.crossed:
            # A different word order can hide a swap ("The minutes go to Ana").
            # A shorter quote cannot remove the context that assigns those minutes.
            changed = True
            continue
        if whole and read.pair >= 0:
            sentence = lex.analyse(read.pair_text(), evidence=True)
            out.append(replace(cand, sentence=sentence, lo=0, hi=len(sentence.text)))
            changed = True
        else:
            out.append(cand)
    return out if changed else None


def _whole(cand: _Cand) -> bool:
    text = cand.sentence.text
    return cand.paraphrase or (cand.lo == 0 and cand.hi >= len(text.rstrip(" .!?")))


_CUT = re.compile(r"(?:^|[\s,(\[])resp\.$", re.I)


def _rejoined(text: str, cand: _Cand, rest: _Cand) -> str | None:
    """``text`` and the next candidate as one sentence, when the splitter cut it after
    "resp." and both pieces of one quotation are cited whole; else ``None``."""
    tail = rest.sentence.text
    if (rest.item != cand.item or rest.paraphrase != cand.paraphrase or not _whole(rest)
            or not _CUT.search(text)
            or not tail[:1].islower() or _marked(tail)):
        return None
    opened = text[-6:-5]
    close = {"(": ")", "[": "]"}.get(opened, "")
    return f"{text}{close} {tail}"
