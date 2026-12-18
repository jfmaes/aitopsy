"""Field assignments: a value stays with the label that states it (plan item 135).

A cited passage may name several labelled values: short fields ("Budget: $500. Spent:
$300", "Assignee: Ana; Reviewer: Ravi") or assignments joined across clauses ("The owner
is Ana and the reviewer is Ravi"). A statement that assigns a value to one of those
labels must take it from that label's own field, not from another field the cited
sentences give it to ("Budget: $300", "Ravi is the owner").

The reading is structural and bounded:

* a *colon field* is one to three plain words opening a clause (the sentence start, or
  after ``;``, ``,``, ``.``, a bracket, or a table or list separator: ``|``, tab, bullet,
  or a dash or slash between spaces) right before a ``:`` that is followed by space, or
  written compactly (``Owner:Elle``, never an ``a:b:c`` chain); a capitalised label of
  ordinary words ("Used", "In use") counts when it is no clause of its own; a two-cell
  plain-text table row (``| Owner | Rosa |``) is a field too. Separators inside a
  literal (URL, path, time, quotation) are never separators;
* an *assignment* is ``[the] label is value`` (or ``value is the label``) opening a
  clause, where a clause opens at the sentence start, after punctuation or after a
  coordinating word; a negated assignment is left to the polarity checks; a label
  qualified by ``for``, ``of`` or ``on`` ("the lead for support", "editor of the
  journal") keeps its qualifier in either order (plan item 143). A label qualified by a
  path ("owner of src/a.py", "primary host in src/hosts.py") is the plain role, with the
  path kept apart as ``Field.place`` (plan item 156);
* a role may be restated by its verb, closing its clause ("Leo owns src/a.py", "Ben
  drives in src/route.py"): :func:`moved_value` compares it with the cited role noun
  ("owner", "driver"); :func:`fields` does not list it.
* a statement's field counts only when its value is short (one to three words or
  literals, optionally followed by a place adjunct such as ``in src/orders.py``): a
  heading ("Summary: the parser rejects empty rows") assigns nothing;
* a cited field's value runs to the next field of its sentence, so a coordinated or
  longer value ("fast and reliable", "Ana Lopez") still covers a shortening of it;
* ``Field.start``/``Field.end`` bound the field's own text (label and value up to its
  separator) in the sentence, so callers can quote one field of a row.

A statement field is refused when some cited field has its label (the same label words,
so a qualified sibling such as "urgent chat alerts" or "primary host" never stands for
"chat alerts" or "host"), none of those fields covers its value, and the cited
sentences state that value elsewhere: the value was moved. When several cited fields
share the label, those at the statement's place (the path its label names, or the single
path of its sentence) are its own; a different place alone never drops them. A value the
evidence never states is left to the literal and name checks. Only quoted evidence is
read: an earlier validated claim (a Fold paraphrase) neither lends nor withdraws a
field. Nothing here widens a quotation or changes provenance: it only refuses.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

from aitopsy.policy import support_lex as lex

_LABEL_MAX = 3  # words of a field label
_VALUE_MAX = 3  # words or literals of a statement's field value
_FIELDS_MAX = 24  # fields read per sentence
# Clause and field separators: punctuation, plain-text table and list separators (``|``,
# tab, bullets) and a dash or slash standing between spaces. A separator inside a literal
# (URL, path, time, quotation) is never one.
_DASHES = "-" + chr(0x2013) + chr(0x2014) + "/"  # hyphen, en and em dash, slash
_EMPH = r"[*_]*"  # Markdown emphasis closing a label ("**Owner:** Kim")
_BREAK_RE = re.compile(rf"[;,()\[\]!?|\t•·]|[.:](?={_EMPH}(?:\s|$))|\s[{_DASHES}](?=\s)")
# ``Label: value`` or compact ``Label:Value``; a compact colon joins a word to a word,
# currency or digit and starts no further ``a:b:c`` chain.
_COLON_RE = re.compile(rf":(?={_EMPH}(?:\s|$))|(?<=[^\W\d_]):(?=[^\W_]|[$€£])(?![^\s:]*:)")
_QUALIFIERS = frozenset({"for", "of", "on"})  # "the lead for support is Ivy"
_PLACED = _QUALIFIERS | {"in"}  # "the primary host in src/hosts.py is ..." (plan item 156)
_ACT_PREPS = frozenset({"in", "on", "for", "at"})  # "Ben drives in src/route.py"
_PIPE = "|"
_GAP_RE = re.compile(r"[\s*_#>`\"'•-]*")  # what may stand between a clause start and a label
_ARTICLES = frozenset({"the", "a", "an"})
_COPULA = frozenset({"is", "are", "was", "were"})
_JOINS = frozenset({"and", "but", "or", "while", "whereas", "then", "so", "plus"})


class _Atom(NamedTuple):
    start: int
    end: int
    word: str  # casefolded surface
    stem: str
    lit: lex.Literal | None
    stop: bool
    negated: bool


class Field(NamedTuple):
    label: frozenset[str]  # stems of the label words
    label_text: str
    start: int  # where the field opens (its label, or its value when stated first)
    value: tuple[_Atom, ...]  # the short value (statement side)
    segment: tuple[_Atom, ...]  # every atom up to the next field (evidence side)
    strict: bool  # a short assignment, not a heading
    end: int = -1  # where the field's own text ends: ``text[start:end]`` quotes it
    place: str = ""  # the path key a label names ("owner of src/a.py"), kept off the label


def _atoms(sent: lex.Sentence) -> tuple[_Atom, ...]:
    out = [_Atom(t.start, t.end, t.text, t.stem, None, t.text in lex.STOPWORDS, neg)
           for t, neg in zip(sent.tokens, sent.negated, strict=True)]
    out += [_Atom(lit.start, lit.end, lit.surface.casefold(), lit.key, lit, False, neg)
            for lit, neg in zip(sent.literals, sent.literal_negated, strict=True)]
    return tuple(sorted(out, key=lambda a: (a.start, a.end)))


def _breaks(sent: lex.Sentence) -> list[int]:
    """Separator positions (the separator's last character) outside every literal."""
    spans = [(lit.start, lit.end) for lit in sent.literals]
    return [m.end() - 1 for m in _BREAK_RE.finditer(sent.text)
            if not any(lo < m.end() and m.start() < hi for lo, hi in spans)]


def _broken(breaks: Sequence[int], lo: int, hi: int) -> bool:
    return any(lo <= b < hi for b in breaks)


def _opens_clause(sent: lex.Sentence, atoms: Sequence[_Atom], idx: int,
                  breaks: Sequence[int]) -> bool:
    """``atoms[idx]`` starts a clause: sentence start, punctuation or a coordinating word."""
    if idx == 0:
        return bool(_GAP_RE.fullmatch(sent.text[:atoms[0].start]))
    prev = atoms[idx - 1]
    if _broken(breaks, prev.end, atoms[idx].start):
        return True
    return prev.lit is None and prev.word in _JOINS


def _plain(atoms: Sequence[_Atom]) -> bool:
    return bool(atoms) and all(a.lit is None and not a.stop for a in atoms)


def _label(label: Sequence[_Atom]) -> bool:
    """Explicit field syntax names a label of any case: plain or ordinary words ("Used",
    "in use", "A", "Gate B") that are no clause of their own (no verb "is", join word or
    negation)."""
    if not label or len(label) > _LABEL_MAX:
        return False
    return not any(a.lit is not None or a.negated or a.word in _COPULA or a.word in _JOINS
                   for a in label)


def _table_label(sent: lex.Sentence, atoms: Sequence[_Atom],
                 breaks: Sequence[int]) -> tuple[tuple[_Atom, ...], int] | None:
    """``| Label | value |``: a two-cell plain-text table row (label cell, value cell)."""
    pipes = [b for b in breaks if sent.text[b] == _PIPE]
    if not pipes:
        return None
    cuts = [-1, *pipes, len(sent.text)]
    cells = [(lo + 1, hi) for lo, hi in pairwise(cuts) if sent.text[lo + 1:hi].strip()]
    if len(cells) != 2 or ":" in sent.text[cells[0][0]:cells[0][1]]:
        return None
    if sent.text[:cells[0][0]].strip(" |") or sent.text[cells[1][1]:].strip(" |."):
        return None
    label = tuple(a for a in atoms if cells[0][0] <= a.start and a.end <= cells[0][1])
    if not label or any(sent.text[a.end:b.start].strip() for a, b in pairwise(label)):
        return None
    if sent.text[cells[0][0]:cells[0][1]].strip() != _text(sent, label):
        return None
    title = _qualified(label)
    return (title or label, cells[1][0]) if title or _label(label) else None


def _qualified(label: Sequence[_Atom]) -> tuple[_Atom, ...]:
    """Use one key for 'editor of the journal' and 'editor of journal'.

    A title and its object share the plain label's word budget. Only the linking
    preposition and an optional article are extra. The original offsets still
    include the article. Keep item numbers and ordinals with their noun.
    """
    if not 3 <= len(label) <= _LABEL_MAX + 2:
        return ()
    k = next((i for i, a in enumerate(label) if a.word in _QUALIFIERS), None)
    if k is None or not _plain(label[:k]) or label[k].lit or label[k].negated:
        return ()
    start = k + 1
    if start < len(label) and label[start].word in _ARTICLES:
        start += 1
    tail = label[start:]
    if k + len(tail) > _LABEL_MAX or not any(a.lit is None for a in tail):
        return ()
    if any(a.stop or a.negated or (a.lit and a.lit.kind not in {"ordinal", "number"})
           for a in tail):
        return ()
    return (*label[:k + 1], *tail)


def _placed(label: Sequence[_Atom]) -> tuple[tuple[_Atom, ...], str] | None:
    """``role (of|for|on|in) [the] PATH``: the role words and the path key apart.

    "Owner of src/report.py" and "primary host in src/hosts.py" name the role "owner" or
    "primary host" at one location: the role is compared as the plain label, and the
    location is kept beside it to tell two files with the same label apart."""
    k = next((i for i, a in enumerate(label) if a.lit is None and a.word in _PLACED), None)
    if k is None or not 1 <= k <= _LABEL_MAX or not _plain(label[:k]) or label[k].negated:
        return None
    tail = list(label[k + 1:])
    if tail and tail[0].lit is None and tail[0].word in _ARTICLES:
        tail.pop(0)
    if len(tail) != 1 or tail[0].lit is None or tail[0].lit.kind != "path" or tail[0].negated:
        return None
    return tuple(label[:k]), tail[0].lit.key


def _titled(label: Sequence[_Atom]) -> tuple[tuple[_Atom, ...], str]:
    """A qualified title, or a role at a path with its path key; ``((), "")`` if neither."""
    title = _qualified(label)
    if title:
        return title, ""
    placed = _placed(label)
    return placed if placed else ((), "")


def _qualified_left(atoms: Sequence[_Atom], start: int, end: int, breaks: Sequence[int]
                    ) -> tuple[int, tuple[_Atom, ...], str] | None:
    """Read back past a qualifier before 'is' to the start of its title."""
    k = start
    if k and atoms[k - 1].word in _ARTICLES:
        k -= 1
    if k < 2 or atoms[k - 1].word not in _PLACED:
        return None
    k -= 1
    while k and not atoms[k - 1].stop and end - k < _LABEL_MAX + 2:
        if _broken(breaks, atoms[k - 1].end, atoms[k].start):
            break
        k -= 1
    if _broken(breaks, atoms[k].end, atoms[start].start):
        return None
    title, place = _titled(atoms[k:end])
    return (k, title, place) if title else None


def _qualified_right(atoms: Sequence[_Atom], head: int, breaks: Sequence[int]
                     ) -> tuple[tuple[_Atom, ...], str]:
    """Read a qualifier after the title in 'Ana is the editor of the journal'."""
    if head >= len(atoms) or atoms[head].word not in _PLACED:
        return (), ""
    end = head + 1
    if end < len(atoms) and atoms[end].word in _ARTICLES:
        end += 1
    while end < len(atoms) and end <= _LABEL_MAX + 2 and not atoms[end].stop:
        if _broken(breaks, atoms[end - 1].end, atoms[end].start):
            break
        end += 1
    if _broken(breaks, atoms[head - 1].end, atoms[end - 1].end):
        return (), ""
    return _titled(atoms[:end])


def _value(seg: Sequence[_Atom]) -> tuple[tuple[_Atom, ...], bool]:
    """The leading value of a segment and whether it is a short assignment."""
    seg = list(seg)
    while seg and seg[0].lit is None and seg[0].word in _ARTICLES:
        seg.pop(0)
    core: list[_Atom] = []
    for atom in seg:
        if atom.stop:
            break
        core.append(atom)
    rest = seg[len(core):]
    strict = (0 < len(core) <= _VALUE_MAX
              and all(a.stop or (a.lit is not None and a.lit.kind in lex.ANCHOR_KINDS)
                      for a in rest))
    return tuple(core[:_VALUE_MAX + 1]), strict


def _text(sent: lex.Sentence, atoms: Sequence[_Atom]) -> str:
    return sent.text[atoms[0].start:atoms[-1].end] if atoms else ""


@lru_cache(maxsize=4096)
def fields(sent: lex.Sentence) -> tuple[Field, ...]:
    """Colon fields and assignments of one analysed sentence, in order."""
    atoms = _atoms(sent)
    breaks = _breaks(sent)
    spans = [(lit.start, lit.end) for lit in sent.literals]
    # (start, label atoms, value start, value atoms stated first or None, place key)
    raw: list[tuple[int, tuple[_Atom, ...], int, tuple[_Atom, ...] | None, str]] = []
    for m in _COLON_RE.finditer(sent.text):
        colon = m.start()
        if len(raw) >= _FIELDS_MAX:
            break
        if any(lo <= colon < hi for lo, hi in spans):
            continue
        prev = max((b for b in breaks if b < colon), default=-1)
        span = [a for a in atoms if prev < a.start and a.end <= colon]
        if not span or not _GAP_RE.fullmatch(sent.text[prev + 1:span[0].start]):
            continue
        if any(sent.text[a.end:b.start].strip() for a, b in pairwise(span)):
            continue
        if sent.text[span[-1].end:colon].strip(" \t*_"):
            continue
        # A leading article goes ("The owner:"); a lone letter is the label ("A: $20").
        article = len(span) > 1 and span[0].lit is None and span[0].word in _ARTICLES
        label = span[1:] if article else span
        title, place = _titled(label)
        if title or _label(label):
            raw.append((span[0].start, title or tuple(label), colon + 1, None, place))
    if not raw:
        row = _table_label(sent, atoms, breaks)
        if row is not None:
            raw.append((row[0][0].start, row[0], row[1], None, ""))
    for i, atom in enumerate(atoms):
        if len(raw) >= 2 * _FIELDS_MAX:
            break
        if atom.lit is not None or atom.word not in _COPULA or atom.negated:
            continue
        j = i
        while j > 0 and i - j <= _LABEL_MAX and not atoms[j - 1].stop and not _broken(
                breaks, atoms[j - 1].end, atoms[j].start):
            j -= 1
        left = atoms[j:i]
        if not left or len(left) > _LABEL_MAX:
            continue
        qualified = _qualified_left(atoms, j, i, breaks)
        place = ""
        if qualified:
            j, left, place = qualified
        article = (j > 0 and atoms[j - 1].lit is None and atoms[j - 1].word in _ARTICLES
                   and not _broken(breaks, atoms[j - 1].end, atoms[j].start))
        first = j - 1 if article else j
        if not _opens_clause(sent, atoms, first, breaks):
            continue
        right = atoms[i + 1:]
        if (not qualified and not article and right and right[0].lit is None
                and right[0].word in _ARTICLES):
            named: list[_Atom] = []
            for a in right[1:]:
                if a.stop or _broken(breaks, (named[-1] if named else right[0]).end, a.start):
                    break
                named.append(a)
            if 0 < len(named) <= _LABEL_MAX and _plain(named):
                title, at = _qualified_right(right[1:_LABEL_MAX + 5], len(named), breaks)
                raw.append((atoms[first].start, title or tuple(named), atom.end, left, at))
                continue
        if qualified or _plain(left):
            raw.append((atoms[first].start, left, atom.end, None, place))
    raw.sort(key=lambda r: r[0])
    out: list[Field] = []
    for k, (start, label, value_at, stated, place) in enumerate(raw[:_FIELDS_MAX]):
        end = next((r[0] for r in raw[k + 1:] if r[0] >= value_at), len(sent.text))
        if stated is not None:
            value, strict = _value(stated)
            segment = stated
            own = [*stated, *label]
        else:
            segment = tuple(a for a in atoms if value_at <= a.start and a.end <= end)
            cut = min((b for b in breaks if b >= value_at), default=len(sent.text))
            own = [a for a in segment if a.end <= cut]
            value, strict = _value(own)
        if not value or any(a.negated for a in value):
            continue  # a negated assignment is the polarity checks' to compare
        out.append(Field(frozenset(a.stem for a in label), _text(sent, label), start,
                         value, segment, strict, max(a.end for a in own), place))
    return tuple(out)


def _agents(word: str) -> frozenset[str]:
    """Role nouns of a third-person verb: "owns" -> "owner", "reviews" -> "reviewer",
    "drives" -> "driver", "navigates" -> "navigator", "tests" -> "tester"."""
    if len(word) < 4 or not word.endswith("s") or word.endswith("ss"):
        return frozenset()
    bases = {word[:-1]} | ({word[:-2]} if word.endswith("es") else set())
    out = set()
    for b in bases:
        out |= {b + "r", b + "er", b + "or"}
        if b.endswith("e"):
            out.add(b[:-1] + "or")
    return frozenset(out)


@lru_cache(maxsize=4096)
def _acts(sent: lex.Sentence) -> tuple[tuple[str, tuple[_Atom, ...], str], ...]:
    """``Name verbs [in|on|for|at] [PATH]`` closing its clause: ``(verb, value, place)``.

    "Leo Park owns src/report.py" and "Ben drives in src/route.py" restate a role by its
    verb; the verb's role noun ("owner", "driver") is matched against cited labels by
    :func:`moved_value` only. Nothing else follows the verb, so "Ben plans the stops" or
    "Rita reviews src/a.py and the tests" assigns no role here."""
    atoms = _atoms(sent)
    breaks = _breaks(sent)
    out: list[tuple[str, tuple[_Atom, ...], str]] = []
    for i, verb in enumerate(atoms):
        if len(out) >= _FIELDS_MAX:
            break
        if verb.lit is not None or verb.stop or verb.negated or not _agents(verb.word):
            continue
        j = i
        while j > 0 and i - j < _LABEL_MAX and not atoms[j - 1].stop and not _broken(
                breaks, atoms[j - 1].end, atoms[j].start):
            j -= 1
        value = atoms[j:i]
        if not value or any(a.negated or (a.lit is None and a.word in _COPULA) for a in value):
            continue
        if j and not atoms[j - 1].stop and not _broken(breaks, atoms[j - 1].end, atoms[j].start):
            continue  # a longer subject than a value
        if not _opens_clause(sent, atoms, j, breaks):
            continue
        k = i + 1
        if k < len(atoms) and atoms[k].lit is None and atoms[k].word in _ACT_PREPS:
            k += 1
        place = ""
        if (k < len(atoms) and atoms[k].lit is not None and atoms[k].lit.kind == "path"
                and not _broken(breaks, atoms[k - 1].end, atoms[k].start)):
            place = atoms[k].lit.key
            k += 1
        elif k != i + 1:
            continue  # a preposition without a place
        if (k < len(atoms) and not _broken(breaks, atoms[k - 1].end, atoms[k].start)
                and (atoms[k].lit is not None or atoms[k].word not in _JOINS)):
            continue  # the clause goes on: an object or adjunct this reading does not know
        out.append((verb.word, tuple(value), place))
    return tuple(out)


def _same(mine: _Atom, theirs: _Atom) -> bool:
    if mine.lit is not None and theirs.lit is not None:
        return lex.literal_matches(mine.lit, theirs.lit)
    if mine.lit is None and theirs.lit is None:
        return mine.word == theirs.word or mine.stem == theirs.stem
    return mine.word == theirs.word


def _covered(value: Sequence[_Atom], pool: Sequence[_Atom]) -> bool:
    return all(any(_same(v, p) for p in pool) for v in value)


def moved_value(unit: lex.Sentence, cited: Iterable[lex.Sentence]) -> tuple[str, str] | None:
    """``(label, value)`` of a statement field whose value the cited fields give another
    label, else ``None`` (see module docstring). ``cited`` are quoted sentences only."""
    mine = [f for f in fields(unit) if f.strict]
    acts = _acts(unit)
    if not mine and not acts:
        return None
    sents = list(dict.fromkeys(cited))
    theirs = [(g, _where(sent, g)) for sent in sents for g in fields(sent)]
    readings = [(field.label_text, field.value, _where(unit, field),
                 [(g, at) for g, at in theirs if field.label == g.label]) for field in mine]
    for verb, value, place in acts:
        roles = _agents(verb)
        same = [(g, at) for g, at in theirs
                if len(g.label) == 1 and g.label_text.casefold() in roles]
        if same:
            readings.append((same[0][0].label_text, value, place or _where(unit, None), same))
    for label, value, place, same in readings:
        # Several records with the label: the one at the statement's place, if any, is
        # its own; a different place alone never removes the label's own record.
        near = [(g, at) for g, at in same if not place or not at or at == place]
        same = near or same
        if not same or any(_covered(value, g.segment) for g, _ in same):
            continue
        if any(_covered(value, _atoms(sent)) for sent in sents):
            return label, _text(unit, value)
    return None


def _where(sent: lex.Sentence, field: Field | None) -> str:
    """The place of a field: the path its label names, else the one path its sentence
    names (a location attached once to a whole list), else ``""``."""
    if field is not None and field.place:
        return field.place
    paths = {lit.key for lit in sent.literals if lit.kind == "path"}
    return next(iter(paths)) if len(paths) == 1 else ""


__all__ = ["Field", "fields", "moved_value"]
