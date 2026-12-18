"""Support for explanations attached to a statement.

The shared statement check compares a statement with its cited text as a whole: once
the main clause is supported, a few more words still reach the coverage ratio. An
explanation attached to that clause is a separate assertion, so its words are read on
their own here:

* a cause, a purpose or an attribution after or before the main clause ("because ...",
  "since ...", "due to ...", "so that ...", "in order to ...", "to avoid a ...", "to
  prevent fraud", "for compliance reasons", "on behalf of ..."), up to the next hard
  break (or the comma that closes a leading one);
* a description of a participant between commas ("Mira, a former auditor, ...", "Tara,
  our chief accountant, ...") or in a relative clause ("Mira, who once ran a bakery");
* a second coordinated action with its own verb ("... and hired a pilot", "... and
  rotate the keys").

A named place ("in Lisbon") belongs to the relation that states it: a cited birthplace,
residence or place of study never says where a second relation of the same report
happens ("Sol was born in Lisbon and works on ..." for "Sol works in Lisbon ..."). A
place the report gives several verbs ("lives and works in Berlin"), or states again for
the same relation, keeps its support (:func:`_moved_place`).

Every content word of such a span that the main clause does not already say must be
said by the cited sentences (in any form :class:`support_slots.Vocabulary` accepts: a
word family, an irregular form, a compound). Only genuine quote sentences are given, so
an earlier generated claim never supplies a reason. A reason the cited text states in
another form ("X, so do Y"), in a separate sentence, or shortened, keeps its support;
time information and literals are left to their own checks. Work is linear in the
tokens of the statement and its cited sentences.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support_predicates import predicates

# Markers that open a cause or a purpose, read as whole words.
_CAUSE_RE = re.compile(
    r"\b(?:because(?:\s+of)?|since|due\s+to|owing\s+to|thanks\s+to|so\s+that|"
    r"in\s+order\s+(?:to|that)|so\s+as\s+to|given\s+that|as\s+a\s+result\s+of|"
    r"on\s+account\s+of|on\s+behalf\s+of|at\s+the\s+request\s+of|in\s+response\s+to|"
    r"in\s+light\s+of|in\s+view\s+of|for\s+fear\s+of|as\s+[a-z]+(?:ed|en)\s+by)\b", re.I)
# "for compliance reasons", "for the sake of the audit".
_MOTIVE_RE = re.compile(
    r"\bfor\s+(?:the\s+sake\s+of\b|(?:[^\W\d_][\w-]*\s+){1,3}(?:reasons?|purposes?|sake)\b)",
    re.I)
# A description between commas: an appositive ("Kenji, a former pilot,", "Tara, our
# chief accountant,") or a relative clause about a person ("Mira, who once ran a bakery,").
_ASIDE_RE = re.compile(
    r",\s+(?=(?:a|an|who|whom|whose|our|my|your|their|his|her)\s|[a-z]+ing\s)", re.I)
# Relations that run to the next hard break: a relative clause about a person without
# commas ("Sol who was born in Lisbon works ...") and a copular role or category ("Sol
# is a surgeon working ...").
_RELATION_RE = re.compile(
    r"(?<=\w)\s+(?=(?:who|whom|whose)\s)|"
    r"\b(?:is|was|are|were|became|becomes|remains|remained)\s+(?=(?:a|an)\s)", re.I)
# A word between the subject and its verb, closed by a second comma: "Lee, born in
# Paris, works ..."; the subject is one to three words that open the statement.
_SUBJECT_ASIDE_WORDS = 3
_HARD_BREAK = re.compile(r"[;:!?]|\.(?:\s|$)|\s-\s")
# A noun phrase opens with one of these: after "and" + a word they make the word a verb
# with its own object ("and rotate the keys").
_DETERMINERS = frozenset(re.findall(r"\S+", """
a an the this that these those its their our your his her any all every each some no
"""))
# After "to" + a word, these make the word the verb of a purpose with its own object
# ("to avoid a lost receipt", "to comply with the contract"); so does a bare noun
# ("to prevent fraud", "to reduce costs").
_OBJECT_OPENERS = _DETERMINERS | {"with", "from", "for", "of"}
_JOINS = frozenset({"and", "but"})
# Time and value literals inside a "since" span mark a point in time, not a cause.
_TIME_KINDS = frozenset({"date", "time", "number", "version", "quantity"})
_MAX_SPANS = 8  # spans read from one statement; each reader stops once it has them

Span = tuple[int, int, int, str]  # (marker start, marker end, span end, marker)


class _Text(NamedTuple):
    """One statement with its hard breaks, commas and predicates located once."""

    sent: lex.Sentence
    breaks: tuple[int, ...]
    commas: tuple[int, ...]
    lead: int  # offset of the first character that opens the statement
    verbs: tuple[int, ...]  # token positions of the predicate reader's verbs
    recipients: frozenset[int]  # offsets where a "to" recipient of a predicate opens

    @classmethod
    def of(cls, sent: lex.Sentence) -> _Text:
        text = sent.text
        opened = len(text) - len(text.lstrip(" \"'*-([`"))
        preds = predicates(sent)
        return cls(sent, tuple(m.start() for m in _HARD_BREAK.finditer(text)),
                   tuple(i for i, ch in enumerate(text) if ch == ","), opened,
                   tuple(sorted(p.verb.index for p in preds if p.verb.kind == "word")),
                   frozenset(p.recipient[0].start for p in preds
                             if p.recipient and p.shape == "to"))

    def end(self, start: int) -> int:
        """The next hard break at or after ``start`` (or the end of the text)."""
        k = bisect_left(self.breaks, start)
        return self.breaks[k] if k < len(self.breaks) else len(self.sent.text)

    def comma(self, start: int, end: int) -> int | None:
        k = bisect_left(self.commas, start)
        return self.commas[k] if k < len(self.commas) and self.commas[k] < end else None

    def close(self, start: int, after: int) -> int:
        """Where a span opened at ``start`` ends: the next hard break, or for a span that
        opens the statement ("Because X, do Y", "To X, do Y") the comma that closes it."""
        end = self.end(after)
        if start == self.lead:
            comma = self.comma(after, end)
            return end if comma is None else comma
        return end

    def adjacent(self, left: lex.Token, right: lex.Token) -> bool:
        """Nothing but space between two words: no punctuation and no masked value."""
        return not self.sent.text[left.end:right.start].strip()


def _causes(read: _Text) -> list[Span]:
    """Causes, purposes and attributions, at most :data:`_MAX_SPANS` of each form."""
    sent, text = read.sent, read.sent.text
    timed = sorted(lit.start for lit in sent.literals if lit.kind in _TIME_KINDS)
    out: list[Span] = []
    for m in _CAUSE_RE.finditer(text):
        if len(out) >= _MAX_SPANS:
            break
        end = read.close(m.start(), m.end())
        marker = " ".join(m.group().casefold().split())
        k = bisect_left(timed, m.end())
        if marker == "since" and k < len(timed) and timed[k] < end:
            continue
        out.append((m.start(), m.end(), end, marker))
    motives: list[Span] = []
    for m in _MOTIVE_RE.finditer(text):
        if len(motives) >= _MAX_SPANS:
            break
        first = len(m.group().split()[0])
        motives.append((m.start(), m.start() + first, read.close(m.start(), m.end()), "for"))
    covered = [(lit.start, lit.end) for lit in sent.literals]
    toks = sent.tokens
    purposes: list[Span] = []
    for i in range(len(toks) - 2):
        if len(purposes) >= _MAX_SPANS:
            break
        tok, verb, after = toks[i], toks[i + 1], toks[i + 2]
        # "to" + a verb with its own object or a bare noun, after the main clause began
        # or opening the statement. The verb may be a function word of its own ("to
        # avoid"). The three words are adjacent: a masked value between them ("to 5
        # files") makes "to" a limit or a destination, not a purpose; so does a word the
        # predicate reader reads as the recipient ("serve the banner to internal testers").
        if (tok.text != "to" or (i < 2 and tok.start != read.lead)
                or verb.text in lex.STOPWORDS or verb.start in read.recipients
                or (after.text not in _OBJECT_OPENERS and after.text in lex.STOPWORDS)
                or not read.adjacent(tok, verb) or not read.adjacent(verb, after)):
            continue
        k = bisect_left(covered, (verb.start + 1,)) - 1
        if k >= 0 and covered[k][0] <= verb.start < covered[k][1]:
            continue  # the word is part of a literal (a path or a flag)
        purposes.append((tok.start, tok.end, read.close(tok.start, tok.end), "to"))
    return out + motives + purposes


def _asides(read: _Text) -> list[Span]:
    """A description between commas, at most :data:`_MAX_SPANS`."""
    out: list[Span] = []
    for m in _ASIDE_RE.finditer(read.sent.text):
        if len(out) >= _MAX_SPANS:
            break
        end = read.end(m.end())
        close = read.comma(m.end(), end)
        out.append((m.start(), m.start() + 1, end if close is None else close, ","))
    related: list[Span] = []
    for m in _RELATION_RE.finditer(read.sent.text):
        if len(related) >= _MAX_SPANS:
            break
        related.append((m.start(), m.end(), read.end(m.end()), m.group().strip().casefold()))
    out += related
    # The subject's aside: the first comma after a short subject of content words that
    # opens the statement, up to a second comma before the next hard break.
    toks, text = read.sent.tokens, read.sent.text
    first = read.comma(read.lead, read.end(read.lead))
    if first is not None:
        head = [t for t in toks if t.end <= first]
        close = read.comma(first + 1, read.end(first))
        if (close is not None and 0 < len(head) <= _SUBJECT_ASIDE_WORDS
                and all(t.content for t in head) and not text[read.lead:first].count("/")):
            out.append((first, first + 1, close, ","))
    return out


def _joined(read: _Text) -> list[Span]:
    """A second action after "and"/"but" that has its own verb, at most :data:`_MAX_SPANS`.

    The verb is one the predicate reader finds, or any word between the join and a
    determiner that opens its object ("and rotate the keys"), so an unfamiliar verb
    still opens an action of its own. A capitalised word is a name, never that verb
    ("send Ravi and Ana the minutes").
    """
    sent, toks = read.sent, read.sent.tokens
    out: list[Span] = []
    for prev, verb in pairwise(read.verbs):
        if len(out) >= _MAX_SPANS:
            break
        for k in range(verb - 1, prev, -1):
            tok = toks[k]
            if tok.text in _JOINS:
                out.append((tok.start, tok.end, read.end(tok.end), tok.text))
                break
    framed: list[Span] = []
    for k in range(1, len(toks) - 2):
        if len(framed) >= _MAX_SPANS:
            break
        tok, verb, opener = toks[k], toks[k + 1], toks[k + 2]
        if (tok.text in _JOINS and verb.text not in lex.STOPWORDS
                and opener.text in _DETERMINERS and not sent.text[verb.start].isupper()
                and read.adjacent(tok, verb) and read.adjacent(verb, opener)):
            framed.append((tok.start, tok.end, read.end(tok.end), tok.text))
    return out + framed + _conjuncts(read)


def _conjuncts(read: _Text) -> list[Span]:
    """Both sides of a clause joined by "and"/"but", at most :data:`_MAX_SPANS`.

    Each side is a relation of its own: a cited place, role or file in one never
    supports the other ("Sol was born in Lisbon and works on ..."). The leading side
    runs from the start of its clause (the statement or the last hard break) to the
    join, the trailing side from the join to the next hard break. A join before a
    determiner or a capitalised name joins noun phrases ("Ravi and Ana", "the minutes
    and the agenda"), not clauses. An instruction asserts nothing about a person, a
    change or an outcome: its leading command keeps the shared check's reading of a
    restated verb ("Send the header and ..." for "Call the API with -H ... and ..."),
    while a command appended after the join is still read here.
    """
    toks, text = read.sent.tokens, read.sent.text
    out: list[Span] = []
    opened: set[int] = set()
    for k in range(1, len(toks) - 1):
        if len(out) >= _MAX_SPANS:
            break
        tok, nxt = toks[k], toks[k + 1]
        if (tok.text not in _JOINS or not read.adjacent(tok, nxt)
                or nxt.text in _DETERMINERS or text[nxt.start].isupper()):
            continue
        b = bisect_left(read.breaks, tok.start) - 1
        lo = max(read.lead, read.breaks[b] + 1) if b >= 0 else read.lead
        if lo not in opened and not read.sent.directive:
            opened.add(lo)
            out.append((lo, lo, tok.start, tok.text))
        out.append((tok.start, tok.end, read.end(tok.end), tok.text))
    return out


# A named place after one of these words ("in Lisbon", "at Cork", "from Porto").
_PLACE_HEADS = frozenset({"in", "at", "near", "from"})
# "after living in Dublin": a subordinate gerund is a relation of its own.
_GERUND_LEADS = frozenset({"after", "before", "while", "when", "since", "until", "by"})


def _named(text: str, tok: lex.Token) -> bool:
    return tok.content and text[tok.start].isupper()


def _subject_end(read: _Text, lo: int, hi: int) -> int:
    """Token index after the subject that opens tokens ``lo:hi`` (``lo`` if none): a
    determiner and its noun ("The team") or a run of names ("Rita", "Rita Silva")."""
    toks, text = read.sent.tokens, read.sent.text
    if lo < hi and toks[lo].text in _DETERMINERS:
        return min(lo + 2, hi)
    k = lo
    while k < hi and _named(text, toks[k]):
        k += 1
    return k


def _segments(read: _Text) -> list[tuple[int, int]]:
    """Token ranges of the relations of a sentence, in order.

    A relation ends at a hard break, a comma, a clause joined by "and"/"but" (as
    :func:`_conjuncts` reads it) or a gerund after a subordinator ("after living in
    ..."). Verbs that share one complement ("Rita lives and works in Berlin": a subject
    and a single word before the join) stay one relation, so the place is said of both.
    Linear in the tokens.
    """
    toks, text = read.sent.tokens, read.sent.text
    cuts = sorted({*read.breaks, *read.commas})
    lits = sorted(lit.start for lit in read.sent.literals)
    out: list[tuple[int, int]] = []
    start, c = 0, 0
    for k, tok in enumerate(toks):
        cut = False
        while c < len(cuts) and cuts[c] < tok.start:
            cut = cut or (k > 0 and cuts[c] >= toks[k - 1].end)
            c += 1
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if (not cut and k > start and nxt is not None and read.adjacent(tok, nxt)
                and tok.text in _JOINS and nxt.text not in _DETERMINERS
                and not text[nxt.start].isupper()):
            subject = _subject_end(read, start, k)
            rest = [t for t in toks[subject:k] if t.content]
            literal = bisect_left(lits, toks[start].start) < bisect_left(lits, tok.start)
            cut = subject == start or literal or rest != [toks[k - 1]]
        if (not cut and k > start and nxt is not None and tok.text in _GERUND_LEADS
                and nxt.text.endswith("ing") and read.adjacent(tok, nxt)):
            cut = True
        if cut and k > start:
            out.append((start, k))
            start = k
    if start < len(toks):
        out.append((start, len(toks)))
    return out


def _scopes(read: _Text) -> list[tuple[int, int]]:
    """The relation of each token: its segment, or for a segment of names alone ("In
    Lisbon, Sol works ..."), that segment with its neighbours."""
    segs = _segments(read)
    toks, text = read.sent.tokens, read.sent.text
    out: list[tuple[int, int]] = []
    for i, (lo, hi) in enumerate(segs):
        scope = (lo, hi)
        if all(_named(text, t) for t in toks[lo:hi] if t.content):
            scope = (segs[i - 1][0] if i else lo, segs[i + 1][1] if i + 1 < len(segs) else hi)
        out += [scope] * (hi - lo)
    return out


def _moved_place(unit: lex.Sentence, cited_sentences: Sequence[lex.Sentence]
                 ) -> tuple[str, str] | None:
    """``(preposition, word)`` when the statement binds a cited place to a word that the
    cited text says only in relations that never name that place ("Sol was born in Lisbon
    and works on ..." for "Sol works in Lisbon ..."), else None.

    Names and the noun after a leading determiner are the participants, not the relation,
    and are left to the shared check; so are places and words the cited text never says.
    At most :data:`_MAX_SPANS` places are read; work is linear in the tokens per place.
    """
    read = _Text.of(unit)
    toks, text = unit.tokens, unit.text
    places: list[tuple[int, int]] = []  # (preposition index, name index)
    for k in range(len(toks) - 1):
        if len(places) >= _MAX_SPANS:
            break
        if (toks[k].text in _PLACE_HEADS and _named(text, toks[k + 1])
                and read.adjacent(toks[k], toks[k + 1])):
            places.append((k, k + 1))
    if not places:
        return None
    cited_reads = [_Text.of(s) for s in cited_sentences]
    cited_scopes = [(r, _scopes(r)) for r in cited_reads]
    said = {f for r in cited_reads for t in r.sent.tokens if t.content for f in slots.forms(t)}
    scopes = _scopes(read)
    for prep, name in places:
        place = toks[name].stem
        held: set[str] = set()
        found = False
        for r, segs in cited_scopes:
            ctoks, ctext = r.sent.tokens, r.sent.text
            seen: set[tuple[int, int]] = set()
            for scope, tok in zip(segs, ctoks, strict=True):
                if tok.stem == place and _named(ctext, tok) and scope not in seen:
                    found = True
                    seen.add(scope)
                    held.update(f for t in ctoks[scope[0]:scope[1]] if t.content
                                for f in slots.forms(t))
        if not found:
            continue
        lo, hi = scopes[name]
        for k in range(lo, hi):
            tok = toks[k]
            if (not tok.content or k == name or _named(text, tok)
                    or (k == lo + 1 and toks[lo].text in _DETERMINERS)):
                continue
            forms = slots.forms(tok)
            if any(f in said for f in forms) and not any(f in held for f in forms):
                return toks[prep].text, text[tok.start:tok.end]
    return None


def _spans(sent: lex.Sentence) -> list[Span]:
    read = _Text.of(sent)
    found = sorted({*_causes(read), *_asides(read), *_joined(read)})
    return found[:_MAX_SPANS]


def unsupported(unit: lex.Sentence, cited_sentences: Sequence[lex.Sentence]
                ) -> tuple[str, str] | None:
    """``(marker, unsupported word)`` of an explanation the cited sentences do not
    support, else None. ``cited_sentences`` are genuine quotes, never paraphrases."""
    if not cited_sentences or not unit.tokens:
        return None
    spans = _spans(unit)
    if not spans:
        return _moved_place(unit, cited_sentences)
    toks = unit.tokens

    def inside(tok: lex.Token, lo: int, hi: int) -> bool:
        return lo <= tok.start and tok.end <= hi

    def marker_word(tok: lex.Token) -> bool:
        return any(inside(tok, a, b) for a, b, _e, _m in spans) or (
            tok.text in {"reason", "reasons", "purpose", "purposes", "sake"}
            and any(m == "for" and inside(tok, a, e) for a, _b, e, m in spans))

    explained = [any(inside(tok, b, e) for _a, b, e, _m in spans) for tok in toks]
    main = {tok.stem for tok, x in zip(toks, explained, strict=True) if tok.content and not x}
    # The cited words are read with their literals unmasked: evidence reads a count word
    # ("once", "twice") as a value, which a statement may still write as a word.
    words = [slots.forms(t) for s in cited_sentences for t in lex.tokens(s.text) if t.content]
    cited = slots.Vocabulary((f for w in words for f in w), words=words)
    # Verbs of one action class restate each other; the cited verbs are indexed by class
    # once, so a word is compared only with the cited verbs that share a class with it.
    classed: dict[int, list[lex.Token]] = {}
    for sent in cited_sentences:
        for other in sent.tokens:
            if other.content:
                for number in slots._actions(other):
                    classed.setdefault(number, []).append(other)
    checked: set[str] = set()
    for _a, lo, hi, marker in spans:
        for tok in toks:
            if (not tok.content or not inside(tok, lo, hi) or tok.stem in main
                    or tok.stem in checked or marker_word(tok)):
                continue
            checked.add(tok.stem)
            surface = unit.text[tok.start:tok.end]
            if cited.knows(tok, surface):
                continue
            if any(slots._same_action(tok, other)
                   for number in slots._actions(tok) for other in classed.get(number, ())):
                continue
            return marker, surface
    return _moved_place(unit, cited_sentences)
