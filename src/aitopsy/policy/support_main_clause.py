"""The main clause of a sentence, compared across a side phrase that moves or goes.

A side phrase can stand between a subject and its verb ("The clerk, who briefed the
auditor, sent ...", "The scheduler, when batching is active, retains ...", "The clerk who
briefed the auditor retained ...") or open the sentence before its clause ("In the
staging environment, keep ...", "Before nightly compaction runs, keep ..."). A statement
that omits it, or moves it beside a trailing path, leaves the word-by-word alignment one
long rewritten stretch, so neither a replaced verb nor an actor taken from the side phrase
is seen as a substitution.

:func:`changed` reads at most two side phrases per sentence (:func:`reading`): an opening
phrase up to its comma, an aside between paired commas, dashes or parentheses (see
:func:`_span`: anything between parentheses or dashes; between commas a relative, a
movable phrase, a participle, or a description of the subject before its verb), or a
relative description without commas that the predicate reader splits from its main
clause. The cited main clause is
that sentence without the phrase. The statement loses each piece of that phrase it repeats
word for word ("for validation", "in production"), else its own side phrase. The two
main clauses are checked for a substitution or a role exchange. Each comparison
uses only the remaining cited words. A word that only the side phrase says
(its actor, its verb) never grounds the main clause. Nothing is compared when the
statement restates the side phrase itself (its words are those of the phrase and of the
noun it describes). A phrase that names the subject itself ("who is the auditor", "(a
background daemon)") lets its head stand for the subject (:func:`_aliased`), held to
the same action; a person it only mentions ("an assistant to the auditor") never is.

A finding only adds a refusal: the original sentences still decide every other check.
Cost: one linear read of each sentence (memoized), a bounded search for the moved phrase
(:data:`_MAX_SIDE` slots), and up to two alignments with recursion disabled (:data:`_ACTIVE`).
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_scope as scope
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_states as settings
from aitopsy.policy import support_time as timing

Slot = slots.Slot
_MAX_SIDE = preds._MAX_MOVED  # slots of a side phrase; longer is not one phrase
_PAIRS = frozenset({("p:,", "p:,"), ("p:(", "p:)"), ("p:-", "p:-")})
_COPULA = frozenset({"is", "are", "was", "were"})  # "who is the auditor": the same person
# Set while the two main clauses are aligned: the alignment reaches :func:`changed` again,
# which then compares nothing.
_ACTIVE: ContextVar[bool] = ContextVar("main_clause_active", default=False)


_COORDINATING = frozenset({"and", "or", "but", "nor", "so", "then", "yet"})


class Reading(NamedTuple):
    """A sentence without its side phrase."""

    core: lex.Sentence
    side: tuple[str, ...]  # slot keys of the phrase, marks left out
    words: frozenset[str]  # stems of the phrase and of the noun phrase before it
    # ``(subject, stems)`` when the phrase names the subject itself ("The clerk, who is the
    # auditor, ...", "The exporter (a background daemon) ..."): the head of that noun phrase
    # may stand for the subject. "An assistant to the auditor" names an assistant only.
    alias: tuple[str, frozenset[str]] | None = None


def _text(sent: lex.Sentence, slot: Slot) -> str:
    return preds._text(sent, slot)


def _mend(text: str, start: int, end: int) -> str:
    """``text`` without ``text[start:end]``, its spaces mended and a new opening word
    capitalised."""
    left, right = text[:start].rstrip(), text[end:].lstrip()
    if not left:
        return preds._recase(right, True)
    if not right or not right[0].isalnum():
        return left + right
    return f"{left} {right}"


def _subject_at(sent: lex.Sentence, seq: tuple[Slot, ...], end: int) -> bool:
    """``seq[:end]`` is one named noun phrase that opens the sentence: a subject."""
    phrase, stop = preds._phrase(sent, seq, 0, end)
    return stop == end and preds._named(sent, phrase) is not None


def _participle(sent: lex.Sentence, slot: Slot) -> bool:
    """"running", "based", "signed": a description by a verb form without a subject."""
    return (slot.kind in ("word", "function") and not slot.key.startswith("m:")
            and _text(sent, slot) not in slots._DETERMINERS
            and bool(slots._verb_forms(sent.tokens[slot.index]) & {"ing", "part"}))


def _verb_next(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """``seq[at]`` can continue the clause of a subject as its verb: an auxiliary, an adverb
    or a word that no list goes on after ("Logs, traces, caches and dumps"). The verb
    lexicon is not consulted: an unlisted verb ("approves") is still a verb here."""
    slot = seq[at]
    if slot.kind not in ("word", "function") or slot.key.startswith("m:"):
        return False
    if slots._auxiliary(sent, slot) is not None or slots._adverb(sent, slot):
        return True
    return (slot.kind == "word" and at + 1 < len(seq) and seq[at + 1].kind != "mark"
            and _text(sent, seq[at + 1]) not in _COORDINATING)


def _alias(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int
           ) -> frozenset[str] | None:
    """Stems of the noun phrase at ``seq[at]`` that names the subject again, without its
    post-modifier ("an assistant" of "an assistant to the auditor"), else None."""
    if _stated(sent, seq, at, hi):
        return None  # "(the auditor has approved the draft)": a statement of its own
    phrase, _end = preds._phrase(sent, seq, at, hi)
    stems = frozenset(s.key[2:] for s in phrase if s.kind == "word" and not s.key.startswith("m:"))
    return stems or None


def _stated(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int) -> bool:
    """``seq[at:hi]`` has a verb of its own: an auxiliary, a modal or a negator ("has
    approved", "was notified", "will review", "did not sign", "never signed") or a verb
    that heads a clause without one ("the auditor approved the draft"). "To" before a
    noun ("an assistant to the auditor") is no verb."""
    for k in range(at, hi):
        kind = slots._auxiliary(sent, seq[k])
        if (kind not in (None, "to") or slots._negator(sent, seq[k])
                or preds._head(sent, seq, k) is not None):
            return True
    return False


def _span(sent: lex.Sentence, seq: tuple[Slot, ...]
          ) -> tuple[int, int, frozenset[str] | None] | None:
    """Slots of a leading phrase or an aside with matching delimiters, including marks, and
    the stems of a noun phrase the aside equates with the subject (:func:`_alias`).

    An aside between parentheses or dashes may say anything. Between commas it opens with
    a relative word or a word that opens a movable phrase anywhere, with a participle
    ("running in batch mode") anywhere a list does not go on after it, or follows the
    subject before its verb ("The clerk, an assistant to the auditor, archived ...")."""
    marks = (k for k, s in enumerate(seq) if s.kind == "mark")
    first = next(marks, None)
    if first is None or first + 2 >= len(seq):
        return None
    if (seq[first].key == "p:," and seq[0].kind == "function"
            and _text(sent, seq[0]) in preds._OPENERS and 2 <= first <= _MAX_SIDE):
        return 0, first + 1, None  # "In the staging environment, ..."
    second = next(marks, None)
    if first < 1 or second is None:
        return None
    if ((seq[first].key, seq[second].key) not in _PAIRS
            or not 2 <= second - first <= _MAX_SIDE + 1 or second + 2 >= len(seq)):
        return None
    at, after = first + 1, seq[second + 1]
    opens = _text(sent, seq[at])
    if opens in _COORDINATING or _text(sent, after) in _COORDINATING:
        return None  # "the clerk, the auditor, and the officer"; "..., then deploy, ..."
    subject = _subject_at(sent, seq, first)
    if opens in preds._RELATIVE:
        copula = _text(sent, seq[at + 1]) in _COPULA
        return first, second + 1, (_alias(sent, seq, at + 2, second)
                                   if copula and subject else None)
    if opens in preds._OPENERS:
        return first, second + 1, None  # "The scheduler, for the auditor, retains ..."
    if opens in preds._BREAKS:
        return None
    if _participle(sent, seq[at]):
        if seq[first].key == "p:," and _text(sent, after) in slots._DETERMINERS:
            return None
        return first, second + 1, None  # a description, not the same person
    if seq[first].key == "p:," and not (subject and _verb_next(sent, seq, second + 1)):
        return None
    return first, second + 1, (_alias(sent, seq, at, second) if subject else None)


def _relative(sent: lex.Sentence
              ) -> tuple[int, int, int, tuple[str, frozenset[str]] | None] | None:
    """``(start, end, subject end, alias)`` text offsets of a relative description without
    commas that the predicate reader splits from the main clause after it ("The clerk who
    briefed the auditor retained ..."); a copula names the subject again ("The clerk who
    is the auditor ...", see :class:`Reading`)."""
    seq = preds._role_slots(sent)
    heads = {k: found for k in range(len(seq))
             if (found := preds._head(sent, seq, k)) is not None}
    for lo, _hi, _restarts, lead in preds._clauses(sent, seq, heads):
        if (lead and seq[lead].kind == "function" and _text(sent, seq[lead]) in preds._RELATIVE
                and lo - lead <= _MAX_SIDE and lead + 1 < lo):
            alias = None
            if _text(sent, seq[lead + 1]) in _COPULA and _subject_at(sent, seq, lead):
                stems = _alias(sent, seq, lead + 2, lo)
                if stems is not None:
                    alias = (sent.text[:seq[lead - 1].end], stems)
            # A schedule the role reader leaves out ("who signs the invoices twice a
            # week") still ends the description, not the main clause.
            end = len(sent.text[:seq[lo].start].rstrip())
            return seq[lead].start, end, seq[lead - 1].end, alias
    return None


_opening = preds._opening  # the opening phrases before the subject


def _contact(sent: lex.Sentence, seq: tuple[Slot, ...]) -> tuple[int, int] | None:
    """``(first, end)`` slots of a relative description without "that" right after the noun
    phrase that opens the clause ("The script | the reviewer tested | updated ...", "The
    script | we did not test | updated ...", "The snapshots | the operator verified on
    Tuesday | expired ..."), else None: the boundary the role reader keeps
    (:func:`aitopsy.policy.support_predicates.subject_gap`). Two objects ("The clerk sent
    the auditor the report") open none; a description of the object ("archived the report
    the auditor approved") is the time reader's
    (:func:`aitopsy.policy.support_time.contact_starts`)."""
    gap = preds.subject_gap(sent)
    if gap is None:
        return None
    starts = {s.start: k for k, s in enumerate(seq)}
    first, end = starts.get(gap[0]), starts.get(gap[2])
    if first is None or end is None or not 0 < first < end:
        return None
    if seq[first - 1].kind == "function" and _text(sent, seq[first - 1]) in preds._GAP_RELATIVE:
        first -= 1  # "that the reviewer tested": the relative word goes with it
    return first, end


def _stems(sent: lex.Sentence, start: int, end: int) -> frozenset[str]:
    return frozenset(t.stem for t in sent.tokens if t.content and start <= t.start < end)


class _Side(NamedTuple):
    """Text offsets of one side phrase: ``before`` ends the words it describes."""

    start: int
    end: int
    before: int
    alias: tuple[str, frozenset[str]] | None
    subject: bool  # it describes the noun phrase that opens the sentence


def _side(sent: lex.Sentence, seq: tuple[Slot, ...], *, subject: bool = False) -> _Side | None:
    """The side phrase :func:`reading` removes: an aside or a leading phrase
    (:func:`_span`), else a relative description of the subject (:func:`_relative`, or
    :func:`_contact` without "that"). With ``subject``, only a description of the noun
    phrase that opens the main clause, after any opening phrases (:func:`_opening`)."""
    found = _span(sent, seq)
    if found is not None:
        lo, hi, stems = found
        alias = (sent.text[:seq[lo - 1].end], stems) if stems is not None else None
        side = _Side(seq[lo].start, seq[hi - 1].end, seq[lo].start, alias,
                     lo > 0 and _subject_at(sent, seq, lo))
        if side.subject or not subject:
            return side
    skip = _opening(sent, seq) if subject else 0
    if skip:
        # "On Monday, the clerk, who never signed the draft, archived ...": the aside of
        # the clause after the opening phrases, read as in a sentence of its own.
        rest = seq[skip:]
        found = _span(sent, rest)
        if found is not None and found[0] > 0 and _subject_at(sent, rest, found[0]):
            lo, hi = found[0] + skip, found[1] + skip
            return _Side(seq[lo].start, seq[hi - 1].end, seq[lo].start, None, True)
    rel = _relative(sent)
    if rel is not None:
        return _Side(*rel, True)
    contact = _contact(sent, seq)
    if contact is None:
        return None
    lo, hi = contact
    return _Side(seq[lo].start, seq[hi - 1].end, seq[lo - 1].end, None, True)


@lru_cache(maxsize=4096)
def subject_span(sent: lex.Sentence) -> tuple[int, int] | None:
    """Half-open text offsets of a description embedded after the opening subject and
    before its verb, with its paired delimiters (", who briefed the auditor,", "(the
    auditor approved it)", "who briefed the auditor"), else None. Never a leading phrase,
    an aside elsewhere or a word of the main clause. Reads ``sent`` only: it analyses no
    text, so the sentence reader may call it."""
    found = _side(sent, slots.slots(sent), subject=True)
    if found is None:
        return None
    text = sent.text[found.start:found.end]
    start = found.start + len(text) - len(text.lstrip())  # a dash mark holds its spaces
    return start, found.start + len(text.rstrip())


def omitted_description(unit: lex.Sentence, sent: lex.Sentence) -> tuple[int, int] | None:
    """The one description removed from an otherwise unchanged main clause.

    Two different actors can have the same object. When the main clause
    survives intact, a shared object is no reason to compare that clause
    with the actor or requirement inside the description.
    """
    if len(unit.text) >= len(sent.text):
        return None
    span = subject_span(sent)
    if span and _mend(sent.text, *span) == unit.text:
        return span
    return None


@lru_cache(maxsize=1024)
def reading(sent: lex.Sentence, *, evidence: bool = False) -> Reading | None:
    """``sent`` without its one side phrase, or None when it has none."""
    seq = slots.slots(sent)
    found = _side(sent, seq)
    if found is None:
        return None
    start, end, before, alias, _subject = found
    side = tuple(s.key for s in seq if start <= s.start and s.end <= end and s.kind != "mark")
    if not side:
        return None
    core = lex.analyse(_mend(sent.text, start, end), evidence=evidence)
    return Reading(core, side, _stems(sent, start, end) | _stems(sent, 0, before), alias)


def _aliased(unit: lex.Sentence, alias: tuple[str, frozenset[str]] | None) -> lex.Sentence:
    """``unit`` with the cited subject in place of an opening noun phrase that the cited
    side phrase equates with it ("The auditor sent ..." for "The clerk, who is the auditor,
    sent ..."); else ``unit``."""
    if alias is None:
        return unit
    subject, stems = alias
    seq = slots.slots(unit)
    said: set[str] = set()
    # The noun phrase reader runs on into a verb ("The auditor sent"): stop at the first
    # word that completes the alias, and only if a word or value follows it.
    for k, slot in enumerate(seq[:_MAX_SIDE]):
        if slot.kind == "function" and _text(unit, slot) in slots._DETERMINERS and not said:
            continue
        if slot.kind != "word" or slot.key.startswith("m:") or slot.key[2:] not in stems:
            return unit
        said.add(slot.key[2:])
        if said == stems:
            if k + 1 >= len(seq) or seq[k + 1].kind == "mark":
                return unit
            return lex.analyse(preds._recase(subject, True) + unit.text[slot.end:])
    return unit


def _piece(keys: list[str], k: int, side: tuple[str, ...]) -> int:
    """Slots of the longest run from ``keys[k]`` that the side phrase says word for word."""
    best = 0
    for j, key in enumerate(side):
        if key != keys[k]:
            continue
        n = 1
        while k + n < len(keys) and j + n < len(side) and keys[k + n] == side[j + n]:
            n += 1
        best = max(best, n)
    return best


def _without(unit: lex.Sentence, side: tuple[str, ...], core: lex.Sentence
             ) -> lex.Sentence | None:
    """``unit`` without the pieces of ``side`` it repeats word for word (with the comma that
    set each apart), else None. A piece opens with a relative word or a word that opens a
    movable phrase and has two slots or more ("for validation", "in production"); a run the
    cited main clause says as well stays."""
    seq = slots.slots(unit)
    keys = [s.key for s in seq]
    kept = [s.key for s in slots.slots(core)]
    cuts: list[tuple[int, int]] = []
    k = 0
    while k < len(seq):
        n = 0
        if seq[k].kind == "function" and (
                _text(unit, seq[k]) in preds._OPENERS | preds._RELATIVE):
            n = _piece(keys, k, side)
            run = keys[k:k + n]
            if n >= 2 and any(kept[i:i + n] == run for i in range(len(kept) - n + 1)):
                n = 0
        if n < 2:
            k += 1
            continue
        lo, hi = k, k + n
        start, end = seq[lo].start, seq[hi - 1].end
        if lo > 0 and seq[lo - 1].key == "p:,":
            start = seq[lo - 1].start  # ", for the auditor" at the end, or between commas
        elif lo == 0 and hi < len(seq) and seq[hi].key == "p:,":
            end = seq[hi].end  # "For validation, ..."
        cuts.append((start, end))
        k = hi
    if not cuts:
        return None
    text = unit.text
    for start, end in reversed(cuts):
        text = _mend(text, start, end)
    return lex.analyse(text)


@lru_cache(maxsize=1024)
def _requirements(sent: lex.Sentence) -> tuple[int, tuple[str, ...], int] | None:
    """Keep the opener, complete required clauses and command of a leading list.

    The first comma in "When A, B and C, do X" ends A, not the introduction.
    Require one independent prerequisite per part. Preserve the exact words and
    repetitions so no change within a part can pass as a change of order. The opener
    is one that :func:`aitopsy.policy.support_states.readings` reads a list after
    ("when", "once", and in a rule "after", "before"), so both read the same members.
    """
    if sent.text.count(",") < 2:
        return None
    seq = slots.slots(sent)
    if not seq or _text(sent, seq[0]).lower() not in settings.list_openers(sent):
        return None
    required = {r.start for r in settings.readings(sent) if r.required}
    if len(required) < 3:
        return None
    parts = []
    start = seq[0].end
    seen = 0
    joined = False
    for k, slot in enumerate(seq[1:_MAX_SIDE + 1], 1):
        seen += slot.start in required
        if slot.key not in ("p:,", "f:and"):
            continue
        if slot.key == "p:," and k + 1 < len(seq) and seq[k + 1].key == "f:and":
            continue  # optional serial comma
        if seen != 1:
            return None
        end = seq[k - 1].start if seq[k - 1].key == "p:," else slot.start
        parts.append(sent.text[start:end].strip())
        if joined:
            if slot.key == "p:," and len(parts) == len(required):
                return seq[0].end, tuple(sorted(parts)), slot.end
            return None
        joined = slot.key == "f:and"
        start, seen = slot.end, 0
    return None


def align_requirements(unit: lex.Sentence, sent: lex.Sentence) -> lex.Sentence:
    """Order the same complete prerequisites alike, keeping the cited marker and action."""
    if unit.text == sent.text or unit.text.count(",") < 2:
        return sent
    before = _requirements(sent)
    if before is None:
        return sent
    after = _requirements(unit)
    if after is None or before[1] != after[1]:
        return sent
    block = unit.text[after[0]:after[2]]
    if block == sent.text[before[0]:before[2]]:
        return sent
    return lex.analyse(sent.text[:before[0]] + block + sent.text[before[2]:], evidence=True)


def _main_pair(unit: lex.Sentence, sent: lex.Sentence) -> tuple[lex.Sentence, lex.Sentence] | None:
    """Remove a side phrase from both readings without discarding its own assertion."""
    aligned = align_requirements(unit, sent)
    if aligned is not sent:
        return None if aligned.text == unit.text else (unit, aligned)
    theirs = reading(sent, evidence=True)
    if theirs is not None:
        stems = frozenset(t.stem for t in unit.tokens if t.content)
        if preds._within(stems, theirs.words):
            return None  # the statement restates the side phrase and the noun it describes
        unit = _aliased(unit, theirs.alias)
        own = reading(unit)
        if own and own.side == theirs.side:
            stated = own.core  # remove the paired delimiters with their contents
        else:
            stated = (_without(unit, theirs.side, theirs.core)
                      or (own.core if own is not None else unit))
        source = theirs.core
    else:
        own = reading(unit)
        if own is None:
            return None
        stated, source = own.core, sent
    if stated.text == source.text:
        return None
    return stated, source


# -- a trigger or a time phrase and its own consequence ---------------------------------------
# Words that open the trigger or the time of a rule: "When the auditor signs ..., promote
# ...", "... after every normal deploy", "During emergency revocation, ...".
_TRIGGERS = frozenset(re.findall(r"\S+", """
when whenever if unless once after before during upon while until
"""))


_MAX_RULES = 4  # rules read in one sentence; more is read as one rule
Halves = tuple[tuple[Slot, ...], tuple[Slot, ...]]


def _opens(sent: lex.Sentence, seq: tuple[Slot, ...], k: int) -> bool:
    """``seq[k]`` opens a trigger or a time: a trigger word ("once" is read as a word), or
    "on" before a day ("On Monday in src/ops.py, ...", "... on Monday in src/ops.py")."""
    slot = seq[k]
    if slot.kind not in ("function", "word", "soft"):
        return False
    word = sent.tokens[slot.index].text
    if word in _TRIGGERS:
        return True  # "until" is read as a soft word of time
    if slot.kind == "soft":
        return False
    return (word == "on" and k + 1 < len(seq) and seq[k + 1].kind == "word"
            and _text(sent, seq[k + 1]).lower().removesuffix("s") in timing._DAYS)


def _leading(sent: lex.Sentence, seq: tuple[Slot, ...]) -> Halves | None:
    """``(trigger, consequence)`` of a clause that opens with its trigger up to a comma."""
    if not seq or not _opens(sent, seq, 0):
        return None
    comma = next((k for k, s in enumerate(seq[:_MAX_SIDE + 2]) if s.key == "p:,"), None)
    if comma is None or comma < 2 or comma + 1 >= len(seq):
        return None
    return seq[1:comma], seq[comma + 1:]


_POLITE = frozenset({"please", "kindly"})  # before an instruction's verb
_LIFTED = preds._PARTICLES - {"in"}  # "Back up the ledger": a verb with its particle
# Verbs of a change in amount or level: what a measured quantity does ("Traffic spikes",
# "Latency drops", "Memory climbs"). After an opening word they report, never an object.
_CHANGES = frozenset(lex.stem(w) for w in re.findall(r"\S+", """
spikes rises falls drops dips climbs grows shrinks surges soars plunges peaks jumps
increases decreases declines doubles halves slows stalls recovers
"""))


def _measured(sent: lex.Sentence, seq: tuple[Slot, ...], k: int) -> bool:
    """``seq[k + 1]`` is a verb of change after its subject ``seq[k]``: a report."""
    return (k + 1 < len(seq) and seq[k + 1].kind == "word"
            and sent.tokens[seq[k + 1].index].stem in _CHANGES)


def _verbal(sent: lex.Sentence, seq: tuple[Slot, ...], k: int) -> bool:
    """``seq[k]`` can be written as a verb: a plain word, a verb the tokenizer reads as a
    stop word ("run", "set"; no auxiliary), or a word before its particle and an object
    ("Back up the ledger")."""
    slot = seq[k]
    if slot.kind == "word":
        return not slot.key.startswith("m:")
    if slot.kind != "function" or slots._auxiliary(sent, slot) is not None:
        return False
    if sent.tokens[slot.index].text in slots._STOP_VERBS:
        return True
    return (k + 2 < len(seq) and _text(sent, seq[k + 1]) in _LIFTED
            and _text(sent, slot) not in slots._DETERMINERS | _TRIGGERS | _JOINS
            and (seq[k + 2].kind == "word" or _text(sent, seq[k + 2]) in slots._DETERMINERS))


def _plural_object(sent: lex.Sentence, seq: tuple[Slot, ...], k: int) -> bool:
    """``seq[k + 1]`` is a bare plural object of the verb ``seq[k]``, not its own verb
    after a subject: a word in -s that ends the clause or that a mark, a value, a joining
    word, a preposition or a trigger follows ("Order supplies after ...", "Issue refunds
    in src/x.py"). A word after it ("Customer orders ship") makes it a verb."""
    word = sent.tokens[seq[k + 1].index].text
    if not word.endswith("s") or word in slots._IRREGULAR:
        return False
    if k + 2 >= len(seq):
        return True
    after = seq[k + 2]
    if after.kind not in ("word", "function", "soft"):
        return True  # a mark, a path, a value
    text = _text(sent, after).lower()
    return (after.kind != "word" and (text in _JOINS or text in preds._OPENERS)
            ) or _opens(sent, seq, k + 2)


def _bare(sent: lex.Sentence, seq: tuple[Slot, ...], k: int, *, shaped: bool = False) -> bool:
    """``seq[k]`` opens an instruction: a bare verb form ("deploy", "pay", "ring", "run"),
    neither finite nor "-ing", that no finite verb follows ("Deployment requires" has a
    subject). Read on form, not on a list of verbs. A word in -s after it is a bare
    plural object (:func:`_plural_object`) when ``seq[k]`` is a known verb ("Order
    supplies after ..."); with ``shaped`` the form alone suffices ("Mail letters when
    ...", for a pairing to confirm), else it may be a subject and its verb ("Traffic
    spikes after ...")."""
    if k >= len(seq) or not _verbal(sent, seq, k):
        return False
    token = sent.tokens[seq[k].index]
    if slots._finite(token) or (token.text.endswith("ing") and len(token.text) > 5):
        return False  # "running" describes; "ring" and "bring" instruct
    nxt = seq[k + 1] if k + 1 < len(seq) else None
    if nxt is None or nxt.kind != "word" or not slots._finite(sent.tokens[nxt.index]):
        return True
    return _plural_object(sent, seq, k) and (shaped or slots._verb(token))


def _lead(sent: lex.Sentence, seq: tuple[Slot, ...]) -> int:
    """Slots of a polite opener before the verb of an instruction ("Please order ...")."""
    return int(bool(seq) and seq[0].kind == "function"
               and _text(sent, seq[0]).lower() in _POLITE)


def _halves_of(sent: lex.Sentence, seq: tuple[Slot, ...]) -> Halves | None:
    """``(trigger, consequence)`` slots of a rule: a leading trigger up to its comma, else
    the first trigger word after at least two slots of a clause (one bare verb: "Deploy
    after ..."), read to the end."""
    found = _leading(sent, seq)
    if found is not None or (seq and _opens(sent, seq, 0)):
        return found
    for k in range(1 if _bare(sent, seq, 0) else 2, len(seq) - 1):
        if _opens(sent, seq, k):
            return seq[k + 1:], seq[:k]
    return None


_JOINS = frozenset({"and", "or"})


def _trigger_in(sent: lex.Sentence, seq: tuple[Slot, ...], lo: int, hi: int) -> bool:
    """A trigger word stands in ``seq[lo:hi]`` after at least one slot of its own action."""
    return any(_opens(sent, seq, k) for k in range(lo + 1, min(hi, len(seq) - 1)))


def _gapped(sent: lex.Sentence, seq: tuple[Slot, ...], j: int, *, plural: bool = False
            ) -> bool:
    """``seq[j:]`` is another object of the verb said before, then its own trigger ("...
    and the chef before lunch"): a determiner and at most two plain words, none finite.
    With ``plural`` (the first object is a bare plural) a bare plural opens it as well
    ("Send invoices when ... and reminders when ...")."""
    if j >= len(seq):
        return False
    bare = (plural and seq[j].kind == "word" and not seq[j].key.startswith("m:")
            and sent.tokens[seq[j].index].text.endswith("s"))
    if not bare and (seq[j].kind != "function"
                     or _text(sent, seq[j]) not in slots._DETERMINERS):
        return False
    for k in range(j + 1, min(len(seq) - 1, j + 4)):
        if _opens(sent, seq, k):
            return bare or k > j + 1
        if seq[k].kind != "word" or slots._finite(sent.tokens[seq[k].index]):
            return False
    return False


def _gerund(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """The first trigger after ``seq[at]`` names an event by a gerund without a subject
    ("after receiving"): its actor is the one addressed, so the action is an
    instruction."""
    for k in range(at + 1, min(len(seq) - 1, at + _MAX_SIDE)):
        if _opens(sent, seq, k):
            nxt = seq[k + 1]
            return (nxt.kind == "word" and not nxt.key.startswith("m:")
                    and slots._verb_forms(sent.tokens[nxt.index]) == {"ing"})
    return False


def _paired(sent: lex.Sentence, clause: tuple[Slot, ...]
            ) -> tuple[list[tuple[Slot, ...]], list[int]]:
    """``clause`` split into its true pairs of action and trailing trigger, and the text
    offset of each "and" or "or" that splits it: "Pay the vendor after approval and refund
    the client after review", "Call the porter before dinner and the chef before lunch" (the
    opening verb goes with each object). It splits only where the action before it already
    has its own trigger and what follows opens an action (a bare verb, or another object of
    the opening verb) with a trigger of its own: a list of conditions ("after the tests pass
    and the build finishes") and one shared prerequisite ("Deploy and restart after ...")
    stay whole. A polite opener ("Please order ...") stands before the verb. An action
    with a bare plural object ("Mail letters when ...") opens a pair only when a polite
    opener, a known verb or the action paired with it confirms an instruction: "Traffic
    spikes after deploys and latency drops after restarts" are two statements, one rule.
    Linear in the clause."""
    lead = _lead(sent, clause)
    if (not _bare(sent, clause, lead, shaped=True)
            or not _trigger_in(sent, clause, lead, len(clause))):
        return [clause], []
    sure = bool(lead) or _bare(sent, clause, lead) or _gerund(sent, clause, lead)
    verb = clause[lead]
    plural = (lead + 1 < len(clause) and clause[lead + 1].kind == "word"
              and slots._finite(sent.tokens[clause[lead + 1].index])
              and _plural_object(sent, clause, lead))
    parts: list[tuple[Slot, ...]] = []
    joins: list[int] = []
    lo, armed, shared = 0, False, False
    for k, slot in enumerate(clause):
        if k > max(lo, lead) and _opens(sent, clause, k):
            armed = True
            continue
        if not armed or slot.kind != "function" or _text(sent, slot).lower() not in _JOINS:
            continue
        j = k + 1
        if not _trigger_in(sent, clause, j, j + _MAX_SIDE):
            continue
        gapped = not _bare(sent, clause, j, shaped=True)
        if gapped and not ((sure or plural) and _gapped(sent, clause, j, plural=plural)):
            continue  # a second bare plural object confirms the verb ("and reminders when")
        if not (gapped or sure or _bare(sent, clause, j) or _gerund(sent, clause, j)):
            continue  # neither action is surely an instruction
        sure = True
        parts.append((verb, *clause[lo:k]) if shared else clause[lo:k])
        joins.append(slot.start)
        lo, armed, shared = j, False, gapped
    parts.append((verb, *clause[lo:]) if shared else clause[lo:])
    return parts, joins


@lru_cache(maxsize=1024)
def _read(sent: lex.Sentence) -> tuple[tuple[tuple[Slot, ...], ...], frozenset[int]]:
    """The clauses of :func:`_rules` and where each coordinator that opens a separate rule
    begins (:func:`trigger_joins`)."""
    seq = slots.slots(sent)
    clauses: list[tuple[Slot, ...]] = []
    joins: list[int] = []
    lo = 0
    for k, slot in enumerate(seq):
        if slot.key == "p:;":
            clauses.append(seq[lo:k])
            lo = k + 1
        elif slot.key == "p:," and k > lo:
            j = k + 1
            if j < len(seq) and _text(sent, seq[j]).lower() in _COORDINATING:
                j += 1
            if _leading(sent, seq[j:j + _MAX_SIDE + 3]) is not None:
                clauses.append(seq[lo:k])
                if j > k + 1:
                    joins.append(seq[k + 1].start)
                lo = j
        elif (k > lo and slot.kind == "function" and _text(sent, slot).lower() in _JOINS
              and _leading(sent, seq[lo:k]) is not None
              and _leading(sent, seq[k + 1:k + _MAX_SIDE + 4]) is not None):
            clauses.append(seq[lo:k])  # "When A, do X and when B, do Y"
            joins.append(slot.start)
            lo = k + 1
    clauses.append(seq[lo:])
    out: list[tuple[Slot, ...]] = []
    for clause in clauses:
        if clause:
            parts, split = _paired(sent, clause)
            out.extend(parts)
            joins.extend(split)
    if len(out) > _MAX_RULES:
        return (seq,), frozenset()
    return tuple(out), frozenset(joins)


@lru_cache(maxsize=1024)
def _rules(sent: lex.Sentence) -> tuple[tuple[tuple[Slot, ...], Halves], ...]:
    """``(clause, halves)`` of each rule of ``sent``, in order. A semicolon ends a clause,
    and so does a comma or an "and" or "or" before a clause that opens with its own trigger
    and comma after a rule of that form ("..., but when the auditor objects, halt the
    worker"), and an "and" or "or" between two actions with their own trailing triggers
    (:func:`_paired`). Paths, values and a time inside a trigger open no clause. More than
    :data:`_MAX_RULES` clauses read as one."""
    found = ((c, _halves_of(sent, c)) for c in _read(sent)[0])
    return tuple((c, h) for c, h in found if h is not None)


def trigger_joins(sent: lex.Sentence) -> frozenset[int]:
    """Text offsets (in ``sent.text``) where each coordinator that joins two separate rules
    begins: the "and" of "Pay the vendor after approval and refund the client after review"
    or "Call the porter before dinner and the chef before lunch", the "and" or "but" of
    "When A, do X, and when B, do Y". Never a list of conditions or members, one shared
    prerequisite, a semicolon or a repeated trigger word. Empty past :data:`_MAX_RULES`
    rules. Reads ``sent`` only: it analyses no text."""
    return _read(sent)[1]


def _apart(sent: lex.Sentence, rules: tuple[tuple[tuple[Slot, ...], Halves], ...],
           keep: int) -> slots.Vocabulary:
    """The words of ``sent`` outside every rule but ``rules[keep]`` (a verb two rules share
    belongs to each)."""
    if len(rules) == 1:
        return slots._own(sent)
    mine = {s.index for s in rules[keep][0]}
    other = {s.index for n, (clause, _h) in enumerate(rules) if n != keep
             for s in clause} - mine
    words = [slots.forms(tok) for n, tok in enumerate(sent.tokens) if n not in other and (
        tok.content or slots._acronym(sent.text[tok.start:tok.end]))]
    return slots.Vocabulary((f for w in words for f in w), words=words)


_PRONOUNS = slots._OBJECT_PRONOUNS | frozenset({"they", "these", "those"})


def _resolves(sent: lex.Sentence, cited: tuple[Slot, ...], unit: lex.Sentence,
              stated: tuple[Slot, ...]) -> bool:
    """The cited half has a pronoun ("promote it") that the stated half names instead."""
    said = {_text(unit, s).lower() for s in stated if s.kind == "function"}
    return any(s.kind == "function" and (w := _text(sent, s).lower()) in _PRONOUNS
               and w not in said for s in cited)


def _words(half: tuple[Slot, ...]) -> list[Slot]:
    """The content words of ``half``, a word the lexicon reads as a modality marker
    included: "estimate" names the event of "after the estimate"."""
    return [s for s in half if s.kind == "word"]


def _values(half: tuple[Slot, ...]) -> frozenset[str]:
    return frozenset(s.key for s in half if s.kind not in ("word", "function", "mark", "soft"))


def _says(sent: lex.Sentence, half: tuple[Slot, ...]) -> slots.Vocabulary:
    words = [slots.forms(sent.tokens[s.index]) for s in _words(half)]
    return slots.Vocabulary((f for w in words for f in w), words=words)


def _equivalent(token: lex.Token, others: list[lex.Token]) -> bool:
    return any(slots._same_action(token, other) for other in others)


def borrowed(unit: lex.Sentence, sent: lex.Sentence, cited: slots.Vocabulary
             ) -> tuple[str, str] | None:
    """``(borrowed word, cited word)`` when the statement pairs one half of the cited rule
    with words that only another cited sentence says, else None.

    A rule is a trigger or time phrase and its consequence (:func:`_rules`), in either
    order and either position; one sentence may hold several ("...; when ...", "..., but
    when ...", "On Monday ..."). When the statement's trigger restates a cited trigger (or
    its consequence a cited consequence), the other half may not take a word that this
    rule never says but another cited rule or sentence does (pooled in ``cited``): "When
    the auditor signs src/gate.py, halt the worker" is not "..., promote the node" because
    "When the auditor locks the vault, halt the worker" is cited beside it, and neither is
    "..., promote the node in the vault" nor "... and the worker". A verb of the same
    action ("halt" for "stop"), a shortened consequence and a noun named for a pronoun of
    the cited half ("the primary node" for "it") stay. A trigger said again by another
    cited rule may carry that rule's consequence too, so it borrows nothing. Two actions
    joined by "and" or "or", each with its trailing trigger, are two rules (:func:`_paired`):
    "Pay the vendor after approval and refund the client after review" is not "Pay the
    vendor after review". A statement with no trigger at all may not restate a prescriptive
    rule without its event prerequisite (:func:`_dropped`).

    Cost: one slot read of each sentence, at most :data:`_MAX_RULES` rules of each, and a
    linear scan of each half; nothing is analysed again.
    """
    mine, theirs = _rules(unit), _rules(sent)
    if not theirs:
        return None
    if not mine:
        return _dropped(unit, sent, theirs)
    useq = slots.slots(unit)
    at = {s.start: k for k, s in enumerate(useq)}
    for _clause, halves in mine:
        for anchor in (0, 1):
            found = _lent(unit, sent, cited, halves, anchor, theirs, useq, at)
            if found is not None:
                return found
    return None


# Prerequisites a rule may not lose: an event before or after which its action happens.
# "if", "when" and "unless" are conditions the condition check keeps; a time, a period and
# a schedule ("after midnight", "until Friday", "once a week") are the time reader's.
_PREREQUISITES = frozenset({"after", "before", "once", "upon"})


def _ing(sent: lex.Sentence, slot: Slot) -> bool:
    """``slot`` is a present participle ("signing"), not a marker word."""
    return (slot.kind == "word" and not slot.key.startswith("m:")
            and slots._verb_forms(sent.tokens[slot.index]) == {"ing"})


def _agrees(sent: lex.Sentence, subject: Slot, slot: Slot) -> bool:
    """``slot`` is a present verb the tokenizer reads as a stop word (``slots._STOP_VERBS``)
    that agrees with the subject word ``subject`` right before it in person and number:
    "the sun sets", "inspectors run", but not "the test run" or "the guest use" (a noun
    phrase). Past, participle and "-ing" forms name no event here."""
    word = sent.tokens[slot.index].text
    base = slots._STOP_VERBS.get(word)
    if slot.kind != "function" or base is None or subject.kind != "word":
        return False
    plural = slots._plural(sent.tokens[subject.index].text)
    if word == base:
        return plural  # "inspectors run", "the rooms get warm"
    return not plural and word.endswith("s")  # "the sun sets", "the office gets"


def _event(sent: lex.Sentence, trigger: tuple[Slot, ...]) -> list[Slot]:
    """The content words of the clause a trigger opens, up to the first other word
    ("tests", "pass" of "the tests pass in src/ops.py"); two or more name an event with its
    own subject and verb, or a gerund with its own object ("signing the register", "loading
    trucks"), one a bare noun or gerund ("approval", "the outage", "packing"). A subject
    the lexicon reads as a marker word counts before its verb ("the estimate arrives"). A
    verb the tokenizer reads as a stop word counts when it agrees with the subject before
    it (:func:`_agrees`: "the sun sets", "inspectors run the checks")."""
    out: list[Slot] = []
    gerund = bool(trigger) and _ing(sent, trigger[0])
    for n, slot in enumerate(trigger):
        nxt = trigger[n + 1] if n + 1 < len(trigger) else None
        if slot.kind == "word" and (not slot.key.startswith("m:") or (nxt is not None and (
                (nxt.kind == "word" and slots._finite(sent.tokens[nxt.index]))
                or _agrees(sent, slot, nxt)))):
            out.append(slot)
        elif out and trigger[n - 1] is out[-1] and _agrees(sent, out[-1], slot):
            out.append(slot)  # "the sun sets": the event's own verb
        elif (gerund and n == 1 and slot.kind == "function"
              and _text(sent, slot) in slots._DETERMINERS):
            continue  # "signing the register": the object of the gerund
        elif out or (slot.kind == "function" and _text(sent, slot) not in slots._DETERMINERS):
            break
    return out


def _dropped(unit: lex.Sentence, sent: lex.Sentence,
             theirs: tuple[tuple[tuple[Slot, ...], Halves], ...]) -> tuple[str, str] | None:
    """``(stated action, cited trigger word)`` when an instruction without any trigger
    restates the action of a prescriptive cited rule and leaves out the event prerequisite
    that follows it: "Deploy after the tests pass" is not "Deploy". A past account ("We
    deployed after the tests passed") may omit incidental timing, a statement that names
    the event in its own words keeps it, and a sentence with a time of its own ("by Friday
    after the auditor checks the draft") is the time reader's. An opening trigger ("Before
    release, run ...") is the side-phrase reader's: a quote may begin after it. Nothing is
    compared while :func:`changed` aligns two main clauses."""
    if _ACTIVE.get() or timing.past_account(sent) or timing.orders(sent.text):
        return None
    useq = slots.slots(unit)
    stated = _says(unit, useq)
    words = _words(useq)
    polite = _lead(unit, useq)
    if not words or not (_bare(unit, useq, polite, shaped=True) or scope.prescribes(unit)):
        return None
    rule = sent.directive or sent.request or lex.instructs(sent) or scope.prescribes(sent)
    seq = slots.slots(sent)
    at = {s.start: k for k, s in enumerate(seq)}
    for clause, (trigger, consequence) in theirs:
        if not trigger or not consequence or consequence[0].start > trigger[0].start:
            continue  # a leading trigger
        opener = seq[at[trigger[0].start] - 1] if at.get(trigger[0].start, 0) > 0 else None
        if opener is None or _text(sent, opener).lower() not in _PREREQUISITES:
            continue
        lead = _lead(sent, consequence)
        # An opening base form and a bare plural ("Mail letters after the director
        # approves") is an instruction, its verb listed or not, unless the plural is a
        # verb of change (a measurement: "Traffic spikes after ..."); a polite opener or an
        # event without a subject ("after signing the register") confirms it even then.
        if not (rule or _bare(sent, consequence, lead) or (
                _bare(sent, consequence, lead, shaped=True)
                and (lead or polite or _gerund(sent, clause, lead)
                     or not _measured(sent, consequence, lead)))):
            continue
        acts, cause = _words(consequence), _words(trigger)
        span = sent.text[opener.start:trigger[-1].end]
        if (not acts or len(_event(sent, trigger)) < 2
                or timing.orders(span) or timing.recurrences(span)):
            continue  # a bare event noun ("after the outage") may be incidental
        if not all(stated.knows(sent.tokens[s.index], _text(sent, s)) for s in acts):
            continue  # another action, or only part of this one
        if any(stated.knows(sent.tokens[s.index], _text(sent, s)) for s in cause):
            continue  # the event is named some other way
        return _text(unit, words[0]), _text(sent, opener)
    return None


def _lent(unit: lex.Sentence, sent: lex.Sentence, cited: slots.Vocabulary, mine: Halves,
          anchor: int, theirs: tuple[tuple[tuple[Slot, ...], Halves], ...],
          useq: tuple[Slot, ...], at: dict[int, int]) -> tuple[str, str] | None:
    """:func:`borrowed` for one stated rule held to the cited rule whose ``anchor`` half
    (0 trigger, 1 consequence) it restates."""
    stated, other = mine[anchor], mine[1 - anchor]
    words = _words(stated)
    if not words:
        return None
    values = _values(stated)
    for match, (_clause, rule) in enumerate(theirs):
        if not values <= _values(rule[anchor]):
            continue
        vocabulary = _says(sent, rule[anchor])
        if all(vocabulary.knows(unit.tokens[s.index], _text(unit, s)) for s in words):
            own = _apart(sent, theirs, match)
            break
    else:
        return None
    if all(cited.count(unit.tokens[s.index]) > own.count(unit.tokens[s.index])
           for s in words):
        return None  # another cited rule says this half as well
    cited_words = [sent.tokens[s.index] for s in _words(rule[1 - anchor])]
    new = [s for s in _words(other)
           if not own.knows(unit.tokens[s.index], _text(unit, s))
           and cited.knows(unit.tokens[s.index], _text(unit, s))
           and not _equivalent(unit.tokens[s.index], cited_words)]
    if not new:
        return None
    said = _says(unit, other)
    stated_words = [unit.tokens[s.index] for s in _words(other)]
    lost = [t for t in cited_words if not said.knows(t, t.text)
            and not _equivalent(t, stated_words)]
    acts = [s for s in new if preds._head(unit, useq, at[s.start]) is not None]
    if lost or acts or not _resolves(sent, rule[1 - anchor], unit, other):
        word = (acts or new)[0]
        replaced = lost or cited_words
        return _text(unit, word), replaced[0].text if replaced else ""
    return None


def _speaker(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(pronoun, cited subject)`` when the statement's subject is a pronoun that the
    cited sentence says only inside the description of its subject ("The service | we
    reviewed | deleted ..." -> "We deleted ..."), with a verb other than the description's
    own: the description's actor never takes the main action. Restating the description
    ("We reviewed the service") keeps it. A pronoun reads no noun phrase, so the role
    readers leave it out (:func:`aitopsy.policy.support_predicates.predicates`)."""
    span = subject_span(sent)
    if span is None:
        return None
    useq = slots.slots(unit)
    at = preds._opening(unit, useq)
    if at + 1 >= len(useq) or useq[at].kind != "function":
        return None
    word = _text(unit, useq[at])
    inside = [t for t in sent.tokens if span[0] <= t.start < span[1]]
    if (word not in timing._NOMINATIVE or not any(t.text == word for t in inside)
            or any(t.text == word for t in sent.tokens if not span[0] <= t.start < span[1])):
        return None
    said = next((unit.tokens[useq[k].index] for k in range(at + 1, min(len(useq), at + 8))
                 if preds._head(unit, useq, k) is not None), None)
    if said is None or any(preds._one_verb(said, t) for t in inside):
        return None
    seq = slots.slots(sent)
    start = seq[preds._opening(sent, seq)].start
    if start >= span[0]:
        return None
    return unit.text[useq[at].start:useq[at].end], sent.text[start:span[0]].strip(" ,(-")


def changed(unit: lex.Sentence, sent: lex.Sentence, *,
            quoted_heading: str = "") -> tuple[str, str] | None:
    """Compare the main action and roles after removing a leading phrase or an aside.

    A time or place and a relative can occur together. Read at most two levels, using
    the existing checks at each level, with further reduction disabled during alignment.
    A pronoun that acts only in the description of the subject never takes the main
    action (:func:`_speaker`).
    """
    if _ACTIVE.get():
        return None
    found = _speaker(unit, sent)
    if found is not None:
        return found
    token = _ACTIVE.set(True)
    try:
        for _ in range(2):
            pair = _main_pair(unit, sent)
            if pair is None:
                break
            unit, sent = pair
            # Only the enclosing sentence has the original quotation offsets.
            found = slots.substitution(unit, sent, cited=slots.Vocabulary.of((sent,)),
                                       stated=slots.Vocabulary.of((unit,)),
                                       quoted_heading=quoted_heading)
            if found or (found := slots.exchange(unit, sent)):
                return found
        return None
    finally:
        _ACTIVE.reset(token)
