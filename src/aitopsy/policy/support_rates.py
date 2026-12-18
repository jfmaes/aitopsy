"""Which amount a rate denominator qualifies, and whether a restatement keeps it.

"30 requests per IP" caps each client; "30 requests" caps them all. A denominator is a
``per`` literal (:mod:`aitopsy.policy.support_lex`) bound to the amount it qualifies:
the nearest number or quantity before it with only a short noun phrase between them
("30 requests per IP", "2 GB of storage per mailbox", the 20 of "10 to 20 sessions per
seat"), or every amount of the clause a leading "Per device, ..." opens. "for each
tenant", "for every artist", "every mailbox" and a clause-opening "Each tenant ..." are
read the same way; a schedule ("every night") is left to the recurrence comparison.
An amount holds all the denominators written one after another after it ("5 requests
per client per minute") as well as a leading one. Time denominators ("per month",
"/hour") must stay with their amounts even when the recurrence alone would be optional.
Capitalized sources such as "Per Legal" can introduce an attribution.

A statement restates a cited amount when it holds the same value, counting the same
thing or naming no thing at all. Such a restatement keeps every denominator of the
amount: bound to the same amount, or, when the amount holds no other condition of its
own, written anywhere in the statement ("Per tenant, throttle the importer to 40
uploads", "a per-tenant cap", "for each tenant"). The same value counting another
thing ("30 files per folder" next to "30 messages per team") is another measured fact,
and an amount the cited sentence also states without a denominator may be restated
without one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from aitopsy.policy import support_lex as lex

_AMOUNT_KINDS = frozenset({"number", "quantity"})
_TIME_KEYS = ("per:time:", "per:calendar:")
# Words between an amount and its trailing denominator: a short noun phrase, never a new
# clause or a coordinated item.
_GAP_RE = re.compile(r"[ \t]+(?:[^\s,;:!?]+[ \t]+){0,4}")
_GAP_BREAKS = frozenset({"and", "or", "but", "then", "while", "nor", "plus", "versus",
                         "vs", "whereas", "than"})
_NOUN_RE = re.compile(r"[ \t]+(?:of[ \t]+)?([A-Za-z][\w-]*)")
_CLAUSE_END = re.compile(r";|\.(?:\s|$)")
_BREAK_RE = re.compile(r"(?<![\w-])(?:" + "|".join(sorted(_GAP_BREAKS)) + r")(?![\w-])", re.I)
# Other written forms of a denominator: "a per-IP cap", "for each IP", "every tenant".
_WORD_FORM = re.compile(r"(?<![\w-])(?:per-|(?:each|every)[ \t]+)([A-Za-z][\w-]*)", re.I)
# The same forms read as denominators: "for each tenant", "for every artist", "every
# week", and "Each tenant ..." opening its clause. A bare "each" elsewhere names the
# numerator's holder ("Cap each reader at 30") and is only a written form.
_EACH_RE = re.compile(r"(?<![\w-])(?:(for)[ \t]+)?(each|every)[ \t]+([A-Za-z][A-Za-z-]*)",
                      re.I)
_LEAD_SKIP = " \t*_-+•"
_LEAD_OPEN = ",;:("

Counted = Callable[[str, str], bool]


@dataclass(frozen=True, slots=True)
class Rate:
    amount: lex.Literal
    noun: str  # stem of the thing counted, "" when none is named
    per: lex.Literal


def _never(_word: str, _text: str) -> bool:
    return False


def _noun(text: str, amount: lex.Literal) -> str:
    m = _NOUN_RE.match(text, amount.end)
    word = m.group(1).casefold() if m else ""
    return "" if not word or word in lex.STOPWORDS else lex.stem(word)


def _attribution(text: str, per: lex.Literal, counted: Counted) -> bool:
    word = text[per.start:per.end].split()[-1]
    return word[:1].isupper() and not counted(word, text)


def _opens_clause(text: str, pos: int) -> bool:
    while pos > 0 and text[pos - 1] in _LEAD_SKIP:
        pos -= 1
    return pos == 0 or text[pos - 1] in _LEAD_OPEN


def _trailing(text: str, amount: lex.Literal, per: lex.Literal) -> bool:
    gap = text[amount.end:per.start]
    if not gap.strip():
        return True
    return (_GAP_RE.fullmatch(gap + " ") is not None
            and not _GAP_BREAKS & {w.casefold() for w in gap.split()})


def _word_denominators(text: str, literals: Sequence[lex.Literal]) -> list[lex.Literal]:
    """"for each X", "for every X", "every X" and a clause-opening "Each X" as ``per``
    literals, where no literal of ``text`` already covers them. A schedule ("every
    night", "every Monday", "each week") stays with the recurrence comparison of
    :mod:`aitopsy.policy.support_time`."""
    covered: bytearray | None = None
    out: list[lex.Literal] = []
    for m in _EACH_RE.finditer(text):
        word = m.group(3).casefold()
        if word in lex.STOPWORDS:
            continue
        if not (m.group(1) or m.group(2).casefold() == "every"
                or _opens_clause(text, m.start())):
            continue
        if covered is None:
            from aitopsy.policy import support_time as timing
            covered = bytearray(len(text) + 1)
            spans = [(lit.start, lit.end) for lit in literals]
            spans += [(r.start, r.end) for r in timing.recurrences(text)]
            for start, end in spans:
                covered[start:end] = b"\1" * (end - start)
        if any(covered[m.start(2):m.end()]):
            continue
        out.append(lex.Literal("per", "per:" + lex._per_key(word), m.group(), m.start(),
                               m.end()))
    return out


def rates(text: str, literals: Sequence[lex.Literal], counted: Counted = _never,
          *, include_time: bool = False
          ) -> list[Rate]:
    """The denominators of ``text`` with the amounts they qualify.

    ``literals`` are those of ``text``. ``counted`` tells a counted abbreviation ("IP",
    "GB") from a source ("QA"); by default no capitalized word after "per" is counted.
    An amount may hold several denominators: those written one after another ("5
    requests per client per minute", "9 retries per job for each worker") and one that
    opens its clause ("For each team, allow 5 deploys per day"). Each is a ``Rate``.
    """
    out: list[Rate] = []

    def bind(amount: lex.Literal, per: lex.Literal) -> None:
        # A time denominator still chains ("6 requests per minute per user").
        if include_time or not per.key.startswith(_TIME_KEYS):
            out.append(Rate(amount, _noun(text, amount), per))

    last: lex.Literal | None = None  # nearest amount not yet separated from what follows
    chain: lex.Literal | None = None  # the amount the last denominator was bound to
    chain_end = -1
    lead: lex.Literal | None = None  # an open leading "Per X," up to its clause end
    lead_end = -1
    words = _word_denominators(text, literals)
    worded = {lit.start for lit in words}
    for lit in sorted([*literals, *words], key=lambda item: item.start):
        if lead is not None and lit.start >= lead_end:
            lead = None
        if lit.kind in _AMOUNT_KINDS:
            last, chain = lit, None
            if lead is not None:
                bind(lit, lead)
            continue
        if lit.kind != "per":
            if lit.kind not in lex.ANCHOR_KINDS:
                last = chain = None  # another value stands between amount and denominator
            continue
        if _attribution(text, lit, counted):
            continue
        comma = text[lit.end:lit.end + 1] == ","
        if _opens_clause(text, lit.start) and (comma or lit.start in worded):
            stop = _CLAUSE_END.search(text, lit.end)
            end = stop.start() if stop else len(text)
            if not comma:  # "Each tenant gets 3 uploads and ..." ends at the next clause
                brk = _BREAK_RE.search(text, lit.end, end)
                end = brk.start() if brk else end
            lead, lead_end, last, chain = lit, end, None, None
            continue
        if chain is not None and not text[chain_end:lit.start].strip():
            bind(chain, lit)  # "per client per minute"
            chain_end = lit.end
            continue
        if last is not None and _trailing(text, last, lit):
            bind(last, lit)
            chain, chain_end = last, lit.end
        else:
            chain = None
        last = None
    return out


def _grouped(found: Sequence[Rate]) -> dict[int, tuple[lex.Literal, str, list[lex.Literal]]]:
    """Each amount (by offset) with its noun and all its denominators."""
    out: dict[int, tuple[lex.Literal, str, list[lex.Literal]]] = {}
    for r in found:
        out.setdefault(r.amount.start, (r.amount, r.noun, []))[2].append(r.per)
    return out


def _restatement(text: str, literals: Sequence[lex.Literal], counted: Counted
                 ) -> tuple[list[tuple[lex.Literal, str, frozenset[str]]], set[str]]:
    """Each amount of a statement with its noun and bound denominator keys, and the
    remaining unbound denominator keys."""
    found = rates(text, literals, counted, include_time=True)
    bound = {start: frozenset(p.key for p in pers)
             for start, (_a, _n, pers) in _grouped(found).items()}
    amounts = [(lit, _noun(text, lit), bound.get(lit.start, frozenset()))
               for lit in literals if lit.kind in _AMOUNT_KINDS]
    # A denominator already attached to another amount cannot also supply
    # a missing one ("5 per device and 5").
    taken = {r.per.start for r in found}
    held = bytearray(len(text) + 1)
    for r in found:
        held[r.per.start:r.per.end] = b"\1" * (r.per.end - r.per.start)
    written = {lit.key for lit in (*literals, *_word_denominators(text, literals))
               if lit.kind == "per" and lit.start not in taken}
    written.update("per:" + lex._per_key(m.group(1).casefold())
                   for m in _WORD_FORM.finditer(text) if not held[m.start(1)])
    return amounts, written


def _kept(per: lex.Literal, bound: frozenset[str], written: set[str], keys: set[str],
          periods: Callable[[], set[str]]) -> bool:
    """Whether a statement amount bound to ``bound`` keeps the cited denominator ``per``
    of an amount whose denominators are ``keys``."""
    if per.key in bound:
        return True
    if not bound <= keys:  # the amount holds a condition of its own: nothing is lent
        return False
    if per.key in written:
        return True
    if not per.key.startswith(_TIME_KEYS):
        return False
    from aitopsy.policy import support_time as timing
    # "3 keys monthly" and "3 keys per month" give the same rate.
    limit = timing._rate(per)
    return limit is not None and any(key.partition("/")[2] in periods()
                                     for key in limit.keys)


def dropped(statement: str, cited: Sequence[lex.Sentence], counted: Counted = _never
            ) -> lex.Literal | None:
    """The first cited denominator whose amount ``statement`` restates without it.

    ``statement`` is normalized text (a :class:`~aitopsy.policy.support_lex.Sentence`
    text); its number words are read as the evidence reads them, so "one credit"
    restates the cited "one credit per invoice".
    """
    mine: tuple[list[tuple[lex.Literal, str, frozenset[str]]], set[str]] | None = None
    recurring: set[str] | None = None

    def periods() -> set[str]:
        nonlocal recurring
        if recurring is None:
            from aitopsy.policy import support_time as timing
            recurring = {key.partition("/")[2] for recurrence in timing.recurrences(statement)
                         for key in recurrence.keys if "/" in key}
        return recurring

    for sent in cited:
        if sent.text == statement:
            continue
        theirs = _grouped(rates(sent.text, sent.literals, counted, include_time=True))
        if not theirs:
            continue
        bare = {(lit.key, _noun(sent.text, lit)) for lit in sent.literals
                if lit.kind in _AMOUNT_KINDS and lit.start not in theirs}
        if mine is None:
            mine = _restatement(statement, lex.hard_literals(statement, evidence=True),
                                counted)
        amounts, written = mine
        # Check each *stated* amount against the matching cited amounts as a group:
        # two distinct rates may have the same numerator. One of them must keep all
        # its denominators.
        for lit, noun, bound in amounts:
            matching = [(amount, their_noun, pers)
                        for amount, their_noun, pers in theirs.values()
                        if lit.key == amount.key
                        and not (noun and their_noun and noun != their_noun)]
            if not matching or any((amount.key, their_noun) in bare
                                   for amount, their_noun, _pers in matching):
                continue
            lost: lex.Literal | None = None
            for *_held, pers in matching:
                keys = {p.key for p in pers}
                missing = [p for p in pers if not _kept(p, bound, written, keys, periods)]
                if not missing:
                    break
                lost = lost or missing[0]
            else:
                return lost
    return None
