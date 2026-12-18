"""The order a statement gives a named time: a deadline, a start, a hold or a point.

"Send the report by Friday" sets a deadline, "after Friday" a start and "on Friday" a point
in time. A statement that keeps every other word still says something else when it trades
these words, so this module reads, in ordinary English, each *time reference* of a text
together with the words right before it:

* a named day ("Friday", "Fridays", a capitalized "Fri" inside a sentence), a month
  ("January", "March 19", "the 19th of March"; a month that is also a common word or name,
  "March", "April", "May", "June" or "August", only capitalized and with its day), a
  relative day ("today", "tonight", "tomorrow", "this morning"), "noon", "midday" or
  "midnight", a clock time ("16:00 UTC", "9:30 am", "4 pm"), an ISO date ("2026-03-19"),
  a typical calendar boundary ("the end of the month", "close of business",
  "month-end", "EOD", "the weekend") or a calendar period counted from now ("this week",
  "next month", "the current quarter", "the following week", "last year"), whose deictic
  word is part of the time: "this week" is not "next week", and "the end of next month"
  is not "the end of the month" (which "this" names too). A rate, a count, a duration or
  a position in a longer period is no such period ("every month", "the next two weeks",
  "a month later", "the last week of March");
* references joined by "on", "at", "of", "in", a comma, "and", "or" or a determiner form
  one phrase ("by noon on Friday", "by noon this Friday", "by Monday or Tuesday"), a part
  of the day or a deadline noun extends one ("Friday morning", "the Friday deadline"), and
  so does the end of a range after a point or a start ("Monday to Friday");
* the words before the phrase give its order (:data:`ORDERS`): ``by`` ("by", "no later
  than", "on or before", "due", "the deadline for ... is", a deadline noun, or "at the
  latest" after it), ``before`` ("before", "prior to", "ahead of", "earlier than"),
  ``after`` ("after", "later than"), ``from`` ("since", "starting", "beginning", "as of",
  "effective", "on or after", or "at the earliest" after it), ``until`` ("until", "till",
  "up until") and ``at`` for any other word or none ("on Friday", "at noon", "this
  Friday", "Friday"); "the end of" may stand between them ("by the end of Friday"). A
  bare "from" or "between" opens a start ("From Monday, the desk opens late") as often as
  a source or a period ("the backup from Friday", "between Monday and Friday"), so it
  agrees with both a start and a point.

A reference that only names a thing ("the Friday courier", "Friday's meeting") is a point
whatever precedes it, so "by" keeps its other uses: an agent ("reviewed by the finance
team"), a means ("by courier"), an author, an amount ("by 10%") or a place ("by the door")
never reads as a deadline. A reference inside a path, an identifier, a flag or an address
("src/friday.py", ``end_of_month``, ``--by-friday``) is no time at all. Only these surface
forms are read: a deadline put another way ("Friday is the last day we accept it", "by
May" without its day) is left to the other checks and to review.

:func:`changed_order` compares a statement with its cited sentences: a time the statement
shares with them keeps an order they give it, in both directions ("by Friday" is not
"after Friday" and "after Friday" is not "by Friday"), and no order is added to or removed
from a cited time ("on Friday" is not "by Friday", nor "by Friday" "on Friday" or
"Friday"), while a point may locate a deadline the statement keeps ("on Friday by noon"
for "by noon on Friday"). The support check reports such a change as ``direction``
(:mod:`aitopsy.policy.support`), and Fold reads a changed order as a changed value
(:func:`same_orders`). A point in time has no order to compare, so Fold also asks
:func:`time_change` whether two otherwise equal statements state the same times: a time
added or dropped ("Send the report" / "Send the report on Friday", "this week") makes a
new version of the instruction, and another time instead ("on Tuesday", "next week") may
be an independent occasion.

:func:`dropped_or_added` compares the time limits themselves: those phrases (a reference
that names a thing aside) and a number of time units bounded as a window ("within 10
business days") or placed against an event ("after 30 seconds", "3 days after the monthly
close"). Each limit binds the clause it stands in: clauses are cut at a semicolon or a
colon, at a comma before a conjunction or a relative pronoun, at a bare coordinating
conjunction, after a leading adverbial ("After the outage on Friday, ...") and, comma or
not, before a relative or subordinate clause with a predicate of its own ("the report that
the auditor reviewed by Friday", "after the auditor checks the draft by Friday"), so its
time dates that clause, not the main action; a phrase that opens the sentence ("By Friday,
...") binds all of them. A conjunction before
a determiner and one word that a closing limit follows joins two objects of one action,
not two clauses ("Send the report and the invoice by Friday"): the limit binds both. A
statement that restates a cited clause keeps its whole limit: "Send the report by Friday"
is not "Send the report", nor "by noon on Friday" "by noon". A member of a negated list may
be left out ("never on Fridays or weekends" -> "never on Fridays"), and a past account may
leave out the plain date of the event its clause reports ("On Monday the importer dropped
40 rows", "Last month we moved the cache"): a point in time, never a deadline, a start, a
hold, a range, a window or a recurrence ("We submitted the reports by Friday", "The request
failed after 30 seconds", "We collected the records every Monday"), a time ahead, the
target of a change or the day of a planned action ("moved the release to Friday", "decided
to deploy on Friday"), a time under a negation or a limiting qualifier ("we only deployed
on Monday"), nor the time of a present clause beside a past one ("After we merged the
cache, the clerk sends the report on Friday"). A past participle that names a kind or a
state reports no event ("The clerk sends signed timesheets", "to registered managers", "the
newly signed report", "the approved and signed report").
Every time a statement gives a clause must be cited for a clause it restates: an
unqualified instruction gains no deadline, start, hold or point in time, and a time the
citation gives another clause or sentence is not lent to this one.

:func:`recurrences` reads how often an action repeats: an adverb ("daily", "weekly",
"annually"), "every" or "each" with a unit, a day or a number of units ("every month",
"each quarter", "every other day", "every 3 days", "every Friday", "every morning"), a
count with its rate ("twice a week", "three times per day", "once every two weeks") and a
plural named day ("on Fridays", "on weekends"). Each is a count per length of time in
seconds or calendar months, so one schedule in other words reads alike ("monthly", "every
month", "once a month"; "every 24 hours" and "daily"), and the day or part of a day it
falls on stays part of it ("on Fridays" is not "weekly", "every morning" not "daily"). A
label ("the weekly report", "daily standups"), a path or flag, a data rate ("500 MB per
month"), a duration ("for a month"), a deadline ("by the end of the month"), a number of
days ("three Fridays") and one named day ("on Friday") are none. :func:`dropped_or_added`
holds a recurrence to its clause like a time limit: "Send the report every month" is not
"Send the report", "Send the report" is not "Send the report weekly", "on Fridays" is not
"on Friday" and "every other day" is not "every day", while a sibling clause may be
restated without its own schedule, and :func:`time_change` tells Fold that a schedule was
added, dropped or replaced. The support check reports any of these changes as
``condition``. Every function is pure and bounded by the length of its text.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

from aitopsy.policy import quantities as qty
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope

ORDERS = ("by", "before", "after", "from", "until", "at")

# A reference never starts or ends inside a path, identifier, flag or address.
_LEFT = r"(?<![\w./\\@#$'-])"
_RIGHT = r"(?![\w/\\@-]|\.\w)"
_DAY_OF_MONTH = r"(?:[12]\d|3[01]|0?[1-9])(?:st|nd|rd|th)?"

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY_RE = re.compile(rf"{_LEFT}({'|'.join(_DAYS)})s?{_RIGHT}")
# Short day names are ordinary words too ("sat", "wed"): read only as written, capitalized.
_DAY_SHORT = {"Mon": "monday", "Tue": "tuesday", "Tues": "tuesday", "Wed": "wednesday",
              "Thu": "thursday", "Thur": "thursday", "Thurs": "thursday", "Fri": "friday",
              "Sat": "saturday", "Sun": "sunday"}
_DAY_SHORT_RE = re.compile(
    rf"{_LEFT}({'|'.join(sorted(_DAY_SHORT, key=len, reverse=True))})\.?{_RIGHT}")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")
# Months that are also ordinary words or given names ("may", "march", "approved by June")
# count only capitalized and with their day ("June 3"). Short forms ("Jan") are not read.
_AMBIGUOUS = frozenset({"march", "april", "may", "june", "august"})
_IN_MONTH_RE = re.compile(r"(?<![\w'-])(?:in|during)[ \t]+$", re.I)
_NAME_GOES_ON_RE = re.compile(r"'s\b|[ \t]+[A-Z]")
_MONTH_RE = re.compile(
    rf"{_LEFT}(?P<pre>(?:the\s+)?{_DAY_OF_MONTH}\s+(?:of\s+)?)?(?P<name>{'|'.join(_MONTHS)})"
    rf"(?P<post>\s+{_DAY_OF_MONTH}(?![\w:]))?{_RIGHT}")
_RELATIVE_RE = re.compile(
    rf"{_LEFT}(today|tonight|tomorrow|yesterday|this\s+(?:morning|afternoon|evening)){_RIGHT}")
_NOON_RE = re.compile(rf"{_LEFT}(noon|midday|mid-day|midnight){_RIGHT}")
_ZONES = ("utc", "gmt", "z", "cet", "cest", "eet", "eest", "wet", "bst", "ist", "jst", "est",
          "edt", "cst", "cdt", "mst", "mdt", "pst", "pdt", "aest", "aedt")
_CLOCK_RE = re.compile(
    r"(?<![\w.:/-])(?:(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d))?"
    r"(?:\s?(?P<half>[ap])\.?m\b\.?)?|(?P<h12>1[0-2]|0?[1-9])\s?(?P<half12>[ap])\.?m\b\.?)"
    rf"(?:\s?(?:{'|'.join(_ZONES)})\b)?(?![\w:])")
_DATE_RE = re.compile(r"(?<![\w.-])((?:19|20)\d{2}-[01]\d-[0-3]\d)(?![\w-])")
# Which period a deictic word counts from now: "this" (also "current") is the one a bare
# edge or weekend names ("by the weekend", "by the end of the month"), "next" ("following",
# "coming", "upcoming") and "last" ("previous", "prior") are others.
_DEIXIS = {"this": "", "current": "", "next": "next", "following": "next", "coming": "next",
           "upcoming": "next", "last": "last", "previous": "last", "prior": "last"}
_DEIXIS_WORDS = "|".join(_DEIXIS)
# A calendar period counted from now ("this week", "next month", "the current quarter",
# "last year", "the coming fiscal year"). A rate, a count or a duration is no such period
# ("every month", "the next two weeks", "a month later"), nor is a position inside a longer
# one ("the last week of March").
_PERIODS = ("weekend", "week", "fortnight", "month", "quarter", "year", "sprint")
_PERIOD_RE = re.compile(
    rf"{_LEFT}(?P<deixis>{_DEIXIS_WORDS})\s+(?:(?P<kind>calendar|fiscal|financial|business"
    rf"|working)\s+)?(?P<unit>{'|'.join(_PERIODS)}){_RIGHT}(?!\s+of\b)")
# Calendar boundaries: "the end of the month", "close of business", "end-of-day",
# "month-end", "EOD". "close" is the end of business and "beginning" its start; "next" or
# "last" names another period ("the end of next month").
_SIDES = {"close": "end", "beginning": "start"}
_EDGE_RE = re.compile(
    rf"{_LEFT}(?P<side>end|start|beginning|close|middle)\s+of\s+(?:(?:the|each|every)\s+)?"
    rf"(?:(?P<deixis>{_DEIXIS_WORDS})\s+)?(?:(?:business|working)\s+day|(?P<unit>workday"
    rf"|business|play|day|week|month|quarter|year|sprint)){_RIGHT}")
_EDGE_JOINED_RE = re.compile(
    rf"{_LEFT}(end|start|beginning)-of-(?:the-)?(day|week|month|quarter|year){_RIGHT}")
_PERIOD_END_RE = re.compile(rf"{_LEFT}(month|quarter|year)[- ]end{_RIGHT}")
_EDGE_SHORT = {"eod": "end:day", "cob": "end:business", "eob": "end:business",
               "eow": "end:week", "eom": "end:month", "eoq": "end:quarter", "eoy": "end:year"}
_EDGE_SHORT_RE = re.compile(rf"{_LEFT}({'|'.join(_EDGE_SHORT)}){_RIGHT}")
_WEEKEND_RE = re.compile(rf"{_LEFT}weekends?{_RIGHT}")
# Words that extend a phrase but never open one: a part of the day ("Friday morning") and
# a deadline noun, which makes an unordered phrase a deadline ("meet the Friday deadline").
_PART_RE = re.compile(rf"{_LEFT}(morning|afternoon|evening|night|deadline|cut-?off)s?{_RIGHT}")
_DEADLINE_NOUNS = ("deadline", "cutoff", "cut-off")

# What may stand between two references of one phrase, and between the ends of a range
# ("Monday to Friday", "from Monday through Friday"), which is one period.
_JOIN_RE = re.compile(
    r"\s*,?\s*(?:(?:on|at|of|in|and|or)\s+)?(?:(?:the|this|next|coming|upcoming)\s+)?")
_RANGE_RE = re.compile(r"\s+(?:to|through|thru|until|till)\s+(?:the\s+)?")
# The words right before a phrase: the edge of a day ("by the end of Friday") and up to two
# determiners ("by the next Friday") may follow them. A bare "from" or "between" opens a
# start ("From Monday, the desk opens late") as often as a source or a period ("the backup
# from Friday", "between Monday and Friday"), so it agrees with a start and a point.
_MARKER_RE = re.compile(
    r"(?<![\w'-])(?:"
    r"(?P<by>no later than|not later than|on or before|at or before|due(?:\s+(?:by|on|at))?"
    r"|(?:deadline|cut-?off)(?:\s+(?:for|of)\s+(?:[^.,;:!?]|\.(?=\S)){1,40}?)?"
    r"\s+(?:is|was|will\s+be)"
    r"|deadline\s+of|by)"
    r"|(?P<before>before|prior to|ahead of|earlier than)"
    r"|(?P<after>after|later than)"
    r"|(?P<from>on or after|at or after|since|as (?:of|from)"
    r"|(?:starting|beginning|effective)(?:\s+(?:on|from|at))?)"
    r"|(?P<until>until|till|up (?:until|till))"
    r"|(?P<loose>from|between))"
    r"\s+(?:(?:the\s+)?(?:end|close|start|beginning)\s+of\s+)?"
    r"(?:(?:the|this|next|coming|upcoming)\s+){0,2}$")
_MARKER_SPAN = 64
_SUFFIX_RE = re.compile(
    r"\s*,?\s*at\s+the\s+(?:(?P<by>latest)|(?P<from>earliest))(?![\w-])"
    r"|\s+(?:is|was|will\s+be)\s+(?:the\s+)?(?P<due>deadline|cut-?off|due\s+date|last\s+day)"
    r"(?![\w-])")
# A reference that names a thing: after an article or a possessive and before a noun ("the
# Friday courier"), or itself possessive ("Friday's meeting").
_NAMING_RE = re.compile(r"(?<![\w'-])(?:the|a|an|our|their|your|my|his|her|its)\s+$")
_NEXT_WORD_RE = re.compile(r"\s+([^\W\d_][\w'-]*)")


class TimeOrder(NamedTuple):
    """One phrase of named times and the order the words around it give it."""

    order: str  # one of ORDERS
    keys: frozenset[str]  # "day:friday", "clock:12:00", "edge:end:month", ...
    text: str  # the order words and the phrase as written ("by noon on Friday")
    start: int  # offsets in the normalized text
    end: int
    loose: bool = False  # a bare "from" or "between": a start, a source or a period
    thing: bool = False  # names a thing ("the Friday courier"), so its order is ``at``


class _Atom(NamedTuple):
    start: int
    end: int
    key: str | None  # ``None`` for a deadline noun
    lead: bool  # may open a phrase
    naming: bool  # may name a thing ("the Friday courier"; never "the end of the month")


def _inside(text: str, pos: int) -> bool:
    """Some word precedes ``pos`` in ``text`` (a capitalized "May" there is no modal)."""
    return bool(text[:pos].strip(" \t\n\"'([*>#-"))


def _clock_key(m: re.Match[str]) -> str:
    hour = int(m.group("h") or m.group("h12"))
    half = m.group("half") or m.group("half12")
    if half:
        hour = hour % 12 + (12 if half == "p" else 0)
    second = f":{m.group('s')}" if m.group("s") else ""
    return f"clock:{hour:02d}:{m.group('m') or '00'}{second}"


def _deictic(key: str, deixis: str | None) -> str:
    """``key`` for the period ``deixis`` counts: "this" adds nothing, "next" and "last" do."""
    side = _DEIXIS.get(deixis or "", "")
    return f"{key}:{side}" if side else key


def _period_key(m: re.Match[str]) -> str:
    unit = m.group("unit")
    if m.group("kind") in ("fiscal", "financial"):
        unit = "fiscal-" + unit
    return _deictic("weekend" if unit == "weekend" else "period:" + unit, m.group("deixis"))


def _month_after_in(text: str, m: re.Match[str]) -> bool:
    """A capitalized month word that "in" or "during" dates ("restarted 6 times in May"),
    never a name it starts ("in May Lee's team", "in June's report")."""
    return bool(_IN_MONTH_RE.search(text, 0, m.start("name"))) and not (
        _NAME_GOES_ON_RE.match(text, m.end("name")))


def _atoms(text: str, low: str) -> list[_Atom]:
    """References of ``text`` (``low`` is its length-preserving casefold), in order."""
    found: list[_Atom] = []

    def add(m: re.Match[str], key: str | None, *, lead: bool = True,
            naming: bool = True) -> None:
        found.append(_Atom(m.start(), m.end(), key, lead, naming))

    for m in _DAY_RE.finditer(low):
        add(m, "day:" + m.group(1))
    for m in _DAY_SHORT_RE.finditer(text):
        if _inside(text, m.start()):
            add(m, "day:" + _DAY_SHORT[m.group(1)])
    for m in _MONTH_RE.finditer(low):
        name = m.group("name")
        if name in _AMBIGUOUS and not (text[m.start("name")].isupper() and (
                m.group("pre") or m.group("post") or _month_after_in(text, m))):
            continue
        add(m, "month:" + name)
    for m in _RELATIVE_RE.finditer(low):
        add(m, "rel:" + " ".join(m.group(1).split()))
    for m in _NOON_RE.finditer(low):
        add(m, "clock:00:00" if m.group(1) == "midnight" else "clock:12:00")
    for m in _CLOCK_RE.finditer(low):
        add(m, _clock_key(m))
    for m in _DATE_RE.finditer(low):
        add(m, "date:" + m.group(1))
    for m in _EDGE_RE.finditer(low):
        period = m.group("unit") or "business"
        side = m.group("side")
        add(m, _deictic(f"edge:{_SIDES.get(side, side)}:"
                        f"{'business' if period in ('workday', 'play') else period}",
                        m.group("deixis")), naming=False)
    for m in _PERIOD_RE.finditer(low):
        add(m, _period_key(m))
    for m in _EDGE_JOINED_RE.finditer(low):
        add(m, f"edge:{_SIDES.get(m.group(1), m.group(1))}:{m.group(2)}")
    for m in _PERIOD_END_RE.finditer(low):
        add(m, f"edge:end:{m.group(1)}")
    for m in _EDGE_SHORT_RE.finditer(low):
        add(m, "edge:" + _EDGE_SHORT[m.group(1)])
    for m in _WEEKEND_RE.finditer(low):
        add(m, "weekend")
    for m in _PART_RE.finditer(low):
        word = m.group(1)
        add(m, None if word in _DEADLINE_NOUNS else "part:" + word, lead=False)
    found.sort(key=lambda atom: (atom.start, -atom.end))
    out: list[_Atom] = []
    for atom in found:
        if not out or atom.start >= out[-1].end:
            out.append(atom)
    return out


def _marker(low: str, start: int) -> tuple[str, int | None]:
    """The order the words right before ``start`` give, and where those words begin."""
    m = _MARKER_RE.search(low, max(0, start - _MARKER_SPAN), start)
    if m is None or m.lastgroup is None:
        return "at", None
    return m.lastgroup, m.start()


def _names_a_thing(low: str, start: int, end: int) -> bool:
    """``low[start:end]`` modifies a noun ("the Friday courier", "Friday's meeting")."""
    if low.startswith("'", end):
        return True
    if not _NAMING_RE.search(low, max(0, start - 8), start):
        return False
    nxt = _NEXT_WORD_RE.match(low, end)
    return nxt is not None and nxt.group(1) not in lex.STOPWORDS


def _suffix(low: str, end: int) -> str:
    m = _SUFFIX_RE.match(low, end)
    if m is None:
        return "at"
    return "from" if m.group("from") else "by"


@lru_cache(maxsize=16384)
def orders(text: str) -> tuple[TimeOrder, ...]:
    """Each phrase of named times in ``text`` with its order (see the module docstring).

    Offsets index ``text`` as :func:`aitopsy.policy.support_lex.normalize` and
    :func:`~aitopsy.policy.support_lex.plain_emphasis` give it, which is how the support
    check reads a sentence.
    """
    text = lex.plain_emphasis(lex.normalize(text or ""))
    low = lex.fold(text)
    atoms = _atoms(text, low)
    out: list[TimeOrder] = []
    k = 0
    while k < len(atoms):
        head = atoms[k]
        k += 1
        if not head.lead:
            continue
        order, opened = _marker(low, head.start)
        loose = order == "loose"
        if loose:
            order = "from"
        keys = {head.key} if head.key else set()
        end, due = head.end, False
        while k < len(atoms):
            nxt = atoms[k]
            gap = low[end:nxt.start]
            if not (_JOIN_RE.fullmatch(gap)
                    or (order in ("at", "from") and _RANGE_RE.fullmatch(gap))):
                break
            if nxt.key is None:
                due = True
            else:
                keys.add(nxt.key)
            end = nxt.end
            k += 1
        thing = head.naming and _names_a_thing(low, head.start, end)
        if thing:
            order = "at"
        elif order == "at":
            order = "by" if due else _suffix(low, end)
        start = head.start if opened is None else opened
        out.append(TimeOrder(order, frozenset(keys), text[start:end], start, end,
                             loose and order == "from", thing))
    return tuple(out)


def order_classes(text: str) -> tuple[str, ...]:
    """The orders other than ``at`` that ``text`` gives named times, each once, sorted.

    A bare "from" or "between" may be a source or a period and is left out.
    """
    return tuple(sorted({o.order for o in orders(text) if not o.loose} - {"at"}))


def same_orders(first: str, second: str) -> bool:
    """Both texts give named times the same orders, wherever the phrases stand.

    Fold reads another order as a changed value: "by Friday" is not "after Friday", "until
    Friday", "on Friday" or no deadline at all, while "By Friday, send ..." and "Send ...
    by Friday" agree. A bare "from" or "between" agrees with a start ("From Monday" /
    "Starting Monday") and with a point or a source ("the backup from Friday" / "Friday's
    backup"), as in :func:`changed_order`.
    """
    mine, theirs = order_classes(first), order_classes(second)
    if mine == theirs:
        return True
    if set(mine) ^ set(theirs) != {"from"}:
        return False
    lacking = first if "from" not in mine else second
    return any(o.loose for o in orders(lacking))


def _named(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """The times and schedules ``text`` states (a reference naming a thing aside), and every
    time and schedule it names (a rate denominator names one: "40 batches per hour")."""
    found = orders(text)
    schedules = frozenset(key for rec in recurrences(text) for key in rec.keys)
    return (frozenset(key for o in found if not o.thing for key in o.keys) | schedules,
            frozenset(key for o in found for key in o.keys) | schedules | _rates(text))


@lru_cache(maxsize=16384)
def _rates(text: str) -> frozenset[str]:
    """The schedules the rate denominators of ``text`` name ("per hour", "40 calls/hour")."""
    found = (_rate(lit) for lit in lex.hard_literals(lex.plain_emphasis(lex.normalize(text))))
    return frozenset(key for lim in found if lim is not None for key in lim.keys)


def time_change(first: str, second: str) -> str | None:
    """How the named times of two otherwise equal statements differ, for Fold (symmetric).

    ``"added"`` when one statement states a time the other never names, in either
    direction ("Send the report" / "Send the report on Friday", "at noon", "tomorrow", "this
    week" or "on Friday at noon" for "on Friday"): the statement with or without the limit
    is a new version of the instruction. So is one that states a schedule the other lacks
    (:func:`recurrences`: "Send the report" / "Send the report weekly", "on Friday" / "on
    Fridays"). ``"replaced"`` when each states a time or a schedule the other never names
    ("on Friday" / "on Tuesday", "this week" / "next week", "every Friday" / "every other
    Friday"): two dates may be two independent occasions, so neither retires the other.
    ``None`` when both state the same times and schedules, wherever the phrases stand and
    however they are written ("On Friday, send ..." / "Send ... on Friday", "by noon on
    Friday" / "by Friday noon", "monthly" / "every month", "on Fridays" / "every Friday"). A
    reference that names a thing ("the Friday courier", "Friday's backup", "the weekly
    report") states no time, but a time it names is not new to the other statement ("the
    backup from Friday" / "Friday's backup"). Orders are compared by :func:`same_orders`.
    """
    mine, mine_all = _named(first)
    theirs, theirs_all = _named(second)
    new_mine, new_theirs = mine - theirs_all, theirs - mine_all
    if new_mine and new_theirs:
        return "replaced"
    return "added" if new_mine or new_theirs else None


def _agree(mine: TimeOrder, theirs: TimeOrder) -> bool:
    """Same order, or a bare "from" or "between" read as a start or a point."""
    if mine.order == theirs.order:
        return True
    return {mine.order, theirs.order} == {"from", "at"} and (mine.loose or theirs.loose)


def changed_order(statement: str, *cited: Iterable[str]) -> tuple[str, str] | None:
    """``(stated, cited)`` wording of a named time the statement orders otherwise.

    ``cited`` are pools of cited sentences, the best-aligned first: the first pool that
    names one of a phrase's times decides the orders it may have, and the phrase keeps one
    of them. A point may also locate a deadline the statement keeps in another phrase ("on
    Friday by noon" for "by noon on Friday"). A time no cited sentence names is not
    compared, and neither is a cited time the statement leaves out.
    """
    mine = orders(statement)
    if not mine:
        return None
    pools = [[phrase for text in pool for phrase in orders(text)] for pool in cited]
    for phrase in mine:
        for pool in pools:
            same = [o for o in pool if o.keys & phrase.keys]
            if not same:
                continue
            kept = any(_agree(phrase, o) for o in same) or (phrase.order == "at" and any(
                _agree(other, o) for o in same for other in mine
                if other is not phrase and other.keys & o.keys))
            if not kept:
                return phrase.text, same[0].text
            break
    return None


# -- recurrence: how often an action repeats ------------------------------------------------
class Recurrence(NamedTuple):
    """How often an action repeats, as one phrase of a text."""

    # "recur:2/604800s" is twice a week, "recur:1/3mo" every quarter; a day or a part of a
    # day it falls on adds "recur:1/604800s@friday" (and "day:friday"), "recur:1/86400s@night"
    keys: frozenset[str]
    text: str  # as written ("every other day", "twice a week", "Fridays")
    start: int  # offsets in the normalized text
    end: int


# What a schedule counts in beyond the calibrated units (second ... year): word -> (unit, how
# many of it, the day or part of a day the schedule falls on).
_CYCLES: dict[str, tuple[str, int, str | None]] = {
    "fortnight": ("week", 2, None), "quarter": ("month", 3, None),
    "weekend": ("week", 1, "weekend"), "weekday": ("day", 1, "weekday"),
    "workday": ("day", 1, "weekday"), "business day": ("day", 1, "weekday"),
    "working day": ("day", 1, "weekday"),
    **{part: ("day", 1, part) for part in ("morning", "afternoon", "evening", "night")},
    **{day: ("week", 1, day) for day in _DAYS},
}
_CYCLE_RE = re.compile("(?P<cycle>" + "|".join(sorted(
    (w.replace(" ", r"[ \t]+") for w in ("second", "minute", "hour", "day", "week", "month",
                                         "year", *_CYCLES)), key=len, reverse=True))
    + rf")s?{_RIGHT}")
# Adverbs of a schedule -> (how many of the unit, the unit). One that reads two ways
# ("biweekly": twice a week or every two weeks) is a schedule of its own.
_ADVERBS = {"hourly": (1, "hour"), "daily": (1, "day"), "nightly": (1, "night"),
            "weekly": (1, "week"), "fortnightly": (1, "fortnight"), "monthly": (1, "month"),
            "quarterly": (1, "quarter"), "yearly": (1, "year"), "annually": (1, "year"),
            "biennially": (2, "year")}
_ADVERB_RE = re.compile(rf"{_LEFT}(?:(?P<odd>(?:bi|semi)-?(?:weekly|monthly|annually))"
                        rf"|(?P<adverb>{'|'.join(_ADVERBS)})){_RIGHT}")
_EVERY_RE = re.compile(rf"{_LEFT}(?:every|each)[ \t]+")
# "every other week", "every second Friday", "every 3rd day", "every single day"; a vague
# count ("every few days") is a schedule of its own.
_STEP_RE = re.compile(
    r"(?:(?P<step>other|single|second|third|fourth|fifth|sixth|\d{1,3}(?:st|nd|rd|th))"
    r"|(?P<vague>few|couple[ \t]+of|several))[ \t]+")
_STEPS = {**qty.ORDINAL_WORDS, "other": 2, "single": 1}
_MORE_DAYS_RE = re.compile(
    r"(?:[ \t]*,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or)[ \t]+)(?:(?:every|each|on)[ \t]+)?"
    rf"(?P<day>{'|'.join(_DAYS)})s?{_RIGHT}")
# The count of a schedule: "once", "twice", "thrice", "3 times", "three times", "3x".
_COUNT_RE = re.compile(rf"{_LEFT}(?:(?P<word>once|twice|thrice)|(?P<number>[^\W_][\w-]*)"
                       r"[ \t]+times|(?P<digits>\d{1,3})[ \t]?x)[ \t]+")
_PER_UNIT_RE = re.compile(r"(?:a|an|per)[ \t]+")
_PLURAL_RE = re.compile(rf"{_LEFT}(?P<day>{'|'.join(_DAYS)}|weekend|weekday)s{_RIGHT}")
# Words that make a plural day a number of days ("three Fridays", "the Fridays in March").
_SOME_DAYS = frozenset({"the", "these", "those", "both", "few", "several", "couple", "some"})
# A schedule word before a noun names a kind of thing ("the weekly report", "daily standups");
# "on a weekly basis" and "at weekly intervals" are schedules all the same. Words that may
# follow a schedule in its clause ("weekly to the managers", "daily at 06:00", "nightly
# unless the queue is empty"); any other word is a noun it names a kind of.
_SCHEDULE_NOUNS = frozenset({"basis", "interval", "intervals"})
_ADVERBIAL_NEXT = frozenset(_DAYS) | frozenset(re.findall(r"\S+", """
a an the this that these those it its they them their we our you your i me my he him his she
her each every all any both some no and or but nor so yet then while whereas although though
unless whether if when where because once than at on in by for with from to into onto about
as of over under via within without after before during until till since across between
against toward towards upon among through throughout inside outside around near per is are
was were be been being am do does did have has had can could will would should shall may
might must not never always also only just still even ever too very again already now here
there instead rather either neither starting beginning including excluding except
thereafter henceforth afterwards afterward regardless whenever wherever noon midday midnight
"""))
# A schedule word given as a value is no schedule of the action ("change the cadence from
# weekly to monthly", "keep it as daily", "cadence: weekly", "schedule=nightly").
_VALUE_BEFORE = frozenset({"to", "from", "into", "as"})
_ASSIGNED_RE = re.compile(r"[=:][ \t]*$")
_FOLLOWING_RE = re.compile(r"[ \t]+([^\W\d_][\w'-]*)")
_SPACES_RE = re.compile(r"[ \t]+")
_QUOTES = ('"', "`", "'")
_NumberAt = Callable[[int], "lex.Literal | None"]


def _length(word: str, times: int = 1, *, vague: bool = False
            ) -> tuple[str, str | None] | None:
    """``(length, the day it falls on)`` of ``times`` of the unit ``word`` ("86400s")."""
    base, count, falls = _CYCLES.get(" ".join(word.split()), (word, 1, None))
    found = qty.unit(base)
    if found is None or found[0] not in _TIME_DIMS:
        return None
    dim, factor = found
    return (f"{'~' if vague else ''}{qty.text(factor * count * times)}"
            f"{'s' if dim == 'time' else 'mo'}"), falls


def _schedule(count: int, length: str, falls: Iterable[str]) -> frozenset[str]:
    base = f"recur:{count}/{length}"
    keys = {base}
    for day in falls:
        keys.add(f"{base}@{day}")
        if day in _DAYS:
            keys.add("day:" + day)
        elif day == "weekend":
            keys.add("weekend")
    return frozenset(keys)


def _attributive(low: str, end: int) -> bool:
    """A noun follows ``end`` ("a second reviewer", "daily standups")."""
    nxt = _FOLLOWING_RE.match(low, end)
    return nxt is not None and nxt.group(1) not in _ADVERBIAL_NEXT


def _label(low: str, start: int, end: int, *, joined: bool = True) -> bool:
    """The adverb at ``[start, end)`` names a kind of thing or a value: after a determiner
    ("the weekly report"), before a noun ("weekly reports", "daily and weekly reports"),
    quoted on its own ('the "weekly" policy'), possessive, or assigned to a setting ("set the
    retention policy to weekly", "cadence: monthly")."""
    if (low[start - 1:start] in _QUOTES and low[end:end + 1] in _QUOTES) or low.startswith(
            "'s", end) or _ASSIGNED_RE.search(low, max(0, start - 8), start):
        return True
    nxt = _FOLLOWING_RE.match(low, end)
    word = nxt.group(1) if nxt is not None else ""
    if word in _SCHEDULE_NOUNS:
        return False
    before = _WORD_BEFORE_RE.search(low, max(0, start - 24), start)
    if before is not None and (before.group(1) in _ATTRIBUTIVE
                               or before.group(1) in _VALUE_BEFORE):
        return True
    if joined and nxt is not None and word in ("and", "or"):
        gap = _SPACES_RE.match(low, nxt.end())
        other = _ADVERB_RE.match(low, gap.end()) if gap is not None else None
        if other is not None and _label(low, other.start(), other.end(), joined=False):
            return True
    return bool(word) and word not in _ADVERBIAL_NEXT


def _unit_at(low: str, pos: int, times: int = 1, *, vague: bool = False
             ) -> tuple[str, str | None, int] | None:
    """``(length, day, end)`` of a unit of a schedule at ``pos`` ("week", "Friday", "days")."""
    unit = _CYCLE_RE.match(low, pos)
    if unit is None or low.startswith("'s", unit.end()):
        return None  # "each day's orders" names the orders
    word = unit.group("cycle")
    if word == "second" and times == 1 and _attributive(low, unit.end()):
        return None  # "once a second reviewer", "every second reviewer"
    got = _length(word, times, vague=vague)
    return None if got is None else (*got, unit.end())


def _cycle(low: str, pos: int, number_at: _NumberAt) -> tuple[str, frozenset[str], int] | None:
    """``(length, days, end)`` of what "every" or "each" counts from ``pos`` ("day", "other
    week", "3 days", "two weeks", "10 business days", "Monday and Thursday")."""
    step = _STEP_RE.match(low, pos)
    times, vague = 1, False
    if step is not None:
        word = step.group("step")
        vague = word is None
        times = 1 if word is None else int(word[:-2]) if word[0].isdigit() else _STEPS[word]
    got = _unit_at(low, pos if step is None else step.end(), times, vague=vague)
    if got is not None:
        length, falls, end = got
        days = {falls} if falls else set()
        while falls in _DAYS and (more := _MORE_DAYS_RE.match(low, end)) is not None:
            days.add(more.group("day"))
            end = more.end()
        return length, frozenset(days), end
    lit = None if step is not None else number_at(pos)
    if lit is None:
        return None  # "every other team", "every second reviewer", "every vendor"
    if lit.kind == "quantity" and lit.dim in _TIME_DIMS:  # "every 3 days", "every two weeks"
        value = lit.key.split(":", 2)[2]
        return f"{value}{'s' if lit.dim == 'time' else 'mo'}", frozenset(), lit.end
    stop = qty.worded_time(low, lit.end) if lit.kind == "number" else None
    if stop is None:
        return None  # "every 3 builds"
    return f"{lit.written}{_worded_unit(low[lit.end:stop])}", frozenset(), stop  # business days


def _count(m: re.Match[str], number_at: _NumberAt) -> int | None:
    if m.group("word"):
        return qty.COUNT_WORDS[m.group("word")]
    digits = m.group("digits") or m.group("number")
    if digits.isdigit():
        return int(digits) if len(digits) <= 6 else None
    lit = number_at(m.start("number"))  # "three times", "twenty-four times"
    written = lit.written if lit is not None and lit.kind == "number" else None
    return int(written) if written and written.isdigit() else None


def _counted(low: str, pos: int, number_at: _NumberAt) -> tuple[str, frozenset[str], int] | None:
    """The schedule a count at ``pos`` counts in: "a week", "per day", "every two weeks",
    "daily" ("twice a week", "3 times per day", "once every two weeks", "twice daily")."""
    per = _PER_UNIT_RE.match(low, pos)
    if per is not None:
        got = _unit_at(low, per.end())
        return None if got is None else (got[0], frozenset(filter(None, [got[1]])), got[2])
    every = _EVERY_RE.match(low, pos)
    if every is not None:
        return _cycle(low, every.end(), number_at)
    adverb = _ADVERB_RE.match(low, pos)
    if adverb is None or adverb.group("adverb") is None or _attributive(low, adverb.end()):
        return None
    length, falls = _length(*reversed(_ADVERBS[adverb.group("adverb")])) or ("", None)
    return length, frozenset(filter(None, [falls])), adverb.end()


@lru_cache(maxsize=16384)
def recurrences(text: str) -> tuple[Recurrence, ...]:
    """How often an action repeats in ``text``, phrase by phrase, in order.

    An adverb ("hourly", "daily", "nightly", "weekly", "fortnightly", "monthly", "quarterly",
    "annually"), "every" or "each" with a unit, a day or a number of units ("every month",
    "each quarter", "every other day", "every second Friday", "every 3 days", "every
    morning"), a count with its rate ("once a day", "twice a week", "three times per year",
    "once every two weeks", "twice daily") and a plural named day ("on Fridays", "on
    weekends"). Schedules joined by "and", "or", "on" or a comma are one phrase ("on Mondays
    and Thursdays", "weekly on Fridays"). A label ("the weekly report", "daily standups"), a
    path, flag or identifier ("src/weekly.py", "--daily"), a data rate ("500 MB per month"),
    a duration ("for a month"), a deadline ("by the end of the month"), a distributive "for
    every day of delay", a number of days ("three Fridays") and one named day ("on Friday")
    are none. Offsets index ``text`` as :func:`orders` gives them.
    """
    text = lex.plain_emphasis(lex.normalize(text or ""))
    low = lex.fold(text)
    read: dict[int, lex.Literal] | None = None

    def number_at(pos: int) -> lex.Literal | None:
        """The number or quantity starting at ``pos`` (the literals are read once, if asked)."""
        nonlocal read
        if read is None:
            read = {}
            for lit in lex.hard_literals(text):
                if lit.kind in ("number", "quantity"):
                    read.setdefault(lit.start, lit)
        return read.get(pos)

    spans: list[tuple[int, int, frozenset[str]]] = []
    for m in _COUNT_RE.finditer(low):
        count = _count(m, number_at)
        got = _counted(low, m.end(), number_at) if count else None
        if got is not None and count:
            spans.append((m.start(), got[2], _schedule(count, got[0], got[1])))
    for m in _EVERY_RE.finditer(low):
        before = _WORD_BEFORE_RE.search(low, max(0, m.start() - 24), m.start())
        if before is not None and before.group(1) in ("for", "per"):
            continue  # "for every day of delay": a rate of a charge, not a schedule
        got = _cycle(low, m.end(), number_at)
        if got is not None:
            spans.append((m.start(), got[2], _schedule(1, got[0], got[1])))
    for m in _ADVERB_RE.finditer(low):
        if _label(low, m.start(), m.end()):
            continue
        if m.group("odd"):
            spans.append((m.start(), m.end(), frozenset({"recur:" + m.group("odd").replace(
                "-", "")})))
            continue
        length, falls = _length(*reversed(_ADVERBS[m.group("adverb")])) or ("", None)
        spans.append((m.start(), m.end(), _schedule(1, length, filter(None, [falls]))))
    for m in _PLURAL_RE.finditer(low):
        before = _WORD_BEFORE_RE.search(low, max(0, m.start() - 24), m.start())
        if before is not None and (before.group(1) in _SOME_DAYS or before.group(1).isdigit()
                                   or number_at(before.start(1)) is not None):
            continue  # "three Fridays", "the Fridays in March": days, not a schedule
        length, falls = _length(m.group("day")) or ("", None)
        spans.append((m.start(), m.end(), _schedule(1, length, filter(None, [falls]))))
    spans.sort(key=lambda span: (span[0], -span[1]))
    out: list[Recurrence] = []
    last = -1
    for start, end, keys in spans:
        if start < last:
            continue  # inside a longer phrase ("once every two weeks", "Monday and Thursdays")
        last = end
        if out and _JOIN_RE.fullmatch(low, out[-1].end, start):
            prev = out[-1]
            out[-1] = Recurrence(prev.keys | keys, text[prev.start:end], prev.start, end)
        else:
            out.append(Recurrence(keys, text[start:end], start, end))
    return tuple(out)


# -- a whole time limit kept, dropped or invented -------------------------------------------
# A number of time units is a limit when it is bounded as a window ("within 10 business
# days") or placed against an event ("after 30 seconds", "3 days after the monthly close").
# Any other time value (a duration "for 10 days", a point "in 10 days", a period "every 10
# days") may keep or cite a window's value: the value checks of
# :mod:`aitopsy.policy.support` compare its role ("within 10 days" is not "after 10 days").
_WINDOW_WORDS = frozenset({"after", "following", "before", "later", "earlier", "prior"})
_TIME_DIMS = frozenset({"time", "calendar"})
_WORD_BEFORE_RE = re.compile(r"(\w+)[ \t]+$")
_WORD_AFTER_RE = re.compile(r"[ \t]+\w+")
# Where one clause ends and the next begins (read on folded text): a semicolon or a colon,
# a comma before a conjunction or a relative pronoun, and a bare coordinating conjunction
# ("send the report by Friday and archive the receipts").
_CLAUSE_CUT_RE = re.compile(
    r"[;:](?=\s|$)"
    r"|,(?=\s+(?:and|but|or|nor|so|yet|then|while|whereas|although|though|which|who|whom"
    r"|whose|where)\b)"
    r"|\s(?=(?:and|or|but|nor|while|whereas|then|although|though|plus)\s)")
# A leading adverbial and the comma closing it ("After the outage on Friday, we ...", "When
# the audit closes, ...", "In src/x.py, ..."): a time inside it dates that clause only.
_LEADING_RE = re.compile(
    r"[\W_]*(?:after|before|when|whenever|while|whilst|once|since|during|following|until"
    r"|till|if|unless|as|because|although|though|in|on|at|from|for|with|without|upon)\s"
    r"[^,;:]*,(?=\s)")
# A coordinated object right before a limit that closes its clause ("Send the report and
# the invoice by Friday"): a determiner and one word hold no verb of their own, so the limit
# belongs to the one action of both objects and the conjunction is no clause boundary. A
# longer conjunct ("and the clerk files by Friday", "and archive the receipts by Friday")
# may be a clause of its own and keeps its cut.
_OBJECT_CONJUNCT_RE = re.compile(
    r"(?:,\s*|\s+)(?:and|or|plus)\s+(?:the|a|an|this|these|those|our|your|their|its|his|her"
    r"|my|both|each|every|all|any|some)\s+[^\W\d_][\w'-]*\s+$")
_CONJUNCT_SPAN = 64
_TRAILER_RE = re.compile(r"(?:\s*,?\s*at\s+the\s+(?:latest|earliest)(?![\w-]))?[\"')\]*_`]*")
_CLOSING = " \t\n.!?\"')]*_`"


def _closes(low: str, end: int, cuts: set[int]) -> bool:
    """Only closing punctuation ("at the latest" first) or a clause cut follows ``end``."""
    rest = _TRAILER_RE.match(low, end)
    j = end if rest is None else rest.end()
    if not low[j:].strip(_CLOSING):
        return True
    k = j
    while k < len(low) and low[k].isspace():
        k += 1
    return any(j <= c <= k for c in cuts)


class _Limit(NamedTuple):
    keys: frozenset[str]  # "day:friday", "clock:12:00", "time:qty:time:172800", ...
    text: str  # as written, order words included ("by noon on Friday")
    start: int  # offsets in the normalized text
    end: int
    # "phrase" (named times), "thing" (a phrase naming a thing: "the Friday courier"),
    # "window" ("within 10 business days", "after 30 seconds"), "value" (another time),
    # "recurrence" ("every month", "twice a week", "on Fridays", :func:`recurrences`) or
    # "rate" (a rate denominator, "500 MB per month": it may cite a recurrence, never needs one)
    kind: str
    # a plain point in time, which may date a reported event ("on Monday", "last month"):
    # a phrase without an order, a range, a target or a time ahead (:func:`_point`)
    point: bool = False


# Limits that bind their clause: a restatement keeps them and never invents them.
_BINDING = frozenset({"phrase", "window", "recurrence"})


class _Bound(NamedTuple):
    limit: _Limit
    host: frozenset[str]  # content stems and values of the clause the limit binds
    own: frozenset[str]  # those no other clause of the sentence has (else all of them)
    lo: int  # the span of the sentence the limit binds: its clause or the whole sentence
    hi: int
    opens: bool  # the limit opens the sentence and binds all of it ("On Monday, ...")


def _worded_unit(text: str) -> str:
    """The unit of time a bare number counts: "business days" and "working days" are one."""
    words = lex.fold(text).split()
    if len(words) == 1:  # "weekdays", "workdays"
        return "business:day"
    kind = "business" if words[0] == "working" else words[0]
    return f"{kind}:{lex.stem(words[-1])}"


def _time_value(sent: lex.Sentence, lit: lex.Literal) -> _Limit | None:
    """``lit`` as a number of time units: a ``window`` when ``sent`` bounds it ("within 10
    business days") or places it against an event ("after 30 seconds", "3 days after the
    close"), else a ``value``; ``None`` for any other literal."""
    if lit.kind == "quantity" and lit.dim in _TIME_DIMS:
        end, key = lit.end, f"time:{lit.key}"
    elif lit.kind == "number":
        unit_end = qty.worded_time(sent.text, lit.end)
        if unit_end is None:
            return None
        end, key = unit_end, f"time:{lit.key}:{_worded_unit(sent.text[lit.end:unit_end])}"
    else:
        return None
    low = lex.fold(sent.text)
    start, kind = lit.start, "value"
    span = lex.comparator_span(sent, lit)
    if span is not None:
        if low[span[0]:span[1]] == "within":
            start, kind = span[0], "window"
    elif (word := lex.time_relation(sent, lit)) in _WINDOW_WORDS:
        kind = "window"
        before = _WORD_BEFORE_RE.search(low, max(0, lit.start - 24), lit.start)
        if before is not None and before.group(1) == word:
            start = before.start(1)
        elif (after := _WORD_AFTER_RE.match(low, end)) is not None:
            end = after.end()  # "3 days after the monthly close"
    return _Limit(frozenset({key}), sent.text[start:end], start, end, kind)


def _rate(lit: lex.Literal) -> _Limit | None:
    """A rate denominator of time ("per month", "40 calls/hour") as the schedule it may cite."""
    kind, _sep, value = lit.key[4:].partition(":") if lit.kind == "per" else ("", "", "")
    if kind not in _TIME_DIMS:
        return None
    return _Limit(frozenset({f"recur:1/{value}{'s' if kind == 'time' else 'mo'}"}),
                  lit.surface, lit.start, lit.end, "rate")


# Words before a time (and its determiners) that make it the target of a change or a plan
# rather than the date of an event ("moved the release to Friday", "booked the room for
# Monday", "postponed it to the next week").
_TARGETS = frozenset({"to", "for", "into", "onto", "toward", "towards"})
_TARGET_RE = re.compile(
    r"(\w+)[ \t]+(?:(?:the|this|that|next|coming|upcoming|following)[ \t]+){0,2}$")


def _point(low: str, found: TimeOrder) -> bool:
    """``found`` is a plain point in time ("on Monday", "at noon", "last month"): no order
    ("by Friday", "after midnight"), no range ("Monday to Friday"), no target ("moved the
    release to Friday") and nothing ahead of a report ("tomorrow", "next week"), though a
    period after an event is no such time ("the following week", "the next month")."""
    if found.order != "at" or found.thing or _RANGE_RE.search(low, found.start, found.end):
        return False
    before = _WORD_BEFORE_RE.search(low, max(0, found.start - 24), found.start)
    if "rel:tomorrow" in found.keys or (
            any(key.endswith(":next") for key in found.keys)
            and (before is None or before.group(1) != "the")
            and "following" not in low[found.start:found.end]):
        return False
    target = _TARGET_RE.search(low, max(0, found.start - 48), found.start)
    return target is None or target.group(1) not in _TARGETS


@lru_cache(maxsize=8192)
def _limits(sent: lex.Sentence) -> tuple[_Limit, ...]:
    """Phrases of named times, numbers of time units and schedules in ``sent``, in order."""
    low = lex.fold(sent.text)
    found = [_Limit(o.keys, o.text, o.start, o.end, "thing" if o.thing else "phrase",
                    _point(low, o)) for o in orders(sent.text)]
    found += [v for v in (_time_value(sent, lit) for lit in sent.literals) if v is not None]
    found += [_Limit(r.keys, r.text, r.start, r.end, "recurrence")
              for r in recurrences(sent.text)]
    found += [r for r in (_rate(lit) for lit in sent.literals) if r is not None]
    return tuple(sorted(found, key=lambda lim: lim.start))


def _merged(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


@lru_cache(maxsize=8192)
def _token_key(tok: lex.Token, low: str) -> str:
    """The key of a word in a clause: an occurrence count ("ran twice", "failed once on
    Monday") is the value evidence reads (``num:2``), so a statement and the sentence it
    quotes name the same count; a temporal "once" ("once payroll closes") is no key."""
    if tok.text in qty.COUNT_WORDS:
        if tok.text == "once" and not qty.counted_once(low, tok.end):
            return tok.stem if tok.content else ""
        return lex.evidence_number_key(tok.text) or tok.stem
    return tok.stem


# Each occurrence count asks for its own time. Reuse the immutable clause map
# across those lookups without retaining a large history of long sentences.
@lru_cache(maxsize=32)
def _bounds(sent: lex.Sentence) -> tuple[tuple[_Bound, ...], frozenset[str]]:
    """Each limit of ``sent`` with the clause it binds, and every key of ``sent``.

    Keys are the content stems and values outside the words that name a time ("friday",
    "noon", "deadline", "within 10 business days", "every month"), so no clause is restated
    by its time alone. A limit that opens the sentence ("By Friday, ...", "Every month, ...")
    or stands in a clause of its own binds the whole sentence, and a limit after a
    coordinated object binds both objects ("Send the report and the invoice by Friday",
    :data:`_OBJECT_CONJUNCT_RE`). A subject or a closing place that coordinated clauses
    share is no clause's own key (:func:`_carried`), so a repeated action keeps the time of
    its own object ("visited the warehouse on Monday and visited the factory on Thursday").
    """
    limits = _limits(sent)
    text = sent.text
    low = lex.fold(text)
    timed = _merged([(a.start, a.end) for a in _atoms(text, low)]
                    + [(lim.start, lim.end) for lim in limits
                       if lim.kind in ("window", "value", "recurrence")])
    starts = [a for a, _b in timed]

    def free(lo: int, hi: int) -> bool:
        k = bisect_left(starts, hi) - 1
        return k < 0 or timed[k][1] <= lo

    elems = sorted([(t.start, key) for t in sent.tokens
                    if (t.content or t.text in qty.COUNT_WORDS) and free(t.start, t.end)
                    for key in (_token_key(t, low),) if key]
                   + [(lit.start, lit.key) for lit in sent.literals
                      if free(lit.start, lit.end)])
    at = [pos for pos, _key in elems]
    edges, _lead = _clause_edges(sent)
    clauses = [frozenset(key for _pos, key in elems[bisect_left(at, lo):bisect_left(at, hi)])
               for lo, hi in pairwise(edges)]
    carried = _carried(sent, edges, elems, limits)
    clauses = [keys | carried.get(c, frozenset()) for c, keys in enumerate(clauses)]
    whole = frozenset().union(*clauses)
    seen = Counter(key for keys in clauses for key in keys)
    described = _descriptions(sent)
    subject = _subject_span(sent)
    out: list[_Bound] = []
    for lim in limits:
        k = bisect_right(edges, lim.start) - 1
        host = clauses[k]
        # A description of the subject with no content word of its own ("The copy I made on
        # Friday expired ...") still dates only itself, never the whole sentence.
        inside = subject is not None and subject[0] <= edges[k] and lim.end <= subject[1]
        if (not host and not inside) or bisect_left(at, lim.start) == 0:
            out.append(_Bound(lim, whole, whole, 0, len(text), True))
        else:
            hi = min(edges[k + 1], len(text))
            shared = _shared(sent, edges[k], lim.end, hi) if edges[k] in described else (
                frozenset())
            own = frozenset(key for key in host if seen[key] == 1 and key not in shared)
            out.append(_Bound(lim, host, own or (host - shared) or host, edges[k], hi, False))
    return tuple(out), whole


def _carried(sent: lex.Sentence, edges: Sequence[int], elems: Sequence[tuple[int, str]],
             limits: Sequence[_Limit]) -> dict[int, frozenset[str]]:
    """Keys a clause shares with the others without writing them, by clause index.

    A clause that opens with a conjunction and its verb goes on with the subject of the one
    before ("The driver visited the warehouse on Monday | and visited the factory on
    Thursday"), so that subject names both events: the verb is the one the earlier clause
    repeats ("paid the landlord ... and paid the electrician") or one shaped like a past
    form after its first verb ("departed ... and arrived"). A place that closes a sentence of
    coordinated, separately timed clauses ("... on Thursday in src/route.py") locates them
    all. Neither then tells one event from the other, so neither is a clause's own key and
    only the words each clause adds (its object or its destination) tie a restatement to its
    time. Linear in the words of ``sent``."""
    words = _words(sent)
    toks = words.toks
    events = frozenset(_events(sent))
    at = [pos for pos, _key in elems]
    out: dict[int, frozenset[str]] = {}
    subject: frozenset[str] = frozenset()
    for c in range(1, len(edges) - 1):
        first = bisect_left(words.at, edges[c])
        verb = _conjoined_verb(words, first, bisect_left(words.at, edges[c + 1]))
        if verb is None:
            subject = frozenset()
            head = _gapped(sent, edges, c, elems, at)
            if head:
                out[c] = head
            continue
        if not subject:  # the clause before has a subject of its own
            before = bisect_left(words.at, edges[c - 1])
            j = next((i for i in range(before, first) if toks[i].stem == toks[verb].stem),
                     None)
            if j is None and _past_shape(toks[verb].text):
                j = _verb_of(words, events, before, first)
            if j is None or j == before:
                continue
            subject = frozenset(key for _pos, key in
                                elems[bisect_left(at, edges[c - 1]):bisect_left(at, toks[j].start)])
        out[c] = subject
    timed = [c for c in range(len(edges) - 1) if any(
        lim.kind in _BINDING and edges[c] <= lim.start < edges[c + 1] for lim in limits)]
    last = len(edges) - 2
    opener = bisect_left(words.at, edges[last])
    if len(timed) > 1 and last in timed and opener < len(toks) and (
            toks[opener].text in _CONJUNCTIONS):
        after = max(lim.end for lim in limits)
        place = frozenset(lit.key for lit in sent.literals
                          if lit.kind in lex.ANCHOR_KINDS and lit.start >= after
                          and not sent.text[lit.end:].strip(_CLOSING))
        if place:
            for c in timed:
                out[c] = out.get(c, frozenset()) | place
    return out


def _phrase(words: _Words, events: frozenset[int], j: int, stop: int) -> int:
    """Where the noun phrase that word ``j`` opens ends, before word ``stop`` at the latest:
    its opener (a determiner, a preposition, a number) and the nominal words after it, up to
    a preposition, a time, a conjunction, a break or a word read as a verb."""
    toks = words.toks
    k = j + 1
    while k < stop:
        tok = toks[k]
        if (tok.start in words.timed or tok.start in words.limited or k in events
                or tok.text in _PREPOSITIONS or tok.text in _CONJUNCTIONS
                or tok.text in _PAST_AUX or tok.text in _PRESENT_AUX or _past_shape(tok.text)
                or words.left(k).kind not in ("word", "number")):
            break
        k += 1
    return k


def _first_in(starts: Sequence[int], lo: int, hi: int) -> int | None:
    """The first of the sorted ``starts`` in ``[lo, hi)``, else ``None``."""
    k = bisect_left(starts, lo)
    return starts[k] if k < len(starts) and starts[k] < hi else None


@lru_cache(maxsize=8192)
def _gaps(sent: lex.Sentence) -> dict[int, tuple[int, int]]:
    """Each gapped conjunct of ``sent`` (:func:`_gap`), by where its clause begins, with the
    span of the phrase it stands for. Linear in the words of ``sent``; the result is
    shared, never changed."""
    words = _words(sent)
    events = frozenset(_events(sent))
    edges, _lead = _clause_edges(sent)
    starts = [lim.start for lim in _limits(sent) if lim.kind in _BINDING]
    out: dict[int, tuple[int, int]] = {}
    for c in range(1, len(edges) - 1):
        span = _gap(words, events, edges, c, starts)
        if span is not None:
            out[edges[c]] = span
    return out


@lru_cache(maxsize=8192)
def timed_object_joins(sent: lex.Sentence) -> frozenset[int]:
    """Where (offsets in the normalized text) each "and" that joins a separately timed
    object of one shared verb begins ("The clerk moved the inspection to Tuesday and the
    review to Friday": the "and"; :func:`_gap`). Never an "or", a conjunction before a
    predicate of its own ("and file the letter on Wednesday") or a list that shares one
    deadline ("Send the report and the invoice by Friday")."""
    words = _words(sent)
    out = set()
    for lo in _gaps(sent):
        k = bisect_left(words.at, lo)
        if k < len(words.toks) and words.toks[k].text == "and":
            out.add(words.toks[k].start)
    return frozenset(out)


@lru_cache(maxsize=8192)
def _gap_pairs(sent: lex.Sentence) -> frozenset[int]:
    """Where each clause of a gapped pair begins: every gapped conjunct and the clause it
    shares its subject and verb with (:func:`_gaps`)."""
    gaps = _gaps(sent)
    if not gaps:
        return frozenset()
    edges, _lead = _clause_edges(sent)
    return frozenset(gaps) | frozenset(edges[bisect_left(edges, lo) - 1] for lo in gaps)


def _gap(words: _Words, events: frozenset[int], edges: Sequence[int], c: int,
         starts: Sequence[int]) -> tuple[int, int] | None:
    """When clause ``c`` is a gapped conjunct, the span of the phrase it stands for in the
    clause before; ``None`` for any other clause.

    A gapped conjunct is a conjunction, then a noun phrase (or a phrase of a preposition)
    and a time of its own with no verb between them ("The clerk moved the inspection to
    Tuesday | and the review to Friday", "Send the notes on Monday | and the letter on
    Wednesday", "The forms were filed on Monday | and the invoices on Friday"); the clause
    before has a time of its own too. Its phrase stands for the one opened by the same word
    in the clause before, right after a word that is no preposition or determiner (its
    verb) or else opening that clause (its subject). Everything else of the clause before
    (its subject, its verb, a detail after the object) is shared with the gapped conjunct.
    ``starts`` are where the binding limits of the sentence begin, in order. Linear in the
    words of the two clauses."""
    toks = words.toks
    first = bisect_left(words.at, edges[c])
    stop = bisect_left(words.at, edges[c + 1])
    if first + 1 >= stop or toks[first].text not in _JOINED or (
            words.right(first).kind != "word"):
        return None
    mine = _first_in(starts, edges[c], edges[c + 1])
    theirs = _first_in(starts, edges[c - 1], edges[c])
    if mine is None or theirs is None:
        return None
    w = first + 1
    opener = toks[w].text
    if toks[w].start in words.timed or (opener not in _CONTACT and opener not in _PREPOSITIONS):
        return None
    timed = bisect_left(words.at, mine)
    k = _phrase(words, events, w, timed)
    if k == w + 1 or any(toks[i].text not in _PREPOSITIONS for i in range(k, timed)):
        return None  # no noun, or a verb of its own before the time
    lo = bisect_left(words.at, edges[c - 1])
    hi = bisect_left(words.at, theirs)
    j = next((j for j in range(lo + 1, hi) if toks[j].text == opener
              and words.left(j).kind == "word" and toks[j - 1].text not in _PREPOSITIONS
              and toks[j - 1].text not in _CONTACT and toks[j].start not in words.timed),
             lo if lo < hi and toks[lo].text == opener else None)
    if j is None:
        return None
    end = _phrase(words, events, j, hi)
    if end == j + 1:
        return None
    return toks[j].start, toks[end].start if end < len(toks) else edges[c]


def _gapped(sent: lex.Sentence, edges: Sequence[int], c: int,
            elems: Sequence[tuple[int, str]], at: Sequence[int]) -> frozenset[str]:
    """The keys a gapped clause ``c`` shares, unwritten, with the clause before
    (:func:`_gap`): every key of that clause outside the phrase the conjunct stands for, so
    only the objects tell the two times apart. Empty for any other clause."""
    span = _gaps(sent).get(edges[c])
    if span is None:
        return frozenset()
    return frozenset(key for _pos, key in elems[bisect_left(at, edges[c - 1]):
                                                bisect_left(at, edges[c])]
                     if not span[0] <= _pos < span[1])


def _shared(sent: lex.Sentence, lo: int, after: int, hi: int) -> frozenset[str]:
    """Keys of a description opening at ``lo`` that may as well belong to the clause it
    hangs from, so they alone do not restate it: a place after its time when it ends the
    sentence ("Send the form we reviewed on Monday in src/forms.py") and a bare plural
    subject, which may be the head of the object before it ("Send the error logs reviewed
    on Monday": a compound, or the logs reviewed the error)."""
    out = {lit.key for lit in sent.literals
           if hi == len(sent.text) and lit.kind in lex.ANCHOR_KINDS and after <= lit.start < hi}
    if lo in contact_starts(sent):
        out.update(tok.stem for tok in sent.tokens if tok.start == lo
                   and tok.text not in _CONTACT and tok.text not in _NOMINATIVE)
    return frozenset(out)


def _descriptions(sent: lex.Sentence) -> frozenset[int]:
    """Where a description of a noun opens: a relative word ("that we reviewed") or the
    subject of one without it (:func:`contact_starts`)."""
    return contact_starts(sent) | frozenset(
        tok.start for tok in sent.tokens if tok.text in _RELATIVES)


@lru_cache(maxsize=8192)
def _subject_span(sent: lex.Sentence) -> tuple[int, int] | None:
    """:func:`aitopsy.policy.support_main_clause.subject_span`, read once per sentence."""
    from aitopsy.policy import support_main_clause  # it reads this module's helpers

    return support_main_clause.subject_span(sent)


@lru_cache(maxsize=8192)
def _clause_edges(sent: lex.Sentence) -> tuple[tuple[int, ...], int]:
    """Where the clauses of ``sent`` begin, its length + 1 last, and the comma that closes
    a leading adverbial ("When the import failed on Monday, ..."; ``-1`` without one).

    Clauses are cut as :func:`_bounds` describes, never inside a limit, and a coordinated
    object before a limit that closes its clause is no clause of its own. A description of
    the opening subject before its verb, with or without its commas, brackets or dashes
    (:func:`aitopsy.policy.support_main_clause.subject_span`: "The clerk who reviewed the
    draft by Monday sends ..."), is a clause of its own on both sides, so its time dates
    the description and the main clause after it keeps only its own.
    """
    limits = _limits(sent)
    low = lex.fold(sent.text)
    cuts = {m.start() for m in _CLAUSE_CUT_RE.finditer(low)}
    lead = _LEADING_RE.match(low)
    if lead is not None:
        cuts.add(lead.end() - 1)
    elif (main := _leading_clause(sent, cuts)) is not None:
        cuts.add(main)
    described = _subject_span(sent)
    if described is not None:
        cuts.update(described)
    cuts |= _opened_clauses(sent, cuts)
    for lim in limits:
        if lim.kind not in _BINDING or not _closes(low, lim.end, cuts):
            continue
        conj = _OBJECT_CONJUNCT_RE.search(low, max(0, lim.start - _CONJUNCT_SPAN), lim.start)
        if conj is None:
            continue
        # A first conjunct with a time of its own makes this one a clause of its own too
        # ("Send the report today and the invoice tomorrow").
        opened = max((c for c in cuts if c < conj.start()), default=0)
        if not any(other.kind != "thing" and opened <= other.start < conj.start()
                   for other in limits):
            cuts -= {c for c in cuts if conj.start() <= c < conj.end()}
    edges = (0, *sorted(c for c in cuts if 0 < c < len(low) and not any(
        lim.start < c < lim.end for lim in limits)), len(low) + 1)
    return edges, (lead.end() - 1 if lead is not None else -1)


# Words that open a relative or a subordinate clause with no comma before it ("the report
# that the auditor reviewed by Friday", "after the auditor checks the draft by Friday"). The
# clause they open must have a predicate of its own (:func:`_clause_follows`), so a
# demonstrative ("send that report"), a time ("after Friday", "after 5 days") or a noun
# phrase ("after the review on Friday") opens none. "as" and "so" open too many phrases.
_CLAUSE_OPENERS = frozenset(re.findall(r"\S+", """
that which who whom whose where after before until till since once when whenever while
whilst because although though whereas unless if
"""))
_PRONOUNS = frozenset({"i", "we", "you", "they", "he", "she", "it"})
_NOUN_SPAN = 4
# A relative clause may leave out "that": a determiner right after a noun phrase opens one
# when a verb follows its noun ("Send the report in src/report.py the auditor reviewed on
# Monday"), never a second object ("Give the auditor the report on Monday").
_CONTACT = frozenset(re.findall(r"\S+", "the a an this these those our your their his her its my"))
# Words that open a leading subordinate clause, which a comma need not close ("After the
# auditor checks the draft by Friday send the form", :func:`_leading_clause`).
_LEADING_OPENERS = frozenset(re.findall(r"\S+", """
after before until till since once when whenever while whilst because although though
whereas unless if
"""))


def _opened_clauses(sent: lex.Sentence, cuts: set[int]) -> set[int]:
    """Where a relative or subordinate clause with a predicate of its own begins, comma or
    not ("Send the report that the auditor reviewed by Friday"): a time inside it binds
    that clause. A relative clause inside the subject before its verb ("The clerk who signs
    the forms sends them on Friday") is not cut, since its end is not read."""
    words = _words(sent)
    toks = words.toks
    contacts = contact_starts(sent)
    out: set[int] = set()
    for k in range(1, len(toks)):
        contact = toks[k].start in contacts
        if not (toks[k].text in _CLAUSE_OPENERS or contact) or words.left(k).kind in (
                "edge", "break", "possessive"):
            continue
        lo = max((c for c in cuts if c < toks[k].start), default=-1)
        if any(lo < c <= toks[k].start for c in cuts if c >= toks[k - 1].end):
            continue  # already cut (", which ...")
        if not (contact or _clause_follows(words, k)):
            continue
        if (contact or toks[k].text in _RELATIVES) and _in_subject(words, lo, k):
            continue
        out.add(toks[k].start)
    return out


def _contact(words: _Words, k: int) -> bool:
    """Word ``k`` is a determiner right after a noun phrase that opens a noun phrase with a
    verb after it ("the report | the auditor approved", "audit logs | the auditor read"),
    or a subject pronoun or a bare plural there whose verb leaves its object out
    (:func:`_speaker`: "the form | we reviewed on Monday", "the report | auditors approved").

    A past verb right after its subject ends no noun phrase: in "The clerk archived | the
    signed invoices the auditor signed" the object opens no description of its own."""
    word = words.toks[k].text
    if word not in _CONTACT and word not in _NOMINATIVE and not _third_person(word):
        return False
    side = words.left(k)
    if (side.kind == "word" and _past_form(words.toks[side.index].text)
            and (subject := words.left(side.index)).kind == "word"
            and words.nominal(subject.index)):
        return False
    if side.kind in ("edge", "break", "possessive") or not _after_noun(words, k):
        return False
    if word in _CONTACT:
        return _followed_by_verb(words, k) or _unchanged_past(words, k)
    return _speaker(words, k)


# Subject pronouns that may open a description right after a noun ("the form we reviewed").
# After a noun "you" can only be a subject: a second object follows a verb ("Send you the
# form"). "it" is also an object ("Give the clerk it") and opens none.
_NOMINATIVE = frozenset({"i", "we", "you", "they", "he", "she"})
_NEGATION = frozenset({"not", "never", "n't"})


def _speaker(words: _Words, k: int) -> bool:
    """Word ``k``, a subject pronoun or a bare plural noun after the object, is the subject
    of a description whose verb leaves its object out: "the form | we reviewed on Monday",
    "the invoice | we should have signed by Friday", "the invoice | she was sent on
    Tuesday", "the safety report | auditors approved in src/jobs.py".

    Auxiliaries, a negation and adverbs may stand before the verb. A bare plural needs a
    determiner before the noun phrase it follows and no plural-shaped word inside that
    phrase ("The clerks archive | reports approved" is a subject and its verb), and its own
    verb must be a past form unless an auxiliary comes first. After the verb comes a
    preposition, a time or the end of the clause, never an object of its own ("Tell the
    clerk we approved the report") or a passive agent ("the logs reviewed by the auditor").
    Bounded: a few words on each side."""
    toks = words.toks
    pronoun = toks[k].text in _NOMINATIVE
    if not pronoun and not (words.nominal(k) and _phrase_before(words, k)):
        return False
    side = words.right(k)
    helped = False
    for _ in range(_NOUN_SPAN):
        if side.kind != "word":
            return False
        word = toks[side.index].text
        if not (word in _PRESENT_AUX or word in _PAST_AUX or word in _NEGATION
                or _adverb(word)):
            break
        helped = True
        side = words.right(side.index)
    else:
        return False
    v = side.index
    verb = toks[v].text
    if (not toks[v].content or toks[v].start in words.timed or verb in _PREPOSITIONS
            or verb in _OBJECTS or verb in _PRESENT_AUX or verb in _PAST_AUX):
        return False
    if not pronoun and not helped and not (_past_shape(verb) or verb in _UNCHANGED_PAST):
        return False
    after = words.right(v)
    if after.kind in ("edge", "comma", "break"):
        return True
    if after.kind != "word":
        return False  # a name or a number right after the verb is its object
    nxt = toks[after.index]
    if nxt.start in words.limited or nxt.start in words.timed:
        return True
    return nxt.text in _PREPOSITIONS and nxt.text != "by"


def _phrase_before(words: _Words, k: int) -> bool:
    """A determiner opens the noun phrase that ends right before word ``k``, and only its
    last noun is shaped like a plural ("the form", "the safety report", "our reports"; not
    "the clerks archive" or "the sales reports")."""
    side = words.left(k)
    for nouns in range(_NOUN_SPAN):
        if side.kind != "word":
            return False
        i = side.index
        word = words.toks[i].text
        if word in _CONTACT:
            return nouns > 0
        if not words.nominal(i) or (nouns and _third_person(word)):
            return False
        side = words.left(i)
    return False


# Verbs whose past is spelled like their present ("the auditor read", "the clerk set"). After
# a singular subject the plain form can only be that past.
_UNCHANGED_PAST = lex.UNCHANGED_PAST


def _unchanged_past(words: _Words, k: int) -> bool:
    """The noun phrase at word ``k`` ends in a singular noun and a verb of
    :data:`_UNCHANGED_PAST` that closes the description: a place or another preposition,
    punctuation or the end of the sentence follows it ("the auditor read in src/jobs.py"),
    never an object of its own. A time limit right after it ("the test set by Friday") is
    left to the clause before."""
    toks = words.toks
    side = words.right(k)
    for nouns in range(_NOUN_SPAN):
        if side.kind != "word":
            return False
        i = side.index
        if nouns and toks[i].text in _UNCHANGED_PAST and not _third_person(toks[i - 1].text):
            after = words.right(i)
            if after.kind == "word":
                nxt = toks[after.index]
                return (nxt.text in _PREPOSITIONS and nxt.start not in words.limited
                        and nxt.start not in words.timed)
            return after.kind in ("edge", "comma", "break")
        if not words.nominal(i):
            return False
        side = words.right(i)
    return False


@lru_cache(maxsize=8192)
def contact_starts(sent: lex.Sentence) -> frozenset[int]:
    """Offsets of the first word of each subject that opens a relative clause without
    "that" after a noun of the object: "the auditor" in "The clerk archived the report the
    auditor approved in src/jobs.py", "the editors" in "Publish the notes the editors
    approve by Thursday".

    The subject is a determiner and a noun phrase right after another noun phrase, with a
    verb after it (:func:`_followed_by_verb`). A second object ("Give the auditor the
    report on Monday"), a noun after a preposition ("to the auditor"), a time ("the report
    this Friday", "the next Monday") and a noun phrase that is still the subject of the
    sentence ("The clerk the auditor hired sends ...") open none. The clause before the
    word is read from the plain clause marks only (:data:`_CLAUSE_CUT_RE`, a leading
    adverbial), never from the clause, role or aside readers, so any of them may call this.
    Pure and memoized; linear in the words of ``sent`` times a bounded look-around.
    """
    words = _words(sent)
    toks = words.toks
    low = lex.fold(sent.text)
    marks = sorted({m.start() for m in _CLAUSE_CUT_RE.finditer(low)}
                   | {lead.end() - 1 for lead in [_LEADING_RE.match(low)] if lead is not None})
    out: set[int] = set()
    for k in range(1, len(toks)):
        if not _contact(words, k):
            continue
        before = bisect_left(marks, toks[k].start)
        if not _in_subject(words, marks[before - 1] if before else -1, k):
            out.add(toks[k].start)
    return frozenset(out)


def _leading_clause(sent: lex.Sentence, cuts: set[int]) -> int | None:
    """Where the main clause begins after a leading relative or subordinate clause that no
    comma closes ("After the auditor checks the draft by Friday send the form", "If the
    vendor confirms the fix by noon close the ticket"): right after the first time limit of
    that clause when a new predicate follows it (a verb, a determiner or a pronoun, never a
    preposition or a conjunction that goes on with the phrase), so the time dates the
    leading clause. ``None`` when the sentence opens otherwise or no such limit is found."""
    words = _words(sent)
    toks = words.toks
    if len(toks) < 3 or toks[0].text not in _LEADING_OPENERS or words.left(0).kind != "edge" \
            or not _clause_follows(words, 0):
        return None
    for lim in _limits(sent):
        if lim.kind not in _BINDING or lim.start <= toks[0].end:
            continue
        if any(c < lim.start for c in cuts):
            return None  # the leading clause already ends before its first limit
        rest = _TRAILER_RE.match(lex.fold(sent.text), lim.end)
        k = bisect_left(words.at, lim.end if rest is None else rest.end())
        if k >= len(toks) or sent.text[lim.end:toks[k].start].strip(_TRANSPARENT):
            return None  # punctuation or the end of the sentence follows the limit
        word = toks[k].text
        if (word in _PREPOSITIONS or word in _CONJUNCTIONS or word in _JOINED
                or toks[k].start in words.timed):
            return None  # the phrase goes on ("by Friday at the office", "and Monday")
        return toks[k].start
    return None


def _finite(words: _Words, i: int) -> bool:
    """Word ``i`` is shaped like a finite verb or an auxiliary ("checks", "reviewed", "is")."""
    word = words.toks[i].text
    return (word in _PRESENT_AUX or word in _PAST_AUX or _past_shape(word)
            or _third_person(word)) and words.toks[i].start not in words.timed


def _past_shape(word: str) -> bool:
    """A past form, or a word shaped like one ("approved", "reviewed")."""
    return _past_form(word) or (len(word) > 4 and word.endswith("ed"))


def _clause_follows(words: _Words, k: int) -> bool:
    """The opener at word ``k`` has a predicate after it: a subject (a pronoun, a name or a
    noun phrase) and a verb ("after we close", "after src/x.py fails", "that the auditor
    reviewed", "after the draft is approved", "after the managers approve the plan"), or a
    relative verb right away ("that expire at midnight", "which was approved")."""
    toks = words.toks
    relative = toks[k].text in _RELATIVES
    side = words.right(k)
    if side.kind == "name":  # "after src/x.py fails": the word after the name
        return side.index >= 0 and _finite(words, side.index)
    if side.kind != "word":
        return False
    i = side.index
    if toks[i].start in words.timed:
        return False  # "that Monday", "after Friday", "since noon"
    if toks[i].text in _PRONOUNS:
        return words.right(i).kind == "word"  # "after we close the shop"
    if relative and _finite(words, i):
        return True  # "which was approved", "who reviews"
    if _followed_by_verb(words, i):
        return True
    # A plain relative verb ("the keys that expire at midnight"); a "that" after no noun is
    # a demonstrative ("Send that report by Friday").
    return relative and toks[i].content and toks[i].text not in _ATTRIBUTIVE and (
        toks[k].text != "that" or _after_noun(words, k))


def _followed_by_verb(words: _Words, i: int) -> bool:
    """A noun phrase starts at word ``i`` and a verb follows it ("the auditor checks", "the
    draft is", "the managers approve the plan")."""
    toks = words.toks
    if toks[i].text in _ATTRIBUTIVE:
        nxt = words.right(i)
        if nxt.kind != "word":
            return False
        i = nxt.index
    for nouns in range(_NOUN_SPAN):
        # A participle immediately after the determiner can modify a plural noun.
        # Read both words of "the signed receipts" before looking for a verb.
        modifier = (nouns == 1 and _past_shape(toks[i - 1].text)
                    and _third_person(toks[i].text))
        if nouns and not modifier and _finite(words, i):
            return True
        if not words.nominal(i):
            return False
        nxt = words.right(i)
        if nxt.kind != "word":
            return False
        plural = _third_person(toks[i].text)
        i = nxt.index
        if plural and toks[i].content and words.nominal(i):
            after = words.right(i)  # a plural subject and a plain verb with an object
            if after.kind in ("name", "number") or (
                    after.kind == "word" and toks[after.index].text in _OBJECTS):
                return True
            # or with a time or a preposition right after it ("after the reports arrive by
            # Friday", "that the auditors review after lunch"); a form in "-ing" or one
            # shaped like a plural noun names a thing ("the managers meeting", "the sales
            # reports")
            if after.kind == "word" and not toks[i].text.endswith("ing") and not (
                    _third_person(toks[i].text)) and (
                    toks[after.index].text in _PREPOSITIONS
                    or toks[after.index].start in words.limited
                    or _bare_object(words, after.index)):
                return True
    return False


def _bare_object(words: _Words, k: int) -> bool:
    """Word ``k`` is a bare noun object that a time limit follows, at once or after one
    preposition ("the auditors review data by Friday", "verify access on Monday"), so the
    plain word before it is a verb of a plural subject. A gerund compound ("the managers
    meeting") or a plural noun ("the sales reports") is no such verb, see the caller."""
    toks = words.toks
    if not words.nominal(k) or toks[k].text in _ATTRIBUTIVE:
        return False
    nxt = words.right(k)
    if nxt.kind != "word":
        return False
    if toks[nxt.index].start in words.limited:
        return True
    if toks[nxt.index].text not in _PREPOSITIONS:
        return False
    text, pos = words.sent.text, toks[nxt.index].end
    gap = text[pos:pos + 8]
    return pos + len(gap) - len(gap.lstrip()) in words.limited


def _after_noun(words: _Words, k: int) -> bool:
    """A noun phrase ends right before word ``k`` ("the keys that", "src/keys.py that")."""
    side = words.left(k)
    if side.kind in ("name", "number"):
        return True
    if side.kind != "word" or not words.nominal(side.index):
        return False
    det = words.left(side.index)
    return det.kind == "word" and (words.toks[det.index].text in _ATTRIBUTIVE
                                   or words.nominal(det.index))


def _in_subject(words: _Words, lo: int, k: int) -> bool:
    """The clause before word ``k`` (from ``lo``) is only a subject: a determiner and its
    noun phrase with no verb yet ("The clerk who ...", "On Tuesday, the clerk who ...")."""
    toks = words.toks
    first = bisect_right(words.at, lo)
    if first >= k or toks[first].text not in _ATTRIBUTIVE:
        return False
    for i in range(first + 1, k):
        word = toks[i].text
        if word in _PRESENT_AUX or word in _PAST_AUX or _past_shape(word):
            return False
        if i > first + 1 and _third_person(word) and toks[i - 1].content:
            return False
    return True


def _negated(sent: lex.Sentence, lim: _Limit) -> bool:
    """``lim`` stands under a negation ("never deploy on Fridays or weekends")."""
    for k, tok in enumerate(sent.tokens):
        if lim.start <= tok.start < lim.end:
            return sent.negated[k]
    return False


# -- a past account and the date of its event ------------------------------------------------
# Words that make a past participle after them an adjective ("the signed timesheets").
_ATTRIBUTIVE = frozenset(re.findall(r"\S+", """
a an the this that these those our your my their its his her some any all each every no both
"""))
# After a preposition a past participle opens a noun phrase ("to registered managers", "for
# closed accounts"); after a present auxiliary, a copula or a subordinator it names a state
# ("is signed", "remains closed", "when deployed").
_PREPOSITIONS = frozenset(re.findall(r"\S+", """
about above across after against along alongside amid among amongst around as at atop
before behind below beneath beside besides between beyond by despite down during except
for from in inside into like near of off on onto out outside over per since through
throughout till to toward towards under underneath unlike until up upon via with within
without
"""))
_PRESENT_AUX = frozenset(re.findall(r"\S+", """
is are am be been being get gets getting has have having will would can could should must
may might shall do does become becomes stay stays remain remains keep keeps seem seems look
looks appear appears feel feels sound sounds go goes come comes isn't aren't hasn't haven't
won't wouldn't can't cannot couldn't shouldn't mustn't doesn't don't
"""))
_STATE_BEFORE = _PRESENT_AUX | frozenset(re.findall(r"\S+", """
when whenever while whilst once if unless
"""))
# A subject or a past auxiliary before a past form makes it a predicate ("we merged", "who
# registered", "was repaired"); a past auxiliary or a word that dates its clause reports a
# past event by itself ("was slow", "two days ago", "hier", "wurde").
_SUBJECTS = frozenset({"i", "we", "you", "they", "he", "she", "it", "who", "which"})
_PAST_AUX = frozenset({"was", "were", "had", "did", "wasn't", "weren't", "hadn't", "didn't"})
_PAST_WORDS = _PAST_AUX | frozenset(re.findall(r"\S+", """
yesterday ago hier ayer ontem gestern ieri était étaient avait avaient fut furent fue fueron
estaba estaban había habían foi foram estava estavam tinha tinham havia war waren wurde
wurden hatte hatten fu furono aveva avevano erano
"""))
# The irregular past forms :func:`aitopsy.policy.support_scope.reported` reads; the first
# ones are never participles. Regular forms end in "-ed" (``lex.reported_change``).
_SIMPLE_PAST = frozenset(re.findall(r"\S+", """
took saw ran went came grew became began gave knew threw wrote broke
"""))
_IRREGULAR_PAST = _SIMPLE_PAST | frozenset(re.findall(r"\S+", """
hit got kept lost caught spent stood brought built sent told said thought
"""))
# Adverbs a predicate or a participle may carry ("we also merged", "the newly signed
# report"): these and other words in "-ly", except the ones listed after them. (The
# schedule adverbs of :func:`recurrences` are :data:`_ADVERBS`.)
_MODIFIERS = frozenset(re.findall(r"\S+", """
also just still then already never not now always often even again first later ever soon
twice
"""))
_NOT_ADVERBS = frozenset(re.findall(r"\S+", """
apply reply supply comply rely imply multiply july family assembly anomaly italy ally rally
"""))
# Words after a past form that make it a verb with an object ("merged the fix", "signed
# them"); a number or a name right after it counts too ("dropped 40 rows").
_OBJECTS = _ATTRIBUTIVE | frozenset({"it", "them", "us", "him", "me", "you"})
_JOINED = frozenset({"and", "or", "nor"})
# A clause that opens with one of these and a past form goes on with the subject of the one
# before it ("We reviewed and approved the forms on Monday").
_CONJUNCTIONS = frozenset({"and", "or", "but", "nor", "then", "plus"})
# Words that open a relative or a subordinate clause. An event inside a relative clause
# dates nothing outside it ("The clerk who we hired sends the report on Friday"), and one
# inside a subordinate clause only a time after it ("The job runs on Monday because we moved
# the cron"). A preposition opens such a clause only before a subject ("after we merged").
_RELATIVES = frozenset({"who", "whom", "whose", "which", "that", "where"})
_SUBORDINATORS = frozenset(re.findall(r"\S+", """
because although though whereas unless if when whenever while whilst so
"""))
_CLAUSE_PREPOSITIONS = frozenset({"after", "before", "until", "till", "since", "as", "once"})
# Past verbs whose "to" opens a planned or requested action: a time after it dates that
# action, not the decision (:data:`_PLAN_SPAN` words back: "We decided to deploy on Friday",
# "We told the clerk to send it on Friday"). "We agreed to the plan on Friday" is no plan.
_PLANS = frozenset(re.findall(r"\S+", """
decided agreed promised wanted chose arranged offered hoped aimed asked told reminded
instructed ordered urged requested proposed committed vowed pledged resolved voted planned
scheduled intended expected needed
"""))
_PLAN_SPAN = 4
# Qualifiers that make a time in their clause part of what is reported ("we only deployed on
# Monday", "we always merged on Friday", "we usually shipped on Monday").
_SCOPING = frozenset({"only", "always", "partial"})
_NUMBERS = frozenset({"number", "quantity", "ordinal", "date", "time"})
_TRANSPARENT = " \t\"'`*_"
_LOOKBACK = 12


def _past_form(word: str) -> bool:
    """A past tense or participle ("merged", "sent", "failed", "broke")."""
    return (word in _IRREGULAR_PAST or lex.reported_change(word)
            or (word in lex.FAILURE_WORDS and word.endswith("ed")))


def _adverb(word: str) -> bool:
    return word in _MODIFIERS or (len(word) > 3 and word.endswith("ly")
                                  and word not in _NOT_ADVERBS)


def _third_person(word: str) -> bool:
    """Shaped like a present verb after its subject ("sends", "archives")."""
    return len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "'s"))


class _Side(NamedTuple):
    """What stands next to a word: another ``word``, a ``number`` or a ``name`` (a literal:
    "3 signed forms", "src/x.py failed"), a ``comma`` or another ``break``, a
    ``possessive`` ("the managers' signed forms") or the ``edge`` of the sentence. ``index``
    is the next word on that side (``-1`` for none)."""

    kind: str
    index: int = -1


class _Words:
    """The words of one sentence and what stands between them (literals, punctuation)."""

    def __init__(self, sent: lex.Sentence) -> None:
        self.sent = sent
        self.toks = sent.tokens
        self.at = [tok.start for tok in sent.tokens]
        self.by_start = sorted((lit.start, lit.end, lit.kind) for lit in sent.literals)
        self.starts = [start for start, _end, _kind in self.by_start]
        self.by_end = sorted((lit.end, lit.start, lit.kind) for lit in sent.literals)
        self.ends = [end for end, _start, _kind in self.by_end]
        # a part of the day or a deadline noun is a time only inside a phrase of named times
        # ("Friday morning"), never as a modifier on its own ("the night operators")
        phrases = [(o.start, o.end) for o in orders(sent.text)]
        self.timed = frozenset(a.start for a in _atoms(sent.text, lex.fold(sent.text))
                               if a.lead or any(lo <= a.start < hi for lo, hi in phrases))
        # where a time limit or a schedule begins ("by Friday", "every Monday", "weekly")
        self.limited = frozenset(lim.start for lim in _limits(sent) if lim.kind in _BINDING)

    def left(self, k: int) -> _Side:
        """What stands right before word ``k``."""
        text, toks = self.sent.text, self.toks
        lo, hi = (toks[k - 1].end if k else 0), toks[k].start
        found = bisect_right(self.ends, hi)
        if found > bisect_right(self.ends, lo):
            end, _start, kind = self.by_end[found - 1]
            if not text[end:hi].strip(_TRANSPARENT):
                return _Side("number" if kind in _NUMBERS else "name", k - 1)
        if not k:
            return _Side("edge")
        gap = text[lo:hi]
        if gap.startswith("'") and toks[k - 1].text.endswith("s"):
            return _Side("possessive")
        core = gap.strip(_TRANSPARENT)
        if core:
            return _Side("comma" if core == "," else "break", k - 1)
        return _Side("word", k - 1)

    def right(self, k: int) -> _Side:
        """What stands right after word ``k``."""
        text, toks = self.sent.text, self.toks
        last = k + 1 >= len(toks)
        lo, hi = toks[k].end, (len(text) if last else toks[k + 1].start)
        found = bisect_left(self.starts, lo)
        if found < len(self.starts) and self.starts[found] <= hi:
            start, _end, kind = self.by_start[found]
            if not text[lo:start].strip(_TRANSPARENT):
                return _Side("number" if kind in _NUMBERS else "name", -1 if last else k + 1)
        core = text[lo:hi].strip(_TRANSPARENT)
        if core:
            return _Side("comma" if core == "," else "break", -1 if last else k + 1)
        return _Side("edge") if last else _Side("word", k + 1)

    def nominal(self, k: int) -> bool:
        """Word ``k`` may be a noun a participle describes ("signed timesheets")."""
        tok = self.toks[k]
        return (tok.content and tok.start not in self.timed and not _adverb(tok.text)
                and tok.text not in _PREPOSITIONS)

    def opener(self, k: int) -> str | None:
        """``"relative"`` or ``"subordinate"`` when word ``k`` opens such a clause."""
        word = self.toks[k].text
        nxt = self.right(k)
        if word in _RELATIVES:
            # "that" also points at a time ("We merged the fix that Monday")
            timed = nxt.kind == "word" and self.toks[nxt.index].start in self.timed
            return None if word == "that" and timed else "relative"
        if word in _SUBORDINATORS:
            return "subordinate"
        if word in _CLAUSE_PREPOSITIONS and nxt.kind == "word" and (
                self.toks[nxt.index].text in _SUBJECTS):
            return "subordinate"
        if word == "to" and nxt.kind == "word" and self._planned(k) and not (
                self.toks[nxt.index].text in _OBJECTS
                or self.toks[nxt.index].start in self.timed):
            return "subordinate"  # "decided to deploy", "told the clerk to send"
        return None

    def _planned(self, k: int) -> bool:
        """A verb of planning or asking stands shortly before word ``k`` (:data:`_PLANS`)."""
        i = k
        for _ in range(_PLAN_SPAN):
            side = self.left(i)
            if side.kind != "word":
                return False
            i = side.index
            if self.toks[i].text in _PLANS:
                return True
        return False


@lru_cache(maxsize=8192)
def _words(sent: lex.Sentence) -> _Words:
    return _Words(sent)


@lru_cache(maxsize=8192)
def _openers(sent: lex.Sentence) -> tuple[tuple[str | None, ...], tuple[int, ...],
                                          tuple[int, ...]]:
    """For each word of ``sent``: the clause it opens (:meth:`_Words.opener`), the last
    word up to it that opens one (``-1`` for none), and (one longer) how many words before
    it open one, so :func:`_dates` reads any stretch of a sentence in constant time."""
    words = _words(sent)
    kinds = tuple(words.opener(i) for i in range(len(words.toks)))
    last: list[int] = []
    prior = [0]
    seen = -1
    for i, kind in enumerate(kinds):
        if kind is not None:
            seen = i
        last.append(seen)
        prior.append(prior[-1] + (kind is not None))
    return kinds, tuple(last), tuple(prior)


@lru_cache(maxsize=8192)
def _events(sent: lex.Sentence) -> tuple[int, ...]:
    """The words of ``sent`` that report a past event, in order: a past form standing as a
    predicate ("we merged", "the importer dropped 40 rows", "src/x.py failed"), a past
    auxiliary ("was repaired") or a word that dates its clause ("two days ago").

    A past participle that names a kind or a state reports nothing: after a determiner, a
    possessive or a number ("the signed timesheets", "3 signed forms"), a preposition ("to
    registered managers", "for closed accounts"), a present auxiliary or a subordinator ("is
    signed", "when deployed") or a verb ("The clerk sends signed timesheets", "sends verified
    requests"), adverbs skipped ("the newly signed report") and joined adjectives read
    alike ("the approved and signed report"). A verb is not recognised by its form, so a
    past form counts only after a subject: a pronoun, a name, a noun right after a
    determiner or opening its clause, or a noun phrase with no verb before it when an
    object follows ("The regional managers signed the forms"). An intransitive failure
    needs none ("The nightly export failed after midnight"). On a doubt the form reports
    nothing, which only withholds the exemption of :func:`_narrative`.
    """
    words = _words(sent)
    toks = words.toks
    finite = [False] * len(toks)
    for k, tok in enumerate(toks):
        if tok.text in _PAST_WORDS:
            finite[k] = True
        elif _past_form(tok.text):
            finite[k] = _predicate(words, finite, k)
    return tuple(k for k, yes in enumerate(finite) if yes)


def _predicate(words: _Words, finite: list[bool], k: int) -> bool:
    """The past form at word ``k`` reports an event (:func:`_events`)."""
    toks = words.toks
    side = words.left(k)
    while side.kind == "word" and _adverb(toks[side.index].text):
        side = words.left(side.index)  # "we also merged", "the newly signed report"
    nxt = words.right(k)
    noun = nxt.kind == "word" and words.nominal(nxt.index)
    # An object follows: a determiner or a pronoun ("merged the fix", "signed them"), or a
    # value that is no modifier of a noun ("moved src/x.py to ...", never "deletes expired
    # /tmp/cache entries")
    takes = (nxt.kind == "word" and toks[nxt.index].text in _OBJECTS) or (
        nxt.kind in ("number", "name") and not (nxt.index >= 0 and words.nominal(nxt.index)))
    if side.kind == "name":
        return True  # "src/x.py failed"
    if side.kind == "number":
        return not noun  # "only 3 failed", never "3 signed forms"
    if side.kind == "comma" and _past_form(toks[side.index].text):
        return finite[side.index]  # "the approved, signed report"
    if side.kind != "word":
        return side.kind in ("comma", "break") and takes  # "...: merged the fix"
    left = toks[side.index].text
    if (left in _ATTRIBUTIVE or left in _PREPOSITIONS or left in _STATE_BEFORE
            or left.endswith("'s")):
        return False
    if left in ("it", "you"):
        # an object as often as a subject: "keeps it signed", "sends you signed copies"
        before = words.left(side.index)
        if before.kind == "word" and (toks[before.index].content
                                      or toks[before.index].text in _PRESENT_AUX):
            return False
    if left in _SUBJECTS or left in _PAST_AUX:
        return True
    if left in _JOINED:
        before = words.left(side.index)
        if before.kind == "word" and _past_form(toks[before.index].text):
            return finite[before.index]  # "the approved and signed report"
        return takes  # "reviewed the report and signed the forms"
    if toks[k].text in _SIMPLE_PAST:
        return True  # "the build broke"
    if takes:
        return not _verb_before(words, finite, side.index)  # "The managers signed the forms"
    if not noun and toks[k].text in lex.FAILURE_WORDS:
        return True  # "The nightly export failed after midnight"
    # The past form follows the noun that opens its clause or a noun phrase ("the importer
    # dropped", "the managers signed timesheets", "40 managers signed", "Managers signed on
    # Monday", "The staging migration finished on Monday"), unless a verb before makes that
    # phrase an object ("files the forms signed by ...") or a present one follows ("The forms
    # signed by the clerk are sent ...").
    head = words.left(side.index)
    if head.kind == "word" and toks[head.index].text in _ATTRIBUTIVE:
        opens = head.index
    elif head.kind == "number" or (head.kind in ("edge", "comma", "break") and not noun):
        opens = side.index
    elif head.kind == "word" and not noun and _modified(words, head.index, side.index):
        opens = words.left(head.index).index
    else:
        return False
    return not _verb_before(words, finite, opens) and not _verb_after(words, k)


def _modified(words: _Words, word: int, noun: int) -> bool:
    """A determiner, the modifier ``word`` and the ``noun`` (neither shaped like a present
    verb): "the staging migration", never "the clerk sends" or "the clerks send"."""
    toks = words.toks
    det = words.left(word)
    return (det.kind == "word" and toks[det.index].text in _ATTRIBUTIVE and toks[word].content
            and not _third_person(toks[word].text) and not _third_person(toks[noun].text))


def _verb_after(words: _Words, k: int) -> bool:
    """A present auxiliary or copula follows word ``k`` in its clause, so a past form there
    opens a phrase of the subject ("The forms signed by the clerk are sent ...")."""
    toks = words.toks
    i = k
    for _ in range(_LOOKBACK):
        side = words.right(i)
        if side.kind not in ("word", "number", "name") or side.index < 0:
            return False
        i = side.index
        if toks[i].text in _PRESENT_AUX:
            return True
    return False


def _verb_before(words: _Words, finite: list[bool], j: int) -> bool:
    """A verb stands before word ``j`` in its clause, so the noun phrase opening there is
    its object ("The clerk files the forms signed by the manager"), not its subject.

    Read on at most :data:`_LOOKBACK` words: an auxiliary, a reported event, a word after a
    subject pronoun ("we send"), a word shaped like a present verb after a noun ("clerk
    sends") or a word after a determiner and a noun ("the clerks send"). A noun phrase
    such as "the payroll clerk" reads the same way, which only withholds the exemption.
    """
    toks = words.toks
    i = j
    for _ in range(_LOOKBACK):
        side = words.left(i)
        if side.kind not in ("word", "number", "name") or side.index < 0:
            return False  # punctuation, a possessive or the start closes the clause
        i = side.index  # a literal is read past ("sends src/x.py and the forms ...")
        word = toks[i].text
        if word in _PRESENT_AUX or word in _PAST_AUX or finite[i]:
            return True
        prev = words.left(i)
        if prev.kind != "word":
            continue
        before = toks[prev.index]
        if before.text in _SUBJECTS and not _adverb(word):
            return True  # "we send"
        if before.content and before.text not in _ATTRIBUTIVE:
            if _third_person(word):
                return True  # "clerk sends"
            head = words.left(prev.index)
            if (toks[i].content and head.kind == "word"
                    and toks[head.index].text in _ATTRIBUTIVE):
                return True  # "the clerks send"
    return False


def past_account(sent: lex.Sentence) -> bool:
    """``sent`` reports a past event ("We merged the fix on Friday"), see :func:`_events`."""
    return scope.reported(sent) and bool(_events(sent))


def _narrative(sent: lex.Sentence, bound: _Bound) -> bool:
    """``bound`` is the plain date of an event its own clause reports, which a past account
    may leave out ("We merged the fix on Friday", "Last month we moved the cache").

    Only a point in time (:func:`_point`) qualifies, never a deadline, a start, a hold, a
    range, a window or a recurrence, nor a time under a negation ("we never deployed on
    Monday") or a qualifier that makes it what is reported ("we only deployed on Monday").
    The event must be the one the time dates (:func:`_dates`).
    """
    lim = bound.limit
    if not lim.point or _negated(sent, lim) or not scope.reported(sent):
        return False
    words = _words(sent)
    lo = bound.lo
    if not bound.opens and lo:
        edges, _lead = _clause_edges(sent)
        c = bisect_left(edges, lo)
        # a gapped conjunct reports the event of the clause before ("We sent the report on
        # Tuesday and the invoice on Wednesday")
        if _shared_subject(words, lo) or lo in _gaps(sent):
            lo = edges[c - 1]
    if any(q.cls in _SCOPING and lo <= q.start < bound.hi for q in scope.qualifiers(sent)):
        return False
    return any(lo <= words.toks[k].start < bound.hi and _dates(words, k, bound)
               for k in _events(sent))


def _shared_subject(words: _Words, lo: int) -> bool:
    """The clause at ``lo`` goes on with the subject of the one before it: a conjunction
    and a past form ("We reviewed and approved the forms on Monday")."""
    toks = words.toks
    k = bisect_left(words.at, lo)
    if k >= len(toks) or toks[k].text not in _CONJUNCTIONS:
        return False
    side = words.right(k)
    while side.kind == "word" and _adverb(toks[side.index].text):
        side = words.right(side.index)
    word = toks[side.index].text if side.kind == "word" else ""
    return (len(word) > 4 and word.endswith("ed")) or word in _IRREGULAR_PAST


def _dates(words: _Words, k: int, bound: _Bound) -> bool:
    """The time of ``bound`` dates the event at word ``k`` of the same clause.

    The event comes first, with no relative or subordinate clause opening between them
    ("We merged the fix on Friday", not "We agreed that the clerk sends it on Friday"), or
    the time opens the sentence ("On Monday, the importer dropped 40 rows"). An event inside
    a relative clause dates nothing outside its own clause ("The clerk who we hired sends
    the report on Friday"), and one inside a subordinate clause only a time after it ("The
    job runs on Monday because we moved the cron"). A clause that opens with such a word
    and no comma after it may go on with the main clause ("After we merged the cache the
    clerk sends ... on Friday"), so an event there dates nothing.
    """
    lim = bound.limit
    pos = words.toks[k].start
    edges, lead = _clause_edges(words.sent)
    c = bisect_right(edges, pos) - 1
    lo, hi = edges[c], edges[c + 1]
    first = bisect_left(words.at, lo)
    kinds, last, prior = _openers(words.sent)
    opened = last[k - 1] if k and last[k - 1] >= first else -1  # nearest, in the clause
    if lim.start < pos:
        after = min(bisect_left(words.at, lim.end), k)
        return bound.opens and opened < 0 and prior[k] == prior[after]
    if opened >= 0:
        whole = opened == first and (lo > 0 or hi == lead)  # the clause is that clause
        if (kinds[opened] == "relative" or opened == first) and not whole:
            return False
    before = max(bisect_left(words.at, lim.start), k + 1)
    return prior[before] == prior[k + 1]


# -- two separately timed actions of one sentence -------------------------------------------
# "The flight departed on Monday and arrived on Tuesday": the subject, a place or an object
# the clauses share names both events, so only the action tells which one a restatement
# dates. An action is the verb of its clause and the words that complete it before an
# object, a preposition or a time ("went offline", "was online", "came back"), auxiliaries
# and adverbs aside, read on at most :data:`_ACTION_SPAN` words.
_ACTION_SPAN = 3


def _verb_of(words: _Words, events: frozenset[int], first: int, stop: int) -> int | None:
    """The word that opens the action of the clause of words ``[first, stop)``: right after
    an opening conjunction that goes on with the subject before ("and arrived", "then ran",
    "and was online"), else its first reported event, auxiliary or word shaped like a verb,
    else a word shaped like a present verb ("The job runs"); ``None`` when none is read."""
    toks = words.toks
    if first >= stop:
        return None
    i = first
    if toks[i].text in _CONJUNCTIONS:
        verb = _conjoined_verb(words, i, stop)
        if verb is not None:
            return verb
        i += 1
    end = min(stop, i + _LOOKBACK)
    for j in range(i, end):
        word = toks[j].text
        if toks[j].start in words.timed:
            continue
        if j in events or word in _PAST_AUX or word in _PRESENT_AUX or _past_shape(word):
            return j
    for j in range(i + 1, end):
        if _third_person(toks[j].text) and toks[j].start not in words.timed:
            return j
    return None


def _conjoined_verb(words: _Words, i: int, stop: int) -> int | None:
    """The verb right after the conjunction at word ``i`` that goes on with the subject
    before ("and arrived", "then ran", "and was online"), auxiliaries and adverbs skipped;
    ``None`` when ``i`` is no conjunction or a subject, a preposition or a time follows."""
    toks = words.toks
    if i >= stop or toks[i].text not in _CONJUNCTIONS:
        return None
    side = words.right(i)
    while side.kind == "word" and side.index < stop and (
            _adverb(toks[side.index].text) or toks[side.index].text in _PAST_AUX
            or toks[side.index].text in _PRESENT_AUX):
        side = words.right(side.index)
    if side.kind == "word" and side.index < stop:
        tok = toks[side.index]
        if not (tok.text in _CONTACT or tok.text in _ATTRIBUTIVE or tok.text in _PRONOUNS
                or tok.text in _PREPOSITIONS or tok.start in words.timed):
            return side.index
    return None


@lru_cache(maxsize=8192)
def _actions(sent: lex.Sentence) -> dict[int, frozenset[str]]:
    """The stems of the action of each clause of ``sent``, by where the clause begins (see
    :data:`_ACTION_SPAN`); a clause whose verb is not read has none. Linear in the words of
    ``sent``; the result is shared, never changed."""
    words = _words(sent)
    toks = words.toks
    events = frozenset(_events(sent))
    edges, _lead = _clause_edges(sent)
    out: dict[int, frozenset[str]] = {}
    for lo, hi in pairwise(edges):
        stop = bisect_left(words.at, hi)
        i = _verb_of(words, events, bisect_left(words.at, lo), stop)
        found: set[str] = set()
        for _ in range(_ACTION_SPAN if i is not None else 0):
            tok = toks[i]
            if (tok.text in _OBJECTS or tok.text in _PREPOSITIONS or tok.text in _CONJUNCTIONS
                    or tok.start in words.timed or tok.start in words.limited):
                break
            if not (tok.text in _PAST_AUX or tok.text in _PRESENT_AUX or _adverb(tok.text)):
                found.add(tok.stem)
            side = words.right(i)
            if side.kind != "word" or side.index >= stop:
                break
            i = side.index
        if found:
            out[lo] = frozenset(found)
    return out


def _stems(sent: lex.Sentence, lo: int, hi: int) -> frozenset[str]:
    """The stems of every word of ``sent`` in ``[lo, hi)``, function words included."""
    return frozenset(tok.stem for tok in sent.tokens if lo <= tok.start < hi)


def _other_action(said: frozenset[str], sent: lex.Sentence, bounds: Sequence[_Bound],
                  bound: _Bound) -> bool:
    """``said`` (the words of a restated clause) names the action of another clause of
    ``sent`` that has a time of its own, and none of the action of the clause ``bound``
    binds: "The flight arrived" restates the arrival of "The flight departed on Monday and
    arrived on Tuesday", so Monday neither dates it nor is left out of it. A limit that
    opens the sentence binds every clause and has no rival."""
    if bound.opens:
        return False
    acts = _actions(sent)
    mine = acts.get(bound.lo)
    if not mine:
        return False
    for rival in bounds:
        if (rival.opens or rival.lo == bound.lo or rival.limit.kind not in _BINDING
                or rival.limit.keys & bound.limit.keys):
            continue
        theirs = acts.get(rival.lo)
        if theirs and said & (theirs - mine) and not said & (mine - theirs):
            return True
    return False


def left_out_with_its_clause(statement: lex.Sentence, cited: lex.Sentence, pos: int) -> bool:
    """The time of ``cited`` at offset ``pos`` binds a clause of its own that ``statement``
    does not restate, so leaving the time out drops no limit of a restated action ("Send the
    report in src/report.py the auditor reviewed on Monday" -> "Send the report in
    src/report.py"); the same reading as :func:`dropped_or_added`, so a statement that
    restates only another, separately timed action leaves it out too ("The flight departed
    on Monday and arrived on Tuesday" -> "The flight arrived on Tuesday"). ``False`` when no
    limit stands at ``pos`` or the limit binds the whole sentence."""
    words = _bounds(statement)[1]
    bounds = _bounds(cited)[0]
    paired = _gap_pairs(cited)
    for b in bounds:
        if b.limit.kind in _BINDING and b.limit.start <= pos < b.limit.end:
            if b.lo in paired and b.host & words and not any(
                    o.own & words for o in bounds if o.lo in paired):
                return False  # the shared verb of a gapped pair alone restates both
            return not b.opens and (not b.own & words or _other_action(
                _stems(statement, 0, len(statement.text)), cited, bounds, b))
    return False


def times_at(sent: lex.Sentence, pos: int) -> frozenset[str]:
    """Keys of the times (named times, windows, recurrences) that bind the clause holding
    offset ``pos`` of ``sent``, as :func:`dropped_or_added` reads them: "Monday" for the
    count of "ran twice on Monday and ran 4 times on Friday" at "twice", "Friday" at "4"."""
    return frozenset().union(*(b.limit.keys for b in _bounds(sent)[0]
                               if b.limit.kind in _BINDING and b.lo <= pos < b.hi))


def dropped_or_added(statement: str | lex.Sentence,
                     cited: Sequence[str | lex.Sentence]) -> tuple[str, str] | None:
    """``("dropped", cited limit)`` or ``("added", stated limit)``, else ``None``.

    ``cited`` are the cited sentences the statement restates (read as evidence). A cited
    limit (a phrase of named times, a window or a recurrence) is dropped when the statement
    restates the clause it binds (shares a word or a value only that clause has) without
    naming all of its times; under a negation one of them is enough, and when the statement
    reports a past event too, the plain date of the event the cited clause reports is no
    limit (:func:`_narrative`: "We merged the fix on Friday", never "We submitted the
    reports by Friday", "every month" or "within 10 business days"). A stated limit, or a
    phrase naming a thing, is added when some time of it is given by no cited time whose
    clause the statement's own clause restates, so a time that the citation gives another
    clause or another sentence is not lent to this one. A window's value counts in any role:
    the value checks compare "within 10 days" with "after 10 days". A recurrence keeps its
    count, length and days ("on Fridays" is neither "on Friday" nor "weekly", "every other
    day" is not "every day"), except that under a negation every such day and one of them
    read alike ("never on Fridays" / "never on Friday"); a rate denominator ("per month")
    may cite a recurrence of its length ("every month") but is never one to keep.
    """
    unit = statement if isinstance(statement, lex.Sentence) else lex.analyse(statement)
    sents = [c if isinstance(c, lex.Sentence) else lex.analyse(c, evidence=True) for c in cited]
    mine, words = _bounds(unit)
    said = frozenset().union(*(b.limit.keys for b in mine))
    theirs = [(sent, _bounds(sent)[0]) for sent in sents]
    past = past_account(unit)
    stated = _stems(unit, 0, len(unit.text))
    for sent, bounds in theirs:
        paired = _gap_pairs(sent)
        # the shared subject and verb of a gapped pair without either object ("Send them")
        # restates both clauses, so each keeps its time
        bare = bool(paired) and not any(o.own & words for o in bounds if o.lo in paired)
        for b in bounds:
            lim = b.limit
            if lim.kind not in _BINDING or not (b.own & words or (
                    bare and b.lo in paired and b.host & words)):
                continue
            if lim.keys & said if _negated(sent, lim) else lim.keys <= said:
                continue
            if past and _narrative(sent, b):
                continue  # "On Monday the importer dropped 40 rows" dates a reported event
            if _other_action(stated, sent, bounds, b):
                continue  # the statement restates another, separately timed action
            return "dropped", lim.text
    for b in mine:
        if b.limit.kind in ("value", "rate"):
            continue  # a value's role is the value checks' to compare; a rate is no limit
        wanted = set(b.limit.keys)
        restated = _stems(unit, b.lo, b.hi)
        for sent, bounds in theirs:
            for other in bounds:
                if other.limit.keys & wanted and (not b.host or b.host & other.own) and not (
                        _other_action(restated, sent, bounds, other)):
                    wanted -= other.limit.keys
        if wanted and not (b.limit.kind == "recurrence" and wanted < b.limit.keys
                           and _negated(unit, b.limit)):
            return "added", b.limit.text
    return None


__all__ = ["ORDERS", "Recurrence", "TimeOrder", "changed_order", "contact_starts",
           "dropped_or_added", "order_classes", "orders", "past_account", "recurrences",
           "same_orders", "time_change", "timed_object_joins", "times_at"]
