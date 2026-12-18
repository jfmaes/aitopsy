"""Exact technical values shared by the support check and Fold statement comparison.

A changed value must never look unchanged because a float rounded it, a relative
tolerance absorbed it or a short key cut it off: ``8 GiB`` is ``8589934592 bytes`` and not
``8589934593 bytes``, ``1 ns`` is not ``2 ns`` and ``0.1000000001 s`` is not ``100 ms``.
This module reads the surface forms both :mod:`aitopsy.policy.support_lex` and
:mod:`aitopsy.pipeline.fold_semantics` compare, so the two never disagree on what a value
is:

* :func:`decimal` reads a written base-ten number (US thousands grouping, a decimal point,
  an optional ``e``/``E`` exponent) as an exact ``(coefficient, exponent)`` pair. Anything
  beyond :data:`MAX_DIGITS` significant digits or a power of ten beyond
  ``±MAX_EXPONENT`` is refused -- no exploding powers, no unbounded integer work, no crash
  on a very long number -- and callers then compare such a value only by its exact
  spelling;
* :data:`UNITS` holds *calibrated* units with exact rational factors to one base unit per
  dimension (seconds, bytes, bits per second, ...). :func:`exact` and :func:`text` turn a
  quantity into a canonical exact value. Calendar months and years vary in length, so
  they form their own dimension: a year is twelve months, never 365 days;
* :func:`spaced_unit` admits the single-letter time units ``s``, ``h`` and ``d`` after a
  space ("30 s", "14 d") only in lower case and before a word boundary; other isolated
  letters ("option 3 b", "plan B") never become units;
* :func:`ordinals` reads ordinal *values* ("the third stage", "use first stage", "a second
  pass", "3rd attempt") but not ordinal adverbs ("run lint first", "the error first
  appeared", "First, run the tests", "at first"); Fold keeps only the ordinal that
  chooses an instruction's object, as "the first deploy" names a subject;
* :func:`time_words` reads "a year", "an hour" and "one minute" as one unit of time and
  "once a day" or "twice a week" as a rate, leaving "half an hour" and "a second pass"
  alone;
* :func:`frequencies` reads the count of a rate ("once a week", "twice per month", "once
  every 24 hours", "twice daily", "three times each year" is a number already), and
  :func:`counted_once` tells a counted "once" ("retry once", "once during the import")
  from the temporal conjunction ("once payroll has closed", "once a reviewer signs it");
* :func:`time_relation` reads the word that sets a time value's role when no comparator
  does: a delay ("after 10 days"), a duration ("for 10 days") or a period ("every 10
  days"), none of which is the deadline "within 10 days";
* :func:`timezone_after` reads a time zone written right after a clock time ("01:30 UTC").

Every function is pure, linear in its input and standard-library only.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from fractions import Fraction

MAX_DIGITS = 40
MAX_EXPONENT = 40
# An exponent is read only when it is short; a longer one is spelled, never computed.
EXPONENT = r"[eE][+-]?\d{1,4}"

_GROUPED_RE = re.compile(r"\d{1,3}(?:,\d{3})+")
_PLAIN_RE = re.compile(r"\d+(?:\.\d+)?")
_EXPONENT_RE = re.compile(r"[eE]?([+-]?\d{1,6})")


def decimal(digits: str, exponent: str | None = None) -> tuple[int, int] | None:
    """``(coefficient, power of ten)`` of an unsigned written decimal, exactly, or ``None``.

    ``digits`` is ``"1,234"``, ``"0.25"`` or ``"40.00"``; ``exponent`` is the optional
    ``"e-5"`` of scientific notation. Trailing zeros are not significant (``40.00`` is
    ``40``). ``None`` when the text is not such a number or exceeds the bounds.
    """
    if _GROUPED_RE.fullmatch(digits):
        digits = digits.replace(",", "")
    elif not _PLAIN_RE.fullmatch(digits):
        return None
    power = 0
    if exponent:
        m = _EXPONENT_RE.fullmatch(exponent)
        if m is None:
            return None
        power = int(m.group(1))
    whole, _dot, frac = digits.partition(".")
    coefficient = (whole + frac).lstrip("0")
    power -= len(frac)
    significant = coefficient.rstrip("0")
    power += len(coefficient) - len(significant)
    if not significant:
        return 0, 0
    if len(significant) > MAX_DIGITS or abs(power) > MAX_EXPONENT:
        return None
    return int(significant), power


def exact(digits: str, exponent: str | None = None, factor: Fraction | int = 1, *,
          negative: bool = False) -> Fraction | None:
    """The exact value of a written number times a unit ``factor`` (``None``: unbounded)."""
    parts = decimal(digits, exponent)
    if parts is None:
        return None
    coefficient, power = parts
    value = (Fraction(coefficient * 10 ** power) if power >= 0
             else Fraction(coefficient, 10 ** -power))
    value *= factor
    return -value if negative else value


def text(value: Fraction) -> str:
    """Canonical spelling of an exact value: a plain decimal when it has one, else ``p/q``."""
    num, den = value.numerator, value.denominator
    if den == 1:
        return str(num)
    rest, twos, fives = den, 0, 0
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1
    if rest != 1:
        return f"{num}/{den}"
    places = max(twos, fives)
    digits = str(abs(num) * (10 ** places // den)).rjust(places + 1, "0")
    return ("-" if num < 0 else "") + digits[:-places] + "." + digits[-places:]


def spelled(digits: str, exponent: str | None = None, *, negative: bool = False) -> str:
    """Exact spelling of a number that :func:`decimal` refuses (compared only verbatim)."""
    return ("-" if negative else "") + digits + (exponent or "").casefold()


def plain(digits: str, exponent: str, *, negative: bool = False) -> str:
    """A number in scientific notation as a plain decimal ("1e-5" -> "0.00001")."""
    value = exact(digits, exponent, negative=negative)
    return spelled(digits, exponent, negative=negative) if value is None else text(value)


# -- calibrated units ---------------------------------------------------------------------
UNITS: dict[str, tuple[str, Fraction]] = {}
for _names, _dim, _factor in (
    ("ns nsec nsecs nanosecond nanoseconds", "time", Fraction(1, 10 ** 9)),
    ("us μs µs usec usecs microsecond microseconds", "time", Fraction(1, 10 ** 6)),
    ("ms msec msecs millisecond milliseconds", "time", Fraction(1, 10 ** 3)),
    ("s sec secs second seconds", "time", Fraction(1)),
    ("min mins minute minutes", "time", Fraction(60)),
    ("h hr hrs hour hours", "time", Fraction(3600)),
    ("d day days", "time", Fraction(86400)),
    ("wk wks week weeks", "time", Fraction(604800)),
    ("mo month months", "calendar", Fraction(1)),
    ("y yr yrs year years", "calendar", Fraction(12)),
    ("b byte bytes", "bytes", Fraction(1)),
    ("kb", "bytes", Fraction(10 ** 3)), ("kib", "bytes", Fraction(2 ** 10)),
    ("mb", "bytes", Fraction(10 ** 6)), ("mib", "bytes", Fraction(2 ** 20)),
    ("gb", "bytes", Fraction(10 ** 9)), ("gib", "bytes", Fraction(2 ** 30)),
    ("tb", "bytes", Fraction(10 ** 12)), ("tib", "bytes", Fraction(2 ** 40)),
    ("% percent pct", "pct", Fraction(1)),
    ("x", "mult", Fraction(1)),
    ("kbps", "bitrate", Fraction(10 ** 3)), ("mbps", "bitrate", Fraction(10 ** 6)),
    ("gbps", "bitrate", Fraction(10 ** 9)),
    ("tok/s tokens/s", "rate:tok", Fraction(1)), ("req/s rps", "rate:req", Fraction(1)),
    ("qps", "rate:query", Fraction(1)), ("ops/s", "rate:ops", Fraction(1)),
    ("kb/s", "rate:bytes", Fraction(10 ** 3)), ("mb/s", "rate:bytes", Fraction(10 ** 6)),
    ("gb/s", "rate:bytes", Fraction(10 ** 9)),
    ("ng/ml", "unit:ng/ml", Fraction(1)), ("mg/dl", "unit:mg/dl", Fraction(1)),
    ("mmol/l", "unit:mmol/l", Fraction(1)), ("iu/l", "unit:iu/l", Fraction(1)),
    ("bpm", "unit:bpm", Fraction(1)), ("mmhg", "unit:mmhg", Fraction(1)),
    ("kg", "mass", Fraction(10 ** 3)), ("g", "mass", Fraction(1)),
    ("mg", "mass", Fraction(1, 10 ** 3)), ("mcg", "mass", Fraction(1, 10 ** 6)),
    ("km", "length", Fraction(10 ** 3)), ("cm", "length", Fraction(1, 10 ** 2)),
    ("mm", "length", Fraction(1, 10 ** 3)),
    ("eur", "cur:eur", Fraction(1)), ("usd", "cur:usd", Fraction(1)),
    ("gbp", "cur:gbp", Fraction(1)), ("chf", "cur:chf", Fraction(1)),
    ("jpy", "cur:jpy", Fraction(1)), ("cad", "cur:cad", Fraction(1)),
    ("aud", "cur:aud", Fraction(1)), ("dollar dollars", "cur:usd", Fraction(1)),
    ("euro euros", "cur:eur", Fraction(1)),
):
    for _name in _names.split():
        UNITS[_name] = (_dim, _factor)
# Dimensions with more than one unit: their values are compared after conversion.
CONVERTIBLE = frozenset({"time", "calendar", "bytes", "bitrate", "rate:bytes", "mass",
                         "length"})
# Single letters that are a unit after a space ("30 s"); attached forms ("30s") always are.
SPACED_LETTERS = frozenset("shd")
# Not "30 s-curve", "5 s's" or "3 d/w" (acute accent and right quote spelled as escapes).
_LETTER_END = re.compile("(?![\\w/'\u00b4\u2019-])")


def unit(name: str) -> tuple[str, Fraction] | None:
    """``(dimension, factor)`` of a calibrated unit name (case-insensitive)."""
    return UNITS.get(name.casefold())


def spaced_unit(text_: str, start: int, end: int) -> bool:
    """``text_[start:end]`` is a unit when it follows its number after a space.

    Unit names of two or more characters always are ("30 ms"), as are ``%`` and ``x``; a
    single letter only for ``s``, ``h`` and ``d`` written in lower case before a word
    boundary ("30 s.", "14 d,"), so prose with isolated letters keeps its reading.
    """
    word = text_[start:end]
    if len(word) != 1 or word.casefold() in ("%", "x"):
        return True
    return word in SPACED_LETTERS and _LETTER_END.match(text_, end) is not None


# -- ordinals ---------------------------------------------------------------------------
ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
}
_ORDINAL_RE = re.compile(
    r"(?<![\w.'-])(?:(?P<digits>\d{1,6})(?:st|nd|rd|th)|(?P<word>"
    + "|".join(ORDINAL_WORDS) + r"))(?![\w'])",
    re.I,
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
# An ordinal names a value after these ("the third stage", "its second retry").
_DETERMINERS = frozenset(re.findall(r"\S+", """
the a an its their our your my his her this that these those each every any some no
"""))
_PREPOSITIONS = frozenset(re.findall(r"\S+", """
of for in on to from with by into onto after before during until about over under via as
within without between among across through per
"""))
# Imperatives that take an ordinal as their object ("Use first stage", "Pick third").
_TAKES_OBJECT = frozenset(re.findall(r"\S+", """
use run set pick choose select try prefer keep skip take apply add fix check install build
deploy create update remove delete open close start stop make write read test verify ensure
enable disable configure call pass send export import merge release ship move rename
replace restore revert retry wait mark tag
"""))
# Words that never make the word before them an attribute ("first of all", "a second
# later", "first and foremost").
_NOT_HEAD = frozenset(re.findall(r"\S+", """
the a an and or but nor of to in on at by for with from into onto as than then that this
these those it its is are was were be been being has have had do does did will would can
could should may might must shall not no never so if when while because about after
before until over under up down out off all any some each every own same other such only
just also very too again still even ever yet already please thing things one ones way
ways later ago earlier sooner longer apart more less faster slower instead rather
"""))
_CLAUSE_MARKS = frozenset(".,;:!?()[]{}\"`*>#\n•")


def _previous(text_: str, start: int) -> tuple[str, bool, int]:
    """``(word, clause_start, word_start)`` before ``start``; ``("", True, start)`` at a break."""
    i = start
    while i > 0 and text_[i - 1] in " \t":
        i -= 1
    if i == 0 or text_[i - 1] in _CLAUSE_MARKS or (
            text_[i - 1] == "-" and (i < 2 or text_[i - 2] in " \t")):
        return "", True, i  # the start of a clause or of a "- " list item
    j = i
    while j > 0 and (text_[j - 1].isalnum() or text_[j - 1] in "'_"):
        j -= 1
    if j == i:
        return "", True, i
    return text_[j:i].casefold(), False, j


_SPACES_RE = re.compile(r"[ \t]+")


def _next_word(text_: str, end: int) -> str:
    m = _SPACES_RE.match(text_, end)
    if m is None:
        return ""
    w = _WORD_RE.match(text_, m.end())
    return w.group().casefold() if w else ""


def _attributive_head(word: str) -> bool:
    return len(word) > 1 and word not in _NOT_HEAD


def ordinals(text_: str, *, hyphenated: bool = True, objects_only: bool = False
             ) -> list[tuple[int, int, int]]:
    """``(start, end, n)`` of each ordinal value in ``text_``.

    A digit ordinal ("3rd", "21st") always is one. A word ordinal is one after a
    determiner ("the second pass", "its third retry") or a preposition, or before the noun
    it qualifies when it opens a clause ("Third stage uses ...") or the object of an
    imperative ("Use first stage"). An adverb is not ("run lint first", "the error first
    appeared", "First, run the tests", "First run the tests", "at first"), and "a second"
    without a noun after it is a duration (:func:`time_words`). With ``hyphenated`` an
    ordinal joined to its noun ("third-party") is read too; Fold keeps such a compound as
    one subject word.

    ``objects_only`` keeps only an ordinal that chooses the object of an instruction
    opening its sentence ("Use the third stage for imports", "Switch to the second pass"):
    there it is a setting's value. Elsewhere it names which thing a statement is about
    ("the first deploy failed", "before loading the first module", "set the first stage
    timeout to 30 s") and stays part of the subject.
    """
    out: list[tuple[int, int, int]] = []
    starts: list[int] | None = None
    for m in _ORDINAL_RE.finditer(text_):
        start, end = m.start(), m.end()
        joined = text_[end:end + 1] == "-" and text_[end + 1:end + 2].isalpha()
        if joined and not hyphenated:
            continue
        if objects_only:
            if starts is None:  # sentence starts, read once per text
                starts = [0, *(b.end() for b in _BOUNDARY_RE.finditer(text_))]
            lo = starts[bisect_right(starts, start) - 1]
            if not _instruction_object(text_, lo, start, end):
                continue
        if m.group("digits"):
            out.append((start, end, int(m.group("digits"))))
            continue
        surface = m.group("word")
        if not (surface.islower() or surface.istitle()):
            continue  # FIRST, SECOND: a constant, not prose
        word = surface.casefold()
        value = ORDINAL_WORDS[word]
        prev, initial, prev_start = _previous(text_, start)
        if prev == "at" or prev in _NUMBER_WORDS or prev.isdigit():
            continue  # "at first"; "thirty second": a unit after its number
        nxt = "" if joined else _next_word(text_, end)
        head = joined or _attributive_head(nxt)
        if prev in _DETERMINERS:
            if word == "second" and prev in ("a", "an") and not head:
                continue  # "a second later", "wait a second": a duration
            out.append((start, end, value))
            continue
        if not head:
            continue
        if prev in _PREPOSITIONS:
            out.append((start, end, value))
        elif initial:
            if nxt not in _TAKES_OBJECT:
                out.append((start, end, value))  # "Third stage uses ..."
        elif prev in _TAKES_OBJECT and _previous(text_, prev_start)[1]:
            out.append((start, end, value))  # "Use first stage for ..."
    return out


_BOUNDARY_RE = re.compile(r"[.!?](?=\s|$)|[;\n]")
_LEADING = frozenset({"always", "never", "only", "please", "just", "also", "now", "then",
                      "do", "not", "don't", "dont"})
# Words that may stand between an instruction and the ordinal of its object.
_OBJECT_LEAD = _DETERMINERS | frozenset({"to", "from", "into", "onto", "with"})
# An object's ordinal follows its leading imperative closely: a few words, bounded text.
_OBJECT_REACH = 120


def _instruction_object(text_: str, lo: int, start: int, end: int) -> bool:
    """The ordinal at ``[start, end)`` chooses the object of the instruction opening at ``lo``.

    The sentence opens with an imperative (after "always", "never", "do not", ...) and only
    a determiner or "to"/"from" stands between it and the ordinal; the ordinal's noun ends
    the object ("the first stage timeout" names a timeout, not a stage choice).
    """
    if start - lo > _OBJECT_REACH:
        return False
    words = [w.casefold() for w in _WORD_RE.findall(text_, lo, start)]
    pos = 0
    while pos < len(words) and words[pos] in _LEADING:
        pos += 1
    if pos >= len(words) or words[pos] not in _TAKES_OBJECT:
        return False
    if any(w not in _OBJECT_LEAD for w in words[pos + 1:]):
        return False
    gap = _SPACES_RE.match(text_, end)
    head = _WORD_RE.match(text_, gap.end()) if gap else None
    if head is None or not _attributive_head(head.group().casefold()):
        return True  # "Use the second." / "Switch from the first to the third stage"
    return not _attributive_head(_next_word(text_, head.end()))


# -- time words ---------------------------------------------------------------------------
_NUMBER_WORDS = frozenset(re.findall(r"\S+", """
one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety
hundred thousand dozen
"""))
_TIME_WORD_RE = re.compile(
    r"(?<![\w'-])(?P<article>a|an|one|each|every)[ \t]+(?P<unit>nanosecond|microsecond|millisecond|"
    r"second|minute|hour|day|week|month|year)(?![\w'-])",
    re.I,
)
_FREQUENCY = frozenset({"once", "twice", "thrice", "times"})
_AND_A_HALF_RE = re.compile(r"[ \t]+and[ \t]+a[ \t]+half\b", re.I)
_PART_OF = frozenset({"half", "quarter", "of", "per", "every", "each", "other", "fraction"})


def time_words(text_: str, *, counted_every: bool = False) -> list[tuple[int, int, str, bool]]:
    """``(start, end, unit, rate)`` of "a year", "an hour", "one minute" (one unit of time).

    After a frequency ("once a day", "twice a week", "three times an hour") the phrase is a
    rate (``rate=True``). A part of a unit ("half an hour", "a quarter of an hour"), a rate
    already written with "per", "every" or "each", and an ordinal "a second pass" are left
    alone. For cited evidence, "twice every week" can also prove "twice a week".
    A bare "every week" supplies no count.
    """
    out: list[tuple[int, int, str, bool]] = []
    for m in _TIME_WORD_RE.finditer(text_):
        prev = _previous(text_, m.start())[0]
        if m.group("article").casefold() in {"each", "every"} and not (
                counted_every and prev in _FREQUENCY):
            continue
        if prev in _PART_OF or _AND_A_HALF_RE.match(text_, m.end()):
            continue  # "half an hour", "an hour and a half"
        name = m.group("unit").casefold()
        if (name == "second" and m.group("article").casefold() != "one"
                and _attributive_head(_next_word(text_, m.end()))):
            continue  # "a second pass": an ordinal (:func:`ordinals`)
        out.append((m.start(), m.end(), name, prev in _FREQUENCY))
    return out


# -- frequencies --------------------------------------------------------------------------
# Words that count the repetitions of an action. Other counts are numbers ("3 times",
# "three times") and are read as numbers wherever they are written.
COUNT_WORDS = {"once": 1, "twice": 2, "thrice": 3}
_COUNT_RE = re.compile(r"(?<![\w'-])(once|twice|thrice)(?![\w'-])", re.I)
_RATE_UNIT = r"(?:second|minute|hour|day|night|week|weekday|month|quarter|year)s?"
_RATE_ADVERBS = r"(?:hourly|daily|nightly|weekly|fortnightly|monthly|quarterly|yearly|annually)"
# What may follow a count to make it the count of a rate: "a week", "an hour", "each
# year", "every 24 hours", "every other week", "per month" or "per crossing" (any noun,
# as the support lexicon reads "per"), "daily", "weekly". "a reviewer" or "each tenant"
# after "once" opens a clause instead ("once a reviewer signs it").
_RATE_AFTER_RE = re.compile(
    r"[ \t]+(?:"
    r"(?:a|an|each|every|per)[ \t]+(?:(?:other|single|\d{1,6}|"
    + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")[ \t]+)?"
    + _RATE_UNIT + r"(?![\w'-])"
    r"|per[ \t]+(?:(?:a|an|one|each|every)[ \t]+)?"
    r"(?!(?:the|this|that|these|those|our|your|my|their|his|her|its|cent|se|capita|say)"
    r"(?![\w-]))[A-Za-z][A-Za-z-]*"
    r"|" + _RATE_ADVERBS + r"(?![\w'-])"
    r")",
    re.I,
)
# Words after which "once" still counts an occurrence ("once during the import", "once
# more", "once or twice", "once at startup"); a determiner, noun, pronoun or participle
# opens the clause of the conjunction instead ("once the check completes", "once approved").
_COUNTED_BEFORE = _PREPOSITIONS | frozenset(re.findall(r"\S+", """
at more again or and then only already ever yet too also so if when while unless
"""))


def frequencies(text_: str) -> list[tuple[int, int, int]]:
    """``(start, end, count)`` of each count word that counts a rate ("twice a week").

    "once", "twice" and "thrice" before "a"/"an", "each", "every" or "per" and a unit of
    time ("twice a week", "once each year", "once every 24 hours", "twice every other
    week"), before "per" and any noun ("once per crossing") or before a rate adverb
    ("twice daily", "once weekly"). The temporal "once" of "once payroll has closed" or
    "once a reviewer signs it" is no count, and an article alone ("for a week") never is.
    """
    out: list[tuple[int, int, int]] = []
    for m in _COUNT_RE.finditer(text_):
        if _rate_after(text_, m.end()):
            out.append((m.start(), m.end(), COUNT_WORDS[m.group(1).casefold()]))
    return out


def _rate_after(text_: str, end: int) -> bool:
    """A rate follows ``end``; "a second pass" is an ordinal (:func:`ordinals`), no unit."""
    m = _RATE_AFTER_RE.match(text_, end)
    if m is None:
        return False
    if m.group().casefold().endswith("second"):
        return not _attributive_head(_next_word(text_, m.end()))
    return True


def counted_once(text_: str, end: int) -> bool:
    """The "once" ending at ``end`` counts an occurrence rather than opening a clause.

    A count is the count of a rate (:func:`frequencies`), ends its clause ("retry the
    upload once.", "Once, the job failed") or comes before a preposition or adverb ("once
    during the import", "once more", "once or twice"). Before anything else "once" is
    the conjunction of a dependency ("once payroll has closed", "once approved").
    """
    if _rate_after(text_, end):
        return True
    nxt = _next_word(text_, end)
    return not nxt or nxt in _COUNTED_BEFORE


# Words that give a time value without a comparator another role than a deadline: a delay
# ("after 10 days", "10 days after the close", "10 days later"), a duration ("for 10
# days", "during 10 days"), a point ("in 10 days") or a period ("every 10 days").
TIME_RELATIONS = frozenset({"after", "following", "for", "during", "in", "every", "each"})
TIME_RELATIONS_AFTER = frozenset({"after", "before", "later", "earlier", "prior"})
# Units of time a bare number counts in words ("10 business days", "5 weekdays").
_WORDED_TIME_RE = re.compile(
    r"[ \t]+(?:(?:business|working|calendar|banking|school)[ \t]+(?:hour|day|week|month)s?"
    r"|(?:week|work)days?)(?![\w'-])",
    re.I,
)


def worded_time(text_: str, end: int) -> int | None:
    """End of the unit of time a bare number ending at ``end`` counts in words, if any.

    "10 business days", "3 working days" and "5 weekdays" are no calibrated quantity (a
    business day is no fixed number of seconds), but they are times all the same.
    """
    m = _WORDED_TIME_RE.match(text_, end)
    return m.end() if m else None


def time_relation(text_: str, start: int, end: int) -> str | None:
    """The word that sets the role of the time value at ``[start, end)``, if any.

    The word right before it from :data:`TIME_RELATIONS` ("notify every vendor after 10
    days" reads ``after``) or right after it from :data:`TIME_RELATIONS_AFTER` ("10 days
    after the close"). A comparator ("within 10 days") is read by the caller, and "the
    first 10 days" or "the next 10 days" read nothing.
    """
    word, initial, _start = _previous(text_, start)
    if not initial and word in TIME_RELATIONS:
        return word
    nxt = _next_word(text_, end)
    return nxt if nxt in TIME_RELATIONS_AFTER else None


# -- time zones ---------------------------------------------------------------------------
_ZONE_RE = re.compile(r"[ \t]?(UTC|GMT|Z|[A-Z]{2,4}T)(?:[+-]\d{1,2}(?::?\d{2})?)?(?![\w:])")


def timezone_after(text_: str, end: int) -> tuple[str, int] | None:
    """``(zone, end)`` of a time zone written right after a clock time ("01:30 UTC")."""
    m = _ZONE_RE.match(text_, end)
    if m is None:
        return None
    return m.group().strip(), m.end()


__all__ = [
    "CONVERTIBLE",
    "COUNT_WORDS",
    "EXPONENT",
    "MAX_DIGITS",
    "MAX_EXPONENT",
    "ORDINAL_WORDS",
    "SPACED_LETTERS",
    "TIME_RELATIONS",
    "TIME_RELATIONS_AFTER",
    "UNITS",
    "counted_once",
    "decimal",
    "exact",
    "frequencies",
    "ordinals",
    "plain",
    "spaced_unit",
    "spelled",
    "text",
    "time_relation",
    "time_words",
    "timezone_after",
    "unit",
    "worded_time",
]
