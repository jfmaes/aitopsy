"""Deterministic lexical features for claim-versus-evidence support checks.

Only meaningful technical values are *hard* literals: signed numbers (also in scientific
notation), quantities with a canonical unit, rate denominators ("per minute", "once a
day") and the count of a rate ("twice a week", "once every 24 hours", "twice daily"; a
temporal "once" is never one), clock times, versions, comparison operators bound to a
value, ordinal values ("the
third stage", "3rd attempt"), command-line flags, case-sensitive file paths and URLs,
hosts, ISO dates, standard document ids, assigned booleans and words (``format=json``),
double- or single-quoted strings and a single-token inline-code value (```compact```). A
hard literal in a generated statement must occur in the cited text. Quantities compare by
their exact value in a calibrated unit (:mod:`aitopsy.policy.quantities`): ``30 s`` is
``30000 ms`` and ``a year`` is twelve months, but ``8589934593 bytes`` is not ``8 GiB``;
a bare number keeps its spelling, so ``1.20`` is not ``1.2``. Apostrophes inside words
("don't", "the users' keys") never open a quote, and a quoted function word ("`only`") or
a quote around another literal ("`--fast`", "'30s'") adds no value of its own.
Identifiers, product names and multi-word inline code (a command) stay *soft*: they count
as content for relevance and are compared by :func:`code_identifiers` and :func:`names`
(exact case for code, substitution for names), never used as proof on their own.
Markdown emphasis written with underscores ("_not_") is read as the plain word.

Word order carries meaning that a bag of words loses. :func:`roles` reads source and
target phrases ("from A to B", "convert A to B"), :func:`order_relations` reads
precedence ("A before B", "B after A"), :func:`conditions` reads exception clauses
("unless A", "only if A") and :func:`states` reads asserted workflow states (pending,
approved, skipped, ...), so a statement that keeps every word but swaps their roles is
still detected.

Words are read in any alphabet. Negation (with the negative concord of "ne ... pas" or
"não ... nada", which negates once), hedges and condition markers are read in English
and in their common French, Spanish, Portuguese, German and Italian forms; each language
is read with its own words and nothing is translated, so no English synonym list decides
whether statements in another language agree.

Every helper is a pure function of its input text. Nothing here reads the board, a
model or the network, and nothing claims semantic understanding: the checks recognise
recurring surface forms (a changed value, a dropped negation, a question presented as
an answer, a request presented as a result) and leave everything else to review.

Offsets returned by :func:`sentence_bounds`, :func:`enclosing_bounds` and
:func:`best_windows` index the text exactly as given; per-sentence analysis runs on a
:func:`normalize` d copy of that sentence.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from typing import Any, NamedTuple

from aitopsy.policy import quantities as qty
from aitopsy.policy.identity import hosts as identity_hosts

_TRANSLATE = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": " - ",
    "\u2212": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2265": ">=", "\u2264": "<=",
    "\u2260": "!=", "\u00d7": "x",
})
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))


def normalize(text: str) -> str:
    """NFKC text with unified dashes, quotes, spaces and comparison glyphs."""
    value = unicodedata.normalize("NFKC", text or "")
    return value.translate(_INVISIBLE).translate(_TRANSLATE)


def fold(text: str) -> str:
    """Casefolded ``text`` of the same length, so offsets into ``text`` stay valid.

    ``str.casefold`` expands a few letters ("ß" -> "ss"); such a letter is lowered
    instead (or kept), never expanded, so a token offset never points past its word.
    """
    low = text.casefold()
    if len(low) == len(text):
        return low
    out = []
    for ch in text:
        for cand in (ch.casefold(), ch.lower()):
            if len(cand) == 1:
                out.append(cand)
                break
        else:
            out.append(ch)
    return "".join(out)


# -- hard literals ---------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Literal:
    """One hard literal occurrence inside a normalized text."""

    # number quantity version time per ordinal flag path host date docid bool assign quoted
    kind: str
    key: str  # canonical comparison key (a quantity's exact value in its base unit)
    surface: str
    start: int
    end: int
    written: str | None = None  # signed numeric value as written (numbers, quantities)
    dim: str | None = None  # quantity dimension
    base: float | None = None  # quantity value in base units (display only; ``key`` is exact)
    cmp: str | None = None  # bound comparator: ge le gt lt eq ne


NUMERIC_KINDS = frozenset({"number", "quantity", "version"})
# Literals whose words also stay content: a quoted string or an assigned setting is read
# both as a value and as the words it is made of.
_CONTENT_KINDS = frozenset({"quoted", "assign"})
CONTENT_KINDS = _CONTENT_KINDS
# Values that bind to a subject: a swap between two of them is a changed statement.
VALUE_KINDS = frozenset({"number", "quantity", "version", "time", "bool", "assign", "quoted",
                         "ordinal"})
# Anchors name where a statement applies; they are not values of a subject.
ANCHOR_KINDS = frozenset({"path", "host"})
_URL_RE = re.compile(r"\bhttps?://[^\s<>\"'`)\]]+", re.I)
_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_DOCID_RE = re.compile(r"\b(RFC|CVE|CWE|PEP|ADR|ISO|IEEE)[- ]?(\d{1,5}(?:-\d{1,7})?)\b", re.I)
_FLAG_RE = re.compile(r"(?<![\w\-/.])(--?[A-Za-z][\w-]*(?:=[^\s,;)\]`'\"]+)?)")
_FILE_EXT = (
    "py|pyi|pyw|ts|tsx|js|jsx|mjs|cjs|md|rst|toml|json|jsonl|yaml|yml|rs|go|sh|bash|zsh|"
    "ps1|sql|lock|cfg|ini|txt|conf|env|xml|html|css|scss|java|kt|rb|php|c|h|cpp|hpp|cs|"
    "swift|sqlite|sqlite3|db|log|csv|proto|tf|gradle|ipynb|vue|svelte|lua|dockerfile"
)
_FILE_RE = re.compile(rf"(?<![\w/\\.-])[\w-]+(?:\.[\w-]+)*\.(?:{_FILE_EXT})\b", re.I)
_PATH_RE = re.compile(r"(?<![\w@])(?:~|\.{1,2})?[\w.@+-]*(?:[/\\][\w.@+-]+)+[/\\]?")
_UNIT_FRACTION_RE = re.compile(
    r"^(?:tok|tokens|req|requests|ops|queries|mb|gb|kb|ng|mg|mmol|iu|km|m)/[a-z]{1,4}$", re.I
)
_TRIVIAL_PAIRS = frozenset({
    "and/or", "or/and", "yes/no", "no/yes", "true/false", "false/true", "on/off", "in/out",
    "read/write", "r/w", "n/a", "either/or", "neither/nor", "min/max", "start/end",
    "before/after", "pros/cons", "client/server", "input/output", "src/dst", "i/o", "w/o",
})
_VERSION_RE = re.compile(
    r"(?<![\w.])(?:v\d+(?:\.\d+)+|\d+(?:\.\d+){2,3})(?:-[0-9A-Za-z][0-9A-Za-z.]*)?(?![\w.]*\d)",
    re.I,
)
# A boolean is a value only where it is assigned or written as code ("debug = false").
_BOOL_RE = re.compile(r"(?:[=:]\s*[\"'`]?|`)(true|false)(?![\w-])", re.I)
# A number with US thousands grouping or a decimal point and an optional short exponent
# ("1e-5"); a longer exponent never parses as one (no exploding powers).
_NUM_RE = re.compile(r"(?<![\w.])([+-]?)(\d{1,3}(?:,\d{3})+(?!\d)|\d+(?:\.\d+)?)"
                     rf"({qty.EXPONENT}(?!\w|\.\w))?")
# Clock times ("09:30", "9:30 pm", "23:05:10"). Ratios ("16:9") and slices ("[1:3]") keep a
# one-digit right side and stay numbers, so their parts are compared one by one.
_TIME_RE = re.compile(
    r"(?<![\w.:/])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?"
    r"(?:\s?([ap])\.?m\b\.?|(?![\w:]))",
    re.I,
)
# A word assigned to a setting ("format=json", "mode = strict"). Numbers and booleans keep
# their own kinds; ``--flag=value`` is a flag.
_ASSIGN_RE = re.compile(r"(?<![\w.$/-])([A-Za-z_][\w.-]*)[ \t]?=(?!=)[ \t]?([A-Za-z_][\w.:/+-]*)")
_QUOTED_RE = re.compile(r'"([^"\n]{1,120})"')
# A single-quoted string: the opening quote follows no letter or apostrophe and the closing
# one precedes none, so "don't", "it's" and "the users' keys" never open or close a quote.
_SINGLE_QUOTED_RE = re.compile(r"(?<![\w'`])'(?=[^\s'])([^'\n]{1,120}?)(?<=[^\s'])'(?![\w'`])")
# Inline code between single backticks (never a ``` fence).
_TICK_RE = re.compile(r"(?<!`)`(?=[^\s`])([^`\n]{1,120}?)(?<=[^\s`])`(?!`)")
# Rate denominators: "100 requests per minute", "40 calls/hour".
_PER_RE = re.compile(r"(?<![\w-])per[ \t]+(?:(?:a|an|one|each|every)[ \t]+)?([A-Za-z][A-Za-z-]*)",
                     re.I)
# A count noun over a time unit ("40 calls/hour"); "src/d" or "lib/h" stay paths.
_COUNT_NOUNS = (
    r"(?:req|reqs|requests?|calls?|queries|query|ops|operations?|jobs?|tasks?|tokens?|"
    r"events?|messages?|msgs?|records?|rows?|items?|writes?|reads?|hits?|errors?|retries|"
    r"attempts?|users?|logins?|builds?|deploys?|runs?|commits?|pages?|files?|emails?|"
    r"connections?|conns?|requests?)"
)
_TIME_UNITS = (r"(?:secs?|seconds?|s|mins?|minutes?|hrs?|hours?|h|days?|d|wks?|weeks?|"
               r"months?|mo|yrs?|years?|y)")
_PER_SLASH_RE = re.compile(rf"(?<![\w/])({_COUNT_NOUNS})/({_TIME_UNITS})(?![\w/])", re.I)
_RATE_WORD_RE = re.compile(rf"{_COUNT_NOUNS}/{_TIME_UNITS}", re.I)
_PER_SKIP = frozenset(re.findall(r"\S+", """
the this that these those our your my their his her its cent se capita say
"""))

# Calibrated units with exact factors (shared with Fold): name -> (dimension, factor).
_UNIT_TABLE: dict[str, tuple[str, Fraction]] = qty.UNITS
_UNIT_RE = re.compile(
    r"([ \t]?)(" + "|".join(re.escape(u) for u in sorted(_UNIT_TABLE, key=len, reverse=True))
    + r")(?![\w/])",
    re.I,
)
_CURRENCY_PREFIX = {"$": "cur:usd", "\u20ac": "cur:eur", "\u00a3": "cur:gbp"}

_WORD_NUMBERS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "dozen": 12,
}
# Evidence may say "one" or "zero" for a digit; a claim never gains a value from them.
# The count of a rate is the exception (:func:`aitopsy.policy.quantities.frequencies`):
# "twice a week" states a count in a claim as much as "2 times a week" does. A temporal
# "once" ("once payroll has closed") is a conjunction, never a count, in either.
_EVIDENCE_ONLY_WORDS = {"one": 1, "zero": 0, "single": 1, "once": 1, "twice": 2,
                        "thrice": 3}
_DIGIT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9}
_NUM_WORD_RE = re.compile(
    r"(?<![\w-])((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-"
    r"(?:one|two|three|four|five|six|seven|eight|nine)|"
    + "|".join(sorted({*_WORD_NUMBERS, *_EVIDENCE_ONLY_WORDS}, key=len, reverse=True))
    + r")(?![\w-])",
    re.I,
)

_CMP_BEFORE = (
    (">=", "ge"), ("<=", "le"), ("==", "eq"), ("!=", "ne"), (">", "gt"), ("<", "lt"),
    ("newer than", "gt"), ("later than", "gt"), ("older than", "lt"), ("earlier than", "lt"),
    ("a minimum of", "ge"), ("at least", "ge"), ("no less than", "ge"),
    ("not less than", "ge"), ("minimum of", "ge"), ("a maximum of", "le"), ("at most", "le"),
    ("no more than", "le"), ("not more than", "le"), ("up to", "le"), ("maximum of", "le"),
    ("within", "le"), ("more than", "gt"), ("greater than", "gt"), ("over", "gt"),
    ("above", "gt"), ("exceeds", "gt"), ("exceeding", "gt"), ("beyond", "gt"),
    ("longer than", "gt"), ("larger than", "gt"), ("higher than", "gt"),
    ("less than", "lt"), ("fewer than", "lt"), ("under", "lt"), ("below", "lt"),
    ("shorter than", "lt"), ("smaller than", "lt"), ("lower than", "lt"), ("exactly", "eq"),
)
_CMP_AFTER = (
    ("or more", "ge"), ("or higher", "ge"), ("or greater", "ge"), ("or above", "ge"),
    ("or newer", "ge"), ("or later", "ge"), ("and newer", "ge"), ("and later", "ge"),
    ("and up", "ge"), ("and above", "ge"), ("and higher", "ge"),
    ("or less", "le"), ("or fewer", "le"), ("or lower", "le"), ("or below", "le"),
    ("or older", "le"), ("or earlier", "le"), ("and older", "le"), ("and earlier", "le"),
    ("and below", "le"), ("and lower", "le"),
)


def evidence_number_key(word: str) -> str | None:
    """The key evidence reads for a number word only evidence counts ("one" -> ``num:1``).

    A statement reads "one" or "single" as a word; aligning it with the value its cited
    sentence holds keeps the two sentences in step ("reviewed by one editor").
    """
    value = _EVIDENCE_ONLY_WORDS.get(word.casefold())
    return None if value is None else f"num:{value}"


def _canon_number(sign: str, digits: str, exponent: str | None = None) -> str:
    """A bare number as written: grouping and leading zeros dropped, never its precision.

    ``1.20`` stays ``1.20`` (a release or column number, not ``1.2``); scientific notation
    is spelled out ("1e-5" is "0.00001"). No integer conversion, so a very long number
    costs linear time.
    """
    if exponent:
        return qty.plain(digits, exponent, negative=sign == "-")
    raw = digits.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+", digits) else digits
    if "." not in raw:
        raw = raw.lstrip("0") or "0"
    return ("-" if sign == "-" else "") + raw


def _url_key(url: str) -> str:
    """Scheme and host compare case-insensitively, the rest of a URL exactly."""
    m = re.match(r"(?i)(https?://[^/?#]*)(.*)", url)
    return (m.group(1).casefold() + m.group(2)) if m else url


def _clock_key(m: re.Match[str]) -> str:
    hour, minute, second, half = m.group(1), m.group(2), m.group(3), m.group(4)
    value = int(hour)
    if half:
        value = value % 12 + (12 if half.casefold() == "p" else 0)
    return f"{value:02d}:{minute}" + (f":{second}" if second else "")


def _per_key(word: str) -> str:
    unit = _UNIT_TABLE.get(word)
    if unit is None and word.endswith("s"):
        unit = _UNIT_TABLE.get(word[:-1])
    if unit is not None and unit[0] in ("time", "calendar"):
        return f"{unit[0]}:{qty.text(unit[1])}"
    return stem(word)


def _comparator_match(text: str, start: int, end: int) -> tuple[str, int, int] | None:
    """The comparator bound to the value at ``[start, end)`` and the span of its words."""
    lo = max(0, start - 24)
    before = fold(text[lo:start]).rstrip()
    for phrase, cmp in _CMP_BEFORE:
        if before.endswith(phrase) and (
            not phrase[0].isalpha() or len(before) == len(phrase)
            or not before[-len(phrase) - 1].isalnum()
        ):
            return cmp, lo + len(before) - len(phrase), lo + len(before)
    after = fold(text[end:end + 12])
    if after.startswith("+"):
        return "ge", end, end + 1
    stripped = after.lstrip()
    for phrase, cmp in _CMP_AFTER:
        if stripped.startswith(phrase) and (len(stripped) == len(phrase)
                                            or not stripped[len(phrase)].isalnum()):
            first = end + len(after) - len(stripped)
            return cmp, first, first + len(phrase)
    return None


def _comparator(text: str, start: int, end: int) -> str | None:
    found = _comparator_match(text, start, end)
    return found[0] if found else None


def comparator_span(sent: Sentence, lit: Literal) -> tuple[int, int] | None:
    """``[start, end)`` of the words that bind ``lit``'s comparator ("at most", "or more").

    The comparator itself is compared with the value (:func:`literal_matches` callers
    check ``cmp``), so its wording ("exceeds 100", "above 100") is not content.
    """
    if not lit.cmp:
        return None
    found = _comparator_match(sent.text, lit.start, lit.end)
    return (found[1], found[2]) if found else None


_TIME_DIMS = frozenset({"time", "calendar"})


def time_relation(sent: Sentence, lit: Literal) -> str | None:
    """The word that makes an uncompared time value a delay, duration, point or period.

    "after 10 days", "for 10 days", "in 10 days", "every 10 days" or "10 days after the
    close" (:func:`aitopsy.policy.quantities.time_relation`), also for a number of units
    named in words ("after 2 business days"); ``None`` for a value with a comparator
    ("within 10 days"), for any other value and without such a word.
    """
    if lit.cmp:
        return None
    if lit.kind == "quantity" and lit.dim in _TIME_DIMS:
        end: int | None = lit.end
    elif lit.kind == "number":
        end = qty.worded_time(sent.text, lit.end)
    else:
        end = None
    return None if end is None else qty.time_relation(sent.text, lit.start, end)


def _blank(chars: list[str], start: int, end: int) -> None:
    for idx in range(start, min(end, len(chars))):
        chars[idx] = " "


def hard_literals(text: str, *, evidence: bool = False) -> list[Literal]:
    """Hard literals of the normalized ``text`` in reading order.

    ``evidence=True`` additionally reads ``one``/``zero``-style number words, which may
    confirm a digit but never introduce one into a generated statement.
    """
    s = normalize(text)
    chars = list(s)
    found: list[Literal] = []
    counts = frozenset((start, end) for start, end, _n in qty.frequencies(s))

    def take(kind: str, key: str, start: int, end: int) -> None:
        found.append(Literal(kind, key, s[start:end][:80], start, end))
        _blank(chars, start, end)

    for m in _URL_RE.finditer(s):
        url = m.group().rstrip(".,;:!?")
        take("path", "path:" + _url_key(url), m.start(), m.start() + len(url))
        for name in sorted(identity_hosts(url)):
            found.append(Literal("host", "host:" + name, name, m.start(), m.start() + len(url)))
    for m in _DATE_RE.finditer("".join(chars)):
        take("date", "date:" + m.group(), m.start(), m.end())
    for m in _TIME_RE.finditer("".join(chars)):
        take("time", "time:" + _clock_key(m), m.start(), m.end())
    for m in _DOCID_RE.finditer("".join(chars)):
        take("docid", f"doc:{m.group(1).upper()}{m.group(2)}", m.start(), m.end())
    for m in _FLAG_RE.finditer("".join(chars)):
        flag = m.group(1)
        if "=" in flag:
            flag = flag.rstrip(".,:;!?")  # "--read=20." ends a sentence, not the value
        take("flag", "flag:" + flag, m.start(1), m.start(1) + len(flag))
    for m in _PATH_RE.finditer("".join(chars)):
        value = m.group().rstrip(".,;:!?)")
        low = value.casefold()
        if (len(value) < 3 or low in _TRIVIAL_PAIRS or _UNIT_FRACTION_RE.match(low)
                or _RATE_WORD_RE.fullmatch(low)
                or not re.search(r"[A-Za-z]", value) or re.fullmatch(r"[\d/.:-]+", value)):
            continue
        # Paths keep their case: Data/Defaults.toml and data/defaults.toml differ.
        take("path", "path:" + value.replace("\\", "/"), m.start(), m.start() + len(value))
    for m in _FILE_RE.finditer("".join(chars)):
        take("path", "path:" + m.group(), m.start(), m.end())
    masked = "".join(chars)
    for name in sorted(identity_hosts(masked), key=len, reverse=True):
        pos = fold(masked).find(name)
        while pos >= 0:
            take("host", "host:" + name, pos, pos + len(name))
            masked = "".join(chars)
            pos = fold(masked).find(name, pos + len(name))
    for m in _VERSION_RE.finditer("".join(chars)):
        take("version", "ver:" + m.group().lstrip("vV").casefold(), m.start(), m.end())
    masked = "".join(chars)
    for m in _BOOL_RE.finditer(masked):
        found.append(Literal("bool", "bool:" + m.group(1).casefold(), m.group(1),
                             m.start(1), m.end(1)))
    for m in _ASSIGN_RE.finditer(masked):
        value = m.group(2).rstrip(".:/+-")
        if value and value.casefold() not in ("true", "false"):
            end = m.start(2) + len(value)
            found.append(Literal("assign", f"assign:{m.group(1)}={value}", masked[m.start():end],
                                 m.start(), end))
    for m in _QUOTED_RE.finditer(s):
        inner = " ".join(m.group(1).split())
        if inner and re.search(r"[A-Za-z0-9]", inner):
            found.append(Literal("quoted", "quote:" + inner, inner[:80], m.start(), m.end()))
    for m in _PER_RE.finditer("".join(chars)):
        word = m.group(1).casefold()
        # The word "as" introduces an attribution. A noun ending in those
        # letters ("replicas per region") is still a numerator.
        before = "".join(chars[max(0, m.start() - 4):m.start()]).casefold()
        if word in _PER_SKIP or re.search(r"\bas $", before):
            continue
        take("per", "per:" + _per_key(word), m.start(), m.end())
    for m in _PER_SLASH_RE.finditer("".join(chars)):
        if m.group().casefold() in _UNIT_TABLE:
            continue  # "req/s", "mb/s": a canonical rate unit of its own quantity
        slash = m.start(2) - 1
        take("per", "per:" + _per_key(m.group(2).casefold()), slash, m.end())
    for start, end, name, rate in qty.time_words("".join(chars), counted_every=evidence):
        if rate:  # "once a day" is "once per day"
            take("per", "per:" + _per_key(name), start, end)
            continue
        dim, factor = _UNIT_TABLE[name]
        found.append(_quantity(s, start, end, "1", dim, factor, None))
        _blank(chars, start, end)
    numbers = list(_numbers(s, "".join(chars), evidence=evidence, counts=counts))
    for lit in numbers:
        _blank(chars, lit.start, lit.end)
    # Ordinals read a view where every literal is a number-like word: "src/x.py first failed"
    # or "30 second delay" never puts an ordinal after a bare preposition or determiner.
    view = "".join(c if c != " " or o.isspace() else "0" for c, o in zip(chars, s, strict=True))
    for start, end, value in qty.ordinals(view):
        take("ordinal", f"ord:{value}", start, end)
    found.extend(numbers)
    found.extend(_quoted_values(s, found))
    found.sort(key=lambda lit: (lit.start, lit.end))
    return found


def _quoted_values(s: str, found: Sequence[Literal]) -> list[Literal]:
    """Single-quoted strings and single-token inline-code options as ``quoted`` values.

    A quote around nothing but other literals ("`--fast`", "'30s'", "`src/app.py`") or
    around a function word ("`only`", "'not'") adds no value. Multi-word inline code (a
    command such as "`make deploy`") and an inline code identifier ("`load_config`",
    "`GH_TOKEN`", compared by :func:`code_identifiers`) stay soft content.
    """
    spans = [(lit.start, lit.end) for lit in found]
    out: list[Literal] = []
    for regex, tick in ((_SINGLE_QUOTED_RE, False), (_TICK_RE, True)):
        for m in regex.finditer(s):
            inner = " ".join(m.group(1).split())
            if not inner or not re.search(r"[A-Za-z0-9]", inner):
                continue
            if tick and (" " in inner or _code_shaped(inner.rstrip("()"))):
                continue
            if " " not in inner and inner.casefold().strip(".,;:!?") in _FUNCTION_WORDS:
                continue
            letters = [i for i in range(m.start(1), m.end(1)) if s[i].isalnum()]
            if all(any(a <= i < b for a, b in spans) for i in letters):
                continue
            out.append(Literal("quoted", "quote:" + inner, inner[:80], m.start(), m.end()))
    return out


def _unit_after(masked: str, end: int) -> tuple[str, Fraction, int] | None:
    m = _UNIT_RE.match(masked, end)
    if m is None:
        return None
    if m.group(1) and not qty.spaced_unit(masked, m.start(2), m.end(2)):
        return None  # "option 3 b": an isolated letter after a space is not a unit
    dim, factor = _UNIT_TABLE[m.group(2).casefold()]
    return dim, factor, m.end()


def _quantity(s: str, start: int, unit_end: int, written: str, dim: str, factor: Fraction,
              cmp: str | None, *, digits: str | None = None, exponent: str | None = None,
              negative: bool = False) -> Literal:
    """A value with a unit, keyed by its exact value in the dimension's base unit.

    A number beyond the exact bounds of :func:`aitopsy.policy.quantities.decimal` equals
    only the same spelling in the same unit.
    """
    if digits is None:
        digits, negative = written.lstrip("-"), written.startswith("-")
    value = qty.exact(digits, exponent, factor, negative=negative)
    if value is None:
        spelled = qty.spelled(digits, exponent, negative=negative)
        key, base = f"qty:{dim}:={spelled}*{qty.text(factor)}", None
    else:
        key, base = f"qty:{dim}:{qty.text(value)}", float(value)
    return Literal("quantity", key, s[start:unit_end][:80], start, unit_end, written=written,
                   dim=dim, base=base, cmp=cmp or _comparator(s, start, unit_end))


def _numbers(s: str, masked: str, *, evidence: bool,
             counts: frozenset[tuple[int, int]] = frozenset()) -> Iterator[Literal]:
    """Numbers of ``masked``; ``counts`` are the spans of count words that count a rate."""
    for m in _NUM_RE.finditer(masked):
        sign, digits, exponent = m.group(1), m.group(2), m.group(3)
        start, end = m.start(), m.end()
        prev = masked[start - 1] if start else " "
        if not sign and prev == "-" and start >= 2 and masked[start - 2].isalpha():
            continue  # utf-8, gpt-4: part of an identifier
        nxt = masked[end] if end < len(masked) else " "
        unit = _unit_after(masked, end)
        if unit is None and (nxt.isalpha() or nxt == "_"):
            continue  # 2fa, 3rd, 64bit: identifiers, not values
        written = _canon_number("" if sign == "+" else sign, digits, exponent)
        cmp = _comparator(s, start, end)
        negative = sign == "-"
        if prev in _CURRENCY_PREFIX:
            yield _quantity(s, start - 1, end, written, _CURRENCY_PREFIX[prev], Fraction(1),
                            cmp, digits=digits, exponent=exponent, negative=negative)
        elif unit is not None:
            dim, factor, unit_end = unit
            yield _quantity(s, start, unit_end, written, dim, factor, cmp, digits=digits,
                            exponent=exponent, negative=negative)
        else:
            yield Literal("number", "num:" + written, s[start:end], start, end,
                          written=written, cmp=cmp)
    words = dict(_WORD_NUMBERS)
    if evidence:
        words.update(_EVIDENCE_ONLY_WORDS)
    for m in _NUM_WORD_RE.finditer(masked):
        token = m.group(1).casefold()
        if "-" in token:
            tens, digit = token.split("-")
            value = _WORD_NUMBERS[tens] + _DIGIT_WORDS[digit]
        elif (m.start(), m.end()) in counts:
            value = qty.COUNT_WORDS[token]  # "twice a week": the count of a rate
        elif token in words:
            if token == "once" and not qty.counted_once(s, m.end()):
                continue  # "once payroll has closed": a conjunction, not a count
            value = words[token]
        else:
            continue
        unit = _unit_after(masked, m.end())
        if unit is not None:
            dim, factor, unit_end = unit
            yield _quantity(s, m.start(), unit_end, str(value), dim, factor, None)
        else:
            yield Literal("number", f"num:{value}", m.group(1), m.start(), m.end(),
                          written=str(value), cmp=_comparator(s, m.start(), m.end()))


def mask_literals(text: str, literals: Sequence[Literal]) -> str:
    """Normalized ``text`` with every hard literal blanked (offsets preserved).

    Quoted strings and assigned settings keep their words (see ``_CONTENT_KINDS``).
    """
    chars = list(normalize(text))
    for lit in literals:
        if lit.kind not in _CONTENT_KINDS:
            _blank(chars, lit.start, lit.end)
    return "".join(chars)


def literal_matches(claim: Literal, evidence: Literal) -> bool:
    """Same value under the class rules (units canonicalized, signs and case significant).

    A bare number never matches a value with a unit ("25" is not "25%" and "30" is not
    "30 minutes"), except a multiplier ("3" for "3x"). Quantities compare exactly in their
    dimension's base unit: no tolerance, rounding or truncated key can absorb a change.
    """
    if claim.kind == "number":
        if evidence.kind == "number" or (evidence.kind == "quantity" and evidence.dim == "mult"):
            return claim.written == evidence.written
        if evidence.kind == "version" and claim.written and "." in claim.written:
            return evidence.key.startswith("ver:" + claim.written + ".")
        return False
    if claim.kind == "quantity":
        return (evidence.kind == "quantity" and evidence.dim == claim.dim
                and claim.key == evidence.key)
    if claim.kind == "flag":
        return evidence.kind == "flag" and (
            claim.key == evidence.key
            or ("=" not in claim.key and evidence.key.split("=", 1)[0] == claim.key))
    if claim.kind == "path":
        return evidence.kind == "path" and _path_within(claim.key[5:], evidence.key[5:])
    if claim.kind == "quoted":
        return evidence.kind == "quoted" and quoted_equal(claim.key[6:], evidence.key[6:])
    return claim.key == evidence.key


def _path_within(claim: str, evidence: str) -> bool:
    """``claim`` names ``evidence`` or one of its whole segments ("cache.py" in src/cache.py).

    Case is significant and a partial segment never matches ("cache.py" is not
    "mycache.py").
    """
    if claim == evidence:
        return True
    want = claim.rstrip("/")
    if not want:
        return False
    start = evidence.find(want)
    while start >= 0:
        end = start + len(want)
        if (start == 0 or evidence[start - 1] in "/:") and (
                end == len(evidence) or evidence[end] in "/?#:"):
            return True
        start = evidence.find(want, start + 1)
    return False


def quoted_equal(claim: str, evidence: str) -> bool:
    """A quoted single token compares exactly; quoted prose ignores case and spacing."""
    if " " in claim or " " in evidence:
        return " ".join(claim.casefold().split()) == " ".join(evidence.casefold().split())
    return claim == evidence


def quoted_in(inner: str, text: str) -> bool:
    """The quoted value ``inner`` occurs as whole words in ``text`` (quote marks optional)."""
    if not inner.strip():
        return False
    flags = re.I if " " in inner.strip() else 0
    pattern = r"(?<![\w-])" + r"\s+".join(re.escape(p) for p in inner.split()) + r"(?![\w-])"
    return re.search(pattern, normalize(text), flags) is not None


# -- words, stems and sentences --------------------------------------------------------
# Words in any alphabet ("configuração", "außer", "für"): an accented letter never splits
# a word into fragments that could match or miss by accident. ASCII text reads as before.
_WORD_RE = re.compile(r"[^\W\d_]\w*(?:['.-]\w+)*")
STOPWORDS = frozenset(re.findall(r"\S+", """
a an the and or but if then else of to in on at by for with from into onto about as is are
was were be been being am do does did done doing have has had having can could would should
shall will may might must so than that this these those there here it its it's they them
their theirs we our ours us you your yours i me my mine he him his she her hers who whom
which what when where why how all any both each few more most other some such only own same
too very just also now again still even ever yet already please thanks thank okay ok yes
yeah sure let lets let's make makes made making get gets got gotten use uses used using via
per etc e.g i.e need needs needed want wants wanted like one ones thing things way ways set
sets setting run runs ran running go goes went going see seen look looks try tries tried
because since while within without after before over under up down out off back really
actually basically simply maybe perhaps instead rather either neither nor not no never none
nothing nobody always every everything something anything much many lot lots well good bad
there's that's what's don't doesn't didn't isn't aren't wasn't weren't won't wouldn't
shouldn't mustn't can't cannot couldn't haven't hasn't hadn't i'm i've i'll i'd we're
we've you're you've they're user users note rationale during until across between against
toward towards upon among through throughout inside outside beside besides behind beyond
around near onto unless whether though although however also via
"""))
_STEM_RULES = (  # (suffix, replacement, minimum word length)
    ("ingly", "", 8), ("edly", "", 7), ("ies", "y", 5), ("ied", "y", 5), ("ing", "", 6),
    ("sses", "ss", 6), ("xes", "x", 5), ("ches", "ch", 6), ("shes", "sh", 6), ("ed", "", 5),
    ("es", "", 5), ("ly", "", 6),
)


def stem(word: str) -> str:
    """Crude suffix stripping so ``expires``/``expired``/``expire`` compare equal."""
    w = word.casefold().strip("'.-")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, repl, minimum in _STEM_RULES:
        if w.endswith(suffix) and len(w) >= minimum:
            w = w[: len(w) - len(suffix)] + repl
            if suffix in ("ing", "ed") and len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            break
    else:
        if w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


@dataclass(frozen=True, slots=True)
class Token:
    text: str  # casefolded surface
    stem: str
    start: int
    end: int
    content: bool


def tokens(masked: str) -> list[Token]:
    out: list[Token] = []
    for m in _WORD_RE.finditer(masked):
        raw = m.group().casefold()
        content = (raw not in STOPWORDS and len(raw) >= 3 and not raw.endswith("n't")
                   and not _elided_negation(raw) and raw not in _NEGATORS
                   and raw not in _CONCORD and raw not in _HEDGE_WORDS)
        out.append(Token(raw, stem(raw), m.start(), m.end(), content))
    return out


def _elided_negation(word: str) -> bool:
    """French "n'" before a vowel ("n'utilisez", "n'est"): the first half of "ne ... pas"."""
    return len(word) > 2 and word.startswith("n'")


_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*[ \t]+(?=\S)|[ \t]*\n+[ \t]*")


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    """``[start, end)`` of each sentence in ``text`` (newline or terminal punctuation)."""
    out: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_END.finditer(text):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(text)))
    trimmed: list[tuple[int, int]] = []
    for start, end in out:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            trimmed.append((start, end))
    return trimmed


def enclosing_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Bounds of the complete sentence(s) of ``text`` overlapping ``[start, end)``."""
    lo, hi = start, end
    for s_start, s_end in sentence_bounds(text):
        if s_end > start and s_start < max(end, start + 1):
            lo, hi = min(lo, s_start), max(hi, s_end)
    return lo, hi


# -- polarity, mood and outcome lexicons ------------------------------------------------
_NEGATORS = frozenset(re.findall(r"\S+", """
not no never none nothing nobody neither nor cannot without avoid avoids avoided avoiding
disable disables disabled disabling exclude excludes excluded excluding deny denies denied
denying forbid forbids forbade forbidden disallow disallows disallowed prohibit prohibits
prohibited reject rejects rejected rejecting skip skips skipped skipping
dont doesnt didnt isnt arent wasnt werent wont wouldnt shouldnt cant couldnt mustnt hasnt
havent hadnt neednt
ne non sans não nao sem nicht kein keine keinen keinem keiner keines nie niemals ohne senza
"""))
# Negative concord: in French, Spanish, Portuguese and Italian a second negative word
# agrees with the first instead of cancelling it ("ne ... pas", "no ... nunca", "não ...
# nada"). Such a word negates only when no negation precedes it in the clause ("c'est
# pas", "nunca uses").
_CONCORD = frozenset(re.findall(r"\S+", """
pas jamais rien aucun aucune nunca nada nadie ningún ninguno ninguna jamás tampoco nem
nenhum nenhuma ninguém niente nulla nessuno nessuna nessun
"""))
_NEGATOR_PAIRS = frozenset({("instead", "of"), ("rather", "than"), ("no", "longer"),
                            ("turn", "off"), ("switch", "off"), ("opt", "out"),
                            ("leave", "out"), ("rule", "out")})
_NOT_NEGATING = frozenset({("not", "only"), ("not", "just"), ("no", "doubt"),
                           ("no", "matter"), ("non", "seulement"), ("pas", "seulement"),
                           ("não", "só"), ("não", "apenas"), ("nao", "apenas"),
                           ("no", "solo"), ("no", "sólo"), ("nicht", "nur"), ("non", "solo")})
_SCOPE_BREAK_WORDS = frozenset({"but", "however", "whereas", "although", "though", "yet"})
_COMMA_RESET = frozenset(re.findall(r"\S+", """
use run set keep add try prefer enable call pass put make switch install i we you it they
this that then so instead rather just only but however please let lets let's start
"""))
_HEDGE_WORDS = frozenset(re.findall(r"\S+", """
maybe perhaps possibly probably might unsure guess hypothetically hypothetical suppose
supposing imagine pretend seemingly apparently allegedly supposedly reportedly
peut-être probablement éventuellement quizás quizá probablemente posiblemente talvez
provavelmente possivelmente vielleicht wahrscheinlich möglicherweise eventuell forse
probabilmente possibilmente
"""))
# Words that limit or frame a rule: quoting one ("`only`") marks emphasis, not a value.
_QUALIFIER_WORDS = frozenset(re.findall(r"\S+", """
sometimes occasionally usually often rarely seldom frequently typically generally normally
mostly partially partly temporarily permanently solely exclusively until till forever
"""))
_FUNCTION_WORDS = STOPWORDS | _NEGATORS | _HEDGE_WORDS | _QUALIFIER_WORDS
_HEDGE_PHRASES = ("what if", "not sure", "i think", "i believe", "i guess", "could be",
                  "it seems", "seems to", "seems like", "in theory")
# The same hedges in French, Spanish, Portuguese, German and Italian, as whole words.
_HEDGE_PHRASE_XL = re.compile(
    r"(?<!\w)(?:tal vez|a lo mejor|je pense que|je crois que|il semble|creo que|acho que|"
    r"parece que|ich glaube|ich denke|credo che|penso che|sembra che)(?!\w)")
# A suggestion is not a fact ("we could shard the table"); "we could not reproduce it" is.
_SUGGESTION_RE = re.compile(
    r"(?i)\b(?:we|you|one) could\b(?!\s+(?:not|never)\b|n't)"
    r"|\b(?:one|an|another) idea\b|\b(?:one|another) option\b"
)
# A leading label that marks the rest as tentative ("Draft idea: ...", "Proposal - ...",
# "Option 2: ..."). Plain headers ("Options:", "Sample rate:") are not labels.
_TENTATIVE_LABEL = re.compile(
    r"(?i)^\W*(?:(?:[\w-]+\s+){0,2}(?:drafts?|ideas?|proposals?|proposed|suggestions?|"
    r"suggested|brainstorm(?:ing)?|hypothes[ie]s|hypothetical|examples?|guess(?:es)?|"
    r"speculation|speculative|untested|unverified|tentative|wip)(?:\s+[\w-]+){0,2}\s*"
    r"(?:\d{1,2}\s*)?|(?:option|alternative|approach|idea)\s*(?:\d{1,2}|[a-c])\s*)"
    r"(?::|\s-\s)"
)
_QUESTION_START = re.compile(
    r"^\W*(?:(?:what|why|how|which|who|where)\s+(?:is|are|was|were|do|does|did|can|could|"
    r"should|would|will|has|have)\b|"
    r"(?:should|shall|can|could|would|will|do|does|did|is|are|was|were|has|have|had|may|"
    r"might)\s+(?:i|we|you|it|they|he|she|this|that|there|the|our|my|your|a|an|these|"
    r"those)\b)",
    re.I,
)
_NOT_QUESTION = re.compile(r"^\W*(?:(?:do|does|did)\s+not\b|don't\b|doesn't\b|didn't\b)", re.I)
_REQUEST_RE = re.compile(
    r"(?i)\b(?:please|can you|could you|would you|will you|let's|lets|let us|need to|"
    r"needs to|should we|we should|you should|todo|to do:|plan to|planning to|going to|"
    r"want to|wants to|i'd like|try to|we will|i will|i'll|we'll|will now)\b"
)
_CONDITIONAL_RE = re.compile(r"(?i)^\W*(?:if|unless|in case|whenever|assuming)\b")
_DIRECTIVE_START = re.compile(
    r"(?i)^\W*(?:always|never|do not|don't|must|should|please|make sure|remember to|"
    r"keep|avoid|prefer|use|run|set|add|fix|ensure|only|stop|start|check|verify|test|"
    r"write|document|install|configure|enable|disable|pass|send|export|call)\b"
)
# Text after these markers reports or conditions, it does not assert ("before saying X").
_SUBORDINATE_RE = re.compile(
    r"(?i)\b(?:before|until|unless|if|when|whenever|whether|saying|claiming|declaring|"
    r"reporting|marking|calling it|instead of|rather than|so that)\b"
)
# Verb forms that only frame a report ("before saying the loader is fixed", "claiming it
# is done"): the report, not the verb, carries the statement's subject. Forms that are
# also nouns ("claim", "report", "state") are not listed.
REPORTING_WORDS = frozenset(re.findall(r"\S+", """
say says said saying claimed claiming declare declares declared declaring reported
reporting stated stating announced announcing asserted asserting mentioned mentioning
"""))
_IMPERATIVE_VERBS = frozenset(re.findall(r"\S+", """
add fix migrate implement deploy remove upgrade downgrade refactor replace rename move enable
disable merge release ship create update change configure install switch convert rewrite
patch revert restore write document build drop delete port bump investigate check verify
test benchmark measure reproduce
"""))
# A known verb right after the first word makes that word a subject ("Deploy fails").
_SUBJECT_FOLLOWERS = frozenset(re.findall(r"\S+", """
is are was were has have had fails failed failing works worked returns returned succeeds
succeeded passes passed breaks broke crashes crashed hangs hung times timed takes took
needs runs ran keeps stays remains uses used will would should can could must may might
does did do now still already also never always no longer
"""))
_MODAL_BEFORE = frozenset(re.findall(r"\S+", """
to should must will would could can may might need needs please shall be let lets let's
"""))
COMPLETION_WORDS = frozenset(re.findall(r"\S+", """
fixed repaired patched resolved corrected solved added implemented created introduced wrote
written built documented migrated moved ported switched converted replaced renamed
relocated removed deleted dropped deprecated deployed released shipped published merged
upgraded downgraded bumped updated changed refactored rewrote rewritten restored reverted
completed finished executed tested verified benchmarked measured reproduced validated
"""))
SUCCESS_WORDS = frozenset(re.findall(r"\S+", """
pass passed passes passing succeeded succeeds succeed success successful successfully green
works worked fixed resolved solved
"""))
FAILURE_WORDS = frozenset(re.findall(r"\S+", """
fail failed fails failing failure failures broken broke crash crashed crashes crashing
regression regressed panicked traceback errored
"""))
_SUCCESS_PHRASE_RE = re.compile(
    r"(?i)\b(?:no errors?|zero errors?|without errors?|zero downtime|no downtime|"
    r"0 (?:failed|failures?|errors?)\b|exit(?: code| status)? 0\b)"
)
_FAILURE_PHRASE_RE = re.compile(
    r"\b[1-9]\d* (?:failed|failures?|errors?)\b|\b[Ee]xit(?: code| status)? [1-9]\d*\b|"
    r"\b[Ww]ith (?:(?:some|many|several|multiple|a few|new|an?|[1-9]\d*) )?"
    r"(?:errors?|failures?|exceptions?)\b|"
    r"\b[A-Za-z]+(?:Error|Exception)\b|\bFAILED\b|\b[Nn]on-?zero exit\b|"
    r"\b[Cc]ommand not found\b|\b[Pp]ermission denied\b|\b[Nn]o such file\b"
)
_NOT_OUTCOME = re.compile(
    r"(?i)\bworking (?:directory|dir|tree|copy|set|group|day|hours?)\b|"
    r"\bpass(?:es|ed)? (?:the |a |an |through |it |them |to |as |along |over )|"
    r"\bfail-?(?:safe|over|fast)\b|\bgreen(?:field|let)\b"
)
_UNIVERSAL_RE = re.compile(
    r"(?i)\b(?:all|every|each|entire|whole|100%|zero (?:failures?|errors?)|no "
    r"(?:failures?|errors?)|none (?:of them |of the \w+ )?failed)\b"
)
_CONTRAST_WORDS = (
    "read write", "input output", "upload download", "request response", "client server",
    "primary replica", "primary secondary", "master replica", "leader follower",
    "source target", "source destination", "minimum maximum", "min max", "lower upper",
    "inbound outbound", "ingress egress", "upstream downstream", "first last", "head tail",
    "local remote", "staging production", "dev prod", "debug release", "major minor",
    "sync async", "synchronous asynchronous", "static dynamic", "internal external",
    "public private", "ascending descending", "horizontal vertical", "left right",
    "increase decrease", "increased decreased", "added removed", "add remove",
    "true false", "encrypt decrypt", "compress decompress", "serialize deserialize",
    "import export", "push pull", "producer consumer", "sender receiver", "parent child",
    "older newer", "earlier later", "before after", "frontend backend", "server client",
    "lazy eager", "optional required", "allowlist denylist", "whitelist blacklist",
    "high low", "higher lower", "fast slow", "faster slower", "long short", "longer shorter",
    "large small", "larger smaller", "big small", "hot cold", "strict lenient", "strict loose",
    "verbose quiet", "online offline", "connect disconnect", "mount unmount", "install uninstall",
    "lock unlock", "encode decode", "start stop", "open close", "show hide", "attach detach",
    "allow block", "grant revoke", "light dark", "uppercase lowercase", "prefix suffix",
    "inner outer", "newest oldest", "ascending descending",
)


def _contrast_pairs() -> frozenset[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for item in _CONTRAST_WORDS:
        left, right = (stem(w) for w in item.split())
        pairs.update({(left, right), (right, left)})
    return frozenset(pairs)


CONTRAST_PAIRS = _contrast_pairs()


def contrasted(claim: set[str], evidence: set[str]) -> tuple[str, str] | None:
    """A contrasting qualifier swap such as ``read`` -> ``write`` (claim, evidence)."""
    for left, right in sorted(CONTRAST_PAIRS):
        if left in claim and right in evidence and left not in evidence and right not in claim:
            return left, right
    return None


@dataclass(frozen=True, slots=True)
class Sentence:
    """One analysed sentence: literal-masked tokens with negation status and mood."""

    text: str  # normalized sentence text
    tokens: tuple[Token, ...]
    negated: tuple[bool, ...]
    literals: tuple[Literal, ...]  # offsets relative to ``text``
    literal_negated: tuple[bool, ...]
    question: bool
    hedged: bool
    request: bool
    conditional: bool
    directive: bool
    joins: frozenset[int] = frozenset()  # token positions where a new action begins
    aside: tuple[int, int] | None = None  # character range with its own negation

    def __hash__(self) -> int:
        # A cached lexical lookup can run once per word. Reuse the text hash
        # instead of walking the whole token stream on every lookup. Two
        # readings of the same words still compare all fields for equality.
        return hash((self.text, len(self.tokens), len(self.literals)))

    def content(self) -> dict[str, bool]:
        """``stem -> negated`` of content tokens (stems seen with both statuses dropped)."""
        out: dict[str, bool] = {}
        clash: set[str] = set()
        for tok, neg in zip(self.tokens, self.negated, strict=True):
            if not tok.content:
                continue
            if tok.stem in out and out[tok.stem] != neg:
                clash.add(tok.stem)
            out.setdefault(tok.stem, neg)
        return {k: v for k, v in out.items() if k not in clash}

    def stems(self) -> set[str]:
        return {tok.stem for tok in self.tokens if tok.content}

    @property
    def asserted(self) -> bool:
        """A plain statement: not a question, hedge, request or condition."""
        return not (self.question or self.hedged or self.request or self.conditional)


# The past and base forms coincide. Timing and actor checks must agree on
# where a description like "the amount the accountant offset" begins.
UNCHANGED_PAST = frozenset(re.findall(r"\S+", """
set reset preset offset upset put cut hit let read quit shut cost spread split burst cast
broadcast forecast hurt bet
"""))


_JOINT = frozenset({"and", "or", "while", "because", "since", "when", "then", "so",
                    "where", "after", "before", "unless", "once", "until", "if", "whenever"})
_AFTER_JOIN = frozenset({"now", "else", "later"})
_PERSONAL = frozenset({"i", "we", "you", "he", "she", "it", "they"})
_NEGATED_AUX = frozenset({"am", "is", "are", "was", "were", "do", "does", "did", "can", "may",
                          "has", "have", "had", "could", "will", "would", "must", "should"})


def independent_action(toks: Sequence[Token], idx: int, text: str) -> bool:
    """A new subject or explicit negative starts an independent action after a join.

    "We don't send or store logs" has one shared negative. In "we don't send
    logs and we don't store files" the second negative belongs to "store".
    Stop at punctuation so a later clause cannot cancel a shared negative.
    """
    if toks[idx].text not in _JOINT or idx + 2 >= len(toks):
        return False
    if _gap_breaks(text, toks[idx].end, toks[idx + 1].start):
        return False
    # A sequencing word can intervene before the new subject. It does
    # not itself end a shared negative ("do not collect and then store").
    subject = idx + 1
    while subject < min(len(toks) - 1, idx + 3) and toks[subject].text in _AFTER_JOIN:
        subject += 1
    if toks[subject].text in _PERSONAL:
        return True
    for j in range(idx + 1, min(len(toks) - 1, idx + 6)):
        word, following = toks[j].text, toks[j + 1].text
        # A state can close a coordinated condition before the next negative
        # ("with A and B disabled do not ..."). Keep both settings together.
        if word in _JOINT or word in _SCOPE_BREAK_WORDS or state_participle(word):
            break
        if word in {"never", "cannot"} or word.endswith("n't"):
            return True
        if _gap_breaks(text, toks[j].end, toks[j + 1].start):
            break
        # A copular clause may have no action for the predicate reader
        # ("while the auditor is away"). Leave joined settings together.
        if (j > idx + 1 and word in {"is", "are", "was", "were"}
                and toks[j - 1].content and following not in STATE_OF):
            return True
        if ((word == "no" and following == "longer")
                or (word in _NEGATED_AUX and following == "not")):
            return True
    return False


def _resets(between: str, token: str) -> bool:
    return bool(re.search(r"[;:!?]|\.(?:\s|$)", between) or token in _SCOPE_BREAK_WORDS
                or ("," in between and token in _COMMA_RESET))


def _named_joins(sent: Sentence, lowered: str) -> set[int]:
    """Conjunctions followed by a predicate with its own written subject.

    Only the role positions are needed. A subject inherited from the earlier
    action must not end a shared negative ("do not collect or store data").
    The written subject of a passive is the thing acted on.
    """
    from aitopsy.policy import support_scope, support_slots
    from aitopsy.policy.support_predicates import predicates

    joins = set()
    for action in predicates(sent):
        phrase = action.patient if action.passive else action.actor
        if not phrase or phrase[0].kind not in {"word", "function"}:
            continue
        first = phrase[0].index
        verb = action.verb.index
        while first and sent.tokens[first - 1].text in _AFTER_JOIN:
            first -= 1
        if not (0 < first < verb and sent.tokens[first - 1].text in _JOINT):
            continue
        # A plural noun before "any longer" can look like a finite verb.
        # The split negative needs its first half in the same clause.
        if verb + 1 < len(sent.tokens) and support_scope.split_ending(
                lowered, sent.tokens[verb + 1].start):
            continue
        # Reject the reading of "customer support records" as a new
        # subject and bare verb. "Customers support ..." does agree.
        if (phrase[-1].end == sent.tokens[verb - 1].end
                and support_slots._verb_forms(sent.tokens[verb]) == {"base"}):
            subject = support_slots._subject(sent, phrase, len(phrase) - 1)
            if subject and subject[0] == "one":
                continue
        joins.add(first - 1)
    return joins


# -- the state of a setting ---------------------------------------------------------------
# Shared with :mod:`aitopsy.policy.support_states`, which reads each state with its
# setting. Both modules use these words, so a setting is the same phrase in both.
# axis -> (positive forms, negative forms)
STATE_AXES = {
    "enable": ("enable enables enabled enabling activate activates activated",
               "disable disables disabled disabling deactivate deactivates deactivated"),
    "set": ("set", "unset"),
    "allow": ("allow allows allowed permit permits permitted",
              "deny denies denied disallow disallows disallowed forbid forbids forbade "
              "forbidden prohibit prohibits prohibited"),
    "include": ("include includes included", "exclude excludes excluded"),
    "accept": ("accept accepts accepted", "reject rejects rejected"),
    # Only after the setting ("retries are on", "with the port open"): before a noun these
    # words are prepositions, verbs or other adjectives ("on the branch", "open the file").
    "on": ("on", "off"),
    "open": ("open", "closed"),
    "active": ("active", "inactive"),
    "running": ("running", "stopped"),
}
STATE_PREDICATIVE = frozenset({"set", "on", "open", "active", "running"})  # read after only
STATE_OF = {word: (axis, sign) for axis, forms in STATE_AXES.items()
            for sign, words in zip((True, False), forms, strict=True)
            for word in words.split()}
STATE_COPULAS = frozenset(re.findall(r"\S+", """
is are was were be been being am remain remains remained stay stays stayed become becomes
became get gets got
"""))
STATE_AUXILIARIES = frozenset(re.findall(r"\S+", """
will would should must can could may might shall has have had do does did
"""))
STATE_NEGATIONS = frozenset({"not", "never", "no"})
STATE_ADVERBS = frozenset(re.findall(r"\S+", """
still now currently already always again also longer then once otherwise ever
"""))
STATE_DETERMINERS = frozenset(re.findall(r"\S+", """
the a an this that these those its their our your his her my all any every each
"""))
STATE_MAX_LINK = 4  # auxiliaries, adverbs and negations between a setting and its state
STATE_MAX_SETTING = 3  # keys of one noun phrase of a setting (a name or a qualifier)
STATE_MAX_MEMBERS = 6  # coordinated settings that share one state ("A, B and C are off")


def state_participle(word: str) -> bool:
    """``word`` is a state that can describe a setting written before it."""
    return word in STATE_OF and (word.endswith("ed") or word in ("set", "unset", "forbidden")
                                 or STATE_OF[word][0] in STATE_PREDICATIVE)


def state_link_word(word: str) -> bool:
    """``word`` may stand between a setting and its state ("are not currently")."""
    return (word in STATE_COPULAS or word in STATE_AUXILIARIES or word in STATE_NEGATIONS
            or word.endswith("n't") or word in STATE_ADVERBS
            or (len(word) > 4 and word.endswith("ly")))


# A state read as a negator that only describes its subject after a form of "be", "get"
# or "become" ("retries are disabled", "uploads remain denied"), or after "with" and its
# setting ("with retries disabled"), negates nothing after it: the state is compared with
# its setting instead (:mod:`aitopsy.policy.support_states`). With an object ("users are
# denied access") it still negates. Inside a condition ("when retries are disabled keep
# ...") the state ends the condition, so a word right after it opens the main clause
# unless the state takes an object of its own ("denied access", "allowed uploads").
_OBJECT_STATES = frozenset(re.findall(r"\S+", """
denied forbidden disallowed prohibited allowed permitted
"""))
# Words that open a condition whose state describes its own setting.
_STATE_CONDITIONS = frozenset(re.findall(r"\S+", """
when whenever while whilst if unless once until till with as because since provided
"""))
_CLAUSE_GAP = re.compile(r"[,;:!?]|\.(?:\s|$)")
_OLD_STATE_ADVERBS = frozenset({"still", "now", "currently", "already", "always"})


def _main_verb(word: str) -> bool:
    return (word in _IMPERATIVE_VERBS or word in _COMMA_RESET
            or bool(_DIRECTIVE_START.match(word)))


# A qualifier after a setting's name ("email alerts in staging", "alerts on Windows").
STATE_QUALIFIERS = frozenset({"in", "on", "at", "for", "of", "from", "under"})
STATE_JOINS = frozenset({"and", "or"})


def _setting_back(items: Sequence[_Item], idx: int, text: str,
                  cross: bool) -> tuple[list[int], int]:
    """Indexes of the noun phrase that ends right before ``items[idx]``, and the index of
    the item before it. ``cross`` lets a list comma separate the phrase from ``idx``."""
    found: list[int] = []
    prev = items[idx]
    k = idx - 1
    while k >= 0 and len(found) < STATE_MAX_SETTING:
        it = items[k]
        if _gap_breaks(text, it.end, prev.start, comma=not (cross and k == idx - 1)):
            break
        if it.word in STATE_OF or (found and it.word in _STATE_CONDITIONS):
            break  # the previous state has its own reading
        if not found and not it.word and k > 0 and items[k - 1].word in STATE_QUALIFIERS:
            prev, k = items[k - 1], k - 2  # "the proxy timeout in src/cache.py is set"
            continue
        if it.key is None:
            if it.word not in STATE_DETERMINERS or found:
                break  # a determiner opens the phrase: nothing before it belongs to it
        else:
            found.append(k)
        prev = it
        k -= 1
    return found, k


def _setting_opening(items: Sequence[_Item], k: int, text: str) -> int:
    """``k``, or the item before it when ``items[k]`` is the phrase's determiner."""
    if (k >= 0 and items[k].word in STATE_DETERMINERS
            and not _gap_breaks(text, items[k].end, items[k + 1].start)):
        return k - 1
    return k


def setting_phrase(items: Sequence[_Item], idx: int,
                   text: str) -> tuple[list[list[int]], int]:
    """Each setting written right before ``items[idx]`` as the indexes of its content
    words, and the index of the item before the first one (-1 at the start).

    The one bounded reading of a setting, shared by the negation scope here and by
    :mod:`aitopsy.policy.support_states`. A setting keeps up to two qualifiers ("email
    alerts in staging", "retries for uploads in staging"); coordinated or listed settings
    ("email alerts and push notifications", "alerts, alarms and pings") are read one by
    one, at most :data:`STATE_MAX_MEMBERS` of them.
    """
    members: list[list[int]] = []
    anchor, listed = idx, False
    before = idx - 1
    while len(members) < STATE_MAX_MEMBERS:
        found, k = _setting_back(items, anchor, text, listed)
        if not found:
            break
        for _ in range(2):
            j = _setting_opening(items, k, text)
            if not (j >= 1 and items[j].word in STATE_QUALIFIERS
                    and not _gap_breaks(text, items[j].end, items[j + 1].start)):
                break
            head, before = _setting_back(items, j, text, False)
            if not head:
                break
            found += head
            k = before
        members.append(found)
        j = before = _setting_opening(items, k, text)
        if (j >= 0 and items[j].word in STATE_JOINS
                and not _gap_breaks(text, items[j].end, items[j + 1].start)):
            anchor, listed = j, True  # "email alerts and push notifications"
        elif (listed and j >= 0 and items[j].key
              and "," in text[items[j].end:items[j + 1].start]
              and not _gap_breaks(text, items[j].end, items[j + 1].start, comma=False)):
            anchor = j + 1  # "alerts, alarms and pings": a list comma
        else:
            break
    return members, before


def setting_opener(items: Sequence[_Item], idx: int, text: str) -> str:
    """The word that opens the settings written right before ``items[idx]`` ("with" in
    "with email alerts in staging disabled"), or "" when there is none."""
    members, before = setting_phrase(items, idx, text)
    if not members or before < 0 or _gap_breaks(text, items[before].end,
                                                 items[before + 1].start):
        return ""
    return items[before].word


@lru_cache(maxsize=1024)
def _with_states(sent: Sentence) -> frozenset[int]:
    """Offsets of states governed by "with", including settings qualified by a path.

    Walk the same words and literals as the setting reader. Reading just the
    unmasked words would leave "in" dangling in "with alerts in src/x.py disabled".
    """
    if not any(t.text == "with" for t in sent.tokens):
        return frozenset()
    items = _items(sent)
    return frozenset(it.start for i, it in enumerate(items)
                     if it.word in STATE_OF and setting_opener(items, i, sent.text) == "with")


def _described_state(sent: Sentence, idx: int, gap: str, lowered: str,
                     condition: bool) -> int | None:
    """Negations of the state ``toks[idx]`` describes its setting with, or ``None``.

    The count covers the negations between the setting and the state ("are not
    disabled"); they belong to the state, not to what follows it.
    """
    toks = sent.tokens
    word = toks[idx].text
    if not state_participle(word):
        return None
    nxt = toks[idx + 1] if idx + 1 < len(toks) else None
    if (word in _OBJECT_STATES and nxt and nxt.text in {"to", "from"}
            and not _CLAUSE_GAP.search(gap)):
        # "is forbidden to send" and "is prohibited from sending" deny
        # the action that follows. The preposition does not end the rule.
        return None
    ends = nxt is None or not nxt.content or bool(_CLAUSE_GAP.search(gap))
    if not condition:
        # Outside a condition only a state right after a copula and adverbs describes
        # its setting, and only when no object follows ("users are denied access").
        if word not in _NEGATORS or not ends:
            return None
        k = idx - 1
        while k >= 0 and idx - k <= 3 and toks[k].text in _OLD_STATE_ADVERBS:
            k -= 1
        return 0 if k >= 0 and toks[k].text in STATE_COPULAS else None
    negations = 0
    copula = False
    k = idx - 1
    while k >= 0 and idx - k <= STATE_MAX_LINK and state_link_word(toks[k].text) and (
            not _CLAUSE_GAP.search(lowered[toks[k].end:toks[k + 1].start])):
        if toks[k].text in STATE_COPULAS:
            copula = True
        elif toks[k].text in STATE_NEGATIONS or toks[k].text.endswith("n't"):
            negations += 1
        k -= 1
    if not copula and not (k == idx - 1 and toks[idx].start in _with_states(sent)):
        return None
    if not ends and word in _OBJECT_STATES and not _main_verb(nxt.text):
        return None  # "when guests are denied access ...": an object, not the main clause
    return negations


@lru_cache(maxsize=1024)
def separate_state(sent: Sentence, *, evidence: bool = False) -> Sentence:
    """Supply the optional comma after a leading setting for action alignment.

    Only the role comparison uses this view. The quotation, literal offsets
    and negation checks always use the source as written.
    """
    toks = sent.tokens
    first = int(bool(toks) and toks[0].text == "only")
    if len(toks) <= first or toks[first].text not in _STATE_CONDITIONS:
        return sent
    for i in range(first + 2, min(len(toks) - 1, 48)):
        state, nxt = toks[i], toks[i + 1]
        if not state_participle(state.text):
            continue
        gap = sent.text[state.end:nxt.start]
        if not gap.isspace():
            return sent
        if nxt.text in {"and", "or", "by", "to", "for", "on", "in", "at", "with", "from"}:
            continue
        if state.text in {"on", "off"} and not _main_verb(nxt.text):
            continue
        if _described_state(sent, i, gap, fold(sent.text), True) is not None:
            return analyse(sent.text[:state.end] + "," + sent.text[state.end:], evidence=evidence)
    return sent


def _scope_flags(masked: str, sent: Sentence, joins: frozenset[int],
                 aside: tuple[int, int] | None
                 ) -> tuple[list[bool], list[int]]:
    """Per-token negation status and the parity in force *after* each token."""
    toks = sent.tokens
    flags: list[bool] = []
    after: list[int] = []
    parity = 0
    negated_here = False  # a negation already holds in this clause (negative concord)
    condition = False  # a condition marker opened the current clause
    alternative = -1  # start of an option excluded by "instead of" or "rather than"
    lowered = fold(masked)
    outer = None
    for idx, tok in enumerate(toks):
        if aside is not None:
            if outer is None and aside[0] <= tok.start < aside[1]:
                outer = parity, negated_here, condition
                parity, negated_here, condition = 0, False, False
            elif outer is not None and tok.start >= aside[1]:
                parity, negated_here, condition = outer
                outer = None
        if idx and (_resets(lowered[toks[idx - 1].end:tok.start], tok.text)
                    or idx in joins):
            parity = 0
            negated_here = False
            condition = False
            alternative = -1
        # In "use A instead of B for shipping", only B is excluded. End
        # that single negation before a shared purpose following a short noun
        # phrase. Never cancel a separate negative instruction or condition.
        if (tok.text == "for" and parity == 1 and 0 <= alternative < idx
                and idx - alternative <= 6 and not condition and outer is None
                and all(t.content or t.text in {"a", "an", "the"}
                        for t in toks[alternative:idx])):
            parity = 0
            negated_here = False
            alternative = -1
        flags.append(bool(parity % 2))
        nxt = toks[idx + 1].text if idx + 1 < len(toks) else ""
        gap = lowered[tok.end:toks[idx + 1].start] if idx + 1 < len(toks) else lowered[tok.end:]
        described = (_described_state(sent, idx, gap, lowered, condition)
                     if tok.text in STATE_OF else None)
        if tok.text in _STATE_CONDITIONS:
            condition = True
        if described is not None:
            # "when retries are disabled, keep ...": compared as the state of "retries".
            # Inside a condition its own negation ("when retries are not enabled keep
            # ...") ends with it, so the main clause keeps its polarity.
            parity -= described
        elif (tok.text, nxt) in _NOT_NEGATING:
            pass
        elif (tok.text, nxt) in _NEGATOR_PAIRS:
            if not parity and tok.text in {"instead", "rather"}:
                alternative = idx + 2
            parity += 1
            negated_here = True
        elif tok.text == "no" and (not nxt or re.match(r"\s*[,.!:;-]", gap)):
            pass  # an interjection ("No, use 6432") is not a negation
        elif tok.text in _CONCORD:
            if not negated_here:  # "c'est pas", "nunca uses"; "ne ... pas" negates once
                parity += 1
                negated_here = True
        elif tok.text in _NEGATORS or tok.text.endswith("n't") or _elided_negation(tok.text):
            parity += 1
            negated_here = True
        after.append(parity)
    return flags, after


def _literal_flags(masked: str, toks: list[Token], after: list[int],
                   literals: Sequence[Literal], aside: tuple[int, int] | None) -> list[bool]:
    """Track the last word inside and outside the description in reading order."""
    out: list[bool] = []
    lowered = fold(masked)
    last: dict[bool, int] = {}
    cursor = 0
    for lit in literals:
        while cursor < len(toks) and toks[cursor].end <= lit.start:
            within = aside is not None and aside[0] <= toks[cursor].start < aside[1]
            last[within] = cursor
            cursor += 1
        inside = aside is not None and aside[0] <= lit.start < aside[1]
        idx = last.get(inside, -1)
        if idx < 0:
            out.append(False)
            continue
        between = lowered[toks[idx].end:lit.start]
        out.append(bool(after[idx] % 2) and not re.search(r"[;:!?]|\.(?:\s|$)", between))
    return out


def analyse(text: str, *, evidence: bool = False) -> Sentence:
    """Analyse ``text`` as one sentence (callers split with :func:`sentence_bounds`).

    Results are immutable and memoized: the same evidence sentence is read by Map,
    compile, rollups, review and verification.
    """
    return _analyse(text, evidence)


# Markdown emphasis with single underscores around ordinary words ("_not_", "_only on
# Linux_"). Identifiers ("_private_name", "__init__") and path segments are left alone.
_EMPHASIS_RE = re.compile(
    r"(?<![\w/\\.`'*-])_(?=[A-Za-z])([A-Za-z]+(?:[ '-][A-Za-z]+){0,5})_(?![\w/\\.`'-])")


def plain_emphasis(text: str) -> str:
    """``text`` with underscore emphasis replaced by spaces (offsets are preserved)."""
    if "_" not in text:
        return text
    return _EMPHASIS_RE.sub(lambda m: f" {m.group(1)} ", text)


@lru_cache(maxsize=8192)
def _analyse(text: str, evidence: bool) -> Sentence:
    piece = plain_emphasis(normalize(text))
    literals = hard_literals(piece, evidence=evidence)
    masked = mask_literals(piece, literals)
    toks = tokens(masked)
    low = " ".join(piece.casefold().split())
    stripped = piece.rstrip().rstrip("\"')]*_`")
    question = stripped.endswith("?") or (
        bool(_QUESTION_START.match(piece)) and not _NOT_QUESTION.match(piece))
    hedged = (any(t.text in _HEDGE_WORDS for t in toks) or any(p in low for p in _HEDGE_PHRASES)
              or bool(_HEDGE_PHRASE_XL.search(low))
              or bool(_TENTATIVE_LABEL.match(piece) or _SUGGESTION_RE.search(piece)))
    first = toks[0] if toks else None
    second = toks[1].text if len(toks) > 1 else ""
    request = bool(_REQUEST_RE.search(piece)) or bool(
        first is not None and first.text in _IMPERATIVE_VERBS
        and second not in _SUBJECT_FOLLOWERS
        and not piece[:first.start].strip(" -*\u2022>#`'\"("))
    # Read the positions of subjects and actions before assigning their polarity.
    sent = Sentence(piece, tuple(toks), (False,) * len(toks), tuple(literals),
                    (False,) * len(literals), question, hedged,
                    request, bool(_CONDITIONAL_RE.match(piece)),
                    bool(_DIRECTIVE_START.match(piece)))
    lowered = fold(masked)
    joins = {i for i in range(len(toks)) if independent_action(toks, i, lowered)}
    aside = None
    if any(negation_trigger(sent, i) for i in range(len(toks))):
        if any(t.text in _JOINT and i not in joins for i, t in enumerate(toks)):
            joins.update(_named_joins(sent, lowered))
        # "The script we did not test updated ..." has neither punctuation
        # nor a relative pronoun. The same reader can locate that description.
        from aitopsy.policy.support_main_clause import subject_span

        aside = subject_span(sent)
    stops = frozenset(joins)
    flags, after = _scope_flags(masked, sent, stops, aside)
    return replace(sent, negated=tuple(flags), joins=stops, aside=aside,
                   literal_negated=tuple(_literal_flags(masked, toks, after, literals, aside)))


def sentences(text: str, *, evidence: bool = False) -> list[Sentence]:
    return [analyse(text[a:b], evidence=evidence) for a, b in sentence_bounds(text)]


_CLAUSE_SPLIT = re.compile(r"[,;:](?=\s)|\s(?:but|however|whereas|although|though)\s", re.I)


def clauses(text: str) -> list[str]:
    """Comma/semicolon/contrast clauses of one sentence ("Please fix X, Y moved")."""
    return [part.strip() for part in _CLAUSE_SPLIT.split(text) if part and part.strip()]


def main_clause(text: str) -> str:
    """Text before the first reporting/conditional marker ("before saying X")."""
    m = _SUBORDINATE_RE.search(text)
    return text[:m.start()] if m and m.start() > 0 else ("" if m else text)


_REPORTED_STATE_RE = re.compile(
    r"(?i)\b(?:now|landed|live|in place|rolled out|went out|is done|are done)\b")
# A claimed finished state ("the backfill is done", "went live"): a completion claim.
DONE_STATE_RE = re.compile(
    r"(?i)\b(?:is|are|was|were|now)\s+(?:now\s+|all\s+|fully\s+)?(?:done|complete|live)\b"
    r"|\bwent live\b|\blanded\b")
# Past participles that name a plan, a request or a state rather than a finished change:
# "the backfill is planned for Monday" reports no completed work.
_ADJECTIVE_ED = frozenset(re.findall(r"\S+", """
need needed based used cached expected related limited detailed advanced nested shared
supported required repeated scheduled unexpected allowed named fixed-size hard-coded
planned proposed intended requested suggested anticipated estimated targeted slated queued
delayed blocked assigned
"""))


def outcome_terms(sent: Sentence, *, evidence: bool = False, instruction: bool = False
                  ) -> tuple[bool, bool, bool]:
    """``(success, failure, completion)`` asserted in the main clause of ``sent``.

    Words after a reporting or conditional marker, under a modal ("should be fixed"),
    or negated ("did not pass" counts as failure) never assert success. ``evidence``
    also reads an ordinary past-tense verb or a reported state ("is live", "now uses")
    as a reported change; claims are held to the stricter completion lexicon. An
    ``instruction`` (:func:`instructs`: "Use 3 failing tests", "Make the tests pass")
    names an outcome without reporting one: there only a finite past-tense outcome word
    reports a result ("Test passed on Linux", "Only 3 tests failed").
    """
    main = main_clause(sent.text)
    if not main.strip():
        return False, False, False
    scoped = analyse(main) if main != sent.text else sent
    skip = [(m.start(), m.end()) for m in _NOT_OUTCOME.finditer(scoped.text)]
    cleaned = _NOT_OUTCOME.sub(lambda m: " " * len(m.group()), scoped.text)
    success = not instruction and bool(_SUCCESS_PHRASE_RE.search(cleaned))
    failure = not instruction and bool(_FAILURE_PHRASE_RE.search(cleaned))
    completion = False
    for idx, (tok, neg) in enumerate(zip(scoped.tokens, scoped.negated, strict=True)):
        if any(a <= tok.start < b for a, b in skip):
            continue
        prior = scoped.tokens[max(0, idx - 3):idx]
        # "Listens to customers and works on X" has two finite verbs.
        # The preposition before the noun cannot mark a later finite verb
        # as an infinitive. Keep "to run and pass" inside its original aim.
        if (len(prior) == 3 and prior[0].text == "to" and prior[2].text == "and"
                and tok.text in _SUBJECT_FOLLOWERS and tok.text.endswith("s")):
            prior = prior[1:]
        if {t.text for t in prior} & _MODAL_BEFORE:
            continue
        if instruction and tok.text not in _PAST_OUTCOMES:
            pass  # "failing tests", "make them pass": a name or a goal, not a result
        elif tok.text in SUCCESS_WORDS:
            if neg:
                failure = True
            else:
                success = True
        elif tok.text in FAILURE_WORDS:
            if neg:
                success = True
            else:
                failure = True
        reported = evidence and reported_change(tok.text)
        if not neg and (tok.text in COMPLETION_WORDS or reported):
            completion = True
    if evidence and _REPORTED_STATE_RE.search(cleaned):
        completion = True
    if DONE_STATE_RE.search(cleaned):
        completion = True
    return success, failure, completion


# Finite past-tense outcome words: a result even in a sentence shaped like an instruction.
_PAST_OUTCOMES = frozenset(
    {w for w in SUCCESS_WORDS | FAILURE_WORDS if w.endswith("ed")} | {"broke"})
# Imperatives that open an instruction without being a rule word ("Make the tests pass").
_INSTRUCTING = frozenset({"make", "get"})
_FINITE_FOLLOWERS = frozenset(w for w in _SUBJECT_FOLLOWERS if not w.endswith("ing"))


def instructs(sent: Sentence) -> bool:
    """``sent`` opens with an instruction ("Use 3 failing tests", "Make the tests pass").

    A rule or request (``directive``/``request``) or a leading "make"/"get" that the next
    word does not report on ("Make failed with exit code 2" is a report about make).
    """
    if sent.directive or sent.request:
        return True
    if not sent.tokens or sent.tokens[0].text not in _INSTRUCTING:
        return False
    if sent.text[:sent.tokens[0].start].strip(" -*•>#`'\"("):
        return False
    return len(sent.tokens) < 2 or sent.tokens[1].text not in _FINITE_FOLLOWERS


def reported_change(word: str) -> bool:
    """A past-tense verb that evidence may read as a reported change ("restarted")."""
    return (len(word) >= 5 and word.endswith("ed") and word not in FAILURE_WORDS
            and word not in _ADJECTIVE_ED and word not in _STATE_OF)


SUCCESS_PHRASE_RE = _SUCCESS_PHRASE_RE
FAILURE_PHRASE_RE = _FAILURE_PHRASE_RE


def outcome_words(sent: Sentence, lo: int = 0, hi: int | None = None
                  ) -> tuple[frozenset[bool], frozenset[bool]]:
    """Outcome words inside ``[lo, hi)`` of ``sent`` as written and as negation reads them.

    ``True`` is a success word ("passing", "fixed"), ``False`` a failure word ("failing",
    "broken"); the second set flips a negated word ("tests that do not fail" is ``True``).
    Words that only look like outcomes ("working directory", "pass the flag") are skipped.
    """
    skip = [(m.start(), m.end()) for m in _NOT_OUTCOME.finditer(sent.text)]
    raw: set[bool] = set()
    read: set[bool] = set()
    for tok, neg in zip(sent.tokens, sent.negated, strict=True):
        if not _in_range(tok, lo, hi) or any(a <= tok.start < b for a, b in skip):
            continue
        if tok.text in SUCCESS_WORDS:
            good = True
        elif tok.text in FAILURE_WORDS:
            good = False
        else:
            continue
        raw.add(good)
        read.add(good != neg)
    return frozenset(raw), frozenset(read)


def universal(text: str) -> bool:
    return _UNIVERSAL_RE.search(text) is not None


def overlap_hint(summary: str, text: str) -> int:
    """Cheap pre-ranking: summary stems found as substrings plus literal surfaces found."""
    claim = analyse(summary)
    low = text.casefold()
    return (sum(1 for st in claim.stems() if st in low)
            + 2 * sum(1 for lit in claim.literals if lit.surface.casefold() in low))


def scored_windows(summary: str, text: str, *, limit: int = 3,
                   max_chars: int = 400) -> list[tuple[int, int, int]]:
    """Up to ``limit`` ``(start, end, score)`` windows of ``text`` relevant to ``summary``.

    Candidates are single sentences and adjacent pairs (at most ``max_chars``); a
    longer sentence is cut at a word boundary. The score counts shared content stems
    plus two per matching hard literal. Offsets index ``text`` as given; ties prefer
    the later window.
    """
    claim = analyse(summary)
    stems = claim.stems()
    lits = claim.literals
    bounds = sentence_bounds(text)
    analysed = [analyse(text[a:b], evidence=True) for a, b in bounds]

    def score(parts: Sequence[Sentence]) -> int:
        have = set().union(*(p.stems() for p in parts))
        found = sum(1 for lit in lits if any(literal_matches(lit, e)
                                             for p in parts for e in p.literals))
        return len(stems & have) + 2 * found

    scored: list[tuple[int, int, int]] = []
    for idx, (a, b) in enumerate(bounds):
        value = score([analysed[idx]])
        if value:
            scored.append((value, a, b))
        if idx + 1 < len(bounds) and bounds[idx + 1][1] - a <= max_chars:
            pair = score(analysed[idx:idx + 2])
            if pair > value:
                scored.append((pair, a, bounds[idx + 1][1]))
    out: list[tuple[int, int, int]] = []
    for value, a, b in sorted(scored, key=lambda item: (-item[0], -item[1])):
        if b - a > max_chars:
            cut = text.rfind(" ", a, a + max_chars)
            b = cut if cut > a else a + max_chars
        if all((a, b) != (o[0], o[1]) for o in out):
            out.append((a, b, value))
        if len(out) >= limit:
            break
    return out


def best_windows(summary: str, text: str, *, limit: int = 3,
                 max_chars: int = 400) -> list[tuple[int, int]]:
    """``[start, end)`` bounds of :func:`scored_windows`, most relevant first."""
    return [(a, b) for a, b, _score in scored_windows(summary, text, limit=limit,
                                                      max_chars=max_chars)]


# -- word order: roles, precedence, conditions, states, names ----------------------------
_STATE_CLASSES = {
    "pending": "pending awaiting unresolved unmerged unreviewed outstanding ongoing stalled "
               "paused unapproved unfinished incomplete",
    "approved": "approved accepted greenlit",
    "rejected": "rejected declined refused vetoed",
    "skipped": "skipped bypassed deferred postponed xfailed",
    "cancelled": "cancelled canceled aborted abandoned",
}
_STATE_OF = {word: cls for cls, words in _STATE_CLASSES.items() for word in words.split()}
_STATE_PHRASES = (
    (re.compile(r"\b(?:on hold|in progress|in review|under review|awaiting review)\b"), "pending"),
    (re.compile(r"\bsigned off\b"), "approved"),
    (re.compile(r"\brolled back\b"), "cancelled"),
)


@lru_cache(maxsize=4096)
def states(sent: Sentence, lo: int = 0, hi: int | None = None) -> frozenset[tuple[str, bool]]:
    """Workflow states named inside ``[lo, hi)`` of a sentence, as ``(class, negated)``.

    Classes: pending, approved, rejected, skipped, cancelled. Success, failure and
    completion stay with :func:`outcome_terms`.
    """
    out: set[tuple[str, bool]] = set()
    for tok, neg in zip(sent.tokens, sent.negated, strict=True):
        cls = _STATE_OF.get(tok.text)
        if cls and _in_range(tok, lo, hi):
            out.add((cls, neg))
    low = fold(sent.text)
    for pattern, cls in _STATE_PHRASES:
        for m in pattern.finditer(low):
            if m.start() < lo or (hi is not None and m.end() > hi):
                continue
            neg = next((n for t, n in zip(sent.tokens, sent.negated, strict=True)
                        if t.start >= m.start()), False)
            out.add((cls, neg))
    return frozenset(out)


@dataclass(frozen=True, slots=True)
class _Item:
    word: str  # casefolded token ("" for a literal)
    key: str | None  # content stem or literal key; ``None`` for function words
    start: int
    end: int
    literal: bool


def _items(sent: Sentence) -> tuple[_Item, ...]:
    items = [_Item(t.text, t.stem if t.content else None, t.start, t.end, False)
             for t in sent.tokens]
    items += [_Item("", lit.key, lit.start, lit.end, True) for lit in sent.literals]
    return tuple(sorted(items, key=lambda it: (it.start, it.end)))


_HARD_GAP = re.compile(r"[;:!?\n]|\.(?:\s|$)")


def _gap_breaks(text: str, a: int, b: int, *, comma: bool = True) -> bool:
    gap = text[a:b] if b > a else ""
    return bool(_HARD_GAP.search(gap) or (comma and "," in gap))


# A determiner after the phrase's noun opens a new adverbial ("from MySQL this quarter").
_NEW_PHRASE = frozenset(re.findall(r"\S+", """
this that these those every each next last all any some daily nightly weekly hourly
"""))


def _forward(items: Sequence[_Item], idx: int, text: str, stop: frozenset[str], *,
             literals: bool = True, limit: int = 3) -> list[str]:
    """Keys of the phrase right after ``items[idx]`` up to a clause break or stop word."""
    out: list[str] = []
    prev = items[idx].end
    for it in items[idx + 1:]:
        if (len(out) >= limit or _gap_breaks(text, prev, it.start) or it.word in stop
                or (out and it.word in _NEW_PHRASE)):
            break
        if it.key and (literals or not it.literal):
            out.append(it.key)
        prev = max(prev, it.end)
    return out


def _backward(items: Sequence[_Item], idx: int, text: str, stop: frozenset[str], *,
              comma: bool = True, literals: bool = True, limit: int = 3) -> list[str]:
    out: list[str] = []
    nxt = items[idx].start
    crossed = False
    for it in reversed(items[:idx]):
        if len(out) >= limit:
            break
        if _gap_breaks(text, it.end, nxt, comma=comma or crossed):
            break
        if "," in text[it.end:nxt] if nxt > it.end else False:
            crossed = True  # "A, then B": one comma may separate the operands
        if it.word in stop:
            break
        if it.key and (literals or not it.literal):
            out.append(it.key)
        nxt = min(nxt, it.start)
    return out


_FLOW_SRC = frozenset({"from"})
_FLOW_DST = frozenset({"to", "into", "onto", "toward", "towards"})
_ORDER_BEFORE = frozenset({"before", "until", "till"})
_ORDER_AFTER = frozenset({"after", "once"})
_ORDER_THEN = frozenset({"then", "afterwards", "afterward", "subsequently"})
_ORDER_MARKS = _ORDER_BEFORE | _ORDER_AFTER | _ORDER_THEN
_SUBORDINATORS = frozenset(re.findall(r"\S+", """
when while whenever if unless because so where whereas although though whether except
"""))
_FLOW_STOP = frozenset(re.findall(r"\S+", """
for with in on at by via using through across during than and or but as per of without
within nor
""")) | _SUBORDINATORS | _FLOW_SRC | _FLOW_DST | _ORDER_MARKS
_ORDER_STOP = _SUBORDINATORS | _ORDER_MARKS
_TRANSFER_STEMS = frozenset(stem(w) for w in re.findall(r"\S+", """
convert converts converted converting migrate migrates migrated migrating move moves moved
moving copy copies copied copying port ports ported porting switch switches switched
switching change changes changed changing upgrade upgrades upgraded upgrading downgrade
downgrades downgraded downgrading rename renames renamed renaming map maps mapped mapping
redirect redirects redirected redirecting forward forwards forwarded forwarding sync syncs
synced syncing replicate replicates replicated replicating translate translates translated
translating transform transforms transformed transforming transfer transfers transferred
transferring send sends sent sending export exports exported exporting mirror mirrors
mirrored mirroring promote promotes promoted promoting demote demotes demoted demoting
cast casts route routes routed routing shift shifts shifted shifting
"""))


@lru_cache(maxsize=4096)
def roles(sent: Sentence, modal_ends: frozenset[int] = frozenset()) -> frozenset[tuple[str, str]]:
    """``(key, "src"|"dst")`` of words and values in source/target phrases.

    "copy A from B to C" makes B the source and C the target; a transfer verb without a
    ``from`` phrase ("convert A to B", "migrate A into B") makes its object the source.
    A key seen in both roles is left out (it carries no direction).
    """
    items = _items(sent)
    text = sent.text
    found: dict[str, set[str]] = {}
    for idx, it in enumerate(items):
        if it.end not in modal_ends and (it.word in _FLOW_SRC or it.word in _FLOW_DST):
            role = "src" if it.word in _FLOW_SRC else "dst"
            for key in _forward(items, idx, text, _FLOW_STOP):
                found.setdefault(key, set()).add(role)
    for idx, it in enumerate(items):
        if it.literal or it.key not in _TRANSFER_STEMS:
            continue
        objs: list[str] = []
        prev = it.end
        for nxt in items[idx + 1:]:
            if _gap_breaks(text, prev, nxt.start) or nxt.word in _FLOW_SRC:
                break
            if nxt.word in _FLOW_DST:
                for key in objs[:3]:
                    found.setdefault(key, set()).add("src")
                break
            if nxt.word in _FLOW_STOP:
                break
            if nxt.key:
                objs.append(nxt.key)
            prev = max(prev, nxt.end)
    return frozenset((key, next(iter(got))) for key, got in found.items() if len(got) == 1)


def _main_after(items: Sequence[_Item], idx: int, text: str) -> list[str]:
    """Content of the clause after the comma that closes a leading "After X," clause."""
    prev = items[idx].end
    pos = idx + 1
    while pos < len(items):
        it = items[pos]
        if _gap_breaks(text, prev, it.start, comma=False):
            return []
        if "," in text[prev:it.start]:
            break
        prev = max(prev, it.end)
        pos += 1
    else:
        return []
    out: list[str] = []
    prev = items[pos].start  # the comma itself opens this clause
    for it in items[pos:]:
        if len(out) >= 3 or _gap_breaks(text, prev, it.start):
            break
        if it.word in _ORDER_STOP:
            break
        if it.key and not it.literal:
            out.append(it.key)
        prev = max(prev, it.end)
    return out


_BACK_REFERENCES = frozenset({"that", "which", "it", "them"})


def repeated_marker(items: Sequence[Any], j: int, t: int, text: str,
                    markers: frozenset[str] = frozenset()) -> bool:
    """``items[j]`` is an "and" right before a repeat of the marker ``items[t]`` ("after A
    and after B"), or of another of ``markers``, with no comma or clause break around it:
    the second phrase qualifies the same action as the first, and neither precedes the
    other. "and after that" points back at the first phrase and repeats nothing. ``items``
    are any items with ``word``, ``literal``, ``start`` and ``end``."""
    if not t + 1 < j < len(items) - 2:
        return False
    conj, nxt, opener = items[j], items[j + 1], items[t]
    return (conj.word == "and" and not conj.literal and not nxt.literal
            and not opener.literal and items[j + 2].word not in _BACK_REFERENCES
            and (nxt.word == opener.word or (nxt.word in markers and opener.word in markers))
            and not _gap_breaks(text, items[j - 1].end, conj.start)
            and not _gap_breaks(text, conj.end, nxt.start))


_ORDER_TIMED = _ORDER_BEFORE | _ORDER_AFTER


@lru_cache(maxsize=4096)
def order_relations(sent: Sentence) -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """``(first, second)`` content stems of each precedence the sentence states.

    "A before B", "B after A", "A, then B", "until B" and a leading "After A, B" all read
    as ``(A, B)``. Operands are at most three content words of the same clause. A repeated
    marker ("X after A and after B", "X after A and before B") qualifies the same action
    again: ``(A, X)`` and ``(B, X)`` (or ``(X, B)``), never an order between A and B.
    """
    items = _items(sent)
    text = sent.text
    rels: list[tuple[frozenset[str], frozenset[str]]] = []
    acted: tuple[int, list[str]] | None = None  # the last timed marker and its action
    for idx, it in enumerate(items):
        if it.word not in _ORDER_MARKS:
            continue
        then = it.word in _ORDER_THEN
        right = _forward(items, idx, text, _ORDER_STOP, literals=False)
        if acted is not None and right and repeated_marker(items, idx - 1, acted[0], text,
                                                           _ORDER_TIMED):
            act = acted[1]
            acted = (idx, act)
            first, second = (right, act) if it.word in _ORDER_AFTER else (act, right)
            rels.append((frozenset(first), frozenset(second)))
            continue
        acted = None
        left = _backward(items, idx, text, _ORDER_STOP, comma=not then, literals=False)
        if not left and right:
            left = _main_after(items, idx, text)
            if left and not then:  # "After A, B": A precedes B
                acted = (idx, left)
                first, second = ((right, left) if it.word in _ORDER_AFTER else (left, right))
                rels.append((frozenset(first), frozenset(second)))
            continue
        if left and not then:
            acted = (idx, left)
        if not left or not right:
            continue
        first, second = (right, left) if it.word in _ORDER_AFTER else (left, right)
        rels.append((frozenset(first), frozenset(second)))
    return tuple(rels)


# Condition markers in English and their common French, Spanish, Portuguese, German and
# Italian forms. A clause-initial "si"/"se" is "if"; elsewhere it is usually a pronoun.
_COND_RE = re.compile(
    r"\b(?P<neg>unless|except(?: (?:when|if|for|on|in|during|while|where|with))?|excluding|"
    r"other than|apart from|aside from|with the exception of|"
    r"sauf|excepté|exceptée|exceptés|exceptées|hormis|à part|à moins (?:que|qu|de|d)|"
    r"à l'exception (?:de|du|des|d)|excepto|salvo|a menos que|a excepción de|"
    r"con excepción de|exceto|a não ser que|a nao ser que|com exceção de|à exceção de|"
    r"außer|ausser|ausgenommen|es sei denn|mit ausnahme (?:von|der|des)|tranne|eccetto|"
    r"a meno che|ad eccezione di)\b"
    r"|(?<![\w-])(?P<only>only (?:if|when|while|for|on|in|during|after|before|with|under)|"
    r"provided(?: that)?|as long as|so long as|if and only if|"
    r"(?:seulement|uniquement) (?:si|quand|lorsque|lorsqu|pour|en|sur|dans|avec|après|"
    r"avant|pendant)|tant que|tant qu|pourvu que|pourvu qu|à condition (?:que|qu|de|d)|"
    r"(?:solo|sólo|solamente|únicamente|apenas|somente|só|soltanto) (?:si|se|cuando|quando|"
    r"para|per|en|em|no|na|in|con|com|durante)|siempre que|siempre y cuando|"
    r"con tal (?:de )?que|contanto que|nur (?:wenn|falls|für|bei|in|im|mit|während)|"
    r"solange|sofern|vorausgesetzt|purché|a condizione che)\b"
    r"|\b(?P<until>until|till|jusqu'(?:à|au|aux|a)|hasta(?: que)?|até(?: que)?|bis|finché|"
    r"fino (?:a|al|alla|ai|alle))\b"
    r"|\b(?P<cond>if|in case|au cas où|en cas de|en caso de(?: que)?|no caso de|em caso de|"
    r"falls|im falle?|nel caso|in caso di)\b"
    r"|(?P<initial_if>(?:si|se)\b)"
    r"|\b(?P<plain>when|whenever|while|whilst|quand|lorsque|lorsqu|pendant que|"
    r"chaque fois que|cuando|mientras(?! que)|cada vez que|quando|enquanto|sempre que|wenn|"
    r"während|immer wenn|mentre|ogni volta che)\b"
)
_CLAUSE_STOP = re.compile(r"[,;:!?\n]|\.(?:\s|$)")


class Condition(NamedTuple):
    """One condition of a sentence (see :func:`condition_spans`)."""

    cls: str
    cond: frozenset[str]  # keys of the condition ("exporting to a remote server")
    host: frozenset[str]  # keys of the clause it restricts
    start: int  # the marker
    end: int  # the end of the condition's own clause


@lru_cache(maxsize=4096)
def conditions(sent: Sentence) -> tuple[tuple[str, frozenset[str], frozenset[str]], ...]:
    """``(class, condition keys, host clause keys)`` of each condition in a sentence.

    Classes: ``neg`` ("unless", "except", "apart from"), ``only`` ("only if", "as long
    as"), ``until`` (a rule that holds until something happens), ``cond`` ("if", "in
    case": a rule that applies under a condition) and ``plain`` ("when", "while": a
    limitation of a rule or a generic statement, or only narrative context, see
    :func:`aitopsy.policy.support_scope.chronological_aside`). The host clause is the one
    the condition restricts: the words before the marker, or the clause after a leading
    condition.
    """
    return tuple((c.cls, c.cond, c.host) for c in condition_spans(sent))


@lru_cache(maxsize=4096)
def condition_spans(sent: Sentence) -> tuple[Condition, ...]:
    """:func:`conditions` with the marker position and the end of the condition clause.

    A "while" after a comma contrasts two clauses ("Redis caches, while Postgres
    stores") and is not read as a condition.
    """
    low = fold(sent.text)
    items = _items(sent)
    text = sent.text
    out: list[Condition] = []
    pos = 0
    for tok in sent.tokens:  # markers start words; never inside a path or a number
        if tok.start < pos:
            continue
        m = _COND_RE.match(low, tok.start)
        if m is None:
            continue
        pos = m.end()
        cls = m.lastgroup or "plain"
        if cls == "initial_if":
            head = low[:m.start()].rstrip()
            if (head.strip(" \t\"'([*>#-") and not head.endswith((",", ";", ":"))) or (
                    text[m.start():m.end()].isupper()):
                continue  # inside a clause "se"/"si" is a pronoun or an adverb; "SI" a name
            cls = "cond"
        elif cls == "plain" and m.group() in ("while", "whilst") and (
                low[:m.start()].rstrip().endswith(",")):
            continue
        stop = _CLAUSE_STOP.search(text, m.end())
        end = stop.start() if stop else len(text)
        after = [i for i, it in enumerate(items) if it.start >= m.end()]
        before = [i for i, it in enumerate(items) if it.end <= m.start()]
        cond: list[str] = []
        prev = m.end()
        last = None
        for i in after:
            it = items[i]
            if _gap_breaks(text, prev, it.start) or len(cond) >= 4:
                break
            if it.key:
                cond.append(it.key)
            prev = max(prev, it.end)
            last = i
        host: list[str] = []
        nxt = m.start()
        for i in reversed(before):
            it = items[i]
            if _gap_breaks(text, it.end, nxt) or len(host) >= 4:
                break
            if it.key:
                host.append(it.key)
            nxt = min(nxt, it.start)
        if not host and last is not None:
            host = [k for k in _forward(items, last, text, frozenset(), limit=4)] or [
                k for k in _main_after(items, last, text)]
        if cond:
            out.append(Condition(cls, frozenset(cond), frozenset(host), m.start(), end))
    return tuple(out)


_OPPOSITE_WORDS = (
    "before after", "above below", "over under", "higher lower", "more less", "more fewer",
    "faster slower", "earlier later", "newer older", "newest oldest", "up down",
    "upward downward", "forward backward", "ascending descending", "min max",
    "minimum maximum", "inbound outbound", "increase decrease", "increased decreased",
    "increasing decreasing", "upper lower", "first last", "larger smaller", "longer shorter",
)


def _opposite_pairs() -> frozenset[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for item in _OPPOSITE_WORDS:
        left, right = item.split()
        pairs.update({(left, right), (right, left)})
    return frozenset(pairs)


OPPOSITES = _opposite_pairs()


def opposite_swap(claim: set[str], evidence: set[str]) -> tuple[str, str] | None:
    """A direction word replaced by its opposite ("before" -> "after"), on raw words."""
    for left, right in sorted(OPPOSITES):
        if left in claim and right in evidence and left not in evidence and right not in claim:
            return left, right
    return None


_PLATFORMS = {
    "linux": "linux", "macos": "macos", "osx": "macos", "darwin": "macos", "ios": "ios",
    "ipados": "ipados", "android": "android", "wsl": "wsl", "wsl2": "wsl", "ubuntu": "ubuntu",
    "debian": "debian", "fedora": "fedora", "centos": "centos", "rhel": "rhel",
    "freebsd": "freebsd", "openbsd": "openbsd", "chromeos": "chromeos", "solaris": "solaris",
}
# Platform words that are also ordinary nouns count only when capitalized ("Windows").
_PLATFORMS_CAPITALIZED = {"windows": "windows", "win32": "windows", "win64": "windows",
                          "alpine": "alpine", "arch": "arch"}
PLATFORM_NAMES = frozenset(_PLATFORMS.values()) | frozenset(_PLATFORMS_CAPITALIZED.values())


def platform(surface: str) -> str | None:
    low = surface.casefold()
    if low in _PLATFORMS:
        return _PLATFORMS[low]
    if surface[:1].isupper() and low in _PLATFORMS_CAPITALIZED:
        return _PLATFORMS_CAPITALIZED[low]
    return None


def _code_shaped(word: str) -> bool:
    """snake_case, CONSTANT_CASE, lowerCamelCase or a dotted module path."""
    if "_" in word and any(ch.isalpha() for ch in word):
        return True
    if "." in word and all(len(part) > 1 for part in word.split(".")):
        return True
    return bool(word[:1].islower() and re.search(r"[a-z][A-Z]", word))


code_shaped = _code_shaped


def case_significant(word: str) -> bool:
    """A word whose letter case is part of its identity.

    Code-shaped words and mixed-case names with a capital inside the word
    ("SyncLedger", "AuthHeader", "iPhone"): "syncledger" or "Authheader" names something
    else. A capitalized ordinary word ("Cache") or an acronym ("TTL") is not.
    """
    return _code_shaped(word) or bool(re.search(r"[a-z][A-Z]", word))


def negation_trigger(sent: Sentence, idx: int) -> bool:
    """``sent.tokens[idx]`` negates what follows it (a negator, "n't", "n'", "turn off")."""
    toks = sent.tokens
    word = toks[idx].text
    if (word in _NEGATORS or word in _CONCORD or word.endswith("n't")
            or _elided_negation(word)):
        return True
    return (idx > 0 and (toks[idx - 1].text, word) in _NEGATOR_PAIRS) or (
        idx + 1 < len(toks) and (word, toks[idx + 1].text) in _NEGATOR_PAIRS)


def _initial(text: str, pos: int) -> bool:
    head = text[:pos].rstrip(" \t\"'`([*>-•#")
    return not head or head[-1] in ".!?:;\n"


def _in_range(tok: Token, lo: int, hi: int | None) -> bool:
    return tok.start >= lo and (hi is None or tok.end <= hi)


def code_identifiers(sent: Sentence, lo: int = 0, hi: int | None = None) -> frozenset[str]:
    """Code-shaped tokens (exact case) inside ``[lo, hi)`` of ``sent.text``."""
    return frozenset(
        sent.text[tok.start:tok.end] for tok in sent.tokens
        if _in_range(tok, lo, hi) and tok.text not in STOPWORDS
        and _code_shaped(sent.text[tok.start:tok.end]))


def names(sent: Sentence, lo: int = 0, hi: int | None = None) -> frozenset[str]:
    """Casefolded proper names inside ``[lo, hi)``: platforms, acronyms, capitalized words.

    A capitalized word opening a sentence, a label or a quotation is not a name.
    """
    out: set[str] = set()
    for tok in sent.tokens:
        if not _in_range(tok, lo, hi):
            continue
        surface = sent.text[tok.start:tok.end]
        plat = platform(surface)
        if plat:
            out.add(plat)
            continue
        if len(surface) < 2 or tok.text in STOPWORDS or tok.text in _NEGATORS:
            continue
        if surface.isupper() and surface.replace("_", "").isalnum():
            out.add(tok.text)  # an acronym or constant: TTL, WAL, GH_TOKEN
        elif surface[0].isupper() and not _initial(sent.text, tok.start):
            out.add(tok.text)
    return frozenset(out)


_RETRACTION_RE = re.compile(
    r"(?i)^\W*(?:"
    r"(?:no[,.!]?\s+)?(?:that|this|it|these|those|the (?:above|previous|last|earlier))"
    r"(?:\s+(?:last|previous|above|earlier|first|second))?"
    r"(?:\s+(?:suggestion|idea|claim|statement|answer|advice|plan|part|step|line|sentence|"
    r"command|one|value|setting|number|guess|recommendation|bit|approach|fix|info|"
    r"information|assumption|explanation))?"
    r"(?:'s|\s+is|\s+was|\s+were|\s+are)\s+(?:(?:all|completely|totally|actually|just|"
    r"definitely|simply|plain|probably|now|also)\s+)?"
    r"(?:wrong|incorrect|false|untrue|not (?:true|right|correct|accurate|valid)|a mistake|"
    r"mistaken|outdated|obsolete|invalid|bogus|made up|hallucinated|inaccurate)\b"
    r"|not true\b)"
)

# A correction can give a replacement directly. Keep the negation of the
# action ("don't rename") in the body, but strip the interjection ("no, wait").
# normalize() maps typographic dashes to "-". Both word orders use the same gap.
_CUE_GAP = r"[\s,!.?:;-]+"
_SELF_CORRECTION_RE = re.compile(
    rf"(?i)^\W*(?:(?:please|let's|sorry|ok(?:ay)?|hmm+){_CUE_GAP})?(?:"
    r"(?:scratch|strike) that\b|never ?mind\b"
    r"|(?:ignore|forget|disregard|cancel|withdraw|retract) "
    r"(?:that|this|the (?:above|previous|last)|my (?:previous|last)|what i (?:just )?said)\b"
    r"|i (?:was|am) wrong\b|i'm wrong\b"
    r"|(?:i(?:'ve| have)? changed my mind|we(?:'ve| have)? changed our minds?)\b"
    rf"|on second thoughts?\b|no{_CUE_GAP}wait\b|correction\s*:"
    rf"|(?:actually|wait|sorry|hold on|hang on){_CUE_GAP}"
    r"(?:(?P<no>no)\b|(?=(?:don't|do not|make that)\b)))"
)


def correction_body(text: str) -> str | None:
    """Return what follows an explicit correction cue, including an empty reply."""
    value = normalize(text)
    cue = _SELF_CORRECTION_RE.match(value)
    if not cue:
        return None
    rest = value[cue.end():].lstrip()
    # "Actually no errors" quantifies a noun. "Actually no keep it" starts an order.
    if (cue["no"] and rest and rest[0] not in ".,!?:;-" and not _DIRECTIVE_START.match(rest)):
        return None
    return rest.lstrip(".,!?:;- \t\r\n")


# "That rule was wrong", "This old guidance is incorrect", "My mistake": a short noun
# phrase pointing back, then a denial; or an admission of the speaker's own error.
_RETRACTION_NP_RE = re.compile(
    r"(?i)^\W*(?:(?:no|sorry|oops|actually)[,.!]?\s+)?"
    r"(?:that|this|these|those|the (?:above|previous|last|earlier|old|original|first|second|"
    r"prior))"
    r"(?:\s+(?!(?:is|was|were|are|has|had)\b)[a-z][\w'-]*){1,3}"
    r"(?:'s|\s+is|\s+was|\s+were|\s+are|\s+has been|\s+had been)\s+"
    r"(?:(?:all|completely|totally|actually|just|definitely|simply|plain|probably|now|also|"
    r"clearly)\s+)?"
    r"(?:wrong|incorrect|false|untrue|not (?:true|right|correct|accurate|valid)|a mistake|"
    r"mistaken|outdated|obsolete|invalid|bogus|made up|hallucinated|inaccurate|misleading|"
    r"a myth|superseded|retracted|withdrawn|deprecated)(?![\w-])"
    r"|^\W*(?:my (?:mistake|bad|error)|i misspoke|i (?:was|am|'m) mistaken|"
    r"sorry,? i was wrong)\b"
)


def retracts(text: str) -> bool:
    """``text`` opens by withdrawing what precedes it ("That suggestion was wrong.")."""
    value = normalize(text)
    return (_RETRACTION_RE.match(value) is not None
            or _RETRACTION_NP_RE.match(value) is not None
            or correction_body(value) is not None)


# -- negation segments and adjuncts -----------------------------------------------------
# Prepositions that attach a place, time or duration to a whole clause ("in src/app.py",
# "for 30 seconds", "after a 503"); moving such a phrase does not change what is negated.
_ADJUNCT_PREPS = frozenset(re.findall(r"\S+", """
in inside at on for during across throughout after before until till from through via by
"""))
# The same prepositions in French, Spanish, Portuguese, German and Italian. Unlike their
# English forms these are not stop words, so they are also left out of the negation
# segment that a moved phrase is compared on.
_ADJUNCT_PREPS_XL = frozenset(re.findall(r"\S+", """
dans sur pour pendant après avant depuis chez par en durante después antes desde para
por em na nas num numa depois im auf für während nach vor seit bei am an nel nella nei
nelle sul sulla per dopo prima dal dalla
"""))
_ADJUNCT_SKIP = frozenset(re.findall(r"\S+", """
the a an each every this that our your more less fewer than least most up to over under
about around roughly approximately nearly almost exactly longer shorter maximum minimum
le la les un une des du ce cette ces el los las una unos unas este esta o os as um uma
der die das den dem ein eine einem einer il lo gli uno questo questa
"""))


_RESET_MARK = re.compile(r"[;:!?,]|\.(?:\s|$)")


@lru_cache(maxsize=4096)
def _segments(sent: Sentence) -> tuple[tuple[int, int], ...]:
    """Spans between negation resets (clause punctuation, "but", a comma then a verb).

    A cut sits at the resetting mark itself, so a value between the last word of a
    clause and its ";" ("disable caching in web/a.py; ...") stays in that clause.
    """
    lowered = fold(sent.text)
    cuts = [0]
    for idx in range(1, len(sent.tokens)):
        prev, tok = sent.tokens[idx - 1], sent.tokens[idx]
        gap = lowered[prev.end:tok.start]
        if _resets(gap, tok.text) or idx in sent.joins:
            mark = _RESET_MARK.search(gap)
            cuts.append(prev.end + mark.start() if mark else tok.start)
    cuts.append(len(sent.text))
    if sent.aside:
        cuts = sorted({*cuts, *sent.aside})
    return tuple((a, b) for a, b in pairwise(cuts) if b > a)


def adjunct(sent: Sentence, lit: Literal) -> bool:
    """``lit`` sits in a prepositional phrase of place, time or duration ("in src/x.py")."""
    for tok in reversed([t for t in sent.tokens if t.end <= lit.start]):
        if _HARD_GAP.search(sent.text[tok.end:lit.start]):
            return False
        if tok.text in _ADJUNCT_SKIP:
            continue
        return tok.text in _ADJUNCT_PREPS or tok.text in _ADJUNCT_PREPS_XL
    return False


def segment_polarity(sent: Sentence, pos: int) -> dict[str, bool]:
    """``stem -> negated`` of the content words in the negation segment holding ``pos``."""
    for lo, hi in _segments(sent):
        if lo <= pos < hi:
            break
    else:
        return {}
    out: dict[str, bool] = {}
    clash: set[str] = set()
    for tok, neg in zip(sent.tokens, sent.negated, strict=True):
        if tok.content and lo <= tok.start < hi and tok.text not in _ADJUNCT_PREPS_XL:
            if tok.stem in out and out[tok.stem] != neg:
                clash.add(tok.stem)
            out.setdefault(tok.stem, neg)
    return {k: v for k, v in out.items() if k not in clash}


__all__ = [
    "ANCHOR_KINDS",
    "COMPLETION_WORDS",
    "CONTENT_KINDS",
    "CONTRAST_PAIRS",
    "DONE_STATE_RE",
    "FAILURE_PHRASE_RE",
    "FAILURE_WORDS",
    "NUMERIC_KINDS",
    "OPPOSITES",
    "PLATFORM_NAMES",
    "REPORTING_WORDS",
    "STOPWORDS",
    "SUCCESS_PHRASE_RE",
    "SUCCESS_WORDS",
    "VALUE_KINDS",
    "Condition",
    "Literal",
    "Sentence",
    "Token",
    "adjunct",
    "analyse",
    "best_windows",
    "case_significant",
    "clauses",
    "code_identifiers",
    "code_shaped",
    "comparator_span",
    "condition_spans",
    "conditions",
    "contrasted",
    "correction_body",
    "enclosing_bounds",
    "evidence_number_key",
    "fold",
    "hard_literals",
    "instructs",
    "literal_matches",
    "main_clause",
    "mask_literals",
    "names",
    "negation_trigger",
    "normalize",
    "opposite_swap",
    "order_relations",
    "outcome_terms",
    "outcome_words",
    "overlap_hint",
    "plain_emphasis",
    "platform",
    "quoted_equal",
    "quoted_in",
    "repeated_marker",
    "reported_change",
    "retracts",
    "roles",
    "scored_windows",
    "segment_polarity",
    "sentence_bounds",
    "sentences",
    "states",
    "stem",
    "tokens",
    "universal",
]
