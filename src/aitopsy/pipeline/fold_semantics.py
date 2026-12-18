"""Deterministic statement comparison shared by Fold, consolidation and store-diff.

Similarity alone cannot tell a repeated fact from a changed one: "timeout is 30 seconds"
and "timeout is 60 seconds" share every word but one. Each statement is therefore reduced
to a :class:`Signature`:

* ``values``  -- the ordered *value literals*: signed numbers with their comparison operator
  and canonical unit (``30 seconds`` == ``30s`` != ``30 minutes`` != ``-30s``), a comparison
  qualifier written in words (``at most 18`` == ``<= 18``, ``3.13 or newer`` != ``3.13 or
  older``), versions, clock times with their time zone (``01:30 UTC`` != ``01:30 CET``),
  number words, one unit of time in words (``a year``, ``an hour``), the ordinal that
  chooses an instruction's object (``Use the third stage``; "the first deploy failed"
  keeps ``first`` as a subject word), quoted values, booleans, a word assigned to a
  setting (``format=json``: the setting stays in the frame, ``=json`` is the value), the
  time unit of a rate (``per minute``, ``every hour``, ``once a day``, ``40 calls/hour``),
  direction words (``before``/``after``, ``below``/``above``) and observed outcomes
  (``passed``/``failed``). ``values`` and ``bindings`` keep the spelling earlier releases
  stored (``256mb``); ``exact`` and ``exact_bindings`` hold each quantity in a calibrated
  unit (time, bytes, bit and byte rates, mass, length) as its exact base-unit value
  (:mod:`aitopsy.policy.quantities`), and relations compare those: ``30 s``, ``30000 ms``
  and ``0.5 min`` are one value, so an equivalent restatement is not an update, while
  ``30 h`` or ``8589934593 bytes`` (for ``8 GiB``) is; a bare number keeps its spelling
  (``1.20`` != ``1.2``);
* ``frame``   -- the light-stemmed content words that name the *subject* once values,
  stop words and negation cues are removed (paths, identifiers, flags and code stay here,
  so a different file or setting is a different subject). Words of any script are kept
  exactly (NFC, lower case for prose, never transliterated or stemmed outside ASCII), and
  runs of a script written without spaces (Han, Kana) are their own words, so ``請求書``
  and ``注文確認`` are different subjects and ``café`` is not ``cafe``; ASCII text is
  tokenized exactly as before;
* ``polarity`` -- the negation parity of :func:`aitopsy.policy.injection.polarity`.

:func:`relation` then classifies a pair as ``SAME`` (no material difference),
``UPDATE`` (the same subject with a changed value, outcome, polarity or order on a named
time: "by Friday" / "on Friday", :func:`material_change`; or a named point in time or a
schedule added to or dropped from the otherwise same statement: "on Friday", "at noon",
"this week", "weekly", "on Fridays" for "on Friday") or ``DISTINCT`` (also one named time or
schedule in place of another: "this week" / "next week", "every Friday" / "every other
Friday").
A substituted subject word ("pool timeout" vs "read timeout") is never ``SAME`` and never
an ``UPDATE``: related but distinct settings coexist. A generic verb (:data:`GLUE`, in any
inflection) is not a subject word where it is used as a verb: "Configure the delay ... to
10 minutes" / "Define the delay ... to 25 minutes" and "is configured to" / "is specified
to" name one setting whatever their length, while "the run count" / "the set count", "the
configured timeout" / "the default timeout" and "Run the migration" / "Keep the migration"
(no value assigned) stay distinct subjects (:func:`same_subject`). Two statements with the
same words and values can still say different things (:func:`restructured`): swapped roles
("from A to B" vs "from B to A", "A as input and B as output" vs the reverse, "the vendor
manager notifies the account officer" vs "the account officer notifies the vendor
manager"), negation moved
between scopes ("enable X in tests but disable it in production" vs the reverse), a
reversed precedence ("A, then B" vs "B, then A") or a changed certainty ("probably X" vs
"X"); such a pair is an ``UPDATE``, never a duplicate. So is a changed choice, strength,
quantifier or qualifier (:func:`force`, shared with the support check: "Linux or Windows"
vs "Linux and Windows", "should check" vs "must check", "usually" vs "always"); another
position ("the first stage" vs "the last stage", even beside "the last check") or an
alternative, gate or limitation only one statement holds is ``DISTINCT``, never a silent
``NOOP`` and never a replacement. A reordering that keeps every word's role (moving a
whole phrase or clause) stays ``SAME``. :func:`text_preserves` checks that a
model-written Fold text neither drops nor invents literals, anchors or content relative
to the candidates it covers. Everything here is pure and cached; the structural reading
is computed only for pairs that would otherwise be ``SAME``.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING

from aitopsy.pipeline.anchors import claim_anchors, norm
from aitopsy.policy import quantities as qty
from aitopsy.policy.injection import _STOP, NEGATION_CUES, polarity

if TYPE_CHECKING:
    from aitopsy.policy.support_force import Shift
    from aitopsy.policy.support_lex import Sentence

_UNITS = {
    "ns": "ns", "nanosecond": "ns", "nanoseconds": "ns",
    "us": "us", "µs": "us", "microsecond": "us", "microseconds": "us",
    "ms": "ms", "msec": "ms", "msecs": "ms", "millisecond": "ms", "milliseconds": "ms",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "d": "d", "day": "d", "days": "d",
    "w": "w", "wk": "w", "wks": "w", "week": "w", "weeks": "w",
    "mo": "mo", "month": "mo", "months": "mo",
    "y": "y", "yr": "y", "yrs": "y", "year": "y", "years": "y",
    "b": "b", "byte": "b", "bytes": "b",
    "k": "k", "kb": "kb", "kib": "kib", "mb": "mb", "mib": "mib", "gb": "gb", "gib": "gib",
    "tb": "tb", "tib": "tib",
    "%": "%", "percent": "%", "pct": "%",
    "x": "x", "px": "px", "em": "em", "rem": "rem", "pt": "pt",
    "rps": "rps", "qps": "qps", "req/s": "rps", "tok/s": "tok/s",
    "kg": "kg", "mg": "mg", "g": "g",
    "kbps": "kbps", "mbps": "mbps", "gbps": "gbps", "kb/s": "kb/s", "mb/s": "mb/s",
    "gb/s": "gb/s",
}
# Units that may follow the number after a space ("30 seconds"); of the single letters only
# a lower-case "s", "h" or "d" before a word boundary does (:func:`qty.spaced_unit`).
_SPACED_UNITS = frozenset(u for u in _UNITS if len(u) > 1 or u == "%")
# Unit codes with an exact factor in a convertible dimension, and the base-unit suffix each
# dimension's canonical value is written with ("0.5 min" -> "30s").
_CALIBRATED = {code: found for code in set(_UNITS.values())
               if (found := qty.unit({"w": "wk"}.get(code, code))) is not None
               and found[0] in qty.CONVERTIBLE}
_BASE_SUFFIX = {"time": "s", "calendar": "mo", "bytes": "B", "bitrate": "bit/s",
                "rate:bytes": "B/s", "mass": "g", "length": "m"}
# Time units a rate is expressed per ("per minute", "every hour", "40 calls/hour").
_RATE_UNITS = {w: u for w, u in _UNITS.items()
               if u in {"ns", "us", "ms", "s", "min", "h", "d", "w", "mo", "y"} and len(w) > 1}
_SLASH_RATE_UNITS = {**_RATE_UNITS, "s": "s"}
_NUMBER_WORDS = {
    "zero": "0", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "hundred": "100", "thousand": "1000", "once": "1", "twice": "2", "thrice": "3",
    "double": "2x", "triple": "3x", "half": "0.5",
}
_DIRECTION = {
    "before": "before", "after": "after", "earlier": "before", "later": "after",
    "prior": "before", "below": "below", "beneath": "below", "above": "above",
    "less": "less", "fewer": "less", "lower": "less",
    "more": "more", "greater": "more", "higher": "more", "minimum": "min",
    "maximum": "max", "increase": "more", "decrease": "less", "faster": "more",
    "slower": "less",
}
_OUTCOME = {
    **dict.fromkeys(("pass", "passed", "passes", "passing", "succeed", "succeeded", "succeeds",
                     "success", "successful", "successfully", "green", "fixed", "resolved",
                     "works", "worked"), "+outcome"),
    **dict.fromkeys(("fail", "failed", "fails", "failing", "failure", "failures", "broken",
                     "broke", "crash", "crashed", "crashes", "regressed", "red", "error",
                     "errors"), "-outcome"),
}
_BOOLEANS = {"true": "true", "false": "false", "yes": "true"}
# Value kinds that relate or report rather than assign: a statement holding only these
# ("Run lint before tests", "the build passed") assigns no setting (:func:`_swaps`).
_RELATIONAL = frozenset(_DIRECTION.values()) | frozenset(_OUTCOME.values())

# A comparison written in words binds to the value it qualifies ("at most 18" is "<= 18").
_QUALIFIER_BEFORE = tuple(sorted({
    "at least": ">=", "no less than": ">=", "no fewer than": ">=", "not less than": ">=",
    "not fewer than": ">=", "a minimum of": ">=", "minimum of": ">=",
    "at most": "<=", "no more than": "<=", "not more than": "<=", "up to": "<=",
    "a maximum of": "<=", "maximum of": "<=", "within": "<=",
    "more than": ">", "greater than": ">", "larger than": ">", "higher than": ">",
    "longer than": ">", "newer than": ">", "later than": ">", "above": ">", "over": ">",
    "less than": "<", "fewer than": "<", "smaller than": "<", "lower than": "<",
    "shorter than": "<", "older than": "<", "earlier than": "<", "below": "<", "under": "<",
    "exactly": "",
}.items(), key=lambda item: -len(item[0])))
_QUALIFIER_AFTER = {
    **dict.fromkeys(("newer", "later", "higher", "greater", "larger", "longer", "more",
                     "above", "up", "over"), ">="),
    **dict.fromkeys(("older", "earlier", "lower", "less", "fewer", "smaller", "shorter",
                     "below", "under"), "<="),
}

_NUM_RE = re.compile(
    r"(?<![\w.])(?P<op>[<>]=?|[=!]=|≤|≥)?[ \t]?(?P<sign>[-+\u2212])?(?P<num>\d+(?:[.,:]\d+)*)"
    rf"(?P<exp>{qty.EXPONENT}(?![\d.]\d))?"
    r"(?P<suf>[A-Za-zµ%][A-Za-z%/]*)?(?![\w])"
)
_VERSION_RE = re.compile(r"(?<![\w.])[vV](\d+(?:\.\d+)+)(?![\w])")
_SPACED_UNIT_RE = re.compile(r"[ \t]([A-Za-zµ%][A-Za-z%/]*)")
_QUOTED_RE = re.compile(
    r"\"[^\"\n]{1,120}\"|“[^”\n]{1,120}”|(?<![\w'])'[^'\n]{1,120}'(?![\w'])"
    r"|(?<![`])[`][^`\n]{1,120}[`](?![`])|(?<!\w)\u2018[^\u2019\n]{1,120}\u2019(?!\w)"
)
_OPTION_BEFORE = re.compile(
    r"(?i)(?:=|\b(?:mode|format|encoding|profile|option|value|default|strategy|set)"
    r"(?:\s+(?:to|is|of))?|\b(?:set|assign|switch|change)\b[^.,;!?]*\bto)\s*$"
)
_OPTION_AFTER = re.compile(
    r"(?i)^\s+(?:[\w-]+\s+)?(?:format|mode|encoding|profile|option|value|strategy)\b"
)
_SUBJECT_AFTER = re.compile(
    r"(?i)^\s+(?:column|field|key|identifier|function|property|variable|module|file|table)\b"
)
_QUALIFIER_AFTER_RE = re.compile(r"(?i)[ \t]+(?:or|and)[ \t]+([a-z]+)(?![\w-])")
_SLASH_RATE_RE = re.compile(r"[ \t]+[A-Za-z]+(/)([A-Za-z]+)(?![\w/-]|\.\w)")
_RATE_RE = re.compile(
    r"(?i)(?<![\w-])(?:per|every|each)[ \t]+(?:(?:a|an|one|single)[ \t]+)?([a-zµ]+)(?![\w'-])")
# A word assigned to a setting ("format=json", "mode = strict"). Numbers and booleans keep
# their own kinds and "--flag=value" stays one token.
_ASSIGN_RE = re.compile(
    r"(?<![\w.$/-])([A-Za-z_][\w.-]*)[ \t]?=(?![=>])[ \t]?([A-Za-z_][\w.:/+-]*)")
# Scripts written without spaces between words: each run is a word of its own.
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
_TOKEN_PATTERN = rf"[{_UNSPACED}]+|[^\W_{_UNSPACED}](?:[^\W{_UNSPACED}]|[\-./'])*"
_TOKEN_RE = re.compile(_TOKEN_PATTERN)
_UNSPACED_RE = re.compile(f"[{_UNSPACED}]")
_UNSPACED_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([-+\u2212]?)(\d+(?:[.,]\d+)*)(?![A-Za-z0-9_.])")
_IDENTIFIER_RE = re.compile(r"[_./]|\d")
_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_BARE_WORD_RE = re.compile(r"(?<![\w./\-])[a-z]+(?![\w/\-]|\.\w)")
_SAME_FRAME = 0.8
_SAME_SUBJECT = 0.75
_CUE_SUBJECT = 0.5

# The lowest frame Jaccard at which two statements can be ``SAME`` or an ``UPDATE`` (a
# generic verb standing in for another counts as a shared word); with :data:`GLUE` it is
# the exact contract :class:`~aitopsy.pipeline.fold_index.FoldIndex` relies on to look up
# related decisions without scanning unrelated ones.
SUBJECT_FLOOR = Fraction(min(_SAME_FRAME, _SAME_SUBJECT)).limit_denominator(1000)


class Relation(StrEnum):
    SAME = "SAME"
    UPDATE = "UPDATE"
    DISTINCT = "DISTINCT"


@dataclass(frozen=True, slots=True)
class Signature:
    """Comparable reduction of one statement (see the module docstring)."""

    norm: str
    values: tuple[str, ...]
    frame: frozenset[str]
    anchors: frozenset[str]
    polarity: int
    bindings: tuple[tuple[str, str, str], ...] = ()
    order: tuple[str, ...] = ()  # frame words in first-occurrence order
    text: str = field(default="", compare=False, repr=False)  # NFC source, for structure
    # ``values``/``bindings`` with each quantity as its exact base-unit value ("30000 ms"
    # and "30 s" are both "30s"); ``None`` reads the written ones.
    exact: tuple[str, ...] | None = field(default=None, compare=False, repr=False)
    exact_bindings: tuple[tuple[str, str, str], ...] | None = field(
        default=None, compare=False, repr=False)
    # Frame words of :data:`GLUE` the statement only ever uses as verbs ("Set the delay",
    # "is configured to", "uses a delay"), never as a noun or modifier ("the run count").
    verbs: frozenset[str] = field(default=frozenset(), compare=False, repr=False)
    # ``exact_bindings`` read past those verbs: the subject word each value binds to.
    loose: tuple[tuple[str, str, str], ...] | None = field(
        default=None, compare=False, repr=False)
    # A possible subject label before a conditional quantity, e.g. the 2 in
    # "Set tier 2 when idle is 40 ms". Used only to disambiguate a pair.
    head_labels: tuple[str, ...] = field(default=(), compare=False, repr=False)

    @property
    def tokens(self) -> frozenset[str]:
        """Frame words plus anchors: the posting keys of a :class:`FoldIndex`."""
        return self.frame | self.anchors


def stem(word: str) -> str:
    """Tiny suffix stemmer: enough to equate ``merged``/``merge`` and ``tests``/``test``."""
    w = word.strip("'\".,;:!?()[]{}")
    if len(w) <= 3 or not w.isalpha():
        return w
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""),
                         ("s", "")):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            base = w[: len(w) - len(suffix)] + repl
            if (repl == "" and suffix in ("ing", "ed") and len(base) > 3
                    and base[-1] == base[-2] and base[-1] not in "aeiouslz"):
                base = base[:-1]
            if suffix == "s" and w.endswith("ss"):
                return w
            if suffix == "es" and not re.search(r"(?:s|x|z|ch|sh)$", base):
                base = w[:-1]
            return base.rstrip("e") if len(base) > 4 else base
    return w.rstrip("e") if len(w) > 4 else w


# -- generic verbs ------------------------------------------------------------------------
# Verbs a paraphrase may use for one another without changing the subject, as the stems
# :func:`_word_token` gives every inflection ("configure", "configured" and "configuring"
# are all "configur", "setting" is "set"; the nouns "settings", "configuration", "user"
# and "runner" are other words and stay subjects).
_GLUE_VERBS = ("set", "configure", "use", "run", "apply", "specify", "define", "put", "make",
               "keep")
_GLUE = frozenset(stem(w) for w in (
    *_GLUE_VERBS, "sets", "setting", "configures", "configured", "configuring", "uses",
    "used", "using", "runs", "running", "ran", "applies", "applied", "applying",
    "specifies", "specified", "specifying", "defines", "defined", "defining", "puts",
    "putting", "makes", "made", "making", "keeps", "kept", "keeping"))
GLUE = _GLUE
# Verbs that assign a value and may stand in for one another. "run" performs an action
# ("Run the backup ..." / "Keep the backup ...") and never replaces another verb.
_SWAPPABLE = _GLUE - {stem("run"), stem("ran")}
# Where a generic word is a verb ("Set the ...", "is configured to", "we use", "uses a
# delay", "Use 4 workers") and where a noun or modifier ("the run count", "10 runs", "the
# configured timeout", "Run count ... is 10"): see :func:`_acts_as_verb`.
_DETERMINERS = frozenset({"a", "an", "the", "this", "these", "those", "its", "their", "our",
                          "your", "my", "his", "her", "each", "every", "any", "some", "no",
                          "another", "other", "per", "all", "both"})
_BEFORE_VERB = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "am", "get", "gets", "got", "gotten",
    "has", "have", "had", "do", "does", "did", "must", "should", "shall", "will", "would",
    "can", "could", "may", "might", "cannot", "to", "isn't", "aren't", "wasn't", "weren't",
    "don't", "dont", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't",
    "shouldn't", "mustn't", "i", "we", "you", "they", "he", "she", "it", "it's", "that",
    "that's", "which", "who", "we're", "you're", "they're", "we'll", "you'll", "let's",
    "please", "always", "never", "not", "also", "just", "only", "then", "now", "still",
    "again", "instead",
})
_AFTER_VERB = _DETERMINERS | {"it", "them", "to", "up"}
_COPULAS = frozenset({"is", "are", "was", "were"})
_CONDITION_STARTS = frozenset({
    "if", "when", "unless", "while", "whenever", "until", "where", "provided", "because",
})


def _unit(text: str) -> str | None:
    return _UNITS.get(text.lower())


def _number(match: re.Match[str], text: str) -> tuple[str, str, int] | None:
    """``(literal as written, exact literal, end)`` for a numeric match.

    ``None`` for identifier-like tokens. The written literal is the one earlier releases
    stored (``256mb``); the exact one compares (``256000000B``, see :func:`_magnitude`).
    """
    num = match.group("num")
    if _THOUSANDS_RE.match(num):
        num = num.replace(",", "")
    unit, end = "", match.end()
    if match.group("suf"):
        found = _unit(match.group("suf"))
        if found is None:
            return None  # "5feceb6", "3rd": an identifier, not a quantity
        unit = found
    else:
        nxt = _SPACED_UNIT_RE.match(text, end)
        word = nxt.group(1) if nxt else ""
        if nxt and (word.lower() in _SPACED_UNITS or (
                word in qty.SPACED_LETTERS and qty.spaced_unit(text, nxt.start(1), nxt.end(1)))):
            unit, end = _UNITS[word.lower()], nxt.end()
        elif ":" in num and (zone := qty.timezone_after(text, end)) is not None:
            unit, end = zone  # a clock time keeps its zone: "01:30 UTC" is not "01:30 CET"
    sign = "-" if match.group("sign") in ("-", "\u2212") else ""
    op = {"≤": "<=", "≥": ">="}.get(match.group("op") or "", match.group("op") or "")
    exponent = match.group("exp")
    written = (qty.plain(num, exponent, negative=sign == "-") if exponent
               else f"{sign}{num}") + unit
    return f"{op}{written}", f"{op}{_magnitude(sign, num, exponent, unit)}", end


def _magnitude(sign: str, num: str, exponent: str | None, unit: str) -> str:
    """A number with its unit: the exact base-unit value for a calibrated unit.

    ``30 s``, ``30000 ms`` and ``0.5 min`` are all ``30s``; a number beyond the exact
    bounds, an uncalibrated unit (``px``, ``%``) or a bare number keeps its spelling
    (``1.20`` is not ``1.2``), and scientific notation is spelled out ("1e-5" is "0.00001").
    """
    calibrated = _CALIBRATED.get(unit)
    if calibrated is not None:
        dim, factor = calibrated
        value = qty.exact(num, exponent, factor, negative=sign == "-")
        if value is not None:
            return qty.text(value) + _BASE_SUFFIX[dim]
    if exponent:
        return qty.plain(num, exponent, negative=sign == "-") + unit
    return f"{sign}{num}{unit}"


def _qualifier(text: str, start: int, end: int) -> tuple[str | None, int, int]:
    """Comparison words around the value at ``[start, end)``: ``(op, start, end)``.

    ``op`` is ``None`` when the value is unqualified (the bounds are then unchanged).
    """
    after = _QUALIFIER_AFTER_RE.match(text, end)
    if after and after.group(1).lower() in _QUALIFIER_AFTER:
        return _QUALIFIER_AFTER[after.group(1).lower()], start, after.end()
    nxt = text[end + 1:end + 2]
    if text[end:end + 1] == "+" and not (nxt.isalnum() or (nxt and nxt in "+=_")):
        return ">=", start, end + 1  # "3.13+"
    head = text[max(0, start - 24):start]
    lead = head.rstrip(" \t")
    if len(lead) == len(head):
        return None, start, end
    low = lead.lower()
    for phrase, op in _QUALIFIER_BEFORE:
        if not low.endswith(phrase):
            continue
        begin = start - len(head) + len(lead) - len(phrase)
        if begin > 0 and (text[begin - 1].isalnum() or text[begin - 1] in "_-"):
            continue
        return op, begin, end
    return None, start, end


def _value_spans(text: str) -> list[tuple[int, int, str, str]]:
    """``(start, end, value as written, exact value)`` of each value literal, in order."""
    spans: list[tuple[int, int, str, str]] = []
    taken: list[tuple[int, int]] = []

    def _free(start: int, end: int) -> bool:
        return all(end <= a or start >= b for a, b in taken)

    def _take(start: int, end: int, value: str, exact: str | None = None) -> None:
        spans.append((start, end, value, value if exact is None else exact))
        taken.append((start, end))

    def _qualified(start: int, end: int, value: str, exact: str | None = None) -> None:
        exact = value if exact is None else exact
        op, q_start, q_end = _qualifier(text, start, end)
        if op is not None and _free(q_start, q_end):
            _take(q_start, q_end, op + value, op + exact)
        elif _free(start, end):
            _take(start, end, value, exact)

    for m in _QUOTED_RE.finditer(text):
        body = " ".join(m[0][1:-1].split())
        before, after = text[max(0, m.start() - 96):m.start()], text[m.end():m.end() + 64]
        # A quoted subject still identifies its own fact. Only treat Markdown
        # code or single quotes as a setting value when the context says so.
        if _SUBJECT_AFTER.match(after):
            continue
        is_value = _OPTION_BEFORE.search(before) or _OPTION_AFTER.match(after)
        if not is_value and (m[0][0] not in '"“' or _IDENTIFIER_RE.search(body)):
            continue
        if " " in body:
            body = body.casefold()
        _take(m.start(), m.end(), f'"{body}"')
    for m in _VERSION_RE.finditer(text):
        if _free(m.start(), m.end()):
            _qualified(m.start(), m.end(), m.group(1))
    for m in _NUM_RE.finditer(text):
        got = _number(m, text)
        if got is None or not _free(m.start(), got[2]):
            continue
        written, exact, stop = got
        if m.group("op"):
            _take(m.start(), stop, written, exact)
        else:
            _qualified(m.start(), stop, written, exact)
        rate = _SLASH_RATE_RE.match(text, stop)
        if rate and rate.group(2).lower() in _SLASH_RATE_UNITS and _free(rate.start(1),
                                                                         rate.end()):
            _take(rate.start(1), rate.end(), "/" + _SLASH_RATE_UNITS[rate.group(2).lower()])
    if not text.isascii() and _UNSPACED_RE.search(text):
        for m in _UNSPACED_NUM_RE.finditer(text):
            left, right = text[m.start() - 1:m.start()], text[m.end():m.end() + 1]
            if not (_UNSPACED_RE.match(left) or _UNSPACED_RE.match(right)):
                continue  # a number between spaced words is read above (or is an id)
            if _free(m.start(), m.end()):
                num = m.group(2).replace(",", "") if _THOUSANDS_RE.match(m.group(2)) else (
                    m.group(2))
                _take(m.start(), m.end(), ("-" if m.group(1) in ("-", "\u2212") else "") + num)
    if "=" in text:
        for m in _ASSIGN_RE.finditer(text):
            value = m.group(2).rstrip(".:/+-")
            low = value.lower()
            if not value or (low in _BOOLEANS or low in _NUMBER_WORDS or low in _DIRECTION
                             or low in _OUTCOME):
                continue  # a boolean, number word or direction keeps its own reading
            end = m.start(2) + len(value)
            if _free(m.end(1), end):
                _take(m.end(1), end, "=" + value)
    lowered = text.lower()
    if "per" in lowered or "every" in lowered or "each" in lowered:
        for m in _RATE_RE.finditer(text):
            unit = _RATE_UNITS.get(m.group(1).lower())
            if unit is not None and _free(m.start(), m.end()):
                _take(m.start(), m.end(), "/" + unit)
    for start, end, ordinal in qty.ordinals(text, hyphenated=False, objects_only=True):
        if _free(start, end):
            _take(start, end, f"#{ordinal}")  # "Use the third stage", not "the first"
    for start, end, name, rate in qty.time_words(text):
        if _free(start, end):
            code = _UNITS[name]
            if rate:
                _take(start, end, "/" + code)  # "once a day" is "once per day"
            else:
                _qualified(start, end, "1" + code, _magnitude("", "1", None, code))
    for m in _BARE_WORD_RE.finditer(lowered):
        word = m.group(0)
        if not _free(m.start(), m.end()):
            continue
        val = (_NUMBER_WORDS.get(word) or _BOOLEANS.get(word) or _DIRECTION.get(word)
               or _OUTCOME.get(word))
        if val is not None:
            _take(m.start(), m.end(), val)
    spans.sort()
    return spans


def _word_token(raw: str) -> str | None:
    """Frame token: identifiers keep their exact case, prose words are light-stemmed.

    Only ASCII words are stemmed (the stemmer is English); other words are compared
    exactly in lower case.
    """
    word = raw.rstrip(".,;:!?/'")
    low = word.lower()
    if not word or low in _STOP or low in NEGATION_CUES or low.isdigit():
        return None
    if _IDENTIFIER_RE.search(word) or any(ch.isupper() for ch in word[1:]):
        return word  # paths, snake_case, camelCase, versions: case-sensitive subjects
    return stem(low) if low.isascii() else low


def _items(text: str, spans: Sequence[tuple[int, int, str, str]]
           ) -> list[tuple[str, str, str]]:
    """Ordered ``(kind, token, exact)`` items: ``("v", value, exact value)`` and
    ``("w", frame word, frame word)``."""
    out: list[tuple[str, str, str]] = []
    last = 0
    for start, end, value, exact in [*spans, (len(text), len(text), "", "")]:
        for m in _TOKEN_RE.finditer(text, last, start):
            tok = _word_token(m.group(0))
            if tok is not None:
                out.append(("w", tok, tok))
        if value:
            out.append(("v", value, exact))
        last = end
    return out


_ASSIGN_BEFORE_VALUE = re.compile(r"(?<![<>!=])=[ \t]*\Z")


def _verb_reading(text: str, spans: Sequence[tuple[int, int, str, str]], labels: list[str]
                  ) -> list[tuple[str, bool]]:
    """``(frame word, used as a verb)`` for each frame word of ``text`` in reading order.

    The words are those of :func:`_items` (one tokenizer); only a word of :data:`GLUE`
    can be a verb (:func:`_acts_as_verb`).
    """
    seq: list[tuple[str, str]] = []  # ("w", word) | ("v", value) | ("b", "") in order
    words: list[tuple[int, str]] = []  # (index in seq, frame word)
    last = 0
    for start, end, value, _exact in [*spans, (len(text), len(text), "", "")]:
        for m in _SCAN_RE.finditer(text, last, start):
            raw = m.group("w")
            if raw is None:
                seq.append(("b", ""))
                continue
            tok = _word_token(raw)
            if tok is not None:
                words.append((len(seq), tok))
            seq.append(("w", raw.lower().rstrip(".,;:!?/'")))
            if raw.endswith(".") and not text[m.end():m.end() + 1].strip():
                seq.append(("b", ""))  # "... minutes. Then": the sentence ends here
        if value:
            # Only the verb reading needs the assignment sign. Keep it
            # out of the stored frame, values and positional bindings.
            if _ASSIGN_BEFORE_VALUE.search(text, last, start):
                seq.append(("w", "="))
            seq.append(("v", value))
        last = end
    return [(tok, tok in _GLUE and _acts_as_verb(seq, at, labels)) for at, tok in words]


# Characters a value can carry before its digits: a sign or a comparison, as
# :func:`_qualifier` and ``_NUM_RE`` prefix them ("<=4", ">10", "≥3", "-2").
_VALUE_PREFIX = "".join(sorted(
    {ch for _phrase, op in _QUALIFIER_BEFORE for ch in op}
    | {ch for op in _QUALIFIER_AFTER.values() for ch in op} | set("<>=!\u2264\u2265+-\u2212")))
# At most this many words ("still", "now", "typically") between a copula and its value.
_PREDICATE_GAP = 3


def _predicates_number(seq: Sequence[tuple[str, str]], at: int, *, count: bool = False
                       ) -> bool:
    """The copula ``seq[at]`` takes a numeric value as its predicate ("is 4", "is at
    most 4", "is >= 4", "are still 4", "is now at most 4").

    A few plain words may stand between the copula and the value. A boundary, a
    preposition ("is set to 4"), a condition, a coordinator or another copula ends the
    predicate: the value then belongs to another phrase. With ``count`` the value must
    be a bare count, possibly compared ("is 4", "is at most 4"), not a quantity with a
    unit ("is 80%", "is 40ms").
    """
    stop = _ROLE_MARKERS | _CONDITION_STARTS | _COORDINATORS | _COPULAS
    for i in range(at + 1, min(len(seq), at + 2 + _PREDICATE_GAP)):
        kind, word = seq[i]
        if kind == "v":
            number = word.lstrip(_VALUE_PREFIX)
            return number.isdigit() if count else number[:1].isdigit()
        if kind == "b" or word in stop:
            return False
    return False


def _qualifies_subject(seq: Sequence[tuple[str, str]], at: int, i: int) -> bool:
    """The value ``seq[i]`` after the head word ``seq[at]`` is part of the subject.

    Two shapes: the end of a range a preposition opened ("from 09:00 to 10:00",
    whose "to" closes the range rather than assigning), and a number inside a noun
    phrase, between two words of the subject ("shard 3 count", "region 2 shard 3
    count"). A value right after the head word ("Use 4 workers") or after "to" / "="
    that closes no range ("for shard 3 to 4") is assigned (see also
    :func:`_labels_subject`).
    """
    prior = seq[i - 1]
    if prior == ("w", "to"):
        start = i - 2  # the range's first value can be several literals ("2026-03-01")
        while start > at and seq[start][0] == "v":
            start -= 1
        return start < i - 2 and seq[start] in {("w", "from"), ("w", "between")}
    if i - 1 == at or prior[0] != "w" or prior[1] in _ROLE_MARKERS or prior[1] == "=":
        return False
    nxt = seq[i + 1] if i + 1 < len(seq) else ("b", "")
    return nxt[0] == "w" and nxt[1] not in _NOT_NOUN


def _labels_subject(seq: Sequence[tuple[str, str]], at: int, i: int) -> bool:
    """The bare count ``seq[i]`` may label the subject rather than be assigned.

    Two shapes: the end of a count range in a prepositional modifier that a noun closes
    ("count for 10 to 20 workers", "of 15 to 20 workers"), and a count that ends the noun
    phrase right before a condition ("tier 2 when ..."). Either is only a label when
    the condition goes on to measure a bare count ("when idle is 4", "is at most 10"):
    :func:`_acts_as_verb` decides. A value with a unit or a comparison ("timeout 30s"),
    one right after the head word ("Use 4 workers"), after a determiner, after "=", or
    after "to" where no preposition opened a range ("for shard 3 to 4") is not a label.
    The ends of a range may also be decimals or quantities ("for 1.5 to 2.5 workers",
    "for 10 ms to 40 ms requests"), and a label may be followed by a modifier made only of
    words before the condition ("tier 2 in production when ...", :func:`_reaches_condition`).
    """
    if i - 1 == at:
        return False
    prior = seq[i - 1]
    nxt = seq[i + 1] if i + 1 < len(seq) else ("b", "")
    if prior == ("w", "to"):
        opener = seq[i - 3] if i >= 3 else ("b", "")
        return (i - 3 > at + 1 and _endpoint(seq[i]) and _endpoint(seq[i - 2])
                and opener[0] == "w" and opener[1] in _ROLE_MARKERS - {"to"}
                and nxt[0] == "w" and nxt[1] not in _NOT_NOUN)
    return (_bare(seq[i]) and prior[0] == "w" and prior[1] not in _NOT_NOUN | _DETERMINERS
            and _reaches_condition(seq, i + 1))


# At most this many words in a modifier between a label and its condition.
_MODIFIER_GAP = 6


def _reaches_condition(seq: Sequence[tuple[str, str]], j: int) -> bool:
    """``seq[j]`` starts a condition, or a modifier of words only that leads into one.

    The modifier opens with a preposition other than "to" ("in production", "on the edge
    nodes", "in staging on weekdays") and holds no value, assignment, copula, coordinator
    or boundary: "tier 2 in production to 4 when ..." and "tier 2 in production = 4" assign.
    """
    first = seq[j] if j < len(seq) else ("b", "")
    if first[0] == "w" and first[1] in _CONDITION_STARTS:
        return True
    if first[0] != "w" or first[1] not in _ROLE_MARKERS - {"to"}:
        return False
    for k in range(j + 1, min(len(seq), j + 1 + _MODIFIER_GAP)):
        kind, word = seq[k]
        if kind != "w" or word in _COORDINATORS | _COPULAS | {"=", "to"}:
            return False
        if word in _CONDITION_STARTS:
            return k > j + 1 and seq[k - 1][1] not in _ROLE_MARKERS | _DETERMINERS
    return False


def _acts_as_verb(seq: Sequence[tuple[str, str]], at: int, labels: list[str]) -> bool:
    """The generic word ``seq[at]`` is a verb, not a noun or modifier.

    A verb opens a clause ("Set the delay", "Use 4 workers") unless the clause goes on
    to a copula ("Run count for the export is 10"), or follows an auxiliary, modal,
    "to", a pronoun or one of a few adverbs ("is configured", "should keep", "we use",
    "never set"), or comes before an article or a value ("uses a delay", "runs 4
    workers", "set to"). After an article or a number ("the run count", "10 runs", "the
    used memory") and between two nouns ("the nightly run takes") it is a subject word.
    """
    before = seq[at - 1] if at else ("b", "")
    after = seq[at + 1] if at + 1 < len(seq) else ("b", "")
    if before[0] == "b":
        if after[0] != "w" or after[1] in _AFTER_VERB:
            return True
        # A qualifier can contain a label ("for shard 3") or an actual
        # assignment ("for shard 3 = 4"). A directly governed value can
        # also describe the measurement ("Set count at 09:00 when idle
        # is 4"). With that ambiguity, prefer the final numeric predicate
        # over swapping the names of two separate measurements.
        # A count label ("tier 2", "for 10 to 20 workers") is read as part of the
        # subject only if the condition measures a bare count ("when idle is 4");
        # a threshold with a unit ("when load is 80%") leaves it an assigned value.
        assigned = modifier = possible = labelled = in_condition = False
        for i in range(at + 1, len(seq)):
            kind, word = seq[i]
            if kind == "b":
                break
            if in_condition:
                if word in _COPULAS and _predicates_number(seq, i):
                    if not labelled or _predicates_number(seq, i, count=True):
                        return False
                    # A quantity could be the reading or a condition on an
                    # assignment. Keep the candidate labels for _swaps.
                    if at == 0 and not labels:
                        labels.extend(v for k, v in seq[:i] if k == "v")
                continue
            if kind == "v":
                if word not in _RELATIONAL:
                    prior = seq[i - 1][1]
                    if _qualifies_subject(seq, at, i):
                        possible = True  # "from 09:00 to 10:00", "shard 3 count"
                        continue
                    takes = not modifier or prior in {"to", "="}
                    if takes and _labels_subject(seq, at, i):
                        labelled = True  # "tier 2 when", "for 10 to 20 workers"
                        continue
                    assigned |= takes
                    possible |= prior in _ROLE_MARKERS
                continue
            if word in _COPULAS:
                return False
            if word in _CONDITION_STARTS:
                if assigned:
                    return True
                in_condition = possible or labelled
            modifier |= word in _ROLE_MARKERS
        return True
    if before[0] == "v":
        return False
    if before[1] in _BEFORE_VERB:
        return True
    if before[1] in _DETERMINERS:
        return False
    return after[0] == "v" or after[1] in _AFTER_VERB


def _bindings(items: Sequence[tuple[str, str, str]], *, exact: bool = False
              ) -> tuple[tuple[str, str, str], ...]:
    """Each value with its nearest subject words on either side (detects swapped roles)."""
    words = [i for i, item in enumerate(items) if item[0] == "w"]
    out = []
    for i, (kind, value, canon) in enumerate(items):
        if kind != "v":
            continue
        left = next((items[j][1] for j in reversed(words) if j < i), "")
        right = next((items[j][1] for j in words if j > i), "")
        out.append((canon if exact else value, left, right))
    return tuple(sorted(out))


@functools.lru_cache(maxsize=65536)
def signature(text: str) -> Signature:
    """Cached :class:`Signature` of ``text``."""
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    spans = _value_spans(text)
    anchors = frozenset(norm(a.strip("`")) for a in claim_anchors(text, ()))
    items = _items(text, spans)
    words = [tok for kind, tok, _exact in items if kind == "w"]
    frame = frozenset(words)
    order = tuple(dict.fromkeys(words))
    exact_bindings = _bindings(items, exact=True)
    verbs: frozenset[str] = frozenset()
    loose = exact_bindings
    labels: list[str] = []
    if frame & _GLUE:
        reading = _verb_reading(text, spans, labels)
        if [tok for tok, _verb in reading] == words and any(v for _tok, v in reading):
            verbs = frozenset(tok for tok, verb in reading if verb) - frozenset(
                tok for tok, verb in reading if not verb)
            flags = iter(verb for _tok, verb in reading)
            loose = _bindings([item for item in items if item[0] != "w" or not next(flags)],
                              exact=True)
    return Signature(norm(text), tuple(s[2] for s in spans), frame, anchors, polarity(text),
                     _bindings(items), order, text, tuple(s[3] for s in spans),
                     exact_bindings, verbs, loose, tuple(labels))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _assigns(sig: Signature) -> bool:
    """``sig`` states a setting value (not only a direction or an outcome)."""
    return any(v not in _RELATIONAL for v in sig.values)


def _swaps(a: Signature, b: Signature) -> int:
    """How many generic verbs of one statement stand in for verbs of the other.

    "Configure" / "Define", "is configured" / "is specified", "uses a delay" / "applies a
    delay": a verb of :data:`GLUE` one frame holds and the other lacks, used as a verb in
    both (:func:`_acts_as_verb`), pairs with such a verb of the other frame. Only between
    statements that each assign a value (:func:`_assigns`) to a named subject (a word
    besides the verbs): without a value the verb is what the statement says ("Run the
    migration" / "Keep the migration"), and "Set it to 10" names no subject.
    """
    if not (a.verbs and b.verbs) or not (_assigns(a) and _assigns(b)):
        return 0
    if not (a.frame - _GLUE) or not (b.frame - _GLUE):
        return 0
    # "Set latency for 10 to 20 workers when idle is 40 ms" and "Use latency
    # ... is 90 ms" measure different things. A changed label, as in "Set
    # delay 10" to "Configure delay 25" under the same load, can still update.
    if a.head_labels and a.head_labels == b.head_labels and a.order[0] != b.order[0]:
        return 0
    return min(len((a.frame - b.frame) & a.verbs & _SWAPPABLE),
               len((b.frame - a.frame) & b.verbs & _SWAPPABLE))


def material_change(a: Signature, b: Signature) -> bool:
    """A changed value literal, outcome, polarity, time order or value-to-subject binding.

    Quantities compare by exact value: ``30 s`` and ``30000 ms`` are one value, ``30 h``
    and ``8589934593 bytes`` (for ``8 GiB``) are changed ones. A value whose neighbour is
    a generic verb the other statement swapped for another ("is configured to 10
    minutes" / "is set to 10 minutes") still binds to the same subject. The order a
    statement gives a named day, time, date or calendar boundary is compared wherever the
    phrase stands: "by Friday" is not "after Friday", "until Friday", "on Friday" or no
    deadline at all, while "By Friday, send ..." and "Send ... by Friday" agree
    (:func:`aitopsy.policy.support_time.same_orders`).
    """
    if _exact(a) != _exact(b) or a.polarity != b.polarity:
        return True
    if not _same_time_orders(a.text or a.norm, b.text or b.norm):
        return True
    if _exact_bindings(a) == _exact_bindings(b):
        return False
    return not (a.loose is not None and a.loose == b.loose and _swaps(a, b))


def _same_time_orders(first: str, second: str) -> bool:
    from aitopsy.policy import support_time

    return support_time.same_orders(first, second)


def _exact(sig: Signature) -> tuple[str, ...]:
    return sig.values if sig.exact is None else sig.exact


def _exact_bindings(sig: Signature) -> tuple[tuple[str, str, str], ...]:
    return sig.bindings if sig.exact_bindings is None else sig.exact_bindings


def same_subject(a: Signature, b: Signature, *, threshold: float = _SAME_SUBJECT) -> bool:
    """Frames name the same subject: equal, or an elaboration without a substituted word.

    A generic verb that stands in for one of the other statement's (:func:`_swaps`) is
    neither a substituted word nor a difference: it counts as one shared word in the
    frames' Jaccard, so a changed verb weighs the same in a short statement as in a long
    one. Nothing else is relaxed (see :mod:`~aitopsy.pipeline.fold_index` for the bound).
    """
    if a.frame == b.frame:
        return True
    swaps = _swaps(a, b)
    # Each paired setting verb accounts for exactly one word on each side.
    # If both still have unmatched words, that is a substitution, even if a
    # long common phrase makes the two statements look very similar.
    if len(a.frame - b.frame) > swaps and len(b.frame - a.frame) > swaps:
        return False
    # "Set the run count" and "Set the set count" share the verb. A set of
    # words alone loses its second use as the name of the measurement.
    if (a.verbs ^ b.verbs) & (a.frame & b.frame):
        left, right = a.frame - a.verbs, b.frame - b.verbs
        if left - right and right - left:
            return False
    shared = len(a.frame & b.frame) + swaps
    return shared / (len(a.frame | b.frame) - swaps) >= threshold


def relation(a: Signature, b: Signature) -> Relation:
    """``SAME`` / ``UPDATE`` / ``DISTINCT`` of ``a`` relative to ``b`` (symmetric).

    Every ``SAME`` or ``UPDATE`` names the same subject (:func:`same_subject` at
    :data:`SUBJECT_FLOOR` or above; a setting introduced by another generic verb is the
    same setting); a ``SAME`` candidate whose words or values play other
    roles (:func:`restructured`) is an ``UPDATE``. So is one whose choice, strength,
    quantifier or qualifier changed class where it binds the same words (:func:`force`:
    "on Linux or Windows" / "on Linux and Windows", "should check" / "must check",
    "usually" / "always"). A candidate that names another position ("the first stage" /
    "the last stage") or leaves out or adds an alternative, a gate or a limitation ("on
    Linux or Windows" / "on Linux") is ``DISTINCT``: it may be a narrower restatement or
    another fact, and keeping both is safer than replacing one with the other. A statement
    that would otherwise be ``SAME`` but adds or drops a named point in time ("on Friday",
    "at noon", "tomorrow", "this week") or a schedule ("weekly", "on Fridays" for "on
    Friday") is an ``UPDATE``, and one that names another time or schedule instead ("this
    week" / "next week") is ``DISTINCT`` (:func:`_named_times`). An action one statement
    asks for, intends, plans or refuses and the other reports done ("We asked the courier
    to redeliver the parcel" / "The courier redelivered the parcel") is ``DISTINCT`` before
    any structure is read (:func:`framed_apart`): a request and a delivery are two facts,
    whatever else their wording moves.
    """
    if material_change(a, b):
        # A planned quantity and the actual quantity can differ. The report
        # records what happened, leaving the original plan independently citable.
        if same_subject(a, b) and not framed_apart(a, b):
            return Relation.UPDATE
        return Relation.DISTINCT
    if a.norm == b.norm and a.frame == b.frame:
        return Relation.SAME  # identical up to whitespace and prose case
    if not same_subject(a, b, threshold=_SAME_FRAME):
        return Relation.DISTINCT
    if framed_apart(a, b):
        return Relation.DISTINCT
    if _rearranged(a, b):
        return Relation.UPDATE
    shifted = force(a, b)
    if not shifted:
        return _named_times(a, b)
    if all(s.kind == "exchange" and s.family != "position" for s in shifted):
        return Relation.UPDATE
    return Relation.DISTINCT


def framed_apart(a: Signature, b: Signature) -> bool:
    """One statement frames an action the other reports done (symmetric).

    The frame status is the support check's reading
    (:func:`aitopsy.policy.support_intent.intent_shifts`): a verb asked for, intended,
    planned, refused or promised in one statement ("asked the courier to redeliver",
    "intended to replace", "will return") that the other reports done for the same
    participants ("redelivered", "replaced", "returned"), in either direction. Each
    sentence is read against the sentences of the other statement that share most of its
    words, as :func:`force` reads them. Another class of frame for the same verb ("planned
    to" / "refused to") is not a frame against a report and stays with :func:`force`.
    A command the other statement excludes as the alternative to a command of its own
    ("Retain the logs" / "Purge the logs instead of retaining the logs") is a correction,
    not a frame (:func:`_alternative`); the same alternative asked of someone, planned,
    promised or reported done commands nothing and stays a frame.
    """
    return _framed_apart(*sorted((a.text or a.norm, b.text or b.norm)))


# "instead of" / "rather than": the option a command excludes.
_EXCLUDES = {"instead": "of", "rather": "than"}


def _alternative(orders: Sentence, held: Sentence, frame: str, verb: str) -> bool:
    """``held`` commands another action in place of the one ``orders`` commands.

    The support check reads the excluded option of "Purge the logs instead of retaining
    them" as an unsettled gerund under ``frame`` (a word of "instead of" / "rather than"),
    so the plain command "Retain the logs" is not restated there (a *dropped* frame).
    Between two instructions that is an explicit alternative: ``orders`` commands
    ``verb``, and ``held`` writes the pair after an unframed command of its own
    (:func:`aitopsy.policy.support_intent.commanded`). A request, plan, promise, refusal
    or report of the alternative has no such command, so it stays a frame.
    """
    from aitopsy.policy import support_intent

    if not any(orders.tokens[k].text == verb.casefold()
               for k in support_intent.commanded(orders)):
        return False
    word, toks, own = frame.casefold(), held.tokens, support_intent.commanded(held)
    return any(t.text in _EXCLUDES and i + 1 < len(toks)
               and toks[i + 1].text == _EXCLUDES[t.text] and word in (t.text, toks[i + 1].text)
               and any(k < i for k in own) for i, t in enumerate(toks))


@functools.lru_cache(maxsize=8192)
def _framed_apart(first: str, second: str) -> bool:
    from aitopsy.policy import support_intent, support_lex

    one, two = support_lex.sentences(first), support_lex.sentences(second)
    for mine, theirs in ((one, two), (two, one)):
        for sent in mine:
            stems = sent.stems()
            scored = [(len(stems & other.stems()), other) for other in theirs]
            best = max((n for n, _o in scored), default=0)
            for n, other in scored:
                if n and n == best and any(
                        kind == "added" or (kind == "dropped"
                                            and not _alternative(sent, other, *words))
                        for kind, words in support_intent.intent_shifts(sent, other)):
                    return True
    return False


def _named_times(a: Signature, b: Signature) -> Relation:
    """``SAME``, unless one otherwise equal statement adds, drops or replaces a named time.

    The order checks of :func:`material_change` see "by Friday" against "on Friday" or no
    deadline; a point in time has no order to compare, so "Send the report" and "Send the
    report on Friday" (or "at noon", "tomorrow", "this weekend", "this week", "next month")
    would merge as one statement and the later dated instruction would never become
    current. Such a statement is a new version of the instruction (``UPDATE``), in either
    direction, and so is one that adds or drops a schedule ("Send the report" / "Send the
    report weekly", "on Friday" / "on Fridays"). Each naming a time or schedule the other
    lacks ("on Friday" / "on Tuesday", "this week" / "next week", "every Friday" / "every
    other Friday") may be two independent occasions (``DISTINCT``), so neither retires the
    other. The same times and schedules written elsewhere or otherwise stay ``SAME`` ("on
    Fridays" / "every Friday", "40 batches per hour" / "40 batches every hour"), and a
    reference that only names a thing ("the Friday courier", "the weekly report") or a path
    ("src/friday.py") is no time (:func:`aitopsy.policy.support_time.time_change`).
    """
    from aitopsy.policy import support_time

    change = support_time.time_change(a.text or a.norm, b.text or b.norm)
    if change is None:
        return Relation.SAME
    return Relation.UPDATE if change == "added" else Relation.DISTINCT


def force(a: Signature, b: Signature) -> tuple[Shift, ...]:
    """Choices, strength, quantifiers, qualifiers and positions that differ (symmetric).

    The single-claim comparison of :func:`aitopsy.policy.support_force.statement_shifts`,
    shared with the support check: a coordinator, modal, quantifier, qualifier or
    position word bound to the same words in another class (an *exchange*), or an
    alternative, gate or limitation only one statement holds. A plain conjunct one
    statement leaves out ("accepts legacy reports and saves the originals" / "accepts
    legacy reports") and a clause only one of them states are not compared.
    """
    from aitopsy.policy import support_force

    return support_force.statement_shifts(a.text or a.norm, b.text or b.norm)


# -- structure: roles, grouping, negation scope, precedence and certainty ---------------
# Coordinators and clause punctuation separate the parallel parts of a statement; negation
# carries across an additive one ("do not run lint and tests") as in the support lexicon.
_COORDINATORS = frozenset({"and", "or", "but", "nor", "yet", "while", "whereas", "then",
                           "although", "though", "however", "plus"})
_ADDITIVE = frozenset({"and", "or", "nor", "plus"})
# Prepositions give the words after them a role ("from A to B", "A as input").
_ROLE_MARKERS = frozenset({
    "to", "into", "onto", "from", "in", "on", "at", "for", "with", "without", "by", "of",
    "as", "via", "over", "under", "through", "toward", "towards", "against", "between",
    "within", "across", "inside", "outside", "than", "about", "upon", "per", "instead",
})
# Words that cannot be the noun closing a subject phrase ("for 10 to 20 workers").
_NOT_NOUN = _ROLE_MARKERS | _CONDITION_STARTS | _COORDINATORS | _COPULAS | {"="}


def _bare(item: tuple[str, str]) -> bool:
    """A bare count ("2", "two"): a label, not a quantity with a unit or comparison."""
    return item[0] == "v" and item[1].isdigit()


# One end of a range in a subject: a plain or decimal number, possibly with a unit
# ("10", "1.5", "40ms", "4gib"), never compared, signed or a clock time.
_ENDPOINT_RE = re.compile(r"\d+(?:\.\d+)?[a-zµ%]*")


def _endpoint(item: tuple[str, str]) -> bool:
    """An end of a labelled range ("for 1.5 to 2.5 workers", "for 10 ms to 40 ms ...")."""
    return item[0] == "v" and _ENDPOINT_RE.fullmatch(item[1].lower()) is not None


_SCAN_RE = re.compile(rf"(?P<w>{_TOKEN_PATTERN})|(?P<b>[,;:!?\n]|\.(?!\S))")
_Item = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Shape:
    """How a statement's words are arranged (see :func:`restructured`)."""

    parts: tuple[tuple[_Item, ...], ...]  # coordinated parts, items in reading order
    slots: Mapping[_Item, tuple[int, str, bool]]  # once-only item -> (part, role, negated)
    order: frozenset[tuple[str, str]]  # (earlier, later) content stems of stated precedence
    mood: tuple[bool, bool]  # (hedged, asked)


def _scan(text: str) -> tuple[tuple[tuple[_Item, ...], ...], tuple[bool, ...]]:
    """Coordinated parts of ``text`` and whether negation flows into each.

    Items are ``w`` words, ``v`` values, ``p`` role markers and ``n`` negation cues in
    reading order.
    """
    parts: list[tuple[_Item, ...]] = []
    carries: list[bool] = []
    current: list[_Item] = []
    carry = False  # negation flows into the part being read

    def _close(additive: bool) -> None:
        nonlocal carry
        if current:
            parts.append(tuple(current))
            carries.append(carry)
            current.clear()
            carry = additive
        else:
            carry = carry and additive

    last = 0
    for start, end, _written, value in [*_value_spans(text), (len(text), len(text), "", "")]:
        for m in _SCAN_RE.finditer(text, last, start):
            raw = m.group("w")
            if raw is None:
                _close(False)
                continue
            low = raw.lower().rstrip(".,;:!?/'")
            if low in _COORDINATORS:
                _close(low in _ADDITIVE)
            elif low in _ROLE_MARKERS:
                current.append(("p", low))
            elif low in NEGATION_CUES:
                current.append(("n", low))
            else:
                tok = _word_token(raw)
                if tok is not None:
                    current.append(("w", tok))
            if raw.endswith(".") and not text[m.end():m.end() + 1].strip():
                _close(False)  # "... processing. Then": a sentence ends with the word
        if value:
            current.append(("v", value))
        last = end
    _close(False)
    return tuple(parts), tuple(carries)


@functools.lru_cache(maxsize=8192)
def _shape(text: str) -> _Shape:
    from aitopsy.policy import support_lex

    parts, carries = _scan(text)
    counts = Counter(item for part in parts for item in part if item[0] != "p")
    slots: dict[_Item, tuple[int, str, bool]] = {}
    negated = False
    for idx, (part, carry) in enumerate(zip(parts, carries, strict=True)):
        role, negated = "", negated and carry
        for item in part:
            if item[0] == "p":
                role = item[1]
            elif counts[item] == 1:
                slots[item] = (idx, role, negated)
            if item[0] == "n":
                negated = True
    sents = support_lex.sentences(text)
    order = frozenset((first, second) for sent in sents
                      for before, after in support_lex.order_relations(sent)
                      for first in before for second in after if first != second)
    # Certainty follows the shared support lexicon; a question is one that is asked ("?"),
    # so an imperative such as "Do the migrations first" is not read as one.
    mood = (any(s.hedged for s in sents), any(s.text.rstrip().endswith("?") for s in sents))
    return _Shape(parts, slots, order, mood)


def restructured(a: Signature, b: Signature) -> bool:
    """The same words and values say something else in ``a`` than in ``b``.

    True when a word or value took another's role (:func:`_role_swap`), parallel parts
    exchanged their words (:func:`_regrouped`), negation moved from one subject to another
    (:func:`_scope_swap`), a stated precedence reversed, the certainty changed (hedged or
    asked in one, asserted in the other), or a choice, strength, quantifier, qualifier or
    position differs (:func:`force`). Moving a whole phrase or clause, and the words a
    paraphrase adds or drops, change nothing.
    """
    return _rearranged(a, b) or bool(force(a, b))


def _rearranged(a: Signature, b: Signature) -> bool:
    """:func:`restructured` without the force words: roles, grouping, scope, order, mood."""
    sa, sb = _shape(a.text or a.norm), _shape(b.text or b.norm)
    if sa.mood != sb.mood:
        return True
    if any((second, first) in sb.order and (first, second) not in sb.order
           for first, second in sa.order):
        return True
    return (_role_swap(sa, sb) or _scope_swap(sa, sb) or _regrouped(sa, sb)
            or _exchanged(a.text or a.norm, b.text or b.norm))


@functools.lru_cache(maxsize=8192)
def _exchanged(first: str, second: str) -> bool:
    """An actor and a recipient traded places ("the vendor manager notifies the account
    officer" / "the account officer notifies the vendor manager").

    No preposition marks such roles, so :func:`_role_swap` cannot see them; the support
    check's reading does (:func:`aitopsy.policy.support_slots.exchange`: single words,
    anchors and phrases of up to three words, never a reordered list, a change of voice or
    two clauses that trade places). Read in both directions, sentence by sentence, only for
    pairs that would otherwise be ``SAME``.
    """
    from aitopsy.policy import support_lex, support_slots

    one, two = support_lex.sentences(first), support_lex.sentences(second)
    if len(one) != len(two):
        return False
    return any(support_slots.exchange(x, y) is not None
               or support_slots.exchange(y, x) is not None for x, y in zip(one, two,
                                                                            strict=True))


def _role_swap(a: _Shape, b: _Shape) -> bool:
    """Two words of one part exchange the prepositions that govern them."""
    shared = [item for item in a.slots if item in b.slots]
    for i, x in enumerate(shared):
        part_ax, role_ax, _ = a.slots[x]
        part_bx, role_bx, _ = b.slots[x]
        if role_ax == role_bx:
            continue
        for y in shared[i + 1:]:
            part_ay, role_ay, _ = a.slots[y]
            part_by, role_by, _ = b.slots[y]
            if (part_ax == part_ay and part_bx == part_by and role_ay == role_bx
                    and role_by == role_ax):
                return True
    return False


def _scope_swap(a: _Shape, b: _Shape) -> bool:
    """A negation left one subject and now governs another (same parity overall)."""
    gained = lost = False
    for item, (_part, _role, negated) in a.slots.items():
        other = b.slots.get(item)
        if other is None or other[2] == negated:
            continue
        if negated:
            lost = True
        else:
            gained = True
    return gained and lost


def _regrouped(a: _Shape, b: _Shape) -> bool:
    """Parallel parts exchanged words ("A as input and B as output" vs the reverse).

    Only words both statements share are compared. A leading phrase of the first part and
    a trailing phrase of the last part that both statements share apply to every part
    ("Use ...", "... in CI"), so they are set aside before the parts are compared.
    """
    pa, pb = _shared_parts(a.parts, b.parts)
    if len(pa) < 2 or len(pa) != len(pb):
        return False
    pa, pb = _strip_edges(pa, pb)
    return Counter(tuple(sorted(p)) for p in pa) != Counter(tuple(sorted(p)) for p in pb)


def _shared_parts(pa: Sequence[tuple[_Item, ...]], pb: Sequence[tuple[_Item, ...]],
                  ) -> tuple[list[list[_Item]], list[list[_Item]]]:
    budget = Counter(i for p in pa for i in p) & Counter(i for p in pb for i in p)

    def keep(parts: Sequence[tuple[_Item, ...]]) -> list[list[_Item]]:
        left = Counter(budget)
        out: list[list[_Item]] = []
        for part in parts:
            kept = []
            for item in part:
                if left[item] > 0:
                    left[item] -= 1
                    kept.append(item)
            if kept:
                out.append(kept)
        return out

    return keep(pa), keep(pb)


def _strip_edges(pa: list[list[_Item]], pb: list[list[_Item]],
                 ) -> tuple[list[list[_Item]], list[list[_Item]]]:
    def shared_elsewhere(item: _Item, idx: int) -> bool:
        return any(item in p for parts in (pa, pb) for k, p in enumerate(parts)
                   if k != idx % len(parts))

    def strippable(item: _Item, idx: int) -> bool:
        return item[0] == "p" or not shared_elsewhere(item, idx)

    head = 0
    first_a, first_b = pa[0], pb[0]
    while (head < min(len(first_a), len(first_b)) and first_a[head] == first_b[head]
           and strippable(first_a[head], 0)):
        head += 1
    while head and first_a[head - 1][0] == "p":
        head -= 1  # a preposition belongs to the word it governs ("for reads and for writes")
    tail = 0
    last_a, last_b = pa[-1], pb[-1]
    while (tail < min(len(last_a), len(last_b)) and last_a[-1 - tail] == last_b[-1 - tail]
           and strippable(last_a[-1 - tail], -1)):
        tail += 1
    out_a = [list(p) for p in pa]
    out_b = [list(p) for p in pb]
    out_a[0], out_b[0] = out_a[0][head:], out_b[0][head:]
    if tail:
        out_a[-1], out_b[-1] = out_a[-1][:-tail], out_b[-1][:-tail]
    return out_a, out_b


def cue_related(a: Signature, b: Signature) -> bool:
    """An explicit replacement ("instead of", correction) may substitute a subject word."""
    return bool(a.anchors & b.anchors) and _jaccard(a.frame, b.frame) >= _CUE_SUBJECT


_FROM_CUE_RE = re.compile(
    r"(?i)\b(?:instead of|no longer(?: use| using)?|stop(?:ped)? using|rather than"
    r"|replac(?:e|es|ed|ing)|deprecat(?:e|es|ed|ing)|switch(?:ed)? from|migrat(?:e|ed) from"
    r"|mov(?:e|ed) away from|drop(?:ped)?)\b"
)


def cue_objects(text: str, *, window: int = 2) -> frozenset[str]:
    """Subject words a replacement cue names as the thing replaced ("stop using X")."""
    out: set[str] = set()
    for m in _FROM_CUE_RE.finditer(text):
        taken = 0
        for tok in _TOKEN_RE.finditer(text, m.end()):
            word = _word_token(tok.group(0))
            if word is None:
                continue
            out.update({word, norm(word.strip("`"))})
            taken += 1
            if taken >= window:
                break
    return frozenset(out)


def cue_grounded(text: str, a: Signature, b: Signature, anchors: frozenset[str]) -> bool:
    """A cue supersedes ``b`` only when it shares an anchor and names ``b``'s subject.

    Never across a frame (:func:`framed_apart`): in "The team intended to replace the
    monitor" / "The team replaced the monitor" the cue word is the action one statement
    intends and the other reports, not a correction of either.
    """
    if not (anchors & b.anchors):
        return False
    if framed_apart(a, b):
        return False
    if _jaccard(a.frame, b.frame) >= _CUE_SUBJECT:
        return True
    return bool(cue_objects(text) & (b.frame | b.anchors))


def bullets(statement: str) -> list[str]:
    """Constituent facts of a (legacy) multi-bullet decision statement."""
    parts = [ln[2:].strip() for ln in statement.splitlines() if ln.startswith("- ")]
    return [p for p in parts if p] or [statement]


_TEXT_GLUE = frozenset(stem(w) for w in (
    "when", "if", "because", "so", "then", "also", "which", "while", "via", "using", "use",
    "used", "uses", "its", "their", "they", "them", "these", "those", "there", "here", "has",
    "have", "had", "was", "were", "been", "being", "will", "would", "can", "could", "project",
    "decision", "note", "same", "each", "every", "all", "any", "both", "set", "run",
    "rationale",
))


def text_preserves(text: str, claims: Sequence[str], sources: Sequence[str]) -> bool:
    """A model-written Fold ``text`` keeps every candidate fact and invents none.

    ``claims`` are the covered candidates' claims; ``sources`` add their quotes and
    rationales. Required: every claim's value literals (in order for a single claim) and
    anchors survive; no value literal, anchor or content word appears that no claim or
    source holds; and for one claim the polarity, certainty and the relative order and
    roles of its subject words (roles, directions, scopes) are unchanged.
    """
    if not isinstance(text, str) or not text.strip() or not claims:
        return False
    sig = signature(text)
    claim_sigs = [signature(c) for c in claims]
    pool = [*claims, *sources]
    pool_sigs = [signature(s) for s in pool]
    pool_values = {v for s in pool_sigs for v in s.values}
    if any(v not in pool_values for v in sig.values):
        return False  # an invented value, outcome or direction
    if len(claim_sigs) == 1:
        if not _subsequence(claim_sigs[0].values, sig.values):
            return False  # a dropped, reordered or swapped value
        if not set(claim_sigs[0].bindings) <= set(sig.bindings):
            return False  # a value moved to another subject
        if claim_sigs[0].polarity != sig.polarity:
            return False
    elif not {v for s in claim_sigs for v in s.values} <= set(sig.values):
        return False
    known_anchors = {a for s in pool_sigs for a in s.anchors}
    if not sig.anchors <= known_anchors:
        return False  # an invented path, identifier, flag or command
    hay = sig.norm
    if any(a not in hay for s in claim_sigs for a in s.anchors):
        return False  # a dropped anchor
    if len(claim_sigs) > 1:
        polarities = {s.polarity for s in claim_sigs}
        if len(polarities) > 1 or sig.polarity not in polarities:
            return False
    known_words = {w for s in pool_sigs for w in s.frame}
    if sig.frame - known_words - _TEXT_GLUE:
        return False  # an invented subject, setting, platform or state
    if len(claim_sigs) > 1:
        return True
    return _same_order(claim_sigs[0], sig) and (
        sig.norm == claim_sigs[0].norm or not restructured(claim_sigs[0], sig))


def _same_order(claim: Signature, text: Signature) -> bool:
    """Shared subject words keep their relative order ("from A to B" is not "from B to A")."""
    shared = (claim.frame & text.frame) - _TEXT_GLUE
    return ([w for w in claim.order if w in shared]
            == [w for w in text.order if w in shared])


def _subsequence(needle: Sequence[str], hay: Sequence[str]) -> bool:
    it = iter(hay)
    return all(any(item == got for got in it) for item in needle)


def merge_conflicts(claims: Sequence[str]) -> bool:
    """Two merged claims disagree (an ``UPDATE`` pair) or mix polarities."""
    sigs = [signature(c) for c in claims]
    if len({s.polarity for s in sigs}) > 1:
        return True
    return any(relation(a, b) is Relation.UPDATE
               for i, a in enumerate(sigs) for b in sigs[i + 1:])


__all__ = [
    "GLUE",
    "SUBJECT_FLOOR",
    "Relation",
    "Signature",
    "bullets",
    "cue_grounded",
    "cue_objects",
    "cue_related",
    "force",
    "framed_apart",
    "material_change",
    "merge_conflicts",
    "relation",
    "restructured",
    "same_subject",
    "signature",
    "stem",
    "text_preserves",
]
