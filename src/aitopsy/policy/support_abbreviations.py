"""Which phrase an abbreviation stands for: established terms and local definitions.

A multiword phrase that happens to have the same initials does not identify the cited
term: "monthly finance accounts" is not "MFA", and "MFA" is not "manual file access". An
abbreviation stands for a phrase only when

* it is an established technical or professional term listed in :data:`TERMS`
  ("MFA" for "multi-factor authentication", "TTL" for "time to live"), or
* the cited text defines it in place, as "full name (SHORT)" or "SHORT (full name)",
  whose words then spell the letters (function words may be skipped), or
* it is not a listed term and abbreviates the name of an organisational body (a phrase
  ending in "committee", "board" or "council"). A source can shorten a body named in
  full. Its initials alone cannot establish that body's name.

Any other abbreviation is compared by its exact wording. Words are compared without case
and spelling separators ("multi-factor", "single/sign/on", "role based", "multifactor"),
so the word "single" is part of a term here, never a count.

:func:`canonical` writes a statement's abbreviation (or expansion) in the quoted wording of
the same term, once, so every later check reads one wording of the term. Pure text
functions: no analysis, no state.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache

# Established terms only: an abbreviation not listed here, defined by the cited text or
# naming an organisational body is compared by its exact wording.
TERMS: Mapping[str, tuple[str, ...]] = {
    "2FA": ("two factor authentication",),
    "ACL": ("access control list",),
    "API": ("application programming interface",),
    "CEO": ("chief executive officer",),
    "CFO": ("chief financial officer",),
    "CI": ("continuous integration",),
    "CISO": ("chief information security officer",),
    "COO": ("chief operating officer",),
    "CPU": ("central processing unit",),
    "CTO": ("chief technology officer",),
    "DNS": ("domain name system",),
    "GPU": ("graphics processing unit",),
    "HR": ("human resources",),
    "IAM": ("identity and access management",),
    "KPI": ("key performance indicator",),
    "LAN": ("local area network",),
    "MFA": ("multi factor authentication",),
    "MTTR": ("mean time to recovery", "mean time to repair", "mean time to restore"),
    "NIC": ("network interface card",),
    "OTP": ("one time password",),
    "PII": ("personally identifiable information",),
    "POC": ("proof of concept",),
    "QA": ("quality assurance",),
    "RAM": ("random access memory",),
    "RBAC": ("role based access control",),
    "ROI": ("return on investment",),
    "RPO": ("recovery point objective",),
    "RTO": ("recovery time objective",),
    "SDK": ("software development kit",),
    "SLA": ("service level agreement",),
    "SLO": ("service level objective",),
    "SRE": ("site reliability engineering", "site reliability engineer"),
    "SSO": ("single sign on",),
    "TDD": ("test driven development",),
    "TLS": ("transport layer security",),
    "TTL": ("time to live",),
    "UI": ("user interface",),
    "USB": ("universal serial bus",),
    "UX": ("user experience",),
    "VPN": ("virtual private network",),
}

# The last word of a name of an organisational body.
_BODIES = frozenset({
    "agency", "authority", "board", "commission", "committee", "council", "department",
    "desk", "division", "operations", "panel",
})
# Words an abbreviation may skip ("ROI": "return on investment").
_FUNCTION = frozenset({"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "the",
                       "to"})
_SHORT = r"(?=[A-Z0-9]{0,7}[A-Z])[A-Z0-9]{2,8}"
_WORD = re.compile(r"[A-Za-z0-9]+")
_AFTER = re.compile(rf"\(\s*({_SHORT})\s*\)")  # "full name (SHORT)"
_BEFORE = re.compile(rf"\b({_SHORT})\s*\(([^()]{{3,80}})\)")  # "SHORT (full name)"
_REACH = 8  # words read before a "(SHORT)" definition
_CONTEXT = 240  # bound the search for those words even when definitions repeat
# A word naming the spelling itself ("label", "caption", "literal text").
_NOUN = (r"(?:label|name|filename|key|string|token|literal|spelling|symbol|value|identifier"
         r"|text|wording|caption|title|heading|tooltip|legend|code|placeholder|subtitle)")
# Words that link a label to its value; never part of the owner's description.
_LINKING = r"(?:to|is|are|as|was|be|becomes?|reads?|says?|shows?|displays?)"
_AUX = r"(?:(?:must|should|shall|will|can|to)\s+)"
_PART = r"[\w'./-]+"
_OWNER = rf"(?:\s+(?:for|of|in|on)\s+(?:(?!{_LINKING}\b){_PART}\s+){{0,3}}(?!{_LINKING}\b){_PART})"
_SETTER = (rf"\b(?:set|change|rename|update|switch|make|keep|edit|reset|use|retitle|leave"
           rf"|call)(?:s|ed|ing)?\s+(?:{_PART}\s+){{0,3}}?")
# The label, maybe qualified by its owner or a short description ("the name of the tab",
# "the title for this new panel", "the tab's caption"), then its value: right after the
# bare label word, after a colon or equals sign, or after a linking verb ("the label MFA",
# "label for the icon: MFA", "the name of the menu is API"). "to" and "as" also introduce
# a recipient ("hand the text to QA") or a class ("treat the text as PII"), so they link a
# value only after a verb that sets a label ("set the name of the tab to MFA").
_LABEL = re.compile(
    rf"\b{_NOUN}s?\s+$"
    rf"|\b{_NOUN}s?{_OWNER}?\s*[:=]\s*$"
    rf"|\b{_NOUN}s?{_OWNER}?\s+{_AUX}?(?:is|are|was|be|becomes?|reads?|says?|shows?"
    rf"|displays?)\s+$"
    rf"|{_SETTER}\b{_NOUN}s?{_OWNER}?\s+{_AUX}?(?:to|as)\s+$",
    re.IGNORECASE,
)
# A label word after its value, with its owner or a short description: "MFA as the label
# for the tab", "MFA as the name of the option", "API for the literal text". The label word
# heads its phrase ("the name lookup" and "the text messages" are other things).
_LABELED = re.compile(
    rf"^\s*(?:as|for)\s+(?:(?:the|a|an|its|their|this|that|each|every)\s+)?"
    rf"(?:(?!(?:for|of|on|in|to|as|and|or|at)\b)[\w-]+\s+){{0,2}}?{_NOUN}s?"
    r"(?=\s*(?:$|[.,;:!?)]|(?:for|of|on|in|at|to)\b))",
    re.IGNORECASE,
)
# A control or screen that displays the value: "the settings screen should show SSO".
# A page, view or form can also read data, so only a label-like control "reads" a value.
_DISPLAY = re.compile(
    r"\b(?:(?:button|menu|tab|badge|tooltip|field|label|option|caption|heading|dialog"
    rf"|banner)s?\s+{_AUX}?(?:display|show|say|read)s?"
    r"|(?:screen|page|window|panel|view|header|footer|toolbar|sidebar|modal|popup|card"
    rf"|column|form|notification|message|tile|chip|link)s?\s+{_AUX}?(?:display|show|say)s?)"
    r"\s*(?:[:=]\s*|\s+)$",
    re.IGNORECASE,
)
_WINDOW = 120  # characters read on either side of a spelling for its label
_NAMING = re.compile(
    r"\b(?:name|call|label|rename)\s+(?:the|a|an|this|that)\s+(?:[\w-]+\s+){1,3}$",
    re.IGNORECASE,
)


def words(text: str) -> tuple[str, ...]:
    """Lower-case words without spelling separators ("Multi-Factor" -> multi, factor)."""
    return tuple(w.lower() for w in _WORD.findall(text))


def _spells(short: str, run: Sequence[str]) -> bool:
    """One initial per word, function words optional; at least two content words."""
    letters = short.lower()
    reach = {0}
    content = 0
    for word in run:
        step = {at + 1 for at in reach if at < len(letters) and word.startswith(letters[at])}
        if word in _FUNCTION:
            reach |= step
        else:
            content += 1
            reach = step
        if not reach:
            return False
    return content >= 2 and len(letters) in reach


def definitions(text: str) -> dict[str, set[tuple[str, ...]]]:
    """Abbreviations ``text`` defines in place, with the words each stands for."""
    found: dict[str, set[tuple[str, ...]]] = {}
    for match in _AFTER.finditer(text):
        short = match.group(1)
        begin = max(0, match.start() - _CONTEXT)
        before = words(text[begin:match.start()])
        if begin and text[begin - 1].isalnum():
            before = before[1:]  # never use part of a word at the bound
        before = before[-_REACH:]
        for k in range(len(before) - 1, -1, -1):
            if before[k] not in _FUNCTION and _spells(short, before[k:]):
                found.setdefault(short, set()).add(before[k:])
                break
    for match in _BEFORE.finditer(text):
        short, inner = match.group(1), words(match.group(2))
        if _spells(short, inner):
            found.setdefault(short, set()).add(inner)
    return found


def _same(a: Sequence[str], b: Sequence[str]) -> bool:
    return tuple(a) == tuple(b) or "".join(a) == "".join(b)


def meanings(short: str, defined: Mapping[str, Iterable[tuple[str, ...]]] | None = None
             ) -> list[tuple[str, ...]]:
    """The phrases ``short`` may stand for: a local definition, else an established term."""
    local = list((defined or {}).get(short, ()))
    return local or [words(phrase) for phrase in TERMS.get(short, ())]


def stands_for(short: str, phrase: Sequence[str], defined: str = "") -> bool:
    """``short`` abbreviates the words ``phrase`` (lower-case, separators removed).

    ``defined`` is the cited text, whose own definitions come first.
    """
    run = tuple(w for part in phrase for w in words(part))
    if not run or not any(c.isalpha() for c in short):
        return False
    local = definitions(defined)
    if any(_same(run, meaning) for meaning in meanings(short, local)):
        return True
    return (short not in TERMS and short not in local
            and run[-1] in _BODIES and _spells(short, run))


def ambiguous(short: str, run: Sequence[str], cited: str, start: int) -> bool:
    """The proposed expansion fits the letters but the source does not establish it."""
    if not _spells(short, run):
        return False
    known = meanings(short, definitions(cited))
    return (len(known) != 1 or not _same(run, known[0])
            or _spelling(cited, start, start + len(short)))


def _spelling(source: str, start: int, end: int) -> bool:
    """The spelling itself is a name, a value, a quoted string or part of an identifier.

    Its label may be described by its owner or a short description and come before the
    value ("the name of the tab to MFA") or after it ("MFA as the label for the tab"), or a
    control may display it ("the settings screen should show SSO"). Read over a bounded
    window on each side; words outside the labelled value ("the MFA tab") stay prose.
    """
    before = source[max(0, start - _CONTEXT):start]
    after = source[end:end + 2]
    return (before.endswith((".", "=", "@", "'", '"', "`", "\u2018", "\u201c"))
            or before.rstrip().endswith("=")
            or after.startswith(("=", "@", "'", '"', "`", "\u2019", "\u201d"))
            or source[end:end + 8].lstrip().startswith("=")
            or (after.startswith(".") and after[1:].isalnum())
            or _LABEL.search(before[-_WINDOW:]) is not None
            or _LABELED.match(source[end:end + _WINDOW]) is not None
            or _DISPLAY.search(before[-_WINDOW:]) is not None
            or _NAMING.search(before) is not None)


def literal(text: str, start: int, end: int) -> bool:
    """``text[start:end]`` is spelling-sensitive (a label, key, identifier, quoted or exact
    text): an abbreviation there and its expansion are different strings, in either
    direction. The one rule every abbreviation path applies to both sides of an edit."""
    return _spelling(text, start, end)


def terms_in(run: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    """Established terms written out in ``run`` (lower-case words): ``(short, words)``."""
    joined = f" {' '.join(run)} "
    return [(short, words(phrase)) for short, phrases in TERMS.items() for phrase in phrases
            if f" {' '.join(words(phrase))} " in joined]


def says(short: str, text: str) -> bool:
    """``text`` writes the abbreviation ``short`` as a word of its own."""
    return bool(_short_at(short).search(text))


@lru_cache(maxsize=512)
def _pattern(phrase: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"(?<![\w/-])" + r"[\s/-]*".join(map(re.escape, phrase)) + r"(?![\w/-])",
                      re.IGNORECASE)


@lru_cache(maxsize=512)
def _short_at(short: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w/-]){re.escape(short)}(?![\w/-])")


_INITIALS = re.compile(rf"(?<![\w/-]){_SHORT}(?![\w/-])")
_NAME = re.compile(r"[A-Za-z]+(?: +[A-Za-z]+){1,7}")


def _reference(statement: str, quotes: Sequence[str],
               defined: Mapping[str, set[tuple[str, ...]]]) -> str | None:
    """Compare one shortened reference with the complete name in the same position.

    Only the reference may change here. A literal must retain both parts of its spelling.
    In prose, an inline definition can be named by either half. A name of a body must
    include its last word, even if a shorter, established term starts the name.
    """
    def candidates():
        for match in _INITIALS.finditer(statement):
            yield match, match[0]
        for short, phrases in defined.items():
            if len(phrases) == 1:
                for match in _pattern(next(iter(phrases))).finditer(statement):
                    yield match, short

    for match, short in candidates():
        start, stop = match.span()
        for quote in quotes:
            end = len(quote) - (len(statement) - stop)
            if not (stop - start < end - start <= _CONTEXT
                    and quote.startswith(statement[:start]) and quote.endswith(statement[stop:])):
                continue
            name = quote[start:end]
            if _NAME.fullmatch(name) and words(name)[-1] in _BODIES:
                if not stands_for(short, words(name), quote):
                    return None
                if any(not w[0].isupper() and w.lower() not in _FUNCTION for w in name.split()):
                    continue  # lower-case phrases still need the ordinary role checks
            elif short in defined and len(defined[short]) == 1:
                phrase = _pattern(next(iter(defined[short])))
                if name.endswith(f" ({short})"):
                    written = name.removesuffix(f" ({short})")
                elif name.startswith(f"{short} (") and name.endswith(")"):
                    written = name.removeprefix(f"{short} (").removesuffix(")")
                else:
                    continue
                if not phrase.fullmatch(written):
                    continue
            else:
                continue
            if _spelling(statement, start, stop) or _spelling(quote, start, end):
                return None
            return quote
    return statement


def canonical(statement: str, quotes: Sequence[str]) -> str | None:
    """``statement`` with each abbreviated term in the wording the quotes give it.

    "Keep MFA enabled" cited as "Keep multi-factor authentication enabled" reads "Keep
    multi-factor authentication enabled", and "the application programming interface"
    cited as "the API" reads "the API". A term is rewritten only when the statement uses one
    form, the quotes use only the other, in exactly one spelling, and the term is listed in
    :data:`TERMS` or defined by a quote. A quote that defines a term ("the release freeze
    window (RFW)") and then uses the short form uses only that form outside its definition.
    An unchanged sentence may shorten an inline definition or a full organisational
    name. Return None if that edit drops part of a name or changes a literal.
    """
    joined = "\n".join(quotes)
    if not statement or not joined or statement in quotes:
        return statement
    defined = definitions(joined)
    # A full quoted sentence always stands for itself. Across sources, choosing
    # one conflicting definition or one of two bodies could change the actor.
    if any(len(phrases) > 1 and says(short, statement) for short, phrases in defined.items()):
        # A multi-sentence quote may spell out two meanings in different
        # sentences. Preserve a verbatim unit for the normal support checks.
        return statement if any(statement in quote for quote in quotes) else None
    if len(set(quotes)) == 1 and (defined or _INITIALS.search(statement)):
        reference = _reference(statement, quotes, defined)
        if reference != statement:
            return reference
    out = statement
    for short in sorted({*TERMS, *defined}):
        phrases = meanings(short, defined)
        if not phrases:
            continue
        at_short = _short_at(short)
        mine_short = list(at_short.finditer(out))
        theirs_short = list(at_short.finditer(joined))
        if not mine_short and not theirs_short:
            continue
        long_mine = [m for p in phrases for m in _pattern(p).finditer(out)]
        long_cited = [m for p in phrases for m in _pattern(p).finditer(joined)]
        if any(_spelling(m.string, *m.span())
               for part in (mine_short, theirs_short, long_mine, long_cited) for m in part):
            continue
        long_theirs = {m.group(0) for m in long_cited}
        if mine_short and not long_mine and not theirs_short and len(long_theirs) == 1:
            cited = next(iter(long_theirs))
            out = at_short.sub(lambda m, c=cited: _cased(c, m.start() == 0), out)
        elif len(phrases) == 1 and long_mine and not mine_short and theirs_short and (
                not long_theirs or _defined_then_used(short, joined, len(long_cited))):
            pattern = [_pattern(p) for p in phrases]
            for pat in pattern:
                out = pat.sub(short, out)
    return out


def _defined_then_used(short: str, text: str, written_out: int) -> bool:
    """Each written-out form in ``text`` is a definition of ``short``, used again after."""
    defined = sum(m.group(1) == short for m in _AFTER.finditer(text)) + sum(
        m.group(1) == short and _spells(short, words(m.group(2)))
        for m in _BEFORE.finditer(text))
    return 0 < written_out <= defined < len(_short_at(short).findall(text))


def _cased(cited: str, initial: bool) -> str:
    """The cited words, capitalised only at the start of the statement."""
    if initial:
        return cited[:1].upper() + cited[1:]
    if cited[:1].isupper() and not cited[1:2].isupper() and cited[1:].lower() == cited[1:]:
        return cited[:1].lower() + cited[1:]
    return cited


__all__ = ["TERMS", "ambiguous", "canonical", "definitions", "meanings", "says", "stands_for",
           "terms_in", "words"]
