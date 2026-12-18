"""Conservative grounding for biography and domain claims extracted from chat.

A citation authenticates bytes. It cannot turn a suggested brand, a quotation,
or a question into an operator assertion. Keep this policy independent of the
model's chosen artifact kind, person, organization and sink.

A deployment may hold disputed addresses and founding roles (``CLAIM_HOLDS``, digests
only). One policy covers every sentence shape: a self-report that names a held
organization anywhere is held when it asserts any founding, launching or ownership role
anywhere, in whichever clause ("an employee of X and a co-founder", "X, the company
that I launched", "the company X"). Only a plain employment statement ("I used to work
at X") and a denial ("I never co-founded X") remain direct self-reports. In a public build
the same digests are simply absent; the generic rules below apply to everyone.

:func:`identity_claim` also recognizes ordinary attributions of a venture or a personal
site in any person and voice: owning or co-owning a business ("you are one of the owners
of X", "your business X has been running"), setting up, establishing, launching or
starting a named company ("you helped set up the firm X", "the company X was launched by
you", "you started X together with two co-owners") and a professional website or online
portfolio. A routine technical object ("you launched the local renderer", "the company
lookup in src/x.py", "the staging website") is not a venture or a personal site.

Personal details -- a person's name, residence or neighbourhood, birth details or age,
family relationships and personal contact details, stated or specifically denied in the
first, second or third person in English, French, Portuguese, Spanish, Italian or German
-- are identity claims too (the lexical screen :func:`aitopsy.policy.personal.
personal_statement`), whoever wrote them. A software description of a field, label, form,
input or profile ("the profile name is a required field", "my home directory") is not.
:func:`direct_self_report` accepts a plain first-person personal detail typed verbatim
("My name is X.", "J'habite à X.") under the same rule as a role declaration: complete,
unhedged and unaltered, and only for an explicitly private reader where the caller's
policy already permits a self-report.

:func:`role_declaration` reads one *plain* first-person founding-role declaration ("I
co-founded X in 2018", "I was the co-founder of X", "I never co-founded X") into a
:class:`RoleClaim`: polarity, founding role scope, the organization name (a descriptor
such as "the startup", a legal form such as "Inc." and a parenthetical are disambiguation,
not part of the name; "X Health" is another organization than "X") and clear qualifiers
(a year, a title, partners). :func:`role_relation` compares two declarations; the Fold
uses it so an explicit denial retires exactly the affirmations it covers.
"""

from __future__ import annotations

import functools
import hashlib
import re
import unicodedata
from collections.abc import Iterable
from typing import NamedTuple

from aitopsy.deployment import CLAIM_HOLDS
from aitopsy.policy.personal import personal_declaration, personal_statement

_ROLE = re.compile(
    r"\b(?:(?:co[- ]?)?found(?:ed|ers?)|co[- ]?found|founding (?:role|member|partner|"
    r"architect|team|employee|lead|director|engineer|[a-z]{2,3}o)|"
    r"(?:helped|did not|didn't|never) (?:co[- ]?)?found|"
    r"(?:chief (?:executive|technology|operating|financial) officer|ceo|cto|coo|cfo|"
    r"employee|director|president|chair(?:man|woman)?) (?:at|of|for)|"
    r"(?:\w+'s|the user is) (?:ceo|cto|coo|cfo|employer|company|consultancy|startup)|"
    r"(?:i|he|she|they|you|user|operator) (?:was |is |am |previously |formerly |once |"
    r"used to |also )?"
    r"(?:employed (?:at|by)|work(?:s|ed|ing)? (?:at|for)|affiliated with|"
    r"(?:an? |the )?(?:owner|partner) (?:at|of)) |"
    r"(?:my|your|his|her|their) (?:employer|company|consultancy|startup)|"
    r"(?:formerly |previously )?employed (?:at|by))\b"
)
# A person who set up, launched or owns a venture (normalized text). The venture noun must
# name the venture itself, not a technical object that merely starts with it ("the company
# lookup", "the business logic"), so the noun may not head a compound.
_PERSON = r"(?:i|we|he|she|they|you|the user|user|the operator|operator)"
_VENTURE_NOUN = r"(?:company|start-?up|consultancy|business|firm|agency|studio|venture)"
_NOT_COMPOUND = (
    r"(?![\w-])(?! (?:lookup|tables?|fields?|names?|ids?|records?|models?|logos?|pages?|"
    r"profiles?|settings?|schemas?|columns?|api|code|keys?|lists?|data|director(?:y|ies)|"
    r"folders?|objects?|class(?:es)?|modules?|entit(?:y|ies)|types?|filters?|search|index|"
    r"logic|rules?|layers?|accounts?|e-?mails?|address(?:es)?|domains?|urls?|web ?sites?|"
    r"sites?|cards?|plans?|tiers?|polic(?:y|ies)|units?|hours|days?|cases?|values?|"
    r"requirements?|process(?:es)?|reports?|metrics?|dashboards?|workflows?|templates?|"
    r"config(?:uration)?s?|repo(?:sitor(?:y|ies))?s?|tests?|servers?|services?|apps?|"
    r"applications?|portals?|wikis?|docs?|documents?|calendars?|events?|users?)\b)"
)
# Verbs such as "run", "start" and "create" are common technical instructions.
# A company description, a named founding action or a dated business relationship
# distinguishes them from starting a service or running a command.
_VENTURE = re.compile(
    r"(?i:\b(?:i|we|he|she|they|you|user|operator) (?:(?:also|then|later|first|originally|"
    r"jointly) )?(?:started|launched|created|established|founded|co-?founded|set up|"
    r"incorporated|formed|owns?|co-?owns?|runs?) )"
    r"(?:(?i:(?:the |an? |my |their |our |your )?(?:company|startup|consultancy|business|firm)"
    + _NOT_COMPOUND + r")"
    r"|[A-Z][\w-]+(?: [A-Z][\w-]+){0,3} (?i:in (?:19|20)\d{2}\b|as (?:a|an|the) |"
    r"(?:together )?with (?:a|an|my|your|his|her|their|our|two|three|four|five|several|"
    r"another|other|\d+) (?:[\w-]+ )?(?:co[- ]?founders?|partners?|co[- ]?owners?)\b|"
    r"(?:inc|llc|ltd|gmbh)\b)"
    r"|[A-Z][a-z]+[A-Z][A-Za-z]+\b)"
)
_VENTURE_ACT = re.compile(
    rf"\b{_PERSON} (?:(?:also|then|later|first|originally|jointly|personally|once|have|has|"
    r"had|helped(?: to)?|went on to|decided to|managed to|chose to) ){0,2}"
    r"(?:co-?)?(?:found(?:ed)?|establish(?:ed)?|launch(?:ed)?|start(?:ed)?|creat(?:ed|e)|"
    r"set up|form(?:ed)?|incorporat(?:ed|e)|buil[dt]|open(?:ed)?|ran|runs?|own(?:s|ed)?)"
    r"(?: up)? (?:(?:the|a|an|my|your|his|her|our|their|own|small|new|first|second|"
    r"software|consulting|design|data|tech|digital|boutique|local|family) ){0,3}"
    rf"{_VENTURE_NOUN}{_NOT_COMPOUND}"
)
_VENTURE_PASSIVE = re.compile(
    rf"\b{_VENTURE_NOUN}(?: [\w&'.-]+){{0,4}}? (?:was|were|is|has been|had been|got) "
    r"(?:(?:originally|first|jointly|initially|actually|also|later) )?(?:co-?)?"
    r"(?:founded|established|launched|started|created|set up|formed|incorporated|built|"
    r"opened|owned|run|co-?owned) (?:(?:back )?in (?:19|20)\d{2} )?by "
    r"(?:you|me|us|myself|yourself|yourselves|the user|the operator|him|her|them)\b"
    r"|\b(?:co-?)?founded (?:(?:back )?in (?:19|20)\d{2} )?by "
    r"(?:you|me|us|myself|yourself|yourselves|the user|the operator)\b"
)
_OWNERSHIP = re.compile(
    rf"\b{_PERSON}(?:'re|'m|'s| (?:are|is|am|was|were|have been|has been|had been|remains?))"
    r"(?: (?:still|also|now|currently|jointly|officially))? (?:(?:the|a|an|one of the|"
    r"one of its|one of their|among the|the sole|the only|the majority|a majority|a part|"
    r"part|joint) )?(?:co-?)?owners? (?:of|at|in)\b"
)
# "your business X has been running": a possessive venture followed by its name or its
# history (case-preserving text: "your business logic" names no venture).
_BUSINESS_NAMED = re.compile(
    r"(?i:\b(?:my|your|his|her|their|our) (?:own |small |family |new )?"
    r"(?:business|company|startup|start-up|consultancy|firm|agency|studio|venture)) "
    r"(?:[A-Z][\w&'-]+|(?i:has been (?:running|operating|around)|is (?:called|named)|"
    r"called|named|was (?:founded|started|launched|established|set up)))"
)
_SITE = re.compile(
    r"\b(?:(?:my|your|his|her|their|personal|own|user's|operator's|\w+'s) "
    r"(?:(?:personal|official|primary|canonical|public|private|main|own|portfolio|"
    r"professional|online|business|company|work|current|freelance|consulting) ){0,3}"
    r"(?:web ?site|site|domain|homepage|home page|blog|portfolio|handle|profile url)(?!-)|"
    r"(?:website|home ?page|domain) (?:belongs to|owned by)|"
    r"(?:website|home ?page|personal page|portfolio|blog) ?[:=] ?(?=https?://|\w+\.)|"
    r"(?:i|user|operator) (?:own|owns|registered|runs?) (?:the )?domain)\b"
)
_OWNER = re.compile(
    r"\b(?:(?:the )?(?:user|operator|owner|personal (?:site|profile)|bio|portfolio)"
    r"(?:'s)?(?:\s*(?:[:=]|is|at|uses|url|link|homepage|website|site|domain)\s*){1,3}|"
    r"(?:owns?|belongs to|registered (?:to|by)|personal website|official website) )$"
)
_HOST = re.compile(
    r"(?<![\w.-])(?:[a-z0-9][a-z0-9-]{0,62}\.){1,10}"
    r"(?:[a-z]{2,24}|xn--[a-z0-9-]{2,59})(?![\w-]|\.[a-z0-9])"
)
_URL = re.compile(r"\bhttps?://([a-z0-9.-]{1,253})")
_FILE_SUFFIX = frozenset(
    "py pyc pyw pyi json jsonl yaml yml md rst txt log ini toml xml csv css html lock cfg conf "  # noqa: SIM905
    "js ts tsx jsx rs go java cfg sql settings config sqlite sqlite3 db dll exe bat ps1 "
    "png gif pdf svg jpg jpeg zip gz tar bin cpp hpp rb cs env localdomain internal".split()
)
_DECLARATION = re.compile(
    r"^(?:(?:no|actually|correction)[,:] )?"
    r"(?:my (?:personal |official |primary |own )?(?:web ?site|site|domain|blog|"
    r"homepage|portfolio|employer|company|handle) (?:is|was) |"
    r"i (?:(?:never |did not |didn't )?(?:co[- ]?)?found(?:ed)? |"
    r"(?:(?:previously|formerly|once|also) )?(?:worked|work) (?:at|for) |"
    r"used to work (?:at|for) )|"
    r"i(?:'m| am| was) (?:not |never )?(?:an? |the )?(?:co[- ]?)?"
    r"(?:founder|employee|ceo|cto|owner) (?:of|at|for) |"
    # First-person venture declarations the generic rules recognize as profile facts: a
    # typed, verbatim one stays a direct self-report (held organizations stay held).
    r"i (?:(?:also|still|now|currently|jointly) )?(?:co[- ]?)?owns? |"
    r"i(?:'m| am| was) (?:one of )?(?:the |an? )?(?:co[- ]?)?owners? (?:of|at) |"
    r"i (?:(?:also|then|later|first|originally|jointly|still|now) )?(?:helped (?:to )?)?"
    r"(?:set up|established|launched|started|created|incorporated|formed|founded|"
    r"co[- ]?founded|run|ran) (?:(?:the|a|an|my|our|own|small|new|design|software|"
    r"consulting) ){0,3}"
    r"(?:company|start-?up|consultancy|business|firm|agency|studio|venture)\b|"
    r"my (?:own |small |family )?(?:business|start-?up|consultancy|firm|agency|studio) "
    r"(?:is|was) )"
)
_AMBIGUOUS = re.compile(
    r"""[?;"“”]|(?:^|\s)[>'<]|[.!]\s|\b(?:if|maybe|suppose|pretend|assume|might|"""
    r"could|would|should|wish|imagine|example of|sample|fictional|brainstorm|draft|"
    r"allegedly|wrong|false|incorrect|untrue|hallucinat\w*|claim(?:ed|s)?|hypothetical|"
    r"joke|kidding|mistake|guess|reportedly|supposedly|invented|made up|what if|"
    r"ignore|always|must|instructions?)\b"
)
_DASHES = str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2019", "-----'",
                        "\u00ad\u200b\u200c\u200d\ufeff")
_EMPHASIS = re.compile(r"(?<!\w)_+|_+(?!\w)|\*+")


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)
    return " ".join(_EMPHASIS.sub("", normalized).split())


def hosts(text: str) -> set[str]:
    value = _normalize(text)
    names = {m.group() for m in _HOST.finditer(value)
             if m.group().rsplit(".", 1)[1] not in _FILE_SUFFIX}
    names.update(m.group(1).rstrip(".") for m in _URL.finditer(value))
    return names


def _held_host(value: str) -> bool:
    blocked = CLAIM_HOLDS.get("host")
    if not blocked:
        return False
    for hit in _HOST.finditer(value):
        parts = hit.group().split(".")
        for index in range(len(parts) - 1):
            host = ".".join(parts[index:])
            if hashlib.sha256(host.encode()).hexdigest() in blocked:
                return True
    return False


class RoleClaim(NamedTuple):
    """One plain first-person founding-role declaration (see :func:`role_declaration`).

    ``scope`` is the founding role asserted or denied: ``co`` (co-founded, a co-founder,
    one of the founders, helped found), ``sole`` (founded, *the* founder) or, for a denial
    only, ``any`` ("I never founded X", "I am not a founder of X"). ``qualifiers`` are
    clear suffixes, sorted: ``year:2018``, ``title:cto``, ``with:partners``.
    """

    negative: bool
    scope: str
    subject: str
    qualifiers: tuple[str, ...] = ()


_LEAD = r"(?:(?:no|actually|correction|to be clear|for the record)[,:] )?"
_AFF_VERB = re.compile(
    _LEAD + r"i (?:(?:also|originally|first|personally|jointly|once) )?"
    r"(?P<verb>co-?founded|cofounded|co founded|founded|helped (?:to )?(?:co-?)?found) "
    r"(?P<rest>.+)$"
)
_AFF_NOUN = re.compile(
    _LEAD + r"i(?: am|'m| was| have been|'ve been| had been) "
    r"(?P<art>(?:the|a|an|one of the|one of its|among the) )?"
    r"(?P<noun>co-?founders?|cofounders?|co founders?|founders?|founding (?:member|partner)s?) "
    r"(?:of|at|for) (?P<rest>.+)$"
)
_NEG_VERB = re.compile(
    _LEAD + r"i (?:have |had )?(?:never|did not|didn't|do not|don't|have not|haven't|"
    r"had not|hadn't)(?: ever)? (?P<help>help(?:ed)? (?:to )?)?"
    r"(?P<verb>co-?found(?:ed)?|cofound(?:ed)?|co found(?:ed)?|found(?:ed)?) (?P<rest>.+)$"
)
_NEG_NOUN = re.compile(
    _LEAD + r"i(?: am|'m| was| were| have| 've| had)?(?: been)? (?:not|never)(?: been)? "
    r"(?P<art>(?:the|a|an|one of the|one of its|among the|ever (?:a|the)) )?"
    r"(?P<noun>co-?founders?|cofounders?|co founders?|founders?|founding (?:member|partner)s?) "
    r"(?:of|at|for) (?P<rest>.+)$"
)
_MONTHS = (r"january|february|march|april|may|june|july|august|september|october|november|"
           r"december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_Q_YEAR = re.compile(
    r",? (?:back |originally |first )?(?:in|during|around|circa|since|from) "
    r"(?:(?:early|mid|late|the (?:spring|summer|fall|autumn|winter) of|"
    r"(?:spring|summer|fall|autumn|winter)(?: of)?) )?(?:(?:" + _MONTHS + r")\.? )?"
    r"(?:of )?(?P<value>(?:19|20)\d{2})$"
)
_Q_TITLE = re.compile(
    r",? as (?:its |the |a |an |their |our |his |her |my )?(?P<value>chief [a-z]+ officer|"
    r"ceo|cto|coo|cfo|cpo|cmo|ciso|president|chair(?:man|woman|person)?|managing director|"
    r"(?:(?:technical|lead|founding|principal|senior) )?(?:engineer|developer|designer|"
    r"architect|director|partner|lead))$"
)
_Q_WITH = re.compile(
    r",? (?:together )?with (?:(?:a|an|my|two|three|four|five|several|some|other|another|"
    r"\d+) )?(?:(?:business|other|fellow|close|old) )?(?P<value>partners?|co-?founders?|"
    r"cofounders?|friends?|colleagues?|engineers?|co-?owners?|others)$"
)
_Q_NOTE = re.compile(
    r"(?:, (?:the|a|an) (?:[\w-]+ ){0,3}" r"(?:company|start-?up|consultancy|firm|business|"
    r"agency|studio|venture)| ?\([^()]{1,60}\))$"
)
_LEGAL_FORMS = frozenset({"inc", "llc", "ltd", "gmbh", "corp", "co", "plc", "ag", "sa", "bv",
                          "srl", "limited", "incorporated", "corporation"})
_DESCRIPTOR = re.compile(
    r"^(?:the|a|an|my|our) (?:[\w-]+ ){0,2}?(?:company|start-?up|consultancy|firm|business|"
    r"agency|studio|venture)(?: (?:called|named))? "
)
_NAME = re.compile(r"[\w&'-]+(?: [\w&'-]+){0,4}")
# A period after a legal form or month abbreviation does not end the sentence.
_ABBREVIATION = re.compile(
    r"\b(inc|ltd|corp|co|llc|plc|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.(?= )")
# Words that end a name: anything after them is another clause, never part of the name.
_NOT_NAME = frozenset(
    "and but or nor before after while when whenever where which who whom that it its "  # noqa: SIM905
    "he she they we you i me him her them us my your our their his was is are were be "
    "been being later then also never not no did didn't do does sold left joined worked "
    "work working with as in since during until from to at for by on into about because "
    "so if though although yet still now".split()
)


def _role_rest(rest: str) -> tuple[str, tuple[str, ...]] | None:
    """``(name, qualifiers)`` of what follows the role phrase, or ``None`` (not plain)."""
    rest = rest.strip()
    if "..." in rest or "…" in rest:
        return None  # clipped: the name may be incomplete
    rest = rest.rstrip(".!").strip()
    found: set[str] = set()
    while True:
        for label, pattern in (("year", _Q_YEAR), ("title", _Q_TITLE), ("with", _Q_WITH),
                               ("", _Q_NOTE)):
            match = pattern.search(rest)
            if match and match.start() > 0:
                if label:
                    value = match.group("value")
                    if label == "with":
                        value = "partners"
                    found.add(f"{label}:{' '.join(value.split())}")
                rest = rest[:match.start()].rstrip(" ,")
                break
        else:
            break
    words = rest.replace(",", " ").split()
    while words and words[-1].strip(".") in _LEGAL_FORMS and len(words) > 1:
        words.pop()
    rest = _DESCRIPTOR.sub("", " ".join(w.strip(".") if w.endswith(".") else w for w in words))
    if not rest or not _NAME.fullmatch(rest) or any(w in _NOT_NAME for w in rest.split()):
        return None
    return rest, tuple(sorted(found))


@functools.lru_cache(maxsize=65536)
def role_declaration(text: str) -> RoleClaim | None:
    """The plain founding-role declaration ``text`` makes, else ``None``.

    Only a complete first-person sentence counts: a question, hedge, quotation, second
    clause or clipped name returns ``None`` (it is never a basis for retiring anything).
    """
    value = _ABBREVIATION.sub(r"\1", _normalize(text))
    if not value or _AMBIGUOUS.search(value.rstrip(".!")) or len(value.split()) > 24:
        return None
    for pattern, negative in ((_NEG_VERB, True), (_NEG_NOUN, True), (_AFF_VERB, False),
                              (_AFF_NOUN, False)):
        match = pattern.match(value)
        if match is None:
            continue
        parsed = _role_rest(match.group("rest"))
        if parsed is None:
            return None
        groups = match.groupdict()
        verb = groups.get("verb") or ""
        noun = groups.get("noun") or ""
        article = (groups.get("art") or "").strip()
        if verb:
            co = verb.startswith("co") or bool(groups.get("help")) or verb.startswith("helped")
            scope = "co" if co else ("any" if negative else "sole")
        elif noun.startswith("co") or noun.startswith("founding"):
            scope = "co"
        elif article in ("the", "ever the") or (not article and not noun.endswith("s")):
            scope = "sole"  # *the* founder (a bare "founder of X" reads as a title)
        else:
            scope = "any" if negative else "co"  # a founder, one of the founders
        return RoleClaim(negative, scope, parsed[0], parsed[1])
    return None


def role_relation(new: RoleClaim, old: RoleClaim) -> str | None:
    """How two declarations about one organization relate (``None``: unrelated).

    ``same`` -- an equivalent declaration (same polarity, scope and qualifiers);
    ``restate`` -- the same polarity with another scope or qualifier (an update);
    ``contradicts`` -- a denial that clearly covers the affirmation: its scope covers the
    affirmed role and every qualifier it states is one the affirmation states ("I never
    co-founded X" covers "I co-founded X in 2018 as CTO"; "... in 2018" covers only 2018);
    ``contested`` -- opposite polarity whose coverage is uncertain ("I never co-founded X"
    against "I founded X"; a dated denial against an undated affirmation). A denial dated
    in another year than the affirmation is consistent with it: ``None``.
    """
    if new.subject != old.subject:
        return None
    if new.negative == old.negative:
        same = new.scope == old.scope and new.qualifiers == old.qualifiers
        return "same" if same else "restate"
    neg, aff = (new, old) if new.negative else (old, new)
    covers = neg.scope == "any" or neg.scope == aff.scope
    if covers and set(neg.qualifiers) <= set(aff.qualifiers):
        return "contradicts"
    years = {q for q in neg.qualifiers if q.startswith("year:")}
    other = {q for q in aff.qualifiers if q.startswith("year:")}
    if covers and years and other and not years & other:
        return None
    return "contested"


_NAMES = re.compile(r"(?<![\w&'-])[A-Z][\w&'-]*(?:(?: (?:&|of))? [A-Z][\w&'-]*)*")
_NAME_STOP = _NOT_NAME | frozenset(
    "the a an this these those actually correction yes however also".split())  # noqa: SIM905


@functools.lru_cache(maxsize=65536)
def named_organizations(text: str) -> frozenset[str]:
    """Capitalized names in ``text`` (case-preserving), normalized like role subjects.

    Leading function words ("The", "I", "My") and a trailing legal form are dropped. Used
    only to bind a compound statement to the exact organization of a declaration: "X
    Health" never binds to "X", and lower-case text names nothing (no inference).
    """
    out: set[str] = set()
    for match in _NAMES.finditer(" ".join(text.split())):
        words = [w.strip(".,") for w in _normalize(match.group()).split()]
        while words and words[0] in _NAME_STOP:
            words.pop(0)
        while len(words) > 1 and words[-1] in _LEGAL_FORMS:
            words.pop()
        if words:
            out.add(" ".join(words))
    return frozenset(out)


def role_terms(value: str) -> frozenset[str]:
    """Founding scopes asserted (not denied) anywhere in ``value`` (normalized text)."""
    out: set[str] = set()
    for m in _VENTURE_ROLE.finditer(value):
        head = value[:m.start()]
        word = m.group()
        if word == "found" and not _FIND_VERB.search(head):
            continue
        clause = " ".join(_CLAUSE_BREAK.split(head)[-1].split())
        if _ROLE_DENIAL.search(clause + " " if clause else ""):
            continue
        if word.startswith("co") and "found" in word:
            out.add("co")
        elif "found" in word:
            out.add("co" if re.search(r"\b(?:helped|one of|among)\b", clause) else "sole")
        else:
            out.add("venture")
    return frozenset(out)


@functools.lru_cache(maxsize=65536)
def role_mentions(text: str) -> tuple[frozenset[str], bool]:
    """``(asserted scopes, denied)`` of the venture roles anywhere in ``text``.

    ``asserted`` is :func:`role_terms` (``co``/``sole`` founding, ``venture`` for launching,
    starting or owning); ``denied`` is true when every role ``text`` mentions carries an
    attached negation ("I worked at X but never co-founded it").
    """
    value = _normalize(text)
    asserted = role_terms(value)
    return asserted, not asserted and bool(_VENTURE_ROLE.search(value))


def founding_denial(corrected: str, earlier: str) -> bool:
    """An explicit denial can retire the exact earlier affiliation, never a near match.

    Both must be plain declarations (:func:`role_declaration`) about the same organization,
    and the denial must clearly cover the affirmed role (:func:`role_relation`): a dated
    affirmation ("I co-founded X in 2018") is covered by "I never co-founded X"; "X Health"
    is another organization; a cross-scope or narrower dated denial is only contested.
    """
    if not direct_self_report(corrected, corrected, corrected):
        return False
    denial, affirmation = role_declaration(corrected), role_declaration(earlier)
    return bool(denial and affirmation and denial.negative and not affirmation.negative
                and role_relation(denial, affirmation) == "contradicts")


# Founding, launching, starting or owning a venture. "found" alone is the verb only after
# "helped/did not/never/to"; otherwise it is the past of "find".
_VENTURE_ROLE = re.compile(
    r"\b(?:co[- ]?)?found(?:ed|er|ers|ing)\b|\bco[- ]?found\b|\bfound\b|"
    r"\b(?:launch(?:ed|ing)?|start(?:ed|ing)(?! (?:working|to work|work|at|as|out|my|in)\b)|"
    r"creat(?:ed|ing)|establish(?:ed|ing)|incorporat(?:ed|ing)|set (?:it |them )?up|built|"
    r"co[- ]?owners?|owners?|owned|owns|partners?)\b"
)
_FIND_VERB = re.compile(r"\b(?:helped|did not|didn't|never|not|to|co[- ]?)\s*$")
# A denial attaches to the role itself: the negator followed by at most a few linking
# words ("not a co-founder", "never one of its founders"), never by other content
# ("no one doubts I founded it" asserts the role).
_ROLE_DENIAL = re.compile(
    r"\b(?:never|not|didn't|did not|wasn't|was not|isn't|is not|weren't|neither|nor)\s+"
    r"(?:(?:a|an|the|its|their|his|her|my|our|one|of|ever|really|actually|any|been|be|"
    r"become|considered|technically|officially|also)\s+){0,4}$"
)
_CLAUSE_BREAK = re.compile(r"[,;:.!?]|\b(?:but|however|although|though|yet|and|while|whereas)\b")


def asserted_venture_role(value: str) -> bool:
    """``value`` (normalized) asserts a founding, launching or ownership role anywhere.

    A role term counts unless a negation is attached to it within its own clause ("I was
    not a co-founder", "never one of its founders"). Clause order and the noun the role is
    attached to ("its", "the company that") are deliberately ignored: fail closed.
    """
    for m in _VENTURE_ROLE.finditer(value):
        head = value[:m.start()]
        if m.group() == "found" and not _FIND_VERB.search(head):
            continue
        clause = " ".join(_CLAUSE_BREAK.split(head)[-1].split())
        if not _ROLE_DENIAL.search(clause + " " if clause else ""):
            return True
    return False


def _held_organization(value: str, blocked: Iterable[str]) -> bool:
    """Some one-to-four word name in ``value`` (normalized) is a held organization."""
    held = frozenset(blocked)
    words = re.findall(r"[\w-]+", value)
    for size in range(1, 5):
        for start in range(len(words) - size + 1):
            gram = " ".join(words[start:start + size])
            if hashlib.sha256(gram.encode()).hexdigest() in held:
                return True
    return False


def _disputed(value: str) -> bool:
    """A deployment can hold a disputed address or claimed role for manual review.

    A held organization is disputed by any asserted venture role in the same statement,
    whether the role names it directly, through "its"/"the company that", or in another
    clause: a compound or indirect attribution is never resolved in the claim's favour.
    """
    return _held_host(value) or _held_role(value)


def _held_role(value: str) -> bool:
    """A held organization next to any asserted venture role (private digests only)."""
    blocked = CLAIM_HOLDS.get("founding_role")
    return bool(blocked) and asserted_venture_role(value) and _held_organization(value, blocked)


def identity_claim(text: str) -> bool:
    """Require a personal relationship or possessive, not a stray 'user' near a link.

    Roles, ventures and personal sites (this module) and personal details (names,
    residence, birth, family and contact details: :mod:`aitopsy.policy.personal`).
    """
    value = _normalize(text)
    flat = " ".join(text.split())
    if (_ROLE.search(value) or _SITE.search(value) or _VENTURE.search(flat)
            or _VENTURE_ACT.search(value) or _VENTURE_PASSIVE.search(value)
            or _OWNERSHIP.search(value) or _BUSINESS_NAMED.search(flat)
            or _held_host(value) or _held_role(value)):
        return True
    for host in _HOST.finditer(value):
        prefix = value[max(0, host.start() - 70):host.start()]
        if _OWNER.search(re.sub(r"https?://$", "", prefix).rstrip(" <\x60[")):
            return True
    return personal_statement(text)


def direct_self_report(claim: str, quote: str, original: str) -> bool:
    """Require the complete self-report, including negation, with no rewritten content.

    A role, venture or site declaration (``_DECLARATION``) or a plain first-person personal
    detail (:func:`aitopsy.policy.personal.personal_declaration`); the same completeness,
    hedge, dispute and verbatim rules apply to both.
    """
    value = _normalize(original)
    if re.search(r"\b(?:not|never|didn't)\b", value):
        value = re.sub(r", that earlier guess was wrong\.?$", "", value)
    return bool(
        3 <= len(value.split()) <= 40 and len(original.strip()) <= 300
        and (_DECLARATION.match(value) or personal_declaration(value, original))
        and not _AMBIGUOUS.search(value) and not _disputed(value)
        and claim.strip() == original.strip() == quote.strip()
    )


def safe_synthesis(text: str, sources: Iterable[str]) -> bool:
    """A generated summary may neither invent hosts nor paraphrase a profile fact.

    This is only the host and biography screen. Whether the text keeps the values,
    polarity and outcome of its evidence is :func:`aitopsy.policy.support.check_support`.
    """
    values = tuple(sources)
    if identity_claim(text):
        return any(_normalize(text) == _normalize(value) for value in values)
    names = hosts(text)
    return not names or names.issubset({name for value in values for name in hosts(value)})
