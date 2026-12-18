"""Scope, mood, denial and outcome-clause readers for the claim-support check.

:mod:`aitopsy.policy.support_lex` reads values, polarity and word order. This module reads
what limits, frames or attributes a statement, so :mod:`aitopsy.policy.support` can tell
when a paraphrase keeps nearly every word but drops what made it true:

* :func:`qualifiers` -- limitations on a rule and their opposites: exclusivity ("only",
  "Linux-only", "solely"), a partial frequency or degree ("sometimes", "usually",
  "partially"), universality ("always", "every time", "fully") and a temporary or
  permanent duration ("temporarily", "for now", "until"; "permanently", "from now on"),
  also in their common French, Spanish, Portuguese, German and Italian forms
  ("seulement", "a veces", "temporariamente", "nur", "per sempre"). A minimizer ("only 3
  failed") and "not only" limit nothing; "not always" is partial;
* :func:`scope_clauses` -- the coordinated clauses a qualifier limits, so a qualifier is
  compared only with the part of another statement that restates its own clause;
* :func:`history_clauses` -- a clause that says an action stopped ("no longer", "not ...
  anymore") or that it never happened ("never", "not ever"), so neither is restated as
  the other;
* :func:`modality` and :func:`prescribes` -- a reported observation ("we observed",
  "measured") versus a requirement ("must", "require", "need"), an expectation
  ("expect") or an instruction;
* :func:`chronological_aside` -- a "when"/"while" clause that only dates a past event
  ("when I pushed the tag"), as opposed to one that limits a rule or a generic statement
  ("when exporting to a remote server");
* :func:`denied_regions` and :func:`introduces_denial` -- text its own sentence frames as
  a mistake ("It is a mistake to say: X", "the README wrongly states X", "X, which is
  outdated", Markdown strikethrough) and a sentence that introduces the next one as a
  mistake ("It is wrong to write the following:"). A correction that only denies what
  came before ("No, that is wrong: use 6432") frames nothing after it;
* :func:`outcome_clauses` -- each reported outcome with the subject it belongs to, so an
  outcome of one subject is never read as the outcome of another.

Everything is a pure function of one analysed sentence, linear in its length and
memoized. Like the rest of the support policy these are surface readings: they recognise
recurring forms and, on real ambiguity, prefer refusing support to inventing it.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_lex as lex

# -- qualifiers --------------------------------------------------------------------------
# English qualifiers and their common French, Spanish, Portuguese, German and Italian
# forms. Each language is read with its own words: no translation or synonym list decides
# whether two statements agree, only the class of the qualifier each one uses.
_QUALIFIER_RE = re.compile(
    r"(?<![\w-])(?:"
    r"(?P<only>only|solely|exclusively|seulement|uniquement|exclusivement|solo|sólo|"
    r"solamente|únicamente|exclusivamente|apenas|somente|só|unicamente|soltanto|"
    r"esclusivamente|nur|ausschließlich|ausschliesslich|lediglich)"
    r"|(?P<partial>sometimes|occasionally|intermittently|sporadically|periodically|rarely|"
    r"seldom|often|usually|frequently|typically|generally|normally|mostly|partially|partly|"
    r"at times|now and then|from time to time|on occasion|every so often|in some cases|"
    r"in most cases|in rare cases|some of the time|most of the time|"
    r"parfois|quelquefois|souvent|généralement|habituellement|rarement|partiellement|"
    r"en partie|de temps en temps|a veces|algunas veces|a menudo|generalmente|normalmente|"
    r"habitualmente|raramente|parcialmente|en parte|às vezes|por vezes|frequentemente|"
    r"geralmente|em parte|manchmal|gelegentlich|häufig|meistens|normalerweise|selten|"
    r"teilweise|talvolta|a volte|spesso|di solito|solitamente|parzialmente|in parte)"
    r"|(?P<always>always|invariably|consistently|constantly|reliably|every time|each time|"
    r"at all times|in all cases|in every case|without exception|all the time|"
    r"toujours|systématiquement|à chaque fois|siempre|cada vez|sempre|toda vez|immer|"
    r"stets|jedes mal|ogni volta)"
    r"|(?P<full>fully|entirely|completely|wholly|entièrement|complètement|totalement|"
    r"completamente|totalmente|enteramente|inteiramente|vollständig|komplett|interamente)"
    r"|(?P<temporary>temporarily|short[- ]term|provisionally|as a stopgap|temporairement|"
    r"provisoirement|temporalmente|provisionalmente|temporariamente|provisoriamente|"
    r"vorübergehend|vorläufig|zeitweise|temporaneamente|provvisoriamente)"
    r"|(?P<current>for now|for the time being|for the moment|in the meantime|"
    r"pour l'instant|pour le moment|en attendant|por ahora|de momento|por el momento|"
    r"por agora|por enquanto|por ora|vorerst|fürs erste|einstweilen|per ora|"
    r"per il momento)"
    r"|(?P<bound>until|till|jusqu'à|jusqu'au|hasta|até|bis|finché)"
    r"|(?P<temporary_adj>temporary|interim|provisional|stopgap|temporaire|provisoire|"
    r"temporário|temporária|provisório|provisória|temporär|temporaneo|temporanea|"
    r"provvisorio|provvisoria)"
    r"|(?P<permanent>permanently|forever|for good|indefinitely|from now on|going forward|"
    r"once and for all|définitivement|en permanence|pour toujours|désormais|"
    r"à partir de maintenant|permanentemente|para siempre|definitivamente|"
    r"de ahora en adelante|para sempre|de agora em diante|doravante|dauerhaft|endgültig|"
    r"für immer|ab sofort|fortan|per sempre|d'ora in poi)"
    r"|(?P<permanent_adj>permanent|permanente|définitif|définitive|definitivo|definitiva)"
    r")(?![\w-])"
    r"|(?<=[a-z0-9])(?P<suffix>-only)(?![\w-])",
)  # matched on lex.fold(text): lower case, same offsets, no costly IGNORECASE
# (class, may it be dropped by a faithful restatement?)
_QUALIFIER_CLASS = {
    "only": ("only", False), "suffix": ("only", False), "partial": ("partial", False),
    "always": ("always", True), "full": ("full", True), "temporary": ("temporary", False),
    # "until X" is compared as a condition (its bound may be restated as content);
    # "a temporary file" names a kind of file and a trailing "for now" often only means
    # "currently": all of them still oppose "permanently" and "from now on".
    "bound": ("temporary", True), "temporary_adj": ("temporary", True),
    "current": ("temporary", True),
    "permanent": ("permanent", True), "permanent_adj": ("permanent", True),
}
# A qualifier is reversed when a restatement uses one of these instead.
OPPOSED: dict[str, frozenset[str]] = {
    "only": frozenset({"always"}),
    "partial": frozenset({"always", "full"}),
    "always": frozenset({"only", "partial", "temporary"}),
    "full": frozenset({"partial"}),
    "temporary": frozenset({"permanent", "always"}),
    "permanent": frozenset({"temporary"}),
}
_MINIMIZED = re.compile(
    r"\s+(?:just\b|\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"a few|a couple|a handful|a single|a dozen|once|twice|half)\b)", re.I)
# "not only", "if only", "not always" (and "non seulement", "nicht nur", "não sempre").
_NOT_BEFORE = re.compile(r"(?i)(?:\bnot|n't|\bif|\bnon|\bpas|\bnão|\bnao|\bnem|\bno|\bnicht|"
                         r"\bsi)\s+$")


class Qualifier(NamedTuple):
    cls: str
    start: int
    end: int
    limiting: bool  # dropping it from a restatement changes the rule


@lru_cache(maxsize=4096)
def qualifiers(sent: lex.Sentence) -> tuple[Qualifier, ...]:
    """Limitations and their opposites in ``sent`` (offsets into ``sent.text``)."""
    text = sent.text
    out: list[Qualifier] = []
    for m in _QUALIFIER_RE.finditer(lex.fold(text)):
        group = m.lastgroup or ""
        cls, droppable = _QUALIFIER_CLASS[group]
        before = text[max(0, m.start() - 6):m.start()]
        if cls == "only" and group == "only" and (
                _NOT_BEFORE.search(before) or _MINIMIZED.match(text, m.end())):
            continue  # "not only", "if only", "only 3 failed", "only just"
        if cls == "always" and _NOT_BEFORE.search(before):
            cls, droppable = "partial", False  # "not always"
        out.append(Qualifier(cls, m.start(), m.end(), not droppable))
    return tuple(out)


_SCOPE_CUT = re.compile(
    r";\s*|,\s+(?=(?:and|but|or|while|whereas|yet|so|then|although|though|however)\b)"
    r"|\s+(?=(?:but|whereas|although|though)\s)",
    re.I,
)
_LEAD_CONJ = re.compile(
    r"(?i)[\s,;]*(?:(?:and|but|or|while|whereas|yet|so|then|although|though|however)\b[\s,]*)?")


class ScopeClause(NamedTuple):
    start: int
    end: int
    keys: frozenset[str]  # content stems and literal keys
    marks: frozenset[str]  # every qualifier class in the clause
    limiting: frozenset[str]  # classes a restatement must keep


def _keys(sent: lex.Sentence, lo: int, hi: int) -> frozenset[str]:
    words = {t.stem for t in sent.tokens if t.content and lo <= t.start < hi}
    return frozenset(words | {lit.key for lit in sent.literals if lo <= lit.start < hi})


@lru_cache(maxsize=4096)
def scope_clauses(sent: lex.Sentence) -> tuple[ScopeClause, ...]:
    """Coordinated clauses of ``sent`` with the qualifiers each one carries.

    Clauses are cut at ";" and before a coordinating conjunction; a clause that opens with
    a qualifier ("..., but only on Linux") limits the clause before it and is merged.
    """
    text = sent.text
    spans: list[list[int]] = []
    pos = 0
    for m in _SCOPE_CUT.finditer(text):
        if m.start() > pos:
            spans.append([pos, m.start()])
        pos = m.end()
    if pos < len(text):
        spans.append([pos, len(text)])
    quals = qualifiers(sent)
    merged: list[list[int]] = []
    for span in spans:
        lead = _LEAD_CONJ.match(text, span[0])
        first = lead.end() if lead else span[0]
        if merged and any(q.start == first for q in quals):
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    out = []
    for lo, hi in merged:
        own = [q for q in quals if lo <= q.start < hi]
        out.append(ScopeClause(lo, hi, _keys(sent, lo, hi), frozenset(q.cls for q in own),
                               frozenset(q.cls for q in own if q.limiting)))
    return tuple(out)


# -- history of a negated action -----------------------------------------------------------
# "no longer", "never again" and a negation with "anymore" / "any longer" say that an
# action happened and stopped; "never", "not ever" and "n't ever" deny that it ever
# happened. Neither restates the other. "no longer than" and "any longer <noun>" compare;
# "any more" counts ("any more tickets") unless it ends its clause; "never mind" negates
# nothing.
_HISTORY_RE = re.compile(
    r"(?:(?<![\w-])(?:"
    r"(?P<stopped>no longer(?! than\b)|never again)"
    r"|(?P<split>anymore(?! than\b)|any longer(?! than\b)(?=\s*(?:[^\w\s]|$|"
    r"(?:in|on|at|for|since|because|now|and|but|or|so|after|once|either)\b))"
    r"|any more(?=\s*(?:[^\w\s]|$|(?:in|on|at|for|since|because|now|and|but|or)\b)))"
    r"|(?P<never>never(?! (?:mind|again)\b)|not (?:even )?ever))"
    r"|(?<=\w)(?P<contracted>n't (?:even )?ever)"
    r")(?![\w-])")
# A split form needs a negation earlier in its own clause ("does not use it anymore").
_SPLIT_NEGATION = re.compile(
    r"(?<![\w-])(?:not|no|never|cannot|nobody|nothing|none|neither|nor|dont|doesnt|didnt|"
    r"isnt|arent|wasnt|werent|wont|cant|hasnt|havent|hadnt)(?![\w-])|n't\b")
HISTORY_OPPOSED = {"stopped": "never", "never": "stopped"}
HISTORY_WORDS = {"stopped": "no longer", "never": "never"}
_AUX_NEGATION = re.compile(
    r"(?<![\w-])(?:(?:do|does|did)|(?P<be>am|is|are|was|were))(?:\s+not|n'?t)\b")
_STOP_VERB = re.compile(r"\bno longer\s+([a-z]+)\b")


def split_ending(text: str, pos: int) -> bool:
    """The second half of a split negative starts at ``pos`` in folded text."""
    m = _HISTORY_RE.match(text, pos)
    return bool(m and m.lastgroup == "split")


class HistoryClause(NamedTuple):
    start: int
    end: int
    keys: frozenset[str]  # content stems and literal keys, without the history words
    marks: frozenset[str]  # "stopped" and/or "never"
    negative: bool  # includes an ordinary negative with no claim about the past


@lru_cache(maxsize=4096)
def history_clauses(sent: lex.Sentence) -> tuple[HistoryClause, ...]:
    """The clauses of ``sent`` (:func:`scope_clauses`) with the history each negates.

    A clause is ``stopped`` when it says an action ended ("no longer uses", "is not used
    anymore", "isn't kept any longer", "will never again load") and ``never`` when it
    denies that the action ever happened ("never uses", "was never used", "did not ever
    use", "hasn't ever been kept"). Linear in the sentence; the words of the history
    phrase are left out of the clause's keys, so two clauses never match on "longer".
    """
    text = sent.text
    low = lex.fold(text)
    found = list(_HISTORY_RE.finditer(low))
    out: list[HistoryClause] = []
    parts = []
    # Keep ordinary lists together and use the same boundaries as negation
    # for independent actions joined without punctuation.
    cuts = [(t.start, t.end) for i, t in enumerate(sent.tokens) if i in sent.joins]
    if sent.aside:
        # A description can have its own history even when the main action
        # is also negative ("who never filed ... does not archive ...").
        cuts.extend((i, i) for i in sent.aside)
        cuts.sort()
    joins = iter(cuts)
    joint = next(joins, None) if found else None
    for clause in scope_clauses(sent):
        start = clause.start
        while joint is not None and joint[0] < clause.end:
            if joint[0] > start:
                parts.append((start, joint[0], _keys(sent, start, joint[0])))
                start = joint[1]
            joint = next(joins, None)
        keys = clause.keys if start == clause.start else _keys(sent, start, clause.end)
        parts.append((start, clause.end, keys))
    for start, end, keys in parts:
        marks: set[str] = set()
        spans: list[tuple[int, int]] = []
        for m in found:
            if not start <= m.start() < end:
                continue
            group = m.lastgroup or ""
            if group == "split":
                if not _SPLIT_NEGATION.search(low, start, m.start()):
                    continue
                group = "stopped"
            marks.add("never" if group == "contracted" else group)
            spans.append((m.start(), m.end()))
        if spans:
            keys = keys - {t.stem for t in sent.tokens
                           if any(a <= t.start < b for a, b in spans)}
        negative = bool(marks or _SPLIT_NEGATION.search(low, start, end))
        out.append(HistoryClause(start, end, keys, frozenset(marks), negative))
    return tuple(out)


def stopped_wording(sent: lex.Sentence) -> str | None:
    """Compare two spellings of a single discontinued action without losing its verb."""
    clauses = history_clauses(sent)
    if len(clauses) != 1 or clauses[0].marks != {"stopped"}:
        return None
    text = lex.fold(sent.text)
    found = list(_HISTORY_RE.finditer(text))
    if len(found) != 1:
        return None
    mark = found[0]
    if mark.lastgroup == "split":
        # "isn't used anymore" keeps "is". Do-support instead moves the
        # inflection onto the verb ("does not upload" becomes "uploads").
        head, count = _AUX_NEGATION.subn(
            lambda m: (m["be"] + " " if m["be"] else "") + "no longer", text[:mark.start()])
        if count != 1:
            return None
        text = head.rstrip() + text[mark.end():]
    elif mark.group() != "no longer":
        return None
    return _STOP_VERB.sub(lambda m: "no longer " + lex.stem(m[1]), " ".join(text.split()))


# -- mood --------------------------------------------------------------------------------
_OBSERVED_RE = re.compile(
    r"(?<![\w-])(?:observed|observing|observations?|saw|seen|noticed|noticing|measured|"
    r"recorded|detected|encountered|experienced|witnessed|spotted|"
    r"observée?s?|observons|constatée?s?|mesurée?s?|remarquée?s?|détectée?s?|"
    r"observad[oa]s?|observamos|medid[oa]s?|detectad[oa]s?|notad[oa]s?|"
    r"beobachtet|gemessen|festgestellt|bemerkt|osservat[oaie]|misurat[oaie]|"
    r"rilevat[oaie])(?![\w-])")
_REQUIRED_RE = re.compile(
    r"(?<![\w-])(?:requires?|required|requiring|requirements?|must|mandatory|necessary|"
    r"needs?|needed|shall|should|ought|compulsory|obligatory|has to|have to|mandates?|"
    r"mandated|"
    r"doit|doivent|devez|devons|exigent|exige|requiert|requièrent|obligatoires?|"
    r"nécessaires?|nécessitent|nécessite|il faut|debe|deben|debes|requiere|requieren|"
    r"obligatori[oa]s?|necesari[oa]s?|necesita|necesitan|hay que|tienen? que|deve|devem|"
    r"devono|requer|requerem|exigem|obrigatóri[oa]s?|necessári[oa]s?|precisa|precisam|"
    r"tem que|têm que|muss|müssen|musst|erfordert|erfordern|benötigt|benötigen|"
    r"erforderlich|notwendig|verpflichtend|richiede|richiedono|obbligatori[oa]|"
    r"necessari[oa]|bisogna)(?![\w-])")
_EXPECTED_RE = re.compile(
    r"(?<![\w-])(?:expects?|expected|expecting|anticipated?|anticipates|predicts?|"
    r"predicted|hopes?|hoped|estimates?|estimated|attendue?s?|espérée?s?|prévue?s?|"
    r"esperad[oa]s?|previst[oa]s?|erwartet|erwarten|attes[oa])(?![\w-])")


@lru_cache(maxsize=4096)
def modality(sent: lex.Sentence) -> frozenset[str]:
    """``observed``, ``required`` and ``expected`` markers of a sentence."""
    return frozenset(cls for cls, _start, _end in modality_spans(sent))


@lru_cache(maxsize=4096)
def modality_spans(sent: lex.Sentence) -> tuple[tuple[str, int, int], ...]:
    """``(class, start, end)`` of each mood marker ("must", "observed", "expect")."""
    masked = lex.fold(lex.mask_literals(sent.text, sent.literals))  # lower case, same offsets
    found: list[tuple[str, int, int]] = []
    for name, regex in (("observed", _OBSERVED_RE), ("required", _REQUIRED_RE),
                        ("expected", _EXPECTED_RE)):
        found.extend((name, m.start(), m.end()) for m in regex.finditer(masked))
    return tuple(sorted(found, key=lambda item: item[1]))


# Common irregular past forms; regular ones are read by :func:`lex.reported_change`.
_PAST = frozenset(re.findall(r"\S+", """
was were had did took hit saw ran got went came kept lost broke caught grew spent stood
became began brought built gave knew sent threw told wrote said thought
"""))


@lru_cache(maxsize=4096)
def reported(sent: lex.Sentence) -> bool:
    """A past-tense account ("we hit a 3 second stall when the pool was exhausted")."""
    return sent.asserted and not prescribes(sent) and any(
        t.text in _PAST or lex.reported_change(t.text)
        or (t.text in lex.FAILURE_WORDS and t.text.endswith("ed")) for t in sent.tokens)


# Words a present-tense verb phrase puts before a participle ("is sent", "has been
# deleted", "gets rebuilt"): the participle then describes a state, not a past event.
_PRESENT_AUX = frozenset(re.findall(r"\S+", """
is are am be been being get gets getting has have having will would can could should must
may might become becomes stay stays remain remains keep keeps
when whenever while whilst once if unless until
"""))
# Words that date a clause in the past ("when I checked yesterday", "lorsqu'il était").
_DATED = frozenset(re.findall(r"\S+", """
was were had did yesterday ago earlier previously hier ayer ontem gestern ieri
était étaient avait avaient fut furent fue fueron estaba estaban había habían foi foram
estava estavam tinha tinham havia war waren wurde wurden hatte hatten fu furono aveva
avevano erano
"""))


def chronological_aside(sent: lex.Sentence, start: int, end: int) -> bool:
    """The "when"/"while" clause at ``[start, end)`` only dates a past event.

    "The build failed when I pushed the tag" or "while we were migrating, the import timed
    out" place a reported event in time: dropping the clause still leaves a true report. A
    clause in the present ("keep the build cache when switching to a release branch", "the
    import fails when the file is empty", "while the index is rebuilding") limits
    the rule or the generic statement it belongs to, and so does a participle after a
    present auxiliary or right after the marker ("when the file is deleted", "use TLS
    when deployed to production").
    """
    prev = ""
    for tok in sent.tokens:
        if not start <= tok.start < end:
            continue
        word = tok.text
        if word in _DATED:
            return True
        past = word in _PAST or lex.reported_change(word) or (
            word in lex.FAILURE_WORDS and word.endswith("ed"))
        if past and prev and prev not in _PRESENT_AUX:
            return True
        prev = word
    return False


@lru_cache(maxsize=4096)
def prescribes(sent: lex.Sentence) -> bool:
    """Some clause of ``sent`` instructs or requests ("..., so set the timeout to 15s")."""
    if sent.directive or sent.request:
        return True
    for part in lex.clauses(sent.text):
        lead = _LEAD_CONJ.match(part)
        rest = part[lead.end():] if lead else part
        if rest.strip():
            clause = lex.analyse(rest)
            if clause.directive or clause.request:
                return True
    return False


# -- denial frames -----------------------------------------------------------------------
_DENY = (r"(?:mistakes?|mistaken(?:ly)?|wrong(?:ly)?|incorrect(?:ly)?|false(?:ly)?|untrue|"
         r"myths?|misconceptions?|misleading(?:ly)?|erroneous(?:ly)?|bogus|"
         r"inaccurate(?:ly)?|fallac(?:y|ies)|not (?:true|correct|right|accurate|valid))")
_REPORT = (r"(?:say|says|saying|said|claim|claims|claimed|claiming|assume|assumes|assumed|"
           r"assuming|think|thinks|thinking|thought|believe|believes|believed|believing|"
           r"state|states|stated|stating|write|writes|writing|wrote|written|suggest|"
           r"suggests|suggested|suggesting|tell|tells|telling|told|argue|argues|argued|"
           r"insist|insists|insisted|recommend|recommends|recommended|advise|advises|"
           r"advised|teach|teaches|taught|repeat|repeats|repeated|document|documents|"
           r"documented)")
# Only an explicit attribution to invalid guidance frames the following words.
# "Remove the obsolete device" and "replace the expired certificate" stay ordinary.
_RETIRED_GUIDE = (
    r"(?:obsolete|outdated|superseded|expired|revoked|withdrawn|retracted|deprecated)\s+"
    r"(?:policy|policies|rules?|instructions?|guidance|orders?|advice|procedures?|"
    r"handbooks?|manuals?|runbooks?|memos?|guides?|authori[sz]ations?|notices?)\b"
)
# A frame that presents what follows it as a mistake. Each match ends where the framed
# content begins.
_FRAMES = (
    re.compile(r"(?i)\b(?:according to|as (?:stated|specified|written) in|under|per)\s+"
               rf"(?:(?:the|an?|our|that)\s+)?{_RETIRED_GUIDE}\s*[:,]\s*"),
    re.compile(rf"(?i)\b{_RETIRED_GUIDE}\s+{_REPORT}\b(?:\s+(?:that|to))?\s*[:,]?\s*"),
    # "It is a mistake to say:", "people wrongly believe that", "the README wrongly states",
    # "it was wrong of me to write": at most two words between the denial and the verb.
    re.compile(rf"(?i)\b{_DENY}(?:\s+[\w'-]+){{0,2}}?\s+(?:to\s+)?{_REPORT}\b"
               r"(?:\s+(?:that|the following))?(?:\s*[:,]|\s+-)?\s*"),
    # "The myth that", "A common mistake is to", "Misconception:", "It is not true that".
    # "The mistake that broke the build" describes a mistake; it frames nothing.
    re.compile(r"(?i)\b(?:myths?|misconceptions?|fallac(?:y|ies)|false (?:claims?|beliefs?|"
               r"assumptions?|ideas?|impressions?))\s+(?:(?:is|was|are|were)\s+)?"
               r"(?:that|to)\b\s*:?\s*"
               r"|\bmistakes?\s+(?:is|was|are|were)\s+to\b\s*"
               r"|(?<!my )\b(?:myths?|misconceptions?|mistakes?)\s*:\s*"
               r"|\b(?:not true|untrue|false|wrong|incorrect)\s+that\b\s*"),
    # "Never say: X", "Don't write: X"
    re.compile(rf"(?i)\b(?:do not|don't|dont|never|stop)\s+(?:ever\s+)?{_REPORT}\b"
               r"[^.;!?\n]{0,24}?:\s*"),
    # A leading label: "Wrong:", "Bad example:", "Avoid:", "Deprecated:"
    re.compile(r"(?i)^\W*(?:wrong|incorrect|bad|false|avoid|don't|do not|never|outdated|"
               r"obsolete|deprecated|anti-?patterns?)(?:\s+(?:example|way|approach|usage|"
               r"version|answer|advice|pattern|practice|rule|option))?\s*:\s*"),
)
# Where framed content ends: clause punctuation or a turn to the correction.
_FRAME_END = re.compile(
    r"[;!?\n]|\.(?:\s|$)|,\s*(?:but|however|instead|rather)\b|\s(?:instead|but rather)\b", re.I)
# A denial predicated of the content before it: "X, which is outdated", "X - that was a
# mistake", "X is wrong", "X (wrong)".
_TAIL = re.compile(
    r"(?i)(?:[,;:(]\s*|\s-+\s*|\s)"  # dashes are already normalized to "-"
    r"(?:(?:but|and|though|however)\s+)?"
    r"(?:(?:which|that|this|it|these|those)(?:\s+|(?='s)))?"
    r"(?:is|was|were|are|'s|has been|had been|turned out to be|proved|proves)\s+"
    r"(?:(?:all|completely|totally|simply|plain|clearly|definitely|actually|now|just|also|"
    r"probably)\s+)?"
    r"(?:wrong|incorrect|false|untrue|a mistake|mistaken|a myth|outdated|obsolete|invalid|"
    r"bogus|misleading|inaccurate|not (?:true|correct|right|accurate|valid)|made up|"
    r"hallucinated|deprecated)(?![\w-])"
    r"|\((?:wrong|incorrect|outdated|obsolete|deprecated|not true)\)"
    r"|\s-+\s*(?:wrong|incorrect|outdated|obsolete|deprecated)(?![\w-])"
)
_STRIKE = re.compile(r"~~(?=\S)[^~\n]{1,400}?(?<=\S)~~")


def _has_content(sent: lex.Sentence, lo: int, hi: int) -> bool:
    return any(t.content and lo <= t.start < hi for t in sent.tokens) or any(
        lo <= lit.start < hi for lit in sent.literals)


@lru_cache(maxsize=4096)
def denied_regions(text: str) -> tuple[tuple[int, int], ...]:
    """``[start, end)`` spans of ``text`` (one normalized sentence) framed as a mistake.

    The span after a frame runs to the next clause punctuation or turn to a correction
    ("..., use level 3 instead"); the span before a denial runs back to the previous
    ";" or ":". Spans without content (a pronoun pointing back, as in "No, that is wrong:
    use 6432") deny nothing in the sentence.
    """
    if not text:
        return ()
    sent = lex.analyse(text, evidence=True)
    spans: list[tuple[int, int]] = []
    for regex in _FRAMES:
        for m in regex.finditer(text):
            stop = _FRAME_END.search(text, m.end())
            spans.append((m.end(), stop.start() if stop else len(text)))
    for m in _TAIL.finditer(text):
        start = max(text.rfind(";", 0, m.start()), text.rfind(":", 0, m.start())) + 1
        spans.append((start, m.start()))
    spans.extend((m.start(), m.end()) for m in _STRIKE.finditer(text))
    kept = sorted((a, b) for a, b in spans if b > a and _has_content(sent, a, b))
    return tuple(kept)


@lru_cache(maxsize=1024)
def introduces_denial(text: str) -> bool:
    """``text`` ends by framing what follows it as a mistake ("Never write this:")."""
    value = lex.normalize(text or "").rstrip()
    for regex in _FRAMES:
        for m in regex.finditer(value):
            if not re.search(r"\w", value[m.end():]):
                return True
    return False


# -- outcome clauses -------------------------------------------------------------------
_OUTCOME_CUT = re.compile(
    r"[,;:](?=\s)|\s(?=(?:and|but|or|while|whereas|although|though|yet|however)\s)", re.I)
_OUTCOME_WORDS = lex.SUCCESS_WORDS | lex.FAILURE_WORDS | lex.COMPLETION_WORDS
_REPORTING = frozenset(re.findall(r"\S+", """
said says say claimed claims claim thought thinks think believed believes believe assumed
assumes assume told tells hoped hopes hope expect expects expected expecting promised
promises insisted insists guessed guesses suggested suggests predicted predicts
"""))
_PLANNED = frozenset(re.findall(r"\S+", """
planned plan plans planning scheduled schedule will going todo pending queued upcoming
tomorrow later next
"""))
_PRONOUNS = frozenset({"they", "it", "these", "those", "this", "that", "them", "he", "she"})
_AUX = frozenset(re.findall(r"\S+", """
is are was were be been being has have had did does do also still then all both now
finally eventually again just really later
"""))
_PARTIAL = frozenset({"some", "several", "few", "most", "many", "part", "half"})
_RATIO_RE = re.compile(r"\b\d+\s+(?:of|out of)\s+\d+\b")


class OutcomeClause(NamedTuple):
    head: frozenset[str]  # the subject words right before the outcome ("exporter checks")
    items: frozenset[str]  # every subject and adjunct word or value of the clause
    success: bool
    failure: bool
    completion: bool
    worded: bool  # names an outcome, asserted or not
    void: bool  # the outcome is expected, planned, attributed or otherwise not reported
    partial: bool  # "some", "most", "2 of 40": a part, not the whole subject


def _outcome_at(sent: lex.Sentence, lo: int, hi: int, *, evidence: bool) -> int | None:
    piece = sent.text[lo:hi]
    found = [t.start for t in sent.tokens
             if lo <= t.start < hi and t.text in _OUTCOME_WORDS]
    for regex in (lex.SUCCESS_PHRASE_RE, lex.FAILURE_PHRASE_RE, lex.DONE_STATE_RE):
        found.extend(lo + m.start() for m in regex.finditer(piece))
    if not found and evidence:
        found = [t.start for t in sent.tokens
                 if lo <= t.start < hi and lex.reported_change(t.text)]
    return min(found) if found else None


def _item_keys(sent: lex.Sentence, lo: int, hi: int, skip: int | None) -> list[tuple[int, str]]:
    keys = [(t.start, t.stem) for t in sent.tokens
            if lo <= t.start < hi and t.content and t.start != skip
            and t.text not in _OUTCOME_WORDS]
    keys += [(lit.start, lit.key) for lit in sent.literals
             if lo <= lit.start < hi and lit.kind not in lex.ANCHOR_KINDS]
    return sorted(keys)


@lru_cache(maxsize=4096)
def outcome_clauses(sent: lex.Sentence, evidence: bool) -> tuple[OutcomeClause, ...]:
    """Each clause of ``sent`` with its reported outcome and the subject it belongs to.

    The subject is read before the outcome word ("the exporter checks failed"); an
    elided or pronoun subject ("..., then passed", "they failed") is the previous
    clause's, and a participle before its noun ("failing exporter checks") takes the words
    after it. An outcome under a modal, an expectation, a plan or reported speech ("you
    said X passed"), or one an instruction only names ("Use 3 failing tests"), is *void*:
    it names the subject but reports nothing.
    """
    text = sent.text
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _OUTCOME_CUT.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    out: list[OutcomeClause] = []
    prev_head: frozenset[str] = frozenset()
    for lo, hi in spans:
        toks = [t for t in sent.tokens if lo <= t.start < hi]
        at = _outcome_at(sent, lo, hi, evidence=evidence)
        piece = text[lo:hi]
        clause = lex.analyse(piece, evidence=evidence)
        success, failure, completion = lex.outcome_terms(
            clause, evidence=evidence, instruction=lex.instructs(clause))
        partial = any(t.text in _PARTIAL for t in toks) or bool(_RATIO_RE.search(piece))
        if at is None:
            planned = any(t.text in _PLANNED for t in toks)
            items = frozenset(k for _p, k in _item_keys(sent, lo, hi, None))
            out.append(OutcomeClause(frozenset(), items, False, False, False, False, planned,
                                     partial))
            continue
        before = _item_keys(sent, lo, at, None)
        after = _item_keys(sent, at, hi, at)
        lead = [t for t in toks if t.start < at and t.text not in _AUX]
        attributed = any(t.text in _REPORTING for t in lead)
        pronoun = bool(lead) and lead[-1].text in _PRONOUNS
        nxt = next((t for t in toks if t.start > at), None)
        inherited: frozenset[str] = frozenset()
        if before and not pronoun:
            head = frozenset(k for _p, k in before[-2:])
        elif nxt is not None and nxt.content and not pronoun and after:
            head = frozenset(k for _p, k in after[:2])  # "failing exporter checks"
        else:
            head = inherited = prev_head
        # A request, question or hedge in this clause reports nothing, but a plain clause
        # of a request sentence still does ("Please fix X, load_config moved").
        void = attributed or not clause.asserted or not (success or failure or completion)
        items = frozenset(k for _p, k in before + after) | inherited
        out.append(OutcomeClause(head, items, success, failure, completion, True, void,
                                 partial))
        if head:
            prev_head = head
    return tuple(out)


__all__ = [
    "OPPOSED",
    "OutcomeClause",
    "Qualifier",
    "ScopeClause",
    "chronological_aside",
    "denied_regions",
    "introduces_denial",
    "modality",
    "modality_spans",
    "outcome_clauses",
    "prescribes",
    "qualifiers",
    "reported",
    "scope_clauses",
]
