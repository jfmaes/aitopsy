"""Choices, obligation, quantifiers and position: words a restatement may not shift.

A restatement can keep every content word of its evidence and still change what it asks
or reports. "Run the checks on Linux or Windows" is not "on Linux and Windows", "the
operator should check" is not "must check", "most regional workspaces" is not "all
regional workspaces", "one receipt from each transaction" is not "all receipts" and "the
first stage" is not "the last stage", even where the evidence says "last" about something
else. These are closed classes of function words that the content checks of
:mod:`aitopsy.policy.support` and :mod:`aitopsy.policy.support_slots` read as stop words.
This module reads them as *force words* and binds each to what it governs:

* *choices* (:func:`groups`): the members a coordinator or correlative joins ("Linux or
  Windows", "both encryption and compression", "XML ou JSON", "Lesen und Schreiben"),
  with one class read as negation reads it ("do not run A or B" is "neither A nor B");
  "and" and "or" stay distinct under negation too;
* *quantifiers*, *modals* and *positions* (:func:`marks`): "all"/"every"/"each", "most",
  "some"/"several", "many", "one"/"a single" (and a count: "2 receipts"), "any";
  "must"/"shall"/"has to"/"required", "should"/"ought"/"recommended",
  "may"/"can"/"optional"; "first"/"initial" and "last"/"final". A quantifier is bound to
  the noun phrase after it, a modal or a position to the words on both sides ("the flag
  is optional for the importer", "run lint first");
* the qualifiers of :func:`aitopsy.policy.support_scope.qualifiers` ("usually", "always",
  "only", "temporarily"), bound to their clause, for comparisons outside the support
  check (which compares them itself).

Every class is read in English and in its common French, Spanish, Portuguese, German and
Italian forms, with each language's own words; nothing is translated. "at most" and "the
most recent" are a bound and a superlative, never the majority quantifier, and a word
that is only a bound of a value ("3.13 or newer") is compared with that value.

:func:`shifts` compares a statement sentence with the cited sentence it restates:

* an *exchange*: a force word bound to the same words in another class ("or" -> "and",
  "should" -> "must", "most" -> "all", "one" -> "all", "first" -> "last");
* a *dropped* alternative or gate: a member of a choice, of a condition ("only if billing
  and inventory are ready") or of an exclusive list ("only CSV and JSON") left out while
  the statement restates its clause. A member of a plain conjunction may be left out
  ("the bridge accepts legacy reports and saves the originals" supports "the bridge
  accepts legacy reports"), as may a member of a negated list ("never deploy on Fridays
  or holidays" supports "never deploy on Fridays"; "do not run lint and tests" is read
  as neither), and a clause the statement does not restate is not compared at all;
* a *dropped* or *added* limitation: "some", "most", "many" or "one" left out of the
  words they bind ("one" may become "a" or "1"), or "most", "many" or "one" added where
  the cited sentence states no such part ("some" added only weakens what is cited: "some
  checks passed" for "the parser checks passed"); a rule or a permission restated as a
  plain description ("the validator may cache results" is not "the validator caches
  results"); a permission added to an instruction ("Check X" is not "You may check X");
  a permission, an ability or a ban added to a report, or a ban restated as one ("does
  not send" is neither "cannot send" nor "is forbidden to send", "sends" is not "is free
  to send", "peut envoyer" or "darf senden"). A ban ("must not", "is forbidden to", "is
  not allowed to") restates a ban in other words, but not a lifted obligation ("does not
  have to"), a permission not to act ("is allowed not to") or "cannot", which may report
  an inability; "could" and "might" only hedge;
* the same for choices the statement adds: an alternative or a gate its cited sentence
  lacks is not borrowed from another sentence.

Rewriting a permission as an instruction loses its optional nature. An imperative
opens its clause with the verb the modal governed. An explicit obligation can still
support that instruction. Descriptions pass through
:func:`aitopsy.policy.support._modality_problem`.
A universal quantifier left out ("for every report" -> "for reports") and a position word
left out are also left to review. Not read: German "weder ... noch" and "sowohl ... als
auch", and a lowercase Spanish or Italian "o" between two words that neither sentence
joins with another coordinator.

Everything is a pure function of analysed sentences: items, marks and groups are read once
per sentence (memoized) in linear time, and a comparison is quadratic only in the few
force words two sentences hold. Like the rest of the support policy these are surface
readings: an ambiguous construction is read the same way on both sides, and on doubt
nothing is reported.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

from aitopsy.policy import support_fields as field_reads
from aitopsy.policy import support_intent as intent
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_time as timing


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\S+", text))


# -- lexicon -----------------------------------------------------------------------------
_AND = _words("and et und y e ed sowie")
_OR = _words("or ou oder u oppure ovvero bzw")
_NOR = _words("nor ni nem né")  # not German "noch", which mostly means "still" or "yet"
# Spanish and Italian "or" is also the Portuguese article: it joins two names or values
# ("XML o JSON") on its own, and any two words the other sentence coordinates.
_OR_NAMES = _words("o")
_COORDINATORS = {**dict.fromkeys(_AND, "and"), **dict.fromkeys(_OR, "or"),
                 **dict.fromkeys(_NOR, "nor")}
_CORRELATIVES = {"both": "and", "either": "or", "neither": "nor", "sowohl": "and",
                 "entweder": "or", "weder": "nor"}
_RANK = {"and": 0, "or": 1, "nor": 2}
# A correlative that coordinates nothing is a quantifier ("both validators").
_CORRELATIVE_QUANTIFIERS = {"both": "all", "either": "any"}

_QUANTIFIERS = {
    **dict.fromkeys(_words("""
        all every each tous toutes chaque todos todas cada alle jede jeder jedes jeden jedem
        sämtliche tutti tutte ogni ciascun ciascuno ciascuna ambos ambas beide beiden
        entrambi entrambe"""), "all"),
    **dict.fromkeys(_words("""
        most majority plupart mayoría maioria meisten maggioranza maggior"""), "most"),
    **dict.fromkeys(_words("""
        some several few quelques certains certaines plusieurs algunos algunas alguns
        algumas varios varias vários várias einige einigen manche mehrere alcuni alcune
        qualche diversi parecchi"""), "some"),
    **dict.fromkeys(_words("""
        many numerous muchos muchas muitos muitas viele vielen molti molte"""), "many"),
    **dict.fromkeys(_words("one single"), "one"),
    **dict.fromkeys(_words("any cualquier cualquiera qualquer qualsiasi qualunque"), "any"),
}
# "un seul", "una sola", "um único", "ein einziger", "un unico": one, after an article.
_ONE_AFTER_ARTICLE = _words("""
seul seule solo sola único única só einziger einzige einziges einzigen unico unica""")
_ARTICLES = _words("a an un une um uma ein eine einen einem einer una uno")
# Quantifiers that limit the words they bind: dropping one generalizes the claim ("some
# tests are flaky" is not "tests are flaky"). Adding "some" only weakens what is cited
# ("some checks passed" for "the parser checks passed"); adding a proportion or a single
# item says what the evidence never did.
_LIMITING = frozenset({"most", "some", "many", "one"})
_INVENTED = frozenset({"most", "many", "one"})
# "no one", "the one that ...", "the slow one": a pronoun, not a count.
_ONE_PRONOUN = _words("no any every each some which this that the")

_MODALS = {
    **dict.fromkeys(_words("""
        must mustn't shall mandatory compulsory obligatory required necessary doit doivent
        dois devez devons obligatoire obligatoires nécessaire nécessaires debe deben debes
        debemos obligatorio obligatoria obligatorios obligatorias necesario necesaria deve
        devem obrigatório obrigatória obrigatórios obrigatórias necessário necessária muss
        müssen musst müsst verpflichtend erforderlich notwendig devono devi dobbiamo bisogna
        obbligatorio obbligatoria obbligatori obbligatorie necessario necessari shan't"""),
        "must"),
    **dict.fromkeys(_words("""
        should shouldn't ought recommended advisable devrait devraient devriez devrions
        recommandé recommandée recommandés recommandées conseillé conseillée debería
        deberían deberías deberíamos recomendado recomendada recomendable conviene deveria
        deveriam deveríamos recomendável convém sollte sollten solltest empfohlen
        empfehlenswert dovrebbe dovrebbero dovresti dovremmo consigliato consigliata
        raccomandato raccomandata"""), "should"),
    **dict.fromkeys(_words("""
        may can could might cannot can't couldn't optional allowed permitted peut peuvent
        pouvez pouvons peux facultatif facultative facultatifs facultatives optionnel
        optionnelle optionnels optionnelles puede pueden puedes podemos opcional opcionales
        permitido permitida pode podem opcionais kann können kannst darf dürfen darfst
        erlaubt può possono puoi possiamo facoltativo facoltativa opzionale opzionali
        consentito consentita"""), "may"),
    **dict.fromkeys(_words("""
        autorisé autorisée autorisés autorisées autorizado autorizada autorizados
        autorizadas permitidos permitidas gestattet autorizzato autorizzata autorizzati
        autorizzate consentiti consentite"""), "may"),
}
# A permission that, negated, states a ban ("is not allowed to", "n'est pas autorisé à");
# "allowed not to" grants a permission instead, and "cannot" may be an inability.
_PERMITS = _words("""
allowed permitted autorisé autorisée autorisés autorisées autorizado autorizada autorizados
autorizadas permitido permitida permitidos permitidas erlaubt gestattet consentito
consentita consentiti consentite autorizzato autorizzata autorizzati autorizzate""")
# English obligations that a following "not" turns into a ban ("must not", "shall not");
# "muss nicht" and "does not have to" only lift the obligation.
_MUST_NOT = _words("must shall")
_MUST_NOT_WORDS = _words("mustn't shan't")
# "could" and "might" hedge a report; the other "may" words grant a permission or state
# an ability, which a report never does.
_HEDGES = _words("could might")
# Bans read as such: an English participle of the "allow" axis of
# :data:`aitopsy.policy.support_lex.STATE_OF` before "to" or "from" and an action ("is
# forbidden to send", "is prohibited from sending"), and these participles before an
# infinitive ("interdit d'envoyer", "prohibido enviar", "vietato inviare"). Without an
# action they describe a state, which :mod:`aitopsy.policy.support_states` compares.
_BANS = _words("""
interdit interdite interdits interdites prohibido prohibida prohibidos prohibidas proibido
proibida proibidos proibidas vietato vietata vietati vietate proibito proibita proibiti
proibite""")
_INFINITIVE = re.compile(r"^(?:d')?\w+(?:er|ir|re|ar|or)$")
# Modal phrases: a word followed by "to", or two words ("il faut", "hay que"). "had to"
# reports a past necessity ("we had to restart the worker"), not a rule.
_MODAL_TO = {"have": "must", "has": "must", "need": "must", "needs": "must",
             "able": "may", "free": "may"}
_MODAL_PAIRS = {("il", "faut"): "must", ("hay", "que"): "must", ("tiene", "que"): "must",
                ("tienen", "que"): "must", ("tem", "que"): "must", ("têm", "que"): "must",
                ("tem", "de"): "must"}
# "if necessary", "where required", "as needed": a courtesy, not the rule's strength.
_COURTESY = _words("if when where wherever whenever as unless si quand cuando quando wenn se")

_POSITIONS = {
    **dict.fromkeys(_words("""
        first initial earliest premier première premiers premières primero primera primer
        primeros primeras primeiro primeira primeiros primeiras erste erster erstes ersten
        erstem primo"""), "first"),
    **dict.fromkeys(_words("""
        last final dernier dernière derniers dernières último última últimos últimas letzte
        letzter letztes letzten letztem ultimo ultima ultimi ultime finale"""), "last"),
}
_FORCE_WORDS = (frozenset(_COORDINATORS) | frozenset(_CORRELATIVES) | frozenset(_QUANTIFIERS)
                | frozenset(_MODALS) | frozenset(_POSITIONS) | _ONE_AFTER_ARTICLE)
# Articles, determiners, possessives and "of" (English, French, Spanish, Portuguese,
# German, Italian): read across when finding what a force word binds.
_LIGHT = _words("""
a an the this that these those our your my their its his her of
le la les l' un une des du de au aux ce cet cette ces son sa ses leur leurs notre nos votre vos
mon ma mes el los las una unos unas lo al del este esta estos estas ese esa esos esas su sus
o os as um uma uns umas do da dos das na nas ao aos à às em esse essa esses essas seu sua
seus suas der die das den dem ein eine einen einem einer eines dieser diese dieses von vom
il i gli uno della dei degli delle dello alla ai agli alle nel nella nei negli nelle questo
questa questi queste di
""")
_BREAK = re.compile(r"[;:!?()\[\]\n]|\.(?:\s|$)")
_ANCHOR_SIZE = 2
_MODAL_WINDOW = 5


# -- items ---------------------------------------------------------------------------------
class _Item(NamedTuple):
    start: int
    end: int
    word: str  # casefolded surface
    key: str | None  # content stem or value key; None for function and force words
    literal: bool
    index: int  # token or literal index in the sentence
    name: bool  # capitalized, an acronym or a value: reads as a name

    @property
    def force(self) -> bool:
        return self.key is None and (self.word in _FORCE_WORDS or self.literal)

    @property
    def member(self) -> str | None:
        """Key of this item as a coordinated member ("~first" for a force word)."""
        if self.key is not None:
            return self.key
        return "~" + self.word if self.force else None


@lru_cache(maxsize=4096)
def _items(sent: lex.Sentence) -> tuple[_Item, ...]:
    """Words and values of ``sent`` in reading order.

    A word that only binds a value ("at most 3", "3.13 or newer") is left out: the value
    and its comparator are compared by the literal check. "one", "single" and the ordinal
    "first", which the analysis reads as values, are force words like their spellings.
    """
    text = sent.text
    bounds = [span for lit in sent.literals if (span := lex.comparator_span(sent, lit))]
    out: list[_Item] = []
    for i, tok in enumerate(sent.tokens):
        if any(a <= tok.start < b for a, b in bounds):
            continue
        surface = text[tok.start:tok.end]
        named = _acronym(surface) and tok.text not in lex.STOPWORDS  # "S3", "GCS"
        key = tok.stem if (tok.content or named) and tok.text not in _FORCE_WORDS else None
        out.append(_Item(tok.start, tok.end, tok.text, key, False, i, surface[:1].isupper()))
    taken: list[tuple[int, int]] = []
    for j, lit in enumerate(sent.literals):
        if lit.kind in lex.CONTENT_KINDS or any(a < lit.end and lit.start < b for a, b in taken):
            continue
        taken.append((lit.start, lit.end))
        word = lex.fold(text[lit.start:lit.end])
        force = (lit.kind == "ordinal" and lit.key == "ord:1") or (
            lit.kind == "number" and word in _QUANTIFIERS)
        out.append(_Item(lit.start, lit.end, word, None if force else lit.key, True, j, True))
    out.sort(key=lambda it: (it.start, it.end))
    return tuple(out)


def _acronym(surface: str) -> bool:
    return 2 <= len(surface) <= 6 and surface.isupper() and surface.isalnum()


def _gap(text: str, a: _Item, b: _Item) -> str:
    return text[a.end:b.start] if a.end <= b.start else ""


def _clause_at(sent: lex.Sentence, pos: int) -> int:
    for k, clause in enumerate(scope.scope_clauses(sent)):
        if clause.start <= pos < clause.end:
            return k
    return 0


def _own_keys(sent: lex.Sentence, clause: int) -> frozenset[str]:
    """Keys of one clause that no other clause of the sentence uses (else all of them)."""
    clauses = scope.scope_clauses(sent)
    if not 0 <= clause < len(clauses):
        return frozenset()
    mine = clauses[clause].keys
    rest = frozenset().union(*(c.keys for k, c in enumerate(clauses) if k != clause))
    return (mine - rest) or mine


class _Keys:
    """What a sentence says: content stems (with word families), values and force words."""

    __slots__ = ("force", "values", "vocab")

    def __init__(self, sent: lex.Sentence) -> None:
        self.vocab = slots.Vocabulary.of((sent,))
        items = _items(sent)
        self.values = frozenset(it.key for it in items if it.literal and it.key is not None)
        self.force = frozenset(m for it in items if it.force and (m := it.member))

    def has(self, key: str) -> bool:
        if key.startswith("~"):
            return key in self.force
        if ":" in key:
            return key in self.values
        return self.vocab.has(key)


@lru_cache(maxsize=4096)
def _keys(sent: lex.Sentence) -> _Keys:
    return _Keys(sent)


def _restated(sent: lex.Sentence, clause: int, other: _Keys) -> bool:
    """``other`` uses a word of this clause that the sentence's other clauses lack."""
    return any(other.has(k) for k in _own_keys(sent, clause))


# -- choices -------------------------------------------------------------------------------
class Group(NamedTuple):
    """Members joined by one coordination, with its class read as negation reads it."""

    cls: str  # and, or, nor (none of them), nand (not all of them)
    members: tuple[str, ...]  # member keys in reading order ("~first" for a force word)
    words: tuple[str, ...]  # member surfaces
    word: str  # the coordinator as written
    start: int
    clause: int
    bound: bool  # inside a condition or an exclusive ("only") clause
    items: frozenset[int]  # item positions of the members


def _coordinator(items: tuple[_Item, ...], k: int, text: str) -> tuple[str, int] | None:
    it = items[k]
    if it.literal:
        return None
    nxt = items[k + 1] if k + 1 < len(items) else None
    if it.word == "and" and nxt is not None and nxt.word == "or" and _gap(text, it, nxt) == "/":
        return "or", k + 1  # "and/or"
    if (it.word == "as" and k + 2 < len(items) and items[k + 1].word == "well"
            and items[k + 2].word == "as"):
        return "and", k + 2  # "as well as"
    if it.word in _COORDINATORS:
        return _COORDINATORS[it.word], k
    if it.word in _OR_NAMES:
        return "or", k
    return None


def _member(items: tuple[_Item, ...], k: int, step: int, text: str) -> int | None:
    """The nearest member on one side of a coordinator, across light words only.

    A comma may separate the left member from its coordinator ("Linux, macOS, or
    Windows"); any other punctuation, or a function word, ends the search.
    """
    j = k + step
    prev = items[k]
    while 0 <= j < len(items):
        it = items[j]
        gap = _gap(text, it, prev) if step < 0 else _gap(text, prev, it)
        if _BREAK.search(gap) or ("," in gap and not (step < 0 and j == k - 1)):
            return None
        if it.member is not None and it.word not in _CORRELATIVES:
            return j
        if it.word not in _LIGHT and it.word not in _CORRELATIVES:
            return None
        prev = it
        j += step
    return None


def _list_before(items: tuple[_Item, ...], j: int, text: str) -> list[int]:
    """Earlier members of a list ("A, B, or C"): one word or value between commas each."""
    out: list[int] = []
    while len(out) < 6:
        i = j - 1
        nxt = items[j]
        while i >= 0 and items[i].word in _LIGHT and not items[i].literal and not (
                _gap(text, items[i], nxt).strip()):
            nxt = items[i]
            i -= 1
        if i < 0 or _gap(text, items[i], nxt).strip() != "," or items[i].member is None:
            break
        if i and _gap(text, items[i - 1], items[i]).strip() not in ("", ","):
            break
        out.insert(0, i)
        j = i
    return out


def _negated(sent: lex.Sentence, it: _Item) -> bool:
    if it.literal:
        return bool(sent.literal_negated[it.index])
    return bool(sent.negated[it.index])


def _separate_action(sent: lex.Sentence, pos: int) -> bool:
    """Two objects with separate deadlines or two rules with separate triggers."""
    from aitopsy.policy import support_main_clause as main

    return pos in timing.timed_object_joins(sent) or pos in main.trigger_joins(sent)


@lru_cache(maxsize=4096)
def groups(sent: lex.Sentence) -> tuple[Group, ...]:
    """Coordinations of ``sent``: their members, class and whether a condition binds them."""
    items = _items(sent)
    text = sent.text
    found: list[list] = []  # [classes, member positions, coordinator position, word]
    k = 0
    while k < len(items):
        read = _coordinator(items, k, text)
        if read is None:
            k += 1
            continue
        cls, last = read
        at = k
        k = last + 1
        # "Keep the forms until Friday and the notes until Monday" does
        # not make Friday and the notes two members of an until condition.
        if cls == "and" and _separate_action(sent, items[at].start):
            continue
        left, right = _member(items, at, -1, text), _member(items, last, 1, text)
        if left is None or right is None:
            continue
        if items[last].word in _OR_NAMES and not (items[left].name and items[right].name):
            continue
        members = [*_list_before(items, left, text), left, right]
        if found and found[-1][1][-1] == members[0]:  # "A or B or C" is one choice
            found[-1][0].add(cls)
            found[-1][1].extend(members[1:])
            continue
        found.append([{cls}, members, at, text[items[at].start:items[last].end]])
    if not found:
        return ()
    member_of = {pos: n for n, entry in enumerate(found) for pos in entry[1]}
    for k, it in enumerate(items):  # "both A and B", "either A or B", "entweder A oder B"
        if it.word not in _CORRELATIVES or it.literal:
            continue
        nxt = _member(items, k, 1, text)
        if nxt is not None and nxt in member_of:
            found[member_of[nxt]][0].add(_CORRELATIVES[it.word])
    spans = lex.condition_spans(sent)
    clauses = scope.scope_clauses(sent)
    out: list[Group] = []
    for classes, members, at, word in found:
        cls = max(classes, key=_RANK.__getitem__)
        first = items[members[0]]
        if _negated(sent, first):
            cls = {"and": "nand", "or": "nor"}.get(cls, cls)
        pos = items[at].start
        clause = _clause_at(sent, pos)
        exclusive = 0 <= clause < len(clauses) and "only" in clauses[clause].marks
        bound = exclusive or any(c.start <= pos < c.end for c in spans)
        keys = tuple(m for p in members if (m := items[p].member) is not None)
        surfaces = tuple(text[items[p].start:items[p].end] for p in members)
        out.append(Group(cls, keys, surfaces, word, pos, clause, bound, frozenset(members)))
    return tuple(out)


# -- quantifiers, modals and positions -----------------------------------------------------
class Mark(NamedTuple):
    """One force word bound to the words it governs."""

    family: str  # quantifier, modal, position, limit
    cls: str
    start: int
    end: int
    anchor: frozenset[str]  # the keys it binds
    clause: int
    word: str  # as written
    limiting: bool = False  # a qualifier a restatement must keep (limit family)
    part: tuple[str, str] | None = None  # a count's (number, of how many) ("3 of 4")
    head: str | None = None  # the first key after it (a modal's verb)
    ban: bool = False  # a modal that forbids its action ("must not", "is forbidden to")


def _bind(items: tuple[_Item, ...], k: int, step: int, text: str, *, lenient: bool
          ) -> tuple[str, ...]:
    """Keys right after (``step`` 1) or before (-1) ``items[k]``, inside its clause.

    Strict binding reads a noun phrase ("most regional workspaces", "one receipt from
    ...") across light words only; lenient binding reads a modal's verb and object ("must
    be enabled for imports") across any function word, within a short window. Nearest
    first.
    """
    out: list[str] = []
    j = k + step
    prev = items[k]
    seen = 0
    while 0 <= j < len(items) and len(out) < _ANCHOR_SIZE and seen < _MODAL_WINDOW:
        it = items[j]
        gap = _gap(text, it, prev) if step < 0 else _gap(text, prev, it)
        if _BREAK.search(gap) or "," in gap or it.word in _COORDINATORS:
            break
        if it.key is not None:
            out.append(it.key)
        elif it.force or not (lenient or it.word in _LIGHT):
            break
        prev = it
        seen += 1
        j += step
    return tuple(out)


def _read(sent: lex.Sentence, items: tuple[_Item, ...], k: int) -> tuple[str, str, int] | None:
    """``(family, class, last item)`` of a force word starting at ``items[k]``, if any."""
    it = items[k]
    word = it.word
    prev = items[k - 1].word if k else ""
    nxt = items[k + 1].word if k + 1 < len(items) else ""
    if it.literal:
        if it.key is not None:
            return None
        if word in _QUANTIFIERS:
            if word == "one" and prev in _ONE_PRONOUN:
                return None
            return "quantifier", _QUANTIFIERS[word], k  # "one", "single" read as numbers
        return ("position", "first", k) if prev != "at" else None
    if (word, nxt) in _MODAL_PAIRS:
        return "modal", _MODAL_PAIRS[(word, nxt)], k + 1
    if (nxt in ("to", "from") and lex.STATE_OF.get(word) == ("allow", False)
            and lex.state_participle(word) and k + 2 < len(items)
            and items[k + 2].word not in _LIGHT and not items[k + 2].literal):
        return "modal", "ban", k + 1  # not "forbidden to the public"
    if word in _BANS and (nxt == "de" or _INFINITIVE.match(nxt)):
        return "modal", "ban", k + (nxt == "de")
    if word in _MODAL_TO and nxt == "to":
        return "modal", _MODAL_TO[word], k + 1
    if word in _MODALS:
        if prev in _COURTESY:
            return None
        if word == "may" and sent.text[it.start:it.end] == "May" and k:
            return None  # the month
        return "modal", _MODALS[word], k
    if word in _POSITIONS:
        if prev == "at" or (word == "first" and nxt == "of"):
            return None  # "at first", "at last", "first of all"
        return "position", _POSITIONS[word], k
    if word in _ONE_AFTER_ARTICLE and prev in _ARTICLES:
        return "quantifier", "one", k
    if word in _QUANTIFIERS:
        if word == "most" and prev in ("at", "the", "a", "an"):
            return None  # "at most 3" is a bound, "the most recent" a superlative
        if word == "many" and prev in ("how", "so", "too", "as"):
            return None
        if word == "one" and prev in _ONE_PRONOUN:
            return None  # "no one", "the one that ...": a pronoun
        if word == "all" and prev == "at":
            return None
        return "quantifier", _QUANTIFIERS[word], k
    return None


@lru_cache(maxsize=4096)
def marks(sent: lex.Sentence) -> tuple[Mark, ...]:
    """Quantifiers, modals and positions of ``sent``, each with the keys it binds."""
    items = _items(sent)
    text = sent.text
    quals = [(q.start, q.end) for q in scope.qualifiers(sent)]
    # "Every week" qualifies the time. It does not compete with the number
    # of reports in "write two reports weekly".
    periods = {r.start for r in timing.recurrences(text)} if any(
        it.word in ("each", "every") for it in items) else set()
    coordinated = {p for g in groups(sent) for p in g.items}
    out: list[Mark] = []
    k = 0
    while k < len(items):
        it = items[k]
        read = _read(sent, items, k)
        if read is None and it.word in _CORRELATIVE_QUANTIFIERS and not it.literal:
            nxt = _member(items, k, 1, text)
            if nxt is not None and nxt not in coordinated:
                read = ("quantifier", _CORRELATIVE_QUANTIFIERS[it.word], k)
        if read is None and it.literal and it.key is not None and it.key.startswith("num:"):
            read = ("quantifier", "count", k)  # "2 receipts"
        if (read is None or any(a <= it.start < b for a, b in quals)
                or (it.word in ("each", "every") and it.start in periods)):
            k += 1  # "most of the time", "every time": a qualifier (support_scope)
            continue
        family, cls, last = read
        after = _bind(items, last, 1, text, lenient=family == "modal")
        if family in ("modal", "position"):
            # Both sides: "is optional for the importer" and "for the importer, the flag
            # is optional"; "the first stage" and "run the stage first".
            before = _bind(items, k, -1, text, lenient=family == "modal")
            anchor = frozenset(after) | frozenset(before)
        else:  # a quantifier or a count binds the noun after it, or nothing
            anchor = frozenset(after)
        part, whole = _part(items, k) if cls == "count" else (None, None)
        if anchor:
            out.append(Mark(family, cls, it.start, items[last].end, anchor,
                            _clause_at(sent, it.start), text[it.start:items[last].end],
                            part=part, head=after[0] if after else None,
                            ban=family == "modal" and _forbids(sent, items, k, last, cls)))
        k = max(last, whole or 0) + 1  # "3 of the 4 checks": 4 is the whole, not a count
    return tuple(out)


def _forbids(sent: lex.Sentence, items: tuple[_Item, ...], k: int, last: int, cls: str
             ) -> bool:
    """The modal at ``items[k:last + 1]`` forbids its action.

    A ban word does ("is forbidden to send"), and so does a negated permission ("is not
    allowed to send") or an English obligation with "not" after it ("must not send").
    "Does not have to send" lifts an obligation, "is allowed not to send" grants a
    permission and "cannot send" may report an inability: none of them is a ban.
    """
    it = items[k]
    if cls == "ban" or it.word in _MUST_NOT_WORDS:
        return True
    if it.word in _PERMITS:
        return _negated(sent, it)
    nxt = items[last + 1] if last + 1 < len(items) else None
    return (it.word in _MUST_NOT and nxt is not None and nxt.word in ("not", "never")
            and not _negated(sent, it))


def _part(items: tuple[_Item, ...], k: int) -> tuple[tuple[str, str], int | None]:
    """A count's ``(number, whole)`` and the whole's position: "3 of the 4 checks" is
    (("3", "4"), position of 4), "3 checks" (("3", ""), None)."""
    number = (items[k].key or "")[4:]
    j = k + 1
    if j < len(items) and items[j].word == "out" and j + 1 < len(items) and (
            items[j + 1].word == "of"):
        j += 1
    if j < len(items) and items[j].word == "of":
        j += 1
        while j < len(items) and items[j].word in _LIGHT and not items[j].literal:
            j += 1
        if j < len(items) and items[j].literal and (items[j].key or "").startswith("num:"):
            return (number, (items[j].key or "")[4:]), j
    return (number, ""), None


def _share(part: tuple[str, str] | None, cls: str) -> bool:
    """A count names this part of its whole: "3 of 4" is most, "4 of 4" all, "1" one."""
    number, whole = part or ("", "")
    try:
        n = Fraction(number)
        m = Fraction(whole) if whole else None
    except (ValueError, ZeroDivisionError):
        return cls == "some"
    if cls == "some":
        return n > 0
    if cls == "one":
        return n == 1
    if m is None or m <= 0:
        return False
    if cls == "most":
        return 2 * n > m
    return cls == "all" and n == m


@lru_cache(maxsize=4096)
def _limits(sent: lex.Sentence) -> tuple[Mark, ...]:
    """The qualifiers of ``sent`` bound to the keys of their own clause."""
    out = []
    for q in scope.qualifiers(sent):
        clause = _clause_at(sent, q.start)
        out.append(Mark("limit", q.cls, q.start, q.end, _own_keys(sent, clause), clause,
                        sent.text[q.start:q.end], q.limiting))
    return tuple(out)


# -- comparison ----------------------------------------------------------------------------
class Shift(NamedTuple):
    """A force word a statement exchanged, dropped or added (see :func:`shifts`)."""

    kind: str  # exchange, dropped, added
    family: str  # choice, quantifier, modal, position, limit
    words: tuple[str, ...]  # the words concerned, as written


_ADDED_LIMITS = frozenset({"only", "partial", "temporary", "permanent"})


def _prescribes(sent: lex.Sentence) -> bool:
    return (sent.directive or sent.request or lex.instructs(sent) or scope.prescribes(sent)
            or "required" in scope.modality(sent))


def _describes(sent: lex.Sentence) -> bool:
    """A plain description or report: no rule, request, expectation, question or hedge."""
    return sent.asserted and not _prescribes(sent) and "expected" not in scope.modality(sent)


def _opens(sent: lex.Sentence, verb: str | None) -> bool:
    """``sent`` instructs with ``verb``: no word or value precedes it in its clause.

    "Rotate the keys every month" and "Every month, rotate the keys" open with the verb a
    modal governed elsewhere ("operators may rotate the keys"); "the importer skips empty
    rows" puts a subject before it. Read on structure, not on a list of verbs.
    """
    if verb is None:
        return False
    items = _items(sent)
    text = sent.text
    for j, it in enumerate(items):
        if it.key != verb:
            continue
        opens = True
        for back in range(j - 1, -1, -1):
            gap = _gap(text, items[back], items[back + 1])
            if _BREAK.search(gap) or "," in gap:
                break  # the clause starts here
            if items[back].key is not None:
                opens = False  # a subject or another word comes first
                break
        if opens:
            return True
    return False


def _counted(sent: lex.Sentence, anchor: frozenset[str]) -> bool:
    """An article or the number 1 right before the bound words ("a receipt", "1 receipt")."""
    items = _items(sent)
    for j, it in enumerate(items):
        if it.key not in anchor:
            continue
        for back in items[max(0, j - 3):j]:
            if back.word in _ARTICLES or back.key == "num:1" or (
                    back.force and _QUANTIFIERS.get(back.word) == "one"):
                return True
    return False


def _compatible(family: str, a: Mark, b: Mark) -> bool:
    if family == "modal" and a.ban and b.ban:
        # A shared actor and object cannot turn a ban on deleting
        # something into a ban on sharing it.
        # A bare "allowed" can govern a noun ("allowed guest tokens")
        # that moves in a passive. Compare bans on an explicit action.
        return (a.cls == b.cls == "may" or not (a.head and b.head) or a.head == b.head)
    if family == "modal" and a.cls == b.cls == "must" and a.ban != b.ban:
        return False  # lifting an obligation ("does not have to") is no ban ("must not")
    if a.cls == b.cls:
        return True  # two counts: their values are the literal check's to compare
    if family == "quantifier":
        # A count may be named by the part it is of its whole ("3 of 4 checks" are most
        # checks, "2 receipts" some receipts), never by a part it is not.
        if a.cls == "count":
            return _share(a.part, b.cls)
        return b.cls == "count" and _share(b.part, a.cls)
    if family == "limit":
        return not (b.cls in scope.OPPOSED.get(a.cls, ())
                    or a.cls in scope.OPPOSED.get(b.cls, ()))
    return False


def _paired(mark: Mark, others: list[Mark]) -> list[Mark]:
    """The marks of the other sentence bound to most of the same words."""
    best, out = 0, []
    for other in others:
        shared = len(mark.anchor & other.anchor)
        if shared > best:
            best, out = shared, [other]
        elif shared and shared == best:
            out.append(other)
    return out


def _own_position(said: list[Mark], cites: list[Mark]) -> bool:
    """Each stated position word restates a cited one of its own class bound as closely.

    "planned to deliver the first parcel but delivered the last parcel" binds "first" and
    "last" to the same words, each describing its own object: "delivered the last parcel"
    restates the second, not an exchange of the first. Which object the action reached is
    left to :mod:`aitopsy.policy.support_intent`. Where the cited sentence names only the
    other class ("the first stage" for "the last stage") this never holds."""
    return all(any(_compatible("position", p, m) for m in _paired(p, cites)) for p in said)


def _dropped(family: str, mark: Mark, stated: lex.Sentence) -> bool:
    if family == "quantifier":
        return mark.cls in _LIMITING and not (
            mark.cls == "one" and _counted(stated, mark.anchor))
    if family == "modal":
        if _opens(stated, mark.head):
            return mark.cls == "may"  # Permission alone cannot support an imperative.
        return _describes(stated)
    if family == "limit":
        return mark.limiting
    return False  # a position word left out is left to the subject checks


def _added(family: str, mark: Mark, cited: lex.Sentence) -> bool:
    if family == "quantifier":
        return mark.cls in _INVENTED and not (mark.cls == "one" and _counted(cited, mark.anchor))
    if family == "modal":
        # A description of what someone did or does grants no permission or ability and
        # states no ban ("does not send" is not "cannot send" or "is forbidden to send").
        # A ban may restate a rule ("Do not send"). A requirement is also checked by
        # support._modality_problem.
        if mark.cls == "ban":
            return not _prescribes(cited)
        if mark.cls != "may":
            return False
        word = mark.word.casefold()
        if word in {"allowed", "permitted"} and _keys(cited).has(lex.stem(word)):
            return False  # "we never allow" -> "is never allowed"
        return (word not in _HEDGES or _prescribes(cited) or _opens(cited, mark.head))
    if family == "limit":
        return mark.cls in _ADDED_LIMITS
    return False


def _family(family: str, stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> None:
    pick = _limits if family == "limit" else marks
    said = [m for m in pick(stated) if m.family == family]
    cites = [m for m in pick(cited) if m.family == family]
    if not said and not cites:
        return
    if family == "modal" and cites:
        # A requirement inside the subject's description governs that
        # description alone. The speaker may quote the intact main clause,
        # even when the two clauses share a subject or an object.
        from aitopsy.policy import support_main_clause as main

        span = main.subject_span(cited)
        if span and all(span[0] <= m.start < span[1] for m in cites):
            if not said and main.omitted_description(stated, cited):
                return
            if said and not main.subject_span(stated):
                reading = main.reading(cited, evidence=True)
                for mark in said:
                    if (reading and mark.head and mark.head not in reading.words
                            and _keys(reading.core).has(mark.head)):
                        out.append(Shift("added", family, (mark.word,)))
                        return
    mine, theirs = _keys(stated), _keys(cited)
    for mark in cites:
        paired = _paired(mark, said)
        if paired:
            if not any(_compatible(family, p, mark) for p in paired) and not (
                    family == "position" and _own_position(paired, cites)):
                out.append(Shift("exchange", family, (paired[0].word, mark.word)))
            continue
        if family == "modal" and any(m.cls == mark.cls for m in said):
            continue  # kept, bound to reworded words
        if (any(mine.has(k) for k in mark.anchor) and _restated(cited, mark.clause, mine)
                and _dropped(family, mark, stated)):
            out.append(Shift("dropped", family, (mark.word,)))
    for mark in said:
        if _paired(mark, cites) or (family == "modal" and any(
                m.cls == mark.cls for m in cites)):
            continue
        if (any(theirs.has(k) for k in mark.anchor) and _restated(stated, mark.clause, theirs)
                and _added(family, mark, cited)):
            out.append(Shift("added", family, (mark.word,)))


# -- values --------------------------------------------------------------------------------
class _Value(NamedTuple):
    """A number or quantity bound to what it counts and to the words that govern it."""

    lit: lex.Literal
    word: str  # as written
    anchor: frozenset[str]  # the counted noun after it, the action or subject before it
    clause: int
    verb: str | None = None  # the action it counts, else the nearest word before it
    definite: bool = False  # names a known set ("the 2 workers") rather than counting
    rate: bool = False  # part of a frequency ("once a month", "every two weeks")
    instructed: bool = False  # ``verb`` is the instruction opening its clause (:func:`_action`)
    repeated: bool = False  # occurrences of an action, distinct from a count of its objects
    negated: bool = False
    act: str | None = None  # the action a repeated count measures (:func:`_reported_act`)
    times: frozenset[str] = frozenset()  # the times of its clause ("on Monday"), if repeated


def _governs(items: tuple[_Item, ...], k: int, text: str, *, repeated: bool) -> tuple[str, ...]:
    """Keys before ``items[k]`` in its clause: the verb, complement or subject it completes.

    Reads across modals, negation and other function words ("the delay ... must not be
    zero", "the report was filed twice"), within a short window; another value or a
    coordinator ends it, so a value never borrows a neighbouring value's words; so does a
    table cell's pipe ("Port 1 for a.example | Port 2 for b.example").
    """
    out: list[str] = []
    j, prev, seen = k - 1, items[k], 0
    while j >= 0 and len(out) < _ANCHOR_SIZE and seen < _MODAL_WINDOW:
        it = items[j]
        gap = _gap(text, it, prev)
        if _BREAK.search(gap) or "," in gap or "|" in gap or it.word in _COORDINATORS:
            break
        if it.literal and _value_literal(it.key):
            if not repeated:
                break
            # "account 7 twice": keep the counted object, not its numeric label.
        elif it.key is not None:
            out.append(it.key)
        prev, seen, j = it, seen + 1, j - 1
    return tuple(out)


_DEFINITE = _words("the these those this that our your their its his her my")
# A value after these, or before a rate ("a month"), states how often: the time checks'.
_RATE = _words("every each per")
_ACTION_WINDOW = 8  # items read back from a count to the action opening its clause


def _instructing(sent: lex.Sentence, items: tuple[_Item, ...], j: int, text: str,
                 repeated: bool) -> bool:
    """``items[j]`` reads as a bare verb taking a determined object ("Probe the link").

    A finite form ("stamped", "sent", "tests") reports or names a subject instead.
    An explicit occurrence can also follow a bare object or a path ("retry uploads twice").
    """
    it, nxt = items[j], items[j + 1] if j + 1 < len(items) else None
    if it.literal or nxt is None:
        return False
    if slots._finite(sent.tokens[it.index]) or _BREAK.search(_gap(text, it, nxt)):
        return False
    if repeated and nxt.literal:
        return it.key is not None or (it.word not in _LIGHT
                                      and sent.literals[nxt.index].kind in lex.ANCHOR_KINDS)
    if it.key is None or nxt.literal:
        return False
    return (nxt.word in _DEFINITE or nxt.word in _ARTICLES
            or (repeated and nxt.key is not None and not slots._past(sent.tokens[nxt.index])))


_QUESTION_OPENING = 3  # "could you", "can we please": function words before a request
# Words that end an object phrase: what follows is a place, a time or a purpose, not the
# action's object ("lock the room in src/rooms.py after 6 pm" counts no locking).
_OBJECT_ENDS = slots._PREPOSITIONS | _words("after before until till since")


def _opener(sent: lex.Sentence, items: tuple[_Item, ...], j: int, k: int) -> int:
    """Position of the first word of the clause starting at ``items[j]``: in a question or
    a request, past a few leading function words ("Could you rinse ...")."""
    if sent.question or sent.request:
        stop = min(k, j + _QUESTION_OPENING)
        while j < stop and items[j].key is None and items[j].word not in _LIGHT:
            j += 1
    return j


def _action(sent: lex.Sentence, items: tuple[_Item, ...], k: int, text: str,
            repeated: bool) -> _Item | None:
    """The instruction a count at ``items[k]`` repeats: the bare verb opening its clause.

    "Ping the health endpoint three times" counts pings, not the endpoint: the action is
    traced back across the object, its modifiers or an adverb, within
    :data:`_ACTION_WINDOW` items, to the start of its clause (punctuation, a coordinator
    or the sentence's start). A preposition or a value ends the object first unless
    counting repetitions ("for the client twice"). A clause opening with a subject
    ("the clerk stamped ...", "we probe ...") or a finite verb has no action. A command after a
    coordinator counts only where the sentence opens with one too.
    """
    j = k - 1
    while j >= 0:
        it = items[j]
        gap = _gap(text, it, items[j + 1])
        if _BREAK.search(gap) or "," in gap or it.word in _COORDINATORS:
            break
        if k - j > _ACTION_WINDOW or (not repeated and (it.literal or it.word in _OBJECT_ENDS)):
            return None
        j -= 1
    start = _opener(sent, items, j + 1, k)
    if start >= k or not (_instructing(sent, items, start, text, repeated)
                          or _plain_command(sent, items, start, k, text)):
        return None
    if j >= 0 and items[j].word in _COORDINATORS and not _instructing(
            sent, items, _opener(sent, items, 0, k), text, repeated):
        return None  # "the clerk opens the ledger and stamps ..." shares a subject
    return items[start]


# Particles a command may take before its object ("try out the ...", "use up the ...").
_PARTICLES = _words("out up off down away back over")
# Function words that never open an instruction, whatever follows them.
_NOT_VERBS = (_LIGHT | frozenset(_COORDINATORS) | frozenset(_CORRELATIVES) | _FORCE_WORDS
              | slots._PREPOSITIONS | _OBJECT_ENDS | _COURTESY
              | _words("then so thus also now here there still not no never"))


def _keyless_verb(sent: lex.Sentence, items: tuple[_Item, ...], j: int, text: str) -> int:
    """``items[j]`` is a verb the analysis reads as a function word ("Try", "Use", "Keep")
    opening its sentence or clause before a determined object, past one particle: the
    position of that determiner, else 0.

    Read on structure only: the first word of the sentence or of a clause after a comma
    ("In src/x.py, try ..."), past rule adverbs ("Only use ..."); a bare form (no finite
    or "-ing" form), no closed-class word, and an article, a determiner or "both"/"all"
    next.
    """
    it = items[j] if 0 <= j < len(items) else None
    if (it is None or it.literal or it.key is not None or not it.word.isalpha()
            or it.word in _NOT_VERBS or it.word.endswith("ing")
            or slots._finite(sent.tokens[it.index])):
        return 0
    b = j - 1
    while b >= 0 and not items[b].literal and items[b].word in _RULE_ADVERBS and not (
            _BREAK.search(_gap(text, items[b], items[b + 1]))
            or "," in _gap(text, items[b], items[b + 1])):
        b -= 1
    if b < 0:
        if text[:items[b + 1].start].strip(" -*•>#`'\"("):
            return 0
    elif not ("," in _gap(text, items[b], items[b + 1])
              or _BREAK.search(_gap(text, items[b], items[b + 1]))):
        return 0
    n = j + 1
    if n < len(items) and items[n].word in _PARTICLES and not items[n].literal:
        n += 1
    if n >= len(items) or items[n].literal or _BREAK.search(_gap(text, items[n - 1], items[n])):
        return 0
    nxt = items[n].word
    opens = nxt in _DEFINITE or nxt in _ARTICLES or nxt in _CORRELATIVES or nxt in _QUANTIFIERS
    return n if opens else 0


def _plain_command(sent: lex.Sentence, items: tuple[_Item, ...], j: int, k: int,
                   text: str) -> bool:
    """A sentence opening with :func:`_keyless_verb` whose words up to ``items[k]`` are an
    object phrase: content words that are no finite verb, light words and particles.
    "Then the transfer ran twice" or "So it will retry twice" report instead."""
    n = _keyless_verb(sent, items, j, text)
    if not n or n >= k:
        return False
    for it in items[n:k]:
        if it.literal:
            continue
        if it.key is not None:
            if slots._finite(sent.tokens[it.index]) and not (
                    it.word.endswith("s") and not it.word.endswith("ed")):
                return False  # "retried", "ran": a report; a plural noun stays an object
            continue
        if it.word not in _LIGHT and it.word not in _OBJECT_ENDS:
            return False
    return True


def _value_literal(key: str | None) -> bool:
    return key is None or key.startswith(("num:", "qty:"))


@lru_cache(maxsize=4096)
def _values(sent: lex.Sentence, bounds: bool = False) -> tuple[_Value, ...]:
    """Numbers and quantities of ``sent`` (read as evidence reads them), each bound.

    A bound ("at most 3") is the literal check's, and read here only with ``bounds`` (a
    restatement that keeps a count as a bound has not left it out); the pronoun "one"
    ("no one", "the one that ...") counts nothing.
    """
    items = _items(sent)
    text = sent.text
    out: list[_Value] = []
    for k, it in enumerate(items):
        if not it.literal or not _value_literal(it.key):
            continue
        lit = sent.literals[it.index]
        if lit.kind not in ("number", "quantity") or (lit.cmp and not bounds):
            continue
        if it.word == "one" and k and items[k - 1].word in _ONE_PRONOUN:
            continue
        counted = it.word in lex.qty.COUNT_WORDS
        timed = counted and lex.qty._rate_after(text, it.end)
        repeated = lit.kind == "number" and not timed and (counted or (
            k + 1 < len(items) and items[k + 1].word in {"time", "times"}))
        before = _governs(items, k, text, repeated=repeated)
        # "times" says what the number means. The words of the action must
        # still identify it after the whole phrase "three times" is removed.
        after = () if repeated and before else _bind(items, k, 1, text, lenient=False)
        head = _action(sent, items, k, text, repeated)
        action = head.key if head else None
        anchor = frozenset(after) | frozenset(before) | frozenset((action,) if action else ())
        if anchor:
            definite = k > 0 and items[k - 1].word in _DEFINITE and not _gap(
                text, items[k - 1], it).strip()
            rate = timed or (k > 0 and items[k - 1].word in _RATE) or (
                k + 1 < len(items) and items[k + 1].literal
                and sent.literals[items[k + 1].index].kind == "per")
            verb = action or (before[0] if before else None)
            act = (action or _reported_act(sent, items, k, text)) if repeated else None
            times = timing.times_at(sent, lit.start) if repeated else frozenset()
            out.append(_Value(lit, text[it.start:it.end], anchor, _clause_at(sent, it.start),
                              verb, definite, rate, head is not None, repeated,
                              sent.literal_negated[it.index], act, times))
    return tuple(out)


# Particles that change what a reported action is ("logged in" is not "logged out").
_ACT_PARTICLES = _PARTICLES | _words("in on")


def _act_of(sent: lex.Sentence, items: tuple[_Item, ...], j: int) -> str:
    """The verb at ``items[j]`` with a particle written between it and its count."""
    stem = sent.tokens[items[j].index].stem or items[j].word
    nxt = items[j + 1] if j + 1 < len(items) else None
    if nxt is not None and not nxt.literal and nxt.word in _ACT_PARTICLES:
        return f"{stem} {nxt.word}"
    return stem


def _reported_act(sent: lex.Sentence, items: tuple[_Item, ...], k: int, text: str
                  ) -> str | None:
    """The reported verb an occurrence count at ``items[k]`` measures, else ``None``.

    The nearest past form ("ran", "stamped") read back within its clause, across its
    object ("tested the scheduler 8 times"), within :data:`_ACTION_WINDOW` items; a
    present "-s" form counts after a subject, not after a determiner ("the workers").
    The subject, file or day a report shares belongs to every action it reports.
    """
    j, prev = k - 1, items[k]
    while j >= 0 and k - j <= _ACTION_WINDOW:
        it = items[j]
        gap = _gap(text, it, prev)
        if _BREAK.search(gap) or "," in gap or "|" in gap or it.word in _COORDINATORS:
            return None
        if not it.literal and it.word.isalpha():
            tok = sent.tokens[it.index]
            if slots._past(tok) or (slots._finite(tok) and j and items[j - 1].key is not None
                                    and items[j - 1].word not in _DEFINITE):
                return _act_of(sent, items, j)
        prev, j = it, j - 1
    return None


def _acts(sent: lex.Sentence) -> dict[int, str]:
    """The action of each occurrence count of ``sent``, by its offset."""
    return {v.lit.start: v.act for v in _values(sent) if v.act}


def _bare_once(sent: lex.Sentence) -> frozenset[str]:
    """Actions of ``sent`` a "once" the analysis reads as no value follows ("failed once
    but ..."): the statement may keep that count, and may not replace it."""
    items, out = _items(sent), set()
    for j in range(1, len(items)):
        it = items[j]
        if it.literal or it.word != "once" or _BREAK.search(_gap(sent.text, items[j - 1], it)):
            continue
        before = items[j - 1]
        if not before.literal and slots._past(sent.tokens[before.index]):
            out.add(_act_of(sent, items, j - 1))
    return frozenset(out)


def _same_value(a: _Value, b: _Value) -> bool:
    return a.lit.key == b.lit.key or lex.literal_matches(a.lit, b.lit)


def _invented_value(value: _Value, cited: lex.Sentence) -> bool:
    """A value word only evidence reads as one ("twice", "zero"), absent from ``cited``.

    "one" may stand for "a" (``one`` quantifiers compare it), but a new "once" counts the
    event (the conjunction in "once payroll closes" is read as no value at all). "zero"
    may restate a negation of its own words ("no copies"), never an unrelated one.
    """
    key = lex.evidence_number_key(value.word)
    if key is None:
        return False
    if key == "num:1":
        return value.word.casefold() == "once" and not value.rate
    return not (key == "num:0" and _negates(cited, value.anchor))


def _negates(sent: lex.Sentence, anchor: frozenset[str]) -> bool:
    """A word of ``anchor`` is negated in ``sent`` ("approved no requests")."""
    return any(neg and tok.stem in anchor for tok, neg in zip(sent.tokens, sent.negated,
                                                               strict=False))


def _zero(value: _Value) -> bool:
    amount = (value.lit.key or "").rsplit(":", 1)[-1]
    try:
        return Fraction(amount) == 0
    except (ValueError, ZeroDivisionError):
        return False


def _keeps_count(value: _Value, said: _Value) -> bool:
    """Keep the original count, including a ban on the next occurrence."""
    if _same_value(value, said):
        return True
    # "Must not sign twice" can also say "must not sign more than once".
    bound = said.lit.written or ""
    return (said.lit.cmp == "gt" and not value.lit.cmp
            and len(bound) < 20 and bound.isdecimal()
            and str(int(bound) + 1) == value.lit.written
            and value.negated and said.negated)


def _dropped_values(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> None:
    """A cited zero, or a count a rule or an instruction binds to its action or object
    ("print two labels": the verb opens its clause, :func:`_opens`), left out.

    Leaving out "zero" turns a nothing into a positive report ("approved zero requests"
    is not "approved requests"), and leaving out a rule's count widens it ("must not sign
    it twice" is not a ban on signing it, "must check it twice" no open-ended duty). A
    positive count of a past or present report is secondary material and may go ("filed
    12 forms" supports "filed forms"), and so may a rule's count that only names a known
    set ("restart the 2 workers"); a rule's bound ("at most 3 copies") may not. The value
    counts only where the statement restates
    its own words and clause, keeps no value or bound for them, and restates no other
    cited value as well (a separate fact of another clause); a negation of the same words
    keeps a zero ("approved no requests").
    """
    cites = _values(cited, bounds=True)
    if not cites:
        return
    said = _values(stated, bounds=True)
    bound_at = {v.lit.start: v.anchor for v in said}  # a stated value bound to other words
    mine = _keys(stated)
    hits = [frozenset(k for k in v.anchor if mine.has(k)) for v in cites]
    rule = _prescribes(cited)
    kept = {v.lit.start for o in said if o.repeated for v in _paired_values(o, cites)
            if _keeps_count(v, o)}
    for value, hit in zip(cites, hits, strict=True):
        zero = _zero(value)
        bound = not (value.definite or value.rate) and (
            rule or value.instructed or _opens(cited, value.verb))
        if not (zero or bound) or len(hit) < min(2, len(value.anchor)):
            continue
        if not _restated(cited, value.clause, mine):
            continue
        if value.repeated and bound:
            # A matching number on an object or a neighbouring action
            # cannot supply this occurrence. Pair in the claimed direction
            # so that "review the invoice twice" cannot also count the draft.
            if value.lit.start not in kept:
                out.append(Shift("dropped", "quantifier", (value.word,)))
            continue
        if _paired_values(value, said):
            continue
        if any((lit.key == value.lit.key or lex.literal_matches(value.lit, lit))
               and (lit.start not in bound_at or bound_at[lit.start] & value.anchor)
               for lit in stated.literals):
            continue  # kept, moved away from its words ("For 30 seconds, disable ...")
        if value.lit.key == "num:1" and value.word.casefold() != "once" and _counted(
                stated, hit):
            continue  # "a backup copy" for "one backup copy"
        if any(len(h) >= len(hit) for o, h in zip(cites, hits, strict=True)
               if o.lit.key != value.lit.key):
            continue  # the statement may restate the other value's fact
        if zero and _negates(stated, hit) and not _negates(cited, hit):
            continue  # "no requests" for "zero requests", not a ban the cited rule states
        out.append(Shift("dropped", "quantifier", (value.word,)))


class _Target(NamedTuple):
    start: int
    end: int
    head: tuple[str, ...]  # number position and noun in "3 books" or "crate 7"
    place: tuple[str, ...]  # preposition and recipient, place or file


_COUNTED_KINDS = frozenset({"number", "ordinal", "quantity"})


@lru_cache(maxsize=2048)
def _numbered_targets(sent: lex.Sentence) -> dict[int, _Target]:
    """The noun and destination beside each number or quantity, in reading order.

    A quantity's unit is not the thing counted: its head is the dimension, then the
    measured thing after "of" ("9 GB of storage"), never a noun read before it.
    """
    items, text = _items(sent), sent.text
    out = {}
    for k, item in enumerate(items):
        lit = sent.literals[item.index] if item.literal else None
        if lit is None or lit.kind not in _COUNTED_KINDS:
            continue
        lo, j = k, k + 1
        measured = lit.kind == "quantity"
        head = ["#quantity:" + str(lit.dim) if measured else "#" + lit.kind]
        if (measured and j + 1 < len(items) and items[j].word == "of" and items[j + 1].key
                and not items[j + 1].literal):
            j += 1  # "of" introduces the measured thing, read as the head's noun
        first = j
        while j < len(items) and j - first < slots._MAX_SIDE:
            tok = items[j]
            # A count may measure a container. Its contents distinguish two
            # amounts even if both containers are called "boxes".
            if (j > first and tok.word == "of" and j + 1 < len(items)
                    and items[j + 1].key and not items[j + 1].literal
                    and not _gap(text, items[j - 1], tok).strip()
                    and not _gap(text, tok, items[j + 1]).strip()):
                head.append("of")
                j += 1
                tok = items[j]
            if tok.literal or not tok.key or _gap(text, items[j - 1], tok).strip():
                break
            head.append(tok.key)
            j += 1
        if j == k + 1 and not measured:
            if not k or items[k - 1].literal or _gap(text, items[k - 1], item).strip():
                continue
            noun = items[k - 1].key
            if not noun:
                continue
            lo -= 1
            head.insert(0, noun)
        if lo and items[lo - 1].word in _DEFINITE:
            lo -= 1
        last_word = items[j - 1] if j - first > 1 else None
        place = []
        if j < len(items) and (items[j].word == "to" or items[j].word in slots._PREPOSITIONS):
            place.append(items[j].word)
            j += 1
            for tok in items[j:j + _MODAL_WINDOW]:
                if (_gap(text, items[j - 1], tok).strip() or tok.word in _COORDINATORS
                        or tok.word in _OBJECT_ENDS or tok.word == "to"
                        or (tok.literal and sent.literals[tok.index].kind not in lex.ANCHOR_KINDS)):
                    break
                if tok.word not in _DEFINITE | _ARTICLES:
                    place.append(tok.key or tok.word)
                j += 1
        # A manner after the counted noun distinguishes members just
        # like a location. "Four tests locally and two tests on CI"
        # gives both sets a scope, even if a common path follows.
        if (last_word is not None and last_word.word.endswith("ly")
                and (not place or _closing(tuple(place)))):
            place = ["manner", head.pop()]
        out[item.start] = _Target(items[lo].start, items[j - 1].end, tuple(head), tuple(place))
    return out


@lru_cache(maxsize=2048)
def assigned_numbers(stated: lex.Sentence, cited: lex.Sentence) -> dict[int, frozenset[int]]:
    """Match counts to the list members one shared action governs, by item and place.

    In "send 3 books to Sam and 4 books to Mary" or "bake 12 muffins and 4 loaves" the
    shared action cannot distinguish the numbers: each stated count, word number or
    quantity maps to the cited members whose counted noun (or measured thing) and
    recipient, price or place it restates. A list is a run of members with only commas or
    a conjunction between them (an intervening verb ends it), opened by the same words as
    the statement's own list (the whole lead, or its clause's tail). A single destination
    at the end applies to the whole list; a closing file path after members with their
    own destinations belongs to none of them. A head or place the statement does not
    restate constrains nothing (a valid shortening keeps the rest).
    """
    group = _numbered_targets(cited)
    if len(group) < 2:
        return {}
    mine = _numbered_targets(stated)
    if not mine:
        return {}
    lists = [run for run in _runs(cited, group) if len(run) > 1]
    out: dict[int, frozenset[int]] = {}
    for own in _runs(stated, mine):
        lead = stated.text[:own[0][1].start].casefold().removeprefix("please ")
        for run in lists:
            before = cited.text[:run[0][1].start].casefold().removeprefix("please ")
            if lead != before and not (lead.strip() and before.endswith(lead) and (
                    len(before) == len(lead) or not before[-len(lead) - 1].isalnum())):
                continue
            places = _list_places(run)
            for start, m in own:
                heads = [s for (s, t) in run if _same_head(m.head, t.head)]
                placed = [s for (s, _), p in zip(run, places, strict=True) if m.place == p]
                found = set(s for s, _ in run)
                if heads:
                    found &= set(heads)
                if m.place and placed:
                    found &= set(placed)
                elif len(found) == len(run):
                    continue  # nothing restated tells the members apart
                out[start] = out.get(start, frozenset()) | frozenset(found)
    return out


def _runs(sent: lex.Sentence, group: dict[int, _Target]) -> list[list[tuple[int, _Target]]]:
    """Counted members joined by only a comma or a conjunction, in reading order."""
    runs: list[list[tuple[int, _Target]]] = []
    prev = None
    for start, target in group.items():
        gap = sent.text[prev.end:target.start].strip().casefold() if prev else ""
        if prev is None or not (gap == "," or gap.removeprefix(",").strip() in _AND):
            runs.append([])
        runs[-1].append((start, target))
        prev = target
    return runs


def numbered_lists(sent: lex.Sentence) -> dict[int, tuple[int, ...]]:
    """Offsets of counts governed together, indexed by the first count in each list."""
    return {run[0][0]: tuple(start for start, _ in run)
            for run in _runs(sent, _numbered_targets(sent)) if len(run) > 1}


def _closing(place: tuple[str, ...]) -> bool:
    return any(word.startswith("path:") for word in place)


def _list_places(run: list[tuple[int, _Target]]) -> list[tuple[str, ...]]:
    places = [t.place for _, t in run]
    if not any(places[:-1]):
        return [places[-1]] * len(places)  # one destination closes the whole list
    if _closing(places[-1]) and not all(_closing(p) for p in places if p):
        places[-1] = ()  # the file of the whole statement, not the last member's place
    return places


def omitted_count_scope(unit: lex.Sentence, sent: lex.Sentence, at: int) -> bool:
    """A location belongs to another counted member with a scope of its own."""
    groups = _numbered_targets(sent)
    if len(groups) < 2:
        return False
    selected = assigned_numbers(unit, sent)
    mine = _numbered_targets(unit)
    for run in _runs(sent, groups):
        if len(run) < 2 or not all(_list_places(run)):
            continue
        member = next((k for k, t in run if t.start <= at < t.end), None)
        if member is None or any(member in ids for ids in selected.values()):
            continue
        others = {s for s, t in run if t.place and t.place != groups[member].place}
        return any(len(ids) == 1 and ids <= others and
                   mine[k].place == groups[next(iter(ids))].place for k, ids in selected.items())
    return False


def _same_head(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """One head restates the other, perhaps with a suffix the list shares ("oak trees")."""
    return a[:len(b)] == b or b[:len(a)] == a


def _assigned_shifts(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]
                     ) -> tuple[dict[int, frozenset[int]], set[int]]:
    """Each stated count matched to its own list member (:func:`assigned_numbers`).

    A count kept from its own member is settled; one equal only to another member's count
    is borrowed, though the shared action binds the verb to the first member alone and a
    quantity without a noun (a duration, a size) may be bound to no words at all.
    """
    assignments = assigned_numbers(stated, cited)
    settled: set[int] = set()
    if not assignments:
        return assignments, settled
    counted = _numbered_targets(cited)
    for lit in stated.literals:
        linked = assignments.get(lit.start)
        if linked is None:
            continue
        own = [c for c in cited.literals if c.start in linked]
        if any(lex.literal_matches(lit, c) for c in own):
            settled.add(lit.start)
            continue
        other = [c for c in cited.literals if c.start in counted and lex.literal_matches(lit, c)]
        if other:
            out.append(Shift("exchange", "quantifier", (lit.surface, (own or other)[0].surface)))
            settled.add(lit.start)
    return assignments, settled


def _value_shifts(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> None:
    """A value the statement changed, borrowed from another clause or invented.

    Each stated value is paired with the cited values bound to most of its words ("must
    not be one" with "must not be zero", "filed once" with "filed twice", "two queues"
    with "one queue" rather than the leader's "two"); none of them equal is an exchange,
    and one of them equal is enough (a tie with a withdrawn value). Digits for words and
    the same quantity in other units are equal (:func:`aitopsy.policy.support_lex.
    literal_matches`). A value left out is compared by :func:`_dropped_values`: secondary
    material may go, a zero or a rule's or an instruction's count may not.
    """
    assignments, settled = _assigned_shifts(stated, cited, out)
    settled |= _member_shifts(stated, cited, out)
    said, cites = _values(stated), _values(cited)
    if not said:
        return
    theirs = _keys(cited)
    for value in said:
        if value.lit.start in settled:
            continue
        linked = assignments.get(value.lit.start)
        paired = [v for v in cites if v.lit.start in linked] if linked else []
        if not paired:
            paired = _paired_values(value, cites)
        if paired:
            if not any(_same_value(value, p) for p in paired):
                out.append(Shift("exchange", "quantifier", (value.word, paired[0].word)))
            continue
        if value.act and value.act in _bare_once(cited):
            if value.lit.key != "num:1":  # "failed once but ...": its count is one
                out.append(Shift("exchange", "quantifier", (value.word, "once")))
            continue
        if (any(theirs.has(k) for k in value.anchor)
                and _restated(stated, value.clause, theirs) and _invented_value(value, cited)):
            out.append(Shift("added", "quantifier", (value.word,)))


def _paired_values(value: _Value, others: tuple[_Value, ...]) -> list[_Value]:
    """The values of ``others`` bound to most of ``value``'s words.

    An occurrence count pairs with the counts of its own action where ``others`` state
    one: a subject, file, day or object they share is every action's, not the count's.
    An action repeated at other times pairs with the count of its own time where one shares
    it ("ran twice on Monday and ran 4 times on Friday": "ran 4 times on Monday" is the
    Monday count changed, never the Friday count kept).
    """
    own = [o for o in others if o.repeated and o.act == value.act] if value.act else []
    if value.times:
        same = own or [o for o in others if o.repeated and o.verb and o.verb == value.verb]
        dated = [o for o in same if o.times & value.times]
        if dated and len(dated) < len(same):
            own = dated
    best, out = 0, []
    for other in own or others:
        if value.repeated != other.repeated:
            continue
        shared = len(value.anchor & other.anchor)
        if shared > best:
            best, out = shared, [other]
        elif shared and shared == best:
            out.append(other)
    return out or own


# -- members: a value in its row, cell or list item, an amount under its label ------------------
# The boundaries of a row's members, strongest first: a line is already a sentence of its
# own, then a table cell or a semicolon, then a comma. A weaker one splits a span only
# where it still holds two values.
_MEMBER_SPLITS = (re.compile(r"[|;]"), re.compile(r","))
# "12 GB of 40 GB", "25 out of 90", "4 sur 20", "3 von 8", "5 de 9", "2 su 7": an amount
# and the total it is part of.
_PART_OF = re.compile(r"\s+(?:out\s+of|of|sur|von|de|di|su)(?:\s+(?:the|a|an))?\s+$")
_LABEL_SIZE = 3


class _Member(NamedTuple):
    value: lex.Literal
    names: frozenset[str]  # keys of its cell that no other cell of the sentence uses
    hosts: frozenset[str]  # the anchor literals (hosts, paths) among them
    words: frozenset[str]  # the other keys of its cell ("port")
    tag: frozenset[str]  # a label only this cell states before a colon ("Total: 64 GB")


def _amount(sent: lex.Sentence, it: _Item) -> lex.Literal | None:
    lit = sent.literals[it.index] if it.literal else None
    if lit is None or lit.kind not in ("number", "quantity") or lit.cmp or not lit.key:
        return None
    return lit


def _comparable(a: lex.Literal, b: lex.Literal) -> bool:
    return a.kind == b.kind and a.dim == b.dim


def _cells(sent: lex.Sentence) -> list[tuple[int, int]]:
    """Spans of ``sent`` that hold at most one value, or that no boundary splits further.

    Linear in the sentence: a separator inside a literal ("1,000", a path) never splits,
    and each level reads each character of the spans it splits once.
    """
    items, text = _items(sent), sent.text
    starts = [it.start for it in items if _amount(sent, it)]
    inside = bytearray(len(text) + 1)
    for it in items:
        if it.literal:
            inside[it.start:it.end] = b"\1" * (it.end - it.start)
    out: list[tuple[int, int]] = []
    todo = [(0, len(text), 0)]
    while todo:
        lo, hi, level = todo.pop()
        if (bisect.bisect_left(starts, hi) - bisect.bisect_left(starts, lo) < 2
                or level >= len(_MEMBER_SPLITS)):
            out.append((lo, hi))
            continue
        cuts = [m.start() for m in _MEMBER_SPLITS[level].finditer(text, lo, hi)
                if not inside[m.start()]]
        if not cuts:
            todo.append((lo, hi, level + 1))
            continue
        edges = [lo - 1, *cuts, hi]
        todo.extend((a + 1, b, level + 1) for a, b in pairwise(edges))
    return sorted(out)


def _closing_place(sent: lex.Sentence, items: tuple[_Item, ...], k: int) -> bool:
    """``items[k]`` is a host or path after a preposition that ends the sentence: the
    place of the whole statement ("... in src/ports.py."), not one member's name."""
    return (k == len(items) - 1 and k > 0 and items[k - 1].word in slots._PREPOSITIONS
            and not sent.text[items[k].end:].strip(" .|;,\t"))


@lru_cache(maxsize=2048)
def _members(sent: lex.Sentence) -> tuple[_Member, ...]:
    """Each value alone in its cell, with the words and literals naming that cell.

    A closing place is left out of a cell that has a host or path of its own. Words every
    cell repeats ("port") name no single member.
    """
    items = _items(sent)
    if not any(_amount(sent, it) for it in items):
        return ()
    starts = [it.start for it in items]
    cells: list[tuple[lex.Literal | None, set[str], set[str], set[str], frozenset[str]]] = []
    for lo, hi in _cells(sent):
        inside = range(bisect.bisect_left(starts, lo), bisect.bisect_left(starts, hi))
        values = [k for k in inside if _amount(sent, items[k])]
        named = [k for k in inside if items[k].key and not _amount(sent, items[k])]
        hosts = {k for k in named if items[k].literal
                 and sent.literals[items[k].index].kind in lex.ANCHOR_KINDS}
        # A closing place is never a member's own host. It names a cell only where
        # nothing else does ("port 9090 in src/b.py").
        closing = {k for k in hosts if _closing_place(sent, items, k)}
        hosts -= closing
        keys = {items[k].key for k in named if k not in closing and items[k].key}
        tag: frozenset[str] = frozenset()
        if len(values) == 1:
            label = _label(sent, items, values[0])
            keys |= label
            k = values[0]
            if k and ":" in _gap(sent.text, items[k - 1], items[k]):
                tag = label
        cells.append((_amount(sent, items[values[0]]) if len(values) == 1 else None, keys,
                      {items[k].key for k in hosts if items[k].key},
                      {items[k].key for k in closing if items[k].key}, tag))
    seen = Counter(key for cell in cells for key in cell[1])
    out = []
    for value, keys, hosts, closing, tag in cells:
        names = frozenset(k for k in keys if seen[k] == 1) or frozenset(closing)
        if value is not None and names:
            out.append(_Member(value, names, frozenset(hosts) & names,
                               frozenset(keys - names), tag & names))
    return tuple(out)


def _label(sent: lex.Sentence, items: tuple[_Item, ...], k: int) -> frozenset[str]:
    """The words a value at ``items[k]`` is stated under: the nearest word before it (a
    label before a colon, "Used: 12 GB", or a verb, "we store 12 GB") and the content words
    of its clause before that, read back across one label colon."""
    text, out, colon = sent.text, set(), False
    j, prev = k - 1, items[k]
    while j >= 0 and len(out) < _LABEL_SIZE:
        it, gap = items[j], _gap(text, items[j], prev)
        if gap.strip() == ":" and not colon and not out:
            colon = True
        elif _BREAK.search(gap) or "," in gap or "|" in gap:
            break
        if it.literal or it.word in _COORDINATORS:
            break
        if it.key is not None:
            out.add(it.key)
        elif not out and it.word.isalpha() and it.word not in _LIGHT | _FORCE_WORDS:
            out.add(it.word)  # "used", "have": a label the analysis reads as a stop word
        prev, j = it, j - 1
    return frozenset(out)


@lru_cache(maxsize=2048)
def _portions(sent: lex.Sentence) -> tuple[tuple[lex.Literal, lex.Literal, frozenset[str]], ...]:
    """Each amount stated as part of a total ("Used: 25 of 90 credits"), with its label."""
    items, text, out = _items(sent), sent.text, []
    for k in range(len(items) - 1):
        amount = _amount(sent, items[k])
        if amount is None:
            continue
        j = k + 1
        while j < len(items) and not items[j].literal and items[j].key is None and (
                items[j].start - items[k].end) < 16:
            j += 1
        total = _amount(sent, items[j]) if j < len(items) else None
        if (total is not None and _comparable(amount, total)
                and _PART_OF.search(" " + text[items[k].end:items[j].start].casefold())):
            label = _label(sent, items, k)
            if label:
                out.append((amount, total, label))
    return tuple(out)


def _member_shifts(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> set[int]:
    """A value moved to another member's row, cell or label, or a total stated as the amount.

    Each stated value alone in its cell is matched to the cited cells that its own words
    or literals name (:func:`_members`): one of them with an equal value settles it (digits
    and units as :func:`aitopsy.policy.support_lex.literal_matches` reads them); a value
    equal only to another member's is borrowed. A host or path naming a cited cell of
    another sentence (a table row) is that row's, so a value that row binds to another
    host, or a different value bound there to this host, is an exchange too. A labelled
    field ("Budget: $800 | Paid: $200") is :mod:`aitopsy.policy.support_fields`' to
    compare. An amount under a label ("Used: 12 GB of 40 GB") restated under the same
    label as its total is an exchange; restated as itself, it is settled. Returns the
    settled stated offsets. An exact restatement is not read at all.
    """
    settled: set[int] = set()
    if stated.text == cited.text:
        return settled
    theirs, portions = _members(cited), _portions(cited)
    # A shortening may keep the amount under its label and leave the total out: read the
    # other way, the stated total is then no value of its own ("Used: 25 credits").
    for amount, total, label in _portions(stated):
        if any(lab & label and _comparable(amount, lit) and lex.literal_matches(amount, lit)
               for lit, lab in _labels(cited)):
            settled |= {amount.start, total.start}
    if not theirs and not portions:
        return settled
    fielded = _fielded(stated, cited)
    stated_keys = _keys(stated)
    mine = {m.value.start: m for m in _members(stated)}
    my_acts, their_acts = _acts(stated), _acts(cited)
    for value, label in _labels(stated):
        if value.start in settled:
            continue
        for amount, total, cited_label in portions:
            if not label & cited_label or not _comparable(value, amount):
                continue
            if lex.literal_matches(value, amount):
                settled.add(value.start)
            elif lex.literal_matches(value, total):
                out.append(Shift("exchange", "quantifier", (value.surface, amount.surface)))
                settled.add(value.start)
        own_cell = mine.get(value.start)
        if (value.start in settled or own_cell is None
                or any(lo <= value.start < hi for lo, hi in fielded)):
            continue
        # A count of another action is no member of this one's, whatever file it shares.
        act = my_acts.get(value.start)
        found = _own_member(value, own_cell, tuple(
            m for m in theirs if not act or their_acts.get(m.value.start, act) == act),
            stated_keys)
        if found is None:
            continue
        settled.add(value.start)
        if found is not value:
            out.append(Shift("exchange", "quantifier", (value.surface, found.surface)))
    return settled


def _own_member(value: lex.Literal, own_cell: _Member, theirs: tuple[_Member, ...],
                stated_keys: _Keys) -> lex.Literal | None:
    """``value`` itself where a cited member of its own keeps it, the cited value it should
    have kept where it is borrowed or changed, else ``None`` (not compared).

    A cell named by another host or path is never this one's, whatever words they share.
    Its own host names a cell first, then its colon label ("Total:"), before any other
    word of the cell (a place the last cell carries for the whole row). One pass over
    the cited members.
    """
    names = own_cell.names | own_cell.words
    other: list[_Member] = []
    tiers: tuple[list[_Member], ...] = ([], [], [], [])  # host, label, words, unnamed
    for m in theirs:
        if not _comparable(value, m.value) or not all(
                stated_keys.has(w) or w in names for w in m.words):
            continue
        if m.hosts and own_cell.hosts and _same_kinds(own_cell.hosts, m.hosts):
            other.append(m)
        elif m.hosts & own_cell.hosts:
            tiers[0].append(m)
        elif m.tag & own_cell.tag:
            tiers[1].append(m)
        elif m.names & names:
            tiers[2].append(m)
        else:
            tiers[3].append(m)  # named by nothing it states: a borrowing candidate only
    level = next((n for n in range(3) if tiers[n]), 3)
    own = tiers[level] if level < 3 else []
    if any(lex.literal_matches(value, m.value) for m in own):
        return value
    rest = [m for tier in tiers[level + 1:] for m in tier
            if lex.literal_matches(value, m.value)]
    moved = [m for m in other if lex.literal_matches(value, m.value)]
    if (own and rest) or moved or level == 0:
        return (own or moved)[0].value
    if other and not own and not rest:
        return value  # only other hosts' values: its own row is left out
    return None


def _fielded(stated: lex.Sentence, cited: lex.Sentence) -> tuple[tuple[int, int], ...]:
    """Spans of the stated fields whose label a cited field states too, where
    :func:`aitopsy.policy.support_fields.moved_value` reports the move itself (as a
    ``value_binding``); a field it leaves alone is compared here."""
    theirs = {f.label for f in field_reads.fields(cited)}
    if not theirs or field_reads.moved_value(stated, (cited,)) is None:
        return ()
    size = len(stated.text)
    return tuple((f.start, f.end if f.end >= 0 else size)
                 for f in field_reads.fields(stated) if f.label in theirs)


@lru_cache(maxsize=2048)
def _labels(sent: lex.Sentence) -> tuple[tuple[lex.Literal, frozenset[str]], ...]:
    """Each number or quantity of ``sent``, with the words it is stated under."""
    items = _items(sent)
    return tuple((lit, _label(sent, items, k)) for k, it in enumerate(items)
                 if (lit := _amount(sent, it)))


def _same_kinds(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    """``mine`` and ``theirs`` hold different literals of one kind (two hosts, two paths)."""
    kind = {key.split(":", 1)[0] for key in mine}
    return not mine & theirs and bool(kind & {key.split(":", 1)[0] for key in theirs})


def _connecting(stated: lex.Sentence, members: tuple[str, ...]) -> tuple[str, str] | None:
    """Class and word of the coordination of ``stated`` joining ``members``, if any."""
    best, most = None, 0
    for other in groups(stated):
        shared = len(set(other.members) & set(members))
        if shared >= min(2, len(members)) and shared > most:
            best, most = other, shared
    if best is not None:
        return best.cls, best.word
    # A coordinator the stated sentence uses only ambiguously ("lectura o escritura").
    items = _items(stated)
    where = [j for j, it in enumerate(items) if it.member in members]
    if len(where) < 2:
        return None
    for j in range(min(where) + 1, max(where)):
        it = items[j]
        read = None if it.literal else (_COORDINATORS.get(it.word)
                                        or ("or" if it.word in _OR_NAMES else None))
        if read is not None:
            if _negated(stated, items[min(where)]):
                read = {"and": "nand", "or": "nor"}.get(read, read)
            return read, stated.text[it.start:it.end]
    return None


# Words that open a list every member of which is required: a requirement verb ("requires
# A, B and C") or, in a rule, a prerequisite ("publish X only after A, B, C").
_REQUIRES = _words("require requires requiring")
# "need" and "needs" are also nouns ("the needs of the team"): a verb after no determiner,
# not the modal phrase "need to" (:data:`_MODAL_TO`).
_NEEDS = _words("need needs")
_REQUIREMENTS = _REQUIRES | _NEEDS
_PREREQUISITES = _words("after before until once when")
_LIST_TAILS = _words("then")


class _Required(NamedTuple):
    """One member of a mandatory list: its surface and the keys only it holds."""

    words: str
    keys: frozenset[str]


def _command(sent: lex.Sentence, items: tuple[_Item, ...], j: int, text: str) -> bool:
    """``items[j]`` opens a trailing command ("... and notify the lead"), not a member: a
    bare verb (no finite or "-ing" form) before a determined object."""
    it, nxt = items[j], items[j + 1] if j + 1 < len(items) else None
    if it.literal or it.key is None or nxt is None or nxt.literal:
        return False
    if it.word.endswith("ing") or slots._finite(sent.tokens[it.index]):
        return False
    return not _BREAK.search(_gap(text, it, nxt)) and (
        nxt.word in _DEFINITE or nxt.word in _ARTICLES)


def _segments(sent: lex.Sentence, items: tuple[_Item, ...], t: int, text: str,
              fronted: bool | None = None) -> tuple[list[list[int]], int]:
    """Members of the list opened by ``items[t]`` and the position after it, read once.

    Members are split at commas and "and"; a fronted list ends at the last comma of its
    clause (what follows is the main clause), a trailing one at a comma after its closing
    "and", at "then", at a trailing command or at another list's opener. An alternative
    ("or", "nor") leaves the list to :func:`groups`.
    """
    if fronted is None:
        fronted = all(it.key is None and not it.literal for it in items[:t])
    end = len(items)
    for j in range(t + 1, len(items)):
        if _BREAK.search(_gap(text, items[j - 1], items[j])):
            end = j
            break
    if fronted:
        commas = [j for j in range(t + 2, end) if "," in _gap(text, items[j - 1], items[j])]
        if not commas:
            return [], end
        end = commas[-1]
    segs: list[list[int]] = [[]]
    closed = False
    j = t + 1
    while j < end:
        it = items[j]
        comma = j > t + 1 and "," in _gap(text, items[j - 1], it)
        if comma and closed:
            break
        if not it.literal and (it.word in _LIST_TAILS or it.word in _REQUIREMENTS
                               or (j > t + 1 and it.word in _PREREQUISITES)):
            break
        if not it.literal and it.word in _COORDINATORS:
            if _COORDINATORS[it.word] != "and":
                return [], end
            if lex.repeated_marker(items, j, t, text):
                # "after A and after B": the repeated opener heads the next member.
                closed = True
                segs.append([])
                j += 2
                continue
            # "Deploy after A and restart after B" ends the first prerequisite
            # at "and". A genuine list such as "deploy after A and B" continues.
            if items[t].word in _PREREQUISITES and _separate_action(sent, it.start):
                break
            closed = True
            segs.append([])
            j += 1
            continue
        if comma and segs[-1]:
            segs.append([])
        if not segs[-1] and len(segs) > 1 and _command(sent, items, j, text):
            segs.pop()
            break
        segs[-1].append(j)
        j += 1
    return [s for s in segs if s], j


_RULE_ADVERBS = _words("only never always please just")


def _bare_opening(sent: lex.Sentence, items: tuple[_Item, ...], text: str) -> bool:
    """``sent`` opens with an instruction ("Publish src/site.py after ..."): a bare verb,
    past a few adverbs, that no finite verb follows ("Deployment requires" is a subject).
    A fronted prerequisite ("After A and B, publish X") opens the main clause at its
    last comma."""
    j = 0
    if items and not items[0].literal and items[0].word in _PREREQUISITES:
        commas = [p for p in range(1, len(items)) if "," in _gap(text, items[p - 1], items[p])
                  and not _BREAK.search(_gap(text, items[p - 1], items[p]))]
        if not commas:
            return False
        j = commas[-1]
    while j < len(items) and not items[j].literal and items[j].word in _RULE_ADVERBS:
        j += 1
    if j >= len(items):
        return False
    if _keyless_verb(sent, items, j, text):
        return True  # "Use both ...", "Try the ..."
    it = items[j]
    if it.literal or it.key is None or it.word.endswith("ing"):
        return False
    if slots._finite(sent.tokens[it.index]):
        return False
    nxt = items[j + 1] if j + 1 < len(items) else None
    return nxt is None or nxt.literal or not slots._finite(sent.tokens[nxt.index])


def _requirement(items: tuple[_Item, ...], k: int) -> bool:
    """``items[k]`` is a requirement verb: "requires", or "needs" after no determiner and
    before no "to"."""
    it = items[k]
    if it.literal or it.word not in _REQUIREMENTS:
        return False
    if it.word in _REQUIRES:
        return True
    prev = items[k - 1] if k else None
    nxt = items[k + 1] if k + 1 < len(items) else None
    return (prev is not None and nxt is not None and not nxt.literal and nxt.word != "to"
            and (prev.literal or prev.word not in _DEFINITE | _ARTICLES | _ONE_PRONOUN))


def _obliged_verb(sent: lex.Sentence, items: tuple[_Item, ...], k: int) -> int | None:
    """Position of the action an affirmative obligation at ``items[k]`` governs before a
    determined object ("must validate the filename and ..."), else ``None``. The objects
    of one obliged action are all required; a ban or a negation lists none of them."""
    read = _read(sent, items, k)
    if read is None or read[:2] != ("modal", "must") or _negated(sent, items[k]):
        return None
    last = read[2]
    if _forbids(sent, items, k, last, "must"):
        return None
    j = last + 1
    while j < len(items) and not items[j].literal and items[j].word in _RULE_ADVERBS:
        j += 1
    if j + 1 >= len(items) or items[j].literal or items[j + 1].literal:
        return None
    verb, nxt = items[j], items[j + 1]
    if verb.word in _NOT_VERBS or verb.word.endswith("ing") or verb.word == "be":
        return None
    return j if nxt.word in _DEFINITE | _ARTICLES or nxt.word in _CORRELATIVES else None


def _trailing_scope(items: tuple[_Item, ...], seg: list[int], rest: frozenset[str]
                    ) -> list[int]:
    """Keep the last item's own words ahead of a shared place or purpose.

    In "a code and a ticket to continue", "continue" cannot stand for the
    ticket. Keep the infinitive in "the right to sign and the right to file",
    where the words before it would not identify the member.
    """
    for n, p in enumerate(seg):
        if n and not items[p].literal and (
                items[p].word == "to" or items[p].word in slots._PREPOSITIONS):
            own = {items[q].key for q in seg[:n] if items[q].key} - rest
            if own:
                return seg[:n]
    return seg


@lru_cache(maxsize=4096)
def _required_lists(sent: lex.Sentence) -> tuple[tuple[str, tuple[_Required, ...]], ...]:
    """Mandatory lists of ``sent``: ``(opener, members)``, members with their own keys.

    A requirement verb opens one anywhere ("requires", "needs"), as does the action an
    obligation governs ("must validate A and B"); a prerequisite or "both" only in a rule
    (a report may select part of what happened). A member's own keys are those no other
    member and no word outside the list holds; a member without any is not compared, and
    the place or scope after the last member is outside it. Linear in the sentence: each
    item is read by at most one list.
    """
    items = _items(sent)
    text = sent.text
    rule = _prescribes(sent) or _bare_opening(sent, items, text)
    out: list[tuple[str, tuple[_Required, ...]]] = []
    k = 0
    while k < len(items):
        it = items[k]
        opener, t, fronted = it.word, k, None
        if it.literal:
            k += 1
            continue
        prerequisite = False
        if _requirement(items, k):
            fronted = False  # "Require A and B": a command, never a fronted clause
        elif rule and it.word in _PREREQUISITES:
            prerequisite = True
        else:
            verb = _obliged_verb(sent, items, k)
            if verb is not None:
                opener, t, fronted = items[verb].word, verb, False
            elif rule and it.word == "both" and k and _member(items, k, 1, text) is not None:
                opener, fronted = items[k - 1].word, False  # "Use both A and B"
            else:
                k += 1
                continue
        segs, stop = _segments(sent, items, t, text, fronted)
        k = max(stop, t + 1)
        if not prerequisite:
            # What is required is named, not done: a later subject and finite verb ("and
            # the export writes the log") opens a clause of its own.
            for n in range(1, len(segs)):
                if any(items[p - 1].key and not items[p].literal
                       and slots._finite(sent.tokens[items[p].index])
                       and p + 1 < len(items) and not items[p + 1].literal
                       and items[p + 1].word in _DEFINITE | _ARTICLES
                       for p in segs[n][1:]):
                    segs = segs[:n]
                    break
        if len(segs) < 2:
            continue
        earlier = frozenset(items[p].key for s in segs[:-1] for p in s if items[p].key)
        segs[-1] = _trailing_scope(items, segs[-1], earlier)
        inside = {p for s in segs for p in s}
        outside = frozenset(i.key for p, i in enumerate(items) if i.key and p not in inside)
        keys = [frozenset(items[p].key for p in s if items[p].key) for s in segs]
        members = []
        for n, (seg, mine) in enumerate(zip(segs, keys, strict=True)):
            rest = frozenset().union(*(o for m, o in enumerate(keys) if m != n))
            members.append(_Required(text[items[seg[0]].start:items[seg[-1]].end],
                                     mine - rest - outside))
        out.append((opener, tuple(members)))
    return tuple(out)


def _required_members(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> None:
    """A whole member of a mandatory list left out where the statement keeps its opener
    and another member ("requires A and C" for "requires A, B and C"). A reordering keeps
    every member; a statement that drops the opener restates no requirement here. A
    requirement verb is kept by any of its forms ("needs" for "requires"), an obliged
    action by its own word family ("validates" for "must validate")."""
    lists = _required_lists(cited)
    if not lists:
        return
    mine = _keys(stated)
    words = frozenset(it.word for it in _items(stated))
    for opener, members in lists:
        if opener in _REQUIREMENTS:
            if not words & _REQUIREMENTS:
                continue
        elif opener not in words and not mine.has(lex.stem(opener)):
            continue
        judged = [m for m in members if m.keys]
        gone = [m.words for m in judged if not any(mine.has(k) for k in m.keys)]
        if gone and len(gone) < len(judged):
            out.append(Shift("dropped", "choice", tuple(gone)))


def _choices(stated: lex.Sentence, cited: lex.Sentence, out: list[Shift]) -> None:
    _required_members(stated, cited, out)
    mine, theirs = _keys(stated), _keys(cited)
    for group in groups(cited):
        kept = [m for m in group.members if mine.has(m)]
        if not kept or not _restated(cited, group.clause, mine):
            continue
        if len(kept) < len(group.members) and (group.cls == "or" or group.bound):
            # A member of a plain or negated list may be left out ("do not run lint and
            # tests" is read as neither); an alternative, a gate or an exclusive list's
            # member may not.
            gone = tuple(w for m, w in zip(group.members, group.words, strict=False)
                         if not mine.has(m))
            out.append(Shift("dropped", "choice", gone or (group.word,)))
            continue
        if len(kept) < 2:
            continue
        other = _connecting(stated, tuple(kept))  # the members it keeps, joined how?
        if other is not None and other[0] != group.cls:
            out.append(Shift("exchange", "choice", (other[1], group.word)))
    for group in groups(stated):
        kept = [m for m in group.members if theirs.has(m)]
        if not kept:
            continue
        if len(kept) == len(group.members):
            # The cited sentence may join them only ambiguously ("i report o i log").
            if not any(len(set(g.members) & set(group.members)) >= min(2, len(group.members))
                       for g in groups(cited)):
                other = _connecting(cited, group.members)
                if other is not None and other[0] != group.cls:
                    out.append(Shift("exchange", "choice", (group.word, other[1])))
            continue
        if (group.cls == "or" or group.bound) and _restated(stated, group.clause, theirs):
            new = tuple(w for m, w in zip(group.members, group.words, strict=False)
                        if not theirs.has(m))
            out.append(Shift("added", "choice", new or (group.word,)))


def shifts(stated: lex.Sentence, cited: lex.Sentence, *, limits: bool = False
           ) -> tuple[Shift, ...]:
    """Every force word ``stated`` exchanges, drops or adds relative to ``cited``.

    ``cited`` is the sentence ``stated`` restates (read whole, so a clipped quote cannot
    shed an alternative). ``limits`` also compares the qualifiers of
    :func:`aitopsy.policy.support_scope.qualifiers`; the support check compares those
    itself and leaves it off.

    Both sentences are read as evidence reads them, so "zero", "one", "once" and "twice"
    are values on both sides: a modal binds the same words, and a value bound to the same
    words keeps its value (:func:`_value_shifts`).
    """
    stated, cited = _as_evidence(stated), _as_evidence(cited)
    out: list[Shift] = []
    _choices(stated, cited, out)
    for family in ("quantifier", "modal", "position", *(("limit",) if limits else ())):
        _family(family, stated, cited, out)
    _value_shifts(stated, cited, out)
    _dropped_values(stated, cited, out)
    # An asked, intended, refused or purposed action restated as done, or the reverse
    # (:mod:`aitopsy.policy.support_intent`): a shift of the action's modality.
    out.extend(Shift(kind, "modal", words) for kind, words in intent.intent_shifts(stated, cited))
    return tuple(out)


def _as_evidence(sent: lex.Sentence) -> lex.Sentence:
    """``sent`` with its number words read as values (memoized; never recursive)."""
    return lex.analyse(sent.text, evidence=True)


def shift(stated: lex.Sentence, cited: lex.Sentence) -> Shift | None:
    """The first of :func:`shifts` (without qualifiers), else ``None``.

    A value its statement binds to a host or path is not restated by a cited sentence
    that holds no value and none of those names, only a place the statement shares ("in
    src/ports.py." on a table's last line): that sentence supports no member's value.
    """
    found = shifts(stated, cited) or _unrestated_member(stated, cited)
    return found[0] if found else None


def _unrestated_member(stated: lex.Sentence, cited: lex.Sentence) -> tuple[Shift, ...]:
    stated, cited = _as_evidence(stated), _as_evidence(cited)
    if _labels(cited):
        return ()
    names = {lit.key for lit in cited.literals}
    return tuple(Shift("exchange", "quantifier", (m.value.surface,))
                 for m in _members(stated) if m.hosts and not m.hosts & names)[:1]


def _nearest(sent: lex.Sentence, others: list[lex.Sentence]) -> list[lex.Sentence]:
    stems = sent.stems()
    scored = [(len(stems & o.stems()), o) for o in others]
    best = max((n for n, _o in scored), default=0)
    return [o for n, o in scored if n == best and n]


@lru_cache(maxsize=8192)
def _statement_shifts(a: str, b: str) -> tuple[Shift, ...]:
    sa, sb = lex.sentences(a), lex.sentences(b)
    out: dict[Shift, None] = {}
    for mine, theirs in ((sa, sb), (sb, sa)):
        for sent in mine:
            for other in _nearest(sent, theirs):
                out.update(dict.fromkeys(shifts(sent, other, limits=True)))
                out.update(dict.fromkeys(shifts(other, sent, limits=True)))
    return tuple(out)


def statement_shifts(a: str, b: str) -> tuple[Shift, ...]:
    """:func:`shifts` between two whole statements, both ways, qualifiers included.

    Each sentence is compared with the sentences of the other statement that share most of
    its content words. Symmetric: the order of ``a`` and ``b`` does not matter.
    """
    if not (a or "").strip() or not (b or "").strip():
        return ()
    return _statement_shifts(*sorted((a, b)))


__all__ = [
    "Group",
    "Mark",
    "Shift",
    "groups",
    "marks",
    "shift",
    "shifts",
    "statement_shifts",
]
