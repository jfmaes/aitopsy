"""Who does what to whom, compared across a change of voice or of the order of objects.

The positional checks of :mod:`aitopsy.policy.support_slots` align a statement with the
cited sentence word by word. A rewrite that changes voice ("The exporter retains customer
invoices" -> "Customer invoices are purged by the exporter") or moves a recipient between
a double-object and a "to" phrase ("sends the auditor the monthly report" -> "sends the
monthly report to the customer") moves the verb away from its noun phrases: the alignment
sees one deletion and one insertion, never a replaced verb or a replaced recipient. This
module reads each clause as a predicate with its roles, independently of that alignment:

* the main verb, after the auxiliaries, adverbs and negators of its group ("must be
  kept", "are being deleted", "is not purged"), passive when a "be" or "get" auxiliary
  takes its participle;
* the actor: the subject of an active clause, or the noun phrase after "by" in a passive
  one (never a deadline or manner: "by Friday", "by the end of the month", "by default");
* the patient: the object of an active clause, or the subject of a passive one;
* the recipient or beneficiary, as the first of two objects ("sends the auditor the
  report") or in a "to" or "for" phrase ("prepares the report for the auditor").

Each statement predicate is paired with the cited predicate whose roles share the most
words. The positional checks usually cover an unchanged frame. A name from a separate
clause can fool those checks even when the frame stays the same, so the role check also
looks for those names. A change of voice, recipient framing or "by" actor must keep:

* the action (:func:`changed`): the same verb, another form of it or a verb of the same
  action class or route (:func:`aitopsy.policy.support_slots._same_action`,
  :func:`~aitopsy.policy.support_slots._same_route`); never a polar pair, and a verb
  outside the known classes only when it is the same word. A negation that differs beside
  the verb is left to the polarity check. When the object is known, the action must
  apply to that object. An object that names the other verb's action as a noun can
  restate it ("notifies the officer" -> "sends a notification to the officer");
* each role it names (:func:`changed`): the aligned sentence must support the role.
  Mentioning a person elsewhere does not make them the recipient of a report. A
  role may be dropped ("Customer invoices are retained"), never invented;
* the direction (:func:`inverted`): the actor must not take the words of a cited patient
  or recipient, nor either of those the cited actor's ("the vendor manager notifies the
  account officer" -> "the vendor manager is notified by the account officer"). The
  patient can become a recipient when a verb becomes a noun. When both are
  named, they must keep their respective roles.

Roles are compared by the stems of their content words (word families count as one: "the
audit report" and "the auditor" stay apart through the counts above). Values and anchors
in a role are compared by the value and identifier checks. Polarity, modality, scope and
time keep their own checks.

Cost: every slot is read once with a bounded look back (the verb group and the subject of
:func:`aitopsy.policy.support_slots._subject`), predicates are memoized per sentence, and
the pairing compares at most :data:`_MAX_PREDICATES` predicates per side.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_time as timing

Slot = slots.Slot

# Words that end one clause and may open another. A stretch without a verb of its own
# ("that file", "and the account officer") is read back into the clause before it.
_BREAKS = frozenset(re.findall(r"\S+", """
and or but nor while whereas because although though if when whenever unless since until
before after so then which that who whom whose where once
"""))
_RESTART = frozenset({"and", "or", "but", "nor", "then"})  # a later verb shares its subject
_RELATIVE = frozenset({"who", "whom", "which", "that"})  # opens a relative description
# Prepositions of a place that may describe the noun before them ("the auditor in
# src/x.py", "the clerk on the review team", "the editor at the branch office").
_LOCATIVE = frozenset({"in", "on", "at", "inside", "within", "under", "near"})
_TIME_WORDS = frozenset(re.findall(r"\S+", """
monday tuesday wednesday thursday friday saturday sunday weekend weekday today tonight
tomorrow yesterday noon midnight morning evening night end start beginning close eod eow
week month quarter year day hour minute deadline date time now then
january february march april may june july august september october november december
"""))
# A manner after "by" ("by design") need not name a time in a "for" phrase
# ("for the design and engineering teams").
_NOT_ACTOR = _TIME_WORDS | {"default", "hand", "design", "mistake", "accident", "chance", "far"}
_ROLES = ("actor", "patient", "recipient")
_UNDERGOERS = ("patient", "recipient")
_MAX_PREDICATES = 24  # predicates read per sentence; more is a list, not a clause
_GROUP_READ = slots._GROUP_SPAN + 3  # auxiliaries, adverbs and negators read before a verb


class Predicate(NamedTuple):
    """The main verb of one clause and the noun phrases that play its roles."""

    verb: Slot
    passive: bool
    negated: bool
    actor: tuple[Slot, ...] | None
    patient: tuple[Slot, ...] | None
    recipient: tuple[Slot, ...] | None
    shape: str  # "double" (two objects), "to", "for" or "" (no recipient)
    by: bool  # the actor is named after "by"


def role_text(sent: lex.Sentence, role: tuple[Slot, ...]) -> str:
    """The words of a role as the sentence writes them ("the monthly report")."""
    return sent.text[role[0].start:role[-1].end]


def _text(sent: lex.Sentence, slot: Slot) -> str:
    return sent.tokens[slot.index].text if slot.kind in ("word", "function") else ""


def _opens_object(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """The verb introduces an explicit object, as in 'service archived the entries'."""
    return (at + 2 < len(seq) and _text(sent, seq[at + 1]) in slots._DETERMINERS
            and slots._nominal(sent, seq[at + 2]))


def _bare_object(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """The verb ``seq[at]`` takes an object of one or two words without an article that
    ends its phrase ("purges entries", "purges stale entries", "keeps audit logs"): the
    last word is a noun (no base verb, past or outcome form, no adverb), and the phrase
    ends at a mark, a value or a function word that opens no object of its own."""
    def noun(k: int, *, last: bool) -> bool:
        if k >= len(seq) or seq[k].kind != "word" or seq[k].key.startswith("m:"):
            return False
        tok = sent.tokens[seq[k].index]
        if slots._adverb(sent, seq[k]):
            return False
        return not last or not (slots._past(tok) or tok.text in slots._OUTCOME_WORDS
                                or (slots._verb(tok) and not slots._finite(tok)))

    def ends(k: int) -> bool:
        return k >= len(seq) or seq[k].kind in ("mark", "literal") or (
            seq[k].kind == "function" and _text(sent, seq[k]) not in slots._DETERMINERS
            and _text(sent, seq[k]) not in slots._OBJECT_PRONOUNS)

    if noun(at + 1, last=True) and ends(at + 2):
        return True
    return noun(at + 1, last=False) and noun(at + 2, last=True) and ends(at + 3)


def _head(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, *, contact: bool = True
          ) -> tuple[int, str] | None:
    """``(first slot of the verb group, auxiliary kind or "")`` if ``seq[at]`` is the main
    verb of its clause, else None. Without ``contact`` a relative description without
    "that" is not read (:func:`_contact`).

    After an auxiliary the verb must take its form ("is used", "must be kept", "are being
    deleted"); an infinitive after "to" heads no clause of its own. Without an auxiliary
    the verb must be read as the predicate of its own clause by
    :func:`aitopsy.policy.support_slots._predicate_of`, and a word that is neither a known
    verb nor written as a finite form ("the account officer") is not one.
    """
    slot = seq[at]
    if slot.kind not in ("word", "function", "soft") or slot.key.startswith("m:"):
        return None
    tok = sent.tokens[slot.index]
    if tok.text == "times" and at and seq[at - 1].kind == "literal" and (
            sent.literals[seq[at - 1].index].kind == "number"):
        # "played four times this week": the count is not the subject
        # of a second action with "this week" as its object.
        return None
    if slot.kind == "soft" and not (
            at and (_opens_object(sent, seq, at) or _bare_object(sent, seq, at))
            and ((slots._finite(tok) and slots._nominal(sent, seq[at - 1]))
                 or slots._auxiliary(sent, seq[at - 1]) not in (None, "to"))):
        # "reported the outage", "reported outages", "has reported the outage" can be the
        # action as well as a reporting cue ("reported that ...")
        return None
    if slot.kind == "function" and tok.text not in slots._STOP_VERBS:
        return None
    auxiliary = slots._auxiliary(sent, slot)
    # "Gets the clerk a report" is an action. "Gets replaced" is a passive.
    if auxiliary is not None and not (auxiliary == "get" and _opens_object(sent, seq, at)):
        return None  # "is", "has", "must": the verb they introduce heads the group
    verb = slots._verb_forms(tok)
    start, aux, k, read = at, "", at - 1, 0
    while k >= 0 and read < _GROUP_READ:
        prev = seq[k]
        kind = slots._auxiliary(sent, prev)
        if kind is not None:
            aux = aux or kind
        elif _text(sent, prev) == "longer" and k and _text(sent, seq[k - 1]) == "no":
            k -= 1
        elif k and _text(sent, seq[k - 1]) in slots._DETERMINERS:
            break  # "the family waters" has a subject ending in -ly
        elif not (slots._negator(sent, prev) or slots._adverb(sent, prev)):
            break
        start = k
        k -= 1
        read += 1
    if aux:
        if aux == "to" or not slots._fits(aux, verb):
            return None
        return start, aux
    if verb == frozenset({"ing"}) or (verb == frozenset({"base"}) and not slots._verb(tok)):
        return None
    if at and _text(sent, seq[at - 1]) == "to":
        return None
    if (at and (slots._past(tok) or ("s" in verb and slots._finite(tok)))
            and slots._nominal(sent, seq[at - 1])
            and not (seq[at - 1].kind == "word"
                     and slots._verb(sent.tokens[seq[at - 1].index]))
            and at + 2 < len(seq) and _text(sent, seq[at + 1]) in {"about", "with", "from"}
            and (_text(sent, seq[at + 2]) in slots._DETERMINERS
                 or (seq[at + 2].kind == "word" and slots._nominal(sent, seq[at + 2])))):
        # The object can be dropped ("emailed about the checklist", "emails about
        # retries"). A noun after a verb ("reads emails about") is its object.
        return start, ""
    if (slot.kind == "soft" and at and slots._nominal(sent, seq[at - 1])
            and _bare_object(sent, seq, at) and verb & {"past", "s"}):
        return start, ""  # "The editor reported outages to the manager"
    if (at and (slots._nominal(sent, seq[at - 1]) or _text(sent, seq[at - 1]) in _RESTART)
            and (slots._verb(tok) or slots._finite(tok))
            and _opens_object(sent, seq, at) and verb & {"base", "past", "s"}):
        return start, ""
    if (at and _text(sent, seq[at - 1]) in _RESTART and slots._verb(tok) and "s" in verb
            and _bare_object(sent, seq, at)):
        return start, ""  # "... and purges stale entries": a later verb of the same subject
    if (at and "s" in verb and not slots._verb(tok) and seq[at - 1].kind == "word"
            and not slots._verb(sent.tokens[seq[at - 1].index])
            and at + 2 < len(seq) and seq[at + 1].kind == "word"
            and slots._verb(sent.tokens[seq[at + 1].index]) and _bare_object(sent, seq, at)):
        # A verb outside our classes can still govern a bare compound object
        # ("the worker quarantines audit logs"). A verb-like premodifier in
        # the subject ("the export jobs write reports") is ambiguous.
        subject = slots._subject(sent, seq, at - 1)
        if subject and subject[0] == "one":
            return start, ""
    if (verb & {"past", "s"}
            and (slots._verb(tok) or slots._finite(tok) or tok.text in lex.UNCHANGED_PAST)
            and _gap_verb(sent, seq, at, contact=contact)):
        return start, ""
    if contact and (_gap_slot(sent, seq, at, 1) or _gap_slot(sent, seq, at, 3)):
        # "The script the reviewer tested | updated ...": the verb of a subject
        # description and the main verb after it (:func:`subject_gap`)
        return start, ""
    if not slots._predicate_of(sent, slot, (), plain=True, frame=slots._MIN_FRAME + 1,
                               joined=False):
        return None
    return start, ""


_GAP_RELATIVE = frozenset({"that", "which", "whom"})  # may describe the object of its verb


def _contact(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """``seq[at]`` opens a relative description without "that" ("the report | the auditor
    approved"): the boundary the time check reads
    (:func:`aitopsy.policy.support_time.contact_starts`), after the object of a verb
    (:func:`_contact_verb`), or after the noun phrase that opens the sentence
    (:func:`subject_gap`: "The script | the reviewer tested | updated ..."). Read without
    this boundary, so no reading recurses."""
    return _contact_verb(sent, seq, at) is not None or _gap_slot(sent, seq, at, 0)


def _contact_verb(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int | None:
    """The verb whose object ends right before a relative description without "that" opening
    at ``seq[at]``, else None.

    The object is one noun phrase right after a verb that heads its clause, with or without
    a determiner ("archived the safety report | the auditor signed", "archived reports |
    ...", "archived audit logs | ..."), and may carry places ("archived the draft in
    src/draft.py | ..."). Its last word, written like a verb ("report", "logs"), heads no
    clause: a verb never follows its own object without a relative word or a conjunction.
    "The exporter keeps | the audit logs" (no object before the boundary), "officers in the
    finance team email | the warehouse managers" (no verb before the phrase) and two objects
    ("sent the auditor | the report", two phrases) open none."""
    if not (1 < at < len(seq) and seq[at].start in timing.contact_starts(sent)):
        return None
    lowest = max(0, at - 1 - 2 * slots._SUBJECT_SPAN)
    for v in range(at - 2, lowest - 1, -1):
        slot = seq[v]
        if slot.kind == "mark" or _text(sent, slot) in _BREAKS:
            return None
        if _head(sent, seq, v, contact=False) is None:
            continue
        head, end = _noun_phrase(sent, seq, v + 1, at)
        phrase = head
        while (phrase and end + 1 < at and seq[end].kind == "function"
               and _text(sent, seq[end]) in _LOCATIVE):
            phrase, end = _noun_phrase(sent, seq, end + 1, at)
        if not (end == at and phrase and any(s.kind == "word" for s in head)
                and slots._nominal(sent, seq[at - 1])):
            return None
        if _text(sent, seq[v + 1]) in slots._DETERMINERS:
            return v
        # A bare object needs a verb read as one: "The account officers email | the
        # warehouse managers" is a subject, its verb and an object.
        tok = sent.tokens[slot.index]
        return v if slots._past(tok) or slots._verb(tok) else None
    return None


def _gap_verb(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, *, contact: bool = True
              ) -> bool:
    """``seq[at]`` ends a relative description with its own subject whose object is the
    noun phrase before it ("the report that the auditor approved", "the logs which the
    workers purge, ...", also without "that" when ``contact``: "the report the auditor
    approved"): a relative word after a noun, a short noun phrase, the verb, then the end
    of the clause. A bare plural subject stands right before its verb ("the report |
    auditors approved")."""
    nxt = seq[at + 1] if at + 1 < len(seq) else None
    if nxt is not None and not (nxt.kind == "mark" or (
            nxt.kind == "function" and (_text(sent, nxt) in _BREAKS
                                        or _text(sent, nxt) in slots._POSTMODIFIER))):
        return False
    for c in range(at - 1, max(0, at - 1 - slots._SUBJECT_SPAN), -1):
        if contact and _contact(sent, seq, c):
            return (slots._nominal(sent, seq[at - 1]) and slots._nominal(sent, seq[c - 1])
                    and all(s.kind in ("word", "function") and not s.key.startswith("m:")
                            for s in seq[c:at]))
    k = at - 1
    while k > at - 1 - slots._SUBJECT_SPAN and k >= 2 and (
            (seq[k].kind == "word" and not seq[k].key.startswith("m:"))
            or (seq[k].kind == "function" and _text(sent, seq[k]) in slots._DETERMINERS
                and _text(sent, seq[k]) not in _GAP_RELATIVE)):
        k -= 1
    if not (k < at - 1 and seq[k].kind == "function" and _text(sent, seq[k]) in _GAP_RELATIVE
            and slots._nominal(sent, seq[at - 1]) and slots._nominal(sent, seq[k - 1])):
        return False
    # "that archived signed invoices" already opens with a verb. Its plural
    # object cannot act as the verb of "that [somebody] invoices".
    first = sent.tokens[seq[k + 1].index]
    return not (slots._past(first) or (slots._finite(first) and slots._verb(first)))


_OPENINGS = 3  # opening phrases read before the subject ("On Friday, in production, ...")
_GAP_WORDS = 4  # words of one noun phrase, time or place read around a subject description
_GAP_ADJUNCTS = 3  # times, places and adverbs read after the verb of that description
# Prepositions of a time or place that may follow the verb of a subject description ("the
# operator verified on Tuesday"); "by" may name an actor and "to" a recipient: neither.
_GAP_PREPOSITIONS = _LOCATIVE | {"during", "before", "after", "since", "until", "from"}


def _opening(sent: lex.Sentence, seq: tuple[Slot, ...]) -> int:
    """Index of the first slot after the opening phrases of ``seq``, each closed by its
    comma ("On Monday,", "On Friday, in production,", "Yesterday,", "When the import
    failed,"), at most :data:`_OPENINGS` of them; 0 without one. A phrase opens with a word
    of :data:`_OPENERS` or is one adverb or time word."""
    at = 0
    for _ in range(_OPENINGS):
        comma = next((k for k in range(at, min(len(seq), at + _MAX_MOVED + 1))
                      if seq[k].kind == "mark"), None)
        if comma is None or seq[comma].key != "p:," or comma + 2 >= len(seq):
            break
        head = seq[at]
        if head.kind not in ("word", "function") or head.key.startswith("m:"):
            break
        word = _text(sent, head)
        if not ((head.kind == "function" and word in _OPENERS and comma - at >= 2)
                or (comma == at + 1 and (word in _TIME_WORDS or slots._adverb(sent, head)))):
            break
        at = comma + 1
    return at


def _plain(seq: tuple[Slot, ...], k: int) -> bool:
    return k < len(seq) and seq[k].kind == "word" and not seq[k].key.startswith("m:")


def _group(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, *, pronoun: bool = False,
           copula: bool = False) -> int | None:
    """The verb ending a verb group that opens at ``seq[at]``: auxiliaries, negators and
    adverbs, then a verb in a form they take ("did not test", "never archived", "must
    purge"), else a finite verb of its own: a past form, or after ``pronoun`` any listed
    verb ("we test"); a main verb also takes "-s" ("the clerk the auditor hired sends").
    A common verb the tokenizer reads as a function word is a verb all the same ("went",
    "ran", "will go"). With ``copula`` a form of "be" before a word it takes no verb form
    of heads the group itself ("was ready", "will be online", "was not live")."""
    k, kind, be = at, None, None
    while k < len(seq) and k - at < _GROUP_READ:
        aux = slots._auxiliary(sent, seq[k])
        if aux == "to":
            return None
        # "we got on Tuesday" ends the verb group at "got". In "got
        # delayed on Tuesday" it still introduces the participle.
        if (aux in ("get", "have", "do") and k + 1 < len(seq)
                and seq[k + 1].kind == "function"
                and _text(sent, seq[k + 1]) in _GAP_PREPOSITIONS):
            break
        if aux is not None:
            kind = kind or aux
            be = k if aux == "be" else None
        elif not (slots._negator(sent, seq[k]) or slots._adverb(sent, seq[k])):
            break
        k += 1
    if k >= len(seq) or _text(sent, seq[k]) in _TIME_WORDS:
        return None
    stop = seq[k].kind == "function" and _text(sent, seq[k]) in slots._STOP_VERBS
    # A reporting cue still completes a passive verb group ("was recorded").
    if not (_plain(seq, k) or stop or (be is not None and seq[k].kind == "word"
                                       and slots._past(sent.tokens[seq[k].index]))):
        return None
    tok = sent.tokens[seq[k].index]
    forms = slots._verb_forms(tok)
    listed = stop or slots._verb(tok)
    if kind is not None:
        if slots._fits(kind, forms) and (listed or slots._past(tok)):
            return k
        if copula and be is not None and not stop and not forms & {"part", "ing"}:
            return be  # "was ready": the complement is no verb of the group
        return None
    if "past" in forms or (listed and (pronoun or "s" in forms) and "ing" not in forms):
        return k
    return None


def _adjunct(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int | None:
    """The index after a time, place or adverb at ``seq[at]`` that closes a description's
    verb ("on Tuesday", "in the staging cluster", "on 2026-03-02", "yesterday", "again"),
    else None. Its noun phrase ends before a verb form."""
    slot = seq[at]
    if _plain(seq, at) and (_text(sent, slot) in _TIME_WORDS or slots._adverb(sent, slot)):
        return at + 1
    if slot.kind == "literal":
        return at + 1
    if slot.kind != "function" or _text(sent, slot) not in _GAP_PREPOSITIONS:
        return None
    k = at + 1
    if k < len(seq) and seq[k].kind == "function" and _text(sent, seq[k]) in slots._DETERMINERS:
        k += 1
    lo = k
    while k < len(seq) and k - lo < _GAP_WORDS and (
            seq[k].kind == "literal" or (_plain(seq, k) and not (
                k > lo and (slots._past(sent.tokens[seq[k].index])
                            or slots._verb(sent.tokens[seq[k].index]))))):
        k += 1
        if _text(sent, seq[k - 1]) in _TIME_WORDS or seq[k - 1].kind == "literal":
            break  # "on Tuesday | expired": a time closes its phrase
    return k if k > lo else None


def _subject_gap(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
                 ) -> tuple[int, int, int, int] | None:
    """``(first, verb, main, main verb)`` slots of a relative description without "that"
    of the noun phrase that opens the clause at ``seq[at]``: its subject, its verb, the
    verb group of the main clause and that verb. See :func:`subject_gap`."""
    k = at
    det = k < len(seq) and seq[k].kind == "function" and _text(sent, seq[k]) in slots._DETERMINERS
    k += det
    lo = k
    while _plain(seq, k) and k - lo < _GAP_WORDS:
        k += 1
    if k == lo or k >= len(seq):
        return None
    # A reduced passive can end in a function word ("the check done on
    # Friday"). Require the same following adjunct and main verb as below.
    if (det and seq[k].kind == "function" and _text(sent, seq[k]) in slots._STOP_VERBS
            and "part" in slots._verb_forms(sent.tokens[seq[k].index])
            and not slots._past(sent.tokens[seq[k - 1].index])):
        return _gap_main(sent, seq, k, k, adjunct=True)
    last = sent.tokens[seq[k - 1].index]
    if "ing" in slots._verb_forms(last) or last.text in _TIME_WORDS:
        return None
    if slots._past(last):
        # "The draft prepared on Thursday | was published ...": a description without "that"
        # and "was", its participle right after the noun and closed by a time or place
        if not (det and k - 1 > lo and "part" in slots._verb_forms(last)
                and not slots._past(sent.tokens[seq[k - 2].index])):
            return None
        return _gap_main(sent, seq, k - 1, k - 1, adjunct=True)
    if not det and not (slots._plural(last.text) and not any(
            slots._verb(sent.tokens[s.index]) for s in seq[lo:k])):
        return None  # "Update the cache ...": an instruction; "Snapshots the operator ..."
    if seq[k].kind == "function" and _text(sent, seq[k]) in _GAP_RELATIVE and k + 1 < len(seq):
        k += 1  # "The script that the reviewer tested updated ...": the same description
    first = k
    word = _text(sent, seq[k]) if seq[k].kind == "function" else ""
    pronoun = word in timing._NOMINATIVE
    if pronoun:
        k += 1
    elif word in slots._DETERMINERS:
        k += 1
        lo = k
        if _plain(seq, k) and slots._past(sent.tokens[seq[k].index]):
            k += 1  # "the retired engineer": a modifier
        # "the auditor read": a past spelled like the present ends a noun after a noun
        while (_plain(seq, k) and k - lo < _GAP_WORDS
               and not slots._past(sent.tokens[seq[k].index])
               and not (k > lo and "past" in slots._verb_forms(sent.tokens[seq[k].index]))):
            if _text(sent, seq[k]) in _TIME_WORDS:
                return None  # "The job this morning failed": a time, no subject
            k += 1
        if k == lo or not slots._nominal(sent, seq[k - 1]):
            return None
    else:
        return None
    verb = _group(sent, seq, k, pronoun=pronoun)
    if verb is None:
        return None
    return _gap_main(sent, seq, first, verb)


def _gap_main(sent: lex.Sentence, seq: tuple[Slot, ...], first: int, verb: int, *,
              adjunct: bool = False) -> tuple[int, int, int, int] | None:
    """:func:`_subject_gap` after the description's verb ``seq[verb]``: up to
    :data:`_GAP_ADJUNCTS` times, places or adverbs, then the main verb group ("updated",
    "never archived", "must purge", "went live", "was ready"). With ``adjunct`` a phrase of
    a time or place opens right after the verb: "signed 4 documents" is a verb and its
    object, never a description."""
    k = verb + 1
    if adjunct and not (k < len(seq) and seq[k].kind == "function"
                        and _text(sent, seq[k]) in _GAP_PREPOSITIONS):
        return None
    for read in range(_GAP_ADJUNCTS + 1):
        if k >= len(seq):
            return None
        main = _group(sent, seq, k, copula=True) if read or not adjunct else None
        if main is not None:
            return first, verb, k, main
        nxt = _adjunct(sent, seq, k)
        if nxt is None:
            return None
        k = nxt
    return None


@lru_cache(maxsize=4096)
def subject_gap(sent: lex.Sentence) -> tuple[int, int, int, int] | None:
    """Text offsets ``(first, verb, main, main verb)`` of a relative description without
    "that" of the noun phrase that opens the sentence, after any opening phrases
    (:func:`_opening`): where its subject starts, its verb, where the main verb group
    starts and its verb ("The script | the reviewer tested | updated ...", "The snapshots
    | the operator verified on Tuesday | expired on Saturday", "The builds | we did not
    test | failed", "In staging, the job | the team scheduled | never ran"), else None.
    A relative word that may describe an object ("The script that | the reviewer tested
    | updated ...") may stand before its subject.

    A subject at the start of a clause has no verb before it, so the description follows
    a noun phrase that opens one: a determiner and up to four words, or a bare plural.
    Its subject is a pronoun, or a determiner and a noun phrase that is no time ("the
    next day"). Its verb takes no object of its own: the noun before the description is
    that object. Only a time, a place or an adverb may follow it before the main verb
    group, which a finite verb or auxiliaries head. Two objects ("The clerk gave the nurse
    the signed form") and a description with an object ("the nurse the clerk gave the
    form") open none. Reads plain word shapes only, never another clause reader, so every
    reader may call it; bounded by a few words on each side."""
    seq = slots.slots(sent)
    found = _subject_gap(sent, seq, _opening(sent, seq))
    if found is None:
        return None
    first, verb, main, head = found
    return seq[first].start, seq[verb].start, seq[main].start, seq[head].start


def _gap_slot(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, which: int) -> bool:
    """``seq[at]`` is the slot :func:`subject_gap` names at position ``which``."""
    gap = subject_gap(sent)
    return gap is not None and at < len(seq) and seq[at].start == gap[which]


def _phrase(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int
            ) -> tuple[tuple[Slot, ...], int]:
    """The noun phrase that starts at ``seq[at]`` and the index after it.

    Articles, determiners and quantifiers open a phrase; a second determiner after a word
    opens the next one ("the auditor the monthly report"). An object pronoun is a phrase
    of its own; any other function word or mark ends it.

    The subject of a relative description without "that" ("the report | the auditor
    approved", :func:`aitopsy.policy.support_time.contact_starts`) opens no phrase of the
    clause before it, as a relative word opens none (:data:`_BREAKS`): the result is empty.
    Its own clause reads it with :func:`_noun_phrase`.
    """
    if at < hi and _contact(sent, seq, at):
        return (), at
    found, end = _noun_phrase(sent, seq, at, hi)
    starts = timing.contact_starts(sent)
    for k in range(at + 1, end):
        # a bare plural subject inside the words ("the safety report | auditors approved")
        if seq[k].start in starts and _contact(sent, seq, k):
            return seq[at:k], k
    return found, end


def _noun_phrase(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int
                 ) -> tuple[tuple[Slot, ...], int]:
    """:func:`_phrase` without the relative boundary: the subject of a clause."""
    found: list[Slot] = []
    worded = False
    while at < hi:
        slot = seq[at]
        if _text(sent, slot) == "once":
            # A temporal clause ("once the truck arrives") ends the object.
            # Numeric uses of "once" are literals, separate from this word.
            break
        if slot.kind in ("word", "literal"):
            if slot.kind == "word" and (slot.key.startswith("m:")
                                        or _text(sent, slot) in _COMPARATIVE):
                break
            found.append(slot)
            worded = True
        elif slot.kind == "function":
            text = _text(sent, slot)
            if text in slots._OBJECT_PRONOUNS and not found:
                return (slot,), at + 1
            if text in slots._SUBJECT_NOUNS or (
                    text in lex._NEGATORS and slots._past(sent.tokens[slot.index])
                    and at + 1 < hi and seq[at + 1].kind == "word"):
                found.append(slot)
                worded = True
            elif text in slots._DETERMINERS and not worded:
                found.append(slot)
            else:
                break
        else:
            break
        at += 1
    return tuple(found), at


def _for_phrase(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int
                ) -> tuple[tuple[Slot, ...], int]:
    """Keep both parts of a coordinated beneficiary at either end of a clause.

    A trailing "for the finance and operations team" and the same name before
    a comma have the same limits. Only join a second nominal that finishes the
    phrase. A separate action or a following condition has its own scope.
    """
    first, end = _phrase(sent, seq, at, hi)
    if (not first or end + 1 >= hi or _text(sent, seq[end]) not in {"and", "or"}
            or not _beneficiary(sent, first)):
        return first, end
    second, stop = _phrase(sent, seq, end + 1, hi)
    if (stop != hi or not _beneficiary(sent, second)
            or any(_head(sent, seq, i) is not None for i in range(end + 1, stop))):
        return first, end
    return seq[at:stop], stop


def _after(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, hi: int
           ) -> list[tuple[str, tuple[Slot, ...]]]:
    """``(preposition or "", noun phrase)`` of the phrases after a verb, in order, up to
    the end of its clause, a function word that is neither a preposition nor part of a
    phrase, or an infinitive ("to retain")."""
    out: list[tuple[str, tuple[Slot, ...]]] = []
    while at < hi:
        slot = seq[at]
        # _role_slots has already removed schedules. In "weekly progress reports"
        # the remaining "weekly" modifies the object.
        if slot.kind == "soft" or (slot.kind in ("word", "function") and (
                (slots._adverb(sent, slot) and _text(sent, slot) not in timing._ADVERBS)
                or slots._negator(sent, slot))):
            at += 1
            continue
        prep = ""
        text = _text(sent, slot) if slot.kind == "function" else ""
        if slot.kind == "word" and _text(sent, slot) in _COMPARATIVE:
            text = _text(sent, slot)  # "above the low watermark": not a second object
        if text in slots._POSTMODIFIER or text == "to" or text in _COMPARATIVE:
            prep = text
            at += 1
            if at < hi and prep == "to" and seq[at].kind in ("word", "function") and (
                    "base" in slots._verb_forms(sent.tokens[seq[at].index])
                    and slots._verb(sent.tokens[seq[at].index])):
                break  # "is configured to retain": no recipient
        read = _for_phrase if prep == "for" else _phrase
        phrase, at = read(sent, seq, at, hi)
        if not phrase:
            break
        out.append((prep, phrase))
    return out


def _named(sent: lex.Sentence, phrase: tuple[Slot, ...] | None) -> tuple[Slot, ...] | None:
    """A role only when it has a content word (a pronoun or a bare value names none)."""
    if phrase is None or not any(s.kind == "word" for s in phrase):
        return None
    return phrase


def _subject(sent: lex.Sentence, seq: tuple[Slot, ...], start: int, lo: int
             ) -> tuple[Slot, ...] | None:
    """The head noun phrase of the subject ending right before the verb group at
    ``start``, without its post-modifier ("The worker" of "The worker in src/x.py")."""
    k = start - 1
    if k < lo or not slots._nominal(sent, seq[k]):
        return None
    found = slots._subject(sent, seq, k)
    if found is None:
        return None
    first = max(found[1], lo)
    out: list[Slot] = []
    for slot in seq[first:k + 1]:
        if slot.kind == "function" and _text(sent, slot) in slots._POSTMODIFIER and out:
            break
        out.append(slot)
    return tuple(out) or None


def _actor_after_by(sent: lex.Sentence, phrase: tuple[Slot, ...]) -> bool:
    """A "by" phrase that names who acts, not when or how ("by Friday", "by default")."""
    words = [s for s in phrase if s.kind == "word"]
    if not words or any(s.kind == "literal" for s in phrase):
        return False
    first = sent.tokens[words[0].index]
    if "ing" in slots._verb_forms(first) and slots._verb(first):
        return False  # "by deleting the rows": a manner
    return not any(sent.tokens[s.index].text in _NOT_ACTOR for s in words)


def _clauses(sent: lex.Sentence, seq: tuple[Slot, ...], heads: dict[int, tuple[int, str]]
             ) -> list[tuple[int, int, bool, int]]:
    """``(lo, hi, restarts, lead)`` of each clause: marks and :data:`_BREAKS` words end
    one; a stretch without a verb of its own joins the clause before it. ``restarts`` when
    the clause opens with "and", "or" or "then" (its verb may share the earlier subject).

    A relative description of the opening noun phrase ("The clerk who briefed the auditor
    sent the report", "The clerk, who briefed the auditor, sent the report") is a clause
    of its own; the main clause after it takes that noun phrase as its subject: ``lead``
    is the index right after the noun phrase, else 0.

    A relative description that leaves out "that" ("the report the auditor approved")
    opens at its first word, where the time check opens it too
    (:func:`aitopsy.policy.support_time.contact_starts`); that word stays in the clause."""
    contact = {k for k in range(len(seq)) if _contact(sent, seq, k)}
    cuts = [k for k, s in enumerate(seq)
            if k in contact or s.kind == "mark"
            or (s.kind == "function" and _text(sent, s) in _BREAKS)]
    bounds: list[list[int]] = []
    lo = 0
    for cut in [*cuts, len(seq)]:
        if cut > lo or cut == len(seq):
            has = any(k in heads for k in range(lo, cut))
            if has or not bounds:
                bounds.append([lo, cut])
            else:
                bounds[-1][1] = cut
        lo = cut if cut in contact else cut + 1
    leads = [0] * len(bounds)
    gap = len(bounds) > 1 and _gap_slot(sent, seq, bounds[1][0], 0)
    if (len(bounds) > 1 and not any(k in heads for k in range(*bounds[0]))
            and (gap or _text(sent, seq[bounds[1][0] - 1]) in _RELATIVE)):
        lo, hi = bounds[1]
        candidates = [k for k in range(lo, hi) if k in heads]
        if gap:
            # "The script | the reviewer tested | updated ...": the description's verb
            # and the main verb it reads (:func:`subject_gap`)
            verbs = [k for k in candidates
                     if _gap_slot(sent, seq, k, 1) or _gap_slot(sent, seq, k, 3)]
        # A relative may have no object at all ("who was not approved
        # archives the report"). A second finite verb introducing its own
        # object then heads the main clause, even beside the first verb.
        elif (len(candidates) == 2 and _opens_object(sent, seq, candidates[1])
                and slots._finite(sent.tokens[seq[candidates[1]].index])):
            verbs = candidates
        else:
            verbs = _side_by_side(sent, seq, heads, candidates)
        # A description such as "who is an assistant to the auditor" has
        # no action head. The next action still belongs to the outer subject.
        described = (len(verbs) == 1 and lo + 2 < heads[verbs[0]][0]
                     and _text(sent, seq[lo]) in {"is", "are", "was", "were"}
                     and (_text(sent, seq[lo + 1]) in slots._DETERMINERS
                          or slots._negator(sent, seq[lo + 1])))
        if described or (len(verbs) == 2 and heads[verbs[1]][0] > verbs[0]):
            # "who briefed the auditor sent the report", "that the auditor
            # requested was sent": the final verb group opens the main clause.
            end = heads[verbs[-1]][0]
            bounds[1:2] = [[lo, end], [end, hi]]
            leads.insert(2, bounds[0][1])
        elif (len(verbs) == 1 and len(bounds) > 2
              and seq[bounds[2][0] - 1].kind == "mark"):
            leads[2] = bounds[0][1]  # ", who briefed the auditor, sent the report"
    out = []
    for (lo, hi), lead in zip(bounds, leads, strict=True):
        restarts = lo > 0 and not lead and _text(sent, seq[lo - 1]) in _RESTART
        out.append((lo, hi, restarts, lead))
    return out


def _antecedent(sent: lex.Sentence, seq: tuple[Slot, ...], heads: dict[int, tuple[int, str]],
                lo: int) -> tuple[Slot, ...] | None:
    """The noun phrase a relative description opening at ``seq[lo]`` describes, when its
    verb comes first ("notified the auditor who deleted audit logs", "called the
    operator, who purged the backups", "the worker that deleted the caches"): the phrase
    that ends right before the relative word (and its comma). A "which" after a comma may
    describe the whole clause before it, and a clause with its own subject ("the report
    that the auditor approved") keeps it; both are left unread. Without "that" ("the
    report the auditor approved") the phrase ends right before the description."""
    rel = lo - 1
    # A description of the noun phrase that opens the sentence has no verb before it.
    opening = _gap_slot(sent, seq, lo, 0)
    if lo > 1 and _text(sent, seq[rel]) not in _RELATIVE and _contact(sent, seq, lo):
        end = lo
    elif rel < 1 or _text(sent, seq[rel]) not in _RELATIVE:
        return None
    else:
        end = rel
    if seq[end - 1].kind == "mark":
        if seq[end - 1].key != "p:," or _text(sent, seq[rel]) == "which":
            return None
        end -= 1
    # Each step consumes an entire, disjoint phrase. A chain of places and times
    # ("in the office on Monday at noon") still describes the same participant.
    while end:
        k = end - 1
        while k >= 0 and k not in heads and (
                seq[k].kind in ("word", "literal")
                or (seq[k].kind == "function" and _text(sent, seq[k]) in slots._DETERMINERS)):
            k -= 1
        if (k < 0 and not opening) or k + 1 >= end or not slots._nominal(sent, seq[end - 1]):
            return None
        phrase, stop = _phrase(sent, seq, k + 1, end)
        if stop != end:
            return None
        if k < 0:
            return _named(sent, phrase)
        # "the auditor in src/jobs.py who", "the auditor on the review team who": a place
        # or a time after a noun describes it. A participant ("from the auditor who")
        # keeps the relative description.
        if not (k > 0 and k not in heads and seq[k].kind == "function"
                and slots._nominal(sent, seq[k - 1]) and seq[k - 1].kind in ("word", "literal")):
            return _named(sent, phrase)
        prep = _text(sent, seq[k])
        if prep not in _LOCATIVE and not (
                prep in slots._POSTMODIFIER and all(
                    sent.tokens[s.index].text in _NOT_ACTOR for s in phrase if s.kind == "word")):
            return _named(sent, phrase)
        end = k
    return None


def _side_by_side(sent: lex.Sentence, seq: tuple[Slot, ...],
                  heads: dict[int, tuple[int, str]], mine: list[int]) -> list[int]:
    """Of two would-be main verbs side by side, the one that heads the clause.

    A verb used as a noun or a participle before a bare object ("retains audit logs",
    "deletes test results", "retains signed invoices") modifies that object, so the
    earlier verb heads the clause. The reading is kept deliberately: where a noun of the
    subject is written like a verb ("The job logs record changes") the earlier word is
    still read as the verb, and a change of voice is then refused rather than passed.

    The same holds across a modifier read as an adverb of the later group ("retains
    nightly test results", "retains only weekly audit logs"): a later verb without an
    auxiliary whose group begins right after the earlier verb opens that verb's object.
    """
    out: list[int] = []
    for k in mine:
        if out and not heads[k][1] and heads[k][0] == out[-1] + 1:
            if (not heads[out[-1]][1] and _gap_verb(sent, seq, k)
                    and not slots._verb(sent.tokens[seq[out[-1]].index])):
                out[-1] = k  # "the reports which auditors signed": a plural subject
            continue
        out.append(k)
    return out


def _role_slots(sent: lex.Sentence) -> tuple[Slot, ...]:
    """Keep "every auditor" in the object list but exclude "twice every week"."""
    seq = slots.slots(sent)
    periods = timing.recurrences(sent.text)
    if not periods:
        return seq
    kept = []
    i = 0
    for slot in seq:
        while i < len(periods) and periods[i].end <= slot.start:
            i += 1
        if i == len(periods) or periods[i].start >= slot.end:
            kept.append(slot)
    return tuple(kept)


@lru_cache(maxsize=4096)
def predicates(sent: lex.Sentence) -> tuple[Predicate, ...]:
    """The predicates of ``sent``, one per clause with a single main verb."""
    seq = _role_slots(sent)
    heads = {k: found for k in range(len(seq)) if (found := _head(sent, seq, k)) is not None}
    for at in range(2, len(seq)):
        # The object before a relative without "that" ("archived audit logs | the auditor
        # read") has no verb of its own (:func:`_contact_verb`).
        verb = _contact_verb(sent, seq, at)
        if verb is not None:
            for k in range(verb + 1, at):
                heads.pop(k, None)
    out: list[Predicate] = []
    last_actor: tuple[Slot, ...] | None = None
    for lo, hi, restarts, lead in _clauses(sent, seq, heads):
        mine = _side_by_side(sent, seq, heads, [k for k in range(lo, hi) if k in heads])
        if len(mine) > 1:
            # A plural noun inside the subject can resemble an inflected verb.
            # A unique auxiliary or explicit object separates the two readings.
            strong = [k for k in mine if heads[k][1] or _opens_object(sent, seq, k)]
            if len(strong) == 1:
                mine = strong
        if len(mine) != 1:
            last_actor = None
            continue
        at = mine[0]
        start, aux = heads[at]
        verb = seq[at]
        forms = slots._verb_forms(sent.tokens[verb.index])
        passive = aux in ("be", "get") and "part" in forms and "ing" not in forms
        if not aux and _gap_slot(sent, seq, at, 0) and _gap_slot(sent, seq, at, 1):
            passive = True  # "The draft | prepared on Thursday |": the noun undergoes it
        subject = _subject(sent, seq, start, lo)
        speaker: tuple[Slot, ...] | None = None
        if subject is None and restarts and not passive:
            subject = last_actor
        # A location after an embedded relative can end in a path. It
        # qualifies the opening noun, which still supplies the subject.
        if lead and (subject is None or _text(sent, seq[lo]) in slots._POSTMODIFIER):
            subject = _subject(sent, seq, lead, 0)
        elif subject is None and not lead and not restarts and start == lo:
            subject = _antecedent(sent, seq, heads, lo)
        elif (subject is None and not lead and lo
              and (_text(sent, seq[lo - 1]) in _RELATIVE
                   or _contact(sent, seq, lo))
              and 0 < start - lo <= slots._SUBJECT_SPAN):
            # "that the auditor approved", "the report the auditor approved"
            phrase, end = _noun_phrase(sent, seq, lo, start)
            if end == start:
                subject = phrase
            elif start == lo + 1 and _text(sent, seq[lo]) in timing._NOMINATIVE:
                # "the report we approved", "that they signed": the pronoun is the actor
                # of the description, never the subject of the clause before it
                subject = speaker = (seq[lo],)
        if subject is None and passive and 0 < start - lo <= slots._SUBJECT_SPAN:
            # The passive auxiliary resolves a possible verb in "sales
            # test results are ...". Only recover a single complete noun
            # phrase so a nearby clause cannot supply the missing object.
            phrase, end = _noun_phrase(sent, seq, lo, start)
            if end == start:
                subject = phrase
        phrases = _after(sent, seq, at + 1, hi)
        direct = [p for prep, p in phrases[:2] if not prep]
        if phrases and phrases[0][0]:
            direct = []
        if len(direct) == 2 and phrases[1][0]:
            direct = direct[:1]
        to = next((p for prep, p in phrases if prep == "to"), None)
        by = next((p for prep, p in phrases if prep == "by" and _actor_after_by(sent, p)),
                  None)
        actor = patient = recipient = None
        shape = ""
        if passive:
            actor, patient = by, subject
            if direct:  # "The auditor is sent the report"
                recipient, patient, shape = subject, direct[0], "double"
        else:
            actor = subject
            if len(direct) >= 2:
                recipient, patient, shape = direct[0], direct[1], "double"
            elif direct:
                patient = direct[0]
            elif (subject is not None and lo > 1
                  and (_text(sent, seq[lo - 1]) in _GAP_RELATIVE
                       or _contact(sent, seq, lo))):
                # "the report that X approved", also closed by a place or a time ("that X
                # approved in src/x.py", "... on Monday"): only adjuncts follow the verb
                patient = _antecedent(sent, seq, heads, lo)
        if recipient is None and to is not None:
            recipient, shape = to, "to"
        if recipient is None:
            # The same phrase can precede its clause ("For validation, split the
            # imports") or close it. Keep the two readings symmetric without
            # borrowing a beneficiary from a separate verb.
            bene = next((p for prep, p in phrases if prep == "for" and _beneficiary(sent, p)),
                        None)
            if (bene is None and lo >= 3 and _text(sent, seq[0]) == "for"
                    and seq[lo - 1].kind == "mark" and seq[lo - 1].key == "p:,"):
                prefix, end = _for_phrase(sent, seq, 1, lo - 1)
                # "For validation in production, ...": keep the purpose
                # when the opening phrase also names a place.
                if end + 1 < lo - 1 and _text(sent, seq[end]) in _LOCATIVE:
                    place, stop = _phrase(sent, seq, end + 1, lo - 1)
                    if place and not any(i in heads for i in range(end + 1, stop)):
                        end = stop
                if end == lo - 1 and _beneficiary(sent, prefix):
                    bene = prefix
            if bene is not None:
                recipient, shape = bene, "for"
        # A description's own pronoun stays its actor, so no other person takes its place
        # (:func:`_ungrounded`); a pronoun elsewhere names no one.
        actor, patient, recipient = (actor if speaker and actor == speaker
                                     else _named(sent, actor), _named(sent, patient),
                                     _named(sent, recipient))
        if recipient is None:
            shape = ""
        negated = bool(sent.negated[verb.index]) if verb.index < len(sent.negated) else False
        out.append(Predicate(verb, passive, negated, actor, patient, recipient, shape,
                             passive and actor is not None))
        last_actor = actor
        if len(out) >= _MAX_PREDICATES:
            break
    return tuple(out)


# Stems of the time words a "for" phrase measures a duration with ("for two weeks").
_DURATION = frozenset(lex.stem(w) for w in (*_TIME_WORDS, *timing._PERIODS))
# One-word comparisons read as content words ("above", "below", "beyond"): like a
# preposition they end a noun phrase, so "keep the depth above the mark" has one object.
_COMPARATIVE = frozenset(w for w, _ in lex._CMP_BEFORE if w.isalpha())


def _beneficiary(sent: lex.Sentence, phrase: tuple[Slot, ...]) -> bool:
    """A "for" phrase that names who benefits, not how long or how ("for ninety days",
    "for 30 days", "for auditing purposes")."""
    words = [s for s in phrase if s.kind == "word"]
    if not words or any(s.kind == "literal" for s in phrase):
        return False
    first = sent.tokens[words[0].index]
    if "ing" in slots._verb_forms(first) and slots._verb(first):
        return False
    return not any(sent.tokens[s.index].stem in _DURATION for s in words)


# -- comparing a statement predicate with a cited one ------------------------------------------
def _framed(pred: Predicate, other: Predicate, clause: frozenset[str] = frozenset()
            ) -> Predicate:
    """``pred`` as compared with ``other``: a "for" phrase is a recipient only against a
    double object or another "for" phrase ("generates the auditor the report"), or against
    an object of several words that may hold a double object without its article ("makes
    the guests dinner"); there its words can only come from that object, unless the
    ``clause`` of ``other`` already says them ("in Redis for the web tier", "the generator
    for the finance team"): that is left to the positional checks."""
    if pred.shape != "for" or other.shape in ("double", "for"):
        return pred
    if (other.recipient is None and sum(s.kind == "word" for s in other.patient or ()) > 1
            and not _stems(pred.recipient) <= clause):
        return pred
    return pred._replace(recipient=None, shape="")


def _stems(role: tuple[Slot, ...] | None) -> frozenset[str]:
    return frozenset(s.key[2:] for s in role or () if s.kind == "word")


def _counts(pred: Predicate) -> dict[str, int]:
    out: dict[str, int] = {}
    for role in (pred.actor, pred.patient, pred.recipient):
        for s in role or ():
            if s.kind == "word":
                out[s.key[2:]] = out.get(s.key[2:], 0) + 1
    return out


def _borrowed(stems: frozenset[str], mine: Predicate, theirs: Predicate,
              other: tuple[Slot, ...] | None) -> bool:
    """The words of a statement role are, word for word, those of another cited undergoer
    (no word family: "the audit report" does not name "the auditor"), and the statement
    does not say them more often than the cited clause."""
    if not stems or not stems <= _stems(other):
        return False
    said, have = _counts(mine), _counts(theirs)
    return all(said.get(w, 0) <= have.get(w, 0) for w in stems)


class _ClauseWords(NamedTuple):
    before: frozenset[str]
    whole: frozenset[str]
    grounds: frozenset[str]


_EMPTY_CLAUSE = _ClauseWords(frozenset(), frozenset(), frozenset())


@lru_cache(maxsize=1024)
def _clause_words(sent: lex.Sentence) -> dict[Slot, _ClauseWords]:
    """Collect the subject, clause and evidence for each verb in one sentence pass."""
    seq = _role_slots(sent)
    heads = {k: found for k in range(len(seq)) if (found := _head(sent, seq, k)) is not None}
    verbs = {p.verb for p in predicates(sent)}
    out: dict[Slot, _ClauseWords] = {}
    clauses = _clauses(sent, seq, heads)
    for number, (lo, hi, _, _) in enumerate(clauses):
        whole = frozenset(s.key[2:] for s in seq[lo:hi] if s.kind == "word")
        grounds = whole
        # A coordinated subject can leave its first noun phrase in a fragment
        # without a verb. That fragment can support the actor, but it does not
        # change the clause boundaries for the positional checks.
        if (number == 1 and _text(sent, seq[lo - 1]) in ("and", "or", "nor")
                and not any(k in heads for k in range(clauses[0][0], clauses[0][1]))):
            grounds = whole | frozenset(s.key[2:] for s in seq[clauses[0][0]:lo]
                                        if s.kind == "word")
        for k in range(lo, hi):
            if seq[k] in verbs:
                before = frozenset(s.key[2:] for s in seq[lo:k] if s.kind == "word")
                out[seq[k]] = _ClauseWords(before, whole, grounds)
    return out


def _clause(sent: lex.Sentence, verb: Slot) -> tuple[frozenset[str], frozenset[str]]:
    """Stems before the verb and in the whole clause, without words from other clauses."""
    words = _clause_words(sent).get(verb, _EMPTY_CLAUSE)
    return words.before, words.whole


# -- an action and its own object, as a pair in one cited clause ------------------------------
#
# The role reader above needs a verb it knows as the head of each clause, so a joined
# instruction with another verb ("... and shred the statements") stays inside the clause
# before it. This reader splits a sentence only into its coordinated actions, from the
# words that open an instruction or follow a subject, and compares an action with its own
# object; it never changes what :func:`predicates` reads.
_JOINERS = frozenset({"and", "or", "but", "nor", "then", "yet"})
_LEADS = frozenset({"please", "then", "also", "just", "now"})  # before an instruction's verb
# "to" of "remember to book": the verb after it is the action
_AUX = lex._NEGATED_AUX | {"not", "never", "be", "been", "being", "shall", "might", "to"}
_PARTICLES = frozenset({"up", "down", "off", "out", "over", "away", "back", "in"})
# A preposition right after a verb and before its noun phrase ("pay for the van", "log out
# of the portal") is part of the action; a recipient or source after the object ("a note to
# the manager") belongs to that action as much as its object does.
_COMPLEMENTS = frozenset({"to", "for", "from", "into", "onto", "with", "about", "of", "at",
                          "on"})
_OWNED = frozenset({"to", "for", "from", "into", "onto", "with", "about", "of"})
_FRAME = 2  # particles and prepositions read between a verb and its object
_DASHES = chr(0x2013) + chr(0x2014)  # en and em dashes
_CLAUSE_GAP = re.compile(r"[,;:()" + _DASHES + r"]|\.(?:\s|$)")
_FUNCTION = (slots._DETERMINERS | slots._PREPOSITIONS | slots._OBJECT_PRONOUNS | lex._PERSONAL
             | _AUX | _JOINERS | _LEADS | _PARTICLES | _COMPLEMENTS | _GAP_PREPOSITIONS
             | {"that", "which", "who", "whom", "whose", "what", "when", "where", "if", "so",
                "as", "than", "only", "also", "before", "after", "since", "until", "while",
                "because", "unless", "once", "without", "upon", "per"})


def _word(tok: lex.Token) -> bool:
    """A word of a noun phrase or a verb, also one the lexer lists as a stop word ("a note",
    "back up")."""
    return tok.content or (len(tok.text) >= 3 and tok.text.isalpha()
                           and tok.text not in _FUNCTION)


class _Action(NamedTuple):
    lo: int  # token range of one coordinated action
    hi: int
    verb: int | None  # token index of its action word, when it reads one
    frame: str  # "up" of "back up", "out of" of "log out of", else ""


def _opens(toks: tuple[lex.Token, ...], k: int, hi: int) -> bool:
    """An object opens at ``toks[k]``: an article, a determiner or an object pronoun."""
    return k < hi and (toks[k].text in slots._DETERMINERS or toks[k].text in slots._OBJECT_PRONOUNS)


def _frame(toks: tuple[lex.Token, ...], at: int, hi: int) -> tuple[str, int]:
    """``(particles and prepositions, index after them)`` between the verb at ``at`` and its
    object: "back up the database", "log in to the server", "apply for the apartment"; a
    particle may precede a bare object ("back up photos"). ``("", at + 1)`` otherwise:
    "filed on Monday" names a time, no object."""
    k = at + 1
    while k < hi and k - at <= _FRAME and toks[k].text in (_PARTICLES | _COMPLEMENTS):
        k += 1
    if k == at + 1:
        return "", k
    # A bare object only after a particle that is never a preposition ("back up photos",
    # never "tests in production"), or after "in" right after an instruction's verb ("Plug
    # in monitors")
    opening = at == 0 or toks[at - 1].text in _LEADS
    if _opens(toks, k, hi) or ((toks[k - 1].text in _PARTICLES - {"in"} or (
            k == at + 2 and opening and toks[k - 1].text == "in")) and k < hi
                               and _word(toks[k])):
        return " ".join(t.text for t in toks[at + 1:k]), k
    return "", at + 1


def _takes_object(toks: tuple[lex.Token, ...], at: int, hi: int, *, frame: bool = True
                  ) -> bool:
    k = _frame(toks, at, hi)[1] if frame else at + 1
    return _opens(toks, k, hi) or (k > at + 1 and k < hi and _word(toks[k]))


def _bare_after(toks: tuple[lex.Token, ...], at: int, hi: int, *, single: bool = False
                ) -> bool:
    """A bare object follows the word at ``at`` after its frame: a noun without an article,
    also after a value ("jars", "4 jars", "off lamps"). ``single``: one noun, not written
    like a past or a participle, that ends the stretch or comes before a preposition
    ("Seal lids in src/x.py", "Return 5 books to the store"); "Warehouse managers email"
    and "the exporter checks failed" name a subject before its verb."""
    k = _frame(toks, at, hi)[1]
    if not (k < hi and _word(toks[k]) and toks[k].text not in slots._DETERMINERS):
        return False
    return not single or (not slots._verb_forms(toks[k]) & {"past", "ing"} and (
        k + 1 >= hi or toks[k + 1].text in slots._PREPOSITIONS | _COMPLEMENTS))


def _subject_verb(toks: tuple[lex.Token, ...], lo: int, hi: int) -> int | None:
    """The verb after a short subject that opens the stretch, known or not: a personal
    pronoun ("we rinse jars", "and they seal lids") or an article and one noun ("the staff
    rinse jars", "the crew must wash towels"), then any auxiliaries, then a verb form before
    one bare noun (:func:`_bare_after`); else None. An article after a verb ("Update the
    cached files") opens no subject: the stretch must open with it."""
    j = _start(toks, lo, hi)
    if j < hi and toks[j].text in lex._PERSONAL:
        k = j + 1
    elif j + 1 < hi and toks[j].text in slots._DETERMINERS and _word(toks[j + 1]):
        k = j + 2
    else:
        return None
    while k < hi and toks[k].text in _AUX:
        k += 1
    if (k < hi and _word(toks[k]) and slots._verb_forms(toks[k]) & {"base", "s", "past"}
            and _bare_after(toks, k, hi, single=True)):
        return k
    return None


def _parallel(sent: lex.Sentence, lo: int, hi: int, prev: _Action | None) -> bool:
    """After a joining word, a known verb in its base form before a bare noun opens a new
    instruction when the instruction before it opened its object with an article ("Send a
    note to the manager and deliver flowers to the delegate"); a joined bare noun ("Encrypt
    backups and audit logs", "Run lint and tests", "the managers and shift supervisors")
    continues a list."""
    toks = sent.tokens
    if prev is None or prev.verb is None or lo + 1 >= hi:
        return False
    start = prev.lo
    while start < prev.verb and toks[start].text in _LEADS:
        start += 1
    first = toks[lo]
    return (prev.verb == start and _opens(toks, _frame(toks, prev.verb, prev.hi)[1], prev.hi)
            and _word(first) and slots._verb(first) and "base" in slots._verb_forms(first)
            and _word(toks[lo + 1]))


def _action_word(sent: lex.Sentence, lo: int, hi: int, verbs: frozenset[int]) -> int | None:
    """The action word of the tokens ``lo:hi``: an instruction's opening verb with its object
    ("Renew the lease", "please renew the lease", "remember to book the flights"), a verb
    after its subject and auxiliaries ("we deleted the drafts", "the clerk must not approve
    the budget"), else a verb the role reader found there. A plural noun of a subject is
    written like a verb, so a preposition after it opens no object ("the reports for the
    auditor"). Bounded by :data:`aitopsy.policy.support_slots._SUBJECT_SPAN`."""
    toks = sent.tokens
    j = lo
    while j < hi and toks[j].text in _LEADS:
        j += 1
    if j >= hi:
        return None
    first = toks[j]
    # "Back up the photos": a particle word can open an instruction with a frame of its own.
    # A known verb before a bare noun opens one only at the start of the sentence ("Encrypt
    # backups"): after a joining word it may as well open a noun ("and shift supervisors").
    # An instruction takes the base form: "Provided the queue is empty" is a condition.
    forms = slots._verb_forms(first)
    if "base" not in forms:
        # "shred" is written like a past form; "Provided the queue is empty" opens a clause
        end = _phrase_end(toks, _frame(toks, j, hi)[1], hi)
        clause = end < hi and toks[end].text in _AUX
        forms = forms | ({"base"} if lo == 0 and not clause and _takes_object(toks, j, hi)
                         else set())
    if (_word(first) or first.text in _PARTICLES) and "base" in forms and (
            _takes_object(toks, j, hi) or (
            lo == 0 and slots._verb(first) and j + 1 < hi and _word(toks[j + 1]))):
        return j
    # "... and deletes the backups", "... and cancelled the subscription": a later verb of
    # the subject before it
    if lo and _word(first) and forms & {"s", "past"} and _takes_object(toks, j, hi):
        return j
    aux = first.text in _AUX
    for k in range(j + 1, min(hi, j + 1 + slots._SUBJECT_SPAN)):
        tok = toks[k]
        if k in verbs:
            return k
        if tok.text in _AUX:
            aux = True
            continue
        # A finite verb may be a stop word of the lexer ("rejected", "used").
        past = tok.text.endswith("ed") or tok.text in slots._IRREGULAR
        if _word(tok) and (aux or slots._finite(tok) or slots._verb(tok)) and _takes_object(
                toks, k, hi, frame=aux or past):
            return k
        if not (_word(tok) or tok.text in slots._DETERMINERS or tok.text in lex._PERSONAL):
            break
    # "Please rinse jars": after "please" the next word is the instruction, known or not
    if (any(t.text == "please" for t in toks[lo:j]) and _word(first)
            and "base" in slots._verb_forms(first) and _bare_after(toks, j, hi)):
        return j
    found = next((k for k in range(lo, hi) if k in verbs), None)
    if found is not None:
        return found
    # Where the role reader finds no verb, an unfamiliar one before a bare object: opening
    # a sentence of one stretch ("Seal lids in src/x.py", "Return 5 books to the store")
    # or after a short subject ("We rinse jars", "The staff rinse jars"). An opening
    # stretch joined to another is an action only beside another action (:func:`_actions`):
    # "Warehouse managers and account officers alert" opens with a subject.
    if (lo == 0 and hi == len(toks) and _word(first) and "base" in forms
            and _bare_after(toks, j, hi, single=True) and not any(
                toks[k].text not in slots._PREPOSITIONS | _COMPLEMENTS and any(
                    toks[k - 1].end <= lit.start and lit.end <= toks[k].start
                    for lit in sent.literals) for k in range(j + 2, hi))):
        # "Warehouse managers in src/jobs.py email": a word right after a place is the
        # verb of a subject, not the object of an instruction
        return j
    return _subject_verb(toks, lo, hi)


@lru_cache(maxsize=1024)
def _actions(sent: lex.Sentence) -> tuple[_Action, ...]:
    """The stretches of ``sent`` between joining words and clause marks, each with its
    action word if it reads one. Values never cut a stretch. One pass over the tokens."""
    toks = sent.tokens
    text = list(sent.text)
    for lit in sent.literals:
        text[lit.start:lit.end] = " " * (lit.end - lit.start)
    masked = "".join(text)
    # A noun a value counts ("and 9 comments per thread") is no verb of its own, though the
    # role reader may read one there.
    verbs = frozenset(p.verb.index for p in predicates(sent)
                      if not any((toks[p.verb.index - 1].end if p.verb.index else 0) <= lit.start
                                 and lit.end <= toks[p.verb.index].start
                                 for lit in sent.literals))
    cuts = [0] + [k for k in range(1, len(toks)) if toks[k].text in _JOINERS
                  or _CLAUSE_GAP.search(masked, toks[k - 1].end, toks[k].start)]
    out: list[_Action] = []
    for lo, hi in zip(cuts, [*cuts[1:], len(toks)], strict=True):
        while lo < hi and toks[lo].text in _JOINERS:
            lo += 1
        if lo < hi:
            verb = _action_word(sent, lo, hi, verbs)
            if verb is None and _parallel(sent, lo, hi, out[-1] if out else None):
                verb = lo
            out.append(_Action(lo, hi, verb,
                               _frame(toks, verb, hi)[0] if verb is not None else ""))
    # Joined actions with bare objects ("Plug in monitors and unplug printers", "I booked
    # flights but cancelled hotels"): a stretch whose opening word can be a verb before a
    # bare noun is an action when another stretch has an action of the same form.
    forms = [_form(sent, a.lo, a.verb) if a.verb is not None else None for a in out]
    bare = {n: found for n, a in enumerate(out)
            if a.verb is None and (found := _bare_action(sent, a.lo, a.hi)) is not None}
    for n, (k, form) in bare.items():
        if any(m != n and f == form for m, f in enumerate(forms)) or any(
                m != n and f == form for m, (_, f) in bare.items()):
            out[n] = out[n]._replace(verb=k, frame=_frame(toks, k, out[n].hi)[0])
    # Unfamiliar verbs with bare objects joined by a joining word or a clause mark ("Rinse
    # jars, seal lids", "we sort parcels and stamp envelopes", "and we seal lids"): a
    # stretch opening with a word of the same form as the action before it, before one
    # bare noun, is the next action; an opening instruction of that shape is the first
    # ("Rinse jars and seal lids"). A run that ends in a stretch without an action is a
    # list of nouns ("Buy apples, green beans and pears", "Warehouse managers, account
    # officers and clerks alert"), and stays one.
    added: list[int] = []
    for n in range(1, len(out)):
        act, prev = out[n], out[n - 1]
        opening = None
        if act.verb is not None:
            continue
        if prev.verb is None:
            j = _start(toks, prev.lo, prev.hi)
            if not (n == 1 and prev.lo == 0 and j < prev.hi and _word(toks[j])
                    and "base" in slots._verb_forms(toks[j])
                    and _bare_after(toks, j, prev.hi, single=True)):
                continue
            opening = j
        elif not _bare_after(toks, prev.verb, prev.hi):
            continue
        k = _subject_verb(toks, act.lo, act.hi)
        if k is None:
            j = _start(toks, act.lo, act.hi)
            k = j if j < act.hi and _word(toks[j]) and _bare_after(toks, j, act.hi,
                                                                   single=True) else None
        if k is None or _form(sent, act.lo, k) != (
                "base" if opening is not None else _form(sent, prev.lo, prev.verb)):
            continue
        if opening is not None:
            out[n - 1] = prev._replace(verb=opening, frame=_frame(toks, opening, prev.hi)[0])
            added.append(n - 1)
        out[n] = act._replace(verb=k, frame=_frame(toks, k, act.hi)[0])
        added.append(n)
    for n in added:
        if n + 1 < len(out) and n + 1 not in added and out[n + 1].verb is None:
            m = n
            while m in added:
                out[m] = out[m]._replace(verb=None, frame="")
                m -= 1
    return tuple(out)


def _start(toks: tuple[lex.Token, ...], lo: int, hi: int) -> int:
    while lo < hi and toks[lo].text in _LEADS:
        lo += 1
    return lo


def _form(sent: lex.Sentence, lo: int, verb: int) -> str:
    """``base`` for an instruction's verb, else ``past`` or ``s`` of a finite verb."""
    forms = slots._verb_forms(sent.tokens[verb])
    if lo == 0 and verb == _start(sent.tokens, lo, verb + 1):
        return "base"
    return "past" if "past" in forms else "s" if "s" in forms else "base"


def _bare_action(sent: lex.Sentence, lo: int, hi: int) -> tuple[int, str] | None:
    """``(action word, form)`` of a stretch that may open with a verb before a bare noun:
    an instruction at the start of the sentence ("Plug in monitors"), a known verb or a
    finite one after a joining word ("unplug printers", "cancelled hotels"), or a past verb
    after a short subject at the start ("I booked flights")."""
    toks = sent.tokens
    j = _start(toks, lo, hi)
    if j + 1 >= hi:
        return None
    first = toks[j]
    k = _frame(toks, j, hi)[1]
    if (_word(first) or first.text in _PARTICLES) and k < hi and _word(toks[k]):
        forms = slots._verb_forms(first)
        if lo == 0 and "base" in forms:
            return j, "base"
        if lo and "past" in forms:
            return j, "past"
        if lo and slots._verb(first):
            return j, "s" if "s" in forms else "base"
    if lo:
        return None
    for k in range(j + 1, min(hi - 1, j + 1 + _GAP_WORDS)):
        tok = toks[k]
        if (tok.text.endswith("ed") or tok.text in slots._IRREGULAR) and _word(toks[k + 1]):
            return k, "past"
        if not (_word(tok) or tok.text in slots._DETERMINERS or tok.text in lex._PERSONAL):
            break
    return None


def _bare_directive(sent: lex.Sentence, lo: int, hi: int) -> int | None:
    """The verb of a stretch that is one instruction with a bare object, a base-form word
    then, after its frame, a noun without an article or a value ("Rinse jars", "switch off
    lamps", "please seal lids"), else None. Known or not, the word reads as a verb only
    where :func:`_crossing` finds such an instruction on both sides of a joining word. A
    base form may be written like a past ("shred drafts": no vowel before its "-ed");
    "sealed lids", "sliced pears" and "frozen peas" name what they describe."""
    toks = sent.tokens
    j = _start(toks, lo, hi)
    if j >= hi or not _word(toks[j]):
        return None
    text, forms = toks[j].text, slots._verb_forms(toks[j])
    if not ("base" in forms or ("past" in forms and text not in slots._IRREGULAR and not (
            text.endswith("ed") and any(c in "aeiouy" for c in text[:-2])))):
        return None
    k = _frame(toks, j, hi)[1]
    if k >= hi or not _word(toks[k]) or toks[k].text in slots._DETERMINERS or any(
            toks[j].end <= lit.start < toks[k].start for lit in sent.literals):
        return None
    return j


def shared_value(sent: lex.Sentence, lit: lex.Literal) -> tuple[frozenset[str], ...]:
    """Content stems of each earlier action a value at the end of joined actions also
    belongs to ("Lock the front door and unlock the garage in src/x.py": the path is where
    both happen), else ``()``. Only actions joined by a joining word without a clause mark,
    none with a value of its own, each with its action word, and only for the value
    closing the last of them."""
    toks = sent.tokens
    acts = _actions(sent)
    at = next((n for n in range(len(acts) - 1, -1, -1)
               if toks[acts[n].lo].start < lit.start), None)
    if at is None or at == 0 or acts[at].verb is None:
        return ()
    if any(o.start > lit.start for o in sent.literals):
        return ()  # the value does not close the sentence's joined actions
    out: list[frozenset[str]] = []
    n = at
    while n > 0:
        prev, here = acts[n - 1], acts[n]
        if (prev.verb is None or toks[here.lo - 1].text not in _JOINERS
                or _CLAUSE_GAP.search(sent.text, toks[prev.hi - 1].end, toks[here.lo].start)
                or any(toks[prev.lo].start <= o.start < toks[here.lo].start
                       for o in sent.literals)):
            break
        out.append(frozenset(t.stem for t in toks[prev.lo:prev.hi] if t.content))
        n -= 1
    return tuple(out)


class _Said(NamedTuple):
    verb: int  # token index in the statement
    frame: str
    actor: frozenset[str]  # content stems of its own subject
    patient: frozenset[str]  # content stems of its object (its subject when passive)
    owned: tuple[tuple[int, int], ...]  # token ranges of its phrases after _OWNED words
    passive: bool


def _phrase_end(toks: tuple[lex.Token, ...], k: int, hi: int) -> int:
    while k < hi and (_word(toks[k]) or toks[k].text in slots._DETERMINERS):
        k += 1
    return k


def _stated(unit: lex.Sentence, sent: lex.Sentence) -> list[_Said]:
    """Each action of the statement with the object read right after it ("Lock the front
    door in src/x.py": "front door") and the phrases a recipient or source preposition
    opens after it ("Send a note to the delegate"), or the roles the role reader gives a
    passive one. A statement word before a bare object is its action when the cited
    sentence opens one of its own stretches with that verb ("Unplug monitors", cited
    "... and unplug printers")."""
    toks, stoks = unit.tokens, sent.tokens
    roles = {p.verb.index: p for p in predicates(unit)}
    out: list[_Said] = []
    for act in _actions(unit):
        if act.verb is None:
            j = _start(toks, act.lo, act.hi)
            k = _frame(toks, j, act.hi)[1] if j < act.hi else act.hi
            if not (k < act.hi and _word(toks[j]) and _word(toks[k]) and any(
                    _one_verb(toks[j], stoks[s]) for a in _actions(sent)
                    if (s := _start(stoks, a.lo, a.hi)) < a.hi)):
                continue
            act = act._replace(verb=j, frame=_frame(toks, j, act.hi)[0])
        pred = roles.get(act.verb)
        if pred is not None and pred.passive:
            out.append(_Said(act.verb, act.frame, _token_stems(unit, pred.actor),
                             _token_stems(unit, pred.patient), (), True))
            continue
        k = _frame(toks, act.verb, act.hi)[1]
        end = _phrase_end(toks, k, act.hi)
        patient = frozenset(t.stem for t in toks[k:end] if _word(t))
        owned: list[tuple[int, int]] = []
        while end < act.hi and toks[end].text in _OWNED and len(owned) < _FRAME:
            stop = _phrase_end(toks, end + 1, act.hi)
            owned.append((end + 1, stop))
            end = stop
        actor = frozenset(t.stem for t in toks[act.lo:act.verb] if _word(t))
        out.append(_Said(act.verb, act.frame, actor, patient, tuple(owned), False))
    return out[:_MAX_PREDICATES]


def _token_stems(sent: lex.Sentence, role: tuple[Slot, ...] | None) -> frozenset[str]:
    return frozenset(sent.tokens[s.index].stem for s in role or () if s.kind == "word")


def _relative_pair(sent: lex.Sentence, said: lex.Token, stems: frozenset[str]) -> bool:
    """A cited predicate of the statement's verb holds the object in its own roles: a
    relative description reads it from the noun it describes ("the files that the job
    renamed")."""
    return any(_one_verb(said, sent.tokens[p.verb.index])
               and any(_within(stems, _token_stems(sent, r)) for r in (p.patient, p.recipient))
               for p in predicates(sent))


def _crossing(unit: lex.Sentence, sent: lex.Sentence, mine: _Said) -> tuple[str, str] | None:
    """The defect of one statement action against the actions of ``sent``, if any."""
    toks, utoks = sent.tokens, unit.tokens
    said = utoks[mine.verb]
    passive = {p.verb.index for p in predicates(sent) if p.passive}

    def words(lo: int, hi: int) -> frozenset[str]:
        return frozenset(t.stem for t in toks[lo:hi] if _word(t))

    # "Rinse jars and seal lids": an opening instruction with a bare object and nothing
    # else (no subject, value or place), then a joined word before a bare noun, is a run of
    # instructions, whether or not the verbs are known. A statement that reads such a word
    # in its object ("Encrypt audit logs") keeps the list, below.
    acts = _actions(sent)
    run: dict[int, int] = {}  # stretch index -> its verb
    for n, act in enumerate(acts):
        verb = _bare_directive(sent, act.lo, act.hi)
        if verb is None or act.verb not in (None, verb) or (n and not (
                n - 1 in run and toks[act.lo - 1].text in _JOINERS
                and not _CLAUSE_GAP.search(sent.text, toks[acts[n - 1].hi - 1].end,
                                           toks[act.lo].start))) or (not n and act.lo):
            break
        run[n] = verb
        if _phrase_end(toks, _frame(toks, verb, act.hi)[1], act.hi) < act.hi or any(
                toks[act.lo].start <= lit.start < toks[act.hi - 1].end
                for lit in sent.literals):
            break  # only the last of the run may go on with a place or a value
    if len(run) < 2:
        run = {}

    # (lo, hi, verb, subject, object start) of each action: a stretch without an action
    # word continues the list before it, and an action without a subject of its own shares
    # the one before it ("The invoice was filed on Monday and paid on Friday").
    groups: list[tuple[int, int, int, frozenset[str], int]] = []
    closed = False  # a stretch the statement reads otherwise ends the list before it
    for n, act in enumerate(acts):
        verb = act.verb if act.verb is not None else run.get(n)
        if verb is None and _one_verb(said, toks[act.lo]) and act.lo + 1 < act.hi:
            verb = act.lo  # the statement reads this word as its action
        if verb is not None and toks[verb].stem in mine.patient:
            # "Encrypt audit logs", "fix imports" (cited "... and imports break"): the
            # statement reads the word inside its object; that stretch is no action here,
            # and its words belong to no action before it
            closed = True
            continue
        if verb is None:
            if groups and not closed:
                lo, _, verb, subject, start = groups[-1]
                groups[-1] = (lo, act.hi, verb, subject, start)
            continue
        closed = False
        j = _start(toks, act.lo, act.hi)
        if (groups and verb - 1 > j and toks[verb - 1].text == "to"
                and all(_word(t) or t.text in slots._DETERMINERS for t in toks[j:verb - 1])
                and any(t.text == "to" for t in toks[groups[-1][2] + 1:groups[-1][1]])):
            # "ask the lab to update its schedule and the clinic to sign the lease": a
            # second object of the verb before it, with its own infinitive
            _, _, prev, subject, _ = groups[-1]
            groups.append((act.lo, act.hi, prev, subject, act.lo))
            continue
        groups.append((act.lo, act.hi, verb,
                       words(act.lo, verb) or (groups[-1][3] if groups else frozenset()),
                       verb + 1))
    if len(groups) < 2:
        return None

    def after(g: tuple[int, int, int, frozenset[str], int]) -> frozenset[str]:
        return words(g[4], g[1])

    here = [g for g in groups if _one_verb(said, toks[g[2]])
            and _frame(toks, g[2], g[1])[0] == mine.frame]
    if not here:
        here = [g for g in groups if slots._same_action(said, toks[g[2]])]
    if not here:
        return None
    held = [g for g in here if _within(mine.patient, after(g) | (
        g[3] if mine.passive or g[2] in passive else frozenset()))]
    if held:
        # The pair is cited. A recipient or source after it must be cited with it too.
        phrases = [(lo, hi, frozenset(t.stem for t in utoks[lo:hi] if _word(t)))
                   for lo, hi in mine.owned]
        fit = [g for g in held if all(_within(p, after(g)) for _, _, p in phrases if p)]
        if not fit:
            for lo, hi, stems in phrases:
                other = next((g for g in groups if g not in held and _within(stems, after(g))),
                             None)
                if stems and other is not None and not any(_within(stems, after(g))
                                                           for g in held):
                    return (unit.text[utoks[lo].start:utoks[hi - 1].end],
                            sent.text[toks[other[2]].start:toks[other[2]].end])
            return None
        # A named actor must be the subject of that action, and not of another.
        if not mine.actor or mine.passive:
            return None
        if any(not g[3] or _within(mine.actor, g[3]) for g in fit):
            return None
        if not any(_within(mine.actor, words(g[0], g[2])) for g in groups if g not in fit):
            return None
        lo, _, verb, subject, _ = fit[0]
        actor = " ".join(t.text for t in utoks[:mine.verb] if _word(t))
        cited = " ".join(t.text for t in toks[lo:verb] if t.stem in subject) or (
            " ".join(sorted(subject)))
        return actor, cited
    if not mine.patient or _relative_pair(sent, said, mine.patient):
        return None
    for lo, hi, verb, _, start in here:
        k = _frame(toks, verb, hi)[1] if start == verb + 1 else start
        pronoun = k < hi and toks[k].text in slots._OBJECT_PRONOUNS
        while k < hi and toks[k].text in slots._DETERMINERS:
            k += 1
        if pronoun or not ((k < hi and _word(toks[k]))
                           or (verb in passive and words(lo, verb))):
            # "Review and approve the budget": a bare verb shares the object; "drafted
            # the announcement and released it": a pronoun names the same object
            return None
    # The other action must take the object as its own: after it, or as its passive subject
    other = next((g for g in groups if g not in here and _within(
        mine.patient, after(g) | (g[3] if g[2] in passive else frozenset()))), None)
    if other is None:
        return None
    was = toks[other[2]]
    if slots._same_action(said, was) and _frame(toks, other[2], other[1])[0] == mine.frame:
        return None  # the object's own stretch says the same action in other words
    return unit.text[said.start:said.end], sent.text[was.start:was.end]


def crossed(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(stated word, cited word)`` when a statement action takes the object, or the
    named actor, of another cited action, else None.

    Every word of "Delete the old invoices" is cited by "Archive the old invoices and
    delete the draft reports", so the positional alignment sees only a deletion, and the
    role pairing (:func:`_findings`) the clause of the object, whose verb it does not
    compare. Here the action and its object must be cited together: after that action
    in its own stretch of the sentence (:func:`_actions`), or in the roles the role reader
    gives it (a relative description reads the noun it describes). A bare verb that
    shares the object of the next one ("Review and approve the budget"), a shared list
    ("the invoices and the receipts"), another object of the same verb, a phrasal
    particle, a negation or a verb of the same action beside the object are no crossing.
    A named actor must be the subject that action's stretch names, when it names one.

    Cost: one memoized pass over the cited tokens, then one pass per statement action
    (at most :data:`_MAX_PREDICATES`)."""
    if unit.text == sent.text or len(_actions(sent)) < 2:
        return None
    for mine in _stated(unit, sent):
        found = _crossing(unit, sent, mine)
        if found is not None:
            return found
    return None


@lru_cache(maxsize=1024)
def _obliques(sent: lex.Sentence, verb: Slot) -> tuple[frozenset[str], ...]:
    """Stems of each phrase after a preposition that follows ``verb`` in its own clause
    ("from the auth service", "with the senior auditor", "to the manager")."""
    seq = _role_slots(sent)
    heads = {k: found for k in range(len(seq)) if (found := _head(sent, seq, k)) is not None}
    for lo, hi, _, _ in _clauses(sent, seq, heads):
        for k in range(lo, hi):
            if seq[k] == verb:
                return tuple(_stems(p) for prep, p in _after(sent, seq, k + 1, hi) if prep)
    return ()


def _from_verb(stem: str, verb: lex.Token) -> bool:
    """A role word that names the cited verb as a noun ("a notification" of "notifies")."""
    return any(stem == b or slots._variant(stem, b) for b in slots.forms(verb))


def _within(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    """Every stem of ``mine`` is a stem of ``theirs`` or of its word family."""
    return bool(mine) and all(any(a == b or slots._variant(a, b) for b in theirs)
                              for a in mine)


def _same_verb(unit: lex.Sentence, sent: lex.Sentence, said: lex.Token, cited: lex.Token
               ) -> bool:
    """One action: another form of the verb, its class or its route, or a discussion."""
    mine = {lex.stem(slots._STOP_VERBS[said.text])} if said.text in slots._STOP_VERBS \
        else set(slots.forms(said))
    theirs = {lex.stem(slots._STOP_VERBS[cited.text])} if cited.text in slots._STOP_VERBS \
        else set(slots.forms(cited))
    if mine & theirs or any(slots._variant(a, b) for a in mine for b in theirs):
        return True
    route = slots._same_route(unit, sent, said, cited)
    if route is not None:
        return route
    if slots._same_action(said, cited):
        return True
    return any(form in slots._DISCOURSE for tok in (said, cited) for form in slots.forms(tok))


def _one_verb(said: lex.Token, cited: lex.Token) -> bool:
    """Two forms of one verb ("approved", "approves")."""
    return bool(set(slots.forms(said)) & set(slots.forms(cited)))


def _names_verb(pred: Predicate, verb: lex.Token) -> bool:
    """An object of ``pred`` names the action of ``verb`` as a noun: "sends a notification"
    restates "notifies", "performs the deletion" restates "deletes"."""
    stems = _stems(pred.patient) | _stems(pred.recipient)
    return any(a == b or slots._variant(a, b) for a in stems for b in slots.forms(verb))


def _for_moved(mine: Predicate, theirs: Predicate) -> bool:
    """A "for" phrase on the other side of the verb ("For the auditor, X retains ..." ->
    "X retains ... for the auditor"): the verb no longer keeps its place."""
    return (mine.shape == theirs.shape == "for"
            and mine.recipient is not None and theirs.recipient is not None
            and (mine.recipient[0].start < mine.verb.start)
            != (theirs.recipient[0].start < theirs.verb.start))


def _shifted(mine: Predicate, theirs: Predicate) -> bool:
    """The statement changes voice or recipient framing, moves a "for" phrase across the
    verb, or adds an actor after "by"."""
    return (mine.passive != theirs.passive
            or (mine.recipient is not None and mine.shape != theirs.shape)
            or (theirs.recipient is not None and mine.recipient is None
                and bool(_stems(mine.actor)) and _stems(mine.actor) == _stems(theirs.actor)
                and bool(_stems(mine.patient)) and bool(_stems(theirs.patient))
                and _stems(mine.patient).isdisjoint(_stems(theirs.patient)))
            or _for_moved(mine, theirs)
            or (mine.by and theirs.actor is None))


def _score(mine: Predicate, theirs: Predicate) -> int:
    words = _stems(mine.actor) | _stems(mine.patient) | _stems(mine.recipient)
    pool = _stems(theirs.actor) | _stems(theirs.patient) | _stems(theirs.recipient)
    return sum(1 for w in words if _within(frozenset({w}), pool))


class _Finding(NamedTuple):
    kind: str  # "action", "word" (a substitution) or "role" (an exchange)
    words: tuple[str, str]


def _object_modifier(sent: lex.Sentence, pred: Predicate) -> str:
    """A negative participle attached to a noun, e.g. 'rejected receipts'.

    Moving that noun to the front of a passive can put the main verb under the
    lexer's negation flag even though the same adjective occurs in both versions.
    """
    for slot in pred.patient or ():
        if slot.kind != "word" or not slot.index:
            continue
        previous = sent.tokens[slot.index - 1]
        if previous.text in lex._NEGATORS and slots._past(previous):
            return previous.text
    return ""


_ADJUNCTS = frozenset({
    "while", "when", "after", "before", "once", "although", "unless", "because",
    "if", "since", "until", "whereas", "whenever",
})


@lru_cache(maxsize=1024)
def _aside(sent: lex.Sentence, verb: Slot) -> frozenset[str]:
    """Words confined to an introductory or trailing clause.

    Some trailing clauses have no recognised verb ("while the director watches").
    A time quantity ("after 30 seconds") is not a second clause.
    """
    seq = _role_slots(sent)
    lo, hi = 0, len(seq)
    leading = False
    for k, slot in enumerate(seq[:-1]):
        if leading and not lo and slot.kind == "mark" and slot.end < verb.start:
            lo = k + 1
        if _text(sent, slot) not in _ADJUNCTS or seq[k + 1].kind == "literal":
            continue
        if slot.start > verb.end:
            hi = k
            break
        leading = True
    if not lo and hi == len(seq):
        return frozenset()
    return frozenset(s.key[2:] for s in (*seq[:lo], *seq[hi:]) if s.kind == "word") - (
        frozenset(s.key[2:] for s in seq[lo:hi] if s.kind == "word"))


def _other_mention(unit: lex.Sentence, sent: lex.Sentence, mine: Predicate,
                   theirs: Predicate) -> _Finding | None:
    """Keep the other clause's actor out of this one, even with no change of voice.

    A bare double object ("sends the controller audit logs") can be read as one
    compound object. Check its additional words as well as a separate recipient.
    """
    aside = _aside(sent, theirs.verb)
    if not aside:
        return None
    for name in _ROLES:
        role = getattr(mine, name)
        if not role or not _stems(role) & aside:
            continue
        own = getattr(theirs, name)
        if name == "actor" and (not own or _stems(role) & _stems(own)):
            continue
        if name == "patient" and not (
                (_stems(role) & _stems(own) and _stems(own) - _stems(role))
                or (theirs.recipient and not mine.recipient)):
            continue
        return _Finding("word", (role_text(unit, role),
                                 role_text(sent, own) if own else _text(sent, theirs.verb)))
    return None


def _grounds(sent: lex.Sentence, verb: Slot) -> frozenset[str]:
    """Include a split coordinated subject when grounding the verb's roles."""
    return _clause_words(sent).get(verb, _EMPTY_CLAUSE).grounds


def _plural_after(sent: lex.Sentence, role: tuple[Slot, ...] | None) -> frozenset[str]:
    """The stem of a bare plural right after ``role`` that the boundary reads as the
    subject of a description ("the safety report | auditors approved",
    :func:`aitopsy.policy.support_time.contact_starts`). The same words may be a compound
    with a plural head ("the error | logs reviewed on Monday"), so that word also names the
    object before it; the description keeps its own actor and time."""
    if not role:
        return frozenset()
    seq = _role_slots(sent)
    try:
        k = seq.index(role[-1]) + 1
    except ValueError:
        return frozenset()
    if (k < len(seq) and seq[k].kind == "word"
            and seq[k].start in timing.contact_starts(sent)):
        return frozenset({seq[k].key[2:]})
    return frozenset()


def _ungrounded(unit: lex.Sentence, sent: lex.Sentence, mine: Predicate, theirs: Predicate,
                cited: slots.Vocabulary, elsewhere: set[str]) -> _Finding | None:
    """A word of a statement role that the cited clause of ``theirs`` never says.

    A role is grounded in the clause of its own verb (with a subject it shares with an
    earlier verb or a noun phrase a relative description follows), never in a sibling
    clause, a dependent clause or another cited sentence: "The clerk notified the auditor,
    and the worker deleted audit logs" never supports "The auditor deleted audit logs".
    A word of a role is new when the cited text says it outside the clause, a word of the
    object also when it says only its family there ("sends the controller audit logs"),
    and a recipient where the cited clause names none when no cited text says it ("for the
    controller"); a dropped role is not. Any other added word (a head noun of a cited
    subject: "the job in src/x.py", "the audit team" for "the auditor") is left to the
    positional checks, and so are a code-shaped word and the cited verb named as a noun.
    """
    clause = (_grounds(sent, theirs.verb) | _stems(theirs.actor) | _stems(theirs.patient)
              | _stems(theirs.recipient) | _plural_after(sent, theirs.patient)
              | _plural_after(sent, theirs.recipient))
    was = sent.tokens[theirs.verb.index]
    for name in _ROLES:
        role = getattr(mine, name)
        own = getattr(theirs, name)
        if not role or (name == "actor" and not own):
            continue  # an unread or implicit subject: a change of voice is compared later
        for at, s in enumerate(role):
            stem = s.key[2:]
            if (s.kind != "word" or stem in clause
                    or lex.code_shaped(unit.text[s.start:s.end]) or _from_verb(stem, was)):
                continue
            if any(t.kind == "word" and (t.key[2:] in _DURATION
                                         or unit.tokens[t.index].text in _NOT_ACTOR)
                   for t in role[at:at + 2]):
                continue  # a time read into the phrase ("next month"): the time checks
            # A word family stands for a clause word ("auditing" for "audit") unless the
            # cited text writes the word itself elsewhere ("auditor" beside "audit logs").
            said = stem in elsewhere
            if not said and _within(frozenset({stem}), clause):
                continue
            if name == "patient" and not (said or cited.has(stem)):
                continue
            if name == "actor" and not said:
                continue  # a head noun added to a cited subject ("the job in src/x.py")
            if name == "recipient" and not said and (own or cited.has(stem)):
                continue  # a word added to a cited recipient ("the audit team")
            return _Finding("word", (unit.text[s.start:s.end],
                                     role_text(sent, own) if own else _text(sent, theirs.verb)))
    return None


def _compare(unit: lex.Sentence, sent: lex.Sentence, mine: Predicate, theirs: Predicate,
             cited: slots.Vocabulary | None) -> _Finding | None:
    """The first defect of a shifted statement predicate against a cited one."""
    said, was = unit.tokens[mine.verb.index], sent.tokens[theirs.verb.index]
    said_text = unit.text[mine.verb.start:mine.verb.end]
    was_text = sent.text[theirs.verb.start:theirs.verb.end]
    for name in _ROLES:
        role = getattr(mine, name)
        if role is None:
            continue
        own = getattr(theirs, name)
        stems = _stems(role)
        if own is not None and _within(stems, _stems(own)):
            continue
        # "Notifies the officer" can become "sends a notification to the officer".
        # Preserve both roles when the two sentences each identify both people.
        both = mine.patient and mine.recipient and theirs.patient and theirs.recipient
        group = (name,) if name == "actor" or both else _UNDERGOERS
        if any(_borrowed(stems, mine, theirs, getattr(theirs, o)) for o in group if o != name):
            continue
        others = [getattr(theirs, o) for o in _ROLES if o not in group and getattr(theirs, o)]
        if any(_within(stems, _stems(o)) for o in others):
            return _Finding("role", (role_text(unit, role),
                                     role_text(sent, own) if own else was_text))
        if cited is None:
            continue
        # Only the cited role itself, or the cited verb named as a noun, grounds a word
        # here: a person another clause mentions never takes this role.
        kept = (_stems(own) if own is not None or name != "actor"
                else _clause(sent, theirs.verb)[0])
        new = [s for s in role if s.kind == "word"
               and not lex.code_shaped(unit.text[s.start:s.end])
               and not _within(frozenset({s.key[2:]}), kept)
               and not (s.key[2:] in slots.forms(was) if name == "actor"
                        else _from_verb(s.key[2:], was))]
        if new:
            return _Finding("word", (unit.text[new[0].start:new[0].end],
                                     role_text(sent, own) if own else was_text))
    if cited is None:
        return None
    if mine.negated != theirs.negated:
        modifier = _object_modifier(unit, mine)
        if not modifier or modifier != _object_modifier(sent, theirs):
            return None  # leave a negation of the verb to the polarity check
    if (mine.passive == theirs.passive and mine.shape == theirs.shape
            and not _for_moved(mine, theirs)):
        return None  # an actor added after "by": the verb kept its place
    if _same_verb(unit, sent, said, was):
        return None
    if _within(_stems(mine.patient), _stems(theirs.patient)):
        return _Finding("action", (said_text, was_text))
    # A noun can replace a verb. A modifier already present on both objects
    # ("encrypts encrypted backups") cannot justify replacing it.
    if _names_verb(mine, was) or _names_verb(theirs, said):
        return None
    if (slots._moved(said, unit, sent, cited, said_text)
            or slots._uses(unit, was) > slots._uses(sent, was) - 1):
        return None  # a cited verb moved here, or the replaced verb is still said
    return _Finding("action", (said_text, was_text))


def _direction(unit: lex.Sentence, sent: lex.Sentence, mine: Predicate, theirs: Predicate
               ) -> _Finding | None:
    """An actor or undergoer that takes the words of another cited role in the same voice
    and framing ("sent the report to the auditor" -> "The auditor sent the report", "sent
    the auditor the report" -> "The auditor sent the report"). Dropping a role is no
    change; a role within its own cited role ("the clerk" of "the senior clerk"), or an
    actor the cited clause says before its unread subject, is left to the positional
    checks. Only the same action is compared: another verb may take the other side
    ("receives", "stays", "finished the export"), and without a cited actor only the
    same verb."""
    said, was = unit.tokens[mine.verb.index], sent.tokens[theirs.verb.index]
    if not (_one_verb(said, was) or (theirs.actor and slots._same_action(said, was))):
        return None
    if mine.actor and mine.actor[0].index and (
            unit.tokens[mine.actor[0].index - 1].text in slots._POSTMODIFIER
            or unit.tokens[mine.actor[0].index - 1].text in ("to", "for")):
        return None  # "For the report in src/x.py use ...": a fronted phrase, no subject
    stems = _stems(mine.actor)
    if stems and mine.actor and not mine.passive and not theirs.passive:
        prefix, _whole = _clause(sent, theirs.verb)
        if stems <= prefix and stems.isdisjoint(_stems(theirs.actor)):
            # "Tell the clerk we approved" gives the approval to the
            # speaker. A missing named actor does not erase the pronoun.
            if not theirs.actor and theirs.verb.index:
                token = sent.tokens[theirs.verb.index - 1]
                if token.text in timing._NOMINATIVE:
                    return _Finding("role", (role_text(unit, mine.actor), token.text))
            if theirs.actor:
                # "The supervisor of the payroll team" acts. A name
                # inside the modifier is not a shorter name for that actor.
                seq = _role_slots(sent)
                at = seq.index(theirs.verb)
                start = seq.index(theirs.actor[-1]) + 1
                for prep, phrase in _after(sent, seq, start, at):
                    if prep and stems <= _stems(phrase):
                        return _Finding("role", (role_text(unit, mine.actor),
                                                 role_text(sent, theirs.actor)))
    if stems and not (_within(stems, _stems(theirs.actor)) if theirs.actor
                      else stems <= _clause(sent, theirs.verb)[0]):
        if mine.actor and theirs.actor and not mine.passive and not theirs.passive:
            # A source or another participant after the verb need not be
            # its direct object or recipient. "X received the report from Y"
            # still cannot support "Y received the report". A modifier of
            # the original subject is allowed to supply a shorter name ("the upload
            # worker" of "the worker ... on the upload"). A title or modifier both
            # share ("the billing service" / "from the auth service") does not make
            # the participant after the preposition the actor.
            prefix, whole = _clause(sent, theirs.verb)
            if (stems.isdisjoint(_stems(theirs.actor)) and stems <= whole - prefix) or (
                    stems - _stems(theirs.actor)
                    and any(stems <= p for p in _obliques(sent, theirs.verb))):
                return _Finding("role", (role_text(unit, mine.actor),
                                         role_text(sent, theirs.actor)))
        for other in _UNDERGOERS:
            if _borrowed(stems, mine, theirs, getattr(theirs, other)):
                return _Finding("role", (role_text(unit, mine.actor),  # type: ignore[arg-type]
                                         role_text(sent, theirs.actor) if theirs.actor
                                         else _text(sent, theirs.verb)))
    if theirs.actor is None or mine.actor is None:
        return None  # "jobs/export.py finished the nightly export": an unnamed causer
    for name in _UNDERGOERS:
        role, own = getattr(mine, name), getattr(theirs, name)
        stems = _stems(role)
        if (stems and not any(_within(stems, _stems(getattr(theirs, o))) for o in _UNDERGOERS)
                and _borrowed(stems, mine, theirs, theirs.actor)):
            return _Finding("role", (role_text(unit, role),
                                     role_text(sent, own) if own else _text(sent, theirs.verb)))
    return None


@lru_cache(maxsize=4096)
def _findings(unit: lex.Sentence, sent: lex.Sentence, cited: slots.Vocabulary | None
              ) -> tuple[_Finding, ...]:
    out: list[_Finding] = []
    theirs_all = predicates(sent)
    if not theirs_all:
        return ()
    elsewhere = sent.stems() | cited.stems if cited is not None else set()
    for said in predicates(unit):
        pairs = [(_framed(said, theirs, _clause(sent, theirs.verb)[1] if said.shape == "for"
                          else frozenset()), _framed(theirs, said)) for theirs in theirs_all]
        scored = [(_score(mine, theirs), mine, theirs) for mine, theirs in pairs]
        best = max(score for score, _, _ in scored)
        picked = [n for n, (score, _, _) in enumerate(scored) if score == best]
        # A cited clause of the same verb is the one the statement restates, even when a
        # clause of another verb shares more of its words ("archived the report that the
        # auditor approved" -> "The clerk approved the report"). A file path or
        # other literal contributes no role words, so the verb can be the only
        # evidence that identifies the clause whose actor must be checked.
        # Require two named actors for that fallback so that "validate it"
        # can still draw the object of "we parse the file and validate it".
        verb = unit.tokens[said.verb.index]
        same = [n for n, (score, mine, theirs) in enumerate(scored)
                if (score or (mine.actor and theirs.actor))
                and _one_verb(verb, sent.tokens[theirs.verb.index])]
        if same:
            most = max(scored[n][0] for n in same)
            picked = [n for n in same if scored[n][0] == most]
        elif best == 0:
            continue
        if cited is not None:
            # The statement's own reading (before _framed drops a "for" phrase) is held
            # to the cited clause itself.
            borrowed = [_other_mention(unit, sent, *scored[n][1:])
                        or _ungrounded(unit, sent, said, theirs_all[n], cited, elsewhere)
                        for n in picked]
            if borrowed[0] and all(borrowed):
                out.append(borrowed[0])
                continue
        # A cited clause in the same shape is left to the positional checks, except for
        # an actor taken from another role, which keeps every word in its place: that is
        # read against the cited clause itself, a "for" phrase included.
        found = [_compare(unit, sent, *scored[n][1:], cited) if _shifted(*scored[n][1:])
                 else _direction(unit, sent, said, theirs_all[n]) for n in picked]
        if all(f is not None for f in found):
            out.append(found[0])  # type: ignore[arg-type]
    if out:
        from aitopsy.policy import support_main_clause

        # Accept the subject's own title only if substituting its name
        # reproduces the cited main clause exactly, including the verb.
        rd = support_main_clause.reading(sent, evidence=True)
        if rd and rd.alias:
            named = support_main_clause._aliased(unit, rd.alias)
            if named is not unit and named.text == rd.core.text:
                return ()
    return tuple(out)


# -- a phrase moved between the two ends of a sentence -----------------------------------------
# Words that open a phrase or clause able to stand at either end of its sentence: a purpose,
# beneficiary, time, place, manner or condition ("for validation", "by default", "in
# staging", "after the service starts", "to avoid duplication").
_OPENERS = slots._PREPOSITIONS | _ADJUNCTS | {"to", "without", "upon", "inside"}
_MAX_MOVED = 24  # slots of a moved phrase; longer is not one phrase


def _interposed(sent: lex.Sentence, *, evidence: bool = False) -> lex.Sentence:
    """Rejoin a subject to its verb across a short parenthetical prepositional phrase.

    In "The scheduler, for the auditor, retains logs", a positional comparison
    with "The scheduler deletes logs for the auditor" can lose both verbs.
    Compare these as two ordinary clauses with the same trailing phrase. Only
    move a complete noun phrase after a preposition, never a relative clause
    or a list. The original sentences still decide scope, force and timing.
    """
    if sent.text.count(",") != 2:
        return sent
    seq = slots.slots(sent)
    commas = [i for i, s in enumerate(seq) if s.key == "p:,"]
    if len(commas) != 2:
        return sent
    left, right = commas
    if (not 0 < left <= slots._SUBJECT_SPAN or not 3 <= right - left <= _MAX_MOVED
            or right + 2 >= len(seq) or _text(sent, seq[left + 1]) not in slots._PREPOSITIONS):
        return sent
    subject, end = _phrase(sent, seq, 0, left)
    phrase, stop = _phrase(sent, seq, left + 2, right)
    if not subject or not phrase or end != left or stop != right:
        return sent
    if any(s.kind == "mark" or _text(sent, s) in _BREAKS for s in seq[right + 1:]):
        return sent
    before, aside, after = sent.text.split(",")
    core = after.rstrip(".!?")
    if not core.strip():
        return sent
    order = f"{before.rstrip()} {core.strip()} {aside.strip()}{after[len(core):]}"
    return lex.analyse(order, evidence=evidence)


def _clipped_action(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """Check a changed action concealed by an omitted introduction.

    Compare the aligned clause when its subject and object stay in place.
    This also works for an imperative applied directly to a path. A match
    here can only add a refusal. It never grants permission to omit a limit.
    """
    mine, theirs = slots.slots(unit), slots.slots(sent)
    offset = len(theirs) - len(mine)
    if (not 2 <= offset <= _MAX_MOVED or len(mine) < 3
            or _text(sent, theirs[0]) not in _OPENERS):
        return None
    # Without a comma require a complete introductory noun phrase.
    if theirs[offset - 1].key != "p:,":
        phrase, end = _phrase(sent, theirs, 1, offset)
        if not phrase or end != offset:
            return None
    for i, slot in enumerate(mine):
        other = theirs[i + offset]
        if slot.key == other.key:
            continue
        if (slot.kind != "word" or other.kind != "word" or i + 2 >= len(mine)
                or any(a.key != b.key for a, b in zip(
                    mine[i + 1:], theirs[i + offset + 1:], strict=True))):
            return None
        said, was = unit.tokens[slot.index], sent.tokens[other.index]
        if (slots._verb(said) or slots._verb(was)) and not _same_verb(unit, sent, said, was):
            return slots._surface(unit, slot), slots._surface(sent, other)
        return None
    return None


def _recase(text: str, upper: bool) -> str:
    """``text`` with its first letter capitalised or not, as its new place in the sentence
    asks; a code-shaped word or an acronym keeps its spelling."""
    word = text.split(maxsplit=1)[0] if text.strip() else ""
    if not word[:1].isalpha() or lex.code_shaped(word) or word[1:2].isupper():
        return text
    return (text[:1].upper() if upper else text[:1].lower()) + text[1:]


@lru_cache(maxsize=1024)
def _rotated(unit: lex.Sentence, sent: lex.Sentence) -> lex.Sentence | None:
    """``sent`` rewritten in the order of ``unit`` when ``unit`` moves a phrase that opens
    one of the two sentences to the end of the other, with or without a comma after it
    ("For validation, split src/x.py" -> "... src/x.py for validation", "The exporter
    retains invoices by default" -> "By default, the exporter ..."); else None.

    The word-by-word alignment of the two orders anchors on the moved phrase and reads the
    verb as one deletion and one insertion. In the order of the statement every other word
    keeps its place, so the positional checks see a replaced verb again. Only the cited
    sentence's own words are moved; nothing is added or dropped.
    """
    mine, theirs = slots.slots(unit), slots.slots(sent)
    keys_mine, keys_theirs = [s.key for s in mine], [s.key for s in theirs]
    if not theirs:
        return None
    text = sent.text.rstrip()
    core = len(text.rstrip(".!?"))
    tail = text[core:]
    if core < theirs[-1].end:
        return None

    def halves(k: int) -> tuple[str, str] | None:
        """The text between slots ``k`` and ``k + 1``, split at its spaces into what ends
        the one ('"' of '"weekly"') and what opens the other; None when more than spaces
        stand between those two halves."""
        gap = text[theirs[k].end:theirs[k + 1].start]
        spaces = [at for at, char in enumerate(gap) if char.isspace()]
        if not spaces:
            return gap, ""
        if gap[spaces[0]:spaces[-1] + 1].strip():
            return None
        return gap[:spaces[0]], gap[spaces[-1] + 1:]

    gaps = [halves(k) for k in range(len(theirs) - 1)]
    if any(g is None for g in gaps):
        return None

    def span(lo: int, hi: int) -> str:
        """The text of ``theirs[lo:hi]`` with the marks attached to its first and last word."""
        start = 0 if lo == 0 else theirs[lo].start - len(gaps[lo - 1][1])  # type: ignore[index]
        end = core if hi == len(theirs) else theirs[hi - 1].end + len(gaps[hi - 1][0])  # type: ignore[index]
        return text[start:end].strip()

    def opener(sentence: lex.Sentence, seq: tuple[Slot, ...]) -> bool:
        return bool(seq) and seq[0].kind == "function" and _text(sentence, seq[0]) in _OPENERS

    def longest(front: list[str], back: list[str]) -> int:
        """Slots of the longest phrase that opens ``front`` and closes ``back`` while the
        two sentences go on differently (an unmoved phrase is no move)."""
        for n in range(min(len(front) - 1, len(back) - 1, _MAX_MOVED), 1, -1):
            if front[:n] == back[-n:] and back[:n] != front[:n]:
                return n
        return 0

    if opener(sent, theirs) and (n := longest(keys_theirs, keys_mine)):
        # The cited sentence opens with the phrase the statement closes with.
        rest = n + 1 if keys_theirs[n] == "p:," else n
        if rest >= len(theirs):
            return None
        order = f"{_recase(span(rest, len(theirs)), True)} {_recase(span(0, n), False)}{tail}"
    elif opener(unit, mine) and (n := longest(keys_mine, keys_theirs)):
        # The statement opens with the phrase the cited sentence closes with.
        if n >= len(theirs):
            return None
        comma = "," if n < len(keys_mine) and keys_mine[n] == "p:," else ""
        lo = len(theirs) - n
        order = (f"{_recase(span(lo, len(theirs)), True)}{comma} "
                 f"{_recase(span(0, lo), False)}{tail}")
    else:
        return None
    if order == sent.text:
        return None
    return lex.analyse(order, evidence=True)


def changed(unit: lex.Sentence, sent: lex.Sentence, *, cited: slots.Vocabulary,
            quoted_heading: str = "", following: lex.Sentence | None = None
            ) -> tuple[str, str] | None:
    """``(new word, replaced word)`` of an action or a role the statement replaces while
    changing voice or recipient framing, or of an actor or recipient it brings in that no
    cited sentence names; else None. A phrase moved from one end of the sentence to the
    other is compared in the statement's order (:func:`_rotated`). Integration point for
    :func:`aitopsy.policy.support_slots.substitution`. A side phrase between a subject and
    its verb or before the clause is compared last, in the main clauses alone
    (:func:`aitopsy.policy.support_main_clause.changed`)."""
    from aitopsy.policy import support_assignments as assignments
    from aitopsy.policy import support_main_clause  # reads this module's helpers
    if unit.text == sent.text or support_main_clause.omitted_description(unit, sent):
        return None
    paired = support_main_clause.borrowed(unit, sent, cited)
    if paired is not None:
        return paired  # a trigger with the consequence of another cited rule
    simple = _interposed(unit)
    source = _interposed(sent, evidence=True)
    if simple is not unit or source is not sent:
        found = slots.substitution(simple, source, cited=cited,
                                   stated=slots.Vocabulary.of((simple,)),
                                   quoted_heading=quoted_heading)
        return (found or support_main_clause.changed(unit, sent, quoted_heading=quoted_heading)
                or assignments.moved(unit, (sent,), following=following))
    found = next((f.words for f in _findings(unit, sent, cited) if f.kind != "role"), None)
    if found is None:
        found = crossed(unit, sent)
    if found is None:
        found = _clipped_action(unit, sent)
    if found is None:
        rotated = _rotated(unit, sent)
        if rotated is not None and rotated.text != unit.text:
            found = slots.substitution(unit, rotated, cited=cited,
                                       stated=slots.Vocabulary.of((unit,)),
                                       quoted_heading=quoted_heading)
    # A member of a parallel pair keeps its own object or parenthetical role
    # (:mod:`aitopsy.policy.support_assignments`), read last so known defects keep theirs.
    return (found or support_main_clause.changed(unit, sent, quoted_heading=quoted_heading)
            or assignments.moved(unit, (sent,), following=following))


# -- a participant promoted to the subject of a shortened statement ----------------------------
_MAX_ALIGNED = 48  # statement verbs tried, and slots read after a cited verb


_MAX_JOINED = 4  # objects joined by "and" or "or" read after a cited verb


def _verb_group(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> tuple[int, str]:
    """``(first slot, auxiliary kind or "")`` of the auxiliaries, adverbs and negators read
    back from ``seq[at]``, as :func:`_head` reads them, without deciding that it is a verb."""
    start, aux, k, read = at, "", at - 1, 0
    while k >= 0 and read < _GROUP_READ:
        prev = seq[k]
        kind = slots._auxiliary(sent, prev)
        if kind is not None:
            aux = aux or kind
        elif (k and _text(sent, seq[k - 1]) in slots._DETERMINERS) or not (
                slots._negator(sent, prev) or slots._adverb(sent, prev)):
            break
        start = k
        k -= 1
        read += 1
    return start, aux


def _ends_clause(sent: lex.Sentence, slot: Slot) -> bool:
    return slot.kind == "mark" or (slot.kind == "function" and _text(sent, slot) in _BREAKS)


def _clause_start(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int:
    k = at - 1
    while k >= 0 and not _ends_clause(sent, seq[k]):
        k -= 1
    return k + 1


def _past_adverbs(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int:
    """The index of the first slot after ``seq[at]`` that is no adverb or negator."""
    k = at + 1
    while k < len(seq) and k <= at + _GROUP_READ and seq[k].kind in ("word", "function") and (
            slots._adverb(sent, seq[k], derived=True) or slots._negator(sent, seq[k])):
        k += 1
    return k


def _complement(sent: lex.Sentence, seq: tuple[Slot, ...], lo: int) -> frozenset[str]:
    """Stems of the words from ``seq[lo]`` to the end of its clause (a bounded read),
    without the words of a time or manner."""
    out: set[str] = set()
    for slot in seq[lo:lo + _MAX_ALIGNED]:
        if _ends_clause(sent, slot) and _text(sent, slot) not in ("and", "or"):
            break
        if (slot.kind == "word" and not slot.key.startswith("m:")
                and slot.key[2:] not in _DURATION
                and sent.tokens[slot.index].text not in _NOT_ACTOR):
            out.add(slot.key[2:])
    return frozenset(out)


def _active_subject(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
                    ) -> tuple[bool, frozenset[str] | None, tuple[Slot, ...] | None]:
    """``(read, subject stems, subject)`` of ``seq[at]`` read as an active verb with
    its noun phrase before it: ``read`` is False when the word cannot head an active
    clause there (after an article, as an infinitive, as a passive participle or in a
    form its auxiliary does not take). The subject ends right before the verb group or
    before a place that describes it ("the managers in src/jobs.py email"). A relative
    description takes the noun phrase it follows ("the managers, who email the
    vendors"); a time or manner word is no participant ("On Monday the managers")."""
    slot = seq[at]
    if slot.kind != "word" or slot.key.startswith("m:"):
        return False, None, None
    forms = slots._verb_forms(sent.tokens[slot.index])
    start, aux = _verb_group(sent, seq, at)
    if aux == "to" or (aux and not slots._fits(aux, forms)) or (
            aux in ("be", "get") and "part" in forms):
        return False, None, None
    if start and _text(sent, seq[start - 1]) in slots._DETERMINERS:
        return False, None, None  # "the email the managers wrote": a noun
    lo = _clause_start(sent, seq, start)
    subject = _subject(sent, seq, start, lo)
    if subject is not None:
        gap = seq.index(subject[-1], lo) + 1
        if gap != start and not (_text(sent, seq[gap]) in _LOCATIVE
                                 and all(s.kind in ("word", "literal", "function")
                                         and (s.kind != "function"
                                              or _text(sent, s) in slots._DETERMINERS)
                                         for s in seq[gap + 1:start])):
            subject = None  # "the report by the payroll clerk": no subject of "clerk"
    acts = _actions(sent) if subject is not None and subject[0].kind == "word" else ()
    if len(acts) > 1 and any(a.verb == subject[0].index == _start(sent.tokens, a.lo, a.hi)
                             and slot.index < a.hi for a in acts):
        # "Mail 3 books ... and return 5 books": among joined actions, the instruction
        # that opens a stretch is no subject, and a word of its object no verb of its own
        return False, None, None
    if subject is None and lo and start == lo and _text(sent, seq[lo - 1]) in _RELATIVE:
        end = lo - 1
        if end and seq[end - 1].key == "p:,":
            end -= 1
        subject = _subject(sent, seq, end, _clause_start(sent, seq, end))
    stems = frozenset(s.key[2:] for s in subject or () if s.kind == "word"
                      and s.key[2:] not in _DURATION
                      and sent.tokens[s.index].text not in _NOT_ACTOR)
    return True, stems or None, subject


def _object(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
            ) -> tuple[frozenset[str], int] | None:
    """``(stems, index after it)`` of the object right after the verb ``seq[at]`` (after
    its adverbs), with the objects joined to it by "and" or "or"; None without one."""
    k = _past_adverbs(sent, seq, at)
    if k >= len(seq) or not (
            (seq[k].kind == "word" and not seq[k].key.startswith("m:"))
            or (seq[k].kind == "function" and _text(sent, seq[k]) in slots._DETERMINERS)):
        return None
    phrase, end = _phrase(sent, seq, k, len(seq))
    if _named(sent, phrase) is None:
        return None
    stems = set(_stems(phrase))
    for _ in range(_MAX_JOINED):
        if end + 1 >= len(seq) or _text(sent, seq[end]) not in ("and", "or"):
            break
        joined, stop = _phrase(sent, seq, end + 1, len(seq))
        if _named(sent, joined) is None:
            break
        stems |= _stems(joined)
        end = stop
    return frozenset(stems), end


def _shortened(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int | None:
    """The index of the complement of ``seq[at]`` when the verb takes no object there:
    a preposition, the end of its clause or the end of the sentence follows it (after
    its adverbs); else None."""
    k = _past_adverbs(sent, seq, at)
    if k >= len(seq) or _ends_clause(sent, seq[k]):
        return k
    text = _text(sent, seq[k]) if seq[k].kind == "function" else ""
    return k if text in slots._POSTMODIFIER or text == "to" else None


@lru_cache(maxsize=1024)
def _promoted(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(stated subject, cited subject)`` when a statement makes a participant of a cited
    verb the actor of that verb in the active voice ("The account officers email the
    warehouse managers about the checklist" -> "The warehouse managers email about the
    checklist"), where the predicate reader found no single main verb on one side.

    A plural noun can read as an inflected verb ("officers") and a base verb as a noun
    ("email"), so neither clause need have one reading. This check aligns structure
    instead: the statement word and the cited word are forms of one verb, each in an
    active verb group (auxiliaries and adverbs allowed) after its subject; the statement
    verb takes no object (a preposition or the end of its clause follows), the cited one
    does; the statement's subject repeats, word for word, that object or one joined to it
    by "and" or "or", and is no part of the cited subject; and what remains of the
    statement's clause is said after that object (the shared complement: "about the
    checklist", a path, a place). Another cited clause of the same verb whose subject
    does name the statement's ("..., and the warehouse managers email the vendors")
    supports it. Only same-verb pairs where the reader lacks a predicate on either side
    are compared; the others are :func:`_findings`'s. Cost: at most :data:`_MAX_ALIGNED`
    statement verbs, each read with a bounded look back and ahead.
    """
    mine, theirs = _role_slots(unit), _role_slots(sent)
    read_mine = {p.verb for p in predicates(unit)}
    read_theirs = {p.verb for p in predicates(sent)}
    index: dict[str, list[int]] = {}
    for k, slot in enumerate(theirs):
        if slot.kind == "word" and not slot.key.startswith("m:"):
            for form in slots.forms(sent.tokens[slot.index]):
                index.setdefault(form, []).append(k)
    tried = 0
    for at, slot in enumerate(mine):
        if tried >= _MAX_ALIGNED:
            break
        cited = sorted({k for form in slots.forms(unit.tokens[slot.index])
                        for k in index.get(form, ())}) if slot.kind == "word" else []
        if not cited:
            continue
        rest = _shortened(unit, mine, at)
        if rest is None:
            continue
        ok, stems, subject = _active_subject(unit, mine, at)
        if not ok or stems is None or subject is None:
            continue
        tried += 1
        said = _complement(unit, mine, rest)
        borrowed: tuple[Slot, ...] | None = None
        supported = False
        for k in cited:
            read, theirs_stems, theirs_subject = _active_subject(sent, theirs, k)
            if not read:
                continue
            if theirs_stems is not None and _within(stems, theirs_stems):
                supported = True
                break
            if borrowed is not None or (slot in read_mine and theirs[k] in read_theirs):
                continue
            # The object the statement drops is the subject it names, and what remains
            # of its clause comes from what follows that object.
            found = _object(sent, theirs, k)
            if (found is not None and stems <= found[0]
                    and said <= _complement(sent, theirs, found[1])):
                borrowed = theirs_subject or (theirs[k],)
        if borrowed is not None and not supported:
            return role_text(unit, subject), role_text(sent, borrowed)
    return None


def inverted(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(stated role, cited role)`` of a role that takes the words of another cited role
    through a change of voice or framing ("the vendor manager notifies the account
    officer" -> "the vendor manager is notified by the account officer"), also across a
    phrase moved to the other end of the sentence, or of a cited participant that a
    shortened statement makes the actor of the same verb (:func:`_promoted`), or of any
    cited action whatever its verb or clause
    (:func:`aitopsy.policy.support_participants.borrowed`); else None. Integration point
    for :func:`aitopsy.policy.support_slots.exchange`."""
    from aitopsy.policy import support_participants  # reads this module's role readers
    if unit.text == sent.text:
        return None
    simple = _interposed(unit)
    source = _interposed(sent, evidence=True)
    if simple is not unit or source is not sent:
        return slots.exchange(simple, source)
    found = next((f.words for f in _findings(unit, sent, None) if f.kind == "role"), None)
    if found is None:
        rotated = _rotated(unit, sent)
        if rotated is not None and rotated.text != unit.text:
            found = slots.exchange(unit, rotated)
    if found is None:
        found = _promoted(unit, sent)
        # When only the opening phrase has moved, every word of the main
        # clause is still in place. Comparing possible actors across the two
        # orders can mistake "files" in "the old files are kept" for a verb.
        if found is None and (rotated is None or rotated.text != unit.text):
            found = support_participants.borrowed(unit, sent)
    return found
