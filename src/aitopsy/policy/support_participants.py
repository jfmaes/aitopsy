"""Who performs a cited action: a summary never hands it to one of its other participants.

"The account officers send receipts to the warehouse managers" does not support "The
warehouse managers send receipts", "... write about receipts" or "The warehouse managers
and the account officers send receipts". The predicate reader of
:mod:`aitopsy.policy.support_predicates` needs one main verb per clause, and a plural noun
reads like an inflected verb ("officers", "leads", "alerts") while a base verb reads like a
noun ("email"), so this check reads every word that can head an active clause after its
subject (:func:`aitopsy.policy.support_predicates._active_subject`) as an *event*:

* its actors: that subject, with the noun phrases coordinated before it ("The leads and
  the analysts alert", "A, B and C email"); the group opens its clause (a leading phrase
  such as "On Monday," may come first), or a relative word opens the verb's clause
  ("..., who approve the refunds"). A passive clause names its actor after "by";
* its participants: the object right after the verb (two of them for "email the engineers
  the report") and the phrases after "to", "from", "with" or "for", each with the members
  joined to it ("the leads, the planners and the clerks"). A relative or another clause
  word ends them, and so does a member with a verb of its own ("..., and managers email
  vendors"). A passive subject is a participant;
* its content: the stems and literals of a leading phrase and of the verb's clause (the
  verb itself, its participants and topics: "about the checklist", "in src/jobs.py").

A word inside the objects an earlier verb has read, with its subject there too, heads no
event ("brief the leads, the shift planners and the clerks"), nor does a noun before an
auxiliary ("the leads are alerted", "sales export files are retained"). The actors of the
predicate reader (:func:`~aitopsy.policy.support_predicates.predicates`, which resolves
relative descriptions) also count as actors of their verbs.

A statement event whose actor (or a member of its actor group) is, word for word, a
participant of a cited event and never one of its actors, borrows that role when the two
events share content or a verb. A cited event in which that actor does act supports the
statement when it shares as much: ("Officers email managers about src/audit.py, and
managers email vendors about invoices" supports "Managers email about invoices", not
"Managers email about src/audit.py"). A receiving verb ("receive", "get") or a passive
keeps the recipient first, so an incoming and an outgoing verb are never compared.

Cost: at most :data:`_MAX_EVENTS` events per sentence, each read with the bounded look
back of the subject reader and at most :data:`_MAX_READ` slots ahead; events are memoized
per sentence.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_slots as slots

Slot = slots.Slot

_MAX_EVENTS = 24  # words read as an event per sentence
_MAX_READ = 48  # slots read after a verb
_MAX_MEMBERS = 6  # members of one actor group read before its verb
# Phrases after a verb that name another participant of its action.
_PARTICIPANTS = frozenset({"", "to", "from", "with", "for"})
_INCOMING = frozenset({"in", "take"})  # "receives", "gets": the action comes to the subject
_JOINS = frozenset({"and", "or"})
# Words before a phrase that may name the actor itself: a passive "by" phrase, or the same
# participant in another capacity ("as the auditor"); a comparison ("than the managers").
_SAME_ACTOR = frozenset({"by", "as", "than"})


class Event(NamedTuple):
    """One word read as the verb of an active (or passive) clause, with its roles."""

    verb: Slot
    actors: tuple[tuple[Slot, ...], ...]
    participants: tuple[tuple[Slot, ...], ...]
    content: frozenset[str]
    # Named phrases after any other preposition of the verb's clause ("the reports of the
    # managers", "about the managers", "under the directors"): never its actor.
    mentions: tuple[tuple[Slot, ...], ...] = ()


def _text(sent: lex.Sentence, slot: Slot) -> str:
    return preds._text(sent, slot)


def _comma(slot: Slot) -> bool:
    return slot.key == "p:,"


def _key(slot: Slot) -> str | None:
    """The comparable key of a content slot: a word stem or a literal's value."""
    if slot.kind == "literal":
        return slot.key
    if slot.kind != "word" or slot.key.startswith("m:"):
        return None
    stem = slot.key[2:]
    return None if stem in preds._DURATION else stem


def _names(sent: lex.Sentence, phrase: tuple[Slot, ...]) -> frozenset[str]:
    """Stems of the content words of a role, without a time or manner word."""
    return frozenset(s.key[2:] for s in phrase if s.kind == "word"
                     and not s.key.startswith("m:") and s.key[2:] not in preds._DURATION
                     and sent.tokens[s.index].text not in preds._NOT_ACTOR)


def _opens_phrase(sent: lex.Sentence, slot: Slot) -> bool:
    return ((slot.kind == "word" and not slot.key.startswith("m:")) or slot.kind == "literal"
            or (slot.kind == "function" and _text(sent, slot) in slots._DETERMINERS
                and _text(sent, slot) not in preds._BREAKS))


def _verb_inside(sent: lex.Sentence, seq: tuple[Slot, ...], lo: int, hi: int) -> bool:
    """The words ``seq[lo:hi]`` hold a verb with its own subject from ``seq[lo]`` on: a
    clause, not a noun phrase. A plural head noun ("the warehouse managers") reads like
    such a verb only at the end of the phrase, so the last word counts only when it is a
    known verb ("and managers email" opens a clause, "and shift supervisors" does not)."""
    for j in range(lo + 1, hi):
        slot = seq[j]
        if slot.kind != "word" or slot.key.startswith("m:"):
            continue
        if j == hi - 1 and not slots._verb(sent.tokens[slot.index]):
            continue
        ok, stems, subject = preds._active_subject(sent, seq, j)
        if ok and stems and subject and subject[0] is seq[lo]:
            return True
    return False


def _member(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
            ) -> tuple[tuple[Slot, ...], int] | None:
    """The noun phrase of a list member starting at ``seq[at]`` and the index after it."""
    if at >= len(seq) or not _opens_phrase(sent, seq[at]):
        return None
    phrase, end = preds._phrase(sent, seq, at, len(seq))
    if preds._named(sent, phrase) is None or _verb_inside(sent, seq, at, end):
        return None
    if end < len(seq) and seq[end].kind == "function" and _opens_phrase(sent, seq[end]):
        return None  # "and the supervisors file the manifests": a verb takes an object
    return phrase, end


def _joined(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, listed: bool
            ) -> tuple[int, bool] | None:
    """``(index of the next member, list comma seen)`` when ``seq[at]`` joins a member to
    a list: "and" or "or"; a comma when that member is followed by another join ("the
    leads, the planners and the clerks"); ", and" only after such a comma. A comma before
    anything else ends the list: "..., and the clerk sent", "..., the worker exports"."""
    if at >= len(seq):
        return None
    if _comma(seq[at]):
        if at + 1 < len(seq) and _text(sent, seq[at + 1]) in _JOINS:
            k = at + 2 if listed else -1
        else:
            k = at + 1
            found = _member(sent, seq, k)
            if found is None or found[1] >= len(seq) or not (
                    _comma(seq[found[1]]) or _text(sent, seq[found[1]]) in _JOINS):
                return None
            listed = True
    elif _text(sent, seq[at]) in _JOINS:
        k = at + 1
    else:
        return None
    if k < 0 or _member(sent, seq, k) is None:
        return None
    return k, listed


def _opens_clause(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """``seq[at]`` starts its clause: the sentence starts there, a mark or a clause word
    comes before it, or a whole leading phrase does ("On Monday the managers"; "For the
    auditor the exporter" but not "For the auditor": a preposition takes it)."""
    if at == 0:
        return True
    k = at - 1
    while k >= 0 and not preds._ends_clause(sent, seq[k]):
        k -= 1
    k += 1
    return k == at or (seq[k].kind == "function" and _text(sent, seq[k]) in preds._OPENERS
                       and seq[at - 1].kind in ("word", "literal"))


def _lead(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> frozenset[str]:
    """Content of a leading phrase before ``seq[at]`` ("On Monday,", "In src/jobs.py,")."""
    k = at - 1
    if k >= 0 and _comma(seq[k]):
        k -= 1
    end = k + 1
    while k >= 0 and not preds._ends_clause(sent, seq[k]):
        k -= 1
    k += 1
    if k >= end or not (seq[k].kind == "function" and _text(sent, seq[k]) in preds._OPENERS):
        return frozenset()
    return frozenset(key for s in seq[k:end] if (key := _key(s)) is not None)


def _actors(sent: lex.Sentence, seq: tuple[Slot, ...], subject: tuple[Slot, ...],
            relative: bool) -> tuple[tuple[tuple[Slot, ...], ...], int] | None:
    """``(members, first index)`` of the actor group that ends with ``subject``: the
    longest run of members joined before it ("and" or "or" next to the subject, list
    commas further back) that opens its clause. None when not even the subject does (it
    is then an object: "email the warehouse")."""
    start = next(i for i, s in enumerate(seq) if s is subject[0])
    if _verb_inside(sent, seq, start, start + len(subject)):
        return None  # "the officers email the warehouse": a clause, not a subject
    members = [subject]
    best = ((subject,), start) if relative or _opens_clause(sent, seq, start) else None
    for n in range(_MAX_MEMBERS):
        k = start - 1
        if k < 1:
            break
        if _text(sent, seq[k]) in _JOINS:
            if _comma(seq[k - 1]):
                k -= 1
        elif not (n and _comma(seq[k])):
            break
        b = k - 1
        while b >= 0 and _opens_phrase(sent, seq[b]):
            b -= 1
        b += 1
        found = _member(sent, seq, b)
        if b >= k or found is None or found[1] != k:
            break
        members.insert(0, found[0])
        start = b
        if _opens_clause(sent, seq, start):
            best = (tuple(members), start)
    return best


def _after(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
           ) -> tuple[tuple[tuple[Slot, ...], ...], frozenset[str], int]:
    """``(participants, content, index after them)`` read after the verb ``seq[at]`` to
    the end of its clause: objects and to/from/with/for phrases with their joined members;
    topics, places and times add only content."""
    parts: list[tuple[Slot, ...]] = []
    content: set[str] = set()
    prep, bare, member, listed = "", 0, False, False
    k = preds._past_adverbs(sent, seq, at)
    stop = min(len(seq), k + _MAX_READ)
    while k < stop:
        slot = seq[k]
        text = _text(sent, slot)
        if slot.kind == "mark" or text in _JOINS:
            found = _joined(sent, seq, k, listed)
            if found is None:
                break
            (k, listed), member = found, True
            continue
        if slot.kind == "function" and text in preds._BREAKS:
            break  # "the operator that purged the backups": the relative has its own actor
        if slot.kind == "function" and (text in slots._POSTMODIFIER or text == "to"):
            prep, listed = text, False
            k += 1
            continue
        if slot.kind == "soft" or (slot.kind in ("word", "function") and (
                slots._adverb(sent, slot) or slots._negator(sent, slot))):
            key = _key(slot)
            if key is not None:
                content.add(key)
            k += 1
            continue
        if not _opens_phrase(sent, slot):
            break
        phrase, end = preds._phrase(sent, seq, k, stop)
        if not phrase:
            break
        content.update(key for s in phrase if (key := _key(s)) is not None)
        if prep in _PARTICIPANTS and preds._named(sent, phrase) is not None:
            bare += prep == "" and not member  # two objects: "email the leads the report"
            if prep or member or bare <= 2:
                parts.append(phrase)
        member = False
        k = end
    return tuple(parts), frozenset(content), k


def _mentions(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, subject: tuple[Slot, ...] | None
              ) -> tuple[tuple[Slot, ...], ...]:
    """Named phrases after a preposition in the clause of the verb ``seq[at]``: after the
    verb, and in the post-modifier of ``subject`` before its verb group ("The reports of
    the managers are emailed ...")."""
    start, _aux = preds._verb_group(sent, seq, at)
    k = next((i + 1 for i, s in enumerate(seq) if subject and s is subject[-1]), start)
    before = _prepositional(sent, seq, k, min(start, k + _MAX_READ)) if k < start else ()
    k = preds._past_adverbs(sent, seq, at)
    return before + _prepositional(sent, seq, k, min(len(seq), k + _MAX_READ))


def _prepositional(sent: lex.Sentence, seq: tuple[Slot, ...], k: int, stop: int
                   ) -> tuple[tuple[Slot, ...], ...]:
    """Named phrases after a preposition in ``seq[k:stop]``, whichever the preposition
    ("of", "about", "under", "among", "regarding", "beside"): any function word that is no
    determiner, clause word or auxiliary and stands before a phrase, but not one in
    :data:`_SAME_ACTOR`. A preposition governs the next phrase and the members joined to it
    ("about the leads and the planners"); a word that opens no phrase ("once the director
    approves") ends the reading, as in :func:`aitopsy.policy.support_predicates._after`."""
    out: list[tuple[Slot, ...]] = []
    prep, last, listed = "", "", False
    while k < stop:
        slot = seq[k]
        text = _text(sent, slot)
        if slot.kind == "mark" or text in _JOINS:
            found = _joined(sent, seq, k, listed)
            if found is None:
                break
            (k, listed), prep = found, last
            continue
        if slot.kind == "function" and (text in preds._BREAKS
                                        or slots._auxiliary(sent, slot) is not None):
            break
        if slot.kind == "soft" or (slot.kind in ("word", "function") and (
                slots._adverb(sent, slot) or slots._negator(sent, slot))):
            k += 1
            continue
        if slot.kind == "function" and not _opens_phrase(sent, slot):
            prep, listed = text, False
            k += 1
            continue
        phrase, end = preds._phrase(sent, seq, k, stop)
        if not phrase:
            break
        if prep and prep not in _SAME_ACTOR and preds._named(sent, phrase) is not None:
            out.append(phrase)
        prep, last, k = "", prep, end
    return tuple(out)


def _by_phrases(sent: lex.Sentence, seq: tuple[Slot, ...], at: int
                ) -> tuple[tuple[Slot, ...], ...]:
    found = preds._after(sent, seq, at + 1, min(len(seq), at + 1 + _MAX_READ))
    return tuple(p for prep, p in found if prep == "by" and preds._actor_after_by(sent, p))


def _passive(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> Event | None:
    """A passive clause: its subject is a participant, its "by" phrase the actor."""
    slot = seq[at]
    if slot.kind != "word" or slot.key.startswith("m:"):
        return None
    start, aux = preds._verb_group(sent, seq, at)
    if aux not in ("be", "get") or "part" not in slots._verb_forms(sent.tokens[slot.index]):
        return None
    lo = preds._clause_start(sent, seq, start)
    subject = preds._subject(sent, seq, start, lo)
    parts, content, _end = _after(sent, seq, at)
    if subject is not None:
        parts = (subject, *parts)
    if not parts:
        return None
    key = _key(slot)
    return Event(slot, _by_phrases(sent, seq, at), parts,
                 content | ({key} if key else set()) | _lead(sent, seq, lo),
                 _mentions(sent, seq, at, subject))


def _noun_before_verb(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """``seq[at]`` belongs to a subject, not a verb: an auxiliary follows it or its object
    ("the leads are alerted", "sales export files are retained"), or a known verb whose
    subject ends with it does while it is no known verb itself ("the managers send")."""
    k = at + 1
    if k >= len(seq):
        return False
    if slots._auxiliary(sent, seq[k]) not in (None, "to"):
        return True
    # "External uploads stay disabled" names a setting. Reading "uploads"
    # as a verb makes the following instruction one of its participants.
    if (k + 1 < len(seq) and _text(sent, seq[k]) in lex.STATE_COPULAS
            and lex.state_participle(_text(sent, seq[k + 1]))):
        return True
    if _opens_phrase(sent, seq[k]):
        _phrase, end = preds._phrase(sent, seq, k, len(seq))
        if end < len(seq) and slots._auxiliary(sent, seq[end]) not in (None, "to"):
            return True
    nxt = seq[k]
    if (nxt.kind != "word" or nxt.key.startswith("m:")
            or slots._verb(sent.tokens[seq[at].index])
            or not slots._verb(sent.tokens[nxt.index])):
        return False
    ok, _stems, subject = preds._active_subject(sent, seq, k)
    return bool(ok and subject and subject[-1] is seq[at])


@lru_cache(maxsize=2048)
def events(sent: lex.Sentence) -> tuple[Event, ...]:
    """Every word of ``sent`` that can head a clause, read with its roles (bounded)."""
    seq = preds._role_slots(sent)
    out: list[Event] = []
    reads: list[tuple[int, int]] = []  # (verb, index after its phrases) of each event
    for at in range(len(seq)):
        if len(out) >= _MAX_EVENTS:
            break
        if slots._auxiliary(sent, seq[at]) is not None:
            continue  # "are" of "the leads are alerted" heads no clause of its own
        ok, stems, subject = preds._active_subject(sent, seq, at)
        if not ok:
            found = _passive(sent, seq, at)
            if found is not None:
                out.append(found)
            continue
        if not stems or not subject or _noun_before_verb(sent, seq, at):
            continue
        start, _aux = preds._verb_group(sent, seq, at)
        relative = bool(start) and _text(sent, seq[start - 1]) in preds._RELATIVE
        group = _actors(sent, seq, subject, relative)
        if group is None:
            continue
        members, first = group
        if any(verb < first and at < end for verb, end in reads):
            continue
        parts, content, end = _after(sent, seq, at)
        reads.append((at, end))
        key = _key(seq[at])
        out.append(Event(seq[at], members, parts, content | ({key} if key else set())
                         | _lead(sent, seq, first), _mentions(sent, seq, at, subject)))
    return tuple(out)


@lru_cache(maxsize=2048)
def _acting(sent: lex.Sentence) -> tuple[Event, ...]:
    """The actors of the predicate reader, which resolves relative descriptions ("called
    the operator that purged the backups"), as events that name no participant: they only
    show who acts in a cited clause."""
    seq = preds._role_slots(sent)
    out: list[Event] = []
    for pred in preds.predicates(sent):
        if pred.actor is None or pred.passive:
            continue
        at = next((i for i, s in enumerate(seq) if s is pred.verb), None)
        if at is not None:
            _parts, content, _end = _after(sent, seq, at)
            key = _key(pred.verb)
            out.append(Event(pred.verb, (pred.actor,), (), content | ({key} if key else set())))
    return tuple(out)


def _incoming(sent: lex.Sentence, event: Event) -> bool:
    return slots._route(sent.tokens[event.verb.index]) in _INCOMING


def _score(unit: lex.Sentence, mine: Event, sent: lex.Sentence, theirs: Event
           ) -> tuple[int, int]:
    """``(shared content, same verb)`` of a statement event and a cited event: the content
    the statement says around its verb that the cited clause holds, and whether the two
    verbs are forms of one verb."""
    said = mine.content - {_key(mine.verb)}
    return (len(said & theirs.content),
            int(preds._one_verb(unit.tokens[mine.verb.index], sent.tokens[theirs.verb.index])))


def _states(sent: lex.Sentence, event: Event) -> bool:
    """The verb links its subject to a state, not to an action ("readers stay unblocked",
    "the invoices remain signed"): its only complement is one participle or outcome word.
    "Keeps the readers unblocked" may then be restated with the readers first."""
    if len(event.participants) != 1 or len(event.participants[0]) != 1:
        return False
    tok = sent.tokens[event.participants[0][0].index]
    return slots._past(tok) or tok.text in slots._OUTCOME_WORDS


def _origins(sent: lex.Sentence, event: Event) -> tuple[frozenset[str], ...]:
    """Names in the "from" phrases of ``event``: where its action comes from."""
    seq = preds._role_slots(sent)
    at = next((i for i, s in enumerate(seq) if s is event.verb), None)
    if at is None:
        return ()
    found = preds._after(sent, seq, at + 1, min(len(seq), at + 1 + _MAX_READ))
    return tuple(_names(sent, p) for prep, p in found if prep == "from")


def _received(unit: lex.Sentence, mine: Event, sent: lex.Sentence, theirs: Event) -> bool:
    """Another verb names the cited actor as the origin: "The engineers hear from the
    clerks" for "The clerks notify the engineers" keeps the direction. The same verb with
    "from" ("requested tokens from") is a swap, not a received action."""
    if preds._one_verb(unit.tokens[mine.verb.index], sent.tokens[theirs.verb.index]):
        return False
    return any(preds._within(origin, _names(sent, a))
               for origin in _origins(unit, mine) for a in theirs.actors)


def borrowed(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(stated actor, cited participant)`` when the statement makes a participant of a
    cited action its actor, and no cited clause in which that actor acts shares as much
    of the statement (see the module docstring); else None."""
    cited = events(sent)
    if not any(e.participants or e.mentions for e in cited):
        return None
    cited += _acting(sent)
    for mine in events(unit):
        if _states(unit, mine):
            continue
        incoming = _incoming(unit, mine)
        for member in mine.actors:
            names = _names(unit, member)
            if not names:
                continue
            refused: tuple[tuple[int, int], tuple[Slot, ...]] | None = None
            backed = (0, 0)
            for theirs in cited:
                if _incoming(sent, theirs) != incoming:
                    continue
                score = _score(unit, mine, sent, theirs)
                if score == (0, 0):
                    continue
                if any(preds._within(names, _names(sent, a)) for a in theirs.actors):
                    backed = max(backed, score)
                    continue
                part = next((p for p in theirs.participants + theirs.mentions
                             if names <= _names(sent, p)), None)
                if part is not None and _received(unit, mine, sent, theirs):
                    continue
                if part is not None and (refused is None or score > refused[0]):
                    refused = (score, part)
            if refused is not None and refused[0] > backed:
                return preds.role_text(unit, member), preds.role_text(sent, refused[1])
    return None
