"""Parallel statements keep their pairs (plan item 141).

A cited sentence may pair several members with their own values in parallel:

* ordinary clauses ("Ana owns billing and Ravi owns search", "Stella files the return;
  Hugo files the receipt", "Ana runs support and Noah covers billing"): the statement
  keeps the verb of its own member, the other member may state its object with any verb;
* a short identifying role in parentheses attached to a name, term or value
  ("alpha.example.com (primary) and beta.example.com (backup)", "Owner (Ana) and
  reviewer (Ravi)", "Ana (billing) and Ravi (search) are on call"), restated in
  parentheses or with a short copula ("Ian is the editor", read both ways).

A statement that restates one member must keep that member's own pair. It is refused
only when the conflict shows in both directions: the cited text gives its subject (or
head) another object (or role), *and* gives its object (or role) another subject (or
head), and nowhere states the pair itself. Exact clips, identical roles, parenthetical
definitions ("multi-factor authentication (MFA)"), descriptive asides, consistent
shortenings ("Thomas Moore" -> "Thomas") and members a statement merges are kept.

Directed choices and coordinated actors (plan item 149):

* a choice ("We chose SQLite over Postgres", "Prefer Rust to Go", "the primary instead
  of the backup", "the library rather than the plugin") keeps its direction: a statement
  that reverses the selected and rejected alternatives, with any of these markers, or
  that names only the rejected one as the object of the same verb ("We chose Postgres")
  is refused. "to" marks a choice only after a form of "prefer", so a destination ("from
  Go to Rust") is none; a choice stated with a new verb over cited words that state no
  choice ("Rust compiles faster than Go" -> "Prefer Rust to Go") is refused too;
* coordinated actors keep their own verbs when only the last clause states the shared
  object ("Lena approves and Omar merges changes"): a short ``subject verb`` clause before
  "and", "or" or a comma takes the object of the next full clause, and a statement giving
  one actor the verb of another on that object ("Omar approves changes") is refused when
  the cited text gives that actor another verb on it.

Replacements (plan item 157):

* a replacement is a directed choice of its successor over the earlier option ("replace
  A with/by B", "B replaced A", "A was replaced by B", "swap A for B", "switch (X) from A
  to B", "drop A in favour of B", "picked A ..., then switched to B"); a statement that
  turns it around, or that gives the earlier option, or the rejected alternative of a
  cited choice, as one to use ("Use A", "We use A", "A is used") is refused;
* a report of the earlier option stays citable as history ("Initially we picked A", "We
  used A"), and so do a negated or removing command ("Do not use A", "Stop using A"), the
  statement's own rejected alternative and an option another item of the quote switched
  to ("... and the cache from C to A" -> "Use A for the cache").

Decided options (plan item 162, :func:`unsupported_choice`):

* the option a statement gives to a selection verb ("chose", "picked", "settled on",
  "Use", "X was chosen") needs a settled cited decision that selects it, up to the end of
  that decision's clause, or the chosen side of a cited choice or replacement; a
  comparison, an evaluated list or a rejected side in another sentence or clause names
  an alternative, not the decision. It is refused only when a settled cited decision
  selects another option of the same item: one sharing a word with it ("the annual
  plan" / "the monthly plan") or listed or compared with it ("Redis and SQLite"). The
  file of the comparison may stay with the decided option, and two choices actually made,
  or an option another cited selection or use licenses, are kept.

Revised changes (plan item 167, :func:`_revised`):

* a settled change holds only until the quote, read in order across its sentences, undoes
  it ("B was rolled back", "reverted the change", "Tom reverted it", "it was undone"),
  orders it undone ("it must be reverted"), returns explicitly to the earlier option
  ("went back to A", "then back to A", "returned to A", "restored A") or changes the same
  option again ("then from B to C"). The undone successor is no option to use; only an
  explicit return makes the earlier option one again, a bare undo restores nothing;
* an undo of something else ("reverted the font change"), a negated, hedged, planned or
  rejected one ("did not roll it back", "may go back to A", "rejected the idea of reverting
  it") changes nothing, and simultaneous changes of different items ("the logs from S3 to
  GCS and the backups from GCS to Azure") stay apart: neither supersedes the other, and
  the successor of one item is no option for the other;
* "it" names the option an earlier clause reports in use ("We used A until we replaced it
  with B", "A was used until B replaced it") when exactly one option is.

The reading is structural and bounded: one pass over the tokens and literals of a
sentence (memoized), at most :data:`_MAX_SEGMENTS` clauses of at most :data:`_MAX_ATOMS`
words each, :data:`_MAX_PAIRS` parentheticals and :data:`_MAX_PAIRS` choices or
replacements of at most :data:`_SIDE_MAX` words a side. The only words read are the
choice markers, the preference cue of "to", the listed replacement, change, removal and
selection verbs and the history cues; no re-analysis: offsets of the original sentences
are never changed. Integration point:
:func:`aitopsy.policy.support_predicates.changed`, after every other reading, so known
defects keep their reasons.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache
from itertools import islice, pairwise
from typing import NamedTuple

from aitopsy.policy import support_fields as field_pairs
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as predicates
from aitopsy.policy import support_slots as slots

_MAX_SEGMENTS = 24  # clauses read per sentence
_MAX_ATOMS = 12  # half the words of one clause; a longer one is no short parallel member
_MAX_PAIRS = 24  # parentheticals read per sentence
_ROLE_MAX = 3  # words or literals of a parenthetical role
_HEAD_MAX = 3  # words of a name before its parenthetical
_SIDE_MAX = 6  # words or literals of one alternative of a choice
_JOINERS = frozenset({"and", "or", "but", "nor", "while", "whereas"})
_LIST = frozenset({"and", "or"})  # joins a list, or clauses that share an object
_BREAK_RE = re.compile(r"[,;:]|\.(?:\s|$)")
_HARD_RE = re.compile(r"[;:]|\.(?:\s|$)")  # a break no shared object crosses
_PAREN_RE = re.compile(r"\(([^()]{1,80})\)")
# Choice markers: the word, and the word that must follow it ("" for none).
_MARKERS = {"over": "", "to": "", "instead": "of", "rather": "than"}
_PREFER = lex.stem("prefer")  # "to" marks a choice only after a preference
_NAME_RE = re.compile(r"(?=[a-z]*\d)(?=\d*[a-z])[a-z\d]{2,8}")  # a short coded name: "S3", "EC2"


class _Atom(NamedTuple):
    start: int
    end: int
    key: str  # a word's stem, or "\0" + a literal's key
    word: bool  # a content word (not a literal, not a function word)
    pivot: bool  # may be a verb: a content word, or a light verb ("runs", "has")


class _Member(NamedTuple):
    pivot: str  # stem of the verb
    segment: int
    subject: frozenset[str]
    object: frozenset[str]
    object_text: str
    direct: bool  # no preposition between the verb and its object
    subject_text: str = ""


class _Choice(NamedTuple):
    verb: str  # stem of the word that governs the chosen alternative, or ""
    verb_text: str
    chosen: frozenset[str]  # keys of the selected alternative, without shared words
    rejected: frozenset[str]  # keys of the rejected alternative, without shared words
    chosen_text: str
    rejected_text: str
    rejected_at: frozenset[int] = frozenset()  # offsets of the rejected alternative's words
    item: frozenset[str] = frozenset()  # keys of what a "from ... to" change switches
    settled: bool = True
    at: int = -1  # offset of the change in its sentence
    undone: str = ""  # the words that later undid or superseded the chosen alternative
    former: bool = False  # a former practice ("We used to prefer A over B")


class _Pair(NamedTuple):
    last: str  # key of the word or literal right before the parenthesis
    head: frozenset[str]
    role: frozenset[str]
    role_text: str


def _atoms(sent: lex.Sentence) -> list[_Atom]:
    # A setting name may be assigned to someone or acted on. It cannot
    # join the words around it as the verb of a separate assertion.
    out = [_Atom(t.start, t.end, t.stem, t.content,
                 t.text.isalpha() and (t.content or t.text not in predicates._FUNCTION)
                 and not lex.code_shaped(sent.text[t.start:t.end]))
           for t in sent.tokens]
    out += [_Atom(lit.start, lit.end, "\0" + lit.key, False, False) for lit in sent.literals]
    return sorted(out)


def _inside(sent: lex.Sentence) -> list[tuple[int, int]]:
    return [m.span() for m in islice(_PAREN_RE.finditer(sent.text), _MAX_PAIRS * 2)]


def _same(a: str, b: str) -> bool:
    return a == b or slots._variant(a, b)


def _within(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    return bool(mine) and all(any(_same(a, b) for b in theirs) for a in mine)


@lru_cache(maxsize=4096)
def _members(sent: lex.Sentence) -> tuple[_Member, ...]:
    """Each clause read as ``subject verb object`` around every word with content words on
    both sides; the clause outside parentheses, split at joiners and punctuation."""
    text = sent.text
    asides = _inside(sent)
    segments: list[list[_Atom]] = [[]]
    soft: list[bool] = [False]  # the segment follows "and", "or" or a bare comma
    prev_end = 0
    for atom in _atoms(sent):
        if any(lo <= atom.start < hi for lo, hi in asides):
            continue
        gap = text[prev_end:atom.start]
        prev_end = atom.end
        word = sent.text[atom.start:atom.end].casefold()
        if word in _JOINERS or _BREAK_RE.search(gap):
            if len(segments) >= _MAX_SEGMENTS:
                break
            segments.append([])
            soft.append(not _HARD_RE.search(gap) and (word in _LIST or word not in _JOINERS))
            if word in _JOINERS:
                continue
        segments[-1].append(atom)
    out: list[_Member] = []
    for n, seg in enumerate(segments):
        if len(seg) > 2 * _MAX_ATOMS:
            continue
        words = [a for a in seg if a.word or a.pivot]
        for k, verb in enumerate(words):
            before = [a for a in words[:k] if _named(a, text)]
            after = [a for a in words[k + 1:] if a.word]
            if verb.pivot and before and after:
                between = text[verb.end:after[0].start].casefold().split()
                out.append(_Member(verb.key, n, frozenset(a.key for a in before),
                                   frozenset(a.key for a in after),
                                   text[after[0].start:after[-1].end],
                                   not slots._PREPOSITIONS.intersection(between),
                                   text[before[0].start:before[-1].end]))
    # A short "subject verb" clause before "and", "or" or a comma shares the object of
    # the next full clause ("Lena approves and Omar merges changes").
    for n, seg in enumerate(segments):
        if not _bare_clause(seg, text) or any(m.segment == n for m in out):
            continue
        k = n + 1
        while k < len(segments) and soft[k] and _bare_clause(segments[k], text):
            k += 1
        if k < len(segments) and soft[k]:
            full = next((m for m in out if m.segment == k), None)
            if full is not None:
                out.append(full._replace(pivot=seg[-1].key, segment=n,
                                         subject=frozenset(a.key for a in seg[:-1]),
                                         subject_text=text[seg[0].start:seg[-2].end]))
    return tuple(out)


def _named(atom: _Atom, text: str) -> bool:
    """A content word, or a short capitalized name ("Bo", "Cy") as a subject."""
    return atom.word or (atom.pivot and text[atom.start].isupper())


def _bare_clause(seg: list[_Atom], text: str) -> bool:
    """One or two plain words or names and a verb, nothing else: "Lena approves"."""
    return (2 <= len(seg) <= 3 and seg[-1].pivot and seg[-1].word
            and all(_named(a, text) for a in seg[:-1]))


def _side(atoms: list[_Atom], text: str, at: int, step: int) -> list[int]:
    """Indexes of one alternative from ``at`` towards ``step``: words, names and literals,
    across "and" and "or" (a list), stopping at any other word, a break or a parenthesis;
    leading determiners are skipped on the rejected side."""
    out: list[int] = []
    k = at
    while 0 <= k < len(atoms) and len(out) < _SIDE_MAX:
        lo, hi = (k, k + 1) if step < 0 else (k - 1, k)
        if lo >= 0 and hi < len(atoms) and _BREAK_RE.search(text[atoms[lo].end:atoms[hi].start]):
            break
        word = text[atoms[k].start:atoms[k].end].casefold()
        if word in _MARKERS:
            break
        if (atoms[k].word or atoms[k].pivot or atoms[k].key.startswith("\0")
                or _NAME_RE.fullmatch(word)):
            out.append(k)
        elif not ((word in _LIST and out) or (step > 0 and not out
                                              and word in slots._DETERMINERS)):
            break
        k += step
    return sorted(out)


@lru_cache(maxsize=4096)
def _choices(sent: lex.Sentence) -> tuple[_Choice, ...]:
    """Each choice of the sentence: the alternative before a marker is selected, the one
    after it rejected; the word before the selected one governs it."""
    text = sent.text
    asides = _inside(sent)
    atoms = [a for a in _atoms(sent) if not any(lo <= a.start < hi for lo, hi in asides)]
    words = [text[a.start:a.end].casefold() for a in atoms]
    out: list[_Choice] = []
    verbs: set[int] | None = None
    for i, word in enumerate(words):
        if len(out) >= _MAX_PAIRS:
            break
        if word not in _MARKERS:
            continue
        follow = _MARKERS[word]
        j = i + 1 + bool(follow)
        if follow and (i + 1 >= len(words) or words[i + 1] != follow
                       or text[atoms[i].end:atoms[i + 1].start].strip()):
            continue
        chosen = _side(atoms, text, i - 1, -1)
        rejected = _side(atoms, text, j, 1)
        if not chosen or not rejected:
            continue
        verb = -1
        k = chosen[0] - 1
        while k >= 0 and not _BREAK_RE.search(text[atoms[k].end:atoms[k + 1].start]):
            if atoms[k].pivot and not atoms[k].key.startswith("\0"):
                verb = k
                break
            if words[k] in _JOINERS:
                break
            k -= 1
        if verb < 0 and len(chosen) > 1:
            # With a bare option the leftward scan can take the subject and verb
            # with it ("The reviewers chose Indigo over Umber"). Use token offsets
            # because literals and omitted asides change the atom indices.
            if verbs is None:
                verbs = {sent.tokens[a.verb].start for a in predicates._actions(sent)
                         if a.verb is not None}
            for n, pos in enumerate(chosen[:-1]):
                if atoms[pos].pivot and atoms[pos].start in verbs:
                    verb = pos
                    chosen = chosen[n + 1:]
                    break
        if verb < 0 and len(chosen) > 1 and atoms[chosen[0]].pivot and all(
                w in lex._PERSONAL for w in words[:chosen[0]]):
            # The clause opens with its verb ("Prefer Rust to Go", "We chose SQLite");
            # after a determiner the first word is a subject ("The replica uses ...").
            verb = chosen.pop(0)
        stem = atoms[verb].key if verb >= 0 else ""
        if word == "to" and not _same(stem, _PREFER):
            continue  # a destination or a recipient, no choice
        mine = frozenset(atoms[k].key for k in chosen)
        theirs = frozenset(atoms[k].key for k in rejected)
        former = 0 <= verb < len(words) - 1 and words[verb] == "used" and words[verb + 1] == "to"
        out.append(_Choice(stem, text[atoms[verb].start:atoms[verb].end] if verb >= 0 else "",
                           mine - theirs, theirs - mine,
                           text[atoms[chosen[0]].start:atoms[chosen[-1]].end],
                           text[atoms[rejected[0]].start:atoms[rejected[-1]].end],
                           frozenset(atoms[k].start for k in rejected), former=former))
    return tuple(out)


def _forms(words: str) -> frozenset[str]:
    return frozenset(words.split())


def _past(word: str) -> bool:
    return (len(word) >= 4 and word.endswith("ed")) or word in slots._IRREGULAR


# Replacement verbs, read as written (the forms are listed, no stemming): the object of
# "replace" or "swap" is the earlier choice, the alternative after "with", "by" or "for"
# its successor; a change verb before "from ... to" names the item it changes.
_REPLACE = _forms("replace replaces replaced replacing")
_SWAP = _forms("swap swaps swapped swapping trade trades traded trading "
               "exchange exchanges exchanged exchanging")
_SHIFT = _forms("switch switches switched switching change changes changed changing "
                "migrate migrates migrated migrating transition transitions transitioned "
                "transitioning convert converts converted converting shift shifts shifted "
                "shifting upgrade upgrades upgraded upgrading downgrade downgrades downgraded "
                "downgrading")
_GO = _forms("move moves moved moving go goes went going")  # right before "from" or "to"
_DROP = _forms("drop drops dropped dropping abandon abandons abandoned abandoning retire "
               "retires retired retiring deprecate deprecates deprecated deprecating ditch "
               "ditches ditched ditching remove removes removed removing reject rejects "
               "rejected rejecting stop stops stopped stopping avoid avoids avoided avoiding "
               "phase phased phasing") | _REPLACE | _SWAP
_PICK = _forms("pick picks picked choose chooses chose chosen select selects selected "
               "use uses used adopt adopts adopted")
# An addition can be undone just like a selection. On its own it licenses no choice.
_DIRECT_CHANGE = _PICK | _forms("add adds added adding")
_DESTINATION_CHANGE = _SHIFT | _GO
_FAVOUR = _forms("favour favor")
_PASSIVE = _forms("is are was were be been being get gets got")
# An earlier choice reported as history ("Initially we picked Redis", "Redis was used").
_HISTORY = _forms("was were had did initially originally previously formerly earlier "
                  "first once until")
_MODAL = _forms("would could might may should will shall must can not")
_NOW = _forms("is are am be being will shall should must can please now currently still "
              "the a an")
_THEN = _forms("then later afterwards subsequently eventually finally")
# A later undo of a change (plan item 167): "roll" needs its particle "back"; a removal
# undoes only the successor it names ("RabbitMQ was removed again").
_UNDO = _forms("revert reverts reverted undo undoes undid undone reverse reverses reversed "
               "roll rolls rolled")
_REMOVE = _forms("remove removes removed drop drops dropped retire retires retired abandon "
                 "abandons abandoned ditch ditches ditched")
_RETURN = _forms("return returns returned restore restores restored reinstate reinstates "
                 "reinstated")
_HEDGE = _forms("would could might may will shall can not never")  # an order ("must") undoes
_AGREED = _forms("decided agreed chose")  # "decided to revert it" is settled
_POINTERS = _forms("it this that")
# Nouns that name the change itself ("the change", "that decision"): a stem set.
_ANAPHOR = frozenset(map(lex.stem, _forms(
    "change switch replacement decision move migration swap upgrade downgrade update")))


@lru_cache(maxsize=4096)
def _changes(sent: lex.Sentence) -> tuple[_Choice, ...]:
    """Proposed or effective changes of one option to another:
    "replace A with B", "B replaced A", "A was replaced by B", "swap A for B", "switch
    (X) from A to B", "drop A in favour of B" and "picked A ..., then switched to B".
    A switch without a named predecessor may be undone, but cannot supply that
    missing option as a recommendation."""
    text = sent.text
    asides = _inside(sent)
    atoms = [a for a in _atoms(sent) if not any(lo <= a.start < hi for lo, hi in asides)]
    words = [text[a.start:a.end].casefold() for a in atoms]
    out: list[_Choice] = []

    def record(verb: int, old: list[int], new: list[int], item: Iterable[int] = (),
               at: int = -1) -> None:
        if not old or not new:
            return
        theirs = frozenset(atoms[k].key for k in old)
        mine = frozenset(atoms[k].key for k in new)
        if mine - theirs and theirs - mine:
            out.append(_Choice(atoms[verb].key, text[atoms[verb].start:atoms[verb].end],
                               mine - theirs, theirs - mine,
                               text[atoms[new[0]].start:atoms[new[-1]].end],
                               text[atoms[old[0]].start:atoms[old[-1]].end],
                               frozenset(atoms[k].start for k in old),
                               frozenset(atoms[k].key for k in item
                                         if atoms[k].word or atoms[k].key.startswith("\0")),
                               settled=not unsettled(verb),
                               at=atoms[max(at, verb)].start))

    uses: list[tuple[int, list[int]]] | None = None

    def used(at: int) -> list[int]:
        """The option "it" names at ``at``: the one option an earlier past selection of the
        sentence reports in use ("We used A until we replaced it", "A was used until ...");
        nothing when there are several or a list."""
        nonlocal uses
        if uses is None:
            uses = []
            for k, w in enumerate(words):
                if len(uses) > 1:
                    break
                if w in _PICK and _past(w) and not then(k + 1, "to") > 0:
                    passive = k > 1 and words[k - 1] in _PASSIVE
                    side = _side(atoms, text, k - 2, -1) if passive else _side(
                        atoms, text, k + 1, 1)
                    if side:
                        uses.append((k, side))
        found = [side for k, side in uses if k < at]
        if len(found) != 1 or any(words[n] in _LIST
                                  for n in range(found[0][0], found[0][-1] + 1)):
            return []
        return found[0]

    def pronoun(at: int) -> bool:
        return 0 <= at < len(words) and words[at] == "it"

    negated = {t.start for t, neg in zip(sent.tokens, sent.negated, strict=True) if neg}

    def unsettled(verb: int) -> bool:
        """A change only tried, planned, refused, denied or still going on ("We tried to
        replace A", "We did not replace A", "We would switch", "considered replacing")."""
        if atoms[verb].start in negated or words[verb].endswith("ing"):
            return True
        at = verb - 1
        while at >= 0 and verb - at <= 3 and words[at].endswith("ly"):
            at -= 1
        if at < 0:
            return False
        if words[at] == "to":
            return not (at and words[at - 1] in {"decided", "agreed", "chose"})
        return words[at] in _MODAL

    def governing(at: int, verbs: frozenset[str]) -> tuple[int, int]:
        """The nearest word of ``verbs`` before ``at`` in the same clause, else -1, and
        the joiner that ended the search ("and the cache from A to B"), else -1."""
        k = at - 1
        while k >= 0 and at - k <= _SIDE_MAX + 2:
            if words[k] in _LIST:
                return -1, k
            if _BREAK_RE.search(text[atoms[k].end:atoms[k + 1].start]) or words[k] in _JOINERS:
                return -1, -1
            if words[k] in verbs:
                return k, -1
            k -= 1
        return -1, -1

    def then(at: int, marker: frozenset[str] | str) -> int:
        """The index after ``at`` when it holds ``marker``, else -1."""
        return at if at < len(words) and (words[at] == marker or words[at] in marker) else -1

    shift = -1  # the verb of the last "from ... to" change, shared by a gapped one
    for i, word in enumerate(words):
        if len(out) >= _MAX_PAIRS:
            break
        passive = i > 0 and words[i - 1] in _PASSIVE
        if word in _REPLACE or word in _SWAP:
            markers = _forms("with by") if word in _REPLACE else _forms("for")
            if passive:
                if then(i + 1, markers) > 0:
                    old = used(i) if pronoun(i - 2) else _side(atoms, text, i - 2, -1)
                    record(i, old, _side(atoms, text, i + 2, 1))
                continue
            if pronoun(i + 1):  # "until we replaced it with B", "until B replaced it"
                old = used(i)
                at = then(i + 2, markers) if old else -1
            else:
                old = _side(atoms, text, i + 1, 1)
                at = then(old[-1] + 1, markers) if old else -1
            if at > 0:
                record(i, old, _side(atoms, text, at + 1, 1))
            elif word in _REPLACE and old:
                record(i, old, _side(atoms, text, i - 1, -1))  # "B replaced A"
        elif word == "from":
            verb, joiner = (i - 1, -1) if i and words[i - 1] in _GO else governing(i, _SHIFT)
            first = verb
            if verb < 0 and joiner >= 0 and shift >= 0:
                verb, first = shift, joiner  # "... and the cache from A to B"
            elif verb < 0 and shift >= 0 and i and words[i - 1] in _THEN:
                verb, first = shift, i - 1  # "..., then from B to C"
            old = _side(atoms, text, i + 1, 1) if verb >= 0 else []
            at = then(old[-1] + 1, "to") if old else -1
            if at > 0:
                record(verb, old, _side(atoms, text, at + 1, 1), range(first + 1, i), i)
                shift = verb
        elif word in _FAVOUR and i and words[i - 1] == "in" and then(i + 1, "of") > 0:
            verb, _joiner = governing(i - 1, _DROP)
            if verb > 0 and words[verb - 1] in _PASSIVE:
                old = _side(atoms, text, verb - 2, -1)
            elif verb >= 0 and verb + 1 == i - 2 and pronoun(verb + 1):
                old = used(verb)
            else:  # the active object runs up to "in favour of"
                old = _side(atoms, text, verb + 1, 1) if verb >= 0 else []
                old = old if old and old[-1] == i - 2 else []
            if old:
                record(verb, old, _side(atoms, text, i + 2, 1))
        elif word == "to" and i and (words[i - 1] in _SHIFT or words[i - 1] in _GO):
            # "Initially we picked A ..., but then we switched to B": the earlier choice
            # is a past selection before the change in the same sentence.
            pick = next((k for k in range(i - 2, max(-1, i - 3 * _SIDE_MAX), -1)
                         if words[k] in _PICK and _past(words[k])), -1)
            if pick >= 0:
                record(i - 1, _side(atoms, text, pick + 1, 1), _side(atoms, text, i + 1, 1))
    # "Moved X to B" and "adopted B for X" both omit the original option.
    # Only record an explicit withdrawal of B. Never infer a new recommendation.
    if not out and (events := _events(sent)):
        for i, word in enumerate(words):
            if word in ("to", "onto"):
                verb, _ = governing(i, _DESTINATION_CHANGE)
            elif word in _DIRECT_CHANGE:
                verb = i
            else:
                continue
            if verb < 0 or unsettled(verb) or "back" in words[verb + 1:i]:
                continue
            side = _side(atoms, text, i + 1, 1)
            if not side:
                continue
            choice = _Choice(atoms[verb].key, words[verb],
                             frozenset(atoms[k].key for k in side), frozenset(),
                             text[atoms[side[0]].start:atoms[side[-1]].end], "",
                             item=frozenset(a.key for a in atoms[verb + 1:i]), at=atoms[i].start)
            for event in events:
                if event.at <= choice.at:
                    continue
                if ((event.back and not _meets(event.keys, choice.chosen))
                        or (not event.back and _undoes(event, choice))):
                    out.append(choice._replace(undone=event.verb))
                    break
            if len(out) >= _MAX_PAIRS:
                break
    return tuple(out)


class _Event(NamedTuple):
    at: int  # offset in its sentence
    verb: str  # the words that undo the change ("rolled back", "went back")
    keys: frozenset[str]  # the restored option, or the undone object (empty: "it")
    text: str  # the restored option as written
    back: bool  # an explicit return to an earlier option


@lru_cache(maxsize=4096)
def _events(sent: lex.Sentence) -> tuple[_Event, ...]:
    """Settled or ordered undos and explicit returns of the sentence, in order: "B was
    rolled back", "reverted the change", "it must be reverted", "went back to A", "then
    back to A", "returned to A", "restored A". Negated, hedged, planned or gerund ones
    ("did not roll it back", "may go back", "rejected the idea of reverting it") are none."""
    if sent.question or sent.conditional or sent.hedged:
        return ()
    text = sent.text
    asides = _inside(sent)
    atoms = [a for a in _atoms(sent) if not any(lo <= a.start < hi for lo, hi in asides)]
    words = [text[a.start:a.end].casefold() for a in atoms]
    negated = {t.start for t, neg in zip(sent.tokens, sent.negated, strict=True) if neg}
    out: list[_Event] = []

    def auxiliaries(at: int) -> int:
        """The index before the passive auxiliaries and modals before ``at``."""
        k = _before(words, at)
        while k >= 0 and (words[k] in _PASSIVE or words[k] in _MODAL):
            k = _before(words, k)
        return k

    def firm(at: int) -> bool:
        if atoms[at].start in negated or words[at].endswith("ing"):
            return False
        k = _before(words, at)
        while k >= 0 and words[k] in _PASSIVE:
            k = _before(words, k)
        if k >= 0 and words[k] == "to":
            return k > 0 and words[k - 1] in _AGREED
        return not (k >= 0 and (words[k] in _HEDGE or atoms[k].start in negated))

    def keys(side: list[int]) -> frozenset[str]:
        return frozenset(_key(atoms[k], words[k]) for k in side)

    def subject(at: int) -> list[int] | None:
        """The passive subject before the auxiliaries of ``at``: [] for "it", else None."""
        k = auxiliaries(at)
        if k == _before(words, at) or k < 0:
            return None
        return [] if words[k] in _POINTERS else (_side(atoms, text, k, -1) or None)

    def obj(at: int) -> list[int] | None:
        """The object after ``at``: [] for "it", else its words, else None."""
        if at >= len(words):
            return None
        return [] if words[at] in _POINTERS else (_side(atoms, text, at, 1) or None)

    for i, word in enumerate(words):
        if len(out) >= _MAX_PAIRS:
            break
        if word == "back" and i + 1 < len(words) and words[i + 1] == "to":
            verb = i - 1 if i and atoms[i - 1].pivot and words[i - 1] not in _THEN else i
            side = _side(atoms, text, i + 2, 1)
            if side and firm(verb):  # "went back to A", "then back to A"
                out.append(_Event(atoms[i].start, text[atoms[verb].start:atoms[i].end],
                                  keys(side), text[atoms[side[0]].start:atoms[side[-1]].end],
                                  True))
            continue
        if word in _RETURN or (word in _UNDO and i + 1 < len(words) and words[i + 1] == "to"):
            at = i + 1 + (i + 1 < len(words) and words[i + 1] == "to")
            side = subject(i) or (_side(atoms, text, at, 1) if at < len(words) else [])
            if side and firm(i):  # "returned to A", "restored A", "A was restored"
                out.append(_Event(atoms[i].start, text[atoms[i].start:atoms[i].end],
                                  keys(side), text[atoms[side[0]].start:atoms[side[-1]].end],
                                  True))
            continue
        if word not in _UNDO and word not in _REMOVE:
            continue
        if not firm(i):
            continue
        end = i
        if word.startswith("roll"):  # "rolled back", "rolled it back"
            end = next((k for k in (i + 1, i + 2) if k < len(words) and words[k] == "back"), -1)
            if end < 0 or (end == i + 2 and words[i + 1] not in _POINTERS):
                continue
        target = subject(i)
        if target is None:
            target = obj(i + 1 if end == i + 2 else end + 1)
        if target is None or (word in _REMOVE and not target):
            continue  # a removal undoes only the successor it names
        out.append(_Event(atoms[i].start, text[atoms[i].start:atoms[end].end], keys(target),
                          "", False))
    return tuple(out)


def _related(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    """The same item, or one not named: a change of "the logs" is none of "the backups"."""
    return not (mine and theirs) or _meets(mine, theirs)


def _undoes(event: _Event, change: _Choice) -> bool:
    """An undo names this change: "it", "the change", "the queue change", its successor."""
    if event.keys and _meets(event.keys, change.rejected):
        return False
    if not event.keys or _meets(event.keys, change.chosen):
        return True
    extra = frozenset(k for k in event.keys if not any(_same(k, a) for a in _ANAPHOR))
    return len(extra) < len(event.keys) and (not extra or _meets(extra, change.item))


@lru_cache(maxsize=4096)
def _revised(sents: tuple[lex.Sentence, ...]) -> tuple[_Choice, ...]:
    """The settled changes of the sentences, read in order: a later undo marks the change
    ``undone``, an explicit return turns it around and a later change of its successor of
    the same item supersedes it ("then from B to C"). See the module docstring."""
    out: list[_Choice] = []
    for sent in sents:
        steps: list[tuple[int, int, _Choice | _Event]] = [
            (c.at, n, c) for n, c in enumerate(_changes(sent)) if c.settled]
        steps += [(e.at, len(steps) + n, e) for n, e in enumerate(_events(sent))]
        for _at, _n, step in sorted(steps, key=lambda s: s[:2]):
            if isinstance(step, _Choice):
                for k, old in enumerate(out):
                    if (old.undone or not _meets(old.chosen, step.rejected)
                            or not _related(old.item, step.item)):
                        continue
                    out[k] = old._replace(undone=step.verb_text)
                    if _meets(step.chosen, old.rejected):  # from B back to A: A is restored
                        out[k] = out[k]._replace(chosen=frozenset())
                out = [c for c in out if c.chosen]
                out.append(step)
                continue
            live = [k for k, c in enumerate(out) if not c.undone]
            if step.back:  # an explicit return to the earlier option of the last such change
                k = next((k for k in reversed(live) if _meets(step.keys, out[k].rejected)), -1)
                if k >= 0:
                    old = out[k]
                    out[k] = old._replace(verb=lex.stem(step.verb.split()[0]),
                                          verb_text=step.verb, chosen=old.rejected,
                                          rejected=old.chosen, chosen_text=step.text,
                                          rejected_text=old.chosen_text,
                                          rejected_at=frozenset(), at=step.at)
                continue
            k = next((k for k in reversed(live) if _undoes(step, out[k])), -1)
            if k >= 0:
                out[k] = out[k]._replace(undone=step.verb)
    return tuple(out)


def _replacements(sent: lex.Sentence) -> tuple[_Choice, ...]:
    """Only a settled change supersedes the earlier option; a later undo of the sentence
    marks it ``undone`` and a return turns it around (:func:`_revised`)."""
    return _revised((sent,))


def _meets(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    return any(_same(a, b) for a in mine for b in theirs)


def _object_after(unit: lex.Sentence, verb: str) -> frozenset[str]:
    """Keys right after the first word ``verb`` of the statement, past determiners."""
    text = unit.text
    atoms = _atoms(unit)
    for n, atom in enumerate(atoms):
        if atom.key != verb or not atom.pivot:
            continue
        keys: list[str] = []
        for nxt in atoms[n + 1:n + 1 + _SIDE_MAX]:
            if _BREAK_RE.search(text[atom.end:nxt.start]):
                break
            if nxt.word or nxt.pivot or nxt.key.startswith("\0"):
                keys.append(nxt.key)
            elif keys or text[nxt.start:nxt.end].casefold() not in slots._DETERMINERS:
                break
            atom = nxt
        return frozenset(keys)
    return frozenset()


def replacement_use(unit: lex.Sentence, sent: lex.Sentence) -> bool | None:
    """Whether an instruction uses the successor of a settled change.

    An attempt to replace X with Y supplies neither a reason to reject X nor an
    instruction to use Y. Only compare the named object, never the shared file.
    None leaves an unrelated or ambiguous use to the ordinary action checks.
    """
    changes = _changes(sent)
    if not changes:
        return None
    from aitopsy.policy import support_intent as intent

    orders = intent.commanded(unit)
    if not orders or orders[0] > 2:
        return None
    verb = unit.tokens[orders[0]]
    if not slots._actions(verb) & slots._CHOSEN_USE:
        return None
    obj = _object_after(unit, verb.stem)

    def chooses(c: _Choice) -> bool:
        return _meets(obj, c.chosen) and not _meets(obj, c.rejected)

    revised = _revised((sent,))
    candidates = [c for c in revised if not c.undone and chooses(c)]
    if not candidates:
        # Only tried, later undone or turned around: no reason to use it.
        return False if any(chooses(c) for c in changes) else None
    if _misplaced(frozenset(a.key for a in _atoms(unit)), candidates[0], revised):
        return False
    # A decision licenses the change of verb, not a new qualifier,
    # a longer name with the same prefix, or an invented purpose.
    cited = {t.stem for t in sent.tokens if t.content}
    if any(t.content and t.stem not in cited for t in unit.tokens[orders[0] + 1:]):
        return False
    # When relaxing a verb comparison, require the complete selected object.
    tail = unit.text[verb.end:].lstrip().casefold()
    for c in candidates:
        if c.settled:
            for article in ("", "the ", "an ", "a "):
                name = article + c.chosen_text.casefold()
                if tail.startswith(name) and (len(name) == len(tail)
                                              or tail[len(name)] in " ,.;:?!"):
                    return True
    return None


def _misplaced(keys: frozenset[str], change: _Choice, changes: Iterable[_Choice]
               ) -> _Choice | None:
    """Another change of the quote, for another item the statement names instead of the
    item of ``change`` ("the queue from Redis to RabbitMQ and the cache from Memcached to
    Redis" -> "RabbitMQ for the cache"), else ``None``."""
    if not change.item or _meets(change.item, keys):
        return None
    return next((o for o in changes if o is not change and not o.undone and o.item
                 and _apart(change.item, o.item) and _meets(o.item, keys)
                 and not _meets(o.chosen, change.chosen)), None)


def _stale(unit: lex.Sentence, sents: list[lex.Sentence], *, joint: bool = False
           ) -> tuple[str, str] | None:
    """``(stated, cited)`` successor of a change the quote later undid, turned around or
    changed again, or that belongs to another item, given as one to use; else ``None``.
    With ``joint`` only what the sentences undo for each other: an earlier sentence keeps
    its own options otherwise."""
    revised = _revised(tuple(sents))
    live = [c for c in revised if not c.undone]
    stale = [c for c in revised if c.undone]
    if joint:
        stale += [c for s in sents for c in _revised((s,)) if not c.undone and c not in revised]
    if not stale and not (live and not joint):
        return None
    stated = [*_choices(unit), *_replacements(unit)]
    skip = {at for c in stated for at in c.rejected_at}
    skip |= {t.start for t, neg in zip(unit.tokens, unit.negated, strict=True) if neg}
    skip |= {lit.start for lit, neg in zip(unit.literals, unit.literal_negated, strict=True)
             if neg}
    atoms = [a for a in _atoms(unit) if a.start not in skip
             and (a.word or a.key.startswith("\0") or _NAME_RE.fullmatch(a.key))]
    keys = frozenset(a.key for a in _atoms(unit))
    chosen = [c.chosen for c in live] + [c.chosen for s in sents for c in _choices(s)]
    # The statement recounts the change itself ("We switched from A to B, but ...").
    chosen += [c.chosen for c in _changes(unit) if _past(c.verb_text.casefold())]
    for theirs in stale:
        hits = [a for a in atoms if any(_same(a.key, k) for k in theirs.chosen)]
        if (not hits or not _within(theirs.chosen, frozenset(a.key for a in hits))
                or any(_meets(theirs.chosen, c) for c in chosen)):
            continue
        if not _settled(unit, hits[0].start):
            cited = theirs.undone or next(
                (c.chosen_text for c in live if _meets(theirs.chosen, c.rejected)), "")
            return unit.text[hits[0].start:hits[-1].end], cited or theirs.verb_text
    for change in [] if joint else live:
        other = _misplaced(keys, change, live)
        hits = [a for a in atoms if any(_same(a.key, k) for k in change.chosen)]
        if (other is not None and hits
                and _within(change.chosen, frozenset(a.key for a in hits))
                and not _settled(unit, hits[0].start)):
            return unit.text[hits[0].start:hits[-1].end], other.chosen_text
    return None


def _reversed(unit: lex.Sentence, sents: list[lex.Sentence]) -> tuple[str, str] | None:
    """``(stated, cited)`` alternative of a choice turned around, named only by its rejected
    alternative, or stated over cited words that state no choice; else ``None``."""
    cited = [c for s in sents for c in _choices(s)]
    stated = _choices(unit)
    for mine in stated:
        for theirs in cited:
            if _meets(mine.chosen, theirs.rejected) and _meets(mine.rejected, theirs.chosen):
                return mine.chosen_text, theirs.chosen_text
    # A negation may state the choice itself ("Use port 6432, not 5432").
    negated = any(any(s.negated) or any(s.literal_negated) for s in sents)
    changes = cited + [r for s in sents for r in _replacements(s)]  # a replacement chooses too
    for mine in stated:
        if negated or any(_meets(mine.chosen, t.chosen) and _meets(mine.rejected, t.rejected)
                          for t in changes) or not mine.verb:
            continue
        words = {t.stem for s in sents for t in s.tokens}
        words |= {"\0" + lit.key for s in sents for lit in s.literals}
        if (not any(_same(mine.verb, w) for w in words)
                and _meets(mine.chosen, frozenset(words))
                and _meets(mine.rejected, frozenset(words))):
            return mine.verb_text, mine.chosen_text  # a choice no cited sentence makes
    if stated:
        return None
    for theirs in cited:
        if not theirs.verb or not theirs.rejected:
            continue
        said = _object_after(unit, theirs.verb)
        if (said and _within(said, theirs.rejected)
                and not _meets(said, theirs.chosen)):
            return theirs.rejected_text, theirs.chosen_text
    return None


def _settled(unit: lex.Sentence, at: int) -> bool:
    """The clause of the word at ``at`` reports it as history ("Initially we picked A",
    "We used A"), or a removal or replacement verb governs it ("Stop using A")."""
    text = unit.text
    lo = max((m.end() for m in _BREAK_RE.finditer(text, 0, at)), default=0)
    hi = next((m.start() for m in _BREAK_RE.finditer(text, at)), len(text))
    before = [t for t in unit.tokens if lo <= t.start < at]
    after = [t for t in unit.tokens if at < t.start < hi]
    before = before[max((n + 1 for n, t in enumerate(before) if t.text in _JOINERS),
                        default=0):]
    after = after[:next((n for n, t in enumerate(after) if t.text in _JOINERS), len(after))]
    words = [t.text for t in before + after]
    if _HISTORY.intersection(words) or any(
            a == "used" and b == "to" for a, b in pairwise(words)):
        return True
    # In "we approved the move to X" the past verb is "approved". Counting
    # the noun "move" as a later command would reject the report itself.
    verbs = [n for n, t in enumerate(before)
             if not (n and before[n - 1].text in {"a", "an", "the"})
             and (t.text in _DROP or t.text in _PICK or slots._verb(t) or _past(t.text))]
    if any(before[n].text in _DROP for n in verbs):
        return True
    return bool(verbs) and _past(before[verbs[-1]].text) and (
        verbs[-1] == 0 or before[verbs[-1] - 1].text not in _NOW)


def _superseded(unit: lex.Sentence, sents: list[lex.Sentence]) -> tuple[str, str] | None:
    """``(stated, cited)`` alternative of a replacement turned around, or of an earlier or
    rejected option the statement gives as one to use, of a successor the quote undid or
    of one another item switched to (:func:`_stale`); else ``None``."""
    changes = list(_revised(tuple(sents)))
    stated = [*_choices(unit), *_replacements(unit)]
    for mine in stated:
        for theirs in changes:
            if _meets(mine.chosen, theirs.rejected) and _meets(mine.rejected, theirs.chosen):
                return mine.chosen_text, theirs.chosen_text
    cited = changes + [c for s in sents for c in _choices(s)]
    if not cited:
        return None
    # The statement's own rejected alternatives and negated words name no option to use.
    skip = {at for c in stated for at in c.rejected_at}
    skip |= {t.start for t, neg in zip(unit.tokens, unit.negated, strict=True) if neg}
    skip |= {lit.start for lit, neg in zip(unit.literals, unit.literal_negated, strict=True)
             if neg}
    atoms = [a for a in _atoms(unit)
             if a.start not in skip and (a.word or a.key.startswith("\0"))]
    keys = frozenset(a.key for a in _atoms(unit))
    for theirs in cited:
        hits = [a for a in atoms if any(_same(a.key, k) for k in theirs.rejected)]
        if not hits or not _within(theirs.rejected, frozenset(a.key for a in hits)):
            continue
        if any(o is not theirs and not o.undone and _meets(theirs.rejected, o.chosen)
               and o.item and _meets(o.item, keys) and not _meets(theirs.item - o.item, keys)
               for o in cited):
            continue  # another item of the quote switched to the same option
        if theirs.former and any(d.settled and _within(theirs.rejected, d.object)
                                 for s in sents for d in _decisions(s)):
            continue  # a former preference, and a current selection of its other side
        if _settled(unit, hits[0].start):
            continue
        return unit.text[hits[0].start:hits[-1].end], theirs.chosen_text
    return _stale(unit, sents)


# -- the decision that selects an option (plan item 162) ------------------------------------
# A selection verb and the particle that must follow it ("" for none). "to" after one of
# _INFINITIVE opens the selected action ("We chose to keep the index private").
_SELECT = {**dict.fromkeys(_PICK, ""), **dict.fromkeys(_forms("settle settles settled"), "on"),
           **dict.fromkeys(_forms("opt opts opted"), "for"),
           **dict.fromkeys(_forms("go goes went"), "with"),
           **dict.fromkeys(_forms("decide decides decided"), "on")}
_INFINITIVE = _forms("choose chooses chose chosen decide decides decided opt opts opted "
                     "pick picks picked select selects selected settle settles settled")
_DECIDED_TO = _forms("decide decides decided")  # "decided to keep" takes "to" for "on"
# Words that end what a decision selects: another clause, a rejected side or a contrast.
_CLAUSE_END = _forms("after before because since although though while whereas when once "
                     "but unless if than over instead rather versus vs not")
_ALTERNATIVE = _forms("and or with versus vs over than nor instead")  # joins alternatives
_ADVERBS = _forms("still also now currently already finally then")


class _Decision(NamedTuple):
    object: frozenset[str]  # keys of the selected option
    object_text: str
    licence: frozenset[str]  # keys the decision selects, up to the end of its clause
    settled: bool


def _phrase(atoms: list[_Atom], words: list[str], text: str, at: int, step: int) -> list[int]:
    """Indexes of the option from ``at`` towards ``step``: words, names and literals, past
    determiners, up to a break, a preposition, a joiner or another function word."""
    out: list[int] = []
    k = at
    while 0 <= k < len(atoms) and len(out) < _SIDE_MAX:
        lo, hi = (k, k + 1) if step < 0 else (k - 1, k)
        if out and lo >= 0 and hi < len(atoms) and _BREAK_RE.search(
                text[atoms[lo].end:atoms[hi].start]):
            break
        word = words[k]
        if (word in slots._PREPOSITIONS or word in _JOINERS or word in _MARKERS
                or word in _CLAUSE_END or word in _PASSIVE):
            break
        if atoms[k].word or atoms[k].pivot or atoms[k].key.startswith("\0"):
            out.append(k)
        elif word not in slots._DETERMINERS:
            break
        k += step
    return sorted(out)


def _key(atom: _Atom, word: str) -> str:
    """Keep number words and digits aligned, including words counted only in evidence."""
    if atom.key.startswith("\0num:"):
        return atom.key
    if number := lex.evidence_number_key(word):
        return "\0" + number
    return lex.stem(word) if word.isalpha() else atom.key


def _before(words: list[str], at: int) -> int:
    """The index of the word before ``at``, past short adverbs ("is still used")."""
    k = at - 1
    while k >= 0 and at - k <= 3 and (words[k] in _ADVERBS or words[k].endswith("ly")):
        k -= 1
    return k


@lru_cache(maxsize=4096)
def _decisions(sent: lex.Sentence) -> tuple[_Decision, ...]:
    """Each selection of the sentence: the option after a selection verb (and its particle
    or infinitive "to"), or before a passive one ("The old portal was chosen"), with the
    words the decision licenses up to the end of its clause."""
    text = sent.text
    asides = _inside(sent)
    atoms = [a for a in _atoms(sent) if not any(lo <= a.start < hi for lo, hi in asides)]
    words = [text[a.start:a.end].casefold() for a in atoms]
    negated = {t.start for t, neg in zip(sent.tokens, sent.negated, strict=True) if neg}
    out: list[_Decision] = []
    for i, word in enumerate(words):
        if len(out) >= _MAX_PAIRS:
            break
        if word not in _SELECT or not atoms[i].pivot:
            continue
        j = i + 1
        particle = _SELECT[word]
        if word in _DECIDED_TO and j < len(words) and words[j] == "to":
            particle = "to"
        if particle:
            if j >= len(words) or words[j] != particle:
                continue
            j += 1
        elif j < len(words) and words[j] == "to":
            if word not in _INFINITIVE:
                continue  # "used to", a destination
            j += 1
        prev = _before(words, i)
        settled = not (sent.question or atoms[i].start in negated or word.endswith("ing")
                       or (prev >= 0 and (words[prev] in _MODAL or words[prev] == "to")))
        if prev >= 0 and words[prev] in _PASSIVE:
            chosen = _phrase(atoms, words, text, prev - 1, -1)
            settled = settled and not (prev > 0 and words[prev - 1] in _MODAL)
        else:
            chosen = _phrase(atoms, words, text, j, 1)
        if not chosen:
            continue
        keys = [_key(atoms[k], words[k]) for k in chosen]
        tail: list[str] = []
        for k in range(j, min(len(atoms), j + 4 * _SIDE_MAX)):
            if k > j and _HARD_RE.search(text[atoms[k - 1].end:atoms[k].start]):
                break
            if (words[k] in _CLAUSE_END or words[k] in _DROP or words[k] in _SHIFT
                    or atoms[k].start in negated or (k > j and words[k] in _SELECT)):
                break
            # Keep the same keys as _phrase for later list members too,
            # including short names the lexer treats as function words.
            if atoms[k].word or atoms[k].pivot or atoms[k].key.startswith("\0"):
                tail.append(_key(atoms[k], words[k]))
        out.append(_Decision(frozenset(keys),
                             text[atoms[chosen[0]].start:atoms[chosen[-1]].end],
                             frozenset(keys + tail), settled))
    return tuple(out)


def _alternatives(sent: lex.Sentence, mine: frozenset[str], theirs: frozenset[str]) -> bool:
    """A word of ``mine`` and one of ``theirs`` are listed or compared as alternatives in
    one clause of ``sent`` ("Redis and SQLite", "the backup key over the email link")."""
    text = sent.text
    atoms = _atoms(sent)
    words = [text[a.start:a.end].casefold() for a in atoms]
    keys = [_key(a, w) for a, w in zip(atoms, words, strict=True)]
    here = [n for n, key in enumerate(keys) if any(_same(key, k) for k in mine)]
    there = [n for n, key in enumerate(keys) if any(_same(key, k) for k in theirs)]
    limits = {lit.start for lit in sent.literals if lit.cmp}
    for a in here[:_MAX_PAIRS]:
        for b in there[:_MAX_PAIRS]:
            lo, hi = min(a, b), max(a, b)
            if (hi - lo <= 2 * _SIDE_MAX + 2
                    and not _HARD_RE.search(text[atoms[lo].end:atoms[hi].start])
                    and any(words[k] in _ALTERNATIVE and not (
                        words[k] in {"than", "over"} and atoms[k + 1].start in limits)
                            for k in range(lo + 1, hi))):
                return True
    return False


def _former_option(unit: lex.Sentence, excerpts: list[lex.Sentence]) -> tuple[str, str] | None:
    """``(stated, cited)`` option a use command gives that every cited sentence names only
    as a former one ("Previous choice: Violet", "We used to keep it in Airtable"; see
    :func:`aitopsy.policy.support_intent._former_at`), read across the excerpts so that
    a successor in another sentence does not license it; else ``None``."""
    from aitopsy.policy import support_intent as intent

    orders = intent.commanded(unit)
    if not orders or orders[0] > 2:
        return None
    verb = unit.tokens[orders[0]]
    if not slots._actions(verb) & slots._CHOSEN_USE:
        return None
    named = [k for k in _object_after(unit, verb.stem) if not k.startswith("\0")]
    if not named:
        return None
    spots = [(s, j) for s in excerpts for j, t in enumerate(s.tokens)
             if t.content and any(_same(t.stem, k) for k in named)]
    if not spots or not all(any(_same(s.tokens[j].stem, k) for s, j in spots) for k in named):
        return None
    found = [intent._former_at(s, j) for s, j in spots]
    if not all(found):
        return None
    said = [t for t in unit.tokens[orders[0] + 1:] if any(_same(t.stem, k) for k in named)]
    return unit.text[said[0].start:said[-1].end], str(found[0])


def unsupported_choice(unit: lex.Sentence, excerpts: list[lex.Sentence]
                       ) -> tuple[str, str] | None:
    """``(stated, cited)`` option of a selection the statement makes and of the cited
    decision it contradicts, else ``None``.

    The option given to a selection verb ("chose", "picked", "settled on", "Use") must be
    selected by a cited decision: the object of a settled selection, up to the end of its
    clause, or the chosen side of a choice or a replacement. A comparison, an evaluated
    list or a rejected side names an alternative, never the decision. Refused only when a
    settled cited decision selects another option of the same item: one sharing a word
    with the stated option ("the annual plan" / "the monthly plan"), or listed or compared
    with it in a cited clause ("Redis and SQLite"). A successor that a later excerpt undid,
    turned around or changed again is refused first (plan item 167, :func:`_stale`).
    """
    if unit.question:
        return None
    # A later sentence of the quote can undo or turn around the change of an earlier one
    # ("We replaced Oak with Elm. We reverted that change.").
    stale = _stale(unit, excerpts, joint=True)
    if stale is not None:
        return stale
    former = _former_option(unit, excerpts)
    if former is not None:
        return former
    mine = [d for d in _decisions(unit) if d.settled]
    theirs = [d for s in excerpts for d in _decisions(s) if d.settled]
    if not mine or not theirs:
        return None
    licences = [d.licence for d in theirs]
    licences += [c.chosen for s in excerpts for c in _choices(s)]
    licences += [c.chosen for c in _revised(tuple(excerpts)) if not c.undone]
    for stated in mine:
        if any(_within(stated.object, licence) for licence in licences):
            continue
        for cited in theirs:
            extra = frozenset(k for k in stated.object if not _meets(frozenset((k,)),
                                                                    cited.object))
            other = frozenset(k for k in cited.object if not _meets(frozenset((k,)),
                                                                   stated.object))
            if not extra or not other:
                continue
            if (_meets(stated.object, cited.object)
                    or any(_alternatives(s, extra, other) for s in excerpts)):
                return stated.object_text, cited.object_text
    return None


@lru_cache(maxsize=4096)
def _pairs(sent: lex.Sentence) -> tuple[_Pair, ...]:
    """Each short parenthetical with the word, name or value it is attached to."""
    text = sent.text
    atoms = _atoms(sent)
    out: list[_Pair] = []
    for lo, hi in _inside(sent)[:_MAX_PAIRS]:
        inner = [a for a in atoms if lo < a.start and a.end < hi
                 and (a.word or a.key.startswith("\0"))]
        if not 1 <= len(inner) <= _ROLE_MAX:
            continue
        before = [a for a in atoms if a.end <= lo]
        head: list[_Atom] = []
        edge = lo
        for atom in reversed(before):
            if text[atom.end:edge].strip() or len(head) >= _HEAD_MAX:
                break
            if not (atom.word or atom.key.startswith("\0")):
                break
            head.insert(0, atom)
            edge = atom.start
            if atom.key.startswith("\0"):
                break  # a value is a whole head
        if not head:
            continue
        out.append(_Pair(head[-1].key, frozenset(a.key for a in head),
                         frozenset(a.key for a in inner), text[lo + 1:hi - 1].strip()))
    return tuple(out)


def _stated(unit: lex.Sentence) -> list[tuple[_Pair, ...]]:
    """The statement's pairs, each with its alternative readings: a parenthetical, or a
    short copula assignment ("Ian is the editor", "The editor is Ian") read both ways,
    a name with its role or a label with its value (:func:`support_fields.fields`)."""
    out: list[tuple[_Pair, ...]] = [(p,) for p in _pairs(unit)]
    for field in islice((f for f in field_pairs.fields(unit) if f.strict), _MAX_PAIRS):
        value = [a for a in field.value if not a.stop]
        if not value or not field.label:
            continue
        keys = frozenset("\0" + a.lit.key if a.lit else a.stem for a in value)
        last = "\0" + value[-1].lit.key if value[-1].lit else value[-1].stem
        said = unit.text[value[0].start:value[-1].end]
        named = lex.stem(field.label_text.split()[-1])
        out.append((_Pair(last, keys, field.label, field.label_text),
                    _Pair(named, field.label, keys, said)))
    return out


def _apart(mine: frozenset[str], theirs: frozenset[str]) -> bool:
    """No word of one side is a word (or word family) of the other: a clause that shares
    words with the statement on its other side (a subject carried over a coordinator, a
    repeated noun) is no other member."""
    return bool(theirs) and not any(_same(a, b) for a in mine for b in theirs)


def _heads(mine: _Pair, theirs: _Pair) -> bool:
    return mine.last in theirs.head or theirs.last in mine.head


def _roles(mine: _Pair, theirs: _Pair) -> bool:
    return mine.role <= theirs.role or theirs.role <= mine.role


def superseded(unit: lex.Sentence, sents: list[lex.Sentence],
               following: lex.Sentence | None = None) -> tuple[str, str] | None:
    """Reconsider an apparent stale choice after an explicit return in the same quote."""
    turned = _superseded(unit, sents)
    if turned is not None and following is not None and any(_changes(s) for s in sents):
        return _superseded(unit, [*sents, following])
    return turned


def moved(unit: lex.Sentence, cited: Iterable[lex.Sentence], *,
          following: lex.Sentence | None = None) -> tuple[str, str] | None:
    """``(stated, cited)`` words of a parallel member restated with the object or role of
    another member, of a choice turned around or of a coordinated actor given another
    actor's verb, else ``None`` (see module docstring). ``cited`` are quoted sentences."""
    sents = list(dict.fromkeys(cited))
    turned = _reversed(unit, sents) or superseded(unit, sents, following)
    if turned is not None:
        return turned
    theirs = [p for s in sents for p in _pairs(s)]
    for readings in _stated(unit) if theirs else ():
        if any(_heads(pair, t) and _roles(pair, t) for pair in readings for t in theirs):
            continue
        for pair in readings:
            other = [t for t in theirs if _heads(pair, t) and _apart(pair.role, t.role)]
            if other and any(_roles(pair, t) and _apart(pair.head, t.head) for t in theirs):
                return pair.role_text, other[0].role_text
    every = [((n, m.segment), m) for n, sent in enumerate(sents) for m in _members(sent)]
    for member in _members(unit):
        same = [(at, m) for at, m in every if m.pivot == member.pivot]
        if not same or any(_within(member.subject, m.subject)
                           and _within(member.object, m.object) for _, m in same):
            continue
        # Another actor's verb on the same object ("Lena approves and Omar merges changes"
        # -> "Omar approves changes"), where the cited text gives this actor a verb of its
        # own on that object.
        others = [m for _, m in same
                  if _within(member.object, m.object) and _apart(member.subject, m.subject)]
        if others and any(_within(member.subject, m.subject)
                          and _within(member.object, m.object)
                          and not _same(m.pivot, member.pivot) for _, m in every):
            return member.subject_text, others[0].subject_text
        if any(_within(member.subject, m.subject)
               and _within(member.object, m.object) for _, m in every):
            continue
        # The statement's own member: its subject and verb, with an unrelated object.
        mine = [(at, m) for at, m in same
                if _within(member.subject, m.subject) and _apart(member.object, m.object)]
        if not mine:
            continue
        # Another member, with any verb ("Ana runs support and Noah covers billing"),
        # states that object for an unrelated subject. A stretch without a verb of its
        # own ("... the payroll analysts and the field engineers about the report") is
        # still the first clause: another verb must take the object directly.
        owners = {there for there, o in every
                  if _within(member.object, o.object) and _apart(member.subject, o.subject)
                  and (o.direct or o.pivot == member.pivot)}
        for at, m in mine:
            if owners - {at}:
                return member.object_text, m.object_text
    return None


__all__ = ["moved", "replacement_use", "superseded", "unsupported_choice"]
