"""Which state a sentence gives each named setting.

"Keep weekly reports only when retries are enabled": the condition is the state
``enabled`` of the setting ``retries``. Several of these state words ("disabled",
"excluded", "denied", "forbidden") are read as negators elsewhere, so a reversed state
leaves no content word behind and the rest of the sentence still matches. This module
reads each state together with the setting it applies to, one bounded pass per sentence:

* after a form of "be" (or "remain", "stay", "become", "get"), with intervening
  auxiliaries, adverbs and a negation: "retries are (not) currently enabled", "the flag
  has been unset", "states that uploads are allowed";
* right after the setting as a participle: "with retries disabled";
* before the setting as a verb or an attribute: "disable retries", "enabled retries",
  "do not enable retries".

The setting is the nearest noun phrase (at most :data:`_MAX_SETTING` keys) inside the
same clause, with the qualifiers written after it ("email alerts in staging"). Each
member of a coordinated setting ("email alerts and push notifications are disabled") is
read on its own. A negation right before the state reverses it ("not enabled" is
``disabled``); no other negation in the sentence does, so "retries are disabled and
caching is enabled" reads two independent states.

A condition that names several settings ("when tracing is disabled and mirroring is
enabled", "with tracing and caching disabled") requires each of them, whether they share a
copula or each has its own; a plain list of facts requires none of them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope

# The state words, link words and phrase limits are shared with the negation scope of
# :mod:`aitopsy.policy.support_lex`, so both read the same setting.
_PREDICATIVE = lex.STATE_PREDICATIVE  # axes read after the setting only
_STATE_OF = lex.STATE_OF
_COPULAS = lex.STATE_COPULAS
_AUXILIARIES = lex.STATE_AUXILIARIES
_NEGATIONS = lex.STATE_NEGATIONS
_ADVERBS = lex.STATE_ADVERBS
_PRONOUNS = frozenset({"it", "they", "this", "that", "these", "those", "everything"})
_JOINS = lex.STATE_JOINS
# "set the limit to 18", "is set to 30s": an assignment, not the state of a flag.
_ASSIGNING = frozenset({"to", "as"})
_DETERMINERS = lex.STATE_DETERMINERS
_MAX_LINK = lex.STATE_MAX_LINK
_MAX_SETTING = lex.STATE_MAX_SETTING  # keys of one noun phrase (a name or a qualifier)
_MAX_MEMBERS = lex.STATE_MAX_MEMBERS  # coordinated settings that share one state


class Reading(NamedTuple):
    """One state of one setting: ``retries are disabled`` -> ("enable", False, {retry})."""

    axis: str
    positive: bool
    setting: frozenset[str]
    word: str  # the state word as written
    start: int  # offset of the state word
    required: bool = False  # a setting required by the instruction


_Item = lex._Item  # word ("" for a literal), key (``None`` for a function word), offsets


def _items(sent: lex.Sentence) -> list[_Item]:
    return list(lex._items(sent))


def _negation(word: str) -> bool:
    return word in _NEGATIONS or word.endswith("n't")


def _adverb(word: str) -> bool:
    return word in _ADVERBS or (len(word) > 4 and word.endswith("ly"))


def _joined(text: str, a: _Item, b: _Item) -> bool:
    """``a`` and ``b`` (in this order) sit in the same clause."""
    return not lex._gap_breaks(text, a.end, b.start)


def _behind(items: Sequence[_Item], idx: int, text: str,
            taken: frozenset[int] = frozenset()) -> tuple[list[frozenset[str]], int]:
    """Each setting written right before ``items[idx]``, and the index of the item before
    the first one (-1 at the start).

    A setting keeps the qualifiers that tell it apart ("email alerts in staging", "text
    alerts on Windows"). Coordinated settings ("email alerts and push notifications",
    "alerts, alarms and pings") are read one by one, so each keeps its own name. The
    phrase is the one :func:`aitopsy.policy.support_lex.setting_phrase` reads for the
    negation scope, so both modules agree on where a setting starts. A member inside a
    finite-verb prerequisite (``taken``) is that clause, not a setting.
    """
    members, before = lex.setting_phrase(items, idx, text)
    # "the server is ready and tracing is disabled": "ready" describes the server in its
    # own clause; it is not a second setting coordinated with "tracing". Nor is "the
    # tests pass and the queue is empty" one subject "tests pass and queue".
    for n in range(1, len(members)):
        if taken.intersection(members[n]) or _described(items, min(members[n]), text):
            members = members[:n]
            before = lex._setting_opening(items, min(members[-1]) - 1, text)
            break
    return [frozenset(str(items[i].key) for i in m) for m in members], before


def _links(items: Sequence[_Item], idx: int, text: str) -> tuple[int, bool, bool]:
    """Walk back from ``items[idx]`` over the words linking a state to its setting ("are
    not currently"): the index before them, whether they hold a copula and a negation."""
    negated = copula = False
    k, prev = idx - 1, items[idx]
    while k >= 0 and idx - k <= _MAX_LINK:
        it = items[k]
        if not it.word or not _joined(text, it, prev):
            break
        if it.word in _COPULAS:
            copula = True
        elif _negation(it.word):
            negated = not negated
        elif not (it.word in _AUXILIARIES or _adverb(it.word)):
            break
        prev, k = it, k - 1
    return k, copula, negated


def _described(items: Sequence[_Item], idx: int, text: str) -> bool:
    """``items[idx]`` is the description after a copula ("is ready", "is not empty")."""
    return _links(items, idx, text)[1]


def _ahead(items: Sequence[_Item], idx: int, text: str, *,
           member: bool = False) -> list[frozenset[str]]:
    """Each setting written right after ``items[idx]`` ("disable retries and caching")."""
    members: list[frozenset[str]] = []
    keys: list[str] = []
    prev = items[idx]
    for pos in range(idx if member else idx + 1, len(items)):
        it = items[pos]
        if len(members) >= _MAX_MEMBERS or not _joined(text, prev, it):
            break
        if it.word in _STATE_OF:
            break  # the next state starts its own reading
        if it.key is not None:
            # "allow 5 downloads per user per week" has one measure.
            # Ending the name at the first denominator makes a harmless
            # change of order look like permission for another setting.
            if len(keys) >= _MAX_SETTING and (
                    len(keys) >= 2 * _MAX_SETTING or not it.key.startswith("per:")
                    or not keys[-1].startswith("per:")):
                break
            keys.append(it.key)
        elif keys and it.word in _JOINS:
            if member:
                break
            members.append(frozenset(keys))  # "enable retries and caching"
            keys = []
        elif it.word not in _DETERMINERS or keys:
            break  # a determiner opens the phrase: nothing before it belongs to it
        prev = it
    if keys:
        members.append(frozenset(keys))
    return members


def _participle(word: str) -> bool:
    return lex.state_participle(word)


def _read(items: Sequence[_Item], idx: int, text: str, taken: frozenset[int] = frozenset(),
          *, conditional: bool = False
          ) -> tuple[list[frozenset[str]], bool, bool, int | None] | None:
    """Settings, negation, whether they restrict an action and the index of the word
    before the settings (``None`` when they follow the state), or ``None``."""
    word = items[idx].word
    # Backwards over the link words: "retries are not currently enabled".
    k, copula, negated = _links(items, idx, text)
    axis = _STATE_OF[word][0]
    nxt = items[idx + 1] if idx + 1 < len(items) else None
    if axis == "set" and nxt is not None and (
            nxt.word in _ASSIGNING or not nxt.word) and _joined(text, items[idx], nxt):
        return None
    ahead = _ahead(items, idx, text)
    # "When the mirror is active publish the results" closes with a command.
    # A mere noun after "on" or "running" supplies no such boundary.
    if axis in _PREDICATIVE and ahead and not (
            conditional and copula and _command_after(items, idx, text)):
        return None  # "is on the main branch", "running the tests", "open the file"
    # "With this policy enabled keep ..." binds the state to the policy even
    # without a comma separating it from the next action.
    if not _participle(word):
        setting, before = [], -1
    else:
        setting, before = _behind(items, k + 1, text, taken)
    # "With email alerts in staging disabled the exporter ...", "with tracing and caching
    # disabled keep ...": the settings after "with", however qualified or listed, bind
    # the state even when a noun phrase follows it.
    opened_with = bool(setting) and lex.setting_opener(items, k + 1, text) == "with"
    if _participle(word) and (copula or (k == idx - 1 and not ahead) or opened_with):
        if not setting and k >= 0 and items[k].word in _PRONOUNS:
            setting = [frozenset({items[k].word})]  # "it is disabled"
        if setting:
            opener = items[before].word if before >= 0 else ""
            required = (opener in {"with", "once"} or (
                len(setting) > 1 and opener in lex._STATE_CONDITIONS))
            return setting, negated, required, before
        if copula:
            return None
    # Forwards: "disable retries", "do not enable the cache", "enabled retries"; never
    # "set the limit", which assigns a value.
    if not ahead or axis in _PREDICATIVE:
        return None
    return ahead, negated, False, None


def _description(items: Sequence[_Item], idx: int, text: str,
                 taken: frozenset[int] = frozenset()
                 ) -> tuple[list[frozenset[str]], bool, int] | None:
    """Subjects, negation and the index before the subjects of a description that is not
    a configured state ("the server is ready", "it is not empty"), or ``None``.

    The description is the one content word after a copula and its link words; it counts
    only as part of a condition (:func:`readings`).
    """
    it = items[idx]
    if it.key is None or it.literal or it.word in _STATE_OF:
        return None
    k, copula, negated = _links(items, idx, text)
    if not copula or k < 0:
        return None
    setting, before = _behind(items, k + 1, text, taken)
    if not setting and items[k].word in _PRONOUNS:
        setting, before = [frozenset({items[k].word})], k - 1  # "it is ready"
    return (setting, negated, before) if setting else None


def _continues(items: Sequence[_Item], before: int | None, last: int | None,
               text: str) -> bool:
    """The settings opened at ``items[before]`` join the condition whose previous state
    is ``items[last]``: "when tracing is disabled and mirroring is enabled", also with a
    repeated marker ("when the server is ready and when the queue is empty")."""
    if before is None or last is None:
        return False
    if (before == last + 2 and items[before].word in lex._STATE_CONDITIONS
            and _joined(text, items[before - 1], items[before + 1])):
        before -= 1
    return (before == last + 1 and items[before].word == "and"
            and not lex._gap_breaks(text, items[last].end, items[before].start, comma=False))


def _command_after(items: Sequence[_Item], end: int, text: str, *, particle: bool = False) -> bool:
    """The command starts right after ``items[end]`` without a comma: "... the server is
    ready archive the snapshots", "... replicas catch up promote the node"."""
    if end + 1 >= len(items):
        return False
    verb = items[end + 1]
    if verb.key is None or verb.literal or not _joined(text, items[end], verb):
        return False
    if particle or lex._main_verb(verb.word):
        return True
    obj = items[end + 2] if end + 2 < len(items) else None
    return (obj is not None and (obj.literal or obj.word in _DETERMINERS)
            and _joined(text, verb, obj))


# -- finite-verb prerequisites ------------------------------------------------------------
# "When migrations finish, health checks pass and replicas catch up promote the node": a
# clause of a subject and a finite verb (with the particle of a phrasal verb) is one
# prerequisite, read only inside a condition so a plain list of facts requires nothing.
_VERB_CONDITIONS = frozenset(re.findall(r"\S+", """
when whenever while whilst if unless once until till provided
"""))
_PARTICLES = frozenset(re.findall(r"\S+", """
up down off out in on over back through away
"""))
_MAX_CLAUSE_SCAN = 12  # items skipped over a state or description clause of the list
_SINGULAR = frozenset({"is", "was", "remains", "stays", "becomes", "gets"})
# "after A, B and C", "before A and B": the precedence words of
# :func:`aitopsy.policy.support_lex.order_relations` open a list of prerequisites of a
# rule as a condition does. A past report ("we promoted it after A, B and C") opens none.
_TEMPORAL = lex._ORDER_BEFORE | lex._ORDER_AFTER


def _openers(sent: lex.Sentence) -> tuple[frozenset[str], frozenset[str]]:
    """The words that open a list of prerequisites in ``sent``: of finite verbs or
    actions, and of states. A temporal opener counts only in a rule, not in a report of
    past actions, where any selection of what happened stays true."""
    if scope.reported(sent):
        return _VERB_CONDITIONS, lex._STATE_CONDITIONS
    return _VERB_CONDITIONS | _TEMPORAL, lex._STATE_CONDITIONS | _TEMPORAL


def list_openers(sent: lex.Sentence) -> frozenset[str]:
    """Every word that opens a list of prerequisites in ``sent`` (see :func:`readings`)."""
    acting, stating = _openers(sent)
    return acting | stating


class _Clause(NamedTuple):
    verb: int  # index of the finite verb
    end: int  # index of its last item (the particle or the last word of the object)
    before: int  # index of the item before the subject
    subject: frozenset[str]
    axis: str  # "do:<verb>[ <particle>][ <object>]"
    command: bool  # the command follows the clause without a comma
    particle: int | None = None  # index of the particle of a phrasal verb


def _plural(word: str) -> bool:
    """``word`` carries the plural or third-person ``-s`` ("forms", "signs"; not "pass")."""
    return word.endswith("s") and not word.endswith(("ss", "us", "is"))


def _verb_at(words: Sequence[str], command: bool) -> int:
    """Position of the finite verb among the content words of a clause.

    Agreement marks it: a bare form after a plural ("managers approve payments", "health
    checks pass") or an ``-s`` form after a singular ("the board records votes"). The bare
    form after a plural is the clearer sign, unless an article or a path follows the last
    word, which then reads as the command after an ``-s`` verb ("the queue drains promote
    the node"). With neither sign the last word is the verb, or, before an article or a
    path, the word before it ("... pass promote the node", as before).
    """
    strong = weak = None
    for n in range(1, len(words)):
        before, here = _plural(words[n - 1]), _plural(words[n])
        if strong is None and before and not here:
            strong = n
        if weak is None and here and not before:
            weak = n
    if strong is not None and (weak is None or weak > strong
                               or not (command and strong == len(words) - 1)):
        return strong
    if weak is not None:
        return weak
    return len(words) - 2 if command and len(words) > 2 else len(words) - 1


def _object(items: Sequence[_Item], q: int, text: str
            ) -> tuple[list[int], bool, int] | None:
    """The object opened by the article or path at ``items[q]`` ("the tax return",
    "src/receipt.py", '"release notes"'): its indexes, whether a command follows without a
    comma ("... signs the tag promote the node") and the index of its last item (the
    words quoted inside a literal belong to it), or ``None`` when it is not a plain
    object."""
    n = len(items)
    if items[q].literal:
        words = [q]
    else:
        words = []
        k = q + 1
        if k < n and items[k].literal and _joined(text, items[q], items[k]):
            words = [k]
        # A noun after the article may share a state word's form ("stamps the permit").
        while (not words or not items[words[-1]].literal) and (
                k < n and len(words) <= _MAX_SETTING and items[k].key is not None
                and _joined(text, items[k - 1], items[k])) and not items[k].literal:
            words.append(k)
            k += 1
        if not words:
            return None
    last = words[-1]
    while last + 1 < n and items[last + 1].start < items[words[-1]].end:
        last += 1  # the words inside a quoted name
    nxt = items[last + 1] if last + 1 < n else None
    if nxt is None or not _joined(text, items[last], nxt) or (
            nxt.word in _JOINS and nxt.key is None):
        return (words, False, last) if len(words) <= _MAX_SETTING else None
    if items[words[-1]].literal:  # "signs src/receipt.py release src/order.py"
        return (words, True, last) if _command_after(items, last, text) else None
    if (nxt.literal or nxt.word in _DETERMINERS) and len(words) >= 2:
        return words[:-1], True, words[-2]  # "... signs the tag promote the node"
    return None  # a preposition, a copula, a longer phrase: not a plain object


_CLOSING = "\"'`"  # closing marks of a quoted name (curly ones are normalized by lex)


def _between(items: Sequence[_Item], a: int, b: int, text: str) -> str:
    """The punctuation between ``items[a]`` and ``items[b]``, past the closing mark of a
    quoted name read as an object ('approves "release notes", ...')."""
    return text[items[a].end:items[b].start].strip().lstrip(_CLOSING).strip()


def _clause(items: Sequence[_Item], p: int, text: str) -> _Clause | None:
    """The finite-verb clause opening at ``items[p]`` (after any repeated marker and
    article), or ``None``. A subject of up to :data:`_MAX_SETTING` words, one verb, an
    optional particle and an optional object: bare ("signs forms"), after an article ("the
    tax return") or a path or quoted name. The object is part of the requirement. When no
    comma closes the clause, the command is the content word before an article or a path
    ("... catch up promote the node", "... pass promote src/x.py")."""
    n = len(items)
    before = p - 1
    q = p
    for words in (_VERB_CONDITIONS, _DETERMINERS):
        if q < n and items[q].word in words and q + 1 < n and _joined(text, items[q],
                                                                     items[q + 1]):
            q += 1
    content: list[int] = []
    while (q < n and len(content) <= 2 * _MAX_SETTING + 1 and items[q].key is not None
           and not items[q].literal and items[q].word not in _STATE_OF
           and (not content or _joined(text, items[content[-1]], items[q]))):
        content.append(q)
        q += 1
    if len(content) < 2:
        return None
    stop = items[q] if q < n and _joined(text, items[content[-1]], items[q]) else None
    opens = stop is not None and (stop.literal or stop.word in _DETERMINERS)
    at = _verb_at([items[i].word for i in content], opens)
    verb, rest = content[at], content[at + 1:]
    if not 1 <= at <= _MAX_SETTING:
        return None
    particle: int | None = None
    command = False
    obj: list[int] = []
    end = verb
    if stop is not None and stop.word in _PARTICLES and stop.key is None:
        if rest:
            return None  # "hands keys over": not a plain phrasal verb
        particle = end = q
        after = items[q + 1] if q + 1 < n else None
        if after is not None and _joined(text, stop, after) and (
                after.literal or after.word in _DETERMINERS):
            found = _object(items, q + 1, text)  # "the porter hands over the keys"
            if found is None:
                return None
            obj, command, end = found
        else:
            command = _command_after(items, q, text, particle=True)
    elif opens:
        if rest:
            obj, command = rest[:-1], True  # the command's verb: "... pass promote the node"
            end = obj[-1] if obj else verb
        else:
            found = _object(items, q, text)
            if found is None:
                return None
            obj, command, end = found
    elif stop is not None and stop.word in _STATE_OF and q + 1 < n and (
            items[q + 1].literal or items[q + 1].word in _DETERMINERS) and _joined(
            text, stop, items[q + 1]):
        obj, command = rest, True  # "... inspectors certify boilers open the vault"
        end = obj[-1] if obj else verb
    elif stop is not None and stop.word not in _JOINS:
        return None  # a copula, a negation, a preposition: not this kind of clause
    else:
        obj = rest  # "the clerk signs forms", "the board records votes"
        end = obj[-1] if obj else verb
    if len(obj) > _MAX_SETTING:
        return None
    subject = frozenset(str(items[i].key) for i in content[:at])
    axis = f"do:{items[verb].key}" + (
        f" {items[particle].word}" if particle is not None else "") + "".join(
        f" {items[i].key}" for i in obj)
    return _Clause(verb, end, before, subject, axis, command, particle)


def _qualified_clause(items: Sequence[_Item], p: int, text: str) -> _Clause | None:
    """Read a list member with auxiliaries or a qualifier on its object.

    The basic reader expects adjacent subject, verb and object. Give it those
    words alone, then put the auxiliary and qualifier back in the action key.
    No part of the qualifier may serve as a different member of the list.
    """
    stop = min(len(items), p + _MAX_CLAUSE_SCAN)
    core: list[int] = []
    links: list[int] = []
    tail: list[int] = []
    for k in range(p, stop):
        word = items[k].word
        if word in _JOINS or (k > p and not _joined(text, items[k - 1], items[k])):
            break
        if tail or word in lex.STATE_QUALIFIERS or word == "to":
            tail.append(k)
        elif word in _AUXILIARIES or _negation(word):
            links.append(k)
        else:
            core.append(k)
    else:
        if stop < len(items):
            return None
    if not core or not (links or tail):
        return None
    clause = _clause([items[k] for k in core], 0, text)
    if not clause or clause.command or clause.end != len(core) - 1:
        return None
    verb = core[clause.verb]
    if links and (len(links) > _MAX_LINK or links[0] != verb - len(links)
                  or links[-1] != verb - 1):
        return None
    if tail and (clause.end == clause.verb or not any(items[k].key for k in tail[1:])):
        return None
    extra = "".join(f" {items[k].key or items[k].word}" for k in links + tail)
    particle = core[clause.particle] if clause.particle is not None else None
    return _Clause(verb, tail[-1] if tail else core[-1], p - 1, clause.subject,
                   clause.axis + extra, False, particle)


def _gerund_at(items: Sequence[_Item], p: int) -> bool:
    """``items[p]`` is an ``-ing`` form that may head an action ("signing", "passing")."""
    if p >= len(items):
        return False
    it = items[p]
    return (it.key is not None and not it.literal and it.word not in _STATE_OF
            and len(it.word) > 4 and it.word.endswith("ing"))


def _action(items: Sequence[_Item], p: int, text: str) -> _Clause | None:
    """An action group without a subject that opens at ``items[p]``: an ``-ing`` form and
    its object ("signing the artifact", "passing smoke tests", "notarizing src/x.py",
    "testing"), up to the next comma or 'and'. The object is part of the requirement.

    A plain noun phrase may open with an ``-ing`` word ("pending jobs finish"): the form
    reads as an action only before an article or a path, or within a list whose other
    member opens with such a form (:func:`_actions`)."""
    if not _gerund_at(items, p):
        return None
    n = len(items)
    obj: list[int] = []
    q = p + 1
    while q < n and _joined(text, items[q - 1], items[q]):
        it = items[q]
        if it.word in _JOINS and it.key is None:
            break
        if it.literal or it.key is not None:
            if len(obj) >= _MAX_SETTING or it.word in _STATE_OF:
                return None
            obj.append(q)
        elif obj or it.word not in _DETERMINERS:
            return None  # a preposition, a copula: not a plain object
        q += 1
    end = obj[-1] if obj else p
    while end + 1 < n and items[end + 1].start < items[end].end:
        end += 1  # the words inside a quoted name
    axis = f"do:{items[p].key}" + "".join(f" {items[i].key}" for i in obj)
    return _Clause(p, end, p - 1, frozenset(), axis, False)


def _actions(items: Sequence[_Item], p: int, text: str, run: Sequence[_Clause]) -> _Clause | None:
    """The action at ``items[p]`` when it is one: after an action of the same list, before
    an article or a path, or before a further member that opens with an ``-ing`` form."""
    found = _action(items, p, text)
    if found is None:
        return None
    if run and run[-1].subject == frozenset() and run[-1].axis.startswith("do:"):
        return found
    nxt = items[p + 1] if p + 1 < len(items) else None
    if nxt is not None and _joined(text, items[p], nxt) and (
            nxt.literal or nxt.word in _DETERMINERS):
        return found
    k = found.end + 1
    if k >= len(items) or _between(items, found.end, k, text) not in ("", ","):
        return None
    if items[k].word == "and":
        k += 1
    return found if _gerund_at(items, k) else None


def _segment_end(items: Sequence[_Item], p: int, text: str) -> tuple[int, bool] | None:
    """The last item of a state or description clause opening at ``items[p]`` ("the queue
    is empty") before the next comma or 'and', and whether its state may be shared by the
    words listed before it; ``None`` when it is neither. Only a singular copula ("is",
    "was") cannot be shared: "email alerts, push alarms and text notices are disabled" is
    one state of three settings, "the tests pass and the queue is empty" two clauses."""
    if p < len(items) and items[p].word in _STATE_OF:
        return None  # "..., open the vault", "..., enable the cache": the command
    link = ""
    q = p
    while q < len(items) and q - p < _MAX_CLAUSE_SCAN:
        if q > p and (items[q].word in _JOINS or not _joined(text, items[q - 1], items[q])):
            break
        if not link and (items[q].word in _COPULAS or items[q].word in _STATE_OF):
            link = items[q].word
        q += 1
    else:
        if q < len(items):
            return None
    return (q - 1, link not in _SINGULAR) if link else None


def _verb_clauses(items: Sequence[_Item], text: str,
                  markers: frozenset[str] = _VERB_CONDITIONS) -> list[_Clause]:
    """Every finite-verb or action prerequisite of a list opened by one of ``markers``.

    The list runs over commas and 'and' and may mix state clauses ("the queue is empty"),
    which are read elsewhere. A list whose last verb clause neither leads into the command
    nor ends a trailing condition ("Promote the node when A and B") is dropped: "When A,
    B and C." may state consequences. One forward pass: each item is read once per list.
    """
    out: list[_Clause] = []
    m = 0
    while m < len(items):
        if items[m].word not in markers:
            m += 1
            continue
        trailing = m > 1 and _joined(text, items[m - 1], items[m])
        run: list[_Clause] = []
        kept = 0  # clauses before the last state clause
        closed = False
        sep = prior = ""  # what led to items[p] and to the member before it
        p = m + 1
        while p < len(items):
            clause = (_actions(items, p, text, run) or _clause(items, p, text)
                      or _qualified_clause(items, p, text))
            if (clause is not None and sep == "," and prior == "and" and not clause.command
                    and clause.end + 1 >= len(items)):
                # "When A and B, the auditor approves the report.": the consequence.
                closed = True
                break
            if clause is not None:
                run.append(clause)
                end, closed = clause.end, clause.command
                if clause.command:
                    break
            else:
                found = _segment_end(items, p, text)
                if found is None:
                    closed = sep == ","  # ", promote the node": the command follows
                    break
                end, shared = found
                if shared:
                    del run[kept:]  # "email alerts, push alarms and text notices are off"
                kept, closed = len(run), True  # a state ends the list: read as before
            p = end + 1
            if p >= len(items):
                closed = closed or trailing
                break
            gap = _between(items, end, p, text)
            prior = sep
            if gap in ("", ",") and items[p].word == "and":
                sep, p = "and", p + 1
            elif gap == ",":
                sep = ","
            else:
                closed = closed or (trailing and lex._gap_breaks(text, items[end].end,
                                                                 items[p].start))
                break
        if run and closed:
            out.extend(run)
        m = max(p, m + 1)
    return out


def _listed(items: Sequence[_Item], found: Sequence[tuple[int, int, int | None]],
            text: str) -> set[int]:
    """Comma joins confirmed by a final 'and' and a separate action.

    In "When A, B and C, archive" (or "When A, B and C archive the logs") the first comma
    is a list separator. In "When A, B and C" it may introduce two consequences. In
    "Archive when A, B and C" the action precedes the condition. Each run is visited once.
    """
    joins: set[int] = set()
    start = 0
    for n in range(1, len(found)):
        state, _, before = found[n]
        last = found[n - 1][0]
        # ", when the queue is empty": a repeated marker after the list comma.
        opened = (before == last + 1 and items[before].word in lex._STATE_CONDITIONS
                  and _joined(text, items[before], items[before + 1]))
        if ((before == last or opened)
                and _between(items, last, last + 1, text) == ","):
            continue
        if n > start + 1 and _continues(items, before, last, text):
            marker = found[start][2]
            trailing = (marker is not None and marker > 1
                        and not lex._gap_breaks(text, items[marker - 1].end, items[marker].start))
            if trailing or _command_after(items, state, text) or (
                    state + 1 < len(items)
                    and _between(items, state, state + 1, text) == ","):
                joins.update(range(start + 1, n))
        start = n
    return joins


def _conditions(items: Sequence[_Item], found: Sequence[tuple[int, int, int | None]],
                text: str, markers: frozenset[str] = lex._STATE_CONDITIONS) -> set[int]:
    """Indexes into ``found`` of the readings that are one of several requirements.

    ``found`` holds ``(state index, settings read, index before the settings)``. A
    condition marker ("when", "if", "while", ...) opens a group; a further state whose
    settings follow "and" right after the group's last state joins it, each with its own
    copula or sharing one. A group of two settings or more makes each required. A plain
    list of facts opens no group, so each fact can still be cited on its own.
    """
    required: set[int] = set()
    listed = _listed(items, found, text)
    group: list[int] = []
    settings = 0
    last: int | None = None
    conditional = False

    def close() -> None:
        if conditional and settings > 1:
            required.update(group)

    for n, (state, count, before) in enumerate(found):
        if group and (n in listed or _continues(items, before, last, text)):
            group.append(n)
            settings += count
        else:
            close()
            conditional = (before is not None and before >= 0
                           and items[before].word in markers
                           and _joined(text, items[before], items[before + 1]))
            group, settings = [n], count
        last = state
    close()
    return required


@lru_cache(maxsize=4096)
def readings(sent: lex.Sentence) -> tuple[Reading, ...]:
    """Every setting state of ``sent``, in order (see the module docstring)."""
    words = {tok.text for tok in sent.tokens}
    acting, stating = _openers(sent) if words & _TEMPORAL - _VERB_CONDITIONS else (
        _VERB_CONDITIONS, lex._STATE_CONDITIONS)
    described = bool(words & _COPULAS and words & stating)
    acted = bool(words & acting)
    if not (described or acted or words & _STATE_OF.keys()):
        return ()
    # Use one vocabulary for the names on both sides. Otherwise "single worker"
    # contributes a stem in the claim and a numeric literal in its own quotation.
    normalized = lex.analyse(sent.text, evidence=True)
    items = _items(normalized)
    lists = force.numbered_lists(normalized) if len(normalized.literals) > 1 and any(
        _STATE_OF[w][0] == "allow" for w in words & _STATE_OF.keys()) else {}
    positions = {it.start: i for i, it in enumerate(items)} if lists else {}
    clauses = _verb_clauses(items, sent.text, acting) if acted else []
    particles = {c.particle for c in clauses if c.particle is not None}  # "sign off"
    taken = frozenset(i for c in clauses for i in range(c.before + 1, c.end + 1))
    # (state index, last index, settings, negated, required, before, verb axis)
    reads: list[tuple[int, int, list[frozenset[str]], bool, bool, int | None, str]] = [
        (c.verb, c.end, [c.subject], False, False, c.before, c.axis) for c in clauses]
    for idx, it in enumerate(items):
        if it.word in _STATE_OF and idx not in particles:
            found = _read(items, idx, sent.text, taken, conditional=described)
            if found is not None:
                # "Allow 5 minutes for A and 8 minutes for B" grants both amounts.
                # The count reader stops at a separate action and checks the recipient.
                if (lists and _STATE_OF[it.word][0] == "allow" and found[3] is None
                        and idx + 1 < len(items) and items[idx + 1].start in lists):
                    starts = lists[items[idx + 1].start]
                    members = [setting for start in starts for setting in
                               _ahead(items, positions[start], sent.text, member=True)]
                    found = members, found[1], found[2], found[3]
                reads.append((idx, idx, *found, ""))
        elif described:
            # "When the server is ready and the queue is empty": a description outside
            # the configured states is still a prerequisite of a joint condition.
            desc = _description(items, idx, sent.text, taken)
            if desc is not None:
                setting, negated, before = desc
                reads.append((idx, idx, setting, negated, False, before, ""))
    reads.sort(key=lambda r: r[0])
    grouped = _conditions(items, [(end, len(s), before)
                                  for _, end, s, _, _, before, _ in reads], sent.text,
                          stating)
    out: list[Reading] = []
    for n, (idx, _end, settings, negated, required, _before, verb) in enumerate(reads):
        it = items[idx]
        if verb:
            if n not in grouped:
                continue  # a lone finite verb is left to the other checks
            axis, sign = verb, True
        elif it.word in _STATE_OF:
            axis, sign = _STATE_OF[it.word]
        elif n in grouped:
            axis, sign = f"be:{it.key}", True
        else:
            continue  # a lone description is left to the condition check
        out.extend(Reading(axis, sign != negated, setting, sent.text[it.start:it.end],
                           it.start, required or n in grouped) for setting in settings)
    return tuple(out)


def missing_condition(mine: Sequence[Reading], sent: lex.Sentence) -> bool:
    """Each named prerequisite must still have a state in the restatement.

    Compare against the entire cited sentence so clipping a quotation cannot
    remove a prerequisite. Sign and ambiguity are checked by `conflict`.
    """
    needed = {(r.axis, r.setting) for r in readings(sent) if r.required}
    return bool(needed and not needed <= {(r.axis, r.setting) for r in mine})


def within(found: Sequence[Reading], lo: int, hi: int | None) -> list[Reading]:
    """The readings whose state word lies inside ``[lo, hi)``."""
    return [r for r in found if r.start >= lo and (hi is None or r.start < hi)]


def conflict(mine: Sequence[Reading], cited: Sequence[Reading],
             fallback: Sequence[Reading] = ()) -> tuple[str, str] | None:
    """``(claimed word, cited word)`` of a claimed state the cited states contradict.

    Look for the full name first. Where a description is shorter, one phrase must
    contain the other and the alternatives must agree. Sharing "alerts" cannot turn
    the state of "text alerts" into evidence for "email alerts". Compare with the
    best-aligned cited sentences, or with every relevant one (``fallback``) when those name
    no state on its axis. A claim on an axis the cited text never states is left to the
    other checks.
    """
    for claim in mine:
        theirs = [r for r in cited if r.axis == claim.axis] or [
            r for r in fallback if r.axis == claim.axis]
        if not theirs:
            continue
        exact = [r for r in theirs if r.setting == claim.setting]
        if exact:
            if any(r.positive == claim.positive for r in exact):
                continue
            return claim.word, exact[0].word
        same = [r for r in theirs if r.setting < claim.setting or claim.setting < r.setting
                or r.setting <= _PRONOUNS or claim.setting <= _PRONOUNS]
        if same and all(r.positive == claim.positive for r in same):
            continue
        return claim.word, (same or theirs)[0].word
    return None


__all__ = ["Reading", "conflict", "list_openers", "readings", "within"]
