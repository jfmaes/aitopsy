"""Does a generated statement say what its cited evidence says?

A citation authenticates bytes; it does not prove that a paraphrase kept the value,
the unit, the sign, the polarity or the outcome of what was quoted. This module is the
one deterministic support check shared by Map validation, Fold proposals, compilation,
memory-map rollups, re-enveloping and delivery review. It is deliberately separate from
:func:`aitopsy.policy.identity.safe_synthesis`, which only guards hosts and biography.

For every sentence ("unit") of a statement the check requires:

* every hard literal (signed number, canonical quantity, rate denominator, clock time,
  version, comparison operator, flag, case-sensitive path, URL, host, ISO date, document
  id, assigned boolean or word, double-quoted string) to occur inside the *cited* text of
  some evidence item, with the same comparator and negation status; a bare number never
  stands for a value with a unit;
* each value to stay bound to its own subject when the evidence holds several values
  (a swapped value is not supported because both values appear), and no contrasting
  qualifier swap (``read`` -> ``write``) on the cited subject;
* relevant evidence: shared content beyond a lone filename, at a minimum coverage;
* the polarity of the best-aligned evidence sentence: a quote carved out of
  ``"Do NOT set X"`` or ``"Should we set X?"`` never supports ``"Set X"``; a value or
  word moved from the object of a negated verb to the subject of its negated passive
  keeps its negation ("We no longer support TLS 1.0" -> "TLS 1.0 is no longer
  supported");
* the history of a negated action, clause by clause and in any voice or word order: a
  discontinued action ("no longer", "not ... anymore", "any longer", "never again") is
  not one that never happened ("never", "not ever", "n't ever"), nor the reverse: "We no
  longer use SHA-1" never supports "SHA-1 was never used" (``subject``), while "no longer
  than 30 minutes" compares and a clause the statement does not restate is not compared;
* a leading ``[...]`` is content: a statement's bracket must head the cited sentence it
  restates, in the same words ("[All tests passed] X" needs a sentence that opens that
  way, not one that only says X), and an assertion the cited sentence opens with
  ("[Deprecated] X") is not left out, while a reference label ("[Errno 111]", "[INFO]")
  may be. Only a renderer strips the tag it wrote itself
  (:mod:`aitopsy.policy.support_tags`);
* code identifiers in their exact case, and no identifier or proper name substituted for
  one the cited text holds (``cache_reset`` -> ``cache_restore``, Linux -> Windows); a
  named platform must be cited; a cited word whose case is part of its identity keeps it
  (``SyncLedger`` is not "syncledger", ``AuthHeader`` not "Authheader");
* the subject, action, setting and scope of the cited sentence: no cited word replaced in
  place, between the same neighbours, by one no cited sentence uses (which group, region,
  account, environment, material, actor or recipient: "the western datacenter" -> "the
  eastern datacenter", "student subscribers" -> "corporate subscribers", "importes netos"
  -> "importes brutos", "reviewed by one editor" -> "reviewed by one manager"); no verb
  exchanged for one naming another action ("drops the entries" -> "renames the entries"),
  also a generic one in a complete clause ("deletes the records" -> "uses the records",
  "checks the report" -> "runs the report"), and no undirected copy or retrieval restated
  as an upload or a download unless both sentences state its route; no modifier inserted
  before a cited noun ("accepts orders" -> "accepts wholesale orders"); no cited place or
  group widened to all of them ("in Spain" -> "in all countries"), and no deployment
  stage, environment, region, jurisdiction or day replaced or widened ("in staging" ->
  "on development", "in staging" -> "in staging and production") (``subject``); no named
  place, platform or group dropped from the clause ("for customers in Portugal" -> "for
  customers"), and no stage, environment, region, jurisdiction or day dropped or inverted
  ("in staging", "in the EEA", "on weekdays" dropped; "in the EU" -> "outside the EU")
  (``condition``) (:func:`aitopsy.policy.support_slots.scope_change`); no actor and recipient
  traded ("the importer notifies the exporter" -> "the exporter notifies the importer",
  "the vendor manager notifies the account officer" -> "the account officer notifies the
  vendor manager", ``role``); and no negation or polar particle flipped in place
  ("without" -> "with", "sin" -> "con", "turn off" -> "turn on"). The alignment is
  positional, so it reads
  every language alike, apart from the English action classes that let "handles" become
  "supports" or "stores" become "saves" (:mod:`aitopsy.policy.support_slots`);
* word order where it carries meaning: source and target ("from A to B"), precedence
  ("A before B", also "A once B": "once payroll has closed" never becomes "before
  payroll has closed") and the direction words of the cited text ("before" never becomes
  "after"); a named day, time, date or calendar boundary keeps the order its cited
  sentence gives it, wherever the phrase stands: "by Friday" (a deadline) is not "after
  Friday", "before Friday", "starting Friday", "until Friday", "on Friday" or a bare
  "Friday", nor the reverse, while "by noon on Friday" may become "by Friday noon"
  ("reviewed by the finance team" and "the Friday courier" name no deadline,
  :mod:`aitopsy.policy.support_time`); and a whole time limit of the clause the statement
  restates (such a phrase, or a window such as "within 10 business days") is neither left
  out nor invented: "Send the report by Friday" is not "Send the report", "Send the report"
  is not "Send the report on Friday", and a time the citation gives another clause or
  sentence is not lent to this one, while a sibling clause may be restated without its own
  deadline and the date of a past event may be left out of a past account (``condition``);
  how often the action repeats is kept the same way ("every month", "weekly", "twice a
  week", "on Fridays", :func:`aitopsy.policy.support_time.recurrences`): "Send the report
  every month" is not "Send the report" nor the reverse, "on Fridays" is not "on Friday",
  "every other day" is not "every day" and "twice a week" is not "weekly", while "monthly"
  restates "every month", and a label ("the weekly report"), a path, a data rate ("500 MB
  per month") or a duration ("for a month") is no schedule (``condition``);
* the count of a recurrence ("twice a week" is not "once a week", "twice daily" not "once
  daily"; a count word is read only where it counts a rate,
  :func:`aitopsy.policy.quantities.frequencies`, so a temporal "once" or an article "a"
  is no count) (``literal``), and the comparison of a time window: a value the cited text
  bounds ("within 10 days of the monthly close") is not restated as a delay, a duration,
  a point or a period ("after 10 days", "for 10 days", "in 10 days", "every 10 days")
  (``operator``);
* an exception or restriction ("unless", "only if", "until", "apart from") on the cited
  clause is kept and never inverted; "when" and "while" limit a rule or a generic
  statement the same way, unless they only date a past event ("the build failed when I
  pushed the tag"); a condition the statement adds must be cited;
* a limitation of the cited clause is kept wherever the statement restates that clause
  and never replaced by its opposite: "only" (also sentence-initial "Only enable" and a
  trailing "... in staging only") is not dropped or turned into "always", "sometimes" or
  "partially" not into "always" or "fully", "temporarily" or "for now" not into
  "permanently" or "from now on". Limitations are read from the whole sentence the quote
  was cut from, so a clipped quote cannot shed them (:mod:`aitopsy.policy.support_scope`).
  Nor does a statement add an exclusive, partial, temporary or permanent qualifier the
  cited clause lacks: a fact is not a qualified summary of it. Qualifiers, conditions and
  negation are also read in their common French, Spanish, Portuguese, German and Italian
  forms ("seulement", "sauf", "ne ... pas", "exceto", "nur", "außer", "senza");
* an exact single-quoted or inline-code value is kept: a different quoted value fails as
  a literal, and so does an unquoted word put in the cited value's place;
* a reported observation ("we observed a 45 second delay") never becomes a requirement
  or an instruction, a requirement or expectation never becomes an observation, and a
  description ("the generator reads the settings") never becomes an obligation ("the
  generator requires the settings") (``modality``);
* no hedge, draft, question or withdrawn sentence (one the next sentence retracts, or one
  its own sentence frames as a mistake: "It is a mistake to say: X", "X, which is
  outdated", strikethrough) presented as fact; no result (passed, fixed, migrated,
  deployed) or workflow state (approved, skipped, pending) asserted unless an asserted
  evidence sentence reports that same kind of result or state; a failure report
  contradicting a success claim is a conflict;
* each claimed outcome stays with its own subject: when one cited sentence reports
  several outcomes ("the parser checks passed, but the exporter checks failed"), the
  outcome claimed for a subject must be the one reported for that subject, not one that
  is expected, planned or only reported as someone else's words;
* a request, rule, question or condition keeps the outcome words it is about: "Use 3
  failing tests" never supports "Use 3 passing tests", and "If the build fails, roll
  back" never supports "If the build passes, roll back" (``outcome_conflict``). Such a
  sentence still reports no result (see above);
* choices, strength, quantifiers and position keep their class where they bind the same
  words (:mod:`aitopsy.policy.support_force`): "run A or B" is not "run A and B" ("ou"
  is not "e", "both ... and" not "either ... or"), "should check" is not "must check" and
  "may cache" not "must cache" (``modality``), "most" or "one receipt" is not "all"
  (``condition``), "the first stage" is not "the last stage" even where the evidence
  says "last" about something else (``direction``). An alternative, a member of a
  condition, an exclusive list or a negated conjunction is not left out or added while
  the clause is restated, "some", "most", "many" or "one" is not left out, and no
  proportion ("most", "many") or single item the evidence never states is added
  (``condition``); a rule or permission is not restated as a plain description
  (``modality``). A member of a plain conjunction may be left out ("accepts legacy
  reports and saves the originals" supports "accepts legacy reports"), and a clause the
  statement does not restate is not compared.

Values compare exactly (:mod:`aitopsy.policy.quantities`): ``30 s`` is ``30000 ms`` and
``a year`` is twelve months, but ``8589934593 bytes`` is not ``8 GiB``, ``30 h`` is not
``30 s`` and "the third stage" is not "the first stage".

A pass means that no recognised surface defect was found, not that the statement is
semantically identical to its evidence: synonyms, implied subjects, double negation
("never X unless Y" as "X only if Y"), anaphora and multi-step reasoning are outside what
a lexical check can prove, and such paraphrases may be rejected. Callers prefer a
verbatim excerpt or an explicit rejection reason over invented prose. Every check works
on bounded windows (the cited sentences, one following sentence) so long turns and large
evidence bundles cost linear time.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

from aitopsy.policy import support_abbreviations as abbreviations
from aitopsy.policy import support_assignments as assignments
from aitopsy.policy import support_explanations as explanations
from aitopsy.policy import support_fields as field_pairs
from aitopsy.policy import support_force as force
from aitopsy.policy import support_intent as intent
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as predicates
from aitopsy.policy import support_rates as rates
from aitopsy.policy import support_respectively as respectively
from aitopsy.policy import support_scope as scope
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_states as settings
from aitopsy.policy import support_tags as tags
from aitopsy.policy import support_time as timing

REASONS = (
    "empty_evidence", "unrelated", "literal", "operator", "value_binding", "subject",
    "polarity", "question", "hedged", "outcome", "outcome_conflict", "identifier", "name",
    "role", "direction", "condition", "state", "retracted", "modality",
)
CLAIM_COVERAGE = 0.3
SUMMARY_COVERAGE = 0.34
_WINDOW_MAX = 700
_LABEL_RE = re.compile(r"(?i)^\s*(?:rationale|reason|why|note|because|context)\s*:\s*")
_BULLET_RE = tags.BULLET_RE
_BREAK_RE = re.compile(r"[,;:!?]|\.(?:\s|$)")
_CONJUNCTIONS = frozenset({"and", "or", "but", "while", "whereas", "then", "versus", "vs",
                           "nor", "plus"})
# A statement that itself reports a denial ("Setting 30s was wrong") may cite the denied
# text; read on the literal-masked words, so "debug=false" denies nothing.
_DENY_WORDS = frozenset(re.findall(r"\S+", """
wrong wrongly incorrect incorrectly false falsely untrue mistake mistakes mistaken mistakenly
myth myths misconception misconceptions outdated obsolete invalid bogus misleading inaccurate
retracted withdrawn deprecated hallucinated erroneous
"""))
_DENY_PHRASE = re.compile(r"(?i)\b(?:not (?:true|correct|right|accurate|valid)|made up)\b")
_FOLLOW_CHARS = 400


@dataclass(frozen=True, slots=True)
class Evidence:
    """One cited piece of evidence.

    ``text`` is the cited excerpt: the only source of hard literals. ``context`` is the
    complete turn it was cut from (with ``offset`` locating ``text`` inside it); it
    decides clause polarity and mood, never a value. A ``paraphrase`` is an earlier,
    already validated claim (Fold input): it counts for relevance and polarity only.
    ``contested`` marks a turn the user's very next typed reply denies (see
    :func:`reply_contests`): like a sentence its own turn retracts, it asserts nothing.
    """

    text: str
    context: str | None = None
    offset: int | None = None
    author: str | None = None
    paraphrase: bool = False
    contested: bool = False


@dataclass(frozen=True, slots=True)
class SupportVerdict:
    supported: bool
    reason: str | None = None
    unit: str = ""
    detail: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.supported

    def describe(self) -> str:
        if self.supported:
            return "supported"
        extra = f" {', '.join(self.detail)}" if self.detail else ""
        return f"{self.reason}{extra}"


SUPPORTED = SupportVerdict(True)


def _fail(reason: str, unit: str = "", detail: Iterable[str] = ()) -> SupportVerdict:
    return SupportVerdict(False, reason, unit[:160], tuple(d[:60] for d in detail)[:4])


@dataclass(frozen=True, slots=True)
class _Cand:
    sentence: lex.Sentence
    lo: int  # cited range inside ``sentence.text`` (normalized offsets)
    hi: int
    paraphrase: bool
    item: int
    retracted: bool = False  # the next sentence of its turn withdraws it
    prefix: str = ""  # flat leading ``[...]`` of the sentence (:mod:`support_tags`)

    def cited_tokens(self) -> tuple[lex.Token, ...]:
        if self.paraphrase:
            return self.sentence.tokens
        return tuple(t for t in self.sentence.tokens if t.start >= self.lo and t.end <= self.hi)


def _locate(item: Evidence) -> tuple[str, int]:
    text, ctx, off = item.text, item.context, item.offset
    if ctx:
        if off is None or ctx[off:off + len(text)] != text:
            found = ctx.find(text)
            off = found if found >= 0 else None
        if off is not None:
            return ctx, off
    return text, 0


def _following(ctx: str, hi: int) -> str:
    """The sentence right after ``ctx[:hi]`` in the same paragraph (bounded lookahead)."""
    tail = ctx[hi:hi + _FOLLOW_CHARS]
    if not tail.strip() or re.match(r"[ \t]*\n[ \t]*\n", tail):
        return ""
    bounds = lex.sentence_bounds(tail)
    return tail[bounds[0][0]:bounds[0][1]] if bounds else ""


def _preceding(ctx: str, lo: int) -> str:
    """The sentence right before ``ctx[lo:]`` in the same paragraph (bounded lookbehind)."""
    head = ctx[max(0, lo - _FOLLOW_CHARS):lo]
    if not head.strip() or re.search(r"\n[ \t]*\n[ \t]*$", head):
        return ""
    bounds = lex.sentence_bounds(head)
    return head[bounds[-1][0]:bounds[-1][1]] if bounds else ""


def _candidates(items: Sequence[Evidence]) -> list[_Cand]:
    out: list[_Cand] = []
    for idx, item in enumerate(items):
        ctx, off = _locate(item)
        end = off + len(item.text)
        lo, hi = lex.enclosing_bounds(ctx, off, end)
        if hi - lo > _WINDOW_MAX:
            lo = max(lo, off - 200)
            hi = min(hi, max(end + 200, lo + 1))
        bounds = [(lo + a, lo + b) for a, b in lex.sentence_bounds(ctx[lo:hi])]
        after = "" if item.paraphrase else _following(ctx, hi)
        prior = "" if item.paraphrase else _preceding(ctx, lo)
        for k, (s_lo, s_hi) in enumerate(bounds):
            raw = ctx[s_lo:s_hi]
            c_lo = min(max(off - s_lo, 0), len(raw))
            c_hi = min(max(end - s_lo, 0), len(raw))
            analysed = lex.analyse(raw, evidence=True)
            n_lo = len(lex.normalize(raw[:c_lo]))
            n_hi = len(lex.normalize(raw[:c_hi]))
            nxt = ctx[bounds[k + 1][0]:bounds[k + 1][1]] if k + 1 < len(bounds) else after
            before = ctx[bounds[k - 1][0]:bounds[k - 1][1]] if k else prior
            # Withdrawn by the next sentence ("That rule was wrong.") or introduced by the
            # previous one as a mistake ("It is wrong to write the following:").
            retracted = not item.paraphrase and (
                item.contested or (bool(nxt) and lex.retracts(nxt))
                or (bool(before) and scope.introduces_denial(before)))
            out.append(_Cand(analysed, n_lo, n_hi, item.paraphrase, idx, retracted,
                             _sentence_prefix(ctx, s_lo, s_hi)))
    return out


_BULLET_AT = re.compile(r"[ \t]*(?:[-*\u2022]|\d{1,3}[.)])[ \t]+")
_PREFIX_REACH = 700  # a line's leading brackets are read only near the line start


def _prefix_at(text: str, pos: int) -> tuple[list[str], int]:
    bullet = _BULLET_AT.match(text, pos)
    return tags.split_prefixes(text, bullet.end() if bullet else pos)


def _sentence_prefix(ctx: str, s_lo: int, s_hi: int) -> str:
    """Flat leading ``[...]`` of the evidence sentence ``ctx[s_lo:s_hi]``.

    Also when a sentence break inside the bracket ("[Approved by the owner.] The ...")
    split the bracket from the sentence it heads.
    """
    found, _end = _prefix_at(ctx, s_lo)
    if found:
        return tags.flat(found)
    line = ctx.rfind("\n", 0, s_lo) + 1
    if s_lo - line > _PREFIX_REACH:
        return ""
    found, end = _prefix_at(ctx, line)
    return tags.flat(found) if found and s_lo < end < s_hi else ""


def _units(statement: str) -> list[str]:
    """Sentences of ``statement``; a leading ``[...]`` stays with the sentence it heads."""
    units: list[str] = []
    for raw_line in (statement or "").splitlines():
        line = _BULLET_RE.sub("", raw_line)
        line = _LABEL_RE.sub("", line).strip()
        found, end = tags.split_prefixes(line)
        rest = line[end:]
        if not line:
            continue
        got = [rest[a:b] for a, b in lex.sentence_bounds(rest)]
        if found:
            head = " ".join(found)
            got = [f"{head} {got[0]}" if got else head, *got[1:]]
        units.extend(got)
    return units


def statement_units(statement: str) -> list[str]:
    """Sentences of ``statement`` with bullets, labels and a memory map's own tag removed.

    Only the exact renderer tag (``- [resolved/bugfix] ...``) is removed; any other
    leading ``[...]`` is content and stays with the sentence it heads. The support check
    itself never removes a tag: a caller strips the tag it rendered first.
    """
    out: list[str] = []
    for raw_line in (statement or "").splitlines():
        tagged = tags.split_episode_tag(raw_line)
        out.extend(_units(tagged[1] if tagged else raw_line))
    return out


@lru_cache(maxsize=2048)
def _value_starts(sent: lex.Sentence) -> tuple[int, ...]:
    """Offsets of the values that stop a subject search, in reading order."""
    return tuple(lit.start for lit in sent.literals if lit.kind in lex.VALUE_KINDS)


def _subject(sent: lex.Sentence, lit: lex.Literal) -> set[str]:
    """Content stems bound to a value: its own segment of the clause.

    Up to three content words before the value and two after it, never across clause
    punctuation, a conjunction ("30s for reads and 60s for writes") or another value.
    """
    toks = sent.tokens
    text = sent.text
    starts = _token_starts(sent)
    stops = _value_starts(sent)

    # "The job scheduled at 09:00 | failed at 11:00". Looking past the first
    # clock into the main clause would assign "failed" to both times. Keep the
    # literal check within the same event as the time reader.
    lo, hi = 0, len(text)
    if lit.kind == "time" and any(o.kind == "time" and o is not lit for o in sent.literals):
        edges, _ = timing._clause_edges(sent)
        edge = bisect_left(edges, lit.end)
        lo, hi = edges[edge - 1], edges[edge]

    def blocked(a: int, b: int) -> bool:
        # The gap ends at or before lit.start, or begins at or after lit.end.
        # Its half-open interval never includes this value's own start.
        i = bisect_left(stops, a)
        return bool(_BREAK_RE.search(text[a:b])) or (i < len(stops) and stops[i] < b)

    out: list[str] = []
    pos = lit.start
    for k in range(bisect_left(starts, lit.start) - 1, -1, -1):
        tok = toks[k]
        if tok.end > lit.start:
            continue
        if tok.start < lo or blocked(tok.end, pos) or tok.text in _CONJUNCTIONS:
            break
        if tok.content:
            out.append(tok.stem)
            if len(out) == 3:
                break
        pos = tok.start
    after: list[str] = []
    pos = lit.end
    for k in range(bisect_left(starts, lit.end), len(toks)):
        tok = toks[k]
        if tok.end > hi or blocked(pos, tok.start) or tok.text in _CONJUNCTIONS:
            break
        if tok.content:
            after.append(tok.stem)
            if len(after) == 2:
                break
        pos = tok.end
    return set(out) | set(after)


_RESTARTS = frozenset({"and", "but", "or", "then", "yet"})
_RESTART_SKIP = frozenset({"then", "also", "later", "instead", "finally"})
_HELD_REACH = 6  # words read back from a value to the join that left its subject out
_HELD_SUBJECT = 4  # content words of the opening subject a later clause shares


@lru_cache(maxsize=4096)
def _opening_subject(sent: lex.Sentence) -> tuple[int, frozenset[str]]:
    """Token index of the first past verb of ``sent`` and the content stems of the clause
    before it ("The customer | asked ..."); ``(-1, ∅)`` when no such verb or a pronoun
    opens it. Read once per sentence, left to right, a few words deep."""
    toks, text = sent.tokens, sent.text
    lo = 0
    for k, tok in enumerate(toks[:_HELD_REACH + _HELD_SUBJECT]):
        if k and _BREAK_RE.search(text[toks[k - 1].end:tok.start]):
            lo = k  # "In src/x.py, the worker ...": the subject starts after the comma
        if tok.text in _CONJUNCTIONS:
            break
        if intent._inflected(tok):
            words = toks[lo:k]
            if not words or any(t.text in intent._PRONOUNS for t in words):
                break
            stems = [t.stem for t in words if t.content]
            return (k, frozenset(stems)) if 0 < len(stems) <= _HELD_SUBJECT else (-1,
                                                                                 frozenset())
    return -1, frozenset()


def _held_subject(sent: lex.Sentence, lit: lex.Literal) -> frozenset[str]:
    """The opening subject a later clause shares by leaving its own out.

    "The customer asked to return the first order but returned the second order": the
    second order's clause restarts at "but" with a past verb and no subject of its own, so
    its subject is the customer's, as a pronoun would be. Bounded: a join a few words
    before the value, within its clause, right before the verb (past "then" or "also").
    Empty for anything else, so a clause with its own subject keeps only its own words.
    """
    toks, text = sent.tokens, sent.text
    verb, stems = _opening_subject(sent)
    if verb < 0:
        return frozenset()
    before = [k for k, t in enumerate(toks) if t.end <= lit.start][-_HELD_REACH:]
    pos = lit.start
    for k in reversed(before):
        tok = toks[k]
        if _BREAK_RE.search(text[tok.end:pos]) or k <= verb:
            return frozenset()
        if tok.text in _RESTARTS:
            nxt = k + 1
            while nxt < len(toks) and toks[nxt].text in _RESTART_SKIP:
                nxt += 1
            return stems if nxt < len(toks) and intent._inflected(toks[nxt]) else frozenset()
        pos = tok.start
    return frozenset()


def _same_class(a: lex.Literal, b: lex.Literal) -> bool:
    return a.kind == b.kind and (a.kind != "quantity" or a.dim == b.dim)


def _decision_path(unit: lex.Sentence, lit: lex.Literal, cand: _Cand,
                   cands: Sequence[_Cand], shared: set[str]) -> bool:
    """A discussion can name the file of the decision immediately after it.

    The decision itself must be quoted in full and repeated unchanged.
    Only the common file can carry over, from the same actor discussing
    the same object in the same excerpt.
    """
    earlier = cand.sentence
    if (lit.kind != "path" or len(earlier.literals) != 1 or len(unit.literals) != 1
            or not shared or cand.retracted or cand.lo or cand.hi != len(earlier.text)
            or not earlier.tokens or not unit.tokens
            or unit.tokens[0].text != earlier.tokens[0].text
            or not any(a.cls == "discussion" for a in intent.framed(earlier))):
        return False
    before = unit.text[:lit.start].rstrip()
    if not before.endswith(" in") or unit.text[lit.end:].strip(". "):
        return False
    for prev, decision in pairwise(cands):
        if prev is not cand or decision.item != cand.item:
            continue
        sent = decision.sentence
        return (not decision.paraphrase and not decision.retracted
                and not decision.lo and decision.hi == len(sent.text)
                and not (sent.literals or sent.question or sent.hedged or sent.conditional)
                and not any(sent.negated) and before[:-3] == sent.text.rstrip(". ")
                and any(slots._CHOOSING.intersection(slots.forms(t)) for t in sent.tokens))
    return False


def _binding(unit: lex.Sentence, lit: lex.Literal, hits: list[tuple[_Cand, int]],
             cands: Sequence[_Cand]) -> str | None:
    """``None`` when the value keeps its own subject, else ``subject``/``value_binding``.

    Every cited value of the same class counts, across all evidence items, so pooling
    two spans cannot launder a swapped value ("read 30s" + "connect 5s" never supports
    "read 5s"). A cited value whose clause left its subject out after a join also has the
    opening subject (:func:`_held_subject`), so a subject both clauses share tells neither
    value apart.
    """
    claim_subject = _subject(unit, lit)
    if not claim_subject:
        return None
    others: list[set[str]] = []
    if lit.kind in lex.VALUE_KINDS:
        for cand in cands:
            if cand.paraphrase:
                continue
            for e_lit in cand.sentence.literals:
                if (cand.lo <= e_lit.start and e_lit.end <= cand.hi and _same_class(lit, e_lit)
                        and not lex.literal_matches(lit, e_lit)):
                    others.append(_subject(cand.sentence, e_lit)
                                  | _held_subject(cand.sentence, e_lit))
    theirs = set().union(*others) if others else set()
    swapped = False
    for cand, j in hits:
        e_lit = cand.sentence.literals[j]
        e_subject = _subject(cand.sentence, e_lit) | _held_subject(cand.sentence, e_lit)
        # A value closing joined actions belongs to each of them: the statement may keep
        # an earlier one whole ("Lock the front door and unlock the garage in src/x.py").
        if lex.contrasted(claim_subject, e_subject):
            if _decision_path(unit, lit, cand, cands, claim_subject & e_subject):
                return None
            if not any(claim_subject <= stems
                       for stems in predicates.shared_value(cand.sentence, e_lit)):
                continue
        if theirs and e_subject and not claim_subject & (e_subject - theirs) and (
                claim_subject & (theirs - e_subject)):
            # The verb belongs to every numbered object. An explicit matching
            # destination (including a file) is stronger than its word position.
            if lit.kind in {"number", "ordinal"} and e_lit.start in force.assigned_numbers(
                    unit, cand.sentence).get(lit.start, ()):
                return None
            swapped = True
            continue
        return None
    return "value_binding" if swapped else "subject"


_CLAUSE_RE = re.compile(r"[,;:]\s|\s(?:and|but|or|while|whereas|then|plus)\s", re.I)


def _scattered(unit: lex.Sentence, literals: Sequence[tuple[int, lex.Literal]],
               lit_hits: Mapping[int, list[tuple[_Cand, int]]]) -> lex.Literal | None:
    """A clause whose values no single evidence item states together, else ``None``.

    Pooled evidence may support separate clauses ("30s for reads, 5s for connects"), but
    one clause may not take its worker number from one span and its retry count from
    another. Paths and hosts are anchors, not values, and may come from any item.
    """
    cuts = [0, *(m.start() for m in _CLAUSE_RE.finditer(unit.text)), len(unit.text) + 1]
    for lo, hi in pairwise(cuts):
        common: set[int] | None = None
        last = None
        for idx, lit in literals:
            if lit.kind not in lex.VALUE_KINDS or not lo <= lit.start < hi:
                continue
            items = {cand.item for cand, _j in lit_hits.get(idx, ())}
            common = items if common is None else common & items
            last = lit
        if common is not None and not common and last is not None:
            return last
    return None


def _polarity_ok(unit: lex.Sentence, cand: _Cand,
                 lit_hits: dict[int, list[tuple[_Cand, int]]]) -> bool:
    claim = unit.content()
    evidence = cand.sentence.content()
    agree = disagree = 0
    for st, neg in claim.items():
        if st in evidence:
            if evidence[st] == neg:
                agree += 1
            elif not _moved_word(unit, cand.sentence, st):  # a passive subject moved
                disagree += 1
    for idx, neg in enumerate(unit.literal_negated):
        mine = [j for c, j in lit_hits.get(idx, ()) if c is cand]
        states = {cand.sentence.literal_negated[j] for j in mine}
        if states:
            if neg not in states:
                lit = unit.literals[idx]
                if any(_moved_subject(unit, lit, cand.sentence, cand.sentence.literals[j])
                       for j in mine):
                    agree += 2  # the same negated action, its value moved to the subject
                elif not any(_moved_adjunct(unit, lit, cand.sentence,
                                            cand.sentence.literals[j]) for j in mine):
                    disagree += 2
            elif neg:
                agree += 2  # a value outside every negation says nothing about the clause
    return not (disagree and disagree >= agree)


def _moved_adjunct(unit: lex.Sentence, lit: lex.Literal, sent: lex.Sentence,
                   e_lit: lex.Literal) -> bool:
    """A place, time or duration phrase moved across a negation it never belonged to.

    "Temporarily disable retries in src/x.py" and "In src/x.py temporarily disable
    retries" negate the same words; only the position of "in src/x.py" differs. Both
    values must sit in such a phrase and the content words of their negation segments
    must agree, so "Disable caching in A; enable caching in B" never supports "Enable
    caching in A".
    """
    if not (lex.adjunct(unit, lit) and lex.adjunct(sent, e_lit)):
        return False
    mine = lex.segment_polarity(unit, lit.start)
    theirs = lex.segment_polarity(sent, e_lit.start)
    shared = mine.keys() & theirs.keys()
    return bool(shared) and all(mine[k] == theirs[k] for k in shared)


_BE = frozenset({"is", "are", "was", "were", "be", "been", "being", "am", "isn't", "aren't",
                 "wasn't", "weren't", "isnt", "arent", "wasnt", "werent"})
_PASSIVE_AUX = _BE | frozenset(re.findall(r"\S+", """
has have had will would shall should can could may might must hasn't haven't hadn't
won't wouldn't shouldn't can't cannot couldn't hasnt havent hadnt wont cant
"""))
_PASSIVE_NEG = frozenset({"not", "never", "no", "longer", "ever", "even", "cannot", "isnt",
                          "arent", "wasnt", "werent", "hasnt", "havent", "hadnt", "wont",
                          "cant"})
# Words after "is not" that start a noun phrase or a clause, not a participle.
_NOT_PARTICIPLE = frozenset(re.findall(r"\S+", """
a an the this that these those my our your their its his her any some all every each one
only just also yet still always there here so as to in on at for by with from of about
"""))
_SUBJECT_REACH = 3  # words between a moved subject and its verb ("1.0 of TLS is ...")


@lru_cache(maxsize=4096)
def _token_starts(sent: lex.Sentence) -> tuple[int, ...]:
    return tuple(t.start for t in sent.tokens)


def _participle(token: lex.Token) -> frozenset[str]:
    """Include the irregular base ("kept" to "keep") as well as regular endings."""
    word = token.text
    out = set(slots.forms(token))
    if word.endswith("ed"):
        out |= {lex.stem(word[:-1]), lex.stem(word[:-2])}
    return frozenset(out)


def _negated_passive(sent: lex.Sentence, first: int, pos: int) -> frozenset[str] | None:
    """The participle's stems when the words from token ``first`` on make a negated
    passive.

    "TLS 1.0 is no longer supported", "Port 8080 has not been forwarded", "the legacy
    ledger was never used": up to a few subject words, then a verb group of "be" with a
    negation in the same clause, then the participle. ``None`` for anything else, so "1.0
    is supported" or "1.0 is not a default" is never read as one. ``pos`` is where the
    subject word or value ends.
    """
    text, toks = sent.text, sent.tokens
    lead, be, neg, group = 0, False, False, False
    for i in range(first, min(len(toks), first + _SUBJECT_REACH + 6)):
        tok = toks[i]
        if _BREAK_RE.search(text[pos:tok.start]) or tok.text in _CONJUNCTIONS:
            return None
        pos = tok.end
        word = tok.text
        if word in _PASSIVE_AUX or (group and (word in _PASSIVE_NEG or word.endswith("n't"))):
            group = True
            be = be or word in _BE
            neg = neg or word in _PASSIVE_NEG or word.endswith("n't")
            continue
        if group:
            verb = word[:1].isalpha() and word not in _NOT_PARTICIPLE and sent.negated[i]
            return _participle(tok) if be and neg and verb else None
        lead += 1
        if lead > _SUBJECT_REACH:
            return None
    return None


def _negated_object(sent: lex.Sentence, last: int, pos: int, verb: frozenset[str]) -> bool:
    """The words up to token ``last`` end in a negated verb of a stem in ``verb``.

    "no longer support TLS 1.0", "never uses the legacy ledger"; ``pos`` is where the
    object word or value starts.
    """
    text, toks = sent.text, sent.tokens
    for i in range(last, max(-1, last - _SUBJECT_REACH - 1), -1):
        tok = toks[i]
        if _BREAK_RE.search(text[tok.end:pos]) or tok.text in _CONJUNCTIONS:
            return False
        if lex.stem(tok.text) in verb:
            return sent.negated[i]
        pos = tok.start
    return False


def _moved_span(a: lex.Sentence, a_span: tuple[int, int], b: lex.Sentence,
                b_span: tuple[int, int]) -> bool:
    for x, (_x_lo, x_hi), y, (y_lo, _y_hi) in ((a, a_span, b, b_span), (b, b_span, a, a_span)):
        verb = _negated_passive(x, bisect_left(_token_starts(x), x_hi), x_hi)
        if verb is not None and _negated_object(y, bisect_left(_token_starts(y), y_lo) - 1,
                                                y_lo, verb):
            return True
    return False


def _heads_negated_passive(sent: lex.Sentence, lit: lex.Literal) -> bool:
    """``lit`` is the subject of a negated passive ("TLS 1.0 is no longer supported")."""
    return _negated_passive(sent, bisect_left(_token_starts(sent), lit.end), lit.end) is not None


def _moved_subject(unit: lex.Sentence, lit: lex.Literal, sent: lex.Sentence,
                   e_lit: lex.Literal) -> bool:
    """A value moved from the object of a negated verb to the subject of its passive.

    "We no longer support TLS 1.0" and "TLS 1.0 is no longer supported" negate the same
    action on the same value: only the subject of the passive sits before its negation.
    Holds in both directions, for the same verb only (a participle of the cited verb),
    and only while the negated side keeps its negation, so "TLS 1.0 is supported" never
    restates "We no longer support TLS 1.0".
    """
    return _moved_span(unit, (lit.start, lit.end), sent, (e_lit.start, e_lit.end))


def _moved_word(unit: lex.Sentence, sent: lex.Sentence, stem: str) -> bool:
    """A subject word of a negated passive that the cited text negates as the object of
    the same verb ("the legacy ledger was never used" / "never uses the legacy ledger")."""
    mine = [t for t in unit.tokens if t.stem == stem][:2]
    theirs = [t for t in sent.tokens if t.stem == stem][:2]
    return any(_moved_span(unit, (a.start, a.end), sent, (b.start, b.end))
               for a in mine for b in theirs)


def _score(unit_stems: set[str], cand: _Cand, lit_hits: dict[int, list[tuple[_Cand, int]]]
           ) -> int:
    shared = len(unit_stems & cand.sentence.stems())
    found = sum(1 for hits in lit_hits.values() if any(c is cand for c, _ in hits))
    return shared + 2 * found


def _quote_marks_only(lit: lex.Literal, cands: Sequence[_Cand]) -> bool:
    """A quoted claim value the cited text states without quote marks."""
    return lit.kind == "quoted" and any(
        lex.quoted_in(lit.key[6:], c.sentence.text if c.paraphrase else c.sentence.text[c.lo:c.hi])
        for c in cands)


def _rate_wording(text: str, cands: Sequence[_Cand]) -> str:
    """Read 'per tenant' as the quote's 'for each tenant' for the same measured item."""
    if "per " not in text.casefold() or not any(
            re.search(r"\bfor\s+(?:each|every)\b", c.sentence.text, re.I) for c in cands):
        return text
    own = lex.normalize(text)
    found = rates.rates(own, lex.hard_literals(own, evidence=True), _counted)
    forms: dict[tuple[str, str, str], set[str]] = {}
    for cand in cands:
        if cand.paraphrase:
            continue
        sent = cand.sentence
        for r in rates.rates(sent.text, sent.literals, _counted):
            if cand.lo <= min(r.amount.start, r.per.start) and max(
                    r.amount.end, r.per.end) <= cand.hi:
                forms.setdefault((r.amount.key, r.noun, r.per.key), set()).add(r.per.surface)
    pieces: list[str] = []
    start = 0
    for r in found:
        if r.per.start < start or not r.per.surface.casefold().startswith("per "):
            continue
        choices = forms.get((r.amount.key, r.noun, r.per.key))
        if choices and len(choices) == 1:
            form = next(iter(choices))
            if form.casefold().startswith("for "):
                pieces.extend((own[start:r.per.start], form))
                start = r.per.end
    return "".join((*pieces, own[start:])) if pieces else text


@lru_cache(maxsize=1024)
def _repeated_order(sent: lex.Sentence) -> tuple[str, str, tuple[str, ...], str] | None:
    """The same command with the same complete, independently marked requirements.

    In "ship after A and after B" neither requirement precedes the other. Compare
    the exact phrases, including repetitions. Only terminal punctuation and a
    common source path can follow them. A different actor, verb, marker, time,
    qualifier or object must still go through the ordinary comparison.
    """
    lists = force._required_lists(sent)
    if len(lists) != 1:
        return None
    marker, members = lists[0]
    if marker not in lex._ORDER_BEFORE | lex._ORDER_AFTER:
        return None
    parts = tuple(m.words for m in members)
    block = f" {marker} " + f" and {marker} ".join(parts)
    head, found, tail = sent.text.partition(block)
    if not found or not head:
        return None
    start = len(head) + 1
    if abbreviations.literal(sent.text, start, start + len(marker)):
        return None  # The words themselves name a field, label or identifier.
    rest = tail.rstrip(".!?")
    if rest and not any(lit.kind == "path" and rest == " in " + lit.surface
                        and lit.end == len(head) + len(block) + len(rest)
                        for lit in sent.literals):
        return None
    return head, marker, tuple(sorted(parts)), tail


def _requirement_wording(text: str, cands: Sequence[_Cand]) -> str:
    """Compare a complete reordering in the original order of a full quotation."""
    if " and " not in text or not any(
            f" and {word} " in text for word in lex._ORDER_BEFORE | lex._ORDER_AFTER):
        return text
    order = _repeated_order(lex.analyse(text, evidence=True))
    if order is not None:
        for cand in cands:
            if (not cand.paraphrase and cand.lo == 0 and cand.hi == len(cand.sentence.text)
                    and _repeated_order(cand.sentence) == order):
                return cand.sentence.text
    return text


def _check_unit(text: str, cands: list[_Cand], *, summary: bool, allow_question: bool,
                cited: slots.Vocabulary) -> SupportVerdict:
    # Lists linked by "respectively" pair their members in order: a shortened statement
    # is compared with the one pair its whole cited sentence gives the member it names.
    paired = respectively.project(text, cands)
    if paired is not None:
        cands = paired
        cited = slots.Vocabulary.of(c.sentence for c in cands)
    unit = lex.analyse(text)
    stems = unit.stems()
    # Quote marks are presentation: a quoted value the cited text states plainly is kept
    # as content, not as a literal the evidence must quote.
    skipped = {idx for idx, lit in enumerate(unit.literals)
               if lit.kind == "quoted"
               and not any(lex.literal_matches(lit, e) for c in cands for e in c.sentence.literals)
               and _quote_marks_only(lit, cands)}
    literals = [(idx, lit) for idx, lit in enumerate(unit.literals) if idx not in skipped]
    if not stems and not literals:
        return SUPPORTED
    lit_hits: dict[int, list[tuple[_Cand, int]]] = {}
    para_hits: dict[int, list[tuple[_Cand, int]]] = {}
    for idx, lit in literals:
        hits = []
        for cand in cands:
            for j, e_lit in enumerate(cand.sentence.literals):
                if not lex.literal_matches(lit, e_lit):
                    continue
                if cand.paraphrase:
                    para_hits.setdefault(idx, []).append((cand, j))
                elif cand.lo <= e_lit.start and e_lit.end <= cand.hi:
                    hits.append((cand, j))
        if not hits:
            return _fail("literal", text, (lit.surface,))
        if lit.cmp and not any(c.sentence.literals[j].cmp == lit.cmp for c, j in hits):
            return _fail("operator", text, (lit.surface,))
        if _changed_window(unit, lit, hits):
            return _fail("operator", text, (lit.surface,))
        lit_hits[idx] = hits
    scores = [_score(stems, cand, lit_hits) for cand in cands]
    relevant = [cand for cand, score in zip(cands, scores, strict=True) if score > 0]
    if not relevant:
        return _fail("unrelated", text)
    if stems:
        if summary:
            items = {c.item for c in relevant}
            pools = [set().union(*(c.sentence.stems() for c in relevant if c.item == item))
                     for item in items]
            shared = max((stems & pool for pool in pools), key=len)
            need, ratio = min(2, len(stems)), SUMMARY_COVERAGE
        else:
            shared = stems & set().union(*(c.sentence.stems() for c in relevant))
            need, ratio = 1, CLAIM_COVERAGE
        if len(shared) < need or len(shared) / len(stems) < ratio:
            return _fail("unrelated", text)
    moved = _scattered(unit, literals, lit_hits)
    if moved is not None:
        return _fail("value_binding", text, (moved.surface,))
    for idx, lit in literals:
        problem = _binding(unit, lit, lit_hits[idx], cands)
        if problem:
            return _fail(problem, text, (lit.surface,))
        wanted = unit.literal_negated[idx]
        pool = para_hits.get(idx) or lit_hits[idx]
        # A value heading a negated passive ("TLS 1.0 is no longer supported") is the
        # negated one, though it stands before its negation.
        heads = _heads_negated_passive(unit, lit)
        if not any((c.sentence.literal_negated[j] == wanted
                    and heads == _heads_negated_passive(c.sentence, c.sentence.literals[j]))
                   or _moved_adjunct(unit, lit, c.sentence, c.sentence.literals[j])
                   or _moved_subject(unit, lit, c.sentence, c.sentence.literals[j])
                   for c, j in pool):
            return _fail("polarity", text, (lit.surface,))
    pool = [c for c in relevant if c.paraphrase] or relevant
    best = max(_score(stems, c, lit_hits) for c in pool)
    top = [c for c in pool if _score(stems, c, lit_hits) == best]
    if not any(_polarity_ok(unit, cand, lit_hits) for cand in top):
        return _fail("polarity", text)
    swap = [lex.contrasted(stems, cand.sentence.stems()) for cand in top]
    if all(swap):
        return _fail("subject", text, swap[0] or ())
    # Structure is compared with the best-aligned quoted evidence even when an earlier
    # validated claim (a Fold paraphrase) aligns better.
    quotes = [c for c in relevant if not c.paraphrase]
    q_best = max((_score(stems, c, lit_hits) for c in quotes), default=0)
    quote_top = [c for c in quotes if _score(stems, c, lit_hits) == q_best]
    aligned = list(dict.fromkeys([*top, *quote_top]))
    # A leading "[...]" is content: the sentence it restates must open with the same
    # bracket, so an added, changed or moved assertion never borrows the quote.
    # Nor is an assertion the cited sentence opens with ("[Deprecated] ...") left out;
    # a reference label ("[Errno 111]", "[INFO]") may be.
    mine = tags.prefixes(text)
    heads = quote_top or top
    if mine and not any(c.prefix == mine for c in heads):
        return _fail("literal", text, (mine,))
    if not mine and heads and all(tags.assertive(c.prefix) for c in heads):
        return _fail("condition", text, (heads[0].prefix,))
    # A failed verdict is falsy: compare with ``None``, never chain with ``or``.
    for problem in (_clipped_value_problem(unit, quote_top),
                    _identifier_problem(unit, relevant, quote_top),
                    _name_problem(unit, relevant, quote_top),
                    _quoted_slot_problem(unit, quote_top),
                    _role_problem(unit, aligned), _direction_problem(unit, aligned),
                    _condition_problem(unit, aligned, relevant),
                    _setting_state_problem(unit, quote_top, quotes),
                    _limit_problem(unit, aligned),
                    _modality_problem(unit, aligned), _outcome_word_problem(unit, aligned)):
        if problem is not None:
            return problem
    if not (unit.question or allow_question) and all(c.sentence.question for c in top):
        return _fail("question", text)
    if not unit.hedged and all(c.sentence.hedged for c in top):
        return _fail("hedged", text)
    if all(c.retracted or _denied(c, stems, lit_hits) for c in top) and not _claims_denial(
            unit):
        return _fail("retracted", text)
    state = _state_problem(unit, relevant)
    if state is not None:
        return state
    # A complete condition names a possible result. Its outcome words have
    # already been checked above, but none is an independently reported fact.
    if not _quoted_condition(unit, quote_top):
        verdict = _check_outcome(unit, relevant, top, text)
        if not verdict:
            return verdict
        bound = _bound_outcome_problem(unit, relevant)
        if bound is not None:
            return bound
    # A Fold candidate can repeat the proposed command verbatim. Only its
    # actual quotes establish that a replacement was selected.
    if quote_top and all(assignments.replacement_use(unit, c.sentence) is False
                         for c in quote_top):
        return _fail("modality", text)
    slot = _slot_problem(unit, aligned, cited, cands)
    if slot is not None:
        return slot
    history = _history_problem(unit, quote_top or aligned)
    if history is not None:
        return history
    # An older claim can give the right date with the wrong order ("by" vs
    # "after"). Compare order and frequency against the same source sentences.
    timed = _time_problem(unit, quote_top, quotes)
    if timed is not None:
        return timed
    # A moved date stays a time defect. A numbered item assigned to a
    # different destination takes precedence over a simple change of count.
    actual = [c for c in cands if not c.paraphrase]
    paired = _cited_action_problem(unit, actual)
    if paired is not None:
        return paired
    shifted = _force_problem(unit, quote_top)
    if shifted is not None:
        return shifted
    # The wider sentence can qualify or contradict an excerpt. Only the quoted
    # words may supply a reason, including one given in a separate citation.
    excerpts = [c.sentence if c.lo == 0 and c.hi == len(c.sentence.text) else
                lex.analyse(c.sentence.text[c.lo:c.hi], evidence=True) for c in actual]
    explanation = explanations.unsupported(unit, excerpts)
    if explanation is not None:
        return _fail("subject", text, explanation)
    choice = assignments.unsupported_choice(unit, excerpts)
    if choice is not None:
        return _fail("subject", text, choice)
    moved = field_pairs.moved_value(unit, [c.sentence for c in actual])
    return SUPPORTED if moved is None else _fail("value_binding", text, moved)


def _changed_window(unit: lex.Sentence, lit: lex.Literal,
                    hits: Sequence[tuple[_Cand, int]]) -> bool:
    """A time value the cited text bounds with a comparator, restated with another role.

    "within 10 days of the monthly close" is a deadline. The same value after "after",
    "for", "in" or "every", or before "after" or "later" (:func:`lex.time_relation`), is a
    delay, a duration, a point or a period: "after 10 days of the monthly close" never
    restates the deadline, nor does "for 30 days" restate "within 30 days" or "after 2
    business days" restate "within 2 business days". Only a value whose every cited
    occurrence carries a comparator counts; a comparator the statement states itself is
    compared with the cited one before.
    """
    if lex.time_relation(unit, lit) is None:
        return False
    return all(c.sentence.literals[j].cmp for c, j in hits)


def _within(lo: int, hi: int, regions: Sequence[tuple[int, int]]) -> bool:
    return any(a <= lo and hi <= b for a, b in regions)


def _denied(cand: _Cand, stems: set[str], lit_hits: Mapping[int, list[tuple[_Cand, int]]]
            ) -> bool:
    """The statement's support in ``cand`` lies in text its own sentence frames as a mistake.

    "It is a mistake to say: X", "X, which is outdated" or a struck-through ``~~X~~``
    assert nothing; a correction in the same sentence ("...; use Y instead") still does.
    Shared words and values are counted inside and outside the framed text.
    """
    if cand.paraphrase:
        return False
    regions = scope.denied_regions(cand.sentence.text)
    if not regions:
        return False
    inside = outside = 0
    for tok in cand.cited_tokens():
        if tok.content and tok.stem in stems:
            if _within(tok.start, tok.end, regions):
                inside += 1
            else:
                outside += 1
    for hits in lit_hits.values():
        for c, j in hits:
            if c is cand:
                lit = cand.sentence.literals[j]
                if _within(lit.start, lit.end, regions):
                    inside += 2
                else:
                    outside += 2
    return inside > outside


def _claims_denial(unit: lex.Sentence) -> bool:
    """The statement reports the denial itself ("Using level 9 was wrong")."""
    return any(t.text in _DENY_WORDS for t in unit.tokens) or bool(
        _DENY_PHRASE.search(lex.mask_literals(unit.text, unit.literals)))


# -- order, names and states -----------------------------------------------------------
@lru_cache(maxsize=8192)
def _cited_case(sent: lex.Sentence, lo: int, hi: int
                ) -> tuple[frozenset[str], tuple[tuple[str, str], ...]]:
    """Exact surfaces of the cited words and those whose case is part of their identity."""
    exact: set[str] = set()
    significant: dict[str, str] = {}
    for tok in sent.tokens:
        if tok.start >= lo and tok.end <= hi:
            surface = sent.text[tok.start:tok.end]
            exact.add(surface)
            if lex.case_significant(surface) and lex.platform(surface) is None:
                significant.setdefault(surface.casefold(), surface)
    return frozenset(exact), tuple(significant.items())


def _identifier_problem(unit: lex.Sentence, relevant: Sequence[_Cand],
                        top: Sequence[_Cand]) -> SupportVerdict | None:
    """Code identifiers keep their exact case and are never swapped for a cited one.

    A cited word whose case is part of its identity (:func:`lex.case_significant`:
    ``SyncLedger``, ``AuthHeader``, ``cache_reset``) keeps that case in the statement,
    however the statement writes it ("syncledger", "Authheader").
    """
    cited = [_cited_case(c.sentence, 0 if c.paraphrase else c.lo,
                         len(c.sentence.text) if c.paraphrase else c.hi) for c in relevant]
    significant: dict[str, str] = {}
    for _words, sig in cited:
        for key, surface in sig:
            significant.setdefault(key, surface)
    wanted = lex.code_identifiers(unit)
    if not significant and not wanted:
        return None
    exact: set[str] = set().union(*(words for words, _sig in cited))
    if significant:
        for tok in unit.tokens:
            surface = unit.text[tok.start:tok.end]
            if surface not in exact and surface.casefold() in significant:
                return _fail("identifier", unit.text,
                             (surface, significant[surface.casefold()]))
    if not wanted:
        return None
    folded = {word.casefold() for word in exact}
    new: list[str] = []
    for ident in sorted(wanted):
        if ident in exact:
            continue
        if ident.casefold() in folded:
            return _fail("identifier", unit.text, (ident,))  # DEFAULT_VIEW -> default_view
        new.append(ident)
    if not new:
        return None
    mine = {t.text for t in unit.tokens}
    for cand in top:
        if cand.paraphrase:
            continue
        for ident in sorted(lex.code_identifiers(cand.sentence, cand.lo, cand.hi)):
            if ident.casefold() not in mine:
                return _fail("identifier", unit.text, (new[0], ident))
    return None


def _name_problem(unit: lex.Sentence, relevant: Sequence[_Cand],
                  top: Sequence[_Cand]) -> SupportVerdict | None:
    """A named platform must be cited; no proper name may replace a cited one."""
    claimed = lex.names(unit)
    if not claimed:
        return None
    present: set[str] = set()
    for cand in relevant:
        for tok in cand.cited_tokens():
            present.update((tok.text, tok.stem))
            plat = lex.platform(cand.sentence.text[tok.start:tok.end])
            if plat:
                present.add(plat)
    new = sorted(n for n in claimed if n not in present and lex.stem(n) not in present)
    if not new:
        return None
    if any(n in lex.PLATFORM_NAMES for n in new):
        return _fail("name", unit.text, new)
    mine = claimed | {t.text for t in unit.tokens} | {t.stem for t in unit.tokens}
    for cand in top:
        if cand.paraphrase:
            continue
        for name in sorted(lex.names(cand.sentence, cand.lo, cand.hi)):
            if name not in mine and lex.stem(name) not in mine:
                return _fail("name", unit.text, (new[0], name))
    return None


def _role_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """Source and target keep their roles ("from A to B" is not "from B to A")."""
    mine = dict(_transfer_roles(unit))
    if not mine:
        return None
    theirs: dict[str, set[str]] = {}
    for cand in top:
        for key, role in _transfer_roles(cand.sentence):
            theirs.setdefault(key, set()).add(role)
    for key, role in sorted(mine.items()):
        got = theirs.get(key)
        if got and role not in got:
            return _fail("role", unit.text, (key.split(":", 1)[-1],))
    return None


def _transfer_roles(sent: lex.Sentence) -> frozenset[tuple[str, str]]:
    # "Forbidden to copy from X" names only one source. The first
    # preposition belongs to the ban and the second to the transfer.
    ends = frozenset(m.end for m in force.marks(sent) if m.ban)
    return lex.roles(sent, ends)


def _direction_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """Direction words are not replaced by their opposites and precedence is not reversed."""
    words = {t.text for t in unit.tokens}
    cited = {t.text for cand in top for t in cand.cited_tokens()}
    swap = lex.opposite_swap(words, cited)
    if swap:
        return _fail("direction", unit.text, swap)
    mine = lex.order_relations(unit)
    if not mine:
        return None
    theirs = [rel for cand in top for rel in lex.order_relations(cand.sentence)]
    for first, second in mine:
        if any(first & a and second & b for a, b in theirs):
            continue
        if any(first & b and second & a for a, b in theirs):
            return _fail("direction", unit.text, (min(first), min(second)))
    return None


_COMPATIBLE_CONDITIONS = frozenset({("neg", "neg"), ("only", "only"), ("only", "plain"),
                                    ("plain", "only"), ("plain", "plain"),
                                    ("until", "until"), ("cond", "cond"), ("cond", "plain"),
                                    ("plain", "cond"), ("only", "cond"), ("cond", "only")})
# "if possible", "if needed": a courtesy, not a limitation of the rule.
_TRIVIAL_CONDITIONS = frozenset(lex.stem(w) for w in re.findall(r"\S+", """
possible necessary needed applicable appropriate desired wanted relevant available present
required preferred
"""))


def _condition_problem(unit: lex.Sentence, top: Sequence[_Cand],
                       relevant: Sequence[_Cand]) -> SupportVerdict | None:
    """An exception or restriction on the cited clause is kept and keeps its sense.

    "until X" may be restated as content ("Pause the import until the feed is fixed" ->
    "Resume the import after the feed is fixed"), never as a different condition ("when
    the feed is fixed") and never dropped together with X. An "if X" condition is kept as
    a condition or by naming X ("after a checksum mismatch"). An exception ("unless",
    "except", "apart from", "sauf", "exceto") is kept as an exception.

    "when X" and "while X" limit a rule or a generic statement ("Keep the build cache
    when switching to a release branch", "the import fails when the file is empty") and are
    kept like "if X", as a condition or by naming what only X says; a clause that only
    dates a past event ("the build failed when I pushed the tag") may be dropped
    (:func:`aitopsy.policy.support_scope.chronological_aside`). A condition the statement
    adds must come from the cited text: a fact is not restated as a conditional rule.
    """
    from aitopsy.policy.support_main_clause import align_requirements

    mine = lex.condition_spans(unit)
    keys = unit.stems() | {lit.key for lit in unit.literals}
    for cand in top:
        # A leading condition binds its whole list, even when the first member moves.
        sent = align_requirements(unit, cand.sentence)
        for cond_span in lex.condition_spans(sent):
            cls, cond, host = cond_span.cls, cond_span.cond, cond_span.host
            matched = [m.cls for m in mine if m.cond & cond]
            if any((m_cls, cls) not in _COMPATIBLE_CONDITIONS for m_cls in matched):
                return _fail("condition", unit.text, sorted(cond)[:2])
            if cls in ("until", "cond") and cond & keys:
                continue
            if cls in ("cond", "plain") and cond <= _TRIVIAL_CONDITIONS:
                continue
            if cls == "only" and not matched and cond & keys and any(
                    q.cls == "only" for q in scope.qualifiers(unit)):
                continue  # "only on the main branch" kept as "on the main branch only"
            if cls == "plain" and (
                    matched or _distinctive(sent, cond_span) & keys
                    or _parallel_responsibilities(sent, cond_span)
                    or scope.chronological_aside(sent, cond_span.start, cond_span.end)):
                continue  # kept, restated by its own words, or only dating a past event
            if not matched and host & keys:
                return _fail("condition", unit.text, sorted(cond)[:2])
    return _invented_condition(unit, mine, top, relevant)


def _parallel_responsibilities(sent: lex.Sentence, span: lex.Condition) -> bool:
    """Two named actors in the present share a file through a pronoun.

    In "Ada maintains the file while Tom reviews it" the second clause
    contrasts responsibilities. Keep conditions on instructions, time
    limits and states such as "while Tom is away".
    """
    toks = sent.tokens
    if len(toks) != 6 or toks[2].start != span.start or toks[2].text != "while":
        return False
    return (toks[-1].text in {"it", "them"} and toks[0].text != toks[3].text
            and all(toks[k].content and sent.text[toks[k].start].isupper() for k in (0, 3))
            and all(slots._verb_forms(toks[k]) == {"s"} for k in (1, 4))
            and any(toks[1].end < v.start < span.start and v.kind in lex.ANCHOR_KINDS
                    for v in sent.literals))


def _distinctive(sent: lex.Sentence, span: lex.Condition) -> frozenset[str]:
    """Condition keys the rest of the sentence does not use ("remote" in "keep the server
    logs when exporting to a remote server"; "server" is said either way)."""
    outside = {t.stem for t in sent.tokens
               if t.content and not span.start <= t.start < span.end}
    outside.update(lit.key for lit in sent.literals if not span.start <= lit.start < span.end)
    return (span.cond - outside) or span.cond


def _invented_condition(unit: lex.Sentence, mine: Sequence[lex.Condition],
                        top: Sequence[_Cand], relevant: Sequence[_Cand]
                        ) -> SupportVerdict | None:
    """A condition of the statement whose words no cited sentence holds.

    "Keep the build cache when switching to a release branch" is not supported by "Keep
    the build cache": it limits the rule to a case the evidence never names. A condition moved,
    reworded around its cited words or built from a value the literal check verified is
    kept; a courtesy ("if needed") is no condition.
    """
    if not mine:
        return None
    theirs = [span.cond for cand in top for span in lex.condition_spans(cand.sentence)]
    pool: slots.Vocabulary | None = None
    for span in mine:
        if span.cls in ("cond", "plain") and span.cond <= _TRIVIAL_CONDITIONS:
            continue
        if any(span.cond & cond for cond in theirs) or any(":" in key for key in span.cond):
            continue
        pool = pool or slots.Vocabulary.of(cand.sentence for cand in relevant)
        if any(pool.has(key) for key in span.cond):
            continue
        return _fail("condition", unit.text, sorted(span.cond)[:2])
    return None


def _exclusive_conditions(unit: lex.Sentence, top: Sequence[_Cand]) -> set[int]:
    """Starts of the statement's "only if/when X" conditions whose X is a cited condition."""
    cited = [span.cond for cand in top for span in lex.condition_spans(cand.sentence)]
    return {span.start for span in lex.condition_spans(unit)
            if span.cls == "only" and any(span.cond & cond for cond in cited)}


# Qualifiers a statement may not add to what it restates: a plain fact is not an
# exclusive, partial, temporary or permanent rule ("Use the cache for reads" does not
# support "Use the cache only for reads" or "Temporarily use the cache for reads").
_ADDED_LIMITS = frozenset({"only", "partial", "temporary", "permanent"})


def _limit_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """A limitation of a cited clause survives wherever the statement restates the clause.

    Each clause of the cited sentence (the whole sentence, so a clipped quote cannot shed
    a sentence-initial "Only") is compared with the clauses of the statement that share
    its own words. Those must keep every limiting qualifier ("only", "sometimes",
    "temporarily") and must not use an opposed one ("always", "permanently"). In the other
    direction a statement clause may not add an exclusive, partial, temporary or permanent
    qualifier that no cited clause it restates carries: a fact and a qualified summary of
    it are different statements.

    A non-time rate denominator limits its amount the same way: a statement that
    restates the amount keeps it ("30 requests per IP" is not "30 requests",
    :mod:`aitopsy.policy.support_rates`).
    """
    per = rates.dropped(unit.text, [cand.sentence for cand in top], _counted)
    if per is not None:
        return _fail("condition", unit.text, (per.surface,))
    mine = scope.scope_clauses(unit)
    for cand in top:
        theirs = scope.scope_clauses(cand.sentence)
        for idx, clause in enumerate(theirs):
            if not clause.marks:
                continue
            others = set().union(*(o.keys for k, o in enumerate(theirs) if k != idx))
            own = (clause.keys - others) or clause.keys
            restating = [m for m in mine if m.keys & own]
            if not restating:
                continue
            claimed = set().union(*(m.marks for m in restating))
            for cls in sorted(clause.marks):
                opposed = (scope.OPPOSED.get(cls, frozenset()) & claimed) - clause.marks
                if opposed:
                    return _fail("condition", unit.text, (cls, *sorted(opposed)))
            missing = sorted(clause.limiting - claimed)
            if missing:
                return _fail("condition", unit.text, missing)
    for clause in mine:
        added = clause.marks & _ADDED_LIMITS
        if "only" in added:
            exclusive = _exclusive_conditions(unit, top)
            if all(q.start in exclusive for q in scope.qualifiers(unit)
                   if q.cls == "only" and clause.start <= q.start < clause.end):
                added -= {"only"}  # "if X" restated as "only if X"
        if not added:
            continue
        restated = [c for cand in top for c in scope.scope_clauses(cand.sentence)
                    if c.keys & clause.keys]
        if not restated:
            continue
        missing = sorted(added - set().union(*(c.marks for c in restated)))
        if missing:
            return _fail("condition", unit.text, ("added", *missing))
    return None


def _modality_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """An observation is not a requirement, and a requirement is not an observation.

    "We observed a 45 second delay" never supports "We require a 45 second delay" or
    "Add a 45 second delay"; no description or past-tense account ("the generator reads
    the settings", "we hit a 45 second delay") supports an obligation ("the generator
    requires the settings", "a 45 second delay is required"); "Keep a 45 second delay" or
    "expect a delay" never supports "We observed a 45 second delay". A plain report ("the
    start took 45 seconds") may be restated as an observation, and an instruction drawn
    from a description or a past account without an observation word ("We use Redis" ->
    "Use Redis", "restart the worker when it hangs") is left to the other checks.
    """
    mood = scope.modality(unit)
    observed = "observed" in mood
    required = "required" in mood
    prescriptive = required or unit.directive or unit.request
    if not observed and not prescriptive:
        return None
    for cand in top:
        theirs = scope.modality(cand.sentence)
        rule = "required" in theirs or scope.prescribes(cand.sentence)
        if prescriptive and not observed and "observed" in theirs and not rule:
            continue  # a report turned into a requirement or an instruction
        if required and not observed and not rule:
            # "Forbidden to share" supports "must not share". It gives
            # no support to a different requirement in the same sentence.
            demands = [m for m in force.marks(unit) if m.family == "modal" and m.cls == "must"]
            banned = {m.head for m in force.marks(cand.sentence) if m.ban and m.head}
            if not demands or any(not m.ban or m.head not in banned for m in demands):
                continue
        if observed and "observed" not in theirs and (
                rule or "expected" in theirs or not cand.sentence.asserted):
            continue  # a rule, expectation or question turned into an observation
        return None
    return _fail("modality", unit.text)


def _outcome_word_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """A prescription, question or condition never reverses the outcome words it names.

    "Use 3 failing tests" is not "Use 3 passing tests" and "If the build fails, roll back"
    is not "If the build passes, roll back". Reported results are judged by
    :func:`_check_outcome` and :func:`_bound_outcome_problem`, which skip these sentences.
    A claimed word must be cited with the same sense either as written or as negation
    reads it ("the tests that do not fail" restates "the passing tests"); only a sense the
    cited text never uses while it uses the opposite one is a reversal.
    """
    if unit.asserted and not lex.instructs(unit):
        return None
    claim_raw, claim_read = lex.outcome_words(unit)
    if not claim_raw:
        return None
    cited_raw: set[bool] = set()
    cited_read: set[bool] = set()
    for cand in top:
        raw, read = (lex.outcome_words(cand.sentence) if cand.paraphrase
                     else lex.outcome_words(cand.sentence, cand.lo, cand.hi))
        cited_raw |= raw
        cited_read |= read

    def reversed_in(claimed: frozenset[bool], cited: set[bool]) -> bool:
        return any(sense not in cited and (not sense) in cited for sense in claimed)

    if reversed_in(claim_raw, cited_raw) and reversed_in(claim_read, cited_read):
        return _fail("outcome_conflict", unit.text)
    return None


# Words that, written directly before "per", make it read "according to".
# Anything else there (requests, bytes, widgets, width, a number) is the
# numerator of a rate, so the word after "per" is a denominator, not a source.
_ATTRIBUTED_HEAD = re.compile(
    r"(?:as|advice|approvals?|comments?|configurations?|decisions?|directions?|"
    r"feedback|findings?|guidance|guidelines?|instructions?|notes?|opinions?|"
    r"polic(?:y|ies)|procedures?|recommendations?|reviews?|sign-?offs?)", re.I)
_PER_LEAD = re.compile(r"(?:^|(?<=[,;:(])|(?<=^[-+•])|\b([^\W\d_][\w-]*))[*_]*\s*\Z")
_SOURCE_LEAD = re.compile(
    r"(?:(?:step|rule|section|item)\s+\d+(?:\.\d+)*\s+)?"
    r"(?:see\s+)?(?:the\s+)?"
    r"(?:(?:published|updated|revised|issued|recommended|official|current|draft|"
    r"implementation|service|release|routing|project|team)\s+){0,3}", re.I)
_EDIT_OBJECT = re.compile(r"`([^`\s]{1,160})`\s*\Z")
_EDITS = frozenset(lex.stem(w) for w in (
    "add", "change", "configure", "correct", "create", "delete", "disable", "edit",
    "enable", "fix", "install", "modify", "move", "remove", "rename", "replace", "revise",
    "restore", "rewrite", "set", "switch", "update", "upgrade", "deploy", "select",
))
_MEASURE = frozenset(lex.stem(w) for w in (
    "collect", "track", "count", "measure", "average", "calculate", "compare", "print",
    "show", "display", "sum", "log", "list", "total", "report", "record", "bill",
))


def _edited_object(lead: str, edit: re.Match[str]) -> bool:
    """Distinguish a named object of an edit from a metric or a counted object."""
    key = edit.group(1)
    if not (lex.code_shaped(key) or key.startswith("--")):
        return False
    phrase = lex.analyse(lead.rstrip(), evidence=True)
    start = edit.start(1)
    boundary = max(lead.rfind(c, 0, start) for c in ",;:")
    if any(v.kind in {"number", "quantity", "money", "range"} and boundary < v.start < start
           for v in phrase.literals):
        return False
    prior = [t for t in phrase.tokens if boundary < t.start < start]
    if not prior:
        return False
    if prior[-1].stem in _EDITS and prior[-1].text != "setting":
        return True
    if (prior[-1].text in {"to", "with"} and len(prior) >= 3
            and prior[-3].stem in _EDITS and lex.code_shaped(prior[-2].text)):
        return True
    for action in predicates.predicates(phrase):
        verb = phrase.tokens[action.verb.index]
        if verb.start <= boundary or verb.stem in _MEASURE or not action.patient:
            continue
        # "Setting" can start a verb group in the role reader. After a
        # determiner and modifiers it can name the field being edited.
        if (verb.stem in _EDITS and
                lead[action.patient[-1].end:edit.start()].strip().casefold() == "setting"):
            return True
        if (any(p.start == start for p in action.patient)
                and (verb.stem in _EDITS or verb.text.endswith(("ed", "ing")))):
            return True
    return False


_RATE_FIELD = re.compile(
    r"(?:^|[_.-])(?:limit|quota|rate|fee|cap|price|cost|budget)(?:$|[_.-])", re.I)


def _attributed_per(lead: str, short: str = "") -> bool:
    """Is "per" at the end of ``lead`` an attribution rather than a rate?

    A source word can itself be counted ("20 instructions per CPU"). Require
    a local attribution or section heading, excluding the previous clause.
    An opening "per" also introduces a source.
    """
    # "Updated `cache_size` per QA" names an edit and its source. Inline
    # markup alone ("measure `cache_misses` per VM") proves neither.
    edit = _EDIT_OBJECT.search(lead)
    if edit:
        # A rate-bearing field followed by an unknown abbreviation may
        # identify what the field counts. A named reviewer can still advise.
        if (short and _RATE_FIELD.search(edit.group(1))
                and not abbreviations.meanings(short, abbreviations.definitions(lead))):
            return False
        return _edited_object(lead, edit)
    m = _PER_LEAD.search(lead.rstrip())
    if m is None or (m.group(1) and not _ATTRIBUTED_HEAD.fullmatch(m.group(1))):
        return False
    if not m.group(1):
        return True
    start = max(lead.rfind(c, 0, m.start(1)) for c in ",;:(") + 1
    prefix = lead[start:m.start(1)].strip(" \t\n-*+•_")
    return not prefix or _SOURCE_LEAD.fullmatch(prefix + " ") is not None


def _quoted_heading(unit: lex.Sentence, cand: _Cand) -> str:
    """Recover a label lexed as the end of a ``per`` literal outside an exact excerpt.

    In "Guidance per QA — run the checks", QA is visible in the quotation
    but absent from the enclosing sentence's word tokens. Require the exact
    heading plus the text after its divider, and an attribution word or a
    clause start right before "per" (:func:`_attributed_per`). Never infer a
    name from a rate with a measured numerator, or from the value alone.
    Literals, names, dates and paths earlier in the sentence are unrelated.
    """
    return _heading_per(unit, cand)[0]


_LEAD_DATE = re.compile(r"(?:on\s+)?(\S+?)\s*,\s*", re.I)


def _undated_heading(unit: lex.Sentence, cand: _Cand) -> lex.Sentence:
    """The cited sentence without a plain date that opens the lead of its quoted heading.

    "On 2026-03-01, guidance per QA — check the records" dates the guidance;
    the excerpt after the heading drops no limit by leaving it out. Only a bare
    calendar date literal qualifies: "Until 2026-03-01", "On Friday" or "Every
    Friday" still bind the action and stay in the sentence.
    """
    name, start = _heading_per(unit, cand)
    sent = cand.sentence
    m = _LEAD_DATE.match(sent.text[:start]) if name else None
    if m is None or not any(lit.kind == "date" and (lit.start, lit.end) == m.span(1)
                            for lit in sent.literals):
        return sent
    return lex.analyse(sent.text[m.end():], evidence=True)


def _heading_per(unit: lex.Sentence, cand: _Cand) -> tuple[str, int]:
    """:func:`_quoted_heading`'s name and where its ``per`` starts, else ``("", -1)``."""
    sent = cand.sentence
    if (cand.paraphrase or not cand.lo or cand.hi != len(sent.text)
            or sent.text[cand.lo:cand.hi] != unit.text):
        return "", -1
    head = re.match(r"([A-Z]{2,6})\s+-\s+(?=[^\W\d_])", unit.text)
    if head is None or _counted(head.group(1), sent.text):
        return "", -1
    for lit in sent.literals:
        if lit.end <= cand.lo:
            continue  # an unrelated literal before the excerpt
        if lit.start >= cand.lo:
            return "", -1
        if (lit.kind == "per" and lit.end == cand.lo + head.end(1)
                and sent.text[lit.start:cand.lo].strip().casefold() == "per"
                and _attributed_per(sent.text[:lit.start], head.group(1))):
            # A bare rate, including "at most eight requests", cannot be
            # made into a heading by cutting off its numerator. Read the
            # portion after the divider on its own, using evidence units.
            # A file path can be the subject of that independent action.
            body = lex.analyse(unit.text[head.end():], evidence=True)
            if body.literals:
                first = body.literals[0]
                bound = lex.comparator_span(body, first)
                if (first.start == 0 and first.kind != "path") or (bound and bound[0] == 0):
                    return "", -1
            # A bare imperative may use a verb outside the action vocabulary.
            # Require an overt object, as in "compare the figures".
            words = body.tokens
            command = (len(words) >= 3 and words[0].start == 0 and words[0].content
                       and words[0].text.isalpha() and words[1].text in {"a", "an", "the"}
                       and words[2].content)
            if command or body.directive or body.request or predicates.predicates(body):
                return head.group(1), lit.start
    return "", -1


# The last word of what an abbreviation stands for when it is a thing counted per
# instance (hardware, an interface, an address), never a party that advises or decides.
_COUNTED_HEADS = frozenset({"address", "bus", "card", "identifier", "interface", "machine",
                            "memory", "network", "unit"})
# Technical denominators written only as initials (no established meaning is listed).
_COUNTED_SHORT = frozenset({"DB", "ID", "IP", "OS", "PID", "UID", "URI", "URL", "VCPU", "VM"})


def _counted(short: str, cited: str) -> bool:
    """``short`` after "per" is a denominator (a unit or a counted technical thing).

    "Set `chunk_fee` per KB" is a fee per kilobyte and "`worker_cap` per CPU" a cap per
    processor, so neither can head the clipped excerpt as its source. A calibrated unit
    counts unless the abbreviation has an established or local meaning ("HR" is human
    resources, not hours); a listed meaning counts when it names a thing, as above.
    """
    if short in _COUNTED_SHORT or lex.stem(short.casefold()) in slots._REGION_NOUNS:
        return True
    meant = abbreviations.meanings(short, abbreviations.definitions(cited))
    if meant:
        return all(m and m[-1] in _COUNTED_HEADS for m in meant)
    return lex.qty.unit(short) is not None


_VALUE_AT = re.compile(r"\s*([^\s,;:!?()\"'`]+?)(?=[\s,;:!?()]|\.(?:\s|$)|$)")


def _clipped_value(unit: lex.Sentence, cand: _Cand) -> str:
    """The value the excerpt opens with when its own sentence labels or governs it, else "".

    "Set the exact label: QA — check the badge" cut at "QA" makes a spelling the
    subject of an unrelated instruction, as does "Rename the key to OPS" or "Set the
    label for the badge to QA". The value must be spelling-sensitive (initials, an
    identifier or a literal) and either follow its label (:func:`abbreviations.literal`)
    or be an object of a verb outside the excerpt. A heading recovered from an
    attribution (:func:`_heading_per`) names its source and is not such a value.
    """
    sent = cand.sentence
    if cand.paraphrase or not cand.lo:
        return ""
    m = _VALUE_AT.match(sent.text, cand.lo)
    if m is None:
        return ""
    word, start, end = m.group(1), m.start(1), m.end(1)
    opening = _BULLET_RE.sub("", unit.text).lstrip()
    if not (opening.startswith(word) and not opening[len(word):len(word) + 1].isalnum()):
        return ""
    if not ((word.isupper() and len(word) >= 2) or lex.code_shaped(word)
            or any(lit.start == start for lit in sent.literals)):
        return ""
    if _heading_per(unit, cand)[0]:
        return ""
    if abbreviations.literal(sent.text, start, end):
        return word
    for action in predicates.predicates(sent):
        if sent.tokens[action.verb.index].start >= start:
            continue
        if any(s.start == start for s in (*(action.patient or ()), *(action.recipient or ()))):
            return word
    return ""


def _clipped_value_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """Every best-aligned excerpt opens with a value its sentence labels (``subject``)."""
    found = [_clipped_value(unit, cand) for cand in top]
    if found and all(found):
        return _fail("subject", unit.text, (found[0],))
    return None


def _slot_problem(unit: lex.Sentence, top: Sequence[_Cand], cited: slots.Vocabulary,
                  cands: Sequence[_Cand]) -> SupportVerdict | None:
    """No cited word is replaced or moved in place, and no negation is flipped in place.

    The statement is aligned with each best-aligned cited sentence
    (:mod:`aitopsy.policy.support_slots`). "Signed by the gateway key" restated as "signed
    by the merchant key", "the western datacenter" as "the eastern datacenter",
    "importes netos" as "importes brutos", "drops the entries" as "renames the entries",
    "accepts orders" as "accepts wholesale orders" or "in Spain" as "in all countries"
    keeps every other word and still says something else (``subject``); "the importer
    notifies the exporter" as "the exporter notifies the importer" swaps the actor and the
    recipient (``role``); "for customers in Portugal" as "for customers" drops the named
    place the rule was limited to, and "Enable the provider in staging" as "Enable the
    provider" drops its stage (``condition``); "sent without a signature" as "sent
    with a signature" reverses it (``polarity``). One best-aligned sentence that the
    statement restates without such an edit is enough; in Fold that may be the earlier
    validated claim, which was held to its quote in Map. Runs after every other check, so
    it never changes the reason of a known defect. A polar edit needs a negation or polar
    particle; the other edits are looked for in a statement that differs from the cited
    sentence (one memoized alignment per pair).
    """
    from aitopsy.policy.support_main_clause import align_requirements

    if not top:
        return None
    # A return to a previous choice can occupy the next sentence of the
    # same quote. Only two complete, uncontested sentences qualify. An
    # adjacent citation, an uncited ending or a Fold rewrite cannot help.
    following = {id(a): b.sentence for a, b in pairwise(cands)
                 if a.item == b.item and not (a.paraphrase or b.paraphrase)
                 and not (a.retracted or b.retracted or a.lo or b.lo)
                 and a.hi == len(a.sentence.text) and b.hi == len(b.sentence.text)
                 and not (b.sentence.conditional or b.sentence.hedged or b.sentence.question)}
    if any(c.paraphrase for c in top):
        # A previous summary can match the new wording exactly, including
        # an outdated recommendation. Check the original selection separately.
        original = [assignments.superseded(unit, [c.sentence], following.get(id(c)))
                    for c in top if not c.paraphrase]
        if original and all(original):
            return _fail("subject", unit.text, original[0] or ())
    stated: slots.Vocabulary | None = None
    found: SupportVerdict | None = None  # a failed verdict is falsy: compare with None
    for cand in top:
        polar = (slots.polar_edit(unit, cand.sentence)
                 if slots.may_reverse(unit, cand.sentence) else None)
        if (polar and len(polar) == 1 and polar[0].lower() in {"the", "a", "an"}
                and _moved_word(unit, cand.sentence, polar[0].lower())):
            # The article moved with the object of the same negated verb.
            polar = None
        swap = traded = dropped = scoped = None
        # _units already removed the list marker on the statement side.
        # Ignore that one difference when looking for a word substitution.
        # Keep the entire source sentence for any actual change or omission.
        body = _BULLET_RE.sub("", cand.sentence.text)
        if polar is None and unit.text not in (body, cand.sentence.text):
            stated = stated or slots.Vocabulary.of((unit,))
            claim = lex.separate_state(unit)
            source = lex.separate_state(lex.analyse(body, evidence=True), evidence=True)
            # Compare actors within the same complete prerequisites. A list
            # beginning with "Once" can put a different actor first when reordered.
            source = align_requirements(claim, source)
            swap = slots.substitution(claim, source, cited=cited, stated=stated,
                                      following=following.get(id(cand)),
                                      quoted_heading=_quoted_heading(unit, cand))
            if swap is None:
                traded = slots.exchange(claim, source)
            if swap is not None or traded is not None:
                # "Anymore" can look like an extra participant after a
                # passive. Compare the entire wording, including its verb.
                stopped = scope.stopped_wording(unit)
                if stopped is not None and stopped == scope.stopped_wording(cand.sentence):
                    swap = traded = None
            if swap is None and traded is None:
                dropped = slots.dropped_place(unit, cand.sentence)
            if swap is None and traded is None and dropped is None:
                scoped = slots.scope_change(unit, cand.sentence, cited=cited, stated=stated)
        if polar is None and swap is None and traded is None and dropped is None and (
                scoped is None):
            return None
        if found is None:
            found = (_fail("polarity", unit.text, polar) if polar is not None
                     else _fail("subject", unit.text, swap) if swap is not None
                     else _fail("role", unit.text, traded) if traded is not None
                     else _fail("condition", unit.text, dropped) if dropped is not None
                     else _fail(scoped[0], unit.text, scoped[1]) if scoped is not None
                     else None)
    return found


class _Phrase(NamedTuple):
    prep: str  # "to" of "to the bank"
    stems: frozenset[str]
    literals: tuple[lex.Literal, ...]  # paths and hosts of the phrase ("to new/main.py")
    text: str


class _Act(NamedTuple):
    verb: lex.Token
    surface: str
    stems: frozenset[str]  # content words of its own object
    literals: tuple[lex.Literal, ...]  # anchors and values of its object ("crate 7")
    open: bool  # no explicit object ("Review and approve ...", "send it")
    phrases: tuple[_Phrase, ...] = ()  # recipients, places and destinations after it


_ACTION_OPENERS = frozenset({"please", "then", "also", "just", "now"}) | lex._PERSONAL
_MARKS = " \t`'\"*_"  # what may stand between a verb and the anchor it takes
_PLACES = frozenset({"in", "on", "at", "inside", "within", "under"})  # a frame naming a place
# Prepositions of a recipient, beneficiary, source, place or means after an object.
_COMPLEMENT_HEADS = _PLACES | frozenset({"to", "for", "from", "into", "onto", "with", "near",
                                         "by"})
_OBJECT_KINDS = lex.ANCHOR_KINDS | lex.VALUE_KINDS
_EMPTY_OBJECT = (frozenset(), (), True, ())


def _matched(mine: Sequence[lex.Literal], theirs: Sequence[lex.Literal]) -> bool:
    return all(any(lex.literal_matches(lit, other) for other in theirs) for lit in mine)


def _object(sent: lex.Sentence, first: int, pos: int, hi: int, end: int
            ) -> tuple[frozenset[str], tuple[lex.Literal, ...], bool, tuple[_Phrase, ...]]:
    """The object that opens at token ``first`` (character ``pos``), up to token ``hi`` and
    character ``end``: determiners, content words, anchors and values ("the 2024 report",
    "crate 7", "src/main.py"), rates passed over, then each phrase a preposition opens
    after it with its content words and anchors ("to the bank", "in the drawer", "to
    new/main.py"; a values there, "for 30 days", is left to the value checks). Anchors after
    the last word of a stretch stay in it ("src/a.py and src/b.py"). An object pronoun or
    an empty object leaves the action open; any other function word ends the reading."""
    toks = sent.tokens
    items: list[tuple[int, lex.Token | lex.Literal]] = [(t.start, t) for t in toks[first:hi]]
    items += [(lit.start, lit) for lit in sent.literals if pos <= lit.start < end]
    items.sort(key=lambda item: item[0])
    stems: set[str] = set()
    found: list[lex.Literal] = []
    phrases: list[tuple[str, set[str], list[lex.Literal], int, int]] = []
    for _at, item in items:
        if isinstance(item, lex.Literal):
            if phrases and item.kind in lex.ANCHOR_KINDS:
                phrases[-1][2].append(item)
                phrases[-1] = (*phrases[-1][:4], item.end)
            elif not phrases and item.kind in _OBJECT_KINDS:
                found.append(item)
            continue
        if item.text in slots._OBJECT_PRONOUNS and not phrases:
            return _EMPTY_OBJECT
        if item.content:
            (phrases[-1][1] if phrases else stems).add(item.stem)
            if phrases:
                phrases[-1] = (*phrases[-1][:4], item.end)
        elif item.text in _COMPLEMENT_HEADS and (stems or found):
            phrases.append((item.text, set(), [], item.start, item.end))
        elif item.text not in slots._DETERMINERS:
            break
    if not (stems or any(lit.kind in lex.ANCHOR_KINDS for lit in found)):
        return _EMPTY_OBJECT
    return frozenset(stems), tuple(found), False, tuple(
        _Phrase(prep, frozenset(words), tuple(lits), sent.text[lo:hi])
        for prep, words, lits, lo, hi in phrases if words or lits)


def _clause_like(sent: lex.Sentence, lo: int, hi: int) -> bool:
    """A stretch without an action word whose noun phrase is followed by a word written
    like a verb ("the gateway quiesces", "editors approve drafts", "replicas catch up"):
    a clause whose verb the reader missed, not another object of the action before it."""
    toks = sent.tokens
    seen = False
    for tok in toks[lo:hi]:
        if not tok.content:
            if seen and tok.text not in slots._DETERMINERS:
                return False
            continue
        if seen and (slots._verb(tok) or slots._finite(tok)):
            return True
        seen = True
    return False


def _selects(verb: lex.Token) -> bool:
    """A choice and an instruction to use it keep the same scope."""
    return bool(slots._actions(verb) & slots._CHOSEN_USE or
                slots._CHOOSING.intersection(slots.forms(verb)))


@lru_cache(maxsize=2048)
def _acts(sent: lex.Sentence) -> tuple[_Act, ...]:
    """Each action of ``sent`` with its own object, read on the coordinated stretches of
    the shared action reader (:func:`aitopsy.policy.support_predicates._actions`). A
    stretch without an action word that opens with a word written right before an anchor
    is that word's action on the anchor ("and keep src/current.py", "we retained
    src/prior.py"); any other such stretch is another object of the action before it,
    with its own complements ("Archive the invoices and the receipts", "Mail the letter to
    the bank and the form to the office"), unless it reads like a clause
    (:func:`_clause_like`). A value or anchor right after a joining word opens the stretch
    after it ("and src/utils.py to old/utils.py"). A frame naming a place right after the
    verb ("Build in src/x.py") gives no object. One pass per stretch."""
    toks, text = sent.tokens, sent.text
    stretches = predicates._actions(sent)
    joins = predicates._JOINERS
    # character bounds of each stretch: from the joining word before it, to the one after
    starts = [toks[a.lo - 1].end if a.lo and toks[a.lo - 1].text in joins else toks[a.lo].start
              for a in stretches]
    ends: list[int] = []
    for n in range(len(stretches)):
        if n + 1 == len(stretches):
            ends.append(len(text))
            continue
        k = stretches[n + 1].lo
        while k > stretches[n].hi and toks[k - 1].text in joins:
            k -= 1
        ends.append(toks[k].start)
    out: list[_Act] = []
    for n, act in enumerate(stretches):
        end = ends[n]
        verb, skip = act.verb, len(act.frame.split())
        if out and _selects(out[-1].verb) and out[-1].phrases and (
                (verb is None and toks[act.lo].text in slots._DETERMINERS)
                or (verb == act.lo and act.frame in _PLACES
                    and text[toks[act.lo].start].isupper())):
            # A second option with its own purpose or location can look
            # like a second action ("the local cache for workers").
            read = _object(sent, act.lo, starts[n], act.hi, end)
            if any(p.stems for p in read[3]) and not read[2]:
                out.append(out[-1]._replace(stems=read[0], literals=read[1],
                                            open=False, phrases=read[3]))
                continue
        if verb is None:
            j = act.lo
            while j < act.hi - 1 and toks[j].text in _ACTION_OPENERS:
                j += 1
            nxt = next((lit for lit in sent.literals if lit.start >= toks[j].end), None)
            if (toks[j].content and nxt is not None and nxt.kind in lex.ANCHOR_KINDS
                    and not text[toks[j].end:nxt.start].strip(_MARKS)
                    and (j + 1 >= len(toks) or toks[j + 1].start > nxt.start)):
                verb, skip = j, 0
        if verb is None:
            if out and not _clause_like(sent, act.lo, act.hi):
                read = _object(sent, act.lo, starts[n], act.hi, end)
                # A value after a colon describes the preceding field ("label
                # Category: Fragile"). It is not a second object of the same verb.
                prior = out[-1]
                if (act.lo and text[toks[act.lo - 1].end:starts[n]].strip() == ":"
                        and prior.stems and read[0] and not prior.phrases):
                    out[-1] = prior._replace(stems=prior.stems | read[0],
                                             literals=prior.literals + read[1], phrases=read[3])
                    continue
                out.append(out[-1]._replace(stems=read[0], literals=read[1], open=read[2],
                                            phrases=read[3]))
            continue
        tok = toks[verb]
        read = (_EMPTY_OBJECT if skip and toks[verb + skip].text in _PLACES
                else _object(sent, verb + 1 + skip, toks[verb + skip].end, act.hi, end))
        value = _Act(tok, text[tok.start:tok.end], *read)
        last = toks[act.hi - 1]
        if (len(value.stems) > 1 and not value.phrases and last.text.endswith("ly")
                and last.stem in value.stems and _selects(tok)):
            # A postposed adverb can give the scope instead of a phrase
            # ("use one format locally and another on the server").
            value = value._replace(stems=value.stems - {last.stem}, phrases=(
                _Phrase("manner", frozenset({last.stem}), (), text[last.start:last.end]),))
        out.append(value)
    # Like the role reader: more actions than this are a list, not a clause.
    return tuple(out[:predicates._MAX_PREDICATES])


def _one_action(said: lex.Token, cited: lex.Token) -> bool:
    return bool(set(slots.forms(said)) & set(slots.forms(cited))) or slots._same_action(
        said, cited)


def _holds(mine: _Act, theirs: _Act) -> bool:
    return mine.stems <= theirs.stems and _matched(mine.literals, theirs.literals)


def _carries(phrase: _Phrase, act: _Act) -> bool:
    return any(p.prep == phrase.prep and phrase.stems <= p.stems
               and _matched(phrase.literals, p.literals) for p in act.phrases)


def _moved_phrase(said: _Act, held: Sequence[_Act], theirs: Sequence[_Act]
                  ) -> tuple[str, str] | None:
    """``(stated phrase, cited phrase)`` when every quoted action that holds the object
    gives it another phrase of the same preposition and another quoted action gives the
    stated one ("Mail the letter to the bank and the form to the office" never supports
    "Mail the letter to the office"); ``None`` when one holds them all, or one names no
    such phrase (a phrase written once for a list, or left out)."""
    if any(all(_carries(p, a) for p in said.phrases) for a in held):
        return None
    for phrase in said.phrases:
        if any(_carries(phrase, a) for a in held):
            continue
        # A place that is only an anchor ("in src/x.py") is compared with such places only.
        own = [next((p for p in a.phrases if (p.prep == phrase.prep or
                     (p.prep == "manner" and phrase.prep in _PLACES))
                     and bool(p.stems) == bool(phrase.stems)), None) for a in held]
        if any(p is None for p in own):
            continue
        if any(_carries(phrase, a) for a in theirs if a not in held):
            return phrase.text, own[0].text  # type: ignore[union-attr]
    return None


def _cited_action_problem(unit: lex.Sentence, quotes: Sequence[_Cand]) -> SupportVerdict | None:
    """An action keeps an object the quoted text gives that action (``subject``).

    Separate cited sentences or quotes ("Load the dishwasher. Empty the trash.") and
    actions on files ("Delete src/old.py and keep src/current.py") cite every word of
    a statement that pairs one action with another's object ("Empty the dishwasher.",
    "Keep src/old.py."), so no word is replaced in place. A statement action fails only
    when every quoted action of its verb, or a verb of the same action, names an explicit
    object without it and another quoted action names it, or when the actions that hold
    its object give it another recipient or place (:func:`_moved_phrase`). A shared list,
    a bare verb that shares the next object, an object named again with "it", a place ("in
    src/x.py"), a verb the quotes never state and an object they never name are left to
    the other checks. Only real quotes count: a derived Fold paraphrase never licenses a
    pairing. Cost: each sentence is read once (memoized) and gives at most
    ``_MAX_PREDICATES`` actions, then one comparison per pair of actions.
    """
    mine = [a for a in _acts(unit) if not a.open]
    if not mine:
        return None
    theirs = [a for c in quotes for a in _acts(c.sentence)]
    if len(theirs) < 2:
        return None
    for said in mine:
        same = [a for a in theirs if _one_action(said.verb, a.verb)]
        if not same and slots._actions(said.verb) & slots._CHOSEN_USE:
            same = [a for a in theirs if _selects(a.verb)]
        if not same or any(a.open for a in same):
            continue
        held = [a for a in same if _holds(said, a)]
        if held:
            moved = _moved_phrase(said, held, theirs)
            if moved is not None:
                return _fail("subject", unit.text, moved)
            continue
        split = _split_object(unit, said, same)
        if split is not None:
            return _fail("subject", unit.text, split)
        other = next((a for a in theirs if not _one_action(said.verb, a.verb)
                      and _holds(said, a)), None)
        if other is not None:
            return _fail("subject", unit.text, (said.surface, other.surface))
    return None


def _split_object(unit: lex.Sentence, said: _Act, same: Sequence[_Act]
                  ) -> tuple[str, str] | None:
    """``(word, word)`` when the statement's object joins words that the quoted actions of
    its verb give two different objects ("Give the librarian the catalogue and the
    accountant the ledger" never supports "Give the librarian the ledger"), else ``None``."""
    parts = [a for a in same if said.stems & a.stems][:predicates._MAX_PREDICATES]
    for a in parts:
        for b in parts:
            mine, theirs = (said.stems & a.stems) - b.stems, (said.stems & b.stems) - a.stems
            if a is not b and mine and theirs and said.stems <= a.stems | b.stems:
                words = {t.stem: unit.text[t.start:t.end] for t in unit.tokens}
                return words[min(mine)], words[min(theirs)]
    return None


def _history_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """A discontinued action is not one that never happened, nor the reverse.

    Each clause of a best-aligned cited sentence that says an action stopped ("no
    longer", "not ... anymore") or never happened ("never", "not ever") is compared with
    the statement clauses that share its own words
    (:func:`aitopsy.policy.support_scope.history_clauses`), whatever their voice, word
    order or verb: "We no longer use SHA-1" is not "SHA-1 was never used". A clause the
    statement does not restate is not compared. One best-aligned sentence restated
    without such a change is enough (``subject``, naming the statement's form first).
    """
    mine = scope.history_clauses(unit)
    if not any(c.negative for c in mine):
        return None
    found: tuple[str, ...] | None = None
    for cand in top:
        theirs = scope.history_clauses(cand.sentence)
        clash = None
        # A present absence says nothing about a previous practice. Bind the
        # change to this action, even if a different one in the same sentence
        # really did stop. A deleted "anymore" is a deletion, not a word swap.
        for claim in mine:
            if not claim.negative or not theirs:
                continue
            matches = [_weight(claim.keys & c.keys) for c in theirs]
            best = max(matches)
            if not best:
                continue
            ended = "stopped" in claim.marks
            closest = [c for c, score in zip(theirs, matches, strict=True) if score == best]
            if all(("stopped" in c.marks) != ended for c in closest):
                other = "never" if "never" in claim.marks or any(
                    "never" in c.marks for c in closest) else "not"
                clash = ("no longer", other) if ended else (other, "no longer")
                break
            if ("never" in claim.marks and not any("never" in c.marks for c in closest)
                    and not (lex.instructs(unit) and lex.instructs(cand.sentence))):
                clash = ("never", "not")
                break
        if clash:
            found = found or clash
            continue
        # A present absence does not support a categorical history. Preserve
        # prohibitions like "Do not ship" restated as "Never ship".
        if (any("never" in m.marks for m in mine)
                and not any(c.marks for c in theirs)
                and not (lex.instructs(unit) and lex.instructs(cand.sentence))):
            found = found or ("never",)
            continue
        for idx, clause in enumerate(theirs):
            if not clause.marks:
                continue
            others = set().union(*(o.keys for k, o in enumerate(theirs) if k != idx))
            own = (clause.keys - others) or clause.keys
            claimed = set().union(*(m.marks for m in mine if m.keys & own))
            for cls in sorted(clause.marks):
                opposite = scope.HISTORY_OPPOSED[cls]
                if opposite in claimed and opposite not in clause.marks:
                    clash = (scope.HISTORY_WORDS[opposite], scope.HISTORY_WORDS[cls])
                    break
            if clash is not None:
                break
        if clash is None:
            return None
        found = found or clash
    return _fail("subject", unit.text, found) if found is not None else None


_FORCE_REASONS = {"choice": "condition", "quantifier": "condition", "limit": "condition",
                  "modal": "modality", "position": "direction"}


def _force_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """Choices, strength, quantifiers and position keep their class and their members.

    The statement is compared with each best-aligned *quoted* sentence, read whole
    (:func:`aitopsy.policy.support_force.shift`); an earlier validated claim (a Fold
    paraphrase) never stands in for its quote. One such sentence restated without a shift
    is enough. Runs after every other check, so it never changes the reason of a known
    defect.
    """
    found: force.Shift | None = None
    for cand in top:
        if cand.paraphrase:
            continue
        shift = force.shift(unit, cand.sentence)
        if shift is None:
            return None
        found = found or shift
    if found is None:
        return None
    return _fail(_FORCE_REASONS[found.family], unit.text, found.words)


def _whole_dated_row(unit: lex.Sentence, top: Sequence[_Cand]) -> bool:
    """An exact labelled row keeps its own time and can omit neighbouring rows."""
    claim = unit.text.rstrip(" .").casefold()
    if ":" not in claim:
        return False
    for cand in top:
        text = cand.sentence.text
        if cand.paraphrase or cand.lo or cand.hi < len(text.rstrip(" .")):
            continue
        rows = field_pairs.fields(cand.sentence)
        if len(rows) < 2 or rows[0].start or len({r.label for r in rows}) != len(rows):
            continue
        # Only a complete table of independent assignments. Keep ordinary prose,
        # time qualifiers and a partially cited row under the usual time checks.
        if any(not r.strict or ":" not in text[r.start:r.value[0].start] for r in rows):
            continue
        if any(text[r.end:s.start].strip(" \t|;,/-\u2013\u2014\u2022\u00b7")
               for r, s in pairwise(rows)):
            continue
        last = rows[-1]
        if text[last.end:].strip(" ."):
            continue
        # A file named once at the end can be carried into an earlier row.
        suffix = ""
        if cand.sentence.literals:
            loc = cand.sentence.literals[-1]
            end = last.value[-1].end
            if (loc.kind == "path" and loc.end == last.end
                    and text[end:loc.start].strip().lower() == "in"):
                suffix = text[end:last.end].casefold()
        for row in rows:
            own = text[row.start:row.end].casefold()
            if claim == own or (row is not last and claim == own + suffix):
                return True
    return False


def _selected_schedule(unit: lex.Sentence, cand: _Cand, omitted: str) -> bool:
    """Only the rejected frequency was removed from an explicit schedule choice."""
    sent = cand.sentence
    if cand.paraphrase or cand.lo or cand.hi != len(sent.text):
        return False
    repeats = timing.recurrences(sent.text)
    if len(repeats) != 2:
        return False
    kept, rejected = repeats
    if omitted != rejected.text or sent.text[:kept.end] + sent.text[rejected.end:] != unit.text:
        return False
    return any(c.verb and c.chosen_text == kept.text and c.rejected_text == rejected.text
               for c in assignments._choices(sent))


def _time_problem(unit: lex.Sentence, top: Sequence[_Cand], relevant: Sequence[_Cand]
                  ) -> SupportVerdict | None:
    """A named day, time, date or calendar boundary keeps the order the cited text gives it,
    and a whole time limit is neither dropped nor invented.

    "Send the report by Friday" is not restated as "after Friday", "before Friday",
    "starting Friday", "until Friday", "on Friday" or a bare "Friday", nor the reverse
    (:func:`aitopsy.policy.support_time.changed_order`, ``direction``). The best-aligned
    sentences decide; another relevant cited sentence only for a time they do not name
    ("... from src/sales.py. The deadline is Friday."). Nor is it restated as "Send the
    report", and "Send the report" is not restated with a deadline, a start, a hold, a point
    in time or a window ("within 10 business days") that no best-aligned sentence gives the
    clause the statement restates (:func:`aitopsy.policy.support_time.dropped_or_added`,
    ``condition``): a time another sentence names is compared for its order but never lent
    to the statement. How often the action repeats is held to its clause the same way ("Send
    the report every month" is not "Send the report", nor "on Fridays" "on Friday", nor
    "every other day" "every day"). The quoted sentences decide both: in Fold an earlier
    validated claim (which an earlier build may have admitted with a time or schedule
    dropped or invented) neither excuses a limit its quote states nor lends one its quote
    lacks. Runs after every other check, so it never changes the reason of a known defect.
    """
    changed = timing.changed_order(unit.text, [c.sentence.text for c in top],
                                   [c.sentence.text for c in relevant])
    if changed is not None:
        if _whole_dated_row(unit, top):
            return None
        return _fail("direction", unit.text, changed)
    limit = timing.dropped_or_added(unit, [c.sentence for c in top])
    if limit is not None and _whole_dated_row(unit, top):
        return None
    if limit is not None and limit[0] == "dropped" and len(top) > 1:
        # In "Deadline: Friday. Launch: Monday in a/b.py." the shared file
        # can tie the score of the whole deadline with that of the launch.
        # Compare the field without the file only if it is quoted in full.
        mine = field_pairs.fields(unit)
        if (len(mine) == 1 and mine[0].strict and len(unit.literals) == 1
                and unit.literals[0].kind == "path"):
            end = mine[0].value[-1].end
            field = unit.text[:end].casefold()
            loc = unit.literals[0]
            if (unit.text[end:loc.start].strip().lower() == "in"
                    and not unit.text[loc.end:].strip(" .")):
                complete = next((c.sentence for c in top if not c.paraphrase
                                 and c.lo == 0 and c.hi >= end
                                 and c.sentence.text.casefold().rstrip(" .") == field), None)
                if complete is not None:
                    limit = timing.dropped_or_added(complete, [c.sentence for c in top])
    if limit is not None and limit[0] == "dropped":
        if len(top) == 1 and _selected_schedule(unit, top[0], limit[1]):
            return None
        trimmed = [_undated_heading(unit, c) for c in top]
        if any(t is not c.sentence for t, c in zip(trimmed, top, strict=True)):
            limit = timing.dropped_or_added(unit, trimmed)
    return None if limit is None else _fail("condition", unit.text, limit)


def _quoted_slot_problem(unit: lex.Sentence, top: Sequence[_Cand]) -> SupportVerdict | None:
    """A cited quoted value is not replaced by an unquoted word in the same place.

    'Use the "weekly" policy' never supports "Use the monthly policy": the value's own
    neighbours ("the ... policy") hold a word the cited sentence never used. Omitting the
    value, or keeping it with or without quote marks, is not a substitution. Only a
    single-token value (an option, mode or name) is compared this way: quoted messages
    and headers are routinely paraphrased.
    """
    # A display value can come from an adjacent sentence or an earlier paraphrase.
    # Only the sentence that assigns it can support that spelling in this position.
    for cand in top:
        if cand.paraphrase:
            continue
        sent = cand.sentence
        if sent.text != unit.text:
            for edit in slots.edits(unit, sent):
                if (edit.frame >= 2 and edit.cited and edit.stated
                        and all(w.kind == "word" for w in (*edit.cited, *edit.stated))
                        and slots._literal(sent, edit.cited) and slots._literal(unit, edit.stated)):
                    return _fail("subject", unit.text, (slots._surface(unit, edit.stated[0]),
                                                        slots._surface(sent, edit.cited[0])))
        known = {t.stem for t in sent.tokens}
        for lit in sent.literals:
            if lit.kind != "quoted" or not cand.lo <= lit.start < cand.hi:
                continue
            inner = lit.key[6:]
            if " " in inner or lex.quoted_in(inner, unit.text):
                continue
            for anchor, side in ((_neighbour(sent, lit.start, -1), 1),
                                 (_neighbour(sent, lit.end, 1), -1)):
                if anchor is None:
                    continue
                for pos, tok in enumerate(unit.tokens):
                    if tok.stem != anchor.stem:
                        continue
                    other = _next_content(unit, pos, side)
                    if other is not None and other.stem not in known:
                        return _fail("literal", unit.text,
                                     (inner, unit.text[other.start:other.end]))
    return None


_SLOT_BREAK = re.compile(r"[,;:!?()]|\.(?:\s|$)")


def _neighbour(sent: lex.Sentence, pos: int, side: int) -> lex.Token | None:
    """The nearest content word on one side of ``pos`` in the same clause."""
    ordered = [t for t in sent.tokens if (t.end <= pos if side < 0 else t.start >= pos)]
    edge = pos
    for tok in (reversed(ordered) if side < 0 else ordered):
        lo, hi = (tok.end, edge) if side < 0 else (edge, tok.start)
        if _SLOT_BREAK.search(sent.text[lo:hi]) or any(
                lo <= lit.start < hi for lit in sent.literals):
            return None
        if tok.content:
            return tok
        edge = tok.start if side < 0 else tok.end
    return None


def _next_content(unit: lex.Sentence, idx: int, side: int) -> lex.Token | None:
    """The next content word from ``unit.tokens[idx]`` across function words only."""
    edge = unit.tokens[idx].end if side > 0 else unit.tokens[idx].start
    step = range(idx + 1, len(unit.tokens)) if side > 0 else range(idx - 1, -1, -1)
    for k in step:
        tok = unit.tokens[k]
        lo, hi = (edge, tok.start) if side > 0 else (tok.end, edge)
        if _SLOT_BREAK.search(unit.text[lo:hi]) or any(
                lo <= lit.start < hi for lit in unit.literals):
            return None
        if tok.content:
            return tok
        edge = tok.end if side > 0 else tok.start
    return None


def _state_problem(unit: lex.Sentence, relevant: Sequence[_Cand]) -> SupportVerdict | None:
    """An asserted workflow state (approved, skipped, pending, ...) must be cited."""
    claimed = {cls for cls, neg in lex.states(unit) if not neg}
    if not claimed:
        return None
    cited: set[str] = set()
    for cand in relevant:
        hi = None if cand.paraphrase else cand.hi
        lo = 0 if cand.paraphrase else cand.lo
        cited.update(cls for cls, neg in lex.states(cand.sentence, lo, hi) if not neg)
    missing = sorted(claimed - cited)
    return _fail("state", unit.text, missing) if missing else None


def _same_state_subject(unit: lex.Sentence, mine: settings.Reading, cand: _Cand) -> bool:
    """Resolve a truncated setting name against one complete, unaltered main clause."""
    from aitopsy.policy import support_main_clause

    sent = cand.sentence
    if cand.retracted or cand.paraphrase or cand.lo or cand.hi != len(sent.text):
        return False
    readings = settings.readings(sent)
    if len(readings) != 1:
        return False
    source = readings[0]
    if (source.axis != mine.axis or source.positive != mine.positive
            or source.word != mine.word or source.required != mine.required):
        return False
    span = support_main_clause.omitted_description(unit, sent)
    if span is not None:
        return not span[0] <= source.start < span[1]
    return slots.short_form(unit, sent)


def _setting_state_problem(unit: lex.Sentence, top: Sequence[_Cand],
                           relevant: Sequence[_Cand]) -> SupportVerdict | None:
    """Each setting keeps the state the cited text gives it, wherever the clause stands.

    "only when retries are enabled" never supports "only when retries are disabled", nor
    "only when caching is enabled" (:mod:`aitopsy.policy.support_states`).
    """
    mine = settings.readings(unit)

    # A previous worker's paraphrase cannot authorize a different state.
    def cited(cands: Sequence[_Cand]) -> list[settings.Reading]:
        return [r for c in cands for r in settings.within(
            settings.readings(c.sentence), c.lo, c.hi)]

    if mine:
        swap = settings.conflict(mine, cited(top), cited(relevant))
        if swap and not (len(mine) == 1 and len(top) == 1
                         and _same_state_subject(unit, mine[0], top[0])):
            return _fail("state", unit.text, swap)
    # A shorter statement can select one fact from a list of independent
    # facts. A list of conditions on the same instruction must stay intact.
    if top and all(settings.missing_condition(mine, c.sentence) for c in top):
        return _fail("condition", unit.text)
    return None


def _quoted_condition(unit: lex.Sentence, quotes: Sequence[_Cand]) -> bool:
    """Keep the original conditional wording, including what each outcome qualifies."""
    if not unit.conditional:
        return False

    def outcomes(sent: lex.Sentence) -> list[scope.OutcomeClause]:
        return [c for c in scope.outcome_clauses(sent, False) if c.worded]

    for candidate in quotes:
        source = candidate.sentence
        if (candidate.retracted or candidate.paraphrase or not source.conditional
                or candidate.lo or candidate.hi != len(source.text)):
            continue
        if unit.text == source.text:
            return True
        # A pause before the last clause may be written or left implicit.
        # Only one comma can differ. Check the outcome subjects and senses too.
        longer, shorter = sorted((source.text, unit.text), key=len, reverse=True)
        prefix, comma, tail = longer.rpartition(", ")
        if comma and prefix + " " + tail == shorter and outcomes(unit) == outcomes(source):
            return True
    return False


def _asserted_outcomes(cands: Sequence[_Cand]) -> list[tuple[bool, bool, bool]]:
    """Outcome terms of every plainly asserted clause ("Please fix X, Y moved" -> Y moved)."""
    out: list[tuple[bool, bool, bool]] = []
    for cand in cands:
        if cand.sentence.question or cand.sentence.hedged or cand.sentence.conditional:
            continue
        for part in lex.clauses(cand.sentence.text):
            clause = lex.analyse(part, evidence=True)
            if clause.asserted:  # an instruction names outcomes without reporting them
                out.append(lex.outcome_terms(clause, evidence=True,
                                             instruction=lex.instructs(clause)))
    return out


def _check_outcome(unit: lex.Sentence, relevant: list[_Cand], top: list[_Cand],
                   text: str) -> SupportVerdict:
    """A claimed success needs a reported success, a claimed change a reported change.

    A reported change ("I updated the loader") never proves that something passes or
    works, and a skipped or pending step never proves either; nor does a testing
    instruction ("Use 3 failing tests", "Make the tests pass") report a result.
    """
    if unit.question or unit.hedged or lex.instructs(unit):
        return SUPPORTED  # prescriptions and questions assert no result
    success, failure, completion = lex.outcome_terms(unit)
    if not (success or failure or completion):
        return SUPPORTED
    asserted = _asserted_outcomes(relevant)
    if success and not any(s for s, _f, _c in asserted):
        return _fail("outcome", text)
    if completion and not any(s or c for s, _f, c in asserted):
        return _fail("outcome", text)
    if success:
        top_terms = [lex.outcome_terms(c.sentence, instruction=lex.instructs(c.sentence))
                     for c in top if c.sentence.asserted]
        if any(f and not s for s, f, _c in top_terms) or (
                lex.universal(unit.text) and any(f for _s, f, _c in asserted)):
            return _fail("outcome_conflict", text)
    if failure and not success and not any(f for _s, f, _c in asserted):
        conflict = any(s for s, _f, _c in asserted)
        return _fail("outcome_conflict" if conflict else "outcome", text)
    return SUPPORTED


def _weight(keys: set[str] | frozenset[str]) -> int:
    """Shared subject words count once, shared values ("2 failed", 'archive') twice."""
    return sum(2 if ":" in key else 1 for key in keys)


def _compatible(mine: scope.OutcomeClause, theirs: scope.OutcomeClause) -> bool:
    if theirs.void:
        return False
    if mine.success:
        return theirs.success
    if mine.failure:
        return theirs.failure
    return theirs.success or theirs.completion


def _opposite(mine: scope.OutcomeClause, theirs: scope.OutcomeClause) -> bool:
    if theirs.void:
        return False
    return bool((mine.success and theirs.failure and not theirs.success)
                or (mine.failure and theirs.success and not theirs.failure))


def _bound_outcome_problem(unit: lex.Sentence, relevant: Sequence[_Cand]
                           ) -> SupportVerdict | None:
    """Each claimed outcome is the one reported for the same subject.

    Every cited clause that names an outcome (reported, expected, planned or attributed)
    is a candidate; the one whose subject the claimed clause matches best decides:
    first by words no other cited clause has ("exporter"), then by the words right before
    the outcome, then by all shared words. A best match with the opposite outcome is a
    conflict; one that reports none ("I expect the exporter checks to pass", "the audit
    backfill is planned") supports no outcome. A tie between opposite outcomes supports
    only a statement that is itself partial or mixed ("some checks passed and some
    failed").
    """
    if unit.question or unit.hedged or lex.instructs(unit):
        return None
    claimed = [c for c in scope.outcome_clauses(unit, False)
               if c.worded and not c.void and (c.success or c.failure or c.completion)]
    if not claimed:
        return None
    found: dict[scope.OutcomeClause, None] = {}
    for cand in relevant:
        sent = cand.sentence
        quiet = cand.retracted or sent.question or sent.hedged or sent.conditional
        for clause in scope.outcome_clauses(sent, True):
            if not (clause.worded or clause.void):
                continue
            found[clause._replace(void=True) if quiet else clause] = None
    theirs = list(found)
    if not theirs:
        return None
    seen: dict[str, int] = {}
    for clause in theirs:
        for key in clause.items:
            seen[key] = seen.get(key, 0) + 1
    mixed = any(c.success for c in claimed) and any(c.failure for c in claimed)
    for mine in claimed:
        ranks = [(_weight({k for k in mine.items & c.items if seen[k] == 1}),
                  _weight(mine.head & c.head), _weight(mine.items & c.items)) for c in theirs]
        best = max(ranks)
        if not any(best):
            continue
        group = [c for c, rank in zip(theirs, ranks, strict=True) if rank == best]
        ok = any(_compatible(mine, c) for c in group)
        bad = any(_opposite(mine, c) for c in group)
        if ok and not (bad and not (mine.partial or mixed)):
            continue
        return _fail("outcome_conflict" if bad else "outcome", unit.text)
    return None


def check_support(
    statement: str,
    evidence: Iterable[Evidence | str],
    *,
    summary: bool = False,
    allow_question: bool = False,
) -> SupportVerdict:
    """Check every sentence of ``statement`` against ``evidence`` (see module docstring).

    ``summary=True`` applies the stricter summary relevance (two shared content words
    with a single evidence item); ``allow_question`` admits an open question (Fold
    ``OPEN_MYSTERY``) as a statement.
    """
    items = [e if isinstance(e, Evidence) else Evidence(str(e)) for e in evidence]
    items = [e for e in items if isinstance(e.text, str) and e.text.strip()]
    if not any(not e.paraphrase for e in items):
        return _fail("empty_evidence")
    cands = _candidates(items)
    cited = slots.Vocabulary.of(c.sentence for c in cands)
    # One wording per term: an established or quote-defined abbreviation is read in the
    # quoted wording of the same term ("MFA" cited as "multi-factor authentication").
    quotes = [e.text for e in items if not e.paraphrase]
    for text in _units(statement or ""):
        read = abbreviations.canonical(text, quotes)
        if read is None:
            return _fail("name", text)
        read = _rate_wording(read, cands)
        read = _requirement_wording(read, cands)
        verdict = _check_unit(read, cands, summary=summary, allow_question=allow_question,
                              cited=cited)
        if not verdict:
            return replace(verdict, unit=text) if verdict.unit == read != text else verdict
    return SUPPORTED


def supports(statement: str, evidence: Iterable[Evidence | str], **kwargs: bool) -> bool:
    return check_support(statement, evidence, **kwargs).supported


_FLAT_STRIP = re.compile(r"[*_`\"]+")


def _flat(text: str) -> str:
    value = _FLAT_STRIP.sub("", lex.normalize(text)).casefold()
    return " ".join(value.split()).rstrip(" .!;:,")


def verbatim_assertion(statement: str, evidence: Iterable[Evidence]) -> bool:
    """Every sentence is a complete, plainly asserted sentence of a cited excerpt.

    This is the bar for ``human_verified``: the cited excerpt covers the whole sentence
    (not a fragment that drops a negation or condition), the sentence is neither a
    question, a hedge nor a condition, and the support check passes. A labelled
    rationale or any synthesized wording is a paraphrase, never a verified statement.
    """
    items = [e for e in evidence if not e.paraphrase and e.text.strip()]
    lines = [ln for ln in (statement or "").splitlines() if ln.strip()]
    if not items or not lines or any(_LABEL_RE.match(_BULLET_RE.sub("", ln)) for ln in lines):
        return False
    units = statement_units(statement)
    if not units:
        return False
    for unit in units:
        flat = _flat(unit)
        if not flat:
            continue
        if not any(_complete_sentence(flat, item) for item in items):
            return False
    return check_support(statement, items).supported


def _complete_sentence(flat: str, item: Evidence) -> bool:
    if flat not in _flat(item.text):
        return False
    ctx, _off = _locate(item)
    if _flat(ctx) == flat:
        return not any(s.question or s.hedged or s.conditional for s in lex.sentences(ctx))
    for a, b in lex.sentence_bounds(ctx):
        if _flat(ctx[a:b]) == flat:
            sent = lex.analyse(ctx[a:b])
            return not (sent.question or sent.hedged or sent.conditional)
    return False


_CORRECTION_START = re.compile(
    r"(?i)^\W*(?:no\b|nope\b|actually\b|correction\b|wrong\b|not\b|instead\b|rather\b|"
    r"it(?:'s| is) (?:actually )?|that(?:'s| is) (?:wrong|incorrect|not)|use\b|make it\b|"
    r"change (?:it|that) to\b|(?:it )?should be\b)"
)
_CORRECTION_ANYWHERE = re.compile(r"(?i)\b(?:not|instead of|rather than)\b")


def short_correction(text: str) -> bool:
    """A complete, short, explicit typed technical correction ("No, use port 6432.").

    It must be plain (no question or hedge), name a hard technical literal and use a
    correction form. Arbitrary short fragments never qualify.
    """
    flat = " ".join(lex.normalize(text).split())
    if not flat or len(flat) > 240 or len(flat.split()) > 25:
        return False
    if not (_CORRECTION_START.match(flat) or _CORRECTION_ANYWHERE.search(flat)):
        return False
    analysed = lex.sentences(flat)
    if not analysed or any(s.question or s.hedged or s.conditional for s in analysed):
        return False
    return any(s.literals for s in analysed)


def short_statement(text: str) -> bool:
    """A complete, short, plain typed technical statement that may be quoted whole.

    Either an explicit correction (:func:`short_correction`) or a file path together with
    a value ("Set src/cache.py timeout to 45s.") or with an instruction and its object
    ("Never use src/cache.py on Windows."). Questions, hedges, conditions, bare paths and
    an instruction without an object ("Fix src/cache.py.") never qualify. Callers must
    also require the whole typed turn, so a fragment of a longer turn never qualifies.
    """
    if short_correction(text):
        return True
    flat = " ".join(lex.normalize(text).split())
    if not flat or len(flat) > 240 or len(flat.split()) > 25:
        return False
    analysed = lex.sentences(flat)
    if not analysed or len(analysed) > 2 or any(
            s.question or s.hedged or s.conditional for s in analysed):
        return False
    literals = [lit for s in analysed for lit in s.literals]
    if not any(lit.kind == "path" for lit in literals):
        return False
    if any(lit.kind != "path" for lit in literals):
        return True
    instructed = [s for s in analysed if s.directive or s.request]
    return any(any(t.content for t in s.tokens[1:]) for s in instructed)


_REPLY_DENIAL = re.compile(
    r"(?i)^\W*(?:"
    r"(?:that|this|it)(?:'s|\s+is|\s+was)\s+(?:(?:all|completely|totally|just|still|simply)\s+)?"
    r"(?:wrong|incorrect|false|untrue|not (?:true|right|correct|it|working)|a hallucination|"
    r"made up)\b"
    r"|wrong\b|incorrect\b|not true\b|not right\b|you(?:'re|\s+are) wrong\b"
    r"|that (?:didn't|did not|doesn't|does not) work\b"
    r"|(?:it|that|this|the \w+) (?:still|also) (?:fails|failed|breaks|broke|crashes|errors)\b"
    r"|scratch that\b|ignore (?:that|this)\b)"
)
_REPLY_NO = re.compile(
    r"(?i)^\W*(?:no|nope|nah)\b(?!\s+(?:problem|worries|thanks|thank|need|rush|hurry|doubt|"
    r"matter|idea|pressure)\b)"
)
_REPLY_CLEAN = re.compile(
    r"(?i)no (?:more )?(?:errors|issues|failures|problems|regressions)"
    r"(?: here| observed| found| detected)?(?:, (?:go ahead|thanks|keep going))?[.!]*"
)


def reply_contests(reply: str, replied_to: str = "") -> bool:
    """A typed reply that opens by denying the turn it answers ("no, that is wrong").

    A bare "no" counts only when ``replied_to`` does not end with a question, where it is
    an answer rather than a denial ("Should I also update the README?" - "No.").
    """
    text = lex.normalize(reply or "")
    if _REPLY_DENIAL.match(text):
        return True
    m = _REPLY_NO.match(text)
    if m is None:
        return False
    if _REPLY_DENIAL.match(text[m.end():].lstrip(" ,.!:;-")):
        return True
    said = lex.sentences(replied_to) if (replied_to or "").strip() else []
    if said and said[-1].question:
        return False
    # "No errors." confirms a reported pass, but can dispute a reported failure.
    # Require the entire reply to be unambiguous and keep mixed outcomes on hold.
    if said and _REPLY_CLEAN.fullmatch(text.strip()):
        outcomes = [lex.outcome_terms(sentence) for sentence in said]
        if outcomes[-1][0] and not any(failed for _, failed, _ in outcomes):
            return False
    return True


_ADDITION = re.compile(r"(?i)\b(?:also|too|as well|in addition)\b")
FOLLOWUP_TURNS = 4  # turns read after a typed quote to find the author's next typed message


def self_corrects(later: str, earlier: str) -> bool:
    """``later`` (the author's next typed message) explicitly withdraws ``earlier``.

    It must open with an explicit self-correction ("Actually no", "Wait, no", "On second
    thought", "Scratch that"). A reply can replace an instruction without repeating
    its file or its old value. An explicit denial must concern the earlier assertion.
    A different file, an unrelated denial or an addition alone withdraws nothing.
    """
    text = lex.correction_body(later)
    if text is None:
        return False
    said, fix = lex.sentences(earlier or ""), lex.sentences(text)
    paths = {lit.key for s in said for lit in s.literals if lit.kind == "path"}
    named = {lit.key for s in fix for lit in s.literals if lit.kind == "path"}
    if paths and named and paths.isdisjoint(named):
        return False
    denied = {k for s in fix for k, neg in s.content().items() if neg}
    if denied:
        return any(k in denied and not neg for s in said for k, neg in s.content().items())
    if _ADDITION.search(text):
        return False
    if paths & named:
        return True
    return not named and any(s.directive or intent.commanded(s) for s in said)


def withdrawn_by_followup(quote: str, following: Iterable[tuple[str, str, str]]) -> bool:
    """A typed ``quote`` whose author's next typed message (:func:`self_corrects`) undoes it.

    ``following`` holds ``(author_kind, message_kind, text)`` of the turns right after the
    quoted one, in order. Only the first :data:`FOLLOWUP_TURNS` are read; assistant and
    other turns in between are skipped and the first typed turn decides.
    """
    for k, (author, kind, text) in enumerate(following):
        if k >= FOLLOWUP_TURNS:
            return False
        if author == "human_typed":
            return kind == "text" and self_corrects(text, quote)
    return False


def _row_value(row: object, key: str) -> str:
    if isinstance(row, Mapping):
        value = row.get(key)
    else:
        keys = row.keys() if hasattr(row, "keys") else ()
        value = row[key] if key in keys else None  # type: ignore[index]
    return value if isinstance(value, str) else ""


def fold_evidence(rows: Iterable[object]) -> list[Evidence]:
    """Fold candidates as evidence: each quote proves values, each claim is a paraphrase.

    Map already checked every claim against its quote. A row without a quote (a legacy
    or hand-built input) falls back to its claim as the evidence, so the Fold text is
    still held to the values and polarity it was given.
    """
    items: list[Evidence] = []
    for row in rows:
        quote, claim = _row_value(row, "quote"), _row_value(row, "claim")
        if quote.strip():
            items.append(Evidence(quote))
            if claim.strip():
                items.append(Evidence(claim, paraphrase=True))
        elif claim.strip():
            items.append(Evidence(claim))
    return items


def fold_text_support(kind: str, text: object, rows: Iterable[object]) -> SupportVerdict:
    """Support of a model-written Fold ``text`` by its own input candidates only.

    Integration point for :func:`aitopsy.pipeline.fold_checks.supported_op` and proposal
    salvage. Non-text ops (``NOOP``/``RESOLVE_MYSTERY`` without text) pass.
    """
    if not isinstance(text, str) or not text.strip():
        return SUPPORTED
    return check_support(text, fold_evidence(rows), allow_question=kind == "OPEN_MYSTERY")


def support_literals(claim: str, quote: str) -> list[str]:
    """Hard literals shared by ``claim`` and ``quote`` (usable as C4 anchors)."""
    quoted = lex.hard_literals(quote, evidence=True)
    return list(dict.fromkeys(
        lit.surface for lit in lex.hard_literals(claim)
        if any(lex.literal_matches(lit, e) for e in quoted)))


def success_evidence(text: str) -> bool:
    """A direct success or completion report still stands at the end of the excerpt."""
    reported = False
    for sent in lex.sentences(text, evidence=True):
        if lex.retracts(sent.text):
            reported = False
        if not sent.asserted or scope.denied_regions(sent.text):
            continue
        # A leading verb can also be the subject of a result ("Test passed").
        if lex.instructs(sent) and not re.match(
            r"(?i)^\W*(?:test|check|run|make|export|install|build)\s+"
            r"(?:passed|failed|succeeded|completed|finished|broke)\b", sent.text,
        ):
            continue
        outcomes = scope.outcome_clauses(sent, evidence=False)
        if any(c.worded and c.void for c in outcomes):
            continue
        success, failure, completion = lex.outcome_terms(sent)
        if failure or any(c.partial and c.worded for c in outcomes):
            reported = False
        elif success or completion:
            reported = True
    return reported


__all__ = [
    "CLAIM_COVERAGE",
    "REASONS",
    "SUMMARY_COVERAGE",
    "SUPPORTED",
    "Evidence",
    "SupportVerdict",
    "check_support",
    "fold_evidence",
    "fold_text_support",
    "reply_contests",
    "self_corrects",
    "short_correction",
    "short_statement",
    "statement_units",
    "success_evidence",
    "support_literals",
    "supports",
    "verbatim_assertion",
    "withdrawn_by_followup",
]
