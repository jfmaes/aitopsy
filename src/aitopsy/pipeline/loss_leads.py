"""Bounded, verifiable visible leads for documents held under the current grounding policy.

Older runs compiled documents whose only citation is a turn the current policy no longer
accepts as evidence (most often private reasoning). Such a document is *held*: it is not
deleted and not delivered. A held document has a **lead** when its own statement is said,
verbatim and plainly asserted, by an independently visible turn of the **same frozen
unit** (same run, conversation version and 50-turn segment) as its original citation.

What may support a lead (everything else is never read as support):

* the run's pinned version of the conversation (digest-verified), or for a run planned
  before pins the live projection only while it still carries the run's frozen revision;
  a later edit, a newer live version or text appended after the run never counts;
* a ``human_typed`` / ``human_pasted`` / ``assistant`` turn of kind ``text`` / ``code`` /
  ``diff`` whose lane does not exceed the document's lane and that is neither suppressed,
  restricted, personal (the shared identity policy over the *complete* turn), nor
  contested by the user's immediately following typed reply;
* the cited sentence(s) must equal the statement's sentences after normalization and
  pass :func:`aitopsy.policy.support.verbatim_assertion` (no question, hedge, condition,
  negating frame or retraction around it).

The original (hidden) citation is never quoted, searched or used as a key: matching uses
only the document's own generated statement. Profile documents, memory maps and statements
without a hard technical literal are never recovered. Work per document is bounded by its
unit (at most one segment of turns per cited conversation), so the review stays linear in
the number of held documents.

When no verbatim lead exists, a document whose hold allows it (``paraphrase=True``: every
lead rule except a statement that failed its own support check) may instead get a
review-only ``paraphrase_review`` outcome: the same frozen unit restates the statement in
the conservative, lexical sense of :mod:`aitopsy.pipeline.loss_paraphrase`. That outcome
replaces the document's other lead outcome (each held document still has exactly one) and
never counts as verified.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_history import pin_row, pinned_turn_range
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.pipeline import loss_paraphrase
from aitopsy.policy import support_lex as lex
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.support import Evidence, reply_contests, statement_units, verbatim_assertion
from aitopsy.policy.taint import lane_of

LEAD_RULES = frozenset({
    "grounding.thinking", "grounding.multi_turn", "grounding.source", "grounding.unsupported",
    "grounding.unresolved",
})
OUTCOMES = (
    "verified", "paraphrase_review", "rejected_wording", "no_visible_match", "no_visible_turn",
    "unpinned", "blocked", "skipped_profile", "skipped_memory_map", "skipped_nontechnical",
)
QUOTABLE_AUTHORS = frozenset({"human_typed", "human_pasted", "assistant"})
VISIBLE_KINDS = frozenset({"text", "code", "diff"})
MAX_TURN_CHARS = 200_000  # longer turns are not scanned for leads (counted as no match)
MAX_REFS = 3
NEAR_MATCH = 0.6
_STRIP = re.compile(r"[*_`\"]+")
_WORD = re.compile(r"[a-z0-9_./:-]{3,}")
_DENIAL = re.compile(
    r"(?i)\b(?:wrong|incorrect|false|untrue|mistaken|mistake|not true|outdated|obsolete|"
    r"retract(?:ed)?|withdrawn|ignore (?:that|this)|scratch that|never ?mind)\b")


@dataclass(frozen=True, slots=True)
class Lead:
    outcome: str
    refs: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()  # author kind of each supporting turn (same order)


def flat(text: str) -> str:
    """Normalized comparison form of one sentence (the support policy's verbatim form)."""
    value = _STRIP.sub("", lex.normalize(text or "")).casefold()
    return " ".join(value.split()).rstrip(" .!;:,")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(flat(text)))


class FrozenUnits:
    """Frozen turns and segment bounds of one run, read one conversation at a time."""

    def __init__(self, board: sqlite3.Connection, proj: sqlite3.Connection | None,
                 run_id: str) -> None:
        self.board, self.proj, self.run_id = board, proj, run_id
        self._conv: str | None = None
        self._turns: dict[int, Mapping[str, Any]] | None = None
        self._lane: PrivacyLane | None = None
        self._project: str | None = None
        self._segments: list[tuple[int, int]] = []

    def load(self, conv: str) -> None:
        if conv == self._conv:
            return
        self._conv, self._turns, self._lane, self._project = conv, None, None, None
        self._segments = [(int(r[0]), int(r[1])) for r in self.board.execute(
            "SELECT turn_start, turn_end FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
            "ORDER BY segment_idx", (self.run_id, conv))]
        if self.proj is None:
            return
        try:
            pin = pin_row(self.board, self.run_id, conv)
            if pin is not None:
                rows = pinned_turn_range(self.proj, str(pin[0]), 0, int(pin[4]) - 1,
                                         binding=(pin, conv))
                live = [lane_of(r[0]) for r in self.proj.execute(
                    "SELECT privacy_lane FROM projection_turns WHERE conv_id = ?", (conv,))]
                self._turns = {int(t["turn_index"]): t for t in rows}
                self._lane = PrivacyLane.strictest(lane_of(pin[3]), *live)
                self._project = str(pin[2]) if pin[2] else None
                return
            self._turns, self._lane = self._legacy(conv)
            if self._turns is not None:
                row = self.board.execute(
                    "SELECT project_key FROM conversations WHERE conv_id = ?", (conv,)).fetchone()
                self._project = str(row[0]) if row is not None and row[0] else None
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            self._turns, self._lane, self._project = None, None, None

    def _legacy(self, conv: str) -> tuple[dict[int, Mapping[str, Any]] | None,
                                          PrivacyLane | None]:
        """A pre-pin run: the live projection only while it is provably the frozen version."""
        frozen = self.board.execute(
            "SELECT MIN(source_rev), MAX(source_rev) FROM segment_ledger WHERE run_id = ? "
            "AND conv_id = ?", (self.run_id, conv)).fetchone()
        if frozen is None or frozen[0] is None or frozen[0] != frozen[1]:
            return None, None
        assert self.proj is not None
        rows = self.proj.execute(
            "SELECT turn_index, author_kind, message_kind, text, source_revision, privacy_lane "
            "FROM projection_turns WHERE conv_id = ? ORDER BY turn_index", (conv,)).fetchall()
        if not rows or {str(r[4]) for r in rows} != {str(frozen[0])}:
            return None, None
        turns = {int(r[0]): {"turn_index": int(r[0]), "author_kind": str(r[1]),
                             "message_kind": str(r[2] or "text"), "text": str(r[3])}
                 for r in rows}
        return turns, PrivacyLane.strictest(*(lane_of(r[5]) for r in rows))

    def unit(self, conv: str, turn: int) -> tuple[int, int] | None:
        """Half-open ``[start, end)`` of the frozen segment holding ``turn``."""
        self.load(conv)
        return next(((a, b) for a, b in self._segments if a <= turn < b), None)

    def turns(self, conv: str) -> tuple[dict[int, Mapping[str, Any]] | None, PrivacyLane | None]:
        self.load(conv)
        return self._turns, self._lane

    def project(self, conv: str) -> str | None:
        """The single project the frozen version records (``None``: none or several)."""
        self.load(conv)
        return self._project


def _digest(turn: Mapping[str, Any]) -> str:
    """A frozen turn's full-text digest (a pre-pin live row carries none: computed)."""
    stored = turn.get("text_hash")
    return str(stored) if stored else text_digest(str(turn.get("text") or ""))


def technical(statement: str) -> bool:
    """At least one hard literal (path, value, version, flag, identifier ...) to match."""
    try:
        return bool(lex.hard_literals(statement))
    except Exception:  # an unparseable statement is never recovered
        return False


def _window(units: Sequence[str], text: str) -> tuple[int, int] | None:
    """The smallest span of whole sentences of ``text`` equal to every statement sentence."""
    if len(text) > MAX_TURN_CHARS:
        return None
    sentences = [(a, b, flat(text[a:b])) for a, b in lex.sentence_bounds(text)]
    used: set[int] = set()
    spans: list[tuple[int, int]] = []
    for unit in units:
        hit = next((k for k, (_a, _b, f) in enumerate(sentences) if f == unit and k not in used),
                   None)
        if hit is None:
            return None
        used.add(hit)
        spans.append(sentences[hit][:2])
    lo, hi = min(a for a, _b in spans), max(b for _a, b in spans)
    # A frame or a retraction around the sentence turns it into a quotation, not a fact.
    before = [f for a, b, f in sentences if b <= lo][-1:]
    after = [f for a, b, f in sentences if a >= hi][:1]
    if any(f.endswith(":") or _DENIAL.search(f) for f in before):
        return None
    if any(_DENIAL.search(f) or lex.retracts(f) for f in after):
        return None
    if text[max(0, lo - 2):lo].rstrip().endswith(":"):
        return None
    return lo, hi


def find_lead(
    units: FrozenUnits,
    guard: Any,
    *,
    aid: str,
    statement: str,
    document: str,
    lane: PrivacyLane,
    cited: Iterable[str],
    personal: Any,
    paraphrase: bool = False,
    project: str | None = None,
    cache: loss_paraphrase.TurnCache | None = None,
) -> Lead:
    """One held document's lead outcome (:data:`OUTCOMES`) and its verified SpanRefs.

    ``paraphrase`` allows a review-only ``paraphrase_review`` outcome (with its own refs)
    when no verbatim lead exists; ``project`` is the document's project, the only one a
    paraphrase excerpt may be frozen in.
    """
    if aid.startswith("ar_mm_"):
        return Lead("skipped_memory_map")
    if identity_claim(document):  # the generated title and statement, never the evidence
        return Lead("skipped_profile")
    if not statement.strip() or not technical(statement):
        return Lead("skipped_nontechnical")
    sentences = [flat(u) for u in statement_units(statement)]
    sentences = [s for s in sentences if s]
    if not sentences:
        return Lead("skipped_nontechnical")
    wanted = _words(statement)
    scopes: dict[str, set[int]] = {}
    for raw in cited:
        try:
            ref = SpanRef.parse(raw)
        except AitopsyError:
            continue
        span = units.unit(ref.conv_id, ref.turn_start)
        if span is None:
            continue
        own = scopes.setdefault(ref.conv_id, set())
        own.update(t for t in range(span[0], span[1])
                   if not ref.turn_start <= t <= ref.turn_end)  # never the cited turn itself
    if not scopes:
        return Lead("unpinned")
    found: list[str] = []
    authors: list[str] = []
    readable: list[loss_paraphrase.Scope] = []
    seen_turn = near = blocked = frozen = False
    for conv in sorted(scopes):
        if guard.conversation_blocked(units.board, conv):
            blocked = True
            continue
        turns, frozen_lane = units.turns(conv)
        if turns is None or frozen_lane is None:
            continue
        frozen = True
        if frozen_lane.rank > lane.rank:
            blocked = True
            continue
        held = guard.repeats(units.board, conv, units.proj)
        if held.refused:  # withdrawn text that cannot be proven: nothing of it is read
            blocked = True
            continue
        if not held.empty:  # a withdrawn turn's full text, current or of this frozen version
            held = held.version({i: _digest(t) for i, t in turns.items()
                                 if held.withdrawn(i) or held.cites(i)})
            # Both exact and paraphrase searches use the surrounding message to
            # judge an excerpt. Do not use a withdrawn message as that context.
            scopes[conv] = {i for i in scopes[conv] if i in turns and not held.cites(i)
                            and not held.withholds_turn(_digest(turns[i]))}
        readable.append(loss_paraphrase.Scope(conv, turns, frozenset(scopes[conv]),
                                              units.project(conv)))
        for idx in sorted(scopes[conv]):
            turn = turns.get(idx)
            if (turn is None or str(turn.get("author_kind")) not in QUOTABLE_AUTHORS
                    or str(turn.get("message_kind") or "text") not in VISIBLE_KINDS):
                continue
            text = str(turn.get("text") or "")
            if not text.strip() or guard.turns_blocked(conv, idx, idx) or personal(text):
                continue
            seen_turn = True
            window = _window(sentences, text)
            if window is None:
                if wanted and len(wanted & _words(text)) / len(wanted) >= NEAR_MATCH:
                    near = True
                continue
            lo, hi = window
            excerpt = text[lo:hi]
            if not verbatim_assertion(statement, [Evidence(
                    excerpt, context=text, offset=lo, author=str(turn.get("author_kind")))]):
                near = True
                continue
            reply = turns.get(idx + 1)
            if (reply is not None and str(reply.get("author_kind")) == "human_typed"
                    and str(reply.get("message_kind") or "text") == "text"
                    and reply_contests(str(reply.get("text") or ""), excerpt)):
                near = True
                continue
            ref = SpanRef.from_text(conv, idx, idx, text, lo, hi).format()
            if guard.ref_blocked(units.board, ref) or held.withholds_span(
                    SpanRef.parse(ref), [_digest(turn)]):
                continue
            found.append(ref)
            authors.append(str(turn.get("author_kind")))
            if len(found) >= MAX_REFS:
                break
        if len(found) >= MAX_REFS:
            break
    if found:
        return Lead("verified", tuple(found), tuple(authors))
    if paraphrase and seen_turn and readable and project:
        hit = loss_paraphrase.find_paraphrase(
            units.board, guard, statement=statement, project=project, scopes=readable,
            personal=personal, cache=cache)
        if hit is not None:
            return Lead(loss_paraphrase.OUTCOME, *hit)
    if not frozen:
        return Lead("blocked" if blocked else "unpinned")
    if near:
        return Lead("rejected_wording")
    if not seen_turn:
        return Lead("blocked" if blocked else "no_visible_turn")
    return Lead("no_visible_match")


__all__ = [
    "LEAD_RULES",
    "MAX_REFS",
    "OUTCOMES",
    "FrozenUnits",
    "Lead",
    "find_lead",
    "flat",
    "technical",
]
