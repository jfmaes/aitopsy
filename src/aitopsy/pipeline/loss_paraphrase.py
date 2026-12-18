"""Review-only paraphrase leads for documents held under the current grounding policy.

A held document (:mod:`aitopsy.pipeline.loss_leads`) whose own statement is not said
verbatim in its frozen unit may still be *restated* there, for example "For validation,
always split the imports in src/mailer.py into chunks of 42 rows." for the statement "Always
split the imports in src/mailer.py into chunks of 42 rows for validation." Such an excerpt
is a lead for a person to review (``paraphrase_review``), never a verified lead and never
a fact. The match below is conservative and lexical: it shows that the same words, values
and qualifiers were plainly said in a visible turn, not that the two sentences mean the
same thing, and not that either is true. The document stays held and nothing is written.

A window is one complete sentence, or up to as many consecutive complete sentences of one
turn as the statement has (at most three, at most 600 characters, one paragraph). It is a
paraphrase only when every check holds:

* **the same words**: the same hard literals (kind and canonical value, counted), the same
  content stems, the same exact-case identifiers and the same negation, quantifier,
  limitation, condition, order and modal words. Only the order may differ, and only by
  one moved phrase (the rest keeps its order), so a scrambled subject never matches;
* **plainly stated** on both sides: no question, hedge, condition, plan or request
  ("let's", "I will", "please", "can you" ...); in the window also no list item, heading,
  quotation line or table row, no code, command or prompt, no hidden character and no
  secret or personal data;
* **the shared support check passes in both directions**
  (:func:`aitopsy.policy.support.check_support`): values, polarity, limits, conditions,
  roles, direction, modality and outcomes agree;
* **not withdrawn**: the previous sentence does not frame it ("It is wrong to say:"), the
  next sentence does not retract it, no part of it is framed as a mistake, and the user's
  next typed reply does not contest it;
* **visible in the run's frozen version**: a ``text`` turn written by ``human_typed``,
  ``human_pasted`` or ``assistant`` that is not suppressed (nor a copy of a suppressed
  turn), restricted, personal, hidden or truncated, frozen in the document's own project
  at most at the document's lane, and never the document's own (rejected) citation;
* **uncontested in its unit**: no other plainly worded window of the unit that names the
  same identifiers and anchors disagrees with the statement (a negation, another value of
  the same kind, a withdrawal, or a failed polarity, value, role, direction, condition or
  outcome check). A contradiction keeps the document held without a lead.

Only the generated statement is matched: the document's hidden or rejected citation, its
rationale and the Map's raw quote are never read. Turns are pre-filtered by their word
stems before any sentence is analysed, and each turn is analysed once per conversation,
so the cost stays linear in the unit rather than in documents times turns.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy.pii import residual_findings
from aitopsy.policy.support import Evidence, check_support, reply_contests, statement_units

OUTCOME = "paraphrase_review"
AUTHORS = frozenset({"human_typed", "human_pasted", "assistant"})
KINDS = frozenset({"text"})
MAX_UNITS = 3
MAX_WINDOW_CHARS = 600
MAX_TURN_CHARS = 200_000
MAX_REFS = 3
MIN_STEMS = 2
NEAR_SHARE = 0.6
_FLAGS = ("hidden", "truncated", "is_meta")
# Words that change what a sentence asserts: a paraphrase keeps exactly the same set.
_NEGATION = frozenset(re.findall(r"\S+", """
not no never none nothing nobody neither nor cannot without avoid avoids avoided avoiding
disable disables disabled disabling exclude excludes excluded excluding deny denies denied
denying forbid forbids forbade forbidden disallow disallows disallowed prohibit prohibits
prohibited reject rejects rejected rejecting skip skips skipped skipping instead rather
dont doesnt didnt isnt arent wasnt werent wont wouldnt shouldnt cant couldnt mustnt
hasnt havent hadnt neednt
"""))
_MARKS = _NEGATION | frozenset(re.findall(r"\S+", """
always only all every each any some sometimes usually often rarely seldom occasionally
generally typically normally mostly partially partly temporarily permanently solely
exclusively forever until till unless if except whenever when while before after must
should may might can could shall will would need needs required optional
"""))
# Plans, requests and first-person intentions are not statements of fact or of a rule.
_PLAN = re.compile(
    r"(?i)(?<![\w'])(?:let'?s|let\s+(?:us|me)|plan(?:s|ned|ning)?\s+to|going\s+to|gonna"
    r"|will\s+now|we\s+will|we'll|i\s+will|i'll|i'd\s+like|i\s+would\s+like|wants?\s+to"
    r"|try(?:ing)?\s+to|todo|to\s+do:|next\s+step|can\s+you|could\s+you|would\s+you"
    r"|will\s+you|should\s+we|shall\s+we|please)(?![\w'])")
# A list item, quotation line, heading or table row: someone's list, not a plain sentence.
_STRUCTURAL = re.compile(r"^(?:[-*+•]|>|\||#{1,6}(?:\s|$)|\d{1,3}[.)]|[A-Za-z][.)](?:\s|$))")
# Code, commands, prompts and patches are never read as a restated statement.
_CODE = re.compile(r"`{3}|~{3}|^\W{0,2}(?:\$\s|#!|>>>)|&&|\|\||\$\(|\$\{|[{}]|=>|==|!="
                   r"|`[^`\n]*\s[^`\n]*`")
_DENIAL = re.compile(
    r"(?i)\b(?:wrong|incorrect|false|untrue|mistaken|mistake|not true|outdated|obsolete|"
    r"retract(?:ed)?|withdrawn|ignore (?:that|this)|scratch that|never ?mind)\b")
_STRIP = re.compile(r"[*_`\"]+")
_PARAGRAPH = re.compile(r"\n[ \t]*\n")
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"})
# Support check failures that mean a near window says something else about the same thing.
_CONFLICTS = frozenset({"polarity", "operator", "value_binding", "role", "direction",
                        "condition", "outcome", "outcome_conflict", "state", "retracted"})


@dataclass(frozen=True, slots=True)
class Piece:
    """The lexical profile of one sentence, or of a window of whole sentences."""

    literals: tuple[tuple[str, str], ...]
    stems: frozenset[str]
    marks: frozenset[str]
    idents: frozenset[str]
    sequence: tuple[str, ...]
    plain: bool

    @property
    def negation(self) -> frozenset[str]:
        return self.marks & _NEGATION


def _flat(text: str) -> str:
    value = _STRIP.sub("", lex.normalize(text or "")).casefold()
    return " ".join(value.split()).rstrip(" .!;:,")


def _identifier(surface: str) -> bool:
    """Code-like or exact-case words (``CobaltCanary0``, ``max_rows``, ``WAL``)."""
    return any(ch.isdigit() or ch == "_" for ch in surface) or any(
        ch.isupper() for ch in surface[1:])


def piece(texts: Iterable[str]) -> Piece:
    literals: list[tuple[str, str]] = []
    stems: set[str] = set()
    marks: set[str] = set()
    idents: set[str] = set()
    sequence: list[str] = []
    plain = True
    for text in texts:
        sent = lex.analyse(text)
        if sent.question or sent.hedged or sent.conditional or _PLAN.search(sent.text):
            plain = False
        items: list[tuple[int, str]] = []
        for tok in sent.tokens:
            word = tok.text
            if word.endswith("n't"):
                marks.add("not")
            elif word in _MARKS:
                marks.add(word)
            surface = sent.text[tok.start:tok.end]
            if _identifier(surface):
                idents.add(surface)
            if tok.content:
                stems.add(tok.stem)
                items.append((tok.start, tok.stem))
        for lit in sent.literals:
            literals.append((lit.kind, lit.key))
            items.append((lit.start, f"{lit.kind}\x00{lit.key}"))
        sequence.extend(value for _pos, value in sorted(items))
    return Piece(tuple(sorted(literals)), frozenset(stems), frozenset(marks),
                 frozenset(idents), tuple(sequence), plain)


def merge(pieces: Sequence[Piece]) -> Piece:
    return Piece(tuple(sorted(lit for p in pieces for lit in p.literals)),
                 frozenset().union(*(p.stems for p in pieces)),
                 frozenset().union(*(p.marks for p in pieces)),
                 frozenset().union(*(p.idents for p in pieces)),
                 tuple(value for p in pieces for value in p.sequence),
                 all(p.plain for p in pieces))


def one_move(first: Sequence[str], second: Sequence[str]) -> bool:
    """``second`` is ``first``, or ``first`` with one contiguous phrase moved elsewhere."""
    if len(first) != len(second) or Counter(first) != Counter(second):
        return False
    size, head = len(first), 0
    while head < size and first[head] == second[head]:
        head += 1
    if head == size:
        return True
    tail = 0
    while tail < size - head and first[size - 1 - tail] == second[size - 1 - tail]:
        tail += 1
    mine, theirs = list(first[head:size - tail]), list(second[head:size - tail])
    return any(mine[r:] + mine[:r] == theirs for r in range(1, len(mine)))


def same_words(statement: Piece, window: Piece) -> bool:
    return (window.literals == statement.literals and window.stems == statement.stems
            and window.marks == statement.marks and window.idents == statement.idents
            and one_move(statement.sequence, window.sequence))


def near(statement: Piece, window: Piece) -> bool:
    """The window names the same identifiers and anchors and most of the content words."""
    if not statement.idents <= window.idents:
        return False
    theirs = set(window.literals)
    if any(lit not in theirs for lit in statement.literals if lit[0] not in lex.VALUE_KINDS):
        return False
    return len(statement.stems & window.stems) >= _need(statement)


def _value_conflict(statement: Piece, window: Piece) -> bool:
    """Another value of the same kind in place of one the statement names."""
    theirs = set(window.literals)
    kinds = {kind for kind, _key in theirs}
    return any(kind in lex.VALUE_KINDS and (kind, key) not in theirs and kind in kinds
               for kind, key in statement.literals)


@dataclass(slots=True)
class _Turn:
    text: str
    words: frozenset[str]
    bounds: list[tuple[int, int]] | None = None
    pieces: list[Piece] | None = None
    usable: list[bool] | None = None
    readable: bool | None = None
    windows: dict[int, list[tuple[int, int, Piece, bool]]] = field(default_factory=dict)


def _rough_stems(text: str, *, content: bool = False) -> frozenset[str]:
    """Stems of every word as written (literals not masked): a cheap superset."""
    plain = lex.plain_emphasis(lex.normalize(text))
    return frozenset(t.stem for t in lex.tokens(plain) if t.content or not content)


class TurnCache:
    """Analysis of the turns of the conversation being reviewed (one at a time)."""

    def __init__(self) -> None:
        self._conv: str | None = None
        self._turns: dict[int, _Turn] = {}

    def turn(self, conv: str, idx: int, text: str) -> _Turn:
        if conv != self._conv:
            self._conv, self._turns = conv, {}
        got = self._turns.get(idx)
        if got is None or got.text != text:
            got = self._turns[idx] = _Turn(text, _rough_stems(text))
        return got

    @staticmethod
    def readable(info: _Turn, board: sqlite3.Connection, guard: Any, conv: str, idx: int,
                 turn: Mapping[str, Any], personal: Callable[[str], bool]) -> bool:
        """Not suppressed (nor a copy of a suppressed turn), personal, hidden or meta."""
        if info.readable is None:
            info.readable = not (
                guard.turns_blocked(conv, idx, idx) or personal(info.text)
                or not _board_visible(board, conv, idx, turn)
                or _suppressed_copy(board, guard, conv, turn, info.text))
        return info.readable

    def windows(self, info: _Turn, width: int) -> list[tuple[int, int, Piece, bool]]:
        """``(start, end, profile, usable)`` of every window of 1..``width`` sentences."""
        if width in info.windows:
            return info.windows[width]
        text = info.text
        if info.bounds is None:
            info.bounds = lex.sentence_bounds(text)
            info.pieces = [piece([text[a:b]]) for a, b in info.bounds]
            info.usable = [_usable(text, a, b) for a, b in info.bounds]
        bounds, pieces, usable = info.bounds, info.pieces or [], info.usable or []
        out: list[tuple[int, int, Piece, bool]] = []
        for k in range(len(bounds)):
            for size in range(1, width + 1):
                if k + size > len(bounds):
                    break
                lo, hi = bounds[k][0], bounds[k + size - 1][1]
                if hi - lo > MAX_WINDOW_CHARS or _PARAGRAPH.search(text, lo, hi):
                    break
                out.append((lo, hi, merge(pieces[k:k + size]), all(usable[k:k + size])))
        info.windows[width] = out
        return out


def _usable(text: str, lo: int, hi: int) -> bool:
    """A plain prose sentence: no structure, code, fence or hidden characters."""
    sentence = text[lo:hi]
    line = text[text.rfind("\n", 0, lo) + 1:lo]
    if _STRUCTURAL.match(line.strip() or sentence) or _CODE.search(sentence):
        return False
    before = text[:lo]
    if before.count("```") % 2 or before.count("~~~") % 2:
        return False
    return not any(ch not in "\n\r\t" and unicodedata.category(ch) in _HIDDEN_CATEGORIES
                   for ch in sentence)


def _withdrawn(text: str, lo: int, hi: int, bounds: Sequence[tuple[int, int]], *,
               framed: bool = True) -> bool:
    """Denied by the previous sentence, retracted by the next, or denied inside.

    With ``framed`` (the bar for a lead) any introduction ending in ":" also disqualifies,
    as for a verbatim lead; without it only an actual denial or retraction counts (the
    bar for calling a near window a contradiction).
    """
    before = [text[a:b] for a, b in bounds if b <= lo][-1:]
    after = [text[a:b] for a, b in bounds if a >= hi][:1]
    if any(_DENIAL.search(_flat(f)) or scope.introduces_denial(f)
           or (framed and f.rstrip().endswith(":")) for f in before):
        return True
    if any(lex.retracts(f) or _DENIAL.search(_flat(f)) for f in after):
        return True
    if framed and text[max(0, lo - 2):lo].rstrip().endswith(":"):
        return True
    return any(scope.denied_regions(lex.normalize(text[a:b]))
               for a, b in bounds if a >= lo and b <= hi)


def _contested(turns: Mapping[int, Mapping[str, Any]], idx: int, excerpt: str) -> bool:
    reply = turns.get(idx + 1)
    return (reply is not None and str(reply.get("author_kind")) == "human_typed"
            and str(reply.get("message_kind") or "text") == "text"
            and reply_contests(str(reply.get("text") or ""), excerpt))


def _visible(turn: Mapping[str, Any] | None) -> bool:
    if turn is None or str(turn.get("author_kind")) not in AUTHORS:
        return False
    if str(turn.get("message_kind") or "text") not in KINDS:
        return False
    meta = turn.get("meta")
    return not (isinstance(meta, Mapping) and any(meta.get(f) is True for f in _FLAGS))


def _board_visible(board: sqlite3.Connection, conv: str, idx: int,
                   turn: Mapping[str, Any]) -> bool:
    """The board's record of the same event is not hidden, truncated or meta."""
    from aitopsy.mcp.guard import board_turn, hidden_turn

    event = board_turn(board, conv, idx)
    if event is None:
        return True
    same = turn.get("event_id") is None or event["event_id"] == turn.get("event_id")
    return not (same and hidden_turn(event["message_kind"], event["meta_json"]))


def _suppressed_copy(board: sqlite3.Connection, guard: Any, conv: str,
                     turn: Mapping[str, Any], text: str) -> bool:
    """A suppressed current turn holding the same text withdraws this frozen turn too."""
    if not guard.index.ranges.get(conv):
        return False
    digest = str(turn.get("text_hash") or hashlib.sha256(text.encode("utf-8")).hexdigest())
    return any(guard.turns_blocked(conv, int(r[0]), int(r[0])) for r in board.execute(
        "SELECT turn_index FROM events WHERE conv_id = ? AND text_hash = ?", (conv, digest)))


def _disagrees(statement_text: str, statement: Piece, window: Piece, text: str, lo: int,
               hi: int, bounds: Sequence[tuple[int, int]], contested: bool) -> bool:
    """A plainly worded near window that contradicts or withdraws the statement."""
    if not window.plain or not near(statement, window):
        return False
    if contested or _withdrawn(text, lo, hi, bounds, framed=False):
        return True
    if window.negation != statement.negation or _value_conflict(statement, window):
        return True
    verdict = check_support(statement_text, [Evidence(text[lo:hi], context=text, offset=lo)])
    return not verdict and verdict.reason in _CONFLICTS


@dataclass(frozen=True, slots=True)
class Scope:
    """One cited conversation of a held document: its frozen turns and unit turn indexes."""

    conv: str
    turns: Mapping[int, Mapping[str, Any]]
    indexes: frozenset[int]
    project: str | None


def statement_piece(statement: str) -> tuple[list[str], Piece] | None:
    """The statement's units and profile, or ``None`` when it cannot have a paraphrase."""
    units = [u for u in statement_units(statement) if _flat(u)]
    if not 1 <= len(units) <= MAX_UNITS:
        return None
    mine = piece(units)
    if not mine.plain or len(mine.stems) < MIN_STEMS or not mine.literals:
        return None
    return units, mine


def find_paraphrase(
    board: sqlite3.Connection,
    guard: Any,
    *,
    statement: str,
    project: str,
    scopes: Sequence[Scope],
    personal: Callable[[str], bool],
    cache: TurnCache | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Review-only refs and author kinds of windows restating ``statement`` (see module)."""
    rough = _rough_stems(statement, content=True)
    if not project or len(rough) < MIN_STEMS:
        return None
    cache = cache if cache is not None else TurnCache()
    parsed: tuple[list[str], Piece] | None = None
    found: list[tuple[str, str]] = []
    for item in scopes:
        if item.project != project:
            continue  # a frozen version is reopened only in its own project
        for idx in sorted(item.indexes):
            turn = item.turns.get(idx)
            if turn is None or not _visible(turn):
                continue
            text = str(turn.get("text") or "")
            if not text.strip() or len(text) > MAX_TURN_CHARS:
                continue
            info = cache.turn(item.conv, idx, text)
            if len(rough & info.words) < MIN_STEMS:
                continue  # shares too few words to restate or contradict the statement
            if parsed is None:  # analysed only once a turn may concern it
                parsed = statement_piece(statement)
                if parsed is None:
                    return None
            units, mine = parsed
            if len(mine.stems & info.words) < _need(mine):
                continue  # neither a restatement nor a contradiction can be here
            if not cache.readable(info, board, guard, item.conv, idx, turn, personal):
                continue
            author = str(turn.get("author_kind"))
            windows = cache.windows(info, len(units))
            bounds = info.bounds or []
            for lo, hi, window, usable in windows:
                excerpt = text[lo:hi]
                contested = _contested(item.turns, idx, excerpt)
                if (usable and window.plain and same_words(mine, window) and not contested
                        and not _withdrawn(text, lo, hi, bounds)
                        and not residual_findings(excerpt, hosts=False)
                        and check_support(statement, [Evidence(excerpt, context=text,
                                                               offset=lo, author=author)])
                        and check_support(excerpt, [Evidence(statement)])):
                    ref = _ref(item.conv, idx, text, lo, hi)
                    if ref is not None and not guard.refs_blocked(board, [ref]):
                        found.append((ref, author))
                    continue
                if _disagrees(statement, mine, window, text, lo, hi, bounds, contested):
                    return None  # a contradiction in the unit keeps the document held
    if not found:
        return None
    unique = list(dict.fromkeys(found))[:MAX_REFS]
    return tuple(r for r, _a in unique), tuple(a for _r, a in unique)


def _need(statement: Piece) -> int:
    return max(MIN_STEMS, math.ceil(NEAR_SHARE * len(statement.stems)))


def _ref(conv: str, idx: int, text: str, lo: int, hi: int) -> str | None:
    try:
        return SpanRef.from_text(conv, idx, idx, text, lo, hi).format()
    except AitopsyError:
        return None


__all__ = [
    "AUTHORS",
    "MAX_REFS",
    "OUTCOME",
    "Piece",
    "Scope",
    "TurnCache",
    "find_paraphrase",
    "merge",
    "near",
    "one_move",
    "piece",
    "same_words",
    "statement_piece",
]
