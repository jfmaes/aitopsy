"""One whole visible sentence as a Map quote: the bounded 21-40 word extension.

An ordinary Map quote is an excerpt of ``MIN_QUOTE_WORDS``-``MAX_QUOTE_WORDS`` (8-20)
words. A sentence that states an instruction or a finding together with its essential
limits ("..., but only when ...", "... until ...", "... except when ...") is often
longer, and every 8-20 word excerpt of it drops the qualification that grounds the claim.
:func:`whole_sentence` admits exactly that sentence, quoted whole and claimed verbatim,
and nothing looser. All of the following must hold:

* an explicit ``quote_turn`` naming one visible ``text`` turn of the unit, written by the
  user (``human_typed``: knowledge_doc, memory_map, rule or preference) or by the
  assistant (a technical observation: knowledge_doc or memory_map), see
  :data:`~aitopsy.domain.artifact.VERBATIM_KINDS`. Pasted text, tool output, peer agents
  and hidden, meta or thinking turns never qualify;
* ``claim == quote ==`` one complete sentence of that turn, byte for byte (surrounding
  whitespace aside). The words occur once in the turn (case and spacing ignored), in no
  earlier turn of the unit (an echo is not its author's own sentence), and the sentence
  lies wholly inside one part the reader was shown. Boundaries come from the complete
  turn, so a sliced or elided turn can never hide a suffix of the sentence;
* more than 20 and at most 40 words holding a letter or digit, at most 420 characters,
  ending in "." or "!" right before whitespace or the end of the turn, and starting the
  turn, a paragraph, a line after a heading or a finished line, or the text right after a
  finished sentence; no abbreviation at either boundary ("e.g.", "U.S.", "J. Smith");
* a plain sentence: no question, hedge or draft; no list item, heading, quotation line or
  table row; not withdrawn by the next sentence, framed as a mistake by the previous
  sentence or by itself, nor (for an assistant turn) denied by the user's next typed
  reply; from the assistant, no first-person narration, plan or request ("please");
* never a command, patch, script or code: no code fence or text inside one, prompt,
  shell operator, multi-word inline code, command-line invocation or code statement; no
  control, format or invisible character and no markup comment or tag;
* never a profile or identity statement (the direct self-report rule is unchanged);
* a genuine anchor: a technical token (path, flag, identifier, value, version...) or a
  declared multi-word domain phrase.

The Map validator still runs every other check on the candidate (support, role,
direction, promotion, injection, host, identity, privacy). A refusal is a bounded reason
code ``quote.whole.<cause>``. The extension costs one linear scan of the cited turn and
of the earlier turns of its unit, only for quotes longer than 20 words.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from aitopsy.domain.artifact import (
    MAX_QUOTE_WORDS,
    MAX_VERBATIM_CHARS,
    MAX_VERBATIM_WORDS,
    VERBATIM_KINDS,
    verbatim_words,
)
from aitopsy.domain.evidence import AuthorKind
from aitopsy.pipeline.anchors import claim_anchors, is_technical
from aitopsy.pipeline.map_view import Slice
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validator_episodes import declared_domain_phrases
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.support import FOLLOWUP_TURNS, reply_contests, withdrawn_by_followup

REASON_PREFIX = "quote.whole."
# Unicode control, format (zero-width, bidirectional), private, surrogate, unassigned
# and line/paragraph separator characters: text a reader may not see as written.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"})
_MARKUP = re.compile(r"<!--|-->|</?[A-Za-z][\w:-]*(?:\s[^<>\n]*)?/?>")
_ABBREVIATION_END = re.compile(
    r"(?i)(?:(?<!\w)(?:[a-z]\.){2,}"
    r"|(?<![\w.])(?:etc|vs|cf|approx|incl|excl|esp|fig|al|resp|viz|vol|dr|mr|mrs|ms|prof"
    r"|sr|jr|inc|ltd|corp|dept|[a-z])\.)$"
)
_CLOSERS = "\"')]*_`\u201d\u2019"
# A list item, heading, quotation line, table row or numbered step.
_STRUCTURAL = re.compile(
    r"^(?:[-*+\u2022]\s|>|\||#{1,6}\s|\d{1,3}[.)]\s|[A-Za-z][.)]\s|(?i:step\s+\d))")
_EXECUTABLE = re.compile(
    r"`{3}|~{3}"  # a code fence
    r"|^\W{0,2}(?:\$\s|#!|>>>|PS\s?[A-Z]:\\|[A-Z]:\\>)"  # a shell or REPL prompt
    r"|^(?:diff\s--|@@\s|\+\+\+\s|---\s)"  # a patch header or hunk
    r"|&&|\|\||\$\(|\$\{|`\$|\s\|\s|=>|==|!=|[{}]"  # chaining, substitution, code
    r"|`[^`\n]*\s[^`\n]*`"  # multi-word inline code: a command or a snippet
    r"|(?<![\w./-])(?:sudo|curl|wget|chmod|chown|rm\s+-\w|pip3?\s+install|npx"
    r"|npm\s+(?:install|i|ci|run|exec)|pnpm\s+\w|yarn\s+(?:add|install|run)"
    r"|git\s+(?:push|pull|commit|reset|rebase|checkout|clone|merge|cherry-pick|stash|apply"
    r"|add|rm|restore|switch)"
    r"|docker(?:-compose)?\s+(?:run|build|exec|compose|push|pull)|kubectl\s+\w"
    r"|uv\s+(?:run|pip|add|sync|tool|lock)|pytest\s+-|ruff\s+(?:check|format)"
    r"|cargo\s+(?:build|run|test|install)|go\s+(?:build|run|test|get|install|mod)\b"
    r"|python3?\s+-[cm]|(?:ba)?sh\s+-c|powershell|cmd(?:\.exe)?\s+/c)(?![\w-])"
    r"|^(?:import\s+\w|from\s+[\w.]+\s+import\s|def\s+\w+\s*\(|class\s+\w+\s*[(:]"
    r"|function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|SELECT\s.+\sFROM\s|INSERT\s+INTO\s"
    r"|UPDATE\s+\w+\s+SET\s|DELETE\s+FROM\s)"
)
# First-person narration, plans, self-reports and requests ("please") of the assistant are
# not technical observations.
_NARRATION = re.compile(
    r"(?<![\w'\u2019/.-])(?:I|I['\u2019](?:m|ve|ll|d)|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself|[Pp]lease"
    r"|[Ll]et['\u2019]?s|[Ll]et\s+(?:me|us)|[Ww]e['\u2019]ll|[Ww]e\s+will"
    r"|[Ww]e(?:\s+are|['\u2019]re)\s+going\s+to)(?![\w'\u2019/-])"
)


@dataclass(frozen=True, slots=True)
class WholeSentence:
    """The sentence a whole-sentence quote stands for: ``turn_text[start:end] == text``."""

    turn: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class WholeVerdict:
    """The located sentence, or ``None`` and a bounded ``quote.whole.*`` reason code."""

    sentence: WholeSentence | None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.sentence is not None


def _refuse(cause: str) -> WholeVerdict:
    return WholeVerdict(None, REASON_PREFIX + cause)


def extended_length(quote: str) -> bool:
    """More words than an ordinary quote allows, within the whole-sentence ceiling."""
    return MAX_QUOTE_WORDS < len(quote.split()) <= MAX_VERBATIM_WORDS


def _hidden(text: str) -> bool:
    return bool(_MARKUP.search(text)) or any(
        unicodedata.category(ch) in _HIDDEN_CATEGORIES for ch in text)


def _occurrences(haystack: str, text: str) -> list[tuple[int, int]]:
    """Every match of ``text`` in ``haystack`` ignoring case and spacing (never fuzzier)."""
    words = text.split()
    if not words:
        return []
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(haystack)]


def _abbreviated(text: str) -> bool:
    return bool(_ABBREVIATION_END.search(text.rstrip(_CLOSERS)))


def _finished(prev: str) -> bool:
    """``prev`` ends a sentence or introduces the next line ("." "!" "?" ":")."""
    tail = prev.rstrip(_CLOSERS)
    return bool(tail) and tail[-1] in ".!?:" and not _abbreviated(tail)


def _complete(full: str, start: int, end: int) -> bool:
    """``full[start:end]`` is one finished sentence, not a clipped or continued one."""
    text = full[start:end]
    if text[-1] not in ".!" or _abbreviated(text):
        return False
    if end < len(full) and not full[end].isspace():
        return False  # a closing quote or bracket still belongs to the text
    head = full[:start]
    prev = head.rstrip()
    if not prev:
        return True
    gap = head[len(prev):]
    if "\n" in gap and (gap.count("\n") >= 2
                        or prev.rsplit("\n", 1)[-1].lstrip().startswith("#")):
        return True  # a new paragraph, or the line after a heading
    return _finished(prev)


def _in_fence(full: str, start: int) -> bool:
    before = full[:start]
    return (before.count("```") % 2 == 1) or (before.count("~~~") % 2 == 1)


def _denied(view: UnitView, turn: int, author: str, start: int, end: int,
            bounds: Sequence[tuple[int, int]]) -> bool:
    """Withdrawn by its neighbours, framed as a mistake, or denied by the user's reply.

    Neighbours are read in the complete turn, so a hidden next sentence still counts.
    """
    rows = {i: (a, t) for i, a, t in view.turns}
    full = rows[turn][1]
    k = bounds.index((start, end))
    nxt = full[bounds[k + 1][0]:bounds[k + 1][1]] if k + 1 < len(bounds) else ""
    prv = full[bounds[k - 1][0]:bounds[k - 1][1]] if k else ""
    if (nxt and lex.retracts(nxt)) or (prv and scope.introduces_denial(prv)):
        return True
    if scope.denied_regions(lex.normalize(full[start:end])):
        return True
    if author == AuthorKind.HUMAN_TYPED.value:
        # Only its author's explicit self-correction in the next typed turn withdraws it.
        return withdrawn_by_followup(full[start:end], [
            (rows[i][0], view.turn_kinds.get(i, "text"), rows[i][1])
            for i in sorted(rows) if turn < i <= turn + FOLLOWUP_TURNS])
    reply_author, reply = rows.get(turn + 1, ("", ""))
    if (reply_author != AuthorKind.HUMAN_TYPED.value
            or view.turn_kinds.get(turn + 1, "text") != "text"):
        return False
    return reply_contests(reply, full)


def _anchored(text: str, declared: Sequence[str]) -> bool:
    """A technical token of the sentence, or a declared multi-word domain phrase in it."""
    if any(is_technical(a) for a in claim_anchors(text, declared, text)):
        return True
    return bool(declared_domain_phrases(text, text, declared))


def whole_sentence(
    view: UnitView, *, kind: str, claim: str, quote: str, bound: int | None,
    visible: Mapping[int, Sequence[Slice]], declared: Sequence[str] = (),
) -> WholeVerdict:
    """Is ``quote`` (claimed verbatim) one whole visible sentence of turn ``bound``?

    Call it only for :func:`extended_length` quotes the ordinary rules refuse; see the
    module docstring for the contract and :data:`REASON_PREFIX` codes.
    """
    text = quote.strip()
    if not (verbatim_words(text) > MAX_QUOTE_WORDS and len(text.split()) <= MAX_VERBATIM_WORDS
            and len(text) <= MAX_VERBATIM_CHARS):
        return _refuse("length")
    if bound is None:
        return _refuse("quote_turn")
    rows = {i: (a, t) for i, a, t in view.turns}
    author, full = rows.get(bound, ("", ""))
    if (author not in VERBATIM_KINDS or view.turn_kinds.get(bound, "text") != "text"
            or not visible.get(bound)):
        return _refuse("author")
    if kind not in VERBATIM_KINDS[author]:
        return _refuse("kind")
    if claim.strip() != text:
        return _refuse("claim")
    if _hidden(text):
        return _refuse("hidden")
    hits = _occurrences(full, text)
    if not hits:
        return _refuse("not_found")
    if len(hits) > 1:
        return _refuse("ambiguous")
    start, end = hits[0]
    if full[start:end] != text:
        return _refuse("inexact")
    if any(_occurrences(t, text) for i, _a, t in view.turns if i < bound):
        return _refuse("echo")
    sent = lex.analyse(text)
    if sent.question or sent.hedged:
        return _refuse("mood")
    if _in_fence(full, start) or _EXECUTABLE.search(text):
        return _refuse("code")
    bounds = lex.sentence_bounds(full)
    if (start, end) not in bounds or not _complete(full, start, end):
        return _refuse("partial")
    if not any(p.start <= start and end <= p.end for p in visible[bound]):
        return _refuse("unshown")
    if _STRUCTURAL.match(text):
        return _refuse("structure")
    if author == AuthorKind.ASSISTANT.value and _NARRATION.search(text):
        return _refuse("narration")
    if _denied(view, bound, author, start, end, bounds):
        return _refuse("denied")
    if identity_claim(text):
        return _refuse("profile")
    if not _anchored(text, declared):
        return _refuse("anchor")
    return WholeVerdict(WholeSentence(bound, start, end, text))


__all__ = [
    "REASON_PREFIX",
    "WholeSentence",
    "WholeVerdict",
    "extended_length",
    "whole_sentence",
]
