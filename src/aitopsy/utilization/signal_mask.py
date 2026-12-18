"""Where code and markup sit in one text, read once (``aitopsy review-signals``).

:func:`mask` returns the ``[start, end)`` ranges of a text that are never read as prose,
merged and sorted, and which of them are code. It never strips, rewrites or stores the
text: whatever lies outside every range keeps its exact offsets, so an excerpt cut there
reopens exactly. Pure and read-only; a private reader may call it on any frozen text.

**Fences** follow CommonMark, read conservatively:

* an *opener* is a line indented at most three columns (a tab advances to the next
  multiple of four) whose first other characters are three or more backticks or three or
  more tildes; a backtick opener's info string holds no backtick;
* the fence closes at the first later line holding only the *same* character, repeated at
  least as often as in the opener, with nothing else but spaces, tabs and the ``\\r`` of a
  CRLF line, indented at least as far as the opener and at most three columns. Every other
  line is content: a would-be closer with an info string, the other fence character, a
  shorter run, a quoted (``> ```''``) or an indented (four columns or more) marker;
* an unclosed fence hides the rest of the text.

**Unclear code** hides the rest of the text, from the first line whose structure cannot be
proven: a fence-like run anywhere else (inside a sentence, after a quote or list marker,
indented four columns or more outside an indented code block, inside an HTML block), a
fence content line indented less than its opener (a list may have ended the fence there),
a patch header (``diff --git``, ``--- a/``, ``+++ b/``, ``@@ -1 +1 @@``), or an HTML comment
or tag block holding exactly one delimiter of a fence. Whatever any reading could take for
code is never offered; the text before that line keeps its own, unambiguous structure.

**Indented code**: a line indented four columns or more after a blank line, a heading, a
rule, a table row, an HTML line or a fence (never inside a paragraph or an HTML block),
and every following line indented as far or blank, until a line indented less.

**Markup**: HTML comments (``<!--`` to ``-->``, or to the end) and tag blocks (a tag to its
closing tag; an unclosed reasoning or harness tag to the end of the text; any other
unclosed tag to the end of its line), wherever they are. More than :data:`MAX_TAGS` tags
make the whole text markup. An ingest placeholder (``<EMAIL>``) is not a tag.

Cost: one pass over the lines, one regular-expression pass for comments and tags, and a
sort of the ranges, ``O(n log n)`` in the text length; no line is ever scanned twice.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass

from aitopsy.policy.pii import PII_RULES
from aitopsy.policy.secret_patterns import CREDENTIAL_RULES, INFRA_RULES

MAX_TAGS = 500  # markup tags per text before the whole text counts as markup
# Placeholders the ingest parameterizer substitutes for secrets, hosts and personal data.
PLACEHOLDERS = frozenset(rule.placeholder for rule in (*CREDENTIAL_RULES, *INFRA_RULES,
                                                       *PII_RULES))
# Tags whose unclosed block hides the rest of the text (reasoning, harness and tool markup).
CONCEALING = frozenset({
    "thinking", "think", "reasoning", "scratchpad", "analysis", "antml:thinking",
    "function_calls", "invoke", "parameter", "tool_use", "tool_result", "tool_call",
    "function_results", "result", "output", "system", "instructions", "context",
    "system-reminder", "user-prompt-submit-hook", "task-notification", "local-command-stdout",
    "local-command-stderr", "command-name", "command-message", "command-args",
    "user_instructions", "environment_context", "extremely_important", "t3_code_instructions",
    "runtime_info", "workspace_folders", "additional_metadata", "transcript",
})

Range = tuple[int, int]

_RUN_RE = re.compile(r"`{3,}|~{3,}")
_INDENT_RE = re.compile(r"[ \t]*")
_BLANK_RE = re.compile(r"[ \t]*\r?")
_CLOSER_RE = re.compile(r"[ \t]*(`{3,}|~{3,})[ \t]*\r?")
_PATCH_RE = re.compile(r"diff --git |(?:---|\+\+\+) (?:[ab]/|/dev/null)"
                       r"|@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_HTML_RE = re.compile(r"<[A-Za-z/!?]")
_BLOCK_RE = re.compile(  # a heading, a rule, a setext underline or a table row
    r"#{1,6}(?:[ \t]|\r?$)|(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,}|={3,}[ \t]*)\r?$"
    r"|\|")
# A tag is not preceded by a word character, so generics (``List<String>``) stay prose.
_TAG_RE = re.compile(r"(?<!\w)<(/?)([A-Za-z][\w:.-]{0,63})(?:\s[^<>]{0,400})?(/?)>")
_COMMENT_OPEN = "<!--"
_NOT_NEWLINE_RE = re.compile(r"[^\n]")


@dataclass(frozen=True, slots=True)
class Mask:
    """The masked ranges of one text (see the module docstring).

    ``ranges`` are merged and sorted; ``code`` (merged and sorted too) are the parts of
    them that are fenced, indented or unclear code; ``unclear`` is the offset from which
    code of unproven extent hides the rest of the text (``None``: none); ``flooded`` is
    ``True`` when the text holds more than :data:`MAX_TAGS` tags (all of it is markup).
    """

    ranges: tuple[Range, ...]
    code: tuple[Range, ...]
    unclear: int | None
    flooded: bool


def lines(text: str) -> Iterator[Range]:
    """``(start, end)`` of every line of ``text`` (``end`` excludes the ``\\n``)."""
    pos = 0
    while True:
        stop = text.find("\n", pos)
        if stop < 0:
            yield pos, len(text)
            return
        yield pos, stop
        pos = stop + 1


def _column(text: str, start: int, stop: int) -> int:
    """Column of ``text[stop]`` when ``text[start:stop]`` holds only spaces and tabs."""
    col = 0
    for char in text[start:stop]:
        col = col + 4 - col % 4 if char == "\t" else col + 1
    return col


def _merge(ranges: list[Range]) -> list[Range]:
    out: list[Range] = []
    for a, b in sorted(ranges):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _structure(text: str) -> tuple[list[Range], list[tuple[int, int, int]], int | None]:
    """Fenced and indented code, the closed fences' delimiters, and the unclear offset.

    Each closed fence is ``(opener line start, opener run, closer run)``.
    """
    code: list[Range] = []
    closed: list[tuple[int, int, int]] = []
    fence: tuple[str, int, int, int, int] | None = None  # char, length, column, line, run
    indented = html = False
    previous = "blank"  # what the last line was: blank, block (heading, rule, fence) or text
    for start, end in lines(text):
        blank = _BLANK_RE.fullmatch(text, start, end) is not None
        lead = _INDENT_RE.match(text, start, end)
        ind = start if lead is None else lead.end()
        if fence is not None:
            char, length, low, opened, run = fence
            close = None if blank else _CLOSER_RE.fullmatch(text, start, end)
            if (close is not None and close.group(1)[0] == char
                    and len(close.group(1)) >= length
                    and low <= _column(text, start, close.start(1)) <= 3):
                code.append((opened, end))
                closed.append((opened, run, close.start(1)))
                fence, previous = None, "block"
            elif low and not blank and _column(text, start, ind) < low:
                code.append((opened, len(text)))  # a list may have ended the fence here
                return code, closed, start
            continue
        if blank:
            html = False
            if not indented:
                previous = "blank"
            continue
        col = _column(text, start, ind)
        if indented:
            if col >= 4:
                code.append((start, end))  # a fence-like run in it is literal code
                continue
            indented, previous = False, "block"
        elif col >= 4 and previous != "text" and not html:
            indented = True
            code.append((start, end))
            continue
        run = _RUN_RE.search(text, ind, end)
        if run is not None:
            char = run.group()[0]
            if (run.start() != ind or col > 3 or html
                    or (char == "`" and text.find("`", run.end(), end) >= 0)):
                return code, closed, start  # a fence-like run whose role is unproven
            fence = (char, run.end() - run.start(), col, start, run.start())
            continue
        if _PATCH_RE.match(text, ind, end):
            return code, closed, start
        if col <= 3 and _HTML_RE.match(text, ind, end):
            # An HTML block runs to a blank line; a comment's end is checked exactly instead
            # (a fence delimiter inside a comment or tag block: see mask()).
            html = html or not text.startswith(_COMMENT_OPEN, ind)
            previous = "block"
        else:
            previous = "block" if col <= 3 and _BLOCK_RE.match(text, ind, end) else "text"
    if fence is not None:
        code.append((fence[3], len(text)))  # an unclosed fence hides the rest
    return code, closed, None


def _markup(text: str) -> tuple[list[Range], bool]:
    """HTML comments and tag blocks; ``True`` when there are more than ``MAX_TAGS`` tags."""
    out: list[Range] = []
    start = text.find(_COMMENT_OPEN)
    while start >= 0:
        stop = text.find("-->", start + 4)
        end = len(text) if stop < 0 else stop + 3
        out.append((start, end))
        start = text.find(_COMMENT_OPEN, end)
    tags = []
    for match in _TAG_RE.finditer(text):
        if match.group(0) in PLACEHOLDERS:
            continue  # an ingest placeholder (<EMAIL>): its sentence is judged, then withheld
        tags.append(match)
        if len(tags) > MAX_TAGS:
            return [(0, len(text))], True
    closers: dict[str, list[int]] = {}
    for match in tags:  # closing tags by name, in text order (names compared case-folded)
        if match.group(1):
            closers.setdefault(match.group(2).casefold(), []).append(match.start())
    for match in tags:
        closing, name, selfclosing = match.group(1), match.group(2).casefold(), match.group(3)
        if closing or selfclosing:
            out.append((match.start(), match.end()))
            continue
        ends = closers.get(name, [])
        at = bisect.bisect_left(ends, match.end())
        if at < len(ends):
            close = text.find(">", ends[at])
            out.append((match.start(), len(text) if close < 0 else close + 1))
        elif name in CONCEALING:
            out.append((match.start(), len(text)))
        else:
            line_end = text.find("\n", match.end())
            out.append((match.start(), len(text) if line_end < 0 else line_end))
    return out, False


def _covering(ranges: list[Range], starts: list[int], pos: int) -> Range | None:
    at = bisect.bisect_right(starts, pos) - 1
    return ranges[at] if at >= 0 and ranges[at][1] > pos else None


def mask(text: str) -> Mask:
    """Where code and markup sit in ``text`` (see the module docstring)."""
    markup, flooded = _markup(text)
    if flooded:
        whole = ((0, len(text)),)
        return Mask(whole, (), None, True)
    code, closed, unclear = _structure(text)
    merged = _merge(markup)
    starts = [a for a, _b in merged]
    for line, opener, closer in closed:  # a delimiter inside markup: two readings disagree
        first = _covering(merged, starts, opener)
        second = _covering(merged, starts, closer)
        if (first is None) != (second is None):
            point = min(line, *(r[0] for r in (first, second) if r is not None))
            unclear = point if unclear is None else min(unclear, point)
    if unclear is not None:
        code.append((unclear, len(text)))
    code_ranges = _merge(code)
    ranges = _merge([*merged, *code_ranges])
    return Mask(tuple(ranges), tuple(code_ranges), unclear, False)


def blanked(text: str, ranges: tuple[Range, ...] | list[Range]) -> str:
    """``text`` with every masked character but a newline replaced by a space.

    Offsets and line breaks are kept, so a rule over complete statements (a personal
    statement split by a fence, say) can read what stays outside the ranges.
    """
    if not ranges:
        return text
    parts: list[str] = []
    cursor = 0
    for a, b in ranges:
        parts.append(text[cursor:a])
        parts.append(_NOT_NEWLINE_RE.sub(" ", text[a:b]))
        cursor = b
    parts.append(text[cursor:])
    return "".join(parts)


__all__ = [
    "CONCEALING",
    "MAX_TAGS",
    "PLACEHOLDERS",
    "Mask",
    "blanked",
    "lines",
    "mask",
]
