"""Bracketed assertions, provenance markers and the memory map's own episode tag.

A leading ``[...]`` is content. ``[All tests passed] The exporter keeps copies`` asserts
an outcome the plain sentence does not, so the support check keeps the bracket with its
sentence and requires the same prefix, in the same words, at the head of the cited
sentence it restates (:func:`prefixes`, :func:`split_prefixes`). Only a renderer the
code controls may put a tag in front of a summary: a memory map writes ``- [outcome/task]
gist`` for each episode, with an outcome from :class:`~aitopsy.domain.evidence.
EpisodeOutcome` and a task from :data:`EPISODE_TASKS`. Readers strip exactly that tag
(:func:`split_episode_tag`), and only where the renderer wrote it; any other bracket,
an unknown task or a second line stays content that the evidence must support.

A worker's free-form task label never reaches a rendered map: :func:`episode_task`
falls back to the generic ``work`` for anything that is not a known task class. The
recorded episode keeps its field unchanged.

Parsing is bounded: at most :data:`_MAX_PREFIXES` prefixes of :data:`_MAX_INNER`
characters each, never across a line, so a long or hostile line costs linear time.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import islice

from aitopsy.domain.artifact import TaskClass
from aitopsy.domain.evidence import EpisodeOutcome

# A list marker is presentation on both a statement and its cited sentence.
BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d{1,3}[.)])\s+")
GENERIC_TASK = "work"
# The domain task classes, the extraction prompt's classes and the labels earlier
# renderers wrote (``work`` is the generic fallback, ``test`` an older class).
EPISODE_TASKS = frozenset({
    *(task.value for task in TaskClass),
    "feature", "refactor", "explain", "config_ops", "research", "writing", "review",
    GENERIC_TASK, "test",
})
EPISODE_OUTCOMES = frozenset(outcome.value for outcome in EpisodeOutcome)

_SPOOF_RE = re.compile(
    r"`\[provenance:`|"
    r"\[(\s*)(provenance\s*:|canonical_doc|human_verified|chat_extract|assistant_uncorroborated)",
    re.IGNORECASE,
)

_MAX_PREFIXES = 3
_MAX_INNER = 200
# One prefix: a non-blank bracket without nested brackets on one line. A markdown
# link (``[text](url)``) and an empty checkbox (``[ ]``) are not prefixes.
_PREFIX_RE = re.compile(r"[ \t]*\[([^\[\]\n]{1,200})\](?!\()")  # _MAX_INNER
_EPISODE_TAG_RE = re.compile(r"^([ \t]*-[ \t]+)\[([a-z_]{1,24})/([a-z_]{1,24})\][ \t]+(?=\S)")


def neutralize(text: str) -> str:
    """Defuse tier claims, preserving a code span quoting only the opening delimiter."""
    return _SPOOF_RE.sub(
        lambda m: m[0] if m[1] is None else "(" + m[1] + m[2], text or ""
    )


_DEFUSED_RE = re.compile(
    r"\(\s*(?:provenance\s*:|canonical_doc|human_verified|chat_extract|assistant_uncorroborated)",
    re.IGNORECASE,
)
_MAX_BINDINGS = 64


def _common(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def restore_labels(text: str, sources: Iterable[str]) -> str:
    """For checking only: ``text`` with each defused opening that a source proves restored.

    :func:`neutralize` changes one character in place, so a rendered quote aligns with the
    defused form of its source. Each ``(label ...]`` of ``text`` is looked up, through its
    closing bracket, in every defused source; the occurrence sharing the most surrounding
    text decides. It is restored to ``[`` only when every best occurrence was a bracket
    there, so a literal parenthesis, another label or an ambiguous binding stays as it is.
    At most :data:`_MAX_BINDINGS` openings and occurrences, :data:`_MAX_INNER` characters
    of context each side: the rendered text itself is never changed.
    """
    text = text or ""
    hits = list(islice(_DEFUSED_RE.finditer(text), _MAX_BINDINGS + 1))
    if not hits or len(hits) > _MAX_BINDINGS:
        return text
    pairs = [(s, neutralize(s)) for s in dict.fromkeys(sources) if s]
    out = list(text)
    for hit in hits:
        p = hit.start()
        close = text.find("]", hit.end(), hit.end() + _MAX_INNER)
        end = close + 1 if close != -1 and "\n" not in text[p:close] else hit.end()
        token, left = text[p:end], text[max(0, p - _MAX_INNER):p][::-1]
        right = text[end:end + _MAX_INNER]
        best, marks, seen = -1, set(), 0
        for source, shown in pairs:
            j = shown.find(token)
            while j != -1 and seen <= _MAX_BINDINGS:
                seen += 1
                k = j + len(token)
                score = (_common(left, shown[max(0, j - _MAX_INNER):j][::-1])
                         + _common(right, shown[k:k + _MAX_INNER]))
                if score > best:
                    best, marks = score, {source[j]}
                elif score == best:
                    marks.add(source[j])
                j = shown.find(token, j + 1)
        if marks == {"["} and seen <= _MAX_BINDINGS:
            out[p] = "["
    return "".join(out)


def episode_task(raw: object) -> str:
    """The task label a memory map may print: a known class, otherwise ``work``."""
    return raw if isinstance(raw, str) and raw in EPISODE_TASKS else GENERIC_TASK


def split_episode_tag(line: str) -> tuple[str, str] | None:
    """``(tag, gist)`` of a rendered episode bullet ``- [outcome/task] gist``.

    ``None`` when the line is not exactly that form with a known outcome and task, so an
    unknown task or a bracket a worker wrote is never removed.
    """
    match = _EPISODE_TAG_RE.match(line or "")
    if not match or match[2] not in EPISODE_OUTCOMES or match[3] not in EPISODE_TASKS:
        return None
    return f"[{match[2]}/{match[3]}]", line[match.end():]


def strip_episode_tag(text: str) -> str:
    """``text`` without a leading renderer tag (bullet or not); anything else unchanged."""
    probe = text if text.lstrip().startswith("-") else f"- {text.lstrip()}"
    got = split_episode_tag(probe)
    return got[1] if got else text


def split_prefixes(text: str, start: int = 0) -> tuple[list[str], int]:
    """Leading ``[...]`` prefixes of ``text[start:]`` and the offset after them.

    Returns the prefixes as written (brackets included) and the offset of the first
    character after the last prefix and its whitespace; ``([], start)`` for none.
    """
    found: list[str] = []
    pos = start
    while len(found) < _MAX_PREFIXES:
        match = _PREFIX_RE.match(text, pos)
        if not match or not match[1].strip():
            break
        found.append(f"[{match[1]}]")
        pos = match.end()
    if not found:
        return [], start
    while pos < len(text) and text[pos] in " \t":
        pos += 1
    return found, pos


def flat(prefixes: list[str] | tuple[str, ...]) -> str:
    """Comparable form of prefixes: the same words and marks, case and spacing aside."""
    return " ".join("[" + " ".join(p[1:-1].split()).casefold() + "]" for p in prefixes)


# Words of a reference label rather than an assertion: "[Errno 111]", "[INFO]",
# "[Ticket 42]", "[2026-03-01 10:00]". A token with a digit or a single character
# ("[x]", "[v2]") is a reference too.
_REFERENCE_WORDS = frozenset({
    "info", "debug", "trace", "notice", "errno", "ticket", "issue", "pr", "ref", "id",
    "step", "line", "page", "item", "utc",
})
_FLAT_INNER_RE = re.compile(r"\[([^\[\]]*)\]")


def assertive(flat_prefixes: str) -> bool:
    """Some prefix of :func:`flat` output says more than a reference label.

    Leaving out ``[Draft]``, ``[Deprecated]`` or ``[All tests passed]`` changes what the
    sentence claims; leaving out ``[Errno 111]`` or ``[INFO]`` does not.
    """
    for inner in _FLAT_INNER_RE.findall(flat_prefixes or ""):
        for token in re.findall(r"[^\W_]+|\S", inner):
            if len(token) > 1 and not any(ch.isdigit() for ch in token) and (
                    token not in _REFERENCE_WORDS):
                return True
    return False


def prefixes(text: str) -> str:
    """:func:`flat` prefixes at the head of ``text`` (``""`` for none)."""
    return flat(split_prefixes(text)[0])


__all__ = [
    "BULLET_RE",
    "EPISODE_OUTCOMES",
    "EPISODE_TASKS",
    "GENERIC_TASK",
    "episode_task",
    "flat",
    "prefixes",
    "restore_labels",
    "split_episode_tag",
    "split_prefixes",
    "strip_episode_tag",
]
