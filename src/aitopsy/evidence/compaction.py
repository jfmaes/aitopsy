"""Deterministic tool-output compaction with a stable normalized error signature.

Keeps the command, exit code, the first ``head`` and last ``tail`` lines (the terminal
summary), up to ``INTERIOR_MAX`` verbatim *interior* error lines from the omitted middle
(a root cause printed long before the final summary), and an ``err_sig`` whose volatile
tokens (timestamps, UUIDs, hex addresses, PIDs, temp paths, line numbers) are normalized
while the real error text survives. The raw character span and SHA-256 are kept so a
``SpanRef`` / pullback can still reach the untouched original.

:func:`status_fields` is the single typed reader of adapter status signals: an int
``exit_code`` (an explicit ``0`` is never confused with an absent code), the booleans
``is_error`` / ``truncated`` / ``hidden`` (independent of the exit code), and bounded
call/result identifiers (``tool_use_id`` / ``call_id`` / ``tool_call_id``). Anything
else is dropped, so untyped adapter metadata never reaches evidence or the model.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HEAD_LINES = 20
TAIL_LINES = 40
ERR_SIG_MAX = 200
INTERIOR_MAX = 6  # verbatim interior error lines kept from the omitted middle
INTERIOR_LINE_MAX = 400
TOOL_ID_KEYS = ("tool_use_id", "call_id", "tool_call_id")
STATUS_FLAGS = ("is_error", "truncated", "hidden")
_TOOL_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_EXIT_RE = re.compile(r"[+-]?\d{1,10}")
_EXIT_BOUND = 2**31

_ERROR_LINE_RE = re.compile(
    r"(?i)(?:\b(?:error|exception|traceback|fatal|failed|failure|panic|denied|refused|"
    r"cannot|can't|unable|not found|no such file|segmentation fault|timed? ?out|errno)\b|"
    r"\b[A-Z]\w*(?:Error|Exception)\b|\bE\d{3,5}\b)"
)
_TRACEBACK_HEADER_RE = re.compile(r"^\s*Traceback \(most recent call last\):\s*$")
_VOLATILE: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"),
        "<TS>",
    ),
    (re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b"), "<DATE>"),
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<TIME>"),
    (
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        "<UUID>",
    ),
    (re.compile(r"\b0x[0-9a-fA-F]{4,}\b"), "<ADDR>"),
    (re.compile(r"\b[0-9a-f]{12,64}\b"), "<HEX>"),
    (re.compile(r"(?i)\b(pid|process|thread|tid|port)([ =:#]+)\d+"), r"\1\2<N>"),
    (re.compile(r"\[\d{2,}\]"), "[<N>]"),
    (re.compile(r"(?:/private)?/(?:tmp|var/folders)/[^\s:'\"]+"), "<TMP>"),
    (re.compile(r"(?i)[A-Z]:\\[^\s:'\"]*\\Temp\\[^\s:'\"]+"), "<TMP>"),
    (re.compile(r"\bline \d+"), "line <N>"),
    (re.compile(r"(\.\w{1,6}):\d+(?::\d+)?"), r"\1:<N>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|seconds)\b"), "<DUR>"),
)


def typed_exit_code(value: Any) -> int | None:
    """An int exit code (``0`` included); bools, floats and junk are not exit codes."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and _EXIT_RE.fullmatch(value.strip()):
        value = int(value.strip())
    if isinstance(value, int) and -_EXIT_BOUND <= value < _EXIT_BOUND:
        return value
    return None


def status_fields(*sources: Mapping[str, Any] | None) -> dict[str, Any]:
    """Typed status signals from adapter ``meta`` / transport (first source wins)."""
    out: dict[str, Any] = {}
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        if "exit_code" not in out:
            code = typed_exit_code(src.get("exit_code"))
            if code is not None:
                out["exit_code"] = code
        for flag in STATUS_FLAGS:
            if flag not in out and isinstance(src.get(flag), bool):
                out[flag] = src[flag]
        for key in TOOL_ID_KEYS:
            value = src.get(key)
            if key not in out and isinstance(value, str) and _TOOL_ID_RE.fullmatch(value):
                out[key] = value
    return out


@dataclass(frozen=True, slots=True)
class CompactedOutput:
    command: str | None
    exit_code: int | None
    head: tuple[str, ...]
    tail: tuple[str, ...]
    omitted_lines: int
    total_lines: int
    err_sig: str | None
    raw_hash: str
    raw_char_start: int
    raw_char_end: int
    # ``(line number, verbatim line)`` error lines kept from the omitted middle.
    interior: tuple[tuple[int, str], ...] = ()

    @property
    def compacted(self) -> bool:
        return self.omitted_lines > 0

    def render(self) -> str:
        parts: list[str] = []
        if self.command:
            parts.append(f"$ {self.command}")
        if self.exit_code is not None:
            parts.append(f"[exit {self.exit_code}]")
        parts.extend(self.head)
        cursor = len(self.head)
        for lineno, line in self.interior:
            if lineno > cursor:
                parts.append(f"... [{lineno - cursor} lines omitted] ...")
            parts.append(line)
            cursor = lineno + 1
        if self.omitted_lines:
            gap = self.total_lines - len(self.tail) - cursor
            label = f"{gap} lines omitted" if self.interior else (
                f"{self.omitted_lines} lines omitted")
            parts.append(
                f"... [{label}; raw sha256:{self.raw_hash[:16]} "
                f"chars {self.raw_char_start}-{self.raw_char_end}] ..."
            )
        parts.extend(self.tail)
        if self.err_sig:
            parts.append(f"[err_sig: {self.err_sig}]")
        return "\n".join(parts)

    def meta(self) -> dict[str, Any]:
        out = {
            "command": self.command,
            "exit_code": self.exit_code,
            "omitted_lines": self.omitted_lines,
            "total_lines": self.total_lines,
            "err_sig": self.err_sig,
            "raw_hash": self.raw_hash,
            "raw_char_start": self.raw_char_start,
            "raw_char_end": self.raw_char_end,
        }
        if self.interior:
            out["interior_error_lines"] = [n for n, _ in self.interior]
        return out


def normalize_error(line: str) -> str:
    """Strip volatile tokens but keep the human-meaningful error text."""
    out = line.strip()
    for pattern, repl in _VOLATILE:
        out = pattern.sub(repl, out)
    out = " ".join(out.split())
    return out[:ERR_SIG_MAX]


# Ignore zero counts in test summaries, keeping other errors on the same line.
_ZERO_FAILED = re.compile(r"(?:^|[,;|=])\s*0\s+failed\b(?=\s*(?:$|[,;|=]))", re.I)


def _is_error_line(line: str) -> bool:
    if not _ERROR_LINE_RE.search(line) or _TRACEBACK_HEADER_RE.match(line):
        return False
    return "0" not in line or bool(_ERROR_LINE_RE.search(_ZERO_FAILED.sub(" ", line)))


def error_signature(
    text: str, exit_code: int | None = None, *, is_error: bool | None = None
) -> str | None:
    """Normalized signature of the most diagnostic error line, if any.

    The *last* matching line wins (Python/JS tracebacks end with the exception;
    build tools print the summary last). A non-zero exit code or an explicit
    ``is_error`` flag still yields a signature when no line looks like an error.
    ``None`` when the run looks clean.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    candidates = [ln for ln in lines if _is_error_line(ln)]
    if candidates:
        return normalize_error(candidates[-1])
    if exit_code not in (None, 0) and lines:
        return normalize_error(f"exit {exit_code}: {lines[-1]}")
    if exit_code not in (None, 0):
        return f"exit {exit_code}"
    if is_error is True:
        return normalize_error(f"error: {lines[-1]}") if lines else "error"
    return None


def _interior_errors(lines: list[str], start: int, end: int) -> tuple[tuple[int, str], ...]:
    """First and last distinct error lines of ``lines[start:end]`` (verbatim, bounded)."""
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for idx in range(start, end):
        line = lines[idx]
        if len(line) <= INTERIOR_LINE_MAX and _is_error_line(line) and line not in seen:
            seen.add(line)
            found.append((idx, line))
    if len(found) <= INTERIOR_MAX:
        return tuple(found)
    half = INTERIOR_MAX // 2
    return (*found[:half], *found[-(INTERIOR_MAX - half):])


def compact_tool_output(
    output: str,
    *,
    command: str | None = None,
    exit_code: int | None = None,
    head: int = HEAD_LINES,
    tail: int = TAIL_LINES,
    base_offset: int = 0,
    is_error: bool | None = None,
) -> CompactedOutput:
    """Compact ``output`` deterministically; ``base_offset`` locates it in its turn."""
    if head < 0 or tail < 0:
        raise ValueError("head and tail must be non-negative")
    lines = output.splitlines()
    total = len(lines)
    interior: tuple[tuple[int, str], ...] = ()
    if total <= head + tail:
        kept_head, kept_tail, omitted = tuple(lines), (), 0
    else:
        kept_head = tuple(lines[:head])
        kept_tail = tuple(lines[total - tail :]) if tail else ()
        interior = _interior_errors(lines, head, total - tail)
        omitted = total - head - tail - len(interior)
    return CompactedOutput(
        command=command,
        exit_code=exit_code,
        head=kept_head,
        tail=kept_tail,
        omitted_lines=omitted,
        total_lines=total,
        err_sig=error_signature(output, exit_code, is_error=is_error),
        raw_hash=hashlib.sha256(output.encode("utf-8")).hexdigest(),
        raw_char_start=base_offset,
        raw_char_end=base_offset + len(output),
        interior=interior,
    )


__all__ = [
    "HEAD_LINES",
    "INTERIOR_MAX",
    "STATUS_FLAGS",
    "TAIL_LINES",
    "TOOL_ID_KEYS",
    "CompactedOutput",
    "compact_tool_output",
    "error_signature",
    "normalize_error",
    "status_fields",
    "typed_exit_code",
]
