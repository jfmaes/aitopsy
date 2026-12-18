"""Proven compact/full event identity for Antigravity ``transcript*.jsonl`` logs.

``transcript.jsonl`` clips long fields (``truncated_fields``); ``transcript_full.jsonl``
holds the complete rows but is updated independently, so a row may be missing or
inserted. :func:`joined_rows` streams the compact log once and, only for a clipped
prompt, prose/thinking row or typed tool result / error event (never ``GENERIC`` log
noise), reads the full log forward through a three-row window around the expected line.
A full row replaces the compact one only when it is complete, of the same type, agrees
on every declared identity group (step/call ids, timestamps; never the line number
alone) and no other distinct complete row in the window claims the same event. A full
tool row above :data:`MAX_FULL_TOOL_BYTES` is never decoded.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from aitopsy.sources._util import bounded_lines, iter_jsonl

THOUGHT_FIELDS = ("thinking", "thought", "reasoning", "analysis", "reasoning_content")
_FULL_WANTED = frozenset((*THOUGHT_FIELDS, "content", "text", "parts", "message", "prompt"))
TOOL_FIELDS = ("content", "output", "error", "text", "result", "message", "stdout", "stderr")
TOOL_WANTED = frozenset((*TOOL_FIELDS, "*"))
USER_TYPES = frozenset({"USER_INPUT", "USER", "USER_MESSAGE"})
PLANNER_TYPES = frozenset({"PLANNER_RESPONSE", "ASSISTANT", "ASSISTANT_MESSAGE"})
HYDRATED_TOOL_TYPES = frozenset({"ERROR_MESSAGE", "TOOL_RESULT"})  # GENERIC: log noise
MAX_FULL_TOOL_BYTES = 4 * 1024**2
_ID_GROUPS = (
    ("step_index", "stepIndex"), ("step_id", "stepId"), ("id",),
    ("tool_call_id", "toolCallId"), ("call_id", "callId"), ("tool_use_id", "toolUseId"),
    ("created_at", "createdAt"), ("ts", "timestamp"),
)
_UNREAD = object()


def rtype(obj: dict[str, Any]) -> str:
    return str(obj.get("type") or "").upper()


def truncated_fields(obj: dict[str, Any]) -> frozenset[str]:
    """Clipped top-level fields; ``"*"`` when the declaration is unreadable (assume all)."""
    fields = obj.get("truncated_fields") or obj.get("truncatedFields")
    if not fields:
        return frozenset()
    if isinstance(fields, str):
        fields = [fields]
    if not isinstance(fields, tuple | list):
        return frozenset({"*"})
    return frozenset(re.split(r"[.\[]", str(f).lower(), maxsplit=1)[0] for f in fields)


def needs_full(obj: dict[str, Any]) -> bool:
    """A clipped prompt, prose/thinking row or typed tool row worth a full-log lookup."""
    kind = rtype(obj)
    if kind in PLANNER_TYPES | USER_TYPES:
        wanted = _FULL_WANTED | {"*"}
    elif kind in HYDRATED_TOOL_TYPES:
        wanted = TOOL_WANTED
    else:
        return False
    return bool(truncated_fields(obj) & wanted)


def same_event(compact: dict[str, Any], full: Any) -> bool:
    """Line numbers alone cannot safely join two independently updated logs.

    Every identity group either side declares must be present on both and equal (a
    call id on only one side, or a different call id on otherwise identical rows, is
    not proof); at least one group must match.
    """
    if not isinstance(full, dict) or rtype(full) != rtype(compact):
        return False
    matched = False
    for aliases in _ID_GROUPS:
        mine = [compact[k] for k in aliases if compact.get(k) is not None]
        theirs = [full[k] for k in aliases if full.get(k) is not None]
        if not mine and not theirs:
            continue
        values = mine + theirs
        if not mine or not theirs or any(
            type(v) not in (int, str, float) or v == "" or type(v) is not type(values[0])
            or v != values[0] for v in values
        ):
            return False
        matched = True
    return matched


def _unique_match(compact: dict[str, Any], pending: deque[list[Any]]) -> tuple[Any, ...] | None:
    """The one complete full row proven to be ``compact``'s event (else ``None``)."""
    tool = rtype(compact) in HYDRATED_TOOL_TYPES
    kind = rtype(compact).encode()
    found: tuple[Any, ...] | None = None
    for entry in pending:
        number, lo, hi, data, full = entry
        if tool and len(data) > MAX_FULL_TOOL_BYTES:
            continue  # an oversized tool dump is never decoded
        if full is _UNREAD:
            head = data[:4096]
            full = None
            if not (len(data) > 4096 and b'"type"' in head and kind not in head.upper()):
                try:
                    full = json.loads(data)
                except (ValueError, UnicodeDecodeError, RecursionError):
                    full = None
            entry[4] = full
        if not same_event(compact, full) or needs_full(full):
            continue
        if found is not None and found[3].strip() != data.strip():
            return None  # two different complete rows claim the same event
        found = found or (number, lo, hi, data, full)
    return found


def joined_rows(
    primary_rel: str, primary: Path, full_rel: str | None, full_path: Path | None
) -> Iterator[tuple[str, int, int, bytes, dict[str, Any] | None, dict[str, Any] | None]]:
    """One bounded pass. Tolerate a skipped/inserted row, never join by line alone.

    Yields ``(locator, start, end, raw, obj, compact)``: ``obj`` is ``None`` for an
    unparseable line and ``compact`` is the clipped row a hydrated full ``obj`` replaced.
    """
    with ExitStack() as stack:
        full_rows = None
        pending: deque[list[Any]] = deque()  # [line, start, end, data, decoded]
        offset = last = 0
        for line, start, end, raw, compact in iter_jsonl(primary):
            here = f"{primary_rel}#L{line}"
            if not isinstance(compact, dict):
                yield here, start, end, raw, None, None
                continue
            if not (full_rel and full_path and needs_full(compact)):
                yield here, start, end, raw, compact, None
                continue
            if full_rows is None:
                full_rows = stack.enter_context(closing(bounded_lines(full_path)))
            expected = line + offset
            while pending and pending[0][0] < expected - 1:
                pending.popleft()
            while last < expected + 1 and (row := next(full_rows, None)) is not None:
                last = row[0]
                if row[3] is not None and last >= expected - 1:
                    pending.append([*row, _UNREAD])
            match = _unique_match(compact, pending)
            if match is None:
                yield here, start, end, raw, compact, None
                continue
            number, lo, hi, data, full = match
            offset = number - line
            while pending and pending[0][0] <= number:
                pending.popleft()
            yield f"{full_rel}#L{number}", lo, hi, data.strip(), full, compact


__all__ = [
    "HYDRATED_TOOL_TYPES",
    "MAX_FULL_TOOL_BYTES",
    "PLANNER_TYPES",
    "THOUGHT_FIELDS",
    "TOOL_FIELDS",
    "TOOL_WANTED",
    "USER_TYPES",
    "joined_rows",
    "needs_full",
    "rtype",
    "same_event",
    "truncated_fields",
]
