"""Compact, SpanRef-safe rendered view for ``map.v1`` worker prompts and scoring.

Every quotable row carries ``text`` that is an exact contiguous substring of one
unmodified row in ``projection_turns``, so verbatim quotes always mint SHA-256 verified
``SpanRef`` s. A long turn is shown as up to a few exact *parts* (``part`` k of ``parts``
with ``char_start`` / ``char_end`` offsets into the turn and ``turn_chars``): the head,
the end, and a salient window between them, so a root cause printed early, a terminal
summary such as ``28 passed in 1.27s`` and a correction typed after a long paste all
stay quotable. Parts are separate rows that share a ``turn`` number; nothing joins two
parts, so a quote can never splice discontiguous text.

* ``system`` / ``harness_injected`` boilerplate, private reasoning (``thinking``) and
  hidden or unresolved rows (``meta``) are never rendered.
* ``tool_call`` payloads become ``quotable: false`` stubs (name and bounded target).
* ``tool_result`` rows carry a typed ``status`` derived only from bound metadata and the
  normalized kind: ``failed`` (error kind, ``is_error``, non-zero exit, failed or stopped
  label), ``exit_0`` (an explicit int ``0``), ``no_error_reported`` (an explicit
  ``is_error: false`` without exit code), ``unknown`` (no typed status) or
  ``incomplete`` (truncated output, shown as a non-quotable stub). The absence of an
  error keyword never yields success, and there is no "ok" stub.
* Failing output keeps exact windows around its first and last error lines (plus up to
  two interior ones within the cap); clean output keeps its head and its tail.
* A turn holding a profile-like statement (:func:`aitopsy.policy.identity.identity_claim`
  anywhere in the turn) is withheld from every reader that is not explicitly private,
  including the tail challenge and all audit or retry prompts built from this view. It
  is recorded as a ``profile_withheld`` omission so an authorized private reader can
  review it later. Other turns of the same unit stay visible.

Per-turn caps keep worker input bounded (prose 6,000, assistant 3,500, tool output 1,400
characters), and :func:`render_omissions` reports what a reader did not see as bounded
counts and turn indices only.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, NamedTuple

from aitopsy.evidence.compaction import TOOL_ID_KEYS
from aitopsy.pipeline.triage import ERROR_RE, STOPWORDS, TERM_RE, UnitView
from aitopsy.policy.identity import identity_claim

RENDER_VERSION = "map-render.v2"
_MAX_PROSE_CHARS = 6000
_PROSE_TAIL_CHARS = 1600
_MAX_ASSISTANT_CHARS = 3500
_ASSISTANT_TAIL_CHARS = 1100
_SALIENT_CHARS = 400
_TOOL_WHOLE_CHARS = 600
_TOOL_HEAD_CHARS = 240
_TOOL_TAIL_CHARS = 420
_ERROR_WINDOW_CHARS = 460
_INTERIOR_WINDOW_CHARS = 200
_MAX_TOOL_CHARS = 1400
_MERGE_GAP = 80
_SNAP = 160
_DROP_AUTHORS = frozenset({"system", "harness_injected"})
_HIDDEN_KINDS = frozenset({"thinking", "meta"})
_CALL_RE = re.compile(r"^([A-Za-z0-9_.:-]+)\((.*)\)\s*$", re.DOTALL)
_PATH_HINT_RE = re.compile(
    r'"(?:path|file_path|filePath|TargetFile|command|cmd)"\s*:\s*"([^"]{1,120})"'
)
_FENCE_RE = re.compile(r"```[\s\S]*?```")
_SALIENT_RE = re.compile(
    r"(?i)(?:^|(?<=[.!?:]\s)|(?<=\n))(?:correction|actually|final decision|decision|update"
    r"|to clarify|scratch that|instead|no, )\b"
)
# Typed step-status labels: raw adapter labels (bounded) or the fixed normalizer
# categories (succeeded / completed / failed / cancelled / timeout / incomplete / other).
_FAILED_LABELS = frozenset({
    "error", "errored", "failed", "failure", "fail", "cancelled", "canceled", "timeout",
    "timed out", "timed_out", "killed", "aborted", "interrupted", "stopped", "terminated",
    "denied", "rejected", "expired",
})
_SUCCESS_LABELS = frozenset({"succeeded", "success", "successful", "passed", "ok"})

STATUS_FAILED = "failed"
STATUS_EXIT_0 = "exit_0"
STATUS_NO_ERROR = "no_error_reported"
STATUS_UNKNOWN = "unknown"
STATUS_INCOMPLETE = "incomplete"
TOOL_STATUSES = (STATUS_FAILED, STATUS_EXIT_0, STATUS_NO_ERROR, STATUS_UNKNOWN,
                 STATUS_INCOMPLETE)

# Recoverable per-turn omission reasons (persisted by ``map_receipts``).
OMIT_PROFILE = "profile_withheld"
OMIT_ELIDED = "elided"
OMIT_INCOMPLETE = "incomplete"
TURN_OMISSION_REASONS = (OMIT_PROFILE, OMIT_ELIDED, OMIT_INCOMPLETE)


class Slice(NamedTuple):
    """An exact excerpt ``text == turn_text[start:end]`` of one projected turn."""

    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class RenderedView:
    rows: tuple[dict[str, Any], ...]
    slices: dict[int, tuple[Slice, ...]]  # quotable turns only, in turn order
    signal_texts: dict[int, str]  # every rendered turn (quotable text or stub summary)
    hidden: dict[int, str]  # never shown by policy: system/harness/thinking/meta
    withheld: tuple[int, ...]  # profile-like turns withheld from an ordinary reader
    elided: dict[int, int]  # quotable turn -> characters not shown
    incomplete: tuple[int, ...]  # truncated tool output shown only as a stub


_PROFILE_MEMO: dict[bytes, bool] = {}
_PROFILE_MEMO_MAX = 200_000
_PROFILE_LOCK = threading.Lock()


def profile_like(text: str) -> bool:
    """:func:`identity_claim` of a whole text, memoized by digest (same verdict, less work).

    A unit is rendered several times while it is ranked, admitted, packed, prompted and
    validated; the shared identity policy is evaluated once per distinct text.
    """
    key = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    with _PROFILE_LOCK:
        hit = _PROFILE_MEMO.get(key)
    if hit is not None:
        return hit
    verdict = bool(identity_claim(text))
    with _PROFILE_LOCK:
        if len(_PROFILE_MEMO) >= _PROFILE_MEMO_MAX:
            _PROFILE_MEMO.clear()
        _PROFILE_MEMO[key] = verdict
    return verdict


# -- status -----------------------------------------------------------------------------
def _int_code(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def tool_status(kind: str, meta: dict[str, Any]) -> str:
    """Typed outcome label of a ``tool_result`` turn (never inferred from its wording)."""
    if meta.get("truncated") is True:
        return STATUS_INCOMPLETE
    code = _int_code(meta.get("exit_code"))
    label = str(meta.get("tool_status") or "").strip().lower()
    if (kind == "error" or meta.get("is_error") is True or (code is not None and code != 0)
            or label in _FAILED_LABELS):
        return STATUS_FAILED
    if code == 0:
        return STATUS_EXIT_0
    if meta.get("is_error") is False or label in _SUCCESS_LABELS:
        return STATUS_NO_ERROR  # an explicit typed report, never a keyword in the text
    return STATUS_UNKNOWN  # includes "completed", "running"/"incomplete" and "other"


def _call_turns(view: UnitView) -> dict[int, int]:
    """``result turn -> call turn`` when one earlier call carries the same typed id."""
    calls: dict[str, set[int]] = {}
    for idx, author, _text in view.turns:
        if author == "tool_call":
            meta = view.turn_meta.get(idx, {})
            for key in TOOL_ID_KEYS:
                value = meta.get(key)
                if isinstance(value, str) and value:
                    calls.setdefault(value, set()).add(idx)
    out: dict[int, int] = {}
    if not calls:
        return out
    for idx, author, _text in view.turns:
        if author != "tool_result":
            continue
        meta = view.turn_meta.get(idx, {})
        found = {c for key in TOOL_ID_KEYS
                 if isinstance(meta.get(key), str) for c in calls.get(meta[key], ())}
        if len(found) == 1 and (call := next(iter(found))) < idx:
            out[idx] = call
    return out


# -- exact windows ------------------------------------------------------------------------
def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, max(0, pos)) + 1


def _line_end(text: str, pos: int) -> int:
    end = text.find("\n", max(0, pos))
    return len(text) if end < 0 else end


def _cut_back(text: str, pos: int, floor: int = 0) -> int:
    """A word boundary at or before ``pos`` (never below ``floor``); ``pos`` if none."""
    pos = min(max(pos, floor), len(text))
    lo = max(floor, pos - _SNAP)
    cut = max(text.rfind(" ", lo, pos), text.rfind("\n", lo, pos))
    return cut if cut > floor else pos


def _cut_fwd(text: str, pos: int, ceil: int | None = None) -> int:
    """The start of a word at or after ``pos`` (never past ``ceil``); ``pos`` if none."""
    ceil = len(text) if ceil is None else ceil
    pos = max(0, min(pos, ceil))
    if pos == 0 or text[pos - 1].isspace():
        return pos
    hi = min(ceil, pos + _SNAP)
    hits = [i for i in (text.find(" ", pos, hi), text.find("\n", pos, hi)) if i >= 0]
    return min(hits) + 1 if hits else pos


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(s for s in spans if s[1] > s[0]):
        if out and lo - out[-1][1] <= _MERGE_GAP:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _capped(spans: list[tuple[int, int]], cap: int) -> list[tuple[int, int]]:
    """Add spans in priority order while the merged total stays within ``cap``."""
    kept: list[tuple[int, int]] = []
    for span in spans:
        trial = _merge([*kept, span])
        if sum(hi - lo for lo, hi in trial) <= cap or not kept:
            kept.append(span)
    return _merge(kept)


def _salient(text: str, lo: int, hi: int, room: int) -> list[tuple[int, int]]:
    """Windows opening at correction/decision markers in the omitted middle (latest first)."""
    if room < 120 or hi - lo < 200:
        return []
    marks = [m.start() for m in _SALIENT_RE.finditer(text, lo, hi)]
    out: list[tuple[int, int]] = []
    for start in reversed(marks[-2:]):
        end = _cut_back(text, min(hi, start + min(room, _SALIENT_CHARS)), start)
        out.append((start, end))
    return out


def _prose_spans(text: str, cap: int, tail: int) -> list[tuple[int, int]]:
    n = len(text)
    if n <= cap:
        return [(0, n)]
    tail_lo = _cut_fwd(text, n - tail)
    head_hi = _cut_back(text, cap - tail - _SALIENT_CHARS)
    spans = [(0, head_hi), (tail_lo, n)]
    spans += _salient(text, head_hi, tail_lo, cap - head_hi - (n - tail_lo))
    return spans


def _assistant_spans(text: str) -> list[tuple[int, int]]:
    n = len(text)
    if n <= _MAX_ASSISTANT_CHARS:
        return [(0, n)]
    if "```" not in text:
        return _prose_spans(text, _MAX_ASSISTANT_CHARS, _ASSISTANT_TAIL_CHARS)
    fences = [(m.start(), m.end()) for m in _FENCE_RE.finditer(text)]
    gaps: list[tuple[int, int]] = []
    prev = 0
    for lo, hi in fences:
        if lo > prev:
            gaps.append((prev, lo))
        prev = hi
    if prev < n:
        gaps.append((prev, n))
    prose = [(lo, hi) for lo, hi in gaps if hi - lo >= 40]
    if not prose:
        return _prose_spans(text, _MAX_ASSISTANT_CHARS, _ASSISTANT_TAIL_CHARS)
    head_budget = _MAX_ASSISTANT_CHARS - _ASSISTANT_TAIL_CHARS
    best = max(prose, key=lambda g: ((g[1] - g[0]) + (120 if g[0] == 0 else 0), -g[0]))
    head = (best[0], _cut_back(text, min(best[1], best[0] + head_budget), best[0]))
    last = prose[-1]
    tail = (_cut_fwd(text, max(last[0], last[1] - _ASSISTANT_TAIL_CHARS), last[1]), last[1])
    return [head, tail]


def _error_window(text: str, start: int, end: int, budget: int) -> tuple[int, int]:
    lo, hi = _line_start(text, start), _line_end(text, end)
    for _ in range(2):  # a little context before the error line
        prev = _line_start(text, lo - 1) if lo > 0 else lo
        if prev == lo or hi - prev > budget // 2:
            break
        lo = prev
    for _ in range(3):  # and the lines that follow it
        if hi >= len(text):
            break
        nxt = _line_end(text, hi + 1)
        if nxt - lo > budget:
            break
        hi = nxt
    if hi - lo > budget:  # one very long line: clip around the match on word boundaries
        lo = _cut_fwd(text, max(lo, start - budget // 3), start)
        hi = _cut_back(text, min(hi, lo + budget), end)
    return lo, hi


def _tool_spans(text: str, failed: bool) -> list[tuple[int, int]]:
    n = len(text)
    if n <= _TOOL_WHOLE_CHARS:
        return [(0, n)]
    matches = list(ERROR_RE.finditer(text))
    if (failed or matches) and matches:
        first, last = matches[0], matches[-1]
        spans = [_error_window(text, first.start(), first.end(), _ERROR_WINDOW_CHARS),
                 _error_window(text, last.start(), last.end(), _ERROR_WINDOW_CHARS)]
        if not failed:  # a clean status with an error line: keep its real ending too
            spans.append((_line_start(text, n - _TOOL_TAIL_CHARS), n))
        inner = matches[1:-1]
        for m in (inner[:1] + inner[-1:]) if inner else []:
            spans.append(_error_window(text, m.start(), m.end(), _INTERIOR_WINDOW_CHARS))
        return _capped(spans, _MAX_TOOL_CHARS)
    head_hi = _line_end(text, 0)
    while head_hi < n and _line_end(text, head_hi + 1) <= _TOOL_HEAD_CHARS:
        head_hi = _line_end(text, head_hi + 1)
    if head_hi > _TOOL_HEAD_CHARS:
        head_hi = _cut_back(text, _TOOL_HEAD_CHARS)
    tail_lo = _line_start(text, n - _TOOL_TAIL_CHARS)
    if tail_lo < n - _TOOL_TAIL_CHARS:
        tail_lo = _line_end(text, n - _TOOL_TAIL_CHARS) + 1
    if tail_lo >= n or n - tail_lo > _TOOL_TAIL_CHARS:  # a single long final line
        tail_lo = _cut_fwd(text, n - _TOOL_TAIL_CHARS)
    return _capped([(0, head_hi), (tail_lo, n)], _MAX_TOOL_CHARS)


def _slices(text: str, spans: list[tuple[int, int]]) -> tuple[Slice, ...]:
    out = [Slice(lo, hi, text[lo:hi]) for lo, hi in _merge(spans)]
    return tuple(s for s in out if s.text.strip())


def _compact_call_summary(text: str, meta: dict[str, Any]) -> str:
    tool = str(meta.get("tool") or "").strip()
    path = str(meta.get("path") or "").strip()
    cmd = str(meta.get("command") or "").strip()
    if not tool:
        m = _CALL_RE.match(text.strip())
        if m:
            tool = m.group(1)
    if not path and not cmd:
        pm = _PATH_HINT_RE.search(text[:1200])
        if pm:
            path = pm.group(1)
    target = cmd[:120] if cmd else path[:120]
    label = f"{tool or 'tool'}({target})" if target else f"{tool or 'tool'}()"
    return f"{label} [{len(text)} chars]"[:180]


# -- rendering ----------------------------------------------------------------------------
def _quotable_rows(
    idx: int, author: str, text: str, parts: tuple[Slice, ...], extra: dict[str, Any]
) -> list[dict[str, Any]]:
    whole = len(parts) == 1 and parts[0].start == 0 and parts[0].end == len(text)
    rows = []
    for k, part in enumerate(parts):
        row: dict[str, Any] = {"turn": idx, "author": author, "quotable": True,
                               "text": part.text, **extra}
        if not whole:
            row.update(part=k + 1, parts=len(parts), char_start=part.start,
                       char_end=part.end, turn_chars=len(text))
        rows.append(row)
    return rows


def _unshown_chars(text: str, parts: tuple[Slice, ...]) -> int:
    """Characters of ``text`` outside ``parts`` (whitespace-only gaps do not count)."""
    missing, cursor = 0, 0
    for part in (*parts, Slice(len(text), len(text), "")):
        gap = text[cursor:part.start]
        if gap.strip():
            missing += len(gap)
        cursor = max(cursor, part.end)
    return missing


def _render(view: UnitView) -> RenderedView:
    cached = view.memo.get("render")
    if isinstance(cached, RenderedView):
        return cached
    private = view.private_reader
    pairs = _call_turns(view)
    rows: list[dict[str, Any]] = []
    slices: dict[int, tuple[Slice, ...]] = {}
    signal: dict[int, str] = {}
    hidden: dict[int, str] = {}
    withheld: list[int] = []
    elided: dict[int, int] = {}
    incomplete: list[int] = []
    for idx, author, text in view.turns:
        kind = view.turn_kinds.get(idx, "text")
        if author in _DROP_AUTHORS:
            hidden[idx] = author
            continue
        if kind in _HIDDEN_KINDS:
            hidden[idx] = kind
            continue
        meta = view.turn_meta.get(idx, {})
        if author == "tool_call":
            summary = _compact_call_summary(text, meta)
            if not private and profile_like(summary):  # only the summary is ever sent
                withheld.append(idx)
                continue
            rows.append({"turn": idx, "author": author, "quotable": False,
                         "summary": summary, "text": f"[TOOL CALL STUB] {summary}"})
            signal[idx] = summary
            continue
        if not private and profile_like(text):
            withheld.append(idx)
            continue
        if author == "tool_result":
            status = tool_status(kind, meta)
            extra: dict[str, Any] = {"status": status}
            code = _int_code(meta.get("exit_code"))
            if code is not None:
                extra["exit_code"] = code
            if idx in pairs:
                extra["call_turn"] = pairs[idx]
            if status == STATUS_INCOMPLETE:
                summary = f"result incomplete ({len(text)} chars)"
                rows.append({"turn": idx, "author": author, "quotable": False,
                             "summary": summary, "text": f"[TOOL RESULT STUB] {summary}",
                             **extra})
                signal[idx] = summary
                incomplete.append(idx)
                continue
            parts = _slices(text, _tool_spans(text, status == STATUS_FAILED))
        elif author == "assistant":
            extra = {}
            parts = _slices(text, _assistant_spans(text))
        else:
            extra = {}
            parts = _slices(text, _prose_spans(text, _MAX_PROSE_CHARS, _PROSE_TAIL_CHARS))
        if not parts:
            continue
        rows.extend(_quotable_rows(idx, author, text, parts, extra))
        slices[idx] = parts
        signal[idx] = "\n".join(p.text for p in parts)
        missing = _unshown_chars(text, parts)
        if missing:
            elided[idx] = missing
    rendered = RenderedView(tuple(rows), slices, signal, hidden, tuple(withheld), elided,
                            tuple(incomplete))
    view.memo["render"] = rendered
    return rendered


def render_map_turns(view: UnitView) -> list[dict[str, Any]]:
    """Render compact, SpanRef-safe turn rows for ``map.v1`` worker prompts."""
    return [dict(row) for row in _render(view).rows]


def visible_slices(view: UnitView) -> dict[int, tuple[Slice, ...]]:
    """``turn -> exact quotable excerpts`` the view's reader is shown (turn order)."""
    return dict(_render(view).slices)


def rendered_signal_texts(view: UnitView) -> dict[int, str]:
    """``turn -> rendered text`` (quotable parts or stub summary) for Stage-0 signals."""
    return dict(_render(view).signal_texts)


def failed_tool_turns(view: UnitView) -> frozenset[int]:
    """Rendered ``tool_result`` turns whose typed status is ``failed`` (Stage-0 signal)."""
    return frozenset(int(r["turn"]) for r in _render(view).rows
                     if r.get("author") == "tool_result" and r.get("status") == STATUS_FAILED)


def rendered_texts_by_turn(view: UnitView) -> dict[int, str]:
    """``turn -> text of its first rendered part`` (quotable turns with words only).

    The tail receipt echoes the opening words of this first part.
    """
    return {idx: parts[0].text for idx, parts in _render(view).slices.items()
            if parts and parts[0].text.strip()}


def quotable_turn_order(view: UnitView) -> list[int]:
    """Turn indices eligible for tail challenge and quote grounding."""
    return [idx for idx, parts in _render(view).slices.items()
            if any(p.text.split() for p in parts)]


def map_char_len(view: UnitView) -> int:
    """Compact content character size of ``render_map_turns(view)`` for packing/budgets."""
    total = 0
    for row in _render(view).rows:
        body = row.get("text") if row.get("quotable") else row.get("summary")
        if isinstance(body, str):
            total += len(body)
    return total


def top_terms_filtered(view: UnitView, k: int = 12) -> list[str]:
    """Distinctive lowercase terms drawn strictly from visible prose/error excerpts."""
    counts: Counter[str] = Counter()
    for parts in _render(view).slices.values():
        for part in parts:
            for raw in TERM_RE.findall(part.text):
                term = raw.strip("./-").lower()
                if term and term not in STOPWORDS and (len(term) >= 4 or raw.isupper()):
                    counts[term] += 1
    return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def render_omissions(view: UnitView) -> dict[str, Any]:
    """Bounded account of what the view's reader was not shown (no text, no offsets).

    ``turns`` lists the recoverable per-turn omissions as ``(turn, reason, chars)`` with
    reason in :data:`TURN_OMISSION_REASONS`; the counters summarize the rest.
    """
    rendered = _render(view)
    texts = view.texts_by_turn()
    turns: list[tuple[int, str, int]] = [
        (idx, OMIT_PROFILE, len(texts.get(idx, ""))) for idx in rendered.withheld]
    turns += [(idx, OMIT_ELIDED, chars) for idx, chars in sorted(rendered.elided.items())]
    turns += [(idx, OMIT_INCOMPLETE, len(texts.get(idx, ""))) for idx in rendered.incomplete]
    return {
        "reader": "private" if view.private_reader else "ordinary",
        "render_version": RENDER_VERSION,
        "withheld_turns": len(rendered.withheld),
        "hidden_turns": len(rendered.hidden),
        "elided_turns": len(rendered.elided),
        "elided_chars": sum(rendered.elided.values()),
        "incomplete_turns": len(rendered.incomplete),
        "turns": sorted(turns),
    }


__all__ = [
    "RENDER_VERSION",
    "STATUS_EXIT_0",
    "STATUS_FAILED",
    "STATUS_INCOMPLETE",
    "STATUS_NO_ERROR",
    "STATUS_UNKNOWN",
    "TOOL_STATUSES",
    "TURN_OMISSION_REASONS",
    "RenderedView",
    "Slice",
    "failed_tool_turns",
    "map_char_len",
    "profile_like",
    "quotable_turn_order",
    "render_map_turns",
    "render_omissions",
    "rendered_signal_texts",
    "rendered_texts_by_turn",
    "tool_status",
    "top_terms_filtered",
    "visible_slices",
]
