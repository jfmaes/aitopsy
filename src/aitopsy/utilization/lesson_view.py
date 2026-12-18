"""Cited, scoped presentation of evidenced recovery sequences (``aitopsy lessons``).

:mod:`aitopsy.utilization.lessons` decides what one pinned conversation version shows;
this module reads the board read-only, applies the reader's scope and turns each sequence
into a lesson record whose every step carries an exact excerpt and its own ``SpanRef``:

* only the newest pinned version of each conversation of the bound project is read (or one
  run's versions with ``--run``), each digest-verified; a cheap SQL prefilter skips
  versions without a typed failure;
* one call reads one *scan window*: the pinned conversations in a fixed order (by id)
  from ``scan_offset`` until a per-call budget (:data:`MAX_CONVERSATIONS` examined,
  :data:`MAX_TURNS` read) would be exceeded. ``next_scan_offset`` names the first
  conversation not read, so every conversation is reachable, one window after another,
  even when a window has no matching lesson. Counts and ``occurrences`` describe the
  window; the prefilter only reads the windows it reaches;
* a suppressed or restricted conversation or step withholds the lesson; a personal turn
  (the shared identity policy over the complete turn) needs a ``private`` reader; the
  lesson's lane joins the pinned, live and decision-floor lanes of its span;
* a hidden or truncated tool output, and any excerpt the output sanitizer would change,
  is never quoted; a tool call's arguments are never shown, only a verbatim command with
  a ``command_ref`` whose digest anyone can check. A lesson's id never digests its
  command, so a withheld command cannot be confirmed through it.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_history import (
    historical_status,
    pin_row,
    pinned_turn_range,
    verified_pin_header,
)
from aitopsy.policy import support_lex as lex
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import lane_of
from aitopsy.utilization.lessons import (
    MAX_COMMAND,
    OUTCOMES,
    CheckRun,
    Trace,
    Turn,
    extract_traces,
    uncertain_code,
)

SCHEMA = "lessons.v1"
MAX_LIMIT = 50
DEFAULT_LIMIT = 10
MAX_CONVERSATIONS = 5_000  # conversations with a typed failure examined per call
MAX_TURNS = 400_000  # pinned turns read per call
MAX_SCAN_OFFSET = 10_000_000
COUNT_KEYS = (
    "conversations_pinned", "conversations_scanned", "conversations_with_failures",
    "conversations_examined", *OUTCOMES, "unsupported_claims", "historical",
    "withheld_lane", "withheld_personal", "withheld_suppressed", "unverifiable_versions",
    "versions_without_status")
MAX_EXCERPT = 240
MAX_PROSE = 280
_PIN_CHUNK = 400
_ORDER = {name: rank for rank, name in enumerate(OUTCOMES)}
# Markers only (no line anchors): the excerpt is then widened to its line, so a long
# single-line output never costs more than one linear scan.
_ERROR_LINE = re.compile(
    r"FAILED\b|\bFAIL\b|\bERROR\b|Error\b|Exception\b|Traceback \(most|\berror:")
_SUMMARY_LINE = re.compile(
    r"(?i:\b\d+\s+(?:passed|failed|errors?|skipped)\b)|(?m:^\s*(?:OK|PASS)\b)"
    r"|All checks passed|no issues found|test result: ok")


def _clean(text: str) -> bool:
    """An excerpt shown verbatim must survive the output sanitizer unchanged."""
    try:
        return not sanitize(text, hosts=True, secrets=True).findings
    except Exception:  # an unscannable excerpt is never shown
        return False


def _window(text: str, pattern: re.Pattern[str] | None, limit: int) -> tuple[int, int] | None:
    """Exact ``[start, end)`` of the line holding the first marker (else the first line).

    A failing result without an error marker falls back to its runner summary line.
    """
    match = pattern.search(text) if pattern is not None else None
    if match is None and pattern is _ERROR_LINE:
        match = _SUMMARY_LINE.search(text)
    if match is not None:
        start = text.rfind("\n", 0, match.start()) + 1
        stop = text.find("\n", match.end())
        end = len(text) if stop < 0 else stop
        if end - start > limit:  # keep the marker inside a bounded, still exact window
            start = max(start, match.start() - limit // 4)
    else:
        line = re.search(r"\S[^\n]*", text)
        if line is None:
            return None
        start, end = line.start(), line.end()
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end - start > limit:
        end = start + limit
    return (start, end) if end > start else None


def _prose_window(text: str, limit: int = MAX_PROSE) -> tuple[int, int] | None:
    bounds = [b for b in lex.sentence_bounds(text[: limit * 3]) if text[b[0]:b[1]].strip()]
    if not bounds:
        return _window(text, None, limit)
    start, end = bounds[0]
    for _start, b in bounds[1:]:
        if b - start > limit:
            break
        end = b
    while start < end and text[start].isspace():
        start += 1
    if end - start > limit:
        end = start + limit
    return (start, end) if end > start else None


@dataclass(slots=True)
class Scope:
    """What one conversation version may show to this reader."""

    conv: str
    run_id: str
    turns: Mapping[int, Turn]
    revision: str
    lane: PrivacyLane
    reader: PrivacyLane
    blocked: Any  # callable(conv, start, end) -> bool
    personal: Any  # callable(text) -> bool
    floor: Any  # callable(conv, start, end, own) -> PrivacyLane
    status: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)


class Withheld(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _sentence_window(text: str, window: tuple[int, int]) -> tuple[int, int] | None:
    """The reporting sentence found by the change reader, trimmed to :data:`MAX_PROSE`."""
    start, end = max(0, window[0]), min(len(text), window[1])
    while start < end and text[start].isspace():
        start += 1
    end = min(end, start + MAX_PROSE)
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def _step(scope: Scope, role: str, idx: int | None, *, pattern: re.Pattern[str] | None = None,
          prose: bool = False, window: tuple[int, int] | None = None,
          extra: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """One cited step: an exact excerpt of the pinned turn and its own SpanRef.

    A tool call's arguments are never shown (only its turn index); reasoning and ``meta``
    turns never reach this function. ``window`` quotes the given sentence of a prose turn.
    """
    if idx is None:
        return None
    turn = scope.turns[idx]
    if scope.blocked(scope.conv, idx, idx):
        raise Withheld("suppressed")
    out: dict[str, Any] = {"role": role, "turn": idx, "author": turn.author}
    if scope.personal(turn.text):  # judged on the complete turn: a private reader only
        if scope.reader is not PrivacyLane.PRIVATE:
            raise Withheld("personal")
        out["personal"] = True
    flags = scope.status.get(idx) or {}
    concealed = next((f for f in ("hidden", "truncated") if flags.get(f) is True), None)
    if concealed is not None:  # a hidden or cut tool output is never quoted
        out["text_withheld"] = concealed
    elif turn.author != "tool_call":
        if window is not None:
            window = _sentence_window(turn.text, window)
        elif prose:
            window = _prose_window(turn.text)
        else:
            window = _window(turn.text, pattern, MAX_EXCERPT)
        if window is not None:
            a, b = window
            out["span_ref"] = SpanRef.from_text(scope.conv, idx, idx, turn.text, a, b).format()
            excerpt = turn.text[a:b]
            if _clean(excerpt):
                out["text"] = excerpt
            else:
                out["text_withheld"] = "sanitized"
    if turn.ts:
        out["at"] = turn.ts
    if extra:
        out.update(extra)
    return out


def _run_fields(run: CheckRun) -> dict[str, Any]:
    out: dict[str, Any] = {"status": run.status if run.typed or run.status == "unknown"
                           else uncertain_code(run)}
    if run.exit_code is not None:
        out["exit_code"] = run.exit_code
    return out


def _check(scope: Scope, run: CheckRun, runs: int) -> dict[str, Any]:
    out: dict[str, Any] = {"turn": run.call, "runs": runs}
    call = scope.turns[run.call]
    if scope.blocked(scope.conv, run.call, run.call):
        raise Withheld("suppressed")
    command = None
    if run.span is not None:
        a, b = run.span
        text = call.text[a:b]
        if text == run.command and "\n" not in text and len(text) <= MAX_COMMAND and _clean(text):
            command = text
            out["command_ref"] = SpanRef.from_text(scope.conv, run.call, run.call, call.text,
                                                   a, b).format()
    if command is not None:
        out["command"] = command
    else:
        out["command_withheld"] = "not_verbatim"
    return out


def _held(scope: Scope, trace: Trace) -> tuple[dict[str, Any] | None, list[str]]:
    """The last candidate held back as a change, and one code per held reason.

    Only when the lesson shows no change. A held candidate is context, not evidence: one
    that is suppressed, concealed or personal for this reader is left out (with its code)
    instead of withholding the lesson.
    """
    if trace.changes or trace.outcome not in ("pass_without_change", "unverified",
                                              "unresolved"):
        return None, []
    shown: list[tuple[int, str]] = []
    for idx, reason in trace.held:
        if idx in trace.claims or _concealed(scope, idx):
            continue
        shown.append((idx, reason))
    step = None
    while shown and step is None:
        idx, reason = shown[-1]
        try:
            step = _step(scope, "held_change", idx, prose=True,
                         extra={"evidence": _change_kind(scope.turns[idx]), "reason": reason})
        except Withheld:
            shown.pop()
    return step, list(dict.fromkeys(f"change_held_{reason}" for _idx, reason in shown))


def _concealed(scope: Scope, idx: int) -> bool:
    """A held candidate this reader may not see (it never withholds the lesson itself)."""
    flags = scope.status.get(idx) or {}
    return (scope.blocked(scope.conv, idx, idx) or flags.get("hidden") is True
            or flags.get("truncated") is True
            or scope.floor(scope.conv, idx, idx, scope.lane).rank > scope.reader.rank
            or (scope.reader is not PrivacyLane.PRIVATE and scope.personal(scope.turns[idx].text)))


def render(scope: Scope, trace: Trace) -> dict[str, Any]:
    """One lesson record (raises :class:`Withheld` when any step may not be shown)."""
    turns = scope.turns

    def change(role: str, idx: int) -> dict[str, Any] | None:
        turn = turns[idx]
        return _step(scope, role, idx, prose=True, window=trace.windows.get(idx),
                     extra={"evidence": _change_kind(turn)})

    steps: list[dict[str, Any] | None] = [
        _step(scope, "problem", trace.problem, prose=True),
        _step(scope, "failure", trace.failure.result, pattern=_ERROR_LINE,
              extra=_run_fields(trace.failure)),
    ]
    attempts = list(trace.attempts)
    final_attempt = attempts.pop() if trace.outcome == "failed_attempt" and attempts else None
    for changes, run in attempts:  # earlier tries: never presented as the solution
        steps.append(change("attempt", changes[-1]))
        steps.append(_step(scope, "attempt_result", run.result, pattern=_ERROR_LINE,
                           extra=_run_fields(run)))
    shown_changes = [c for c in trace.changes if c not in trace.claims]
    if final_attempt is not None:
        steps.append(change("change", final_attempt[0][-1]))
        steps.append(_step(scope, "result", final_attempt[1].result, pattern=_ERROR_LINE,
                           extra=_run_fields(final_attempt[1])))
    elif shown_changes and trace.outcome != "pass_without_change":
        reports = [c for c in shown_changes if turns[c].author != "tool_call"]
        edits = [c for c in shown_changes if turns[c].author == "tool_call"]
        steps.append(change("change", (reports or edits)[-1]))
        if reports and edits:  # the observed edit behind the reported change
            steps.append(change("edit", edits[-1]))
    held_step, held_codes = _held(scope, trace)
    steps.append(held_step)
    steps.extend(_step(scope, "correction", idx, prose=True) for idx in trace.corrections)
    if trace.final is not None:
        steps.append(_step(scope, "outcome", trace.final.result, pattern=_SUMMARY_LINE,
                           extra=_run_fields(trace.final)))
    if trace.regression is not None:
        steps.append(_step(scope, "regression", trace.regression.result, pattern=_ERROR_LINE,
                           extra=_run_fields(trace.regression)))
    if trace.outcome == "unverified" and trace.reruns and trace.reruns[-1].result is not None:
        rerun = trace.reruns[-1]
        steps.append(_step(scope, "rerun_result", rerun.result, pattern=_SUMMARY_LINE,
                           extra=_run_fields(rerun)))
    steps.extend(_step(scope, "unsupported_claim", idx, prose=True) for idx in trace.claims)
    shown = sorted((s for s in steps if s is not None), key=lambda s: (int(s["turn"]), s["role"]))
    check = _check(scope, trace.decisive, trace.runs)
    cited = [int(s["turn"]) for s in shown if s is not held_step]  # context never widens it
    lo = min([trace.failure.call, *cited])
    hi = max([int(check["turn"]), *cited])
    lane = scope.floor(scope.conv, lo, hi, scope.lane)
    if held_step is not None:  # its own lane is within the reader's (see _concealed)
        held_turn = int(held_step["turn"])
        lane = PrivacyLane.strictest(lane, scope.floor(scope.conv, held_turn, held_turn,
                                                       scope.lane))
    if any(step.get("personal") for step in shown):
        lane = PrivacyLane.PRIVATE
    if lane.rank > scope.reader.rank:
        raise Withheld("lane")
    # The failing call's turn names the check; its command is never digested (a withheld
    # command must not be confirmable through the id).
    digest = hashlib.sha256(
        f"{scope.run_id}\x00{scope.conv}\x00{trace.failure.call}".encode()
    ).hexdigest()[:16]
    return {
        "id": f"ls_{digest}", "status": trace.outcome,
        "run_id": scope.run_id, "conversation": scope.conv, "revision": scope.revision,
        "lane": lane.value, "check": check, "steps": shown,
        "uncertainty": list(dict.fromkeys([*trace.uncertain, *held_codes])),
        "review_only": True, "cycle": trace.cycle, "cycles": trace.cycles,
    }


def _change_kind(turn: Turn) -> str:
    return "edit_tool_call" if turn.author == "tool_call" else "assistant_report"


# -- reading the board --------------------------------------------------------------------
def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def latest_pins(board: sqlite3.Connection, project_key: str, run_id: str | None
                ) -> list[sqlite3.Row]:
    """The newest pinned version of every conversation of ``project_key`` (``run_id`` only)."""
    if not _has(board, "run_evidence_pins"):
        return []
    sql = ("SELECT p.run_id, p.conv_id, p.pin_hash, p.source_revision, p.privacy_lane, "
           "p.turn_count, COALESCE(r.created_at, '') AS created FROM run_evidence_pins p "
           "LEFT JOIN runs r ON r.run_id = p.run_id WHERE p.project_key = ?")
    params: list[Any] = [project_key]
    if run_id is not None:
        sql += " AND p.run_id = ?"
        params.append(run_id)
    best: dict[str, sqlite3.Row] = {}
    for row in board.execute(sql + " ORDER BY p.conv_id, created DESC, p.run_id DESC", params):
        best.setdefault(str(row["conv_id"]), row)
    return [best[c] for c in sorted(best)]


_FAILING = (
    "json_extract(turn_json, '$.author_kind') = 'tool_result' AND ("
    "json_extract(turn_json, '$.meta.is_error') = 1 OR "
    "(json_type(turn_json, '$.meta.exit_code') = 'integer' AND "
    "json_extract(turn_json, '$.meta.exit_code') <> 0) OR "
    "json_extract(turn_json, '$.meta.tool_status') IN ('failed', 'cancelled', 'timeout'))")
_TYPED = "json_type(turn_json, '$.meta') = 'object'"
_RESULT = "json_extract(turn_json, '$.author_kind') = 'tool_result'"


def pin_flags(proj: sqlite3.Connection, pins: Sequence[str]
              ) -> dict[str, tuple[bool, bool, bool]]:
    """``pin -> (typed failure, any tool result, any typed status)`` in one SQL pass.

    A cheap prefilter like :func:`pins_where` (each stored turn's JSON is read once);
    correctness never depends on it.
    """
    if not pins or not _has(proj, "projection_evidence_turns"):
        return {}
    found: dict[str, tuple[bool, bool, bool]] = {}
    for start in range(0, len(pins), _PIN_CHUNK):
        chunk = list(pins[start:start + _PIN_CHUNK])
        marks = ",".join("?" * len(chunk))
        for row in proj.execute(
                f"SELECT pin_hash, MAX({_FAILING}), MAX({_RESULT}), MAX({_TYPED}) "
                f"FROM projection_evidence_turns WHERE pin_hash IN ({marks}) "
                "AND json_valid(turn_json) GROUP BY pin_hash", chunk):
            found[str(row[0])] = (bool(row[1]), bool(row[2]), bool(row[3]))
    return found


def pins_where(proj: sqlite3.Connection, pins: Sequence[str], condition: str) -> set[str]:
    """Pins with at least one stored turn matching ``condition`` (a cheap SQL prefilter).

    Only fixed module conditions are passed. Correctness never depends on the result:
    every selected version is re-read, digest-verified and classified in full afterwards.
    """
    if not pins or not _has(proj, "projection_evidence_turns"):
        return set()
    found: set[str] = set()
    for start in range(0, len(pins), _PIN_CHUNK):
        chunk = list(pins[start:start + _PIN_CHUNK])
        marks = ",".join("?" * len(chunk))
        found.update(str(r[0]) for r in proj.execute(
            "SELECT DISTINCT pin_hash FROM projection_evidence_turns WHERE pin_hash IN "
            f"({marks}) AND json_valid(turn_json) AND {condition}", chunk))
    return found


def _harness(board: sqlite3.Connection, conv: str) -> str | None:
    """The source harness label (a fixed adapter id) of one conversation, when recorded."""
    try:
        row = board.execute("SELECT harness FROM conversations WHERE conv_id = ?",
                            (conv,)).fetchone()
    except sqlite3.Error:
        return None
    value = str(row[0]) if row is not None and row[0] else ""
    return value if re.fullmatch(r"[a-z0-9_.-]{1,40}", value) else None


def _live_revision(proj: sqlite3.Connection, conv: str, revision: str, turn_count: int
                   ) -> tuple[str, list[PrivacyLane]]:
    rows = proj.execute(
        "SELECT source_revision, privacy_lane FROM projection_turns WHERE conv_id = ?",
        (conv,)).fetchall()
    lanes = [lane_of(r[1]) for r in rows]
    same = bool(rows) and len(rows) == turn_count and {str(r[0]) for r in rows} == {revision}
    return ("current" if same else "changed"), lanes


def _matches(record: Mapping[str, Any], terms: Sequence[str]) -> bool:
    if not terms:
        return True
    hay = " ".join([str(record["check"].get("command") or "")]
                   + [str(s.get("text") or "") for s in record["steps"]]).casefold()
    return all(term in hay for term in terms)


def _newest(record: Mapping[str, Any]) -> str:
    return max((str(s.get("at") or "") for s in record["steps"]), default="")


def _repeat_blocked(guard: Any, held: Any, digests: Mapping[int, str]) -> Any:
    """Withhold steps citing withdrawn messages, including repeats across versions."""
    version = held.version(digests)

    def blocked(conv: str, start: int, end: int) -> bool:
        return guard.turns_blocked(conv, start, end) or any(
            version.cites(i) or version.withholds_turn(digests.get(i, ""))
            for i in range(start, end + 1))

    return blocked


def query_terms(query: str | None) -> list[str]:
    return [t for t in (query or "").casefold().split() if len(t) >= 2][:8]


def collect(
    board: sqlite3.Connection,
    proj: sqlite3.Connection,
    *,
    project_key: str,
    reader: PrivacyLane,
    guard: Any,
    ledger: Any,
    personal: Any,
    run_id: str | None = None,
    query: str | None = None,
    statuses: Iterable[str] | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    scan_offset: int = 0,
) -> dict[str, Any]:
    """Lessons of one project's scan window (read-only; see the module docstring).

    ``guard``/``ledger`` are the shared readers'. The window starts at the
    ``scan_offset``-th pinned conversation (by id); ``next_scan_offset`` is returned when
    the per-call budget stopped it before the last one.
    """
    counts: Counter[str] = Counter({k: 0 for k in COUNT_KEYS})
    wanted = set(statuses or OUTCOMES)
    terms = query_terms(query)
    pins = latest_pins(board, project_key, run_id)
    counts["conversations_pinned"] = len(pins)
    next_scan: int | None = None
    turns_read = 0
    records: list[dict[str, Any]] = []
    by_check: dict[str, set[str]] = {}
    for index, pin, flags in _window_pins(proj, pins, scan_offset):
        failing, with_result, typed = flags
        if failing and (counts["conversations_examined"] >= MAX_CONVERSATIONS
                        or turns_read >= MAX_TURNS):
            next_scan = index  # the first conversation this window does not read
            break
        counts["conversations_scanned"] += 1
        if with_result and not typed:
            counts["versions_without_status"] += 1
        if not failing:
            continue
        counts["conversations_with_failures"] += 1
        conv, run = str(pin["conv_id"]), str(pin["run_id"])
        held = guard.repeats(board, conv, proj)  # same-chat repeats of withdrawn text
        if guard.conversation_blocked(board, conv) or held.refused:
            counts["withheld_suppressed"] += 1
            continue
        try:
            row = pin_row(board, run, conv)
            if row is None:
                continue
            raw = pinned_turn_range(proj, str(pin["pin_hash"]), 0, int(pin["turn_count"]) - 1,
                                    binding=(row, conv))
            header = verified_pin_header(proj, str(pin["pin_hash"]))
            status = historical_status(board, proj, run, conv, suppressed=guard.index) or {}
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            counts["unverifiable_versions"] += 1
            continue
        counts["conversations_examined"] += 1
        turns_read += len(raw)
        turns = {int(t["turn_index"]): Turn(int(t["turn_index"]), str(t["author_kind"]),
                                            str(t.get("message_kind") or "text"),
                                            str(t["text"]), t.get("ts")) for t in raw}
        revision, live_lanes = _live_revision(proj, conv, str(pin["source_revision"]),
                                              int(pin["turn_count"]))
        harness = _harness(board, conv)
        blocked = guard.turns_blocked
        if not held.empty:  # a withdrawn turn's full text, current or of this version
            blocked = _repeat_blocked(guard, held, {int(t["turn_index"]): str(t["text_hash"])
                                                    for t in raw})
        scope = Scope(conv, run, turns, revision,
                      PrivacyLane.strictest(lane_of(pin["privacy_lane"]), *live_lanes),
                      reader, blocked, personal, ledger.effective, status)
        for trace in extract_traces(conv, turns, status, header):
            try:
                record = render(scope, trace)
            except Withheld as exc:
                counts[f"withheld_{exc.reason}"] += 1
                continue
            counts[trace.outcome] += 1
            if trace.claims:
                counts["unsupported_claims"] += 1
            if revision != "current":
                counts["historical"] += 1
            if trace.outcome == "confirmed":
                by_check.setdefault(trace.key, set()).add(conv)
            if harness:
                record["harness"] = harness
            record["_key"] = trace.key
            records.append(record)
    for record in records:
        key = record.pop("_key")
        record["occurrences"] = (len(by_check.get(key, ())) if record["status"] == "confirmed"
                                 else 0)
    chosen = [r for r in records if r["status"] in wanted and _matches(r, terms)]
    chosen.sort(key=lambda r: (r["conversation"], r["check"]["turn"]))
    chosen.sort(key=_newest, reverse=True)
    chosen.sort(key=lambda r: _ORDER.get(r["status"], 99))
    page = chosen[offset:offset + limit]
    out: dict[str, Any] = {
        "schema": SCHEMA, "counts": dict(counts), "lessons": page, "count": len(page),
        "matched": len(chosen), "offset": offset, "scan_offset": scan_offset,
    }
    if offset + limit < len(chosen):
        out["next_offset"] = offset + limit
    if next_scan is not None:
        out["next_scan_offset"] = next_scan
        out["truncated"] = ["conversations"]
    return out


def _window_pins(proj: sqlite3.Connection, pins: Sequence[sqlite3.Row], scan_offset: int
                 ) -> Iterable[tuple[int, sqlite3.Row, tuple[bool, bool, bool]]]:
    """``(index, pin, prefilter flags)`` from ``scan_offset`` on, prefiltered lazily.

    Only the chunks the window reaches are prefiltered, so paging through a long project
    reads each stored turn's JSON about once overall.
    """
    for start in range(max(0, scan_offset), len(pins), _PIN_CHUNK):
        chunk = pins[start:start + _PIN_CHUNK]
        flags = pin_flags(proj, [str(p["pin_hash"]) for p in chunk])
        for index, pin in enumerate(chunk, start):
            yield index, pin, flags.get(str(pin["pin_hash"]), (False, False, False))


__all__ = [
    "COUNT_KEYS",
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "MAX_SCAN_OFFSET",
    "SCHEMA",
    "Scope",
    "Withheld",
    "collect",
    "latest_pins",
    "pin_flags",
    "pins_where",
    "query_terms",
    "render",
]
