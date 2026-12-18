"""Evidenced recovery sequences from frozen transcripts (``aitopsy lessons``).

A *lesson* here is an observed sequence inside **one** pinned conversation version and
**one** recorded episode: a verification check failed, a change was demonstrated, and the
**same** check ran again. Nothing is inferred across conversations, nothing is executed,
and no model is called. The reader works on any board whose runs pinned evidence (every
``plan-run`` pins) and never writes.

Binding rules (deliberately conservative):

* **check** -- a visible ``tool_call`` turn whose own command (parsed from the pinned call
  text, never from a result) runs a verification (:func:`~aitopsy.utilization.outcomes.
  is_verification`: reading, echoing, ``--version``, collection, installs, ``|| true`` and
  ambiguous scripts are not runs). Runs of one check are grouped by the command with the
  whitespace outside quotes collapsed. A hidden or truncated call is never a check.
* **result** -- a ``tool_result`` turn bound to its call only through the pinned
  ``call_turn`` reference (:func:`~aitopsy.evidence.projection_history.historical_status`):
  set by the pinner only when exactly one call and one result share a typed id. A result
  whose id is reused, missing or points elsewhere never answers a check.
* **status** -- :func:`~aitopsy.utilization.outcomes.classify` over the pinned typed
  status. A failure counts only with a typed failure (non-zero exit, ``is_error``, failed
  or stopped category). A pass needs a typed success (exit ``0``, ``is_error`` false,
  ``succeeded``) *and* the runner's own passing summary
  (:func:`~aitopsy.utilization.outcomes.summary_passed`): ``0 passed, 17 skipped`` is
  skipped and a bare exit ``0`` without a summary proves nothing (``no_pass_summary``). A
  status masked by ``| tail`` or ``; echo`` is never typed (``status_masked``), and a run
  the user rejected or interrupted is ``denied``, never a failure. Pins written before
  statuses were frozen carry none: their checks stay ``unknown``. A newer live turn never
  lends its status or command to an older version.
* **change** -- something demonstrated strictly between the failure's result and the
  re-run's call:

  - an edit tool call (``Edit``, ``apply_patch``, ``write_to_file`` ...) whose *own*
    paired result is a typed success, recorded inside the episode before the re-run
    started (``edit_tool_call``). A failed, rejected, unpaired, untyped, hidden or late
    edit is held back (``edit_failed``, ``edit_unconfirmed``);
  - or a visible assistant sentence that reports an action already performed
    (:func:`change_report`, ``assistant_report``): first person ("I changed ...", "I've
    updated ...", "We now default ...") or a leading past-tense verb with its object
    ("Fixed the empty title check in src/catalog.py."). Questions, plans and future
    intent, hedges, conditions, denials ("I did not change anything"), failure reports
    ("The edit could not be applied"), status and "tests passed" prose, filler and quoted
    or fenced text never count. A report is what the assistant *said*: when no edit was
    observed the lesson carries ``change_reported_only``.

  Reasoning, ``meta`` and hidden turns are never read as a change and never shown.

  When multiple checks are failing, a change must name a file associated with the
  check's current failure. The file may come from an edit argument, a patch header
  or a report. A change that matches a different failure is held as ``other_check``.
  Without any match it is held as ``ambiguous_check``. A file named by both failures
  can support both observations. A passing run closes the earlier association.
* **masked re-run** -- the identical command (same runner, arguments and quoting) followed
  by exactly one simple output filter that takes the exit status (``pytest x | tail -1``)
  is grouped with that check as an untyped re-run (``status_masked``): it can leave a
  cycle ``unverified``, never pass or fail it. ``pipefail``, ``; echo``, a quoted ``|``,
  other arguments or runners stay distinct checks.

**Cycles.** All runs of one check in one episode are read in turn order. A typed failure
opens a cycle and the first later typed pass that *started after that failure was
emitted* closes it: a run started earlier overlaps the failure and never answers it
(``overlapping_run``). A later typed failure of the same check marks the closed cycle
``regressed`` and opens the next one, so ``fail -> pass -> fail -> change -> pass`` keeps
the earlier lesson and lists the newer ``confirmed`` recovery with its own failure, change
and re-run. A follow-up cycle is listed only once its check ran again; a later success of
a different check never confirms anything (``different_check_passed``).

Outcomes (:data:`OUTCOMES`): ``confirmed`` (failure -> demonstrated change -> the same
check passed and did not fail again), ``regressed`` (it passed after the change, then the
same check failed again), ``failed_attempt`` (a change was tried and the check still
failed), ``unverified`` (the re-run's result is unknown, skipped, denied, masked, without
a passing summary, timed out without a typed status or unpaired), ``pass_without_change``
(it passed again with no demonstrated change: flaky, unexplained or only talked about) and
``unresolved`` (the check never ran again). A ``confirmed`` sequence is an observation,
not a proven cause, and a single one never becomes an automatic proposal: proposals keep
their own recurrence threshold. :mod:`aitopsy.utilization.lesson_view` cites and lists
them.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.evidence.projection_history import CALL_TURN_KEY
from aitopsy.evidence.status import TOOL_STATUS_KEY, is_non_success
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import success_evidence
from aitopsy.utilization.outcomes import (
    COMMAND_KEYS,
    classify,
    command_key,
    is_verification,
    status_masked,
    summary_passed,
)

OUTCOMES = ("confirmed", "regressed", "failed_attempt", "unverified", "pass_without_change",
            "unresolved")
PROSE_KINDS = frozenset({"text", "code", "diff"})
MAX_COMMAND = 240
MAX_REPORT_CHARS = 4000  # assistant text read per turn when looking for a change report
# Why a candidate was not accepted as a demonstrated change (bounded codes).
HELD_REASONS = ("negated", "question", "intent", "hedged", "status", "filler", "edit_failed",
                "edit_unconfirmed", "other_check", "ambiguous_check")
MAX_TARGET_CHARS = 4000  # failure output read per run for the files it names
# A file-like token: optional directories, a name and a short alphabetic extension.
_PATH_RE = re.compile(r"(?:[\w.-]+[/\\])*[\w-][\w.-]*\.[A-Za-z][A-Za-z0-9]{0,7}(?![\w/\\])")
_PATCH_FILE = re.compile(r"(?m)^\*\*\* (?:Update|Add|Delete) File: (\S[^\n]*?)\s*$")
_PATH_KEYS = ("file_path", "path", "filePath", "target_file", "TargetFile", "targetFile",
              "filename", "notebook_path", "absolute_path", "AbsolutePath")
# File names that say nothing about what they hold: their directory names the target.
_GENERIC_NAMES = frozenset({"__init__", "__main__", "index", "main", "mod", "lib", "conftest",
                            "setup"})
_SIMPLE_STAGE = re.compile(r"\s*[\w./+-]+(?:\s+[\w./=+:,-]+)*\s*")

_CALL_RE = re.compile(r"\s*([A-Za-z_][\w.:-]{0,63})\((.*)\)\s*", re.S)
_EDIT_TOOL = re.compile(
    r"(?i)^(?:edit|multiedit|multi_edit|write|write_file|write_to_file|create_file|"
    r"str_replace\w*|apply_patch|replace_file_content|multi_replace_file_content|"
    r"replace_in_file|edit_file|search_replace|apply_diff|notebookedit|patch|"
    r"insert_edit_into_file)$"
)
_SHELL_TOOL = re.compile(r"(?i)^(?:shell|bash|exec_command|local_shell|run_command)$")


# -- change reports ------------------------------------------------------------------------
# Code-change verbs (base forms). Past forms are derived; ``-ize`` verbs also get ``-ise``.
_VERB_BASES = frozenset(re.findall(r"\S+", """
add adjust align amend append apply bump cap change clamp coerce convert correct create
decouple default delete deduplicate disable downgrade drop edit enable escape extend extract
fix gate guard handle harden hoist implement increase decrease initialize inline insert
introduce invert isolate limit lower map memoize merge migrate modify move normalize
override parameterize patch pin plug port prefix preserve prune quote raise refactor
reformat register reimplement relax remove rename reorder repair replace reset restore
restructure revert rewire rewrite round sanitize serialize set shorten simplify sort split
standardize strip stub substitute swap switch tighten toggle trim truncate tweak uncomment
undo unify unwrap update upgrade widen wire wrap write
"""))
_IRREGULAR = {"set": ("set",), "split": ("split",), "rewrite": ("rewrote", "rewritten"),
              "write": ("wrote", "written"), "undo": ("undid", "undone")}
_DOUBLED = frozenset({"cap", "drop", "map", "pin", "plug", "strip", "stub", "swap", "trim",
                      "wrap"})


def _past(base: str) -> tuple[str, ...]:
    if base in _IRREGULAR:
        return _IRREGULAR[base]
    if base.endswith("e"):
        return (base + "d",)
    if base.endswith("y") and base[-2] not in "aeiou":
        return (base[:-1] + "ied",)
    return (base + base[-1] + "ed",) if base in _DOUBLED else (base + "ed",)


def _forms() -> dict[str, frozenset[str]]:
    forms: dict[str, set[str]] = {}
    for base in _VERB_BASES:
        for variant in {base, base[:-3] + "ise" if base.endswith("ize") else base}:
            forms.setdefault(variant, set()).add("base")
            for past in _past(variant):
                forms.setdefault(past, set()).add("past")
    return {word: frozenset(kinds) for word, kinds in forms.items()}


_FORMS = _forms()
_SUBJECTS = frozenset({"i", "we"})
_PERFECT_SUBJECTS = frozenset({"i've", "we've"})
_ADVERBS = frozenset(re.findall(r"\S+", """
also just now then first finally simply additionally instead already again further
therefore accordingly likewise similarly next quickly explicitly manually carefully very
only still both
"""))
_INTENT = frozenset(re.findall(r"\S+", """
will shall would should could can may might must going gonna want wants plan plans
planning need needs let lets let's try trying about to i'll we'll i'd we'd
"""))
_DETERMINERS = frozenset(re.findall(r"\S+", """
the a an this that these those its their our my your his her each every all both some any
another one two three
"""))
_NEGATIVE_OBJECTS = frozenset({"nothing", "none", "no"})
_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
_QUOTED_RE = re.compile(
    r'"[^"\n]{0,300}"|“[^”\n]{0,300}”|`[^`\n]{1,300}`'
    r"|(?<![\w'`])'(?=[^\s'])[^'\n]{1,300}?(?<=[^\s'])'(?![\w'`])")
_QUOTE_LINE_RE = re.compile(r"(?m)^[ \t]*>[^\n]*")
_PLACEHOLDER = "qqq"  # a neutral content word standing in for quoted text


@dataclass(frozen=True, slots=True)
class Report:
    """Whether an assistant text reports a performed change, and why not when it does not.

    ``window`` is the exact ``[start, end)`` of the reporting sentence in the text.
    """

    accepted: bool
    reason: str  # "reported", or one of HELD_REASONS
    window: tuple[int, int] | None = None


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


def _neutral(match: re.Match[str]) -> str:
    size = len(match.group())
    return _PLACEHOLDER + " " * (size - len(_PLACEHOLDER)) if size >= len(_PLACEHOLDER) \
        else " " * size


def _mask(text: str) -> str:
    """``text`` with fenced code and quotation lines blanked and quoted spans neutralized.

    Offsets are preserved, so a sentence found here is the same span of the original.
    """
    text = _FENCE_RE.sub(_blank, text)
    text = _QUOTE_LINE_RE.sub(_blank, text)
    return _QUOTED_RE.sub(_neutral, text)


def _adverb(word: str) -> bool:
    return word in _ADVERBS or (word.endswith("ly") and len(word) > 4 and word not in _FORMS)


def _previous(tokens: Sequence[lex.Token], idx: int) -> int:
    idx -= 1
    while idx >= 0 and _adverb(tokens[idx].text):
        idx -= 1
    return idx


def _object_next(sent: lex.Sentence, idx: int) -> bool:
    """A determiner, a quoted span or a literal (path, value) directly follows the verb."""
    tokens = sent.tokens
    if idx + 1 < len(tokens) and tokens[idx + 1].text in _DETERMINERS | {_PLACEHOLDER}:
        return True
    end = tokens[idx].end
    return any(lit.start >= end and not sent.text[end:lit.start].strip()
               for lit in sent.literals)


def _agentive(sent: lex.Sentence, idx: int, kinds: frozenset[str]) -> bool:
    """The verb at ``idx`` is in a reporting position (subject, perfect, or leading)."""
    tokens = sent.tokens
    prev = _previous(tokens, idx)
    word = tokens[prev].text if prev >= 0 else None
    if word in _SUBJECTS:
        return True  # "I changed ...", "We now default ..."
    if "past" not in kinds:
        return False
    if word in _PERFECT_SUBJECTS:
        return True
    if word in ("have", "has", "had"):
        before = _previous(tokens, prev)
        return before >= 0 and tokens[before].text in _SUBJECTS
    if word == "and":  # "I read the log and replaced ..."
        return any(t.text in _SUBJECTS | _PERFECT_SUBJECTS for t in tokens[:prev])
    if word is None:  # "Fixed the empty title check ..."
        lead = sent.text[:tokens[0].start] if tokens else ""
        return not lead.strip(" \t-*•>#`'\"(0123456789.)") and _object_next(sent, idx)
    return False


def _has_object(sent: lex.Sentence, idx: int) -> bool:
    end = sent.tokens[idx].end
    return (any(t.content for t in sent.tokens[idx + 1:])
            or any(lit.start >= end for lit in sent.literals))


def _clause_reason(sent: lex.Sentence) -> str | None:
    """``"reported"`` when the clause reports a performed change, else a held reason."""
    reasons: list[str] = []
    tokens = sent.tokens
    for idx, tok in enumerate(tokens):
        kinds = _FORMS.get(tok.text)
        if kinds is None:
            continue
        after = {t.text for t in tokens[idx + 1:idx + 3]}
        if sent.negated[idx] or after & _NEGATIVE_OBJECTS:
            reasons.append("negated")
            continue
        if {t.text for t in tokens[max(0, idx - 3):idx]} & _INTENT:
            reasons.append("intent")
            continue
        if not _agentive(sent, idx, kinds):
            continue
        if not _has_object(sent, idx):
            reasons.append("status")  # "Fixed!", "I fixed it."
            continue
        return "reported"
    return next((r for r in ("negated", "intent", "status") if r in reasons), None)


def change_report(text: str) -> Report:
    """Does ``text`` (an assistant turn) report a change already performed? (pure)

    Only the first :data:`MAX_REPORT_CHARS` characters are read. See the module docstring.
    """
    source = (text or "")[:MAX_REPORT_CHARS]
    masked = _mask(source)
    reasons: set[str] = set()
    for start, end in lex.sentence_bounds(masked):
        sent = lex.analyse(masked[start:end])
        if sent.question:
            reasons.add("question")
            continue
        if sent.conditional:
            reasons.add("intent")
            continue
        if sent.hedged:
            reasons.add("hedged")
            continue
        found: str | None = None
        for clause in lex.clauses(sent.text):
            main = lex.main_clause(clause)
            if not main.strip():
                continue
            reason = _clause_reason(lex.analyse(main))
            if reason == "reported":
                return Report(True, "reported", (start, end))
            found = found or reason
        if found:
            reasons.add(found)
        elif sent.request:
            reasons.add("intent")
        elif any(lex.outcome_terms(sent)):
            reasons.add("status")
    order = ("negated", "question", "intent", "hedged", "status")
    return Report(False, next((r for r in order if r in reasons), "filler"))


# -- checks and their results ------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Turn:
    """One frozen turn of a pinned conversation version."""

    index: int
    author: str
    kind: str
    text: str
    ts: str | None = None


@dataclass(frozen=True, slots=True)
class CheckRun:
    """One execution of a verification check and its unambiguously paired result."""

    call: int
    result: int | None
    key: str  # command with whitespace outside quotes collapsed: grouping only
    command: str
    span: tuple[int, int] | None  # the command's verbatim offsets inside the call text
    status: str  # an OutcomeStatus value
    typed: bool  # backed by the pinned typed status (and, for a pass, by its summary)
    exit_code: int | None = None
    note: str | None = None  # why a classified pass/failure is not typed

    @property
    def passed(self) -> bool:
        return self.status == "passed" and self.typed

    @property
    def failed(self) -> bool:
        return self.status in ("failed", "timed_out") and self.typed


@dataclass(slots=True)
class Trace:
    """One failure cycle of one check in one episode (see the module docstring)."""

    episode: tuple[int, int]
    key: str
    failure: CheckRun
    outcome: str = "unresolved"
    attempts: list[tuple[tuple[int, ...], CheckRun]] = field(default_factory=list)
    final: CheckRun | None = None
    regression: CheckRun | None = None
    changes: tuple[int, ...] = ()
    corrections: tuple[int, ...] = ()
    claims: tuple[int, ...] = ()
    problem: int | None = None
    uncertain: tuple[str, ...] = ()
    runs: int = 1
    reruns: tuple[CheckRun, ...] = ()  # re-runs without a typed outcome after the last failure
    held: tuple[tuple[int, str], ...] = ()  # (turn, reason): candidates not shown as a change
    windows: dict[int, tuple[int, int]] = field(default_factory=dict)  # report sentences
    cycle: int = 1  # position among this check's cycles in the episode
    cycles: int = 1

    @property
    def decisive(self) -> CheckRun:
        """The run that decided the outcome (the check shown with the lesson)."""
        if self.final is not None:
            return self.final
        if self.outcome == "unverified" and self.reruns:
            return self.reruns[-1]
        if self.outcome == "failed_attempt" and self.attempts:
            return self.attempts[-1][1]
        return self.failure


# -- parsing ------------------------------------------------------------------------------
def parse_call(text: str) -> tuple[str | None, str | None, tuple[int, int] | None]:
    """``(tool name, command, verbatim command offsets)`` of one pinned call text.

    Adapters render calls as ``Name({json arguments})``; the command is the ``command`` /
    ``cmd`` / ``CommandLine`` argument. Offsets are given only when the command occurs
    verbatim (unescaped) inside the call text, so a displayed command is always an exact
    contiguous substring. A list command is quoted back into one script for grouping and
    reading only (never shown). A bare single-line call text is read as the command itself
    (older renderings).
    """
    raw = text or ""
    match = _CALL_RE.fullmatch(raw)
    if match is None:
        line = raw.strip()
        if line and "\n" not in line and len(line) <= MAX_COMMAND and not line.startswith("{"):
            start = raw.find(line)
            return None, line, (start, start + len(line))
        return None, None, None
    name = match.group(1)
    try:
        args = json.loads(match.group(2))
    except (ValueError, RecursionError):
        return name, None, None
    if not isinstance(args, dict):
        return name, None, None
    value = next((args[k] for k in COMMAND_KEYS if k in args), None)
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return name, shlex.join(value), None  # grouping only: never shown as a quote
    if not isinstance(value, str) or not value.strip():
        return name, None, None
    start = raw.find(value, match.start(2))
    return name, value, ((start, start + len(value)) if start >= 0 else None)


def _event(conv: str, turn: Turn, meta: Mapping[str, Any]) -> CanonicalEvent:
    try:
        kind = MessageKind(turn.kind)
    except ValueError:
        kind = MessageKind.META  # an unknown kind is never read as an outcome
    try:
        author = AuthorKind(turn.author)
    except ValueError:
        author = AuthorKind.SYSTEM
    return CanonicalEvent(f"{conv}:{turn.index}", conv, turn.index, author, kind,
                          (ContentBlock(kind, turn.text, meta=dict(meta)),), turn.ts)


def _exit_code(meta: Mapping[str, Any]) -> int | None:
    code = meta.get("exit_code")
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _typed_success(meta: Mapping[str, Any]) -> bool:
    if is_non_success(meta):
        return False
    return (_exit_code(meta) == 0 or meta.get("is_error") is False
            or meta.get(TOOL_STATUS_KEY) == "succeeded")


def _concealed(meta: Mapping[str, Any]) -> bool:
    return meta.get("hidden") is True or meta.get("truncated") is True


def _pairs(turns: Mapping[int, Turn], status: Mapping[int, Mapping[str, Any]]
           ) -> dict[int, int]:
    """``call turn -> result turn`` through the pinned ``call_turn`` (two claimants: none)."""
    paired: dict[int, int | None] = {}
    for idx, meta in status.items():
        turn = turns.get(idx)
        if turn is None or turn.author != "tool_result":
            continue
        call = meta.get(CALL_TURN_KEY)
        if (isinstance(call, int) and not isinstance(call, bool) and call < idx
                and call in turns and turns[call].author == "tool_call"):
            paired[call] = None if call in paired else idx
    return {call: result for call, result in paired.items() if result is not None}


def _check_runs(conv: str, turns: Mapping[int, Turn], status: Mapping[int, Mapping[str, Any]],
                pairs: Mapping[int, int]) -> list[CheckRun]:
    runs: list[CheckRun] = []
    for idx in sorted(turns):
        call = turns[idx]
        cmeta = status.get(idx) or {}
        if call.author != "tool_call" or call.kind in ("thinking", "meta") or _concealed(cmeta):
            continue
        _name, command, span = parse_call(call.text)
        if not command or not is_verification(command):
            continue
        key = command_key(command)
        result = pairs.get(idx)
        if result is None:
            runs.append(CheckRun(idx, None, key, command, span, "unknown", False))
            continue
        rmeta = status.get(result) or {}
        outcome = classify(_event(conv, call, cmeta), _event(conv, turns[result], rmeta)).value
        note: str | None = None
        typed = False
        if outcome in ("failed", "timed_out"):
            typed = is_non_success(rmeta)
        elif outcome == "passed":
            typed = _typed_success(rmeta)
            if typed and not summary_passed(turns[result].text):
                typed, note = False, "no_pass_summary"
        if typed and status_masked(command):
            typed, note = False, "status_masked"
        runs.append(CheckRun(idx, result, key, command, span, outcome, typed, _exit_code(rmeta),
                             note))
    return runs


def check_runs(conv: str, turns: Mapping[int, Turn],
               status: Mapping[int, Mapping[str, Any]]) -> list[CheckRun]:
    """Every verification call of one version, in turn order, with its paired result."""
    return _check_runs(conv, turns, status, _pairs(turns, status))


def _episodes(header: Mapping[str, Any], turns: Mapping[int, Turn]) -> list[tuple[int, int]]:
    """Inclusive episode bounds frozen with the version (one span when none were recorded)."""
    spans: list[tuple[int, int]] = []
    for item in header.get("episodes") or ():
        if (isinstance(item, list | tuple) and len(item) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in item)
                and 0 <= item[0] <= item[1]):
            spans.append((int(item[0]), int(item[1])))
    if spans:
        return sorted(set(spans))
    return [(min(turns), max(turns))] if turns else []


def _episode_of(spans: Sequence[tuple[int, int]], turn: int) -> tuple[int, int] | None:
    return next((s for s in spans if s[0] <= turn <= s[1]), None)


@dataclass(frozen=True, slots=True)
class _Span:
    changes: tuple[int, ...]
    corrections: tuple[int, ...]
    held: tuple[tuple[int, str], ...]
    windows: dict[int, tuple[int, int]]


class _Version:
    """One pinned version: its turns, typed status, call pairs and episode bounds."""

    def __init__(self, conv: str, turns: Mapping[int, Turn],
                 status: Mapping[int, Mapping[str, Any]], spans: list[tuple[int, int]]) -> None:
        self.conv, self.turns, self.status, self.spans = conv, turns, status, spans
        self.pairs = _pairs(turns, status)
        self._reports: dict[int, Report] = {}
        self.groups: dict[tuple[tuple[int, int], str], list[CheckRun]] = {}
        self._run_targets: dict[int, frozenset[str]] = {}
        self._matches: dict[int, frozenset[str] | None] = {}

    def _matching_checks(self, idx: int, named: frozenset[str], episode: tuple[int, int]
                         ) -> frozenset[str] | None:
        """Return matching checks, or None if the change has no competing failures.

        Compare typed results in the order they arrived. A previous cycle's files
        cannot assign a change after that check has passed. Only the latest typed
        failure of each open check supplies names.
        """
        pending = []
        for (span, _), runs in self.groups.items():
            if span != episode:
                continue
            last = max((r for r in runs if r.result is not None and r.result < idx
                        and (r.failed or r.passed)), key=lambda r: r.result or 0, default=None)
            if last is not None and last.failed:
                pending.append(last)
        if len(pending) < 2:
            return None
        matches = set()
        for run in pending:
            if run.call not in self._run_targets:
                assert run.result is not None
                text = self.turns[run.result].text[:MAX_TARGET_CHARS]
                self._run_targets[run.call] = _stems(run.command) | _stems(text)
            if named & self._run_targets[run.call]:
                matches.add(run.key)
        return frozenset(matches)

    def _assignment(self, idx: int, named: frozenset[str], episode: tuple[int, int],
                    key: str | None) -> str | None:
        """A single edit or report has the same targets in every competing trace."""
        if key is None or len(self.groups) < 2:
            return None
        if idx not in self._matches:
            self._matches[idx] = self._matching_checks(idx, named, episode)
        matches = self._matches[idx]
        if matches is None or key in matches:
            return None
        return "other_check" if matches else "ambiguous_check"

    def report(self, idx: int) -> Report:
        if idx not in self._reports:
            self._reports[idx] = change_report(self.turns[idx].text)
        return self._reports[idx]

    def edit_held(self, idx: int, before: int, episode: tuple[int, int]) -> str | None:
        """Why an edit call is not a demonstrated change (``None``: its own result proves it)."""
        if _concealed(self.status.get(idx) or {}):
            return "edit_unconfirmed"
        result = self.pairs.get(idx)
        if result is None or result >= before or _episode_of(self.spans, result) != episode:
            return "edit_unconfirmed"  # unpaired, after the next check started, or elsewhere
        turn, meta = self.turns[result], self.status.get(result) or {}
        if turn.kind in ("thinking", "meta") or _concealed(meta):
            return "edit_unconfirmed"
        if is_non_success(meta):
            return "edit_failed"
        if _typed_success(meta):
            return None
        return "edit_failed" if turn.kind == "error" else "edit_unconfirmed"

    def between(self, lo: int, hi: int, episode: tuple[int, int], key: str | None = None
                ) -> _Span:
        """Changes, typed corrections and held candidates strictly between ``lo`` and ``hi``.

        When several checks are failing, hold changes that do not match this check.
        """
        changes: list[int] = []
        corrections: list[int] = []
        held: list[tuple[int, str]] = []
        windows: dict[int, tuple[int, int]] = {}
        for idx in range(lo + 1, hi):
            turn = self.turns.get(idx)
            if turn is None or not turn.text.strip():
                continue
            if turn.author == "assistant" and turn.kind in PROSE_KINDS:
                report = self.report(idx)
                if report.accepted and report.window is not None:
                    a, b = report.window
                    reason = self._assignment(idx, _stems(turn.text[a:b]), episode, key)
                    if reason is not None:
                        held.append((idx, reason))
                        continue
                    changes.append(idx)
                    windows[idx] = report.window
                else:
                    held.append((idx, report.reason))
            elif (turn.author == "tool_call" and turn.kind not in ("thinking", "meta")
                  and _edit_call(turn.text)):
                reason = self.edit_held(idx, hi, episode)
                if reason is None:
                    reason = self._assignment(idx, _edit_paths(turn.text), episode, key)
                if reason is None:
                    changes.append(idx)
                else:
                    held.append((idx, reason))
            elif turn.author == "human_typed" and turn.kind in PROSE_KINDS:
                corrections.append(idx)
        return _Span(tuple(changes), tuple(corrections), tuple(held), windows)


def _stem(path: str) -> str | None:
    """What a file is about: its name without extension or test affix (lower case)."""
    parts = [p for p in re.split(r"[/\\]", path.strip().lower()) if p]
    if not parts:
        return None
    name = parts[-1].rsplit(".", 1)[0] if "." in parts[-1] else parts[-1]
    for suffix in (".test", ".spec", "_tests", "_test"):
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[:-len(suffix)]
    for prefix in ("tests_", "test_"):
        if name.startswith(prefix) and len(name) > len(prefix):
            name = name[len(prefix):]
    if name in _GENERIC_NAMES:
        name = parts[-2] if len(parts) > 1 else ""
    name = name.strip("._-")
    return name or None


def _stems(text: str) -> frozenset[str]:
    """The files a text names (see :func:`_stem`)."""
    return frozenset(s for p in _PATH_RE.findall(text or "") if (s := _stem(p)))


def _edit_paths(text: str) -> frozenset[str]:
    """The files an edit call names in its own typed path arguments or patch headers."""
    match = _CALL_RE.fullmatch(text or "")
    if match is None:
        return frozenset()
    body = match.group(2)
    try:
        args = json.loads(body)
    except (ValueError, RecursionError):
        args = None
    paths: list[str] = []
    strings = [body]
    if isinstance(args, dict):
        paths = [v for k in _PATH_KEYS if isinstance(v := args.get(k), str)]
        strings = [v for v in args.values() if isinstance(v, str)]
    elif isinstance(args, str):
        strings = [args]
    for value in strings:
        paths.extend(_PATCH_FILE.findall(value[:MAX_REPORT_CHARS]))
    return frozenset(s for p in paths if (s := _stem(p)))


def _last_pipe(command: str) -> int | None:
    """Offset of the last unquoted single ``|`` of ``command`` (``None``: there is none)."""
    quote = ""
    cut: int | None = None
    escaped = False
    for i, ch in enumerate(command):
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "|":
            single = command[i - 1:i] != "|" and command[i + 1:i + 2] not in ("|", "&")
            cut = i if single else None
    return cut


def masked_base(command: str) -> str | None:
    """The grouping key of the check behind one trailing status-masking output filter.

    ``pytest tests/test_x.py | tail -1`` -> the key of ``pytest tests/test_x.py``: the same
    runner, arguments and quoting, followed by exactly one simple filter stage that takes
    the exit status. Anything else (``pipefail``, ``; echo``, a quoted ``|``, a second
    stage, shell grammar in the filter, a base that is itself masked) gives ``None``.
    """
    if not status_masked(command):
        return None
    cut = _last_pipe(command)
    if cut is None or not _SIMPLE_STAGE.fullmatch(command[cut + 1:]):
        return None
    base = command[:cut].strip()
    if not base or status_masked(base) or not is_verification(base):
        return None
    return command_key(base)


def _edit_call(text: str) -> bool:
    name, command, _span = parse_call(text)
    if name is None:
        return False
    if _EDIT_TOOL.match(name):
        return True
    return bool(command and _SHELL_TOOL.match(name)
                and command.split(None, 1)[0] in ("apply_patch", "applypatch"))


def _problem(turns: Mapping[int, Turn], start: int, before: int) -> int | None:
    """The last human request in the episode before the first failing call."""
    typed = pasted = None
    for idx in range(before - 1, start - 1, -1):
        turn = turns.get(idx)
        if turn is None or turn.kind not in PROSE_KINDS or not turn.text.strip():
            continue
        if turn.author == "human_typed":
            typed = idx
            break
        if turn.author == "human_pasted" and pasted is None:
            pasted = idx
    return typed if typed is not None else pasted


def uncertain_code(run: CheckRun) -> str:
    """Why a re-run proves nothing (a fixed code)."""
    if run.result is None:
        return "no_paired_result"
    if run.note:
        return run.note
    return f"untyped_{run.status}" if run.status in ("passed", "failed") else run.status


def _apply(trace: Trace, span: _Span) -> None:
    trace.changes, trace.corrections, trace.held = span.changes, span.corrections, span.held
    trace.windows.update(span.windows)


def _cycle(version: _Version, episode: tuple[int, int], runs: Sequence[CheckRun], first: int
           ) -> tuple[Trace, int | None]:
    """The cycle opened by the typed failure ``runs[first]`` and where the next one opens."""
    failure = runs[first]
    trace = Trace(episode, failure.key, failure)
    trace.problem = _problem(version.turns, episode[0], failure.call)
    last = failure
    pending: list[CheckRun] = []  # re-runs without a typed outcome since the last failure
    uncertain: list[str] = []
    for pos in range(first + 1, len(runs)):
        run = runs[pos]
        assert last.result is not None  # a typed failure always has its result
        if run.call < last.result:
            uncertain.append("overlapping_run")  # started before that failure was emitted
            continue
        if run.passed:
            span = version.between(last.result, run.call, episode, trace.key)
            _apply(trace, span)
            trace.final, trace.reruns = run, tuple(pending)
            if pending:
                uncertain.append("earlier_rerun_uncertain")
            following: int | None = None
            for later_pos in range(pos + 1, len(runs)):
                later = runs[later_pos]
                if later.failed:
                    trace.regression, following = later, later_pos
                    if run.result is not None and later.call < run.result:
                        uncertain.append("overlapping_run")
                    break
                if not later.passed:
                    uncertain.append(uncertain_code(later))
            trace.outcome = ("pass_without_change" if not span.changes else
                             "regressed" if trace.regression is not None else "confirmed")
            trace.runs = (len(runs) if following is None else following + 1) - first
            trace.uncertain = tuple(dict.fromkeys(uncertain))
            return trace, following
        if run.failed:
            span = version.between(last.result, run.call, episode, trace.key)
            if span.changes:
                trace.attempts.append((span.changes, run))
                trace.windows.update(span.windows)
            else:
                uncertain.append("repeated_without_change")
            last, pending = run, []
            continue
        pending.append(run)
        uncertain.append(uncertain_code(run))
    assert last.result is not None
    trace.reruns = tuple(pending)
    if pending:
        trace.outcome = "unverified"
        _apply(trace, version.between(last.result, pending[0].call, episode, trace.key))
    else:
        trace.outcome = "failed_attempt" if trace.attempts else "unresolved"
        span = version.between(last.result, episode[1] + 1, episode, trace.key)
        if trace.outcome == "failed_attempt" and trace.attempts[-1][1] is last:
            trace.changes, trace.corrections = trace.attempts[-1][0], span.corrections
        else:
            _apply(trace, span)
    trace.runs = len(runs) - first
    trace.uncertain = tuple(dict.fromkeys(uncertain))
    return trace, None


def _cycles(version: _Version, episode: tuple[int, int], runs: Sequence[CheckRun]
            ) -> list[Trace]:
    out: list[Trace] = []
    start = next((i for i, run in enumerate(runs) if run.failed), None)
    while start is not None:
        trace, start = _cycle(version, episode, runs, start)
        if out and trace.outcome == "unresolved":
            break  # a regression the check never re-ran: the regressed lesson shows it
        out.append(trace)
    for number, trace in enumerate(out, 1):
        trace.cycle, trace.cycles = number, len(out)
    return out


def extract_traces(conv: str, turns: Mapping[int, Turn], status: Mapping[int, Mapping[str, Any]],
                   header: Mapping[str, Any]) -> list[Trace]:
    """Every failure cycle of every check of one pinned version, within its own episode."""
    spans = _episodes(header, turns)
    version = _Version(conv, turns, status, spans)
    groups = version.groups
    placed: list[tuple[tuple[int, int], CheckRun]] = []
    for run in _check_runs(conv, turns, status, version.pairs):
        episode = _episode_of(spans, run.call)
        if episode is None or (run.result is not None
                               and _episode_of(spans, run.result) != episode):
            continue  # never pair across an episode boundary
        placed.append((episode, run))
    plain = {(episode, run.key) for episode, run in placed if not status_masked(run.command)}
    for episode, run in placed:
        base = masked_base(run.command)
        if base is not None and (episode, base) in plain:
            run = replace(run, key=base)  # a masked re-run of that check: never typed
        groups.setdefault((episode, run.key), []).append(run)
    traces: list[Trace] = []
    passes = {run.call for runs in groups.values() for run in runs if run.passed}
    for (episode, _key), runs in sorted(groups.items(), key=lambda kv: kv[1][0].call):
        calls = {run.call for run in runs}
        for trace in _cycles(version, episode, runs):
            if (trace.outcome in ("confirmed", "regressed") and trace.changes
                    and all(turns[c].author != "tool_call" for c in trace.changes)):
                trace.uncertain = (*trace.uncertain, "change_reported_only")
            if trace.outcome not in ("confirmed", "regressed", "pass_without_change"):
                assert trace.failure.result is not None
                trace.claims = tuple(
                    idx for idx in range(trace.failure.result + 1, episode[1] + 1)
                    if (t := turns.get(idx)) is not None and t.author == "assistant"
                    and t.kind in PROSE_KINDS and success_evidence(t.text))
                if any(c > trace.failure.call and _episode_of(spans, c) == episode
                       and c not in calls for c in passes):
                    trace.uncertain = (*trace.uncertain, "different_check_passed")
            traces.append(trace)
    return traces


__all__ = [
    "HELD_REASONS",
    "MAX_COMMAND",
    "MAX_REPORT_CHARS",
    "OUTCOMES",
    "PROSE_KINDS",
    "CheckRun",
    "Report",
    "Trace",
    "Turn",
    "change_report",
    "check_runs",
    "extract_traces",
    "parse_call",
    "uncertain_code",
]
