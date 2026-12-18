"""Typed tool outcomes: pair each tool call with its own result and classify what happened.

Pure and deterministic, shared by the Tier-0 false-done detector (``D10``), the workflow
skill gates, ``features`` and the ``lessons`` reader, so every one of them agrees on what a
verification run is and on what its result proves. Nothing here executes, rewrites or
re-quotes a command, and no tool *result* is ever turned into a command: the command is
always the call's own typed ``command`` (or the call text).

**Which calls are verification runs** (:func:`is_verification`, :func:`command_profile`).
A command is read like a shell script but never run: quotes group words, ``#`` starts a
comment and redirections are dropped. A known runner (``pytest``, ``python -m unittest``,
``ruff check``, ``mypy``, ``pyright``, ``tsc``, ``eslint``, ``jest``, ``vitest``,
``ctest``, ``shellcheck``, ``cargo test|check|clippy``, ``go test|vet``, ``npm|pnpm|yarn
test``, ``make test|check``) must be the program itself, possibly behind ``cd``/``export``/
venv activation, environment assignments, ``env``/``timeout``/``time``/``nice``-style
wrappers, ``python -m``/``py -m``, ``uv run``/``uvx``/``poetry run``-style runners,
``npx``/``pnpm exec``, a shell ``-c`` script, ``cmd /c``, ``powershell -Command``, ``wsl``
or ``docker compose run|exec``, with POSIX or Windows paths (``.venv\\Scripts\\pytest.exe``).
Reading or echoing a command, a runner name inside a path or an argument, ``--version``/
``--help``, test collection or listing, install commands, ``||`` (a handled or ignored
failure), background jobs, loops, subshells and command substitution are not runs: an
ambiguous script is never one. When the runner's output is piped into a filter (``| tail``)
or followed by ``; echo``, the run counts but its exit status belongs to another program:
the status is *masked* and only the printed summary can decide (``set -o pipefail`` and
``set -e`` keep it faithful).

**Pairing.** A call and a result pair only through the harness's own typed id
(``tool_use_id`` / ``call_id`` / ``tool_call_id``) when either side carries one; a result
with an ambiguous, reused or different id never proves a check passed.
Only id-less calls fall back to adjacency (the very next tool event, when it is an id-less
result). A result is read only from a ``tool_result`` event: hidden reasoning, a peer
agent, assistant prose or quoted success in a human turn never confirm anything.

**Status** (typed signals first, then the runner's own summary line):

``denied``     the harness recorded a denied approval, or the error result says the user
               rejected or interrupted the call: the command never ran to completion;
``unknown``    no paired result, a hidden/truncated/unreadable result, or no outcome signal;
``timed_out``  a typed cancel/timeout status, or an error result that says it timed out;
``failed``     a non-zero exit code, ``is_error``, an ``error`` result, or failures counted
               in the summary (``17 passed, 2 failed`` is a failure, never a pass);
``skipped``    the summary counts skipped/deselected tests and no passes;
``passed``     a summary with passes and no failures, or an explicit ``exit_code == 0``
               when the status is not masked.

:func:`summary_passed` is the stricter corroboration the ``lessons`` reader requires on
top of a typed success: the runner's own printed summary must report the pass, so a bare
exit ``0`` never confirms that tests passed there.
"""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any

from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, MessageKind

ID_KEYS = ("tool_use_id", "call_id", "tool_call_id")
# Typed argument names that hold a shell command in a rendered ``Name({json})`` call.
COMMAND_KEYS = ("command", "cmd", "CommandLine")
# Coarse runner vocabulary, kept for callers that only need a cheap pre-check. It is a
# superset filter, never proof: :func:`is_verification` decides.
VERIFY_RE = re.compile(
    r"\b(pytest|unittest|ruff|mypy|pyright|tsc|eslint|cargo (test|check|clippy)|go (test|vet)"
    r"|npm (run )?test|pnpm test|yarn test|make (test|check)|ctest|jest|vitest|shellcheck)\b"
)
_COUNT_RE = re.compile(
    r"(?<![\w.])(\d+)\s+(passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b", re.I
)
_FAIL_RE = re.compile(
    r"(^|\n)\s*(FAILED|FAIL|ERROR)\b|\btest result: FAILED\b|\bFAILED \(|\bTraceback \(most"
    r"|\b[1-9]\d* (?:tests? )?fail(?:ed|ures?)\b|\bfailures=[1-9]",
)
_PASS_RE = re.compile(
    r"(^|\n)\s*OK\b|\bAll checks passed\b|\bno issues found\b|\btest result: ok\b"
    r"|(^|\n)ok\s+\S|\b0 errors?\b|(^|\n)\s*PASS\b|\bTests:\s+\d+ passed\b"
    r"|(^|\n)\s*Finished\b[^\n]{0,80}\btarget\(s\) in\b",
)
_NO_TESTS_RE = re.compile(r"\bno tests ran\b|\bcollected 0 items\b|\bRan 0 tests\b", re.I)
_TIMEOUT_RE = re.compile(r"\btim(?:ed|e) ?out\b|\btimeout\b|\bcancel+ed\b|\binterrupted\b", re.I)
# A harness refusal or a user stop: the command did not run to completion. Matched only in
# the opening of an error result ("Permission denied" from a program is a real failure).
_DENIED_RE = re.compile(
    r"(?i)\b(?:rejected|denied|declined|interrupted|cancell?ed) by (?:the )?user\b"
    r"|\buser (?:rejected|denied|declined)\b|\b(?:doesn't|does not|didn't|did not) want to "
    r"(?:proceed|take this action)\b|\btool use was rejected\b|\bnot approved by (?:the )?user\b"
)
_DENIAL_HEAD = 400
_TIMEOUT_STATUS = frozenset({"cancelled", "canceled", "timeout", "timed_out", "interrupted",
                             "killed", "aborted"})
_HIDDEN_FLAGS = ("hidden", "truncated", "unparseable", "ambiguous")


class OutcomeStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    SKIPPED = "skipped"
    UNKNOWN = "unknown"
    DENIED = "denied"


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """One tool call, its own paired result (if any) and the classified outcome."""

    call: CanonicalEvent
    result: CanonicalEvent | None
    command: str
    status: OutcomeStatus

    @property
    def turn(self) -> int:
        return self.call.turn_index

    @property
    def ok(self) -> bool:
        return self.status is OutcomeStatus.PASSED

    @property
    def failed(self) -> bool:
        return self.status in (OutcomeStatus.FAILED, OutcomeStatus.TIMED_OUT)


def event_meta(event: CanonicalEvent) -> Mapping[str, Any]:
    return event.blocks[0].meta if event.blocks else {}


def call_key(event: CanonicalEvent) -> str | None:
    """The harness's typed call id of a call or result event (``None`` when absent)."""
    meta = event_meta(event)
    for key in ID_KEYS:
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def raw_command(event: CanonicalEvent) -> str:
    """The call's own command exactly as recorded (typed ``command`` first, else its text)."""
    raw = event_meta(event).get("command")
    return raw if isinstance(raw, str) and raw.strip() else (event.text or "")


def command_of(event: CanonicalEvent) -> str:
    """The call's own command, whitespace-normalized (a grouping key, never parsed)."""
    return " ".join(raw_command(event).split())


def summary_counts(text: str) -> dict[str, int]:
    """``{passed, failed, skipped}`` counted from a test runner summary line."""
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    for n, word in _COUNT_RE.findall(text or ""):
        word = word.lower()
        if word in ("failed", "error", "errors", "xpassed"):
            counts["failed"] += int(n)
        elif word in ("skipped", "deselected", "xfailed"):
            counts["skipped"] += int(n)
        else:
            counts["passed"] += int(n)
    return counts


def summary_passed(text: str) -> bool:
    """The runner's own printed summary reports a pass: passes, no failure, not only skips.

    A pass marker (``OK``, ``All checks passed``, ``no issues found``, ``test result: ok``)
    counts like a pass count. An empty or progress-only output never does.
    """
    text = text or ""
    counts = summary_counts(text)
    if counts["failed"] or _FAIL_RE.search(text) or _NO_TESTS_RE.search(text):
        return False
    if counts["skipped"] and not counts["passed"]:
        return False
    return bool(counts["passed"] or _PASS_RE.search(text))


def _denied(text: str) -> bool:
    return bool(_DENIED_RE.search((text or "")[:_DENIAL_HEAD]))


def classify(call: CanonicalEvent, result: CanonicalEvent | None) -> OutcomeStatus:
    """Outcome of one paired call (see the module docstring for the precedence)."""
    if str(event_meta(call).get("approval") or "").lower() == "denied":
        return OutcomeStatus.DENIED
    if result is None or result.author is not AuthorKind.TOOL_RESULT:
        return OutcomeStatus.UNKNOWN
    meta = event_meta(result)
    if any(event.kind in (MessageKind.THINKING, MessageKind.META) or
           any(event_meta(event).get(flag) is True for flag in _HIDDEN_FLAGS)
           for event in (call, result)):
        return OutcomeStatus.UNKNOWN
    text = result.text or ""
    status = str(meta.get("tool_status") or "").lower()
    if status in _TIMEOUT_STATUS:
        return OutcomeStatus.DENIED if _denied(text) else OutcomeStatus.TIMED_OUT
    raw_exit = meta.get("exit_code")
    exit_code = raw_exit if isinstance(raw_exit, int) and not isinstance(raw_exit, bool) else None
    typed_error = (
        (exit_code is not None and exit_code != 0)
        or status == "failed"
        or meta.get("is_error") is True
        or result.kind is MessageKind.ERROR
    )
    if typed_error:
        if _denied(text):
            return OutcomeStatus.DENIED
        if exit_code is None and _TIMEOUT_RE.search(text):
            return OutcomeStatus.TIMED_OUT
        return OutcomeStatus.FAILED
    if status == "incomplete":
        return OutcomeStatus.UNKNOWN
    counts = summary_counts(text)
    if counts["failed"] or _FAIL_RE.search(text):
        return OutcomeStatus.FAILED
    if _NO_TESTS_RE.search(text) or (counts["skipped"] and not counts["passed"]):
        return OutcomeStatus.SKIPPED
    if counts["passed"] or _PASS_RE.search(text):
        return OutcomeStatus.PASSED
    if exit_code == 0 and not status_masked(raw_command(call)):
        return OutcomeStatus.PASSED
    if _TIMEOUT_RE.search(text):
        return OutcomeStatus.TIMED_OUT
    return OutcomeStatus.UNKNOWN


def pair_tool_outcomes(events: Iterable[CanonicalEvent]) -> list[ToolOutcome]:
    """Every tool call of one session with its own result, in turn order."""
    ordered = sorted(events, key=lambda e: e.turn_index)
    tools = [e for e in ordered if e.author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT)]
    keys = [call_key(event) for event in tools]
    counts = Counter(keys)
    results = {keys[i]: i for i, event in enumerate(tools)
               if event.author is AuthorKind.TOOL_RESULT and counts[keys[i]] == 2}
    out: list[ToolOutcome] = []
    for pos, call in enumerate(tools):
        if call.author is not AuthorKind.TOOL_CALL:
            continue
        key = keys[pos]
        # Without a typed id only an adjacent unlabelled result can pair.
        found = pos + 1 if key is None else results.get(key, -1)
        result = (tools[found] if pos < found < len(tools) and keys[found] == key
                  and tools[found].author is AuthorKind.TOOL_RESULT else None)
        out.append(ToolOutcome(call, result, command_of(call), classify(call, result)))
    return out


# -- reading a command (never running it) --------------------------------------------------
MAX_COMMAND_CHARS = 4096  # longer scripts are not read as a verification run
_MAX_DEPTH = 3
_ENVELOPE_RE = re.compile(r"\s*([A-Za-z_][\w.:-]{0,63})\((.*)\)\s*", re.S)
_RUNNER_HINT = re.compile(
    r"(?i)py\.?test|unittest|ruff|mypy|pyright|tsc|eslint|cargo|\bgo\b|npm|pnpm|yarn|make"
    r"|ctest|jest|vitest|shellcheck")
_ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_REDIRECT_RE = re.compile(r"&>>?|<<<|<<|<>|>>|>&|<&|>\||[<>]")
_PYTHON_RE = re.compile(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?w?|py")
_KEYWORDS = frozenset({"if", "then", "else", "elif", "fi", "for", "while", "until", "do",
                       "done", "case", "esac", "select", "function", "!", "[[", "]]", "{", "}",
                       "foreach-object", "%", "where-object"})
_SETUP = frozenset({"cd", "pushd", "popd", "chdir", "set-location", "sl", "export", "set",
                    "source", ".", "unset", "ulimit", "umask", "workon", "setlocal",
                    "endlocal", "deactivate"})
_OUTPUT = frozenset({"echo", "printf", "true", ":", "write-output", "write-host", "pwd", "date"})
_FILTERS = frozenset({"tail", "head", "tee", "grep", "egrep", "fgrep", "rg", "less", "more",
                      "cat", "sort", "uniq", "wc", "cut", "tr", "sed", "awk", "column",
                      "select-object", "select-string", "out-string", "out-host", "out-file",
                      "tee-object", "format-table", "format-list", "findstr"})
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh"})
# Wrapper -> options that take a separate value. Wrappers keep the wrapped exit status.
_WRAPPERS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir"}),
    "timeout": frozenset({"-s", "--signal", "-k", "--kill-after"}),
    "time": frozenset({"-f", "--format", "-o", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "nohup": frozenset(), "command": frozenset(), "exec": frozenset(),
    "stdbuf": frozenset({"-i", "-o", "-e"}), "unbuffer": frozenset(),
    "caffeinate": frozenset(), "chronic": frozenset(),
    "xvfb-run": frozenset({"-n", "--server-num", "-s", "--server-args", "-e", "--error-file",
                           "-f", "--auth-file", "-p", "--xauth-protocol"}),
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-C", "-D", "--chdir"}),
    "doas": frozenset({"-u"}),
}
# Runner prefixes: ``(prefix words, options that take a separate value)``.
_UV_VALUES = frozenset({
    "--with", "--with-editable", "--with-requirements", "--python", "-p", "--extra", "--group",
    "--only-group", "--package", "--directory", "--project", "--env-file", "--index",
    "--index-url", "--extra-index-url", "--default-index", "-f", "--find-links", "--from",
    "--config-file", "--cache-dir", "-C", "--config-setting", "--index-strategy",
    "--resolution", "--prerelease", "--exclude-newer", "--color"})
_PREFIXES: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (("uv", "run"), _UV_VALUES), (("uv", "tool", "run"), _UV_VALUES), (("uvx",), _UV_VALUES),
    (("poetry", "run"), frozenset({"-C", "--directory", "-P", "--project"})),
    (("pipenv", "run"), frozenset()), (("pdm", "run"), frozenset({"-p", "--project"})),
    (("rye", "run"), frozenset()), (("hatch", "run"), frozenset()),
    (("pixi", "run"), frozenset({"-e", "--environment", "--manifest-path"})),
    (("conda", "run"), frozenset({"-n", "--name", "-p", "--prefix"})),
    (("mamba", "run"), frozenset({"-n", "--name", "-p", "--prefix"})),
    (("micromamba", "run"), frozenset({"-n", "--name", "-p", "--prefix"})),
    (("npx",), frozenset({"-p", "--package"})), (("bunx",), frozenset()),
    (("bun", "x"), frozenset()), (("pnpm", "exec"), frozenset()), (("pnpm", "dlx"), frozenset()),
    (("yarn", "dlx"), frozenset()), (("npm", "exec"), frozenset({"-p", "--package"})),
)
_CONTAINER_VALUES = frozenset({"-e", "--env", "-w", "--workdir", "-u", "--user", "--env-file",
                               "--name", "--entrypoint", "-v", "--volume", "-p", "--publish",
                               "-l", "--label"})
_CONTAINER_FLAGS = frozenset({"-i", "-t", "-it", "-ti", "-T", "--rm", "--no-deps",
                              "--service-ports", "--interactive", "--tty", "--privileged"})
_INFO_FLAGS = frozenset({"--version", "--help", "-h", "-?", "/?"})
# Runner -> flags that only print information, list or collect (nothing is verified).
_NO_RUN: dict[str, frozenset[str]] = {
    "pytest": frozenset({"-V", "--collect-only", "--co", "--fixtures", "--fixtures-per-test",
                         "--markers", "--setup-plan", "--setup-only"}),
    "unittest": frozenset(), "pyright": frozenset({"--createstub"}),
    "basedpyright": frozenset({"--createstub"}),
    "mypy": frozenset({"-V", "--install-types"}),
    "tsc": frozenset({"-v", "--init", "--showConfig", "--listFilesOnly"}),
    "eslint": frozenset({"-v", "--init", "--print-config", "--env-info"}),
    "jest": frozenset({"-v", "--listTests", "--showConfig", "--init"}),
    "vitest": frozenset({"-v"}), "ctest": frozenset({"-N", "--show-only"}),
    "shellcheck": frozenset({"-V"}), "ruff": frozenset({"-V", "--show-settings",
                                                       "--show-files"}),
}
_JS_RUNNERS = frozenset({"jest", "vitest", "tsc", "eslint"})
_RUFF_OTHER = frozenset({"rule", "config", "linter", "clean", "server", "version", "analyze",
                         "help", "generate-shell-completion"})


class _Ambiguous(Exception):
    """A script that is not read further (never a verification run)."""


@dataclass(frozen=True, slots=True)
class CommandProfile:
    """What a command is, read without running it.

    ``verification``: it runs a known verification runner whose result can be judged.
    ``masked``: the script's exit status belongs to another program (``| tail``,
    ``; echo``), so only the runner's printed summary can decide its outcome.
    """

    verification: bool
    masked: bool = False


_NOT = CommandProfile(False)


def call_command(text: str) -> str | None:
    """The shell command of a rendered ``Name({json arguments})`` call (``None``: not one).

    A list command is quoted back into one script with :func:`shlex.join`, so its words
    keep their grouping. A call without a command argument gives ``""``.
    """
    match = _ENVELOPE_RE.fullmatch(text or "")
    if match is None:
        return None
    try:
        args = json.loads(match.group(2))
    except (ValueError, RecursionError):
        return None
    if not isinstance(args, dict):
        return ""
    value = next((args[k] for k in COMMAND_KEYS if k in args), None)
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return shlex.join(value)
    return value if isinstance(value, str) else ""


def command_key(command: str) -> str:
    """Grouping key: whitespace outside quotes collapsed, quoted text kept exactly."""
    out: list[str] = []
    quote = ""
    space = False
    for ch in (command or "").strip():
        if quote:
            out.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch.isspace():
            space = True
            continue
        if space and out:
            out.append(" ")
        space = False
        out.append(ch)
        if ch in "'\"":
            quote = ch
    return "".join(out)


def _words(script: str) -> list[str]:
    """Words and control operators (``"\\0&&"``...) of one script, read and never run."""
    out: list[str] = []
    buf: list[str] = []
    state = {"word": False, "drop": False}

    def flush() -> None:
        if state["word"]:
            if state["drop"]:
                state["drop"] = False  # a redirection target is not an argument
            else:
                out.append("".join(buf))
        buf.clear()
        state["word"] = False

    i, n = 0, len(script)
    while i < n:
        ch = script[i]
        if ch in " \t\r":
            flush()
            i += 1
        elif ch == "\n":
            flush()
            out.append("\0;")
            i += 1
        elif ch == "#" and not state["word"]:
            stop = script.find("\n", i)
            i = n if stop < 0 else stop
        elif ch == "'":
            stop = script.find("'", i + 1)
            if stop < 0:
                raise _Ambiguous
            buf.append(script[i + 1:stop])
            state["word"] = True
            i = stop + 1
        elif ch == '"':
            j = i + 1
            while j < n and script[j] != '"':
                if script[j] == "`" or script.startswith("$(", j):
                    raise _Ambiguous
                if script[j] == "\\" and j + 1 < n and script[j + 1] in '"\\$`':
                    j += 1
                buf.append(script[j])
                j += 1
            if j >= n:
                raise _Ambiguous
            state["word"] = True
            i = j + 1
        elif ch == "\\":
            nxt = script[i + 1:i + 2]
            if nxt and nxt in " \t\n'\"\\$`;&|<>()#":
                if nxt != "\n":
                    buf.append(nxt)
                    state["word"] = True
                i += 2
            else:  # a Windows path separator, kept as written
                buf.append(ch)
                state["word"] = True
                i += 1
        elif ch == "`" or script.startswith(("$(", "<(", ">("), i) or ch in "()":
            raise _Ambiguous
        elif ch in "<>" or script.startswith("&>", i):
            if state["word"] and not "".join(buf).isdigit():
                flush()
            buf.clear()
            state["word"] = False
            m = _REDIRECT_RE.match(script, i)
            if m is None or state["drop"]:
                raise _Ambiguous  # a redirection without its target
            if m.group() == "<<":
                raise _Ambiguous  # a here-document
            state["drop"] = True
            i += len(m.group())
        elif ch in "&|;":
            flush()
            two = script[i:i + 2]
            op = two if two in ("&&", "||", "|&", ";;") else ch
            out.append("\0" + op)
            i += len(op)
        else:
            buf.append(ch)
            state["word"] = True
            i += 1
    flush()
    if state["drop"]:
        raise _Ambiguous  # a redirection without its target
    return out


def _pipelines(words: Sequence[str]) -> list[tuple[str | None, list[list[str]]]]:
    """``(connector, stages)`` per pipeline; the PowerShell call operator ``&`` is dropped."""
    pipelines: list[tuple[str | None, list[list[str]]]] = []
    connector: str | None = None
    stages: list[list[str]] = [[]]
    for word in words:
        if not word.startswith("\0"):
            stages[-1].append(word)
            continue
        op = word[1:]
        if op in ("|", "|&"):
            if not stages[-1]:
                raise _Ambiguous
            stages.append([])
        elif not stages[-1]:
            if op == "&" and len(stages) == 1:
                continue  # ``& 'C:\\tools\\pytest.exe'``: PowerShell's call operator
            if op == ";" and len(stages) == 1 and connector in (None, ";"):
                continue  # an empty line
            raise _Ambiguous
        else:
            pipelines.append((connector, stages))
            connector, stages = op, [[]]
    if stages[-1]:
        pipelines.append((connector, stages))
    elif len(stages) > 1 or connector not in (None, ";"):
        raise _Ambiguous  # a dangling ``|``, ``&&`` or ``||``, or a background job
    return pipelines


def _prog(word: str) -> str:
    name = re.split(r"[\\/]", word)[-1].lower()
    for ext in (".exe", ".cmd", ".bat", ".ps1", ".com"):
        if name.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)]
    return name


def _skip_options(words: Sequence[str], values: frozenset[str]) -> list[str]:
    """``words`` after their leading options (a listed option also consumes its value)."""
    i = 0
    while i < len(words) and words[i].startswith("-") and words[i] != "--":
        flag = words[i].split("=", 1)[0]
        i += 2 if flag in values and "=" not in words[i] else 1
    if i < len(words) and words[i] == "--":
        i += 1
    return list(words[i:])


def _shell_script(prog: str, args: Sequence[str]) -> tuple[str, bool] | None:
    """``(script, pipefail)`` of ``bash -c``, ``cmd /c`` or ``powershell -Command``."""
    if prog in _SHELLS:
        pipefail = False
        i = 0
        while i < len(args) and args[i].startswith("-"):
            arg = args[i]
            i += 1
            if arg.startswith("--"):
                continue
            if "o" in arg[1:] and i < len(args):
                pipefail = pipefail or args[i] == "pipefail"
                i += 1
            if "c" in arg[1:]:
                return (args[i], pipefail) if i < len(args) else None
        return None
    if prog == "cmd" and args and args[0].lower() in ("/c", "/k"):
        return " ".join(args[1:]), False
    if prog in ("powershell", "pwsh"):
        rest = list(args)
        while rest and rest[0].startswith("-"):
            flag = rest.pop(0).lower()
            if flag in ("-command", "-c"):
                return " ".join(rest), False
            if flag in ("-file", "-f", "-encodedcommand", "-e", "-ec"):
                raise _Ambiguous
            if flag in ("-executionpolicy", "-ep", "-workingdirectory", "-wd") and rest:
                rest.pop(0)
        return (" ".join(rest), False) if rest else None
    return None


def _runner_prefix(words: Sequence[str]) -> list[str] | None:
    """The command behind ``uv run``, ``poetry run``, ``npx`` ... (``None``: no prefix)."""
    for prefix, values in _PREFIXES:
        if len(words) < len(prefix) or [_prog(words[0]), *words[1:len(prefix)]] != list(prefix):
            continue
        rest = list(words[len(prefix):])
        i = 0
        while i < len(rest) and rest[i].startswith("-") and rest[i] != "--":
            flag = rest[i].split("=", 1)[0]
            if flag in ("-m", "--module") and prefix[0] in ("uv", "uvx"):
                return ["python", "-m", *rest[i + 1:]]
            if flag == "-c":
                raise _Ambiguous  # an inline script
            i += 2 if flag in values and "=" not in rest[i] else 1
        if i < len(rest) and rest[i] == "--":
            i += 1
        return rest[i:]
    return None


def _unwrap(words: list[str]) -> list[str]:
    """Strip environment assignments, status-keeping wrappers and runner prefixes."""
    for _ in range(12):
        while words and _ASSIGN_RE.match(words[0]):
            words = words[1:]
        if not words:
            return words
        prog = _prog(words[0])
        if prog in _WRAPPERS:
            rest = _skip_options(words[1:], _WRAPPERS[prog])
            if prog == "env":
                while rest and _ASSIGN_RE.match(rest[0]):
                    rest = rest[1:]
            elif prog == "timeout":
                rest = rest[1:]  # the duration
            words = rest
            continue
        inner = _runner_prefix(words)
        if inner is None:
            inner = _container(prog, words[1:])
        if inner is None:
            return words
        words = inner
    raise _Ambiguous


def _container(prog: str, args: Sequence[str]) -> list[str] | None:
    """The command of ``docker compose run|exec SERVICE ...`` / ``docker exec CTR ...``."""
    rest = list(args)
    if prog in ("docker", "podman") and rest[:1] == ["compose"]:
        rest = rest[1:]
    elif prog not in ("docker-compose", "podman-compose", "docker", "podman", "wsl"):
        return None
    if prog == "wsl":
        rest = _skip_options(rest, frozenset({"-d", "--distribution", "-u", "--user", "--cd"}))
        return rest[1:] if rest[:1] in (["-e"], ["--exec"]) else rest
    if not rest or rest[0] not in ("run", "exec"):
        return None
    if prog in ("docker", "podman") and args[:1] != ["compose"] and rest[0] != "exec":
        return None  # ``docker run IMAGE`` creates a container: not read
    i = 1
    while i < len(rest) and rest[i].startswith("-"):
        flag = rest[i].split("=", 1)[0]
        if flag in _CONTAINER_VALUES:
            i += 1 if "=" in rest[i] else 2
        elif flag in _CONTAINER_FLAGS:
            i += 1
        else:
            raise _Ambiguous  # ``-d`` detaches; unknown options are not guessed
    return rest[i + 1:] if i < len(rest) else None


def _python_module(args: Sequence[str]) -> list[str] | None:
    """``[module, *args]`` of ``python [options] -m module ...`` (``None``: not a module)."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        arg = args[i]
        if arg == "-m" or (arg.startswith("-m") and len(arg) > 2):
            module = args[i + 1] if arg == "-m" and i + 1 < len(args) else arg[2:]
            return [module, *args[i + 2 if arg == "-m" else i + 1:]] if module else None
        if arg.startswith("-c"):
            return None  # inline code is never read as a runner
        i += 2 if arg in ("-W", "-X") else 1
    return None


def _subcommand(args: Sequence[str], values: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    rest = _skip_options([a for a in args if not a.startswith("+")], values)
    return (rest[0], rest[1:]) if rest else ("", [])


def _runs_checks(prog: str, args: Sequence[str]) -> bool:
    """``prog args`` runs a known verification runner (and not only prints information)."""
    flags = {a.split("=", 1)[0] for a in args if a.startswith("-") or a.startswith("/")}
    if flags & _INFO_FLAGS:
        return False
    if prog == "py.test":
        prog = "pytest"
    if prog in _NO_RUN and flags & _NO_RUN[prog]:
        return False
    if prog in ("pytest", "unittest", "mypy", "pyright", "basedpyright", "tsc", "eslint",
                "jest", "ctest", "shellcheck"):
        return True
    if prog == "vitest":
        return _subcommand(args)[0] not in ("list", "init", "bench")
    if prog == "ruff":
        sub, rest = _subcommand(args)
        if sub == "check":
            return True
        if sub == "format":
            return bool({a.split("=", 1)[0] for a in rest} & {"--check", "--diff"})
        return bool(sub) and sub not in _RUFF_OTHER  # legacy ``ruff src``
    if prog == "dmypy":
        return _subcommand(args)[0] in ("run", "check", "recheck")
    if prog == "cargo":
        sub, rest = _subcommand(args, frozenset({"-Z", "--config", "-C", "--color"}))
        if sub in ("test", "t"):
            return "--no-run" not in rest and "--list" not in rest
        return sub in ("check", "c", "clippy")
    if prog == "go":
        sub, rest = _subcommand(args)
        return sub == "vet" or (sub == "test" and not any(
            a.split("=", 1)[0] in ("-list", "--list") for a in rest))
    if prog in ("npm", "pnpm", "yarn"):
        values = frozenset({"--prefix", "-w", "--workspace", "--filter", "-F", "-C", "--dir",
                            "--cwd"})
        sub, rest = _subcommand(args, values)
        if prog == "yarn" and sub == "workspace" and rest:
            sub, rest = _subcommand(rest[1:], values)
        if sub in ("test", "t", "tst"):
            return True
        if sub in ("run", "run-script", "rum", "urn"):
            return _subcommand(rest)[0].startswith("test")
        return prog != "npm" and sub in _JS_RUNNERS and _runs_checks(sub, rest)
    if prog == "make":
        if flags & {"-n", "--dry-run", "--just-print", "--recon", "-q", "--question"}:
            return False
        rest = list(args)
        targets: list[str] = []
        valued = ("-C", "-f", "--file", "--directory", "-o", "-W", "-I", "-l")
        while rest:
            arg = rest.pop(0)
            if arg in valued or (arg == "-j" and rest[:1] and rest[0].isdigit()):
                rest = rest[1:]  # the option's value, not a target
            elif not arg.startswith("-") and "=" not in arg:
                targets.append(arg)
        return any(t in ("test", "check", "tests", "checks")
                   or t.startswith(("test-", "test_", "test:", "check-", "check_"))
                   for t in targets)
    return False


def _classify_stage(words: list[str], state: dict[str, bool], depth: int
                    ) -> tuple[str, bool]:
    """``(kind, masked)`` of one pipeline stage: setup, output, filter, verify or other."""
    words = _unwrap(list(words))
    if not words:
        return "setup", False
    first = words[0]
    prog, args = _prog(first), words[1:]
    if prog in _KEYWORDS:
        raise _Ambiguous
    if first.lower().startswith("$env:") or prog.endswith("activate") or (
            prog in ("conda", "mamba", "micromamba") and args[:1] in (["activate"],
                                                                        ["deactivate"])) or (
            prog == "nvm" and args[:1] == ["use"]):
        return "setup", False
    if prog in _SETUP:
        if prog == "set":
            for i, arg in enumerate(args):
                if arg.startswith("-") and not arg.startswith("--"):
                    state["errexit"] = state["errexit"] or "e" in arg[1:]
                    if "o" in arg[1:] and i + 1 < len(args):
                        state["pipefail"] = state["pipefail"] or args[i + 1] == "pipefail"
                        state["errexit"] = state["errexit"] or args[i + 1] == "errexit"
        return "setup", False
    script = _shell_script(prog, args)
    if script is not None:
        inner = _profile(script[0], depth + 1, pipefail=script[1])
        return ("verify", inner.masked) if inner.verification else ("other", False)
    if prog in _OUTPUT:
        return "output", False
    if prog in _FILTERS:
        return "filter", False
    module = _python_module(args) if _PYTHON_RE.fullmatch(prog) else None
    if module is not None:
        prog, args = _prog(module[0]), module[1:]
    return ("verify" if _runs_checks(prog, args) else "other"), False


def _profile(script: str, depth: int, *, pipefail: bool = False) -> CommandProfile:
    if depth > _MAX_DEPTH or len(script) > MAX_COMMAND_CHARS or "\0" in script:
        raise _Ambiguous
    inner = call_command(script)
    if inner is not None:
        return _profile(inner, depth + 1) if inner else _NOT
    if not _RUNNER_HINT.search(script):
        return _NOT
    state = {"pipefail": pipefail, "errexit": False}
    found = masked = False
    for connector, stages in _pipelines(_words(script)):
        if connector in ("||", "&", ";;"):
            raise _Ambiguous  # a handled/ignored failure or a background job
        kind, inner_masked = _classify_stage(stages[0], state, depth)
        downstream = [_classify_stage(stage, state, depth)[0] for stage in stages[1:]]
        if kind == "verify":
            if any(k != "filter" for k in downstream):
                raise _Ambiguous  # output piped into another program
            if found and connector == ";" and not state["errexit"]:
                masked = True  # an earlier check's failure no longer sets the status
            masked = masked or inner_masked or (bool(downstream) and not state["pipefail"])
            found = True
        elif found:
            if kind not in ("output", "filter", "setup") or downstream:
                raise _Ambiguous  # another program decides the status after the check
            if connector == ";" and not state["errexit"]:
                masked = True
    return CommandProfile(True, masked) if found else _NOT


@lru_cache(maxsize=4096)
def command_profile(command: str) -> CommandProfile:
    """Read ``command`` as a script (never run): see the module docstring."""
    if not command or not command.strip():
        return _NOT
    try:
        return _profile(command, 0)
    except _Ambiguous:
        return _NOT


def is_verification(command: str) -> bool:
    """``command`` runs a known verification runner (see the module docstring)."""
    return command_profile(command).verification if isinstance(command, str) else False


def status_masked(command: str) -> bool:
    """The exit status of ``command`` belongs to another program than its runner."""
    return command_profile(command).masked if isinstance(command, str) else False


def final_checks(outcomes: Iterable[ToolOutcome], *, start: int,
                 end: int) -> dict[str, ToolOutcome]:
    """Last verification per command as of the exclusive end of the observation."""
    final: dict[str, ToolOutcome] = {}
    failed_at: dict[str, int] = {}
    for outcome in outcomes:
        cmd = outcome.command
        if not (start <= outcome.turn < end and is_verification(raw_command(outcome.call))):
            continue
        result = outcome.result
        if result is not None and result.turn_index >= end:
            outcome = ToolOutcome(outcome.call, None, cmd, OutcomeStatus.UNKNOWN)
        elif outcome.failed and result is not None:
            failed_at[cmd] = max(failed_at.get(cmd, -1), result.turn_index)
        elif outcome.ok and failed_at.get(cmd, -1) >= outcome.turn:
            # A check already running when another failed cannot attest to a retry.
            continue
        final[cmd] = outcome
    return final


def verification_gap(
    outcomes: Sequence[ToolOutcome],
    *,
    start: int,
    end: int,
    edit_turns: Iterable[int] = (),
) -> str | None:
    """Why verification evidence before turn ``end`` (from ``start``) does not prove success.

    ``None`` means verified: at least one verification ran in the window, the latest one
    passed, every verification command that ran in the window ended with a pass (a failing
    ``pytest a`` is not cured by a passing ``pytest b``), and nothing was edited after the
    last pass. Otherwise a fixed reason code.
    """
    final = final_checks(outcomes, start=start, end=end)
    if not final:
        return "no_verification"
    latest = max(final.values(), key=lambda o: o.turn)
    if not latest.ok:
        return f"latest_{latest.status.value}"
    if any(not o.ok for o in final.values()):
        return "unresolved_failure"
    if any(latest.turn < t < end for t in edit_turns):
        return "changed_after_verification"
    return None


__all__ = [
    "COMMAND_KEYS",
    "ID_KEYS",
    "MAX_COMMAND_CHARS",
    "VERIFY_RE",
    "CommandProfile",
    "OutcomeStatus",
    "ToolOutcome",
    "call_command",
    "call_key",
    "classify",
    "command_key",
    "command_of",
    "command_profile",
    "final_checks",
    "is_verification",
    "pair_tool_outcomes",
    "raw_command",
    "status_masked",
    "summary_counts",
    "summary_passed",
    "verification_gap",
]
