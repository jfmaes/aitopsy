"""Generated check/fix sessions in three transcript formats for the ``lessons`` tests.

Test helpers only, fictional content. A scenario is a list of :class:`Step`; the writers
render it as a Claude Code, Codex or Antigravity session with typed tool calls and results
(``exit`` ``None`` writes no typed status at all). ``{ticket}`` in a step is replaced by a
per-session ticket so distinct sessions never share a verbatim prefix (which ingestion
would rightly fold into one conversation). Every location lives under the test's
``tmp_path``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

CHECK = "pytest tests/test_ledger.py"
OTHER = "pytest tests/test_rates.py"
REQUEST = "Find out why the ledger totals break in src/ledger.py for refunds ({ticket})."
FAILURE = "KeyError: 'currency' raised in src/ledger.py\nFAILED tests/test_ledger.py::test_refund"
CHANGE = "I default the currency to the account currency in src/ledger.py."
SECOND = "I also round refunds half-even in src/ledger.py."
PASSED = "9 passed in 0.52s"
REASONING = "PRIVATE_REASONING_CANARY guessing at the deployment"


@dataclass(frozen=True, slots=True)
class Step:
    role: str  # user | assistant | call | result
    text: str
    call_id: str | None = None
    exit: int | None = None  # typed status of a result (None: no typed status)


def user(text: str = REQUEST) -> Step:
    return Step("user", text)


def say(text: str = CHANGE) -> Step:
    return Step("assistant", text)


def call(cid: str, command: str = CHECK) -> Step:
    return Step("call", command, cid)


def result(cid: str, text: str, exit_code: int | None) -> Step:
    return Step("result", text, cid, exit_code)


def fail(cid: str, command: str = CHECK) -> list[Step]:
    return [call(cid, command), result(cid, FAILURE, 1)]


def passing(cid: str, command: str = CHECK, text: str = PASSED) -> list[Step]:
    return [call(cid, command), result(cid, text, 0)]


SCENARIOS: dict[str, list[Step]] = {
    "supported": [user(), *fail("a"), say(), *passing("b")],
    "two_attempts": [user(), *fail("a"), say(SECOND), *fail("b"), say(), *passing("c")],
    "nonzero": [user(), *fail("a"), say(), call("b"), result("b", PASSED, 4)],
    "unknown": [user(), *fail("a"), say(), call("b"), result("b", "Collecting tests ...", None)],
    "regressed": [user(), *fail("a"), say(), *passing("b"), *fail("c")],
    "no_change": [user(), *fail("a"), *passing("b")],
    "claim_only": [user(), *fail("a"), say(), say("Everything passes now.")],
    "other_check": [user(), *fail("a"), say(), *passing("b", OTHER)],
    "interleaved": [user(), *fail("a"), say(), call("b", OTHER), call("c"),
                    result("b", PASSED, 0)],
    "reused_id": [user(), *fail("a"), say(), call("b"), result("a", PASSED, 0)],
}


def _claude(path: Path, sid: str, cwd: str, steps: Sequence[Step], day: int) -> None:
    rows = []
    for k, step in enumerate(steps):
        author = "assistant" if step.role in ("assistant", "call") else "user"
        if step.role == "call":
            content: object = [{"type": "tool_use", "id": step.call_id, "name": "Bash",
                                "input": {"command": step.text}}]
        elif step.role == "result":
            part: dict[str, object] = {"type": "tool_result", "tool_use_id": step.call_id,
                                       "content": step.text}
            if step.exit is not None:
                part["is_error"] = step.exit != 0
            content = [part]
        else:
            content = step.text
        rows.append({"type": author, "uuid": f"{sid}-{k}", "sessionId": sid, "cwd": cwd,
                     "timestamp": f"2026-04-{day:02d}T08:{k:02d}:00Z",
                     "message": {"role": author, "content": content}})
    _write(path, rows)


def _codex(path: Path, sid: str, cwd: str, steps: Sequence[Step], day: int) -> None:
    rows: list[dict[str, object]] = [{"timestamp": f"2026-04-{day:02d}T08:00:00Z",
                                      "type": "session_meta",
                                      "payload": {"id": sid, "cwd": cwd, "instructions": ""}}]
    for k, step in enumerate(steps, 1):
        if step.role == "call":
            body: dict[str, object] = {"type": "function_call", "name": "exec_command",
                                       "call_id": step.call_id,
                                       "arguments": json.dumps({"cmd": step.text})}
        elif step.role == "result":
            output = (json.dumps({"output": step.text, "metadata": {"exit_code": step.exit}})
                      if step.exit is not None else step.text)
            body = {"type": "function_call_output", "call_id": step.call_id, "output": output}
        else:
            kind = "input_text" if step.role == "user" else "output_text"
            body = {"type": "message", "role": step.role,
                    "content": [{"type": kind, "text": step.text}]}
        rows.append({"timestamp": f"2026-04-{day:02d}T08:{k:02d}:00Z", "type": "response_item",
                     "payload": body})
    _write(path, rows)


def _antigravity(path: Path, sid: str, cwd: str, steps: Sequence[Step], day: int) -> None:
    rows = []
    for k, step in enumerate(steps):
        row: dict[str, object] = {"cwd": cwd, "step_index": k,
                                  "ts": f"2026-04-{day:02d}T08:{k:02d}:00Z"}
        if step.role == "call":
            row.update(type="PLANNER_RESPONSE", tool_calls=[
                {"name": "run_command", "id": step.call_id, "args": {"command": step.text}}])
        elif step.role == "result":
            row.update(type="TOOL_RESULT", tool_call_id=step.call_id, text=step.text)
            if step.exit is not None:
                row.update(exit_code=step.exit, is_error=bool(step.exit))
        elif step.role == "assistant":
            row.update(type="PLANNER_RESPONSE", content=step.text, thinking=REASONING)
        else:
            row.update(type="USER_INPUT", text=step.text)
        rows.append(row)
    _write(path, rows)


def _write(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def ticket(fmt: str, name: str) -> str:
    return f"ticket {fmt}-{name}"


def write(home: Path, fmt: str, name: str, steps: Sequence[Step], workspace: Path,
          day: int) -> str:
    """One session file; returns its native session id."""
    sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-lesson-fixture/{fmt}/{name}"))
    cwd = str(workspace)
    steps = [Step(s.role, s.text.replace("{ticket}", ticket(fmt, name)), s.call_id, s.exit)
             for s in steps]
    if fmt == "claude":
        _claude(home / ".claude" / "projects" / "-ledger" / f"{sid}.jsonl", sid, cwd, steps,
                day)
    elif fmt == "codex":
        _codex(home / ".codex" / "sessions" / "2026" / "04" / f"{day:02d}"
               / f"rollout-2026-04-{day:02d}T08-00-00-{sid}.jsonl", sid, cwd, steps, day)
    else:
        _antigravity(home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated"
                     / "logs" / "transcript.jsonl", sid, cwd, steps, day)
    return sid
