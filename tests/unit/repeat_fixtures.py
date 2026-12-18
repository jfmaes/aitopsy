"""Generated sessions in three transcript formats for the ``review-repeats`` tests.

Test helpers only, fictional content, every location under the test's ``tmp_path``. A
session is a list of :class:`Turn`; :func:`session` opens each one with its own distinct
exchange so two sessions never share a verbatim prefix (ingestion would rightly fold a
strict prefix into one conversation). Every turn carries an explicit timestamp from
:func:`stamp` -- unique per session and turn -- unless the test pins one (a fork's copied
prefix, one act sent to two sessions) or removes it (``ts=None``).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REQUEST = ("Validate every schema in src/catalog.py and run the matching unit tests "
           "before the export.")
SECOND = ("After editing src/ledger.py compare both generated totals and record each "
          "mismatch in the report.")
RARE = "When reviewing src/rarefile.py validate the generated manifest before the upload."
FORMATS = ("claude", "codex", "antigravity")
AUTO = "auto"


@dataclass(frozen=True, slots=True)
class Turn:
    role: str  # user | assistant
    body: Any  # text, or a Claude Code content block list (mixed messages)
    ts: str | None = AUTO  # AUTO: stamp(session, index); None: no timestamp at all


def stamp(n: int, k: int) -> str:
    """A timestamp unique to session ``n`` and turn ``k``."""
    return f"2026-05-{1 + n % 28:02d}T{8 + n // 28:02d}:{k:02d}:00Z"


def session(n: int, *requests: str) -> list[Turn]:
    """A distinct opening exchange, then each request followed by a short reply."""
    turns = [Turn("user", f"Ticket {n}: look at job {n} first."),
             Turn("assistant", f"Job {n} is open.")]
    for k, text in enumerate(requests):
        turns += [Turn("user", text), Turn("assistant", f"Reply {n}.{k} is done.")]
    return turns


def timed(turns: Sequence[Turn], n: int) -> list[Turn]:
    """Resolve AUTO timestamps of ``turns`` for session ``n``."""
    return [replace(t, ts=stamp(n, k)) if t.ts == AUTO else t for k, t in enumerate(turns)]


def sid_for(fmt: str, n: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-repeat-fixture/{fmt}/{n}"))


def _claude(path: Path, sid: str, cwd: str, turns: Sequence[Turn]) -> None:
    rows = []
    for k, turn in enumerate(turns):
        row: dict[str, Any] = {"type": turn.role, "uuid": f"{sid}-{k}", "sessionId": sid,
                               "cwd": cwd, "message": {"role": turn.role, "content": turn.body}}
        if turn.ts is not None:
            row["timestamp"] = turn.ts
        rows.append(row)
    _write(path, rows)


def _codex(path: Path, sid: str, cwd: str, turns: Sequence[Turn]) -> None:
    rows: list[dict[str, Any]] = [{"timestamp": turns[0].ts, "type": "session_meta",
                                   "payload": {"id": sid, "cwd": cwd, "instructions": ""}}]
    for turn in turns:
        kind = "input_text" if turn.role == "user" else "output_text"
        rows.append({"timestamp": turn.ts, "type": "response_item",
                     "payload": {"type": "message", "role": turn.role,
                                 "content": [{"type": kind, "text": turn.body}]}})
    _write(path, rows)


def _antigravity(path: Path, cwd: str, turns: Sequence[Turn]) -> None:
    rows = []
    for k, turn in enumerate(turns):
        row: dict[str, Any] = {"cwd": cwd, "step_index": k, "ts": turn.ts}
        if turn.role == "user":
            row.update(type="USER_INPUT", text=turn.body)
        else:
            row.update(type="PLANNER_RESPONSE", content=turn.body,
                       thinking="PRIVATE_REPEAT_REASONING_CANARY")
        rows.append(row)
    _write(path, rows)


def _write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write(home: Path, fmt: str, n: int, turns: Sequence[Turn], workspace: Path) -> Path:
    """One session file of format ``fmt`` (session number ``n``) under ``home``."""
    workspace.mkdir(parents=True, exist_ok=True)
    sid, cwd, turns = sid_for(fmt, n), str(workspace), timed(turns, n)
    if fmt == "claude":
        path = home / ".claude" / "projects" / f"-{workspace.name}" / f"{sid}.jsonl"
        _claude(path, sid, cwd, turns)
    elif fmt == "codex":
        path = (home / ".codex" / "sessions" / "2026" / "05" / "01"
                / f"rollout-2026-05-01T08-00-00-{sid}.jsonl")
        _codex(path, sid, cwd, turns)
    else:
        path = (home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated"
                / "logs" / "transcript.jsonl")
        _antigravity(path, cwd, turns)
    return path


def mixed(n: int, text: str) -> list[Turn]:
    """A Claude Code user message whose text rides along with a tool result block."""
    call = [{"type": "tool_use", "id": f"call-{n}", "name": "Bash",
             "input": {"command": "pytest tests/test_catalog.py"}}]
    blocks = [{"type": "tool_result", "tool_use_id": f"call-{n}", "content": "4 passed",
               "is_error": False}, {"type": "text", "text": text}]
    return [*session(n)[:2], Turn("assistant", call), Turn("user", blocks),
            Turn("assistant", f"Reply {n} is done.")]


__all__ = [
    "AUTO",
    "FORMATS",
    "RARE",
    "REQUEST",
    "SECOND",
    "Turn",
    "mixed",
    "session",
    "sid_for",
    "stamp",
    "timed",
    "write",
]
