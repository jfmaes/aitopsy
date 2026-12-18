"""Synthetic Grok Build and Claude Desktop session layouts (test helpers only).

Every folder is created under the caller's temporary directory; nothing here reads or
names a real profile. Helpers write exactly the documented shapes so tests can add
look-alike neighbours, links, telemetry and settings next to them.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from aitopsy.domain.source import DiscoveryRoots, Snapshot
from aitopsy.snapshot import frozen_files

DESKTOP_ROOT = Path("AppData") / "Roaming" / "Claude" / "local-agent-mode-sessions"
FACT = ("Set the invoice export retry window in src/billing/export.py to 45 seconds before "
        "retrying failed uploads during nightly runs.")
REPLY = "I will update src/billing/export.py and keep the retry counter unchanged."
SECRET = "INTERNAL_NEVER_QUOTE"
COMPANION = "COMPANION_ONLY_TEXT"  # appears only in companion files, never in a log


def jsonl(path: Path, rows: list[Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def grok_session(home: Path, group: str, session: str, rows: list[Any], *,
                 workspace: Path | None = None, summary: dict[str, Any] | None = None,
                 context: dict[str, Any] | None = None) -> Path:
    """``.grok/sessions/<group>/<session>/`` with a log and optional companions."""
    folder = home / ".grok" / "sessions" / group / session
    jsonl(folder / "chat_history.jsonl", rows)
    if context is None and workspace is not None:
        context = {"version": 1, "working_directory": str(workspace),
                   "instructions": COMPANION, "env": {"TOKEN": COMPANION}}
    if context is not None:
        (folder / "prompt_context.json").write_text(json.dumps(context), encoding="utf-8")
    if summary is not None:
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder


def grok_rows(user: str = FACT, reply: str = REPLY) -> list[dict[str, Any]]:
    """A typical session: system, typed user, reasoning, reply with a call, its result."""
    return [
        {"type": "system", "content": SECRET},
        {"type": "user", "content": [{"type": "text", "text": user}]},
        {"type": "reasoning", "summary": SECRET},
        {"type": "assistant", "content": reply, "tool_calls": [
            {"name": "edit_file", "id": "call_a1",
             "arguments": json.dumps({"path": "src/billing/export.py", "note": SECRET})}]},
        {"type": "tool_result", "tool_call_id": "call_a1", "content": "Updated 1 file."},
    ]


def desktop_message(kind: str, uuid: str, content: Any, *, session: str, audit: bool,
                    ts: str | None = None, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"type": kind, "uuid": uuid,
                           "message": {"role": kind, "content": content}, **extra}
    row["session_id" if audit else "sessionId"] = session
    if ts is not None:
        row["timestamp"] = ts
    return row


def desktop_local(home: Path, local: str, *, account: str = "acct-1",
                  workspace_folder: str = "space-1") -> Path:
    return home / DESKTOP_ROOT / account / workspace_folder / local


def desktop_session(home: Path, local: str, session: str, *, audit: list[Any] | None,
                    nested: list[Any] | None, cwd: Path | None = None,
                    sibling: dict[str, Any] | None = None, encoded: str = "-repo") -> Path:
    """One ``local_<id>`` folder with an audit log and/or a nested Claude Code log."""
    folder = desktop_local(home, local)
    folder.mkdir(parents=True, exist_ok=True)
    if audit is not None:
        jsonl(folder / "audit.jsonl", audit)
    if nested is not None:
        jsonl(folder / ".claude" / "projects" / encoded / f"{session}.jsonl", nested)
    meta = sibling if sibling is not None else {
        "sessionId": local, "cliSessionId": session, "title": COMPANION, "model": "m",
        **({"cwd": str(cwd)} if cwd is not None else {})}
    (folder.parent / f"{local}.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def frozen_bytes(snapshot: Snapshot) -> bytes:
    return b"".join(path.read_bytes() for _rel, path in frozen_files(snapshot))


def roots(home: Path) -> DiscoveryRoots:
    return DiscoveryRoots(home=str(home))


_WATCH: dict[str, Any] = {"on": False, "blocked": (), "opens": [], "lists": []}
_HOOKED: list[bool] = []


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not _WATCH["on"] or event not in ("open", "os.scandir", "os.listdir") or not args:
        return
    target = args[0]
    if not isinstance(target, str | bytes | os.PathLike):
        return
    path = os.path.normcase(os.path.abspath(os.fsdecode(target)))
    for blocked in _WATCH["blocked"]:
        if path == blocked or path.startswith(blocked + os.sep):
            _WATCH["opens" if event == "open" else "lists"].append(path)
            return


@contextmanager
def watching(*blocked: Path) -> Iterator[dict[str, Any]]:
    """Record every open and directory listing at or below ``blocked`` paths."""
    if not _HOOKED:
        sys.addaudithook(_audit)  # process-wide and permanent: inert unless watching
        _HOOKED.append(True)
    _WATCH.update(on=True, opens=[], lists=[],
                  blocked=tuple(os.path.normcase(os.path.abspath(b)) for b in blocked))
    try:
        yield _WATCH
    finally:
        _WATCH["on"] = False


__all__ = [
    "COMPANION", "DESKTOP_ROOT", "FACT", "REPLY", "SECRET", "desktop_local", "desktop_message",
    "desktop_session", "frozen_bytes", "grok_rows", "grok_session", "jsonl", "roots",
    "watching",
]
