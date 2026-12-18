"""Aider chat logs: ``.aider.chat.history.md`` and ``.aider.input.history``.

The Markdown history appends one section per session, each starting with
``# aider chat started at <timestamp>``. Inside a section ``#### `` lines are the
user's prompts, ``> `` lines are command/tool output echoed by aider, and other
text is the assistant's reply. The input history stores prompts as ``# <timestamp>``
headers followed by ``+``-prefixed lines.

Aider writes these files into each project directory, so besides the home-level
files the configured roots are walked (bounded depth) for them.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.discovery.roots import expand_matrix
from aitopsy.discovery.scanner import bounded_walk
from aitopsy.discovery.session import report_bound
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import iso_ts

CHAT_FILE = ".aider.chat.history.md"
INPUT_FILE = ".aider.input.history"
SESSION_PREFIX = "# aider chat started at"
_NAMES = frozenset({CHAT_FILE, INPUT_FILE})


@dataclass(slots=True)
class _Block:
    role: str
    first: int
    last: int
    lines: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _Session:
    start: int
    ts: str | None
    lines: list[tuple[int, str]] = field(default_factory=list)


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def split_sessions(lines: list[str]) -> list[_Session]:
    """Split a chat history into sessions keyed by their 1-based header line."""
    sessions: list[_Session] = []
    current: _Session | None = None
    for line_no, line in enumerate(lines, start=1):
        if line.startswith(SESSION_PREFIX):
            current = _Session(line_no, line[len(SESSION_PREFIX):].strip() or None)
            sessions.append(current)
            continue
        if current is None:
            if not line.strip():
                continue
            current = _Session(line_no, None)
            sessions.append(current)
        current.lines.append((line_no, line))
    return sessions


def _classify(line: str) -> str:
    if line.startswith("#### "):
        return "user"
    if line.startswith(">"):
        return "tool"
    return "assistant"


def blocks(session: _Session) -> list[_Block]:
    """Merge consecutive same-kind lines; blank lines stay with the current block."""
    out: list[_Block] = []
    for line_no, line in session.lines:
        if not line.strip():
            if out:
                out[-1].lines.append("")
            continue
        role = _classify(line)
        if role == "user":
            body = line[5:]
        elif role == "tool":
            body = line[1:].removeprefix(" ")
        else:
            body = line
        if out and out[-1].role == role:
            out[-1].lines.append(body)
            out[-1].last = line_no
        else:
            out.append(_Block(role, line_no, line_no, [body]))
    return out


_ROLE_AUTHOR = {
    "user": (AuthorKind.HUMAN_TYPED, MessageKind.TEXT),
    "tool": (AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO),
    "assistant": (AuthorKind.ASSISTANT, MessageKind.TEXT),
}


class AiderAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="aider",
        display_name="Aider",
        surface="cli",
        store_globs=(f"**/{CHAT_FILE}", f"**/{INPUT_FILE}"),
        supported_schema_versions=("chat-md-v1", "input-history-v1"),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = (CHAT_FILE, INPUT_FILE)

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterable[Path]:
        found: dict[str, Path] = {}
        for path in expand_matrix(self.adapter_id, roots):
            if path.is_file():
                found.setdefault(os.path.normcase(str(path.absolute())), path)
        for root in (*roots.roots, *roots.extra_roots):

            def truncated(entries: int, where: str = root) -> None:
                report_bound(where, f"the aider history search examined {entries} entries "
                             "below this root (4 folders deep) and stopped; histories further "
                             "on were not searched. Exclude large folders with "
                             "[sources].exclude or narrow [sources].roots / --root")

            for path in bounded_walk(root, max_depth=4, match=lambda p: p.name in _NAMES,
                                     admit=self.allows, on_truncated=truncated):
                found.setdefault(os.path.normcase(str(path.absolute())), path)
        return list(found.values())

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        if path.name == CHAT_FILE:
            return "chat-md-v1", True, ()
        if path.name == INPUT_FILE:
            return "input-history-v1", True, ()
        return None, False, (f"not an aider history file: {path.name}",)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        for rel, path in self.files(snapshot):
            try:
                lines = _read_lines(path)
            except OSError as exc:
                unreadable.append(f"{rel}: {exc}")
                continue
            if rel.endswith(INPUT_FILE):
                if any(line.startswith("+") for line in lines):
                    refs.append(self.ref(snapshot, f"input:{rel}", rel))
                continue
            for session in split_sessions(lines):
                native = f"chat:{rel}:{session.start}"
                title = f"aider chat {session.ts}" if session.ts else None
                refs.append(self.ref(snapshot, native, f"{rel}#L{session.start}", title))
        return refs, unreadable

    def _read_md(self, rel: str, path: Path, start: int) -> Iterator[dict[str, Any]]:
        session = next((s for s in split_sessions(_read_lines(path)) if s.start == start), None)
        if session is None:
            return
        seq = 0
        for block in blocks(session):
            text = "\n".join(block.lines).strip("\n")
            if not text.strip():
                continue
            author, kind = _ROLE_AUTHOR[block.role]
            yield make_record(seq=seq, locator=f"{rel}#L{block.first}-L{block.last}",
                              role=block.role, author=author, text=text, ts=iso_ts(session.ts),
                              raw=text.encode("utf-8"), kind=kind,
                              meta={"session_started_at": session.ts})
            seq += 1

    def _read_input(self, rel: str, path: Path) -> Iterator[dict[str, Any]]:
        seq = 0
        header: str | None = None
        prompt: list[str] = []
        first = 0
        last = 0

        def flush() -> dict[str, Any] | None:
            if not prompt:
                return None
            text = "\n".join(prompt)
            return make_record(seq=seq, locator=f"{rel}#L{first}-L{last}", role="user",
                               author=AuthorKind.HUMAN_TYPED, text=text, ts=iso_ts(header),
                               raw=text.encode("utf-8"))

        for line_no, line in enumerate(_read_lines(path), start=1):
            if line.startswith("#"):
                rec = flush()
                if rec is not None:
                    yield rec
                    seq += 1
                header, prompt = line[1:].strip() or None, []
            elif line.startswith("+"):
                if not prompt:
                    first = line_no
                prompt.append(line[1:])
                last = line_no
        rec = flush()
        if rec is not None:
            yield rec

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, _, anchor = ref.locator.partition("#L")
        path = self.frozen_path(snapshot, rel)
        if path is None:
            return
        if ref.native_id.startswith("input:"):
            yield from self._read_input(rel, path)
        else:
            yield from self._read_md(rel, path, int(anchor or 0))


__all__ = ["AiderAdapter", "blocks", "split_sessions"]
