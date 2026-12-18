"""Per-scan discovery session: one inspection memo, bound reports and refused paths.

:func:`aitopsy.discovery.scan` opens one :class:`ScanSession` for its duration through a
:class:`contextvars.ContextVar`, so nothing outlives the scan, crosses threads, or carries
one scan's configuration into the next. Built-in discovery helpers use it to

* inspect each path once per scan, whichever built-in asks (:meth:`ScanSession.memo`):
  the web-export adapters and the generic transcript adapter list the same drop folders
  and peek the same archives;
* report an inspection bound that stopped before every possible source was seen
  (:func:`report_bound`); the scan turns each into a ``discovery_truncated`` issue and
  sets ``truncated``, so a partial inventory never looks complete;
* record paths the configured filter refused before anything below them was read
  (:func:`refuse`): user exclusions are listed, restricted workspaces only counted (their
  names are never echoed).

Outside a scan (``import-export``, direct adapter use) the helpers behave the same way
without the memo, and nothing is recorded.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class BoundNote:
    """An inspection bound that may have skipped sources (never content, never a term)."""

    adapter_id: str
    path: str
    message: str


class ScanSession:
    """State shared by every adapter during one scan (see the module docstring)."""

    __slots__ = ("_memo", "_noted", "adapter_id", "notes", "refused", "restricted")

    def __init__(self) -> None:
        self.adapter_id = ""
        self.notes: list[BoundNote] = []
        self.refused: dict[str, None] = {}  # user-excluded paths, first refusal first
        self.restricted: set[str] = set()  # restricted paths: counted, never listed
        self._memo: dict[Hashable, Any] = {}
        self._noted: set[tuple[str, str]] = set()

    @property
    def truncated(self) -> bool:
        return bool(self.notes)

    def memo(self, key: Hashable, compute: Callable[[], _T]) -> _T:
        """``compute()`` once per ``key`` and scan (its bound reports are made once too)."""
        if key in self._memo:
            return self._memo[key]  # type: ignore[no-any-return]
        value = compute()
        self._memo[key] = value
        return value

    def note_bound(self, path: str | os.PathLike[str], message: str) -> None:
        text = os.fspath(path)
        if (text, message) in self._noted:
            return
        self._noted.add((text, message))
        self.notes.append(BoundNote(self.adapter_id, text, message))

    def refuse(self, path: str | os.PathLike[str], restricted: bool) -> None:
        text = os.fspath(path)
        if restricted:
            self.restricted.add(os.path.normcase(text))
        else:
            self.refused.setdefault(text)


_ACTIVE: ContextVar[ScanSession | None] = ContextVar("aitopsy_scan_session", default=None)


def active_session() -> ScanSession | None:
    """The session of the scan running in this context (``None`` outside a scan)."""
    return _ACTIVE.get()


@contextmanager
def scan_session() -> Iterator[ScanSession]:
    """Open a fresh session for one scan; it is closed (and unreachable) afterwards."""
    session = ScanSession()
    token = _ACTIVE.set(session)
    try:
        yield session
    finally:
        _ACTIVE.reset(token)


def memoized(key: Hashable, compute: Callable[[], _T]) -> _T:
    """``compute()`` through the active session's memo (directly outside a scan)."""
    session = _ACTIVE.get()
    return compute() if session is None else session.memo(key, compute)


def report_bound(path: str | os.PathLike[str], message: str) -> None:
    """Report an inspection bound that may have skipped sources (no-op outside a scan)."""
    session = _ACTIVE.get()
    if session is not None:
        session.note_bound(path, message)


def refuse(path: str | os.PathLike[str], restricted: bool) -> None:
    """Record a path the configured filter refused (no-op outside a scan)."""
    session = _ACTIVE.get()
    if session is not None:
        session.refuse(path, restricted)


__all__ = [
    "BoundNote",
    "ScanSession",
    "active_session",
    "memoized",
    "refuse",
    "report_bound",
    "scan_session",
]
