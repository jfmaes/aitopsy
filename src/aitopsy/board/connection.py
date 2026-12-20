"""SQLite connection factory and transaction helpers for the WAL blackboard.

Connections run in autocommit mode (``isolation_level=None``) so transaction
boundaries are always explicit. :func:`transaction` and :func:`immediate` nest
via SAVEPOINTs, which lets helpers compose atomically inside a caller's
transaction while still being safe to call on their own.

Read-only connections come from :mod:`aitopsy.board.readonly`: ``mode=ro`` on a live
profile (the WAL is honored), or a verified sealed read of a cleanly closed copy whose
directory cannot be written. A writable open refuses a sealed directory instead of
changing its permissions.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from aitopsy.board.readonly import SEALED, access_of, open_readonly, sealed_directory
from aitopsy.errors import AccessError, BoardBusyError

BUSY_TIMEOUT_MS = 5000
_savepoint_ids = itertools.count(1)
_clock_lock = threading.Lock()
_last_utc_us = 0


def utc_now_iso() -> str:
    """UTC ISO-8601 timestamp with microsecond precision, strictly monotonic per process."""
    global _last_utc_us
    now_us = time.time_ns() // 1000
    with _clock_lock:
        if now_us <= _last_utc_us:
            now_us = _last_utc_us + 1
        _last_utc_us = now_us
    sec, us = divmod(now_us, 1_000_000)
    return (
        datetime.fromtimestamp(sec, tz=UTC)
        .replace(microsecond=us)
        .strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    )


def epoch_now() -> float:
    return time.time()


def connect(path: str | Path, *, readonly: bool = False) -> sqlite3.Connection:
    """Open the blackboard with WAL, foreign keys, busy timeout, and NORMAL sync.

    ``readonly=True`` opens an existing file without creating, migrating or writing it
    (:func:`aitopsy.board.readonly.open_readonly`; availability problems raise
    :class:`AccessError` or :class:`BoardBusyError`, a file that is not a database keeps
    its ``sqlite3`` error). A writable open never loosens a sealed directory.
    ``":memory:"`` is accepted for tests (SQLite reports journal mode ``memory``).
    """
    target = str(path)
    in_memory = target == ":memory:"
    if readonly and not in_memory:
        ro = open_readonly(target, timeout=BUSY_TIMEOUT_MS / 1000)
        try:
            ro.row_factory = sqlite3.Row
            ro.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            ro.execute("PRAGMA foreign_keys = ON")
            ro.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            ro.close()
            raise
        return ro
    if not in_memory:
        parent = Path(target).parent
        if sealed_directory(parent):
            raise AccessError(
                f"cannot write {target}: its directory is sealed read-only (no write "
                "permission for anyone, or a read-only mount); read commands still work, a "
                "write needs a writable profile",
                details={"path": target, "reason": "sealed_directory"},
            )
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(parent, 0o700)
    try:
        conn = sqlite3.connect(target, isolation_level=None, timeout=BUSY_TIMEOUT_MS / 1000)
    except sqlite3.OperationalError as exc:
        raise AccessError(f"cannot open blackboard at {target}: {exc}") from exc

    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys = ON")
    if not readonly and not in_memory:
        mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if mode.lower() != "wal":
            conn.close()
            raise AccessError(
                f"blackboard at {target} could not enter WAL mode (got {mode!r}); "
                "move the state directory to a local filesystem",
                details={"journal_mode": mode},
            )
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                os.chmod(f"{target}{suffix}", 0o600)
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def pragmas(conn: sqlite3.Connection) -> dict[str, object]:
    """Effective connection pragmas (used by ``doctor`` and tests).

    A sealed read of a WAL board reports ``wal``, the mode its header declares: the
    ``immutable`` connection never opens the (verified empty) WAL, so SQLite itself
    would answer ``delete``.
    """
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    if access_of(conn) == SEALED and getattr(conn, "declared_wal", False):
        mode = "wal"
    return {
        "journal_mode": mode,
        "foreign_keys": conn.execute("PRAGMA foreign_keys").fetchone()[0],
        "busy_timeout": conn.execute("PRAGMA busy_timeout").fetchone()[0],
        "synchronous": conn.execute("PRAGMA synchronous").fetchone()[0],
    }


def _is_busy(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


@contextmanager
def _tx(conn: sqlite3.Connection, begin: str) -> Iterator[sqlite3.Connection]:
    if conn.in_transaction:
        name = f"sp_{next(_savepoint_ids)}"
        conn.execute(f"SAVEPOINT {name}")
        try:
            yield conn
        except BaseException:
            conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
            conn.execute(f"RELEASE SAVEPOINT {name}")
            raise
        conn.execute(f"RELEASE SAVEPOINT {name}")
        return

    try:
        conn.execute(begin)
    except sqlite3.OperationalError as exc:
        if _is_busy(exc):
            raise BoardBusyError("blackboard is busy; retry shortly") from exc
        raise
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    try:
        conn.execute("COMMIT")
    except sqlite3.OperationalError as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        if _is_busy(exc):
            raise BoardBusyError("blackboard commit was blocked; retry shortly") from exc
        raise


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Deferred read/write transaction (nested calls become savepoints)."""
    with _tx(conn, "BEGIN DEFERRED") as inner:
        yield inner


@contextmanager
def immediate(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Write transaction that takes the WAL writer lock up front (``BEGIN IMMEDIATE``).

    Use for every read-modify-write sequence (claims, transitions) so two
    processes can never interleave a check and its update.
    """
    with _tx(conn, "BEGIN IMMEDIATE") as inner:
        yield inner


__all__ = [
    "BUSY_TIMEOUT_MS",
    "connect",
    "epoch_now",
    "immediate",
    "pragmas",
    "transaction",
    "utc_now_iso",
]
