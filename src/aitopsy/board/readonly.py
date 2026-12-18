"""Read-only opens of aitopsy's own SQLite files: the board, the projection and a local
SQLite knowledge base.

Two situations look alike to ``mode=ro`` but are not:

* **Live** (every ordinary profile). The file is opened ``mode=ro``: SQLite takes its usual
  shared locks and reads committed transactions that still sit only in ``-wal``, so a
  withdrawal recorded a moment ago by another process is honored. This applies whenever
  the directory is writable, the file is a rollback-journal database, or a WAL database's
  ``-wal`` and ``-shm`` already exist (SQLite then needs to create nothing). As before,
  SQLite may leave an empty ``-wal``/``-shm`` pair next to a WAL database in a writable
  directory; the database file itself is never written. ``immutable`` is never used here.
* **Sealed**. A WAL database whose directory can gain no new file: it lies on a read-only
  mount, or the directory grants no write permission to anyone and this process cannot
  write it either. ``mode=ro`` would have to create ``-wal``/``-shm`` and fails. Such a file
  is read ``mode=ro&immutable=1`` only when it is provably cleanly closed: a regular,
  complete SQLite file; no ``-wal`` content (and no empty ``-wal`` that could still be
  written) and no potentially hot ``-journal``; each sidecar either definitely absent or a
  regular file (a symlink or a denied ``stat`` is never taken for "absent"). That state
  (the directory, the file and every sidecar, by ``stat`` only) is captured before the open
  and re-checked after it.

Anything else is refused with :class:`ReadRefusedError` (exit 3) and fixed guidance rather
than read around: uncheckpointed ``-wal`` content without ``-shm`` in a sealed directory, a
writable empty ``-wal`` without ``-shm`` (an exclusively locked writer), a hot journal, an
unexpected sidecar, an incomplete copy, or a directory that this user cannot write while
others still may. Nothing here migrates, copies, creates or modifies a file, a directory or
a permission, and there is no option or environment switch.

An ``immutable`` connection never notices later changes. A long-lived holder (the MCP
server) therefore calls :func:`is_current` around each request: a few ``stat`` calls, no
file read. It is ``False`` once the file at the path, a sidecar or the directory's sealed
state differs from what the connection was opened against; the holder then reopens (which
re-classifies) or refuses.
"""

from __future__ import annotations

import os
import sqlite3
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.errors import AccessError, BoardBusyError

LIVE = "live"
SEALED = "sealed"

_SQLITE_MAGIC = b"SQLite format 3\x00"
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
_EFFECTIVE_IDS = os.access in os.supports_effective_ids
_SIDECARS = ("-wal", "-shm", "-journal")
_URI = {LIVE: "mode=ro", SEALED: "mode=ro&immutable=1"}

# Fixed, path-free guidance per refusal (also safe for a server's stderr).
GUIDANCE: dict[str, str] = {
    "pending_wal": (
        "it holds uncheckpointed WAL content in a sealed (read-only) directory without its "
        "-shm file, so SQLite cannot read that content without creating files; open the "
        "profile where it is writable, or seal a copy taken after every aitopsy process "
        "using it has stopped"),
    "hot_journal": (
        "an interrupted write left a hot rollback journal that only a writer may roll "
        "back; open the profile where it is writable first"),
    "sidecar": (
        "a -wal, -shm or -journal path next to it is not a regular file (for example a "
        "symlink), so a sealed read cannot vouch for what SQLite would read"),
    "uncertain": (
        "the state of its -wal, -shm or -journal file cannot be determined (for example a "
        "permission error); a sealed read is refused rather than assuming it is absent"),
    "open_wal": (
        "an empty -wal that can still be written sits next to it without -shm, as a writer "
        "holding it in exclusive locking mode would leave it; seal the copy completely (no "
        "write permission on its files either) or open the profile where it is writable"),
    "truncated": "the file is shorter than its SQLite header says: it is an incomplete copy",
    "not_sealed": (
        "SQLite must create -wal/-shm next to it, but this user cannot write its directory "
        "while others still may; open it as the profile's owner, or seal the copy (no "
        "write permission for anyone, or a read-only mount)"),
}
REASONS = tuple(GUIDANCE)


class ReadRefusedError(AccessError):
    """A read-only open that cannot be done honestly (``details['reason']``: see GUIDANCE)."""

    code = "read_refused"

    def __init__(self, path: str, reason: str) -> None:
        guidance = GUIDANCE[reason]
        super().__init__(f"cannot read {os.path.basename(path) or path}: {guidance}",
                         details={"path": path, "reason": reason, "guidance": guidance})
        self.reason = reason


class ReadOnlyConnection(sqlite3.Connection):
    """A ``sqlite3.Connection`` that remembers how, and against what, it was opened."""

    access: str = LIVE
    source: str = ""  # the absolute path as given (re-resolved by is_current)
    real: str = ""  # the resolved file SQLite opened
    declared_wal: bool = False  # the file header declares WAL mode
    identity: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class _Plan:
    access: str
    real: str
    wal: bool
    identity: tuple[Any, ...]


def _file_id(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _header(real: str, size: int) -> tuple[bool, bool] | None:
    """``(declares_wal, complete)``, or ``None`` when the file is not recognizably SQLite
    (SQLite then judges it itself, exactly as before)."""
    try:
        with open(real, "rb") as handle:
            head = handle.read(100)
    except OSError:
        return None
    if len(head) < 100 or head[:16] != _SQLITE_MAGIC:
        return None
    raw = int.from_bytes(head[16:18], "big")
    page = 65536 if raw == 1 else raw
    complete = (512 <= page <= 65536 and not page & (page - 1) and head[21:24] == b"\x40\x20\x20"
                and size >= page and size % page == 0)
    pages = int.from_bytes(head[28:32], "big")
    if complete and pages and head[24:28] == head[92:96]:  # the in-header size is valid
        complete = pages * page <= size
    return head[18] == 2 or head[19] == 2, complete


def _read_only_mount(directory: str | os.PathLike[str]) -> bool:
    """True only when ``statvfs`` reports a read-only mount (unknown means ``False``)."""
    try:
        return bool(hasattr(os, "statvfs") and os.statvfs(directory).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def sealed_directory(directory: str | os.PathLike[str]) -> bool:
    """True only when provably no file can be created in ``directory``: a read-only mount,
    or no write permission for anyone and none for this process. Unknown means ``False``."""
    try:
        st = os.stat(directory)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if _read_only_mount(directory):
        return True
    if st.st_mode & _WRITE_BITS:
        return False
    return not os.access(directory, os.W_OK, effective_ids=_EFFECTIVE_IDS)


def _sidecars(source: str, real: str) -> dict[str, os.stat_result | None]:
    """``lstat`` of each sidecar: ``None`` only for a definite absence."""
    found: dict[str, os.stat_result | None] = {}
    for suffix in _SIDECARS:
        try:
            st = os.lstat(real + suffix)
        except FileNotFoundError:
            found[suffix] = None
            continue
        except OSError as exc:  # a denied or failed stat never means "absent"
            raise ReadRefusedError(source, "uncertain") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ReadRefusedError(source, "sidecar")
        found[suffix] = st
    return found


def _journal_cold(path: str) -> bool:
    """A non-empty journal is cold only when its header is provably zeroed (SQLite treats a
    journal whose first byte is set as hot); unreadable means it may be hot."""
    try:
        with open(path, "rb") as handle:
            return handle.read(8) == bytes(8)
    except OSError:
        return False


def _seal_state(source: str, real: str) -> tuple[Any, ...]:
    """Everything an immutable read relies on, by ``stat`` only (no file is read)."""
    sealed = sealed_directory(os.path.dirname(real))
    try:
        main = _file_id(os.stat(real))
    except OSError as exc:
        raise ReadRefusedError(source, "uncertain") from exc
    side = _sidecars(source, real)
    return (sealed, main, *(None if s is None else _file_id(s) for s in side.values()))


def _plan(source: str) -> _Plan:
    real = os.path.realpath(source)
    try:
        st = os.stat(real)
    except FileNotFoundError as exc:
        raise AccessError(f"cannot open {source}: no such file",
                          details={"path": source}) from exc
    except OSError as exc:
        raise AccessError(f"cannot open {source}: {exc.strerror or exc}",
                          details={"path": source}) from exc
    if not stat.S_ISREG(st.st_mode):
        raise AccessError(f"cannot open {source}: not a regular file", details={"path": source})
    head = _header(real, st.st_size)
    wal = bool(head and head[0])
    live = _Plan(LIVE, real, wal, (st.st_dev, st.st_ino))
    if head is None or not wal or not sealed_directory(os.path.dirname(real)):
        return live
    side = _sidecars(source, real)
    journal = side["-journal"]
    if journal is not None and journal.st_size and not _journal_cold(real + "-journal"):
        raise ReadRefusedError(source, "hot_journal")
    wal_side = side["-wal"]
    if wal_side is not None and side["-shm"] is not None:
        return live  # SQLite reads the existing pair (and the WAL) without creating a file
    if wal_side is not None and wal_side.st_size:
        raise ReadRefusedError(source, "pending_wal")
    if (wal_side is not None and wal_side.st_mode & _WRITE_BITS
            and not _read_only_mount(os.path.dirname(real))):
        raise ReadRefusedError(source, "open_wal")
    if not head[1]:
        raise ReadRefusedError(source, "truncated")
    return _Plan(SEALED, real, wal, _seal_state(source, real))


def _mapped(source: str, plan: _Plan, exc: sqlite3.Error) -> Exception | None:
    """An availability error for ``exc``; ``None`` keeps a content error (``file is not a
    database``, corruption) as the ``sqlite3`` error callers already classify."""
    name = str(getattr(exc, "sqlite_errorname", "") or "")
    text = str(exc).lower()
    if name.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")) or (
            not name and ("locked" in text or "busy" in text)):
        return BoardBusyError(f"{os.path.basename(source)} is locked by another process; "
                              "retry shortly", details={"path": source})
    if name == "SQLITE_READONLY_ROLLBACK":
        return ReadRefusedError(source, "hot_journal")
    directory = os.path.dirname(plan.real)
    unwritable = plan.wal and not os.access(directory, os.W_OK, effective_ids=_EFFECTIVE_IDS)
    if unwritable and (name in ("SQLITE_READONLY_DIRECTORY", "SQLITE_CANTOPEN")
                       or name.startswith("SQLITE_READONLY_CANT")):
        # SQLite could not create (or open) -wal/-shm: either others may still write the
        # directory, or an existing sidecar of a sealed copy cannot be read.
        return ReadRefusedError(source, "uncertain" if sealed_directory(directory)
                                else "not_sealed")
    if name.startswith(("SQLITE_CANTOPEN", "SQLITE_READONLY", "SQLITE_PERM", "SQLITE_AUTH",
                        "SQLITE_IOERR", "SQLITE_NOLFS")) or (
            not name and ("unable to open" in text or "readonly" in text)):
        return AccessError(f"cannot open {source} read-only: {exc}", details={"path": source})
    return None


def open_readonly(path: str | os.PathLike[str], *, timeout: float = 5.0) -> ReadOnlyConnection:
    """Open an existing local SQLite file read-only (live or sealed; see the module docstring).

    Raises :class:`~aitopsy.errors.AccessError` (missing, unopenable, or
    :class:`ReadRefusedError`), :class:`~aitopsy.errors.BoardBusyError` (locked, or changed
    while it was opened), or the ``sqlite3`` error for a file that is not a database.
    """
    source = os.path.abspath(os.fspath(path))
    plan = _plan(source)
    uri = f"{Path(plan.real).as_uri()}?{_URI[plan.access]}"
    try:
        conn = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=timeout,
                               factory=ReadOnlyConnection)
    except sqlite3.Error as exc:
        mapped = _mapped(source, plan, exc)
        if mapped is None:
            raise
        raise mapped from exc
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        if plan.access == SEALED:
            again = _plan(source)  # still sealed, and the very file this open vouched for
        else:
            st = os.stat(plan.real)
            again = _Plan(LIVE, plan.real, plan.wal, (st.st_dev, st.st_ino))
    except sqlite3.Error as exc:
        conn.close()
        mapped = _mapped(source, plan, exc)
        if mapped is None:
            raise
        raise mapped from exc
    except (AccessError, OSError) as exc:
        conn.close()
        raise BoardBusyError(f"{os.path.basename(source)} changed while it was opened; "
                             "retry", details={"path": source}) from exc
    if again != plan:
        conn.close()
        raise BoardBusyError(f"{os.path.basename(source)} changed while it was opened; retry",
                             details={"path": source})
    conn.access, conn.source, conn.real = plan.access, source, plan.real
    conn.declared_wal, conn.identity = plan.wal, plan.identity
    return conn


def access_of(conn: sqlite3.Connection) -> str | None:
    """``live`` or ``sealed`` for a connection from :func:`open_readonly`, else ``None``."""
    return conn.access if isinstance(conn, ReadOnlyConnection) and conn.source else None


def is_current(conn: sqlite3.Connection) -> bool:
    """False once a read-only connection no longer reads what is at its path now.

    Live: the path still names the same file (not replaced, re-pointed or removed); SQLite
    itself keeps such a connection up to date. Sealed: additionally the directory is still
    sealed and neither the file nor any sidecar changed in any way. Only ``stat`` calls.
    Connections not made by :func:`open_readonly` are always current.
    """
    if access_of(conn) is None:
        return True
    assert isinstance(conn, ReadOnlyConnection)
    try:
        if conn.access == SEALED:
            return (os.path.realpath(conn.source) == conn.real
                    and _seal_state(conn.source, conn.real) == conn.identity)
        st = os.stat(conn.source)
    except (AccessError, OSError):
        return False
    return (st.st_dev, st.st_ino) == conn.identity


__all__ = [
    "GUIDANCE",
    "LIVE",
    "REASONS",
    "SEALED",
    "ReadOnlyConnection",
    "ReadRefusedError",
    "access_of",
    "is_current",
    "open_readonly",
    "sealed_directory",
]
