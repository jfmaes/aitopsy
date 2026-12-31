"""Live-writer-safe SQLite snapshots via the online backup API.

A live SQLite store in WAL mode keeps committed transactions in ``<db>-wal`` until a
checkpoint. Copying the main ``.db`` file alone silently loses those turns, so this
module never does that. Strategies, in order:

1. ``readonly_backup``: open ``file:<db>?mode=ro`` (the WAL is honored, the source is
   never written) and stream every page into a private file with
   :meth:`sqlite3.Connection.backup`.
2. ``wal_cocopy``: when a read-only open is impossible (e.g. the store directory is not
   writable so ``-shm`` cannot be mapped), copy ``<db>`` together with ``<db>-wal``
   into a *fresh, never-reused* owner-only staging subdirectory per attempt
   (re-copying until both are stable, so a stale ``-wal``/``-shm`` from an earlier
   attempt can never bleed into a later copy), let SQLite replay the WAL there, then
   back that up.
3. ``immutable_read``: only when the store is *positively verified frozen*: no
   non-empty ``-wal`` and no hot ``-journal``, and the db/WAL signatures are
   unchanged across the read (or the caller passes an explicit ``frozen=True``).

The result is a single closed rollback-journal file, verified with
``PRAGMA quick_check``, SHA-256 hashed, made read-only, and described by a
:class:`~aitopsy.domain.source.Snapshot` carrying a schema/high-water watermark.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.errors import AccessError, UsageError, VerificationError
from aitopsy.paths import wal_unsafe_reason
from aitopsy.snapshot._common import (
    make_read_only,
    place,
    remove_tree,
    sha256_file,
    snapshot_id_for,
    staging_dir,
    unique_subdir,
    utc_now_iso,
)

MAX_WATERMARK_TABLES = 500
_MOUNTS_FILE = Path("/proc/mounts")
_WAL_HEADER_BYTES = 32
_WAL_MAGICS = (b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83")


def sqlite_uri(path: str | os.PathLike[str], **params: str) -> str:
    """Build a ``file:`` URI for ``path`` (percent-encoded, POSIX separators)."""
    posix = Path(path).absolute().as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix  # Windows drive paths: file:/C:/...
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"file:{quote(posix, safe='/:')}" + (f"?{query}" if query else "")


def is_wal_mode(path: str | os.PathLike[str]) -> bool:
    """True when the database header declares WAL (file format bytes 18/19 == 2)."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(20)
    except OSError:
        return False
    return len(header) == 20 and header[:16] == b"SQLite format 3\x00" and header[18] == 2


def open_readonly(
    path: str | os.PathLike[str],
    *,
    immutable: bool = False,
    timeout: float = 5.0,
    stale_ok: bool = False,
) -> sqlite3.Connection:
    """Open ``path`` strictly read-only, never creating files next to the source.

    A ``mode=ro`` open of a WAL database whose ``-wal``/``-shm`` sidecars are absent
    makes SQLite *create* them in the source directory. To stay side-effect free:
    with no (or an empty) ``-wal`` every committed page is in the main file, so the
    database is read with ``immutable=1``; with a non-empty ``-wal`` but no ``-shm``
    the open is refused (callers fall back to a private co-copy) unless ``stale_ok``
    accepts a main-file-only read (fine for schema fingerprinting).
    """
    if not immutable and is_wal_mode(path):
        source = Path(path)
        wal_sig = _file_sig(_wal_path(source))
        shm = source.with_name(source.name + "-shm")
        if wal_sig is None or wal_sig[0] == 0:
            immutable = True
        elif not shm.exists():
            if not stale_ok:
                raise sqlite3.OperationalError(
                    "WAL present without -shm; refusing to create sidecars next to the source"
                )
            immutable = True
    if stale_ok and not immutable:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(sqlite_uri(path, mode="ro"), uri=True, timeout=timeout)
            conn.execute("PRAGMA query_only = 1")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
            return conn
        except sqlite3.OperationalError:
            if conn is not None:
                conn.close()
            immutable = True
    params = {"mode": "ro"}
    if immutable:
        params["immutable"] = "1"
    conn = sqlite3.connect(sqlite_uri(path, **params), uri=True, timeout=timeout)
    conn.execute("PRAGMA query_only = 1")
    return conn


def table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()
    return [str(r[0]) for r in rows]


def column_names(conn: sqlite3.Connection, table: str) -> list[str]:
    quoted = table.replace('"', '""')
    return [str(r[1]) for r in conn.execute(f'PRAGMA table_info("{quoted}")').fetchall()]


def schema_fingerprint(conn: sqlite3.Connection) -> str:
    """Stable digest of table/column names (ignores row data and SQL whitespace)."""
    parts = []
    for table in table_names(conn):
        parts.append(f"{table}({','.join(sorted(column_names(conn, table)))})")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def capture_watermark(conn: sqlite3.Connection) -> dict[str, Any]:
    """Schema + per-table high-water marks (row count and max rowid when available)."""
    tables: dict[str, dict[str, int | None]] = {}
    for table in table_names(conn)[:MAX_WATERMARK_TABLES]:
        quoted = table.replace('"', '""')
        try:
            count = int(conn.execute(f'SELECT count(*) FROM "{quoted}"').fetchone()[0])
        except sqlite3.DatabaseError:
            continue
        try:
            max_rowid = conn.execute(f'SELECT max(rowid) FROM "{quoted}"').fetchone()[0]
        except sqlite3.DatabaseError:
            max_rowid = None  # WITHOUT ROWID or virtual table
        tables[table] = {"rows": count, "max_rowid": max_rowid}
    return {
        "schema_fingerprint": schema_fingerprint(conn),
        "user_version": int(conn.execute("PRAGMA user_version").fetchone()[0]),
        "page_size": int(conn.execute("PRAGMA page_size").fetchone()[0]),
        "page_count": int(conn.execute("PRAGMA page_count").fetchone()[0]),
        "tables": tables,
    }


def _mount_fstype(path: Path, mounts_file: Path | None = None) -> str | None:
    """Filesystem type of the mount holding ``path`` (Linux only; ``None`` elsewhere)."""
    target_mounts = _MOUNTS_FILE if mounts_file is None else mounts_file
    if mounts_file is None and not sys.platform.startswith("linux"):
        return None
    try:
        lines = target_mounts.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    try:
        target = path.resolve().as_posix()
    except OSError:
        target = path.absolute().as_posix()
    best: tuple[int, str] | None = None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mount = parts[1].replace("\\040", " ")
        prefix = mount.rstrip("/") + "/"
        if (target == mount or target.startswith(prefix) or mount == "/") and (
            best is None or len(mount) > best[0]
        ):
            best = (len(mount), parts[2])
    return best[1] if best else None


def _is_wal_unsafe(source: Path, mounts_file: Path | None = None) -> bool:
    """True when ``source`` lives on a cross-OS or network filesystem unsafe for WAL mmap."""
    try:
        resolved = source.resolve()
    except OSError:
        resolved = source
    return wal_unsafe_reason(resolved, _mount_fstype(resolved, mounts_file)) is not None


def _wal_path(source: Path) -> Path:
    return source.with_name(source.name + "-wal")


def _read_wal_header(path: Path) -> bytes | None:
    """Read the 32-byte SQLite WAL header, or ``None`` if absent/truncated/unreadable."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(_WAL_HEADER_BYTES)
    except OSError:
        return None
    return header if len(header) == _WAL_HEADER_BYTES else None


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _backup_from(src: sqlite3.Connection, partial: Path) -> None:
    dst = sqlite3.connect(partial)
    try:
        src.backup(dst)
    finally:
        dst.close()


def _journal_path(source: Path) -> Path:
    return source.with_name(source.name + "-journal")


def _sidecar_sigs(source: Path) -> tuple[Any, ...]:
    return (_file_sig(source), _file_sig(_wal_path(source)), _file_sig(_journal_path(source)))


def verified_frozen(source: Path) -> bool:
    """True when every committed page is in the main file (no live WAL, no hot journal)."""
    wal_sig = _file_sig(_wal_path(source))
    journal_sig = _file_sig(_journal_path(source))
    return (wal_sig is None or wal_sig[0] == 0) and (journal_sig is None or journal_sig[0] == 0)


def _lock_free_read(source: Path, partial: Path, frozen: bool) -> None:
    """``immutable=1`` read (no locks): refuse unless frozen, and re-verify afterwards."""
    if not verified_frozen(source):
        raise AccessError(
            f"cannot snapshot {source}: lock-free read refused (live WAL or hot journal)",
            details={"status": "LOCKED", "path": str(source)},
        )
    before = _sidecar_sigs(source)
    src = open_readonly(source, immutable=True)
    try:
        _backup_from(src, partial)
    finally:
        src.close()
    if not frozen and _sidecar_sigs(source) != before:
        raise sqlite3.OperationalError("database is busy: source changed during lock-free read")


def _readonly_backup(source: Path, partial: Path, frozen: bool = False) -> None:
    if is_wal_mode(source) and verified_frozen(source):
        # A ``mode=ro`` open would map/create sidecars next to the source, so this
        # degrades to a verified lock-free read of the (fully checkpointed) main file.
        _lock_free_read(source, partial, frozen)
        return
    src = open_readonly(source)
    try:
        _backup_from(src, partial)
    finally:
        src.close()


def _wal_cocopy(source: Path, partial: Path, staging: Path, attempts: int = 5) -> None:
    """Copy ``db`` + ``-wal`` as a consistent pair into fresh staging, replay, and back up.

    Initial attempts require exact ``(db, wal)`` signature stability. Later attempts
    accept an append-only ``-wal`` tail when ``db`` is unchanged, ``-wal`` did not
    shrink, and the 32-byte WAL header is unchanged before copy, in the copy, and
    after copy (proving no checkpoint/restart occurred), gated by ``PRAGMA quick_check``.
    """
    wal = _wal_path(source)
    exact_attempts = max(1, attempts // 2)
    last_err: Exception | None = None
    for attempt in range(attempts):
        copy_dir = unique_subdir(staging, "cocopy")  # fresh per attempt: no stale sidecars
        db_copy = copy_dir / source.name
        wal_copy = _wal_path(db_copy)
        before_db = _file_sig(source)
        before_wal = _file_sig(wal)
        before_hdr = (
            _read_wal_header(wal)
            if before_wal is not None and before_wal[0] >= _WAL_HEADER_BYTES
            else None
        )
        try:
            shutil.copyfile(source, db_copy)
            if wal.exists():
                shutil.copyfile(wal, wal_copy)
            elif before_wal is not None:
                raise FileNotFoundError("WAL disappeared during co-copy")
        except FileNotFoundError as exc:
            last_err = exc
            remove_tree(copy_dir)
            time.sleep(0.05)
            continue
        after_db = _file_sig(source)
        after_wal = _file_sig(wal)
        header_ok = True
        if before_hdr is not None:
            header_ok = (
                _read_wal_header(wal_copy) == before_hdr
                and _read_wal_header(wal) == before_hdr
            )
        exact_ok = header_ok and (after_db, after_wal) == (before_db, before_wal)
        copied_wal_sig = _file_sig(wal_copy) if wal_copy.exists() else None
        append_ok = (
            attempt >= exact_attempts
            and header_ok
            and before_db is not None
            and after_db == before_db
            and before_wal is not None
            and after_wal is not None
            and after_wal[0] >= before_wal[0] > 0
            and before_hdr is not None
            and before_hdr[:4] in _WAL_MAGICS
            and copied_wal_sig is not None
            and copied_wal_sig[0] >= before_wal[0]
        )
        if not exact_ok and not append_ok:
            remove_tree(copy_dir)
            time.sleep(0.05)
            continue
        accepted_append = not exact_ok
        try:
            src = sqlite3.connect(db_copy)  # private copy: replaying the WAL here is safe
            try:
                _backup_from(src, partial)
            finally:
                src.close()
            if accepted_append:
                quick_ok, _ = _finalize(partial, verify=True)
                if quick_ok is not True:
                    partial.unlink(missing_ok=True)
                    remove_tree(copy_dir)
                    time.sleep(0.05)
                    continue
            return
        except sqlite3.DatabaseError as exc:
            if not accepted_append:
                raise
            last_err = exc
            partial.unlink(missing_ok=True)
            time.sleep(0.05)
        finally:
            remove_tree(copy_dir)
    detail = f": {last_err}" if last_err is not None else ""
    raise AccessError(
        f"store kept changing while co-copying db+WAL: {source}{detail}",
        details={"status": "LOCKED", "path": str(source)},
    )


def _immutable_read(source: Path, partial: Path, frozen: bool = False) -> None:
    wal_sig = _file_sig(_wal_path(source))
    if wal_sig is not None and wal_sig[0] > 0:
        raise AccessError(
            f"cannot snapshot {source}: read-only open failed and a non-empty WAL exists",
            details={"status": "LOCKED", "path": str(source)},
        )
    _lock_free_read(source, partial, frozen)


def _run_strategies(
    source: Path, partial: Path, staging: Path, retries: int, frozen: bool = False
) -> str:
    last: Exception | None = None
    wal_unsafe = _is_wal_unsafe(source)
    for attempt in range(retries):
        if wal_unsafe:
            strategies: tuple[tuple[str, Any], ...] = (
                (
                    ("immutable_read", lambda: _immutable_read(source, partial, frozen)),
                    ("wal_cocopy", lambda: _wal_cocopy(source, partial, staging)),
                )
                if verified_frozen(source)
                else (("wal_cocopy", lambda: _wal_cocopy(source, partial, staging)),)
            )
        else:
            strategies = (
                ("readonly_backup", lambda: _readonly_backup(source, partial, frozen)),
                ("wal_cocopy", lambda: _wal_cocopy(source, partial, staging)),
                ("immutable_read", lambda: _immutable_read(source, partial, frozen)),
            )
        for name, func in strategies:
            partial.unlink(missing_ok=True)
            try:
                func()
                return name
            except (sqlite3.DatabaseError, OSError, AccessError) as exc:
                last = exc
        time.sleep(min(0.05 * (2**attempt), 1.0))
    raise AccessError(
        f"could not take a consistent SQLite snapshot of {source}: {last}",
        details={"status": "LOCKED", "path": str(source)},
    )


def _finalize(partial: Path, verify: bool) -> tuple[bool | None, dict[str, Any]]:
    conn = sqlite3.connect(partial)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")  # single closed file, no -wal sidecar
        quick_ok: bool | None = None
        if verify:
            rows = conn.execute("PRAGMA quick_check").fetchall()
            quick_ok = [str(r[0]) for r in rows] == ["ok"]
        return quick_ok, capture_watermark(conn)
    finally:
        conn.close()


def backup_sqlite(
    source: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    *,
    store_id: str,
    verify_quick_check: bool = True,
    retries: int = 5,
    frozen: bool = False,
) -> Snapshot:
    """Snapshot the live SQLite database ``source`` into ``target_dir``.

    ``frozen=True`` asserts no writer can touch the store (e.g. an unpacked export),
    which skips the before/after signature re-check of lock-free reads; it never
    permits a lock-free read while a non-empty WAL or hot journal exists.

    Raises :class:`UsageError` if ``source`` is not a file, :class:`AccessError`
    (status ``LOCKED``) if no consistent read is possible, and
    :class:`VerificationError` if ``PRAGMA quick_check`` fails on the copy.
    """
    src = Path(source)
    if not src.is_file():
        raise UsageError(f"SQLite source is not a file: {src}", details={"path": str(src)})
    target = Path(target_dir)
    staging = staging_dir(target)
    partial = staging / "snapshot.sqlite"
    try:
        source_sig = _file_sig(src)
        wal_sig = _file_sig(_wal_path(src))
        strategy = _run_strategies(src, partial, staging, max(1, retries), frozen)
        quick_ok, watermark = _finalize(partial, verify_quick_check)
        if quick_ok is False:
            raise VerificationError(
                f"PRAGMA quick_check failed on snapshot of {src}",
                details={"path": str(src), "store_id": store_id},
            )
        digest = sha256_file(partial)
        snapshot_id = snapshot_id_for(store_id, digest)
        final = target / f"{snapshot_id}.sqlite"
        size = partial.stat().st_size
        if place(partial, final):
            make_read_only(final)
    finally:
        remove_tree(staging)
    watermark.update(
        {
            "strategy": strategy,
            "source_size": source_sig[0] if source_sig else None,
            "source_mtime_ns": source_sig[1] if source_sig else None,
            "wal_size": wal_sig[0] if wal_sig else 0,
        }
    )
    method = (
        SnapshotMethod.IMMUTABLE_READ
        if strategy == "immutable_read"
        else SnapshotMethod.SQLITE_BACKUP
    )
    return Snapshot(
        snapshot_id=snapshot_id,
        store_id=store_id,
        method=method,
        path=str(final),
        digest=digest,
        size_bytes=size,
        created_at=utc_now_iso(),
        quick_check_ok=quick_ok,
        watermark=watermark,
    )


__all__ = [
    "backup_sqlite",
    "capture_watermark",
    "column_names",
    "open_readonly",
    "schema_fingerprint",
    "sqlite_uri",
    "table_names",
    "verified_frozen",
]
