"""Read-only access to aitopsy's own SQLite files, live and sealed (file-level behavior).

Every database is a disposable synthetic file under ``tmp_path``. "Sealed" means the
directory and its files carry no write permission (``0500``/``0400``), the way an owner
seals an offline copy; a simulated ``ST_RDONLY`` mount covers the read-only-mount branch.
Each case proves what SQLite actually read (rows that exist only in ``-wal`` included) and
that the listing, every file's bytes, permission bits and modification times are unchanged.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import readonly
from aitopsy.board.connection import connect, pragmas
from aitopsy.board.migrate import open_board
from aitopsy.board.readonly import (
    GUIDANCE,
    LIVE,
    SEALED,
    ReadRefusedError,
    access_of,
    is_current,
    open_readonly,
    sealed_directory,
)
from aitopsy.errors import AccessError, BoardBusyError
from aitopsy.sinks.sqlite_kb import SqliteKbSink

posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permission bits (root ignores them)")
JOURNAL_MAGIC = bytes.fromhex("d9d505f920a163d7")


def _db(path: Path, *, wal: bool, rows: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        if wal:
            assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
        conn.commit()
    _no_sidecars(path)  # the last connection checkpointed and removed -wal/-shm
    return path


def _no_sidecars(path: Path) -> None:
    assert not any(Path(f"{path}{s}").exists() for s in ("-wal", "-shm", "-journal"))


def _count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM t").fetchone()[0])


def _tree(root: Path) -> dict[str, tuple[Any, ...]]:
    """Listing, type, permission bits, modification time and bytes of everything."""
    out: dict[str, tuple[Any, ...]] = {}
    for item in sorted([root, *root.rglob("*")]):
        st = item.lstat()
        body = item.read_bytes() if stat.S_ISREG(st.st_mode) else None
        out[item.relative_to(root).as_posix()] = (
            stat.S_IFMT(st.st_mode), stat.S_IMODE(st.st_mode), st.st_mtime_ns, body)
    return out


@contextmanager
def _sealed(root: Path) -> Iterator[None]:
    """Remove every write permission under ``root``; restored afterwards for cleanup."""
    modes = {p: stat.S_IMODE(p.lstat().st_mode)
             for p in [root, *root.rglob("*")] if not p.is_symlink()}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)
    try:
        yield
    finally:
        for item, mode in modes.items():
            item.chmod(mode)


def _wal_only_row(source: Path) -> sqlite3.Connection:
    """A writer that committed one row that sits only in ``-wal`` (caller closes it)."""
    writer = sqlite3.connect(source, isolation_level=None)
    writer.execute("PRAGMA wal_autocheckpoint = 0")
    writer.execute("INSERT INTO t VALUES (100)")
    assert Path(f"{source}-wal").stat().st_size > 0
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro&immutable=1", uri=True)) as main:
        assert _count(main) == 3  # the main file alone does not hold the new row
    return writer


# -- sealed copies ------------------------------------------------------------------------
@posix_user
@pytest.mark.parametrize("wal", [True, False], ids=["wal", "rollback"])
@pytest.mark.parametrize("name", ["blackboard.sqlite", "projection.sqlite"])
def test_sealed_reads_change_nothing(tmp_path: Path, name: str, wal: bool) -> None:
    root = tmp_path / "copy"
    path = _db(root / "state" / name, wal=wal)
    with _sealed(root):
        before = _tree(root)
        with closing(connect(path, readonly=True)) as conn:
            assert _count(conn) == 3
            assert access_of(conn) == (SEALED if wal else LIVE)
            assert pragmas(conn)["journal_mode"] == ("wal" if wal else "delete")
            assert is_current(conn)
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO t VALUES (9)")
        assert _tree(root) == before


@posix_user
@pytest.mark.parametrize("wal", [True, False], ids=["wal", "rollback"])
def test_sealed_knowledge_base_answers_and_changes_nothing(tmp_path: Path, wal: bool) -> None:
    root = tmp_path / "copy"
    kb = root / "state" / "sinks" / "knowledge.sqlite"
    writer = SqliteKbSink(kb)
    writer.upsert("a" * 64, {"artifact_id": "ar1", "project_key": "p1", "lane": "local_only",
                             "kind": "knowledge_doc", "version": 1, "title": "Importer timeout",
                             "body": "The importer in src/importer.py waits 75 seconds."})
    writer.close()
    if wal:
        with closing(sqlite3.connect(kb)) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
    _no_sidecars(kb)
    with _sealed(root):
        before = _tree(root)
        reader = SqliteKbSink(kb, readonly=True)
        try:
            hits = reader.search("importer timeout", project_key="p1")
            assert [h.meta["artifact_id"] for h in hits] == ["ar1"]
            assert reader.lookup("a" * 64) is not None
            assert access_of(reader.conn) == (SEALED if wal else LIVE)
        finally:
            reader.close()
        assert _tree(root) == before


@pytest.mark.skipif(not hasattr(os, "statvfs"), reason="statvfs")
def test_a_read_only_mount_is_sealed_even_with_write_bits(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "mount"
    path = _db(root / "blackboard.sqlite", wal=True)
    real_statvfs = os.statvfs

    class _ReadOnly:
        f_flag = os.ST_RDONLY

    def statvfs(target: Any) -> Any:
        same = os.path.realpath(target) == os.path.realpath(root)
        return _ReadOnly() if same else real_statvfs(target)

    monkeypatch.setattr(readonly.os, "statvfs", statvfs)
    assert sealed_directory(root)
    before = _tree(root)
    with closing(connect(path, readonly=True)) as conn:
        assert access_of(conn) == SEALED and _count(conn) == 3
    with pytest.raises(AccessError) as err:
        connect(path)  # a writable open refuses the mount instead of trying
    assert err.value.details["reason"] == "sealed_directory"
    assert _tree(root) == before


@posix_user
def test_a_sealed_copy_with_its_wal_pair_is_read_with_the_wal(tmp_path: Path) -> None:
    source = _db(tmp_path / "live" / "blackboard.sqlite", wal=True)
    root = tmp_path / "copy"
    root.mkdir()
    copy = root / source.name
    writer = _wal_only_row(source)
    try:
        for suffix in ("", "-wal", "-shm"):
            shutil.copyfile(f"{source}{suffix}", f"{copy}{suffix}")
    finally:
        writer.close()
    with _sealed(root):
        before = _tree(root)
        with closing(connect(copy, readonly=True)) as conn:
            assert access_of(conn) == LIVE  # never immutable while a WAL pair exists
            assert _count(conn) == 4  # the row that exists only in the copied -wal
        assert _tree(root) == before


# -- live profiles ------------------------------------------------------------------------
def test_live_reads_see_rows_that_exist_only_in_the_wal(tmp_path: Path) -> None:
    path = _db(tmp_path / "state" / "blackboard.sqlite", wal=True)
    reader = connect(path, readonly=True)  # opened before the writes
    try:
        assert access_of(reader) == LIVE and _count(reader) == 3
        writer = _wal_only_row(path)
        try:
            assert _count(reader) == 4
            with closing(connect(path, readonly=True)) as fresh:
                assert access_of(fresh) == LIVE and _count(fresh) == 4
            writer.execute("INSERT INTO t VALUES (101)")
            assert _count(reader) == 5 and is_current(reader)
        finally:
            writer.close()
    finally:
        reader.close()


@posix_user
def test_a_live_writer_behind_a_sealed_directory_is_still_read_live(tmp_path: Path) -> None:
    root = tmp_path / "state"
    path = _db(root / "blackboard.sqlite", wal=True)
    writer = _wal_only_row(path)
    root.chmod(0o500)  # the directory is sealed while the writer keeps its files open
    try:
        with closing(connect(path, readonly=True)) as reader:
            assert access_of(reader) == LIVE and _count(reader) == 4
            writer.execute("INSERT INTO t VALUES (101)")
            assert _count(reader) == 5  # later commits too: no stale immutable snapshot
        assert sorted(p.name for p in root.iterdir()) == [
            "blackboard.sqlite", "blackboard.sqlite-shm", "blackboard.sqlite-wal"]
    finally:
        root.chmod(0o700)
        writer.close()


# -- refusals and failure modes -----------------------------------------------------------
@posix_user
def test_uncheckpointed_wal_without_shm_in_a_sealed_directory_is_refused(tmp_path: Path) -> None:
    source = _db(tmp_path / "live" / "blackboard.sqlite", wal=True)
    root = tmp_path / "copy"
    root.mkdir()
    copy = root / source.name
    writer = _wal_only_row(source)
    try:
        shutil.copyfile(source, copy)
        shutil.copyfile(f"{source}-wal", f"{copy}-wal")  # a copy that left -shm behind
    finally:
        writer.close()
    with _sealed(root):
        before = _tree(root)
        with pytest.raises(ReadRefusedError) as err:
            connect(copy, readonly=True)
        assert err.value.reason == "pending_wal" and err.value.exit_code == 3
        assert err.value.code == "read_refused"
        assert err.value.details["guidance"] == GUIDANCE["pending_wal"]
        assert _tree(root) == before
    # where SQLite may create -shm the same copy is read live, WAL row included; an
    # immutable read would have silently answered 3
    with closing(connect(copy, readonly=True)) as conn:
        assert access_of(conn) == LIVE and _count(conn) == 4


def _hot_rollback_copy(tmp_path: Path) -> Path:
    source = _db(tmp_path / "live" / "projection.sqlite", wal=False)
    root = tmp_path / "copy"
    root.mkdir()
    copy = root / source.name
    with closing(sqlite3.connect(source, isolation_level=None)) as writer:
        writer.execute("PRAGMA cache_size = 1")
        writer.execute("BEGIN IMMEDIATE")
        writer.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(5000)])
        journal = Path(f"{source}-journal")
        assert journal.read_bytes()[:8] == JOURNAL_MAGIC
        shutil.copyfile(source, copy)  # pages already overwritten in place
        shutil.copyfile(journal, f"{copy}-journal")
        writer.execute("ROLLBACK")
    return copy


@pytest.mark.parametrize("seal", [True, False], ids=["sealed", "writable"])
def test_a_hot_journal_is_never_read_around(tmp_path: Path, seal: bool) -> None:
    if seal and (os.name != "posix" or os.geteuid() == 0):
        pytest.skip("POSIX permission bits (root ignores them)")
    copy = _hot_rollback_copy(tmp_path)
    with _sealed(copy.parent) if seal else contextlib.nullcontext():
        before = _tree(copy.parent)
        with pytest.raises(ReadRefusedError) as err:
            connect(copy, readonly=True)
        assert err.value.reason == "hot_journal"
        assert _tree(copy.parent) == before


@posix_user
def test_a_writable_empty_wal_without_shm_is_refused_and_a_sealed_one_read(
        tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    wal = Path(f"{path}-wal")
    wal.write_bytes(b"")  # what a writer in exclusive locking mode holds open
    wal.chmod(0o600)
    path.chmod(0o400)
    root.chmod(0o500)
    try:
        before = _tree(root)
        with pytest.raises(ReadRefusedError) as err:
            connect(path, readonly=True)
        assert err.value.reason == "open_wal"
        assert _tree(root) == before
        wal.chmod(0o400)  # nobody can append to it any more
        with closing(connect(path, readonly=True)) as conn:
            assert access_of(conn) == SEALED and _count(conn) == 3
        after = _tree(root)
        assert {k for k in before if before[k] != after[k]} == {"blackboard.sqlite-wal"}
        assert set(after) == set(before) and after["blackboard.sqlite-wal"][1] == 0o400
    finally:
        root.chmod(0o700)
        path.chmod(0o600)
        wal.chmod(0o600)


@posix_user
def test_a_cold_journal_is_allowed_and_a_hot_one_refused_next_to_a_wal_file(
        tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    journal = Path(f"{path}-journal")
    journal.write_bytes(bytes(512))  # a zeroed header: cold
    with _sealed(root), closing(connect(path, readonly=True)) as conn:
        assert access_of(conn) == SEALED and _count(conn) == 3
    journal.write_bytes(JOURNAL_MAGIC + bytes(504))
    with _sealed(root):
        with pytest.raises(ReadRefusedError) as err:
            connect(path, readonly=True)
        assert err.value.reason == "hot_journal"


@posix_user
@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_a_symlinked_sidecar_is_refused(tmp_path: Path, suffix: str,
                                        require_symlinks: None) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    elsewhere = _db(tmp_path / "other" / "content.sqlite", wal=False)
    Path(f"{path}{suffix}").symlink_to(elsewhere)
    with _sealed(root):
        before = _tree(root)
        with pytest.raises(ReadRefusedError) as err:
            connect(path, readonly=True)
        assert err.value.reason == "sidecar"
        assert _tree(root) == before


@posix_user
def test_a_sidecar_directory_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    Path(f"{path}-wal").mkdir()
    with _sealed(root), pytest.raises(ReadRefusedError) as err:
        connect(path, readonly=True)
    assert err.value.reason == "sidecar"


@posix_user
def test_a_denied_sidecar_stat_is_never_taken_for_absence(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    real_lstat = os.lstat

    def lstat(target: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if os.fspath(target).endswith("-wal"):
            raise PermissionError(13, "Permission denied")
        return real_lstat(target, *args, **kwargs)

    with _sealed(root), pytest.MonkeyPatch.context() as patch:
        patch.setattr(readonly.os, "lstat", lstat)
        with pytest.raises(ReadRefusedError) as err:
            connect(path, readonly=True)
    assert err.value.reason == "uncertain"


@posix_user
def test_an_incomplete_sealed_copy_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True, rows=4000)
    with closing(sqlite3.connect(path)) as conn:
        page = int(conn.execute("PRAGMA page_size").fetchone()[0])
    assert path.stat().st_size > 3 * page
    with open(path, "r+b") as handle:
        handle.truncate(2 * page)
    with _sealed(root), pytest.raises(ReadRefusedError) as err:
        connect(path, readonly=True)
    assert err.value.reason == "truncated"


@posix_user
def test_a_directory_only_others_may_write_is_not_sealed(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    path.chmod(0o440)
    root.chmod(0o570)  # its owner (this user) cannot write it, its group still can
    try:
        assert not sealed_directory(root)
        before = _tree(root)
        with pytest.raises(ReadRefusedError) as err:
            connect(path, readonly=True)
        assert err.value.reason == "not_sealed"
        assert _tree(root) == before
    finally:
        root.chmod(0o700)
        path.chmod(0o600)


def test_missing_unopenable_empty_and_foreign_files(tmp_path: Path) -> None:
    with pytest.raises(AccessError) as err:
        connect(tmp_path / "missing" / "blackboard.sqlite", readonly=True)
    assert not isinstance(err.value, ReadRefusedError)
    (tmp_path / "folder.sqlite").mkdir()
    with pytest.raises(AccessError):
        connect(tmp_path / "folder.sqlite", readonly=True)
    junk = tmp_path / "junk.sqlite"
    junk.write_bytes(b"definitely not a sqlite database " * 64)
    with pytest.raises(sqlite3.DatabaseError):  # `doctor` still classifies it as broken
        connect(junk, readonly=True)
    empty = tmp_path / "empty.sqlite"
    empty.write_bytes(b"")
    with closing(connect(empty, readonly=True)) as conn:
        assert access_of(conn) == LIVE
    assert empty.read_bytes() == b"" and not (tmp_path / "missing").exists()


def test_a_locked_file_is_a_retryable_busy_error(tmp_path: Path) -> None:
    path = _db(tmp_path / "projection.sqlite", wal=False)
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(BoardBusyError):
            open_readonly(path, timeout=0.05)
        writer.execute("ROLLBACK")


@posix_user
def test_a_writable_open_never_unseals_a_sealed_directory(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "state" / "blackboard.sqlite", wal=True)
    with _sealed(root):
        before = _tree(root)
        with pytest.raises(AccessError) as err:
            connect(path)
        assert err.value.details["reason"] == "sealed_directory"
        with pytest.raises(AccessError):
            open_board(path)
        assert _tree(root) == before  # no chmod, no -wal/-shm, no migration


# -- long-lived holders -------------------------------------------------------------------
@posix_user
def test_a_sealed_read_is_current_only_while_nothing_changed(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    path = _db(root / "blackboard.sqlite", wal=True)
    root.chmod(0o500)  # only the directory is sealed: no -wal can ever be created
    try:
        conn = connect(path, readonly=True)
        try:
            assert access_of(conn) == SEALED and is_current(conn)
            root.chmod(0o700)  # writable again: a writer could start any moment
            assert not is_current(conn)
            root.chmod(0o500)  # sealed again and nothing changed meanwhile
            assert is_current(conn)
            data = bytearray(path.read_bytes())
            before = path.stat()
            data[-1] ^= 0xFF  # same size, same modification time, other content
            path.write_bytes(bytes(data))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = path.stat()
            assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
            assert not is_current(conn)  # the change time still tells
        finally:
            conn.close()
        conn = connect(path, readonly=True)
        try:
            root.chmod(0o700)
            Path(f"{path}-journal").write_bytes(JOURNAL_MAGIC + bytes(504))
            root.chmod(0o500)
            assert not is_current(conn)
            with pytest.raises(ReadRefusedError):  # reopening re-classifies and refuses
                connect(path, readonly=True)
            root.chmod(0o700)
            Path(f"{path}-journal").unlink()
            replacement = _db(tmp_path / "other" / "blackboard.sqlite", wal=True, rows=7)
            os.replace(replacement, path)
            root.chmod(0o500)
            assert not is_current(conn)
            with closing(connect(path, readonly=True)) as fresh:
                assert access_of(fresh) == SEALED and _count(fresh) == 7
        finally:
            conn.close()
    finally:
        root.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason="replacing a file that is open")
def test_a_live_read_is_current_until_its_path_names_another_file(tmp_path: Path) -> None:
    path = _db(tmp_path / "projection.sqlite", wal=False)
    conn = connect(path, readonly=True)
    try:
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("INSERT INTO t VALUES (100)")
            writer.commit()
        assert is_current(conn) and _count(conn) == 4  # a live read follows commits itself
        replacement = _db(tmp_path / "other" / "projection.sqlite", wal=False, rows=7)
        os.replace(replacement, path)
        assert not is_current(conn)
        path.unlink()
        assert not is_current(conn)
    finally:
        conn.close()
    with closing(sqlite3.connect(":memory:")) as plain:
        assert is_current(plain) and access_of(plain) is None
