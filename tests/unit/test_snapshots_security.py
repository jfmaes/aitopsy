"""Snapshot hardening: owner-only permissions, fresh WAL co-copy staging, frozen-only
lock-free reads, bounded JSONL lines, unified roots and member exclusions."""

from __future__ import annotations

import os
import sqlite3
import stat
import zipfile
from pathlib import Path

import pytest

from aitopsy.discovery import override_roots, scan
from aitopsy.discovery.roots import home_roots, path_filter
from aitopsy.domain.source import DiscoveryRoots
from aitopsy.errors import AccessError
from aitopsy.snapshot import backup_sqlite, freeze_path, frozen_files, unpack_archive
from aitopsy.snapshot import sqlite_backup as sb
from aitopsy.sources._util import iter_jsonl, oversized_marker
from aitopsy.sources.claude_code import ClaudeCodeAdapter

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


def _modes(root: Path) -> list[int]:
    items = [root, *root.rglob("*")] if root.is_dir() else [root]
    return [stat.S_IMODE(p.stat().st_mode) for p in items]


def _wal_db(path: Path, rows: int) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, body TEXT)")
    conn.executemany("INSERT INTO turns (body) VALUES (?)", [(f"r{i}",) for i in range(rows)])
    conn.commit()
    return conn


@posix_only
def test_snapshots_never_carry_group_or_other_bits(tmp_path: Path) -> None:
    old = os.umask(0o022)  # a permissive umask must not leak into snapshots
    try:
        db = tmp_path / "store.sqlite"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE auth_sessions (token TEXT)")
        snap = backup_sqlite(db, tmp_path / "snaps", store_id="s")
        tree = tmp_path / "tree"
        (tree / "p").mkdir(parents=True)
        (tree / "p" / "a.jsonl").write_text('{"x": 1}\n')
        frozen = freeze_path(tree, tmp_path / "snaps", store_id="t")
        archive = tmp_path / "export.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("dir/conversations.json", "[]")
        unpacked = unpack_archive(archive, tmp_path / "snaps", store_id="z")
    finally:
        os.umask(old)
    for path in (Path(snap.path), Path(frozen.path), Path(unpacked.path), tmp_path / "snaps"):
        assert all(mode & 0o077 == 0 for mode in _modes(path)), path
    assert stat.S_IMODE(Path(snap.path).stat().st_mode) & 0o222 == 0  # still write-protected
    assert not [p for p in (tmp_path / "snaps").iterdir() if p.name.startswith(".partial-")]


def test_wal_cocopy_uses_fresh_staging_per_attempt(tmp_path: Path) -> None:
    first_dir, second_dir = tmp_path / "one", tmp_path / "two"
    first_dir.mkdir()
    second_dir.mkdir()
    writer = _wal_db(first_dir / "same.sqlite", 5)  # committed rows live only in the WAL
    with sqlite3.connect(second_dir / "same.sqlite") as other:
        other.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, body TEXT)")
        other.execute("INSERT INTO turns (body) VALUES ('only')")
    staging = tmp_path / "staging"
    staging.mkdir()
    try:
        sb._wal_cocopy(first_dir / "same.sqlite", tmp_path / "a.sqlite", staging)
        sb._wal_cocopy(second_dir / "same.sqlite", tmp_path / "b.sqlite", staging)
    finally:
        writer.close()
    with sqlite3.connect(tmp_path / "a.sqlite") as a, sqlite3.connect(tmp_path / "b.sqlite") as b:
        assert a.execute("SELECT count(*) FROM turns").fetchone()[0] == 5
        assert b.execute("SELECT body FROM turns").fetchall() == [("only",)]  # no stale WAL


def test_lock_free_reads_require_verified_frozen_store(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "x.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (v)")
    assert sb.verified_frozen(db)
    (tmp_path / "x.sqlite-journal").write_bytes(b"\0" * 512)  # hot rollback journal
    assert not sb.verified_frozen(db)
    with pytest.raises(AccessError):
        sb._immutable_read(db, tmp_path / "out.sqlite", frozen=True)
    (tmp_path / "x.sqlite-journal").unlink()
    real = sb._backup_from

    def racing(src: sqlite3.Connection, partial: Path) -> None:
        real(src, partial)
        with open(db, "ab") as handle:  # a writer touched the store mid-read
            handle.write(b"\0" * 4096)

    monkeypatch.setattr(sb, "_backup_from", racing)
    with pytest.raises(sqlite3.OperationalError, match="busy"):
        sb._lock_free_read(db, tmp_path / "out2.sqlite", frozen=False)
    sb._lock_free_read(db, tmp_path / "out3.sqlite", frozen=True)  # explicit frozen flag


def test_iter_jsonl_bounds_line_size(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    huge = b'{"text": "' + b"x" * 5000 + b'"}\n'
    path.write_bytes(b'{"a": 1}\n' + huge + b'{"b": 2}\n')
    rows = list(iter_jsonl(path, max_line_bytes=1024))
    assert [r[0] for r in rows] == [1, 2, 3]
    assert rows[0][4] == {"a": 1} and rows[2][4] == {"b": 2}
    _line, start, end, raw, obj = rows[1]
    assert obj is None and raw == oversized_marker(len(huge)) and end - start == len(huge)
    assert rows[2][1] == end  # byte offsets stay exact after the skipped line


def test_extra_roots_expand_like_profile_roots(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    session = second / ".claude" / "projects" / "-work-x" / "s1.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text('{"type": "user", "message": {"role": "user", "content": "hi"}}\n')
    first.mkdir()
    probe_style = DiscoveryRoots(home=str(first), extra_roots=(str(second),))
    ingest_style = DiscoveryRoots(home=str(first), roots=(str(second),))
    for roots in (probe_style, ingest_style, override_roots(None, [first, second])):
        assert str(second) in home_roots(roots)
        found = scan(roots, [ClaudeCodeAdapter()]).candidates
        assert any(c.path.endswith("projects") for c in found)
    with pytest.raises(ValueError):
        override_roots(None, [])


def test_excluded_member_folders_are_never_frozen(tmp_path: Path) -> None:
    projects = tmp_path / ".claude" / "projects"
    for name in ("-work-keep", "excluded-client"):
        (projects / name).mkdir(parents=True)
        (projects / name / "s.jsonl").write_text(
            '{"type": "user", "sessionId": "s", "message": {"role": "user", "content": "x"}}\n'
        )
    roots = override_roots(None, [tmp_path], exclusions=[str(projects / "excluded-client")])
    assert path_filter(roots).excludes(projects / "excluded-client" / "s.jsonl")
    adapter = ClaudeCodeAdapter()
    (cand,) = [c for c in scan(roots, [adapter]).candidates if c.path.endswith("projects")]
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
    rels = [rel for rel, _p in frozen_files(snap)]
    assert rels == ["-work-keep/s.jsonl"]
    assert [r.native_id for r in adapter.manifest(snap).chats] == ["s"]
