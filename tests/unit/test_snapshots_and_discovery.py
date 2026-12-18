"""WAL-safe SQLite snapshots, JSONL freezing, hostile archives, roots, and scanning."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest

from aitopsy.config import SourcesConfig
from aitopsy.discovery import (
    PathFilter,
    bounded_walk,
    detect_platform_key,
    discover_windows_home,
    expand_matrix,
    resolve_roots,
    scan,
    windows_path_to_wsl,
)
from aitopsy.domain.source import DiscoveryRoots, SnapshotMethod, StoreStatus
from aitopsy.errors import AccessError, PolicyBlockedError, UsageError
from aitopsy.snapshot import (
    UnpackLimits,
    backup_sqlite,
    freeze_path,
    frozen_files,
    sqlite_backup,
    unpack_archive,
)
from aitopsy.sources.claude_code import ClaudeCodeAdapter


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _wal_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")  # keep committed rows in -wal only
    conn.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
    conn.commit()
    return conn


# -- SQLite --------------------------------------------------------------------------
def test_sqlite_backup_captures_wal_only_rows(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite"
    writer = _wal_db(db)
    writer.executemany("INSERT INTO turns (body) VALUES (?)", [(f"t{i}",) for i in range(300)])
    writer.commit()
    assert (tmp_path / "live.sqlite-wal").stat().st_size > 0
    snap = backup_sqlite(db, tmp_path / "snaps", store_id="st")
    assert snap.method is SnapshotMethod.SQLITE_BACKUP
    assert snap.quick_check_ok is True
    assert snap.watermark["tables"]["turns"] == {"rows": 300, "max_rowid": 300}
    assert snap.watermark["strategy"] == "readonly_backup"
    assert snap.digest == hashlib.sha256(Path(snap.path).read_bytes()).hexdigest()
    with sqlite3.connect(snap.path) as copy:
        assert copy.execute("SELECT count(*) FROM turns").fetchone()[0] == 300
        assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert not Path(snap.path + "-wal").exists()
    writer.close()


def test_sqlite_backup_during_concurrent_writer(tmp_path: Path) -> None:
    db = tmp_path / "busy.sqlite"
    writer = _wal_db(db)
    stop = threading.Event()
    committed = [0]

    def write() -> None:
        while not stop.is_set():
            writer.execute("INSERT INTO turns (body) VALUES (?)", ("x" * 200,))
            writer.commit()
            committed[0] += 1

    thread = threading.Thread(target=write)
    thread.start()
    try:
        while committed[0] < 200:
            time.sleep(0.005)
        before = committed[0]
        snap = backup_sqlite(db, tmp_path / "snaps", store_id="busy")
        after = committed[0]
    finally:
        stop.set()
        thread.join()
        writer.close()
    assert snap.quick_check_ok is True
    with sqlite3.connect(snap.path) as copy:
        rows = copy.execute("SELECT count(*), min(id), max(id) FROM turns").fetchone()
    assert before <= rows[0] <= after + 1
    assert rows[1] == 1 and rows[2] == rows[0]  # contiguous committed prefix, no torn rows


def test_sqlite_backup_falls_back_to_wal_cocopy(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "ro.sqlite"
    writer = _wal_db(db)
    writer.executemany("INSERT INTO turns (body) VALUES (?)", [("a",), ("b",)])
    writer.commit()

    def refuse(*_args: object) -> None:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(sqlite_backup, "_readonly_backup", refuse)
    snap = backup_sqlite(db, tmp_path / "snaps", store_id="ro")
    assert snap.watermark["strategy"] == "wal_cocopy"
    assert snap.watermark["tables"]["turns"]["rows"] == 2
    writer.close()


def test_sqlite_backup_never_uses_immutable_with_live_wal(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "locked.sqlite"
    writer = _wal_db(db)
    writer.execute("INSERT INTO turns (body) VALUES ('x')")
    writer.commit()

    def refuse(*_args: object) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite_backup, "_readonly_backup", refuse)
    monkeypatch.setattr(sqlite_backup, "_wal_cocopy", refuse)
    with pytest.raises(AccessError) as info:
        backup_sqlite(db, tmp_path / "snaps", store_id="locked", retries=1)
    assert info.value.details["status"] == "LOCKED"
    assert info.value.exit_code == 3
    writer.close()


def test_sqlite_backup_rejects_missing_and_garbage(tmp_path: Path) -> None:
    with pytest.raises(UsageError):
        backup_sqlite(tmp_path / "nope.sqlite", tmp_path / "snaps", store_id="x")
    junk = tmp_path / "junk.sqlite"
    junk.write_bytes(b"not a database" * 100)
    with pytest.raises(AccessError):
        backup_sqlite(junk, tmp_path / "snaps", store_id="x", retries=1)


# -- JSONL freeze ----------------------------------------------------------------------
def test_jsonl_freeze_cuts_partial_tail_and_is_immutable(tmp_path: Path) -> None:
    live = tmp_path / "session.jsonl"
    live.write_bytes(b'{"n":1}\n{"n":2}\n{"n":')
    snap = freeze_path(live, tmp_path / "snaps", store_id="s")
    ((rel, frozen),) = frozen_files(snap)
    assert rel == "session.jsonl"
    assert frozen.read_bytes() == b'{"n":1}\n{"n":2}\n'
    assert snap.watermark["lines"] == 2 and snap.watermark["partial_tail_bytes"] == 5
    with live.open("ab") as handle:
        handle.write(b'3}\n{"n":4}\n')
    assert frozen.read_bytes() == b'{"n":1}\n{"n":2}\n'
    again = freeze_path(live, tmp_path / "snaps", store_id="s")
    assert again.snapshot_id != snap.snapshot_id
    assert again.watermark["lines"] == 4


def test_jsonl_freeze_mid_growth_only_complete_lines(tmp_path: Path) -> None:
    live = tmp_path / "grow.jsonl"
    live.write_bytes(b"")
    stop = threading.Event()

    def append() -> None:
        n = 0
        while not stop.is_set():
            with live.open("ab") as handle:
                line = json.dumps({"n": n, "pad": "y" * 300}).encode() + b"\n"
                handle.write(line[:150])
                handle.flush()
                handle.write(line[150:])
            n += 1

    thread = threading.Thread(target=append)
    thread.start()
    try:
        time.sleep(0.05)
        snap = freeze_path(live, tmp_path / "snaps", store_id="g")
    finally:
        stop.set()
        thread.join()
    ((_rel, frozen),) = frozen_files(snap)
    lines = frozen.read_bytes().splitlines()
    assert lines and all(json.loads(line)["n"] == i for i, line in enumerate(lines))
    manifest = json.loads((Path(snap.path) / "manifest.json").read_text())
    assert manifest["files"][0]["sha256"] == hashlib.sha256(frozen.read_bytes()).hexdigest()


@pytest.mark.usefixtures("require_symlinks")
def test_freeze_directory_skips_symlinks_and_filters(tmp_path: Path) -> None:
    src = tmp_path / "store"
    (src / "a").mkdir(parents=True)
    (src / "a" / "x.jsonl").write_text('{"k":1}\n')
    (src / "a" / "big.vscdb").write_bytes(b"\0" * 64)
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"secret":1}\n')
    (src / "a" / "link.jsonl").symlink_to(outside)
    snap = freeze_path(src, tmp_path / "snaps", store_id="d", patterns=("*.jsonl",))
    assert [rel for rel, _p in frozen_files(snap)] == ["a/x.jsonl"]


# -- archives ----------------------------------------------------------------------------
def _zip(path: Path, members: dict[str, bytes], symlink: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "/etc/passwd")
    return path


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("../evil", "path_traversal"),
        ("dir/../../evil", "path_traversal"),
        ("/abs/evil", "absolute_path"),
        ("C:\\evil", "absolute_path"),
        ("..\\evil", "path_traversal"),
    ],
)
def test_zip_slip_rejected(tmp_path: Path, name: str, reason: str) -> None:
    archive = _zip(tmp_path / "x.zip", {"ok.json": b"{}", name: b"pwn"})
    with pytest.raises(PolicyBlockedError) as info:
        unpack_archive(archive, tmp_path / "snaps", store_id="z")
    assert info.value.details["reason"] == reason
    assert info.value.exit_code == 6
    assert not (tmp_path / "evil").exists()
    assert not [p for p in (tmp_path / "snaps").rglob("*") if p.is_file()]


def test_zip_symlink_member_rejected(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "s.zip", {"a.json": b"{}"}, symlink="link")
    with pytest.raises(PolicyBlockedError) as info:
        unpack_archive(archive, tmp_path / "snaps", store_id="z")
    assert info.value.details["reason"] == "symlink_member"


def test_zip_bomb_rejected(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "bomb.zip", {"zeros.json": b"\0" * (4 * 1024 * 1024)})
    limits = UnpackLimits(max_ratio=50.0, ratio_floor_bytes=64 * 1024)
    with pytest.raises(PolicyBlockedError) as info:
        unpack_archive(archive, tmp_path / "snaps", store_id="z", limits=limits)
    assert info.value.details["reason"] == "compression_ratio"
    small = UnpackLimits(max_total_bytes=1024)
    archive2 = _zip(tmp_path / "big.zip", {"a.json": b"x" * 4096})
    with pytest.raises(PolicyBlockedError):
        unpack_archive(archive2, tmp_path / "snaps", store_id="z", limits=small)


def test_tar_traversal_and_symlink_rejected(tmp_path: Path) -> None:
    for kind, name in (("file", "../evil"), ("sym", "link")):
        path = tmp_path / f"{kind}.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            info = tarfile.TarInfo(name)
            if kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = "../../outside"
                tf.addfile(info)
            else:
                info.size = 3
                tf.addfile(info, io.BytesIO(b"pwn"))
        with pytest.raises(PolicyBlockedError):
            unpack_archive(path, tmp_path / "snaps", store_id="t")
    assert not (tmp_path / "evil").exists()


def test_valid_export_unpacks_idempotently(tmp_path: Path) -> None:
    archive = _zip(
        tmp_path / "export.zip", {"conversations.json": b"[]", "chat.html": b"<html></html>"}
    )
    snap = unpack_archive(archive, tmp_path / "snaps", store_id="e")
    assert snap.method is SnapshotMethod.ARCHIVE_MEMBER
    assert snap.watermark["provider"] == "chatgpt"
    assert sorted(rel for rel, _p in frozen_files(snap)) == ["chat.html", "conversations.json"]
    again = unpack_archive(archive, tmp_path / "snaps", store_id="e")
    assert again.snapshot_id == snap.snapshot_id and again.path == snap.path
    with pytest.raises(UsageError):
        unpack_archive(tmp_path / "missing.zip", tmp_path / "snaps", store_id="e")


# -- roots ---------------------------------------------------------------------------------
def test_default_discovery_stays_in_the_test_profile(tmp_path_factory: pytest.TempPathFactory):
    base = tmp_path_factory.getbasetemp()
    roots = resolve_roots()
    assert Path.home().is_relative_to(base)
    assert Path(roots.home).is_relative_to(base)
    if roots.windows_home is not None:
        assert Path(roots.windows_home).is_relative_to(base)


def test_platform_and_windows_home_discovery(tmp_path: Path) -> None:
    mnt = tmp_path / "mnt"
    for name in ("Public", "Default", "someuser"):
        (mnt / "c" / "Users" / name).mkdir(parents=True)
    assert detect_platform_key(platform="linux", env={"WSL_DISTRO_NAME": "X"}) == "wsl"
    assert detect_platform_key(platform="linux", env={}, proc_version="Linux generic") == "linux"
    assert detect_platform_key(platform="win32") == "win32"
    assert detect_platform_key(platform="darwin") == "darwin"
    expected = str(mnt / "c" / "Users" / "someuser")
    assert discover_windows_home({"USER": "SomeUser"}, mnt_base=mnt) == expected
    assert discover_windows_home({}, mnt_base=mnt) == expected  # the only real profile
    profile = {"USERPROFILE": "C:\\Users\\someuser"}
    assert discover_windows_home(profile, mnt_base=mnt) == expected
    assert windows_path_to_wsl("D:\\data\\x", "/mnt") == "/mnt/d/data/x"
    assert windows_path_to_wsl("relative\\x") is None
    (mnt / "c" / "Users" / "other").mkdir()
    assert discover_windows_home({"USER": "nobody"}, mnt_base=mnt) is None


def test_resolve_roots_and_filters(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cfg = SourcesConfig(
        roots=[str(tmp_path / "work")], exclude=["*/secret/*"], inbox_dir=str(tmp_path / "inbox")
    )
    roots = resolve_roots(
        cfg,
        extra_roots=[str(tmp_path / "drop")],
        include=[str(home)],
        env={"HOME": str(home)},
        platform="linux",
        proc_version="Linux",
    )
    assert roots.home == str(home) and roots.windows_home is None
    assert roots.extra_roots == (str(tmp_path / "drop"), str(tmp_path / "inbox"))
    filt = PathFilter(exclude=("*/secret/*", str(home / "skip")), include=())
    assert filt.allows(home / "ok" / "a.jsonl")
    assert not filt.allows(home / "secret" / "a.jsonl")
    assert not filt.allows(home / "skip" / "deep" / "x")
    assert not PathFilter(include=(str(home / "only"),)).allows(home / "else")


def test_expand_matrix_and_bounded_walk(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".claude" / "projects" / "p").mkdir(parents=True)
    (home / ".codex").mkdir()
    (home / ".codex" / "state_5.sqlite").write_bytes(b"")
    roots = DiscoveryRoots(home=str(home))
    assert expand_matrix("claude_code", roots) == [home / ".claude" / "projects"]
    assert expand_matrix("codex", roots) == [home / ".codex" / "state_5.sqlite"]
    deep = home / "a" / "b" / "c" / "d" / "e"
    deep.mkdir(parents=True)
    (deep / "x.md").write_text("x")
    (home / "a" / "y.md").write_text("y")
    found = list(bounded_walk(home / "a", max_depth=2, match=lambda p: p.suffix == ".md"))
    assert found == [home / "a" / "y.md"]


def test_scan_classifies_and_respects_exclusions(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "proj"
    proj.mkdir(parents=True)
    (proj / "s1.jsonl").write_text(json.dumps({"type": "user", "sessionId": "s1"}) + "\n")
    (home / ".claude" / "history.jsonl").write_text("")
    before = _tree_digest(home)
    report = scan(DiscoveryRoots(home=str(home)), [ClaudeCodeAdapter()])
    statuses = {Path(c.path).name: c.status for c in report.candidates}
    assert statuses == {"projects": StoreStatus.READY, "history.jsonl": StoreStatus.EMPTY}
    ready = report.by_status(StoreStatus.READY)[0]
    assert ready.match is not None and ready.match.schema_version == "jsonl-v1"
    excluded = scan(
        DiscoveryRoots(home=str(home), exclude=("*/history.jsonl",)), [ClaudeCodeAdapter()]
    )
    assert [Path(c.path).name for c in excluded.candidates] == ["projects"]
    assert excluded.excluded and excluded.to_dict()["candidates"][0]["status"] == "READY"
    (proj / "s1.jsonl").write_text(json.dumps({"alien": 1}) + "\n")
    odd = scan(DiscoveryRoots(home=str(home)), [ClaudeCodeAdapter()])
    assert odd.by_status(StoreStatus.DETECTED_UNSUPPORTED)
    assert _tree_digest(home) != before  # we changed it ourselves above
    unchanged = _tree_digest(home)
    scan(DiscoveryRoots(home=str(home)), [ClaudeCodeAdapter()])
    assert _tree_digest(home) == unchanged


def test_scan_isolates_failing_adapter(tmp_path: Path) -> None:
    class Broken(ClaudeCodeAdapter):
        def discover(self, roots):  # type: ignore[override]
            raise OSError("boom")

    report = scan(DiscoveryRoots(home=str(tmp_path)), [Broken()])
    assert report.candidates == () and report.issues[0].code == "discover_failed"


def test_readonly_paths_never_create_sqlite_sidecars(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    db = src / "closed.sqlite"
    writer = _wal_db(db)
    writer.execute("INSERT INTO turns (body) VALUES ('kept')")
    writer.commit()
    writer.close()  # last close checkpoints and removes -wal/-shm
    assert sorted(p.name for p in src.iterdir()) == ["closed.sqlite"]
    snap = backup_sqlite(db, tmp_path / "snaps", store_id="c")
    assert snap.watermark["tables"]["turns"]["rows"] == 1
    conn = sqlite_backup.open_readonly(db, stale_ok=True)
    conn.close()
    assert sorted(p.name for p in src.iterdir()) == ["closed.sqlite"]
