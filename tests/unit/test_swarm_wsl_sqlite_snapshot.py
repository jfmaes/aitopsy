"""Synthetic unit tests for WSL/cross-OS SQLite WAL snapshots and cached freeze issues."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from aitopsy.errors import AccessError
from aitopsy.snapshot import sqlite_backup as sb
from aitopsy.transcripts_cache import (
    MemberEntry,
    StoreEntry,
    TranscriptCache,
    cache_file,
    read_export_status,
)


def _wal_db(path: Path, rows: int = 2) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA wal_autocheckpoint = 0")
    conn.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT)")
    if rows:
        conn.executemany("INSERT INTO turns (body) VALUES (?)", [(f"turn-{i}",) for i in range(rows)])
        conn.commit()
    return conn


def _status_payload(
    *,
    complete: bool = False,
    open_frozen: bool = True,
    issues: list[Any] | None = None,
    incomplete: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "detail": "prose",
        "time_zone": "UTC",
        "complete": complete,
        "open_frozen": open_frozen,
        "unreadable": 0,
        "hidden": {},
        "not_written": {},
        "conversations": {"open": 0, "hidden": 0},
        "recovered_codex_gaps": 0,
        "pending_codex_gaps": 0,
        "resolved_history_workspaces": 0,
        "open_unknown_workspaces": {},
        "issues": [] if issues is None else issues,
        "incomplete": {} if incomplete is None else incomplete,
    }


def _run_cli(tmp_path: Path, *args: str) -> dict[str, Any]:
    state = tmp_path / "state"
    config = tmp_path / "config.toml"
    out = tmp_path / "mirror"
    if not config.exists():
        config.write_text(f'[transcripts]\nout = {json.dumps(str(out))}\n', encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "aitopsy", *args,
         *(("--out", str(out)) if args and args[0] == "status" else ()),
         "--state-dir", str(state), "--config", str(config), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout)["data"]


# -- Root Cause A: transient locked/busy must fall through to wal_cocopy ----------------
@pytest.mark.parametrize("msg", ["database is locked", "database is busy"])
def test_readonly_locked_or_busy_falls_through_to_wal_cocopy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, msg: str
) -> None:
    db = tmp_path / "store.sqlite"
    writer = _wal_db(db, rows=3)
    cocopy_calls = 0
    real_cocopy = sb._wal_cocopy

    def fail_ro(*_args: object) -> None:
        raise sqlite3.OperationalError(msg)

    def spy_cocopy(*args: Any, **kwargs: Any) -> Any:
        nonlocal cocopy_calls
        cocopy_calls += 1
        return real_cocopy(*args, **kwargs)

    monkeypatch.setattr(sb, "_readonly_backup", fail_ro)
    monkeypatch.setattr(sb, "_wal_cocopy", spy_cocopy)
    try:
        snap = sb.backup_sqlite(db, tmp_path / "snaps", store_id="t3", retries=2)
    finally:
        writer.close()
    assert cocopy_calls == 1
    assert snap.watermark["strategy"] == "wal_cocopy"
    assert snap.watermark["tables"]["turns"]["rows"] == 3


# -- Root Cause A (cross-OS mounts): skip readonly_backup on WAL-unsafe fstypes --------
@pytest.mark.parametrize("fstype", ["9p", "drvfs", "cifs", "nfs", "fuse.sshfs"])
def test_wal_unsafe_mount_skips_readonly_backup_with_live_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fstype: str
) -> None:
    db_dir = tmp_path / f"mount_{fstype.replace('.', '_')}"
    db_dir.mkdir()
    db = db_dir / "state.sqlite"
    writer = _wal_db(db, rows=4)
    mounts = tmp_path / "mounts"
    mounts.write_text(f"remote {db_dir.resolve().as_posix()} {fstype} rw,noatime 0 0\n")
    monkeypatch.setattr(sb, "_MOUNTS_FILE", mounts)
    monkeypatch.setattr(
        sb, "_readonly_backup",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not mmap -shm on WAL-unsafe fs")),
    )
    try:
        snap = sb.backup_sqlite(db, tmp_path / "snaps", store_id="remote", retries=1)
    finally:
        writer.close()
    assert snap.watermark["strategy"] == "wal_cocopy"
    assert snap.watermark["tables"]["turns"]["rows"] == 4


def test_wal_unsafe_mount_uses_immutable_read_when_verified_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "frozen_9p"
    db_dir.mkdir()
    db = db_dir / "frozen.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("INSERT INTO turns (body) VALUES ('ok')")
        conn.commit()
    assert sb.verified_frozen(db)
    mounts = tmp_path / "mounts"
    mounts.write_text(f"drvfs {db_dir.resolve().as_posix()} 9p rw 0 0\n")
    monkeypatch.setattr(sb, "_MOUNTS_FILE", mounts)
    monkeypatch.setattr(
        sb, "_readonly_backup",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not open mode=ro on 9p")),
    )
    snap = sb.backup_sqlite(db, tmp_path / "snaps", store_id="frozen", retries=1)
    assert snap.watermark["strategy"] == "immutable_read"
    assert snap.watermark["tables"]["turns"]["rows"] == 1


def test_mount_fstype_helper_selects_longest_mount_and_respects_ext4(tmp_path: Path) -> None:
    base = tmp_path / "mnt"
    nested = base / "sub"
    nested.mkdir(parents=True)
    mounts = tmp_path / "mounts"
    mounts.write_text(
        "/dev/root / ext4 rw 0 0\n"
        f"drvfs {base.resolve().as_posix()} 9p rw 0 0\n"
        f"/dev/loop0 {nested.resolve().as_posix()} ext4 rw 0 0\n"
    )
    assert sb._mount_fstype(base / "a.sqlite", mounts) == "9p"
    assert sb._is_wal_unsafe(base / "a.sqlite", mounts) is True
    assert sb._mount_fstype(nested / "b.sqlite", mounts) == "ext4"
    assert sb._is_wal_unsafe(nested / "b.sqlite", mounts) is False
    assert sb._is_wal_unsafe(Path("/mnt/c/example/state.sqlite"), mounts) is True


# -- Root Cause B: append-only WAL tolerance in _wal_cocopy -----------------------------
def test_wal_cocopy_accepts_append_only_wal_growth_and_verifies_quick_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "stream.sqlite"
    writer = _wal_db(db, rows=2)
    real_copyfile = shutil.copyfile
    db_copies = 0
    finalize_calls: list[bool] = []
    real_finalize = sb._finalize

    def appending_copyfile(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal db_copies
        res = real_copyfile(src, dst, *args, **kwargs)
        if Path(src) == db:
            db_copies += 1
            # Every copy attempt observes a newly committed frame appended to -wal.
            writer.execute("INSERT INTO turns (body) VALUES (?)", (f"live-{db_copies}",))
            writer.commit()
        return res

    def spy_finalize(partial: Path, verify: bool) -> tuple[bool | None, dict[str, Any]]:
        finalize_calls.append(verify)
        return real_finalize(partial, verify)

    monkeypatch.setattr(shutil, "copyfile", appending_copyfile)
    monkeypatch.setattr(sb, "_finalize", spy_finalize)
    monkeypatch.setattr(sb, "_readonly_backup", lambda *_a: (_ for _ in ()).throw(
        sqlite3.OperationalError("database is locked")
    ))
    try:
        # Even with verify_quick_check=False on the caller, append-only co-copy must verify.
        snap = sb.backup_sqlite(
            db, tmp_path / "snaps", store_id="stream", verify_quick_check=False, retries=1
        )
    finally:
        writer.close()

    assert db_copies >= 3  # exact stability attempted first before accepting append-only
    assert True in finalize_calls
    assert snap.watermark["strategy"] == "wal_cocopy"
    assert snap.watermark["tables"]["turns"]["rows"] >= 2


def test_wal_cocopy_retries_when_append_only_quick_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "retry_qc.sqlite"
    writer = _wal_db(db, rows=2)
    real_copyfile = shutil.copyfile
    real_finalize = sb._finalize
    qc_calls = 0

    def appending_copyfile(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        res = real_copyfile(src, dst, *args, **kwargs)
        if Path(src) == db:
            writer.execute("INSERT INTO turns (body) VALUES ('append')")
            writer.commit()
        return res

    def flaky_finalize(partial: Path, verify: bool) -> tuple[bool | None, dict[str, Any]]:
        nonlocal qc_calls
        if verify:
            qc_calls += 1
            if qc_calls == 1:
                return False, {}
        return real_finalize(partial, verify)

    monkeypatch.setattr(shutil, "copyfile", appending_copyfile)
    monkeypatch.setattr(sb, "_finalize", flaky_finalize)
    staging = tmp_path / "staging"
    staging.mkdir()
    try:
        sb._wal_cocopy(db, tmp_path / "out.sqlite", staging, attempts=5)
    finally:
        writer.close()
    assert qc_calls >= 2


@pytest.mark.parametrize("tamper", ["db_change", "wal_shrink", "wal_hdr_copy", "wal_hdr_after", "empty_wal"])
def test_wal_cocopy_rejects_non_append_only_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    db = tmp_path / "mutate.sqlite"
    wal = db.with_name(db.name + "-wal")
    writer = _wal_db(db, rows=0 if tamper == "empty_wal" else 2)
    if tamper == "empty_wal":
        wal.write_bytes(b"")
    real_copyfile = shutil.copyfile

    def mutating_copyfile(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        res = real_copyfile(src, dst, *args, **kwargs)
        src_p, dst_p = Path(src), Path(dst)
        if src_p == db:
            if tamper == "db_change":
                with open(db, "ab") as handle:
                    handle.write(b"\0" * 4096)
                writer.execute("INSERT INTO turns (body) VALUES ('grew')")
                writer.commit()
            elif tamper == "wal_shrink":
                raw_wal = wal.read_bytes()
                assert len(raw_wal) > 64
                wal.write_bytes(raw_wal[:-32])
            elif tamper == "empty_wal":
                writer.execute("INSERT INTO turns (body) VALUES ('new')")
                writer.commit()
        elif src_p == wal:
            if tamper == "wal_hdr_copy":
                data = bytearray(dst_p.read_bytes())
                data[16] ^= 0xFF  # flip salt_1 in copied WAL header
                dst_p.write_bytes(data)
            elif tamper == "wal_hdr_after":
                data = bytearray(wal.read_bytes())
                data[16] ^= 0xFF  # flip salt_1 on live WAL right after copy (TOCTOU)
                wal.write_bytes(data)
        return res

    monkeypatch.setattr(shutil, "copyfile", mutating_copyfile)
    staging = tmp_path / "staging"
    staging.mkdir()
    try:
        with pytest.raises(AccessError):
            sb._wal_cocopy(db, tmp_path / "out.sqlite", staging, attempts=4)
    finally:
        writer.close()


# -- Task 2: bounded sanitized freeze issues in TranscriptCache -------------------------
def test_export_status_persists_sanitized_issues_across_save_and_save_sources(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / ".transcripts.devbox.lock").touch()
    cache = cache_file(tmp_path / "state" / "cache", mirror, "devbox")
    store = StoreEntry("s1", "t3_code", "/example/store.sqlite", "sqlite", "whole", None)
    store.members["m1"] = MemberEntry("m1", 10, 1, [], [])
    raw_issues = [
        "t3_code: snapshot failed (AccessError)",
        "codex: store LOCKED",
        "discovery: discovery_truncated",
        "t3_code: snapshot failed (/example/secret/store.sqlite)",
        "/example/never_echo/db.sqlite",
        "C:\\example\\never_echo\\db.sqlite",
        "secret_client: custom free text",
        {"code": "never_echo", "message": "never_echo"},
        "t3_code: snapshot failed (AccessError)",
    ] + [f"codex: {i} unreadable chat(s)" for i in range(1, 25)]
    frozen_res = _status_payload(
        complete=False,
        open_frozen=True,
        issues=raw_issues,
        incomplete={"fingerprint_failed": 1, "never_echo": 3},
    )

    with closing(TranscriptCache(cache)) as writer:
        writer.invalidate()
        writer.save_sources(sources_fp="fp1", stores=[store], batches={}, result=frozen_res)

    status = read_export_status(cache)
    assert status is not None
    issues = status["issues"]
    assert isinstance(issues, list) and len(issues) <= 20
    assert "t3_code: snapshot failed (AccessError)" in issues
    assert "codex: store LOCKED" in issues
    assert "discovery: discovery_truncated" in issues
    assert "t3_code: snapshot failed" in issues
    assert "fingerprint_failed" in issues
    joined = str(issues)
    assert "never_echo" not in joined and "secret_client" not in joined
    assert "/example/" not in joined and "C:\\example\\" not in joined

    for cmd in ("status", "doctor"):
        data = _run_cli(tmp_path, cmd)
        warnings = data["warnings"] if cmd == "status" else [
            c["message"] for c in data["checks"] if c["id"] == "mirror.export"
        ]
        frozen_warn = next(w for w in warnings if "OPEN FROZEN" in w)
        assert "cause unavailable" not in frozen_warn
        assert "snapshot_failed" in frozen_warn

    # save() for a complete run clears open_frozen issues.
    ok_res = _status_payload(complete=True, open_frozen=False, issues=[])
    with closing(TranscriptCache(cache)) as writer:
        writer.save(meta={"rules_fp": "fp1"}, stores=[store], batches={}, outputs=[], result=ok_res)
    after_ok = read_export_status(cache)
    assert after_ok is not None and not after_ok.get("issues")


def test_read_export_status_sanitizes_legacy_unbounded_issues(tmp_path: Path) -> None:
    cache = cache_file(tmp_path / "state" / "cache", tmp_path / "mirror", "devbox")
    frozen_res = _status_payload(complete=False, open_frozen=True, issues=[])
    with closing(TranscriptCache(cache)) as writer:
        writer.invalidate()
        writer.record_export_status(frozen_res, [])
    legacy_payload = {
        **frozen_res,
        "issues": [
            "t3_code: snapshot failed (AccessError)",
            "/example/private/path.sqlite",
            "arbitrary secret note",
        ] + [f"codex: {i} unreadable chat(s)" for i in range(1, 30)],
    }
    with closing(sqlite3.connect(cache)) as conn, conn:
        conn.execute(
            "UPDATE meta SET value = ? WHERE key = 'export_status'",
            (json.dumps(legacy_payload),),
        )
    status = read_export_status(cache)
    assert status is not None
    assert len(status["issues"]) <= 20
    assert status["issues"][0] == "t3_code: snapshot failed (AccessError)"
    assert "/example/" not in str(status["issues"])
    assert "arbitrary secret note" not in str(status["issues"])


def test_record_export_status_persists_issues_when_incomplete_without_open_frozen(
    tmp_path: Path,
) -> None:
    cache = cache_file(tmp_path / "state" / "cache", tmp_path / "mirror", "devbox")
    res = _status_payload(
        complete=False,
        open_frozen=False,
        issues=["t3_code: snapshot failed (AccessError)", "/example/never_echo"],
    )
    with closing(TranscriptCache(cache)) as writer:
        writer.invalidate()
        writer.record_export_status(res, [])
    status = read_export_status(cache)
    assert status is not None
    assert status["issues"] == ["t3_code: snapshot failed (AccessError)"]
