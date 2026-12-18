"""Shared helpers for snapshotters: hashing, ids, timestamps, and atomic placement."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.errors import AccessError, InvariantError

MANIFEST_NAME = "manifest.json"
FILES_DIR = "files"
CHUNK = 1 << 20
# Snapshots hold raw transcripts and session tables (auth sessions, credentials), so
# nothing below a snapshot root may ever carry group/other permission bits.
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
_GROUP_OTHER = stat.S_IRWXG | stat.S_IRWXO
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Local Linux filesystems whose ``st_ctime`` is the POSIX status-change time: every
# write, truncate and ``utime``/``chmod`` advances it and user space cannot set it back.
# Anything else (Windows, where ``st_ctime`` is the creation time; WSL ``/mnt/<drive>``
# 9p/drvfs; network and FUSE mounts; macOS without a cheap filesystem probe) has no
# trusted change time, so a reused file is proven by comparing its bytes instead.
CHANGE_TIME_FILESYSTEMS = frozenset({
    "bcachefs", "btrfs", "ext2", "ext3", "ext4", "f2fs", "jfs", "nilfs2", "overlay",
    "ramfs", "reiserfs", "tmpfs", "xfs", "zfs",
})


class SnapshotIncompleteError(AccessError):
    """Some admitted members of a store could not be enumerated or read.

    The partial copy is discarded (never placed), so a transient read failure can
    never present an incomplete snapshot as the store's complete current state.
    """

    code = "snapshot_incomplete"


class SnapshotDamagedError(InvariantError):
    """An existing content-addressed snapshot no longer holds the bytes it names.

    The directory is left untouched (historical evidence is never overwritten).
    """

    code = "snapshot_damaged"


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def content_matches(path: str | os.PathLike[str], size: int, sha256: str) -> bool:
    """True when the regular file ``path`` holds exactly ``size`` bytes hashing to ``sha256``.

    Linear and bounded: at most ``size + 1`` bytes are read, in ``CHUNK`` pieces, and a
    file that is not regular, has another size, grows or cannot be read never matches.
    """
    if not is_sha256(sha256) or size < 0:
        return False
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size != size:
                return False
            remaining = size
            while remaining > 0:
                chunk = handle.read(min(CHUNK, remaining))
                if not chunk:
                    return False
                digest.update(chunk)
                remaining -= len(chunk)
            if handle.read(1):
                return False
    except OSError:
        return False
    return hmac.compare_digest(digest.hexdigest(), sha256)


@functools.lru_cache(maxsize=256)
def _linux_fs_type(device: int) -> str | None:
    """Filesystem type of ``device`` from ``/proc/self/mountinfo`` (``None``: unknown)."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                left, sep, right = line.partition(" - ")
                fields = left.split()
                if not sep or len(fields) < 3:
                    continue
                major, _, minor = fields[2].partition(":")
                if os.makedev(int(major), int(minor)) == device:
                    return right.split(" ", 1)[0]
    except (OSError, ValueError):
        return None
    return None


def change_time_trusted(device: int) -> bool:
    """Whether ``st_ctime`` on ``device`` proves that a file was not modified since.

    Only Linux filesystems known to keep POSIX change-time semantics qualify; elsewhere
    ``st_ctime`` may be the creation time or a copy of the modification time.
    """
    if not sys.platform.startswith("linux"):
        return False
    return _linux_fs_type(device) in CHANGE_TIME_FILESYSTEMS


def is_safe_rel(rel: Any) -> bool:
    """A normalized relative POSIX member path that cannot leave its snapshot root."""
    if not isinstance(rel, str) or not rel or "\x00" in rel or rel.startswith("/"):
        return False
    if os.name == "nt" and (":" in rel or "\\" in rel):  # drive, stream or separator syntax
        return False
    parts = rel.split("/")
    return all(part not in ("", ".", "..") for part in parts) and (
        PurePosixPath(rel).as_posix() == rel
    )


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def snapshot_id_for(store_id: str, digest: str) -> str:
    """Content-addressed snapshot id: identical bytes for a store reuse one snapshot."""
    return "snap-" + hashlib.sha256(f"{store_id}\0{digest}".encode()).hexdigest()[:20]


def private_dir(path: Path) -> Path:
    """Create (if needed) ``path`` and force it to owner-only ``0o700``."""
    path.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, PRIVATE_DIR_MODE)
    return path


def staging_dir(target_dir: Path) -> Path:
    """A fresh, owner-only staging directory below an owner-only ``target_dir``."""
    private_dir(target_dir)
    path = target_dir / f".partial-{uuid.uuid4().hex}"
    path.mkdir(mode=PRIVATE_DIR_MODE)
    with contextlib.suppress(OSError):
        os.chmod(path, PRIVATE_DIR_MODE)
    return path


def unique_subdir(parent: Path, prefix: str) -> Path:
    """A never-before-used owner-only subdirectory (no stale sidecars can exist in it)."""
    path = parent / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(mode=PRIVATE_DIR_MODE)
    with contextlib.suppress(OSError):
        os.chmod(path, PRIVATE_DIR_MODE)
    return path


def secure_tree(path: Path) -> None:
    """Force ``0o700`` directories / ``0o600`` files (shared hardlinks keep ``0o400``)."""
    targets = [path] if not path.is_dir() or path.is_symlink() else [path, *path.rglob("*")]
    for item in targets:
        try:
            if item.is_symlink():
                continue
            if item.is_dir():
                os.chmod(item, PRIVATE_DIR_MODE)
            else:
                mode = stat.S_IRUSR if item.stat().st_nlink > 1 else PRIVATE_FILE_MODE
                os.chmod(item, mode)
        except OSError:
            continue


def make_read_only(path: Path) -> None:
    """Best-effort owner-only, write-protected freeze of a file or tree.

    Group/other bits are always cleared (raw transcripts and session tables must
    stay private); owner write bits are dropped so frozen bytes are not edited in
    place. Directories keep owner ``r-x`` so the snapshot stays readable.
    """
    targets = [path] if path.is_file() else [*path.rglob("*"), path]
    for item in targets:
        try:
            if item.is_symlink():
                continue
            mode = item.stat().st_mode & ~_GROUP_OTHER & ~stat.S_IWUSR
            os.chmod(item, mode | stat.S_IRUSR | (stat.S_IXUSR if item.is_dir() else 0))
        except OSError:
            continue


def _unlink_shared_windows(path: Path) -> None:
    """Remove just this name from a read-only NTFS file.

    chmod would clear the read-only attribute on *every* snapshot sharing
    the file. FileDispositionInfoEx operates on a specific directory entry.
    Restrict the handle to deletion, without following a reparse point.
    """
    import ctypes
    from ctypes import wintypes as win

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = (win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID,
                       win.DWORD, win.DWORD, win.HANDLE)
    create.restype = win.HANDLE
    set_info = api.SetFileInformationByHandle
    set_info.argtypes = (win.HANDLE, ctypes.c_int, win.LPVOID, win.DWORD)
    set_info.restype = win.BOOL
    close = api.CloseHandle
    close.argtypes, close.restype = (win.HANDLE,), win.BOOL
    delete_access, share_all, open_existing, open_reparse = 0x10000, 7, 3, 0x00200000
    handle = create(str(path), delete_access, share_all, None, open_existing, open_reparse, None)
    if handle == win.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        disposition_ex = 21
        delete, posix_semantics, ignore_readonly = 1, 2, 16
        flags = win.DWORD(delete | posix_semantics | ignore_readonly)
        if not set_info(handle, disposition_ex, ctypes.byref(flags), ctypes.sizeof(flags)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        close(handle)


def remove_tree(path: Path) -> None:
    """Delete a staging/snapshot tree we own, restoring write bits unless hardlink-shared."""
    if path.is_dir() and not path.is_symlink():
        for item in [path, *path.rglob("*")]:
            if item.is_symlink():
                continue
            try:
                if item.is_dir():
                    os.chmod(item, 0o700)
                elif item.stat().st_nlink <= 1:
                    os.chmod(item, 0o600)
                elif os.name == "nt":
                    _unlink_shared_windows(item)
            except OSError:
                continue
        shutil.rmtree(path, ignore_errors=True)
    else:
        if not path.is_symlink() and path.is_file():
            if path.stat().st_nlink <= 1:
                os.chmod(path, 0o600)
            elif os.name == "nt":
                _unlink_shared_windows(path)
                return
        path.unlink(missing_ok=True)


def place(staged: Path, final: Path) -> bool:
    """Atomically move ``staged`` to ``final``; returns False when ``final`` already existed.

    ``staged`` is forced owner-only (``0o700``/``0o600``) *before* it becomes visible
    under its final name; a pre-existing ``final`` is re-hardened (older snapshots may
    have been written with a permissive umask).
    """
    if final.exists():
        remove_tree(staged)
        make_read_only(final)
        return False
    secure_tree(staged)
    try:
        os.replace(staged, final)
    except OSError:
        if final.exists():
            remove_tree(staged)
            make_read_only(final)
            return False
        raise
    return True


def write_manifest(directory: Path, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, indent=1, ensure_ascii=False).encode()
    (directory / MANIFEST_NAME).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_manifest(directory: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(directory) / MANIFEST_NAME
    with path.open("rb") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"snapshot manifest is not an object: {path}")
    return loaded


__all__ = [
    "CHANGE_TIME_FILESYSTEMS",
    "CHUNK",
    "FILES_DIR",
    "MANIFEST_NAME",
    "PRIVATE_DIR_MODE",
    "PRIVATE_FILE_MODE",
    "SnapshotDamagedError",
    "SnapshotIncompleteError",
    "canonical_bytes",
    "change_time_trusted",
    "content_matches",
    "is_safe_rel",
    "is_sha256",
    "make_read_only",
    "place",
    "private_dir",
    "read_manifest",
    "remove_tree",
    "secure_tree",
    "sha256_file",
    "snapshot_id_for",
    "staging_dir",
    "unique_subdir",
    "utc_now_iso",
    "write_manifest",
]
