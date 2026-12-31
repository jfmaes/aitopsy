"""Freeze append-only ``.jsonl`` / ``.json`` (and other text) stores into immutable bytes.

A live transcript file may grow while it is read. Each file is frozen at the byte
length observed when it was opened; for line-oriented files a trailing partial line
(a writer mid-append) is cut off and reported as ``partial_tail_bytes`` so readers
only ever see complete records. Every frozen file records its byte length, line
count, mtime, change time, inode/device, and SHA-256 in ``manifest.json`` next to a
``files/`` tree, so downstream readers operate on exact, reproducible bytes.

An unchanged file is hard-linked (read-only) from a recent snapshot of the same store
instead of being copied again, but only with proof that the bytes are identical:

* the cached frozen file must still be the very file that was recorded (inode, size and
  modification time; a legacy entry without that record is re-hashed first) and must
  never be the live source itself;
* the source must be proven unchanged since then, either by an unchanged POSIX change
  time on a filesystem whose change time user space cannot restore and that was not
  racily recent when it was frozen, or else by comparing its bytes with the SHA-256.

Size and modification time alone prove nothing, so a same-size in-place edit with a
restored mtime is always detected. A store that cannot be enumerated or read completely
raises :class:`~aitopsy.snapshot._common.SnapshotIncompleteError` instead of freezing
without the unreadable members (downstream would read those as deletions). Symlinks are
never followed out of the source root, excluded subtrees are never entered, non-regular
files are never opened, and the walk is bounded. An existing content-addressed snapshot
is only reused after proving it still holds the bytes it names; otherwise
:class:`~aitopsy.snapshot._common.SnapshotDamagedError` leaves it untouched.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.snapshot._common import (
    CHUNK,
    FILES_DIR,
    MANIFEST_NAME,
    SnapshotDamagedError,
    SnapshotIncompleteError,
    change_time_trusted,
    content_matches,
    is_safe_rel,
    is_sha256,
    make_read_only,
    place,
    remove_tree,
    snapshot_id_for,
    staging_dir,
    utc_now_iso,
    write_manifest,
)

LINE_SUFFIXES = frozenset({".jsonl", ".ndjson", ".md", ".txt", ".history", ""})
DEFAULT_PATTERNS: tuple[str, ...] = ("*.jsonl", "*.json")
DEFAULT_MAX_FILES = 200_000
DEFAULT_MAX_BYTES = 64 * 1024**3
# v2 manifests carry reuse proofs; the format is part of the content address, so a v1
# snapshot (whose reused entries were only ever matched on metadata) is never adopted
# as the location of a newly verified snapshot.
FREEZE_FORMAT = "aitopsy.freeze.v2"
# A file changed this close to the moment it was frozen may share its change-time tick
# with a later same-size edit, so its change time cannot prove it unchanged next time
# (git's "racily clean" rule): such a file is compared by content instead.
RACY_NS = 2_000_000_000
PRIOR_SNAPSHOTS = 8
_EXAMPLES = 5

ReuseKey = tuple[str, int, int, int, int]
PriorIndex = dict[ReuseKey, tuple[dict[str, Any], Path]]


def _is_line_oriented(path: Path) -> bool:
    return path.suffix.lower() in LINE_SUFFIXES


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def rel_matches(rel: str, patterns: Sequence[str]) -> bool:
    """Right-anchored glob match of a POSIX relative path (``*/chats/*.json`` style)."""
    if not patterns:
        return True
    pure = PurePosixPath(rel)
    return any(pure.match(pattern) for pattern in patterns)


def _rel_of(root: Path, filename: Any) -> str | None:
    if not filename:
        return None
    try:
        return Path(os.fsdecode(filename)).relative_to(root).as_posix()
    except (TypeError, ValueError):
        return None


def _iter_tree(
    root: Path,
    patterns: Sequence[str],
    path_filter: Callable[[str], bool] | None,
    problems: list[tuple[str, OSError]] | None = None,
) -> Iterator[tuple[str, Path]]:
    """Admitted regular files below ``root`` in a stable order.

    A directory that cannot be listed (unreadable, vanished mid-walk) or a member that
    cannot be inspected is appended to ``problems``: the walk is then incomplete. An
    excluded ("forgotten") subtree is never entered, so it can never fail the walk.
    """
    issues = problems if problems is not None else []

    def failed(exc: OSError) -> None:
        rel = _rel_of(root, exc.filename)
        if rel not in (None, ".") and path_filter is not None and not path_filter(str(rel)):
            return
        issues.append((rel or ".", exc))

    for dirpath, dirnames, filenames in os.walk(root, onerror=failed, followlinks=False):
        base = Path(dirpath)
        here = base.relative_to(root).as_posix()
        prefix = "" if here == "." else here + "/"
        dirnames.sort()
        if path_filter is not None:
            dirnames[:] = [name for name in dirnames if path_filter(prefix + name)]
        for name in sorted(filenames):
            rel = prefix + name
            if not rel_matches(rel, patterns):
                continue
            if path_filter is not None and not path_filter(rel):
                continue
            path = base / name
            try:
                mode = os.lstat(path).st_mode
            except OSError as exc:
                issues.append((rel, exc))
                continue
            if not stat.S_ISREG(mode):
                continue  # symlinks are never followed; FIFOs/sockets/devices are not logs
            yield rel, path


def freeze_file(source: Path, dest: Path, *, document: bool = False) -> dict[str, Any]:
    """Copy ``source`` up to its size at open time into ``dest`` and describe it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    started = time.time_ns()
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        st = os.fstat(handle.fileno())
        limit = st.st_size
        remaining = limit
        last_newline = -1
        lines = 0
        written = 0
        with dest.open("wb") as out:
            while remaining > 0:
                chunk = handle.read(min(CHUNK, remaining))
                if not chunk:
                    # A writer may append concurrently. A short read of the
                    # original prefix cannot prove that the missing turns were removed.
                    raise OSError(errno.EIO, "source truncated during snapshot", str(source))
                idx = chunk.rfind(b"\n")
                if idx >= 0:
                    last_newline = written + idx
                lines += chunk.count(b"\n")
                out.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                remaining -= len(chunk)
        if document:
            # A document ends at EOF. Refuse an observed mid-write change
            # instead of dropping a possibly important final sentence.
            after = os.fstat(handle.fileno())
            if _identity(st) != _identity(after) or st.st_ctime_ns != after.st_ctime_ns:
                raise OSError(errno.EIO, "document changed during snapshot", str(source))
    partial_tail = 0
    lines_only = not document and _is_line_oriented(source)
    if lines_only and written and last_newline != written - 1:
        keep = last_newline + 1
        partial_tail = written - keep
        with dest.open("r+b") as out:
            out.truncate(keep)
        written = keep
        digest = hashlib.sha256()
        with dest.open("rb") as frozen:
            for chunk in iter(lambda: frozen.read(CHUNK), b""):
                digest.update(chunk)
    if not lines_only and written:
        lines = lines + (0 if last_newline == written - 1 else 1)
    copy = os.stat(dest, follow_symlinks=False)
    if copy.st_size != written:
        raise OSError(errno.EIO, "frozen copy does not hold the bytes that were read", str(dest))
    return {
        "byte_length": written,
        "line_count": lines,
        "partial_tail_bytes": partial_tail,
        **({"document_tail": True} if document and written and last_newline != written - 1 else {}),
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
        "inode": st.st_ino,
        "device": st.st_dev,
        "sha256": digest.hexdigest(),
        "frozen_ino": copy.st_ino,
        "frozen_mtime_ns": copy.st_mtime_ns,
        "frozen_at_ns": started,
        "proof": "copy",
    }


def _load_manifest(snap_dir: Path) -> dict[str, Any] | None:
    """A snapshot's manifest, or ``None`` when it is missing or damaged."""
    try:
        with open(snap_dir / MANIFEST_NAME, "rb") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        return None
    return data


def _reuse_key(entry: Any) -> ReuseKey | None:
    """Source identity of a well-formed, complete-file manifest entry (else ``None``)."""
    # A caller treating the same file as an append log would trim this tail.
    if not isinstance(entry, dict) or entry.get("partial_tail_bytes") or entry.get("document_tail"):
        return None
    rel = entry.get("rel")
    fields = [entry.get(k) for k in ("device", "inode", "mtime_ns", "byte_length")]
    if not is_safe_rel(rel) or not is_sha256(entry.get("sha256")):
        return None
    if not all(_is_int(v) for v in fields) or fields[3] < 0:
        return None
    count = entry.get("line_count")
    if not _is_int(count) or count < 0:
        return None
    return (str(rel), int(fields[0]), int(fields[1]), int(fields[2]), int(fields[3]))


def _prior_frozen_index(target: Path, store_id: str) -> PriorIndex:
    """Index recent snapshot files of ``store_id`` as hardlink-reuse *candidates*.

    Keyed on ``(rel, dev, ino, mtime_ns, size)``, which only selects a candidate:
    :func:`_try_reuse_frozen` still proves the bytes identical before linking. Damaged
    manifests, malformed or partial-tail entries, unsafe member paths and symlinked
    snapshot directories are ignored (never repaired: snapshots are immutable).
    """
    index: PriorIndex = {}
    if not target.is_dir():
        return index
    found: list[tuple[int, str, Path]] = []
    for path in target.glob("snap-*"):
        try:
            st = os.stat(path, follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            found.append((st.st_mtime_ns, path.name, path))
    found.sort(reverse=True)
    matched = 0
    for _mtime, _name, snap_dir in found:
        data = _load_manifest(snap_dir)
        if data is None or data.get("store_id") != store_id:
            continue
        matched += 1
        files_dir = snap_dir / FILES_DIR
        for entry in data["files"]:
            key = _reuse_key(entry)
            if key is not None and key not in index:
                index[key] = (entry, files_dir / key[0])
        if matched >= PRIOR_SNAPSHOTS:
            break
    return index


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _trusted_cache_file(
    entry: dict[str, Any], frozen: Path, source: os.stat_result
) -> os.stat_result | None:
    """The cached frozen file's stat when it provably still holds ``entry``'s bytes."""
    try:
        cached = os.stat(frozen, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(cached.st_mode) or cached.st_size != entry["byte_length"]:
        return None
    if (cached.st_dev, cached.st_ino) == (source.st_dev, source.st_ino):
        return None  # never link live source data into a snapshot
    ino, mtime = entry.get("frozen_ino"), entry.get("frozen_mtime_ns")
    if _is_int(ino) and _is_int(mtime):  # a replaced or rewritten cache file is not linked
        return cached if (cached.st_ino, cached.st_mtime_ns) == (ino, mtime) else None
    # A legacy (v1) entry records no cache identity: trust its bytes only once hashed.
    return cached if content_matches(frozen, cached.st_size, entry["sha256"]) else None


def _change_time_proves(entry: dict[str, Any], source: os.stat_result) -> bool:
    """An unchanged, non-racy, trusted POSIX change time proves the source unchanged."""
    ctime, frozen_at = entry.get("ctime_ns"), entry.get("frozen_at_ns")
    if not (_is_int(ctime) and _is_int(frozen_at)) or source.st_ctime_ns != ctime:
        return False
    if max(int(ctime), int(entry["mtime_ns"])) >= int(frozen_at) - RACY_NS:
        return False
    return change_time_trusted(source.st_dev)


def _try_reuse_frozen(
    rel: str, source: Path, dest: Path, prior: PriorIndex
) -> dict[str, Any] | None:
    """Hard-link a recent snapshot's frozen copy of ``source`` when provably identical."""
    if not prior:
        return None
    started = time.time_ns()
    try:
        st = os.stat(source, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    hit = prior.get((rel, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size))
    if hit is None:
        return None
    entry, frozen = hit
    cached = _trusted_cache_file(entry, frozen, st)
    if cached is None:
        return None
    if _change_time_proves(entry, st):
        proof = "change_time"
    elif content_matches(source, st.st_size, entry["sha256"]):
        proof = "content"
    else:
        return None  # same size and mtime, different bytes: copy afresh
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(frozen, dest)
        linked = os.stat(dest, follow_symlinks=False)
    except OSError:
        if dest.exists() or dest.is_symlink():
            remove_tree(dest)
        return None
    if _identity(linked) != _identity(cached):  # the cache file changed under the link
        remove_tree(dest)
        return None
    return {
        "byte_length": int(entry["byte_length"]),
        "line_count": int(entry["line_count"]),
        "partial_tail_bytes": 0,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
        "inode": st.st_ino,
        "device": st.st_dev,
        "sha256": str(entry["sha256"]),
        "frozen_ino": linked.st_ino,
        "frozen_mtime_ns": linked.st_mtime_ns,
        "frozen_at_ns": started,
        "proof": proof,
    }


def _probe(rel: str, path: Path, problems: list[tuple[str, OSError]]) -> None:
    """Account for a member after the snapshot is already known to be incomplete."""
    try:
        with open(path, "rb"):
            pass
    except OSError as exc:
        problems.append((rel, exc))


def _incomplete(
    store_id: str, src: Path, problems: list[tuple[str, OSError]]
) -> SnapshotIncompleteError:
    reasons = sorted({
        (errno.errorcode.get(exc.errno, "") if exc.errno else "") or type(exc).__name__
        for _rel, exc in problems
    })
    return SnapshotIncompleteError(
        f"{len(problems)} member(s) of the store could not be read; the partial snapshot "
        "was discarded and no previous snapshot or cursor was replaced",
        details={"store_id": store_id, "path": str(src), "unreadable_members": len(problems),
                 "reasons": reasons, "examples": [rel for rel, _exc in problems[:_EXAMPLES]]},
    )


def _verify_existing(
    final: Path, snapshot_id: str, store_id: str, entries: list[dict[str, Any]]
) -> None:
    """Prove an existing snapshot with this content address still holds these bytes.

    A file that is the very inode just verified or copied needs no re-read; any other
    member is hashed. A mismatch raises and leaves the directory as it is.
    """
    data = _load_manifest(final)
    expected = {e["rel"]: (e["sha256"], e["byte_length"]) for e in entries}
    listed = {
        item.get("rel"): (item.get("sha256"), item.get("byte_length"))
        for item in (data or {}).get("files", ()) if isinstance(item, dict)
    }
    damaged = (
        data is None or data.get("snapshot_id") != snapshot_id
        or data.get("store_id") != store_id or listed != expected
        or len(data["files"]) != len(entries)
    )
    try:
        device = os.stat(final, follow_symlinks=False).st_dev
    except OSError:
        damaged = True
    bad = 0
    for entry in [] if damaged else entries:
        path = final / FILES_DIR / entry["rel"]
        try:
            st = os.stat(path, follow_symlinks=False)
        except OSError:
            bad += 1
            continue
        same = (st.st_dev, st.st_ino, st.st_mtime_ns) == (
            device, entry["frozen_ino"], entry["frozen_mtime_ns"]
        )
        if not stat.S_ISREG(st.st_mode) or st.st_size != entry["byte_length"] or not (
            same or content_matches(path, entry["byte_length"], entry["sha256"])
        ):
            bad += 1
    if damaged or bad:
        raise SnapshotDamagedError(
            f"existing snapshot {snapshot_id} does not hold the bytes it is named for; it "
            "was left untouched (move it aside to let the store be snapshotted again)",
            details={"store_id": store_id, "snapshot_id": snapshot_id, "path": str(final),
                     "manifest_ok": not damaged, "mismatched_members": bad},
        )


def freeze_path(
    source: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    *,
    store_id: str,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    path_filter: Callable[[str], bool] | None = None,
    document_filter: Callable[[str], bool] | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Snapshot:
    """Freeze a file or a directory tree of matching files into ``target_dir``.

    A single-file source is frozen regardless of ``patterns``. An adapter may mark
    a whole document with ``document_filter`` to keep its final line at EOF.
    The snapshot path is a
    directory holding ``manifest.json`` and ``files/<relative path>``. Raises
    :class:`SnapshotIncompleteError` when any admitted member cannot be enumerated or
    read (nothing is placed), and :class:`SnapshotDamagedError` when an existing
    snapshot with the same content address no longer holds those bytes.
    """
    src = Path(source)
    if src.is_symlink() and src.is_dir():
        raise PolicyBlockedError(
            f"refusing to freeze a symlinked directory: {src}", details={"path": str(src)}
        )
    problems: list[tuple[str, OSError]] = []
    if src.is_file():
        members: Iterator[tuple[str, Path]] = iter([(src.name, src)])
        kind = "file"
    elif src.is_dir():
        members = _iter_tree(src, patterns, path_filter, problems)
        kind = "dir"
    else:
        raise UsageError(f"snapshot source does not exist: {src}", details={"path": str(src)})

    target = Path(target_dir)
    prior = _prior_frozen_index(target, store_id)
    staging = staging_dir(target)
    try:
        files_root = staging / FILES_DIR
        files_root.mkdir()
        entries: list[dict[str, Any]] = []
        total_bytes = 0
        seen = 0
        for rel, path in members:
            seen += 1
            if seen > max_files:
                raise PolicyBlockedError(
                    f"store exceeds the {max_files}-file snapshot bound: {src}",
                    details={"path": str(src), "max_files": max_files},
                )
            if problems:  # already incomplete: account for the rest without copying it
                _probe(rel, path, problems)
                continue
            try:
                dest = files_root / rel
                info = _try_reuse_frozen(rel, path, dest, prior)
                if info is None:
                    if document_filter is not None and document_filter(rel):
                        info = freeze_file(path, dest, document=True)
                    else:
                        info = freeze_file(path, dest)
            except OSError as exc:
                problems.append((rel, exc))
                continue
            total_bytes += info["byte_length"]
            if total_bytes > max_bytes:
                raise PolicyBlockedError(
                    f"store exceeds the {max_bytes}-byte snapshot bound: {src}",
                    details={"path": str(src), "max_bytes": max_bytes},
                )
            entries.append({"rel": rel, **info})
        if problems:
            raise _incomplete(store_id, src, problems)
        watermark = {
            "files": len(entries),
            "bytes": total_bytes,
            "lines": sum(e["line_count"] for e in entries),
            "partial_tail_bytes": sum(e["partial_tail_bytes"] for e in entries),
            # A clipped first line and a truly empty file freeze to identical bytes.
            # Keep their distinction on this read, without putting paths in the watermark.
            "clipped_first_rows": [
                hashlib.sha256(e["rel"].encode()).hexdigest() for e in entries
                if not e["byte_length"] and e["partial_tail_bytes"]
            ],
            "max_mtime_ns": max((e["mtime_ns"] for e in entries), default=0),
            "source_kind": kind,
            "skipped": [],  # kept for readers of v1 watermarks: nothing is ever skipped
        }
        content = hashlib.sha256(f"{FREEZE_FORMAT}\n".encode())
        for entry in entries:
            content.update(f"{entry['rel']}\0{entry['sha256']}\n".encode())
        digest = content.hexdigest()
        snapshot_id = snapshot_id_for(store_id, digest)
        write_manifest(
            staging,
            {
                "format": FREEZE_FORMAT,
                "snapshot_id": snapshot_id,
                "store_id": store_id,
                "source_name": src.name,
                "files": entries,
                "watermark": watermark,
            },
        )
        final = target / snapshot_id
        if place(staging, final):
            make_read_only(final)
        else:
            _verify_existing(final, snapshot_id, store_id, entries)
    finally:
        if staging.exists():
            remove_tree(staging)
    return Snapshot(
        snapshot_id=snapshot_id,
        store_id=store_id,
        method=SnapshotMethod.FILE_COPY,
        path=str(final),
        digest=digest,
        size_bytes=total_bytes,
        created_at=utc_now_iso(),
        quick_check_ok=None,
        watermark=watermark,
    )


__all__ = [
    "DEFAULT_PATTERNS",
    "FREEZE_FORMAT",
    "RACY_NS",
    "freeze_file",
    "freeze_path",
    "rel_matches",
]
