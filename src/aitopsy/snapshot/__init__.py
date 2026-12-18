"""Closed, verified snapshots of live stores (SQLite backup, JSONL freeze, safe unpack).

Adapters never read live stores directly: the kernel snapshots a store first and
adapters decode only the immutable result.

A frozen snapshot's member list is parsed once and kept in a small, bounded cache
(:func:`frozen_listing`), keyed by the snapshot's full identity and validated against
its manifest file on every use, so per-chat path lookups (:func:`frozen_member`) stay
O(1) on large directory stores. A lookup only ever resolves member paths the manifest
itself lists: a locator from another snapshot, store or a fabricated path resolves to
nothing, and a manifest naming an unsafe path or a different snapshot is rejected.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from aitopsy.domain.source import Snapshot, SnapshotMethod, SnapshotSpec
from aitopsy.errors import UsageError
from aitopsy.snapshot._common import (
    FILES_DIR,
    MANIFEST_NAME,
    SnapshotDamagedError,
    SnapshotIncompleteError,
    is_safe_rel,
    read_manifest,
)
from aitopsy.snapshot.archive_unpack import (
    UnpackLimits,
    detect_export_provider,
    list_member_names,
    safe_member_name,
    unpack_archive,
)
from aitopsy.snapshot.jsonl_freeze import DEFAULT_PATTERNS, freeze_file, freeze_path
from aitopsy.snapshot.sqlite_backup import (
    backup_sqlite,
    capture_watermark,
    open_readonly,
    schema_fingerprint,
    sqlite_uri,
    table_names,
)

# Bounds of the member-list cache: a handful of recent snapshots and at most this many
# member paths in total (a single larger listing is served without being cached).
LISTING_CACHE_SNAPSHOTS = 16
LISTING_CACHE_MEMBERS = 1_000_000
_DIRECTORY_METHODS = (SnapshotMethod.FILE_COPY, SnapshotMethod.ARCHIVE_MEMBER)


def take_snapshot(
    spec: SnapshotSpec,
    *,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    path_filter: Callable[[str], bool] | None = None,
    document_filter: Callable[[str], bool] | None = None,
    limits: UnpackLimits | None = None,
) -> Snapshot:
    """Dispatch ``spec`` to the matching snapshotter."""
    if spec.method in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ):
        return backup_sqlite(
            spec.source_path,
            spec.target_dir,
            store_id=spec.store_id,
            verify_quick_check=spec.verify_quick_check,
        )
    if spec.method is SnapshotMethod.FILE_COPY:
        return freeze_path(
            spec.source_path,
            spec.target_dir,
            store_id=spec.store_id,
            patterns=patterns,
            path_filter=path_filter,
            document_filter=document_filter,
        )
    if spec.method is SnapshotMethod.ARCHIVE_MEMBER:
        return unpack_archive(
            spec.source_path, spec.target_dir, store_id=spec.store_id, limits=limits
        )
    raise UsageError(
        f"snapshot method {spec.method.value!r} is not available on this host",
        details={"method": spec.method.value},
    )


@dataclass(frozen=True, slots=True)
class FrozenListing:
    """Validated member list of one snapshot, in manifest order (immutable)."""

    root: Path
    rels: tuple[str, ...]
    index: Mapping[str, int]  # rel -> position; the last one wins, like ``dict(...)``
    source_name: str | None = None
    whole_file: bool = False  # SQLite snapshots: ``root`` is the snapshot file itself

    def __len__(self) -> int:
        return len(self.rels)

    def path(self, rel: str) -> Path | None:
        """Frozen path of member ``rel``; ``None`` for anything the manifest does not list."""
        if not isinstance(rel, str) or rel not in self.index:
            return None
        return self.root if self.whole_file else self.root / FILES_DIR / rel

    def members(self) -> list[tuple[str, Path]]:
        if self.whole_file:
            return [(rel, self.root) for rel in self.rels]
        base = self.root / FILES_DIR
        return [(rel, base / rel) for rel in self.rels]

    def sole(self) -> tuple[str, Path] | None:
        """The only member of a one-file snapshot (``None`` otherwise)."""
        if len(self.rels) != 1:
            return None
        found = self.path(self.rels[0])
        return None if found is None else (self.rels[0], found)


_Stamp = tuple[int, int, int, int, int]
_LISTINGS: OrderedDict[tuple[str, str, str, str], tuple[_Stamp, FrozenListing]] = OrderedDict()
_LISTING_LOCK = threading.Lock()


def clear_listing_cache() -> None:
    with _LISTING_LOCK:
        _LISTINGS.clear()


def _load_listing(root: Path, snapshot: Snapshot) -> FrozenListing:
    manifest = read_manifest(root)
    for key, own in (("snapshot_id", snapshot.snapshot_id), ("store_id", snapshot.store_id)):
        if manifest.get(key) not in (None, own):
            raise ValueError(f"snapshot manifest belongs to another snapshot: {root}")
    rels: list[str] = []
    for entry in manifest.get("files", []):
        rel = entry.get("rel") if isinstance(entry, dict) else None
        if not is_safe_rel(rel):
            raise ValueError(f"snapshot manifest lists an unsafe member path: {root}")
        rels.append(str(rel))
    name = manifest.get("source_name")
    return FrozenListing(
        root, tuple(rels), MappingProxyType({rel: i for i, rel in enumerate(rels)}),
        name if isinstance(name, str) else None,
    )


def _remember(key: tuple[str, str, str, str], stamp: _Stamp, listing: FrozenListing) -> None:
    if len(listing) > LISTING_CACHE_MEMBERS:
        return
    _LISTINGS[key] = (stamp, listing)
    _LISTINGS.move_to_end(key)
    total = sum(len(item) for _stamp, item in _LISTINGS.values())
    while len(_LISTINGS) > LISTING_CACHE_SNAPSHOTS or total > LISTING_CACHE_MEMBERS:
        _key, (_old, gone) = _LISTINGS.popitem(last=False)
        total -= len(gone)


def frozen_listing(snapshot: Snapshot) -> FrozenListing:
    """The validated member list of ``snapshot`` (parsed once per manifest version)."""
    root = Path(snapshot.path)
    if snapshot.method not in _DIRECTORY_METHODS:
        return FrozenListing(root, (root.name,), MappingProxyType({root.name: 0}), None, True)
    key = (snapshot.snapshot_id, snapshot.store_id, snapshot.method.value, os.fspath(root))
    st = os.stat(root / MANIFEST_NAME)
    stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    with _LISTING_LOCK:
        hit = _LISTINGS.get(key)
        if hit is not None and hit[0] == stamp:
            _LISTINGS.move_to_end(key)
            return hit[1]
    listing = _load_listing(root, snapshot)
    with _LISTING_LOCK:
        _remember(key, stamp, listing)
    return listing


def frozen_files(snapshot: Snapshot) -> list[tuple[str, Path]]:
    """``(relative path, absolute path)`` of every file in a freeze/archive snapshot."""
    return frozen_listing(snapshot).members()


def frozen_member(snapshot: Snapshot, rel: str) -> Path | None:
    """O(1) frozen path of manifest member ``rel`` (``None``: not a member)."""
    return frozen_listing(snapshot).path(rel)


def frozen_root(snapshot: Snapshot) -> Path:
    """Directory holding the frozen ``files/`` tree (or the snapshot file itself)."""
    root = Path(snapshot.path)
    return root / FILES_DIR if root.is_dir() else root


def snapshot_bytes(snapshot: Snapshot) -> int:
    return sum(os.path.getsize(p) for _rel, p in frozen_files(snapshot) if p.exists())


__all__ = [
    "LISTING_CACHE_MEMBERS",
    "LISTING_CACHE_SNAPSHOTS",
    "FrozenListing",
    "SnapshotDamagedError",
    "SnapshotIncompleteError",
    "UnpackLimits",
    "backup_sqlite",
    "capture_watermark",
    "clear_listing_cache",
    "detect_export_provider",
    "freeze_file",
    "freeze_path",
    "frozen_files",
    "frozen_listing",
    "frozen_member",
    "frozen_root",
    "list_member_names",
    "open_readonly",
    "safe_member_name",
    "schema_fingerprint",
    "snapshot_bytes",
    "sqlite_uri",
    "table_names",
    "take_snapshot",
    "unpack_archive",
]
