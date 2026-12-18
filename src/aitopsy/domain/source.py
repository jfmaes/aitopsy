"""Source acquisition contracts: discovery, snapshots, manifests, and the adapter ABI."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class StoreStatus(StrEnum):
    READY = "READY"
    DETECTED_UNSUPPORTED = "DETECTED_UNSUPPORTED"
    LOCKED = "LOCKED"
    EMPTY = "EMPTY"


class SnapshotMethod(StrEnum):
    SQLITE_BACKUP = "sqlite_backup"
    FILE_COPY = "file_copy"
    ARCHIVE_MEMBER = "archive_member"
    WINDOWS_HELPER = "windows_helper"
    IMMUTABLE_READ = "immutable_read"


@dataclass(frozen=True, slots=True)
class SourceDescriptor:
    """Static metadata an adapter publishes about the stores it understands."""

    adapter_id: str
    display_name: str
    surface: str  # e.g. "cli", "ide", "desktop", "web_export"
    abi_version: int = 1
    store_globs: tuple[str, ...] = ()
    supported_schema_versions: tuple[str, ...] = ()
    optional_extra: str | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryRoots:
    """Directories to scan, already resolved for the current OS (and WSL cross-mounts)."""

    home: str
    roots: tuple[str, ...] = ()
    extra_roots: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    windows_home: str | None = None

    def all_roots(self) -> tuple[str, ...]:
        ordered: list[str] = []
        for root in (self.home, *self.roots, *self.extra_roots, self.windows_home):
            if root and root not in ordered:
                ordered.append(root)
        return tuple(ordered)


@dataclass(frozen=True, slots=True)
class SchemaMatch:
    """Result of fingerprinting a store against known schema versions."""

    adapter_id: str
    schema_version: str | None
    fingerprint: str
    confidence: float
    supported: bool
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StoreCandidate:
    store_id: str
    adapter_id: str
    path: str
    kind: str  # "sqlite", "jsonl_dir", "zip", "protobuf", ...
    status: StoreStatus
    size_bytes: int = 0
    match: SchemaMatch | None = None


@dataclass(frozen=True, slots=True)
class SnapshotSpec:
    store_id: str
    method: SnapshotMethod
    source_path: str
    target_dir: str
    verify_quick_check: bool = True


@dataclass(frozen=True, slots=True)
class Snapshot:
    snapshot_id: str
    store_id: str
    method: SnapshotMethod
    path: str
    digest: str
    size_bytes: int
    created_at: str
    quick_check_ok: bool | None = None
    watermark: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Cursor:
    """Incremental watermark for a store (opaque to the kernel, owned by the adapter)."""

    store_id: str
    value: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class NativeChatRef:
    """Pointer to one native conversation inside a snapshot."""

    store_id: str
    snapshot_id: str
    native_id: str
    locator: str  # JSON pointer, table/rowid, zip member, ...
    title: str | None = None
    project_hint: str | None = None


@dataclass(frozen=True, slots=True)
class ChatManifest:
    """Frozen per-snapshot listing that becomes the coverage denominator."""

    snapshot_id: str
    store_id: str
    adapter_id: str
    chats: tuple[NativeChatRef, ...]
    created_at: str
    unreadable: tuple[str, ...] = ()

    @property
    def chat_count(self) -> int:
        return len(self.chats)


@dataclass(frozen=True, slots=True)
class ChangeSet:
    """Delta between a previous cursor and a fresh snapshot."""

    store_id: str
    added: tuple[NativeChatRef, ...] = ()
    changed: tuple[NativeChatRef, ...] = ()
    removed: tuple[str, ...] = ()
    next_cursor: Cursor | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.changed or self.removed)


@runtime_checkable
class SourceAdapter(Protocol):
    """ABI v1 for ``aitopsy.sources.v1`` entry points.

    Adapters are read-only: they never mutate live stores, and only decode closed
    snapshots produced by the kernel.
    """

    descriptor: SourceDescriptor

    def discover(self, roots: DiscoveryRoots) -> Iterable[StoreCandidate]: ...

    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch: ...

    def snapshot_spec(self, candidate: StoreCandidate, target_dir: str) -> SnapshotSpec: ...

    def manifest(self, snapshot: Snapshot) -> ChatManifest: ...

    def changes(self, snapshot: Snapshot, cursor: Cursor | None) -> ChangeSet: ...

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]: ...


__all__ = [
    "ChangeSet",
    "ChatManifest",
    "Cursor",
    "DiscoveryRoots",
    "NativeChatRef",
    "SchemaMatch",
    "Snapshot",
    "SnapshotMethod",
    "SnapshotSpec",
    "SourceAdapter",
    "SourceDescriptor",
    "StoreCandidate",
    "StoreStatus",
]
