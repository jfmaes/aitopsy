"""Reusable implementation of the ``SourceAdapter`` ABI v1.

Subclasses declare a :class:`SourceDescriptor`, optional ``freeze_patterns``, and
implement :meth:`BaseAdapter.list_chats` and :meth:`BaseAdapter.read_chat`. Everything
else (discovery via the OS root matrix, fingerprinting, snapshot specs, manifests,
incremental change sets, and :class:`Occurrence` emission) is shared.

``read_chat`` yields plain record dicts (see :func:`make_record`) so the evidence
layer can apply transport-first authorship and dedup without importing adapters.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.discovery.roots import PathFilter, expand_matrix
from aitopsy.discovery.roots import path_filter as roots_filter
from aitopsy.discovery.session import refuse
from aitopsy.domain.evidence import AuthorKind, MessageKind, Occurrence
from aitopsy.domain.source import (
    ChangeSet,
    ChatManifest,
    Cursor,
    DiscoveryRoots,
    NativeChatRef,
    SchemaMatch,
    Snapshot,
    SnapshotMethod,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
    StoreStatus,
)
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence.provenance import TRUSTED_PATH_KEYS
from aitopsy.snapshot import frozen_files, frozen_listing, take_snapshot
from aitopsy.snapshot._common import is_sha256, utc_now_iso
from aitopsy.snapshot.jsonl_freeze import rel_matches
from aitopsy.snapshot.sqlite_backup import open_readonly, schema_fingerprint, table_names
from aitopsy.sources._util import canonical, conv_id_for, sha256_hex, store_id_for

SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db", ".vscdb")
CHAT_DIGEST_VERSION = "chat-digest.v2"
# Record ``meta`` keys whose change alters authorship, trust, lineage, or provenance; a
# flip of any of them (even with byte-identical text) must invalidate cursor reuse.
DIGEST_META_KEYS = (
    "author_verified", "author_unverified", "untrusted_export", "isMeta", "is_meta",
    "isCompactSummary", "isSidechain", "is_sidechain", "delegation_id", "peer_thread_id",
    "pasted_contents", "has_pasted", "is_paste", "pasted", "provider_session_id",
    "providerSessionId", "parent_session_id", "parentSessionId", *TRUSTED_PATH_KEYS,
    "workspace_aliases", "uuid", "model",
    "command", "cmd", "exit_code", "tool", "tool_name", "path", "file_path", "approval",
    "approval_status", "unparseable", "project", "project_hint", "label", "labels",
)
ARCHIVE_SUFFIXES = (".zip", ".tgz", ".tar.gz", ".tar")


def store_kind_for(path: Path) -> str:
    name = path.name.lower()
    if path.is_dir():
        return "dir"
    if name.endswith(SQLITE_SUFFIXES):
        return "sqlite"
    if name.endswith(ARCHIVE_SUFFIXES):
        return "archive"
    if name.endswith(".pb"):
        return "protobuf"
    if name.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if name.endswith(".json"):
        return "json"
    if name.endswith(".md"):
        return "markdown"
    return "text"


def make_record(
    *,
    seq: int,
    locator: str,
    role: str | None,
    author: AuthorKind,
    text: str,
    ts: str | None = None,
    raw: bytes | None = None,
    kind: MessageKind = MessageKind.TEXT,
    byte_start: int | None = None,
    byte_end: int | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One normalized observation. ``object_hash`` covers the exact raw bytes when known."""
    body = raw if raw is not None else canonical({"role": role, "text": text, "ts": ts})
    return {
        "seq": seq,
        "locator": locator,
        "role": role,
        "author": author.value,
        "kind": kind.value,
        "text": text,
        "ts": ts,
        "object_hash": sha256_hex(body),
        "byte_start": byte_start,
        "byte_end": byte_end,
        "meta": dict(meta or {}),
    }


def record_identity(rec: dict[str, Any]) -> list[Any]:
    """Security/identity-relevant view of one record (content, role, author, kind, flags)."""
    raw_meta = rec.get("meta")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    text = str(rec.get("text") or "")
    return [
        str(rec.get("object_hash") or ""), rec.get("role"), rec.get("author"), rec.get("kind"),
        rec.get("ts"), str(rec.get("locator") or ""), sha256_hex(text),
        {k: meta[k] for k in DIGEST_META_KEYS if meta.get(k) not in (None, "", False)},
    ]


def unreadable_digest(exc: BaseException) -> str:
    """The stable digest of a chat that cannot be decoded (by the kind of failure)."""
    return sha256_hex(f"{CHAT_DIGEST_VERSION}:unreadable:{type(exc).__name__}")


def digest_records(records: Iterable[dict[str, Any]], ref: NativeChatRef) -> str:
    """Chat digest covering text *and* authorship/trust/link metadata plus ref labels."""
    head = [CHAT_DIGEST_VERSION, ref.native_id, ref.title, ref.project_hint]
    body = [record_identity(rec) for rec in records]
    return sha256_hex(canonical([head, body]))


class BaseAdapter:
    """Shared ABI v1 behavior; subclasses override the decoding hooks."""

    descriptor: ClassVar[SourceDescriptor]
    freeze_patterns: ClassVar[tuple[str, ...]] = ("*.jsonl", "*.json")
    _path_filter: PathFilter | None = None
    _filter_roots: DiscoveryRoots | None = None  # roots an explicit filter was bound for
    _filter_explicit: bool = False

    @property
    def adapter_id(self) -> str:
        return self.descriptor.adapter_id

    # -- discovery -------------------------------------------------------------------
    def bind_roots(self, roots: DiscoveryRoots, path_filter: PathFilter | None = None) -> None:
        """Remember the filter for ``roots`` so discovery, sampling and snapshots honor it.

        The scanner passes its configured ``path_filter`` (exclusions plus the configured
        restricted terms) before every scan; without one, the config-independent default
        filter of ``roots`` is derived. An explicit binding is kept by :meth:`discover`.
        """
        self._path_filter = path_filter if path_filter is not None else roots_filter(roots)
        self._filter_roots = roots
        self._filter_explicit = path_filter is not None

    def set_path_filter(self, value: PathFilter | None) -> None:
        """Bind ``value`` explicitly for any roots (``None`` unbinds)."""
        self._path_filter = value
        self._filter_roots = None
        self._filter_explicit = value is not None

    def ensure_bound(self, roots: DiscoveryRoots) -> None:
        """Bind the default filter of ``roots`` unless one was bound explicitly for them.

        ``discover()`` calls this instead of :meth:`bind_roots`, so it never replaces the
        scanner's configured filter with a default one that lacks the configured
        restricted terms. Other roots get their own default filter.
        """
        if self._filter_explicit and self._filter_roots in (None, roots):
            return
        self.bind_roots(roots)

    def allows(self, path: str | Path) -> bool:
        """False for member paths an exclusion ("forgotten source") covers."""
        return self._path_filter is None or not self._path_filter.excludes(str(path))

    def admits_store(self, path: str | Path) -> bool:
        """Store-level check (exclusions, restricted gate, include allow-list)."""
        return self._path_filter is None or self._path_filter.allows(str(path))

    def admitted(self, paths: Iterable[Path]) -> Iterator[Path]:
        """``paths`` the bound filter admits as stores; refused ones are recorded for the
        scan report (restricted ones only counted) and never sized or sampled."""
        current = self._path_filter
        for path in paths:
            if current is None or current.allows(str(path)):
                yield path
            else:
                refuse(path, current.refusal(str(path)) == "restricted")

    def member_filter(self, source_path: str | Path) -> Callable[[str], bool] | None:
        """``rel -> bool`` filter for members below ``source_path`` (``None``: admit all).

        Only excludes apply to members (includes already selected the store itself), so
        ``~/.claude/projects/<client>/`` stays out of a ``~/.claude/projects`` snapshot.
        """
        current = self._path_filter
        return None if current is None else current.member_admitter(source_path)

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterable[Path]:
        return expand_matrix(self.adapter_id, roots, self._path_filter)

    def discover(self, roots: DiscoveryRoots) -> Iterator[StoreCandidate]:
        self.ensure_bound(roots)
        for path in self.admitted(self.candidate_paths(roots)):
            yield self.make_candidate(path)

    def make_candidate(self, path: Path, kind: str | None = None) -> StoreCandidate:
        from aitopsy.discovery.scanner import path_size  # local: discovery imports us lazily

        size = path_size(path, admit=self.member_filter(path))
        return StoreCandidate(
            store_id=store_id_for(self.adapter_id, path),
            adapter_id=self.adapter_id,
            path=str(path),
            kind=kind or store_kind_for(path),
            status=StoreStatus.READY if size else StoreStatus.EMPTY,
            size_bytes=size,
        )

    # -- fingerprinting --------------------------------------------------------------
    def sqlite_schema(self, tables: set[str], conn: sqlite3.Connection) -> tuple[str | None, bool]:
        """Map a table set to ``(schema_version, supported)``; override per adapter."""
        return None, False

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        """Fingerprint a file/dir store; default: supported when matching files exist."""
        if path.is_dir():
            count = sum(1 for _ in self._matching_files(path, limit=1))
            return ("v1", True, ()) if count else (None, False, ("no matching files",))
        return "v1", True, ()

    def _matching_files(
        self, root: Path, limit: int, patterns: tuple[str, ...] | None = None
    ) -> Iterator[Path]:
        """Up to ``limit`` admitted files below ``root`` matching ``patterns`` (default:
        :attr:`freeze_patterns`), in sorted path order.

        Excluded and restricted folders are never listed and their files never sampled;
        symlinks are never followed. The walk is lazy: it stops at the ``limit``-th match.
        """
        from aitopsy.discovery.scanner import sorted_files  # local: discovery imports us lazily

        wanted = self.freeze_patterns if patterns is None else patterns
        matches = sorted_files(root, admit=self.member_filter(root),
                               match=lambda rel: rel_matches(rel, wanted))
        for found, (_rel, path) in enumerate(matches, start=1):
            yield path
            if found >= limit:
                return

    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch:
        path = Path(candidate.path)
        if candidate.kind == "sqlite":
            conn = open_readonly(path, stale_ok=True)
            try:
                tables = set(table_names(conn))
                version, supported = self.sqlite_schema(tables, conn)
                fp = schema_fingerprint(conn)
            finally:
                conn.close()
            diags = () if supported else (f"unrecognized tables: {sorted(tables)[:12]}",)
            return SchemaMatch(
                self.adapter_id, version, fp, 1.0 if supported else 0.2, supported, diags
            )
        version, supported, diags = self.file_schema(path)
        fp = sha256_hex(f"{candidate.kind}:{version}:{path.name}")[:16]
        return SchemaMatch(
            self.adapter_id, version, fp, 0.9 if supported else 0.2, supported, diags
        )

    # -- snapshots -------------------------------------------------------------------
    def snapshot_spec(self, candidate: StoreCandidate, target_dir: str) -> SnapshotSpec:
        method = {
            "sqlite": SnapshotMethod.SQLITE_BACKUP,
            "archive": SnapshotMethod.ARCHIVE_MEMBER,
        }.get(candidate.kind, SnapshotMethod.FILE_COPY)
        return SnapshotSpec(candidate.store_id, method, candidate.path, target_dir)

    def take_snapshot(self, spec: SnapshotSpec) -> Snapshot:
        return self.freeze(spec, self.freeze_patterns)

    def freeze(
        self, spec: SnapshotSpec, patterns: tuple[str, ...], *,
        document_filter: Callable[[str], bool] | None = None,
    ) -> Snapshot:
        """Snapshot ``spec`` with ``patterns`` and the bound exclusion filter applied."""
        return take_snapshot(
            spec, patterns=patterns, path_filter=self.member_filter(spec.source_path),
            document_filter=document_filter,
        )

    # -- member mode (incremental transcripts) ----------------------------------------
    #: Store kinds whose chats each live in one member file, located by its ``rel``
    #: (``ref.locator == rel``), and whose links each member yields by itself
    #: (:meth:`member_links`). Such a store can be re-read member by member: only the
    #: files that changed are frozen and decoded again.
    member_kinds: ClassVar[frozenset[str]] = frozenset()

    def supports_member_mode(self, candidate: StoreCandidate) -> bool:
        return candidate.kind in self.member_kinds and not self._listing_overridden()

    def list_members(self, source_path: str | Path) -> list[tuple[str, Path]]:
        """``(rel, path)`` of every member a snapshot of ``source_path`` would freeze, in
        snapshot order (the bound exclusion filter applies)."""
        from aitopsy.snapshot.jsonl_freeze import _iter_tree

        problems: list[tuple[str, OSError]] = []
        found = list(_iter_tree(Path(source_path), self.freeze_patterns,
                                self.member_filter(source_path), problems))
        if problems:
            raise OSError(f"store members cannot be listed: {problems[0][0]}")
        return found

    def freeze_members(self, spec: SnapshotSpec, rels: Iterable[str]) -> Snapshot:
        """Snapshot only the members ``rels`` of ``spec`` (with the bound filter applied)."""
        wanted = set(rels)
        dirs = {rel.rsplit("/", i)[0] for rel in wanted for i in range(1, rel.count("/") + 1)}
        admit = self.member_filter(spec.source_path)

        def subset(rel: str) -> bool:
            return (rel in wanted or rel in dirs) and (admit is None or admit(rel))

        return take_snapshot(spec, patterns=self.freeze_patterns, path_filter=subset)

    def member_group(self, rel: str) -> str | None:
        """Optional conversation group key for member ``rel`` (``None``: one file per member)."""
        return None

    def sqlite_chat_fingerprints(self, snapshot: Snapshot) -> dict[str, str] | None:
        """Optional ``native_id -> digest`` map for SQLite stores (``None``: read all chats)."""
        return None

    def member_links(self, snapshot: Snapshot, rel: str) -> list[dict[str, Any]]:
        """Link edges member ``rel`` yields by itself (:meth:`links` is their union)."""
        return []

    def files(self, snapshot: Snapshot) -> list[tuple[str, Path]]:
        """Frozen ``(rel, path)`` pairs of a file/archive snapshot (sqlite: the db file)."""
        return frozen_files(snapshot)

    def _listing_overridden(self) -> bool:
        """True when ``files`` is replaced (a subclass, a plugin or a test double)."""
        return "files" in vars(self) or type(self).files is not BaseAdapter.files

    def frozen_path(self, snapshot: Snapshot, rel: str) -> Path | None:
        """Frozen path of the snapshot member ``rel`` (``None``: not a member).

        O(1) against the snapshot's cached, validated member index, so reading every chat
        of a large directory store never re-parses the manifest or rebuilds a mapping. A
        locator the manifest does not list resolves to nothing.
        """
        if self._listing_overridden():
            return dict(self.files(snapshot)).get(rel)
        return frozen_listing(snapshot).path(rel)

    def sole_file(self, snapshot: Snapshot) -> tuple[str, Path] | None:
        """``(rel, path)`` of a snapshot holding exactly one file (``None`` otherwise)."""
        if self._listing_overridden():
            listed = self.files(snapshot)
            return listed[0] if len(listed) == 1 else None
        return frozen_listing(snapshot).sole()

    def connect(self, snapshot: Snapshot) -> sqlite3.Connection:
        if snapshot.method not in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ):
            raise UsageError(f"{self.adapter_id}: snapshot {snapshot.snapshot_id} is not SQLite")
        conn = open_readonly(snapshot.path, immutable=True)
        conn.row_factory = sqlite3.Row
        return conn

    # -- decoding hooks --------------------------------------------------------------
    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        raise NotImplementedError

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    def ref(
        self,
        snapshot: Snapshot,
        native_id: str,
        locator: str,
        title: str | None = None,
        project_hint: str | None = None,
    ) -> NativeChatRef:
        return NativeChatRef(
            store_id=snapshot.store_id,
            snapshot_id=snapshot.snapshot_id,
            native_id=native_id,
            locator=locator,
            title=title,
            project_hint=project_hint,
        )

    # -- ABI -------------------------------------------------------------------------
    def manifest_order(self, ref: NativeChatRef) -> Any:
        """Deterministic sort key of manifest chats (and so of their reads).

        The native id by default; an adapter whose chats share large source files may
        order by location instead so each file is decoded once per pass.
        """
        return ref.native_id

    def manifest(self, snapshot: Snapshot) -> ChatManifest:
        refs, unreadable = self.list_chats(snapshot)
        unique: dict[str, NativeChatRef] = {}
        for ref in refs:
            unique.setdefault(ref.native_id, ref)
        ordered = tuple(sorted(unique.values(), key=self.manifest_order))
        return ChatManifest(
            snapshot_id=snapshot.snapshot_id,
            store_id=snapshot.store_id,
            adapter_id=self.adapter_id,
            chats=ordered,
            created_at=utc_now_iso(),
            unreadable=tuple(unreadable),
        )

    def chat_digest(self, snapshot: Snapshot, ref: NativeChatRef) -> str:
        return digest_records(self.read_chat(snapshot, ref), ref)

    @staticmethod
    def cursor_digests(cursor: Cursor | None) -> dict[str, str] | None:
        """The exact ``native_id -> chat digest`` map of a cursor :meth:`changes` wrote.

        ``None`` unless every key is a native id and every value a SHA-256 digest: a
        cursor in any other shape proves nothing about the chats it covered.
        """
        if cursor is None or not cursor.value:
            return None
        try:
            loaded = json.loads(cursor.value)
        except ValueError:
            return None
        if not isinstance(loaded, dict) or not all(
            isinstance(key, str) and is_sha256(value) for key, value in loaded.items()
        ):
            return None
        return dict(loaded)

    def changes(self, snapshot: Snapshot, cursor: Cursor | None) -> ChangeSet:
        previous: dict[str, str] = {}
        if cursor is not None and cursor.value:
            try:
                loaded = json.loads(cursor.value)
                previous = loaded if isinstance(loaded, dict) else {}
            except ValueError:
                previous = {}
        current: dict[str, str] = {}
        added: list[NativeChatRef] = []
        changed: list[NativeChatRef] = []
        for ref in self.manifest(snapshot).chats:
            try:
                digest = self.chat_digest(snapshot, ref)
            except (AitopsyError, OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
                # A chat that cannot be decoded still gets a stable marker, so it is
                # reported (and later frozen UNPARSEABLE) instead of failing the store.
                digest = unreadable_digest(exc)
            current[ref.native_id] = digest
            if ref.native_id not in previous:
                added.append(ref)
            elif previous[ref.native_id] != digest:
                changed.append(ref)
        removed = tuple(sorted(set(previous) - set(current)))
        next_cursor = Cursor(
            store_id=snapshot.store_id,
            value=json.dumps(current, sort_keys=True, separators=(",", ":")),
            updated_at=utc_now_iso(),
        )
        return ChangeSet(snapshot.store_id, tuple(added), tuple(changed), removed, next_cursor)

    def conv_id(self, ref: NativeChatRef) -> str:
        return conv_id_for(self.adapter_id, ref.native_id, ref.store_id)

    def occurrences(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[Occurrence]:
        conv = self.conv_id(ref)
        for rec in self.read_chat(snapshot, ref):
            locator = str(rec["locator"])
            yield Occurrence(
                occurrence_id="occ-" + sha256_hex(f"{snapshot.snapshot_id}\0{locator}")[:24],
                snapshot_id=snapshot.snapshot_id,
                conv_id=conv,
                locator=locator,
                object_hash=str(rec["object_hash"]),
                byte_start=rec.get("byte_start"),
                byte_end=rec.get("byte_end"),
            )


__all__ = [
    "ARCHIVE_SUFFIXES", "CHAT_DIGEST_VERSION", "DIGEST_META_KEYS", "SQLITE_SUFFIXES",
    "BaseAdapter", "digest_records", "make_record", "record_identity", "store_kind_for",
]
