"""Antigravity stores: ``brain/`` artifacts, ``conversations/*.db`` and ``*.pb`` blobs.

The ``brain`` tree holds per-conversation Markdown artifacts (``task.md``,
``implementation_plan.md``, ``walkthrough.md``, ...) plus JSON metadata and needs
only the standard library. The ``conversations`` tree holds protobuf blobs that
require the optional ``[protobuf]`` extra; when it is missing the store is reported
as ``DETECTED_UNSUPPORTED`` with a remediation hint and decoding raises
:class:`~aitopsy.errors.MissingDependencyError` (exit 3). Brain discovery is never
affected by the missing extra. Per-conversation ``conversations/<id>.db`` SQLite
stores (``trajectory_meta``/``steps``/``parent_references``) are snapshotted with the
online backup API and decoded with the stdlib wire walker
(:mod:`aitopsy.sources.antigravity_db`); they never need the extra.
"""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import (
    DiscoveryRoots,
    NativeChatRef,
    SchemaMatch,
    Snapshot,
    SnapshotMethod,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
)
from aitopsy.errors import MissingDependencyError
from aitopsy.sources import antigravity_db as agdb
from aitopsy.sources import antigravity_transcript as agtr
from aitopsy.snapshot import take_snapshot as _freeze_snapshot
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import sha256_hex

REMEDIATION = "uv sync --extra protobuf"
BRAIN_PATTERNS: tuple[str, ...] = ("*.md", "*.json", "transcript.jsonl", "transcript_full.jsonl")
PB_PATTERNS: tuple[str, ...] = ("*.pb",)
_MAX_DEPTH = 8


def protobuf_available() -> bool:
    """True when the optional ``google.protobuf`` runtime is importable."""
    try:
        return importlib.util.find_spec("google.protobuf") is not None
    except (ImportError, ValueError):
        return False


def _missing() -> MissingDependencyError:
    return MissingDependencyError(
        "Antigravity .pb conversations need the optional protobuf decoder",
        details={"remediation": REMEDIATION, "extra": "protobuf", "adapter_id": "antigravity"},
    )


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise ValueError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _printable(data: bytes) -> str | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    good = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return text if good / len(text) >= 0.95 else None


def walk_wire(buf: bytes, path: str = "", depth: int = 0) -> list[tuple[str, int, str]]:
    """Extract ``(field_path, byte_offset, text)`` strings from protobuf wire bytes.

    Raises :class:`ValueError` when ``buf`` is not a well-formed message.
    """
    out: list[tuple[str, int, str]] = []
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if field == 0:
            raise ValueError("field number 0")
        fpath = f"{path}.{field}" if path else str(field)
        if wire == 0:
            _, pos = _varint(buf, pos)
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        elif wire == 2:
            length, pos = _varint(buf, pos)
            start, end = pos, pos + length
            if end > len(buf):
                raise ValueError("truncated length-delimited field")
            chunk = buf[start:end]
            text = _printable(chunk)
            if text is not None:
                out.append((fpath, start, text))
            elif depth < _MAX_DEPTH:
                with contextlib.suppress(ValueError):  # opaque/encrypted bytes stay opaque
                    nested = walk_wire(chunk, fpath, depth + 1)
                    out.extend((p, start + off, t) for p, off, t in nested)
            pos = end
        else:
            raise ValueError(f"unsupported wire type {wire}")
        if pos > len(buf):
            raise ValueError("truncated fixed-width field")
    return out


class AntigravityAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="antigravity",
        display_name="Antigravity",
        surface="ide",
        store_globs=("~/.gemini/antigravity/brain", "~/.gemini/antigravity/conversations"),
        supported_schema_versions=(
            "brain-v1", "transcript-v1", "pb-wire-v1", "trajectory-db-v1"
        ),
        optional_extra="protobuf",
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = BRAIN_PATTERNS
    member_kinds: ClassVar[frozenset[str]] = frozenset({"brain_dir"})

    @staticmethod
    def _store_kind(path: Path) -> str:
        return "protobuf_dir" if path.name == "conversations" else "brain_dir"

    def member_filter(self, source_path: str | Path) -> Callable[[str], bool] | None:
        base = super().member_filter(source_path)
        p = Path(source_path)
        if p.suffix.lower() == ".db" or self._store_kind(p) != "brain_dir":
            return base
        if base is None:
            return agtr.is_admitted_brain_member
        return lambda rel: agtr.is_admitted_brain_member(rel) and base(rel)

    def discover(self, roots: DiscoveryRoots) -> Iterator[StoreCandidate]:
        self.ensure_bound(roots)  # never replaces the scan's configured filter
        for path in self.admitted(self.candidate_paths(roots)):
            if path.is_dir():
                kind = self._store_kind(path)
                if (
                    kind == "protobuf_dir"
                    and next(self._matching_files(path, 1, PB_PATTERNS), None) is None
                ):
                    continue
                yield self.make_candidate(path, kind=kind)
            elif path.is_file() and path.suffix.lower() == ".db":
                yield self.make_candidate(path, kind="sqlite")

    def sqlite_schema(self, tables: set[str], conn: Any) -> tuple[str | None, bool]:
        return ("trajectory-db-v1", True) if tables >= agdb.DB_TABLES else (None, False)

    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch:
        path = Path(candidate.path)
        if candidate.kind == "sqlite":
            return super().fingerprint(candidate)
        if candidate.kind != "protobuf_dir":  # admitted members only, like the snapshot
            has = next(self._matching_files(path, 1, BRAIN_PATTERNS), None) is not None
            fp = sha256_hex(f"brain:{path.name}")[:16]
            diags = () if has else ("no brain artifacts",)
            return SchemaMatch(self.adapter_id, "brain-v1" if has else None, fp,
                               0.9 if has else 0.2, has, diags)
        fp = sha256_hex(f"pb:{path.name}")[:16]
        has = next(self._matching_files(path, 1, PB_PATTERNS), None) is not None
        if not has:
            return SchemaMatch(self.adapter_id, None, fp, 0.2, False, ("no .pb files",))
        if not protobuf_available():
            return SchemaMatch(
                self.adapter_id, None, fp, 0.5, False,
                (f"optional protobuf decoder unavailable; remediation: {REMEDIATION}",),
            )
        return SchemaMatch(self.adapter_id, "pb-wire-v1", fp, 0.6, True, ())

    def supports_member_mode(self, candidate: StoreCandidate) -> bool:
        return candidate.kind == "brain_dir" and not self._listing_overridden()

    def member_group(self, rel: str) -> str | None:
        return rel.split("/", 1)[0] if "/" in rel else "_root"

    def freeze_members(self, spec: SnapshotSpec, rels: Iterable[str]) -> Snapshot:
        wanted = set(rels)
        dirs = {rel.rsplit("/", i)[0] for rel in wanted for i in range(1, rel.count("/") + 1)}
        admit = self.member_filter(spec.source_path)

        def subset(rel: str) -> bool:
            return (rel in wanted or rel in dirs) and (admit is None or admit(rel))

        return _freeze_snapshot(
            spec, patterns=BRAIN_PATTERNS, path_filter=subset,
            document_filter=lambda rel: rel.endswith(".md") and not agtr.is_skipped_brain_rel(rel),
        )

    def take_snapshot(self, spec: SnapshotSpec) -> Snapshot:
        if spec.method in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ):
            return super().take_snapshot(spec)
        kind = self._store_kind(Path(spec.source_path))
        patterns = PB_PATTERNS if kind == "protobuf_dir" else BRAIN_PATTERNS
        return self.freeze(
            spec, patterns,
            document_filter=lambda rel: rel.endswith(".md") and not agtr.is_skipped_brain_rel(rel),
        )

    _cached_snapshot: Snapshot | None = None
    _cached_groups: dict[str, list[tuple[str, Path]]]
    _cached_pb: bool

    def _brain_groups(self, snapshot: Snapshot) -> dict[str, list[tuple[str, Path]]]:
        # Immutable snapshots may contain thousands of files. Index the active
        # snapshot once for list_chats, chat_digest and read_chat together.
        if self._cached_snapshot == snapshot:
            return self._cached_groups
        groups: dict[str, list[tuple[str, Path]]] = {}
        is_pb = False
        for rel, path in sorted(self.files(snapshot)):
            if agtr.is_skipped_brain_rel(rel):
                continue
            is_pb |= rel.endswith(".pb")
            head = rel.split("/", 1)[0] if "/" in rel else "_root"
            groups.setdefault(head, []).append((rel, path))
        self._cached_groups = groups
        self._cached_pb = is_pb
        self._cached_snapshot = snapshot
        return groups

    def _is_pb(self, snapshot: Snapshot) -> bool:
        self._brain_groups(snapshot)
        return self._cached_pb

    def _brain_chats(self, snapshot: Snapshot) -> list[NativeChatRef]:
        groups = self._brain_groups(snapshot)
        refs = []
        for conv, entries in sorted(groups.items()):
            title = None
            task = next(((r, p) for r, p in entries if r.endswith("task.md")), None)
            if task is not None:
                for line in task[1].read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("#"):
                        title = line.lstrip("#").strip() or None
                        break
            refs.append(self.ref(snapshot, conv, conv, title))
        return refs

    def _brain_read(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        entries = self._brain_groups(snapshot).get(ref.native_id, [])
        t_pair = next(((r, p) for r, p in entries if r.endswith("/logs/transcript.jsonl")), None)
        f_pair = next(
            ((r, p) for r, p in entries if r.endswith("/logs/transcript_full.jsonl")), None
        )
        seq = 0
        tr_cwd = None
        if t_pair is not None or f_pair is not None:
            t_rel, t_path = t_pair or (None, None)
            f_rel, f_path = f_pair or (None, None)
            for rec in agtr.read_transcript_files(t_rel, t_path, f_rel, f_path, seq_start=0):
                tr_cwd = tr_cwd or rec.get("meta", {}).get("cwd")
                yield rec
                seq += 1
        for rel, path in entries:
            if rel.endswith(("/logs/transcript.jsonl", "/logs/transcript_full.jsonl")):
                continue
            raw = path.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            artifact = rel.split("/", 1)[-1]
            if rel.endswith(".md"):
                author, kind = AuthorKind.ASSISTANT, MessageKind.TEXT
            else:
                author, kind = AuthorKind.SYSTEM, MessageKind.META
            meta = {"artifact": artifact, "harness": "antigravity", "brain_artifact": True}
            if tr_cwd:
                meta["cwd"] = tr_cwd
            yield make_record(seq=seq, locator=rel, role="assistant", author=author, text=text,
                              raw=raw, kind=kind, meta=meta, byte_start=0, byte_end=len(raw))
            seq += 1

    # -- protobuf ----------------------------------------------------------------------
    def _pb_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        if not protobuf_available():
            raise _missing()
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        for rel, path in self.files(snapshot):
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                unreadable.append(f"{rel}: filesystem error ({exc})")
                continue
            try:
                strings = walk_wire(raw_bytes)
            except ValueError as exc:
                unreadable.append(f"{rel}: undecodable protobuf ({exc})")
                continue
            if not strings:
                unreadable.append(f"{rel}: no decodable text (opaque or encrypted)")
                continue
            refs.append(self.ref(snapshot, Path(rel).stem, rel))
        return refs, unreadable

    def _pb_read(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        if not protobuf_available():
            raise _missing()
        path = self.frozen_path(snapshot, ref.locator)
        if path is None:
            return
        for seq, (fpath, offset, text) in enumerate(walk_wire(path.read_bytes())):
            raw = text.encode("utf-8")
            yield make_record(seq=seq, locator=f"{ref.locator}#{fpath}@{offset}", role="system",
                              author=AuthorKind.SYSTEM, text=text, raw=raw,
                              byte_start=offset, byte_end=offset + len(raw),
                              meta={"field_path": fpath, "schema": "pb-wire-v1"})

    # -- ABI hooks ---------------------------------------------------------------------
    @staticmethod
    def _is_db(snapshot: Snapshot) -> bool:
        return snapshot.method in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        if self._is_db(snapshot):
            conn = self.connect(snapshot)
            try:
                native = agdb.trajectory_id(conn, snapshot.store_id)
            finally:
                conn.close()
            return [self.ref(snapshot, native, "steps")], []
        if self._is_pb(snapshot):
            return self._pb_chats(snapshot)
        return self._brain_chats(snapshot), []

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        if self._is_db(snapshot):
            conn = self.connect(snapshot)
            try:
                yield from agdb.step_records(conn, walk_wire)
            finally:
                conn.close()
            return
        if self._is_pb(snapshot):
            yield from self._pb_read(snapshot, ref)
        else:
            yield from self._brain_read(snapshot, ref)


    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """``derived_from`` edges from a trajectory db's ``parent_references``."""
        if not self._is_db(snapshot):
            return []
        conn = self.connect(snapshot)
        try:
            return agdb.parent_links(conn, agdb.trajectory_id(conn, snapshot.store_id), walk_wire)
        finally:
            conn.close()


__all__ = ["REMEDIATION", "AntigravityAdapter", "protobuf_available", "walk_wire"]
