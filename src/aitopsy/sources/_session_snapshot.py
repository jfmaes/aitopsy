"""Composite snapshots of native session stores: exact logs plus a metadata-only derivative.

Some local harnesses keep each session's messages in an append-only JSONL log and a few
facts about the session (its workspace, times, parent or desktop session ids) in small
companion JSON files that also hold prompts, generated summaries, titles or settings.
A reader needs the facts, must not keep the rest, and must still decode a closed,
immutable snapshot only. :func:`freeze_composite` therefore builds one snapshot from two
parts:

* the logs, frozen by the kernel's :func:`aitopsy.snapshot.freeze_path` (exact bytes up
  to the last complete line, an unreadable member fails the whole snapshot, unchanged
  files are hardlinked from earlier snapshots) under a structural admission predicate,
  so nothing outside the session shape (telemetry, settings, credentials, attachments,
  links) is entered or opened;
* one canonical metadata document (:data:`DERIVED_REL`) holding only allow-listed,
  type-checked values the adapter read from the companions at snapshot time
  (:func:`read_companion`: bounded, regular files only, never through a link). Raw
  companion bytes are never copied anywhere.

The composite hardlinks the frozen logs (no second copy) next to that document. Its
content address covers the logs' digest *and* the document's bytes, so a changed
workspace is a new snapshot revision exactly like a changed message: an incremental run
never reuses a cursor computed under other metadata, and a closed snapshot never changes
when the live companions do. The intermediate log-only snapshot stays in place as the
hardlink source for the next freeze; it is never registered as the store's snapshot.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.domain.source import Snapshot, SnapshotMethod, SnapshotSpec
from aitopsy.snapshot import freeze_path
from aitopsy.snapshot._common import (
    FILES_DIR,
    SnapshotDamagedError,
    content_matches,
    is_safe_rel,
    is_sha256,
    make_read_only,
    place,
    read_manifest,
    remove_tree,
    snapshot_id_for,
    staging_dir,
    utc_now_iso,
    write_manifest,
)
from aitopsy.sources._util import iso_ts, load_json

DERIVED_DIR = ".aitopsy-derived"
DERIVED_REL = f"{DERIVED_DIR}/session-metadata.json"
COMPOSITE_FORMAT = "aitopsy.freeze.v2+session-metadata.v1"
MAX_COMPANION_BYTES = 256 * 1024
MAX_DOCUMENT_BYTES = 64 * 1024**2
MAX_PATH_CHARS = 4096
LINK = "link_not_followed"
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ABSOLUTE_RE = re.compile(r"^(?:/|[A-Za-z]:[\\/]|\\\\[^\\/])")
_EPOCH_RE = re.compile(r"\d{9,16}(?:\.\d+)?")
_DOC_CACHE = 4

Document = Callable[[Sequence[str]], Mapping[str, Any]]


# -- companion files -------------------------------------------------------------------
def read_companion(path: Path) -> tuple[dict[str, Any] | None, str]:
    """``(object, status)`` of a small companion JSON file; never follows a link.

    Status: ``ok``, ``missing``, ``link_not_followed``, ``not_a_file``, ``oversized``,
    ``unreadable``, ``invalid_json`` or ``not_an_object``. Only an ``ok`` read returns
    the object; the caller keeps allow-listed keys and drops the rest.
    """
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "unreadable"
    if stat.S_ISLNK(st.st_mode):
        return None, LINK
    if not stat.S_ISREG(st.st_mode):
        return None, "not_a_file"
    if st.st_size > MAX_COMPANION_BYTES:
        return None, "oversized"
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
             | getattr(os, "O_BINARY", 0))
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        return None, LINK if exc.errno == errno.ELOOP else "unreadable"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "not_a_file"
        chunks: list[bytes] = []
        remaining = MAX_COMPANION_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 65536))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError:
        return None, "unreadable"
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if len(data) > MAX_COMPANION_BYTES:
        return None, "oversized"
    try:
        loaded = json.loads(data)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None, "invalid_json"
    if not isinstance(loaded, dict):
        return None, "not_an_object"
    return loaded, "ok"


def workspace_value(value: Any) -> str | None:
    """An absolute local workspace path (POSIX, drive or UNC), else ``None``."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (not text or len(text) > MAX_PATH_CHARS or _CONTROL_RE.search(text)
            or not _ABSOLUTE_RE.match(text)):
        return None
    return text


def time_value(value: Any) -> str | None:
    """An ISO-8601 time or an epoch number/string as ISO text, else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return iso_ts(value) if value > 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 64 or _CONTROL_RE.search(text):
        return None
    if _EPOCH_RE.fullmatch(text):
        return iso_ts(text)
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return text


def label_value(value: Any, max_chars: int = 64) -> str | int | None:
    """A short scalar label (an int, or a bounded single-line string), else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if -(2**31) <= value < 2**31 else None
    if isinstance(value, str):
        text = value.strip()
        if text and len(text) <= max_chars and not _CONTROL_RE.search(text):
            return text
    return None


def time_order(value: Any) -> datetime | None:
    """Comparable UTC time of an ISO string (``None`` when absent or unparsable)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


# -- composite snapshots ---------------------------------------------------------------
def is_derived(rel: str) -> bool:
    return rel == DERIVED_DIR or rel.startswith(DERIVED_DIR + "/")


def document_bytes(document: Mapping[str, Any]) -> bytes:
    body = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return body.encode("utf-8") + b"\n"


def _base_entries(base: Snapshot) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = read_manifest(base.path)
    entries: list[dict[str, Any]] = []
    for entry in manifest.get("files", []):
        rel = entry.get("rel") if isinstance(entry, dict) else None
        size = entry.get("byte_length") if isinstance(entry, dict) else None
        if (not is_safe_rel(rel) or is_derived(str(rel)) or not is_sha256(entry.get("sha256"))
                or not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise SnapshotDamagedError(
                "the frozen log snapshot lists an unusable member",
                details={"store_id": base.store_id, "snapshot_id": base.snapshot_id})
        entries.append(dict(entry))
    return manifest, entries


def _link_or_copy(source: Path, dest: Path, entry: Mapping[str, Any]) -> None:
    try:
        os.link(source, dest)
        return
    except OSError:
        pass
    shutil.copyfile(source, dest)
    if not content_matches(dest, int(entry["byte_length"]), str(entry["sha256"])):
        raise SnapshotDamagedError(
            "a frozen log changed while the composite snapshot was built",
            details={"member": str(entry["rel"])})


def _verify(final: Path, base: Snapshot, expected: Sequence[Mapping[str, Any]],
            snapshot_id: str, store_id: str) -> None:
    """Prove an existing composite with this content address holds these exact bytes."""
    try:
        data: dict[str, Any] | None = read_manifest(final)
    except (OSError, ValueError):
        data = None
    want = {str(e["rel"]): (e["sha256"], e["byte_length"]) for e in expected}
    files = data.get("files") if isinstance(data, dict) else None
    listed = {
        item.get("rel"): (item.get("sha256"), item.get("byte_length"))
        for item in (files if isinstance(files, list) else []) if isinstance(item, dict)
    }
    damaged = (
        data is None or data.get("format") != COMPOSITE_FORMAT
        or data.get("snapshot_id") != snapshot_id or data.get("store_id") != store_id
        or listed != want or len(files or []) != len(want)
    )
    bad = 0
    base_files = Path(base.path) / FILES_DIR
    for rel, (sha, size) in ([] if damaged else want.items()):
        path = final / FILES_DIR / rel
        try:
            st = os.stat(path, follow_symlinks=False)
        except OSError:
            bad += 1
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_size != size:
            bad += 1
            continue
        try:
            twin = os.stat(base_files / rel, follow_symlinks=False)
            same = (twin.st_dev, twin.st_ino) == (st.st_dev, st.st_ino)
        except OSError:
            same = False
        if not same and not content_matches(path, int(size), str(sha)):
            bad += 1
    if damaged or bad:
        raise SnapshotDamagedError(
            f"existing snapshot {snapshot_id} does not hold the bytes it is named for; it "
            "was left untouched (move it aside to let the store be snapshotted again)",
            details={"store_id": store_id, "snapshot_id": snapshot_id, "path": str(final),
                     "manifest_ok": not damaged, "mismatched_members": bad})


def _build(final: Path, base: Snapshot, manifest: Mapping[str, Any],
           entries: Sequence[dict[str, Any]], derived: dict[str, Any], data: bytes,
           snapshot_id: str, store_id: str, watermark: Mapping[str, Any]) -> None:
    target = final.parent
    staging = staging_dir(target)
    try:
        files_root = staging / FILES_DIR
        files_root.mkdir()
        base_files = Path(base.path) / FILES_DIR
        listed: list[dict[str, Any]] = []
        for entry in entries:
            dest = files_root / str(entry["rel"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(base_files / str(entry["rel"]), dest, entry)
            st = os.stat(dest, follow_symlinks=False)
            listed.append({**entry, "frozen_ino": st.st_ino, "frozen_mtime_ns": st.st_mtime_ns})
        dest = files_root / DERIVED_REL
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        st = os.stat(dest, follow_symlinks=False)
        listed.append({**derived, "frozen_ino": st.st_ino, "frozen_mtime_ns": st.st_mtime_ns})
        write_manifest(staging, {
            "format": COMPOSITE_FORMAT, "snapshot_id": snapshot_id, "store_id": store_id,
            "source_name": manifest.get("source_name"), "base_snapshot": base.snapshot_id,
            "files": listed, "watermark": dict(watermark),
        })
        if place(staging, final):
            make_read_only(final)
        else:
            _verify(final, base, [*entries, derived], snapshot_id, store_id)
    finally:
        if staging.exists():
            remove_tree(staging)


def freeze_composite(
    spec: SnapshotSpec, *, patterns: Sequence[str], admit: Callable[[str], bool],
    document: Document,
) -> Snapshot:
    """Freeze the admitted logs of ``spec`` and bind ``document(frozen rels)`` to them.

    ``admit(rel)`` is the structural admission predicate (it must already include the
    configured exclusion and restricted-workspace filter); ``document`` receives the
    relative paths of the frozen logs and returns the metadata document (allow-listed
    values only). Raises like :func:`aitopsy.snapshot.freeze_path`.
    """
    target = Path(spec.target_dir)
    base = freeze_path(spec.source_path, target, store_id=spec.store_id, patterns=patterns,
                       path_filter=admit)
    manifest, entries = _base_entries(base)
    data = document_bytes(document([str(e["rel"]) for e in entries]))
    doc_sha = hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256(
        f"{COMPOSITE_FORMAT}\n{base.digest}\n{DERIVED_REL}\0{doc_sha}\n".encode()
    ).hexdigest()
    snapshot_id = snapshot_id_for(spec.store_id, digest)
    derived = {"rel": DERIVED_REL, "byte_length": len(data), "line_count": 1,
               "partial_tail_bytes": 0, "sha256": doc_sha, "derived": COMPOSITE_FORMAT}
    size = int(base.size_bytes) + len(data)
    watermark = {**base.watermark, "files": len(entries) + 1, "bytes": size,
                 "derived_members": 1, "base_snapshot": base.snapshot_id}
    final = target / snapshot_id
    if final.exists():
        _verify(final, base, [*entries, derived], snapshot_id, spec.store_id)
    else:
        _build(final, base, manifest, entries, derived, data, snapshot_id, spec.store_id,
               watermark)
    return Snapshot(
        snapshot_id=snapshot_id, store_id=spec.store_id, method=SnapshotMethod.FILE_COPY,
        path=str(final), digest=digest, size_bytes=size, created_at=utc_now_iso(),
        quick_check_ok=None, watermark=watermark,
    )


def load_document(frozen: Path | None) -> dict[str, Any]:
    """The frozen metadata document (``{}`` when the snapshot has none).

    A document that is present but unreadable raises: chats are never decoded with
    silently missing metadata.
    """
    if frozen is None:
        return {}
    loaded = load_json(frozen, max_bytes=MAX_DOCUMENT_BYTES)
    if not isinstance(loaded, dict):
        raise ValueError("the snapshot's session metadata document is not an object")
    return loaded


class DocumentCache:
    """A few recent snapshots' decoded documents and indexes (keyed by identity)."""

    __slots__ = ("_items",)

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], Any] = {}

    def get(self, snapshot: Snapshot, build: Callable[[], Any]) -> Any:
        key = (snapshot.snapshot_id, snapshot.path)
        if key not in self._items:
            if len(self._items) >= _DOC_CACHE:
                self._items.clear()
            self._items[key] = build()
        return self._items[key]


def refusals(document: Mapping[str, Any]) -> list[str]:
    """``"<rel>: <reason>"`` for every member the snapshot refused to follow or read."""
    out: list[str] = []
    for item in document.get("refused") or ():
        if isinstance(item, dict) and isinstance(item.get("rel"), str) and isinstance(
                item.get("reason"), str):
            out.append(f"{item['rel']}: {item['reason']}")
    return out


def sorted_entries(directory: str | os.PathLike[str]) -> list[os.DirEntry[str]]:
    """Entries of ``directory`` sorted by name (``[]`` when it cannot be listed)."""
    try:
        with os.scandir(directory) as handle:
            return sorted(handle, key=lambda e: e.name)
    except OSError:
        return []


__all__ = [
    "COMPOSITE_FORMAT",
    "DERIVED_DIR",
    "DERIVED_REL",
    "LINK",
    "MAX_COMPANION_BYTES",
    "DocumentCache",
    "document_bytes",
    "freeze_composite",
    "is_derived",
    "label_value",
    "load_document",
    "read_companion",
    "refusals",
    "sorted_entries",
    "time_order",
    "time_value",
    "workspace_value",
]
