"""Hostile-input-safe unpacking of official web-export archives (.zip, .tar.gz, .tgz).

Exports from ChatGPT, Claude, Grok, Gemini (Takeout), and Perplexity arrive as user
downloads and are treated as untrusted. Every member is validated *before* any
byte is written, and again while streaming:

* path traversal: absolute paths, drive letters, UNC prefixes, ``..`` components,
  NUL bytes, and names that normalize outside the destination are rejected;
* symlinks, hardlinks, devices, and FIFOs are rejected (no symlink escape);
* zip bombs: member count, per-member and total uncompressed bytes, and the
  per-member / whole-archive compression ratio are bounded, and actual streamed
  bytes are counted (header sizes are never trusted).

Violations raise :class:`~aitopsy.errors.PolicyBlockedError` (exit 6) with a stable
``reason``; unreadable or unsupported files raise :class:`~aitopsy.errors.UsageError`.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tarfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.snapshot._common import (
    CHUNK,
    FILES_DIR,
    make_read_only,
    place,
    remove_tree,
    sha256_file,
    snapshot_id_for,
    staging_dir,
    utc_now_iso,
    write_manifest,
)

TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar")


@dataclass(frozen=True, slots=True)
class UnpackLimits:
    max_members: int = 50_000
    max_member_bytes: int = 8 * 1024**3
    max_total_bytes: int = 16 * 1024**3
    max_ratio: float = 200.0
    ratio_floor_bytes: int = 1024**2  # tiny members may compress extremely well


# Member-name signatures of official exports (lower-cased basename sets / suffixes; a
# compiled pattern is searched in each lower-cased member path), strongest evidence first:
# a provider-unique file name or conversation files beside a provider's own metadata.
_Needle = str | re.Pattern[str]
_PROVIDER_SIGNATURES: tuple[tuple[str, tuple[_Needle, ...]], ...] = (
    ("grok", ("prod-grok-backend.json",)),
    ("gemini", ("gemini apps/myactivity.json",)),
    ("gemini", ("gemini apps/myactivity.html",)),
    ("perplexity", ("perplexity", "threads.json")),
    ("chatgpt", ("conversations.json", "chat.html")),
    ("chatgpt", ("conversations.json", "message_feedback.json")),
    ("chatgpt", ("conversations.json", "shared_conversations.json")),
    ("chatgpt", ("conversations-000.json", "chat.html")),
    ("chatgpt", ("conversations-000.json", "message_feedback.json")),
    ("chatgpt", ("conversations-000.json", "shared_conversations.json")),
    ("chatgpt", ("conversations-000.json", "export_manifest.json")),
    ("claude", ("conversations.json", "users.json")),
    ("claude", ("conversations.json", "projects.json")),
)
# Numbered parts without a base file, still provider-specific: Grok's own file name, or
# numbered conversation parts beside Claude's metadata. They decide only when no signature
# above matches, and only when they point at a single provider (no guess between two).
_GROK_PART = re.compile(r"prod-grok-backend-\d+\.json$")
_CONVERSATION_PART = re.compile(r"(?:^|/)conversations-\d+\.json$")
_NUMBERED_SIGNATURES: tuple[tuple[str, tuple[_Needle, ...]], ...] = (
    ("claude", (_CONVERSATION_PART, "users.json")),
    ("claude", (_CONVERSATION_PART, "projects.json")),
    ("grok", (_GROK_PART,)),
)
# Bare numbered conversation parts are ChatGPT's sharded layout but carry no provider
# metadata: the weakest evidence, consulted last.
_WEAK_SIGNATURES: tuple[tuple[str, tuple[_Needle, ...]], ...] = (
    ("chatgpt", ("conversations-000.json", "conversations-001.json")),
)


def _block(reason: str, message: str, **details: Any) -> PolicyBlockedError:
    return PolicyBlockedError(message, details={"reason": reason, **details})


def safe_member_name(name: str) -> str:
    """Validate an archive member name and return its normalized relative POSIX path."""
    if not name or "\x00" in name:
        raise _block("invalid_member_name", "archive member has an empty or NUL name")
    text = name.replace("\\", "/")
    if text.startswith("/") or text.startswith("//") or (len(text) > 1 and text[1] == ":"):
        raise _block(
            "absolute_path", f"archive member uses an absolute path: {name!r}", member=name
        )
    parts = [p for p in PurePosixPath(text).parts if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise _block("path_traversal", f"archive member escapes destination: {name!r}", member=name)
    if not parts:
        raise _block("invalid_member_name", f"archive member has no usable path: {name!r}")
    return "/".join(parts)


def _check_ratio(name: str, size: int, packed: int, limits: UnpackLimits) -> None:
    if size > limits.ratio_floor_bytes and size / max(packed, 1) > limits.max_ratio:
        raise _block(
            "compression_ratio",
            f"archive member {name!r} exceeds the {limits.max_ratio:g}:1 compression bound",
            member=name,
            ratio=round(size / max(packed, 1), 1),
        )


@dataclass(slots=True)
class _Member:
    rel: str
    size: int
    is_dir: bool
    opener: Any


def _zip_members(zf: zipfile.ZipFile, limits: UnpackLimits) -> list[_Member]:
    infos = zf.infolist()
    if len(infos) > limits.max_members:
        raise _block("too_many_members", f"archive has more than {limits.max_members} members")
    members: list[_Member] = []
    total = 0
    for info in infos:
        rel = safe_member_name(info.filename)
        mode = (info.external_attr >> 16) & 0xFFFF
        if mode and stat.S_ISLNK(mode):
            raise _block("symlink_member", f"archive member is a symlink: {info.filename!r}")
        if info.is_dir():
            members.append(_Member(rel, 0, True, None))
            continue
        if info.file_size > limits.max_member_bytes:
            raise _block("member_too_large", f"archive member too large: {info.filename!r}")
        _check_ratio(info.filename, info.file_size, info.compress_size, limits)
        total += info.file_size
        members.append(_Member(rel, info.file_size, False, lambda i=info: zf.open(i)))
    if total > limits.max_total_bytes:
        raise _block("total_too_large", f"archive expands beyond {limits.max_total_bytes} bytes")
    return members


def _tar_members(tf: tarfile.TarFile, limits: UnpackLimits) -> list[_Member]:
    members: list[_Member] = []
    total = 0
    for index, info in enumerate(tf):
        if index >= limits.max_members:
            raise _block("too_many_members", f"archive has more than {limits.max_members} members")
        rel = safe_member_name(info.name)
        if info.issym() or info.islnk():
            raise _block("symlink_member", f"archive member is a link: {info.name!r}")
        if info.isdir():
            members.append(_Member(rel, 0, True, None))
            continue
        if not info.isfile():
            raise _block("special_member", f"archive member is not a regular file: {info.name!r}")
        if info.size > limits.max_member_bytes:
            raise _block("member_too_large", f"archive member too large: {info.name!r}")
        total += info.size
        members.append(_Member(rel, info.size, False, lambda i=info: tf.extractfile(i)))
    if total > limits.max_total_bytes:
        raise _block("total_too_large", f"archive expands beyond {limits.max_total_bytes} bytes")
    return members


def _stream(member: _Member, dest: Path, budget: list[int], limits: UnpackLimits) -> str:
    digest = hashlib.sha256()
    written = 0
    handle: IO[bytes] | None = member.opener()
    if handle is None:
        raise UsageError(f"cannot read archive member {member.rel!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with handle, dest.open("xb") as out:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            written += len(chunk)
            budget[0] += len(chunk)
            if written > member.size or written > limits.max_member_bytes:
                raise _block("size_mismatch", f"member {member.rel!r} expands past its header size")
            if budget[0] > limits.max_total_bytes:
                raise _block("total_too_large", "archive expands beyond the total byte bound")
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _open_archive(path: Path) -> tuple[str, Any]:
    lower = path.name.lower()
    try:
        if zipfile.is_zipfile(path):
            return "zip", zipfile.ZipFile(path)
        if lower.endswith(TAR_SUFFIXES) or tarfile.is_tarfile(path):
            return "tar", tarfile.open(path, mode="r:*")
    except (OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
        raise UsageError(f"unreadable archive {path}: {exc}", details={"path": str(path)}) from exc
    raise UsageError(f"unsupported archive format: {path}", details={"path": str(path)})


def list_member_names(archive: str | os.PathLike[str], *, limit: int = 5_000) -> list[str]:
    """Return (validated-name-agnostic) member names without extracting anything."""
    path = Path(archive)
    kind, handle = _open_archive(path)
    with handle:
        if kind == "zip":
            return [i.filename for i in handle.infolist()[:limit]]
        names: list[str] = []
        for info in handle:
            names.append(info.name)
            if len(names) >= limit:
                break
        return names


def detect_export_provider(names: list[str] | Iterator[str]) -> str | None:
    """Identify the export provider from member (or file) names, or ``None``.

    Names only, never content. Strong signatures decide first (the first whose every
    needle occurs); then numbered layouts that point at exactly one provider; bare
    numbered conversation parts last. Anything else, including numbered layouts of two
    providers at once, stays unidentified rather than guessed.
    """
    lowered = [n.replace("\\", "/").lower() for n in names]
    basenames = {n.rsplit("/", 1)[-1] for n in lowered}

    def found(needle: _Needle) -> bool:
        if isinstance(needle, re.Pattern):
            return any(needle.search(n) for n in lowered)
        return needle in basenames or any(n.endswith(needle) or needle in n for n in lowered)

    def matching(signatures: tuple[tuple[str, tuple[_Needle, ...]], ...]) -> Iterator[str]:
        return (p for p, needles in signatures if all(found(needle) for needle in needles))

    strong = next(matching(_PROVIDER_SIGNATURES), None)
    if strong is not None:
        return strong
    numbered = set(matching(_NUMBERED_SIGNATURES))
    if numbered:
        return numbered.pop() if len(numbered) == 1 else None
    return next(matching(_WEAK_SIGNATURES), None)


def unpack_archive(
    archive: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    *,
    store_id: str,
    limits: UnpackLimits | None = None,
) -> Snapshot:
    """Validate and extract ``archive`` into a content-addressed snapshot directory."""
    lim = limits or UnpackLimits()
    path = Path(archive)
    if not path.is_file():
        raise UsageError(f"archive does not exist: {path}", details={"path": str(path)})
    archive_bytes = path.stat().st_size
    archive_digest = sha256_file(path)
    kind, handle = _open_archive(path)
    target = Path(target_dir)
    staging = staging_dir(target)
    try:
        with handle:
            members = _zip_members(handle, lim) if kind == "zip" else _tar_members(handle, lim)
            declared = sum(m.size for m in members)
            if (
                declared > lim.ratio_floor_bytes
                and declared / max(archive_bytes, 1) > lim.max_ratio
            ):
                raise _block("compression_ratio", "archive exceeds the whole-archive ratio bound")
            files_root = staging / FILES_DIR
            files_root.mkdir()
            budget = [0]
            entries: list[dict[str, Any]] = []
            seen: set[str] = set()
            for member in members:
                dest = files_root / member.rel
                if not dest.resolve().is_relative_to(files_root.resolve()):
                    raise _block("path_traversal", f"member resolves outside: {member.rel!r}")
                if member.is_dir:
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                if member.rel in seen:
                    raise _block("duplicate_member", f"duplicate archive member {member.rel!r}")
                seen.add(member.rel)
                digest = _stream(member, dest, budget, lim)
                entries.append(
                    {"rel": member.rel, "byte_length": dest.stat().st_size, "sha256": digest}
                )
        provider = detect_export_provider([e["rel"] for e in entries])
        snapshot_id = snapshot_id_for(store_id, archive_digest)
        watermark = {
            "members": len(entries),
            "bytes": budget[0],
            "archive_bytes": archive_bytes,
            "archive_sha256": archive_digest,
            "archive_kind": kind,
            "provider": provider,
        }
        write_manifest(
            staging,
            {
                "format": "aitopsy.archive.v1",
                "snapshot_id": snapshot_id,
                "store_id": store_id,
                "source_name": path.name,
                "files": entries,
                "watermark": watermark,
            },
        )
        final = target / snapshot_id
        if place(staging, final):
            make_read_only(final)
    finally:
        if staging.exists():
            remove_tree(staging)
    return Snapshot(
        snapshot_id=snapshot_id,
        store_id=store_id,
        method=SnapshotMethod.ARCHIVE_MEMBER,
        path=str(final),
        digest=archive_digest,
        size_bytes=budget[0],
        created_at=utc_now_iso(),
        quick_check_ok=None,
        watermark=watermark,
    )


__all__ = [
    "UnpackLimits",
    "detect_export_provider",
    "list_member_names",
    "safe_member_name",
    "unpack_archive",
]
