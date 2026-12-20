"""Deterministic, bounded ``.tar.gz`` sync bundle packing and hardened unpacking.

100% Python stdlib. Every unpacked member is verified against ``safe_member_name``
(no path traversal, no absolute paths, no drive letters, no Windows reserved names),
strictly allowlisted to ``telemetry.sqlite``, ``.telemetry.manifest.json``, and
``*.md``, and bounded against both compressed upload size and expanded byte size.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
import tarfile
from pathlib import Path, PurePosixPath

from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.snapshot.archive_unpack import safe_member_name
from aitopsy.telemetry import TELEMETRY_DB_NAME, TELEMETRY_MANIFEST_NAME

_SAFE_MACHINE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DASHED_IPV4_RE = re.compile(r"^(?:\d{1,3}-){3}\d{1,3}$")
_GEN_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_MAX_UPLOAD_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_EXPANDED_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_FILES = 50_000
_COPY_CHUNK = 64 * 1024


def validate_machine_name(machine: str) -> str:
    """Validate a safe machine folder name (matches ``telemetry.py`` rules)."""
    if (
        not isinstance(machine, str)
        or not _SAFE_MACHINE_RE.match(machine)
        or machine.isdigit()
        or _DASHED_IPV4_RE.fullmatch(machine)
    ):
        raise UsageError(f"invalid machine name: {machine!r}")
    return machine


def validate_generation_id(generation: str) -> str:
    """Validate a 64-hex SHA-256 generation identifier."""
    if not isinstance(generation, str) or not _GEN_RE.match(generation):
        raise UsageError(f"invalid generation id: {generation!r}")
    return generation


def _is_allowed_rel_path(rel: PurePosixPath, *, expected_lane: str) -> bool:
    parts = rel.parts
    if not parts:
        return False
    for p in parts:
        if ":" in p or p.endswith((".", " ")):
            return False
    if expected_lane == "open" and any(p.lower() in ("hidden", "private") for p in parts):
        return False
    if len(parts) == 1 and parts[0] in (TELEMETRY_DB_NAME, TELEMETRY_MANIFEST_NAME):
        return True
    return parts[-1].lower().endswith(".md")


class _BoundedDecompressReader(io.RawIOBase):
    """Stream wrapper that enforces a hard cap on decompressed tar bytes."""

    def __init__(self, inner: gzip.GzipFile, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self._read_bytes = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self._inner.read(size if size and size > 0 else _COPY_CHUNK)
        if not chunk:
            return b""
        self._read_bytes += len(chunk)
        if self._read_bytes > self._max_bytes:
            raise UsageError(
                f"decompressed sync bundle stream exceeds max_expanded_bytes ({self._max_bytes})"
            )
        return chunk


def pack_machine_dir(
    machine_dir: Path,
    *,
    expected_lane: str = "open",
    max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
) -> tuple[bytes, str]:
    """Pack one machine's lane directory into a deterministic ``.tar.gz`` bundle.

    Returns ``(bundle_bytes, sha256_hex)``. Symlinks and disallowed file extensions
    are never packed.
    """
    if expected_lane not in ("open", "hidden"):
        raise UsageError(f"unsupported lane: {expected_lane!r}")
    expanded = machine_dir.expanduser()
    if expanded.is_symlink():
        raise UsageError(f"symlinked machine directory refused: {machine_dir}")
    root = expanded.resolve()
    if not root.is_dir():
        raise UsageError(f"machine directory not found: {machine_dir}")

    files: list[tuple[PurePosixPath, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not (base / d).is_symlink()
            and (expected_lane != "open" or d.lower() not in ("hidden", "private"))
        )
        for name in sorted(filenames):
            p = base / name
            if p.is_symlink() or not p.is_file():
                continue
            rel = PurePosixPath(p.relative_to(root).as_posix())
            if _is_allowed_rel_path(rel, expected_lane=expected_lane):
                files.append((rel, p))

    files.sort(key=lambda item: item[0].as_posix())
    buf = io.BytesIO()
    total_expanded = 0
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel, src in files:
            size = src.stat().st_size
            total_expanded += size
            if total_expanded > max_expanded_bytes:
                raise UsageError(
                    f"machine bundle exceeds max_expanded_bytes ({max_expanded_bytes})"
                )
            info = tarfile.TarInfo(name=rel.as_posix())
            info.size = size
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with src.open("rb") as fh:
                tf.addfile(info, fh)

    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def unpack_machine_bundle(
    bundle_bytes: bytes,
    dest_dir: Path,
    *,
    expected_lane: str = "open",
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[str]:
    """Safely unpack a ``.tar.gz`` sync bundle into ``dest_dir``.

    Enforces upload cap, streaming expanded-byte cap, file count cap, zero symlinks/
    hardlinks/special files, ``safe_member_name`` traversal checks, and the strict
    allowlist (``telemetry.sqlite``, ``.telemetry.manifest.json``, ``*.md``).
    """
    if expected_lane not in ("open", "hidden"):
        raise UsageError(f"unsupported lane: {expected_lane!r}")
    if not bundle_bytes:
        raise UsageError("empty sync bundle")
    if len(bundle_bytes) > max_upload_bytes:
        raise UsageError(f"sync bundle exceeds max_upload_bytes ({max_upload_bytes})")

    dest = dest_dir.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    extracted: list[str] = []
    seen_paths: set[str] = set()
    total_expanded = 0
    total_members = 0
    # Bound the entire decompressed tar stream (headers + payloads) to defeat GNU
    # longname / PAX header bombs and million-directory bombs before memory grows.
    max_stream_bytes = max_expanded_bytes + max(65_536, min(max_expanded_bytes, 4 * 1024 * 1024))

    try:
        gz = gzip.GzipFile(fileobj=io.BytesIO(bundle_bytes), mode="rb")
        bounded = _BoundedDecompressReader(gz, max_stream_bytes)
        with gz, tarfile.open(fileobj=bounded, mode="r|") as tf:
            for member in tf:
                total_members += 1
                if total_members > max_files:
                    raise UsageError(f"sync bundle exceeds max_files ({max_files})")
                if len(member.name) > 512 or len(member.pax_headers) > 16:
                    raise UsageError("sync bundle member header exceeds safety limits")
                if member.isdir():
                    try:
                        safe_dir_str = safe_member_name(member.name)
                    except PolicyBlockedError as exc:
                        raise UsageError(
                            f"unsafe directory path in sync bundle: {member.name!r}"
                        ) from exc
                    safe_dir = PurePosixPath(safe_dir_str)
                    if expected_lane == "open" and any(
                        p.lower() in ("hidden", "private") for p in safe_dir.parts
                    ):
                        raise UsageError(
                            f"disallowed directory in open bundle: {member.name!r}"
                        )
                    tf.members.clear()
                    continue

                if not member.isreg():
                    raise UsageError(
                        "non-regular member refused in sync bundle "
                        f"(symlinks/links/devices forbidden): {member.name!r}"
                    )

                try:
                    rel_posix = safe_member_name(member.name)
                except PolicyBlockedError as exc:
                    raise UsageError(
                        f"unsafe member path in sync bundle: {member.name!r}"
                    ) from exc
                safe_rel = PurePosixPath(rel_posix)
                norm_key = "/".join(p.rstrip(". ").casefold() for p in safe_rel.parts)
                if norm_key in seen_paths:
                    raise UsageError(
                        f"duplicate or case-colliding member in sync bundle: {rel_posix!r}"
                    )
                seen_paths.add(norm_key)

                if not _is_allowed_rel_path(safe_rel, expected_lane=expected_lane):
                    raise UsageError(f"disallowed file in sync bundle: {rel_posix!r}")
                if member.size < 0 or total_expanded + member.size > max_expanded_bytes:
                    raise UsageError(
                        f"sync bundle exceeds max_expanded_bytes ({max_expanded_bytes})"
                    )

                target = (dest / Path(*safe_rel.parts)).resolve()
                if not target.is_relative_to(dest):
                    raise UsageError(f"member escapes destination directory: {rel_posix!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if os.name == "posix":
                    with _suppress_oserror():
                        os.chmod(target.parent, 0o700)

                src_stream = tf.extractfile(member)
                if src_stream is None:
                    raise UsageError(f"unreadable member in sync bundle: {rel_posix!r}")

                with src_stream, target.open("wb") as out:
                    while True:
                        chunk = src_stream.read(_COPY_CHUNK)
                        if not chunk:
                            break
                        total_expanded += len(chunk)
                        if total_expanded > max_expanded_bytes:
                            raise UsageError(
                                f"sync bundle exceeds max_expanded_bytes ({max_expanded_bytes})"
                            )
                        out.write(chunk)
                if os.name == "posix":
                    with _suppress_oserror():
                        os.chmod(target, 0o600)
                extracted.append(rel_posix)
                tf.members.clear()
    except UsageError:
        raise
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, OSError) as exc:
        raise UsageError(f"invalid tar.gz sync bundle: {exc}") from exc

    return extracted


class _suppress_oserror:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> bool:
        return exc_type is not None and issubclass(exc_type, OSError)


__all__ = [
    "DEFAULT_MAX_EXPANDED_BYTES",
    "DEFAULT_MAX_FILES",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "pack_machine_dir",
    "unpack_machine_bundle",
    "validate_generation_id",
    "validate_machine_name",
]
