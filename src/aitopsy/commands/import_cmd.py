"""``aitopsy import-export <path> | --scan-drops``: stage and register an official web-app export.

Archives (zip / tar) go through :func:`aitopsy.snapshot.unpack_archive`, which
enforces traversal, zip-bomb, and size bounds. A bare ``.json`` export is copied
into a content-addressed snapshot directory under the inbox.

The registered ``store_id`` is the *canonical* one the inbox scanner derives for the
same staged directory (``store_id_for(adapter_id, staged_path)``), so a later
``plan-run`` upserts this very row instead of registering a duplicate store.
Registration is idempotent: the staged directory name is a pure function of the
archive digest, so re-importing the same file reports ``already_registered``.
"""

from __future__ import annotations

import argparse
import json
import lzma
import shutil
import tarfile
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.commands._common import board
from aitopsy.discovery.roots import EXPORT_DROP_DIRS, configured_filter, home_roots, resolve_roots
from aitopsy.domain.source import Snapshot, SnapshotMethod
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.snapshot import UnpackLimits, detect_export_provider, frozen_files, unpack_archive
from aitopsy.snapshot._common import (
    CHUNK,
    make_read_only,
    place,
    remove_tree,
    sha256_file,
    snapshot_id_for,
    staging_dir,
)
from aitopsy.sources._exports import MAX_PEEK_MEMBERS, PEEK_BYTES, dir_provider, provider_from_peek
from aitopsy.sources._util import store_id_for
from aitopsy.sources.export_decoders import is_main_file
from aitopsy.sources.registry import BUILTIN_ADAPTERS, builtin_adapter

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

PROVIDERS = ("chatgpt", "claude", "grok", "gemini", "perplexity")
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
_PENDING_SUFFIXES = (".crdownload", ".part", ".partial", ".download", ".tmp")


def staging_key(digest: str) -> str:
    """Digest-only key naming the staged snapshot directory (stable across re-imports)."""
    return "export-" + digest[:16]


def canonical_store_id(adapter_id: str, staged_path: str | Path) -> str:
    """The store id the inbox scanner assigns to ``staged_path`` (shared identity)."""
    return store_id_for(adapter_id, staged_path)


def adapter_for(provider: str | None) -> str:
    candidate = f"{provider}_export" if provider else ""
    return candidate if candidate in BUILTIN_ADAPTERS else "generic_export"


def _stage_json(source: Path, target: Path, store_id: str, digest: str) -> Snapshot:
    snapshot_id = snapshot_id_for(store_id, digest)
    final = target / snapshot_id
    files = final / "files"
    if not final.exists():
        files.mkdir(parents=True)
        shutil.copyfile(source, files / source.name)
        manifest = {
            "format": "aitopsy.file.v1",
            "snapshot_id": snapshot_id,
            "store_id": store_id,
            "source_name": source.name,
            "files": [{"rel": source.name, "byte_length": source.stat().st_size, "sha256": digest}],
        }
        (final / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return Snapshot(
        snapshot_id, store_id, SnapshotMethod.FILE_COPY, str(final), digest,
        source.stat().st_size, utc_now_iso(),
        watermark={"members": 1, "provider": detect_export_provider([source.name])},
    )


def _stage(source: Path, target: Path, store_id: str, digest: str) -> Snapshot:
    name = source.name.lower()
    if name.endswith(".json"):
        return _stage_json(source, target, store_id, digest)
    if not name.endswith(_ARCHIVE_SUFFIXES):
        raise UsageError(
            f"unsupported export format: {source.name}",
            details={"path": str(source), "accepted": [*_ARCHIVE_SUFFIXES, ".json"]},
        )
    return unpack_archive(source, target, store_id=store_id)


def _export_name(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(".json") and (
        Path(lower).name.startswith("conversations") or is_main_file("perplexity", lower)
        or is_main_file("gemini", lower) or bool(detect_export_provider([lower]))
    )


def _drop_candidate(source: Path) -> bool:
    """Preflight signatures without extracting unrelated downloads."""
    name = source.name.lower()
    if name.endswith(".json"):
        with source.open("rb") as handle:
            return _export_name(name) or bool(provider_from_peek(handle.read(PEEK_BYTES)))
    limits = UnpackLimits()
    if name.endswith(".zip"):
        with zipfile.ZipFile(source) as archive:
            if len(archive.infolist()) > limits.max_members:
                raise UsageError("too many archive members")
            jsons = [i for i in archive.infolist() if i.filename.lower().endswith(".json")]
            if any(_export_name(i.filename) for i in jsons):
                return True
            for info in jsons[:MAX_PEEK_MEMBERS]:
                with archive.open(info) as handle:
                    if provider_from_peek(handle.read(PEEK_BYTES)):
                        return True
            return False

    # tarfile accepts a missing end marker and can stop before gzip verifies its
    # trailer. A browser may still be writing those bytes under the final name.
    found = False
    peeked = 0
    max_payload = min(limits.max_total_bytes, max(
        limits.ratio_floor_bytes, source.stat().st_size * limits.max_ratio,
    ))
    with tarfile.open(source, "r:" if name.endswith(".tar") else "r:gz") as archive:
        declared = 0
        for index, member in enumerate(archive):
            declared += member.size
            if (index >= limits.max_members or member.size > limits.max_member_bytes
                    or declared > max_payload):
                raise UsageError("archive exceeds scan bounds")
            if found or not member.isfile() or not member.name.lower().endswith(".json"):
                continue
            if _export_name(member.name):
                found = True
            elif peeked < MAX_PEEK_MEMBERS:
                peeked += 1
                with archive.extractfile(member) as handle:
                    found = bool(provider_from_peek(handle.read(PEEK_BYTES)))
        archive.fileobj.seek(archive.offset)
        tail = archive.fileobj.read(CHUNK + 1)
        if (not 2 * tarfile.BLOCKSIZE <= len(tail) <= CHUNK
                or len(tail) % tarfile.BLOCKSIZE or any(tail)):
            raise UsageError("incomplete tar archive")
    return found


def _verified_drop(source: Path, inbox: Path, key: str, digest: str) -> Snapshot:
    """Decode in private scratch space. A failed scan must leave no discoverable store."""
    scratch = staging_dir(inbox)
    try:
        snap = _stage(source, scratch, key, digest)
        root = Path(snap.path)
        if snap.digest != digest or sha256_file(source) != digest:
            raise UsageError("download changed while staging")
        provider = snap.watermark.get("provider") or dir_provider(root / "files")
        if not provider and any(is_main_file("perplexity", n) for n, _ in frozen_files(snap)):
            provider = "perplexity"
        if provider not in PROVIDERS:
            raise UsageError("unrecognized export")
        manifest = builtin_adapter(adapter_for(provider)).manifest(snap)
        if manifest.unreadable or not manifest.chats:
            raise UsageError("no complete readable export")
        final = inbox / snap.snapshot_id
        if final.is_symlink() or final.exists() or not place(root, final):
            raise UsageError("inbox snapshot already exists without registration")
        make_read_only(final)
        return replace(snap, path=str(final), watermark={**snap.watermark, "provider": provider})
    finally:
        remove_tree(scratch)


def _import_one(
    source: Path, ctx: CommandContext, *, provider: str | None = None, scan: bool = False,
) -> dict[str, Any]:
    digest = sha256_file(source)
    key = staging_key(digest)
    inbox = ctx.paths.state_dir / "inbox"
    expected = inbox / snapshot_id_for(key, digest)
    with board(ctx) as conn:
        existing = conn.execute(
            "SELECT s.store_id, s.adapter_id, n.snapshot_id, n.path FROM source_stores s "
            "LEFT JOIN snapshots n ON n.store_id = s.store_id "
            "WHERE s.root_path = ? OR s.store_id = ? ORDER BY n.created_at LIMIT 1",
            (str(expected), key),
        ).fetchone()
        if existing is not None:
            return {
                "already_registered": True,
                "store_id": existing["store_id"],
                "adapter_id": existing["adapter_id"],
                "snapshot_id": existing["snapshot_id"],
                "path": existing["path"],
            }
        staged = (_verified_drop(source, inbox, key, digest) if scan
                  else _stage(source, inbox, key, digest))
        # A renamed JSON (plain or archived) can lack a filename signature. Use
        # the same bounded content probe as discovery before deriving its store ID.
        provider = (provider or staged.watermark.get("provider")
                    or dir_provider(Path(staged.path)))
        staged.watermark["provider"] = provider
        adapter_id = adapter_for(provider)
        store_id = canonical_store_id(adapter_id, staged.path)
        now = utc_now_iso()
        meta = {
            "provider": provider,
            "source_name": source.name,
            "archive_sha256": digest,
            "staging_key": key,
        }
        with immediate(conn):
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "fingerprint, discovered_at, metadata_json) VALUES (?, ?, ?, 'web_export', "
                "'READY', ?, ?, ?)",
                (
                    store_id,
                    adapter_id,
                    staged.path,
                    digest,
                    now,
                    json.dumps(meta, sort_keys=True),
                ),
            )
            conn.execute(
                "INSERT INTO snapshots (snapshot_id, store_id, method, path, digest, size_bytes, "
                "watermark_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    staged.snapshot_id,
                    store_id,
                    staged.method.value,
                    staged.path,
                    digest,
                    staged.size_bytes,
                    json.dumps(staged.watermark, sort_keys=True, default=str),
                    now,
                ),
            )
    return {
        "already_registered": False,
        "store_id": store_id,
        "adapter_id": adapter_id,
        "provider": provider,
        "snapshot_id": staged.snapshot_id,
        "path": staged.path,
        "members": staged.watermark.get("members"),
        "next": "aitopsy plan-run --json",
    }


def _scan_drops(ctx: CommandContext) -> dict[str, int]:
    roots = resolve_roots(ctx.config.sources)
    allowed = configured_filter(roots, ctx.config)
    counts = {"scanned_dirs": 0, "imported": 0, "already_registered": 0, "skipped_incomplete": 0}
    for home in home_roots(roots):
        for folder in EXPORT_DROP_DIRS:
            directory = Path(home) / folder
            if allowed.excludes(directory) or directory.is_symlink():
                continue
            try:
                entries = sorted(directory.iterdir())
            except OSError:
                continue
            counts["scanned_dirs"] += 1
            for source in entries:
                name = source.name.lower()
                if name.startswith(".") or not allowed.allows(source):
                    continue
                try:
                    if source.is_symlink():
                        continue
                    if name.endswith(_PENDING_SUFFIXES):
                        counts["skipped_incomplete"] += 1
                        continue
                    if not name.endswith((*_ARCHIVE_SUFFIXES, ".json")) or not source.is_file():
                        continue
                    if not _drop_candidate(source):
                        continue
                    result = _import_one(source, ctx, scan=True)
                except (UsageError, PolicyBlockedError, OSError, EOFError, ValueError,
                        tarfile.TarError, zipfile.BadZipFile, zlib.error, lzma.LZMAError,
                        RuntimeError):
                    counts["skipped_incomplete"] += 1
                    continue
                counts["already_registered" if result["already_registered"] else "imported"] += 1
    return counts


def run_import(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    provider = getattr(args, "provider", None)
    if getattr(args, "scan_drops", False):
        if args.path is not None or provider:
            raise UsageError("--scan-drops cannot be combined with a path or --provider")
        return _scan_drops(ctx)
    if not args.path:
        raise UsageError("provide an export path or --scan-drops")
    source = Path(args.path).expanduser()
    if not source.is_file():
        raise UsageError(f"export not found: {args.path}", details={"path": args.path})
    return _import_one(source, ctx, provider=provider)


__all__ = ["PROVIDERS", "adapter_for", "canonical_store_id", "run_import", "staging_key"]
