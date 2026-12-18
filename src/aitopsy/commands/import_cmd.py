"""``aitopsy import-export <path>``: stage and register an official web-app export.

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
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.commands._common import board
from aitopsy.errors import UsageError
from aitopsy.snapshot import detect_export_provider, unpack_archive
from aitopsy.snapshot._common import sha256_file, snapshot_id_for
from aitopsy.sources._exports import dir_provider
from aitopsy.sources._util import store_id_for
from aitopsy.sources.registry import BUILTIN_ADAPTERS

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

PROVIDERS = ("chatgpt", "claude", "grok", "gemini", "perplexity")
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")


def staging_key(digest: str) -> str:
    """Digest-only key naming the staged snapshot directory (stable across re-imports)."""
    return "export-" + digest[:16]


def canonical_store_id(adapter_id: str, staged_path: str | Path) -> str:
    """The store id the inbox scanner assigns to ``staged_path`` (shared identity)."""
    return store_id_for(adapter_id, staged_path)


def adapter_for(provider: str | None) -> str:
    candidate = f"{provider}_export" if provider else ""
    return candidate if candidate in BUILTIN_ADAPTERS else "generic_export"


def _stage_json(source: Path, target: Path, store_id: str, digest: str) -> dict[str, Any]:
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
    return {
        "snapshot_id": snapshot_id,
        "method": "file_copy",
        "path": str(final),
        "size_bytes": source.stat().st_size,
        "watermark": {"members": 1, "provider": detect_export_provider([source.name])},
    }


def _stage(source: Path, target: Path, store_id: str, digest: str) -> dict[str, Any]:
    name = source.name.lower()
    if name.endswith(".json"):
        return _stage_json(source, target, store_id, digest)
    if not name.endswith(_ARCHIVE_SUFFIXES):
        raise UsageError(
            f"unsupported export format: {source.name}",
            details={"path": str(source), "accepted": [*_ARCHIVE_SUFFIXES, ".json"]},
        )
    snap = unpack_archive(source, target, store_id=store_id)
    return {
        "snapshot_id": snap.snapshot_id,
        "method": snap.method.value,
        "path": snap.path,
        "size_bytes": snap.size_bytes,
        "watermark": dict(snap.watermark),
    }


def run_import(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    source = Path(args.path).expanduser()
    if not source.is_file():
        raise UsageError(f"export not found: {args.path}", details={"path": args.path})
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
        staged = _stage(source, inbox, key, digest)
        # A renamed JSON (plain or archived) can lack a filename signature. Use
        # the same bounded content probe as discovery before deriving its store ID.
        provider = (getattr(args, "provider", None) or staged["watermark"].get("provider")
                    or dir_provider(Path(staged["path"])))
        staged["watermark"]["provider"] = provider
        adapter_id = adapter_for(provider)
        store_id = canonical_store_id(adapter_id, staged["path"])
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
                    staged["path"],
                    digest,
                    now,
                    json.dumps(meta, sort_keys=True),
                ),
            )
            conn.execute(
                "INSERT INTO snapshots (snapshot_id, store_id, method, path, digest, size_bytes, "
                "watermark_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    staged["snapshot_id"],
                    store_id,
                    staged["method"],
                    staged["path"],
                    digest,
                    staged["size_bytes"],
                    json.dumps(staged["watermark"], sort_keys=True, default=str),
                    now,
                ),
            )
    return {
        "already_registered": False,
        "store_id": store_id,
        "adapter_id": adapter_id,
        "provider": provider,
        "snapshot_id": staged["snapshot_id"],
        "path": staged["path"],
        "members": staged["watermark"].get("members"),
        "next": "aitopsy plan-run --json",
    }


__all__ = ["PROVIDERS", "adapter_for", "canonical_store_id", "run_import", "staging_key"]
