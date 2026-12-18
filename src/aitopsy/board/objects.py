"""Content-addressed object store backed by the ``objects`` table.

Objects are keyed by the SHA-256 of their exact bytes. Small bodies are stored
inline; bodies larger than ``inline_limit`` overflow to ``<overflow_dir>/ab/<hash>``
(written atomically) when an overflow directory is configured. Every read
re-verifies the digest so corrupted bytes are never returned silently.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.errors import InvariantError, UsageError

DEFAULT_INLINE_LIMIT = 1_048_576  # 1 MiB


def canonical_json(value: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, compact separators, UTF-8, no NaN."""
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise UsageError(f"value is not canonical-JSON serializable: {exc}") from exc
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_hash(value: Any) -> str:
    return sha256_hex(canonical_json(value))


def _overflow_path(overflow_dir: Path, digest: str) -> Path:
    return overflow_dir / digest[:2] / digest


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class ObjectStore:
    def __init__(
        self,
        conn: sqlite3.Connection,
        overflow_dir: str | Path | None = None,
        inline_limit: int = DEFAULT_INLINE_LIMIT,
    ) -> None:
        self.conn = conn
        self.overflow_dir = Path(overflow_dir) if overflow_dir is not None else None
        self.inline_limit = inline_limit

    def put_bytes(self, data: bytes, kind: str = "blob") -> str:
        """Store ``data`` (idempotent) and return its SHA-256 hex digest."""
        digest = sha256_hex(data)
        if self.has(digest):
            return digest
        external: str | None = None
        body: bytes | None = data
        if self.overflow_dir is not None and len(data) > self.inline_limit:
            target = _overflow_path(self.overflow_dir, digest)
            if not target.exists():
                _atomic_write(target, data)
            external = str(target.relative_to(self.overflow_dir))
            body = None
        with immediate(self.conn):
            self.conn.execute(
                "INSERT OR IGNORE INTO objects (hash, kind, size_bytes, body, external_path, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (digest, kind, len(data), body, external, utc_now_iso()),
            )
        return digest

    def put_json(self, value: Any, kind: str = "json") -> str:
        return self.put_bytes(canonical_json(value), kind=kind)

    def put_text(self, text: str, kind: str = "text") -> str:
        return self.put_bytes(text.encode("utf-8"), kind=kind)

    def has(self, digest: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM objects WHERE hash = ?", (digest,)).fetchone()
        return row is not None

    def get_bytes(self, digest: str) -> bytes:
        row = self.conn.execute(
            "SELECT body, external_path FROM objects WHERE hash = ?", (digest,)
        ).fetchone()
        if row is None:
            raise UsageError(f"unknown object {digest}", details={"hash": digest})
        if row["body"] is not None:
            data = bytes(row["body"])
        else:
            if self.overflow_dir is None:
                raise InvariantError(
                    f"object {digest} is stored externally but no overflow_dir is configured"
                )
            data = self._external_path(digest, str(row["external_path"])).read_bytes()
        if sha256_hex(data) != digest:
            raise InvariantError(f"object {digest} failed digest verification")
        return data

    def _external_path(self, digest: str, external: str) -> Path:
        """Overflow file for ``digest``: canonical relative path, contained in overflow_dir."""
        assert self.overflow_dir is not None
        canonical = f"{digest[:2]}/{digest}"
        if external.replace("\\", "/") != canonical:
            raise InvariantError(
                f"object {digest} external path is not canonical", details={"hash": digest}
            )
        root = self.overflow_dir.resolve()
        target = (self.overflow_dir / canonical).resolve()
        if not target.is_relative_to(root):
            raise InvariantError(
                f"object {digest} escapes the object directory", details={"hash": digest}
            )
        return target

    def verify_object(self, digest: str) -> str | None:
        """Failure reason for one object (``None`` == healthy): length, digest, path."""
        row = self.conn.execute(
            "SELECT size_bytes FROM objects WHERE hash = ?", (digest,)
        ).fetchone()
        if row is None:
            return "missing"
        try:
            data = self.get_bytes(digest)
        except InvariantError as exc:
            return "path" if "path" in exc.message or "escapes" in exc.message else "digest"
        except OSError:
            return "unreadable"
        return None if len(data) == int(row["size_bytes"]) else "length"

    def get_json(self, digest: str) -> Any:
        return json.loads(self.get_bytes(digest).decode("utf-8"))

    def get_text(self, digest: str) -> str:
        return self.get_bytes(digest).decode("utf-8")

    def verify_all(self) -> list[str]:
        """Return digests whose stored bytes no longer match (empty list == healthy)."""
        bad: list[str] = []
        for row in self.conn.execute("SELECT hash FROM objects ORDER BY hash"):
            if self.verify_object(row["hash"]) is not None:
                bad.append(row["hash"])
        return bad


__all__ = ["DEFAULT_INLINE_LIMIT", "ObjectStore", "canonical_json", "json_hash", "sha256_hex"]
