"""What an ``aitopsy transcripts`` run learned, kept for the next run of the same mirror.

The cache lets a run skip what did not change and still write exactly what a full
(``--force``) run would write:

* **stores / members / chats**: the stat signature of every store (and of every member
  file of a store read member by member), each member's chat refs and link edges, and
  the Pass-1 facts of every chat (:class:`aitopsy.transcripts_parallel.ChatFacts`:
  backstop observations, block digests, raw digest, batch key inputs);
* **batches**: the conversation facts normalization produced for a batch, keyed by a
  digest of its raw chats in order and of their backstop classes;
* **outputs**: what each conversation's file was built into (path, digests, day index
  entry), keyed by the conversation and the batch it came from;
* **meta**: the rules fingerprint, the published generations and Markdown stats, and
  the fast-path signature (``workspace_state`` names workspaces, hidden ones included:
  it never lives in the mirror).

It lives below ``<cache_dir>/transcripts/`` (folder ``0700``, file ``0600``), never in
the output folder, which may be synced or shared. It holds excerpts (titles) of hidden
conversations, so it is as private as ``hidden/``: ``secure_delete`` is on, so a
replaced row leaves no text behind in free pages. Only a complete run writes it, in
one transaction; a run that starts to change the mirror first marks it invalid.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import struct
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.policy.taint import is_unknown_compartment
from aitopsy.transcripts_parallel import ChatFacts

CACHE_VERSION = "transcripts-cache.v1"
_OBS = struct.Struct(">32sQ??")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stores (
    store_id TEXT PRIMARY KEY, adapter_id TEXT NOT NULL, path TEXT NOT NULL,
    kind TEXT NOT NULL, mode TEXT NOT NULL, sig TEXT, links TEXT NOT NULL,
    extra TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS members (
    store_id TEXT NOT NULL, rel TEXT NOT NULL, size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL, refs TEXT NOT NULL, links TEXT NOT NULL,
    PRIMARY KEY (store_id, rel)
);
CREATE TABLE IF NOT EXISTS chats (
    store_id TEXT NOT NULL, pos INTEGER NOT NULL, member TEXT NOT NULL,
    native_id TEXT NOT NULL, locator TEXT NOT NULL, title TEXT, project_hint TEXT,
    state TEXT NOT NULL, conv_id TEXT NOT NULL, refused INTEGER NOT NULL,
    gkey TEXT NOT NULL, rbytes INTEGER NOT NULL, digest TEXT NOT NULL,
    obs BLOB NOT NULL, blocks BLOB NOT NULL,
    PRIMARY KEY (store_id, pos)
);
CREATE TABLE IF NOT EXISTS batches (batch_key TEXT PRIMARY KEY, facts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outputs (
    conv_id TEXT NOT NULL, variant TEXT NOT NULL, conv_key TEXT NOT NULL,
    published INTEGER NOT NULL, record TEXT NOT NULL,
    PRIMARY KEY (conv_id, variant)
);
"""


def cache_file(cache_dir: Path, out_dir: Path, machine: str) -> Path:
    """The cache of the mirror ``out_dir`` for ``machine`` (never below ``out_dir``)."""
    real = os.path.realpath(os.fspath(out_dir))
    key = hashlib.sha256(f"{real}\0{machine}".encode()).hexdigest()[:24]
    return Path(cache_dir).expanduser() / "transcripts" / f"{key}.sqlite"


def _include_legacy_counts(conn: sqlite3.Connection, status: dict[str, Any]) -> dict[str, Any]:
    """Older complete exports have per-file metadata but no unassigned totals."""
    if "open_unknown_workspaces" in status or status.get("complete") is not True:
        return status
    totals = status.get("conversations")
    if not isinstance(totals, dict) or type(totals.get("open")) is not int:
        return status
    counts: Counter[str] = Counter()
    seen = 0
    with contextlib.suppress(sqlite3.Error):
        for project, harness in conn.execute(
            "SELECT json_extract(record, '$.project'), json_extract(record, '$.harness') "
            "FROM outputs WHERE published = 1 AND variant = 'open' "
            "AND json_extract(record, '$.lane') = 'open'"
        ):
            if not isinstance(project, str) or not isinstance(harness, str):
                return status
            seen += 1
            if is_unknown_compartment(project):
                counts[harness] += 1
        if seen == totals["open"]:
            return {**status, "open_unknown_workspaces": dict(counts)}
    return status


def read_export_status(path: Path) -> dict[str, Any] | None:
    """Read only the latest export summary, without initializing or repairing a cache."""
    with contextlib.suppress(OSError, sqlite3.Error, ValueError, TypeError):
        if path.is_symlink() or not path.is_file():
            return None
        uri = path.absolute().as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as conn:
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.execute("BEGIN")
            meta = dict(conn.execute(
                "SELECT key, value FROM meta WHERE key IN ('valid', 'export_status')"
            ))
            valid = meta.get("valid") == "1"
            if "export_status" in meta:
                status = json.loads(meta["export_status"])
                if isinstance(status, dict) and status.get("complete") is valid:
                    return _include_legacy_counts(conn, status)
                if (meta.get("valid") == "0" and isinstance(status, dict)
                        and status.get("complete") is True):
                    # The cache is unusable, but the previous counts are still
                    # useful while refreshing or after an interruption.
                    return _include_legacy_counts(conn, {**status, "stale": True})
            elif valid:  # Older caches embed the result in a much larger signature.
                row = conn.execute(
                    "SELECT json_extract(value, '$.result') FROM meta WHERE key = 'fast_sig'"
                ).fetchone()
                if row and row[0]:
                    result = json.loads(row[0])
                    if isinstance(result, dict) and result.get("complete") is True:
                        result["stores_by_harness"] = dict(conn.execute(
                            "SELECT adapter_id, count(*) FROM stores GROUP BY adapter_id"
                        ))
                        return _include_legacy_counts(conn, result)
    return None


def pack_obs(obs: Iterable[tuple[bytes, int, str, bool, bool]]) -> bytes:
    return b"".join(_OBS.pack(d, s, bool(f), bool(t)) for d, s, _c, f, t in obs)


def unpack_obs(blob: bytes, conv_id: str) -> list[tuple[bytes, int, str, bool, bool]]:
    return [(d, s, conv_id, f, t) for d, s, f, t in _OBS.iter_unpack(blob)]


def pack_blocks(blocks: Iterable[bytes]) -> bytes:
    return b"".join(blocks)


def unpack_blocks(blob: bytes) -> list[bytes]:
    return [blob[i:i + 32] for i in range(0, len(blob), 32)]


@dataclass(slots=True)
class MemberEntry:
    """One member file of a store read member by member."""

    rel: str
    size: int  # -1: re-read it next run (it was changing while this run read it)
    mtime_ns: int
    refs: list[list[Any]] = field(default_factory=list)  # [native, locator, title, hint]
    links: list[list[str]] = field(default_factory=list)  # [src native, dst native, kind]


@dataclass(slots=True)
class StoreEntry:
    """One store as the last complete run read it."""

    store_id: str
    adapter_id: str
    path: str
    kind: str
    mode: str  # "whole" | "member"
    sig: list[Any] | None
    links: list[list[str]] = field(default_factory=list)  # whole mode
    prompt_logs: int = 0
    opaque: int = 0
    notes: list[str] = field(default_factory=list)  # issues that leave a run complete
    members: dict[str, MemberEntry] = field(default_factory=dict)
    chats: list[ChatFacts] = field(default_factory=list)
    dirty: bool = True  # read in this run: its rows are written again


class TranscriptCache:
    """The SQLite file of :func:`cache_file` (see the module doc)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        folder = path.parent
        folder.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(folder, 0o700)
        if path.is_symlink():
            raise OSError(f"refusing a symlinked transcripts cache: {path}")
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        os.close(fd)
        if os.name == "posix":
            os.chmod(path, 0o600)
        self._conn = sqlite3.connect(str(path), isolation_level=None, timeout=5.0)
        try:
            self._conn.execute("PRAGMA journal_mode = DELETE")
            self._conn.execute("PRAGMA secure_delete = ON")
            self._conn.execute("PRAGMA trusted_schema = OFF")
            self._conn.executescript(_SCHEMA)
        except sqlite3.Error:
            self._conn.close()
            raise

    # -- meta -------------------------------------------------------------------------
    def meta(self) -> dict[str, str]:
        return dict(self._conn.execute("SELECT key, value FROM meta").fetchall())

    def is_warm(self, rules_fp: str) -> bool:
        """The last run was complete, under the same rules and code."""
        try:
            meta = self.meta()
        except sqlite3.Error:
            return False
        return (
            meta.get("version") == CACHE_VERSION
            and meta.get("valid") == "1"
            and bool(rules_fp)
            and meta.get("rules_fp") == rules_fp
        )

    def invalidate(self) -> None:
        """Mark the cache unusable until a complete run writes it again (committed now)."""
        self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('valid', '0')")

    def revalidate(self) -> None:
        """Undo :meth:`invalidate` for a run that stopped before touching the mirror."""
        self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('valid', '1')")

    def record_export_status(self, result: Mapping[str, Any], stores: Iterable[StoreEntry]) -> None:
        """Track a frozen run too, without making its incomplete cache reusable."""
        status = {k: result[k] for k in (
            "detail", "time_zone", "complete", "open_frozen", "unreadable", "hidden", "not_written",
            "conversations", "recovered_codex_gaps", "pending_codex_gaps",
            "resolved_history_workspaces", "open_unknown_workspaces",
        )}
        status["stores_by_harness"] = Counter(st.adapter_id for st in stores)
        with contextlib.suppress(sqlite3.Error):
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('export_status', ?)",
                (json.dumps(status),),
            )

    def json_meta(self, key: str) -> Any:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except ValueError:
            return None

    # -- reading ----------------------------------------------------------------------
    def load_stores(self) -> dict[str, StoreEntry]:
        stores: dict[str, StoreEntry] = {}
        for sid, aid, path, kind, mode, sig, links, extra in self._conn.execute(
            "SELECT store_id, adapter_id, path, kind, mode, sig, links, extra FROM stores"
        ):
            more = json.loads(extra)
            stores[sid] = StoreEntry(
                sid, aid, path, kind, mode, json.loads(sig) if sig else None,
                links=json.loads(links), prompt_logs=int(more.get("prompt_logs", 0)),
                opaque=int(more.get("opaque", 0)), notes=list(more.get("notes", [])),
                dirty=False,
            )
        for sid, rel, size, mtime_ns, refs, links in self._conn.execute(
            "SELECT store_id, rel, size, mtime_ns, refs, links FROM members"
        ):
            if sid in stores:
                stores[sid].members[rel] = MemberEntry(
                    rel, int(size), int(mtime_ns), json.loads(refs), json.loads(links)
                )
        for row in self._conn.execute(
            "SELECT store_id, member, native_id, locator, title, project_hint, state, "
            "conv_id, refused, gkey, rbytes, digest, obs, blocks FROM chats "
            "ORDER BY store_id, pos"
        ):
            (sid, member, native, locator, title, hint, state, conv_id, refused, gkey,
             rbytes, digest, obs, blocks) = row
            if sid not in stores:
                continue
            stores[sid].chats.append(ChatFacts(
                native, locator, title, hint, state, conv_id, bool(refused), gkey,
                int(rbytes), unpack_obs(obs, conv_id), unpack_blocks(blocks), digest, member,
            ))
        return stores

    def batch(self, key: str) -> list[dict[str, Any]] | None:
        row = self._conn.execute(
            "SELECT facts FROM batches WHERE batch_key = ?", (key,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def batch_keys(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT batch_key FROM batches")}

    def load_outputs(self) -> dict[tuple[str, str], tuple[str, bool, dict[str, Any]]]:
        return {
            (cid, variant): (key, bool(pub), json.loads(rec))
            for cid, variant, key, pub, rec in self._conn.execute(
                "SELECT conv_id, variant, conv_key, published, record FROM outputs"
            )
        }

    # -- writing ----------------------------------------------------------------------
    def save(
        self,
        *,
        meta: Mapping[str, str],
        stores: Iterable[StoreEntry],
        batches: Mapping[str, list[dict[str, Any]] | None],
        outputs: Iterable[tuple[str, str, str, bool, dict[str, Any]]],
    ) -> None:
        """Write one complete run in one transaction.

        ``batches`` maps every batch key the run used to its facts (``None``: unchanged,
        already stored); keys the run did not use are dropped. Stores not ``dirty`` keep
        their rows; stores the run did not see at all are dropped.
        """
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            seen: list[str] = []
            for st in stores:
                seen.append(st.store_id)
                if not st.dirty:
                    continue
                for table in ("stores", "members", "chats"):
                    conn.execute(f"DELETE FROM {table} WHERE store_id = ?", (st.store_id,))
                conn.execute(
                    "INSERT INTO stores VALUES (?,?,?,?,?,?,?,?)",
                    (st.store_id, st.adapter_id, st.path, st.kind, st.mode,
                     json.dumps(st.sig) if st.sig is not None else None,
                     json.dumps(st.links), json.dumps({
                         "prompt_logs": st.prompt_logs, "opaque": st.opaque,
                         "notes": st.notes})),
                )
                conn.executemany(
                    "INSERT INTO members VALUES (?,?,?,?,?,?)",
                    [(st.store_id, m.rel, m.size, m.mtime_ns, json.dumps(m.refs),
                      json.dumps(m.links)) for m in st.members.values()],
                )
                conn.executemany(
                    "INSERT INTO chats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(st.store_id, pos, f.member, f.native_id, f.locator, f.title,
                      f.project_hint, f.state, f.conv_id, 1 if f.refused else 0, f.gkey,
                      f.rbytes, f.digest, pack_obs(f.obs), pack_blocks(f.blocks))
                     for pos, f in enumerate(st.chats)],
                )
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS keep_ids(id TEXT PRIMARY KEY)")
            conn.execute("DELETE FROM temp.keep_ids")
            conn.executemany("INSERT OR IGNORE INTO temp.keep_ids VALUES (?)",
                             [(s,) for s in seen])
            for table in ("stores", "members", "chats"):
                conn.execute(
                    f"DELETE FROM {table} WHERE store_id NOT IN (SELECT id FROM temp.keep_ids)"
                )
            conn.execute("DELETE FROM temp.keep_ids")
            conn.executemany("INSERT OR IGNORE INTO temp.keep_ids VALUES (?)",
                             [(k,) for k in batches])
            conn.execute(
                "DELETE FROM batches WHERE batch_key NOT IN (SELECT id FROM temp.keep_ids)"
            )
            conn.executemany(
                "INSERT OR REPLACE INTO batches VALUES (?, ?)",
                [(k, json.dumps(v)) for k, v in batches.items() if v is not None],
            )
            conn.execute("DELETE FROM temp.keep_ids")
            conn.execute("DELETE FROM outputs")
            conn.executemany(
                "INSERT OR REPLACE INTO outputs VALUES (?,?,?,?,?)",
                [(cid, variant, key, 1 if pub else 0, json.dumps(rec))
                 for cid, variant, key, pub, rec in outputs],
            )
            conn.execute("DELETE FROM meta")
            conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [*meta.items(), ("version", CACHE_VERSION), ("valid", "1")],
            )
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise

    def drop(self) -> None:
        """Forget everything (a run that cannot be cached and must not be trusted)."""
        with contextlib.suppress(sqlite3.Error):
            self.invalidate()

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._conn.close()


__all__ = [
    "CACHE_VERSION", "MemberEntry", "StoreEntry", "TranscriptCache", "cache_file",
    "pack_blocks", "pack_obs", "read_export_status", "unpack_blocks", "unpack_obs",
]
