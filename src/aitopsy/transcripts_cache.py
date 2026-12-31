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
import re
import sqlite3
import struct
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aitopsy.transcripts_parallel import ChatFacts

CACHE_VERSION = "transcripts-cache.v2"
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
    identity TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (store_id, rel)
);
CREATE TABLE IF NOT EXISTS chats (
    store_id TEXT NOT NULL, pos INTEGER NOT NULL, member TEXT NOT NULL,
    native_id TEXT NOT NULL, locator TEXT NOT NULL, title TEXT, project_hint TEXT,
    state TEXT NOT NULL, conv_id TEXT NOT NULL, refused INTEGER NOT NULL,
    gkey TEXT NOT NULL, rbytes INTEGER NOT NULL, digest TEXT NOT NULL,
    obs BLOB NOT NULL, blocks BLOB NOT NULL,
    fp TEXT NOT NULL DEFAULT '',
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
    from aitopsy.policy.taint import is_unknown_compartment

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


_MAX_EXPORT_ISSUES = 20
_MAX_ISSUE_LEN = 120
_ISSUE_SOURCES = frozenset({
    "discovery",
    "aider", "antigravity", "chatgpt_export", "claude_code", "claude_desktop",
    "claude_export", "codex", "cursor", "gemini_cli", "generic_export",
    "grok_build", "grok_export", "opencode", "t3_code", "vscode_chat",
})
_KNOWN_ISSUE_CODES = frozenset({
    "discovery_truncated", "discover_failed", "bind_failed", "adapter_id_mismatch",
    "fingerprint_failed", "access_denied", "policy_blocked", "coverage_incomplete",
    "missing_dependency", "snapshot_incomplete", "snapshot_failed", "store_locked",
    "store_detected_unsupported", "incomplete_strict_snapshot", "strict_chat_read_failed",
    "unreadable_chat_record", "links_could_not_be_read", "group_failed",
})
_SAFE_EXC_RE = re.compile(r"^[A-Z][A-Za-z0-9]{0,39}(?:Error|Exception|Warning|Exit|Interrupt)$")
_UNREADABLE_RE = re.compile(r"^([0-9]{1,9}) unreadable chat\(s\)$")
_GROUP_EXC_RE = re.compile(r"^([A-Z][A-Za-z0-9]{0,39}(?:Error|Exception)) in a group$")
_EXACT_SAFE_ISSUES = frozenset({
    "temporary copies of the stores could not be deleted",
    "antigravity: protobuf store skipped (optional [protobuf] extra not installed)",
})


def _sanitize_issue_item(item: Any) -> str | None:
    """Reconstruct one bounded diagnostic reason string strictly from allowlisted parts."""
    if isinstance(item, dict):
        raw = item.get("code") or item.get("reason")
        if not isinstance(raw, str):
            return None
        code = raw.strip().lower().replace(" ", "_")
        return code if code in _KNOWN_ISSUE_CODES else None
    if not isinstance(item, str):
        return None
    text = item.strip()[:160]
    if not text:
        return None
    if text in _EXACT_SAFE_ISSUES:
        return text[:_MAX_ISSUE_LEN]
    if ": " in text:
        src, rest = text.split(": ", 1)
        src = src.strip().lower()
        rest = rest.strip()
        if src not in _ISSUE_SOURCES:
            return None
        if m := _UNREADABLE_RE.fullmatch(rest):
            return f"{src}: {m.group(1)} unreadable chat(s)"
        if m := _GROUP_EXC_RE.fullmatch(rest):
            return f"{src}: {m.group(1)} in a group"
        if rest.startswith("store "):
            val = rest[6:].strip()
            if f"store_{val.lower()}" in _KNOWN_ISSUE_CODES:
                return f"{src}: store {val.upper()}"[:_MAX_ISSUE_LEN]
        head, sep, tail = rest.partition(" (")
        head_clean = head.strip()
        if head_clean.lower().replace(" ", "_") in _KNOWN_ISSUE_CODES:
            if sep and tail.endswith(")"):
                exc = tail[:-1].strip()
                if _SAFE_EXC_RE.fullmatch(exc):
                    return f"{src}: {head_clean} ({exc})"[:_MAX_ISSUE_LEN]
            return f"{src}: {head_clean}"[:_MAX_ISSUE_LEN]
        return None
    code = text.lower().replace(" ", "_")
    return code if code in _KNOWN_ISSUE_CODES else None


def sanitize_export_issues(result: Mapping[str, Any]) -> list[str]:
    """Return up to 20 deduplicated sanitized diagnostic strings with zero paths/free text."""
    from itertools import islice

    def _iter_items(items: Any) -> Iterable[Any]:
        if isinstance(items, dict) and ("code" in items or "reason" in items):
            return [items]
        if isinstance(items, dict):
            return [k for k, v in islice(items.items(), 100) if v]
        if isinstance(items, list | tuple):
            return islice(items, 100)
        return [items]

    issue_out: dict[str, None] = {}
    for item in _iter_items(result.get("issues")):
        cleaned = _sanitize_issue_item(item)
        if cleaned is not None:
            issue_out[cleaned] = None
            if len(issue_out) >= _MAX_EXPORT_ISSUES:
                break
    inc_out: dict[str, None] = {}
    for item in _iter_items(result.get("incomplete")):
        cleaned = _sanitize_issue_item(item)
        if cleaned is not None and cleaned not in issue_out:
            inc_out[cleaned] = None
            if len(inc_out) >= 6:
                break
    inc_list = list(inc_out)
    keep_issues = list(issue_out)[: max(0, _MAX_EXPORT_ISSUES - len(inc_list))]
    return (keep_issues + inc_list)[:_MAX_EXPORT_ISSUES]


def export_issue_codes(result: Mapping[str, Any]) -> list[str]:
    """Only known failure categories may leave the cache, even for legacy free text."""
    from itertools import islice

    codes: dict[str, None] = {}
    for key in ("issues", "incomplete"):
        items = result.get(key)
        if isinstance(items, dict) and ("code" in items or "reason" in items):
            items = [items]
        elif isinstance(items, dict):
            items = [k for k, v in islice(items.items(), 20) if v]
        elif not isinstance(items, list | tuple):
            items = [items]
        for item in items[:20]:
            if isinstance(item, dict):
                item = item.get("code") or item.get("reason")
            if not isinstance(item, str):
                continue
            # Exporter messages have a source prefix and sometimes an exception type.
            reason = item[:160].split(": ", 1)[-1].split(" (", 1)[0].strip().lower()
            code = "group_failed" if reason.endswith(" in a group") else reason.replace(" ", "_")
            if code in _KNOWN_ISSUE_CODES:
                codes[code] = None
    return list(codes)[:6]


def read_export_status(
    path: Path, *, include_legacy_counts: bool = True,
) -> dict[str, Any] | None:
    """Read the latest summary. Warning-only readers can skip reconstructing old counts."""
    def summary(status: dict[str, Any]) -> dict[str, Any]:
        if "issues" in status:
            status = {**status, "issues": sanitize_export_issues({"issues": status["issues"]})}
        return _include_legacy_counts(conn, status) if include_legacy_counts else status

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
                    return summary(status)
                if (meta.get("valid") == "0" and isinstance(status, dict)
                        and status.get("complete") is True):
                    # The cache is unusable, but the previous counts are still
                    # useful while refreshing or after an interruption.
                    return summary({**status, "stale": True})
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
                        return summary(result)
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
    identity: str = ""  # filesystem identity in addition to the size and mtime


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
    chat_fps: dict[int, str] = field(default_factory=dict)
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
            # CREATE IF NOT EXISTS leaves old tables untouched. Upgrade their shape
            # atomically without promoting stale facts to the current cache version.
            self._conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
            for table, column in (("chats", "fp"), ("members", "identity")):
                columns = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''"
                    )
            self._conn.execute("COMMIT")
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

    def has_warm_sources(self, rules_fp: str) -> bool:
        """Pass-1/2 source facts survive a frozen run under the same rules and code.

        Mirror outputs, generations and ``fast_sig`` remain invalid (``valid == '0'``).
        """
        try:
            meta = self.meta()
        except sqlite3.Error:
            return False
        return (
            meta.get("version") == CACHE_VERSION
            and meta.get("valid") == "0"
            and bool(rules_fp)
            and meta.get("sources_fp") == rules_fp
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
        if status["open_frozen"] or status["complete"] is False:
            status["issues"] = sanitize_export_issues(result)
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
        from aitopsy.transcripts_parallel import ChatFacts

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
        for sid, rel, size, mtime_ns, refs, links, identity in self._conn.execute(
            "SELECT store_id, rel, size, mtime_ns, refs, links, identity FROM members"
        ):
            if sid in stores:
                stores[sid].members[rel] = MemberEntry(
                    rel, int(size), int(mtime_ns), json.loads(refs), json.loads(links), identity
                )
        for row in self._conn.execute(
            "SELECT store_id, member, native_id, locator, title, project_hint, state, "
            "conv_id, refused, gkey, rbytes, digest, obs, blocks, fp FROM chats "
            "ORDER BY store_id, pos"
        ):
            (sid, member, native, locator, title, hint, state, conv_id, refused, gkey,
             rbytes, digest, obs, blocks, fp) = row
            if sid not in stores:
                continue
            pos = len(stores[sid].chats)
            stores[sid].chats.append(ChatFacts(
                native, locator, title, hint, state, conv_id, bool(refused), gkey,
                int(rbytes), unpack_obs(obs, conv_id), unpack_blocks(blocks), digest, member,
            ))
            if fp:
                stores[sid].chat_fps[pos] = fp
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
    @staticmethod
    def _write_sources(
        conn: sqlite3.Connection,
        stores: Iterable[StoreEntry],
        batches: Mapping[str, list[dict[str, Any]] | None],
    ) -> None:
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
                "INSERT INTO members VALUES (?,?,?,?,?,?,?)",
                [(st.store_id, m.rel, m.size, m.mtime_ns, json.dumps(m.refs),
                  json.dumps(m.links), m.identity) for m in st.members.values()],
            )
            conn.executemany(
                "INSERT INTO chats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(st.store_id, pos, f.member, f.native_id, f.locator, f.title,
                  f.project_hint, f.state, f.conv_id, 1 if f.refused else 0, f.gkey,
                  f.rbytes, f.digest, pack_obs(f.obs), pack_blocks(f.blocks),
                  st.chat_fps.get(pos, ""))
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

    def save(
        self,
        *,
        meta: Mapping[str, str],
        stores: Iterable[StoreEntry],
        batches: Mapping[str, list[dict[str, Any]] | None],
        outputs: Iterable[tuple[str, str, str, bool, dict[str, Any]]],
        result: Mapping[str, Any] | None = None,
    ) -> None:
        """Write one complete run in one transaction.

        ``batches`` maps every batch key the run used to its facts (``None``: unchanged,
        already stored); keys the run did not use are dropped. Stores not ``dirty`` keep
        their rows; stores the run did not see at all are dropped.
        """
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            stores = list(stores)
            self._write_sources(conn, stores, batches)
            conn.execute("DELETE FROM outputs")
            conn.executemany(
                "INSERT OR REPLACE INTO outputs VALUES (?,?,?,?,?)",
                [(cid, variant, key, 1 if pub else 0, json.dumps(rec))
                 for cid, variant, key, pub, rec in outputs],
            )
            conn.execute("DELETE FROM meta")
            conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [*meta.items(), ("sources_fp", meta.get("rules_fp", "")),
                 ("version", CACHE_VERSION), ("valid", "1")],
            )
            if result is not None:
                self.record_export_status(result, stores)
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise

    def save_sources(
        self,
        *,
        sources_fp: str,
        stores: Iterable[StoreEntry],
        batches: Mapping[str, list[dict[str, Any]] | None],
        preserve_outputs: bool = False,
        result: Mapping[str, Any] | None = None,
    ) -> None:
        """Persist settled Pass-1/2 source facts after an incomplete/frozen run.

        Leaves ``valid = '0'`` and drops ``fast_sig``/``rules_fp`` so ``require_warm``
        and ``fast_sig`` stay off. When ``preserve_outputs`` is True (both mirror lanes
        were left byte-for-byte unchanged), existing ``outputs``, ``gen_*`` and
        ``md_stats`` are kept so subsequent frozen runs still validate without full rebuilds.
        """
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            stores = list(stores)
            self._write_sources(conn, stores, batches)
            if preserve_outputs:
                conn.execute(
                    "DELETE FROM meta WHERE key IN ('fast_sig', 'rules_fp')"
                )
            else:
                conn.execute("DELETE FROM outputs")
                conn.execute("DELETE FROM meta")
            conn.executemany(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                [("sources_fp", sources_fp), ("version", CACHE_VERSION), ("valid", "0")],
            )
            if result is not None:
                self.record_export_status(result, stores)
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
