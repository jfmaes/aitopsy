"""Incremental, deduplicated, withdrawal-aware change feed for external RAG consumers.

100% Python stdlib. Exposes ``upsert`` and ``withdraw`` events strictly from
committed generations so external RAG systems (e.g. Ragnarok-2.0 or BYO-RAG)
can build their own summaries, cards, and vector embeddings without ``aitopsy``
duplicating RAG state.

Withdrawn conversation text is NEVER replayed: when ``include_text=True``,
Markdown content is read only from the machine's currently committed generation.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import sqlite3
import tempfile
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from aitopsy.errors import UsageError
from aitopsy.recall import discover_lane_machine_dirs
from aitopsy.remote.delta import compute_machine_delta_index
from aitopsy.telemetry import TELEMETRY_DB_NAME

MAX_CHANGES_LIMIT = 500
DEFAULT_CHANGES_LIMIT = 100
DEFAULT_MAX_TEXT_CHARS = 16_000

_CHANGE_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS changes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    op TEXT NOT NULL,
    machine TEXT NOT NULL,
    conv_id TEXT NOT NULL,
    digest TEXT,
    generation TEXT
);
CREATE TABLE IF NOT EXISTS machine_state (
    machine TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    generation TEXT,
    convs_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_changes_machine_conv ON changes(machine, conv_id);
"""


def _utc_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_conv_meta_and_text(
    machine_dir: Path, conv_id: str, *, include_text: bool, max_text_chars: int
) -> dict[str, Any] | None:
    db_path = machine_dir / TELEMETRY_DB_NAME
    if db_path.is_symlink() or not db_path.is_file():
        return None
    uri = f"file:{db_path.as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute(
            "SELECT rel_path, title, harness, project, first_day, last_day, delegated "
            "FROM conversations WHERE conv_id = ?",
            (conv_id,),
        ).fetchone()
    except sqlite3.Error:
        row = None
    finally:
        conn.close()
    if row is None:
        return None
    rel_path = str(row[0] or "")
    info: dict[str, Any] = {
        "rel_path": rel_path,
        "title": str(row[1] or ""),
        "harness": str(row[2] or ""),
        "project": str(row[3] or ""),
        "first_day": str(row[4] or ""),
        "last_day": str(row[5] or ""),
        "delegated": bool(row[6]),
    }
    if include_text and rel_path:
        md = (machine_dir / rel_path).resolve()
        root = machine_dir.resolve()
        if md.is_relative_to(root) and md.is_file() and not md.is_symlink():
            try:
                raw = md.read_text(encoding="utf-8", errors="replace")
                if len(raw) > max_text_chars:
                    info["text"] = raw[:max_text_chars]
                    info["text_truncated"] = True
                else:
                    info["text"] = raw
                    info["text_truncated"] = False
            except OSError:
                pass
    return info


class ServerChangeLog:
    """Append-only monotonic change log inside ``ServerLaneStore.root``."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(_CHANGE_LOG_SCHEMA)
        finally:
            conn.close()
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(self.db_path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def get_machine_state(self, machine: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT status, generation, convs_json FROM machine_state WHERE machine = ?",
                (machine,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            convs = json.loads(str(row[2]))
            if not isinstance(convs, dict):
                convs = {}
        except ValueError:
            convs = {}
        return {"status": str(row[0]), "generation": row[1], "convs": convs}

    def record_diff(
        self,
        machine: str,
        generation: str,
        prev_convs: dict[str, str],
        new_convs: dict[str, str],
    ) -> int:
        """Atomically record ``upsert`` / ``withdraw`` rows and update ``machine_state``."""
        ts = _utc_now()
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT status, generation, convs_json FROM machine_state WHERE machine = ?",
                    (machine,),
                ).fetchone()
                if row is not None and row[0] == "active" and row[1] == generation:
                    return 0  # already recorded (idempotent on reconcile/retry)
                base_convs: dict[str, str] = {}
                if row is not None:
                    with contextlib.suppress(ValueError):
                        loaded = json.loads(str(row[2]))
                        if isinstance(loaded, dict):
                            base_convs = {str(k): str(v) for k, v in loaded.items()}
                rows: list[tuple[str, str, str, str, str | None, str | None]] = []
                for cid in sorted(new_convs):
                    dig = new_convs[cid]
                    if base_convs.get(cid) != dig:
                        rows.append((ts, "upsert", machine, cid, dig, generation))
                for cid in sorted(base_convs):
                    if cid not in new_convs:
                        rows.append((ts, "withdraw", machine, cid, None, generation))
                if rows:
                    conn.executemany(
                        "INSERT INTO changes (ts_utc, op, machine, conv_id, digest, generation) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO machine_state "
                    "(machine, status, generation, convs_json) VALUES (?, 'active', ?, ?)",
                    (machine, generation, json.dumps(new_convs, sort_keys=True)),
                )
        finally:
            conn.close()
        return len(rows)

    def record_machine_withdrawal(self, machine: str, prev_convs: dict[str, str]) -> int:
        """Atomically record withdrawal tombstones and mark ``machine_state`` withdrawn."""
        ts = _utc_now()
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT status, convs_json FROM machine_state WHERE machine = ?",
                    (machine,),
                ).fetchone()
                if row is not None and row[0] == "withdrawn":
                    return 0  # idempotent
                base_convs = dict(prev_convs)
                if row is not None:
                    with contextlib.suppress(ValueError):
                        loaded = json.loads(str(row[1]))
                        if isinstance(loaded, dict):
                            base_convs = {str(k): str(v) for k, v in loaded.items()}
                rows: list[tuple[str, str, str, str, str | None, str | None]] = [
                    (ts, "withdraw", machine, cid, None, None) for cid in sorted(base_convs)
                ]
                rows.append((ts, "withdraw", machine, "*", None, None))
                conn.executemany(
                    "INSERT INTO changes (ts_utc, op, machine, conv_id, digest, generation) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                conn.execute(
                    "INSERT OR REPLACE INTO machine_state "
                    "(machine, status, generation, convs_json) VALUES (?, 'withdrawn', NULL, '{}')",
                    (machine,),
                )
        finally:
            conn.close()
        return len(rows)

    def read_changes(
        self,
        *,
        lane: str,
        committed_machines: dict[str, Path],
        committed_convs: dict[str, dict[str, str]] | None = None,
        since: int = 0,
        limit: int = DEFAULT_CHANGES_LIMIT,
        include_text: bool = False,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    ) -> dict[str, Any]:
        eff_since = max(0, int(since))
        eff_limit = max(1, min(int(limit), MAX_CHANGES_LIMIT))
        conn = self._connect()
        try:
            raw_rows = conn.execute(
                "SELECT seq, ts_utc, op, machine, conv_id, digest, generation "
                "FROM changes WHERE seq > ? ORDER BY seq ASC LIMIT ?",
                (eff_since, eff_limit + 1),
            ).fetchall()
            latest_convs: dict[str, dict[str, str]] = {}
            if committed_convs is not None:
                latest_convs = committed_convs
            else:
                for m_name, st, c_json in conn.execute(
                    "SELECT machine, status, convs_json FROM machine_state"
                ).fetchall():
                    if st == "active":
                        with contextlib.suppress(ValueError):
                            loaded = json.loads(str(c_json))
                            if isinstance(loaded, dict):
                                latest_convs[str(m_name)] = {
                                    str(k): str(v) for k, v in loaded.items()
                                }
        finally:
            conn.close()

        has_more = len(raw_rows) > eff_limit
        page = raw_rows[:eff_limit]
        next_cursor = int(page[-1][0]) if page else eff_since
        items: list[dict[str, Any]] = []
        for seq, ts_utc, op, machine, conv_id, digest, generation in page:
            entry: dict[str, Any] = {
                "cursor": int(seq),
                "ts_utc": str(ts_utc),
                "op": str(op),
                "machine": str(machine),
                "conv_id": str(conv_id),
                "digest": digest,
                "generation": generation,
            }
            if op == "upsert":
                mach_str = str(machine)
                cid_str = str(conv_id)
                mdir = committed_machines.get(mach_str)
                cur_digest = (latest_convs.get(mach_str) or {}).get(cid_str)
                if mdir is not None and cur_digest is not None and cur_digest == digest:
                    meta = _read_conv_meta_and_text(
                        mdir,
                        cid_str,
                        include_text=include_text,
                        max_text_chars=max_text_chars,
                    )
                    if meta is not None:
                        entry.update(meta)
                    else:
                        entry["superseded"] = True
                else:
                    # Either withdrawn or superseded by a newer revision with a newer digest;
                    # never pair a historical digest with mismatched latest-revision text!
                    entry["superseded"] = True
            items.append(entry)
        return {
            "lane": lane,
            "since": eff_since,
            "next_cursor": next_cursor,
            "has_more": has_more,
            "count": len(items),
            "changes": items,
        }


def _default_cursor_path(cache_dir: Path, lane_root: Path, lane: str) -> Path:
    key = hashlib.sha256(f"{lane_root.expanduser().resolve()}|{lane}".encode()).hexdigest()[:16]
    return cache_dir / f"changes-cursor-{key}.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def compute_local_changes(
    lane_root: Path,
    *,
    lane: str = "open",
    cursor_file: Path | None = None,
    cache_dir: Path | None = None,
    commit: bool = False,
    limit: int = DEFAULT_CHANGES_LIMIT,
    include_text: bool = False,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> dict[str, Any]:
    """Diff local ``<lane_root>`` against saved cursor snapshot, emitting upserts & withdrawals."""
    if lane not in ("open", "private"):
        raise UsageError(f"lane must be 'open' or 'private', got {lane!r}")
    manifest_lane = "open" if lane == "open" else "hidden"
    cpath = cursor_file
    if cpath is None:
        base_cache = cache_dir if cache_dir is not None else (Path.home() / ".cache" / "aitopsy")
        cpath = _default_cursor_path(base_cache, lane_root, lane)
    if cpath.is_symlink():
        raise UsageError(f"refusing symlinked cursor file: {cpath}")

    prev_machines: dict[str, dict[str, str]] = {}
    prev_seq = 0
    if cpath.is_file():
        try:
            saved = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                prev_seq = int(saved.get("cursor") or 0)
                pm = saved.get("machines")
                if isinstance(pm, dict):
                    for m, cmap in pm.items():
                        if isinstance(m, str) and isinstance(cmap, dict):
                            prev_machines[m] = {
                                str(k): str(v) for k, v in cmap.items() if isinstance(v, str)
                            }
        except (OSError, ValueError) as exc:
            raise UsageError(f"unreadable cursor file {cpath}: {exc}") from exc

    machine_dirs = discover_lane_machine_dirs(lane_root)
    cur_machines: dict[str, dict[str, str]] = {}
    for mach, mdir in sorted(machine_dirs.items()):
        idx = compute_machine_delta_index(mdir, expected_lane=manifest_lane)
        cur_machines[mach] = dict(idx["conv_digests"])

    ts = _utc_now()
    all_items: list[dict[str, Any]] = []
    for mach in sorted(set(prev_machines) | set(cur_machines)):
        old_c = prev_machines.get(mach, {})
        new_c = cur_machines.get(mach, {})
        mdir = machine_dirs.get(mach)
        for cid in sorted(new_c):
            if old_c.get(cid) != new_c[cid]:
                entry: dict[str, Any] = {
                    "ts_utc": ts,
                    "op": "upsert",
                    "machine": mach,
                    "conv_id": cid,
                    "digest": new_c[cid],
                }
                if mdir is not None:
                    meta = _read_conv_meta_and_text(
                        mdir, cid, include_text=include_text, max_text_chars=max_text_chars
                    )
                    if meta is not None:
                        entry.update(meta)
                all_items.append(entry)
        for cid in sorted(old_c):
            if cid not in new_c:
                all_items.append({
                    "ts_utc": ts,
                    "op": "withdraw",
                    "machine": mach,
                    "conv_id": cid,
                    "digest": None,
                })

    eff_limit = max(1, min(int(limit), MAX_CHANGES_LIMIT))
    has_more = len(all_items) > eff_limit
    page = all_items[:eff_limit]
    next_seq = prev_seq + len(page)
    for idx_i, item in enumerate(page, start=1):
        item["cursor"] = prev_seq + idx_i

    if commit:
        # Advance saved snapshot only for items actually emitted in this page!
        updated_machines = {m: dict(c) for m, c in prev_machines.items()}
        for item in page:
            m = item["machine"]
            cid = item["conv_id"]
            if item["op"] == "upsert":
                updated_machines.setdefault(m, {})[cid] = str(item["digest"])
            elif item["op"] == "withdraw" and m in updated_machines:
                updated_machines[m].pop(cid, None)
                if not updated_machines[m]:
                    updated_machines.pop(m, None)
        _atomic_write_json(
            cpath,
            {
                "version": 1,
                "lane": lane,
                "cursor": next_seq,
                "updated_at": ts,
                "machines": updated_machines,
            },
        )

    return {
        "source": "local",
        "lane": lane,
        "cursor_file": str(cpath),
        "committed": commit,
        "since": prev_seq,
        "next_cursor": next_seq,
        "has_more": has_more,
        "count": len(page),
        "changes": page,
    }


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("HTTP redirect refused for changes feed")


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    low = host.strip().lower().rstrip(".")
    if low == "localhost":
        return True
    try:
        return ipaddress.ip_address(low).is_loopback
    except ValueError:
        return False


def fetch_remote_changes(
    endpoint: str,
    *,
    token: str | None = None,
    since: int = 0,
    limit: int = DEFAULT_CHANGES_LIMIT,
    include_text: bool = False,
    timeout_s: float = 15.0,
    bypass_proxy: bool = False,
) -> dict[str, Any]:
    """Fetch ``GET /v1/changes`` from an ``aitopsy server``."""
    parsed = urlsplit(endpoint.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UsageError(f"changes endpoint must be an http(s) URL, got {endpoint!r}")
    qs = urlencode({
        "since": max(0, int(since)),
        "limit": max(1, min(int(limit), MAX_CHANGES_LIMIT)),
        "include_text": "1" if include_text else "0",
    })
    url = f"{endpoint.rstrip('/')}/v1/changes?{qs}"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    handlers: list[Any] = [_NoRedirect()]
    if bypass_proxy or _is_loopback_host(parsed.hostname):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read(16 * 1024 * 1024)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("malformed /v1/changes response")
        return data


__all__ = [
    "DEFAULT_CHANGES_LIMIT",
    "MAX_CHANGES_LIMIT",
    "ServerChangeLog",
    "compute_local_changes",
    "fetch_remote_changes",
]
