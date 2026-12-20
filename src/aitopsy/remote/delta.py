"""Content-addressed HTTP delta sync helpers (100% Python stdlib).

Reuses the mirror's per-file Markdown content and per-conversation SQLite rows
so pushing after a single new chat transfers only changed ``*.md`` files and
logical rows for changed ``conv_id`` values — never re-uploading unchanged
conversations or raw SQLite page diffs.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.remote.bundle import (
    DEFAULT_MAX_EXPANDED_BYTES,
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_UPLOAD_BYTES,
    _BoundedDecompressReader,
    _is_allowed_rel_path,
    validate_generation_id,
    validate_machine_name,
)
from aitopsy.snapshot.archive_unpack import safe_member_name
from aitopsy.telemetry import (
    FTS5_AVAILABLE,
    TELEMETRY_DB_NAME,
    TELEMETRY_MANIFEST_NAME,
)

DELTA_META_MEMBER = "_delta.json"
MAX_DELTA_FILES = 100_000
MAX_DELTA_CONVS = 200_000

_CONV_COLS: tuple[str, ...] = (
    "conv_id",
    "rel_path",
    "title",
    "harness",
    "project",
    "workspace",
    "machine",
    "delegated",
    "first_ts_utc",
    "last_ts_utc",
    "first_day",
    "last_day",
    "models_json",
    "skills_json",
    "mcp_servers_json",
    "plugins_json",
    "tools_json",
    "subagents_json",
    "user_turns",
    "assistant_turns",
    "reasoning_turns",
    "reasoning_chars",
    "tool_calls",
    "tool_errors",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
)

_EVENT_COLS: tuple[str, ...] = (
    "conv_id",
    "rel_path",
    "turn_index",
    "ts_utc",
    "local_day",
    "local_ts",
    "event_role",
    "author_kind",
    "message_kind",
    "model",
    "model_observed",
    "invocation_kind",
    "tool_name",
    "mcp_server",
    "skill_name",
    "plugin_name",
    "subagent_target",
    "tool_call_id",
    "command",
    "target_path",
    "exit_code",
    "is_error",
    "tool_status",
    "err_sig",
    "char_len",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "text",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def _validate_md_rel(rel: str, *, expected_lane: str) -> str:
    if not isinstance(rel, str) or not rel or len(rel) > 512:
        raise UsageError(f"invalid relative path in delta manifest: {rel!r}")
    try:
        safe = safe_member_name(rel)
    except PolicyBlockedError as exc:
        raise UsageError(f"unsafe relative path in delta manifest: {rel!r}") from exc
    posix = PurePosixPath(safe)
    if not posix.parts or not posix.parts[-1].lower().endswith(".md"):
        raise UsageError(f"non-markdown file path refused in delta manifest: {rel!r}")
    if not _is_allowed_rel_path(posix, expected_lane=expected_lane):
        raise UsageError(f"disallowed path for lane {expected_lane!r}: {rel!r}")
    return posix.as_posix()


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _conv_row_digest(conv_row: tuple[Any, ...], event_rows: list[tuple[Any, ...]]) -> str:
    payload = json.dumps(
        {"c": list(conv_row), "e": [list(r) for r in event_rows]},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_machine_delta_index(
    machine_dir: Path, *, expected_lane: str = "open"
) -> dict[str, Any]:
    """Compute ``{files: {rel: sha256}, conv_digests: {conv_id: sha256}}`` for a machine dir."""
    root = machine_dir.expanduser().resolve()
    files: dict[str, str] = {}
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
            if not name.lower().endswith(".md"):
                continue
            rel = PurePosixPath(p.relative_to(root).as_posix())
            if _is_allowed_rel_path(rel, expected_lane=expected_lane):
                files[rel.as_posix()] = _sha256_file(p)

    conv_digests: dict[str, str] = {}
    db_path = root / TELEMETRY_DB_NAME
    if db_path.is_file() and not db_path.is_symlink():
        conn = _open_ro_sqlite(db_path)
        try:
            conv_sql = f"SELECT {', '.join(_CONV_COLS)} FROM conversations ORDER BY conv_id"
            ev_sql = (
                f"SELECT {', '.join(_EVENT_COLS)} FROM events "
                "ORDER BY conv_id, turn_index, rowid"
            )
            convs = {str(r[0]): r for r in conn.execute(conv_sql)}
            grouped_events: dict[str, list[tuple[Any, ...]]] = {cid: [] for cid in convs}
            for erow in conn.execute(ev_sql):
                cid = str(erow[0])
                if cid in grouped_events:
                    grouped_events[cid].append(erow)
            for cid, crow in convs.items():
                conv_digests[cid] = _conv_row_digest(crow, grouped_events.get(cid, []))
        finally:
            conn.close()

    return {"files": files, "conv_digests": conv_digests}


def compute_delta_plan(
    base_index: dict[str, Any],
    client_files: dict[str, str],
    client_convs: dict[str, str],
    *,
    expected_lane: str,
) -> dict[str, Any]:
    """Compare client hashes against a committed base generation's index."""
    if len(client_files) > MAX_DELTA_FILES:
        raise UsageError(f"delta plan exceeds MAX_DELTA_FILES ({MAX_DELTA_FILES})")
    if len(client_convs) > MAX_DELTA_CONVS:
        raise UsageError(f"delta plan exceeds MAX_DELTA_CONVS ({MAX_DELTA_CONVS})")

    norm_files: dict[str, str] = {}
    for rel, sha in client_files.items():
        safe_rel = _validate_md_rel(rel, expected_lane=expected_lane)
        if not isinstance(sha, str) or len(sha) != 64:
            raise UsageError(f"invalid file digest for {safe_rel!r}")
        norm_files[safe_rel] = sha.lower()

    norm_convs: dict[str, str] = {}
    for cid, sha in client_convs.items():
        if not isinstance(cid, str) or not cid or len(cid) > 256:
            raise UsageError(f"invalid conv_id in delta plan: {cid!r}")
        if not isinstance(sha, str) or len(sha) != 64:
            raise UsageError(f"invalid conv digest for {cid!r}")
        norm_convs[cid] = sha.lower()

    base_files = base_index.get("files") or {}
    base_convs = base_index.get("conv_digests") or {}

    needed_files = sorted(rel for rel, sha in norm_files.items() if base_files.get(rel) != sha)
    delete_files = sorted(rel for rel in base_files if rel not in norm_files)
    needed_convs = sorted(cid for cid, sha in norm_convs.items() if base_convs.get(cid) != sha)
    delete_convs = sorted(cid for cid in base_convs if cid not in norm_convs)

    return {
        "needed_files": needed_files,
        "delete_files": delete_files,
        "needed_convs": needed_convs,
        "delete_convs": delete_convs,
        "unchanged_files": len(norm_files) - len(needed_files),
        "unchanged_convs": len(norm_convs) - len(needed_convs),
    }


def build_delta_bundle(
    machine_dir: Path,
    *,
    expected_lane: str,
    base_generation: str,
    generation: str,
    needed_files: list[str],
    delete_files: list[str],
    needed_convs: list[str],
    delete_convs: list[str],
    max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
) -> tuple[bytes, str]:
    """Build a compact ``.tar.gz`` carrying only changed ``*.md`` files and logical DB rows."""
    validate_generation_id(base_generation)
    validate_generation_id(generation)
    root = machine_dir.expanduser().resolve()
    mp = root / TELEMETRY_MANIFEST_NAME
    if not mp.is_file() or mp.is_symlink():
        raise UsageError("local machine directory missing .telemetry.manifest.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    upsert_convs: list[list[Any]] = []
    upsert_events: list[list[Any]] = []
    if needed_convs:
        db_path = root / TELEMETRY_DB_NAME
        conn = _open_ro_sqlite(db_path)
        try:
            # Query in bounded chunks to stay well under SQLite SQLITE_MAX_VARIABLE_NUMBER
            for i in range(0, len(needed_convs), 500):
                batch = needed_convs[i : i + 500]
                ph = ",".join("?" for _ in batch)
                c_sql = (
                    f"SELECT {', '.join(_CONV_COLS)} FROM conversations "
                    f"WHERE conv_id IN ({ph}) ORDER BY conv_id"
                )
                for row in conn.execute(c_sql, batch):
                    upsert_convs.append(list(row))
                e_sql = (
                    f"SELECT {', '.join(_EVENT_COLS)} FROM events "
                    f"WHERE conv_id IN ({ph}) ORDER BY conv_id, turn_index, rowid"
                )
                for row in conn.execute(e_sql, batch):
                    upsert_events.append(list(row))
        finally:
            conn.close()

    meta_payload = json.dumps(
        {
            "version": 1,
            "base_generation": base_generation,
            "generation": generation,
            "manifest": manifest,
            "delete_files": sorted(delete_files),
            "delete_convs": sorted(delete_convs),
            "upsert_convs": upsert_convs,
            "upsert_events": upsert_events,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    buf = io.BytesIO()
    total_expanded = len(meta_payload)
    if total_expanded > max_expanded_bytes:
        raise UsageError(f"delta payload exceeds max_expanded_bytes ({max_expanded_bytes})")

    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        info = tarfile.TarInfo(name=DELTA_META_MEMBER)
        info.size = len(meta_payload)
        info.mtime = 0
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(meta_payload))

        for rel in sorted(needed_files):
            safe_rel = _validate_md_rel(rel, expected_lane=expected_lane)
            src = (root / safe_rel).resolve()
            if not src.is_file() or src.is_symlink() or not src.is_relative_to(root):
                raise UsageError(f"missing or unsafe delta file: {safe_rel!r}")
            size = src.stat().st_size
            total_expanded += size
            if total_expanded > max_expanded_bytes:
                raise UsageError(
                    f"delta bundle exceeds max_expanded_bytes ({max_expanded_bytes})"
                )
            finfo = tarfile.TarInfo(name=safe_rel)
            finfo.size = size
            finfo.mtime = 0
            finfo.mode = 0o644
            with src.open("rb") as fh:
                tf.addfile(finfo, fh)

    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def apply_delta_bundle(
    base_dir: Path,
    stage_dir: Path,
    delta_bytes: bytes,
    *,
    expected_lane: str,
    expected_machine: str,
    expected_generation: str,
    expected_base_generation: str,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
) -> dict[str, Any]:
    """Reconstruct a full generation in ``stage_dir`` from ``base_dir`` + ``delta_bytes``."""
    validate_machine_name(expected_machine)
    validate_generation_id(expected_generation)
    validate_generation_id(expected_base_generation)
    if not delta_bytes:
        raise UsageError("empty delta bundle")
    if len(delta_bytes) > max_upload_bytes:
        raise UsageError(f"delta bundle exceeds max_upload_bytes ({max_upload_bytes})")

    stage = stage_dir.expanduser().resolve()
    stage.mkdir(parents=True, exist_ok=True)
    base = base_dir.expanduser().resolve()

    delta_meta: dict[str, Any] | None = None
    unpacked_md: set[str] = set()
    total_expanded = 0
    total_members = 0
    max_stream_bytes = max_expanded_bytes + max(65_536, min(max_expanded_bytes, 4 * 1024 * 1024))

    try:
        gz = gzip.GzipFile(fileobj=io.BytesIO(delta_bytes), mode="rb")
        bounded = _BoundedDecompressReader(gz, max_stream_bytes)
        with gz, tarfile.open(fileobj=bounded, mode="r|") as tf:
            for member in tf:
                total_members += 1
                if total_members > max_files:
                    raise UsageError(f"delta bundle exceeds max_files ({max_files})")
                if not member.isreg():
                    raise UsageError(f"non-regular member refused in delta bundle: {member.name!r}")
                if member.name == DELTA_META_MEMBER:
                    if delta_meta is not None:
                        raise UsageError("duplicate _delta.json in delta bundle")
                    src_fh = tf.extractfile(member)
                    if src_fh is None:
                        raise UsageError("unreadable _delta.json in delta bundle")
                    raw_meta = src_fh.read(max_expanded_bytes + 1)
                    total_expanded += len(raw_meta)
                    if total_expanded > max_expanded_bytes:
                        raise UsageError("delta metadata exceeds max_expanded_bytes")
                    try:
                        parsed = json.loads(raw_meta.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise UsageError(f"invalid _delta.json: {exc}") from exc
                    if not isinstance(parsed, dict):
                        raise UsageError("_delta.json must be a JSON object")
                    delta_meta = parsed
                    tf.members.clear()
                    continue

                safe_rel = _validate_md_rel(member.name, expected_lane=expected_lane)
                if safe_rel in unpacked_md:
                    raise UsageError(f"duplicate file in delta bundle: {safe_rel!r}")
                unpacked_md.add(safe_rel)
                target = (stage / safe_rel).resolve()
                if not target.is_relative_to(stage):
                    raise UsageError(f"delta path escape refused: {safe_rel!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise UsageError(f"unreadable delta member: {safe_rel!r}")
                written = 0
                with target.open("wb") as out_fh:
                    while chunk := src_fh.read(65_536):
                        written += len(chunk)
                        total_expanded += len(chunk)
                        if total_expanded > max_expanded_bytes:
                            raise UsageError("delta bundle exceeds max_expanded_bytes")
                        out_fh.write(chunk)
                if os.name == "posix":
                    with contextlib.suppress(OSError):
                        os.chmod(target, 0o600)
                tf.members.clear()
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, OSError) as exc:
        raise UsageError(f"corrupt delta bundle: {exc}") from exc

    if delta_meta is None:
        raise UsageError("delta bundle missing _delta.json")
    if delta_meta.get("base_generation") != expected_base_generation:
        raise UsageError(
            "delta base_generation mismatch",
            details={"http_status": 409},
        )
    if delta_meta.get("generation") != expected_generation:
        raise UsageError("delta generation mismatch")

    manifest = delta_meta.get("manifest")
    if not isinstance(manifest, dict):
        raise UsageError("delta missing manifest")
    if manifest.get("lane") != expected_lane:
        raise UsageError("delta manifest lane mismatch")
    if manifest.get("machine") != expected_machine:
        raise UsageError("delta manifest machine mismatch")
    if manifest.get("generation") != expected_generation:
        raise UsageError("delta manifest generation mismatch")

    delete_files_raw = delta_meta.get("delete_files") or []
    delete_files = {
        _validate_md_rel(rel, expected_lane=expected_lane) for rel in delete_files_raw
    }

    # Copy/hardlink kept unchanged *.md files from base_dir into stage
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not (cur / d).is_symlink()
            and (expected_lane != "open" or d.lower() not in ("hidden", "private"))
        )
        for name in sorted(filenames):
            if not name.lower().endswith(".md"):
                continue
            src = cur / name
            if src.is_symlink() or not src.is_file():
                continue
            rel = PurePosixPath(src.relative_to(base).as_posix()).as_posix()
            if rel in delete_files or rel in unpacked_md:
                continue
            dst = (stage / rel).resolve()
            if not dst.is_relative_to(stage):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    # Apply logical SQLite delta on a fresh copy of base_dir/telemetry.sqlite
    base_db = base / TELEMETRY_DB_NAME
    stage_db = stage / TELEMETRY_DB_NAME
    if not base_db.is_file() or base_db.is_symlink():
        raise UsageError(
            "base generation missing telemetry.sqlite",
            details={"http_status": 409},
        )
    shutil.copy2(base_db, stage_db)

    raw_del_convs = delta_meta.get("delete_convs")
    raw_up_convs = delta_meta.get("upsert_convs")
    raw_up_events = delta_meta.get("upsert_events")
    if raw_del_convs is None:
        raw_del_convs = []
    if raw_up_convs is None:
        raw_up_convs = []
    if raw_up_events is None:
        raw_up_events = []
    if not isinstance(raw_del_convs, list) or not all(isinstance(c, str) for c in raw_del_convs):
        raise UsageError("malformed delete_convs in delta payload")
    if not isinstance(raw_up_convs, list):
        raise UsageError("malformed upsert_convs in delta payload")
    if not isinstance(raw_up_events, list):
        raise UsageError("malformed upsert_events in delta payload")

    for row in raw_up_convs:
        if not isinstance(row, list) or len(row) != len(_CONV_COLS):
            raise UsageError("malformed conversation row in delta payload")
    for row in raw_up_events:
        if not isinstance(row, list) or len(row) != len(_EVENT_COLS):
            raise UsageError("malformed event row in delta payload")

    delete_convs = [str(c) for c in raw_del_convs]
    upsert_convs = raw_up_convs
    upsert_events = raw_up_events
    replace_cids = sorted({*delete_convs, *(str(r[0]) for r in upsert_convs)})

    conn = sqlite3.connect(str(stage_db))
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA secure_delete = ON")
        with conn:
            for i in range(0, len(replace_cids), 500):
                batch = replace_cids[i : i + 500]
                ph = ",".join("?" for _ in batch)
                conn.execute(f"DELETE FROM events WHERE conv_id IN ({ph})", batch)
                conn.execute(f"DELETE FROM conversations WHERE conv_id IN ({ph})", batch)
            if upsert_convs:
                q_c = ",".join("?" for _ in _CONV_COLS)
                conn.executemany(
                    f"INSERT INTO conversations ({', '.join(_CONV_COLS)}) VALUES ({q_c})",
                    upsert_convs,
                )
            if upsert_events:
                q_e = ",".join("?" for _ in _EVENT_COLS)
                conn.executemany(
                    f"INSERT INTO events ({', '.join(_EVENT_COLS)}) VALUES ({q_e})",
                    upsert_events,
                )
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('generation', ?)",
                (expected_generation,),
            )
            if isinstance(manifest.get("detail"), str):
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('detail', ?)",
                    (manifest["detail"],),
                )
            if isinstance(manifest.get("time_zone"), str):
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('time_zone', ?)",
                    (manifest["time_zone"],),
                )
            if FTS5_AVAILABLE:
                has_fts = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events_fts'"
                ).fetchone()
                if has_fts:
                    conn.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
        conv_count = int(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
        ev_count = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
    except sqlite3.Error as exc:
        raise UsageError(f"failed applying delta telemetry rows: {exc}") from exc
    finally:
        conn.close()

    expected_convs = manifest.get("conversations")
    expected_evs = manifest.get("events")
    if isinstance(expected_convs, int) and conv_count != expected_convs:
        raise UsageError(
            f"delta conversation count mismatch: got {conv_count}, expected {expected_convs}"
        )
    if isinstance(expected_evs, int) and ev_count != expected_evs:
        raise UsageError(
            f"delta event count mismatch: got {ev_count}, expected {expected_evs}"
        )

    # Recompute db_sha256 & db_bytes for the freshly reconstructed SQLite DB
    rebuilt_manifest = dict(manifest)
    rebuilt_manifest["db_sha256"] = _sha256_file(stage_db)
    rebuilt_manifest["db_bytes"] = stage_db.stat().st_size
    mp = stage / TELEMETRY_MANIFEST_NAME
    mp.write_text(
        json.dumps(rebuilt_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(mp, 0o600)
            os.chmod(stage_db, 0o600)
    return {
        "manifest": rebuilt_manifest,
        "upserted_convs": len(upsert_convs),
        "deleted_convs": len(delete_convs),
        "upserted_files": len(unpacked_md),
        "deleted_files": len(delete_files),
    }


__all__ = [
    "DELTA_META_MEMBER",
    "apply_delta_bundle",
    "build_delta_bundle",
    "compute_delta_plan",
    "compute_machine_delta_index",
]
