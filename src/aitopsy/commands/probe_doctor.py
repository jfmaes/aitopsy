"""``aitopsy probe`` (discovery + host survey) and ``aitopsy doctor`` (diagnostics)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shlex
import shutil
import sqlite3
import stat
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from aitopsy import __version__
from aitopsy.board.connection import connect, pragmas, utc_now_iso
from aitopsy.board.migrate import Migration, load_migrations
from aitopsy.commands._common import as_result, board, jsonable, optional_module, scalar_count
from aitopsy.discovery import override_roots, resolve_roots, scan
from aitopsy.errors import AitopsyError, UsageError, VerificationError
from aitopsy.paths import wal_unsafe_reason

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

OPTIONAL_EXTRAS: dict[str, str] = {
    "protobuf": "google.protobuf",
    "local-embed": "sentence_transformers",
    "qdrant": "qdrant_client",
    "pgvector": "psycopg",
    "lancedb": "lancedb",
    "llamaindex": "llama_index",
    "eval": "inspect_ai",
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _sqlite_features() -> dict[str, Any]:
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            fts5 = True
        except sqlite3.OperationalError:
            fts5 = False
        json1 = bool(conn.execute("SELECT json_valid('{}')").fetchone()[0])
    finally:
        conn.close()
    return {"version": sqlite3.sqlite_version, "fts5": fts5, "json1": json1}


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "apple_silicon": sys.platform == "darwin" and platform.machine() == "arm64",
    }
    try:
        info["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        info["memory_bytes"] = None
    return info


def host_survey() -> dict[str, Any]:
    return {
        "aitopsy": __version__,
        "python": {"version": platform.python_version(), "ok": sys.version_info >= (3, 11)},
        "sqlite": _sqlite_features(),
        "uv": shutil.which("uv") is not None,
        "extras": {extra: _has_module(mod) for extra, mod in OPTIONAL_EXTRAS.items()},
        "hardware": _hardware(),
    }


def _endpoints(ctx: CommandContext, offline: bool) -> dict[str, Any]:
    if offline:
        return {"skipped": True, "reason": "--offline"}
    inference = optional_module("aitopsy.inference")
    probe = getattr(inference, "probe_endpoints", None)
    if not callable(probe):
        return {"skipped": True, "reason": "aitopsy.inference is not available in this build"}
    try:
        return {"skipped": False, "endpoints": jsonable(probe(ctx.config, timeout_s=0.3))}
    except AitopsyError as exc:
        return {"skipped": False, "error": exc.to_dict()}


def _sinks() -> dict[str, Any]:
    sinks = optional_module("aitopsy.sinks")
    lister = getattr(sinks, "list_sink_descriptors", None)
    if not callable(lister):
        return {"available": False, "reason": "aitopsy.sinks is not available in this build"}
    return {"available": True, "descriptors": jsonable(lister())}


def _record_stores(ctx: CommandContext, candidates: list[dict[str, Any]]) -> int:
    with board(ctx) as conn:
        now = utc_now_iso()
        for c in candidates:
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "schema_version, fingerprint, discovered_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(store_id) DO UPDATE SET status = excluded.status, "
                "schema_version = excluded.schema_version, fingerprint = excluded.fingerprint, "
                "discovered_at = excluded.discovered_at",
                (
                    c["store_id"],
                    c["adapter_id"],
                    c["path"],
                    c["kind"],
                    c["status"],
                    c["schema_version"],
                    c["fingerprint"],
                    now,
                ),
            )
    return len(candidates)


def run_probe(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    roots_override = list(getattr(args, "roots", None) or [])
    if roots_override:
        # Hermetic: the first --root acts as the profile home; no WSL/Windows cross-mounts.
        # Same resolver as `plan-run --root` ingest, so probe and ingest see one store set.
        try:
            roots = override_roots(ctx.config.sources, roots_override)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
    else:
        roots = resolve_roots(ctx.config.sources)
    report = scan(roots, config=ctx.config).to_dict()
    candidates = list(report["candidates"])
    # --no-record never opens the board read-write, so it neither creates nor migrates it.
    recorded = 0 if getattr(args, "no_record", False) else _record_stores(ctx, candidates)
    by_status: dict[str, int] = {}
    for c in candidates:
        by_status[c["status"]] = by_status.get(c["status"], 0) + 1
    out = {
        "roots": jsonable(roots),
        "stores": report,
        "summary": {"stores": len(candidates), "by_status": by_status, "recorded": recorded},
        "board": inspect_board(ctx.paths.board_path).to_dict(),
        "host": host_survey(),
        "endpoints": _endpoints(ctx, bool(getattr(args, "offline", False))),
        "sinks": _sinks(),
        "web_exports": ["chatgpt", "claude", "grok", "gemini", "perplexity"],
    }
    if ctx.config.sync.backend == "aitopsy_server":
        if bool(getattr(args, "offline", False)):
            out["sync_auth"] = {"skipped": True, "reason": "--offline"}
        else:
            out["sync_auth"] = {"skipped": False, "lanes": probe_sync_auth(ctx.config.sync)}
    return out


# -- read-only blackboard schema status ----------------------------------------------
# ``doctor``, ``probe --no-record`` and onboarding previews never create an absent board
# or apply migrations: an upgrade is the job of the next *write* command, after the
# operator could back up the state directory. A board is opened ``mode=ro`` (never
# ``immutable=1``, so a concurrent writer is honored); SQLite may leave an empty
# ``-wal``/``-shm`` lock-file pair next to a WAL board, the database file stays
# byte-identical. States: missing, uninitialized, current, outdated (pending migrations
# listed, never applied), newer, checksum_mismatch, broken, foreign, unreadable.
READABLE_STATES = frozenset({"current", "outdated"})
STATUS_OF: dict[str, str] = {
    "missing": "pass",
    "current": "pass",
    "uninitialized": "warn",
    "outdated": "warn",
    "newer": "fail",
    "checksum_mismatch": "fail",
    "broken": "fail",
    "foreign": "fail",
    "unreadable": "fail",
}


@dataclass(frozen=True, slots=True)
class BoardStatus:
    """Schema classification of one board path (states: see the section comment above)."""

    state: str
    path: str
    expected: int
    version: int | None = None
    pending: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    unknown: tuple[int, ...] = ()
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def readable(self) -> bool:
        return self.state in READABLE_STATES

    @property
    def status(self) -> str:
        return STATUS_OF.get(self.state, "fail")

    def message(self) -> str:
        if self.state == "missing":
            return (f"no blackboard yet at {self.path}; the first write command "
                    "(e.g. `aitopsy next` or `aitopsy plan-run`) creates it")
        if self.state == "uninitialized":
            return f"blackboard file at {self.path} is empty (no aitopsy schema yet)"
        if self.state == "current":
            return f"schema version {self.version}/{self.expected}"
        if self.state == "outdated":
            return (f"schema version {self.version}/{self.expected}: pending migrations "
                    f"{', '.join(self.pending)} (doctor never applies them)")
        if self.state == "newer":
            return (f"schema version {self.version} is newer than this aitopsy build "
                    f"({self.expected}); unknown migrations {list(self.unknown)}")
        if self.state == "checksum_mismatch":
            return ("applied migration(s) differ from this build's packaged SQL: "
                    + ", ".join(self.mismatched))
        if self.state == "foreign":
            return f"{self.path} is a SQLite database without aitopsy migrations"
        if self.state == "unreadable":
            return f"cannot open {self.path} read-only: {self.error}"
        return f"blackboard at {self.path} is damaged: {self.error}"

    def remediation(self, state_dir: str) -> str | None:
        if self.state in ("missing", "current"):
            return None
        if self.state == "uninitialized":
            return "run `aitopsy next` (or any write command) to initialize the schema"
        if self.state == "outdated":
            return (f"back up {state_dir} (blackboard.sqlite plus any -wal/-shm files, with no "
                    "aitopsy process running), then run a write command such as `aitopsy next` "
                    "to migrate; `aitopsy verify` and `aitopsy audit-claims` can inspect the "
                    "board read-only before that")
        if self.state == "newer":
            return ("use the aitopsy build that created this board, or restore a backup taken "
                    "before that upgrade; do not run write commands with this build")
        if self.state == "checksum_mismatch":
            return ("reinstall the aitopsy build that created this board or restore a backup; "
                    "write commands refuse to migrate a board whose history changed")
        if self.state == "foreign":
            return "point --state-dir / AITOPSY_STATE_DIR at an aitopsy state directory"
        if self.state == "unreadable":
            return f"check that {state_dir} and its files are readable by this user"
        return f"restore {state_dir} from a backup; the current file is not a usable board"

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "path": self.path,
            "version": self.version,
            "expected": self.expected,
            "pending": list(self.pending),
            "mismatched": list(self.mismatched),
            "unknown": list(self.unknown),
            "error": self.error,
            **self.extra,
        }


def _label(migration: Migration) -> str:
    return f"{migration.version:03d}_{migration.name}"


def _classify(
    conn: sqlite3.Connection, path: str, packaged: list[Migration]
) -> BoardStatus:
    expected = len(packaged)
    tables = {str(r[0]) for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not tables:
        return BoardStatus("uninitialized", path, expected)
    if "schema_migrations" not in tables:
        return BoardStatus("foreign", path, expected)
    rows = conn.execute(
        "SELECT version, name, checksum FROM schema_migrations ORDER BY version").fetchall()
    applied = {int(r[0]): (str(r[1]), str(r[2])) for r in rows}
    if not applied:
        return BoardStatus("uninitialized", path, expected)
    version = max(applied)
    by_version = {m.version: m for m in packaged}
    mismatched = tuple(
        _label(by_version[v]) for v, (_name, checksum) in sorted(applied.items())
        if v in by_version and checksum != by_version[v].checksum
    )
    if mismatched:
        return BoardStatus("checksum_mismatch", path, expected, version, mismatched=mismatched)
    if sorted(applied) != list(range(1, version + 1)):
        missing = sorted(set(range(1, version + 1)) - set(applied))
        return BoardStatus("broken", path, expected, version,
                           error=f"applied migrations have gaps: {missing}")
    unknown = tuple(v for v in sorted(applied) if v not in by_version)
    if unknown:
        return BoardStatus("newer", path, expected, version, unknown=unknown)
    pending = tuple(_label(m) for m in packaged if m.version not in applied)
    if pending:
        return BoardStatus("outdated", path, expected, version, pending=pending)
    return BoardStatus("current", path, expected, version)


def inspect_board(path: Path, migrations: list[Migration] | None = None) -> BoardStatus:
    """Classify the board at ``path`` without creating, migrating or writing it."""
    packaged = migrations if migrations is not None else load_migrations()
    expected = len(packaged)
    label = str(path)
    if not path.exists():
        return BoardStatus("missing", label, expected)
    if not path.is_file():
        return BoardStatus("broken", label, expected, error="not a regular file")
    if path.stat().st_size == 0:
        return BoardStatus("uninitialized", label, expected)
    try:
        conn = connect(path, readonly=True)
    except AitopsyError as exc:
        return BoardStatus("unreadable", label, expected, error=exc.message)
    except sqlite3.Error as exc:  # e.g. "file is not a database" while setting pragmas
        return _failed(label, expected, exc)
    with closing(conn):
        try:
            return _classify(conn, label, packaged)
        except sqlite3.Error as exc:
            return _failed(label, expected, exc)


def _failed(label: str, expected: int, exc: sqlite3.Error) -> BoardStatus:
    text = str(exc)
    readonly = "readonly" in text or "unable to open" in text
    return BoardStatus("unreadable" if readonly else "broken", label, expected, error=text)


@contextmanager
def readonly_board(path: Path) -> Iterator[sqlite3.Connection]:
    """A ``mode=ro`` connection to an existing board (never creates or migrates)."""
    conn = connect(path, readonly=True)
    try:
        yield conn
    finally:
        conn.close()


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Column names of ``table`` (empty when an older schema lacks it)."""
    if not table.isidentifier():
        raise ValueError(f"not a table name: {table!r}")
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


# -- doctor ---------------------------------------------------------------------------
def _check(cid: str, status: str, message: str, remediation: str | None = None) -> dict:
    return {"id": cid, "status": status, "message": message, "remediation": remediation}


def mount_fstype(path: Path, mounts_file: Path = Path("/proc/mounts")) -> str | None:
    """Filesystem type of the mount holding ``path`` (Linux only; ``None`` elsewhere)."""
    try:
        lines = mounts_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    target = path.resolve().as_posix()
    best: tuple[int, str] | None = None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mount = parts[1].replace("\\040", " ")
        prefix = mount.rstrip("/") + "/"
        if (target == mount or target.startswith(prefix) or mount == "/") and (
            best is None or len(mount) > best[0]
        ):
            best = (len(mount), parts[2])
    return best[1] if best else None


def _board_checks(ctx: CommandContext) -> list[dict[str, Any]]:
    """Read-only board diagnostics: never creates, migrates or writes the blackboard."""
    status = inspect_board(ctx.paths.board_path)
    state_dir = str(ctx.paths.state_dir)
    migrations = _check("board.migrations", status.status, status.message(),
                        status.remediation(state_dir))
    migrations["board"] = status.to_dict()
    out: list[dict[str, Any]] = [migrations]
    if status.state == "missing":
        out.append(_check("board.wal", "pass", "deferred: the blackboard is created in WAL mode "
                          "by the first write command (see state.wal_safe)"))
        return out
    if not status.readable:
        return out
    with readonly_board(ctx.paths.board_path) as conn:
        mode = str(pragmas(conn)["journal_mode"]).lower()
        out.append(
            _check(
                "board.wal",
                "pass" if mode == "wal" else "fail",
                f"journal_mode={mode}",
                None if mode == "wal" else "move --state-dir to a local filesystem",
            )
        )
        qc = conn.execute("PRAGMA quick_check").fetchone()[0]
        out.append(
            _check(
                "board.integrity",
                "pass" if qc == "ok" else "fail",
                f"quick_check={qc}",
                None if qc == "ok" else "restore the state dir from backup",
            )
        )
        if {"root_path", "included"} <= table_columns(conn, "source_stores"):
            unreadable = [
                str(r["root_path"])
                for r in conn.execute("SELECT root_path FROM source_stores WHERE included = 1")
                if not os.access(str(r["root_path"]), os.R_OK)
            ]
            out.append(
                _check(
                    "sources.permissions",
                    "warn" if unreadable else "pass",
                    f"{len(unreadable)} registered store(s) unreadable",
                    "re-run `aitopsy probe` or fix permissions" if unreadable else None,
                )
            )
        if "state" in table_columns(conn, "sink_outbox"):
            failed = scalar_count(
                conn, "SELECT COUNT(*) FROM sink_outbox WHERE state = 'FAILED_RETRYABLE'"
            )
            pending = scalar_count(
                conn, "SELECT COUNT(*) FROM sink_outbox WHERE state = 'PENDING'")
            out.append(
                _check(
                    "outbox.health",
                    "warn" if failed else "pass",
                    f"{pending} pending, {failed} failed-retryable",
                    "run `aitopsy sync --retry`" if failed else None,
                )
            )
    return out


def _config_checks(ctx: CommandContext) -> list[dict[str, Any]]:
    cfg_file = ctx.paths.config_file
    if not cfg_file.is_file():
        return [_check("config.integrity", "pass", "no config.toml; safe defaults in use")]
    out = [_check("config.integrity", "pass", "config.toml parsed and validated")]
    mode = cfg_file.stat().st_mode
    if os.name != "nt" and mode & (stat.S_IWGRP | stat.S_IWOTH):
        out.append(
            _check(
                "config.permissions",
                "warn",
                "config.toml is group/world-writable",
                "chmod 600 the config file",
            )
        )
    return out


def _sink_checks(ctx: CommandContext) -> list[dict[str, Any]]:
    sinks = optional_module("aitopsy.sinks")
    resolver = getattr(sinks, "resolve_sinks", None)
    if not callable(resolver):
        return [
            _check(
                "sinks.reachable",
                "warn",
                "aitopsy.sinks is not available in this build",
                "upgrade aitopsy",
            )
        ]
    try:
        resolved = resolver(ctx.config, ctx.paths)
    except AitopsyError as exc:
        # A sink is configured at S6; until then a resolution problem is advisory only.
        return [_check("sinks.reachable", "warn", exc.message, "fix [sink] in config.toml")]
    count = len(resolved) if hasattr(resolved, "__len__") else 1
    return [_check("sinks.reachable", "pass", f"{count} sink(s) resolved")]


class _ProbeRedirect(Exception):
    """Raised without following HTTP redirects during sync auth probing."""

    def __init__(self, code: int, location: str) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code
        self.location = location


class _NoRedirectProbeHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        location = str(headers.get("Location") or newurl or "") if headers is not None else newurl
        raise _ProbeRedirect(code, location)


def _sync_probe_origin(raw_url: str) -> tuple[str, str, str] | None:
    """Validate an exact http(s) origin URL; return ``(clean_url, origin, host)``."""
    clean = raw_url.strip().rstrip("/")
    parsed = urlsplit(clean)
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    host = parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    origin = f"{parsed.scheme.lower()}://{host_fmt}{port_part}"
    return clean, origin, host.lower()


def _is_cf_access_redirect(location: str) -> bool:
    if not location:
        return False
    parsed = urlsplit(location)
    host = (parsed.hostname or "").lower()
    if host == "cloudflareaccess.com" or host.endswith(".cloudflareaccess.com"):
        return True
    return "/cdn-cgi/access/" in (parsed.path or "").lower()


def _redirect_probe_result(
    lane: str, origin: str, code: int, location: str, env_name: str, field_name: str, ep_field: str
) -> dict[str, Any]:
    if _is_cf_access_redirect(location):
        return {
            "lane": lane,
            "endpoint": origin,
            "status": "fail",
            "kind": "cf_access_redirect",
            "http_status": code,
            "message": (
                f"SYNC AUTH: {lane} endpoint ({origin}) redirected to "
                f"Cloudflare Access login (HTTP {code})."
            ),
            "remediation": (
                f"Reauthenticate your Cloudflare Access session "
                f"(e.g. `cloudflared access login {origin}`) and verify {env_name} "
                f"([sync].{field_name}), then re-run `aitopsy doctor`."
            ),
        }
    return {
        "lane": lane,
        "endpoint": origin,
        "status": "warn",
        "kind": "redirect",
        "http_status": code,
        "message": (
            f"SYNC AUTH: {lane} endpoint ({origin}) returned HTTP {code} "
            "redirect (not followed)."
        ),
        "remediation": (
            f"Point [sync].{ep_field} directly at aitopsy server without redirects, "
            "then re-run `aitopsy doctor`."
        ),
    }


def _probe_single_sync_lane(
    lane: str, raw_ep: str, env_name: str, token: str, *, timeout_s: float
) -> dict[str, Any]:
    """Read-only HTTP auth probe against ``GET /v1/machines`` (no redirects, no body read)."""
    target = _sync_probe_origin(raw_ep)
    field_name = "private_token_env" if lane == "private" else "token_env"
    ep_field = "private_endpoint" if lane == "private" else "endpoint"
    if target is None:
        return {
            "lane": lane,
            "endpoint": None,
            "status": "fail",
            "kind": "invalid_endpoint",
            "http_status": None,
            "message": f"SYNC AUTH: {lane} [sync].{ep_field} is not a valid http(s) origin URL.",
            "remediation": f"Fix [sync].{ep_field} in config.toml, then re-run `aitopsy doctor`.",
        }
    clean_url, origin, host = target
    handlers: list[Any] = [_NoRedirectProbeHandler()]
    if lane == "private" or host in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(
        f"{clean_url}/v1/machines",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "aitopsy-doctor/1",
        },
        method="GET",
    )
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            code = int(getattr(resp, "status", resp.getcode()))
        if 200 <= code < 300:
            return {
                "lane": lane,
                "endpoint": origin,
                "status": "pass",
                "kind": "ok",
                "http_status": code,
                "message": f"{lane} sync auth ok ({origin})",
                "remediation": None,
            }
        return {
            "lane": lane,
            "endpoint": origin,
            "status": "warn",
            "kind": "http_error",
            "http_status": code,
            "message": f"SYNC AUTH: {lane} probe to {origin} returned HTTP {code}.",
            "remediation": f"Check aitopsy server health at {origin}, then re-run `aitopsy doctor`.",
        }
    except _ProbeRedirect as redir:
        return _redirect_probe_result(
            lane, origin, redir.code, redir.location, env_name, field_name, ep_field
        )
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        with closing(exc):
            if code in (301, 302, 303, 307, 308):
                location = str(exc.headers.get("Location") or "") if exc.headers else ""
                return _redirect_probe_result(
                    lane, origin, code, location, env_name, field_name, ep_field
                )
            if code in (401, 403):
                return {
                    "lane": lane,
                    "endpoint": origin,
                    "status": "fail",
                    "kind": "auth_rejected",
                    "http_status": code,
                    "message": (
                        f"SYNC AUTH: {lane} bearer token rejected by {origin} (HTTP {code})."
                    ),
                    "remediation": (
                        f"Renew the {lane} bearer token and update {env_name} "
                        f"(or reauthenticate Cloudflare Access if fronting {origin}), "
                        "then re-run `aitopsy doctor`."
                    ),
                }
            return {
                "lane": lane,
                "endpoint": origin,
                "status": "warn",
                "kind": "http_error",
                "http_status": code,
                "message": f"SYNC AUTH: {lane} probe to {origin} returned HTTP {code}.",
                "remediation": (
                    f"Check aitopsy server health at {origin}, then re-run `aitopsy doctor`."
                ),
            }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = exc.reason if isinstance(exc, urllib.error.URLError) and exc.reason else exc
        err_kind = type(reason).__name__
        return {
            "lane": lane,
            "endpoint": origin,
            "status": "warn",
            "kind": "unreachable",
            "http_status": None,
            "message": (
                f"SYNC AUTH: {lane} endpoint ({origin}) unreachable ({err_kind}); "
                "live auth check skipped."
            ),
            "remediation": (
                f"Check network or tunnel connectivity to {origin}, then re-run `aitopsy doctor`."
            ),
        }


def probe_sync_auth(sync: Any, *, timeout_s: float = 1.5) -> list[dict[str, Any]]:
    """Probe configured ``aitopsy_server`` endpoints for opaque-token or CF Access rejection."""
    from aitopsy.commands.ux_cmd import sync_lane_token_states

    if sync.backend != "aitopsy_server":
        return []
    results: list[dict[str, Any]] = []
    for lane, _field, env_name, state, token in sync_lane_token_states(sync):
        if state != "ok":
            continue
        raw_ep = (sync.private_endpoint if lane == "private" else sync.endpoint) or ""
        if not raw_ep.strip():
            continue
        results.append(_probe_single_sync_lane(lane, raw_ep, env_name, token, timeout_s=timeout_s))
    return results


def _mirror_export_checks(ctx: CommandContext) -> list[dict[str, Any]]:
    """Surface frozen, incomplete, or stale mirror exports using cached metadata only."""
    from aitopsy.commands.find_cmd import export_health_entries, format_export_warnings
    from aitopsy.commands.ux_cmd import (
        WEB_EXPORT_REMEDY,
        _mirror_lane_stats,
        sync_credential_warnings,
        web_export_warnings,
    )

    raw_out = ctx.config.transcripts.out or "~/aitopsy-transcripts"
    mirror_dir = Path(raw_out).expanduser()
    lanes = _mirror_lane_stats(mirror_dir / "open") + _mirror_lane_stats(mirror_dir / "hidden")
    checks = []
    stale = web_export_warnings(lanes)
    if stale:
        checks.append(_check("mirror.web_export", "warn", " | ".join(stale), WEB_EXPORT_REMEDY))
    auth = sync_credential_warnings(ctx.config.sync)
    live = probe_sync_auth(ctx.config.sync)
    if auth or live:
        messages = [msg for msg, _ in auth]
        fixes = [fix for _, fix in auth]
        statuses = ["warn"] * len(auth)
        for item in live:
            statuses.append(str(item["status"]))
            if item["status"] != "pass" or not auth:
                messages.append(str(item["message"]))
            if item["remediation"]:
                fixes.append(str(item["remediation"]))
        overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
        checks.append(_check(
            "sync.auth",
            overall,
            " ".join(messages),
            " ".join(fixes) if fixes else None,
        ))
    entries = export_health_entries(mirror_dir, ctx.paths.cache_dir)
    if not entries:
        return checks
    warnings = format_export_warnings(entries, mirror_dir, lane="open")
    if warnings:
        frozen_or_incomplete = any(
            ent.get("open_frozen") is True or ent.get("complete") is False for ent in entries
        )
        quoted = shlex.quote(str(mirror_dir))
        remediation = (
            f"run `aitopsy transcripts --out {quoted} --explain --json`"
            if frozen_or_incomplete
            else f"run `aitopsy status --out {quoted}`"
        )
        checks.append(_check("mirror.export", "warn", " | ".join(warnings), remediation))
    else:
        message = f"open mirror export complete ({len(entries)} machine(s))"
        checks.append(_check("mirror.export", "pass", message))
    return checks


def doctor_report(ctx: CommandContext) -> dict[str, Any]:
    survey = host_survey()
    checks = [
        _check(
            "python.version",
            "pass" if survey["python"]["ok"] else "fail",
            f"Python {survey['python']['version']}",
            "install Python 3.11+",
        ),
        _check(
            "sqlite.features",
            "pass" if survey["sqlite"]["json1"] else "fail",
            f"SQLite {survey['sqlite']['version']} fts5={survey['sqlite']['fts5']}",
            "use a Python build with a modern SQLite",
        ),
    ]
    state_dir = ctx.paths.state_dir
    reason = wal_unsafe_reason(
        state_dir, mount_fstype(state_dir) if sys.platform.startswith("linux") else None
    )
    checks.append(
        _check(
            "state.wal_safe",
            "fail" if reason else "pass",
            reason or f"state dir on a WAL-safe filesystem: {state_dir}",
            "set --state-dir / AITOPSY_STATE_DIR to native local storage",
        )
    )
    if not reason:
        try:
            checks.extend(_board_checks(ctx))
        except AitopsyError as exc:
            checks.append(_check("board.open", "fail", exc.message, "check state dir access"))
        except sqlite3.Error as exc:  # read-only open/queries on a damaged board
            checks.append(_check("board.open", "fail", f"blackboard unreadable: {exc}",
                                 "restore the state dir from backup"))
    checks.extend(_config_checks(ctx))
    checks.extend(_sink_checks(ctx))
    checks.extend(_mirror_export_checks(ctx))
    checks.append(
        _check(
            "helpers.uv",
            "pass" if survey["uv"] else "warn",
            "uv found" if survey["uv"] else "uv not on PATH",
            None if survey["uv"] else "install uv or use `python3 -m aitopsy`",
        )
    )
    summary = {s: sum(1 for c in checks if c["status"] == s) for s in ("pass", "warn", "fail")}
    status = "fail" if summary["fail"] else ("warn" if summary["warn"] else "pass")
    return {"status": status, "summary": summary, "checks": checks, "paths": ctx.paths.to_dict()}


def run_doctor(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    report = doctor_report(ctx)
    if getattr(args, "strict", False) and report["status"] == "fail":
        raise VerificationError("doctor found failing checks", details=report)
    return as_result(json.loads(json.dumps(report, default=str)))


__all__ = [
    "READABLE_STATES",
    "BoardStatus",
    "doctor_report",
    "host_survey",
    "inspect_board",
    "mount_fstype",
    "probe_sync_auth",
    "readonly_board",
    "run_doctor",
    "run_probe",
    "table_columns",
]
