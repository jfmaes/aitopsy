"""Single-lane central ``aitopsy server`` (HTTP sync + read-only ``/mcp``).

100% Python stdlib. Each server process serves strictly ONE lane:
  - ``--lane open``: accepts and serves ``open`` manifests/SQLite only.
  - ``--lane private``: accepts and serves ``hidden`` manifests/SQLite only,
    isolated in its own root directory and process (never mixed with ``open``).
"""

from __future__ import annotations

import hmac
import json
import os
import re
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import parse_qs, unquote, urlparse, urlsplit

from aitopsy.cf_access import CfAccessVerifier, load_cf_access_config
from aitopsy.config import AitopsyConfig
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.recall import RecallDbPool, recall_conversations
from aitopsy.remote.bundle import (
    DEFAULT_MAX_EXPANDED_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    validate_generation_id,
    validate_machine_name,
)
from aitopsy.remote.mcp_ingest import LOG_CONVERSATION_TOOL, ingest_mcp_conversation
from aitopsy.remote.store import ServerLaneStore
from aitopsy.transcripts_mcp import (
    MAX_BODY_BYTES,
    MCP_HTTP_BUDGET_S,
    SOCKET_TIMEOUT_S,
    TranscriptStore,
    _host_only,
    _rpc_error,
    _serialize_bounded_rpc,
    handle_rpc,
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_GEN_PATH_RE = re.compile(r"^/v1/machines/([^/]+)/generations/([^/]+)$")
_DELTA_PLAN_PATH_RE = re.compile(r"^/v1/machines/([^/]+)/delta/plan$")
_DELTA_COMMIT_PATH_RE = re.compile(r"^/v1/machines/([^/]+)/delta/commit/([^/]+)/([^/]+)$")
_MACH_PATH_RE = re.compile(r"^/v1/machines/([^/]+)$")


def _extract_bearer(header_value: str | None) -> str | None:
    if not header_value:
        return None
    parts = header_value.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _const_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def make_remote_server(
    store: ServerLaneStore,
    host: str,
    port: int,
    *,
    lane_token: str | None = None,
    machine_tokens: dict[str, str] | None = None,
    cf_access: CfAccessVerifier | None = None,
    allowed_hosts: tuple[str, ...] = (),
    allow_unauthenticated_loopback: bool = False,
    allow_mcp_ingest: bool = False,
    allow_cf_mcp_ingest: bool = False,
    config: AitopsyConfig | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
) -> ThreadingHTTPServer:
    """Create a single-lane ``ThreadingHTTPServer`` serving sync API + ``POST /mcp``."""
    m_tokens: dict[str, str] = {
        k: v for k, v in (machine_tokens or {}).items() if isinstance(k, str) and v
    }
    if cf_access is not None and store.lane == "private":
        raise UsageError(
            "Cloudflare Access JWT auth is supported for --lane open only; "
            "use bearer tokens (and Tailscale/LAN) for --lane private"
        )
    has_auth = bool(lane_token) or bool(m_tokens) or cf_access is not None
    if not has_auth and not (allow_unauthenticated_loopback and host in _LOOPBACK_HOSTS):
        raise UsageError(
            "authentication required (--token-env, [server.machine_tokens], or "
            "--cf-access-config); refusing to start an unauthenticated aitopsy server"
        )

    extra_hosts = [h.strip().lower() for h in allowed_hosts if h.strip()]
    if cf_access is not None and cf_access.cfg.hostname:
        extra_hosts.append(cf_access.cfg.hostname.strip().lower())
    permitted_hosts = frozenset({*_LOOPBACK_HOSTS, host.lower(), *extra_hosts})

    mcp_store = TranscriptStore(
        store.root,
        allowed_lane=store.manifest_lane,
        machine_dir_resolver=store.resolve_committed_machines,
    )
    recall_pool = RecallDbPool(allowed_lane=store.manifest_lane)
    store.add_evict_hook(recall_pool.evict)

    def _is_any_known_token(token: str | None) -> bool:
        if not token:
            return False
        if _const_eq(token, lane_token):
            return True
        return any(_const_eq(token, expected) for expected in m_tokens.values())

    def _authorize_read(headers: Any, *, allow_cf: bool = False) -> tuple[bool, int]:
        if not has_auth and allow_unauthenticated_loopback and host in _LOOPBACK_HOSTS:
            return True, HTTPStatus.OK
        bearer = _extract_bearer(headers.get("Authorization"))
        if _is_any_known_token(bearer):
            return True, HTTPStatus.OK
        if allow_cf and cf_access is not None:
            jwt_hdr = (headers.get("Cf-Access-Jwt-Assertion") or "").strip()
            if cf_access.verify(jwt_hdr) is not None:
                return True, HTTPStatus.OK
        return False, HTTPStatus.UNAUTHORIZED

    def _authorize_write(headers: Any, machine: str) -> tuple[bool, int, str]:
        if not has_auth and allow_unauthenticated_loopback and host in _LOOPBACK_HOSTS:
            return True, HTTPStatus.OK, ""
        bearer = _extract_bearer(headers.get("Authorization"))
        if not bearer:
            return False, HTTPStatus.UNAUTHORIZED, "unauthorized"
        if _const_eq(bearer, lane_token):
            return True, HTTPStatus.OK, ""
        expected_mach = m_tokens.get(machine)
        if expected_mach and _const_eq(bearer, expected_mach):
            return True, HTTPStatus.OK, ""
        if any(_const_eq(bearer, v) for v in m_tokens.values()):
            return False, HTTPStatus.FORBIDDEN, "token not authorized for this machine"
        return False, HTTPStatus.UNAUTHORIZED, "unauthorized"

    put_sem = threading.BoundedSemaphore(2)
    mcp_ingest_sem = threading.BoundedSemaphore(4)
    put_chunk_bytes = 65_536

    def _authorize_mcp_ingest_machine(headers: Any, machine: str) -> None:
        if not has_auth and allow_unauthenticated_loopback and host in _LOOPBACK_HOSTS:
            return
        bearer = _extract_bearer(headers.get("Authorization"))
        if _const_eq(bearer, lane_token):
            return
        expected_mach = m_tokens.get(machine)
        if expected_mach and _const_eq(bearer, expected_mach):
            return
        if bearer and any(_const_eq(bearer, v) for v in m_tokens.values()):
            raise PolicyBlockedError(f"token not authorized for {machine}")
        if allow_cf_mcp_ingest and store.lane == "open" and cf_access is not None:
            jwt_hdr = (headers.get("Cf-Access-Jwt-Assertion") or "").strip()
            if cf_access.verify(jwt_hdr) is not None:
                return
        raise PolicyBlockedError("unauthorized for MCP write")

    class _Handler(BaseHTTPRequestHandler):
        timeout = SOCKET_TIMEOUT_S

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(SOCKET_TIMEOUT_S)

        def log_message(self, format: str, *args: Any) -> None:
            return  # never log bearer tokens, JWTs, or headers

        def _send_bytes(
            self,
            status: int,
            raw: bytes,
            content_type: str | None = "application/json; charset=utf-8",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            if content_type and raw:
                self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def _send_json(
            self,
            status: int,
            body: dict[str, Any] | list[Any] | None,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            if body is None:
                self._send_bytes(status, b"", content_type=None, extra_headers=extra_headers)
                return
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, extra_headers=extra_headers)

        def _check_host_and_origin(self) -> bool:
            req_host = self.headers.get("Host", "")
            if not req_host or _host_only(req_host) not in permitted_hosts:
                self._send_json(HTTPStatus.MISDIRECTED_REQUEST, {"error": "invalid host"})
                return False
            origin = self.headers.get("Origin", "").strip()
            if origin:
                origin_host = (urlparse(origin).hostname or "").lower()
                if origin_host not in permitted_hosts:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden origin"})
                    return False
            return True

        def do_GET(self) -> None:
            if not self._check_host_and_origin():
                return
            path = urlsplit(self.path).path
            if path == "/mcp":
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "POST /mcp only"})
                return
            if path == "/v1/changes":
                ok, code = _authorize_read(self.headers, allow_cf=(store.lane == "open"))
                if not ok:
                    self._send_json(code, {"error": "unauthorized"})
                    return
                qs = parse_qs(urlsplit(self.path).query)
                try:
                    since = int((qs.get("since") or ["0"])[0])
                    limit = int((qs.get("limit") or ["100"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid since or limit"})
                    return
                if since < 0 or since > (1 << 62) or limit < 1:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid since or limit"})
                    return
                inc_raw = (qs.get("include_text") or ["0"])[0].strip().lower()
                include_text = inc_raw in ("1", "true", "yes")
                feed = store.read_changes(
                    since=since,
                    limit=limit,
                    include_text=include_text,
                )
                self._send_json(HTTPStatus.OK, feed)
                return
            if path == "/v1/machines":
                ok, code = _authorize_read(self.headers)
                if not ok:
                    self._send_json(code, {"error": "unauthorized"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"lane": store.lane, "machines": store.list_machines()},
                )
                return
            m = _GEN_PATH_RE.match(path)
            if m:
                ok, code = _authorize_read(self.headers)
                if not ok:
                    self._send_json(code, {"error": "unauthorized"})
                    return
                machine = unquote(m.group(1))
                generation = unquote(m.group(2))
                try:
                    validate_machine_name(machine)
                    validate_generation_id(generation)
                    packed = store.pack_committed_generation(
                        machine, generation, max_expanded_bytes=max_expanded_bytes
                    )
                except UsageError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if packed is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "generation not found"})
                    return
                bundle_bytes, sha = packed
                self._send_bytes(
                    HTTPStatus.OK,
                    bundle_bytes,
                    content_type="application/gzip",
                    extra_headers={"X-Aitopsy-Bundle-Sha256": sha},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_PUT(self) -> None:
            if not self._check_host_and_origin():
                return
            path = urlsplit(self.path).path
            m = _GEN_PATH_RE.match(path)
            if not m:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            machine = unquote(m.group(1))
            generation = unquote(m.group(2))
            try:
                validate_machine_name(machine)
                validate_generation_id(generation)
            except UsageError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            ok, code, msg = _authorize_write(self.headers, machine)
            if not ok:
                self._send_json(code, {"error": msg})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
                return
            if length > max_upload_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"bundle exceeds max_upload_bytes ({max_upload_bytes})"},
                )
                return
            if not put_sem.acquire(blocking=False):
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "upload concurrency limit reached; retry shortly"},
                    extra_headers={"Retry-After": "5"},
                )
                return
            try:
                self.connection.settimeout(60.0)
                buf = bytearray()
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(put_chunk_bytes, remaining))
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > max_upload_bytes:
                        self._send_json(
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"error": f"bundle exceeds max_upload_bytes ({max_upload_bytes})"},
                        )
                        return
                    buf.extend(chunk)
                    remaining -= len(chunk)
                if len(buf) != length:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "truncated upload"})
                    return
                try:
                    result = store.commit_bundle(
                        machine,
                        generation,
                        bytes(buf),
                        max_upload_bytes=max_upload_bytes,
                        max_expanded_bytes=max_expanded_bytes,
                    )
                except UsageError as exc:
                    status = (
                        HTTPStatus.CONFLICT
                        if exc.details.get("http_status") == 409
                        else HTTPStatus.BAD_REQUEST
                    )
                    self._send_json(status, {"error": str(exc)})
                    return
                except OSError:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "server storage error"}
                    )
                    return
            finally:
                self.connection.settimeout(SOCKET_TIMEOUT_S)
                put_sem.release()
            self._send_json(HTTPStatus.OK, result)

        def do_DELETE(self) -> None:
            if not self._check_host_and_origin():
                return
            path = urlsplit(self.path).path
            m = _MACH_PATH_RE.match(path)
            if not m:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            machine = unquote(m.group(1))
            try:
                validate_machine_name(machine)
            except UsageError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            ok, code, msg = _authorize_write(self.headers, machine)
            if not ok:
                self._send_json(code, {"error": msg})
                return
            try:
                result = store.withdraw_machine(machine)
            except OSError:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "server storage error"}
                )
                return
            self._send_json(HTTPStatus.OK, result)

        def do_POST(self) -> None:
            if not self._check_host_and_origin():
                return
            path = urlsplit(self.path).path

            # 1) Delta negotiation: POST /v1/machines/<machine>/delta/plan
            dm_plan = _DELTA_PLAN_PATH_RE.match(path)
            if dm_plan:
                machine = unquote(dm_plan.group(1))
                try:
                    validate_machine_name(machine)
                except UsageError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                ok, code, msg = _authorize_write(self.headers, machine)
                if not ok:
                    self._send_json(code, {"error": msg})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                    return
                max_plan = min(max_upload_bytes, 32 * 1024 * 1024)
                if length <= 0 or length > max_plan:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                        if length > max_plan
                        else HTTPStatus.BAD_REQUEST,
                        {"error": "invalid delta plan payload size"},
                    )
                    return
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
                    return
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON object required"})
                    return
                try:
                    gen = validate_generation_id(str(body.get("generation") or ""))
                    c_files = body.get("files")
                    c_convs = body.get("conv_digests")
                    if not isinstance(c_files, dict) or not isinstance(c_convs, dict):
                        raise UsageError("delta plan requires 'files' and 'conv_digests' objects")
                    plan = store.plan_delta(machine, gen, c_files, c_convs)
                except UsageError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, plan)
                return

            # 2) Delta commit: POST /v1/machines/<machine>/delta/commit/<base>/<gen>
            dm_commit = _DELTA_COMMIT_PATH_RE.match(path)
            if dm_commit:
                machine = unquote(dm_commit.group(1))
                base_gen = unquote(dm_commit.group(2))
                gen = unquote(dm_commit.group(3))
                try:
                    validate_machine_name(machine)
                    validate_generation_id(base_gen)
                    validate_generation_id(gen)
                except UsageError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                ok, code, msg = _authorize_write(self.headers, machine)
                if not ok:
                    self._send_json(code, {"error": msg})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                    return
                if length <= 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
                    return
                if length > max_upload_bytes:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"error": f"delta exceeds max_upload_bytes ({max_upload_bytes})"},
                    )
                    return
                if not put_sem.acquire(blocking=False):
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "upload concurrency limit reached; retry shortly"},
                        extra_headers={"Retry-After": "5"},
                    )
                    return
                try:
                    self.connection.settimeout(60.0)
                    buf = bytearray()
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(put_chunk_bytes, remaining))
                        if not chunk:
                            break
                        if len(buf) + len(chunk) > max_upload_bytes:
                            self._send_json(
                                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                {"error": f"delta exceeds max_upload_bytes ({max_upload_bytes})"},
                            )
                            return
                        buf.extend(chunk)
                        remaining -= len(chunk)
                    if len(buf) != length:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "truncated upload"})
                        return
                    try:
                        result = store.commit_delta(
                            machine,
                            base_gen,
                            gen,
                            bytes(buf),
                            max_upload_bytes=max_upload_bytes,
                            max_expanded_bytes=max_expanded_bytes,
                        )
                    except UsageError as exc:
                        status = (
                            HTTPStatus.CONFLICT
                            if exc.details.get("http_status") == 409
                            else HTTPStatus.BAD_REQUEST
                        )
                        self._send_json(status, {"error": str(exc)})
                        return
                    except OSError:
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "server storage error"}
                        )
                        return
                finally:
                    self.connection.settimeout(SOCKET_TIMEOUT_S)
                    put_sem.release()
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/v1/recall":
                ok, code = _authorize_read(self.headers, allow_cf=(store.lane == "open"))
                if not ok:
                    self._send_json(code, {"error": "unauthorized"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                    return
                if length <= 0 or length > 32_768:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                        if length > 32_768
                        else HTTPStatus.BAD_REQUEST,
                        {"error": "invalid recall request size"},
                    )
                    return
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
                    return
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON object required"})
                    return
                try:
                    raw_limit = body.get("limit", 2)
                    raw_max_chars = body.get("max_chars", 1600)
                    if (
                        isinstance(raw_limit, bool)
                        or not isinstance(raw_limit, int)
                        or isinstance(raw_max_chars, bool)
                        or not isinstance(raw_max_chars, int)
                    ):
                        raise ValueError("limit and max_chars must be integers")
                    if not (1 <= raw_limit <= 5) or not (64 <= raw_max_chars <= 32768):
                        raise ValueError("limit or max_chars out of range")
                    lim_val = raw_limit
                    max_c_val = raw_max_chars
                    raw_excl_c = body.get("exclude_conv_ids", [])
                    raw_excl_s = body.get("exclude_session_ids", [])
                    if (
                        not isinstance(raw_excl_c, list)
                        or not all(isinstance(c, str) for c in raw_excl_c)
                        or not isinstance(raw_excl_s, list)
                        or not all(isinstance(s, str) for s in raw_excl_s)
                    ):
                        raise ValueError("exclude lists must be arrays of strings")
                except (ValueError, TypeError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid recall parameters"})
                    return
                query = str(body.get("query") or "")[:2000]
                res = recall_conversations(
                    store.resolve_committed_machines(),
                    query,
                    pool=recall_pool,
                    allowed_lane=store.manifest_lane,
                    project=body.get("project") if isinstance(body.get("project"), str) else None,
                    project_only=bool(body.get("project_only", False)),
                    limit=lim_val,
                    max_chars=max_c_val,
                    exclude_conv_ids={str(c) for c in raw_excl_c if isinstance(c, str)},
                    exclude_session_ids={str(s) for s in raw_excl_s if isinstance(s, str)},
                    include_delegated=bool(body.get("include_delegated", False)),
                    force=bool(body.get("force", False)),
                    explain=bool(body.get("explain", False)),
                )
                self._send_json(HTTPStatus.OK, {"lane": store.lane, **res})
                return

            if path != "/mcp":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            ok, code = _authorize_read(self.headers, allow_cf=(store.lane == "open"))
            if not ok:
                self._send_json(code, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
                return
            if length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"}
                )
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.OK, _rpc_error(None, -32700, "Parse error"))
                return
            req_deadline = time.monotonic() + MCP_HTTP_BUDGET_S
            extra_tools = (LOG_CONVERSATION_TOOL,) if allow_mcp_ingest else ()
            extra_handler = None
            if allow_mcp_ingest:
                req_headers = self.headers
                batch_writes = 0

                def _handle_extra(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
                    nonlocal batch_writes
                    if tool_name != "log_conversation":
                        raise UsageError(f"unknown tool: {tool_name}")
                    if batch_writes >= 1:
                        raise UsageError(
                            "at most one log_conversation call is allowed per JSON-RPC batch"
                        )
                    batch_writes += 1
                    if not mcp_ingest_sem.acquire(timeout=2.0):
                        raise UsageError("server busy: too many concurrent MCP writes; retry")
                    try:
                        return ingest_mcp_conversation(
                            store,
                            tool_args,
                            config=config,
                            authorize_machine=lambda m: _authorize_mcp_ingest_machine(
                                req_headers, m
                            ),
                            deadline=req_deadline,
                        )
                    finally:
                        mcp_ingest_sem.release()

                extra_handler = _handle_extra

            reply = handle_rpc(
                mcp_store,
                payload,
                deadline=req_deadline,
                extra_tools=extra_tools,
                extra_tool_handler=extra_handler,
            )
            if reply is None:
                self._send_json(HTTPStatus.ACCEPTED, None)
            else:
                bounded_raw, _exceeded = _serialize_bounded_rpc(reply)
                self._send_bytes(HTTPStatus.OK, bounded_raw)

    if ":" in host:
        class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        return _IPv6ThreadingHTTPServer((host, port), _Handler)
    return ThreadingHTTPServer((host, port), _Handler)


def run_server(args: Any, ctx: Any, *, err: TextIO | None = None) -> int:
    """CLI entry point for ``aitopsy server`` (long-running protocol command)."""
    err_out = err if err is not None else sys.stderr
    scfg = ctx.config.server
    lane = getattr(args, "lane", None) or scfg.lane
    host = getattr(args, "host", None) or scfg.host
    port = getattr(args, "port", None)
    if port is None:
        port = scfg.port
    raw_root = getattr(args, "root", None) or scfg.root
    if not raw_root:
        raise UsageError("--root (or [server].root in config.toml) is required")
    token_env = getattr(args, "token_env", None) or scfg.token_env
    lane_token = os.environ.get(token_env, "").strip() if token_env else None
    if token_env and not lane_token:
        raise UsageError(f"environment variable {token_env!r} is not set or empty")

    resolved_machine_tokens: dict[str, str] = {}
    for mach, env_name in scfg.machine_tokens.items():
        val = os.environ.get(env_name, "").strip()
        if not val:
            raise UsageError(
                f"environment variable {env_name!r} for [server.machine_tokens].{mach} is empty"
            )
        resolved_machine_tokens[mach] = val

    cf_access: CfAccessVerifier | None = None
    cf_path = getattr(args, "cf_access_config", None)
    if cf_path:
        cf_access = CfAccessVerifier(load_cf_access_config(Path(cf_path)))

    allow_unauth = bool(getattr(args, "allow_unauthenticated_loopback", False))
    allow_mcp_ingest = bool(getattr(args, "allow_mcp_ingest", False)) or bool(
        scfg.allow_mcp_ingest
    )
    allow_cf_mcp_ingest = bool(getattr(args, "allow_cf_mcp_ingest", False)) or bool(
        scfg.allow_cf_mcp_ingest
    )
    if allow_cf_mcp_ingest and not allow_mcp_ingest:
        raise UsageError("--allow-cf-mcp-ingest requires --allow-mcp-ingest")
    allowed_hosts = tuple(getattr(args, "allowed_hosts", None) or ())
    max_upload = int(scfg.max_upload_mb) * 1024 * 1024
    max_expanded = int(scfg.max_expanded_mb) * 1024 * 1024

    store = ServerLaneStore(Path(raw_root), lane=lane)
    server = make_remote_server(
        store,
        host,
        int(port),
        lane_token=lane_token,
        machine_tokens=resolved_machine_tokens,
        cf_access=cf_access,
        allowed_hosts=allowed_hosts,
        allow_unauthenticated_loopback=allow_unauth,
        allow_mcp_ingest=allow_mcp_ingest,
        allow_cf_mcp_ingest=allow_cf_mcp_ingest,
        config=ctx.config,
        max_upload_bytes=max_upload,
        max_expanded_bytes=max_expanded,
    )
    err_out.write(
        f"aitopsy server (--lane {lane}, mcp_ingest={'on' if allow_mcp_ingest else 'off'}, "
        f"cf_mcp_ingest={'on' if allow_cf_mcp_ingest else 'off'}) "
        f"listening on http://{host}:{port} (root={store.root})\n"
    )
    err_out.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = ["make_remote_server", "run_server"]
