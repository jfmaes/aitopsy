"""Newline-delimited JSON-RPC 2.0 over stdio for MCP protocol ``2025-06-18``.

One UTF-8 JSON object per line in, one compact single-line JSON object per line out
(flushed). Nothing else is ever written to stdout. Supported methods: ``initialize``,
``notifications/initialized``, ``ping``, ``tools/list``, ``tools/call``. Notifications
never get a response; EOF exits 0. Batches, malformed or non-UTF-8 JSON, duplicate
keys, non-finite numbers, and frames over :data:`MAX_FRAME` bytes are rejected; an
oversized frame is discarded chunk by chunk without being buffered.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from aitopsy import __version__
from aitopsy.config import AitopsyConfig
from aitopsy.mcp.scope import Binding
from aitopsy.mcp.tools import (
    UNAVAILABLE,
    InvalidArguments,
    ToolContext,
    ToolUnavailable,
    call_tool,
    tool_definitions,
)
from aitopsy.paths import AppPaths

PROTOCOL_VERSION = "2025-06-18"
MAX_FRAME = 64 * 1024
MAX_RESPONSE = 64 * 1024
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
SERVER_INFO = {"name": "aitopsy", "version": __version__}
_NOT_FOUND = object()


class _Reject(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _no_constant(_name: str) -> Any:
    raise ValueError("non-finite number")


def _finite(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def decode_frame(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
            parse_float=_finite,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise _Reject(PARSE_ERROR, "Parse error") from exc


def encode(message: dict[str, Any]) -> bytes:
    return json.dumps(
        message, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True
    ).encode("utf-8")


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def _tool_content(structured: dict[str, Any], *, is_error: bool) -> dict[str, Any]:
    text = encode(structured).decode("utf-8")
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}],
                           "structuredContent": structured}
    if is_error:
        out["isError"] = True
    return out


def _unavailable() -> dict[str, Any]:
    return _tool_content({"error": {"code": UNAVAILABLE}}, is_error=True)


class McpServer:
    """Stateful dispatcher (initialization gate) around one :class:`ToolContext`."""

    def __init__(self, context: ToolContext) -> None:
        self.context = context
        self.initialized = False

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Response for one decoded frame, or ``None`` for notifications."""
        if isinstance(message, list):
            return _error(None, INVALID_REQUEST, "Batch requests are not supported")
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "Invalid Request")
        msg_id = message.get("id", _NOT_FOUND)
        is_notification = msg_id is _NOT_FOUND
        method = message.get("method")
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or (
            set(message) - {"jsonrpc", "id", "method", "params"}
        ):
            return None if is_notification else _error(
                msg_id if _valid_id(msg_id) else None, INVALID_REQUEST, "Invalid Request")
        if is_notification:  # notifications/initialized included: never answered
            return None
        if not _valid_id(msg_id):
            return _error(None, INVALID_REQUEST, "Invalid Request")
        params = message.get("params", {})
        if not isinstance(params, dict):
            return _error(msg_id, INVALID_PARAMS, "Invalid params")
        try:
            return _result(msg_id, self._dispatch(method, params))
        except _Reject as exc:
            return _error(msg_id, exc.code, exc.message)
        except Exception:  # never leak internals
            return _error(msg_id, INTERNAL_ERROR, "Internal error")

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            if not isinstance(params.get("protocolVersion"), str):
                raise _Reject(INVALID_PARAMS, "Invalid params")
            self.initialized = True
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(SERVER_INFO),
            }
        if method == "ping":
            return {}
        if method not in ("tools/list", "tools/call"):
            raise _Reject(METHOD_NOT_FOUND, "Method not found")
        if not self.initialized:
            raise _Reject(INVALID_REQUEST, "Server not initialized")
        if method == "tools/list":
            return {"tools": tool_definitions()}
        if set(params) - {"name", "arguments", "_meta"} or not isinstance(params.get("name"), str):
            raise _Reject(INVALID_PARAMS, "Invalid params")
        try:
            structured = call_tool(params["name"], params.get("arguments"), self.context)
        except InvalidArguments as exc:
            raise _Reject(INVALID_PARAMS, "Invalid params") from exc
        except ToolUnavailable:
            return _unavailable()
        result = _tool_content(structured, is_error=False)
        if len(encode(result)) > MAX_RESPONSE - 256:
            if params["name"] != "aitopsy_search_local" or not structured.get("results"):
                return _unavailable()
            # A full page can fit once but exceed the frame limit when its
            # metadata is repeated as JSON inside the text mirror. Keep every
            # result in both views and the complete, gated structured payload.
            fields = ("view", "authority", "status", "span_ref")
            rows = [{key: row[key] for key in fields} for row in structured["results"]]
            result["content"][0]["text"] = encode({**structured, "results": rows}).decode("utf-8")
            if len(encode(result)) > MAX_RESPONSE - 256:
                return _unavailable()
        return result


def _read_frame(stdin: BinaryIO) -> tuple[bytes | None, bool]:
    """``(frame, oversized)``; ``(None, False)`` at EOF. Oversized input is drained."""
    line = stdin.readline(MAX_FRAME + 1)
    if not line:
        return None, False
    if line.endswith(b"\n") or len(line) <= MAX_FRAME:
        return line, False
    while line and not line.endswith(b"\n"):  # discard the remainder, never buffer it
        line = stdin.readline(MAX_FRAME)
    return b"", True


def _write(stdout: BinaryIO, message: dict[str, Any]) -> None:
    data = encode(message)
    if len(data) > MAX_RESPONSE:
        data = encode(_error(message.get("id"), INTERNAL_ERROR, "Response too large"))
    stdout.write(data + b"\n")
    stdout.flush()


def open_context(binding: Binding, paths: AppPaths, config: AitopsyConfig) -> ToolContext:
    """Read-only DB handles; ``blackboard.sqlite`` opens rw only inside record_feedback.

    A database that cannot be read honestly (a refused sealed read, see
    :mod:`aitopsy.board.readonly`) raises its :class:`ReadRefusedError` with guidance
    instead of being served around; an absent or unopenable one stays ``None``.
    """
    from aitopsy.board.connection import connect
    from aitopsy.board.readonly import ReadRefusedError
    from aitopsy.errors import AccessError

    def _ro(path: Path) -> sqlite3.Connection | None:
        if not path.is_file():
            return None
        try:
            return connect(path, readonly=True)
        except ReadRefusedError:
            raise
        except AccessError:
            return None

    def _rw() -> sqlite3.Connection | None:
        return connect(paths.board_path) if paths.board_path.is_file() else None

    from aitopsy.mcp.knowledge import local_stores
    from aitopsy.mcp.tools import config_stamp

    board = _ro(paths.board_path)
    projection = None
    try:
        projection = _ro(paths.state_dir / "projection.sqlite")
        return ToolContext(
            binding=binding, paths=paths, config=config,
            board=board, projection=projection,
            open_board_rw=_rw, kb_paths=kb_paths(paths, config),
            stores=local_stores(paths, config),
            extras={"config_stamp": config_stamp(paths.config_file)},
        )
    except BaseException:
        for conn in (board, projection):
            if conn is not None:
                conn.close()
        raise


def kb_paths(paths: AppPaths, config: AitopsyConfig) -> tuple[Path, ...]:
    """Configured local SQLite knowledge bases (``[sink]`` and ``[[sink.routes]]``)."""
    from aitopsy.sinks.registry import expand

    found: list[Path] = []
    entries = [config.sink, *config.sink_routes]
    for entry in entries:
        if entry.kind not in ("sqlite", "sqlite_kb"):
            continue
        dest = entry.destination or str(paths.state_dir / "sinks" / "knowledge.sqlite")
        path = expand(dest)
        if path not in found:
            found.append(path)
    return tuple(found)


def _report_unreadable(ctx: ToolContext, stderr: TextIO, shown: dict[str, str]) -> None:
    """One fixed line on stderr when a database becomes unreadable (never request data)."""
    now = {str(k): str(v) for k, v in (ctx.extras.get("unreadable") or {}).items()}
    for name, text in sorted(now.items()):
        if shown.get(name) != text:
            stderr.write(f"aitopsy mcp: {name} is unavailable: {text}\n")
            stderr.flush()
    shown.clear()
    shown.update(now)


def serve(
    binding: Binding,
    paths: AppPaths,
    config: AitopsyConfig,
    *,
    stdin: BinaryIO,
    stdout: BinaryIO,
    stderr: TextIO,
    context: ToolContext | None = None,
) -> int:
    """Serve until EOF on ``stdin``; returns the process exit code (0).

    ``stderr`` is accepted for the CLI contract but never receives request data.
    """
    ctx = context if context is not None else open_context(binding, paths, config)
    server = McpServer(ctx)
    shown: dict[str, str] = {}
    try:
        while True:
            frame, oversized = _read_frame(stdin)
            if frame is None:
                return 0
            if oversized:
                _write(stdout, _error(None, INVALID_REQUEST, "Request too large"))
                continue
            if not frame.strip():
                continue
            try:
                message = decode_frame(frame.rstrip(b"\r\n"))
            except _Reject as exc:
                _write(stdout, _error(None, exc.code, exc.message))
                continue
            response = server.handle(message)
            _report_unreadable(ctx, stderr, shown)
            if response is not None:
                _write(stdout, response)
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()
        stderr.flush()


__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "MAX_FRAME",
    "MAX_RESPONSE",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "PROTOCOL_VERSION",
    "McpServer",
    "decode_frame",
    "encode",
    "kb_paths",
    "open_context",
    "serve",
]
