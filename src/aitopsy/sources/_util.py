"""Stdlib helpers shared by source adapters: ids, JSON/JSONL readers, content flattening."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import unquote

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.errors import MissingDependencyError
from aitopsy.sources._visibility import (
    REASONING,
    declared_hidden,
    explicitly_hidden,
    flag_true,
    genuine_hidden_bodies,
    holds_private,
    is_redacted,
    label,
    private_block,
    typed_code,
)

MAX_JSON_BYTES = 1024**3
MAX_JSONL_LINE_BYTES = 16 * 1024**2  # one JSONL record; longer lines become diagnostics
MAX_ZSTD_BYTES = 4 * 1024**3  # expanded bytes per compressed rollout, including skipped lines
_SKIP_CHUNK = 1 << 20
# Banner T3 Code prepends when a peer agent (not the human) sends a message.
PEER_BANNER_RE = re.compile(
    r'^\s*\[T3 Code: the agent in T3 thread "(?P<thread>[^"]+)" sent this message, not the user\.\]'
)
_ROLE_AUTHOR = {
    "user": AuthorKind.HUMAN_TYPED,
    "human": AuthorKind.HUMAN_TYPED,
    "assistant": AuthorKind.ASSISTANT,
    "model": AuthorKind.ASSISTANT,
    "gemini": AuthorKind.ASSISTANT,
    "ai": AuthorKind.ASSISTANT,
    "bot": AuthorKind.ASSISTANT,
    "system": AuthorKind.SYSTEM,
    "developer": AuthorKind.HARNESS_INJECTED,
    "tool": AuthorKind.TOOL_RESULT,
    "function": AuthorKind.TOOL_RESULT,
    "info": AuthorKind.SYSTEM,
    "error": AuthorKind.SYSTEM,
}


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")


def store_id_for(adapter_id: str, path: str | os.PathLike[str]) -> str:
    norm = os.path.normcase(os.path.abspath(os.fspath(path)))
    return f"{adapter_id}:{sha256_hex(norm)[:12]}"


def conv_id_for(adapter_id: str, native_id: str, store_id: str = "") -> str:
    """Stable per-store conversation id (SpanRef-safe: no ``#``, ``@`` or newlines).

    The store is part of the identity because ``conversations.conv_id`` is a primary
    key; the same session seen in two stores is merged later by lineage dedup.
    """
    digest = sha256_hex(f"{adapter_id}\x00{store_id}\x00{native_id}")
    return f"{adapter_id}-{digest[:16]}"


def author_for_role(role: str | None) -> AuthorKind:
    return _ROLE_AUTHOR.get((role or "").strip().lower(), AuthorKind.SYSTEM)


def iso_ts(value: Any) -> str | None:
    """Normalize epoch seconds/milliseconds or ISO strings into ISO-8601 UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = float(value)
        if seconds > 1e14:
            seconds /= 1e6
        elif seconds > 1e11:
            seconds /= 1e3
        try:
            return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if text.replace(".", "", 1).isdigit():
        return iso_ts(float(text))
    return text or None


def load_json(path: str | os.PathLike[str], max_bytes: int = MAX_JSON_BYTES) -> Any:
    target = Path(path)
    if target.stat().st_size > max_bytes:
        raise ValueError(f"JSON file exceeds {max_bytes} bytes: {target.name}")
    with target.open("rb") as handle:
        return json.load(handle)


def zstd_decoder() -> ModuleType:
    """Load the optional decoder only for stores with compressed rollouts."""
    try:
        module = "compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd"
        return import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(
            "Compressed Codex rollouts require Python 3.14+ or aitopsy[zstd]",
            details={"extra": "zstd", "adapter_id": "codex"},
        ) from exc


@contextmanager
def _zstd_reader(path: str | os.PathLike[str]) -> Iterator[Any]:
    zstd = zstd_decoder()
    options = {zstd.DecompressionParameter.window_log_max: 26}  # 64 MiB decoder window
    try:
        with zstd.ZstdFile(path, "rb", options=options) as stream:
            yield stream
    except (zstd.ZstdError, EOFError) as exc:
        raise ValueError("invalid or truncated Zstandard rollout") from exc


def _limited_zstd_read(read: Callable[[int], bytes]) -> Callable[[int], bytes]:
    remaining = MAX_ZSTD_BYTES

    def bounded(size: int) -> bytes:
        nonlocal remaining
        chunk = read(min(size, remaining + 1))
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("expanded Zstandard rollout exceeds size limit")
        return chunk

    return bounded


def validate_zstd(path: str | os.PathLike[str]) -> None:
    """Verify every frame, including a truncated tail beyond a valid header."""
    with _zstd_reader(path) as stream:
        read = _limited_zstd_read(stream.read)
        while read(_SKIP_CHUNK):
            pass


@contextmanager
def _jsonl_readline(path: str | os.PathLike[str]) -> Iterator[Callable[[int], bytes]]:
    """Keep the original file frozen. Stream compressed JSONL with bounded memory."""
    if not os.fspath(path).endswith(".jsonl.zst"):
        with open(path, "rb") as handle:
            yield handle.readline
        return
    with _zstd_reader(path) as stream:
        yield _limited_zstd_read(stream.readline)


def _skip_rest_of_line(readline: Callable[[int], bytes]) -> int:
    """Consume up to and including the next newline in bounded chunks; bytes consumed."""
    skipped = 0
    while True:
        chunk = readline(_SKIP_CHUNK)
        skipped += len(chunk)
        if not chunk or chunk.endswith(b"\n"):
            return skipped


def oversized_marker(length: int) -> bytes:
    """Stable raw stand-in for a line too large to decode (hash-safe, never the content)."""
    return canonical({"aitopsy": "oversized_jsonl_line", "bytes": length})


def bounded_lines(
    path: str | os.PathLike[str], *, max_line_bytes: int = MAX_JSONL_LINE_BYTES
) -> Iterator[tuple[int, int, int, bytes | None]]:
    """Rows with decoded byte offsets. None marks a line discarded in bounded chunks."""
    offset = 0
    with _jsonl_readline(path) as readline:
        line_no = 0
        while True:
            raw = readline(max_line_bytes + 1)
            if not raw:
                return
            line_no += 1
            start = offset
            if len(raw) > max_line_bytes and not raw.endswith(b"\n"):
                length = len(raw) + _skip_rest_of_line(readline)
                offset = start + length
                yield line_no, start, offset, None
                continue
            offset = start + len(raw)
            yield line_no, start, offset, raw


def iter_jsonl(
    path: str | os.PathLike[str], *, max_line_bytes: int = MAX_JSONL_LINE_BYTES
) -> Iterator[tuple[int, int, int, bytes, Any]]:
    """Yield ``(line_no, byte_start, byte_end, raw, obj)``; ``obj`` is ``None`` if invalid.

    Memory is bounded by ``max_line_bytes``: a longer line is skipped in chunks and
    surfaces as an unparseable record whose ``raw`` is :func:`oversized_marker` (its
    byte range still covers the whole physical line).
    """
    for line_no, start, offset, raw in bounded_lines(path, max_line_bytes=max_line_bytes):
        if raw is None:
            yield line_no, start, offset, oversized_marker(offset - start), None
            continue
        body = raw.strip()
        if not body or not body.strip(b"\x00"):
            continue
        try:
            obj = json.loads(body)
        except (ValueError, UnicodeDecodeError, RecursionError):
            obj = None
        yield line_no, start, offset, body, obj


def sample_jsonl_keys(path: str | os.PathLike[str], limit: int = 20) -> set[str]:
    keys: set[str] = set()
    for count, (*_pos, obj) in enumerate(iter_jsonl(path)):
        if isinstance(obj, dict):
            keys.update(obj)
        if count >= limit:
            break
    return keys


_VISIBLE_KEYS = ("text", "content", "value", "output", "message")
_ALL_KEYS = ("text", "content", "value", "output", "thinking", "message")


def _block_type(block: dict[str, Any]) -> str:
    return str(block.get("type") or block.get("kind") or "text")


def _block_text(block: Any, include_private: bool = False) -> tuple[str, str]:
    """Return ``(text, block_type)`` for one content block of any common vendor shape.

    A ``thinking`` body is read only when ``include_private`` (it is never visible text).
    """
    if isinstance(block, str):
        return block, "text"
    if isinstance(block, list):
        return flatten_content(block, include_private=include_private)[0], "list"
    if not isinstance(block, dict):
        return ("" if block is None else str(block)), "text"
    btype = _block_type(block)
    if not include_private and btype.endswith("tool_result") and "content" in block:
        return visible_tool_output(block.get("content")), btype
    for key in _ALL_KEYS if include_private else _VISIBLE_KEYS:
        value = block.get(key)
        if isinstance(value, str):
            return value, btype
        if isinstance(value, list):
            return flatten_content(value, include_private=include_private)[0], btype
        if isinstance(value, dict):
            if not include_private and (private_block(value) or explicitly_hidden(value)):
                continue
            if isinstance(value.get("value"), str):
                return value["value"], btype
            return flatten_content(value, include_private=include_private)[0], btype
    if btype in ("tool_use", "server_tool_use", "mcp_tool_use", "function_call", "tool_call"):
        args = block.get("input", block.get("arguments", {}))
        name = block.get("name", "tool")
        body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
        return f"{name}({body})", btype
    if btype in ("image", "image_url", "file", "document", "input_image"):
        return f"[{btype}]", btype
    return "", btype


def flatten_content(content: Any, *, include_private: bool = False) -> tuple[str, list[str]]:
    """Flatten vendor content (str, block list, ``{"parts": [...]}``) into text + block types.

    Visible text only by default: a block that declares itself private (a thinking or
    reasoning type, a true hidden/thought flag, a private channel or visibility) or that
    carries a thought body contributes its type but never its text, at any nesting depth
    (:func:`aitopsy.sources._visibility.private_block`). ``include_private=True`` keeps
    every block, for records that are private as a whole (reasoning items).
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, ["text"]
    if isinstance(content, dict):
        if not include_private and private_block(content):
            return "", [_block_type(content)]
        if "parts" in content and isinstance(content["parts"], list):
            return flatten_content(content["parts"], include_private=include_private)
        text, btype = _block_text(content, include_private)
        return text, [btype]
    if isinstance(content, list):
        texts: list[str] = []
        types: list[str] = []
        for block in content:
            if not include_private and private_block(block):
                types.append(_block_type(block))
                continue
            text, btype = _block_text(block, include_private)
            types.append(btype)
            if text:
                texts.append(text)
        return "\n".join(texts), types
    return str(content), ["text"]


def reasoning_content(content: Any, *, depth: int = 0) -> str:
    """Flatten genuine reasoning blocks while dropping ``explicitly_hidden`` or redacted items."""
    if content is None or depth > 8:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if explicitly_hidden(content) or is_redacted(content):
            return ""
        if "parts" in content and isinstance(content["parts"], list):
            return reasoning_content(content["parts"], depth=depth + 1)
        for key in ("summary", *_ALL_KEYS):
            val = content.get(key)
            if isinstance(val, str):
                if label(key) in ("thinking", "thought", "reasoning") and flag_true(val):
                    continue
                return val
            if isinstance(val, list | dict):
                sub = reasoning_content(val, depth=depth + 1)
                if sub:
                    return sub
        hb = genuine_hidden_bodies(content)
        return "\n".join(hb) if hb else ""
    if isinstance(content, list):
        parts = [reasoning_content(item, depth=depth + 1) for item in content[:5000]]
        return "\n".join(p for p in parts if p)
    return str(content)


def holds_private_payload(value: Any, *, depth: int = 0) -> bool:
    """True when ``value`` (including JSON-encoded strings) contains any private/hidden object."""
    if value is None or depth > 8:
        return False
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("{", "[")) and len(stripped) <= 2_000_000:
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                return False
            if isinstance(parsed, dict | list):
                return holds_private_payload(parsed, depth=depth + 1)
        return False
    if isinstance(value, dict):
        if private_block(value) or declared_hidden(value, type_keys=()) or explicitly_hidden(value):
            return True
        return any(
            holds_private_payload(v, depth=depth + 1)
            for v in value.values()
            if isinstance(v, dict | list | str)
        )
    if isinstance(value, list):
        if len(value) > 5000:
            return True
        return any(
            holds_private_payload(v, depth=depth + 1)
            for v in value[:5000]
            if isinstance(v, dict | list | str)
        )
    return False


def visible_tool_output(value: Any, *, depth: int = 0) -> str:
    """Extract visible text from structured or JSON-encoded tool outputs; fail closed on hidden."""
    if value is None or depth > 6:
        return ""
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("{", "[")) and len(stripped) <= 2_000_000:
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict | list) and holds_private_payload(parsed, depth=depth + 1):
                return visible_tool_output(parsed, depth=depth + 1)
        return value
    if isinstance(value, dict):
        if private_block(value) or declared_hidden(value, type_keys=()) or explicitly_hidden(value):
            return ""
        has_priv = holds_private_payload(value, depth=depth + 1)
        for wrap_key in ("content", "output", "response", "result", "text", "value", "message"):
            if wrap_key in value and value[wrap_key] is not value:
                inner = value[wrap_key]
                if isinstance(inner, dict) and (
                    private_block(inner)
                    or declared_hidden(inner, type_keys=())
                    or explicitly_hidden(inner)
                ):
                    return ""
                if isinstance(inner, dict | str | list):
                    res = visible_tool_output(inner, depth=depth + 1)
                    if res or has_priv or holds_private_payload(inner, depth=depth + 1):
                        return res
        if has_priv:
            return ""
        text, _ = flatten_content(value)
        if text or holds_private(value):
            return text
        return json.dumps(value, sort_keys=True, default=str)
    if isinstance(value, list):
        if len(value) > 5000 or holds_private_payload(value, depth=depth + 1):
            kept = [visible_tool_output(item, depth=depth + 1) for item in value[:5000]]
            return "\n".join(p for p in kept if p)
        text, _ = flatten_content(value)
        if text:
            return text
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def content_privacy(content: Any) -> str | None:
    """``"thinking"`` when structured ``content`` holds text only in private blocks.

    Such a message is reasoning as a whole (never an empty visible turn whose private
    text could resurface through a fallback); visible or empty content gives ``None``.
    """
    if not isinstance(content, list | dict) or flatten_content(content)[0].strip():
        return None
    return REASONING if flatten_content(content, include_private=True)[0].strip() else None


def message_kind_for(block_types: list[str], author: AuthorKind) -> MessageKind:
    if author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT):
        return MessageKind.TOOL_IO
    if any(t in ("image", "image_url", "file", "document", "input_image") for t in block_types):
        return MessageKind.ATTACHMENT
    return MessageKind.TEXT


def author_from_blocks(role: str | None, block_types: list[str]) -> AuthorKind:
    """Transport-first authorship from envelope role + block types (no text heuristics)."""
    if any(
        t.endswith("tool_result") or t in ("function_call_output", "tool_output")
        for t in block_types
    ):
        return AuthorKind.TOOL_RESULT
    if any(
        t in ("tool_use", "server_tool_use", "mcp_tool_use", "function_call", "tool_call")
        for t in block_types
    ):
        return AuthorKind.TOOL_CALL
    return author_for_role(role)


TOOL_META_KEYS = ("tool", "command", "path", "approval", "exit_code")


def tool_meta(
    *,
    tool: Any = None,
    command: Any = None,
    path: Any = None,
    approval: Any = None,
    exit_code: Any = None,
) -> dict[str, Any]:
    """Structured tool telemetry for record ``meta`` (``None`` fields are dropped).

    Downstream Tier-0 detectors read these keys instead of re-parsing tool text. The exit
    code is typed: an explicit ``0`` is kept, while booleans, fractional numbers and junk
    never become a code (a ``True`` flag is not ``exit 1``).
    """
    out: dict[str, Any] = {}
    for key, value in (("tool", tool), ("command", command), ("path", path),
                       ("approval", approval)):
        if value not in (None, "", [], {}):
            out[key] = value if isinstance(value, str) else json.dumps(value, default=str)
    code = typed_code(exit_code)
    if code is not None:
        out["exit_code"] = code
    return out


def first_str(obj: Any, *keys: str) -> str | None:
    """First non-empty string value of ``keys`` in a dict (``None`` otherwise)."""
    if not isinstance(obj, dict):
        return None
    for key in keys:
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def local_workspace_path(value: Any) -> str | None:
    """Absolute host path for project identity and marker checks, including local file URIs."""
    if not isinstance(value, str) or not value:
        return None
    if value.lower().startswith("file:///"):
        if "?" in value or "#" in value:
            return None
        try:
            value = unquote(value[7:], errors="strict")
        except UnicodeDecodeError:
            return None
        value = re.sub(r"^/([A-Za-z]:/)", r"\1", value)
    if value.startswith(("//", "/\\")) or re.search(r"[\x00\r\n]", value):
        return None
    return value if re.match(r"^(?:/|[A-Za-z]:[\\/])", value) else None


def json_pointer(*parts: Any) -> str:
    escaped = (str(p).replace("~", "~0").replace("/", "~1") for p in parts)
    return "/" + "/".join(escaped)


def peer_thread(text: str) -> str | None:
    """Return the sending peer thread id when ``text`` carries the T3 peer-agent banner."""
    match = PEER_BANNER_RE.match(text or "")
    return match["thread"] if match else None


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= (1 << 62):
        return value
    return None


def usage_tokens(usage: Any) -> dict[str, int]:
    """Extract bounded non-negative integer token counts from an adapter usage dict."""
    if not isinstance(usage, dict):
        return {}
    out: dict[str, int] = {}
    for target, keys in (
        ("input_tokens", ("input_tokens", "input", "prompt_tokens")),
        ("output_tokens", ("output_tokens", "output", "completion_tokens")),
        ("reasoning_tokens", ("reasoning_tokens", "reasoning_output_tokens", "reasoning")),
        (
            "cache_read_tokens",
            ("cache_read_tokens", "cache_read_input_tokens", "cached_input_tokens"),
        ),
    ):
        for key in keys:
            val = _nonneg_int(usage.get(key))
            if val is not None:
                out[target] = val
                break
    if "cache_read_tokens" not in out and isinstance(usage.get("cache"), dict):
        val = _nonneg_int(usage["cache"].get("read"))
        if val is not None:
            out["cache_read_tokens"] = val
    return out


__all__ = [
    "MAX_JSONL_LINE_BYTES",
    "MAX_JSON_BYTES",
    "PEER_BANNER_RE",
    "TOOL_META_KEYS",
    "author_for_role",
    "author_from_blocks",
    "canonical",
    "content_privacy",
    "conv_id_for",
    "first_str",
    "flatten_content",
    "holds_private_payload",
    "iso_ts",
    "iter_jsonl",
    "json_pointer",
    "load_json",
    "local_workspace_path",
    "message_kind_for",
    "oversized_marker",
    "peer_thread",
    "reasoning_content",
    "sample_jsonl_keys",
    "sha256_hex",
    "store_id_for",
    "tool_meta",
    "usage_tokens",
    "validate_zstd",
    "visible_tool_output",
    "zstd_decoder",
]
