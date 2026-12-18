"""Typed boundaries of Anthropic-style content blocks (Claude Code, Claude and Grok exports).

A message whose ``content`` mixes visible text with private thinking, tool calls or tool
results is split at the declared block boundaries: each block becomes its own record so
a tool argument never reads as assistant prose, a typed note is never buried inside an
aggregated tool result, and every result keeps its own call id. Messages that hold a
single meaningful block keep their whole-message record (stable locators).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.sources import _visibility as vis
from aitopsy.sources._util import first_str, flatten_content, reasoning_content, tool_meta

CALL_BLOCKS = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})
MEDIA_BLOCKS = frozenset({"image", "image_url", "input_image", "document", "file"})


def block_type(block: Mapping[str, Any]) -> str:
    return str(block.get("type") or "")


def category(block: Mapping[str, Any]) -> str:
    """``thinking`` | ``call`` | ``result`` | ``text`` | ``media`` | ``other``."""
    btype = block_type(block)
    if vis.private_block(block) or vis.label(btype) in vis.THOUGHT_LABELS or vis.declared_hidden(
        block
    ) or any(vis.label(k) in vis.THOUGHT_LABELS and v for k, v in block.items()):
        return "thinking"  # a thought-labelled body makes the whole block private
    if btype.endswith("tool_result") and isinstance(block.get("content"), Mapping) and (
        vis.declared_hidden(block["content"], type_keys=())
        or vis.explicitly_hidden(block["content"])
    ):
        return "thinking"
    if btype in CALL_BLOCKS:
        return "call"
    if btype.endswith("tool_result"):
        return "result"
    if btype == "text" or (not btype and isinstance(block.get("text"), str)):
        return "text"
    if btype in MEDIA_BLOCKS:
        return "media"
    return "other"


def _is_reasoning_block(block: Mapping[str, Any]) -> bool:
    btype = block_type(block)
    if vis.is_redacted(block) or vis.explicitly_hidden(block) or btype.endswith("tool_result"):
        return False
    if vis.declared_privacy(block) == vis.REASONING:
        return True
    return any(
        vis.label(k) in vis.THOUGHT_LABELS
        and not vis.label(k).startswith("redacted")
        and bool(v)
        for k, v in block.items()
    )


def genuine_text(block: Mapping[str, Any]) -> str:
    """Genuine reasoning text of ``block`` (excluding hidden or redacted children)."""
    if not _is_reasoning_block(block):
        return ""
    return reasoning_content(dict(block)).strip()


def genuine_thinking(block: Mapping[str, Any]) -> bool:
    """True only for typed thinking/reasoning blocks yielding genuine non-hidden text."""
    return bool(genuine_text(block))


def hidden_text(block: Mapping[str, Any]) -> str:
    """Private text of a thinking/hidden block (``""`` for redacted or empty blocks)."""
    if vis.label(block_type(block)).startswith("redacted"):
        return ""
    found = first_str(block, "thinking", "text", "content")
    return found or "\n".join(vis.hidden_bodies(block))


def meaningful(block: Mapping[str, Any]) -> bool:
    kind = category(block)
    if kind == "thinking":
        return bool(hidden_text(block).strip())
    if kind == "text":
        return bool(str(block.get("text") or "").strip())
    return True


def needs_split(blocks: Sequence[Mapping[str, Any]]) -> bool:
    """Split on any private block, or when a tool block shares its message with another."""
    kinds = [category(b) for b in blocks]
    if any(k == "thinking" and block_type(b) != "redacted_thinking"
           for k, b in zip(kinds, blocks, strict=True)):
        return True
    return any(k in ("call", "result") for k in kinds) and sum(map(meaningful, blocks)) >= 2


def call_text(block: Mapping[str, Any]) -> str:
    name = block.get("name") or "tool"
    args = block.get("input", block.get("arguments", {}))
    body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
    return f"{name}({body})"


def call_meta(block: Mapping[str, Any]) -> dict[str, Any]:
    """Tool name/command/path from typed arguments (never a free-form description)."""
    args = block.get("input") if isinstance(block.get("input"), dict) else {}
    out = tool_meta(
        tool=block.get("name"),
        command=first_str(args, "command"),
        path=first_str(args, "file_path", "path", "notebook_path"),
    )
    ident = vis.bounded_id(block.get("id"))
    if ident:
        out["tool_use_id"] = ident
    btype = block_type(block)
    if btype == "mcp_tool_use":
        srv = first_str(dict(block), "server_name", "serverName", "server")
        if srv:
            out["mcp_server"] = srv.strip()[:120]
    return out


def result_meta(block: Mapping[str, Any]) -> dict[str, Any]:
    """The call id a result answers and its typed error flag (``"false"`` is not a flag)."""
    out: dict[str, Any] = {}
    ident = vis.bounded_id(block.get("tool_use_id"))
    if ident:
        out["tool_use_id"] = ident
    flag = vis.typed_bool(block.get("is_error"))
    if flag is not None:
        out["is_error"] = flag
    return out


def block_text(block: Mapping[str, Any]) -> str:
    return flatten_content([block])[0]


Part = tuple[AuthorKind, MessageKind, str, dict[str, Any]]


def block_part(role_author: AuthorKind, block: Mapping[str, Any]) -> Part | None:
    """``(author, kind, text, typed meta)`` of one typed block, ``None`` when it has no text.

    Thinking stays ``THINKING`` (``thinking`` in meta), a call is a ``tool_call`` whose
    arguments never read as prose, a result keeps its call id and typed error flag, text
    and media keep the role's author, and any other block is a non-quotable ``META``
    record flagged ``unknown_block``.
    """
    kind = category(block)
    extra: dict[str, Any] = {}
    if kind == "thinking":
        gen_txt = genuine_text(block)
        is_gen = bool(gen_txt)
        text = gen_txt if is_gen else hidden_text(block)
        extra["thinking"] = True
        extra["genuine_thinking"] = is_gen
        if not is_gen:
            extra["hidden"] = True
        author = AuthorKind.ASSISTANT if role_author is AuthorKind.ASSISTANT else AuthorKind.SYSTEM
        out = (author, MessageKind.THINKING)
    elif kind == "call":
        text = call_text(block)
        extra.update(call_meta(block))
        out = (AuthorKind.TOOL_CALL, MessageKind.TOOL_IO)
    elif kind == "result":
        text = block_text(block)
        extra.update(result_meta(block))
        out = (AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO)
    elif kind in ("text", "media"):
        text = block_text(block)
        out = (role_author, MessageKind.ATTACHMENT if kind == "media" else MessageKind.TEXT)
    else:
        text, extra["unknown_block"] = block_text(block), True
        out = (AuthorKind.SYSTEM, MessageKind.META)
    return (out[0], out[1], text, extra) if text.strip() else None


def split_blocks(
    role_author: AuthorKind, content: Sequence[Any]
) -> Iterator[tuple[int, AuthorKind, MessageKind, str, dict[str, Any]]]:
    """``(content index, author, kind, text, typed meta)`` per meaningful dict block."""
    for k, block in enumerate(content):
        if isinstance(block, dict) and (part := block_part(role_author, block)) is not None:
            yield (k, *part)


__all__ = [
    "CALL_BLOCKS",
    "MEDIA_BLOCKS",
    "Part",
    "block_part",
    "block_text",
    "block_type",
    "call_meta",
    "call_text",
    "category",
    "genuine_text",
    "genuine_thinking",
    "hidden_text",
    "meaningful",
    "needs_split",
    "result_meta",
    "split_blocks",
]
