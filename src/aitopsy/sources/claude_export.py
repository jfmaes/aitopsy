"""Anthropic Claude web/app data export (``conversations.json`` + ``users.json``).

Each conversation is ``{uuid, name, created_at, chat_messages: [...]}``; a message has
``sender`` (``human``/``assistant``), ``text``, and (newer exports) typed ``content``
blocks, which are preferred when present.

Attachments: an attachment's ``extracted_content`` is text the human supplied but did
not type, so it is emitted as its **own** ``HUMAN_PASTED`` record (kind
``attachment``) directly after its parent message. That keeps the typed message text
byte-identical while still accounting for pasted material. ``files`` entries carry no
content and are listed in the parent record's ``meta["files"]``.

Typed blocks: a message whose ``content`` holds private ``thinking`` (or any block
declared hidden), tool calls or tool results next to other blocks is split at the block
boundaries (locator ``.../chat_messages/<j>/content/<k>``). Thinking stays ``THINKING``,
a ``tool_use`` is a ``tool_call`` (its arguments never read as assistant prose) and a
``tool_result`` keeps its ``tool_use_id``. The flattened ``text`` backfill is never used
when typed blocks exist, so it cannot smuggle hidden material back in.

Hidden messages: a message that itself declares a thinking type, a true hidden or
thought flag, a private channel or a hidden visibility stays one record (its usual
locator) that is ``THINKING`` (assistant reasoning) or ``META`` and flagged ``hidden``,
together with its attachments; a hidden human message is never typed input.

Identity: ``uuid`` is the native id. A conversation without one is identified by its
content (``anon-<sha256[:16]>``), and a ``uuid`` shared by *different* conversations
gains a content-digest suffix on each of them (``<uuid>@<sha256[:12]>``) while exact
copies keep one identity (see :func:`aitopsy.sources._exports.resolve_identities`).

Groups: every ``conversations.json`` of the export (periods in distinct folders) and its
numbered parts (``conversations-001.json`` ...) count, and identity is resolved over all
of them; a member or item that does not decode is reported unreadable by name while its
siblings still count (:meth:`aitopsy.sources._exports.ExportAdapter.list_group`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources import _blocks as blk
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import make_record
from aitopsy.sources._exports import ExportAdapter
from aitopsy.sources._util import (
    author_for_role,
    author_from_blocks,
    canonical,
    flatten_content,
    iso_ts,
    json_pointer,
)


def _message_author(
    sender: str, block_types: list[str], blocks: Sequence[Any] = ()
) -> AuthorKind:
    """Role author, unless the only meaningful block is a tool call or result (an empty
    text block next to a call is not prose)."""
    meaningful = [blk.category(b) for b in blocks if isinstance(b, dict) and blk.meaningful(b)]
    if len(meaningful) == 1 and meaningful[0] in ("call", "result"):
        return AuthorKind.TOOL_CALL if meaningful[0] == "call" else AuthorKind.TOOL_RESULT
    if "text" in block_types or not block_types:
        return author_for_role(sender)
    return author_from_blocks(sender, block_types)


def _split_blocks(
    sender: str, content: list[Any]
) -> Iterator[tuple[int, AuthorKind, MessageKind, str, dict[str, Any]]]:
    """``(content index, author, kind, text, typed meta)`` per meaningful block."""
    return blk.split_blocks(author_for_role(sender), content)


def _message_text(msg: dict[str, Any], *, include_private: bool = False) -> tuple[str, list[str]]:
    """Text and block types of a whole-message record (typed blocks win over ``text``)."""
    content = msg.get("content")
    if isinstance(content, list) and content:
        return flatten_content(content, include_private=include_private)
    return str(msg.get("text") or ""), ["text"]


class ClaudeExportAdapter(ExportAdapter):
    descriptor = SourceDescriptor(
        adapter_id="claude_export",
        display_name="Claude data export",
        surface="web_export",
        store_globs=("*.zip", "conversations.json"),
        supported_schema_versions=("claude-export-v1",),
    )
    provider = "claude"

    def group_entry(self, item: Any) -> tuple[str | None, str | None, str | None] | None:
        if not isinstance(item, dict) or not isinstance(item.get("chat_messages", []), list):
            return None
        title, project = item.get("name"), item.get("project_uuid")
        return (
            str(item["uuid"]) if item.get("uuid") else None,
            title if isinstance(title, str) else None,
            project if isinstance(project, str) else None,
        )

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        return self.list_group(snapshot)

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, index, conv = self.group_conversation(snapshot, ref)
        seq = 0
        for j, msg in enumerate(conv.get("chat_messages") or []):
            if not isinstance(msg, dict):
                continue
            sender = str(msg.get("sender") or "system")
            content = msg.get("content")
            files = [f.get("file_name") for f in msg.get("files") or [] if isinstance(f, dict)]
            base = f"{rel}#{json_pointer(index, 'chat_messages', j)}"
            items = content if isinstance(content, list) else []
            blocks = [b for b in items if isinstance(b, dict)]
            privacy = vis.declared_privacy(msg)
            hidden: dict[str, Any] = {}
            if privacy is not None:  # the whole message declares itself private
                text, types = _message_text(msg, include_private=True)
                author = _message_author(sender, [t for t in types if t], blocks)
                author, kind, hidden = vis.privatize(author, privacy)
                yield make_record(
                    seq=seq, locator=base, role=sender, author=author, text=text,
                    ts=iso_ts(msg.get("created_at")), raw=canonical(msg), kind=kind,
                    meta={"message_uuid": msg.get("uuid"), "block_types": types, "files": files,
                          **hidden},
                )
                seq += 1
            elif blocks and blk.needs_split(blocks):
                for k, author, kind, text, extra in _split_blocks(sender, content):
                    yield make_record(
                        seq=seq,
                        locator=f"{base}/content/{k}",
                        role=sender,
                        author=author,
                        text=text,
                        ts=iso_ts(msg.get("created_at")),
                        raw=canonical(content[k]),
                        kind=kind,
                        meta={"message_uuid": msg.get("uuid"),
                              "block_types": [blk.block_type(content[k])], "files": files,
                              **extra},
                    )
                    seq += 1
            else:
                text, types = _message_text(msg)
                author = _message_author(sender, [t for t in types if t], blocks)
                kind = (
                    MessageKind.TOOL_IO
                    if author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT)
                    else MessageKind.TEXT
                )
                typed = next((blk.call_meta(b) if blk.category(b) == "call" else
                              blk.result_meta(b) for b in blocks
                              if blk.category(b) in ("call", "result")), {})
                yield make_record(
                    seq=seq,
                    locator=base,
                    role=sender,
                    author=author,
                    text=text,
                    ts=iso_ts(msg.get("created_at")),
                    raw=canonical(msg),
                    kind=kind,
                    meta={"message_uuid": msg.get("uuid"), "block_types": types, "files": files,
                          **typed},
                )
                seq += 1
            for k, att in enumerate(msg.get("attachments") or []):
                if not isinstance(att, dict) or not att.get("extracted_content"):
                    continue
                att_author, att_kind = AuthorKind.HUMAN_PASTED, MessageKind.ATTACHMENT
                att_priv = (
                    vis.HIDDEN
                    if (vis.explicitly_hidden(msg) or vis.explicitly_hidden(att))
                    else vis.strongest(privacy, vis.declared_privacy(att))
                )
                att_hid: dict[str, Any] = {}
                if att_priv is not None:  # material of a hidden message/attachment stays hidden
                    att_author, att_kind, att_hid = vis.privatize(att_author, att_priv)
                yield make_record(
                    seq=seq,
                    locator=f"{base}/attachments/{k}",
                    role=sender,
                    author=att_author,
                    text=str(att["extracted_content"]),
                    ts=iso_ts(msg.get("created_at")),
                    raw=canonical(att),
                    kind=att_kind,
                    meta={"file_name": att.get("file_name"), "parent_message": msg.get("uuid"),
                          **att_hid},
                )
                seq += 1


__all__ = ["ClaudeExportAdapter"]
