"""xAI Grok data export (``prod-grok-backend.json``, possibly nested in the archive).

Shape: ``{"conversations": [{"conversation": {id, title, create_time},
"responses": [{"response": {_id, message, sender, create_time,
parent_response_id}}]}]}``. Timestamps may be epoch numbers, ISO strings, or
Mongo-style ``{"$date": ...}`` wrappers. Responses are ordered by timestamp with a
stable tie-break on export order; undated responses keep their export position
after dated ones.

Identity: ``conversation.id`` (else ``_id``) is the native id. A conversation without
one is identified by its content (``anon-<sha256[:16]>``), and an id shared by
*different* conversations gains a content-digest suffix on each of them
(``<id>@<sha256[:12]>``) while exact copies keep one identity (see
:func:`aitopsy.sources._exports.resolve_identities`).

Groups: every ``prod-grok-backend.json`` of the export (periods in distinct folders) and
its numbered parts (``prod-grok-backend-000.json`` ...) count, and identity is resolved
over all of them; a member or item that does not decode is reported unreadable by name
while its siblings still count (:meth:`aitopsy.sources._exports.ExportAdapter.list_group`).

Visibility: a response (or its ``{"response": ...}`` wrapper) that declares a thinking
type, a true hidden or thought flag, a private channel or a hidden visibility stays one
record that is ``THINKING`` (assistant reasoning) or ``META`` and flagged ``hidden``; a
hidden human response is never typed input. A thought body stored beside a visible
``message`` is never read. A structured ``message`` (a list or object of typed blocks)
is never rendered as a Python/JSON dump: only text blocks and strings become visible
text, thinking blocks stay ``THINKING``, tool blocks keep their typed call/result records
and any other block is a non-quotable ``META`` record (:mod:`aitopsy.sources._blocks`).
A structured message with a single meaningful block keeps the response's locator; one
with several is split at ``.../responses/<k>/message/<i>``.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources import _blocks as blk
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import make_record
from aitopsy.sources._exports import ExportAdapter
from aitopsy.sources._util import canonical, flatten_content, iso_ts, json_pointer

_SENDERS = {
    "human": AuthorKind.HUMAN_TYPED,
    "user": AuthorKind.HUMAN_TYPED,
    "assistant": AuthorKind.ASSISTANT,
    "grok": AuthorKind.ASSISTANT,
    "system": AuthorKind.SYSTEM,
}


def grok_epoch(value: Any) -> float | None:
    """Seconds since epoch from number / ISO string / ``{"$date": ...}`` (or ``None``)."""
    if isinstance(value, dict):
        inner = value.get("$date", value.get("$numberLong"))
        return grok_epoch(inner)
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        seconds = float(value)
        return seconds / 1e3 if seconds > 1e11 else seconds
    text = str(value).strip()
    if not text:
        return None
    try:
        return grok_epoch(float(text))
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _plain_text(message: Any) -> str:
    """A plain (unstructured) message: strings as is, other scalars printed."""
    if isinstance(message, str):
        return message
    return "" if message is None else str(message)


def _structured_parts(
    author: AuthorKind, items: list[Any]
) -> list[tuple[int, AuthorKind, MessageKind, str, dict[str, Any]]]:
    """Typed parts of a structured message: ``(item index, author, kind, text, meta)``.

    Strings are visible text; nested lists, numbers and other untyped items are never
    text (fail closed).
    """
    parts: list[tuple[int, AuthorKind, MessageKind, str, dict[str, Any]]] = []
    for i, item in enumerate(items):
        block = {"type": "text", "text": item} if isinstance(item, str) else item
        if isinstance(block, dict) and (part := blk.block_part(author, block)) is not None:
            parts.append((i, *part))
    return parts


class GrokExportAdapter(ExportAdapter):
    descriptor = SourceDescriptor(
        adapter_id="grok_export",
        display_name="Grok data export",
        surface="web_export",
        store_globs=("*.zip", "prod-grok-backend.json"),
        supported_schema_versions=("grok-export-v1",),
    )
    provider = "grok"
    export_file = "prod-grok-backend.json"

    def group_conversations(self, rel: str, data: Any) -> list[Any]:
        convs = data.get("conversations") if isinstance(data, dict) else data
        if not isinstance(convs, list):
            raise ValueError(f"{rel}: expected a 'conversations' list")
        return convs

    def group_entry(self, item: Any) -> tuple[str | None, str | None, str | None] | None:
        conv = item.get("conversation") if isinstance(item, dict) else None
        if not isinstance(conv, dict) or not isinstance(item.get("responses", []), list):
            return None
        native, title = conv.get("id") or conv.get("_id"), conv.get("title")
        return str(native) if native else None, title if isinstance(title, str) else None, None

    def group_pointer(self, index: int) -> str:
        return json_pointer("conversations", index)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        return self.list_group(snapshot)

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, index, item = self.group_conversation(snapshot, ref)
        responses = item.get("responses") or []
        ordered: list[tuple[tuple[int, float, int], int, dict[str, Any], dict[str, Any]]] = []
        for k, wrapper in enumerate(responses):
            resp = wrapper.get("response", wrapper) if isinstance(wrapper, dict) else None
            if not isinstance(resp, dict):
                continue
            epoch = grok_epoch(resp.get("create_time"))
            key = (0, epoch, k) if epoch is not None else (1, 0.0, k)
            ordered.append((key, k, wrapper, resp))
        ordered.sort(key=lambda item: item[0])
        seq = 0
        for _key, k, wrapper, resp in ordered:
            sender = str(resp.get("sender") or "system").lower()
            author = _SENDERS.get(sender, AuthorKind.SYSTEM)
            message = resp.get("message")
            epoch = grok_epoch(resp.get("create_time"))
            ts = iso_ts(epoch) if epoch is not None else None
            locator = f"{rel}#{json_pointer('conversations', index, 'responses', k)}"
            meta = {
                "response_id": resp.get("_id"),
                "parent_response_id": resp.get("parent_response_id"),
                "model": resp.get("model"),
            }
            privacy = vis.strongest(
                vis.declared_privacy(wrapper, type_keys=()) if wrapper is not resp else None,
                vis.declared_privacy(resp),
            )
            if privacy is not None:  # the whole response declares itself private
                text = (flatten_content(message, include_private=True)[0]
                        if isinstance(message, list | dict) else _plain_text(message))
                author, kind, hidden = vis.privatize(author, privacy)
                yield make_record(seq=seq, locator=locator, role=sender, author=author,
                                  text=text, ts=ts, raw=canonical(resp), kind=kind,
                                  meta={**meta, **hidden})
                seq += 1
                continue
            if not isinstance(message, list | dict):
                yield make_record(seq=seq, locator=locator, role=sender, author=author,
                                  text=_plain_text(message), ts=ts, raw=canonical(resp),
                                  kind=MessageKind.TEXT, meta=meta)
                seq += 1
                continue
            items = message if isinstance(message, list) else [message]
            parts = _structured_parts(author, items)
            if len(parts) <= 1:  # one meaningful block (or none): the response's own record
                _i, p_author, p_kind, text, extra = parts[0] if parts else (
                    0, AuthorKind.SYSTEM, MessageKind.META, "", {"unknown_block": True})
                yield make_record(seq=seq, locator=locator, role=sender, author=p_author,
                                  text=text, ts=ts, raw=canonical(resp), kind=p_kind,
                                  meta={**meta, **extra})
                seq += 1
                continue
            for i, p_author, p_kind, text, extra in parts:
                yield make_record(
                    seq=seq, locator=f"{locator}/message/{i}", role=sender, author=p_author,
                    text=text, ts=ts, raw=canonical(items[i]), kind=p_kind,
                    meta={**meta, **extra},
                )
                seq += 1


__all__ = ["GrokExportAdapter", "grok_epoch"]
