"""Cursor ``state.vscdb`` stores (global and per-workspace SQLite key/value tables).

Chats live in two places:

* ``cursorDiskKV``: ``composerData:<composerId>`` JSON, with bubbles either inline in
  ``conversation`` or referenced by ``fullConversationHeadersOnly`` and stored under
  ``bubbleId:<composerId>:<bubbleId>`` keys (bubble ``type`` 1 = user, 2 = assistant);
* ``ItemTable``: the legacy ``workbench.panel.aichat.view.aichat.chatdata`` blob with
  ``tabs[].bubbles[]`` (``type`` ``"user"`` / ``"ai"``).

Newer global stores also keep a ``composerHeaders`` table (``composerId``,
``isSubagent``, JSON ``value``) that lists composers whose ``composerData`` may be
absent, and ``remoteAgentHeaders`` (``sessionId``, JSON ``value``) for cloud agents
whose transcript lives remotely (listed as metadata-only chats). The separate
``conversation-search.db`` full-text index is a *derived* copy: its conversations are
listed as metadata-only ``search:<id>`` chats linked ``derived_from`` the composer,
so their bodies are never ingested twice.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Any, ClassVar

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.snapshot.sqlite_backup import column_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import canonical, first_str, iso_ts, json_pointer, tool_meta

LEGACY_CHAT_KEY = "workbench.panel.aichat.view.aichat.chatdata"
_COMPOSER_PREFIX = "composerData:"
SEARCH_TABLES = frozenset({"conversations", "conversation_fts"})
_PARENT_KEYS = ("parentComposerId", "parentComposerID", "parentId", "parentConversationId")


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _json(value: Any) -> Any:
    text = _text(value)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _bubble_author(bubble: dict[str, Any]) -> tuple[str, AuthorKind, MessageKind]:
    btype = bubble.get("type")
    if btype in (1, "user"):
        return "user", AuthorKind.HUMAN_TYPED, MessageKind.TEXT
    text = bubble.get("text") or bubble.get("rawText")
    if bubble.get("toolFormerData") and not text:
        return "assistant", AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
    return "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT


def _tool_is_hidden(tool: Any) -> bool:
    return isinstance(tool, dict) and (
        vis.declared_hidden(tool, type_keys=()) or vis.explicitly_hidden(tool)
    )


def _bubble_text(bubble: dict[str, Any]) -> str:
    for key in ("text", "rawText", "richText"):
        value = bubble.get(key)
        if isinstance(value, str) and value:
            return value
    tool = bubble.get("toolFormerData")
    if isinstance(tool, dict) and not _tool_is_hidden(tool):
        return f"{tool.get('name', 'tool')}({tool.get('rawArgs') or tool.get('params') or ''})"
    return ""


def _bubble_meta(bubble: dict[str, Any]) -> dict[str, Any]:
    tool = bubble.get("toolFormerData")
    if not isinstance(tool, dict) or _tool_is_hidden(tool):
        return {}
    args = _json(tool.get("rawArgs")) if isinstance(tool.get("rawArgs"), str) else tool.get(
        "params")
    return tool_meta(
        tool=tool.get("name"),
        command=first_str(args, "command"),
        path=first_str(args, "target_file", "relative_workspace_path", "path"),
        approval=first_str(tool, "userDecision", "status"),
    )


def _apply_bubble_privacy(
    bubble: dict[str, Any],
    author: AuthorKind,
    kind: MessageKind,
    meta: dict[str, Any],
    header: dict[str, Any] | None = None,
) -> tuple[AuthorKind, MessageKind, dict[str, Any]]:
    has_prose = any(
        isinstance(bubble.get(k), str) and bubble.get(k) for k in ("text", "rawText", "richText")
    )
    tool_only_hid = not has_prose and _tool_is_hidden(bubble.get("toolFormerData"))
    exp_hid = (
        vis.explicitly_hidden(bubble)
        or (header is not None and vis.explicitly_hidden(header))
        or tool_only_hid
    )
    priv = (
        vis.HIDDEN
        if exp_hid
        else vis.strongest(
            vis.declared_privacy(header, type_keys=()) if header is not None else None,
            vis.declared_privacy(bubble, type_keys=()),
        )
    )
    if priv is None:
        return author, kind, meta
    base_author = author
    p_auth, p_kind, hid = vis.privatize(author, priv)
    out_meta = {**meta, **hid}
    out_meta["genuine_thinking"] = (
        priv == vis.REASONING and not exp_hid and base_author is AuthorKind.ASSISTANT
    )
    return p_auth, p_kind, out_meta


def _header_value(row: Any) -> dict[str, Any]:
    data = _json(row["value"]) if row is not None else None
    return data if isinstance(data, dict) else {}


def _bubble_ts(bubble: dict[str, Any]) -> str | None:
    timing = bubble.get("timingInfo")
    if isinstance(timing, dict):
        return iso_ts(timing.get("clientStartTime"))
    return iso_ts(bubble.get("createdAt") or bubble.get("timestamp"))


class CursorAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="cursor",
        display_name="Cursor",
        surface="ide",
        store_globs=(
            "Cursor/User/globalStorage/state.vscdb",
            "Cursor/User/workspaceStorage/*/state.vscdb",
        ),
        supported_schema_versions=("cursorDiskKV", "ItemTable"),
    )

    def sqlite_schema(self, tables: set[str], conn: sqlite3.Connection) -> tuple[str | None, bool]:
        if tables >= SEARCH_TABLES:
            return "search-index-derived", True
        if "cursorDiskKV" in tables:
            return "cursorDiskKV", True
        if "ItemTable" in tables:
            return "ItemTable", True
        return None, False

    @staticmethod
    def _tables(conn: sqlite3.Connection) -> set[str]:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        return {str(r[0]) for r in rows}

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        conn = self.connect(snapshot)
        try:
            tables = self._tables(conn)
            if tables >= SEARCH_TABLES:
                for row in conn.execute("SELECT id, title FROM conversations ORDER BY id"):
                    refs.append(self.ref(snapshot, f"search:{row['id']}",
                                         f"conversations/id={row['id']}", row["title"]))
                return refs, unreadable
            if "cursorDiskKV" in tables:
                rows = conn.execute(
                    "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%' "
                    "ORDER BY key"
                ).fetchall()
                for row in rows:
                    data = _json(row["value"])
                    key = str(row["key"])
                    if not isinstance(data, dict):
                        unreadable.append(f"cursorDiskKV/{key}: invalid JSON")
                        continue
                    cid = key[len(_COMPOSER_PREFIX):]
                    refs.append(self.ref(snapshot, f"composer:{cid}", f"cursorDiskKV/{key}",
                                         data.get("name")))
            if "ItemTable" in tables:
                row = conn.execute("SELECT value FROM ItemTable WHERE key = ?",
                                   (LEGACY_CHAT_KEY,)).fetchone()
                if row is not None:
                    data = _json(row["value"])
                    if not isinstance(data, dict):
                        unreadable.append(f"ItemTable/{LEGACY_CHAT_KEY}: invalid JSON")
                    else:
                        for idx, tab in enumerate(data.get("tabs") or []):
                            if not isinstance(tab, dict):
                                continue
                            tab_id = str(tab.get("tabId") or idx)
                            refs.append(self.ref(snapshot, f"aichat:{tab_id}",
                                                 f"ItemTable/{LEGACY_CHAT_KEY}#/tabs/{idx}",
                                                 tab.get("chatTitle")))
            refs.extend(self._header_refs(conn, tables, snapshot, {r.native_id for r in refs}))
        finally:
            conn.close()
        return refs, unreadable

    def _header_refs(self, conn: sqlite3.Connection, tables: set[str], snapshot: Snapshot,
                     seen: set[str]) -> list[NativeChatRef]:
        """Composers known only from ``composerHeaders`` plus remote agent sessions."""
        refs: list[NativeChatRef] = []
        if "composerHeaders" in tables:
            for row in conn.execute("SELECT composerId, value FROM composerHeaders ORDER BY 1"):
                native = f"composer:{row['composerId']}"
                if native not in seen:
                    title = first_str(_header_value(row), "name", "title")
                    refs.append(self.ref(snapshot, native,
                                         f"composerHeaders/composerId={row['composerId']}", title))
        if "remoteAgentHeaders" in tables:
            for row in conn.execute("SELECT sessionId, value FROM remoteAgentHeaders ORDER BY 1"):
                title = first_str(_header_value(row), "name", "title", "prompt")
                refs.append(self.ref(snapshot, f"remote:{row['sessionId']}",
                                     f"remoteAgentHeaders/sessionId={row['sessionId']}", title))
        return refs

    def _metadata_only(self, conn: sqlite3.Connection, ref: NativeChatRef) -> Iterator[dict]:
        """Remote agents and derived search-index rows: one title-only META record."""
        derived = ref.native_id.startswith("search:")
        meta: dict[str, Any] = {"harness": "cursor"}
        if derived:
            meta.update(derived_index=True,
                        derived_from=f"composer:{ref.native_id.split(':', 1)[1]}")
        else:
            meta["remote_agent"] = True
        yield make_record(seq=0, locator=ref.locator, role="system", author=AuthorKind.SYSTEM,
                          text=ref.title or "", kind=MessageKind.META, meta=meta)

    def _composer(self, conn: sqlite3.Connection, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        cid = ref.native_id.split(":", 1)[1]
        key = f"{_COMPOSER_PREFIX}{cid}"
        row = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (key,)).fetchone()
        data = _json(row["value"]) if row is not None else None
        if not isinstance(data, dict):
            return
        inline = data.get("conversation")
        seq = 0
        if isinstance(inline, list) and inline:
            for idx, bubble in enumerate(inline):
                if not isinstance(bubble, dict):
                    continue
                role, author, kind = _bubble_author(bubble)
                bmeta = {
                    "composer_id": cid,
                    "bubble_id": bubble.get("bubbleId"),
                    "harness": "cursor",
                    **_bubble_meta(bubble),
                }
                author, kind, bmeta = _apply_bubble_privacy(bubble, author, kind, bmeta)
                yield make_record(
                    seq=seq, locator=f"cursorDiskKV/{key}#/conversation/{idx}", role=role,
                    author=author, text=_bubble_text(bubble), ts=_bubble_ts(bubble),
                    raw=canonical(bubble), kind=kind,
                    meta=bmeta,
                )
                seq += 1
            return
        for header in data.get("fullConversationHeadersOnly") or []:
            if not isinstance(header, dict):
                continue
            bid = header.get("bubbleId")
            bkey = f"bubbleId:{cid}:{bid}"
            brow = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?",
                                (bkey,)).fetchone()
            raw_text = _text(brow["value"]) if brow is not None else None
            bubble = _json(raw_text) if raw_text is not None else None
            if not isinstance(bubble, dict):
                yield make_record(
                    seq=seq, locator=f"cursorDiskKV/{bkey}", role=None,
                    author=AuthorKind.SYSTEM, text="", kind=MessageKind.META,
                    meta={"composer_id": cid, "bubble_id": bid, "missing_bubble": True},
                )
                seq += 1
                continue
            bubble.setdefault("type", header.get("type"))
            role, author, kind = _bubble_author(bubble)
            bmeta = {
                "composer_id": cid,
                "bubble_id": bid,
                "harness": "cursor",
                **_bubble_meta(bubble),
            }
            author, kind, bmeta = _apply_bubble_privacy(bubble, author, kind, bmeta, header=header)
            yield make_record(
                seq=seq, locator=f"cursorDiskKV/{bkey}", role=role, author=author,
                text=_bubble_text(bubble), ts=_bubble_ts(bubble),
                raw=raw_text.encode("utf-8") if raw_text else None, kind=kind,
                meta=bmeta,
            )
            seq += 1

    def _legacy(self, conn: sqlite3.Connection, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        row = conn.execute("SELECT value FROM ItemTable WHERE key = ?",
                           (LEGACY_CHAT_KEY,)).fetchone()
        data = _json(row["value"]) if row is not None else None
        if not isinstance(data, dict):
            return
        tab_idx = int(ref.locator.rsplit("/", 1)[-1])
        tabs = data.get("tabs") or []
        if tab_idx >= len(tabs) or not isinstance(tabs[tab_idx], dict):
            return
        for idx, bubble in enumerate(tabs[tab_idx].get("bubbles") or []):
            if not isinstance(bubble, dict):
                continue
            role, author, kind = _bubble_author(bubble)
            bmeta: dict[str, Any] = {"bubble_id": bubble.get("id")}
            author, kind, bmeta = _apply_bubble_privacy(bubble, author, kind, bmeta)
            pointer = json_pointer("tabs", tab_idx, "bubbles", idx)
            yield make_record(
                seq=idx, locator=f"ItemTable/{LEGACY_CHAT_KEY}#{pointer}", role=role,
                author=author, text=_bubble_text(bubble), ts=_bubble_ts(bubble),
                raw=canonical(bubble), kind=kind, meta=bmeta,
            )

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        conn = self.connect(snapshot)
        try:
            if ref.native_id.startswith("composer:"):
                yield from self._composer(conn, ref)
            elif ref.native_id.startswith(("remote:", "search:")):
                yield from self._metadata_only(conn, ref)
            else:
                yield from self._legacy(conn, ref)
        finally:
            conn.close()

    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """Search-index rows ``derived_from`` their composer; subagent composers -> parent."""
        edges: list[dict[str, Any]] = []
        conn = self.connect(snapshot)
        try:
            tables = self._tables(conn)
            if tables >= SEARCH_TABLES:
                for (cid,) in conn.execute("SELECT id FROM conversations ORDER BY id"):
                    edges.append({"src_native_id": f"search:{cid}",
                                  "dst_native_id": f"composer:{cid}", "kind": "derived_from",
                                  "evidence": {"table": "conversations", "derived_index": True}})
            cols = set(column_names(conn, "composerHeaders")) if "composerHeaders" in tables else ()
            if "isSubagent" in cols:
                for row in conn.execute(
                    "SELECT composerId, value FROM composerHeaders WHERE isSubagent ORDER BY 1"
                ):
                    parent = first_str(_header_value(row), *_PARENT_KEYS)
                    if parent and parent != row["composerId"]:
                        edges.append({"src_native_id": f"composer:{row['composerId']}",
                                      "dst_native_id": f"composer:{parent}",
                                      "kind": "derived_from",
                                      "evidence": {"table": "composerHeaders"}})
        finally:
            conn.close()
        return edges


__all__ = ["LEGACY_CHAT_KEY", "CursorAdapter"]
