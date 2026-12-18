"""ChatGPT official data export (``conversations.json``) with a branch-aware linearizer.

Each conversation stores a tree in ``mapping`` (``node -> {message, parent,
children}``); edits and regenerations fork it. Every root->leaf path becomes its own
:class:`NativeChatRef` so every branch is counted:

* the branch containing ``current_node`` keeps the conversation id as native id;
* every other branch is ``"<conversation id>~<leaf node id>"``.

Shared-prefix nodes hash identically across branches (``raw = canonical(message)``)
so the evidence layer can mark them ``EXCLUDED_DUPLICATE_PREFIX``; their locators
carry ``?leaf=<id>`` on non-main branches so occurrence ids stay unique.

Every ``conversations.json`` of an export (periods in distinct folders) and its numbered
parts (``conversations-000.json`` ..., also next to an unnumbered base file) are listed
one member at a time (only the adapter's two-member cache stays resident) and every
member decodes on its own: a malformed member is reported unreadable by name while
intact members still count. A conversation without a declared id is identified by its
content (``anon-<sha256>``); an id claimed by *different* conversations (a re-used id, or
an id equal to another conversation's branch label) gains a content-digest suffix
(``<id>@<sha256[:12]>``) on all of its branches, while exact copies keep one identity
over the whole export. The manifest lists chats in
archive order so each member decodes once per pass, and the branch forest is linear
in the size of the mapping.

Private material never reads as an answer: ``thoughts`` content, the ``analysis``
channel and visually hidden messages become ``THINKING``/``META`` (``hidden`` in meta),
and hidden user-role context is never a typed user statement.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import make_record
from aitopsy.sources._exports import ExportAdapter, parse_locator
from aitopsy.sources._util import canonical, iso_ts, json_pointer, reasoning_content, sha256_hex
from aitopsy.sources.chatgpt_branches import Branch, BranchForest, branch_forest, branch_paths

_DECODE_ERRORS = (OSError, ValueError, RecursionError)


def _content_text(message: dict[str, Any]) -> tuple[str, MessageKind, str]:
    content = message.get("content") or {}
    if not isinstance(content, dict):
        return str(content), MessageKind.TEXT, "text"
    ctype = str(content.get("content_type") or "text")
    if vis.is_redacted(content):
        return "", MessageKind.META, ctype
    if vis.label(ctype) in vis.THOUGHT_LABELS:  # private however partial the payload
        thought_parts: list[str] = []
        for item in content.get("thoughts") if isinstance(content.get("thoughts"), list) else []:
            if isinstance(item, dict):
                if vis.explicitly_hidden(item):
                    continue
                body = reasoning_content(item).strip()
                if body:
                    thought_parts.append(body)
            elif isinstance(item, str) and item.strip():
                thought_parts.append(item.strip())
        for part in content.get("parts") if isinstance(content.get("parts"), list) else []:
            if isinstance(part, dict):
                if vis.explicitly_hidden(part):
                    continue
                body = reasoning_content(part).strip()
                if body:
                    thought_parts.append(body)
            elif isinstance(part, str) and part.strip():
                thought_parts.append(part.strip())
        if thought_parts:
            return "\n".join(thought_parts), MessageKind.THINKING, ctype
        return "", MessageKind.META, ctype
    if ctype == "reasoning_recap":
        recap = content.get("content") if isinstance(content.get("content"), str) else ""
        if len(recap.strip()) < 40:
            return "", MessageKind.META, ctype
        return recap.strip(), MessageKind.THINKING, ctype
    parts = content.get("parts")
    texts: list[str] = []
    kind = MessageKind.CODE if ctype == "code" else MessageKind.TEXT
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, str):
                texts.append(part)
            elif vis.private_block(part):  # a part declared private never joins the answer
                continue
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif part is not None:
                texts.append("[attachment]")
                kind = MessageKind.ATTACHMENT
    for key in ("text", "result"):
        if not texts and isinstance(content.get(key), str):
            texts.append(content[key])
    return "\n".join(t for t in texts if t), kind, ctype


def _author(message: dict[str, Any], role: str) -> AuthorKind:
    meta = message.get("metadata") or {}
    if role == "user":
        if isinstance(meta, dict) and meta.get("is_user_system_message"):
            return AuthorKind.HARNESS_INJECTED
        return AuthorKind.HUMAN_TYPED
    if role == "assistant":
        recipient = message.get("recipient")
        if recipient not in (None, "", "all"):
            return AuthorKind.TOOL_CALL
        return AuthorKind.ASSISTANT
    if role == "tool":
        return AuthorKind.TOOL_RESULT
    return AuthorKind.SYSTEM


def _hidden_kind(message: dict[str, Any], meta: dict[str, Any], role: str) -> MessageKind | None:
    """``THINKING`` for an assistant's private channel, ``META`` for other hidden messages."""
    content = message.get("content") if isinstance(message.get("content"), dict) else {}
    if (
        vis.flag_true(meta.get("is_visually_hidden_from_conversation"))
        or vis.explicitly_hidden(meta)
        or vis.explicitly_hidden(message)
        or vis.explicitly_hidden(content)
    ):
        return MessageKind.META
    channel = vis.label(
        message.get("channel") or meta.get("channel") or content.get("channel")
    )
    if channel in vis.HIDDEN_CHANNELS:
        return MessageKind.THINKING if role == "assistant" else MessageKind.META
    if vis.declared_hidden(message, type_keys=()) or vis.declared_hidden(content, type_keys=()):
        cpriv = vis.strongest(
            vis.declared_privacy(message, type_keys=()),
            vis.declared_privacy(content, type_keys=()),
        )
        if cpriv == vis.REASONING and role == "assistant":
            return MessageKind.THINKING
        return MessageKind.META
    return None


def _declared_id(conv: dict[str, Any]) -> str | None:
    for key in ("id", "conversation_id"):
        value = conv.get(key)
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, int | float):
            return str(value)
        if isinstance(value, str) and value:
            return value
    return None


def _digest(conv: Any) -> str:
    return sha256_hex(canonical(conv))


@dataclass(slots=True)
class _Entry:
    """One listed conversation: its archive location, identity and branch leaves."""

    rel: str
    index: int
    base: str
    leaves: tuple[tuple[str, bool], ...]
    title: str | None
    digest: str | None = None

    def natives(self) -> list[tuple[str, str]]:
        return [(leaf, self.base if main else f"{self.base}~{leaf}") for leaf, main in self.leaves]


def _clashes(entries: list[_Entry]) -> list[list[_Entry]]:
    owners: dict[str, dict[int, _Entry]] = {}
    for entry in entries:
        for _leaf, native in entry.natives():
            owners.setdefault(native, {})[id(entry)] = entry
    return [list(group.values()) for group in owners.values() if len(group) > 1]


class ChatGPTExportAdapter(ExportAdapter):
    descriptor = SourceDescriptor(
        adapter_id="chatgpt_export",
        display_name="ChatGPT data export",
        surface="web_export",
        store_globs=("*.zip", "conversations.json"),
        supported_schema_versions=("chatgpt-export-v1",),
    )
    provider = "chatgpt"

    def _shard_conversations(self, rel: str, data: Any) -> list[Any]:
        if isinstance(data, dict):
            data = data.get("conversations", [])
        if not isinstance(data, list):
            raise ValueError(f"{rel}: expected a list of conversations")
        return data

    def _conversations(self, snapshot: Snapshot) -> tuple[str, list[Any]]:
        rel, data = self.load_export_json(snapshot)
        return rel, self._shard_conversations(rel, data)

    def _member(self, snapshot: Snapshot, rel: str) -> list[Any] | None:
        """One member's conversations, or ``None`` when it does not decode."""
        try:
            return self._shard_conversations(rel, self.load_export_rel(snapshot, rel))
        except _DECODE_ERRORS:
            return None

    def manifest_order(self, ref: NativeChatRef) -> Any:
        rel, parts = parse_locator(ref.locator)
        index = int(parts[0]) if parts and parts[0].isdigit() else -1
        return (rel.count("/"), rel, index, ref.native_id)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        try:
            members = self.export_members(snapshot)
        except _DECODE_ERRORS as exc:
            return [], [f"{self.export_file}: {type(exc).__name__}"]
        entries: list[_Entry] = []
        unreadable: list[str] = []
        for rel in members:
            convs = self._member(snapshot, rel)
            if convs is None:
                unreadable.append(rel)
                continue
            for i, conv in enumerate(convs):
                if not isinstance(conv, dict) or not isinstance(conv.get("mapping"), dict):
                    unreadable.append(f"{rel}#{json_pointer(i)}")
                    continue
                declared = _declared_id(conv)
                digest = None if declared else _digest(conv)
                forest = branch_forest(conv["mapping"], conv.get("current_node"))
                leaves = tuple((leaf, k == forest.main) for k, leaf in enumerate(forest.leaves))
                title = conv.get("title") if isinstance(conv.get("title"), str) else None
                entries.append(_Entry(rel, i, declared or f"anon-{digest[:16]}",
                                      leaves or (("", True),), title, digest))
            del convs
        self._disambiguate(snapshot, members, entries)
        refs = [
            self.ref(snapshot, native, f"{e.rel}#{json_pointer(e.index, 'mapping', leaf)}",
                     e.title)
            for e in entries for leaf, native in e.natives()
        ]
        return refs, unreadable

    def _disambiguate(self, snapshot: Snapshot, members: list[str], entries: list[_Entry]) -> None:
        """Give every conversation of a clashing native id a content-digest suffix.

        Digests of declared-id conversations are computed only for clashes, in one more
        streamed pass over just the members holding them. Exact copies share a digest,
        keep one identity and are deduplicated by the manifest.
        """
        groups = _clashes(entries)
        if not groups:
            return
        todo: dict[str, list[_Entry]] = {}
        for entry in {id(e): e for g in groups for e in g}.values():
            if entry.digest is None:
                todo.setdefault(entry.rel, []).append(entry)
        for rel in members:
            convs = self._member(snapshot, rel) if rel in todo else None
            for entry in todo.get(rel, ()):
                entry.digest = _digest(convs[entry.index]) if convs else f"{rel}#{entry.index}"
        marked = {id(e): e for g in groups if len({e.digest for e in g}) > 1 for e in g}
        for entry in marked.values():
            entry.base = f"{entry.base}@{str(entry.digest)[:12]}"
        for group in _clashes(entries):  # adversarial leftovers: never merge distinct chats
            if len({e.digest for e in group}) > 1:
                for entry in group:
                    entry.base = f"{entry.base}@{entry.rel}#{entry.index}"

    def _forest(self, key: tuple[str, str, int], conv: dict[str, Any]) -> BranchForest:
        """Branch forest of the conversation last read (its branches are read together)."""
        memo = self.__dict__.get("_forest_memo")
        if memo is not None and memo[0] == key:
            return memo[1]
        mapping = conv.get("mapping") if isinstance(conv.get("mapping"), dict) else {}
        forest = branch_forest(mapping, conv.get("current_node"))
        self.__dict__["_forest_memo"] = (key, forest)
        return forest

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, parts = parse_locator(ref.locator)
        convs = self._shard_conversations(rel, self.load_export_rel(snapshot, rel))
        index, leaf = int(parts[0]), parts[2] if len(parts) > 2 else ""
        conv = convs[index]
        mapping = conv.get("mapping") or {}
        forest = self._forest((snapshot.snapshot_id, rel, index), conv)
        if leaf not in forest.index:
            return
        is_main = forest.index[leaf] == forest.main
        seq = 0
        for node_id in forest.path(leaf):
            node = mapping[node_id]
            message = node.get("message")
            if not isinstance(message, dict):
                continue
            author_obj = message.get("author") or {}
            if not isinstance(author_obj, dict):
                author_obj = {}
            role = str(author_obj.get("role") or "system")
            text, kind, ctype = _content_text(message)
            author = _author(message, role)
            if author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT):
                kind = MessageKind.TOOL_IO
            meta_src = message.get("metadata") if isinstance(message.get("metadata"), dict) else {}
            hidden = _hidden_kind(message, meta_src, role)
            if hidden is not None:
                kind = hidden
                if author is AuthorKind.HUMAN_TYPED:  # hidden context is never typed input
                    author = AuthorKind.HARNESS_INJECTED
            locator = f"{rel}#{json_pointer(index, 'mapping', node_id)}"
            if not is_main:
                locator += f"?leaf={leaf}"
            meta = {
                "node_id": node_id,
                "parent_id": node.get("parent"),
                "branch_leaf": leaf,
                "is_main_branch": is_main,
                "content_type": ctype,
                "recipient": message.get("recipient"),
                "hidden": hidden is not None,
            }
            if kind is MessageKind.THINKING:
                meta["thinking"] = True
            yield make_record(
                seq=seq,
                locator=locator,
                role=role,
                author=author,
                text=text,
                ts=iso_ts(message.get("create_time")),
                raw=canonical(message),
                kind=kind,
                meta=meta,
            )
            seq += 1


__all__ = ["Branch", "BranchForest", "ChatGPTExportAdapter", "branch_forest", "branch_paths"]
