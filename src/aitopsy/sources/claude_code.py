"""Claude Code transcripts: ``~/.claude/projects/*/*.jsonl``, subagents, and ``history.jsonl``.

Session files hold one JSON envelope per line (``type`` user/assistant/system/
summary, ``uuid``/``parentUuid``, ``sessionId``, ``message{role, content}``). Subagent
transcripts live in ``<project>/<session>/subagents/agent-*.jsonl`` and become their
own chats linked to the parent session. ``history.jsonl`` is the prompt history
(``display``, ``timestamp``, ``project``, optional ``sessionId``) grouped into one chat
per session (or per project when no session id is recorded).

Authorship is decided from the envelope first: ``isMeta``/compact summaries are
harness-injected, ``tool_result`` blocks are tool results, ``tool_use``-only assistant
turns are tool calls, and a T3 Code peer banner marks a peer agent.

A message mixing typed blocks (text, thinking, several tool calls or results) is split
at its block boundaries (``#b<i>`` locators, see :mod:`aitopsy.sources._blocks`): each
call and result keeps its own ``tool_use_id``, a tool argument never becomes assistant
prose, and text riding along with tool results is a separate record capped at
``human_pasted`` (``mixed_transport``) because the transport cannot prove it was typed.

A message whose envelope or nested ``message`` declares a thinking type, a true hidden
or thought flag, a private channel or a hidden visibility stays one ``#L`` record that
is ``THINKING`` (assistant reasoning) or ``META``, flagged ``hidden``; a hidden user
message is asserted ``harness_injected`` and is never typed input.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources import _blocks as blk
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    canonical,
    flatten_content,
    iso_ts,
    iter_jsonl,
    message_kind_for,
    peer_thread,
    sample_jsonl_keys,
    usage_tokens,
)

HISTORY_NAME = "history.jsonl"
_MESSAGE_TYPES = frozenset({"user", "assistant"})
_META_TYPES = frozenset({"summary", "system"})
_ENVELOPE_KEYS = frozenset({"type", "sessionId", "uuid", "message", "summary", "display"})
_KEEP_META = (
    "uuid",
    "parentUuid",
    "sessionId",
    "isSidechain",
    "cwd",
    "gitBranch",
    "version",
    "requestId",
    "agentId",
)


def _session_ref_parts(rel: str) -> tuple[str, str | None, str | None]:
    """Return ``(native_id, project, parent_session)`` for a session file path."""
    pure = PurePosixPath(rel)
    parts = pure.parts
    if "subagents" in parts:
        idx = parts.index("subagents")
        parent = parts[idx - 1] if idx >= 1 else None
        project = parts[idx - 2] if idx >= 2 else None
        return f"{parent}/{pure.stem}", project, parent
    project = parts[-2] if len(parts) >= 2 else None
    return pure.stem, project, None


def _user_author(obj: dict[str, Any], text: str, block_types: list[str]) -> AuthorKind | None:
    if obj.get("isMeta") or obj.get("isCompactSummary") or obj.get("isVisibleInTranscriptOnly"):
        return AuthorKind.HARNESS_INJECTED
    if any(t.endswith("tool_result") for t in block_types) or "toolUseResult" in obj:
        return AuthorKind.TOOL_RESULT
    if peer_thread(text):
        return AuthorKind.PEER_AGENT
    return None


def _tool_telemetry(content: Any) -> dict[str, Any]:
    """Typed telemetry of a whole-message record's single tool block (call or result)."""
    if not isinstance(content, list):
        return {}
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = blk.category(block)
        if kind == "call":
            return blk.call_meta(block)
        if kind == "result":
            return blk.result_meta(block)
    return {}


def _assistant_author(content: Any) -> AuthorKind:
    """``tool_call`` only when every meaningful block is a call (an empty text is not prose)."""
    if not isinstance(content, list):
        return AuthorKind.ASSISTANT
    kinds = [blk.category(b) for b in content if isinstance(b, dict) and blk.meaningful(b)]
    kinds = [k for k in kinds if k != "thinking"]
    if kinds and all(k == "call" for k in kinds):
        return AuthorKind.TOOL_CALL
    if kinds and all(k == "result" for k in kinds):
        return AuthorKind.TOOL_RESULT
    return AuthorKind.ASSISTANT


def _mixed_text_author(obj: dict[str, Any], text: str, meta: dict[str, Any]) -> AuthorKind:
    """Text sharing a user message with tool results: never upgraded to a typed human."""
    if obj.get("isMeta") or obj.get("isCompactSummary") or obj.get("isVisibleInTranscriptOnly"):
        return AuthorKind.HARNESS_INJECTED
    peer = peer_thread(text)
    if peer:
        meta["peer_thread_id"] = peer
        return AuthorKind.PEER_AGENT
    meta["mixed_transport"] = True
    if obj.get("pastedContents"):
        meta["pasted_contents"] = True
    return AuthorKind.HUMAN_PASTED


def _split_blocks(
    obj: dict[str, Any], etype: str, blocks: list[dict[str, Any]], meta: dict[str, Any],
    model: Any,
) -> Iterator[tuple[int, AuthorKind, MessageKind, str, dict[str, Any]]]:
    """``(index, author, kind, text, meta)`` per meaningful block, in source order."""
    for idx, block in enumerate(blocks):
        kind = blk.category(block)
        b_meta = {**meta, "block_types": [blk.block_type(block)]}
        if model:
            b_meta["model"] = model
        if kind == "thinking":
            gen_txt = blk.genuine_text(block)
            is_gen = bool(gen_txt)
            text = gen_txt if is_gen else blk.hidden_text(block)
            b_meta["thinking"] = True
            b_meta["genuine_thinking"] = is_gen
            if not is_gen:
                b_meta["hidden"] = True
            out = (
                AuthorKind.ASSISTANT if is_gen else AuthorKind.SYSTEM,
                MessageKind.THINKING if is_gen else MessageKind.META,
            )
        elif kind == "call":
            text = blk.call_text(block)
            b_meta.update(blk.call_meta(block))
            out = (AuthorKind.TOOL_CALL, MessageKind.TOOL_IO)
        elif kind == "result":
            text = blk.block_text(block)
            b_meta.update(blk.result_meta(block))
            out = (AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO)
        elif kind in ("text", "media"):
            text = blk.block_text(block)
            author = (_mixed_text_author(obj, text, b_meta) if etype == "user"
                      else AuthorKind.ASSISTANT)
            out = (author, MessageKind.ATTACHMENT if kind == "media" else MessageKind.TEXT)
        else:
            text = blk.block_text(block)
            b_meta["unknown_block"] = True
            out = (AuthorKind.SYSTEM, MessageKind.META)
        if text.strip():
            yield idx, out[0], out[1], text, b_meta


class ClaudeCodeAdapter(BaseAdapter):
    descriptor = SourceDescriptor(
        adapter_id="claude_code",
        display_name="Claude Code",
        surface="cli",
        store_globs=("~/.claude/projects/*/*.jsonl", "~/.claude/history.jsonl"),
        supported_schema_versions=("jsonl-v1",),
    )
    freeze_patterns = ("*.jsonl",)
    member_kinds = frozenset({"dir"})  # a projects folder: one session per file

    # -- fingerprint -----------------------------------------------------------------
    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        samples = [path] if path.is_file() else list(self._matching_files(path, limit=16))
        if not samples:
            return None, False, ("no *.jsonl session files",)
        keys: set[str] = set()
        non_empty = False
        for sample in samples:
            found = sample_jsonl_keys(sample)
            if found:
                non_empty = True
                keys |= found
                if keys & _ENVELOPE_KEYS:
                    return "jsonl-v1", True, ()
            else:
                try:
                    if sample.stat().st_size > 0 and sample.read_bytes().strip():
                        non_empty = True
                except OSError:
                    non_empty = True
        if not non_empty:
            return "jsonl-v1", True, ()
        return None, False, (f"unrecognized envelope keys: {sorted(keys)[:12]}",)

    # -- manifest --------------------------------------------------------------------
    def _is_history(self, snapshot: Snapshot) -> bool:
        if snapshot.watermark.get("source_kind") != "file":
            return False
        only = self.sole_file(snapshot)  # O(1): called once per chat read
        return only is not None and only[0] == HISTORY_NAME

    @staticmethod
    def _history_key(obj: dict[str, Any]) -> str:
        session = obj.get("sessionId") or obj.get("session_id")
        if session:
            return f"history:{session}"
        return f"history:project:{obj.get('project') or 'unknown'}"

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        if self._is_history(snapshot):
            rel, path = self.files(snapshot)[0]
            seen: dict[str, str | None] = {}
            for line_no, *_rest, obj in iter_jsonl(path):
                if not isinstance(obj, dict):
                    unreadable.append(f"{rel}#L{line_no}")
                    continue
                seen.setdefault(self._history_key(obj), obj.get("project"))
            for key, project in seen.items():
                refs.append(self.ref(snapshot, key, rel, title=None, project_hint=project))
            return refs, unreadable
        for rel, path in self.files(snapshot):
            if not rel.endswith(".jsonl"):
                continue
            native_id, project, _parent = _session_ref_parts(rel)
            title = self._title(path)
            if title is False:
                unreadable.append(rel)
                continue
            refs.append(
                self.ref(snapshot, native_id, rel, title=title or None, project_hint=project)
            )
        return refs, unreadable

    @staticmethod
    def _title(path: Path) -> str | bool:
        """First ``summary`` line as title; ``False`` when non-empty and no line parses."""
        seen = 0
        parsed = 0
        for count, (*_pos, obj) in enumerate(iter_jsonl(path)):
            seen += 1
            if isinstance(obj, dict):
                parsed += 1
                if obj.get("type") == "summary" and isinstance(obj.get("summary"), str):
                    return obj["summary"]
            if count >= 25:
                break
        return "" if (parsed or seen == 0) else False

    # -- records ---------------------------------------------------------------------
    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        if self._is_history(snapshot):
            yield from self._read_history(snapshot, ref)
            return
        path = self.frozen_path(snapshot, ref.locator)
        if path is None:
            raise KeyError(ref.locator)
        _native, _project, parent = _session_ref_parts(ref.locator)
        seq = 0
        seen_usage_ids: set[str] = set()
        for line_no, start, end, raw, obj in iter_jsonl(path):
            locator = f"{ref.locator}#L{line_no}"
            if obj is None:
                yield make_record(
                    seq=seq,
                    locator=locator,
                    role=None,
                    author=AuthorKind.SYSTEM,
                    text="",
                    raw=raw,
                    kind=MessageKind.META,
                    byte_start=start,
                    byte_end=end,
                    meta={"unparseable": True},
                )
                seq += 1
                continue
            for record in self._records(
                obj, seq, locator, raw, start, end, parent, seen_usage_ids
            ):
                yield record
                seq += 1

    def _records(
        self,
        obj: Any,
        seq: int,
        locator: str,
        raw: bytes,
        start: int,
        end: int,
        parent: str | None,
        seen_usage_ids: set[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        if not isinstance(obj, dict):
            return
        etype = obj.get("type")
        meta = {k: obj[k] for k in _KEEP_META if k in obj}
        meta["harness"] = "claude_code"
        if parent:
            meta["parent_session_id"] = parent
        ts = iso_ts(obj.get("timestamp"))
        if etype in _META_TYPES:
            text = str(obj.get("summary") or obj.get("content") or "")
            subtype = obj.get("subtype")
            if isinstance(subtype, str) and subtype:
                meta["subtype"] = subtype[:64]
                if subtype.endswith("_hook_summary") and not text:
                    text = subtype[:64]
            yield make_record(
                seq=seq,
                locator=locator,
                role=etype,
                author=AuthorKind.SYSTEM,
                text=text,
                ts=ts,
                raw=raw,
                kind=MessageKind.META,
                byte_start=start,
                byte_end=end,
                meta=meta,
            )
            return
        if etype not in _MESSAGE_TYPES:
            return
        message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        role = str(message.get("role") or etype)
        content = message.get("content")
        # A flag on the envelope or on the nested message hides the whole message.
        exp_hid = vis.explicitly_hidden(obj) or vis.explicitly_hidden(message)
        privacy = (
            vis.HIDDEN
            if exp_hid
            else vis.strongest(
                vis.declared_privacy(obj, type_keys=()), vis.declared_privacy(message)
            )
        )
        tok = usage_tokens(message.get("usage")) if etype == "assistant" else {}
        if tok and seen_usage_ids is not None:
            msg_uid = message.get("id") or obj.get("requestId")
            if isinstance(msg_uid, str) and msg_uid:
                if msg_uid in seen_usage_ids:
                    tok = {}
                else:
                    seen_usage_ids.add(msg_uid)
        if privacy is None and isinstance(content, list):
            blocks = [b for b in content if isinstance(b, dict)]
            if blk.needs_split(blocks):
                mdl = message.get("model") if etype == "assistant" else None
                for offset, (idx, author, kind, text, b_meta) in enumerate(
                    _split_blocks(obj, etype, blocks, meta, mdl)
                ):
                    row_meta = {**b_meta, **tok} if (offset == 0 and tok) else b_meta
                    yield make_record(
                        seq=seq + offset, locator=f"{locator}#b{idx}", role=role,
                        author=author, text=text, ts=ts, raw=canonical(blocks[idx]), kind=kind,
                        byte_start=start, byte_end=end, meta=row_meta,
                    )
                return
        text, block_types = flatten_content(content, include_private=privacy is not None)
        if etype == "user":
            author = _user_author(obj, text, block_types)
            peer = peer_thread(text)
            if peer:
                meta["peer_thread_id"] = peer
            if obj.get("pastedContents"):
                meta["pasted_contents"] = True
            if author is None:
                meta["author_unverified"] = True
                author = AuthorKind.HUMAN_TYPED
        else:
            author = _assistant_author(content)
            if message.get("model"):
                meta["model"] = message["model"]
            if tok:
                meta.update(tok)
        meta["block_types"] = block_types
        meta.update(_tool_telemetry(content))
        kind = message_kind_for(block_types, author)
        if kind is MessageKind.THINKING and isinstance(content, list):
            meta["genuine_thinking"] = any(
                isinstance(b, dict) and blk.genuine_thinking(b) for b in content
            )
        if privacy is not None:  # one record, never quotable, never typed human input
            author, kind, hidden = vis.privatize(author, privacy)
            meta.pop("author_unverified", None)  # the hidden author is asserted, not guessed
            meta.update(hidden)
            meta["genuine_thinking"] = False
        yield make_record(
            seq=seq,
            locator=locator,
            role=role,
            author=author,
            text=text,
            ts=ts,
            raw=raw,
            kind=kind,
            byte_start=start,
            byte_end=end,
            meta=meta,
        )

    def _read_history(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, path = self.files(snapshot)[0]
        seq = 0
        for line_no, start, end, raw, obj in iter_jsonl(path):
            if not isinstance(obj, dict) or self._history_key(obj) != ref.native_id:
                continue
            text = str(obj.get("display") or "")
            pasted = obj.get("pastedContents") or {}
            peer = peer_thread(text)
            author = AuthorKind.PEER_AGENT if peer else AuthorKind.HUMAN_TYPED
            meta: dict[str, Any] = {
                "project": obj.get("project"),
                "has_pasted": bool(pasted),
                "harness": "claude_code",
            }
            if pasted:
                meta["pasted_contents"] = True
            if not peer:
                meta["author_unverified"] = True
            if isinstance(obj.get("project"), str):
                meta["cwd"] = obj["project"]
            yield make_record(
                seq=seq,
                locator=f"{rel}#L{line_no}",
                role="user",
                author=author,
                text=text,
                ts=iso_ts(obj.get("timestamp")),
                raw=raw,
                byte_start=start,
                byte_end=end,
                meta=meta,
            )
            seq += 1


    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """``derived_from`` edges: subagent transcript -> parent session (``parent_session_id``)."""
        if self._is_history(snapshot):
            return []
        edges: dict[tuple[str, str], dict[str, Any]] = {}
        for rel, _path in self.files(snapshot):
            for edge in self._rel_links(rel):
                edges.setdefault((edge["src_native_id"], edge["dst_native_id"]), edge)
        return [edges[k] for k in sorted(edges)]

    def member_links(self, snapshot: Snapshot, rel: str) -> list[dict[str, Any]]:
        """The subagent edge of one session file (project folders are read by member)."""
        return [] if self._is_history(snapshot) else self._rel_links(rel)

    @staticmethod
    def _rel_links(rel: str) -> list[dict[str, Any]]:
        if not rel.endswith(".jsonl"):
            return []
        native_id, _project, parent = _session_ref_parts(rel)
        if not parent or parent == native_id:
            return []
        return [{
            "src_native_id": native_id, "dst_native_id": parent, "kind": "derived_from",
            "evidence": {"file": rel, "field": "parent_session_id"},
        }]


__all__ = ["ClaudeCodeAdapter"]
