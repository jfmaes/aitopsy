"""OpenAI Codex CLI: rollout JSONL sessions, ``history.jsonl``, the ``state_*.sqlite`` index
and the ``thread_history_*.sqlite`` item store.

Rollouts (``rollout-<ts>-<uuid>.jsonl``, also archived as ``.jsonl.zst``) come in two
envelopes: current ``{"timestamp", "type", "payload"}`` lines (``session_meta``,
``response_item``, ``event_msg``, ``turn_context``, ``compacted``) and the legacy
form where response items sit directly on each line after a ``{id, timestamp,
instructions}`` header. Only ``response_item`` lines are decoded as turns;
``event_msg`` lines mirror them for the TUI and would double count.

The state database indexes threads (``threads``, incl. ``attached_thread_parent_id``)
and subagent spawns (``thread_spawn_edges``); each thread is listed as a metadata chat
linked to its rollout session so lineage dedup can fold it, and
:meth:`CodexAdapter.links` exposes ``wrapper``/``derived_from``/``fork`` edges (see
:mod:`aitopsy.sources.codex_state`). Tool calls carry structured ``tool``/``command``/
``path``/``exit_code`` metadata and every record carries ``harness``/``model``/``cwd``.

The thread-history database holds the items of every thread, including threads whose
rollout file Codex has removed (:mod:`aitopsy.sources.codex_history`). Each thread is one
chat under the thread id, the same native id as its rollout session, so the index's
``wrapper`` and ``derived_from`` edges reach it. It asserts no workspace and no typed
authorship: both come from the index (:meth:`CodexAdapter.thread_facts`).

A message's text holds only its visible content blocks: a ``reasoning`` (or otherwise
private) block inside a message never joins the answer, and a message holding only
such blocks is reasoning. An item whose line or payload declares a true hidden or
thought flag, a private channel or a hidden visibility keeps its ``#L`` record as
``THINKING`` (assistant reasoning) or ``META``, flagged ``hidden``; a hidden user
message is ``harness_injected``, never typed input.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SnapshotMethod, SourceDescriptor
from aitopsy.errors import MissingDependencyError
from aitopsy.snapshot.jsonl_freeze import DEFAULT_MAX_FILES
from aitopsy.snapshot.sqlite_backup import column_names, table_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources import codex_history as history
from aitopsy.sources import codex_state as state
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    MAX_JSONL_LINE_BYTES,
    content_privacy,
    flatten_content,
    holds_private_payload,
    iso_ts,
    iter_jsonl,
    local_workspace_path,
    peer_thread,
    reasoning_content,
    sample_jsonl_keys,
    sha256_hex,
    usage_tokens,
    validate_zstd,
    visible_tool_output,
    zstd_decoder,
)

_UUID_TAIL = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.I)
_INJECTED_PREFIXES = (
    "<environment_context>",
    "<user_instructions>",
    "<permissions instructions>",
    "<developer_instructions>",
    "# AGENTS.md instructions",
    "<turn_aborted>",
)
_CALL_TYPES = frozenset(
    {"function_call", "custom_tool_call", "local_shell_call", "web_search_call", "tool_search_call"}
)
_OUTPUT_TYPES = frozenset({"function_call_output", "custom_tool_call_output", "tool_search_output"})
# Rollouts can embed an entire tool result in a single JSON string.
MAX_TOOL_OUTPUT_LINE_BYTES = 32 * 1024**2
_LEGACY_ITEM_TYPES = frozenset({"message", "reasoning", *_CALL_TYPES, *_OUTPUT_TYPES})
# Records held back behind an assistant/tool-call turn awaiting its ``token_count`` event
# (the turn first); a full buffer is released with the turn's usage unattributed.
PENDING_CAP = 64


def _native_id_for(rel: str, first: Any = None) -> str:
    """Session id from the file name's UUID tail, else the header line's ``id``."""
    stem = PurePosixPath(rel.removesuffix(".zst")).stem
    match = _UUID_TAIL.search(stem)
    if match:
        return match.group(1).lower()
    if isinstance(first, dict):
        header = first.get("payload") if isinstance(first.get("payload"), dict) else first
        if isinstance(header.get("id"), str) and header["id"]:
            return header["id"]
    return stem


def _output_is_hidden(payload: dict[str, Any]) -> bool:
    raw = payload.get("output")
    if isinstance(raw, dict) and (
        vis.declared_hidden(raw, type_keys=()) or vis.explicitly_hidden(raw)
    ):
        return True
    return holds_private_payload(raw) and not visible_tool_output(raw)


def _output_text(payload: dict[str, Any]) -> str:
    if _output_is_hidden(payload):
        return ""
    return visible_tool_output(payload.get("output"))


def _call_text(payload: dict[str, Any]) -> str:
    name = payload.get("name") or payload.get("type")
    args = payload.get("arguments", payload.get("input", payload.get("action")))
    body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
    return f"{name}({body})"


def _user_author(text: str) -> AuthorKind:
    stripped = text.lstrip()
    if stripped.startswith(_INJECTED_PREFIXES):
        return AuthorKind.HARNESS_INJECTED
    if peer_thread(stripped):
        return AuthorKind.PEER_AGENT
    return AuthorKind.HUMAN_TYPED


def item_privacy(obj: dict[str, Any], payload: dict[str, Any]) -> str | None:
    """What a response item declares about its visibility (``None``: visible).

    Flags may sit on the line envelope (``obj``) or on the item (``payload``); a message
    whose content blocks are all private reasoning is reasoning as a whole.
    """
    pcontent = payload.get("content") if isinstance(payload.get("content"), dict) else None
    if (
        (obj is not payload and vis.explicitly_hidden(obj))
        or vis.explicitly_hidden(payload)
        or (pcontent is not None and vis.explicitly_hidden(pcontent))
        or (payload.get("type") in _OUTPUT_TYPES and _output_is_hidden(payload))
    ):
        return vis.HIDDEN
    return vis.strongest(
        vis.declared_privacy(obj, type_keys=()) if obj is not payload else None,
        vis.declared_privacy(payload, type_keys=()),
        content_privacy(payload.get("content")) if payload.get("type") == "message" else None,
    )


def decode_item(
    payload: dict[str, Any], *, include_private: bool = False
) -> tuple[str | None, AuthorKind, str, MessageKind] | None:
    """Map one response item to ``(role, author, text, kind)`` or ``None`` to skip.

    A message's text holds only its visible content blocks (a reasoning block of a mixed
    message is left out) unless ``include_private`` (a message private as a whole).
    """
    ptype = payload.get("type")
    if ptype == "message":
        role = str(payload.get("role") or "")
        text, _types = flatten_content(payload.get("content"), include_private=include_private)
        if role == "user":
            return role, _user_author(text), text, MessageKind.TEXT
        if role in ("developer", "system"):
            return role, AuthorKind.HARNESS_INJECTED, text, MessageKind.META
        return role, AuthorKind.ASSISTANT, text, MessageKind.TEXT
    if ptype in _CALL_TYPES:
        return "assistant", AuthorKind.TOOL_CALL, _call_text(payload), MessageKind.TOOL_IO
    if ptype in _OUTPUT_TYPES:
        return "tool", AuthorKind.TOOL_RESULT, _output_text(payload), MessageKind.TOOL_IO
    if ptype == "reasoning":
        raw_r = payload.get("summary") or payload.get("content") or payload.get("text")
        text = reasoning_content(raw_r)
        return "assistant", AuthorKind.ASSISTANT, text, MessageKind.THINKING
    return None


class CodexAdapter(BaseAdapter):
    descriptor = SourceDescriptor(
        adapter_id="codex",
        display_name="OpenAI Codex CLI",
        surface="cli",
        store_globs=(
            "~/.codex/sessions/**/rollout-*.jsonl",
            "~/.codex/sessions/**/rollout-*.jsonl.zst",
            "~/.codex/archived_sessions/**/rollout-*.jsonl",
            "~/.codex/archived_sessions/**/rollout-*.jsonl.zst",
            "~/.codex/history.jsonl",
            "~/.codex/state_*.sqlite",
            "~/.codex/thread_history_*.sqlite",
        ),
        supported_schema_versions=(
            "rollout-v2", "rollout-legacy", "state-threads", history.SCHEMA),
        optional_extra="zstd",
    )
    freeze_patterns = ("rollout-*.jsonl", "rollout-*.jsonl.zst")
    member_kinds = frozenset({"dir"})  # a rollout directory: one session per file

    def __init__(self) -> None:
        super().__init__()
        self._history_snapshots: dict[str, bool] = {}
        self._snap_cache: tuple[tuple[str, str], sqlite3.Connection] | None = None

    def open_snapshot_cache(self, snapshot: Snapshot) -> None:
        if not self._is_sqlite(snapshot):
            return
        key = (snapshot.snapshot_id, snapshot.path)
        if self._snap_cache is not None and self._snap_cache[0] == key:
            return
        self.close_snapshot_cache()
        self._snap_cache = (key, self.connect(snapshot))

    def close_snapshot_cache(self) -> None:
        if self._snap_cache is not None:
            with contextlib.suppress(sqlite3.Error):
                self._snap_cache[1].close()
            self._snap_cache = None

    # -- fingerprint -----------------------------------------------------------------
    def sqlite_schema(self, tables: set[str], conn: sqlite3.Connection) -> tuple[str | None, bool]:
        if history.is_history_db(tables, conn):
            return history.SCHEMA, True
        if "threads" in tables and "id" in column_names(conn, "threads"):
            return "state-threads", True
        return None, False

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        # A newly created rollout may have no header yet. Only skip zero-byte
        # placeholders: a non-empty, unrecognized first member still blocks the store.
        files = self._matching_files(path, limit=DEFAULT_MAX_FILES)
        sample = path if path.is_file() else next(
            (p for p in files if p.suffix == ".zst" or p.stat().st_size), None
        )
        if sample is None:
            return None, False, ("no rollout-*.jsonl or rollout-*.jsonl.zst files",)
        try:
            keys = sample_jsonl_keys(sample)
            # A plain first file must not let a mixed store reuse a warm cache
            # after its decoder disappeared. Inspect only the remaining names.
            if sample != path and sample.suffix != ".zst" and any(
                p.suffix == ".zst" for p in files
            ):
                zstd_decoder()
        except (MissingDependencyError, ValueError) as exc:
            return None, False, (str(exc),)
        if {"type", "payload"} <= keys:
            return "rollout-v2", True, ()
        if {"session_id", "text"} <= keys:
            return "history-v1", True, ()
        if keys & {"instructions", "role", "record_type"}:
            return "rollout-legacy", True, ()
        return None, False, (f"unrecognized keys: {sorted(keys)[:12]}",)

    # -- helpers ---------------------------------------------------------------------
    def _is_sqlite(self, snapshot: Snapshot) -> bool:
        return snapshot.method in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ)

    def _is_thread_history(self, snapshot: Snapshot) -> bool:
        """The SQLite snapshot is the item store, not the state index (one probe each)."""
        known = self._history_snapshots.get(snapshot.snapshot_id)
        if known is None:
            conn = self.connect(snapshot)
            try:
                known = history.is_history_db(set(table_names(conn)), conn)
            finally:
                conn.close()
            self._history_snapshots[snapshot.snapshot_id] = known
        return known

    def thread_facts(self, snapshot: Snapshot) -> list[tuple[str, str | None, str | None]]:
        """``(thread id, cwd, origin)`` rows of a state-index snapshot (none otherwise)."""
        if not self._is_sqlite(snapshot) or self._is_thread_history(snapshot):
            return []
        conn = self.connect(snapshot)
        try:
            return state.thread_facts(conn) if "threads" in table_names(conn) else []
        finally:
            conn.close()

    def _is_history(self, snapshot: Snapshot) -> bool:
        only = self.sole_file(snapshot)  # O(1): called once per chat read
        return only is not None and only[0] == "history.jsonl"

    # -- manifest --------------------------------------------------------------------
    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        if self._is_sqlite(snapshot):
            if self._is_thread_history(snapshot):
                return self._list_history_threads(snapshot), []
            return self._list_threads(snapshot), []
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        if self._is_history(snapshot):
            rel, path = self.files(snapshot)[0]
            sessions: dict[str, None] = {}
            for line_no, *_rest, obj in iter_jsonl(path):
                if isinstance(obj, dict) and obj.get("session_id"):
                    sessions.setdefault(f"history:{obj['session_id']}")
                else:
                    unreadable.append(f"{rel}#L{line_no}")
            refs = [self.ref(snapshot, key, rel) for key in sessions]
            return refs, unreadable
        empty: list[NativeChatRef] = []
        clipped = snapshot.watermark.get("clipped_first_rows")
        clipped_ids = set(clipped) if clipped is not None else None
        for rel, path in self.files(snapshot):
            # A duplicate native ID may be shadowed by a plain rollout and never
            # reach read_chat. Every admitted archive still has to be intact.
            if rel.endswith(".jsonl.zst"):
                validate_zstd(path)
            first = next((obj for *_pos, obj in iter_jsonl(path) if obj is not None), None)
            # Keep empty rollout IDs in the manifest for ownership and coverage.
            # An unrelated append cannot make a placeholder unreadable. Older
            # snapshots only have a store total, so retain their conservative check.
            if first is None:
                partial = (sha256_hex(rel) in clipped_ids if clipped_ids is not None
                           else snapshot.watermark.get("partial_tail_bytes") != 0)
                if path.stat().st_size or partial:
                    unreadable.append(rel)
                    continue
            target = empty if first is None else refs
            target.append(self.ref(snapshot, _native_id_for(rel, first), rel))
        # Manifest dedup keeps the first file for an ID. A placeholder must
        # never shadow a populated rollout with the same thread ID.
        return refs + empty, unreadable

    def _list_history_threads(self, snapshot: Snapshot) -> list[NativeChatRef]:
        conn = self.connect(snapshot)
        try:
            return [self.ref(snapshot, thread_id, history.locator_for(thread_id))
                    for thread_id in history.thread_ids(conn)]
        finally:
            conn.close()

    def _list_threads(self, snapshot: Snapshot) -> list[NativeChatRef]:
        conn = self.connect(snapshot)
        try:
            cols = set(column_names(conn, "threads"))
            title = next((c for c in ("title", "name", "preview") if c in cols), None)
            select = f"SELECT id{', ' + title if title else ''} FROM threads ORDER BY rowid"
            refs = []
            for row in conn.execute(select):
                refs.append(
                    self.ref(
                        snapshot,
                        f"thread:{row['id']}",
                        f"threads/id={row['id']}",
                        title=row[title] if title else None,
                    )
                )
            return refs
        finally:
            conn.close()

    # -- records ---------------------------------------------------------------------
    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        if self._is_sqlite(snapshot):
            if self._is_thread_history(snapshot):
                yield from self._read_history_thread(snapshot, ref)
            else:
                yield from self._read_thread(snapshot, ref)
        elif self._is_history(snapshot):
            yield from self._read_history(snapshot, ref)
        else:
            path = self.frozen_path(snapshot, ref.locator)
            if path is None:
                raise KeyError(ref.locator)
            yield from self._read_rollout(path, ref.locator)

    def _read_rollout(self, path: Path, rel: str) -> Iterator[dict[str, Any]]:
        """Stream a rollout's records in order.

        A ``token_count`` event's usage lands on the latest assistant/tool-call record with
        text, so that record and the ones after it are held in ``pending`` until the usage
        arrives, the next such record supersedes it, or :data:`PENDING_CAP` is reached.
        """
        seq = 0
        ctx: dict[str, Any] = {"harness": "codex"}  # cwd/model carried onto every record
        calls: dict[str, dict[str, Any]] = {}  # call_id -> telemetry, joined onto outputs
        reused: set[str] = set()  # ids claimed by several calls: their outputs stay unjoined
        pending: list[dict[str, Any]] = []  # [model record awaiting usage, *later records]
        seen_token_totals: set[tuple[tuple[str, int], ...]] = set()
        compressed = rel.endswith(".jsonl.zst")
        for line_no, start, end, raw, obj in iter_jsonl(
            path, max_line_bytes=MAX_TOOL_OUTPUT_LINE_BYTES,
        ):
            # Keep the standard limit on headers, messages and all other records.
            if end - start > MAX_JSONL_LINE_BYTES + 1 and isinstance(obj, dict):
                item = obj.get("payload") if obj.get("type") == "response_item" else obj
                if not (isinstance(item, dict) and isinstance(item.get("type"), str)
                        and item["type"] in _OUTPUT_TYPES and "output" in item):
                    obj = None
            locator = f"{rel}#L{line_no}"
            # A compressed frame has no physical byte range for an individual JSONL row.
            pos = {"raw": raw, "locator": locator}
            if not compressed:
                pos.update(byte_start=start, byte_end=end)
            model = False  # an assistant/tool-call record with text (receives usage)
            if not isinstance(obj, dict):
                rec = make_record(
                    seq=seq,
                    role=None,
                    author=AuthorKind.SYSTEM,
                    text="",
                    kind=MessageKind.META,
                    meta={"unparseable": True},
                    **pos,
                )
                seq += 1
                yield from self._hold(pending, rec, model=False)
                continue
            if "payload" in obj and isinstance(obj["payload"], dict):
                etype, payload = obj.get("type"), obj["payload"]
            elif obj.get("type") in _LEGACY_ITEM_TYPES:
                etype, payload = "response_item", obj
            elif "instructions" in obj or ("id" in obj and "timestamp" in obj and seq == 0):
                etype, payload = "session_meta", obj
            else:
                continue
            ts = iso_ts(obj.get("timestamp") or payload.get("timestamp"))
            if etype == "event_msg" and payload.get("type") == "token_count":
                info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                tok = usage_tokens(info.get("last_token_usage"))
                tot_sig = tuple(sorted(usage_tokens(info.get("total_token_usage")).items()))
                if tok and (not tot_sig or tot_sig not in seen_token_totals):
                    if tot_sig:
                        seen_token_totals.add(tot_sig)
                    if pending:
                        pending[0]["meta"].update(tok)
                        yield from pending
                        pending.clear()
                continue
            if etype in ("session_meta", "turn_context"):
                previous = ctx.get("cwd")
                ctx.update({k: payload[k] for k in ("cwd", "model")
                            if isinstance(payload.get(k), str) and payload[k]})
                keys = ("workspace_root", "project_root", "workspace", "workspace_path")
                aliases = tuple(dict.fromkeys(
                    alias for key in keys if (alias := local_workspace_path(payload.get(key)))
                ))
                if aliases:
                    ctx.setdefault("cwd", aliases[0])
                # Keep path-only observations even if no message follows the context.
                # The kernel uses their metadata without creating a conversation turn.
                if etype == "turn_context" and not aliases and previous == ctx.get("cwd"):
                    continue
                meta = {**ctx}
                if aliases:
                    meta["workspace_aliases"] = aliases
                text = ""
                if etype == "session_meta":
                    meta.update({k: payload[k] for k in ("id", "originator", "cli_version")
                                 if k in payload})
                    text = str(payload.get("instructions") or "")
                rec = make_record(
                    seq=seq,
                    role="system",
                    author=AuthorKind.HARNESS_INJECTED,
                    text=text,
                    ts=ts,
                    kind=MessageKind.META,
                    meta=meta,
                    **pos,
                )
            elif etype == "compacted":
                rec = make_record(
                    seq=seq,
                    role="system",
                    author=AuthorKind.HARNESS_INJECTED,
                    text=str(payload.get("message") or ""),
                    ts=ts,
                    kind=MessageKind.META,
                    meta={**ctx, "compacted": True},
                    **pos,
                )
            elif etype == "response_item":
                privacy = item_privacy(obj, payload)
                decoded = decode_item(payload, include_private=privacy is not None)
                if decoded is None:
                    continue
                role, author, text, kind = decoded
                meta = {**ctx, "item_type": payload.get("type")}
                if kind is MessageKind.THINKING:
                    is_exp = vis.explicitly_hidden(obj) or vis.explicitly_hidden(payload)
                    is_reason = payload.get("type") == "reasoning" or privacy == vis.REASONING
                    meta["genuine_thinking"] = is_reason and privacy != vis.HIDDEN and not is_exp
                    if is_exp:
                        meta["hidden"] = True
                call_id = payload.get("call_id")
                if author is AuthorKind.TOOL_CALL:
                    meta.update(state.call_telemetry(payload))
                    if call_id:
                        if str(call_id) in calls or privacy is not None:
                            reused.add(str(call_id))  # a private call lends no claims
                        calls[str(call_id)] = {k: meta[k] for k in ("tool", "command", "path")
                                               if k in meta}
                elif author is AuthorKind.TOOL_RESULT:
                    if call_id and str(call_id) not in reused:  # unpaired/ambiguous: no claims
                        meta.update(calls.get(str(call_id), {}))
                    meta.update(state.output_telemetry(payload))
                if call_id:
                    meta["call_id"] = call_id
                peer = peer_thread(text) if author is AuthorKind.PEER_AGENT else None
                if peer:
                    meta["peer_thread_id"] = peer
                if privacy is not None and (
                    privacy == vis.HIDDEN or kind is not MessageKind.THINKING
                ):
                    author, kind, hidden = vis.privatize(author, privacy)
                    meta.update(hidden)
                    if privacy == vis.HIDDEN:
                        meta["genuine_thinking"] = False
                rec = make_record(
                    seq=seq, role=role, author=author, text=text, ts=ts, kind=kind, meta=meta, **pos
                )
                model = author in (AuthorKind.ASSISTANT, AuthorKind.TOOL_CALL) and bool(
                    text.strip())
            else:
                continue
            seq += 1
            yield from self._hold(pending, rec, model=model)
        yield from pending

    @staticmethod
    def _hold(pending: list[dict[str, Any]], rec: dict[str, Any], *, model: bool
              ) -> list[dict[str, Any]]:
        """The records ``rec`` releases (in order); ``pending`` keeps the rest."""
        if model:  # a newer turn: the held one can no longer receive usage
            out = pending[:]
            pending[:] = [rec]
            return out
        if not pending:
            return [rec]
        pending.append(rec)
        if len(pending) < PENDING_CAP:
            return []
        out = pending[:]
        pending.clear()
        return out

    def _read_history(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, path = self.files(snapshot)[0]
        seq = 0
        for line_no, start, end, raw, obj in iter_jsonl(path):
            if not isinstance(obj, dict) or f"history:{obj.get('session_id')}" != ref.native_id:
                continue
            text = str(obj.get("text") or "")
            yield make_record(
                seq=seq,
                locator=f"{rel}#L{line_no}",
                role="user",
                author=_user_author(text),
                text=text,
                ts=iso_ts(obj.get("ts")),
                raw=raw,
                byte_start=start,
                byte_end=end,
            )
            seq += 1

    def _read_history_thread(self, snapshot: Snapshot, ref: NativeChatRef
                             ) -> Iterator[dict[str, Any]]:
        key = (snapshot.snapshot_id, snapshot.path)
        if self._snap_cache is not None and self._snap_cache[0] == key:
            yield from history.thread_records(self._snap_cache[1], ref.native_id, _user_author)
            return
        conn = self.connect(snapshot)
        try:
            yield from history.thread_records(conn, ref.native_id, _user_author)
        finally:
            conn.close()

    def _read_thread(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        key = (snapshot.snapshot_id, snapshot.path)
        if self._snap_cache is not None and self._snap_cache[0] == key:
            record = state.thread_record(
                self._snap_cache[1], ref.native_id.removeprefix("thread:"), ref.locator
            )
            if record is not None:
                yield record
            return
        conn = self.connect(snapshot)
        try:
            record = state.thread_record(conn, ref.native_id.removeprefix("thread:"), ref.locator)
        finally:
            conn.close()
        if record is not None:
            yield record

    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """Typed edges: index ``wrapper``, subagent/attached ``derived_from``, rollout forks."""
        if self._is_sqlite(snapshot):
            if self._is_thread_history(snapshot):
                return []  # the state index links a thread to its session and its parent
            conn = self.connect(snapshot)
            try:
                return state.state_links(conn)
            finally:
                conn.close()
        if self._is_history(snapshot):
            return []
        edges: list[dict[str, Any]] = []
        for rel, path in self.files(snapshot):
            edges.extend(self._rollout_links(rel, path))
        return edges

    def member_links(self, snapshot: Snapshot, rel: str) -> list[dict[str, Any]]:
        """The fork edges of one rollout file (rollout directories are read by member)."""
        if self._is_sqlite(snapshot) or self._is_history(snapshot):
            return []
        path = self.frozen_path(snapshot, rel)
        return [] if path is None else self._rollout_links(rel, path)

    @staticmethod
    def _rollout_links(rel: str, path: Path) -> list[dict[str, Any]]:
        first = next((obj for *_pos, obj in iter_jsonl(path) if obj is not None), None)
        return list(state.rollout_links(_native_id_for(rel, first), rel, path))


__all__ = ["CodexAdapter", "decode_item", "item_privacy"]
