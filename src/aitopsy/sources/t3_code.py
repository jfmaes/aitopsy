"""T3 Code orchestration store (``~/.t3/userdata/statev2.sqlite`` / legacy ``state.sqlite``).

T3 Code wraps provider sessions (Claude Code, Codex, OpenCode, ...) in threads.
Schema generations are understood, richest first per thread:

* ``statev2-items``: ``orchestration_v2_projection_turn_items`` (messages, reasoning,
  command executions, tools, file changes, subagents; see :mod:`.t3_items`);
* ``statev2``: ``orchestration_v2_projection_messages`` (``payload_json`` /
  ``search_text``) with ``..._threads``, ``..._provider_sessions``,
  ``..._provider_session_bindings``, ``..._provider_threads`` and ``..._subagents``;
* ``statev2-events``: ``orchestration_v2_events`` carrying item payloads;
* ``projection-v1``: ``projection_thread_messages`` (``role``, ``text``) with
  ``projection_threads`` and ``projection_thread_sessions`` (``provider_session_id``);
* ``events-v1``: raw ``orchestration_events`` (``stream_id``, ``payload_json``), the
  last revision per message id wins (streamed updates are revisions, not turns).

:meth:`T3CodeAdapter.links` exposes typed ``wrapper`` edges (thread -> provider
session / provider thread id, so the wrapped native Claude Code/Codex conversation
counts once even when the mirrored text drifted) and ``derived_from`` edges (child
thread -> parent thread). The thread's worktree / project workspace root is carried
as trusted ``cwd`` metadata. A user message carrying the T3 peer-agent banner is
attributed to ``PEER_AGENT`` with ``peer_thread_id``.

A stored message (row, payload, nested message or event payload) that declares a true
hidden or thought flag, a private channel or a hidden visibility keeps its locator as a
``THINKING`` (assistant reasoning) or ``META`` record flagged ``hidden``; a hidden user
message is ``harness_injected``, never typed input. Message text holds only visible
content blocks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.snapshot.sqlite_backup import column_names, table_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources import t3_items as items
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    author_for_role,
    canonical,
    first_str,
    flatten_content,
    iso_ts,
    local_workspace_path,
    peer_thread,
)

V2_MESSAGES = "orchestration_v2_projection_messages"
V2_THREADS = "orchestration_v2_projection_threads"
V2_SESSIONS = "orchestration_v2_projection_provider_sessions"
V2_RUNS = "orchestration_v2_projection_runs"
V2_SUBAGENTS = "orchestration_v2_projection_subagents"
V2_BINDINGS = "orchestration_v2_projection_provider_session_bindings"
V2_PROVIDER_THREADS = "orchestration_v2_projection_provider_threads"
V2_TRANSFERS = "orchestration_v2_projection_context_transfers"
PROJECTS = "projection_projects"
V1_MESSAGES = "projection_thread_messages"
V1_THREADS = "projection_threads"
V1_SESSIONS = "projection_thread_sessions"
EVENTS = "orchestration_events"
_SESSION_KEYS = ("providerSessionId", "provider_session_id")


def _loads(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str) or not value:
        return {}
    try:
        return json.loads(value)
    except ValueError:
        return {}


def _walk_keys(obj: Any, keys: tuple[str, ...], depth: int = 0) -> Iterator[str]:
    """Yield string values stored under any of ``keys`` (bounded recursive search)."""
    if depth > 6:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in keys and isinstance(value, str) and value:
                yield value
            else:
                yield from _walk_keys(value, keys, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:500]:
            yield from _walk_keys(item, keys, depth + 1)


def _payload_text(payload: Any, fallback: Any = None, *, include_private: bool = False) -> str:
    """Visible text of a message payload, else ``fallback`` (the stored search text).

    A payload whose only content is private reasoning yields ``""``: the fallback, which
    may index that reasoning, is never used in its place.
    """
    private = False
    if isinstance(payload, dict):
        for key in ("text", "content", "parts", "blocks", "message"):
            if payload.get(key):
                value = payload[key]
                if isinstance(value, dict) and not ({"text", "content", "parts"} & set(value)):
                    continue
                text, _types = flatten_content(value, include_private=include_private)
                if text:
                    return text
                private = private or vis.holds_private(value)
    return "" if private else str(fallback or "")


def _row_privacy(*containers: Any) -> str | None:
    """Declared privacy of a stored row: its columns, payload and nested message."""
    if any(vis.explicitly_hidden(c) for c in containers if c is not None):
        return vis.HIDDEN
    return vis.strongest(*(vis.declared_privacy(c, type_keys=()) for c in containers))


class T3CodeAdapter(BaseAdapter):
    descriptor = SourceDescriptor(
        adapter_id="t3_code",
        display_name="T3 Code",
        surface="desktop",
        store_globs=("~/.t3/userdata/statev2.sqlite", "~/.t3/userdata/state.sqlite"),
        supported_schema_versions=(
            "statev2-items", "statev2", "statev2-events", "projection-v1", "events-v1"
        ),
    )

    def sqlite_schema(self, tables: set[str], conn: sqlite3.Connection) -> tuple[str | None, bool]:
        if items.TURN_ITEMS in tables:
            return "statev2-items", True
        if V2_MESSAGES in tables:
            return "statev2", True
        if items.V2_EVENTS in tables and "payload_json" in column_names(conn, items.V2_EVENTS):
            return "statev2-events", True
        if V1_MESSAGES in tables:
            return "projection-v1", True
        if EVENTS in tables and {"stream_id", "payload_json"} <= set(column_names(conn, EVENTS)):
            return "events-v1", True
        return None, False

    # -- manifest --------------------------------------------------------------------
    @staticmethod
    def _titles(conn: sqlite3.Connection, tables: set[str]) -> dict[str, str | None]:
        titles: dict[str, str | None] = {}
        for table in (V1_THREADS, V2_THREADS):
            if table in tables and "title" in column_names(conn, table):
                for row in conn.execute(f"SELECT thread_id, title FROM {table}"):
                    if row[1] or row[0] not in titles:
                        titles[str(row[0])] = row[1]
        return titles

    @staticmethod
    def _workspaces(
        conn: sqlite3.Connection, tables: set[str]
    ) -> dict[str, tuple[str, ...]]:
        """The first validated path identifies the project. Every path affects isolation."""
        aliases = ("workspace_root", "cwd", "workspace_path", "project_root", "workspace")
        roots: dict[str, list[str]] = {}
        if PROJECTS in tables:
            cols = set(column_names(conn, PROJECTS))
            selected = [c for c in aliases if c in cols]
            if selected and "project_id" in cols:
                sql = f"SELECT project_id, {', '.join(selected)} FROM {PROJECTS}"
                for row in conn.execute(sql):
                    roots.setdefault(str(row[0]), []).extend(
                        path for value in row[1:] if (path := local_workspace_path(value))
                    )
        paths: dict[str, dict[str, None]] = {}
        for table in (V2_THREADS, V1_THREADS):
            if table not in tables:
                continue
            cols = set(column_names(conn, table))
            fields = ("worktree_path", "project_id", *aliases)
            selected = ", ".join(c if c in cols else "NULL" for c in fields)
            for row in conn.execute(f"SELECT thread_id, {selected} FROM {table}"):
                ordered = paths.setdefault(str(row[0]), {})
                for value in (row[1], *roots.get(str(row[2]), ()), *row[3:]):
                    if path := local_workspace_path(value):
                        ordered[path] = None
        return {tid: tuple(ordered) for tid, ordered in paths.items() if ordered}

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        conn = self.connect(snapshot)
        try:
            tables = set(table_names(conn))
            threads = self._titles(conn, tables)
            workspaces = self._workspaces(conn, tables)
            for table in (items.TURN_ITEMS, V2_MESSAGES, V1_MESSAGES, items.V2_EVENTS):
                if table in tables:
                    for (tid,) in conn.execute(f"SELECT DISTINCT thread_id FROM {table}"):
                        if tid is not None:
                            threads.setdefault(str(tid), None)
            if EVENTS in tables and not ({V2_MESSAGES, V1_MESSAGES} & tables):
                for (sid,) in conn.execute(
                    f"SELECT DISTINCT stream_id FROM {EVENTS} WHERE event_type LIKE 'thread.%'"
                ):
                    threads.setdefault(str(sid), None)
        finally:
            conn.close()
        refs = [
            self.ref(snapshot, tid, f"thread/{tid}", title=title,
                     project_hint=workspaces[tid][0] if tid in workspaces else None)
            for tid, title in sorted(threads.items())
        ]
        return refs, []

    @staticmethod
    def _thread_models(
        conn: sqlite3.Connection, tables: set[str], thread_id: str
    ) -> tuple[str | None, dict[str, str]]:
        return T3CodeAdapter._all_thread_models(conn, tables, thread_id).get(
            thread_id, (None, {})
        )

    @staticmethod
    def _all_thread_models(
        conn: sqlite3.Connection, tables: set[str], thread_id: str | None = None,
    ) -> dict[str, tuple[str | None, dict[str, str]]]:
        """Resolve runs first, then fall back to the first session or thread model."""
        thread_models: dict[str, str] = {}
        run_models: dict[str, dict[str, str]] = {}
        where = " WHERE thread_id = ?" if thread_id is not None else ""
        params = (thread_id,) if thread_id is not None else ()
        for table in (V2_RUNS, V2_SESSIONS, V1_SESSIONS, V2_THREADS, V1_THREADS):
            if table not in tables:
                continue
            cols = set(column_names(conn, table))
            is_run = table == V2_RUNS
            if "thread_id" not in cols or (is_run and "run_id" not in cols):
                continue
            models = [c for c in ("executed_model", "model", "model_id") if c in cols]
            if not models:
                continue
            run = "run_id" if is_run else "NULL"
            sql = f"SELECT thread_id, {run}, {', '.join(models)} FROM {table}{where}"
            for row in conn.execute(sql, params):
                value = next((str(v).strip()[:120] for v in row[2:] if v), None)
                if value:
                    tid = str(row[0])
                    if is_run:
                        run_models.setdefault(tid, {})[str(row[1])] = value
                        thread_models[tid] = value
                    else:
                        thread_models.setdefault(tid, value)
        return {tid: (model, run_models.get(tid, {})) for tid, model in thread_models.items()}

    @staticmethod
    def _hash_value(h: Any, val: Any) -> None:
        if val is None:
            h.update(b"N")
        elif isinstance(val, int):
            b = str(val).encode("ascii")
            h.update(b"I" + str(len(b)).encode("ascii") + b":" + b)
        elif isinstance(val, float):
            b = repr(val).encode("ascii")
            h.update(b"F" + str(len(b)).encode("ascii") + b":" + b)
        elif isinstance(val, bytes):
            h.update(b"B" + str(len(val)).encode("ascii") + b":" + val)
        else:
            b = str(val).encode("utf-8", errors="surrogatepass")
            h.update(b"S" + str(len(b)).encode("ascii") + b":" + b)

    def sqlite_chat_fingerprints(self, snapshot: Snapshot) -> dict[str, str] | None:
        """Exact per-thread content digest computed in one SQL pass without JSON parsing."""
        key = (snapshot.snapshot_id, snapshot.path)
        cache = getattr(self, "_snap_cache", None)
        if cache is not None and cache[0] == key:
            conn, tables, workspaces, all_models = cache[1], cache[2], cache[3], cache[4]
            own_conn = False
        else:
            conn = self.connect(snapshot)
            own_conn = True
            try:
                tables = set(table_names(conn))
                workspaces = self._workspaces(conn, tables)
                all_models = self._all_thread_models(conn, tables)
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()
                raise
        try:
            titles = self._titles(conn, tables)
            used = (
                (items.TURN_ITEMS, "thread_id", b"T"),
                (items.ITEM_POSITIONS, "thread_id", b"P"),
                (V2_MESSAGES, "thread_id", b"M"),
                (items.V2_EVENTS, "thread_id", b"E"),
                (V1_MESSAGES, "thread_id", b"1"),
                (EVENTS, "stream_id", b"0"),
            )
            schema_h = hashlib.blake2b(digest_size=16)
            active_tables: list[tuple[str, str, bytes, list[str]]] = []
            for tbl, key_col, tag in used:
                if tbl not in tables:
                    continue
                cols = column_names(conn, tbl)
                if key_col not in cols or not items.has_rowid(conn, tbl):
                    return None
                self._hash_value(schema_h, tbl)
                for col in cols:
                    self._hash_value(schema_h, col)
                active_tables.append((tbl, key_col, tag, cols))
            schema_seed = schema_h.digest()
            hashers: dict[str, Any] = {}

            def _h_for(tid: str) -> Any:
                h = hashers.get(tid)
                if h is None:
                    h = hashlib.blake2b(digest_size=16)
                    h.update(schema_seed)
                    self._hash_value(h, titles.get(tid))
                    paths = workspaces.get(tid, ())
                    self._hash_value(h, len(paths))
                    for path in paths:
                        self._hash_value(h, path)
                    tmdl, rmdls = all_models.get(tid, (None, {}))
                    self._hash_value(h, tmdl)
                    for rid, mdl in sorted(rmdls.items()):
                        self._hash_value(h, rid)
                        self._hash_value(h, mdl)
                    hashers[tid] = h
                return h

            for tid in titles:
                _h_for(tid)
            for tbl, key_col, tag, cols in active_tables:
                idx = cols.index(key_col)
                col_sql = ", ".join('"' + c.replace('"', '""') + '"' for c in cols)
                sql = f'SELECT rowid, {col_sql} FROM "{tbl}" ORDER BY rowid'
                cur = conn.execute(sql)
                for row in cur:
                    raw_tid = row[idx + 1]
                    if raw_tid is None:
                        continue
                    h = _h_for(str(raw_tid))
                    h.update(tag)
                    for val in row:
                        self._hash_value(h, val)
            return {tid: h.hexdigest() for tid, h in hashers.items()}
        finally:
            if own_conn:
                conn.close()

    # -- opt-in snapshot session cache (zero leaked fds for standalone read_chat callers) --
    def open_snapshot_cache(self, snapshot: Snapshot) -> None:
        key = (snapshot.snapshot_id, snapshot.path)
        cache = getattr(self, "_snap_cache", None)
        if cache is not None and cache[0] == key:
            return
        self.close_snapshot_cache()
        conn = self.connect(snapshot)
        try:
            tables = set(table_names(conn))
            workspaces = self._workspaces(conn, tables)
            all_models = self._all_thread_models(conn, tables)
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
            raise
        self._snap_cache = (key, conn, tables, workspaces, all_models)

    def close_snapshot_cache(self) -> None:
        cache = getattr(self, "_snap_cache", None)
        if cache is not None:
            with contextlib.suppress(sqlite3.Error):
                cache[1].close()
            self._snap_cache = None

    # -- records ---------------------------------------------------------------------
    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        key = (snapshot.snapshot_id, snapshot.path)
        cache = getattr(self, "_snap_cache", None)
        all_models: dict[str, tuple[str | None, dict[str, str]]] | None = None
        if cache is not None and cache[0] == key:
            conn, tables, workspaces, all_models = cache[1], cache[2], cache[3], cache[4]
            own_conn = False
        else:
            conn = self.connect(snapshot)
            own_conn = True
            try:
                tables = set(table_names(conn))
                workspaces = self._workspaces(conn, tables)
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()
                raise
        try:
            paths = workspaces.get(ref.native_id, ())
            if all_models is not None:
                thread_mdl, run_mdls = all_models.get(ref.native_id, (None, {}))
            else:
                thread_mdl, run_mdls = self._thread_models(conn, tables, ref.native_id)
            rows: list[dict[str, Any]] = []
            if items.TURN_ITEMS in tables:
                rows = items.turn_item_rows(conn, tables, ref.native_id)
            if not rows and V2_MESSAGES in tables:
                rows = self._v2_rows(conn, ref.native_id)
            if not rows and items.V2_EVENTS in tables:
                rows = items.v2_event_rows(conn, ref.native_id)
            if not rows and V1_MESSAGES in tables:
                rows = self._v1_rows(conn, ref.native_id)
            if not rows and EVENTS in tables:
                rows = self._event_rows(conn, ref.native_id)
        finally:
            if own_conn:
                conn.close()
        for seq, row in enumerate(rows):
            text = row["text"]
            role = row["role"]
            meta = {"harness": "t3_code", **row["meta"]}
            if paths:
                meta["cwd"] = paths[0]
                if seq == 0 and len(paths) > 1:
                    meta["workspace_aliases"] = paths[1:]
            if "model" not in meta:
                rid = str(meta.get("run_id") or "")
                resolved_mdl = run_mdls.get(rid) or thread_mdl
                if resolved_mdl and role == "assistant":
                    meta["model"] = resolved_mdl
            if "author" in row:  # turn items carry transport-decided authorship
                author, kind = row["author"], row["kind"]
            else:
                author = author_for_role(role)
                peer = peer_thread(text) if role == "user" else None
                if peer:
                    author = AuthorKind.PEER_AGENT
                    meta["peer_thread_id"] = peer
                kind = MessageKind.META if author is AuthorKind.SYSTEM else MessageKind.TEXT
            if row.get("privacy") and (
                row["privacy"] == vis.HIDDEN or kind is not MessageKind.THINKING
            ):
                author, kind, hidden = vis.privatize(author, row["privacy"])
                meta.update(hidden)
                if row["privacy"] == vis.HIDDEN:
                    meta["genuine_thinking"] = False
            yield make_record(
                seq=seq,
                locator=row["locator"],
                role=role,
                author=author,
                text=text,
                ts=iso_ts(row["ts"]),
                raw=canonical(row["raw"]),
                kind=kind,
                meta=meta,
            )

    @staticmethod
    def _v2_rows(conn: sqlite3.Connection, thread_id: str) -> list[dict[str, Any]]:
        out = []
        tie = "rowid" if items.has_rowid(conn, V2_MESSAGES) else "message_id"
        for r in conn.execute(
            f"SELECT * FROM {V2_MESSAGES} WHERE thread_id = ? ORDER BY created_at, {tie}",
            (thread_id,),
        ):
            raw = {k: r[k] for k in r.keys()}  # noqa: SIM118
            payload = _loads(raw.get("payload_json"))
            nested = payload.get("message") if isinstance(payload, dict) else None
            privacy = _row_privacy(raw, payload, nested)
            rmeta: dict[str, Any] = {
                "message_id": raw["message_id"],
                "run_id": raw.get("run_id"),
                "schema": "statev2",
            }
            mdl = (
                first_str(raw, "executed_model", "model", "model_id")
                or first_str(payload, "executedModel", "model", "modelId")
                or first_str(nested, "executedModel", "model", "modelId")
            )
            if mdl:
                rmeta["model"] = mdl.strip()[:120]
            out.append(
                {
                    "locator": f"{V2_MESSAGES}/message_id={raw['message_id']}",
                    "role": str(raw.get("role") or payload.get("role") or ""),
                    "text": _payload_text(payload, raw.get("search_text"),
                                          include_private=privacy is not None),
                    "ts": raw.get("created_at"),
                    "raw": raw,
                    "meta": rmeta,
                    "privacy": privacy,
                }
            )
        return out

    @staticmethod
    def _v1_rows(conn: sqlite3.Connection, thread_id: str) -> list[dict[str, Any]]:
        out = []
        tie = "rowid" if items.has_rowid(conn, V1_MESSAGES) else "message_id"
        for r in conn.execute(
            f"SELECT * FROM {V1_MESSAGES} WHERE thread_id = ? ORDER BY created_at, {tie}",
            (thread_id,),
        ):
            raw = {k: r[k] for k in r.keys()}  # noqa: SIM118
            v1_meta: dict[str, Any] = {
                "message_id": raw["message_id"],
                "turn_id": raw.get("turn_id"),
                "schema": "projection-v1",
            }
            v1_mdl = first_str(raw, "executed_model", "model", "model_id")
            if v1_mdl:
                v1_meta["model"] = v1_mdl.strip()[:120]
            out.append(
                {
                    "locator": f"{V1_MESSAGES}/message_id={raw['message_id']}",
                    "role": str(raw.get("role") or ""),
                    "text": str(raw.get("text") or ""),
                    "ts": raw.get("created_at"),
                    "raw": raw,
                    "meta": v1_meta,
                    "privacy": _row_privacy(raw),
                }
            )
        return out

    @staticmethod
    def _event_rows(conn: sqlite3.Connection, thread_id: str) -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
            f"SELECT sequence, event_id, event_type, occurred_at, payload_json FROM {EVENTS} "
            "WHERE stream_id = ? ORDER BY sequence",
            (thread_id,),
        ):
            payload = _loads(r["payload_json"])
            if not isinstance(payload, dict):
                continue
            message = (
                payload.get("message") if isinstance(payload.get("message"), dict) else payload
            )
            role = message.get("role")
            privacy = _row_privacy(payload, message if message is not payload else None)
            text = _payload_text(message, include_private=privacy is not None)
            if not role or not text:
                continue
            key = str(message.get("messageId") or message.get("message_id") or r["event_id"])
            latest[key] = {
                "locator": f"{EVENTS}/sequence={r['sequence']}",
                "role": str(role),
                "text": text,
                "ts": message.get("createdAt") or r["occurred_at"],
                "raw": {"event_id": r["event_id"], "payload": payload},
                "meta": {
                    "message_id": key,
                    "event_type": r["event_type"],
                    "schema": "events-v1",
                    "sequence": r["sequence"],
                },
                "privacy": privacy,
            }
        return sorted(latest.values(), key=lambda row: row["meta"]["sequence"])

    # -- orchestration links ---------------------------------------------------------
    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """Typed ``wrapper`` (thread -> provider session/thread) and ``derived_from`` edges."""
        edges: dict[tuple[str, str, str], dict[str, Any]] = {}

        def add(src: Any, dst: Any, kind: str, evidence: dict[str, Any]) -> None:
            src, dst = str(src or ""), str(dst or "")
            if src and dst and src != dst:
                edges.setdefault(
                    (src, dst, kind),
                    {"src_native_id": src, "dst_native_id": dst, "kind": kind,
                     "evidence": evidence},
                )

        conn = self.connect(snapshot)
        try:
            tables = set(table_names(conn))
            for table in (V1_SESSIONS, V2_SESSIONS, V2_BINDINGS, V2_PROVIDER_THREADS):
                if table not in tables:
                    continue
                cols = set(column_names(conn, table))
                prov = next((c for c in ("provider_name", "provider") if c in cols), None)
                for col in ("provider_session_id", "provider_thread_id"):
                    if col not in cols:
                        continue
                    sql = f"SELECT thread_id, {col}{', ' + prov if prov else ''} FROM {table}"
                    for r in conn.execute(sql):
                        add(r[0], r[1], "wrapper",
                            {"table": table, "column": col, "provider": r[2] if prov else None})
            if V2_SUBAGENTS in tables:
                for r in conn.execute(f"SELECT thread_id, child_thread_id FROM {V2_SUBAGENTS}"):
                    add(r[1], r[0], "derived_from", {"table": V2_SUBAGENTS})
            if V2_TRANSFERS in tables:
                for r in conn.execute(
                    f"SELECT source_thread_id, target_thread_id FROM {V2_TRANSFERS}"
                ):
                    add(r[1], r[0], "derived_from", {"table": V2_TRANSFERS})
            for table, stream in ((items.TURN_ITEMS, "thread_id"), (items.V2_EVENTS, "thread_id"),
                                  (EVENTS, "stream_id")):
                if table not in tables:
                    continue
                order = "sequence"
                if table == items.TURN_ITEMS:
                    order = "rowid" if items.has_rowid(conn, table) else "turn_item_id"
                sql = (
                    f"SELECT {stream}, {order}, payload_json FROM {table} "
                    "WHERE instr(CAST(payload_json AS TEXT), 'childThreadId') > 0 "
                    "OR instr(CAST(payload_json AS TEXT), 'child_thread_id') > 0 "
                    "OR instr(CAST(payload_json AS TEXT), 'providerSessionId') > 0 "
                    "OR instr(CAST(payload_json AS TEXT), 'provider_session_id') > 0"
                )
                for r in conn.execute(sql):
                    payload = items.loads(r[2])
                    for child in items.iter_child_threads(payload):
                        add(child, r[0], "derived_from", {"table": table, order: r[1]})
                    for session in _walk_keys(payload, _SESSION_KEYS):
                        add(r[0], session, "wrapper", {"table": table, order: r[1]})
        finally:
            conn.close()
        return sorted(
            edges.values(), key=lambda e: (e["kind"], e["src_native_id"], e["dst_native_id"])
        )


__all__ = ["T3CodeAdapter"]
