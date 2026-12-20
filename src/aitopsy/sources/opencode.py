"""OpenCode session stores: the JSON ``storage/`` tree and the ``opencode.db`` SQLite store.

JSON layout (relative to ``storage/``)::

    session/<projectID>/<sessionID>.json
    message/<sessionID>/<messageID>.json
    part/<messageID>/<partID>.json

SQLite layout: legacy ``session(id, parent_id, title, directory, ...)``,
``message(id, session_id, time_created, data)`` and
``part(id, message_id, session_id, time_created, data)`` where ``data`` is JSON, plus
the v2 ``session_v2``/``session_message``/``session_part`` tables decoded by
:mod:`aitopsy.sources.opencode_v2`. Both generations are enumerated and overlapping
native session ids are listed once (v2 rows win).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import NativeChatRef, Snapshot, SnapshotMethod, SourceDescriptor
from aitopsy.snapshot import frozen_listing
from aitopsy.snapshot.sqlite_backup import column_names, table_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources import opencode_v2 as v2
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    author_for_role,
    canonical,
    first_str,
    flatten_content,
    holds_private_payload,
    iso_ts,
    load_json,
    reasoning_content,
    tool_meta,
    usage_tokens,
    visible_tool_output,
)

_SKIP_PART_TYPES = frozenset({"step-start", "step-finish", "snapshot", "patch", "agent"})


def _created(obj: dict[str, Any]) -> Any:
    time = obj.get("time")
    if isinstance(time, dict):
        return time.get("created", time.get("start"))
    return obj.get("time_created")


def _loads(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def part_records(
    part: dict[str, Any],
    *,
    role: str | None,
    locator: str,
    seq: int,
    meta: dict[str, Any],
    raw: bytes | None = None,
    msg_privacy: str | None = None,
    msg_explicitly_hidden: bool = False,
) -> list[dict[str, Any]]:
    """Translate one OpenCode message part into zero or more records."""
    ptype = str(part.get("type") or "text")
    ptype_lbl = vis.label(ptype)
    is_thought_part = ptype == "reasoning" or ptype_lbl in vis.THOUGHT_LABELS
    ts = iso_ts(_created(part))
    base_meta = {**meta, "part_id": part.get("id"), "part_type": ptype}
    if ptype in _SKIP_PART_TYPES:
        return []
    pcontent = part.get("content")
    is_exp = (
        msg_explicitly_hidden
        or bool(base_meta.get("hidden"))
        or msg_privacy == vis.HIDDEN
        or vis.explicitly_hidden(part)
        or (isinstance(pcontent, dict) and vis.explicitly_hidden(pcontent))
    )
    privacy = (
        vis.HIDDEN
        if is_exp
        else vis.strongest(msg_privacy, vis.declared_privacy(part))
    )
    if ptype == "tool":
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        args = state.get("input", {})
        state_exp_hid = (
            is_exp
            or vis.explicitly_hidden(state)
            or (isinstance(args, dict) and vis.explicitly_hidden(args))
        )
        tool_priv = (
            vis.HIDDEN
            if state_exp_hid
            else vis.strongest(
                privacy,
                vis.declared_privacy(state, type_keys=()),
                vis.declared_privacy(args, type_keys=()) if isinstance(args, dict) else None,
            )
        )
        call_text = (
            ""
            if state_exp_hid
            else f"{part.get('tool', 'tool')}({json.dumps(args, sort_keys=True, default=str)})"
        )
        extra = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
        if not state_exp_hid:
            base_meta.update(tool_meta(
                tool=part.get("tool"), command=first_str(args, "command", "cmd"),
                path=first_str(args, "filePath", "path"), exit_code=extra.get("exit"),
            ))
        c_auth, c_kind = AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
        if tool_priv is not None:
            c_auth, c_kind, hid = vis.privatize(c_auth, tool_priv)
            base_meta = {**base_meta, **hid}
        out = [
            make_record(seq=seq, locator=f"{locator}#/state/input", role=role,
                        author=c_auth, text=call_text, ts=ts,
                        kind=c_kind, meta=base_meta)
        ]
        output = state.get("output", state.get("error"))
        if output is not None:
            out_hid = (
                state_exp_hid
                or (
                    isinstance(output, dict)
                    and (vis.declared_hidden(output, type_keys=()) or vis.explicitly_hidden(output))
                )
            )
            text = "" if out_hid else visible_tool_output(output)
            if not text and holds_private_payload(output):
                out_hid = True
            r_auth, r_kind = AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO
            rmeta = {**base_meta, "status": state.get("status")}
            if tool_priv is not None or out_hid:
                r_auth, r_kind, rhid = vis.privatize(r_auth, tool_priv or vis.HIDDEN)
                rmeta.update(rhid)
            out.append(make_record(seq=seq + 1, locator=f"{locator}#/state/output", role="tool",
                                   author=r_auth, text=text, ts=ts,
                                   kind=r_kind, meta=rmeta))
        return out
    if ptype == "file":
        name = part.get("filename") or part.get("url") or "file"
        f_auth, f_kind = author_for_role(role), MessageKind.ATTACHMENT
        if privacy is not None:
            f_auth, f_kind, hid = vis.privatize(f_auth, privacy)
            base_meta.update(hid)
        return [make_record(seq=seq, locator=locator, role=role, author=f_auth,
                            text=f"[file: {name}]", ts=ts, raw=raw,
                            kind=f_kind, meta=base_meta)]
    text = part.get("text")
    if vis.is_redacted(part):
        text = ""
    elif not isinstance(text, str):
        if is_thought_part and not is_exp:
            text = reasoning_content(pcontent)
        else:
            text = flatten_content(
                pcontent, include_private=(is_thought_part or privacy is not None)
            )[0]
    author = author_for_role(role)
    kind = MessageKind.TEXT
    if is_thought_part:
        kind = MessageKind.THINKING
        base_meta["genuine_thinking"] = (
            not bool(part.get("synthetic")) and privacy != vis.HIDDEN and not is_exp
        )
        if is_exp:
            author, kind, hid = vis.privatize(author, vis.HIDDEN)
            base_meta.update(hid)
            base_meta["genuine_thinking"] = False
    elif part.get("synthetic"):
        author = AuthorKind.HARNESS_INJECTED
    if privacy is not None and kind is not MessageKind.THINKING:
        author, kind, hid = vis.privatize(author, privacy)
        base_meta.update(hid)
        base_meta["genuine_thinking"] = False
    return [make_record(seq=seq, locator=locator, role=role, author=author, text=text, ts=ts,
                        raw=raw, kind=kind, meta=base_meta)]


class OpenCodeAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="opencode",
        display_name="OpenCode",
        surface="cli",
        store_globs=("~/.local/share/opencode/storage", "~/.local/share/opencode/opencode.db"),
        supported_schema_versions=("json-v1", "sqlite-v1"),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = (
        "session/*/*.json",
        "message/*/*.json",
        "part/*/*.json",
    )

    def sqlite_schema(self, tables: set[str], conn: sqlite3.Connection) -> tuple[str | None, bool]:
        if tables >= v2.V2_TABLES:
            return "sqlite-v2", True
        if tables >= v2.LEGACY_TABLES:
            return "sqlite-v1", True
        return None, False

    # -- JSON storage ------------------------------------------------------------------
    @staticmethod
    def _index(snapshot: Snapshot, files: list[tuple[str, Path]]) -> dict[str, dict[str, Path]]:
        index: dict[str, dict[str, Path]] = {"session": {}, "message": {}, "part": {}}
        for rel, path in files:
            parts = rel.split("/")
            if len(parts) >= 3 and parts[-3] in index:
                index[parts[-3]][rel] = path
        return index

    def _json_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        index = self._index(snapshot, self.files(snapshot))
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        seen: set[str] = set()
        for rel, path in sorted(index["session"].items()):
            try:
                data = load_json(path)
            except (OSError, ValueError) as exc:
                unreadable.append(f"{rel}: {exc}")
                continue
            if not isinstance(data, dict):
                unreadable.append(f"{rel}: not a session object")
                continue
            sid = str(data.get("id") or Path(rel).stem)
            seen.add(sid)
            refs.append(self.ref(snapshot, sid, rel, data.get("title"),
                                 data.get("directory") or data.get("projectID")))
        for rel in sorted(index["message"]):
            sid = rel.split("/")[-2]
            if sid not in seen:
                seen.add(sid)
                refs.append(self.ref(snapshot, sid, f"message/{sid}"))
        return refs, unreadable

    def _grouped(self, snapshot: Snapshot) -> tuple[
        dict[str, Path], dict[str, list[tuple[str, Path]]], dict[str, list[tuple[str, Path]]]
    ]:
        """Session files plus message/part files grouped by owner id, in listing order.

        Built once per frozen member listing, so reading every session is linear in the
        store instead of rescanning every message and part file for each one.
        """
        listing = None if self._listing_overridden() else frozen_listing(snapshot)
        cached = self.__dict__.get("_grouped_listing")
        if listing is not None and cached is not None and cached[0] is listing:
            return cached[1]
        index = self._index(snapshot, self.files(snapshot))
        owners: tuple[dict[str, list[tuple[str, Path]]], ...] = ({}, {})
        for kind, grouped in zip(("message", "part"), owners, strict=True):
            for rel, path in index[kind].items():
                grouped.setdefault(rel.split("/")[-2], []).append((rel, path))
        result = (index["session"], owners[0], owners[1])
        if listing is not None:
            self.__dict__["_grouped_listing"] = (listing, result)
        return result

    def _json_read(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        sessions, by_session, by_message = self._grouped(snapshot)
        parent = cwd = None
        session_path = sessions.get(ref.locator)
        if session_path is not None:
            try:
                data = load_json(session_path)
                if isinstance(data, dict):
                    parent = data.get("parentID") or data.get("parent_id")
                    cwd = first_str(data, "directory")
            except (OSError, ValueError):
                parent = None
        messages: list[tuple[Any, str, str, dict[str, Any]]] = []
        for rel, path in by_session.get(ref.native_id, ()):
            try:
                msg = load_json(path)
            except (OSError, ValueError):
                continue
            if isinstance(msg, dict):
                mid = str(msg.get("id") or Path(rel).stem)
                messages.append((_created(msg) or 0, mid, rel, msg))
        seq = 0
        ordered = sorted(messages, key=lambda m: (
            m[0] if isinstance(m[0], int | float) else 0, str(m[0]), m[1]))
        for _ts, mid, _rel, msg in ordered:
            role = msg.get("role")
            meta = {"message_id": mid, "parent_session_id": parent, "harness": "opencode"}
            if cwd:
                meta["cwd"] = cwd
            if first_str(msg, "modelID"):
                meta["model"] = msg["modelID"]
            if first_str(msg, "providerID"):
                meta["provider"] = msg["providerID"]
            parts: list[tuple[str, str, dict[str, Any], bytes]] = []
            for prel, ppath in by_message.get(mid, ()):
                try:
                    raw = ppath.read_bytes()
                    part = json.loads(raw)
                except (OSError, ValueError):
                    continue
                if isinstance(part, dict):
                    parts.append((str(part.get("id") or Path(prel).stem), prel, part, raw))
            tok = usage_tokens(msg.get("tokens")) if role == "assistant" else {}
            msg_exp_hid = vis.explicitly_hidden(msg)
            msg_priv = vis.HIDDEN if msg_exp_hid else vis.declared_privacy(msg, type_keys=())
            emitted = 0
            for _pid, prel, part, raw in sorted(parts, key=lambda p: p[0]):
                for rec in part_records(part, role=role, locator=prel, seq=seq, meta=meta,
                                        raw=raw, msg_privacy=msg_priv,
                                        msg_explicitly_hidden=msg_exp_hid):
                    if emitted == 0 and tok and str(rec.get("text") or "").strip():
                        rec["meta"] = {**rec["meta"], **tok}
                        emitted += 1
                    rec["seq"] = seq
                    seq += 1
                    yield rec

    # -- SQLite ------------------------------------------------------------------------
    def _sqlite_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: dict[str, NativeChatRef] = {}
        conn = self.connect(snapshot)
        try:
            tables = set(table_names(conn))
            for table in ("session_v2", "session"):  # v2 first: it wins on overlap
                if table not in tables:
                    continue
                for r in v2.session_rows(conn, table):
                    sid = str(r["id"])
                    refs.setdefault(sid, self.ref(snapshot, sid, f"{table}/{sid}", r["title"],
                                                  r["directory"]))
        finally:
            conn.close()
        return [refs[k] for k in sorted(refs)], []

    def open_snapshot_cache(self, snapshot: Snapshot) -> None:
        if not self._is_sqlite(snapshot):
            return
        key = (snapshot.snapshot_id, snapshot.path)
        cache = getattr(self, "_snap_cache", None)
        if cache is not None and cache[0] == key:
            return
        self.close_snapshot_cache()
        conn = self.connect(snapshot)
        try:
            tables = set(table_names(conn))
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
            raise
        self._snap_cache = (key, conn, tables)

    def close_snapshot_cache(self) -> None:
        cache = getattr(self, "_snap_cache", None)
        if cache is not None:
            with contextlib.suppress(sqlite3.Error):
                cache[1].close()
            self._snap_cache = None

    def _sqlite_read(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        key = (snapshot.snapshot_id, snapshot.path)
        cache = getattr(self, "_snap_cache", None)
        if cache is not None and cache[0] == key:
            conn, tables = cache[1], cache[2]
            own_conn = False
        else:
            conn = self.connect(snapshot)
            own_conn = True
            try:
                tables = set(table_names(conn))
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()
                raise
        try:
            session = v2.session_info(conn, tables, ref.native_id)
            if v2.has_v2_messages(conn, tables, ref.native_id):
                yield from v2.v2_records(conn, ref.native_id, session)
                return
            if not tables >= v2.LEGACY_TABLES:
                return
            parent = session.get("parent_id")
            mcols = set(column_names(conn, "message"))
            order = "time_created, id" if "time_created" in mcols else "id"
            messages = conn.execute(
                f"SELECT id, data FROM message WHERE session_id = ? ORDER BY {order}",
                (ref.native_id,),
            ).fetchall()
            pcols = set(column_names(conn, "part"))
            porder = "time_created, id" if "time_created" in pcols else "id"
            seq = 0
            for msg_row in messages:
                msg = _loads(msg_row["data"])
                msg = msg if isinstance(msg, dict) else {}
                role = msg.get("role")
                meta = {"message_id": msg_row["id"], "parent_session_id": parent,
                        "harness": "opencode"}
                if session.get("directory"):
                    meta["cwd"] = session["directory"]
                model = v2.model_name(msg.get("modelID")) or v2.model_name(session.get("model"))
                if model:
                    meta["model"] = model
                if first_str(msg, "providerID"):
                    meta["provider"] = msg["providerID"]
                parts = conn.execute(
                    f"SELECT id, data FROM part WHERE message_id = ? ORDER BY {porder}",
                    (msg_row["id"],),
                ).fetchall()
                tok = usage_tokens(msg.get("tokens")) if role == "assistant" else {}
                msg_exp_hid = vis.explicitly_hidden(msg)
                msg_priv = vis.HIDDEN if msg_exp_hid else vis.declared_privacy(msg, type_keys=())
                emitted = 0
                for part_row in parts:
                    raw_value = part_row["data"]
                    part = _loads(raw_value)
                    if not isinstance(part, dict):
                        continue
                    raw = raw_value if isinstance(raw_value, bytes) else canonical(part)
                    for rec in part_records(part, role=role, locator=f"part/{part_row['id']}",
                                            seq=seq, meta=meta, raw=raw, msg_privacy=msg_priv,
                                            msg_explicitly_hidden=msg_exp_hid):
                        if emitted == 0 and tok and str(rec.get("text") or "").strip():
                            rec["meta"] = {**rec["meta"], **tok}
                            emitted += 1
                        rec["seq"] = seq
                        seq += 1
                        yield rec
        finally:
            if own_conn:
                conn.close()

    # -- ABI hooks ---------------------------------------------------------------------
    @staticmethod
    def _is_sqlite(snapshot: Snapshot) -> bool:
        return snapshot.method in (SnapshotMethod.SQLITE_BACKUP, SnapshotMethod.IMMUTABLE_READ)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        if self._is_sqlite(snapshot):
            return self._sqlite_chats(snapshot)
        return self._json_chats(snapshot)

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        if self._is_sqlite(snapshot):
            yield from self._sqlite_read(snapshot, ref)
        else:
            yield from self._json_read(snapshot, ref)

    def links(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """``derived_from`` (subagent -> parent) and ``fork`` edges between sessions."""
        if self._is_sqlite(snapshot):
            conn = self.connect(snapshot)
            try:
                return v2.session_links(conn, set(table_names(conn)))
            finally:
                conn.close()
        edges = []
        for rel, path in sorted(self._index(snapshot, self.files(snapshot))["session"].items()):
            try:
                data = load_json(path)
            except (OSError, ValueError):
                continue
            parent = first_str(data, "parentID", "parent_id")
            fork = first_str(
                data, "forkSessionID", "fork_session_id", "forkedFromID", "forked_from_id"
            )
            sid = str(data.get("id") or Path(rel).stem) if isinstance(data, dict) else ""
            if parent and sid and parent != sid:
                edges.append({"src_native_id": sid, "dst_native_id": parent,
                              "kind": "derived_from", "evidence": {"file": rel}})
            if fork and sid and fork != sid:
                edges.append({"src_native_id": sid, "dst_native_id": fork,
                              "kind": "fork", "evidence": {"file": rel}})
        return edges


__all__ = ["OpenCodeAdapter", "part_records"]
