"""OpenCode ``opencode.db`` v2 tables (``session_v2`` / ``session_message`` / ``session_part``).

Newer OpenCode builds write sessions into ``session_v2`` (``parent_id``,
``fork_session_id``, ``directory``, ``model``), messages into ``session_message``
(``type`` user/assistant/synthetic/system/idle/model-switched, ``seq``, JSON
``data``) and parts into ``session_part`` (``message_id``, ``ordinal``, ``type``
text/reasoning/tool, JSON ``data``). Legacy ``session``/``message``/``part`` tables can
coexist in the same database, sometimes for the *same* session id; the adapter lists
each native id once and decodes the v2 rows when present.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.snapshot.sqlite_backup import column_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import make_record
from aitopsy.sources._util import (
    canonical,
    first_str,
    flatten_content,
    holds_private_payload,
    iso_ts,
    reasoning_content,
    tool_meta,
    usage_tokens,
    visible_tool_output,
)

V2_TABLES = frozenset({"session_v2", "session_message", "session_part"})
LEGACY_TABLES = frozenset({"session", "message", "part"})
_SKIP_MESSAGE_TYPES = frozenset({"idle", "model-switched"})
_FALLBACK_ROLE = ("system", AuthorKind.SYSTEM, MessageKind.META)
_MESSAGE_ROLE = {
    "user": ("user", AuthorKind.HUMAN_TYPED, MessageKind.TEXT),
    "assistant": ("assistant", AuthorKind.ASSISTANT, MessageKind.TEXT),
    "synthetic": ("user", AuthorKind.HARNESS_INJECTED, MessageKind.META),
    "system": ("system", AuthorKind.SYSTEM, MessageKind.META),
}


def loads(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def model_name(value: Any) -> str | None:
    """``model`` columns hold either a plain id or a JSON ``{providerID, id}`` object."""
    parsed = loads(value) if isinstance(value, str | bytes) else value
    if isinstance(parsed, dict):
        model = first_str(parsed, "id", "modelID", "name")
        provider = first_str(parsed, "providerID", "provider")
        return f"{provider}/{model}" if provider and model else model
    return value if isinstance(value, str) and value else None


def session_rows(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    """``id``/``title``/``directory``/``parent_id``/``fork_session_id``/``model`` per session."""
    cols = set(column_names(conn, table))
    wanted = ("title", "directory", "parent_id", "fork_session_id", "model")
    select = ", ".join(c if c in cols else f"NULL AS {c}" for c in wanted)
    rows = conn.execute(f"SELECT id, {select} FROM {table} ORDER BY id").fetchall()
    return [{k: r[k] for k in ("id", *wanted)} for r in rows]


def session_info(conn: sqlite3.Connection, tables: set[str], sid: str) -> dict[str, Any]:
    """Session metadata from ``session_v2`` (preferred) or the legacy ``session`` table."""
    wanted = ("title", "directory", "parent_id", "fork_session_id", "model")
    for table in ("session_v2", "session"):
        if table not in tables:
            continue
        cols = set(column_names(conn, table))
        select = ", ".join(c if c in cols else f"NULL AS {c}" for c in wanted)
        row = conn.execute(
            f"SELECT id, {select} FROM {table} WHERE id = ? LIMIT 1", (sid,)
        ).fetchone()
        if row is not None:
            return {k: row[k] for k in ("id", *wanted)}
    return {}


def has_v2_messages(conn: sqlite3.Connection, tables: set[str], sid: str) -> bool:
    if not tables >= V2_TABLES:
        return False
    row = conn.execute("SELECT 1 FROM session_message WHERE session_id = ? LIMIT 1", (sid,))
    return row.fetchone() is not None


def _tool_records(
    part: dict[str, Any],
    *,
    locator: str,
    seq: int,
    ts: str | None,
    meta: dict[str, Any],
    part_privacy: str | None = None,
    part_exp_hidden: bool = False,
) -> list[dict[str, Any]]:
    state = part.get("state") if isinstance(part.get("state"), dict) else {}
    args = state.get("input", {})
    name = first_str(part, "name", "tool") or "tool"
    status = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
    state_exp_hid = (
        part_exp_hidden
        or vis.explicitly_hidden(state)
        or (isinstance(args, dict) and vis.explicitly_hidden(args))
    )
    tool_priv = (
        vis.HIDDEN
        if state_exp_hid
        else vis.strongest(
            part_privacy,
            vis.declared_privacy(state, type_keys=()),
            vis.declared_privacy(args, type_keys=()) if isinstance(args, dict) else None,
        )
    )
    telemetry = (
        {}
        if state_exp_hid
        else tool_meta(
            tool=name,
            command=first_str(args, "command", "cmd"),
            path=first_str(args, "filePath", "path", "file"),
            approval=first_str(state, "approval", "permission"),
            exit_code=status.get("exit", status.get("exitCode")),
        )
    )
    body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
    c_auth, c_kind = AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
    c_meta = {**meta, **telemetry}
    if tool_priv is not None:
        c_auth, c_kind, chid = vis.privatize(c_auth, tool_priv)
        c_meta.update(chid)
    out = [
        make_record(
            seq=seq,
            locator=f"{locator}#/state/input",
            role="assistant",
            author=c_auth,
            text="" if state_exp_hid else f"{name}({body})",
            ts=ts,
            kind=c_kind,
            meta=c_meta,
        )
    ]
    output = state.get("content", state.get("output", state.get("error")))
    if output not in (None, "", []):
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
        rmeta = {**meta, **telemetry, "status": state.get("status")}
        if tool_priv is not None or out_hid:
            r_auth, r_kind, rhid = vis.privatize(r_auth, tool_priv or vis.HIDDEN)
            rmeta.update(rhid)
        out.append(
            make_record(seq=seq + 1, locator=f"{locator}#/state/output", role="tool",
                        author=r_auth, text=text,
                        ts=ts, kind=r_kind,
                        meta=rmeta)
        )
    return out


def part_records(
    part: dict[str, Any], *, role: str, author: AuthorKind, locator: str, seq: int,
    ts: str | None, meta: dict[str, Any], raw: bytes, msg_privacy: str | None = None,
    msg_explicitly_hidden: bool = False,
) -> list[dict[str, Any]]:
    ptype = str(part.get("type") or "text")
    ptype_lbl = vis.label(ptype)
    is_thought_part = ptype == "reasoning" or ptype_lbl in vis.THOUGHT_LABELS
    meta = {**meta, "part_type": ptype}
    pcontent = part.get("content")
    is_exp = (
        msg_explicitly_hidden
        or bool(meta.get("hidden"))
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
        return _tool_records(
            part,
            locator=locator,
            seq=seq,
            ts=ts,
            meta=meta,
            part_privacy=privacy,
            part_exp_hidden=is_exp,
        )
    if ptype in ("step-start", "step-finish", "snapshot", "patch"):
        return []
    text = part.get("text")
    if vis.is_redacted(part):
        text = ""
    elif not isinstance(text, str):  # a reasoning part keeps its own (private) blocks
        if is_thought_part and not is_exp:
            text = reasoning_content(pcontent)
        else:
            text = flatten_content(
                pcontent, include_private=(is_thought_part or privacy is not None)
            )[0]
    kind = MessageKind.THINKING if is_thought_part else MessageKind.TEXT
    if is_thought_part:
        is_gen = privacy != vis.HIDDEN and not is_exp
        if is_exp:
            author, kind, hid = vis.privatize(author, vis.HIDDEN)
            meta = {**meta, **hid, "genuine_thinking": False}
        else:
            meta = {**meta, "genuine_thinking": is_gen, **({} if is_gen else {"hidden": True})}
    elif privacy is not None:
        author, kind, hid = vis.privatize(author, privacy)
        meta = {**meta, **hid, "genuine_thinking": False}
    return [make_record(seq=seq, locator=locator, role=role, author=author, text=text, ts=ts,
                        raw=raw, kind=kind, meta=meta)]


def v2_records(
    conn: sqlite3.Connection, sid: str, session: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """Decode one v2 session; parts win over a message's inline ``content``/``text``."""
    base: dict[str, Any] = {"harness": "opencode", "schema": "sqlite-v2"}
    if session.get("directory"):
        base["cwd"] = session["directory"]
    if session.get("parent_id"):
        base["parent_session_id"] = session["parent_id"]
    model = model_name(session.get("model"))
    seq = 0
    messages = conn.execute(
        "SELECT id, type, seq, time_created, data FROM session_message WHERE session_id = ? "
        "ORDER BY seq, time_created, id",
        (sid,),
    ).fetchall()
    for msg in messages:
        mtype = str(msg["type"] or "")
        data = loads(msg["data"])
        data = data if isinstance(data, dict) else {}
        if mtype == "model-switched":
            model = model_name(data.get("model")) or model
        if mtype in _SKIP_MESSAGE_TYPES:
            continue
        role, author, kind = _MESSAGE_ROLE.get(mtype, _FALLBACK_ROLE)
        model = model_name(data.get("model")) or model
        meta = {**base, "message_id": msg["id"], "message_type": mtype}
        if model:
            meta["model"] = model
        ts = iso_ts((data.get("time") or {}).get("created") if isinstance(data.get("time"), dict)
                    else msg["time_created"]) or iso_ts(msg["time_created"])
        parts = conn.execute(
            "SELECT ordinal, type, call_id, data FROM session_part WHERE message_id = ? "
            "ORDER BY ordinal",
            (msg["id"],),
        ).fetchall()
        tok = usage_tokens(data.get("tokens")) if role == "assistant" else {}
        msg_exp_hid = vis.explicitly_hidden(data)
        msg_priv = vis.HIDDEN if msg_exp_hid else vis.declared_privacy(data, type_keys=())
        if parts:
            emitted = 0
            for prow in parts:
                part = loads(prow["data"])
                if not isinstance(part, dict):
                    continue
                part.setdefault("type", prow["type"])
                raw = prow["data"] if isinstance(prow["data"], bytes) else canonical(part)
                pmeta = {**meta, "call_id": prow["call_id"]} if prow["call_id"] else meta
                for rec in part_records(
                    part,
                    role=role,
                    author=author,
                    seq=seq,
                    ts=ts,
                    raw=raw,
                    locator=f"session_part/{msg['id']}/{prow['ordinal']}",
                    meta=pmeta,
                    msg_privacy=msg_priv,
                    msg_explicitly_hidden=msg_exp_hid,
                ):
                    if emitted == 0 and tok and str(rec.get("text") or "").strip():
                        rec["meta"] = {**rec["meta"], **tok}
                        emitted += 1
                    rec["seq"] = seq
                    seq += 1
                    yield rec
            continue
        text = data.get("text")
        if not isinstance(text, str):
            text = flatten_content(data.get("content"), include_private=msg_priv is not None)[0]
        rmeta = {**meta, **tok} if tok else dict(meta)
        if msg_priv is not None:
            author, kind, hid = vis.privatize(author, msg_priv)
            rmeta.update(hid)
            rmeta["genuine_thinking"] = False
        yield make_record(seq=seq, locator=f"session_message/{msg['id']}", role=role,
                          author=author, text=text, ts=ts, raw=canonical(data), kind=kind,
                          meta=rmeta)
        seq += 1


def session_links(conn: sqlite3.Connection, tables: set[str]) -> list[dict[str, Any]]:
    """``derived_from`` (child -> parent session) and ``fork`` (fork -> source) edges."""
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for table in ("session_v2", "session"):
        if table not in tables:
            continue
        for row in session_rows(conn, table):
            sid = str(row["id"])
            for column, kind in (("parent_id", "derived_from"), ("fork_session_id", "fork")):
                dst = row.get(column)
                if dst and str(dst) != sid:
                    edges.setdefault((sid, str(dst), kind), {
                        "src_native_id": sid, "dst_native_id": str(dst), "kind": kind,
                        "evidence": {"table": table, "column": column},
                    })
    return sorted(edges.values(), key=lambda e: (e["kind"], e["src_native_id"], e["dst_native_id"]))


__all__ = [
    "LEGACY_TABLES",
    "V2_TABLES",
    "has_v2_messages",
    "loads",
    "model_name",
    "session_info",
    "session_links",
    "session_rows",
    "v2_records",
]
