"""T3 Code statev2 *turn items* (``orchestration_v2_projection_turn_items``) and v2 events.

Turn items are the richest T3 record: one row per user/assistant message, reasoning
block, command execution, dynamic tool call, file change, subagent run, approval or
notice, each with a ``payload_json`` envelope (``type``, ``text``/``input``/``output``,
``exitCode``, ``toolName``, ``fileName``, ``childThreadId``, ...). Rows decode into
plain dicts (``locator``, ``role``, ``author``, ``kind``, ``text``, ``ts``, ``raw``,
``meta``) with structured tool telemetry in ``meta``; ``orchestration_v2_events``
rows carrying a message/turn-item payload decode the same way (last revision wins).
An item, or the event payload wrapping it, that declares itself hidden or private
reasoning marks its rows with a ``privacy`` the adapter turns into hidden records.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.evidence.status import is_non_success, tool_status_category
from aitopsy.sources import _visibility as vis
from aitopsy.sources._util import (
    first_str,
    holds_private_payload,
    peer_thread,
    tool_meta,
    visible_tool_output,
)

TURN_ITEMS = "orchestration_v2_projection_turn_items"
ITEM_POSITIONS = "orchestration_v2_turn_item_positions"
V2_EVENTS = "orchestration_v2_events"
_SKIP_TYPES = frozenset({"checkpoint"})
_NOTICE_TYPES = frozenset(
    {"system_notice", "run_interrupt_request", "run_interrupt_result", "notification", "error"}
)
_ITEM_KEYS = ("item", "turnItem", "turn_item", "message")


def loads(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str) or not value:
        return {}
    try:
        return json.loads(value)
    except ValueError:
        return {}


def _dump(value: Any) -> str:
    return visible_tool_output(value)


def _row(locator: str, role: str, author: AuthorKind, kind: MessageKind, text: str,
         payload: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    return {"locator": locator, "role": role, "author": author, "kind": kind, "text": text,
            "ts": payload.get("startedAt") or payload.get("updatedAt"), "raw": payload,
            "meta": meta}


def _tool_pair(loc: str, payload: dict[str, Any], meta: dict[str, Any], call: str,
               output: Any, telemetry: dict[str, Any]) -> list[dict[str, Any]]:
    meta = {**meta, **telemetry}
    out = [_row(f"{loc}#/input", "assistant", AuthorKind.TOOL_CALL, MessageKind.TOOL_IO, call,
                payload, meta)]
    # A failed tool can be silent. Preserve its outcome without inventing output.
    has_output = output not in (None, "", [], {})
    rmeta = meta.copy()
    if category := tool_status_category(meta.get("status")):
        rmeta["tool_status"] = category
    if has_output or is_non_success(rmeta):
        out_hid = isinstance(output, dict) and (
            vis.declared_hidden(output, type_keys=()) or vis.explicitly_hidden(output)
        )
        dumped = "" if out_hid or not has_output else _dump(output)
        if not dumped and holds_private_payload(output):
            out_hid = True
        row = _row(
            f"{loc}#/output", "tool", AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO,
            dumped, payload, rmeta,
        )
        if out_hid:
            row["privacy"] = vis.HIDDEN
        out.append(row)
    return out


def decode_item(
    payload: dict[str, Any], locator: str, base: dict[str, Any], *,
    container: dict[str, Any] | None = None,
) -> list[dict]:
    """Translate one turn-item payload into zero or more record rows.

    An item (or the event ``container`` carrying it) that declares a true hidden or
    thought flag, a private channel or a hidden visibility yields rows marked with that
    ``privacy`` (applied by the adapter, see :func:`aitopsy.sources._visibility.privatize`).
    """
    rows = _decode_item(payload, locator, base)
    pcontent = payload.get("content") if isinstance(payload.get("content"), dict) else None
    exp_hid = (
        (container is not None and vis.explicitly_hidden(container))
        or vis.explicitly_hidden(payload)
        or (pcontent is not None and vis.explicitly_hidden(pcontent))
    )
    privacy = (
        vis.HIDDEN
        if exp_hid
        else vis.strongest(
            vis.declared_privacy(container, type_keys=()) if container is not None else None,
            vis.declared_privacy(payload, type_keys=()),
            vis.declared_privacy(pcontent) if pcontent is not None else None,
        )
    )
    if privacy is not None:
        for row in rows:
            row["privacy"] = privacy
            if exp_hid or privacy == vis.HIDDEN:
                row["meta"] = {**row["meta"], "hidden": True, "genuine_thinking": False}
    return rows


def _decode_item(payload: dict[str, Any], locator: str, base: dict[str, Any]) -> list[dict]:
    itype = str(payload.get("type") or "")
    if itype in _SKIP_TYPES or not itype:
        return []
    meta = {**base, "item_type": itype, "status": payload.get("status") or base.get("status")}
    mdl = first_str(payload, "executedModel", "model", "modelId")
    if mdl:
        meta["model"] = mdl.strip()[:120]
    native = payload.get("nativeItemRef")
    if isinstance(native, dict) and native.get("nativeId"):
        meta["native_item_id"] = native["nativeId"]
        meta["native_driver"] = native.get("driver")
    text = first_str(payload, "text", "markdown", "message", "summary", "prompt") or ""
    if itype == "user_message":
        peer = peer_thread(text)
        author = AuthorKind.PEER_AGENT if peer else AuthorKind.HUMAN_TYPED
        meta.update({k: payload[k] for k in ("createdBy", "creationSource", "inputIntent")
                     if payload.get(k)})
        if peer:
            meta["peer_thread_id"] = peer
        return [_row(locator, "user", author, MessageKind.TEXT, text, payload, meta)]
    if itype in ("assistant_message", "proposed_plan"):
        return [_row(locator, "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT, text,
                     payload, meta)]
    if itype == "reasoning":
        is_gen = not vis.explicitly_hidden(payload)
        rmeta = {**meta, "genuine_thinking": is_gen, **({} if is_gen else {"hidden": True})}
        return [_row(locator, "assistant", AuthorKind.ASSISTANT, MessageKind.THINKING, text,
                     payload, rmeta)]
    if itype == "command_execution":
        command = first_str(payload, "input", "command") or ""
        return _tool_pair(locator, payload, meta, f"shell({command})", payload.get("output"),
                          tool_meta(tool="shell", command=command,
                                    exit_code=payload.get("exitCode")))
    if itype == "dynamic_tool":
        name = first_str(payload, "toolName", "title") or "tool"
        args = payload.get("input")
        return _tool_pair(locator, payload, meta, f"{name}({_dump(args or {})})",
                          payload.get("output"),
                          tool_meta(tool=name, command=first_str(args, "command"),
                                    path=first_str(args, "path", "filePath")))
    if itype == "file_change":
        path = first_str(payload, "fileName", "path") or ""
        body = first_str(payload, "newStr", "diff") or ""
        return _tool_pair(locator, payload, meta, f"file_change({path})\n{body}".rstrip(), None,
                          tool_meta(tool="file_change", path=path))
    if itype in ("file_search", "web_search"):
        query = payload.get("pattern") or payload.get("patterns") or payload.get("query")
        results = payload.get("results")
        if isinstance(results, list):
            kept = [
                first_str(r, "fileName", "preview") or ""
                for r in results
                if isinstance(r, dict)
                and not vis.private_block(r)
                and not vis.declared_hidden(r)
            ]
            results = "\n".join(k for k in kept if k) or None
        return _tool_pair(locator, payload, meta, f"{itype}({_dump(query or '')})", results,
                          tool_meta(tool=itype))
    if itype == "subagent":
        child = first_str(payload, "childThreadId")
        if child:
            meta["child_thread_id"] = child
        return _tool_pair(locator, payload, meta, f"subagent({text})", payload.get("result"),
                          tool_meta(tool="subagent"))
    if itype == "approval_request":
        meta.update(tool_meta(approval=first_str(payload, "status", "requestKind")))
        return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META, text, payload,
                     meta)]
    if itype == "user_input_request":
        return _question_rows(locator, payload, meta)
    if itype == "todo_list":
        steps = payload.get("steps") if isinstance(payload.get("steps"), list) else []
        text = "\n".join(first_str(s, "text") or "" for s in steps if isinstance(s, dict))
    elif itype in _NOTICE_TYPES:
        failure = payload.get("failure") if isinstance(payload.get("failure"), dict) else {}
        text = text or first_str(failure, "message") or ""
    elif itype == "compaction":
        return [_row(locator, "system", AuthorKind.HARNESS_INJECTED, MessageKind.META,
                     first_str(payload, "title") or "compaction", payload, meta)]
    return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META,
                 text or first_str(payload, "title") or "", payload, meta)]


def _question_rows(loc: str, payload: dict[str, Any], meta: dict[str, Any]) -> list[dict]:
    questions = payload.get("questions") if isinstance(payload.get("questions"), list) else []
    vis_qs = [
        first_str(q, "question", "header") or ""
        for q in questions
        if isinstance(q, dict) and not vis.private_block(q) and not vis.declared_hidden(q)
    ]
    all_hid = (
        bool(questions)
        and not vis_qs
        and any(
            isinstance(q, dict) and (vis.private_block(q) or vis.declared_hidden(q))
            for q in questions
        )
    )
    asked = "\n".join(q for q in vis_qs if q)
    q_row = _row(
        f"{loc}#/questions", "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT,
        asked, payload, meta,
    )
    if all_hid:
        q_row["privacy"] = vis.HIDDEN
        q_row["meta"] = {**q_row["meta"], "hidden": True, "genuine_thinking": False}
    rows = [q_row]
    answer = payload.get("questionAnswer")
    if isinstance(answer, dict) and (vis.private_block(answer) or vis.declared_hidden(answer)):
        return rows
    answers = answer.get("answers") if isinstance(answer, dict) else None
    if isinstance(answers, dict) and answers:
        text = "\n".join(str(v) for _k, v in sorted(answers.items()) if v not in (None, ""))
        rows.append(_row(f"{loc}#/questionAnswer", "user", AuthorKind.HUMAN_TYPED,
                         MessageKind.TEXT, text, payload, meta))
    return rows


def has_rowid(conn: sqlite3.Connection, table: str) -> bool:
    """Probe only the column, including on SQLite versions before PRAGMA table_list."""
    try:
        conn.execute(f'SELECT rowid FROM "{table}" LIMIT 0')
    except sqlite3.OperationalError as exc:
        if "no such column: rowid" not in str(exc):
            raise
        return False
    return True


def turn_item_rows(conn: sqlite3.Connection, tables: set[str], thread_id: str) -> list[dict]:
    """Every turn item of ``thread_id`` in display order (positions table when present)."""
    tie = "rowid" if has_rowid(conn, TURN_ITEMS) else "turn_item_id"
    if ITEM_POSITIONS in tables:
        sql = (f"SELECT t.*, COALESCE(p.ordinal, t.ordinal) AS display_ordinal FROM {TURN_ITEMS} "
               f"t LEFT JOIN {ITEM_POSITIONS} p ON p.thread_id = t.thread_id "
               "AND p.turn_item_id = t.turn_item_id WHERE t.thread_id = ? "
               f"ORDER BY display_ordinal, t.{tie}")
    else:
        sql = f"SELECT * FROM {TURN_ITEMS} WHERE thread_id = ? ORDER BY ordinal, {tie}"
    out: list[dict[str, Any]] = []
    for r in conn.execute(sql, (thread_id,)):
        payload = loads(r["payload_json"])
        if not isinstance(payload, dict):
            continue
        payload.setdefault("type", r["type"])
        raw_row = {k: r[k] for k in r.keys()}  # noqa: SIM118
        base = {"turn_item_id": r["turn_item_id"], "run_id": r["run_id"],
                "provider_thread_id": r["provider_thread_id"],
                "provider_turn_id": r["provider_turn_id"], "schema": "statev2-items",
                "harness": "t3_code", "status": raw_row.get("status")}
        out.extend(
            decode_item(
                payload,
                f"{TURN_ITEMS}/turn_item_id={r['turn_item_id']}",
                base,
                container=raw_row,
            )
        )
    return out


def _event_item(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    for key in _ITEM_KEYS:
        value = payload.get(key)
        if isinstance(value, dict) and value.get("type"):
            return value
    if payload.get("type") in ("command_execution", "dynamic_tool") and (
        "exitCode" in payload or "status" in payload
    ):
        return payload
    return payload if payload.get("type") and ("text" in payload or "input" in payload) else None


def v2_event_rows(conn: sqlite3.Connection, thread_id: str) -> list[dict[str, Any]]:
    """Turn items reconstructed from ``orchestration_v2_events`` (last revision per item)."""
    latest: dict[str, tuple[int, list[dict[str, Any]]]] = {}
    for r in conn.execute(
        f"SELECT sequence, event_id, event_type, payload_json FROM {V2_EVENTS} "
        "WHERE thread_id = ? ORDER BY sequence",
        (thread_id,),
    ):
        payload = loads(r["payload_json"])
        item = _event_item(payload)
        if item is None:
            continue
        key = str(item.get("id") or item.get("messageId") or r["event_id"])
        base = {"event_type": r["event_type"], "schema": "statev2-events",
                "sequence": r["sequence"], "harness": "t3_code"}
        rows = decode_item(item, f"{V2_EVENTS}/sequence={r['sequence']}", base,
                           container=payload if payload is not item else None)
        if rows:
            first = latest.get(key, (int(r["sequence"]), []))[0]
            latest[key] = (first, rows)
    return [row for _seq, rows in sorted(latest.values(), key=lambda v: v[0]) for row in rows]


def iter_child_threads(payload: Any, depth: int = 0) -> Iterator[str]:
    """``childThreadId`` values anywhere in a payload (bounded)."""
    if depth > 6:
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in ("childThreadId", "child_thread_id") and isinstance(value, str) and value:
                yield value
            else:
                yield from iter_child_threads(value, depth + 1)
    elif isinstance(payload, list):
        for item in payload[:500]:
            yield from iter_child_threads(item, depth + 1)


__all__ = [
    "ITEM_POSITIONS",
    "TURN_ITEMS",
    "V2_EVENTS",
    "decode_item",
    "iter_child_threads",
    "loads",
    "turn_item_rows",
    "v2_event_rows",
]
