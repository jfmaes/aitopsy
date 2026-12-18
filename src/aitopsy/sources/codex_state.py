"""Codex ``state_*.sqlite`` index helpers and lineage links for the Codex adapter.

``threads`` rows become metadata chats (``thread:<id>``) wrapping their rollout
session; ``thread_spawn_edges`` (``parent_thread_id`` -> ``child_thread_id``) and
``threads.attached_thread_parent_id`` become ``derived_from`` edges. Rollout files
contribute ``derived_from``/``fork`` edges from their ``session_meta`` header
(``parent_thread_id``/``forked_from_id`` anywhere below ``source``).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.snapshot.sqlite_backup import column_names, table_names
from aitopsy.sources._base import make_record
from aitopsy.sources._util import canonical, first_str, iso_ts, iter_jsonl, tool_meta
from aitopsy.sources._visibility import typed_bool

THREAD_META = (
    "cwd",
    "source",
    "model_provider",
    "model",
    "agent_role",
    "agent_nickname",
    "git_branch",
    "cli_version",
    "created_at",
    "updated_at",
    "archived",
    "attached_thread_parent_id",
)
INTERACTIVE_ORIGINS = frozenset({"cli", "vscode"})  # a person drives the thread
_PARENT_KEYS = ("parent_thread_id", "parentThreadId", "attached_thread_parent_id")
_FORK_KEYS = ("forked_from_id", "forkedFromId", "fork_parent_id")
_HEADER_LINES = 5


def thread_record(conn: sqlite3.Connection, thread_id: str, locator: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
    if row is None:
        return None
    data = {k: row[k] for k in row.keys()}  # noqa: SIM118 - sqlite3.Row has no items()
    meta = {k: data[k] for k in THREAD_META if data.get(k) is not None}
    meta["linked_native_id"] = thread_id
    meta["harness"] = "codex"
    if data.get("rollout_path"):
        meta["rollout_name"] = Path(str(data["rollout_path"])).name
    return make_record(
        seq=0,
        locator=locator,
        role="system",
        author=AuthorKind.SYSTEM,
        text=str(data.get("title") or data.get("name") or ""),
        ts=iso_ts(data.get("created_at")),
        raw=canonical(data),
        kind=MessageKind.META,
        meta=meta,
    )


def origin_of(source: Any) -> str | None:
    """How a thread was started, from ``threads.source``: a JSON string such as ``"cli"``
    or ``"exec"``, or an object keyed by the origin (``{"subagent": {...}}``)."""
    if not isinstance(source, str) or not source.strip():
        return None
    try:
        value = json.loads(source)
    except ValueError:
        value = source
    if isinstance(value, dict):
        if len(value) != 1:
            return None  # an object naming several origins, or none, names no origin
        value = next(iter(value))
    return value.strip().lower() if isinstance(value, str) and value.strip() else None


def thread_facts(conn: sqlite3.Connection) -> list[tuple[str, str | None, str | None]]:
    """``(thread id, cwd, origin)`` of every indexed row, whatever its title.

    Read straight from the index rows: a thread with a blank title has no metadata chat,
    and its workspace and origin must not depend on one. Every row is returned, so an
    index holding two rows for one id reports both claims and the caller sees the conflict.
    """
    cols = set(column_names(conn, "threads"))
    if "id" not in cols:
        return []
    cwd = "cwd" if "cwd" in cols else "NULL"
    source = "source" if "source" in cols else "NULL"
    return [
        (str(thread_id), path if isinstance(path, str) and path else None, origin_of(origin))
        for thread_id, path, origin in conn.execute(f"SELECT id, {cwd}, {source} FROM threads")
        if thread_id
    ]


def _edge(src: Any, dst: Any, kind: str, evidence: dict[str, Any]) -> dict[str, Any] | None:
    src, dst = str(src or ""), str(dst or "")
    if not src or not dst or src == dst:
        return None
    return {"src_native_id": src, "dst_native_id": dst, "kind": kind, "evidence": evidence}


def state_links(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """``wrapper`` (index row -> rollout session) plus subagent ``derived_from`` edges."""
    tables = set(table_names(conn))
    cols = set(column_names(conn, "threads"))
    parent_col = "attached_thread_parent_id" if "attached_thread_parent_id" in cols else "NULL"
    edges: list[dict[str, Any] | None] = []
    for r in conn.execute(f"SELECT id, {parent_col} FROM threads ORDER BY rowid"):
        edges.append(_edge(f"thread:{r[0]}", r[0], "wrapper", {"table": "threads"}))
        edges.append(_edge(r[0], r[1], "derived_from",
                           {"table": "threads", "column": "attached_thread_parent_id"}))
    if "thread_spawn_edges" in tables:
        for r in conn.execute("SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges"):
            edges.append(_edge(r[1], r[0], "derived_from", {"table": "thread_spawn_edges"}))
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in edges:
        if edge is not None:
            unique.setdefault((edge["src_native_id"], edge["dst_native_id"], edge["kind"]), edge)
    return list(unique.values())


def _find_keys(obj: Any, keys: tuple[str, ...], depth: int = 0) -> Iterator[str]:
    if depth > 5:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in keys and isinstance(value, str) and value:
                yield value
            elif isinstance(value, dict | list):
                yield from _find_keys(value, keys, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:50]:
            yield from _find_keys(item, keys, depth + 1)


def rollout_links(native_id: str, rel: str, path: Path) -> list[dict[str, Any]]:
    """Edges declared by a rollout's ``session_meta`` header (first few lines only)."""
    edges: list[dict[str, Any]] = []
    for count, (_line, _s, _e, _raw, obj) in enumerate(iter_jsonl(path)):
        if count >= _HEADER_LINES:
            break
        if not isinstance(obj, dict):
            continue
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
        if obj.get("type") not in ("session_meta", None) and "instructions" not in obj:
            continue
        for keys, kind in ((_PARENT_KEYS, "derived_from"), (_FORK_KEYS, "fork")):
            for dst in _find_keys(payload, keys):
                edge = _edge(native_id, dst, kind, {"file": rel, "line": count + 1})
                if edge is not None and edge not in edges:
                    edges.append(edge)
    return edges


def _shell_command(args: Any) -> str | None:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    command = args.get("command", args.get("cmd"))
    if isinstance(command, list):
        return " ".join(str(c) for c in command)
    return command if isinstance(command, str) else None


def call_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    """Structured tool metadata for a Codex call item (``function_call`` and friends)."""
    args = payload.get("arguments", payload.get("input", payload.get("action")))
    parsed = args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = {}
    return tool_meta(
        tool=payload.get("name") or payload.get("type"),
        command=_shell_command(args),
        path=first_str(parsed, "path", "file_path", "filePath"),
        approval=first_str(parsed, "sandbox_permissions", "with_escalated_permissions"),
    )


def output_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    """Typed status of a call output: ``exit_code`` (``metadata.exit_code`` in JSON-encoded
    output, ``0`` kept) and ``is_error`` from a typed ``success`` flag. Plain-text output
    carries no status: nothing is inferred from its wording."""
    output = payload.get("output")
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (ValueError, RecursionError):
            return {}
    if not isinstance(output, dict):
        return {}
    meta = output.get("metadata") if isinstance(output.get("metadata"), dict) else output
    out = tool_meta(exit_code=meta.get("exit_code", meta.get("exitCode")))
    success = typed_bool(output.get("success", payload.get("success")))
    if success is not None:
        out["is_error"] = not success
    return out


__all__ = [
    "INTERACTIVE_ORIGINS",
    "THREAD_META",
    "call_telemetry",
    "origin_of",
    "output_telemetry",
    "rollout_links",
    "state_links",
    "thread_facts",
    "thread_record",
]
