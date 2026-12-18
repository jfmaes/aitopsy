"""Antigravity per-conversation SQLite stores (``conversations/<id>.db``), stdlib only.

Each database holds one trajectory: ``trajectory_meta(trajectory_id, cascade_id,
trajectory_type, source)``, ordered ``steps(idx, step_type, status, metadata,
step_payload, ...)`` whose BLOB columns are protobuf wire bytes, and
``parent_references(idx, data)`` naming parent conversations. Payloads are decoded
with the schema-less wire walker (:func:`aitopsy.sources.antigravity.walk_wire`, passed
in by the adapter): printable string fields become the step text, identifier-like
strings are dropped. No third-party protobuf runtime is needed.

Step types follow the Cascade enum: ``14`` user input (human), ``15`` planner
response (assistant); every other step (tool runs, file views, checkpoints) is kept
as system metadata so nothing is silently treated as human or assistant prose.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Iterator
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.sources._base import make_record

DB_TABLES = frozenset({"trajectory_meta", "steps"})
STEP_USER_INPUT = 14
STEP_PLANNER_RESPONSE = 15
_IDENT_RE = re.compile(r"^[\w.:/@+=-]{1,160}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_MAX_TEXTS = 200


def _blob(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        return value.tobytes()
    return b""


def step_texts(payload: bytes, walk: Callable[[bytes], list[tuple[str, int, str]]]) -> list[str]:
    """Distinct prose strings of a step payload (identifiers and ids are dropped)."""
    try:
        found = walk(payload)
    except ValueError:
        return []
    out: list[str] = []
    for _path, _offset, text in found:
        stripped = text.strip()
        if not stripped or _IDENT_RE.match(stripped) or stripped in out:
            continue
        out.append(stripped)
        if len(out) >= _MAX_TEXTS:
            break
    return out


def trajectory_id(conn: sqlite3.Connection, fallback: str) -> str:
    row = conn.execute("SELECT trajectory_id, cascade_id FROM trajectory_meta LIMIT 1").fetchone()
    if row is None:
        return fallback
    return str(row[1] or row[0] or fallback)


def step_records(
    conn: sqlite3.Connection, walk: Callable[[bytes], list[tuple[str, int, str]]]
) -> Iterator[dict[str, Any]]:
    rows = conn.execute("SELECT idx, step_type, status, step_payload FROM steps ORDER BY idx")
    for seq, row in enumerate(rows):
        payload = _blob(row["step_payload"])
        step_type = row["step_type"]
        texts = step_texts(payload, walk) if payload else []
        if step_type == STEP_USER_INPUT:
            # A schema-less wire walk cannot distinguish prompt from injected context.
            author = AuthorKind.HUMAN_TYPED if len(texts) == 1 else AuthorKind.HUMAN_PASTED
            role, kind = "user", MessageKind.TEXT
        elif step_type == STEP_PLANNER_RESPONSE:
            role, author, kind = "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT
        else:
            role, author, kind = "system", AuthorKind.SYSTEM, MessageKind.META
        yield make_record(
            seq=seq,
            locator=f"steps/idx={row['idx']}",
            role=role,
            author=author,
            text="\n".join(texts),
            raw=payload or None,
            kind=kind,
            meta={"step_type": step_type, "status": row["status"], "harness": "antigravity",
                  "schema": "trajectory-db-v1"},
        )


def parent_links(
    conn: sqlite3.Connection, native_id: str, walk: Callable[[bytes], list[tuple[str, int, str]]]
) -> list[dict[str, Any]]:
    """``derived_from`` edges to every conversation id named in ``parent_references``."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "parent_references" not in tables:
        return []
    edges: dict[str, dict[str, Any]] = {}
    for row in conn.execute("SELECT idx, data FROM parent_references ORDER BY idx"):
        try:
            strings = walk(_blob(row["data"]))
        except ValueError:
            continue
        for _path, _offset, text in strings:
            parent = text.strip()
            if _UUID_RE.match(parent) and parent != native_id:
                edges.setdefault(parent, {
                    "src_native_id": native_id, "dst_native_id": parent,
                    "kind": "derived_from",
                    "evidence": {"table": "parent_references", "idx": row["idx"]},
                })
    return [edges[k] for k in sorted(edges)]


__all__ = [
    "DB_TABLES",
    "STEP_PLANNER_RESPONSE",
    "STEP_USER_INPUT",
    "parent_links",
    "step_records",
    "step_texts",
    "trajectory_id",
]
