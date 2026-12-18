"""Copies of native messages recorded by separate imports, proven by provider message ids.

Claude Code writes a resumed or forked session as a new file whose leading lines repeat
the earlier session's messages: the same provider message id (``uuid``), timestamp, role
and text. Normalization proves copies only inside one batch. A copy imported by a later
plan -- the earlier session's folder gone, or simply not scanned then -- recorded no link,
so a withdrawal on either side never reached the other:
:mod:`aitopsy.board.withdrawal_copies` follows only recorded links between native
sessions, because the same words, even at the same time, prove nothing.

**Identity** (:func:`message_key`). A record of a built-in ``claude_code`` session whose
``uuid`` is a canonical RFC 4122 UUID gets ``events.meta_json["message_key"]``: a SHA-256,
under the domain prefix :data:`DOMAIN`, of the adapter, the id and the record's block
position in its message (``#b<i>`` locators). The id itself is never stored or shown.
Other adapters, web exports, plugins and ids of any other shape get no key.

**Proof** (:func:`link`). After a batch is written, in the same transaction, each of its
conversations that records no copy link of its own is compared with the recorded
conversations of its compartment (``project_key``) that start at the instant of its first
turn (one indexed lookup). Turn ``t`` is the same message on both when turns ``0..t``
agree one by one on the key, the speaker (the role of
:data:`~aitopsy.board.withdrawal_copies.ROLES`), the exact text and source digests and the
timestamp. The longest such run is recorded as ``metadata.lineage`` (``{of, shared_turns,
reason}``, reason :data:`REASON`) plus a ``fork`` edge: the record withdrawal_copies
already carries withdrawals over, both ways, onto the shared turns only. Each side keeps
its own ending. Ties go to the longer peer, then the smaller id. A peer whose own links
lead back to the conversation is skipped, so recorded links never form a cycle.

**Limits.** One conversation records one link: a same-batch link stands, and a longer
copy behind it is reached only through that chain. Turns recorded before this proof
existed carry no key until the first re-read under ``norm.v6``. A transcript
without message ids cannot establish this link. The shared turns must open both
conversations, at their first recorded instant.

**Cost.** Per written conversation: its row and first event. Only when peers start at the
same instant: its own keyed prefix, then each peer's leading events up to the first
difference, longest peer first, stopping once no remaining peer could share more.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from aitopsy.board.connection import utc_now_iso
from aitopsy.board.withdrawal_copies import ROLES

DOMAIN = "aitopsy.native-message.v1"
ADAPTERS = frozenset({"claude_code"})  # built-in stores whose message ids are stable
META_KEY = "message_key"  # in ``events.meta_json``
REASON = "native message copy"  # ``metadata.lineage.reason`` of a link recorded here
EDGE_KIND = "fork"
MAX_CHAIN = 64  # recorded links followed before a peer counts as leading back
_BLOCK = re.compile(r"#b(\d+)\Z")
_EVENTS = ("SELECT turn_index, author_kind, text_hash, object_hash, ts, meta_json "
           "FROM events WHERE conv_id = ? AND turn_index < ? ORDER BY turn_index")

Ident = tuple[str, str, str, str, str]  # (role, text_hash, object_hash, ts, message key)


def message_key(adapter_id: str, native_id: Any, locator: Any) -> str | None:
    """The hashed identity of one adapter record (``None``: it proves nothing)."""
    if adapter_id not in ADAPTERS or not isinstance(native_id, str):
        return None
    try:
        parsed = uuid.UUID(native_id)
    except ValueError:
        return None
    if (str(parsed) != native_id.lower() or parsed.variant != uuid.RFC_4122
            or not 1 <= (parsed.version or 0) <= 8):
        return None  # another spelling, the nil id or an undefined version
    block = _BLOCK.search(str(locator or ""))
    part = f"b{int(block[1])}" if block else ""
    raw = "\x00".join((DOMAIN, adapter_id, str(parsed), part))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _meta(raw: Any) -> dict[str, Any] | None:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _ident(row: tuple[Any, ...]) -> Ident | None:
    """The identity of one ``_EVENTS`` row (``None``: this turn proves nothing)."""
    _turn, author, text, source, ts, raw = row
    role, key = ROLES.get(str(author)), (_meta(raw) or {}).get(META_KEY)
    if role is None or not all(isinstance(v, str) and v for v in (text, source, ts, key)):
        return None
    return (role, text, source, ts, key)


def _prefix(conn: sqlite3.Connection, conv: str, limit: int,
            mine: list[Ident] | None = None) -> list[Ident]:
    """Leading identities of ``conv`` (while equal to ``mine``, when given)."""
    out: list[Ident] = []
    for row in conn.execute(_EVENTS, (conv, limit)):
        ident = _ident(row)
        if row[0] != len(out) or ident is None or (mine is not None and ident != mine[len(out)]):
            break
        out.append(ident)
    return out


def _owner(conv: str, raw: Any) -> str | None:
    """The conversation ``conv``'s metadata records it a copy of (``None``: none)."""
    meta = _meta(raw) or {}
    for name in ("lineage", "duplicate"):
        value = meta.get(name)
        if isinstance(value, Mapping) and isinstance(value.get("of"), str) and value["of"]:
            return None if value["of"] == conv else str(value["of"])
    return None


def _leads_to(conn: sqlite3.Connection, start: str, target: str) -> bool:
    """``start``'s recorded links reach ``target`` (or run on too long to tell)."""
    conv: str | None = start
    for _ in range(MAX_CHAIN):
        if conv is None:
            return False
        if conv == target:
            return True
        row = conn.execute("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                           (conv,)).fetchone()
        conv = _owner(conv, row[0]) if row is not None else None
    return True


def _link_one(conn: sqlite3.Connection, conv: str) -> tuple[str, int] | None:
    row = conn.execute("SELECT project_key, metadata_json FROM conversations WHERE conv_id = ?",
                       (conv,)).fetchone()
    meta = _meta(row[1]) if row is not None and row[0] else None
    if meta is None or meta.get("lineage") or meta.get("duplicate"):
        return None  # no compartment, unreadable metadata, or a same-batch link stands
    first = _prefix(conn, conv, 1)
    if not first:
        return None
    peers = [(str(p), int(n or 0)) for p, n in conn.execute(
        "SELECT conv_id, turn_count FROM conversations WHERE project_key = ? "
        "AND started_at = ? AND conv_id <> ?", (row[0], first[0][3], conv))]
    if not peers:
        return None
    mine = _prefix(conn, conv, max(n for _p, n in peers))
    best, most = "", 0
    for peer, count in sorted(peers, key=lambda p: (-p[1], p[0])):
        if min(count, len(mine)) <= most:
            break  # no remaining peer can share more
        shared = len(_prefix(conn, peer, len(mine), mine))
        if shared > most and not _leads_to(conn, peer, conv):
            best, most = peer, shared
    if not most:
        return None
    meta["lineage"] = {"of": best, "shared_turns": most, "reason": REASON}
    conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
                 (json.dumps(meta, sort_keys=True), conv))
    conn.execute("INSERT OR IGNORE INTO edges (src_id, dst_id, kind, created_at) "
                 "VALUES (?, ?, ?, ?)", (conv, best, EDGE_KIND, utc_now_iso()))
    return best, most


def link(conn: sqlite3.Connection, conv_ids: Iterable[str]) -> dict[str, tuple[str, int]]:
    """Record the proven copy link of each of ``conv_ids`` (see the module doc).

    Call inside the writer transaction that recorded their events. Returns
    ``{conversation: (copied conversation, shared turns)}`` for every link recorded.
    """
    out: dict[str, tuple[str, int]] = {}
    for conv in dict.fromkeys(str(c) for c in conv_ids):
        found = _link_one(conn, conv)
        if found is not None:
            out[conv] = found
    return out


__all__ = ["ADAPTERS", "DOMAIN", "EDGE_KIND", "MAX_CHAIN", "META_KEY", "REASON", "link",
           "message_key"]
