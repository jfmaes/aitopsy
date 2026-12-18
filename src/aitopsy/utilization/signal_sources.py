"""Store scopes of ``aitopsy review-signals``: one web archive, or one native store's unbound chats.

An official web-app export can never claim a project: its conversations live in their own
unknown compartment ``__unknown__:<store_id>``, which ``search``, ``lessons`` and MCP refuse
to bind. An owner can still review what such an archive holds, one archive at a time and
only as a private reader:

* ``--store STORE_ID`` names exactly one existing source store recorded by a built-in,
  untrusted web export adapter (ChatGPT, Claude, Grok, generic). The id must be the exact
  opaque ``<adapter>:<12 hex>`` value ``--list-sources`` prints: aliases, bare labels
  (``__unknown__``), compartment keys, wildcards, plugin and unknown adapters are refused.
  A *mixed* archive -- one of its chats bound to another compartment or merged with a chat
  of another store -- is refused as a whole.
* ``--unassigned --store STORE_ID`` names one built-in *native* store (a local harness:
  Claude Code, Codex, Antigravity ...) and reads only its conversations that carry no
  project at all (``__unknown__:<store_id>``). Bound conversations of the same store are
  never selected, counted or listed, and a chat merged with another store is skipped.
  A web archive is refused here, and a native store is refused without ``--unassigned``.

Every conversation is then rechecked one by one (present-day and frozen): its recorded
store and compartment, its members, the store of the snapshot its pin froze, the pin's
compartment and digest, its live projection rows, the restricted policy and every
withdrawal (:mod:`aitopsy.utilization.signals`). Results of a store scope are source
observations of that archive only: never project knowledge, typed intent or a joined
answer, and never pooled with another store.

:func:`list_sources` prints, per eligible store, only its opaque ``store_id``, its
``harness`` (the built-in adapter id) and the number of reviewable conversations -- no
title, path, workspace or name.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import UNKNOWN_PROJECT
from aitopsy.sources.registry import BUILTIN_ADAPTERS

WEB_ARCHIVE_ADAPTERS = frozenset(a for a in BUILTIN_ADAPTERS if is_untrusted_store(a))
NATIVE_ADAPTERS = frozenset(a for a in BUILTIN_ADAPTERS if not is_untrusted_store(a))
STORE_ID_RE = re.compile(r"([a-z0-9_]{1,40}):([0-9a-f]{12})")
EXCLUDED_STATES = frozenset({"EXCLUDED_DUPLICATE_LINEAGE", "EXCLUDED_DUPLICATE_PREFIX",
                             "EXCLUDED_USER", "UNPARSEABLE"})


@dataclass(frozen=True, slots=True)
class StoreScope:
    """One verified store and its own unknown compartment (``__unknown__:<store_id>``)."""

    store_id: str
    adapter_id: str
    unassigned: bool  # a native store's unbound conversations (else a web archive)

    @property
    def key(self) -> str:
        return f"{UNKNOWN_PROJECT}:{self.store_id}"


def _refuse(rule: str, message: str) -> PolicyBlockedError:
    return PolicyBlockedError(message, details={"rule": rule})


def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def parse_store_id(raw: str) -> tuple[str, str]:
    """``(store_id, adapter_id)`` of an exact opaque store id (``UsageError`` otherwise)."""
    match = STORE_ID_RE.fullmatch(raw or "")
    if match is None:
        raise UsageError("--store needs one exact store id as `--list-sources` prints it "
                         "(`<adapter>:<12 hex>`); aliases, compartment keys and wildcards "
                         "are refused", details={"rule": "store.malformed"})
    return raw, match.group(1)


def _unbound_conflict(board: sqlite3.Connection, store_id: str) -> bool:
    """A zero-turn import diagnostic has no content and no project binding.

    Check every recorded run, including old pins. A missing project on any
    conversation with evidence still blocks the entire archive.
    """
    pending = set()
    for conv, turns, raw in board.execute(
        "SELECT conv_id,turn_count,metadata_json FROM conversations "
        "WHERE store_id=? AND project_key IS NULL", (store_id,),
    ):
        try:
            meta = json.loads(raw)
        except (TypeError, ValueError):
            return True
        if (turns != 0 or not isinstance(meta, dict)
                or not any(meta.get(k) is True for k in ("empty", "unparseable"))):
            return True
        pending.add(conv)
    if not pending:
        return False
    if not all(_has(board, t) for t in ("chat_ledger", "events", "run_evidence_pins",
                                        "candidates")):
        return True
    for conv, state, turns in board.execute(
        "SELECT l.conv_id,l.state,l.turn_count FROM chat_ledger l "
        "JOIN conversations c ON c.conv_id=l.conv_id WHERE c.store_id=? AND c.project_key IS NULL",
        (store_id,),
    ):
        # Triage reserves one synthetic unit to account for an unreadable file.
        if (state, turns) not in (("EXCLUDED_EMPTY", 0), ("UNPARSEABLE", 1)):
            return True
        pending.discard(conv)
    if pending:
        return True  # no ledger proof
    return any(board.execute(
        f"SELECT 1 FROM {table} e JOIN conversations c ON c.conv_id=e.conv_id "
        "WHERE c.store_id=? AND c.project_key IS NULL LIMIT 1", (store_id,),
    ).fetchone() is not None for table in ("events", "run_evidence_pins", "candidates"))


def mixed_archive(board: sqlite3.Connection, store_id: str) -> bool:
    """A chat of this archive is bound elsewhere, or merged with another store's chat."""
    key = f"{UNKNOWN_PROJECT}:{store_id}"
    if _unbound_conflict(board, store_id):
        return True
    if board.execute("SELECT 1 FROM conversations WHERE store_id = ? AND project_key <> ? LIMIT 1",
                     (store_id, key)).fetchone() is not None:
        return True
    if board.execute("SELECT 1 FROM conversations WHERE project_key = ? AND store_id <> ? "
                     "LIMIT 1", (key, store_id)).fetchone() is not None:
        return True
    if not _has(board, "source_chat_members"):
        return False
    return any(board.execute(sql, (store_id, store_id)).fetchone() is not None for sql in (
        "SELECT 1 FROM source_chat_members m JOIN conversations c ON c.conv_id = m.conv_id "
        "WHERE m.store_id = ? AND c.store_id <> ? LIMIT 1",
        "SELECT 1 FROM conversations c JOIN source_chat_members m ON m.conv_id = c.conv_id "
        "WHERE c.store_id = ? AND m.store_id <> ? LIMIT 1"))


def resolve_store(board: sqlite3.Connection, config: Any, raw: str, *,
                  unassigned: bool) -> StoreScope:
    """The verified store scope of ``raw`` (refusals: usage exit 2, policy exit 6)."""
    store_id, adapter = parse_store_id(raw)
    if adapter not in BUILTIN_ADAPTERS:
        raise _refuse("store.untrusted_adapter", "only stores of a built-in adapter can be "
                      "reviewed")
    web = adapter in WEB_ARCHIVE_ADAPTERS
    if unassigned and web:
        raise _refuse("store.web_archive", "--unassigned reads a native store's unbound "
                      "conversations; review a web archive with --store alone")
    if not unassigned and not web:
        raise _refuse("store.native", "a native store is reviewed only through its unbound "
                      "conversations, with --unassigned; bound conversations belong to "
                      "their project (use --project or --workspace)")
    row = board.execute("SELECT adapter_id FROM source_stores WHERE store_id = ?",
                        (store_id,)).fetchone()
    if row is None or str(row[0]) != adapter:
        raise _refuse("store.unknown", "no such store on this board; list eligible stores "
                      "with `aitopsy review-signals --list-sources --max-lane private`")
    scope = StoreScope(store_id, adapter, unassigned)
    if matcher_for(config).match_key(scope.key):
        raise _refuse("restricted", "the store compartment is restricted")
    if web and mixed_archive(board, store_id):
        raise _refuse("store.mixed", "this archive has a conversation bound to another "
                      "compartment or merged with another store; it is not reviewed")
    return scope


def foreign_members(board: sqlite3.Connection, conv: str, store_id: str) -> bool:
    """The conversation also holds raw chats of another store (a merged session)."""
    if not _has(board, "source_chat_members"):
        return False
    return board.execute("SELECT 1 FROM source_chat_members WHERE conv_id = ? AND "
                         "store_id <> ? LIMIT 1", (conv, store_id)).fetchone() is not None


def snapshot_store(board: sqlite3.Connection, snapshot_id: str) -> str | None:
    row = board.execute("SELECT store_id FROM snapshots WHERE snapshot_id = ?",
                        (snapshot_id,)).fetchone()
    return str(row[0]) if row is not None and row[0] else None


def recorded_workspace(metadata: Any) -> bool:
    """The conversation recorded a workspace (it is bound, or was meant to be)."""
    try:
        meta = json.loads(metadata or "{}")
    except (TypeError, ValueError):
        return True  # unreadable metadata proves nothing: treat it as bound
    if not isinstance(meta, dict):
        return True
    return any(isinstance(meta.get(k), str) and meta[k].strip()
               for k in ("workspace_dir", "cwd", "workspace", "project_root"))


def list_sources(board: sqlite3.Connection, config: Any, *, unassigned: bool,
                 reviewable: Any) -> dict[str, Any]:
    """Eligible stores with their reviewable conversation counts (opaque ids only).

    ``reviewable(scope) -> int`` counts the conversations a review of ``scope`` would read
    (the engine's own selection and conversation checks, without reading any text).
    """
    adapters = NATIVE_ADAPTERS if unassigned else WEB_ARCHIVE_ADAPTERS
    marks = ",".join("?" * len(adapters))
    sources: list[dict[str, Any]] = []
    withheld = 0
    for store_id, adapter in board.execute(
            f"SELECT store_id, adapter_id FROM source_stores WHERE adapter_id IN ({marks}) "
            "ORDER BY store_id", sorted(adapters)).fetchall():
        try:
            scope = resolve_store(board, config, str(store_id), unassigned=unassigned)
        except (UsageError, PolicyBlockedError):
            withheld += 1  # malformed, restricted or mixed: never named
            continue
        count = int(reviewable(scope))
        if count:
            sources.append({"store_id": scope.store_id, "harness": str(adapter),
                            "conversations": count})
    return {"sources": sources, "count": len(sources), "sources_withheld": withheld}


__all__ = [
    "EXCLUDED_STATES",
    "NATIVE_ADAPTERS",
    "STORE_ID_RE",
    "WEB_ARCHIVE_ADAPTERS",
    "StoreScope",
    "foreign_members",
    "list_sources",
    "mixed_archive",
    "parse_store_id",
    "recorded_workspace",
    "resolve_store",
    "snapshot_store",
]
