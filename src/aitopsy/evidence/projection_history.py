"""Frozen, content-addressed historical evidence for completed runs.

``projection.sqlite`` holds only the *live* projection, which a later ingest of the
same conversation overwrites. To keep a run's span evidence verifiable after an
append or edit, every run pins the exact projected turns it froze:

* ``projection_evidence_versions(pin_hash, conv_id, header_json)`` plus
  ``projection_evidence_turns(pin_hash, turn_index, turn_json)`` live in the
  projection DB (approved, parameterized text only — never raw source text);
* ``run_evidence_pins(run_id, conv_id, pin_hash, ...)`` on the board binds a run's
  ledger row to one version.

``pin_hash`` is SHA-256 over the canonical header JSON, ``"\\n"``, and the
newline-joined canonical turn objects in ``turn_index`` order, so identical
conversation versions across runs share one stored copy.

A frozen ``tool_call`` / ``tool_result`` turn also carries the typed status the run saw
(``meta``, see :func:`pin_meta`): exactly the allowlisted ``events.meta_json`` keys --
an integer ``exit_code`` (``0`` kept), the booleans ``is_error`` / ``truncated`` /
``hidden``, the fixed ``tool_status`` category and bounded ``tool_use_id`` / ``call_id`` /
``tool_call_id`` -- plus ``call_turn``, the index of the one ``tool_call`` turn of the same
frozen version that a result's id pairs with unambiguously (so the sanitized command is
read *by reference* from that pinned turn, never copied). Status is bound only while the
board's events are at the pinned revision; otherwise the turn carries none (an
overwritten source never lends a status to history). A turn without status keeps its
exact pre-existing JSON, so a version without tool status hashes exactly as before and
stored pins are never rewritten. :func:`historical_status` reads it back.

Pins are written in bounded batches (:data:`PIN_BATCH_ITEMS` conversations and
:data:`PIN_BATCH_BYTES` of frozen JSON per transaction): the content of a batch commits in
one projection transaction, every version is then re-verified from the stored rows, and
only verified versions are referenced from the board in one board transaction. A crash or
retry can leave an unreferenced, recoverable version, never a board reference to absent
or partial content.

:func:`resolve_run_span` resolves a run's ``SpanRef`` against its pin. Runs from
before schema v7 have no pins: they fall back to the live projection only while it
still carries the run's frozen revision (or the span text is provably unchanged);
otherwise :class:`HistoricalEvidenceUnavailable` is raised — overwritten text is
never certified as historical evidence. Historical reads never lower the current
privacy lane: the strictest of the pinned and live lanes is enforced.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from aitopsy.board.connection import connect, immediate
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError, PolicyBlockedError, UsageError
from aitopsy.evidence.compaction import STATUS_FLAGS, TOOL_ID_KEYS
from aitopsy.evidence.projection import ResolvedSpan, resolve_span_ref
from aitopsy.evidence.status import TOOL_STATUS_KEY, typed_status
from aitopsy.policy import POLICY_VERSION
from aitopsy.policy.taint import TaintLabel, flow_violation, lane_of

HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS projection_evidence_versions (
    pin_hash TEXT PRIMARY KEY NOT NULL,
    conv_id TEXT NOT NULL,
    header_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS projection_evidence_turns (
    pin_hash TEXT NOT NULL REFERENCES projection_evidence_versions(pin_hash),
    turn_index INTEGER NOT NULL,
    turn_json TEXT NOT NULL,
    PRIMARY KEY (pin_hash, turn_index)
);
"""
_PIN_STATUSES = ("FROZEN", "RUNNING", "COMPLETED", "FAILED")
PIN_BATCH_ITEMS = 64  # conversations per pin transaction
PIN_BATCH_BYTES = 8 * 1024 * 1024  # frozen JSON per pin transaction (one chat may exceed it)
STATUS_TURNS = frozenset({"tool_call", "tool_result"})
CALL_TURN_KEY = "call_turn"
META_KEYS = ("exit_code", *STATUS_FLAGS, TOOL_STATUS_KEY, *TOOL_ID_KEYS)


class HistoricalEvidenceUnavailable(InvariantError):
    """A pre-pin run's evidence was overwritten before it could be frozen."""

    code = "historical_evidence_unavailable"


def ensure_history_schema(proj: sqlite3.Connection) -> None:
    """Create the history tables (an explicit DDL call: ``executescript`` commits first)."""
    proj.executescript(HISTORY_SCHEMA)


def _history_ready(proj: sqlite3.Connection) -> None:
    """History tables for a pin write on a projection connection with no open transaction.

    Pending writes on the *projection* connection are the very state a pin is built from,
    so they are committed first, explicitly, exactly as the schema statement always did
    before (``executescript`` commits): a pin can never reference content a caller later
    rolls back. The board connection's transaction is never committed here (references
    are written in a nested savepoint when the caller holds one).
    """
    if proj.in_transaction:
        proj.commit()
    if not _has_history_tables(proj):
        proj.executescript(HISTORY_SCHEMA)


def pin_meta(raw: Any) -> dict[str, Any]:
    """The allowlisted, typed status of one turn (``{}`` when none is valid).

    Reads ``events.meta_json`` (or a pinned ``meta``) through the shared typed reader:
    an ``int`` exit code within 32 bits (``bool`` is not a code), booleans only for the
    flags, a fixed status category and ids matching a bounded token pattern. Commands,
    paths, tool names, payloads and every other key are dropped.
    """
    if not isinstance(raw, Mapping):
        return {}
    out = {k: v for k, v in typed_status({k: raw[k] for k in META_KEYS if k in raw}).items()
           if k in META_KEYS}
    code = raw.get("exit_code")
    if "exit_code" in out and not (isinstance(code, int) and not isinstance(code, bool)):
        out.pop("exit_code")  # a pinned status is exact: no string or float coercion
    return out


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def pin_hash_of(header_json: str, turn_jsons: Sequence[str]) -> str:
    body = header_json + "\n" + "\n".join(turn_jsons)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _segment_revision(conn: sqlite3.Connection, run_id: str, conv_id: str) -> str | None:
    row = conn.execute(
        "SELECT MIN(source_rev), MAX(source_rev) FROM segment_ledger WHERE run_id = ? "
        "AND conv_id = ?", (run_id, conv_id),
    ).fetchone()
    return None if row is None or row[0] is None or row[0] != row[1] else str(row[0])


def build_pin(
    conn: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str,
    *, expected_revision: str | None = None,
) -> tuple[str, str, list[str], dict[str, Any]] | None:
    """``(pin_hash, header_json, turn_jsons, header)`` from the live projection, or ``None``.

    ``None`` when the conversation has no projected rows, its rows straddle several
    revisions, or the live revision differs from ``expected_revision``.
    """
    rows = proj.execute(
        "SELECT event_id, turn_index, author_kind, message_kind, span_ref, project_id, "
        "privacy_lane, source_revision, policy_version, text FROM projection_turns "
        "WHERE conv_id = ? ORDER BY turn_index", (conv_id,),
    ).fetchall()
    if not rows:
        return None
    revisions = {str(r[7]) for r in rows}
    if len(revisions) != 1:
        return None
    revision = next(iter(revisions))
    if expected_revision is not None and revision != expected_revision:
        return None
    events = {
        str(e[0]): (e[1], e[2]) for e in conn.execute(
            "SELECT event_id, trust_tier, ts FROM events WHERE conv_id = ?", (conv_id,))
    }
    status = _turn_status(conn, conv_id, rows, revision)
    turns = []
    for r in rows:
        trust, ts = events.get(str(r[0]), (None, None))
        text = str(r[9])
        turn: dict[str, Any] = {
            "author_kind": str(r[2]), "event_id": str(r[0]), "message_kind": str(r[3] or "text"),
            "span_ref": str(r[4]), "text": text,
            "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "trust_tier": trust, "ts": ts, "turn_index": int(r[1]),
        }
        if status.get(int(r[1])):
            turn["meta"] = status[int(r[1])]  # new key only where a typed status exists
        turns.append(canonical_json(turn))
    projects = sorted({str(r[5]) for r in rows if r[5]})
    episodes = sorted(
        [int(e[0]), int(e[1])] for e in conn.execute(
            "SELECT turn_start, turn_end FROM episodes WHERE conv_id = ?", (conv_id,))
    )
    header = {
        "conv_id": conv_id, "source_revision": revision,
        "project_key": projects[0] if len(projects) == 1 else None,
        "privacy_lane": PrivacyLane.strictest(*(lane_of(r[6]) for r in rows)).value,
        "policy_version": str(rows[0][8] or POLICY_VERSION), "turn_count": len(rows),
        "episodes": episodes,
    }
    header_json = canonical_json(header)
    return pin_hash_of(header_json, turns), header_json, turns, header


def _turn_status(conn: sqlite3.Connection, conv_id: str, rows: Sequence[Any],
                 revision: str) -> dict[int, dict[str, Any]]:
    """``turn -> pin meta`` for the tool turns of one projected version.

    Bound only while the board's conversation still sits on ``revision`` (events and
    snapshot are replaced together) and only for an event row matching the projected
    turn's id, conversation and index; otherwise no status (never a borrowed one).
    """
    tools = {str(r[0]): int(r[1]) for r in rows if str(r[2]) in STATUS_TURNS and r[0]}
    if not tools:
        return {}
    try:
        live = conn.execute("SELECT snapshot_id FROM conversations WHERE conv_id = ?",
                            (conv_id,)).fetchone()
        if live is None or str(live[0]) != revision:
            return {}
        found: dict[int, dict[str, Any]] = {}
        ids = sorted(tools)
        for start in range(0, len(ids), 400):
            chunk = ids[start:start + 400]
            marks = ",".join("?" * len(chunk))
            for event_id, ev_conv, turn, raw in conn.execute(
                f"SELECT event_id, conv_id, turn_index, meta_json FROM events "
                f"WHERE event_id IN ({marks})", chunk,
            ):
                idx = tools.get(str(event_id))
                if idx is None or ev_conv != conv_id or turn is None or int(turn) != idx:
                    continue
                try:
                    meta = pin_meta(json.loads(raw or "{}"))
                except (TypeError, ValueError):
                    continue
                if meta:
                    found[idx] = meta
    except sqlite3.Error:
        return {}  # e.g. an old board that recorded no status: keep the legacy pin exactly
    kinds = {int(r[1]): str(r[2]) for r in rows}
    _pair_calls(found, kinds)
    return found


def _pair_calls(found: dict[int, dict[str, Any]], kinds: Mapping[int, str]) -> None:
    """Reference each result's one unambiguous, visible, earlier ``tool_call`` turn."""
    calls: dict[str, list[int]] = {}
    results: dict[str, list[int]] = {}
    for idx, meta in found.items():
        side = calls if kinds.get(idx) == "tool_call" else (
            results if kinds.get(idx) == "tool_result" else None)
        if side is None:
            continue
        for key in TOOL_ID_KEYS:
            value = meta.get(key)
            if isinstance(value, str):
                side.setdefault(value, [])
                if idx not in side[value]:
                    side[value].append(idx)
    for value, ends in results.items():
        starts = calls.get(value, [])
        if len(ends) != 1 or len(starts) != 1:
            continue  # a reused or unknown id pairs nothing
        call, result = starts[0], ends[0]
        if call < result and found.get(call, {}).get("hidden") is not True:
            found[result][CALL_TURN_KEY] = call


def _built_bytes(built: tuple[str, str, list[str], dict[str, Any]]) -> int:
    return len(built[1]) + sum(len(t) for t in built[2])


def _complete(proj: sqlite3.Connection, pin: str) -> bool:
    """The stored version re-hashes to ``pin`` with every turn digest intact."""
    try:
        load_pin(proj, pin)
    except (InvariantError, ValueError, TypeError, KeyError, sqlite3.Error):
        return False
    return True


def _write_pins(
    conn: sqlite3.Connection, proj: sqlite3.Connection,
    batch: Sequence[tuple[str, str, tuple[str, str, list[str], dict[str, Any]]]],
) -> int:
    """Store one bounded batch: content, proof, then board references. Returns references.

    The content commits in one projection transaction first. Each version is then
    re-verified from the stored rows (a pre-existing partial or tampered copy is never
    certified), and only verified versions are referenced, in one board transaction.
    """
    if not batch:
        return 0
    if proj.in_transaction:
        raise InvariantError("evidence pins need committed content: the projection "
                             "connection already has an open transaction")
    fresh: set[str] = set()
    with immediate(proj):
        for pin, header_json, turns, _header in {b[2][0]: b[2] for b in batch}.values():
            conv_id = json.loads(header_json)["conv_id"]
            before = proj.total_changes
            proj.execute(
                "INSERT OR IGNORE INTO projection_evidence_versions (pin_hash, conv_id, "
                "header_json) VALUES (?,?,?)", (pin, conv_id, header_json),
            )
            proj.executemany(
                "INSERT OR IGNORE INTO projection_evidence_turns (pin_hash, turn_index, "
                "turn_json) VALUES (?,?,?)",
                [(pin, json.loads(t)["turn_index"], t) for t in turns],
            )
            if proj.total_changes - before == 1 + len(turns):
                fresh.add(pin)  # every row is exactly what was hashed, under the write lock
    # A version that was (even partly) already stored is re-verified from its rows.
    proven = fresh | {pin for pin in {b[2][0] for b in batch} - fresh if _complete(proj, pin)}
    rows = [(run_id, conv_id, built[0], built[3]["source_revision"], built[3]["project_key"],
             built[3]["privacy_lane"], int(built[3]["turn_count"]))
            for run_id, conv_id, built in batch if built[0] in proven]
    if rows:
        with immediate(conn):
            conn.executemany(
                "INSERT OR IGNORE INTO run_evidence_pins (run_id, conv_id, pin_hash, "
                "source_revision, project_key, privacy_lane, turn_count) "
                "VALUES (?,?,?,?,?,?,?)", rows,
            )
    return len(rows)


def _store_pin(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, conv_id: str,
    built: tuple[str, str, list[str], dict[str, Any]],
) -> None:
    """Store one conversation's pin (a batch of one; kept for existing callers)."""
    _write_pins(conn, proj, [(run_id, conv_id, built)])


class _PinBatch:
    """Accumulate built pins and flush at :data:`PIN_BATCH_ITEMS` / :data:`PIN_BATCH_BYTES`."""

    def __init__(self, conn: sqlite3.Connection, proj: sqlite3.Connection, *,
                 items: int = PIN_BATCH_ITEMS, max_bytes: int = PIN_BATCH_BYTES) -> None:
        self.conn, self.proj = conn, proj
        self.items, self.max_bytes = max(1, items), max(1, max_bytes)
        self.pending: list[tuple[str, str, tuple[str, str, list[str], dict[str, Any]]]] = []
        self.size = 0
        self.referenced = 0
        self._sizes: dict[str, int] = {}

    def add(self, run_id: str, conv_id: str,
            built: tuple[str, str, list[str], dict[str, Any]]) -> None:
        extra = 0 if built[0] in self._sizes else _built_bytes(built)
        if self.pending and (len(self.pending) >= self.items
                             or self.size + extra > self.max_bytes):
            self.flush()
            extra = _built_bytes(built)
        self.pending.append((run_id, conv_id, built))
        if built[0] not in self._sizes:
            self._sizes[built[0]] = extra
            self.size += extra

    def flush(self) -> None:
        batch, self.pending, self.size, self._sizes = self.pending, [], 0, {}
        self.referenced += _write_pins(self.conn, self.proj, batch)


def _run_revisions(conn: sqlite3.Connection, run_id: str) -> dict[str, str | None]:
    """``conv -> frozen revision`` for a whole run in one read (``None``: not one revision)."""
    out: dict[str, str | None] = {}
    for conv, low, high in conn.execute(
        "SELECT conv_id, MIN(source_rev), MAX(source_rev) FROM segment_ledger WHERE run_id = ? "
        "GROUP BY conv_id", (run_id,),
    ):
        out[str(conv)] = None if low is None or low != high else str(low)
    return out


def pin_run_evidence(conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, *,
                     batch_items: int = PIN_BATCH_ITEMS,
                     batch_bytes: int = PIN_BATCH_BYTES) -> int:
    """Pin every not-yet-pinned projected chat of ``run_id`` at its frozen revision.

    Written in bounded batches (see the module docstring); returns the references made.
    Idempotent: a retry of a partial run only adds the missing references. A chat the run
    deliberately did not read (``withheld:<reason>``) is never pinned: what an earlier run
    recorded for the conversation is not evidence of this one.
    """
    _history_ready(proj)
    todo = conn.execute(
        "SELECT c.conv_id FROM chat_ledger c WHERE c.run_id = ? AND NOT EXISTS "
        "(SELECT 1 FROM run_evidence_pins p WHERE p.run_id = c.run_id AND p.conv_id = c.conv_id) "
        "AND (c.reason IS NULL OR substr(c.reason, 1, 9) <> 'withheld:') "
        "ORDER BY c.conv_id", (run_id,),
    ).fetchall()
    if not todo:
        return 0
    revisions = _run_revisions(conn, run_id)
    batch = _PinBatch(conn, proj, items=batch_items, max_bytes=batch_bytes)
    for (conv_id,) in todo:
        built = build_pin(conn, proj, str(conv_id),
                          expected_revision=revisions.get(str(conv_id)))
        if built is not None:
            batch.add(run_id, str(conv_id), built)
    batch.flush()
    return batch.referenced


def _unpinned_pairs(
    conn: sqlite3.Connection, *, conv_ids: Sequence[str] | None = None,
    run_ids: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Every ``(run_id, conv_id)`` ledger pair of a pinnable run that has no pin yet.

    Pairs are selected per conversation, never per run: a run that already pinned some
    conversations still gets its remaining conversations pinned.
    """
    marks = ",".join("?" * len(_PIN_STATUSES))
    base = (
        "SELECT c.run_id, c.conv_id FROM chat_ledger c JOIN runs r ON r.run_id = c.run_id "
        f"WHERE r.status IN ({marks}) AND NOT EXISTS (SELECT 1 FROM run_evidence_pins p "
        "WHERE p.run_id = c.run_id AND p.conv_id = c.conv_id)"
    )
    filters: list[tuple[str, list[str]]] = []
    if conv_ids is not None:
        filters.append(("c.conv_id", sorted(set(conv_ids))))
    if run_ids is not None:
        filters.append(("c.run_id", sorted(set(run_ids))))
    if not filters:
        return [(str(r[0]), str(r[1])) for r in conn.execute(
            base + " ORDER BY c.run_id, c.conv_id", _PIN_STATUSES)]
    column, values = filters[0]
    extra = filters[1] if len(filters) > 1 else None
    out: list[tuple[str, str]] = []
    for i in range(0, len(values), 400):
        batch = values[i : i + 400]
        sql = base + f" AND {column} IN ({','.join('?' * len(batch))})"
        params: list[str] = [*_PIN_STATUSES, *batch]
        if extra is not None:
            sql += f" AND {extra[0]} IN ({','.join('?' * len(extra[1]))})"
            params += extra[1]
        out.extend((str(r[0]), str(r[1])) for r in conn.execute(sql, params))
    return sorted(set(out))


def pin_pairs(
    conn: sqlite3.Connection, proj: sqlite3.Connection, pairs: Iterable[tuple[str, str]],
    *, dry_run: bool = False,
) -> dict[str, int]:
    """Pin each ``(run_id, conv_id)`` whose frozen revision still matches the projection.

    Returns counters: ``pinned``, ``no_frozen_revision`` (segments straddle revisions or
    predate revision pinning) and ``revision_drift`` (the live projection moved on, or
    the conversation is not projected): overwritten text is never certified.
    """
    stats = {"pinned": 0, "no_frozen_revision": 0, "revision_drift": 0}
    if not dry_run:
        _history_ready(proj)
    writer = None if dry_run else _PinBatch(conn, proj)
    # Group versions by conversation and release large payloads after each batch.
    previous = None
    built = None
    for run_id, conv_id in sorted(pairs, key=lambda pair: (pair[1], pair[0])):
        expected = _segment_revision(conn, run_id, conv_id)
        if expected is None:
            stats["no_frozen_revision"] += 1
            continue  # no frozen revision to prove the live text against
        key = (conv_id, expected)
        if key != previous:
            built = build_pin(conn, proj, conv_id, expected_revision=expected)
            previous = key
        if built is None:
            stats["revision_drift"] += 1
            continue
        if writer is not None:
            writer.add(run_id, conv_id, built)
        else:
            stats["pinned"] += 1
    if writer is not None:
        writer.flush()
        stats["pinned"] = writer.referenced
    return stats


def pin_prior_runs(
    conn: sqlite3.Connection, proj: sqlite3.Connection, conv_ids: Iterable[str]
) -> int:
    """Before overwriting ``conv_ids`` in the projection, pin every earlier run still
    matching it (per unpinned ``(run_id, conv_id)`` pair, never skipping a whole run)."""
    wanted = sorted(set(conv_ids))
    if not wanted:
        return 0
    pairs = _unpinned_pairs(conn, conv_ids=wanted)
    if not pairs:
        return 0
    return pin_pairs(conn, proj, pairs)["pinned"]


def pin_runs(
    conn: sqlite3.Connection, proj: sqlite3.Connection, *,
    run_ids: Sequence[str] | None = None, dry_run: bool = False,
) -> dict[str, Any]:
    """Freeze pins for every unpinned conversation of ``run_ids`` (default: all runs)."""
    pairs = _unpinned_pairs(conn, run_ids=run_ids)
    stats = pin_pairs(conn, proj, pairs, dry_run=dry_run)
    runs = sorted({r for r, _ in pairs})
    return {"dry_run": dry_run, "runs": runs, "candidates": len(pairs), **stats}


def pin_row(conn: sqlite3.Connection, run_id: str, conv_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT pin_hash, source_revision, project_key, privacy_lane, turn_count "
        "FROM run_evidence_pins WHERE run_id = ? AND conv_id = ?", (run_id, conv_id),
    ).fetchone()


def _has_history_tables(proj: sqlite3.Connection) -> bool:
    row = proj.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('projection_evidence_versions', 'projection_evidence_turns')"
    ).fetchone()
    return bool(row and int(row[0]) == 2)


def load_pin(
    proj: sqlite3.Connection, pin: str
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Read and SHA-256 verify ``pin`` without DDL (safe on read-only projections)."""
    if not _has_history_tables(proj):
        raise InvariantError("projection history tables are missing", details={"pin": pin})
    row = proj.execute("SELECT header_json FROM projection_evidence_versions WHERE pin_hash = ?",
                       (pin,)).fetchone()
    if row is None:
        raise InvariantError(f"missing pinned evidence version {pin}", details={"pin": pin})
    rows = proj.execute(
        "SELECT turn_index, turn_json FROM projection_evidence_turns WHERE pin_hash = ? "
        "ORDER BY turn_index", (pin,),
    ).fetchall()
    if pin_hash_of(str(row[0]), [str(r[1]) for r in rows]) != pin:
        raise InvariantError("pinned evidence version hash mismatch", details={"pin": pin})
    header = json.loads(row[0])
    if not isinstance(header, dict):
        raise InvariantError("malformed pinned evidence header", details={"pin": pin})
    turns: dict[int, dict[str, Any]] = {}
    for r in rows:
        idx = int(r[0])
        turn = json.loads(r[1])
        thash = hashlib.sha256(str(turn["text"]).encode("utf-8")).hexdigest()
        if int(turn["turn_index"]) != idx or turn.get("text_hash") != thash:
            raise InvariantError("pinned turn digest mismatch", details={"pin": pin, "turn": idx})
        turns[idx] = turn
    if len(turns) != int(header.get("turn_count", -1)):
        raise InvariantError("pinned turn count mismatch", details={"pin": pin})
    return header, turns


def pinned_turns(proj: sqlite3.Connection, pin: str) -> dict[int, dict[str, Any]]:
    return load_pin(proj, pin)[1]


# A pinned version backs many spans (one long conversation can back hundreds), and
# ``verify`` resolves every artifact and candidate span. Re-hashing the whole version per
# span made verification of a fully pinned corpus scale with spans x conversation length,
# so a version's full SHA-256 check is remembered per connection while the projection is
# unchanged. Any write through the connection (``total_changes``) or commit by another
# connection (``PRAGMA data_version``) changes the stamp and drops the memo, and failures
# are never remembered, so tampering is still detected. ``sqlite3.Connection`` cannot be
# weak-referenced: the memo holds the connection itself, which keeps ``id()`` unique.
_MEMO_LOCK = threading.Lock()
_MEMO_CONNECTIONS = 4
_MEMO_PINS = 24_000


class _Verified(NamedTuple):
    header: dict[str, Any]
    authors: Mapping[int, str]
    thinking: frozenset[int]
    status: Mapping[int, Mapping[str, Any]] = MappingProxyType({})


_MemoValue = tuple[sqlite3.Connection, tuple[int, int], OrderedDict[str, _Verified]]
_MEMO: OrderedDict[int, _MemoValue] = OrderedDict()


def clear_memo(proj: sqlite3.Connection) -> None:
    with _MEMO_LOCK:
        _MEMO.pop(id(proj), None)


@contextmanager
def projection_reader(path: Path) -> Iterator[sqlite3.Connection | None]:
    """Reuse a single read-only connection for a batch. Dispose of its verified cache."""
    if not path.is_file():
        yield None
        return
    proj = connect(path, readonly=True)
    try:
        yield proj
    finally:
        clear_memo(proj)
        proj.close()


def _projection_stamp(proj: sqlite3.Connection) -> tuple[int, int] | None:
    try:
        row = proj.execute("PRAGMA data_version").fetchone()
        return int(proj.total_changes), int(row[0])
    except (sqlite3.Error, TypeError, ValueError):
        return None


def _verified(proj: sqlite3.Connection, pin: str) -> _Verified:
    stamp = _projection_stamp(proj)
    with _MEMO_LOCK:
        entry = _MEMO.get(id(proj))
        if stamp is not None and entry and entry[0] is proj and entry[1] == stamp:
            values = entry[2]
            if pin in values:
                values.move_to_end(pin)
                _MEMO.move_to_end(id(proj))
                return values[pin]
    header, turns = load_pin(proj, pin)
    status = {i: meta for i, meta in ((i, _read_meta(t, turns)) for i, t in turns.items())
              if meta}
    result = _Verified(
        header, MappingProxyType({i: str(t["author_kind"]) for i, t in turns.items()}),
        frozenset(i for i, t in turns.items() if t.get("message_kind") == "thinking"),
        MappingProxyType({i: MappingProxyType(meta) for i, meta in status.items()}),
    )
    if stamp is None or _projection_stamp(proj) != stamp:
        raise InvariantError("projection changed during verification", details={"pin": pin})
    # A rollback to a savepoint can undo the very edit we just verified
    # without changing either part of the stamp. Never publish that result
    # to the memo. Connections that have only read still get the fast path.
    if proj.in_transaction and proj.total_changes:
        return result
    with _MEMO_LOCK:
        entry = _MEMO.get(id(proj))
        values = (entry[2] if entry and entry[0] is proj and entry[1] == stamp
                  else OrderedDict())
        values[pin] = result
        while len(values) > _MEMO_PINS:
            values.popitem(last=False)
        _MEMO[id(proj)] = (proj, stamp, values)
        _MEMO.move_to_end(id(proj))
        while len(_MEMO) > _MEMO_CONNECTIONS:
            _MEMO.popitem(last=False)
    return result


def verified_pin_header(proj: sqlite3.Connection, pin: str) -> dict[str, Any]:
    """The memo is shared. Never give callers its mutable header or episode bounds."""
    return deepcopy(_verified(proj, pin).header)


def check_binding(header: dict[str, Any], row: sqlite3.Row, conv_id: str) -> None:
    """The board's lookup columns must agree with the digest-verified header."""
    fields = ("source_revision", "project_key", "privacy_lane", "turn_count")
    if header.get("conv_id") != conv_id or any(
        key not in header or header[key] != row[key] for key in fields
    ):
        raise InvariantError("pinned evidence metadata mismatch", details={"conv_id": conv_id})


def pinned_turn_range(proj: sqlite3.Connection, pin: str, start: int, end: int, *,
                      binding: tuple[sqlite3.Row, str] | None = None) -> list[dict[str, Any]]:
    """Only return the selected turns if the whole version stayed intact during the read."""
    stamp = _projection_stamp(proj)
    summary = _verified(proj, pin)
    if binding:
        check_binding(summary.header, *binding)
    out: list[dict[str, Any]] = []
    for idx, raw in proj.execute(
        "SELECT turn_index, turn_json FROM projection_evidence_turns WHERE pin_hash = ? "
        "AND turn_index BETWEEN ? AND ? ORDER BY turn_index", (pin, start, end),
    ):
        turn = json.loads(raw)
        thash = hashlib.sha256(str(turn["text"]).encode("utf-8")).hexdigest()
        if int(turn["turn_index"]) != int(idx) or turn.get("text_hash") != thash:
            raise InvariantError("pinned turn digest mismatch",
                                 details={"pin": pin, "turn": int(idx)})
        out.append(turn)
    if stamp is None or _projection_stamp(proj) != stamp:
        raise InvariantError("projection changed during evidence read", details={"pin": pin})
    return out


def verify_pin(proj: sqlite3.Connection, pin: str) -> dict[str, Any] | None:
    """Recompute ``pin`` from its stored rows; the header when intact, else ``None``."""
    try:
        return verified_pin_header(proj, pin)
    except (InvariantError, ValueError, TypeError, KeyError, sqlite3.Error):
        return None


def historical_authors(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, run_id: str, conv_id: str
) -> Mapping[int, str] | None:
    """Read-only ``turn_index -> author_kind`` frozen for ``run_id`` (``None`` when unpinned).

    Remembered per pinned version while the projection is unchanged (see ``_MEMO``).
    """
    row = pin_row(conn, run_id, conv_id)
    if row is None or proj is None:
        return None
    summary = _verified(proj, str(row[0]))
    check_binding(summary.header, row, conv_id)
    return summary.authors


def _read_meta(turn: Mapping[str, Any], turns: Mapping[int, Mapping[str, Any]]
               ) -> dict[str, Any]:
    """The pinned status of a frozen tool turn, re-validated on read (``{}``: none)."""
    if str(turn.get("author_kind")) not in STATUS_TURNS:
        return {}
    out = pin_meta(turn.get("meta"))
    if not out:
        return {}
    ref = (turn.get("meta") or {}).get(CALL_TURN_KEY)
    if (isinstance(ref, int) and not isinstance(ref, bool) and ref in turns
            and ref < int(turn["turn_index"])
            and str(turns[ref].get("author_kind")) == "tool_call"):
        out[CALL_TURN_KEY] = ref
    return out


def historical_status(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, run_id: str, conv_id: str,
    *, suppressed: SuppressionIndex | None = None,
) -> Mapping[int, Mapping[str, Any]] | None:
    """Read-only ``turn_index -> status`` exactly as ``run_id`` froze it (``None``: unpinned).

    Only what the digest-verified pin holds: a pin written before statuses were frozen
    (or for a source whose events had already moved on) returns no status for its turns
    -- unknown, never re-derived from live ``events``. ``call_turn`` names the pinned
    ``tool_call`` turn whose (sanitized) text is the command a result belongs to.
    """
    row = pin_row(conn, run_id, conv_id)
    if row is None or proj is None:
        return None
    summary = _verified(proj, str(row[0]))
    check_binding(summary.header, row, conv_id)
    if not summary.status:
        return summary.status
    # Use the request's index for copied prefixes and pre-upgrade holds as
    # well as explicit ranges. A blocked call cannot be named by a result.
    if suppressed is None:
        suppressed = SuppressionIndex.load(conn)
    blocks = suppressed.ranges.get(conv_id)
    if not blocks:
        return summary.status

    def blocked(turn: int) -> bool:
        return any(start == -1 or start <= turn <= end for start, end in blocks)

    out: dict[int, Mapping[str, Any]] = {}
    for turn, meta in summary.status.items():
        if blocked(turn):
            continue  # suppressed evidence discloses nothing, its status included
        ref = meta.get(CALL_TURN_KEY)
        if isinstance(ref, int) and blocked(ref):
            meta = MappingProxyType({k: v for k, v in meta.items() if k != CALL_TURN_KEY})
        out[turn] = meta
    return MappingProxyType(out)


def thinking_turns(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, conv_id: str
) -> frozenset[int]:
    row = pin_row(conn, run_id, conv_id)
    if row is None:
        return frozenset(r[0] for r in proj.execute(
            "SELECT turn_index FROM projection_turns WHERE conv_id=? AND message_kind='thinking'",
            (conv_id,),
        ))
    summary = _verified(proj, str(row[0]))
    check_binding(summary.header, row, conv_id)
    return summary.thinking


def _live_lanes(proj: sqlite3.Connection, ref: SpanRef) -> list[sqlite3.Row]:
    return proj.execute(
        "SELECT project_id, privacy_lane, source_revision FROM projection_turns "
        "WHERE conv_id = ? AND turn_index BETWEEN ? AND ?",
        (ref.conv_id, ref.turn_start, ref.turn_end),
    ).fetchall()


def _deny(lane: PrivacyLane, project: str | None, *, to_lane: PrivacyLane,
          to_project: str | None, ref: SpanRef) -> None:
    rule = flow_violation(TaintLabel(lane, project), destination_lane=to_lane,
                          destination_project=to_project)
    if rule is not None:
        raise PolicyBlockedError(
            f"span {ref.format()} is outside the requester's compartment ({rule})",
            details={"rule": rule, "span_ref": ref.format()},
        )


def resolve_run_span(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, ref: str | SpanRef,
    *, project_key: str | None, lane: PrivacyLane,
) -> ResolvedSpan:
    """Resolve ``ref`` as frozen by ``run_id`` (pinned), or live when provably unchanged."""
    span = ref if isinstance(ref, SpanRef) else SpanRef.parse(ref)
    pin = pin_row(conn, run_id, span.conv_id)
    if pin is None:
        return _resolve_legacy(conn, proj, run_id, span, project_key=project_key, lane=lane)
    picked = pinned_turn_range(proj, str(pin[0]), span.turn_start, span.turn_end,
                                binding=(pin, span.conv_id))
    live = _live_lanes(proj, span)
    effective = PrivacyLane.strictest(lane_of(pin[3]), *(lane_of(r[1]) for r in live))
    _deny(effective, pin[2] or None, to_lane=lane, to_project=project_key, ref=span)
    for row in live:
        _deny(lane_of(row[1]), row[0] or None, to_lane=lane, to_project=project_key, ref=span)
    expected = span.turn_end - span.turn_start + 1
    if len(picked) != expected:
        raise UsageError(
            f"span {span.format()} references turns outside its pinned evidence",
            details={"span_ref": span.format(), "found": len(picked), "expected": expected},
        )
    joined = "\n".join(str(t["text"]) for t in picked)
    if not span.verify(joined):
        raise InvariantError(f"span {span.format()} digest mismatch against pinned evidence",
                             details={"span_ref": span.format(), "run_id": run_id})
    return ResolvedSpan(
        span_ref=span, text=joined[span.char_start : span.char_end],
        project_id=pin[2] or None, privacy_lane=effective,
        author_kinds=tuple(AuthorKind(str(t["author_kind"])) for t in picked),
        message_kinds=tuple(str(t["message_kind"] or "text") for t in picked),
        frozen_dates=tuple(str(t["ts"]) for t in picked if t.get("ts")),
        complete_turn=(len(picked) == 1
                       and joined[span.char_start:span.char_end].strip() == joined.strip()),
        context=joined,
    )


def _resolve_legacy(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, span: SpanRef,
    *, project_key: str | None, lane: PrivacyLane,
) -> ResolvedSpan:
    frozen = _segment_revision(conn, run_id, span.conv_id)
    revisions = {str(r[2]) for r in _live_lanes(proj, span)}
    if frozen is None or revisions == {frozen}:
        return resolve_span_ref(proj, span, project_id=project_key, lane=lane)
    try:
        return resolve_span_ref(proj, span, project_id=project_key, lane=lane)
    except (InvariantError, UsageError) as exc:
        raise HistoricalEvidenceUnavailable(
            f"span {span.format()} of run {run_id} was overwritten before it was pinned",
            details={"rule": "historical_evidence_unavailable", "span_ref": span.format(),
                     "run_id": run_id, "frozen_revision": frozen,
                     "live_revisions": sorted(revisions), "cause": exc.code},
        ) from exc


__all__ = [
    "CALL_TURN_KEY",
    "HISTORY_SCHEMA",
    "META_KEYS",
    "PIN_BATCH_BYTES",
    "PIN_BATCH_ITEMS",
    "HistoricalEvidenceUnavailable",
    "build_pin",
    "canonical_json",
    "check_binding",
    "clear_memo",
    "ensure_history_schema",
    "historical_authors",
    "historical_status",
    "load_pin",
    "pin_hash_of",
    "pin_meta",
    "pin_pairs",
    "pin_prior_runs",
    "pin_row",
    "pin_run_evidence",
    "pin_runs",
    "pinned_turn_range",
    "pinned_turns",
    "projection_reader",
    "resolve_run_span",
    "thinking_turns",
    "verified_pin_header",
    "verify_pin",
]
