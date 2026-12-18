"""Sealed, read-only access to an older profile for ``aitopsy carry-withdrawals``.

Only ``<older state>/blackboard.sqlite`` is ever opened: never the older profile's
objects, projection, cache, configuration or other files. Before SQLite sees the file, a
preflight proves it is a regular, complete SQLite file without uncheckpointed ``-wal``
content or a hot rollback journal: the connection below is ``immutable``, so it would
silently ignore both, and refusing is the only honest answer. The connection then uses the
URI flags :data:`SOURCE_URI_FLAGS` (no locks, no ``-wal``/``-shm`` creation, so it also works
on a sealed read-only mount) plus :data:`SOURCE_PRAGMAS`.

Every statement executed on the older board is one of :data:`SOURCE_SQL`: SQLite schema
metadata for feature detection, and explicit identifier, reference and hash columns of the
approved suppression tables and of the rows needed to match them. No statement, title,
label, body, payload, project, cohort, path, metadata or text column is ever selected, and
there is no way to pass other SQL through this module. Values are validated and kept in
memory only; callers report closed counters, never these values.

A board without the 0.2.0 tables (:data:`CURRENT_TABLES`) was last migrated by 0.1.0
(schema 008/009); one without the index of migration 013 (:data:`UPGRADE_INDEX`) was last
migrated by 0.1.0 or by a 0.2.0 candidate (schema 010-012). Those builds replaced a
re-imported chat's events in place and never moved a recorded turn range, so once such a
chat holds a recorded source revision other than the one its events carry today, a range on
it may name the turns of an earlier version: today's hashes cannot tell. Those chats are
listed in :attr:`SourceWithdrawals.revised` and their turn hashes are never read, so every
range on them is withheld whole (conservatively) rather than anchored. Only conversation ids
are returned for this: ``pin_revisions`` and ``segment_revisions`` compare revision
identifiers inside SQLite. When the revision history is not readable from real tables, every
ranged chat of such a board is treated the same way. A board with both migrated in place:
migration 013 recorded a whole block wherever an earlier build may have shifted a range
(:mod:`aitopsy.board.withdrawal_upgrade`), and its build keeps ranges on their turns.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board.suppressions import REASONS, TARGET_KINDS, WHOLE_CONVERSATION
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError, ExitCode

SOURCE_URI_FLAGS = "mode=ro&immutable=1"
SOURCE_PRAGMAS = (
    "PRAGMA query_only = ON",
    "PRAGMA trusted_schema = OFF",
    "PRAGMA cell_size_check = ON",
)
# The complete allowlist of statements this module runs on an older board.
SOURCE_SQL: dict[str, str] = {
    "tables": "SELECT name, type FROM sqlite_master "
              "WHERE name IN (SELECT value FROM json_each(?))",
    "columns": "SELECT name FROM pragma_table_info(?)",
    "evidence_blocks": "SELECT conv_id, turn_start, turn_end, reason "
                       "FROM evidence_suppressions",
    "tombstones": "SELECT target_kind, target_id, evidence_digest, reason "
                  "FROM artifact_suppressions",
    "decision_refs": "SELECT decision_id, span_refs_json FROM decision_records "
                     "WHERE decision_id IN (SELECT value FROM json_each(?))",
    "artifact_refs": "SELECT artifact_id, span_ref FROM artifact_evidence "
                     "WHERE verified = 1 AND artifact_id IN (SELECT value FROM json_each(?))",
    "conversations": "SELECT conv_id, store_id, native_id FROM conversations "
                     "WHERE conv_id IN (SELECT value FROM json_each(?))",
    "members": "SELECT conv_id, store_id, native_hash FROM source_chat_members "
               "WHERE conv_id IN (SELECT value FROM json_each(?))",
    "stores": "SELECT store_id, adapter_id FROM source_stores "
              "WHERE store_id IN (SELECT value FROM json_each(?))",
    "events": "SELECT conv_id, turn_index, text_hash FROM events "
              "WHERE conv_id IN (SELECT value FROM json_each(?))",
    # 0.1.0 boards only: ranged chats with a frozen revision other than today's events'.
    "pin_revisions": "SELECT DISTINCT p.conv_id FROM run_evidence_pins p "
                     "LEFT JOIN conversations c ON c.conv_id = p.conv_id "
                     "WHERE p.conv_id IN (SELECT value FROM json_each(?)) "
                     "AND p.source_revision IS NOT c.snapshot_id",
    "segment_revisions": "SELECT DISTINCT s.conv_id FROM segment_ledger s "
                         "LEFT JOIN conversations c ON c.conv_id = s.conv_id "
                         "WHERE s.conv_id IN (SELECT value FROM json_each(?)) "
                         "AND s.source_rev IS NOT NULL AND s.source_rev IS NOT c.snapshot_id",
}  # fmt: skip
REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "evidence_suppressions": ("conv_id", "turn_start", "turn_end", "reason"),
    "artifact_suppressions": ("target_kind", "target_id", "evidence_digest", "reason"),
    "artifact_evidence": ("artifact_id", "span_ref", "verified"),
    "decision_records": ("decision_id", "span_refs_json"),
    "conversations": ("conv_id", "store_id", "native_id"),
    "source_stores": ("store_id", "adapter_id"),
    "events": ("conv_id", "turn_index", "text_hash"),
}
OPTIONAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "source_chat_members": ("conv_id", "store_id", "native_hash"),  # migration 007
}
MARKER_TABLE = "schema_migrations"  # existence only: the board was made by aitopsy
# Existence only: tables of migrations 010 and 012, first shipped with 0.2.0, whose
# re-import keeps recorded ranges on their turns. A board lacking any of them as a table
# was last migrated by 0.1.0 (schema 008/009).
CURRENT_TABLES = ("decision_outcomes", "outbox_successors", "map_unit_receipts",
                  "map_candidate_omissions", "map_turn_omissions")
# Existence only: the index migration 013 adds to run_evidence_pins(conv_id,
# source_revision). Without it as an index, the board was last migrated by a build that
# never moved a range (0.1.0, or a 0.2.0 candidate at schema 010-012).
UPGRADE_INDEX = "ix_run_evidence_pins_revision"
# Revision identifiers compared on such a board (never returned, never content).
REVISION_COLUMNS: dict[str, tuple[str, ...]] = {
    "conversations": ("conv_id", "snapshot_id"),  # the revision of today's events
    "run_evidence_pins": ("conv_id", "source_revision"),  # migration 007
    "segment_ledger": ("conv_id", "source_rev"),  # migration 005
}

MAX_ROWS = 5_000_000  # rows read from one older board, across every query
MAX_TURN = 10_000_000
MAX_ID = 512
MAX_REFS_JSON = 1 << 20
BATCH = 500
_SQLITE_MAGIC = b"SQLite format 3\x00"
_JOURNAL_MAGIC = bytes.fromhex("d9d505f920a163d7")
_HASH = re.compile(r"[0-9a-f]{64}")
_DERIVED = re.compile(r"(?:~[0-9a-f]{12})+$")
MEMORY_MAP_PREFIX = "ar_mm_"

# Closed error set: fixed messages, empty details, never a path, id or raw error.
_ERRORS: dict[str, tuple[ExitCode, str]] = {
    "carry_source_missing": (
        ExitCode.USAGE, "--from-state must name an older aitopsy state directory that holds "
                        "its board"),
    "carry_source_unsafe": (
        ExitCode.POLICY, "the older board or one of its sidecars is not a regular file"),
    "carry_source_unreadable": (
        ExitCode.VERIFICATION, "the older board is not a complete, readable SQLite database"),
    "carry_source_unsupported": (
        ExitCode.USAGE, "the older board lacks the suppression tables or columns this command "
                        "reads (it predates migration 008 or is not an aitopsy board)"),
    "carry_source_pending": (
        ExitCode.VERIFICATION, "the older board has uncheckpointed WAL content or a hot "
                               "journal; checkpoint a copy of the older state as the "
                               "carry-withdrawals guide describes and pass that copy to "
                               "--from-state"),
    "carry_source_changed": (
        ExitCode.RETRYABLE, "the older board changed while it was read; make sure nothing "
                            "uses it and retry"),
    "carry_source_too_large": (
        ExitCode.POLICY, "the older board holds more rows than one carry-withdrawals pass "
                         "reads"),
    "carry_target_missing": (
        ExitCode.USAGE, "the target state has no board; plan a fresh profile with "
                        "`aitopsy plan-run` first"),
    "carry_target_unsafe": (
        ExitCode.POLICY, "the target board or one of its sidecars is not a regular file"),
    "carry_target_unreadable": (
        ExitCode.VERIFICATION, "the target board is not a complete, readable SQLite database"),
    "carry_target_unsupported": (
        ExitCode.USAGE, "the target board was not planned by this build (schema mismatch); "
                        "plan a fresh profile with this build"),
    "carry_target_busy": (
        ExitCode.RETRYABLE, "the target board is in use or holds uncheckpointed changes; "
                            "stop other aitopsy processes on it and retry"),
    "carry_target_not_fresh": (
        ExitCode.POLICY, "the target is not a fresh planned collection: work was claimed, "
                         "mapped, delivered, applied, reported or curated there; carry "
                         "withdrawals into a fresh profile right after `aitopsy plan-run`"),
    "carry_same_board": (
        ExitCode.USAGE, "the older state and the target are the same board, or the target "
                        "lies inside the older state directory"),
    "carry_commit_needs_state_dir": (
        ExitCode.USAGE, "--commit needs an explicit --state-dir naming the fresh target "
                        "profile"),
    "carry_failed": (
        ExitCode.INTERNAL, "carry-withdrawals failed unexpectedly; nothing was recorded"),
}
ERROR_CODES = tuple(_ERRORS)


class CarryError(AitopsyError):
    """One fixed, input-free failure of ``carry-withdrawals`` (see :data:`ERROR_CODES`)."""

    def __init__(self, code: str) -> None:
        exit_code, message = _ERRORS[code]
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


# -- preflight ------------------------------------------------------------------------
def _stat_key(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _check_header(path: Path, size: int, role: str) -> None:
    """Reject non-SQLite, truncated or partial files before SQLite opens them."""
    try:
        with path.open("rb") as handle:
            head = handle.read(100)
    except OSError as exc:
        raise CarryError(f"carry_{role}_unreadable") from exc
    if len(head) < 100 or head[:16] != _SQLITE_MAGIC:
        raise CarryError(f"carry_{role}_unreadable")
    raw_page = int.from_bytes(head[16:18], "big")
    page = 65536 if raw_page == 1 else raw_page
    if page < 512 or page & (page - 1) or head[21:24] != b"\x40\x20\x20":
        raise CarryError(f"carry_{role}_unreadable")
    if size < page or size % page:
        raise CarryError(f"carry_{role}_unreadable")
    counter, pages = int.from_bytes(head[24:28], "big"), int.from_bytes(head[28:32], "big")
    valid_for = int.from_bytes(head[92:96], "big")
    if pages and counter == valid_for and pages * page > size:
        raise CarryError(f"carry_{role}_unreadable")  # truncated or partially copied


def _journal_hot(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(8) == _JOURNAL_MAGIC
    except OSError:
        return True  # cannot prove it is cold


def pending_sidecar(board: Path, role: str) -> bool:
    """True when ``-wal`` holds content or ``-journal`` is hot (never opens the board)."""
    for suffix in ("-wal", "-journal"):
        side = Path(f"{board}{suffix}")
        try:
            st = os.lstat(side)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CarryError(f"carry_{role}_unsafe") from exc
        if not stat.S_ISREG(st.st_mode):
            raise CarryError(f"carry_{role}_unsafe")
        if st.st_size == 0:
            continue
        if suffix == "-wal" or _journal_hot(side):
            return True
    return False


def preflight(board: Path, role: str) -> tuple[Path, tuple[int, int, int, int]]:
    """Resolve and vet one board file; returns its real path and stat identity."""
    try:
        real = board.resolve(strict=True)
        st = os.stat(real)
    except (OSError, RuntimeError) as exc:
        raise CarryError(f"carry_{role}_missing") from exc
    if not stat.S_ISREG(st.st_mode):
        raise CarryError(f"carry_{role}_unsafe")
    _check_header(real, st.st_size, role)
    if pending_sidecar(real, role):
        raise CarryError("carry_source_pending" if role == "source" else "carry_target_busy")
    return real, _stat_key(st)


@dataclass(slots=True)
class SealedBoard:
    """An ``immutable`` read-only connection plus the identity it was opened against."""

    path: Path
    conn: sqlite3.Connection
    key: tuple[int, int, int, int]
    role: str

    @classmethod
    def open(cls, board: Path, *, role: str) -> SealedBoard:
        real, key = preflight(board, role)
        try:
            conn = sqlite3.connect(f"{real.as_uri()}?{SOURCE_URI_FLAGS}", uri=True,
                                   isolation_level=None)
        except sqlite3.Error as exc:
            raise CarryError(f"carry_{role}_unreadable") from exc
        try:
            for pragma in SOURCE_PRAGMAS:
                conn.execute(pragma)
        except sqlite3.Error as exc:
            conn.close()
            raise CarryError(f"carry_{role}_unreadable") from exc
        return cls(real, conn, key, role)

    def verify_unchanged(self) -> None:
        """Fail when the file or its sidecars changed while this reader used them."""
        try:
            now = _stat_key(os.stat(self.path))
        except OSError as exc:
            raise CarryError(f"carry_{self.role}_unreadable") from exc
        if now != self.key or pending_sidecar(self.path, self.role):
            raise CarryError("carry_source_changed" if self.role == "source"
                             else "carry_target_busy")

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self.conn.close()


# -- allowlisted reads ----------------------------------------------------------------
class _Reader:
    """Runs only :data:`SOURCE_SQL` statements, counting every row it returns."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.rows = 0

    def select(self, name: str, params: Sequence[Any] = ()) -> Iterator[tuple[Any, ...]]:
        try:
            cursor = self.conn.execute(SOURCE_SQL[name], tuple(params))
            while batch := cursor.fetchmany(1000):
                self.rows += len(batch)
                if self.rows > MAX_ROWS:
                    raise CarryError("carry_source_too_large")
                yield from batch
        except sqlite3.Error as exc:
            raise CarryError("carry_source_unreadable") from exc

    def select_in(self, name: str, values: Sequence[str]) -> Iterator[tuple[Any, ...]]:
        ordered = sorted(set(values))
        for i in range(0, len(ordered), BATCH):
            yield from self.select(name, (json.dumps(ordered[i : i + BATCH]),))


@dataclass(frozen=True, slots=True)
class Features:
    members: bool
    # Last migrated by a build that never moved a range: some CURRENT_TABLES table is
    # missing (0.1.0), or the UPGRADE_INDEX index is (0.1.0 or a 0.2.0 candidate).
    legacy: bool = False
    revisions: bool = False  # legacy, and REVISION_COLUMNS are readable from real tables


def detect_features(reader: _Reader) -> Features:
    """Feature detection from SQLite schema metadata only (no table contents)."""
    wanted = list(dict.fromkeys([*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS, *REVISION_COLUMNS,
                                 *CURRENT_TABLES, UPGRADE_INDEX, MARKER_TABLE]))
    kinds = {str(name): str(kind) for name, kind in reader.select("tables", (json.dumps(wanted),))}
    if any(kinds.get(t) != "table" for t in (*REQUIRED_COLUMNS, MARKER_TABLE)):
        raise CarryError("carry_source_unsupported")
    columns: dict[str, set[str]] = {}

    def has_columns(table: str, needed: tuple[str, ...]) -> bool:
        if table not in columns:
            columns[table] = {str(r[0]) for r in reader.select("columns", (table,))}
        return set(needed) <= columns[table]

    if not all(has_columns(t, cols) for t, cols in REQUIRED_COLUMNS.items()):
        raise CarryError("carry_source_unsupported")
    members = all(kinds.get(t) == "table" and has_columns(t, cols)
                  for t, cols in OPTIONAL_COLUMNS.items())
    # A view never stands in for a table: either one makes the board legacy or unreadable.
    legacy = (any(kinds.get(t) != "table" for t in CURRENT_TABLES)
              or kinds.get(UPGRADE_INDEX) != "index")
    revisions = legacy and all(kinds.get(t) == "table" and has_columns(t, cols)
                               for t, cols in REVISION_COLUMNS.items())
    return Features(members=members, legacy=legacy, revisions=revisions)


# -- validated in-memory model --------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OldRange:
    """One withdrawn span of one older conversation (``-1/-1`` is the whole chat)."""

    conv_id: str
    start: int
    end: int
    reason: str
    tombstone: int = -1  # index into ``tombstones``; -1 for an evidence block

    @property
    def whole(self) -> bool:
        return self.start == WHOLE_CONVERSATION


@dataclass(slots=True)
class OldTombstone:
    kind: str
    memory_map: bool
    reason: str
    has_digest: bool
    refs: int = 0
    unusable_refs: int = 0


@dataclass(slots=True)
class SourceWithdrawals:
    """What one older board withdrew, as opaque identifiers and hashes (memory only)."""

    blocks: list[OldRange] = field(default_factory=list)
    refs: list[OldRange] = field(default_factory=list)
    tombstones: list[OldTombstone] = field(default_factory=list)
    identities: dict[str, frozenset[str]] = field(default_factory=dict)
    turns: dict[str, dict[int, str]] = field(default_factory=dict)
    # Ranged chats whose recorded turn numbers may predate today's events (module doc):
    # their hashes are never read, so every range on them is withheld whole.
    revised: set[str] = field(default_factory=set)
    unusable_rows: int = 0

    @property
    def conversations(self) -> list[str]:
        return sorted({r.conv_id for r in (*self.blocks, *self.refs)})

    @property
    def ranged(self) -> list[str]:
        return sorted({r.conv_id for r in (*self.blocks, *self.refs) if not r.whole})


def _ident(value: Any) -> str | None:
    if not isinstance(value, str) or not 0 < len(value) <= MAX_ID:
        return None
    return None if any(ch in value for ch in "\x00\n\r") else value


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _reason(value: Any) -> str | None:
    return value if isinstance(value, str) and value in REASONS else None


def _turn_range(start: Any, end: Any) -> tuple[int, int] | None:
    lo, hi = _int(start), _int(end)
    if lo is None or hi is None:
        return None
    if (lo, hi) == (WHOLE_CONVERSATION, WHOLE_CONVERSATION):
        return lo, hi
    return (lo, hi) if 0 <= lo <= hi <= MAX_TURN else None


def _parse_ref(raw: Any) -> tuple[str, int, int] | None:
    if not isinstance(raw, str) or len(raw) > 4 * MAX_ID:
        return None
    try:
        ref = SpanRef.parse(raw)
    except (AitopsyError, ValueError, TypeError):
        return None
    conv = _ident(ref.conv_id)
    if conv is None or ref.turn_end > MAX_TURN:
        return None
    return conv, ref.turn_start, ref.turn_end


def identity_keys(conv_id: str, adapter: str | None = None, nhash: str | None = None,
                  members: Sequence[tuple[str, str]] = ()) -> frozenset[str]:
    """Strict identity keys: the conversation id, its session root and native identities.

    ``cid`` is the exact conversation id, ``sid`` that id without derived-identity
    suffixes (``<key>~<12 hex>``: a workspace/compartment qualification of one session),
    ``nat`` an adapter plus the SHA-256 of a native chat id (``nhash``, and each member's).
    Text never forms a key.
    """
    root = _DERIVED.sub("", conv_id) or conv_id
    keys = {f"cid\x00{conv_id}", f"sid\x00{root}"}
    if adapter and nhash:
        keys.add(f"nat\x00{adapter}\x00{nhash}")
    keys.update(f"nat\x00{a}\x00{h}" for a, h in members if a and h)
    return frozenset(keys)


def native_hash(native_id: str) -> str:
    """The same digest ``source_chat_members.native_hash`` stores (SHA-256 of the id)."""
    return hashlib.sha256(native_id.encode("utf-8")).hexdigest()


def _read_blocks(reader: _Reader, out: SourceWithdrawals) -> None:
    for conv_id, start, end, reason in reader.select("evidence_blocks"):
        conv, span, why = _ident(conv_id), _turn_range(start, end), _reason(reason)
        if conv is None or span is None or why is None:
            out.unusable_rows += 1
            continue
        out.blocks.append(OldRange(conv, span[0], span[1], why))


def _read_tombstones(reader: _Reader, out: SourceWithdrawals) -> None:
    decisions: dict[str, list[int]] = {}
    artifacts: dict[str, list[int]] = {}
    for kind, target_id, digest, reason in reader.select("tombstones"):
        tid, why = _ident(target_id), _reason(reason)
        if kind not in TARGET_KINDS or tid is None or why is None:
            out.unusable_rows += 1
            continue
        index = len(out.tombstones)
        out.tombstones.append(OldTombstone(
            kind=str(kind), memory_map=kind == "artifact" and tid.startswith(MEMORY_MAP_PREFIX),
            reason=why, has_digest=isinstance(digest, str) and bool(_HASH.fullmatch(digest)),
        ))
        (decisions if kind == "decision" else artifacts).setdefault(tid, []).append(index)

    def add_ref(raw: Any, owners: list[int]) -> None:
        parsed = _parse_ref(raw)
        for index in owners:
            tomb = out.tombstones[index]
            if parsed is None:
                tomb.unusable_refs += 1
                continue
            tomb.refs += 1
            out.refs.append(OldRange(parsed[0], parsed[1], parsed[2], tomb.reason, index))

    for decision_id, refs_json in reader.select_in("decision_refs", list(decisions)):
        owners = decisions.get(str(decision_id), [])
        try:
            if not isinstance(refs_json, str) or len(refs_json) > MAX_REFS_JSON:
                raise ValueError("unusable span_refs_json")
            refs = json.loads(refs_json)
            if not isinstance(refs, list):
                raise ValueError("unusable span_refs_json")
        except ValueError:
            for index in owners:
                out.tombstones[index].unusable_refs += 1
            continue
        for raw in dict.fromkeys(r for r in refs if isinstance(r, str)):
            add_ref(raw, owners)
        for index in owners:
            out.tombstones[index].unusable_refs += sum(1 for r in refs if not isinstance(r, str))
    for artifact_id, span_ref in reader.select_in("artifact_refs", list(artifacts)):
        add_ref(span_ref, artifacts.get(str(artifact_id), []))


def _read_identities(reader: _Reader, out: SourceWithdrawals, features: Features) -> None:
    convs = out.conversations
    rows: dict[str, tuple[str, str]] = {}
    for conv_id, store_id, native_id in reader.select_in("conversations", convs):
        conv, store = _ident(conv_id), _ident(store_id)
        if conv is not None and store is not None and isinstance(native_id, str) and native_id:
            rows[conv] = (store, native_hash(native_id))  # the raw native id is dropped here
    members: dict[str, list[tuple[str, str]]] = {}
    if features.members:
        for conv_id, store_id, nhash in reader.select_in("members", convs):
            conv, store = _ident(conv_id), _ident(store_id)
            if conv and store and isinstance(nhash, str) and _HASH.fullmatch(nhash):
                members.setdefault(conv, []).append((store, nhash))
    stores = {s for s, _ in rows.values()} | {s for ms in members.values() for s, _ in ms}
    adapters: dict[str, str] = {}
    for store_id, adapter_id in reader.select_in("stores", list(stores)):
        store, adapter = _ident(store_id), _ident(adapter_id)
        if store and adapter:
            adapters[store] = adapter
    for conv in convs:
        store, nhash = rows.get(conv, (None, None))
        out.identities[conv] = identity_keys(
            conv, adapters.get(store or ""), nhash,
            [(adapters.get(s, ""), h) for s, h in members.get(conv, ())],
        )


def _read_revised(reader: _Reader, out: SourceWithdrawals, features: Features) -> None:
    """Mark ranged chats an older build re-imported at another revision (module doc).

    A board with every 0.2.0 table and the index of migration 013 keeps exact anchoring.
    Otherwise a ranged chat is in doubt when any run froze it at a source revision other
    than the one its events carry today (``IS NOT``: a missing current revision differs
    too). A segment frozen without a revision (an unparseable or empty observation) carries
    no turn numbers and is ignored. Without readable pins, segments and current revisions
    every ranged chat is in doubt. Query failures propagate (``carry_source_unreadable``);
    they are never ignored. The board itself applies the same comparison before and at
    migration 013 (:mod:`aitopsy.board.withdrawal_upgrade`).
    """
    if not features.legacy:
        return
    ranged = out.ranged
    if not features.revisions:
        out.revised.update(ranged)
        return
    for name in ("pin_revisions", "segment_revisions"):
        for (conv_id,) in reader.select_in(name, ranged):
            conv = _ident(conv_id)
            if conv is not None:
                out.revised.add(conv)


def _read_turns(reader: _Reader, out: SourceWithdrawals) -> None:
    ranged = sorted(set(out.ranged) - out.revised)  # a revised chat's hashes are not used
    for conv_id, turn, text_hash in reader.select_in("events", ranged):
        conv, index = _ident(conv_id), _int(turn)
        if conv is None or index is None or not 0 <= index <= MAX_TURN:
            continue
        if isinstance(text_hash, str) and _HASH.fullmatch(text_hash):
            out.turns.setdefault(conv, {})[index] = text_hash


def read_withdrawals(sealed: SealedBoard) -> SourceWithdrawals:
    """Read every approved withdrawal of an older board (see the module docstring)."""
    reader = _Reader(sealed.conn)
    features = detect_features(reader)
    out = SourceWithdrawals()
    _read_blocks(reader, out)
    _read_tombstones(reader, out)
    _read_identities(reader, out, features)
    _read_revised(reader, out, features)
    _read_turns(reader, out)
    return out


def read_source(state_dir: Path) -> SourceWithdrawals:
    """Open ``<state_dir>/blackboard.sqlite`` sealed, read it, prove it did not change."""
    from aitopsy.paths import BOARD_FILENAME

    if not state_dir.is_dir():
        raise CarryError("carry_source_missing")
    sealed = SealedBoard.open(state_dir / BOARD_FILENAME, role="source")
    try:
        data = read_withdrawals(sealed)
        sealed.verify_unchanged()
        return data
    finally:
        sealed.close()


__all__ = [
    "CURRENT_TABLES",
    "ERROR_CODES",
    "MEMORY_MAP_PREFIX",
    "OPTIONAL_COLUMNS",
    "REQUIRED_COLUMNS",
    "REVISION_COLUMNS",
    "SOURCE_PRAGMAS",
    "SOURCE_SQL",
    "SOURCE_URI_FLAGS",
    "UPGRADE_INDEX",
    "CarryError",
    "Features",
    "OldRange",
    "OldTombstone",
    "SealedBoard",
    "SourceWithdrawals",
    "detect_features",
    "identity_keys",
    "native_hash",
    "pending_sidecar",
    "preflight",
    "read_source",
    "read_withdrawals",
]
