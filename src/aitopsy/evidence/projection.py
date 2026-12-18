"""Sanitized FTS5 projection store and compartment-enforcing ``SpanRef`` resolution.

The projection holds only approved, parameterized canonical text plus routing
columns (``author_kind``, ``span_ref``, ``project_id``, ``privacy_lane``,
``source_revision``, ``policy_version``). It deliberately has no raw blob or
free-form ``extra_json`` column, and every write is rescanned: *every* projected
string column (text plus any summary/gist/title-like field a conversation carries,
ids and routing columns included) must be free of residual secret/PII hits, or the
write is refused (``PolicyBlockedError``, exit 6).

Reads enforce lane + project isolation through :mod:`aitopsy.policy.taint`: a
requester may only see rows whose lane may flow to its lane, and non-cloud rows
only from its own project compartment. Per-store unknown compartments
(``__unknown__:<store>``) are readable only from the ``private`` lane. Resolution is
fail-closed; :func:`resolve_span_single_compartment` looks the compartment up from
the span's own provenance when the caller names none, and refuses ambiguity.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError, PolicyBlockedError, UsageError
from aitopsy.evidence.episodes import make_span_ref, turn_texts
from aitopsy.evidence.normalize import NormalizedConversation
from aitopsy.policy import POLICY_VERSION
from aitopsy.policy.pii import residual_findings
from aitopsy.policy.taint import TaintLabel, flow_violation, lane_of

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projection_turns (
    rowid           INTEGER PRIMARY KEY,
    event_id        TEXT NOT NULL UNIQUE,
    conv_id         TEXT NOT NULL,
    turn_index      INTEGER NOT NULL CHECK (turn_index >= 0),
    author_kind     TEXT NOT NULL,
    message_kind    TEXT NOT NULL DEFAULT 'text',
    span_ref        TEXT NOT NULL,
    project_id      TEXT NOT NULL DEFAULT '',
    privacy_lane    TEXT NOT NULL CHECK (privacy_lane IN ('cloud', 'local_only', 'private')),
    source_revision TEXT NOT NULL,
    policy_version  TEXT NOT NULL,
    text            TEXT NOT NULL,
    UNIQUE (conv_id, turn_index)
);
CREATE INDEX IF NOT EXISTS idx_projection_scope ON projection_turns (project_id, privacy_lane);
CREATE VIRTUAL TABLE IF NOT EXISTS projection_fts USING fts5(
    text, content='projection_turns', content_rowid='rowid', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS projection_ai AFTER INSERT ON projection_turns BEGIN
    INSERT INTO projection_fts (rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS projection_ad AFTER DELETE ON projection_turns BEGIN
    INSERT INTO projection_fts (projection_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
CREATE TRIGGER IF NOT EXISTS projection_au AFTER UPDATE ON projection_turns BEGIN
    INSERT INTO projection_fts (projection_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
    INSERT INTO projection_fts (rowid, text) VALUES (new.rowid, new.text);
END;
"""

_COLUMNS = (
    "event_id, conv_id, turn_index, author_kind, message_kind, span_ref, project_id, "
    "privacy_lane, source_revision, policy_version, text"
)


_T_COLUMNS = ", ".join(f"t.{c.strip()}" for c in _COLUMNS.split(","))
_COLUMN_NAMES = tuple(c.strip() for c in _COLUMNS.split(","))
_CONV_TEXT_FIELDS = ("title", "summary", "gist")
_CONTENT_COLUMNS = frozenset({"text", "source_revision", *_CONV_TEXT_FIELDS})
_MUTABLE = _COLUMN_NAMES[3:]  # a kept row keeps its event, conversation and position
_UPDATE = (f"UPDATE projection_turns SET {', '.join(f'{c} = ?' for c in _MUTABLE)} "
           "WHERE rowid = ?")
_SLICE = 400


@dataclass(frozen=True, slots=True)
class ProjectionHit:
    conv_id: str
    turn_index: int
    author_kind: AuthorKind
    span_ref: str
    project_id: str | None
    privacy_lane: PrivacyLane
    text: str
    rank: float


@dataclass(frozen=True, slots=True)
class ResolvedSpan:
    span_ref: SpanRef
    text: str
    project_id: str | None
    privacy_lane: PrivacyLane
    author_kinds: tuple[AuthorKind, ...]
    message_kinds: tuple[str, ...] = ()
    complete_turn: bool = False
    # None denotes legacy live evidence. An empty tuple means the pin had no timestamp.
    frozen_dates: tuple[str, ...] | None = None
    # The complete cited turn(s) the excerpt was cut from (``text`` starts at
    # ``span_ref.char_start``). Support checks read clause polarity and mood from it;
    # it is never pulled back into an artifact.
    context: str = ""


def open_projection(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (creating if needed) a projection store; ``None`` means in-memory."""
    target = ":memory:" if path is None else str(path)
    if path is not None:
        parent = Path(path).parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(parent, 0o700)
    conn = sqlite3.connect(target)
    if path is not None:
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    if "message_kind" not in {r[1] for r in conn.execute("PRAGMA table_info(projection_turns)")}:
        conn.execute(
            "ALTER TABLE projection_turns ADD COLUMN message_kind TEXT NOT NULL DEFAULT 'text'"
        )
    from aitopsy.evidence.projection_history import HISTORY_SCHEMA  # local: imports us

    conn.executescript(HISTORY_SCHEMA)  # frozen per-run evidence versions (schema v7)
    return conn


def _label(row: sqlite3.Row) -> TaintLabel:
    return TaintLabel(lane_of(row["privacy_lane"]), row["project_id"] or None)


def _deny(row: sqlite3.Row, *, project_id: str | None, lane: PrivacyLane) -> str | None:
    # Per-store unknowns (``__unknown__:<store>``) are private-lane only, enforced by taint.
    return flow_violation(_label(row), destination_lane=lane, destination_project=project_id)


def _effective_policy(lane: PrivacyLane, *, hosts: bool, secrets: bool) -> tuple[bool, bool]:
    if lane is PrivacyLane.PRIVATE:
        return hosts, secrets
    if lane is PrivacyLane.LOCAL_ONLY:
        return hosts, True
    return True, True


def _rescan(
    values: dict[str, object],
    *,
    event_id: str | None,
    hosts: bool = True,
    secrets: bool = True,
) -> None:
    """Refuse the write when any projected content string still carries a secret/PII hit."""
    if not hosts and not secrets:
        return
    hits: dict[str, list[str]] = {}
    for column, value in values.items():
        if column in _CONTENT_COLUMNS and isinstance(value, str) and value:
            found = residual_findings(value, hosts=hosts, secrets=secrets)
            if found:
                hits[column] = sorted({f.rule_id for f in found})
    if hits:
        raise PolicyBlockedError(
            "projection refuses unparameterized text",
            details={
                "rule": "projection.residual_secret",
                "event_id": event_id,
                "columns": sorted(hits),
                "rule_ids": sorted({r for ids in hits.values() for r in ids}),
            },
        )


def project_conversation(
    conn: sqlite3.Connection,
    conv: NormalizedConversation,
    *,
    source_revision: str,
    policy_version: str = POLICY_VERSION,
    include_duplicates: bool = False,
    hosts: bool = True,
    secrets: bool = True,
    add_transaction: bool = True,
) -> int:
    """Upsert one normalized conversation; returns the number of rows written."""
    if conv.duplicate is not None and not include_duplicates:
        return 0
    events = sorted(conv.events, key=lambda e: e.turn_index)
    texts = turn_texts(events)
    lane = conv.label.lane
    project = conv.label.project_id or ""
    eff_hosts, eff_secrets = _effective_policy(lane, hosts=hosts, secrets=secrets)
    _rescan(
        {
            **{f: getattr(conv, f, None) for f in _CONV_TEXT_FIELDS},
            "source_revision": source_revision,
        },
        event_id=None,
        hosts=eff_hosts,
        secrets=eff_secrets,
    )
    rows = []
    for event in events:
        ref = make_span_ref(conv.conv_id, texts, event.turn_index).format()
        row = (
            event.event_id,
            conv.conv_id,
            event.turn_index,
            event.author.value,
            event.kind.value,
            ref,
            project,
            lane.value,
            source_revision,
            policy_version,
            event.text,
        )
        _rescan({"text": event.text}, event_id=event.event_id, hosts=eff_hosts, secrets=eff_secrets)
        rows.append(row)
    with conn if add_transaction else contextlib.nullcontext():
        _replace_rows(conn, conv.conv_id, rows)
    return len(rows)


def _replace_rows(conn: sqlite3.Connection, conv_id: str, rows: list[tuple[Any, ...]]) -> None:
    """Make the projected rows of ``conv_id`` exactly ``rows`` (``_COLUMNS`` order).

    A row is kept -- and updated in place only when a column changed -- while the same event
    stays at the same position. Every other row of the conversation (a turn that moved up,
    down or round a cycle, an edited or removed turn) is deleted *before* anything is
    inserted, so a moved turn never meets its own event id or position on the way. The
    unique event id still spans conversations: an id another conversation holds fails the
    insert, and the caller's savepoint isolates this conversation. Unchanged rows are not
    written, so an append or a repeated scan leaves the full-text index alone.
    """
    wanted = {int(row[2]): row for row in rows}
    if len(wanted) != len(rows):
        raise ValueError(f"conversation {conv_id} projects two rows at one turn")
    kept: dict[int, tuple[int, tuple[Any, ...]]] = {}
    stale: list[int] = []
    for current in conn.execute(
        f"SELECT rowid, {_COLUMNS} FROM projection_turns WHERE conv_id = ?", (conv_id,)
    ).fetchall():
        rowid, values = int(current[0]), tuple(current[1:])
        row = wanted.get(int(values[2]))
        if row is None or values[0] != row[0]:
            stale.append(rowid)
        else:
            kept[int(values[2])] = (rowid, values)
    for start in range(0, len(stale), _SLICE):
        batch = stale[start:start + _SLICE]
        conn.execute(
            f"DELETE FROM projection_turns WHERE rowid IN ({','.join('?' * len(batch))})", batch
        )
    updates = [(*row[3:], kept[idx][0]) for idx, row in wanted.items()
               if idx in kept and kept[idx][1] != row]
    inserts = [row for idx, row in wanted.items() if idx not in kept]
    if updates:
        conn.executemany(_UPDATE, updates)
    if inserts:
        conn.executemany(
            f"INSERT INTO projection_turns ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?)", inserts
        )


TURN_COLUMNS = _COLUMN_NAMES


def turn_rows(conn: sqlite3.Connection, conv_id: str) -> list[tuple[Any, ...]]:
    """The projected rows of one conversation, in :data:`TURN_COLUMNS` order."""
    return [tuple(r) for r in conn.execute(
        f"SELECT {_COLUMNS} FROM projection_turns WHERE conv_id = ? ORDER BY turn_index",
        (conv_id,))]


def put_turn_rows(conn: sqlite3.Connection, conv_id: str, rows: Iterable[Any]) -> None:
    """Make the projected rows of ``conv_id`` exactly ``rows``, which :func:`turn_rows`
    read from this store earlier: text it already approved (caller's transaction)."""
    _replace_rows(conn, conv_id, [tuple(r) for r in rows])


def project_batch(
    conn: sqlite3.Connection, conversations: Iterable[NormalizedConversation], *,
    source_revision: str, policy_version: str = POLICY_VERSION,
    hosts: bool = True, secrets: bool = True,
) -> int:
    with conn if not conn.in_transaction else contextlib.nullcontext():
        return sum(
            project_conversation(
                conn, conv, source_revision=source_revision, policy_version=policy_version,
                hosts=hosts, secrets=secrets, add_transaction=False,
            )
            for conv in conversations
        )


def _fts_query(query: str) -> str:
    tokens = [t for t in query.split() if t.strip()]
    if not tokens:
        raise UsageError("empty projection search query")
    return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    project_id: str | None,
    lane: PrivacyLane,
    limit: int = 20,
) -> list[ProjectionHit]:
    """BM25 search restricted to rows the requester's lane/compartment may read."""
    cursor = conn.execute(
        f"SELECT {_T_COLUMNS}, bm25(projection_fts) AS rank FROM projection_fts "
        "JOIN projection_turns t ON t.rowid = projection_fts.rowid "
        "WHERE projection_fts MATCH ? AND (t.privacy_lane = 'cloud' OR t.project_id = ?) "
        "ORDER BY rank, t.conv_id, t.turn_index",
        (_fts_query(query), project_id or ""),
    )
    hits: list[ProjectionHit] = []
    for row in cursor:
        if _deny(row, project_id=project_id, lane=lane) is not None:
            continue
        hits.append(
            ProjectionHit(
                conv_id=row["conv_id"],
                turn_index=row["turn_index"],
                author_kind=AuthorKind(row["author_kind"]),
                span_ref=row["span_ref"],
                project_id=row["project_id"] or None,
                privacy_lane=lane_of(row["privacy_lane"]),
                text=row["text"],
                rank=float(row["rank"]),
            )
        )
        if len(hits) >= limit:
            break
    return hits


def resolve_span_ref(
    conn: sqlite3.Connection,
    span_ref: str | SpanRef,
    *,
    project_id: str | None,
    lane: PrivacyLane,
) -> ResolvedSpan:
    """Resolve and digest-verify a SpanRef under project + lane isolation.

    Raises ``PolicyBlockedError`` (exit 6) for any cross-compartment or lane
    violation, ``UsageError`` (exit 2) for unknown turns, and ``InvariantError``
    (exit 4) when the stored text no longer hashes to the ref's digest.
    """
    ref = span_ref if isinstance(span_ref, SpanRef) else SpanRef.parse(span_ref)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM projection_turns WHERE conv_id = ? "
        "AND turn_index BETWEEN ? AND ? ORDER BY turn_index",
        (ref.conv_id, ref.turn_start, ref.turn_end),
    ).fetchall()
    for row in rows:
        rule = _deny(row, project_id=project_id, lane=lane)
        if rule is not None:
            raise PolicyBlockedError(
                f"span {ref.format()} is outside the requester's compartment ({rule})",
                details={"rule": rule, "span_ref": ref.format()},
            )
    expected = ref.turn_end - ref.turn_start + 1
    if len(rows) != expected:
        raise UsageError(
            f"span {ref.format()} references unknown turns",
            details={"span_ref": ref.format(), "found": len(rows), "expected": expected},
        )
    joined = "\n".join(row["text"] for row in rows)
    if not ref.verify(joined):
        raise InvariantError(
            f"span {ref.format()} digest mismatch (source changed since minted)",
            details={"span_ref": ref.format()},
        )
    labels = [_label(row) for row in rows]
    strictest = PrivacyLane.strictest(*(lb.lane for lb in labels))
    projects = {lb.project_id for lb in labels if lb.project_id}
    return ResolvedSpan(
        span_ref=ref,
        text=joined[ref.char_start : ref.char_end],
        project_id=next(iter(projects)) if len(projects) == 1 else None,
        privacy_lane=strictest,
        author_kinds=tuple(AuthorKind(row["author_kind"]) for row in rows),
        message_kinds=tuple(str(row["message_kind"] or "text") for row in rows),
        complete_turn=(len(rows) == 1
                       and joined[ref.char_start:ref.char_end].strip() == joined.strip()),
        context=joined,
    )


def resolve_span_single_compartment(
    conn: sqlite3.Connection,
    span_ref: str | SpanRef,
    *,
    explicit_project: str | None = None,
    explicit_lane: PrivacyLane | None = None,
) -> ResolvedSpan:
    """Resolve a SpanRef inside the *one* compartment its own rows carry.

    With ``explicit_project=None`` the compartment is looked up from the span's
    provenance; zero or several compartments raise ``PolicyBlockedError`` (exit 6),
    as does an ``explicit_project`` contradicting that provenance. The requester lane
    defaults to ``private``; every lane/compartment check of :func:`resolve_span_ref`
    still applies (fail-closed).
    """
    ref = span_ref if isinstance(span_ref, SpanRef) else SpanRef.parse(span_ref)
    rows = conn.execute(
        "SELECT DISTINCT project_id FROM projection_turns WHERE conv_id = ? "
        "AND turn_index BETWEEN ? AND ?",
        (ref.conv_id, ref.turn_start, ref.turn_end),
    ).fetchall()
    found = sorted({str(r[0]) for r in rows if r[0]})
    details: dict[str, object] = {"span_ref": ref.format(), "compartments": found}
    if explicit_project is None:
        if len(found) != 1:
            raise PolicyBlockedError(
                f"span {ref.format()} has {len(found)} compartments; name one explicitly",
                details={"rule": "projection.compartment_ambiguous", **details},
            )
        project = found[0]
    else:
        if found and found != [explicit_project]:
            raise PolicyBlockedError(
                f"span {ref.format()} provenance conflicts with the requested compartment",
                details={"rule": "projection.compartment_conflict",
                         "requested": explicit_project, **details},
            )
        project = explicit_project
    lane = explicit_lane if explicit_lane is not None else PrivacyLane.PRIVATE
    return resolve_span_ref(conn, ref, project_id=project, lane=lane)


__all__ = [
    "TURN_COLUMNS",
    "ProjectionHit",
    "ResolvedSpan",
    "open_projection",
    "project_batch",
    "project_conversation",
    "put_turn_rows",
    "resolve_span_ref",
    "resolve_span_single_compartment",
    "search",
    "turn_rows",
]
