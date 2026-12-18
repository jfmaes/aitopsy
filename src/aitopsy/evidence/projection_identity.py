"""A live projected turn is evidence only while the board records the same event there.

``projection.sqlite`` (sanitized turn text for search and ``show``) and ``blackboard.sqlite``
(events with their positions, labels and withdrawals) are separate SQLite files: no
transaction spans both. A refresh rewrites a conversation in each, so an interrupted
import, a crash between the two commits, a profile left behind by an earlier release or a
reader that straddles the two commits can pair one file's turns with the other's
positions, labels and withdrawals -- and a withdrawal names a *position*.

* **Writers.** Ingest writes a chunk's projection rows inside one projection transaction,
  then the board, and commits the projection only after the board committed; a failed
  board write rolls the projection back (:func:`aitopsy.pipeline.incremental.flush_raw_slice`).
  A crash between the two commits can only leave the projection behind the board, and the
  next import rewrites such a conversation:
  :func:`aitopsy.pipeline.incremental.unchanged_conversations` reuses a conversation only
  while every projected row :func:`matches` the board's event at its position (so an
  unreadable stored digest is recorded again from the source, never reused).
* **Readers.** One request reads the board through one snapshot (:func:`board_snapshot`), so
  a withdrawal and the events it is checked against come from the same commit, and a
  projected turn is served only when :func:`matches` holds: the board records an event at
  the same conversation and position with the same id and the SHA-256 digest of the full
  projected text. Every board an aitopsy release writes stores that digest
  (``events.text_hash`` is ``NOT NULL``), so a stored value that is not one -- blank, short,
  non-hex, a SQLite blob or number -- proves nothing; only a board without the column at
  all (a minimal legacy table) is judged by id and position. No event, another event,
  another text or an unreadable digest withholds the turn. A reader repairs nothing, and
  the board holds digests only: no transcript text is read from it.
* **Work and session analysis.** A Map unit is served only while *every* projected row of
  its conversation is the board's event at that position, under the author and message kind
  the board records (:func:`disputed_turns` over :func:`recorded_events`): a worker is shown
  the projection's labels, and echo detection reads withdrawn text from any segment. Session
  analysis keeps each turn it can still prove by :func:`matches` (it labels turns from the
  board). Echo fingerprints are cached under :func:`text_key` of the exact withdrawn text,
  never under a revision alone, so text cached from a stale projection is never reused. A
  conversation's verdict is kept only for one exact state of both stores
  (:func:`store_stamp`, :func:`remembered`), so a planning pass proves a long conversation
  once rather than once per segment, and any commit or write proves it again.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TypeVar

_DIGEST = re.compile(r"[0-9a-f]{64}")
# Board columns a projected row is bound to; a hand-built board may lack the optional ones.
_EVENT_COLUMNS = ("turn_index", "event_id", "author_kind", "message_kind", "text_hash")
_REQUIRED = frozenset(_EVENT_COLUMNS[:2])
_TOKEN_FUNCTION = "aitopsy_identity_token"  # registered per connection: dies with it
_TOKENS = itertools.count(1)
_KEPT_LOCK = threading.Lock()
_KEPT: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
VERDICTS_KEPT = 4096  # bounded: each verdict is a few small values, never text
_T = TypeVar("_T")


def text_digest(text: str) -> str:
    """SHA-256 hex digest of one turn's text (``events.text_hash`` of the same turn)."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def recorded_digest(value: Any) -> str | None:
    """``value`` when it is a full lowercase SHA-256 hex digest, as aitopsy stores one.

    ``None`` for anything else (blank, short, non-hex, padded, a blob or a number): such a
    value can prove no text, so :func:`matches` refuses it rather than skipping the check.
    """
    return value if isinstance(value, str) and _DIGEST.fullmatch(value) else None


def matches(recorded: Any, event_id: Any, text: Any) -> bool:
    """The board event ``recorded`` is the projected turn ``(event_id, text)``.

    ``recorded`` is the board's row at the turn's conversation and position (any mapping or
    ``sqlite3.Row`` with ``event_id`` and, where the board has the column, ``text_hash``);
    ``None`` -- no event there -- never matches. The ids must be equal, and the stored
    digest must be the SHA-256 digest of the full ``text``. A stored value that is not a
    full digest (:func:`recorded_digest`) never matches: every board an aitopsy release
    writes stores one in a ``NOT NULL`` column, so such a value is damage (a restore, a
    hand edit), not an older schema. Only a board without the column -- a minimal legacy
    table, whose lookup may read the missing column as SQL ``NULL`` -- is judged by event id
    and position alone.
    """
    if recorded is None or event_id is None or text is None:
        return False
    try:
        if str(recorded["event_id"]) != str(event_id):
            return False
        keys = recorded.keys()  # column names: ``in`` on a sqlite3.Row tests its values
        stored = recorded["text_hash"] if "text_hash" in keys else None
    except (KeyError, IndexError, TypeError, AttributeError):
        return False
    if stored is None:  # no digest column: a minimal legacy table
        return True
    return recorded_digest(stored) == text_digest(str(text))


def _event_select(board: sqlite3.Connection) -> str | None:
    """The events query a hand-built board allows (``None``: no usable ``events`` table).

    Probed only after the current schema's query failed: once per call, never per row.
    """
    if board.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'events'"
                     ).fetchone() is None:
        return None
    present = {str(r[1]) for r in board.execute("PRAGMA table_info(events)")}
    if not present >= _REQUIRED:
        return None
    cols = ", ".join(c if c in present else f"NULL AS {c}" for c in _EVENT_COLUMNS)
    return f"SELECT {cols} FROM events WHERE conv_id = ? ORDER BY turn_index"


def recorded_events(board: sqlite3.Connection, conv_id: str
                    ) -> dict[int, dict[str, Any]] | None:
    """The board's events of one conversation by position, to bind projected rows to.

    Each value holds ``event_id``, ``author_kind``, ``message_kind`` and ``text_hash``; a
    column a hand-built board lacks is read as SQL ``NULL`` (``None``: nothing to compare).
    A stored digest is returned exactly as stored, so :func:`matches` refuses one it cannot
    read. ``None`` instead of a mapping means the board genuinely has no ``events`` table
    (or no id or position column), so there is nothing to bind to and the caller keeps its
    legacy judgement. Digests only: no transcript text is read from the board.
    """
    sql = (f"SELECT {', '.join(_EVENT_COLUMNS)} FROM events WHERE conv_id = ? "
           "ORDER BY turn_index")
    try:
        rows = board.execute(sql, (conv_id,)).fetchall()
    except sqlite3.OperationalError:
        fallback = _event_select(board)
        if fallback is None:
            return None
        rows = board.execute(fallback, (conv_id,)).fetchall()
    return {int(r[0]): dict(zip(_EVENT_COLUMNS[1:], tuple(r)[1:], strict=True)) for r in rows}


def _same_labels(event: Mapping[str, Any], author: Any, kind: Any) -> bool:
    recorded = event.get("author_kind")
    if recorded is not None and str(recorded) != str(author):
        return False
    recorded = event.get("message_kind")
    return recorded is None or str(recorded or "text") == str(kind or "text")


def disputed_turns(recorded: Mapping[int, Mapping[str, Any]],
                   projected: Mapping[int, tuple[Any, Any, Any, Any]]) -> frozenset[int]:
    """Positions at which one conversation's projection and board disagree.

    ``recorded`` comes from :func:`recorded_events`; ``projected`` maps each projected turn to
    ``(event_id, text, author_kind, message_kind)``. A position is disputed when only one side
    has a row there (a missing or an extra row), when :func:`matches` fails (another event,
    other text, an unreadable stored digest) or when the board records another author or
    message kind than the row carries -- the labels under which a worker would read the text.
    """
    out = set(recorded.keys() ^ projected.keys())
    for turn in recorded.keys() & projected.keys():
        event = recorded[turn]
        event_id, text, author, kind = projected[turn]
        if not matches(event, event_id, text) or not _same_labels(event, author, kind):
            out.add(turn)
    return frozenset(out)


def store_stamp(conn: sqlite3.Connection) -> tuple[str, int, int]:
    """Identify a committed read snapshot for the lifetime of this connection.

    ``(token, data_version, total_changes)``: a token registered on this connection object
    (never reused by another), ``PRAGMA data_version`` (moves whenever *another* connection
    commits to the database) and ``total_changes`` (moves whenever this one writes, even if
    it later rolls back). A rollback, including a rollback to a savepoint, leaves both
    counters unchanged. Never cache a result from a caller-owned transaction.
    """
    try:
        token = str(conn.execute(f"SELECT {_TOKEN_FUNCTION}()").fetchone()[0])
    except sqlite3.OperationalError:
        token = f"conn-{next(_TOKENS)}"
        conn.create_function(_TOKEN_FUNCTION, 0, lambda: token)
    version = int(conn.execute("PRAGMA data_version").fetchone()[0])
    return token, version, int(conn.total_changes)


def remembered(key: tuple[Any, ...], compute: Callable[[], _T]) -> _T:
    """``compute()`` for ``key``, kept while ``key`` recurs (bounded, oldest out).

    ``key`` must carry the :func:`store_stamp` of every store ``compute`` reads, so a kept
    value is only ever reused for the very same state of those stores.
    """
    with _KEPT_LOCK:
        if key in _KEPT:
            _KEPT.move_to_end(key)
            return _KEPT[key]
    value = compute()
    with _KEPT_LOCK:
        _KEPT[key] = value
        while len(_KEPT) > VERDICTS_KEPT:
            _KEPT.popitem(last=False)
    return value


def text_key(rows: Iterable[tuple[int, Any, Any]]) -> str:
    """A cache key bound to exact text: SHA-256 over ``(turn, event_id, text digest)`` rows.

    Two keys are equal only when every row has the same position, event and full text, so
    anything derived from the text (echo fingerprints) is never reused for other text that
    kept its revision.
    """
    material = [[int(t), str(e), text_digest(str(x))] for t, e, x in sorted(
        rows, key=lambda r: int(r[0]))]
    return "text:" + hashlib.sha256(
        json.dumps(material, separators=(",", ":")).encode("utf-8")).hexdigest()


@contextmanager
def board_snapshot(conn: sqlite3.Connection | None) -> Iterator[sqlite3.Connection | None]:
    """Read ``conn`` through one transaction for the block (one commit's view of the board).

    Every read inside sees the same committed state, so the withdrawals loaded at the start
    of a request and the events read later belong together even while an import commits.
    A connection already inside a transaction keeps it (the caller's snapshot); ``None``
    passes through. Nothing is written: the transaction ends without changes.
    """
    if conn is None or conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    if conn.in_transaction:
        conn.execute("COMMIT")


__all__ = ["VERDICTS_KEPT", "board_snapshot", "disputed_turns", "matches", "recorded_digest",
           "recorded_events", "remembered", "store_stamp", "text_digest", "text_key"]
