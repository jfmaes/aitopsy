"""Projects a reader can actually open something in (``search --list-projects --with-evidence``).

A large thread store can leave thousands of project keys behind that hold nothing a reader
could open: a title, an index entry, a tool trace or withdrawn text. This read-only listing
keeps only the projects where the reader, at their lane, can open at least one of:

* **conversations** -- a conversation with a turn that ``aitopsy search`` could show as raw
  chat: trusted typed prose (``human_typed``, ``TRUSTED_USER``, visible text, code or
  diff, nothing hidden, ``meta`` or truncated) of the project, not suppressed (whole
  conversation, range or SpanRef), not a same-chat repeat of withdrawn text
  (:mod:`aitopsy.evidence.withdrawn_repeats`), holding no part of a suppressed citation's
  passage (:mod:`aitopsy.evidence.withdrawn_passages`) and not restricted, at its *effective* lane
  (the turn's own lane and the floor of every decision citing it, including today's bucket floors)
  within the reader's; a personal statement needs a ``private`` reader;
* **knowledge** -- a compiled note the board admits for this reader
  (:meth:`~aitopsy.mcp.knowledge.BoardCheck.admits`: lane, scope, withdrawals, expiry,
  supersession and a current receipted delivery) that a configured local store holds. This
  is the number of ``--browse`` positions; ``--browse`` still proves each local copy and
  may list fewer;
* **canonical_docs** -- a synced, reviewed canonical document of the project with an exact
  scope, a permitted lane, an unrestricted path and a configured local store as its owner.

Counting is set-oriented and stops early. One pass per source finds the projects that hold
any candidate at a permitted lane at all; every other key costs nothing, and a key the
binding would refuse (restricted, unknown compartment, unusable) is never examined or
listed. Per project, candidate turns are read grouped by conversation without their text;
a turn counts only while the board records the same event at its position (id first, then
the full text digest of the one turn that passes every other check, which is also the turn
read to rule out a personal statement), so no transcript is loaded to count it. The board
is read through one snapshot per call: the suppression index, restricted matcher,
local-store caches and claim caches are loaded once per call; the decision ledger once per
project. Boards or projections without the tables or columns that prove a scope count
nothing (fail closed). Nothing here writes.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import UsageError
from aitopsy.evidence.projection_identity import board_snapshot
from aitopsy.mcp.browse import admitted
from aitopsy.mcp.guard import (
    DecisionLedger,
    EvidenceGuard,
    board_turn,
    hidden_turn,
    personal_turn,
    projected_turn_ok,
)
from aitopsy.mcp.knowledge import BoardCheck, LocalStore
from aitopsy.mcp.scope import bind
from aitopsy.paths import AppPaths
from aitopsy.policy.restricted import matcher_for
from aitopsy.sinks.sqlite_kb import permitted_lanes

COUNTED = (
    "conversations: conversations with at least one turn this reader can open (trusted typed "
    "prose of the project that is not withdrawn, restricted, hidden or above the reader's "
    "lane); knowledge: current, receipt-backed notes a configured local store holds that the "
    "reader's lane and today's withdrawals allow (the number of --browse positions; browse "
    "proves each copy and may list fewer); canonical_docs: synced reviewed documents at a "
    "permitted lane owned by a configured local store"
)
_LANES = {lane.value: lane for lane in PrivacyLane}
_VISIBLE = "('text', 'code', 'diff')"
_CANONICAL = frozenset({"project_key", "destination_fp", "content_hash", "workspace", "lane",
                        "status", "repo_slug", "rel_path"})


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {str(r[0]) for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _marks(values: tuple[str, ...]) -> str:
    return ",".join("?" for _ in values)


class _Turns:
    """Candidate raw turns of the projection (``None`` when it cannot prove anything)."""

    def __init__(self, projection: sqlite3.Connection | None) -> None:
        self.conn = projection
        self.kind = "'text'"
        if projection is not None:
            if "projection_turns" not in _tables(projection):
                self.conn = None
            elif "message_kind" in _cols(projection, "projection_turns"):
                self.kind = "t.message_kind"

    def projects(self, lanes: tuple[str, ...]) -> set[str]:
        if self.conn is None:
            return set()
        return {str(r[0]) for r in self.conn.execute(
            f"SELECT DISTINCT t.project_id FROM projection_turns t WHERE t.privacy_lane IN "
            f"({_marks(lanes)}) AND t.author_kind = 'human_typed' AND {self.kind} IN "
            f"{_VISIBLE}", lanes) if r[0]}

    def of(self, key: str, lanes: tuple[str, ...]) -> Any:
        assert self.conn is not None
        return self.conn.execute(
            f"SELECT t.rowid, t.conv_id, t.turn_index, t.span_ref, t.privacy_lane, "
            f"{self.kind} AS kind, t.event_id FROM projection_turns t WHERE t.project_id = ? AND "
            f"t.privacy_lane IN ({_marks(lanes)}) AND t.author_kind = 'human_typed' AND "
            f"{self.kind} IN {_VISIBLE} ORDER BY t.conv_id, t.turn_index", (key, *lanes))

    def text(self, rowid: int) -> str | None:
        assert self.conn is not None
        row = self.conn.execute("SELECT text FROM projection_turns WHERE rowid = ?",
                                (rowid,)).fetchone()
        return None if row is None else str(row[0])


def _visible(turns: _Turns, board: sqlite3.Connection, guard: EvidenceGuard,
             ledger: DecisionLedger, row: sqlite3.Row, reader: PrivacyLane) -> bool:
    """The rule of :func:`~aitopsy.mcp.search.projection_hits` for one candidate turn."""
    conv, turn, ref = str(row["conv_id"]), int(row["turn_index"]), str(row["span_ref"])
    lane = _LANES.get(str(row["privacy_lane"]))
    if (lane is None or guard.index.blocks_ref(ref) or guard.turns_blocked(conv, turn, turn)
            or guard.ref_blocked(board, ref)):  # also a same-chat repeat of withdrawn text
        return False
    ev = board_turn(board, conv, turn)
    if (ev is None or str(ev["event_id"]) != str(row["event_id"])  # another event there
            or ev["author_kind"] != "human_typed" or ev["trust_tier"] != "TRUSTED_USER"
            or hidden_turn(row["kind"]) or hidden_turn(ev["message_kind"], ev["meta_json"])):
        return False
    lane = guard.projected_lane(board, conv, lane)  # never laxer than the board's record
    if ledger.effective(conv, turn, turn, lane).rank > reader.rank:
        return False
    text = turns.text(int(row["rowid"]))
    if not projected_turn_ok(ev, row["event_id"], text):
        return False  # the board recorded other text here: an interrupted import
    if guard.passages(board, conv).holds(turn, str(text)):
        return False  # holds (part of) a suppressed citation's passage: search lists it not
    return reader is PrivacyLane.PRIVATE or not personal_turn(str(text))  # personal: private


def _conversations(turns: _Turns, board: sqlite3.Connection, guard: EvidenceGuard,
                   ledger: DecisionLedger, key: str, reader: PrivacyLane) -> int:
    if turns.conn is None:
        return 0
    found, settled = 0, None  # rows arrive grouped by conversation
    for row in turns.of(key, permitted_lanes(reader)):
        conv = str(row["conv_id"])
        if conv == settled:
            continue
        if guard.conversation_blocked(board, conv):
            settled = conv
        elif _visible(turns, board, guard, ledger, row, reader):
            found, settled = found + 1, conv
    return found


def _knowledge_projects(board: sqlite3.Connection, tables: set[str],
                        lanes: tuple[str, ...]) -> set[str]:
    if not {"artifacts", "artifact_evidence", "sink_outbox", "sink_receipts"} <= tables or \
            "project_key" not in _cols(board, "artifacts"):
        return set()
    return {str(r[0]) for r in board.execute(
        "SELECT DISTINCT a.project_key FROM artifacts a WHERE a.status IN ('VERIFIED', "
        f"'PUBLISHED') AND a.privacy_lane IN ({_marks(lanes)}) AND a.project_key IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM sink_outbox x WHERE x.artifact_id = a.artifact_id AND "
        "x.op = 'UPSERT' AND x.state = 'COMMITTED')", lanes) if r[0]}


def _canonical_rows(board: sqlite3.Connection, tables: set[str], key: str | None,
                    lanes: tuple[str, ...]) -> list[sqlite3.Row]:
    if "canonical_docs" not in tables or not _cols(board, "canonical_docs") >= _CANONICAL:
        return []  # synced before exact project scope was recorded: never counted
    scope = "project_key = ?" if key is not None else "project_key IS NOT NULL"
    return board.execute(
        f"SELECT project_key, repo_slug, rel_path, destination_fp FROM canonical_docs WHERE "
        f"{scope} AND status = 'SYNCED' AND lane IN ({_marks(lanes)}) AND content_hash IS NOT "
        "NULL", (*((key,) if key is not None else ()), *lanes)).fetchall()


def _bindable(config: AitopsyConfig, key: str, reader: PrivacyLane) -> bool:
    """The key is one `--project KEY` accepts (concrete, known and not restricted)."""
    try:
        bind(config, project=key, max_lane=reader.value, workspace=None)
    except UsageError:
        return False
    return True


def evidence_projects(board: sqlite3.Connection, projection: sqlite3.Connection | None,
                      config: AitopsyConfig, paths: AppPaths, stores: tuple[LocalStore, ...],
                      reader: PrivacyLane) -> list[dict[str, Any]]:
    """``[{project_key, conversations, knowledge, canonical_docs}]`` of projects with any."""
    with board_snapshot(board):  # withdrawals and the events they are checked against
        return _projects(board, projection, config, paths, stores, reader)


def _projects(board: sqlite3.Connection, projection: sqlite3.Connection | None,
              config: AitopsyConfig, paths: AppPaths, stores: tuple[LocalStore, ...],
              reader: PrivacyLane) -> list[dict[str, Any]]:
    lanes = permitted_lanes(reader)
    tables = _tables(board)
    # a raw turn is proven on the board (author, trust, kind, scope): no board events, no proof
    turns = _Turns(projection if {"conversations", "events"} <= tables else None)
    owners = {store.fingerprint(paths) for store in stores}
    keys = turns.projects(lanes) | _knowledge_projects(board, tables, lanes)
    if owners:
        keys |= {str(r["project_key"]) for r in _canonical_rows(board, tables, None, lanes)
                 if r["destination_fp"] in owners and r["project_key"]}
    keys = {k for k in keys if _bindable(config, k, reader)}
    if not keys:
        return []
    index = SuppressionIndex.load(board)  # one snapshot for every project of this call
    matcher = matcher_for(config)
    first = min(keys)
    check = BoardCheck(board, EvidenceGuard(first, index, matcher), DecisionLedger(), first,
                       reader, paths, projection=projection, config=config, stores=stores)
    rows: list[dict[str, Any]] = []
    try:
        for key in sorted(keys):
            guard = EvidenceGuard(key, index, matcher)
            guard.projection = projection  # proves withdrawn text for same-chat repeats
            ledger = DecisionLedger.load(board, key, config)
            check.rebind(key, guard, ledger)
            conversations = _conversations(turns, board, guard, ledger, key, reader)
            knowledge = sum(1 for _ in admitted(check, local=check.local_ids()))
            canonical = sum(
                1 for r in _canonical_rows(board, tables, key, lanes)
                if r["destination_fp"] in owners
                and not matcher.match_path(f"{r['repo_slug']}/{r['rel_path']}"))
            if conversations or knowledge or canonical:
                rows.append({"project_key": key, "conversations": conversations,
                             "knowledge": knowledge, "canonical_docs": canonical})
    finally:
        check.close()
    return rows


__all__ = ["COUNTED", "evidence_projects"]
