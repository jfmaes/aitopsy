"""Model proposals obey the deterministic Fold policy; authority survives source changes.

Synthetic boards only. A proposed ``ADD_DECISION`` that would keep two contradictory values
current, let an assistant-only claim compete with a typed instruction, or restate older
history as new, is refused and folded deterministically instead; a proposed
``OPEN_MYSTERY`` cannot hide a definite fact. Authorship is read from the evidence a run
froze: a later re-import that rewrites ``events`` leaves the decision unclassifiable
(conservative) rather than downgraded.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import (
    HUMAN_KEY,
    UNCLASSIFIED_REASON,
    UNCONFIRMED_REASON,
    AuthorityReader,
    authority_hold,
    decision_meta_map,
    valid_proposal,
    with_authority,
)
from aitopsy.pipeline.fold_index import DecMeta

PROJECT = "proj-demo-12345678"
TIMEOUT = ("Set database connection pool timeout inside src/cache.py to {} seconds before "
           "retrying failed requests during automated staging deployments under load.")
OTHER = "Rotate event journals in src/buffer.py after every successful nightly export run."


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 8, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, run: str = "r1",
         author: str | None = None) -> str:
    cid = f"k{idx:05d}"
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,?,?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only','general_dev')",
        (cid, run, conv, claim, claim, ref,
         json.dumps(["src/buffer.py" if "buffer" in claim else "src/cache.py"]), PROJECT,
         f"2026-03-01T00:00:{idx:02d}Z"),
    )
    if author:
        db.execute("UPDATE events SET author_kind = ? WHERE conv_id = ?", (author, conv))
    return cid


def _next_run(db: sqlite3.Connection, run: str, conv: str) -> None:
    db.commit()
    ledger.create_run(db, run)
    db.execute("BEGIN")
    db.execute("PRAGMA defer_foreign_keys = ON")
    for table in ("chat_ledger", "segment_ledger"):
        db.execute(f"UPDATE {table} SET run_id = ? WHERE conv_id = ?", (run, conv))


def _active(db: sqlite3.Connection) -> list[str]:
    return [r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE' ORDER BY statement")]


def _reasons(db: sqlite3.Connection, run: str) -> list[str | None]:
    return [r[0] for r in db.execute(
        "SELECT json_extract(payload_json, '$.reason') FROM project_folds WHERE run_id = ? "
        "ORDER BY seq", (run,))]


def _proposer(*ops: dict[str, Any]) -> Callable[[dict[str, Any]], list[dict[str, Any]]]:
    return lambda _request: [dict(op) for op in ops]


# -- proposals ----------------------------------------------------------------------------
def test_proposed_add_never_keeps_two_contradictory_values(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    _add(db, 1, convs[0], TIMEOUT.format(30))
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1}
    _next_run(db, "r2", convs[1])
    new = _add(db, 2, convs[1], TIMEOUT.format(60), run="r2")
    db.commit()
    ops = fold_run(db, "r2", propose=_proposer(
        {"kind": "ADD_DECISION", "candidate_ids": [new], "text": TIMEOUT.format(60)}))["ops"]
    assert ops == {"SUPERSEDE": 1}  # the deterministic folder decided, as without a model
    assert _active(db) == [TIMEOUT.format(60)]


def test_proposed_add_never_lets_an_assistant_claim_compete_with_a_typed_one(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    _add(db, 1, convs[0], TIMEOUT.format(30))
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", convs[1])
    new = _add(db, 2, convs[1], TIMEOUT.format(60), run="r2", author="assistant")
    db.commit()
    ops = fold_run(db, "r2", propose=_proposer(
        {"kind": "ADD_DECISION", "candidate_ids": [new], "text": TIMEOUT.format(60)}))["ops"]
    assert ops == {"NOOP": 1} and _reasons(db, "r2") == [UNCONFIRMED_REASON]
    assert _active(db) == [TIMEOUT.format(30)]


def test_contradictory_adds_in_one_proposal_fold_as_an_update(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    first = _add(db, 1, convs[0], TIMEOUT.format(30))
    second = _add(db, 2, convs[1], TIMEOUT.format(60))
    other = _add(db, 3, convs[2], OTHER)
    db.commit()
    ops = fold_run(db, "r1", propose=_proposer(
        {"kind": "ADD_DECISION", "candidate_ids": [first], "text": TIMEOUT.format(30)},
        {"kind": "ADD_DECISION", "candidate_ids": [second], "text": TIMEOUT.format(60)},
        {"kind": "ADD_DECISION", "candidate_ids": [other], "text": OTHER}))["ops"]
    assert ops == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert _active(db) == sorted([TIMEOUT.format(60), OTHER])


def test_proposed_mystery_cannot_hide_a_definite_fact(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    fact = _add(db, 1, convs[0], TIMEOUT.format(30))
    db.commit()
    ops = fold_run(db, "r1", propose=_proposer(
        {"kind": "OPEN_MYSTERY", "candidate_ids": [fact], "text": TIMEOUT.format(30)}))["ops"]
    assert ops == {"ADD_DECISION": 1} and _active(db) == [TIMEOUT.format(30)]


def test_valid_proposal_reads_but_never_changes_the_callers_index(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    from aitopsy.pipeline.fold_index import FoldIndex

    db, convs = board
    first = _add(db, 1, convs[0], TIMEOUT.format(30))
    db.commit()
    rows = with_authority(db, db.execute("SELECT *, 'local_only' AS src_lane FROM candidates"
                                         ).fetchall())
    index = FoldIndex()
    ops = valid_proposal(
        [{"kind": "ADD_DECISION", "candidate_ids": [first], "text": TIMEOUT.format(30)}],
        rows, [], [], index=index)
    assert ops is not None and len(index) == 0


# -- authority from frozen evidence -----------------------------------------------------------
def _typed_then_reimported(db: sqlite3.Connection, convs: list[str]) -> str:
    _add(db, 1, convs[0], TIMEOUT.format(30))
    db.commit()
    fold_run(db, "r1")
    # A re-import rewrites the session: new snapshot, the typed turn now reads as assistant.
    db.execute("INSERT INTO snapshots VALUES ('sn2', 'st1', 'file_copy', '/tmp/snap2', 'dg2', 10, "
               "1, '{}', '2026-03-02')")
    db.execute("UPDATE conversations SET snapshot_id = 'sn2' WHERE conv_id = ?", (convs[0],))
    db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (convs[0],))
    db.commit()
    return str(db.execute("SELECT decision_id FROM decision_records").fetchone()[0])


def test_reimport_leaves_authority_unclassified_never_downgraded(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    did = _typed_then_reimported(db, convs)
    meta = decision_meta_map(db, PROJECT)[did]
    assert meta.human is None and meta.drift  # the live events are not that run's evidence
    _next_run(db, "r2", convs[1])
    _add(db, 2, convs[1], TIMEOUT.format(60), run="r2", author="assistant")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"NOOP": 1}
    assert _reasons(db, "r2") == [UNCLASSIFIED_REASON]
    assert _active(db) == [TIMEOUT.format(30)]


def test_reimport_never_blocks_a_typed_correction(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    _typed_then_reimported(db, convs)
    _next_run(db, "r2", convs[1])
    _add(db, 2, convs[1], TIMEOUT.format(60), run="r2")  # typed by the user
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}
    assert _active(db) == [TIMEOUT.format(60)]


def test_unchanged_sources_keep_ordinary_authority(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    _add(db, 1, convs[0], TIMEOUT.format(30), author="assistant")
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", convs[1])
    _add(db, 2, convs[1], TIMEOUT.format(60), run="r2", author="assistant")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}  # same author: an ordinary update
    reader = AuthorityReader(db)
    (ref,) = db.execute("SELECT span_ref FROM candidates WHERE run_id = 'r2'").fetchone()
    assert reader.cites("r2", ref) == (False, False)


@pytest.mark.parametrize(("mine", "theirs", "hold"), [
    (True, DecMeta("synthesis", frozenset(), human=True), None),
    (False, DecMeta("synthesis", frozenset(), human=True), UNCONFIRMED_REASON),
    (False, DecMeta("synthesis", frozenset(), human=False), None),
    (False, DecMeta("synthesis", frozenset(), human=None), None),
    (False, DecMeta("synthesis", frozenset(), human=None, drift=True), UNCLASSIFIED_REASON),
    (None, DecMeta("synthesis", frozenset(), human=True), None),
    (True, DecMeta("synthesis", frozenset(), human=None, drift=True), None),
])
def test_authority_hold_matrix(mine: bool | None, theirs: DecMeta, hold: str | None) -> None:
    assert authority_hold({HUMAN_KEY: mine}, theirs) == hold


def test_unclassified_candidate_never_replaces_a_typed_decision() -> None:
    typed = DecMeta("synthesis", frozenset(), human=True)
    drifted = {HUMAN_KEY: None, "authority_drift": True}
    assert authority_hold(drifted, typed) == UNCLASSIFIED_REASON
    assert authority_hold(drifted, DecMeta("synthesis", frozenset(), human=False)) is None


def test_board_without_transcript_judges_nothing_it_cannot_see(
        board: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = board
    did = _typed_then_reimported(db, convs)
    db.execute("DELETE FROM events WHERE conv_id = ?", (convs[0],))  # e.g. a scratch refold
    db.commit()
    meta = decision_meta_map(db, PROJECT)[did]
    assert meta.human is None and not meta.drift
