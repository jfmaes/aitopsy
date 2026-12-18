"""A reported fix resolves only the open problem it is grounded on (synthetic data only).

Covers the deterministic folder, model proposals (full and salvaged), chronology (a
backfilled past fix never closes a newer problem), subject (a shared file or anchor alone
binds nothing), ambiguity (the problem stays open, the fix stays knowledge), repeated
reports of one problem, statements that leave a problem open, unknown provenance and
replay. The supported fix is always kept as a decision.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_fastpath import deterministic_op, salvage_proposal
from aitopsy.pipeline.fold_mysteries import annotate, resolution_targets
from aitopsy.pipeline.replay import Report
from aitopsy.pipeline.replay_fold import verify_fold_logs

PROJECT = "proj-issues-12345678"
ONE = "The cache rebuild in src/cache.py is flaky during concurrent database initialization."
TWO = "The item thumbnail export in src/cache.py is flaky while reading monochrome images."
FIX_ONE = ("The cache rebuild in src/cache.py was fixed by sorting all database rows before "
           "initialization.")
FIX_TWO = "The item thumbnail export in src/cache.py was fixed by scaling monochrome images."
OTHER_FIX = ("The currency rounding mismatch in src/cache.py was fixed by using decimal "
             "arithmetic.")


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 24, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, day: int | None,
         run: str = "r1", project: str | None = PROJECT, turn: int = 0,
         anchors: tuple[str, ...] = ("src/cache.py",)) -> str:
    cid = f"m{idx:05d}"
    ref = SpanRef.from_text(conv, turn, turn, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,?,?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only','general_dev')",
        (cid, run, conv, claim, claim, ref, json.dumps(list(anchors)), project,
         None if day is None else f"2026-03-{day:02d}T12:00:00Z"),
    )
    return cid


def _next_run(db: sqlite3.Connection, run: str, convs: list[str]) -> None:
    db.commit()
    ledger.create_run(db, run)
    db.execute("BEGIN")
    db.execute("PRAGMA defer_foreign_keys = ON")
    for table in ("chat_ledger", "segment_ledger"):
        for conv in convs:
            db.execute(f"UPDATE {table} SET run_id = ? WHERE conv_id = ?", (run, conv))


def _status(db: sqlite3.Connection) -> dict[str, tuple[str, str | None]]:
    return {str(q): (str(s), r) for q, s, r in db.execute(
        "SELECT question, status, resolved_by FROM open_mysteries")}


def _active(db: sqlite3.Connection) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE'"))


def _replays(db: sqlite3.Connection, project: str = PROJECT) -> None:
    report = Report()
    verify_fold_logs(db, [project], report)
    assert report.failures == []


def test_the_corresponding_fix_resolves_its_problem_and_is_kept(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    fix = _add(db, 1, convs[1], FIX_ONE, day=3)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"OPEN_MYSTERY": 1, "RESOLVE_MYSTERY": 1,
                                         "ADD_DECISION": 1}
    assert _status(db) == {ONE: ("RESOLVED", fix)}
    assert _active(db) == [FIX_ONE]
    _replays(db)


def test_a_fix_of_another_problem_in_the_same_file_never_closes_it(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], OTHER_FIX, day=3)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"OPEN_MYSTERY": 1, "ADD_DECISION": 1}
    assert _status(db) == {ONE: ("OPEN", None)}
    assert _active(db) == [OTHER_FIX]  # the supported fix stays knowledge


@pytest.mark.parametrize(("fix", "expect"), [
    (FIX_ONE, {ONE: "RESOLVED", TWO: "OPEN"}),
    (FIX_TWO, {ONE: "OPEN", TWO: "RESOLVED"}),
])
def test_two_open_problems_resolve_only_the_matching_one(board, fix, expect) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], TWO, day=2)
    _add(db, 2, convs[2], fix, day=3)
    db.commit()
    fold_run(db, "r1")
    assert {q: s for q, (s, _r) in _status(db).items()} == expect
    _replays(db)


def test_a_backfilled_older_fix_never_closes_a_newer_problem(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=8)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], FIX_ONE, day=3, run="r2")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"ADD_DECISION": 1}
    assert _status(db) == {ONE: ("OPEN", None)}
    assert _active(db) == [FIX_ONE]


def test_a_later_fix_in_a_later_run_still_resolves(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[1]])
    fix = _add(db, 1, convs[1], FIX_ONE, day=5, run="r2")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"RESOLVE_MYSTERY": 1, "ADD_DECISION": 1}
    assert _status(db) == {ONE: ("RESOLVED", fix)}


def test_a_fix_in_another_file_is_another_problem(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], FIX_ONE.replace("src/cache.py", "src/loader.py"), day=3,
         anchors=("src/loader.py",))
    db.commit()
    fold_run(db, "r1")
    assert _status(db) == {ONE: ("OPEN", None)}


def test_an_ambiguous_fix_keeps_both_problems_open(board) -> None:
    db, convs = board
    first = "The nightly export in src/cache.py is flaky for archived invoices."
    second = "The nightly export in src/cache.py is flaky for archived receipts."
    _add(db, 0, convs[0], first, day=1)
    _add(db, 1, convs[1], second, day=2)
    fix = "The nightly export in src/cache.py was fixed by retrying archived downloads."
    _add(db, 2, convs[2], fix, day=3)
    db.commit()
    fold_run(db, "r1")
    assert {q: s for q, (s, _r) in _status(db).items()} == {first: "OPEN", second: "OPEN"}
    assert _active(db) == [fix]


def test_one_fix_closes_every_open_report_of_the_same_problem(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], ONE.replace("is flaky", "is intermittently flaky"), day=2)
    _add(db, 2, convs[2], TWO, day=2)
    fix = _add(db, 3, convs[3], FIX_ONE, day=4)
    db.commit()
    fold_run(db, "r1")
    status = _status(db)
    assert status[ONE] == ("RESOLVED", fix)
    assert status[ONE.replace("is flaky", "is intermittently flaky")] == ("RESOLVED", fix)
    assert status[TWO] == ("OPEN", None)
    _replays(db)


@pytest.mark.parametrize("claim", [
    "The cache rebuild in src/cache.py was not fixed by sorting the database rows.",
    "The cache rebuild in src/cache.py is still flaky; the root cause is unclear.",
    "The cache rebuild in src/cache.py turned out fine after the tests passed.",
    "The cache rebuild in src/cache.py was resolved by itself overnight.",
])
def test_statements_that_leave_the_problem_open_resolve_nothing(board, claim: str) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], claim, day=3)
    db.commit()
    fold_run(db, "r1")
    assert _status(db)[ONE] == ("OPEN", None)


def test_unknown_time_uses_turn_order_within_one_conversation(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=None, turn=4)
    early = {"candidate_id": "x", "claim": FIX_ONE, "conv_id": convs[0], "ts": None,
             "span_ref": SpanRef.from_text(convs[0], 2, 2, FIX_ONE, 0, 10).format()}
    late = dict(early, span_ref=SpanRef.from_text(convs[0], 6, 6, FIX_ONE, 0, 10).format())
    db.commit()
    fold_run(db, "r1")
    mysteries = [dict(r) for r in db.execute("SELECT * FROM open_mysteries")]
    annotate(db, PROJECT, mysteries)
    assert resolution_targets(early, mysteries) == []
    assert resolution_targets(late, mysteries) == [mysteries[0]["mystery_id"]]


def test_unknown_provenance_resolves_only_within_its_conversation(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1, project=None)
    _add(db, 1, convs[1], FIX_ONE, day=3, project=None)
    db.commit()
    fold_run(db, "r1")
    assert _status(db) == {ONE: ("OPEN", None)}


def _state(db: sqlite3.Connection) -> list[dict]:
    mysteries = [dict(r) for r in db.execute(
        "SELECT * FROM open_mysteries WHERE status = 'OPEN' ORDER BY created_at")]
    annotate(db, PROJECT, mysteries)
    return mysteries


def _row(db: sqlite3.Connection, cid: str) -> dict:
    row = dict(db.execute("SELECT c.*, 'local_only' AS src_lane FROM candidates c "
                          "WHERE candidate_id = ?", (cid,)).fetchone())
    row["human_typed"] = True
    return row


def test_a_model_chosen_target_cannot_close_another_problem(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=1)
    _add(db, 1, convs[1], TWO, day=2)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[2]])
    cid = _add(db, 2, convs[2], FIX_TWO, day=4, run="r2")
    db.commit()
    mysteries = _state(db)
    ids = {m["question"]: m["mystery_id"] for m in mysteries}
    row = _row(db, cid)
    wrong = [{"kind": "RESOLVE_MYSTERY", "candidate_ids": [cid], "target_id": ids[ONE],
              "text": FIX_TWO, "span_refs": [row["span_ref"]]}]
    assert valid_proposal(wrong, [row], [], mysteries) is None
    right = [dict(wrong[0], target_id=ids[TWO])]
    assert valid_proposal(right, [row], [], mysteries) is not None
    salvaged = salvage_proposal(wrong + right, [row], [], mysteries, by_id={cid: row},
                                dec_meta={}, det_op_fn=deterministic_op)
    assert [(op["kind"], op["target_id"]) for op in salvaged] == [
        ("RESOLVE_MYSTERY", ids[TWO])]


def test_a_model_cannot_close_a_newer_problem_with_an_old_report(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], ONE, day=8)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[1]])
    cid = _add(db, 1, convs[1], FIX_ONE, day=3, run="r2")
    db.commit()
    mysteries = _state(db)
    row = _row(db, cid)
    proposal = [{"kind": "RESOLVE_MYSTERY", "candidate_ids": [cid],
                 "target_id": mysteries[0]["mystery_id"], "text": FIX_ONE,
                 "span_refs": [row["span_ref"]]}]
    assert valid_proposal(proposal, [row], [], mysteries) is None
