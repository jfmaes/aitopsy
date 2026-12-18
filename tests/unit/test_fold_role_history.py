"""Founding-role history in R1 Project Fold (synthetic, fictional organizations only).

An explicit typed denial retires every affirmation it clearly covers (dated, titled,
disambiguated or equivalently worded), an affirmation never comes back once such a denial
is current (a late re-import is stale history, a newer reversal is review-only), uncertain
relations are contested history in either direction, and another organization, an
employment statement or another conversation of unknown provenance is untouched. The
proposed path can only add what the deterministic path adds. Replay reproduces it all.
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
from aitopsy.pipeline.fold_checks import (
    AuthorityReader,
    apply_op,
    decision_meta_map,
    valid_proposal,
)
from aitopsy.pipeline.fold_index import FoldIndex
from aitopsy.pipeline.replay import Report
from aitopsy.pipeline.replay_fold import refold_run, verify_fold_logs

PROJECT = "proj-roles-12345678"
ORG = "Larkspur"
DENY = f"I never co-founded {ORG}."


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 24, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, day: int, run: str = "r1",
         project: str | None = PROJECT, kind: str = "knowledge_doc",
         bucket: str = "personal") -> str:
    cid = f"k{idx:05d}"
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,?,?,0,?,?,?,?,'[]',?,?,'now','private',?)",
        (cid, run, conv, kind, claim, claim, ref, project, f"2026-03-{day:02d}T12:00:00Z",
         bucket),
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


def _active(db: sqlite3.Connection, project: str = PROJECT) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE' AND project_key = ?",
        (project,)))


def _ops(db: sqlite3.Connection, run: str) -> list[tuple[str, str | None]]:
    return [(str(k), json.loads(p or "{}").get("reason")) for k, p in db.execute(
        "SELECT op_kind, payload_json FROM project_folds WHERE run_id = ? ORDER BY seq", (run,))]


def _replays(db: sqlite3.Connection, project: str = PROJECT) -> None:
    report = Report()
    verify_fold_logs(db, [project], report)
    assert report.failures == []


def _two_runs(db, convs, first: str, second: str, *, first_day: int, second_day: int
              ) -> list[tuple[str, str | None]]:
    _add(db, 0, convs[0], first, day=first_day)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], second, day=second_day, run="r2")
    db.commit()
    fold_run(db, "r2")
    return _ops(db, "r2")


@pytest.mark.parametrize("earlier", [
    f"I co-founded {ORG}.",
    f"I co-founded {ORG} in 2018.",
    f"I was the co-founder of {ORG}.",
    f"I\u2019m a cofounder of {ORG}.",
    f"I co\u2011founded {ORG} in March 2018.",
    f"I co-founded the analytics startup {ORG} back in 2018.",
    f"I co-founded {ORG}, Inc. in 2018.",
    f"I co-founded {ORG} (the logistics company) as CTO.",
    f"I CO-FOUNDED {ORG.upper()} IN 2018.",
    f"I was one of the founders of {ORG}.",
])
def test_a_typed_denial_retires_every_equivalent_affirmation(board, earlier: str) -> None:
    db, convs = board
    assert _two_runs(db, convs, earlier, DENY, first_day=1, second_day=9) == [
        ("SUPERSEDE", None)]
    assert _active(db) == [DENY]
    _replays(db)


def test_exact_disagreement_on_the_dated_role_retires_it(board) -> None:
    db, convs = board
    ops = _two_runs(db, convs, f"I co-founded {ORG} in 2018.",
                    f"I did not co-found {ORG} in 2018.", first_day=1, second_day=9)
    assert ops == [("SUPERSEDE", None)]
    assert _active(db) == [f"I did not co-found {ORG} in 2018."]


def test_late_import_of_an_older_affirmation_stays_history(board) -> None:
    db, convs = board
    ops = _two_runs(db, convs, DENY, f"I co-founded {ORG} in 2018.", first_day=9, second_day=1)
    assert ops == [("NOOP", "stale_restatement")]
    assert _active(db) == [DENY]
    held = db.execute("SELECT COUNT(*) FROM project_folds WHERE run_id = 'r2' AND "
                      "payload_json LIKE '%k00001%'").fetchone()[0]
    assert held == 1  # recorded, never silently dropped
    _replays(db)


def test_a_newer_reversal_of_a_denial_is_review_only(board) -> None:
    db, convs = board
    ops = _two_runs(db, convs, DENY, f"I co-founded {ORG}.", first_day=1, second_day=9)
    assert ops == [("NOOP", "contested_role")]
    assert _active(db) == [DENY]


def test_an_older_denial_imported_late_converges_to_the_same_state(board) -> None:
    db, convs = board
    ops = _two_runs(db, convs, f"I co-founded {ORG} in 2018.", DENY, first_day=9, second_day=1)
    assert ops == [("SUPERSEDE", None)]
    assert _active(db) == [DENY]


@pytest.mark.parametrize("kept", [
    f"I co-founded {ORG} Health.",
    f"I co-founded {ORG}er Labs.",
    f"I worked at {ORG}.",
    f"I previously worked at {ORG} as an employee.",
    "I co-founded Brightmoor in 2018.",
])
def test_other_organizations_and_relationships_are_untouched(board, kept: str) -> None:
    db, convs = board
    assert _two_runs(db, convs, kept, DENY, first_day=1, second_day=9) == [
        ("ADD_DECISION", None)]
    assert _active(db) == sorted([kept, DENY])


@pytest.mark.parametrize(("earlier", "later"), [
    (f"I founded {ORG}.", DENY),  # a co-founding denial does not cover a sole founder
    (f"I co-founded {ORG}.", f"I never co-founded {ORG} in 2018."),  # narrower than claimed
    (f"I co-founded {ORG} as CTO.", f"I am not the founder of {ORG}."),
])
def test_uncertain_contradictions_are_contested_history(board, earlier, later) -> None:
    db, convs = board
    assert _two_runs(db, convs, earlier, later, first_day=1, second_day=9) == [
        ("NOOP", "contested_role")]
    assert _active(db) == [earlier]  # nothing retired, nothing new promoted


def test_a_denial_dated_in_another_year_is_consistent(board) -> None:
    db, convs = board
    later = f"I never co-founded {ORG} in 2018."
    assert _two_runs(db, convs, f"I co-founded {ORG} in 2019.", later, first_day=1,
                     second_day=9) == [("ADD_DECISION", None)]
    assert _active(db) == sorted([f"I co-founded {ORG} in 2019.", later])


def test_a_broader_denial_covers_a_co_founding_claim(board) -> None:
    db, convs = board
    assert _two_runs(db, convs, f"I co-founded {ORG}.", f"I never founded {ORG}.",
                     first_day=1, second_day=9) == [("SUPERSEDE", None)]


def test_compound_statements_bind_only_the_exactly_named_organization(board) -> None:
    db, convs = board
    compound = f"I worked at {ORG} as its co-founder before joining another firm."
    other = f"I worked at {ORG} Health as its co-founder before joining another firm."
    _add(db, 0, convs[0], compound, day=1)
    _add(db, 1, convs[1], other, day=2)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[2]])
    _add(db, 2, convs[2], DENY, day=9, run="r2")
    db.commit()
    fold_run(db, "r2")
    assert _active(db) == sorted([DENY, other])


def test_repeated_evidence_merges_across_case_unicode_and_apostrophes(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], f"I co-founded {ORG}.", day=1)
    _add(db, 1, convs[1], f"I co\u2010founded {ORG}.", day=2)
    _add(db, 2, convs[2], f"I\u2019m a co-founder of {ORG}.", day=3)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 2}
    assert _active(db) == [f"I co-founded {ORG}."]


def test_a_dated_restatement_updates_and_an_older_one_is_history(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], f"I co-founded {ORG}.", day=2)
    _add(db, 1, convs[1], f"I co-founded {ORG} in 2018.", day=5)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "SUPERSEDE": 1}
    _next_run(db, "r2", [convs[2]])
    _add(db, 2, convs[2], f"I co-founded {ORG} in 2017.", day=1, run="r2")
    db.commit()
    assert _ops(db, "r2") == [] and fold_run(db, "r2")["ops"] == {"NOOP": 1}
    assert _ops(db, "r2") == [("NOOP", "stale_restatement")]
    assert _active(db) == [f"I co-founded {ORG} in 2018."]


def test_every_head_of_a_legacy_board_is_retired(board) -> None:
    db, convs = board
    heads = [f"I co-founded {ORG}.", f"I co-founded {ORG} in 2018.", f"I founded {ORG}."]
    for seq, (claim, conv) in enumerate(zip(heads, convs, strict=False)):
        cid = _add(db, seq, conv, claim, day=seq + 1)
        ref = db.execute("SELECT span_ref FROM candidates WHERE candidate_id = ?",
                         (cid,)).fetchone()[0]
        apply_op(db, "r1", PROJECT, seq, {
            "kind": "ADD_DECISION", "candidate_ids": [cid], "span_refs": [ref], "text": claim,
            "new_id": f"dr_legacy{seq}", "floor_lane": "private", "buckets": ["personal"],
            "kind_group": "synthesis"})  # an older fold kept every wording as a head
    _next_run(db, "r2", [convs[5]])
    _add(db, 5, convs[5], f"I never founded {ORG}.", day=9, run="r2")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 3}
    assert _active(db) == [f"I never founded {ORG}."] * 3
    _replays(db)


def test_an_untyped_denial_never_retires_a_typed_role(board) -> None:
    db, convs = board
    db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (convs[1],))
    ops = _two_runs(db, convs, f"I co-founded {ORG}.", DENY, first_day=1, second_day=9)
    assert ops == [("NOOP", "unconfirmed_contradiction")]
    assert _active(db) == [f"I co-founded {ORG}."]


def test_unknown_provenance_relates_only_within_one_conversation(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], f"I co-founded {ORG}.", day=1, project=None)
    _add(db, 1, convs[1], f"I co-founded {ORG}.", day=1, project=None)
    _add(db, 2, convs[0], DENY, day=9, project=None)
    db.commit()
    fold_run(db, "r1")
    unknown = db.execute("SELECT DISTINCT project_key FROM decision_records").fetchone()[0]
    assert _active(db, unknown) == sorted([f"I co-founded {ORG}.", DENY])
    _replays(db, unknown)


@pytest.mark.parametrize("clipped", [f"I never co-founded {ORG[:4]}\u2026",
                                     f"Maybe I never co-founded {ORG}."])
def test_clipped_or_hedged_denials_retire_nothing(board, clipped: str) -> None:
    db, convs = board
    ops = _two_runs(db, convs, f"I co-founded {ORG}.", clipped, first_day=1, second_day=9)
    assert ("SUPERSEDE", None) not in ops
    assert f"I co-founded {ORG}." in _active(db)


def test_the_proposed_path_cannot_add_a_denied_role(board) -> None:
    db, convs = board
    _add(db, 0, convs[0], DENY, day=9)
    db.commit()
    fold_run(db, "r1")
    _next_run(db, "r2", [convs[1]])
    cid = _add(db, 1, convs[1], f"I co-founded {ORG} in 2018.", day=1, run="r2")
    db.commit()
    row = dict(db.execute("SELECT c.*, 'private' AS src_lane FROM candidates c "
                          "WHERE candidate_id = ?", (cid,)).fetchone())
    row["human_typed"] = True
    decisions = [dict(r) for r in db.execute(
        "SELECT * FROM decision_records WHERE status = 'ACTIVE'")]
    meta = decision_meta_map(db, PROJECT, reader=AuthorityReader(db))
    proposal = [{"kind": "ADD_DECISION", "candidate_ids": [cid], "text": row["claim"],
                 "span_refs": [row["span_ref"]]}]
    assert valid_proposal(proposal, [row], decisions, [], dec_meta=meta,
                          index=FoldIndex(decisions)) is None
    fresh = dict(row, claim=f"I co-founded {ORG} Health.", quote=f"I co-founded {ORG} Health.")
    allowed = [{"kind": "ADD_DECISION", "candidate_ids": [cid], "text": fresh["claim"],
                "span_refs": [fresh["span_ref"]]}]
    assert valid_proposal(allowed, [fresh], decisions, [], dec_meta=meta,
                          index=FoldIndex(decisions)) is not None


def test_refold_reproduces_the_recorded_role_history(board) -> None:
    db, convs = board
    _two_runs(db, convs, f"I co-founded {ORG} in 2018.", DENY, first_day=1, second_day=9)
    got = refold_run(db, run_id="r2")
    assert got["supersede_edges"]["added"] == [] and got["supersede_edges"]["removed"] == []
    assert got["decisions"]["delta"] == 0
