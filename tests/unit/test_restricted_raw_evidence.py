"""A pruned candidate's restriction protects its words in every reader that shows them.

Synthetic only. The journeys drive the real CLI (plan-run, a fixture pull worker, run,
verify, sync, search, show and show --run) over one synthetic session with the helpers of
``test_pruned_evidence_floor`` / ``test_privacy_retraction_scope``. A later or earlier run
records a restriction (an explicit private lane or a bucket with a private floor) on the
first sentence of a turn. Raw search, live and pinned ``show`` of the raw turn then need a
private reader, while a disjoint note citing only the other sentence stays ``local_only``.
The policy cases pin the shared :class:`~aitopsy.mcp.guard.DecisionLedger` rule: the record
adds a lane (scoped by project, characters and revision), never a decision or a status,
and a board without the table reads as before.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from test_privacy_retraction_scope import FLOORS, _compile, _restricting
from test_pruned_evidence_floor import BOTH, JOB, REPORT, _board, _claim, _setup

from aitopsy.board.connection import immediate
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.mcp.guard import UNREVIEWED, DecisionLedger

UNRELATED = "This unrelated text was never cited in src/catalog.py."


def _journey(tmp_path: Path, vote: str, order: str) -> tuple[object, str, str, str]:
    cli, home = _setup(tmp_path, FLOORS)
    second = _restricting(vote)
    if order == "control":
        second[1]["quote"] = UNRELATED  # the vote locates nothing: no record
    groups = [[_claim(JOB, quote=JOB)], second]
    if order == "before":
        groups.reverse()
    run = ""
    for group in groups:
        run = _compile(cli, home, group, tmp_path)
        assert cli("sync", "--run", run)["ok"]
    board = _board(tmp_path)
    try:
        (key,) = board.execute("SELECT project_key FROM artifacts LIMIT 1").fetchone()
    finally:
        board.close()
    return cli, str(key), run, order


def _find(cli: object, key: str, lane: str) -> list[dict[str, object]]:
    return cli("search", "catalog", "--project", key, "--max-lane", lane)["results"]  # type: ignore[operator]


@pytest.mark.parametrize("order", ["before", "after", "control"])
@pytest.mark.parametrize("vote", ["lane", "bucket"])
def test_raw_readers_honor_the_excerpt_restriction(tmp_path: Path, vote: str,
                                                   order: str) -> None:
    cli, key, run, order = _journey(tmp_path, vote, order)
    restricted = order != "control"
    private, normal = _find(cli, key, "private"), _find(cli, key, "local_only")
    (raw,) = [r for r in private if r["source"] == "projection"]
    (note,) = [r for r in normal if r["source"] == "kb" and REPORT in str(r)]
    assert raw["privacy_lane"] == ("private" if restricted else "local_only")
    assert (JOB in json.dumps(normal)) is (not restricted)  # raw search at local_only
    assert JOB not in str(note)
    for extra in ([], ["--run", run]):  # live and pinned
        (ref,) = raw["citations"]  # type: ignore[misc]
        code, reply = cli.raw("show", ref, "--project", key, "--lane", "local_only", *extra)  # type: ignore[attr-defined]
        if restricted:
            assert code != 0 and JOB not in json.dumps(reply)
        else:
            assert code == 0 and reply["data"]["privacy_lane"] == "local_only"
        code, reply = cli.raw("show", ref, "--project", key, "--lane", "private", *extra)  # type: ignore[attr-defined]
        assert code == 0 and reply["data"]["verified"] and JOB in json.dumps(reply["data"])
        assert reply["data"]["privacy_lane"] == ("private" if restricted else "local_only")
        # The disjoint note cites only its own sentence: it stays local_only.
        (cite,) = note["citations"]  # type: ignore[misc]
        code, reply = cli.raw("show", cite, "--project", key, "--lane", "local_only", *extra)  # type: ignore[attr-defined]
        assert code == 0 and reply["data"]["verified"], reply
        assert reply["data"]["privacy_lane"] == "local_only"
        assert JOB not in json.dumps(reply["data"])


# -- the shared ledger rule ---------------------------------------------------------------
P, OTHER = "proj-restricted", "proj-elsewhere"
REC = """INSERT INTO evidence_restrictions (restriction_id, run_id, conv_id, segment_idx,
project_key, span_ref, recommended_lane, bucket, floor_lane, created_at)
VALUES (?, 'r0', 'c2', 0, ?, ?, ?, ?, ?, '2026-03-01T00:00:00Z')"""
JOB_REF = SpanRef.from_text("c2", 0, 0, BOTH, 0, len(JOB))
REPORT_REF = SpanRef.from_text("c2", 0, 0, BOTH, len(JOB) + 1, len(BOTH))
WHOLE = SpanRef.from_text("c2", 0, 0, BOTH, 0, len(BOTH))


def _record(board: sqlite3.Connection, rid: str, project: str, lane: str | None = "private",
            bucket: str | None = None, floor: str | None = None,
            ref: SpanRef = JOB_REF) -> None:
    with immediate(board):
        board.execute(REC, (rid, project, ref.format(), lane, bucket, floor))


def test_record_raises_overlapping_text_only_and_never_makes_a_decision(
        board: sqlite3.Connection) -> None:
    _record(board, "x1", P)
    ledger = DecisionLedger.load(board, P)
    assert ledger.lane("c2", 0, 0) is PrivacyLane.PRIVATE  # a raw (whole) turn
    assert ledger.effective("c2", 0, 0, PrivacyLane.LOCAL_ONLY) is PrivacyLane.PRIVATE
    assert ledger.lane("c2", 0, 0, ref=WHOLE, context=BOTH) is PrivacyLane.PRIVATE
    assert ledger.lane("c2", 0, 0, ref=JOB_REF, context=BOTH) is PrivacyLane.PRIVATE
    assert ledger.lane("c2", 0, 0, ref=REPORT_REF, context=BOTH) is None  # disjoint excerpt
    assert ledger.effective("c2", 0, 0, PrivacyLane.LOCAL_ONLY, ref=REPORT_REF,
                            context=BOTH) is PrivacyLane.LOCAL_ONLY
    assert ledger.lane("c2", 1, 1) is None and ledger.lane("c1", 0, 0) is None
    assert ledger.status("c2", 0, 0) == UNREVIEWED  # never a decision, never current
    assert not ledger.superseded("c2", 0, 0)


def test_record_is_scoped_to_its_project_and_revision(board: sqlite3.Connection) -> None:
    _record(board, "x1", OTHER)
    assert DecisionLedger.load(board, P).lane("c2", 0, 0) is None  # another project
    _record(board, "x2", P)
    edited = "In src/catalog.py limit invoice imports to nine parallel jobs. " + REPORT
    ledger = DecisionLedger.load(board, P)
    # Another revision of the turn: the record's digest no longer verifies those characters.
    assert ledger.lane("c2", 0, 0, ref=SpanRef.from_text("c2", 0, 0, edited, 0, len(edited)),
                       context=edited) is None
    assert ledger.lane("c2", 0, 0) is PrivacyLane.PRIVATE  # unplaced: kept by turn


def test_record_floors_join_recorded_and_current_bucket_floors(
        board: sqlite3.Connection) -> None:
    from aitopsy.config import AitopsyConfig

    _record(board, "x1", P, lane=None, bucket="infra_ops", floor="private")
    assert DecisionLedger.load(board, P).lane("c2", 0, 0) is PrivacyLane.PRIVATE  # recorded
    with immediate(board):
        board.execute("DELETE FROM evidence_restrictions")
    _record(board, "x2", P, lane=None, bucket="infra_ops", floor=None)
    assert DecisionLedger.load(board, P).lane("c2", 0, 0) is None  # no floor known
    cfg = AitopsyConfig()
    cfg.privacy.bucket_floors["infra_ops"] = "private"
    assert DecisionLedger.load(board, P, cfg).lane("c2", 0, 0) is PrivacyLane.PRIVATE
    _record(board, "x3", P, lane="cloud", ref=REPORT_REF)  # a loose vote never loosens
    assert DecisionLedger.load(board, P).effective(
        "c2", 0, 0, PrivacyLane.LOCAL_ONLY, ref=REPORT_REF,
        context=BOTH) is PrivacyLane.LOCAL_ONLY


def test_a_board_without_the_table_keeps_reading(board: sqlite3.Connection) -> None:
    board.execute("DROP TABLE evidence_restrictions")
    ledger = DecisionLedger.load(board, P)
    assert ledger.lane("c2", 0, 0) is None and ledger.status("c2", 0, 0) == UNREVIEWED
    assert DecisionLedger().lane("c2", 0, 0, ref=WHOLE, context=BOTH) is None  # stand-in
