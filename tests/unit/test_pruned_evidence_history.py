"""A pruned candidate's privacy restriction outlives its submission.

Synthetic only. The journeys drive the real CLI (plan-run, a fixture pull worker, run,
verify, sync) twice over one synthetic session with the helpers of
``test_pruned_evidence_floor``. A pruned candidate that located an excerpt and asked for a
restriction leaves one text-free record (verified span, scope, lane, bucket) on the board,
so a note citing overlapping characters is restricted whichever run delivered it first,
while other characters, other scopes and a board without the table keep their behavior.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pull_session_fixtures import Cli
from test_pruned_evidence_floor import (
    BOTH,
    JOB,
    REPORT,
    SECRET_WORDS,
    UNSUPPORTED,
    _board,
    _claim,
    _delivered,
    _run,
    _setup,
    _submit,
)

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.pipeline import classification
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import UnitDecision

TABLE = "evidence_restrictions"
DISPUTED = "In src/catalog.py limit invoice imports to sixty parallel jobs."
NOTE = [_claim(JOB, quote=JOB)]


def _restricting(quote: str = JOB, **vote: str) -> list[dict[str, object]]:
    return [_claim(REPORT, quote=REPORT), _claim(DISPUTED, quote=quote, **vote)]


def _restrictions(tmp_path: Path) -> list[dict[str, object]]:
    with closing(_board(tmp_path)) as conn:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {TABLE}")]


def _note_lanes(tmp_path: Path) -> dict[str, set[str]]:
    """Every compiled copy's lane, per note (a later run may compile its own copy)."""
    with closing(_board(tmp_path)) as conn:
        rows = conn.execute("SELECT title, privacy_lane FROM artifacts "
                            "WHERE kind <> 'memory_map' AND status IN "
                            "('VERIFIED', 'PUBLISHED')").fetchall()
    out: dict[str, set[str]] = {}
    for title, lane in rows:
        key = "job" if "invoice" in title else "report" if "compress" in title else title
        out.setdefault(key, set()).add(lane)
    return out


def _sync_all(cli: Cli, tmp_path: Path) -> None:
    with closing(_board(tmp_path)) as conn:
        runs = sorted(r[0] for r in conn.execute("SELECT run_id FROM runs"))
    for run_id in runs:
        assert cli("sync", "--run", run_id)["ok"]
        assert cli("verify", "--run", run_id, "--level", "all")["ok"]


def _settle(cli: Cli, home: Path, tmp_path: Path, again: list[dict[str, object]],
            job: str) -> None:
    """Confirm every withdrawal, let one more run recompile what was held, deliver it.

    The established contract for a note restricted after delivery: the looser copy is
    withdrawn first and never coexists with a stricter one.
    """
    _sync_all(cli, tmp_path)
    assert _delivered(tmp_path).get("job") in (None, job)  # never a looser copy
    _run(cli, home, again, tmp_path)
    _sync_all(cli, tmp_path)


def _assert_text_free(tmp_path: Path) -> None:
    for row in _restrictions(tmp_path):
        blob = json.dumps(row, default=str)
        assert "sixty" not in blob and SECRET_WORDS not in blob and "invoice" not in blob
    with closing(_board(tmp_path)) as conn:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({TABLE})")}
        claims = [r[0] for r in conn.execute("SELECT claim FROM candidates")]
    assert not cols & {"claim", "quote", "text", "rationale", "candidate_id"}
    assert DISPUTED not in claims  # never a candidate


# -- journeys: both orders, controls, failures -------------------------------------------
@pytest.mark.parametrize("restrict_first", [False, True])
def test_a_restriction_reaches_the_note_of_another_run_in_either_order(
        tmp_path: Path, restrict_first: bool) -> None:
    cli, home = _setup(tmp_path)
    runs = [_restricting(recommended_lane="private"), NOTE]
    for claims in runs if restrict_first else runs[::-1]:
        _run(cli, home, claims, tmp_path)
    _settle(cli, home, tmp_path, runs[0], "private")
    assert _delivered(tmp_path) == {"job": "private", "report": "local_only"}
    assert _note_lanes(tmp_path) == {"job": {"private"}, "report": {"local_only"}}
    rows = _restrictions(tmp_path)
    job = SpanRef.from_text(str(rows[0]["conv_id"]), 0, 0, BOTH, 0, len(JOB)).format()
    assert {(r["recommended_lane"], r["span_ref"]) for r in rows} == {("private", job)}
    _assert_text_free(tmp_path)


@pytest.mark.parametrize("restrict_first", [False, True])
def test_a_restriction_on_other_characters_leaves_the_note_alone(
        tmp_path: Path, restrict_first: bool) -> None:
    cli, home = _setup(tmp_path)
    runs = [_restricting(quote=REPORT, recommended_lane="private"), NOTE]
    for claims in runs if restrict_first else runs[::-1]:
        _run(cli, home, claims, tmp_path)
    _settle(cli, home, tmp_path, runs[0], "local_only")
    assert _delivered(tmp_path) == {"job": "local_only", "report": "private"}
    assert len({r["span_ref"] for r in _restrictions(tmp_path)}) == 1


@pytest.mark.parametrize("configured", [False, True])
def test_a_later_bucket_restriction_applies_the_configured_floor(
        tmp_path: Path, configured: bool) -> None:
    extra = '[privacy.bucket_floors]\ninfra_ops = "private"\n' if configured else ""
    cli, home = _setup(tmp_path, extra)
    _run(cli, home, NOTE, tmp_path)
    _run(cli, home, _restricting(bucket="infra_ops"), tmp_path)
    lane = "private" if configured else "local_only"
    _settle(cli, home, tmp_path, _restricting(bucket="infra_ops"), lane)
    assert _delivered(tmp_path)["job"] == lane
    assert _note_lanes(tmp_path)["job"] == {lane}


def test_a_loose_later_vote_never_loosens_and_a_strict_one_stays(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, _restricting(recommended_lane="private"), tmp_path)
    _run(cli, home, _restricting(recommended_lane="cloud"), tmp_path)
    _run(cli, home, NOTE, tmp_path)
    assert _delivered(tmp_path)["job"] == "private"


def test_an_unlocated_vote_records_nothing(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, NOTE, tmp_path)
    missing = "In src/catalog.py route invoice imports through one shared queue each night."
    _run(cli, home, _restricting(quote=missing, recommended_lane="private"), tmp_path)
    assert _restrictions(tmp_path) == []
    assert _delivered(tmp_path)["job"] == "local_only"


def test_a_rejected_submission_records_nothing(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    code, _reply = _submit(cli, run_id, [_claim(UNSUPPORTED, quote=JOB,
                                               recommended_lane="private")], tmp_path)
    assert code != 0
    assert _restrictions(tmp_path) == []


# -- readers: scope, revision, configuration, old boards ---------------------------------
CONFIG = AitopsyConfig(privacy=PrivacyConfig(bucket_floors={"infra_ops": "local_only"}))
JOB_SPAN = SpanRef.from_text("c2", 0, 0, BOTH, 0, len(JOB))
REPORT_SPAN = SpanRef.from_text("c2", 0, 0, BOTH, len(JOB) + 1, len(BOTH))


def _record(board: sqlite3.Connection, run: str, *protections: tuple[SpanRef, str | None,
            str | None], project: str = "p1", floors: dict[str, str] | None = None) -> None:
    from aitopsy.pipeline.commit import _record_restrictions

    view = UnitView("c2", 0, 0, 10, ((0, "human_typed", BOTH),), project_key=project)
    decision = UnitDecision("c2/0", LedgerState.MAPPED_SIGNAL, KnowledgeVerdict.SIGNAL, [])
    decision.protections = list(protections)
    with immediate(board):
        _record_restrictions(board, run, view, decision, "t", floors)


def test_readers_respect_project_conversation_and_characters(
        board: sqlite3.Connection, run: str) -> None:
    _record(board, run, (JOB_SPAN, "private", None))
    floor = classification.evidence_floor
    assert floor(board, CONFIG, [JOB_SPAN.format()], "p1") is PrivacyLane.PRIVATE
    assert floor(board, CONFIG, [JOB_SPAN.format()], "p2") is None
    assert floor(board, CONFIG, [REPORT_SPAN.format()], "p1") is None
    other = SpanRef.from_text("c4", 0, 0, BOTH, 0, len(JOB))
    assert floor(board, CONFIG, [other.format()], "p1") is None
    assert classification.turn_floors(board, "c2", {}, "p1") == [(0, 0, PrivacyLane.PRIVATE)]
    assert classification.turn_floors(board, "c2", {}, "p2") == []
    (span, row, lane), = classification.run_floors(board, CONFIG, run)["c2"]
    assert (span, lane, row["project_key"]) == (JOB_SPAN, PrivacyLane.PRIVATE, "p1")
    index = classification.EvidenceIndex(board)
    assert index.sharers(JOB_SPAN, "p1") == []  # never a candidate or a sharer id
    edited = JOB.replace("eight", "nine") + BOTH[len(JOB):]
    assert index.restrictions(JOB_SPAN, "p1", edited) == []  # other revision
    assert len(index.restrictions(JOB_SPAN, "p1", BOTH)) == 1


def test_records_are_deduplicated_and_only_tighten(board: sqlite3.Connection,
                                                   run: str) -> None:
    _record(board, run, (JOB_SPAN, None, "infra_ops"), (JOB_SPAN, None, "infra_ops"),
            floors={"infra_ops": "private"})
    _record(board, run, (JOB_SPAN, None, "infra_ops"), floors={"infra_ops": "private"})
    assert board.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 1
    loose = AitopsyConfig(privacy=PrivacyConfig(bucket_floors={"infra_ops": "cloud"}))
    assert classification.evidence_floor(
        board, loose, [JOB_SPAN.format()], "p1") is PrivacyLane.PRIVATE  # kept from commit
    stricter = AitopsyConfig(privacy=PrivacyConfig(bucket_floors={"general_dev": "private"}))
    _record(board, run, (REPORT_SPAN, None, "general_dev"), floors={})
    assert classification.evidence_floor(
        board, stricter, [REPORT_SPAN.format()], "p1") is PrivacyLane.PRIVATE
    assert classification.current_lane(board, CONFIG, [REPORT_SPAN.format()], "p1",
                                       PrivacyLane.CLOUD, None) is PrivacyLane.CLOUD


def test_an_old_board_without_the_table_reads_and_then_upgrades(tmp_path: Path) -> None:
    conn = connect(tmp_path / "old.sqlite")
    old = [m for m in load_migrations() if m.version < 14]
    migrate(conn, old)
    assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (TABLE,)).fetchone() \
        is None
    ref = JOB_SPAN.format()
    assert classification.evidence_floor(conn, CONFIG, [ref], "p1") is None
    assert classification.turn_floors(conn, "c2", {}, "p1") == []
    assert classification.run_floors(conn, CONFIG, "r1") == {}
    assert classification.EvidenceIndex(conn).restrictions(JOB_SPAN, "p1") == []
    assert migrate(conn) == [14, 15, 16, 17]
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({TABLE})")}
    assert {"span_ref", "conv_id", "project_key", "recommended_lane", "bucket"} <= cols
    assert conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 0
