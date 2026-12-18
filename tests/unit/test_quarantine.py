"""Quarantine diagnostics and retry behavior on synthetic, isolated profiles."""

import json
from contextlib import closing
from dataclasses import replace

import pytest
from proposal_fixtures import isolate, make_cli
from test_map_omissions import FACT, FAKE, _answer, _claim, _setup, _submit
from test_wave6_parallel_and_packs import LONG, SHORT, _honest_disp, _setup_board
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import connect, migrate
from aitopsy.board.connection import utc_now_iso
from aitopsy.board.migrate import load_migrations
from aitopsy.config import config_from_mapping
from aitopsy.errors import VerificationError
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import watchdog as wd
from aitopsy.pipeline.map_receipts import quarantine_report, retry_checks
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.runner import claim_work, execute_run, plan_run, submit_work
from aitopsy.pipeline.triage import UnitView


def test_review_quarantine_counts_current_segments_without_text(tmp_path, monkeypatch):
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    now = utc_now_iso()
    with closing(connect(cli.board)) as db, closing(
        open_projection(cli.board.parent / "projection.sqlite")
    ) as proj:
        migrate(db)
        _seed_board(db, proj, now, 5, state="QUARANTINED")
        db.execute("UPDATE runs SET status='FAILED', plan_json=?", (
            json.dumps({"canary_packs": ["pk_000", "pk_001", "pk_002"]}),))
        db.execute("UPDATE work_packs SET units_json=? WHERE pack_id='pk_000'",
                   (json.dumps([["c-000", 0], ["c-003", 0]]),))
        db.execute("UPDATE segment_ledger SET reason='backend: PRIVATE_MARKER' "
                   "WHERE conv_id='c-001'")
        db.execute("UPDATE segment_ledger SET reason='lease expired' WHERE conv_id='c-003'")
        db.execute("UPDATE segment_ledger SET state='MAPPED_SIGNAL' WHERE conv_id='c-004'")
        for i in (0, 2, 4):
            for attempt, outcome in ((1, "RETRY"), (2, "RETRY"), (3, "QUARANTINED")):
                checks = "C3_quote,C7_episodes" if i != 2 else "C99_PRIVATE_MARKER"
                db.execute(
                    "INSERT INTO map_unit_receipts(run_id,pack_id,attempt,conv_id,"
                    "segment_idx,outcome,ledger_state,reader,render_version,checks,recorded_at) "
                    "VALUES('r1',?,?,?,0,?,?,'ordinary','v1',?,?)",
                    (f"pk_{i:03d}", attempt, f"c-{i:03d}", outcome, outcome, checks, now),
                )
        db.execute(
            "INSERT INTO map_unit_receipts(run_id,pack_id,attempt,conv_id,"
            "segment_idx,outcome,ledger_state,reader,render_version,checks,recorded_at) "
            "VALUES('r1','pk_000',1,'c-003',0,'RETRY','RETRY_PENDING','ordinary','v1',"
            "'C3_quote',?)", (now,),
        )
    before = cli.board.read_bytes()
    result = cli("review-loss", "--quarantine", "--run", "r1")
    assert result["original_packs"]["segments"] == 3
    assert result["original_packs"]["causes"] == {"backend": 1, "validator": 1, "unknown": 1}
    assert result["sample_units"] == result["sample"]["segments"] == 4
    assert result["sample"]["checks"] == {"C3_quote": 1, "C7_episodes": 1}
    assert result["sample"]["retry_receipts"] == 5
    assert result["sample"]["repeated_check_segments"] == 1
    assert result["repacked_from_sample"] == 1
    assert result["run"]["segments"] == 4
    assert result["run"]["causes"]["lease_expired"] == 1
    assert all(word not in json.dumps(result) for word in ("PRIVATE_MARKER", "c-00", "pk_00"))
    assert cli.board.read_bytes() == before


def test_legacy_board_only_reports_known_ledger_codes_without_migration(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db, [m for m in load_migrations() if m.version <= 11])
        _seed_board(db, proj, utc_now_iso(), 1, state="QUARANTINED")
        db.execute("UPDATE segment_ledger SET reason='validator: C3_quote; PRIVATE_MARKER'")
        before = db.total_changes
        report = quarantine_report(db, "r1", [], [])
        assert not report["receipts_available"] and report["sample_units"] == 0
        assert report["run"]["checks"] == {"C3_quote": 1}
        assert report["run"]["retry_receipts"] == 0
        assert "PRIVATE_MARKER" not in json.dumps(report)
        assert db.total_changes == before
        assert db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 11


def test_retry_feedback_never_crosses_reader_class_or_withheld_turns(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db)
        now = utc_now_iso()
        _seed_board(db, proj, now, 1, state="RETRY_PENDING")
        db.execute("UPDATE work_packs SET attempts=2")
        row = db.execute("SELECT * FROM work_packs").fetchone()
        db.execute(
            "INSERT INTO map_unit_receipts(run_id,pack_id,attempt,conv_id,"
            "segment_idx,outcome,ledger_state,reader,render_version,checks,recorded_at) "
            "VALUES('r1','pk_000',1,'c-000',0,'RETRY','RETRY_PENDING','private','v1',"
            "'C8_injection,C99_PRIVATE_MARKER,C10_grounding',?)", (now,),
        )
        view = UnitView("c-000", 0, 0, 1, (), reader_lane="private")
        assert retry_checks(db, row, [view]) == {view.unit_id: ["C10_grounding", "C8_injection"]}
        assert not retry_checks(db, row, [replace(view, reader_lane="local_only")])
        assert not retry_checks(db, row, [replace(view, withheld=frozenset({0}))])
        assert not retry_checks(db, row, [replace(view, segment_idx=1)])


def test_retry_explains_only_this_segments_latest_failed_checks(tmp_path):
    cli, plan = _setup(tmp_path)
    run = plan["plan_id"]
    first = _claim(cli, run)
    assert "retry_checks" not in first["payload"]["units"][0]
    code, _ = _submit(cli, tmp_path, first, _answer(first, [FAKE], receipt_ok=False))
    assert code == 4
    second = _claim(cli, run)
    (unit,) = parse_data_block(second["messages"][1]["content"])["units"]
    assert unit["retry_checks"] == ["C2_tail_receipt", "C3_quote"]
    assert FAKE not in json.dumps(second)
    assert "C3_quote" in second["messages"][0]["content"]
    code, _ = _submit(cli, tmp_path, second, _answer(second, [FACT], receipt_ok=False))
    assert code == 4
    last = _claim(cli, run)
    assert last["payload"]["units"][0]["retry_checks"] == ["C2_tail_receipt"]
    code, _ = _submit(cli, tmp_path, last, _answer(last, [FACT]))
    assert code == 0
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    assert cli("verify", "--run", run, "--level", "all")["ok"]
    assert cli("review-loss", "--run", run, "--quarantine")["run"]["segments"] == 0


def test_pull_partial_pack_commits_only_valid_siblings_and_bounds_retries(tmp_path):
    db, paths, home = _setup_board(tmp_path, [
        ("aaaaaaaa-0000-4000-8000-000000000910", LONG, "/work/shared"),
        ("bbbbbbbb-0000-4000-8000-000000000911", SHORT, "/work/shared"),
    ])
    with closing(db):
        cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
        run = plan_run(db, paths, cfg, roots=[home])["run_id"]
        for attempt in range(1, 4):
            lease = claim_work(db, paths, cfg, worker_id="w", run_id=run)
            units = lease["payload"]["units"]
            if attempt == 1:
                assert len(units) == 2
                initial = lease["pack_id"]
            else:
                assert len(units) == 1 and lease["pack_id"] != initial
                assert units[0]["retry_checks"] == ["C2_tail_receipt"]
            rows = [_honest_disp(u) for u in units]
            for row in rows:
                if row["state"] == "MAPPED_NO_SIGNAL":
                    row["tail_receipt"]["first_words"] = "wrong"
            submission = {"schema": "map.v1", "dispositions": rows}
            if attempt == 1:
                receipt = submit_work(db, paths, cfg, lease_id=lease["lease_id"],
                                      submission=submission)
                assert receipt["partial"] and receipt["accepted"]
                assert receipt["candidates"] >= 1 and len(receipt["retry_packs"]) == 1
            else:
                with pytest.raises(VerificationError) as err:
                    submit_work(db, paths, cfg, lease_id=lease["lease_id"], submission=submission)
                target = "QUARANTINED" if attempt == 3 else "RETRY_PENDING"
                assert err.value.details["released_to"] == target
        assert claim_work(db, paths, cfg, worker_id="w", run_id=run) is None
        result = execute_run(db, paths, cfg, plan_id=run)
        assert result["status"] == "COMPLETED" and result["quarantined_units"] == 1
        assert result["verify"]["ok"] and result["verify"]["accounting"]["UNACCOUNTED"] == 0
        assert result["quality_warnings"] == ["Map_quarantined"]


def test_short_run_with_no_validated_units_cannot_publish(tmp_path):
    cli, plan = _setup(tmp_path)
    run = plan["plan_id"]
    attempts = []
    for _ in range(3):
        lease = _claim(cli, run)
        attempts.append(lease)
        code, _ = _submit(cli, tmp_path, lease, _answer(lease, [FAKE]))
        assert code == 4
    assert attempts[1]["payload"] != attempts[2]["payload"]
    assert "verbatim" in attempts[2]["messages"][0]["content"].split("retry_checks")[-1]
    code, result = cli.raw("run", "--plan", run)
    assert code == 4 and "all_quarantined" in str(result["error"])
    report = cli("review-loss", "--run", run, "--quarantine")
    assert report["run"]["checks"] == {"C3_quote": 1}
    assert report["run"]["retry_receipts"] == 2


def test_canary_counts_isolated_retries_and_resumes_after_warning(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db)
        _seed_board(db, proj, utc_now_iso(), 4, state="MAPPED_SIGNAL")
        # A healthy sibling committed. Its failed sibling is now alone in pk_002.
        ids = ["pk_000", "pk_001"]
        db.execute("UPDATE work_packs SET units_json=? WHERE pack_id='pk_000'",
                   (json.dumps([["c-000", 0], ["c-002", 0]]),))
        db.execute("UPDATE work_packs SET state='DONE' WHERE pack_id IN ('pk_000','pk_001')")
        db.execute("UPDATE segment_ledger SET state='RETRY_PENDING' WHERE conv_id='c-002'")
        assert wd.next_claimable_is_canary(db, "r1", ids)
        db.execute("UPDATE work_packs SET state='FAILED' WHERE pack_id='pk_002'")
        db.execute("UPDATE segment_ledger SET state='QUARANTINED' WHERE conv_id='c-002'")
        assert not wd.next_claimable_is_canary(db, "r1", ids)
        result = wd.evaluate_canary_gate(db, "r1", ids)
        assert (result["units"], result["signal"], result["quarantined"]) == (3, 2, 1)
        assert result["warnings"][0].startswith("G1_quarantine")
        assert db.execute("SELECT status FROM watchdog_events").fetchone()[0] == "WARNED"
        assert wd.canary_gate_passed(db, "r1")
        assert db.execute("SELECT status FROM runs").fetchone()[0] != "FAILED"
        assert wd.check_map_completion(db, "r1") == ["G1_quarantine_rate", "Map_quarantined"]


def test_failed_window_and_unsafe_sources_still_halt(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db)
        _seed_board(db, proj, utc_now_iso(), 3, state="QUARANTINED")
        with pytest.raises(VerificationError, match="G1_all_quarantined"):
            wd.evaluate_canary_gate(db, "r1", ["pk_000", "pk_001", "pk_002"])
        assert not wd.canary_gate_passed(db, "r1")
        assert db.execute("SELECT status FROM runs").fetchone()[0] == "FAILED"
    for gate in ("G1", "G2"):
        errors = wd._check_thresholds(gate, {
            "signal": 22, "no_signal": 15, "signal_share": 22/37,
            "quarantined": 15, "quarantine_share": 15/52, "candidates": 27,
            "top_kind_share": 26/27, "kind_entropy_bits": 0.2285, "distinct_buckets": ["one"],
            "boilerplate_dup_share": 0, "non_quotable_sources": 1,
        })
        assert len(errors) == 1 and "boilerplate_src" in errors[0]


def test_one_success_cannot_mask_a_repeated_systemic_failure(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db)
        now = utc_now_iso()
        _seed_board(db, proj, now, 32, state="QUARANTINED")
        db.execute("UPDATE segment_ledger SET state='MAPPED_SIGNAL' WHERE conv_id='c-000'")
        db.execute("UPDATE segment_ledger SET reason='validator: C3_quote'")
        ids = [f"pk_{i:03d}" for i in range(32)]
        for attempt, outcome in ((1, "RETRY"), (2, "RETRY"), (3, "QUARANTINED")):
            db.execute(
                "INSERT INTO map_unit_receipts(run_id,pack_id,attempt,conv_id,"
                "segment_idx,outcome,ledger_state,reader,render_version,checks,recorded_at) "
                "SELECT 'r1',pack_id,?,conv_id,0,?,?,'ordinary','v1',"
                "CASE WHEN conv_id='c-031' THEN '' ELSE 'C3_quote' END,? "
                "FROM segment_ledger WHERE state='QUARANTINED'", (attempt, outcome, outcome, now),
            )
        with pytest.raises(VerificationError, match="G1_repeated_failure") as err:
            wd.evaluate_canary_gate(db, "r1", ids)
        assert "C3_quote" in str(err.value)
        assert not wd.canary_gate_passed(db, "r1")
        report = quarantine_report(db, "r1", ids, wd.canary_segments(db, "r1", ids))
        assert report["sample"]["causes"] == {"validator": 31}
        assert report["sample"]["checks"] == {"C3_quote": 30}


def test_pull_run_warns_about_a_single_category_even_without_canary(tmp_path):
    with closing(connect(tmp_path / "board.sqlite")) as db, closing(
        open_projection(tmp_path / "projection.sqlite")
    ) as proj:
        migrate(db)
        now = utc_now_iso()
        _seed_board(db, proj, now, 20, state="MAPPED_SIGNAL")
        for i in range(20):
            db.execute(
                "INSERT INTO candidates VALUES (?, 'r1', ?, 0, 'knowledge_doc', ?, 'q', ?, "
                "'[]', NULL, NULL, 'p1', ?, ?, 'local_only', 'engineering', NULL, NULL)",
                (f"k-{i}", f"c-{i:03d}", f"claim {i}", f"c-{i:03d}:0-1#0-1@aaaaaaaa", now, now),
            )
        assert wd.check_map_completion(db, "r1") == ["Map_bucket_diversity", "Map_kind_diversity"]
        assert db.execute("SELECT status FROM runs").fetchone()[0] != "FAILED"
