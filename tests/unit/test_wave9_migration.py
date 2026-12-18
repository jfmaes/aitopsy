"""Schema v7 (``007_wave9_gaps``) and the race-safe, statement-wise migration runner."""

from __future__ import annotations

import importlib
import sqlite3
import threading
from pathlib import Path

import pytest

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import (
    Migration,
    load_migrations,
    migrate,
    schema_version,
    split_statements,
)
from aitopsy.errors import InvariantError

mig = importlib.import_module("aitopsy.board.migrate")  # the package re-exports migrate()
LATEST = len(load_migrations())  # test_migration_checksums_pinned checks the exact set

V7_TABLES = {"run_store_deltas", "source_chat_members", "run_evidence_pins", "liveness_checks",
             "liveness_retractions", "agent_feedback"}


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


V8_OBJECTS = {"artifact_suppressions", "evidence_suppressions", "canonical_docs",
              "decision_span_refs", "ix_suppression_target", "ix_suppression_digest",
              "ix_canonical_docs_repo", "ix_sink_outbox_artifact"}


def test_v7_schema_objects(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    assert migrate(conn) == list(range(1, LATEST + 1))
    assert schema_version(conn) == LATEST
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert {"idx_folds_new", "idx_folds_target", "idx_candidates_run_project",
            "idx_evidence_span"} <= names
    assert V7_TABLES | V8_OBJECTS | {"active_decisions", "uq_delta_pending_store",
                                     "ix_member_conv", "idx_candidates_span_ref",
                                     "ix_liveness_latest", "uq_observation_session",
                                     "ix_proposal_scope_rank", "ix_feedback_target"} <= names
    assert {"cursor_value", "cursor_at", "cursor_generation", "cursor_scope_hash",
            "cursor_snapshot_id"} <= _cols(conn, "source_stores")
    assert {"project_key", "privacy_lane", "observation_spec_json"} <= _cols(
        conn, "utilization_proposals")
    assert "conv_id" in _cols(conn, "intervention_observations")
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn.close()


def _populate_v6(conn: sqlite3.Connection) -> None:
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'codex', 'r', 'dir', 'READY', 'now')")
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                     "VALUES ('c1', 'st', 'n1', 2)")
        conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES "
                     "('r6', 'COMPLETED', 'now')")
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, status, "
                     "created_at) VALUES ('d1', 'p', 'use x', 'ACTIVE', 'now')")


def test_v6_board_upgrades_in_place(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrations = load_migrations()
    assert migrate(conn, migrations[:6]) == [1, 2, 3, 4, 5, 6]
    _populate_v6(conn)
    assert migrate(conn) == list(range(7, LATEST + 1)) and migrate(conn) == []
    assert [r[0] for r in conn.execute("SELECT decision_id FROM active_decisions")] == ["d1"]
    row = conn.execute("SELECT cursor_generation, cursor_value FROM source_stores").fetchone()
    assert tuple(row) == (0, None)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    conn.close()


def test_retraction_constraints_and_active_view(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrate(conn)
    cols = _cols(conn, "decision_records")
    values = {"decision_id": "d1", "project_key": "p", "status": "ACTIVE"}
    for name in cols - set(values):
        info = next(r for r in conn.execute("PRAGMA table_info(decision_records)")
                    if r[1] == name)
        if info[3] and info[4] is None:  # NOT NULL without default
            values[name] = "x"
    marks = ",".join("?" * len(values))
    conn.execute(f"INSERT INTO decision_records ({','.join(values)}) VALUES ({marks})",
                 tuple(values.values()))
    assert conn.execute("SELECT COUNT(*) FROM active_decisions").fetchone()[0] == 1
    conn.execute(
        "INSERT INTO liveness_checks (project_key, target_kind, target_id, subject_hash, "
        "git_head, privacy_lane, status, live_n, missing_n, unknown_n, checked_at) "
        "VALUES ('p', 'decision', 'd1', ?, ?, 'local_only', 'STALE_DRIFT', 0, 2, 0, 'now')",
        ("a" * 64, "b" * 40))
    with pytest.raises(sqlite3.IntegrityError):  # decisions carry no artifact fields
        conn.execute(
            "INSERT INTO liveness_retractions VALUES ('p', 'decision', 'd1', 1, 'STALE_DRIFT', "
            "0, 'ACTIVE', 1, NULL, NULL, 'now')")
    conn.execute("INSERT INTO liveness_retractions VALUES ('p', 'decision', 'd1', 1, "
                 "'STALE_DRIFT', 0, 'ACTIVE', NULL, NULL, NULL, 'now')")
    assert conn.execute("SELECT COUNT(*) FROM active_decisions").fetchone()[0] == 0
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO agent_feedback VALUES (?, 'p', 'cloud', 'decision', 'd1', "
                     "'helpful', ?, 'now')", ("f" * 64, "n" * 513))
    conn.close()


def test_split_statements_handles_comments_triggers_and_tails() -> None:
    sql = (
        "-- leading comment; with a semicolon\n"
        "CREATE TABLE a (x TEXT); -- trailing\n"
        "CREATE TRIGGER t AFTER INSERT ON a BEGIN\n"
        "    INSERT INTO a VALUES ('y');\n"
        "END;\n"
        "-- only a comment at the end\n"
    )
    parts = split_statements(sql)
    assert len(parts) == 2 and parts[1].startswith("CREATE TRIGGER") and "END;" in parts[1]
    with pytest.raises(InvariantError):
        split_statements("CREATE TABLE b (x TEXT)")
    for m in load_migrations():
        assert split_statements(m.sql)


def test_writer_tx_is_never_committed_mid_migration(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrations = load_migrations()
    migrate(conn, migrations)
    bad = Migration(len(migrations) + 1, "half_applied",
                    "CREATE TABLE scratch_one (x TEXT);\nCREATE TABLE scratch_one (x TEXT);\n")
    with pytest.raises(sqlite3.OperationalError):
        migrate(conn, [*migrations, bad])
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert "scratch_one" not in names and not conn.in_transaction
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert schema_version(conn) == len(migrations)
    conn.close()


def test_loser_of_a_migration_race_skips_inside_the_writer_tx(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    migrations = load_migrations()
    winner, loser = connect(db), connect(db)
    migrate(winner, migrations[:6])
    migrate(loser, migrations[:6])
    stale = mig.applied_versions(loser)  # the loser decided v7 was pending ...
    assert 7 not in stale
    assert migrate(winner) == list(range(7, LATEST + 1))
    assert mig._apply(loser, migrations[6]) is False  # recheck inside BEGIN IMMEDIATE
    assert not loser.in_transaction and schema_version(loser) == LATEST
    tampered = Migration(7, migrations[6].name, migrations[6].sql + "\n-- edited\n")
    with pytest.raises(InvariantError):
        mig._apply(loser, tampered)
    with pytest.raises(InvariantError):
        migrate(loser, [*migrations[:6], tampered])
    winner.close()
    loser.close()


def test_concurrent_processes_converge_on_one_schema(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    errors: list[BaseException] = []
    applied: list[list[int]] = []
    connect(db).close()  # WAL is persistent: racers only contend on the migrations
    barrier = threading.Barrier(4, timeout=30)

    def worker() -> None:
        try:
            conn = connect(db)
            barrier.wait()
            applied.append(migrate(conn))
            conn.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors and not any(t.is_alive() for t in threads)
    assert sorted(v for got in applied for v in got) == list(range(1, LATEST + 1))
    conn = connect(db)
    assert schema_version(conn) == LATEST
    count = conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
    assert count == LATEST
    conn.close()


def test_migration_checksums_pinned() -> None:
    expected = {
        1: "3779b59948767cbe9532ef1c30482b0e9ad6ab6d44971f5e732f8dd512e8a7f0",
        2: "954fd5fbd6bd4f0027dc621f3b96826af7d2883bc154c9d87eef1be9e25bd8e1",
        3: "b7adf524f6b6e0dbb0e4c5df5379d719cbfd2bc34d98f3577acc6a4f4e0b97a6",
        4: "5586853eda08a781d0dcdb212eaae216b007f5d4a18642348f0bb29bd8b71aea",
        5: "c8f4457595647c11a4dd9583f50075127b73babb4d878705c2d8339dfd144633",
        6: "cdaeb4efafa4237b18a1e804b132e6a97e228967a68df93baf38295c26572915",
        7: "1d60d335c6404843efe15c5d159bba4d33aa30bc7b691b43572c0b58f9bc4125",
        8: "7404afb9b403d341f51b92b116da40f0b1e6e7abc027e65491673599cd5398fb",
        9: "af36d90c037fe68a2a450153a0b7923628d37bd1aeeba52d1166ae124e86c428",
        10: "47cfbdea43d367080096eac1ccf4916cde1216333368374fc50fa64c25675fd8",
        11: "d66c723f37050419e6714e706045dec3845b429e62d559387c2b30f437f191fa",
        12: "78b0d49c865cf259a543cd207c9b4fcfe27e049fac837a37f185f27b45b2e9ea",
        13: "d4ed3d0fd8a9ee3a46065e3ba40bc887e2f63a86b0be3ab31daff83436d9116d",
        14: "d04e2f9759bd5c51c7b96eb4f0e042fa8221b694673a4376ca8df734fdbd9137",
        15: "622daf6df60154f677e9bb967ef46275b17464b47cf06d763ef02a64a5511ba8",
        16: "e59a9f686bfb5f0af9bfab03fe47171c54426082c383bbb09a436c2fe177d6fd",
        17: "f8ea7ae367f8a3e0c63c800dad36ffa1f2091a33a40313252a3ded3e89383584",
    }
    got = {m.version: m.checksum for m in load_migrations()}
    assert got == expected
