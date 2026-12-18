"""A scoped sync of the run that restricted evidence withdraws the looser copies at once.

Synthetic only. The journeys drive the real CLI (plan-run, a fixture pull worker, run,
verify, sync) over one synthetic session with the helpers of ``test_pruned_evidence_floor``.
When a later run's claims (a pruned candidate's vote or an accepted candidate) restrict text
an earlier, already delivered copy cites, compile withdraws that copy at once. The withdrawal
is recorded for the restricting run, so ``sync --run`` of that run confirms the deletion,
while the copy's own run can still withdraw it, unrelated work stays out of the scoped sync,
an ordinary (``WAIT``) supersession never holds it back, and the stricter copy is compiled
only after the deletion was confirmed, also when the first withdrawal attempt failed.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli
from test_pruned_evidence_floor import (
    JOB,
    REPORT,
    _board,
    _claim,
    _delivered,
    _setup,
    _submit,
)

from aitopsy.board import outbox
from aitopsy.board.objects import ObjectStore
from aitopsy.pipeline.compile import Outcome, _retract_superseded, artifact_id_for
from aitopsy.sinks.sqlite_kb import SqliteKbSink

TABLE = "outbox_privacy_retracts"
FLOORS = '[privacy.bucket_floors]\ninfra_ops = "private"\n'
DISPUTED = "In src/catalog.py limit invoice imports to sixty parallel jobs."
VOTES = {"lane": {"recommended_lane": "private"}, "bucket": {"bucket": "infra_ops"}}


def _compile(cli: Cli, home: Path, claims: list[dict[str, Any]], tmp_path: Path) -> str:
    """One run through plan, pull, run and verify; nothing is synced."""
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    code, reply = _submit(cli, run_id, claims, tmp_path)
    assert code == 0, reply
    final = cli("run", "--plan", run_id)
    assert final["status"] == "COMPLETED", final.get("verify", {}).get("violations")
    assert cli("verify", "--run", run_id, "--level", "all")["ok"]
    return run_id


def _restricting(vote: str) -> list[dict[str, Any]]:
    return [_claim(REPORT, quote=REPORT), _claim(DISPUTED, quote=JOB, **VOTES[vote])]


def _job(tmp_path: Path) -> str:
    with closing(_board(tmp_path)) as conn:
        return str(conn.execute("SELECT artifact_id FROM artifacts WHERE title LIKE "
                                "'%invoice%' AND kind <> 'memory_map'").fetchone()[0])


def _rows(tmp_path: Path, aid: str) -> list[tuple[int, str, str, str]]:
    with closing(_board(tmp_path)) as conn:
        return [tuple(r) for r in conn.execute(  # type: ignore[misc]
            "SELECT outbox_id, op, state, privacy_lane FROM sink_outbox WHERE artifact_id = ? "
            "ORDER BY outbox_id", (aid,))]


def _recorded(tmp_path: Path) -> list[tuple[int, str]]:
    with closing(_board(tmp_path)) as conn:
        return [(int(r[0]), str(r[1])) for r in conn.execute(
            f"SELECT outbox_id, run_id FROM {TABLE} ORDER BY outbox_id, run_id")]


def _settled(cli: Cli, *runs: str) -> None:
    for run_id in runs:
        assert cli("verify", "--run", run_id, "--level", "all")["ok"]


# -- journeys ------------------------------------------------------------------------------
@pytest.mark.parametrize("vote", ["lane", "bucket"])
def test_scoped_sync_of_the_restricting_run_withdraws_the_looser_copy(
        tmp_path: Path, vote: str) -> None:
    cli, home = _setup(tmp_path, FLOORS)
    first = _compile(cli, home, [_claim(JOB, quote=JOB)], tmp_path)
    assert cli("sync", "--run", first)["ok"]
    assert _delivered(tmp_path) == {"job": "local_only"}
    second = _compile(cli, home, _restricting(vote), tmp_path)
    job = _job(tmp_path)
    retract = [r[0] for r in _rows(tmp_path, job) if r[1] == "RETRACT"]
    assert len(retract) == 1 and _recorded(tmp_path) == [(retract[0], second)]
    summary = cli("sync", "--run", second)
    assert summary["ok"]
    assert retract[0] in {i["outbox_id"] for i in summary["items"]}
    assert _delivered(tmp_path) == {"report": "local_only"}  # urgent: gone already
    _settled(cli, first, second)
    # Deletion is confirmed: the next compile rebuilds the note at the stricter lane, and
    # its own run delivers it.
    third = _compile(cli, home, _restricting(vote), tmp_path)
    assert cli("sync", "--run", first)["ok"] and cli("sync", "--run", third)["ok"]
    assert _delivered(tmp_path) == {"job": "private", "report": "local_only"}
    _settled(cli, first, second, third)


def test_accepted_restriction_is_withdrawn_by_the_scoped_sync(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    first = _compile(cli, home, [_claim(JOB)], tmp_path)
    assert cli("sync", "--run", first)["ok"]
    before = _recorded(tmp_path)
    second = _compile(cli, home, [_claim(REPORT, kind="workflow", bucket="work_confidential")],
                      tmp_path)
    recorded = [oid for oid, run in _recorded(tmp_path) if run == second]
    assert recorded and not before
    assert cli("sync", "--run", second)["ok"]
    assert "job" not in _delivered(tmp_path)
    with closing(_board(tmp_path)) as conn:  # every copy it withdrew (note or map) is done
        states = {r[0] for r in conn.execute(
            f"SELECT o.state FROM sink_outbox o JOIN {TABLE} p USING (outbox_id)")}
        looser = conn.execute(
            "SELECT COUNT(*) FROM sink_outbox o JOIN artifacts a USING (artifact_id) "
            "WHERE o.op = 'UPSERT' AND o.state = 'COMMITTED' AND a.run_id = ? "
            "AND o.privacy_lane <> 'private'", (first,)).fetchone()[0]
    assert states == {"COMMITTED"} and looser == 0
    _settled(cli, first, second)


def test_scoped_sync_leaves_unrelated_work_alone(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    first = _compile(cli, home, [_claim(JOB, quote=JOB)], tmp_path)
    assert cli("sync", "--run", first)["ok"]
    other = _compile(cli, home, [_claim(REPORT, quote=REPORT)], tmp_path)  # left unsent
    with closing(_board(tmp_path)) as conn:
        unrelated = {int(r[0]) for r in conn.execute(
            "SELECT o.outbox_id FROM sink_outbox o JOIN artifacts a USING (artifact_id) "
            "WHERE a.run_id = ? AND o.state = 'PENDING'", (other,))}
    assert unrelated
    second = _compile(cli, home, _restricting("lane"), tmp_path)
    summary = cli("sync", "--run", second)
    sent = {i["outbox_id"] for i in summary["items"]}
    assert summary["ok"] and not sent & unrelated
    assert {r[0] for r in _recorded(tmp_path)} <= sent
    with closing(_board(tmp_path)) as conn:
        states = {str(r[0]) for r in conn.execute(
            f"SELECT state FROM sink_outbox WHERE outbox_id IN "
            f"({','.join('?' * len(unrelated))})", tuple(unrelated))}
    assert states == {"PENDING"}
    assert "job" not in _delivered(tmp_path)
    _settled(cli, first, other, second)


def test_read_only_destination_keeps_the_failed_privacy_removal_retryable(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli, home = _setup(tmp_path)
    first = _compile(cli, home, [_claim(JOB, quote=JOB)], tmp_path)
    assert cli("sync", "--run", first)["ok"]
    second = _compile(cli, home, _restricting("lane"), tmp_path)
    job = _job(tmp_path)
    # Query-only triggers SQLite's own write refusal on every platform.
    # Keep the board writable so the outbox can record each failure.
    writable = SqliteKbSink.conn

    def query_only(sink: SqliteKbSink) -> sqlite3.Connection:
        db = writable.__get__(sink, type(sink))
        db.execute("PRAGMA query_only=ON")
        return db

    with monkeypatch.context() as patch:
        patch.setattr(SqliteKbSink, "conn", property(query_only))
        failed = cli("sync", "--run", second)
    assert not failed["ok"] and failed["failed"] >= 1
    assert any(r[1:3] == ("RETRACT", "FAILED_RETRYABLE") for r in _rows(tmp_path, job))
    assert _delivered(tmp_path).get("job") == "local_only"
    assert cli("sync", "--run", second, "--retry")["ok"]
    assert _delivered(tmp_path) == {"report": "local_only"}
    _settled(cli, first, second)


@pytest.mark.parametrize("retrier", ["restricting", "owner"])
def test_a_failed_withdrawal_is_retried_before_any_stricter_copy(
        tmp_path: Path, retrier: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cli, home = _setup(tmp_path)
    first = _compile(cli, home, [_claim(JOB, quote=JOB)], tmp_path)
    assert cli("sync", "--run", first)["ok"]
    second = _compile(cli, home, _restricting("lane"), tmp_path)
    job = _job(tmp_path)

    def unreachable(self: SqliteKbSink, delivery_key: str) -> Any:
        raise TimeoutError("synthetic sink timeout")

    with monkeypatch.context() as patch:
        patch.setattr(SqliteKbSink, "retract", unreachable)
        failed = cli("sync", "--run", second)
    assert not failed["ok"] and failed["failed"] >= 1
    assert _delivered(tmp_path).get("job") == "local_only"
    # Delayed: while the withdrawal is unconfirmed no stricter copy is compiled.
    third = _compile(cli, home, _restricting("lane"), tmp_path)
    assert [r for r in _rows(tmp_path, job) if r[1] == "UPSERT" and r[3] == "private"] == []
    assert any(r[1] == "RETRACT" and r[2] == "FAILED_RETRYABLE" for r in _rows(tmp_path, job))
    retried = cli("sync", "--run", second if retrier == "restricting" else first, "--retry")
    assert retried["ok"]
    assert "job" not in _delivered(tmp_path)
    fourth = _compile(cli, home, _restricting("lane"), tmp_path)
    for run_id in (first, third, fourth):
        assert cli("sync", "--run", run_id)["ok"]
    assert _delivered(tmp_path) == {"job": "private", "report": "local_only"}
    _settled(cli, first, second, third, fourth)


# -- synthetic board: scope, ownership, ordering, old boards -------------------------------
PROJECT = "proj-privacy"
NOW = "2026-03-01T00:00:00Z"


def _decisions(conn: sqlite3.Connection) -> tuple[str, str]:
    from aitopsy.board import ledger
    from aitopsy.board.connection import immediate

    for run in ("r0", "r1", "r2"):
        ledger.create_run(conn, run)
    with immediate(conn):
        for did, status, nxt in (("d1", "ACTIVE", None), ("d0", "SUPERSEDED", "d1")):
            conn.execute(
                "INSERT INTO decision_records (decision_id, project_key, statement, status, "
                "superseded_by, span_refs_json, created_at) VALUES (?, ?, ?, ?, ?, '[]', ?)",
                (did, PROJECT, "Set the pool timeout in src/cache.py to 30 seconds.", status,
                 nxt, NOW))
        conn.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
                     "created_at) VALUES (?, 0, 'r0', 'ADD_DECISION', 'd0', ?)", (PROJECT, NOW))
        conn.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, target_id, "
                     "new_id, created_at) VALUES (?, 1, 'r1', 'SUPERSEDE', 'd0', 'd1', ?)",
                     (PROJECT, NOW))
        old = _artifact(conn, "d0", "r0")
        new = _artifact(conn, "d1", "r1")
    return old, new


def _artifact(conn: sqlite3.Connection, decision: str, run_id: str) -> str:
    aid = artifact_id_for(PROJECT, decision)
    body = ObjectStore(conn).put_text(f"# {decision}", kind="artifact")
    conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "run_id, created_at, updated_at, project_key, bucket) VALUES (?, 'knowledge_doc', 'T', "
        "?, 'local_only', 'VERIFIED', ?, ?, ?, ?, 'general_dev')",
        (aid, body, run_id, NOW, NOW, PROJECT))
    return aid


def _committed(conn: sqlite3.Connection, aid: str, payload: str) -> int:
    item, _ = outbox.enqueue(conn, "sqlite", aid, payload)
    claimed = outbox.claim_item(conn, item.outbox_id)
    assert claimed is not None
    outbox.mark_committed(conn, item.outbox_id, claim_token=claimed.claim_token)
    return item.outbox_id


def test_a_waiting_supersession_never_holds_a_privacy_removal(
        board: sqlite3.Connection) -> None:
    old, new = _decisions(board)
    _committed(board, old, "a" * 64)
    _retract_superseded(board, "r1", {"d1": Outcome("DELIVERABLE", "enqueued", new,
                                                    "local_only")})
    (retract,) = [int(r[0]) for r in board.execute(
        "SELECT outbox_id FROM sink_outbox WHERE op = 'RETRACT'")]
    replacement, _ = outbox.enqueue(board, "sqlite", new, "b" * 64)
    unrelated, _ = outbox.enqueue(board, "sqlite", "ar_unrelated", "c" * 64,
                                  op=outbox.OutboxOp.RETRACT)
    item = outbox.get(board, retract)
    assert outbox.replacement_blocker(board, item) == replacement.outbox_id  # ordinary wait
    assert retract not in outbox.run_scope(board, "r0")  # the replacement's run owns it
    assert outbox.retire_routes(board, old, "local_only", reason="reclassified",
                                run_id="r2") == (0, 0)  # the queued withdrawal suffices
    assert [tuple(r) for r in board.execute(f"SELECT outbox_id, run_id FROM {TABLE}")] == [
        (retract, "r2")]
    assert outbox.replacement_blocker(board, item) is None  # mandatory now
    assert outbox.run_scope(board, "r2") == {retract}
    assert retract in outbox.run_scope(board, "r0")  # its owner can still withdraw it
    assert unrelated.outbox_id not in outbox.run_scope(board, "r2")
    assert replacement.outbox_id not in outbox.run_scope(board, "r2")


def test_only_queued_retracts_join_the_scope(board: sqlite3.Connection) -> None:
    old, _new = _decisions(board)
    _committed(board, old, "a" * 64)
    assert outbox.retire_routes(board, old, "local_only", reason="reclassified",
                                run_id="r2") == (0, 1)
    (retract,) = [oid for oid, _run in board.execute(f"SELECT outbox_id, run_id FROM {TABLE}")]
    assert outbox.run_scope(board, "r2") == {retract}
    claimed = outbox.claim_item(board, retract)
    assert claimed is not None
    outbox.mark_committed(board, retract, claim_token=claimed.claim_token)
    assert outbox.run_scope(board, "r2") == set()  # settled history is not resent


def test_a_board_without_the_table_keeps_working(board: sqlite3.Connection) -> None:
    old, _new = _decisions(board)
    _committed(board, old, "a" * 64)
    board.execute(f"DROP TABLE {TABLE}")
    assert outbox.retire_routes(board, old, "local_only", reason="reclassified",
                                run_id="r2") == (0, 1)
    assert outbox.run_scope(board, "r2") == set()
    (retract,) = [int(r[0]) for r in board.execute(
        "SELECT outbox_id FROM sink_outbox WHERE op = 'RETRACT'")]
    assert outbox.replacement_blocker(board, outbox.get(board, retract)) is None
    assert retract in outbox.run_scope(board, "r0")
