"""Wave 9 W9-2: atomic liveness retraction, sync ordering/readback, cross-run Fold repeats."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import ledger, outbox
from aitopsy.board.connection import immediate
from aitopsy.board.liveness_store import active_decision_ids, active_source, is_retracted
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import delivery
from aitopsy.pipeline.compile import artifact_id_for
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import apply_op
from aitopsy.pipeline.liveness import check_liveness
from aitopsy.pipeline.liveness_retract import retract_checked
from aitopsy.sinks.registry import delivery_key_for
from aitopsy.sinks.sqlite_kb import SqliteKbSink
from aitopsy.sinks.sync_engine import deliver_one, sync_outbox


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
        cwd=repo, env=env, capture_output=True, check=True,
    )
    return out.stdout.decode().strip()


def _commit(repo: Path, files: dict[str, str | None], msg: str) -> str:
    for rel, text in files.items():
        path = repo / rel
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def env(board: sqlite3.Connection, run: str, tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _commit(repo, {"src/app.py": "class Svc:\n    def run(self):\n        return 1\n",
                   "scripts/deploy.sh": "echo deploy\n"}, "c1")
    project = project_key_for_path(str(repo.absolute()))
    with immediate(board):
        board.execute("UPDATE conversations SET project_key = ?", (project,))
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    return board, paths, repo, project, run


def _decision(conn, run, project, did, anchors, *, seq, text=None, conv="c2",
              span=None) -> str:
    span = span or f"{conv}:0-0#0-{seq + 5}@{seq:08x}"
    with immediate(conn):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at) "
            "VALUES (?, ?, ?, 0, 'rule', ?, 'q', ?, ?, ?, ?, 'now')",
            (f"k_{did}", run, conv, text or f"rule {did}", span, json.dumps(anchors),
             project, f"2026-01-01T00:00:{seq:02d}Z"),
        )
        apply_op(conn, run, project, seq, {
            "kind": "ADD_DECISION", "candidate_ids": [f"k_{did}"], "span_refs": [span],
            "text": text or f"rule {did}", "new_id": did, "floor_lane": "local_only"})
    return span


def _artifact(conn, paths: AppPaths, project: str, did: str, span: str, run: str,
              *, statement: str = "") -> str:
    aid = artifact_id_for(project, did)
    store = ObjectStore(conn, paths.objects_dir)
    markdown = f"# {did}\n\n{statement}" if statement else f"# {did}"
    body = store.put_text(markdown, kind="artifact")
    with immediate(conn):
        conn.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "run_id, created_at, updated_at, project_key) VALUES (?, 'rule', ?, ?, "
            "'local_only', 'VERIFIED', ?, 'now', 'now', ?)", (aid, did, body, run, project))
        conn.execute("INSERT INTO artifact_evidence VALUES (?, ?, 'pullback', 1)", (aid, span))
    return aid


def _envelope(paths: AppPaths, conn, aid: str, project: str, version: int,
              route_id: str | None = None) -> str:
    return delivery.write_envelope(
        ObjectStore(conn, paths.objects_dir), artifact_id=aid, version=version, kind="rule",
        project_key=project, lane="local_only", bucket=None, route_id=route_id,
        title=f"t{version}", body=f"body v{version}")


def test_stale_decision_retracts_atomically_with_owned_artifact(env) -> None:
    conn, paths, repo, project, run = env
    span = _decision(conn, run, project, "dr_stale", ["scripts/deploy.sh"], seq=0)
    _decision(conn, run, project, "dr_live", ["src/app.py#Svc.run"], seq=1)
    aid = _artifact(conn, paths, project, "dr_stale", span, run)
    h1 = _envelope(paths, conn, aid, project, 1)
    h2 = _envelope(paths, conn, aid, project, 2)
    hr = _envelope(paths, conn, aid, project, 1, route_id="team")
    first, _ = outbox.enqueue(conn, "sqlite", aid, h1)
    outbox.claim_item(conn, first.outbox_id)
    outbox.mark_committed(conn, first.outbox_id, remote_id="r1")
    pending, _ = outbox.enqueue(conn, "sqlite", aid, h2)  # newest UPSERT is still PENDING
    routed, _ = outbox.enqueue(conn, "jsonl_bundle", aid, hr, route_id="team")
    outbox.claim_item(conn, routed.outbox_id)  # IN_FLIGHT elsewhere
    receipts = conn.execute("SELECT COUNT(*) FROM sink_receipts").fetchone()[0]
    _commit(repo, {"scripts/deploy.sh": None}, "c2")

    out = check_liveness(conn, paths, AitopsyConfig(), workspace=repo, retract_stale=True)
    assert out["counts"]["STALE_DRIFT"] == 2 and out["counts"]["LIVE"] == 1
    assert (out["retracted"], out["retractions_enqueued"]) == (2, 2)
    assert "dr_stale" not in active_decision_ids(conn, project)
    assert conn.execute("SELECT status FROM decision_records WHERE decision_id = 'dr_stale'"
                        ).fetchone()[0] == "ACTIVE"  # record + Fold log stay replayable
    tomb = {r["target_kind"]: dict(r) for r in conn.execute("SELECT * FROM liveness_retractions")}
    assert tomb["decision"]["prior_status"] == "ACTIVE" and tomb["decision"]["next_fold_seq"] == 2
    assert tomb["artifact"]["reason"] == "OWNER_STALE" and tomb["artifact"]["artifact_version"] == 1
    assert len(tomb["artifact"]["evidence_hash"]) == 64
    assert conn.execute("SELECT status FROM artifacts").fetchone()[0] == "RETRACTED"
    retracts = {(r["sink_id"], r["route_id"]): r["payload_hash"] for r in conn.execute(
        "SELECT * FROM sink_outbox WHERE op = 'RETRACT'")}
    assert retracts == {("sqlite", None): h2, ("jsonl_bundle", "team"): hr}
    assert outbox.get(conn, pending.outbox_id).state is outbox.OutboxState.PENDING
    assert conn.execute("SELECT COUNT(*) FROM sink_receipts").fetchone()[0] == receipts
    again = check_liveness(conn, paths, AitopsyConfig(), workspace=repo, retract_stale=True)
    assert (again["retracted"], again["retractions_enqueued"]) == (0, 0)
    assert [i["id"] for i in again["items"]] == ["dr_live"]


def test_retract_requires_fresh_head_subject_and_workspace(env) -> None:
    conn, paths, repo, project, run = env
    _decision(conn, run, project, "dr_s", ["scripts/deploy.sh"], seq=0)
    _commit(repo, {"scripts/deploy.sh": None}, "c2")
    out = check_liveness(conn, paths, AitopsyConfig(), workspace=repo)
    assert out["items"][0]["status"] == "STALE_DRIFT" and out["retracted"] == 0
    cid = conn.execute("SELECT check_id FROM liveness_checks").fetchone()[0]
    assert retract_checked(conn, cid) == (0, 0)  # HEAD cannot be re-proven
    _commit(repo, {"README.md": "x\n"}, "c3")  # HEAD moved after the check
    assert retract_checked(conn, cid, workspace=repo, paths=paths) == (0, 0)
    check_liveness(conn, paths, AitopsyConfig(), workspace=repo)
    fresh = conn.execute("SELECT MAX(check_id) FROM liveness_checks").fetchone()[0]
    with immediate(conn):  # subject edited after the check -> hash no longer matches
        conn.execute("UPDATE decision_records SET statement = 'edited' WHERE decision_id = 'dr_s'")
    assert retract_checked(conn, fresh, workspace=repo, paths=paths) == (0, 0)
    assert "dr_s" in active_decision_ids(conn, project)
    out = check_liveness(conn, paths, AitopsyConfig(), workspace=repo, retract_stale=True)
    assert out["retracted"] == 1 and is_retracted(conn, project, "decision", "dr_s")


def test_retract_waits_behind_in_flight_write_then_sync_reads_back(env, tmp_path) -> None:
    conn, paths, repo, project, run = env
    kb = tmp_path / "kb.sqlite"
    cfg = AitopsyConfig(sink=SinkConfig("sqlite", destination=str(kb)))
    from aitopsy.domain.evidence import SpanRef
    from aitopsy.evidence.projection import open_projection

    text = "Use scripts/deploy.sh to deploy the service."
    ref = SpanRef.from_text("c2", 0, 0, text, 0, len(text)).format()
    proj = open_projection(paths.state_dir / "projection.sqlite")
    try:
        proj.execute(
            "INSERT INTO projection_turns VALUES (NULL,'evt','c2',0,'human_typed','text',"
            "?,?,'local_only','rev','policy',?)", (ref, project, text),
        )
        proj.commit()
    finally:
        proj.close()
    span = _decision(conn, run, project, "dr_x", ["scripts/deploy.sh"], seq=0, span=ref, text=text)
    aid = _artifact(conn, paths, project, "dr_x", span, run, statement=text)
    envelope = delivery.write_envelope(
        ObjectStore(conn, paths.objects_dir), artifact_id=aid, version=1, kind="rule",
        project_key=project, lane="local_only", bucket=None, route_id=None,
        title="dr_x", body=f"# dr_x\n\n{text}")
    up, _ = outbox.enqueue(conn, "sqlite", aid, envelope)
    assert sync_outbox(conn, paths, cfg)["committed"] == 1
    key = delivery_key_for("sqlite", aid, None)
    assert SqliteKbSink(kb).lookup(key) is not None
    second, _ = outbox.enqueue(conn, "sqlite", aid, _envelope(paths, conn, aid, project, 2))
    claimed = outbox.claim_item(conn, second.outbox_id)  # another worker's live write
    _commit(repo, {"scripts/deploy.sh": None}, "c2")
    out = check_liveness(conn, paths, cfg, workspace=repo, retract_stale=True)
    assert out["retractions_enqueued"] == 1
    rid = conn.execute("SELECT outbox_id FROM sink_outbox WHERE op = 'RETRACT'").fetchone()[0]
    res = deliver_one(conn, paths, cfg, SqliteKbSink(kb), rid)
    assert res["outcome"] == "skipped" and res["reason"] == "ordered_behind_in_flight"
    assert outbox.get(conn, rid).state is outbox.OutboxState.PENDING
    outbox.mark_failed(conn, second.outbox_id, "lost", claim_token=claimed.claim_token)
    done = sync_outbox(conn, paths, cfg, retry_failed=True)
    assert done["superseded"] == 1 and done["retracted"] == 1 and done["ok"]
    assert SqliteKbSink(kb).lookup(key) is None  # remote readback confirms the retract
    assert outbox.get(conn, up.outbox_id).state is outbox.OutboxState.RETRACTED


def test_compile_never_republishes_a_tombstoned_subject(env, monkeypatch) -> None:
    from collections import Counter

    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.pipeline import compile as comp

    conn, paths, repo, project, run = env
    span = _decision(conn, run, project, "dr_c", ["scripts/deploy.sh"], seq=0)
    _commit(repo, {"scripts/deploy.sh": None}, "c2")
    check_liveness(conn, paths, AitopsyConfig(), workspace=repo, retract_stale=True)
    monkeypatch.setattr(comp, "_pull", lambda *a, **k: ([(span, "text")], [PrivacyLane.LOCAL_ONLY]))
    dec = dict(conn.execute(
        "SELECT d.*, f.payload_json FROM decision_records d JOIN project_folds f "
        "ON f.new_id = d.decision_id").fetchone())
    stats: Counter[str] = Counter()
    comp._compile_decision(conn, None, ObjectStore(conn, paths.objects_dir), AitopsyConfig(),
                           run, dec, stats, paths=paths)
    assert stats["liveness_retracted"] == 1 and not stats["enqueued"]
    assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    assert comp._decisions(conn, run) == []  # the active head no longer lists it
    assert active_source(conn) == "active_decisions"


def _cand(conn, cid: str, run: str, conv: str, claim: str, span: str, project: str,
          ts: str, anchors: list[str] | None = None) -> None:
    with immediate(conn):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at, bucket) "
            "VALUES (?, ?, ?, 0, 'rule', ?, 'q', ?, ?, ?, ?, 'now', 'engineering')",
            (cid, run, conv, claim, span, json.dumps(anchors or ["pgbouncer"]), project, ts))


def _seqs(conn, project: str) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT seq FROM project_folds WHERE project_key = ? ORDER BY seq", (project,))]


def test_cross_run_exact_repeat_folds_to_noop_and_respects_supersession(board, run) -> None:
    proj = "proj-repeat"
    span = "c2:0-0#0-9@0000beef"
    _cand(board, "a1", run, "c2", "Always pool via `pgbouncer`", span, proj, "2026-01-01T00:00:01Z")
    assert fold_run(board, run)["ops"] == {"ADD_DECISION": 1}
    head = board.execute("SELECT decision_id FROM decision_records").fetchone()[0]
    ledger.create_run(board, "r2")
    ledger.freeze_run(board, "r2", [("c2", 10), ("c4", 10)])
    _cand(board, "b1", "r2", "c2", "Always  pool via `PGBOUNCER`", span, proj,
          "2026-01-02T00:00:01Z")
    assert fold_run(board, "r2")["ops"] == {"NOOP": 1}
    noop = board.execute("SELECT * FROM project_folds WHERE op_kind = 'NOOP'").fetchone()
    assert noop["target_id"] == head and noop["run_id"] == "r2"
    assert board.execute("SELECT COUNT(*) FROM decision_records").fetchone()[0] == 1
    # A genuine contradiction still supersedes; replaying old evidence never resurrects it.
    ledger.create_run(board, "r3")
    ledger.freeze_run(board, "r3", [("c4", 10)])
    _cand(board, "c1x", "r3", "c4", "Stop using `pgbouncer`, switch to native pooling",
          "c4:0-0#0-9@0000cafe", proj, "2026-01-03T00:00:01Z")
    assert fold_run(board, "r3")["ops"] == {"SUPERSEDE": 1}
    ledger.create_run(board, "r4")
    ledger.freeze_run(board, "r4", [("c2", 10)])
    _cand(board, "d1", "r4", "c2", "Always pool via `pgbouncer`", span, proj,
          "2026-01-04T00:00:01Z")
    assert fold_run(board, "r4")["ops"] == {"NOOP": 1}
    last = board.execute("SELECT * FROM project_folds WHERE run_id = 'r4'").fetchone()
    assert last["target_id"] is None  # historical: superseded head is not resurrected
    assert _seqs(board, proj) == list(range(4))
    active = active_decision_ids(board, proj)
    assert len(active) == 1 and head not in active


def test_repeat_differing_lane_or_bucket_is_not_a_repeat(board, run) -> None:
    proj = "proj-lane"
    span = "c2:0-0#0-9@0000f00d"
    _cand(board, "l1", run, "c2", "Cache wheels in ci", span, proj, "2026-01-01T00:00:01Z")
    fold_run(board, run)
    ledger.create_run(board, "r2")
    ledger.freeze_run(board, "r2", [("c2", 10)])
    _cand(board, "l2", "r2", "c2", "Cache wheels in ci", span, proj, "2026-01-02T00:00:01Z")
    with immediate(board):
        board.execute(
            "UPDATE candidates SET recommended_lane = 'private' WHERE candidate_id = 'l2'")
    ops = fold_run(board, "r2")["ops"]
    assert "NOOP" not in ops or board.execute(
        "SELECT target_id FROM project_folds WHERE run_id = 'r2'").fetchone()[0] is not None
    payload: dict[str, Any] = json.loads(board.execute(
        "SELECT payload_json FROM project_folds WHERE run_id = 'r2'").fetchone()[0])
    assert payload["floor_lane"] == "private"


def test_apply_op_replays_recorded_created_at(board, run) -> None:
    with immediate(board):
        apply_op(board, run, "p", 0, {"kind": "ADD_DECISION", "candidate_ids": ["x"],
                                      "span_refs": [], "text": "t", "new_id": "dr_r"},
                 created_at="2025-05-05T00:00:00Z")
    rows = board.execute("SELECT created_at FROM decision_records UNION ALL "
                         "SELECT created_at FROM project_folds").fetchall()
    assert {r[0] for r in rows} == {"2025-05-05T00:00:00Z"}
