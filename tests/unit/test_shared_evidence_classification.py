"""Membership versus privacy of compiled notes that share cited words (synthetic only).

Each case drives the real CLI (plan-run, a fixture pull worker, run, verify, sync) on a
synthetic Claude-Code-style session under the test's temporary directory with a local
SQLite sink that accepts private documents. A note keeps its own kind, bucket and
rationale; words another claim restricted keep that restriction; two versions of one
claim consolidate to the strictest configured floor regardless of order; a stricter
classification of text an older note cites tightens or withdraws the older copy; and the
verifier rejects a note that borrowed a category or lost a floor.
"""

from __future__ import annotations

import itertools
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import classification, execute_run, plan_run
from aitopsy.pipeline.commit import _insert_candidates, consolidate
from aitopsy.pipeline.delivery import artifact_kind, dominant_bucket
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import MintedCandidate, UnitDecision

JOB = "In src/catalog.py limit invoice imports to eight parallel jobs."
REPORT = "In src/catalog.py compress archived reports before uploading them."
BOTH = JOB + " " + REPORT
SID = "6d1f0c52-1111-4c4c-8a8a-000000000001"
OTHER_SID = "6d1f0c52-1111-4c4c-8a8a-000000000002"


def _session(home: Path, work: Path, sid: str, text: str) -> None:
    folder = home / ".claude" / "projects" / "-sample"
    folder.mkdir(parents=True, exist_ok=True)
    row = {"type": "user", "uuid": f"{sid}-m1", "sessionId": sid, "cwd": str(work),
           "timestamp": "2026-03-20T14:00:01Z", "message": {"role": "user", "content": text}}
    (folder / f"{sid}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def _setup(tmp_path: Path, sessions: dict[str, str] | None = None) -> tuple[Cli, Path]:
    config = tmp_path / "config.toml"
    sink = json.dumps(str(tmp_path / "knowledge.sqlite"))
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {sink}\n'
                      "[sink.options]\naccept_private = true\n", encoding="utf-8")
    home, work = tmp_path / "home", tmp_path / "alpha"
    work.mkdir(exist_ok=True)
    for sid, text in (sessions or {SID: BOTH}).items():
        _session(home, work, sid, text)
    return Cli(tmp_path / "state", config), home


def _claim(claim: str, quote: str = BOTH, **extra: Any) -> dict[str, Any]:
    return {"kind": "knowledge_doc", "quote_turn": 0, "quote": quote, "claim": claim,
            "anchors": ["src/catalog.py"], "bucket": "general_dev", **extra}


def _dispositions(units: list[dict[str, Any]],
                  answers: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Answer each unit with ``answers[<its first turn's text>]`` (a fixture worker)."""
    out = []
    for unit in units:
        text = next(t["text"] for t in unit["turns"] if t["turn"] == unit["turn_start"])
        tail = unit["tail_challenge"]["turn"]
        tail_text = next(t["text"] for t in unit["turns"] if t["turn"] == tail)
        out.append({
            "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": tail, "first_words": " ".join(tail_text.split()[:8])},
            "candidates": answers[text],
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Import and archive reports", "outcome": "unknown"}],
        })
    return out


def _map(cli: Cli, run_id: str, answers: dict[str, list[dict[str, Any]]],
         tmp_path: Path) -> list[dict[str, Any]]:
    """Claim every pack and answer each unit with ``answers[<its quoted text>]``."""
    replies = []
    for n in itertools.count():
        lease = cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
        if lease is None:
            return replies
        units = parse_data_block(lease["messages"][-1]["content"])["units"]
        dispositions = _dispositions(units, answers)
        path = tmp_path / f"submit-{run_id}-{n}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": dispositions}), encoding="utf-8")
        code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
        assert code == 0, reply
        replies.append(reply["data"])


def _run(cli: Cli, home: Path, answers: dict[str, list[dict[str, Any]]], tmp_path: Path,
         *, sync: bool = True) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    replies = _map(cli, run_id, answers, tmp_path)
    final = cli("run", "--plan", run_id)
    assert final["status"] == "COMPLETED", final.get("verify", {}).get("violations")
    report = cli("verify", "--run", run_id, "--level", "all")
    assert report["ok"], report["violations"]
    if sync:
        assert cli("sync", "--run", run_id)["ok"]
    return run_id, replies, final


def _board(tmp_path: Path) -> sqlite3.Connection:
    path = tmp_path / "state" / "blackboard.sqlite"
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _notes(tmp_path: Path) -> dict[str, tuple[str, str | None, str, str]]:
    """``job``/``report`` -> (kind, bucket, lane, status) of every decision artifact."""
    with closing(_board(tmp_path)) as conn:
        rows = conn.execute("SELECT title, kind, bucket, privacy_lane, status FROM artifacts "
                            "WHERE kind <> 'memory_map' ORDER BY title").fetchall()
    out = {}
    for row in rows:
        key = "job" if "invoice" in row["title"] else "report" if "compress" in row[
            "title"] else str(row["title"])
        out[key] = (row["kind"], row["bucket"], row["privacy_lane"], row["status"])
    return out


def _delivered(tmp_path: Path) -> dict[str, str]:
    """Sink documents by note (``job``/``report``) -> the lane label they carry."""
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite")) as sink:
        cols = {r[1] for r in sink.execute("PRAGMA table_info(documents)")}
        lane = "lane" if "lane" in cols else "privacy_lane"
        rows = sink.execute(f"SELECT body, {lane} FROM documents").fetchall()
    out = {}
    for body, label in rows:
        if "invoice imports" in body.split("## ")[0]:
            out["job"] = label
        elif "compress archived" in body.split("## ")[0]:
            out["report"] = label
    return out


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_quote_keeps_each_notes_own_kind_and_bucket(tmp_path: Path,
                                                            reverse: bool) -> None:
    cli, home = _setup(tmp_path)
    claims = [_claim(JOB), _claim(REPORT, kind="workflow", bucket="infra_ops")]
    _run(cli, home, {BOTH: claims[::-1] if reverse else claims}, tmp_path)
    assert _notes(tmp_path) == {
        "job": ("knowledge_doc", "general_dev", "local_only", "VERIFIED"),
        "report": ("workflow", "infra_ops", "local_only", "VERIFIED")}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_stricter_floor_of_shared_words_taints_lane_never_category(
        tmp_path: Path, reverse: bool, partial: bool) -> None:
    cli, home = _setup(tmp_path)
    report = _claim(REPORT, quote=REPORT if partial else BOTH, kind="workflow",
                    bucket="work_confidential")
    claims = [_claim(JOB), report]
    _run(cli, home, {BOTH: claims[::-1] if reverse else claims}, tmp_path)
    assert _notes(tmp_path) == {
        "job": ("knowledge_doc", "general_dev", "private", "VERIFIED"),
        "report": ("workflow", "work_confidential", "private", "VERIFIED")}
    assert _delivered(tmp_path) == {"job": "private", "report": "private"}


def test_distinct_excerpts_of_one_turn_stay_unrelated(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, {BOTH: [_claim(JOB, quote=JOB),
                            _claim(REPORT, quote=REPORT, bucket="work_confidential")]},
         tmp_path)
    notes = _notes(tmp_path)
    assert notes["job"] == ("knowledge_doc", "general_dev", "local_only", "VERIFIED")
    assert notes["report"][1:3] == ("work_confidential", "private")


def test_same_words_in_another_conversation_are_not_tainted(tmp_path: Path) -> None:
    other = "Note for the release checklist only. " + BOTH
    cli, home = _setup(tmp_path, {SID: BOTH, OTHER_SID: other})
    _run(cli, home, {BOTH: [_claim(JOB, quote=JOB, bucket="work_confidential")],
                     other: [_claim(JOB, quote=JOB)]}, tmp_path)
    with closing(_board(tmp_path)) as conn:
        lanes = sorted((r["bucket"], r["privacy_lane"]) for r in conn.execute(
            "SELECT bucket, privacy_lane FROM artifacts WHERE kind <> 'memory_map'"))
    assert lanes == [("general_dev", "local_only"), ("work_confidential", "private")]


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_claim_consolidates_to_the_stricter_bucket_without_a_lane(
        tmp_path: Path, reverse: bool) -> None:
    cli, home = _setup(tmp_path)
    versions = [_claim(JOB), _claim(JOB, bucket="work_confidential")]
    _, replies, _final = _run(cli, home, {BOTH: versions[::-1] if reverse else versions},
                              tmp_path)
    assert _notes(tmp_path) == {
        "job": ("knowledge_doc", "work_confidential", "private", "VERIFIED")}
    (reply,) = replies
    assert reply["accepted"] and not reply.get("pruned_count")
    (merged,) = reply["consolidated"]
    assert merged["versions"] == 2 and merged["conflicts"] == ["bucket"]
    assert not merged["existing"] and reply["candidates"] == 1
    with closing(_board(tmp_path)) as conn:
        receipt = conn.execute("SELECT submitted, accepted, pruned FROM map_unit_receipts"
                               ).fetchone()
        rows = conn.execute("SELECT bucket, recommended_lane FROM candidates").fetchall()
    assert tuple(receipt) == (2, 2, 0)  # both classifications were accepted, then merged
    assert [tuple(r) for r in rows] == [("work_confidential", None)]


def test_retried_submission_of_two_versions_is_idempotent(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
    units = parse_data_block(lease["messages"][-1]["content"])["units"]
    versions = [_claim(JOB, bucket="work_confidential"), _claim(JOB, recommended_lane="cloud")]
    path = tmp_path / "retry.json"
    path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                "dispositions": _dispositions(units, {BOTH: versions})}),
                    encoding="utf-8")
    first = cli("work", "submit", lease["lease_id"], str(path))
    again = cli("work", "submit", lease["lease_id"], str(path))
    assert first["accepted"] and not first.get("duplicate") and again["duplicate"]
    assert first["consolidated"][0]["conflicts"] == ["bucket", "recommended_lane"]
    with closing(_board(tmp_path)) as conn:
        rows = [tuple(r) for r in conn.execute(
            "SELECT bucket, recommended_lane FROM candidates")]
    assert rows == [("work_confidential", "cloud")]  # the floor still makes it private
    assert cli("run", "--plan", run_id)["status"] == "COMPLETED"
    assert _notes(tmp_path)["job"][1:3] == ("work_confidential", "private")


def test_private_vote_amid_looser_classes_restricts_every_sharer(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    third = "In src/catalog.py the invoice imports and archived reports share one queue."
    claims = [_claim(JOB), _claim(REPORT, kind="workflow", bucket="infra_ops"),
              _claim(third, recommended_lane="private")]
    _run(cli, home, {BOTH: claims}, tmp_path)
    with closing(_board(tmp_path)) as conn:
        rows = {(r["kind"], r["bucket"], r["privacy_lane"]) for r in conn.execute(
            "SELECT kind, bucket, privacy_lane FROM artifacts WHERE kind <> 'memory_map'")}
    assert ("knowledge_doc", "general_dev", "private") in rows
    assert ("workflow", "infra_ops", "private") in rows
    assert {lane for _k, _b, lane in rows} == {"private"}


@pytest.mark.parametrize("shared", [True, False])
def test_readers_can_raise_a_copy_to_the_floor_of_its_shared_words(tmp_path: Path,
                                                                   shared: bool) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, {BOTH: [
        _claim(JOB, quote=BOTH if shared else JOB),
        _claim(REPORT, quote=BOTH if shared else REPORT, kind="workflow",
               bucket="work_confidential")]}, tmp_path, sync=False)
    with closing(_board(tmp_path)) as conn:
        aid, project = conn.execute("SELECT artifact_id, project_key FROM artifacts "
                                    "WHERE title LIKE '%invoice%'").fetchone()
        refs = [r[0] for r in conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (aid,))]
        floor = classification.evidence_floor(conn, AitopsyConfig(), refs, project)
        other = classification.evidence_floor(conn, AitopsyConfig(), refs, "another-project")
    assert floor is (PrivacyLane.PRIVATE if shared else PrivacyLane.LOCAL_ONLY)
    assert other is None  # another project's claims never restrict (or reveal) this text


@pytest.mark.parametrize("shared", [False, True])
def test_category_change_protects_existing_documents_and_delivery(
    tmp_path: Path, shared: bool,
) -> None:
    from aitopsy.config import load_config
    from aitopsy.evidence.subject_scope import artifact_label, decision_label
    from aitopsy.pipeline.reenvelope import _decision_kinds

    cli, home = _setup(tmp_path)
    _run(cli, home, {BOTH: [
        _claim(JOB, quote=BOTH if shared else JOB),
        _claim(REPORT, quote=REPORT, kind="workflow", bucket="infra_ops")]}, tmp_path)
    config = tmp_path / "config.toml"
    with closing(_board(tmp_path)) as board:
        project, job = board.execute("SELECT project_key,artifact_id FROM artifacts "
                                     "WHERE title LIKE '%invoice%'").fetchone()
        report, = board.execute("SELECT artifact_id FROM artifacts WHERE title LIKE '%compress%'"
                                ).fetchone()
        did, = board.execute("SELECT decision_id FROM decision_records WHERE statement=?",
                             (JOB,)).fetchone()
        assert _decision_kinds(board) == {job: "knowledge_doc", report: "workflow"}

    def answers(lane: str) -> dict[str, str]:
        return {r["id"]: r["privacy_lane"] for r in cli(
            "search", "catalog", "--project", project, "--max-lane", lane
        )["results"] if r["source"] == "kb"}

    assert answers("local_only") == {job: "local_only", report: "local_only"}
    with config.open("a", encoding="utf-8") as handle:
        handle.write('[privacy.bucket_floors]\ninfra_ops="private"\ngeneral_dev="local_only"\n')
    assert answers("local_only") == ({} if shared else {job: "local_only"})
    lane = PrivacyLane.PRIVATE if shared else PrivacyLane.LOCAL_ONLY
    assert answers("private") == {job: lane.value, report: "private"}
    with closing(_board(tmp_path)) as board:
        policy = load_config(config)
        assert decision_label(board, None, policy, did).lane == lane
        assert artifact_label(board, None, policy, job).lane == lane


def test_new_restrictions_block_a_queued_copy_before_delivery(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run, _, _ = _run(cli, home, {BOTH: [
        _claim(JOB), _claim(REPORT, quote=REPORT, bucket="infra_ops")]}, tmp_path, sync=False)
    with (tmp_path / "config.toml").open("a", encoding="utf-8") as handle:
        handle.write('[privacy.bucket_floors]\ninfra_ops="private"\ngeneral_dev="local_only"\n')
    _, reply = cli.raw("sync", "--run", run)
    assert reply["data"]["committed"] == 0
    with closing(_board(tmp_path)) as board:
        assert not board.execute("SELECT 1 FROM sink_outbox WHERE state='COMMITTED'").fetchone()


def test_removing_a_bucket_withholds_both_the_note_and_raw_chat(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, {BOTH: [_claim(JOB), _claim(REPORT, bucket="infra_ops")]}, tmp_path)
    with closing(_board(tmp_path)) as board:
        key, = board.execute("SELECT project_key FROM artifacts LIMIT 1").fetchone()
    query = "search", "archived reports", "--project", key
    before = cli(*query)["results"]
    assert {row["source"] for row in before} == {"kb", "projection"}
    with (tmp_path / "config.toml").open("a", encoding="utf-8") as handle:
        handle.write('[privacy]\nbuckets=["general_dev", "personal", "work_confidential"]\n')
    assert not cli(*query)["results"]
    after = cli(*query, "--max-lane", "private")["results"]
    assert {row["id"] for row in after} == {row["id"] for row in before}
    assert {row["privacy_lane"] for row in after} == {"private"}


def test_site_bucket_order_applies_to_single_pack_consolidation(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    with (tmp_path / "config.toml").open("a", encoding="utf-8") as handle:
        handle.write('[privacy.bucket_floors]\nwork_confidential="local_only"\n'
                     'general_dev="private"\n')
    _run(cli, home, {BOTH: [
        _claim(JOB, bucket="work_confidential"), _claim(JOB)]}, tmp_path)
    assert _notes(tmp_path)["job"][1:3] == ("general_dev", "private")


def test_verify_rejects_a_borrowed_category_and_a_lost_floor(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run_id, _replies, _final = _run(cli, home, {BOTH: [
        _claim(JOB), _claim(REPORT, kind="workflow", bucket="work_confidential")]}, tmp_path,
        sync=False)
    path = tmp_path / "state" / "blackboard.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        aid = conn.execute("SELECT artifact_id FROM artifacts WHERE title LIKE '%invoice%'"
                           ).fetchone()[0]
        conn.execute("UPDATE artifacts SET kind = 'workflow', bucket = 'work_confidential' "
                     "WHERE artifact_id = ?", (aid,))
        conn.commit()
    code, report = cli.raw("verify", "--run", run_id, "--level", "all")
    messages = [v["message"] for v in report["error"]["details"]["violations"]
                if v["invariant"] == "I17"] if code else []
    assert any("not the kind of its own claims" in m for m in messages), report


def test_verify_rejects_a_lane_below_the_shared_restriction(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run_id, _replies, _final = _run(cli, home, {BOTH: [
        _claim(JOB), _claim(REPORT, kind="workflow", bucket="work_confidential")]}, tmp_path,
        sync=False)
    path = tmp_path / "state" / "blackboard.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        aid = conn.execute("SELECT artifact_id FROM artifacts WHERE title LIKE '%invoice%'"
                           ).fetchone()[0]
        conn.execute("UPDATE artifacts SET privacy_lane = 'local_only' WHERE artifact_id = ?",
                     (aid,))
        conn.execute("UPDATE sink_outbox SET privacy_lane = 'local_only' WHERE artifact_id = ?",
                     (aid,))
        conn.commit()
    code, report = cli.raw("verify", "--run", run_id, "--level", "all")
    messages = [v["message"] for v in report["error"]["details"]["violations"]
                if v["invariant"] == "I17"] if code else []
    assert any("below the private restriction" in m for m in messages), report


def test_queued_older_note_is_recompiled_at_the_stricter_lane(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    first, _replies, _final = _run(cli, home, {BOTH: [_claim(JOB)]}, tmp_path, sync=False)
    assert _notes(tmp_path)["job"][2] == "local_only"
    second, _replies, final = _run(cli, home, {BOTH: [
        _claim(REPORT, kind="workflow", bucket="work_confidential")]}, tmp_path, sync=False)
    assert final["compile"]["artifacts"].get("reclassified") == 1
    notes = _notes(tmp_path)
    assert notes["job"] == ("knowledge_doc", "general_dev", "private", "VERIFIED")
    with closing(_board(tmp_path)) as conn:
        job = conn.execute("SELECT artifact_id, run_id FROM artifacts WHERE title LIKE "
                           "'%invoice%'").fetchone()
        queued = conn.execute("SELECT privacy_lane, state FROM sink_outbox WHERE "
                              "artifact_id = ? AND op = 'UPSERT' ORDER BY outbox_id",
                              (job["artifact_id"],)).fetchall()
        outcome = conn.execute("SELECT outcome, detail_json FROM decision_outcomes WHERE "
                               "artifact_id = ? AND run_id = ?",
                               (job["artifact_id"], first)).fetchone()
    assert job["run_id"] == first  # recompiled in place, in its own run
    assert [tuple(q) for q in queued] == [("local_only", "RETRACTED"), ("private", "PENDING")]
    assert outcome["outcome"] == "DELIVERABLE"
    assert json.loads(outcome["detail_json"])["reclassified_by"] == second
    for run_id in (first, second):
        assert cli("verify", "--run", run_id, "--level", "all")["ok"]
    assert cli("sync", "--run", second)["ok"] and cli("sync", "--run", first)["ok"]
    assert _delivered(tmp_path) == {"job": "private", "report": "private"}


def test_delivered_older_note_is_withdrawn_then_recompiled(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    first, _replies, _final = _run(cli, home, {BOTH: [_claim(JOB)]}, tmp_path)
    assert _delivered(tmp_path) == {"job": "local_only"}
    second, _replies, final = _run(cli, home, {BOTH: [
        _claim(REPORT, kind="workflow", bucket="work_confidential")]}, tmp_path, sync=False)
    assert final["compile"]["artifacts"].get("reclassify_pending") == 1
    with closing(_board(tmp_path)) as conn:
        held = conn.execute("SELECT outcome, reason FROM decision_outcomes WHERE run_id = ? "
                            "AND reason = 'reclassify_pending'", (first,)).fetchall()
    assert [tuple(h) for h in held] == [("HELD", "reclassify_pending")]
    assert cli("verify", "--run", first, "--level", "all")["ok"]
    assert cli("sync", "--run", second)["ok"]
    assert cli("sync", "--run", first)["ok"]
    assert "job" not in _delivered(tmp_path)  # the looser copy is gone before any new one
    _third, _replies, final = _run(cli, home, {BOTH: [
        _claim(REPORT, kind="workflow", bucket="work_confidential")]}, tmp_path)
    assert final["compile"]["artifacts"].get("reclassified") == 1
    assert _notes(tmp_path)["job"][2] == "private"
    assert cli("sync", "--run", first)["ok"]
    assert _delivered(tmp_path).get("job") == "private"
    assert cli("verify", "--run", first, "--level", "all")["ok"]


def test_memory_map_never_summarizes_restricted_words_below_their_floor(
        tmp_path: Path) -> None:
    texts = {SID: BOTH,
             OTHER_SID: "In src/ledger.py round invoice totals to two decimals before export.",
             "6d1f0c52-1111-4c4c-8a8a-000000000003":
                 "In src/ledger.py retry failed uploads three times before marking a batch."}
    cli, home = _setup(tmp_path, texts)
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    for n in itertools.count():
        lease = cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
        if lease is None:
            break
        units = parse_data_block(lease["messages"][-1]["content"])["units"]
        dispositions = []
        for unit in units:
            text = next(t["text"] for t in unit["turns"] if t["turn"] == unit["turn_start"])
            claims = ([_claim(JOB, quote=JOB), _claim(REPORT, quote=REPORT, kind="workflow",
                                                      bucket="work_confidential")]
                      if text == BOTH else
                      [_claim(text, quote=text, anchors=["src/ledger.py"])])
            disp = _dispositions([unit], {text: claims})[0]
            disp["episodes"][0].update(gist=REPORT if text == BOTH else text,
                                       bucket="general_dev", outcome="resolved")
            dispositions.append(disp)
        path = tmp_path / f"maps-{n}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": dispositions}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(path))["accepted"]
    assert cli("run", "--plan", run_id)["status"] == "COMPLETED"
    with closing(_board(tmp_path)) as conn:
        protected = SpanRef.parse(conn.execute(
            "SELECT span_ref FROM candidates WHERE bucket = 'work_confidential'").fetchone()[0])
        maps = conn.execute(
            "SELECT a.privacy_lane, e.span_ref, o.body FROM artifacts a JOIN artifact_evidence e "
            "ON e.artifact_id = a.artifact_id JOIN objects o ON o.hash = a.body_hash "
            "WHERE a.kind = 'memory_map'").fetchall()
    assert any(lane == "local_only" for lane, _ref, _body in maps)  # others still roll up
    for lane, ref, body in maps:
        if lane != "private":
            assert not classification.overlaps(protected, SpanRef.parse(ref)), ref
            assert "compress archived reports" not in bytes(body).decode()


# -- direct (in-process backend) path --------------------------------------------------------
class _DirectWorker:
    """In-memory direct backend: answers map packs from fixed claims, no inference."""

    backend_id = "fixture-direct"
    lane = PrivacyLane.PRIVATE
    context_window = 200_000

    def __init__(self, answers: dict[str, list[dict[str, Any]]]) -> None:
        self.answers = answers

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "audit.v1":
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"})
        if request.response_schema == "fold.v1":  # deterministic Fold
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": "none"})
        units = parse_data_block(request.messages[-1]["content"])["units"]
        return InferenceResponse(request.cache_key, {
            "schema": "map.v1", "dispositions": _dispositions(units, self.answers)})


def _direct(tmp_path: Path, sink: dict[str, Any], answers: dict[str, list[dict[str, Any]]]
            ) -> tuple[sqlite3.Connection, dict[str, Any]]:
    home, work = tmp_path / "home", tmp_path / "alpha"
    work.mkdir(exist_ok=True)
    _session(home, work, SID, BOTH)
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    config = config_from_mapping({"sink": sink})
    conn = open_board(paths.board_path)
    plan = plan_run(conn, paths, config, roots=[home])
    out = execute_run(conn, paths, config, plan_id=plan["plan_id"],
                      backend=_DirectWorker(answers))
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    return conn, out


@pytest.mark.parametrize("reverse", [False, True])
def test_direct_path_classifies_shared_words_like_the_pull_path(tmp_path: Path,
                                                                reverse: bool) -> None:
    claims = [_claim(JOB), _claim(REPORT, kind="workflow", bucket="work_confidential")]
    sink = {"kind": "sqlite", "destination": str(tmp_path / "knowledge.sqlite"),
            "options": {"accept_private": True}}
    conn, _out = _direct(tmp_path, sink, {BOTH: claims[::-1] if reverse else claims})
    try:
        rows = sorted(tuple(r) for r in conn.execute(
            "SELECT kind, bucket, privacy_lane FROM artifacts WHERE kind <> 'memory_map'"))
    finally:
        conn.close()
    assert rows == [("knowledge_doc", "general_dev", "private"),
                    ("workflow", "work_confidential", "private")]


@pytest.mark.parametrize("shared", [True, False])
def test_less_trusted_route_never_receives_protected_shared_words(tmp_path: Path,
                                                                  shared: bool) -> None:
    sink = {"kind": "jsonl_bundle", "routes": [
        {"route_id": "team", "kind": "jsonl_bundle", "lanes": ["local_only"]}]}
    claims = [_claim(JOB, quote=BOTH if shared else JOB),
              _claim(REPORT, quote=BOTH if shared else REPORT, kind="workflow",
                     bucket="work_confidential")]
    conn, out = _direct(tmp_path, sink, {BOTH: claims})
    try:
        sent = [tuple(r) for r in conn.execute(
            "SELECT a.title LIKE '%invoice%', o.route_id, o.privacy_lane FROM sink_outbox o "
            "JOIN artifacts a ON a.artifact_id = o.artifact_id "
            "WHERE o.op = 'UPSERT' AND a.kind <> 'memory_map'")]
    finally:
        conn.close()
    assert out["compile"]["artifacts"].get("held_unrouted") == (2 if shared else 1)
    assert sent == ([] if shared else [(1, "team", "local_only")])


# -- consolidation against an earlier pack (head pass, then its tail reslice) ---------------
def test_tail_pass_tightens_the_head_pass_row_and_never_loosens_it(
        board: sqlite3.Connection, run: str) -> None:
    ref = SpanRef.from_text("c2", 0, 0, BOTH, 0, len(JOB))
    view = UnitView("c2", 0, 0, 10, ((0, "human_typed", BOTH),), project_key="p1")

    def commit(cand: MintedCandidate, merged: list[dict[str, Any]]) -> int:
        decision = UnitDecision("c2/0", LedgerState.MAPPED_SIGNAL, KnowledgeVerdict.SIGNAL,
                                [cand])
        with immediate(board):
            return _insert_candidates(board, run, view, decision, "t", None, merged)

    head = MintedCandidate("workflow", JOB, JOB, ref, ("src/catalog.py",),
                           bucket="general_dev", rationale="Imports share one worker pool.")
    assert commit(head, []) == 1
    merged: list[dict[str, Any]] = []
    tail = MintedCandidate("knowledge_doc", JOB, JOB, ref, ("catalog",),
                           bucket="work_confidential")
    assert commit(tail, merged) == 0
    loose = MintedCandidate("workflow", JOB, JOB, ref, ("src/catalog.py",),
                            bucket="general_dev", recommended_lane="cloud")
    assert commit(loose, merged) == 0
    rows = board.execute("SELECT kind, bucket, recommended_lane, anchors_json, rationale "
                         "FROM candidates").fetchall()
    assert len(rows) == 1
    kind, bucket, lane, anchors, rationale = tuple(rows[0])
    assert (kind, bucket, rationale) == ("knowledge_doc", "work_confidential",
                                         "Imports share one worker pool.")
    assert lane == "cloud" and set(json.loads(anchors)) == {"src/catalog.py", "catalog"}
    assert [m["existing"] for m in merged] == [True, True]
    assert "bucket" in merged[0]["conflicts"] and "kind" in merged[0]["conflicts"]


# -- pure helpers --------------------------------------------------------------------------
def _ref(turn: int, start: int, end: int, text: str = BOTH, conv: str = "c1") -> SpanRef:
    return SpanRef.from_text(conv, turn, turn, text, start, end)


def test_overlap_is_scoped_by_conversation_span_and_revision() -> None:
    job = _ref(0, 0, len(JOB))
    report = _ref(0, len(JOB) + 1, len(BOTH))
    whole = _ref(0, 0, len(BOTH))
    assert classification.overlaps(whole, report, BOTH)
    assert not classification.overlaps(job, report, BOTH)  # distinct excerpts of one turn
    assert not classification.overlaps(job, _ref(0, 0, len(JOB), conv="c2"), BOTH)
    assert not classification.overlaps(job, _ref(1, 0, len(JOB)), BOTH)
    edited = "In src/catalog.py limit invoice exports to nine parallel jobs. " + REPORT
    stale = SpanRef.from_text("c1", 0, 0, edited, 0, len(JOB))
    assert not classification.overlaps(job, stale, BOTH)  # another revision of the turn
    assert classification.overlaps(job, stale, None)  # unknown revision: kept
    legacy = SpanRef("c1", 0, 2, 0, 5, "0" * 8)
    assert classification.overlaps(job, legacy, BOTH)  # multi-turn: conservative by turn


def test_kind_and_bucket_choices_do_not_depend_on_row_order() -> None:
    config = AitopsyConfig()
    for kinds in itertools.permutations(["workflow", "knowledge_doc", "hook"]):
        assert artifact_kind(kinds) == "knowledge_doc"
    assert artifact_kind(["skill", "skill", "knowledge_doc"]) == "skill"
    assert artifact_kind(["preference"]) == "memory_map"
    for buckets in itertools.permutations(["general_dev", "general_dev", "work_confidential"]):
        assert dominant_bucket(config, buckets) == "work_confidential"
    custom = config_from_mapping({"privacy": {
        "buckets": ["general_dev", "client"], "bucket_floors": {"client": "local_only"}}})
    assert dominant_bucket(custom, ["client", "general_dev", "general_dev"]) == "client"


def test_consolidate_is_order_independent_and_reports_conflicts() -> None:
    base = {"kind": "workflow", "recommended_lane": None, "bucket": "general_dev",
            "anchors": ["src/catalog.py"], "rationale": "b", "task_class": None,
            "correction": None, "sensitivity_reason": None}
    other = {**base, "kind": "knowledge_doc", "bucket": "client", "recommended_lane":
             "local_only", "anchors": ["catalog"], "rationale": "a"}
    floors = {"client": "private"}
    results = {json.dumps(consolidate(list(p), floors), sort_keys=True)
               for p in itertools.permutations([base, other, dict(base)])}
    assert len(results) == 1
    merged, conflicts = consolidate([base, other], floors)
    assert merged["bucket"] == "client" and merged["recommended_lane"] == "local_only"
    assert merged["kind"] == "knowledge_doc" and merged["rationale"] == "a"
    assert set(merged["anchors"]) == {"src/catalog.py", "catalog"}
    assert conflicts == ["anchors", "bucket", "kind", "rationale", "recommended_lane"]
    assert consolidate([base, base], floors) == (base, [])


def test_classify_keeps_members_and_sharers_apart() -> None:
    config = AitopsyConfig()

    class Index:
        def restrictions(self, ref: SpanRef, project: str | None,
                         context: str | None = None) -> list[dict[str, Any]]:
            return []

        def sharers(self, ref: SpanRef, project: str | None,
                    context: str | None = None) -> list[dict[str, Any]]:
            return [{"candidate_id": "cd_other", "kind": "workflow", "bucket": "personal",
                     "recommended_lane": None, "src_lane": "local_only",
                     "project_key": project}]

        def exact(self, ref: SpanRef, project: str | None) -> list[dict[str, Any]]:
            return []

    class Span:
        span_ref = _ref(0, 0, len(JOB))
        privacy_lane = PrivacyLane.LOCAL_ONLY
        context = BOTH

    own = {"candidate_id": "cd_own", "kind": "knowledge_doc", "bucket": "general_dev",
           "recommended_lane": None, "src_lane": "local_only", "rationale": "why"}
    member = classification.Membership(own=[own], own_ids=["cd_own"])
    found = classification.classify(config, statement=JOB, membership=member, spans=[Span()],
                                    project="p", index=Index())  # type: ignore[arg-type]
    assert (found.kind, found.bucket, found.lane) == (
        "knowledge_doc", "general_dev", PrivacyLane.PRIVATE)
    assert found.shared == ("cd_other",) and found.rationale_claims == (own,)
