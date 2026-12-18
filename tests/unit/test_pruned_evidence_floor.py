"""A pruned (unsupported) candidate's privacy vote still protects the words it located.

Synthetic only. Each case drives the real CLI (plan-run, a fixture pull worker, run,
verify, sync) on one synthetic Claude-Code-style session under the test's temporary
directory. The validator prunes a claim the quote does not support; the claim itself is
never stored, delivered or recorded as text, but the restriction it requested (an
explicit ``recommended_lane`` or a bucket with a configured floor) stays attached to the
excerpt it located, so every surviving note citing those characters keeps it, in either
candidate order, while notes citing other characters of the same turn stay independent.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState
from aitopsy.domain.evidence import SpanRef
from aitopsy.pipeline.commit import _insert_candidates
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import MintedCandidate, UnitDecision

JOB = "In src/catalog.py limit invoice imports to eight parallel jobs."
REPORT = "In src/catalog.py compress archived reports before uploading them."
BOTH = JOB + " " + REPORT
SID = "6d1f0c52-2222-4c4c-8a8a-000000000001"
UNSUPPORTED = "In src/catalog.py the invoice imports and archived reports share one queue."
SECRET_WORDS = "share one queue"


def _setup(tmp_path: Path, extra: str = "") -> tuple[Cli, Path]:
    config = tmp_path / "config.toml"
    sink = json.dumps(str(tmp_path / "knowledge.sqlite"))
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {sink}\n'
                      "[sink.options]\naccept_private = true\n" + extra, encoding="utf-8")
    home, work = tmp_path / "home", tmp_path / "alpha"
    work.mkdir(exist_ok=True)
    folder = home / ".claude" / "projects" / "-sample"
    folder.mkdir(parents=True, exist_ok=True)
    row = {"type": "user", "uuid": f"{SID}-m1", "sessionId": SID, "cwd": str(work),
           "timestamp": "2026-03-20T14:00:01Z", "message": {"role": "user", "content": BOTH}}
    (folder / f"{SID}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return Cli(tmp_path / "state", config), home


def _claim(claim: str, quote: str = BOTH, **extra: Any) -> dict[str, Any]:
    return {"kind": "knowledge_doc", "quote_turn": 0, "quote": quote, "claim": claim,
            "anchors": ["src/catalog.py"], "bucket": "general_dev", **extra}


def _submission(lease: dict[str, Any], claims: list[dict[str, Any]]) -> dict[str, Any]:
    out = []
    for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
        tail = unit["tail_challenge"]["turn"]
        tail_text = next(t["text"] for t in unit["turns"] if t["turn"] == tail)
        out.append({
            "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": tail, "first_words": " ".join(tail_text.split()[:8])},
            "candidates": claims,
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Import and archive reports", "outcome": "unknown"}]})
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": out}


def _submit(cli: Cli, run_id: str, claims: list[dict[str, Any]], tmp_path: Path
            ) -> tuple[int, dict[str, Any]]:
    lease = cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
    path = tmp_path / f"submit-{run_id}.json"
    path.write_text(json.dumps(_submission(lease, claims)), encoding="utf-8")
    return cli.raw("work", "submit", lease["lease_id"], str(path))


def _run(cli: Cli, home: Path, claims: list[dict[str, Any]], tmp_path: Path
         ) -> dict[str, Any]:
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    code, reply = _submit(cli, run_id, claims, tmp_path)
    assert code == 0, reply
    assert cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"] is None
    final = cli("run", "--plan", run_id)
    assert final["status"] == "COMPLETED", final.get("verify", {}).get("violations")
    report = cli("verify", "--run", run_id, "--level", "all")
    assert report["ok"], report["violations"]
    assert cli("sync", "--run", run_id)["ok"]
    return reply["data"]


def _board(tmp_path: Path) -> sqlite3.Connection:
    path = tmp_path / "state" / "blackboard.sqlite"
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _lanes(tmp_path: Path) -> dict[str, tuple[str, str]]:
    """``job``/``report`` -> (bucket, lane) of each compiled note."""
    with closing(_board(tmp_path)) as conn:
        rows = conn.execute("SELECT title, bucket, privacy_lane FROM artifacts "
                            "WHERE kind <> 'memory_map'").fetchall()
    out = {}
    for row in rows:
        key = ("job" if "invoice" in row["title"] else "report" if "compress" in row["title"]
               else str(row["title"]))
        out[key] = (row["bucket"], row["privacy_lane"])
    return out


def _delivered(tmp_path: Path) -> dict[str, str]:
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite")) as sink:
        cols = {r[1] for r in sink.execute("PRAGMA table_info(documents)")}
        lane = "lane" if "lane" in cols else "privacy_lane"
        rows = sink.execute(f"SELECT body, {lane} FROM documents").fetchall()
    assert all(SECRET_WORDS not in body for body, _lane in rows)  # never delivered
    out = {}
    for body, label in rows:
        head = body.split("## ")[0]
        if "invoice imports" in head:
            out["job"] = label
        elif "compress archived" in head:
            out["report"] = label
    return out


def _assert_pruned_without_text(tmp_path: Path, reply: dict[str, Any], check: str) -> None:
    assert reply["pruned_count"] == 1 and reply["pruned"][0]["check"] == check
    assert SECRET_WORDS not in json.dumps(reply)
    with closing(_board(tmp_path)) as conn:
        for table in ("candidates", "artifacts", "map_candidate_omissions"):
            for row in conn.execute(f"SELECT * FROM {table}"):
                assert SECRET_WORDS not in json.dumps(tuple(row), default=str), table


@pytest.mark.parametrize("pruned_first", [False, True])
def test_pruned_private_vote_restricts_every_sharer_in_either_order(
        tmp_path: Path, pruned_first: bool) -> None:
    cli, home = _setup(tmp_path)
    survivors = [_claim(JOB), _claim(REPORT, kind="workflow", bucket="infra_ops")]
    vote = _claim(UNSUPPORTED, recommended_lane="private")
    reply = _run(cli, home, [vote, *survivors] if pruned_first else [*survivors, vote],
                 tmp_path)
    _assert_pruned_without_text(tmp_path, reply, "C10_grounding")
    assert _lanes(tmp_path) == {"job": ("general_dev", "private"),
                                "report": ("infra_ops", "private")}  # category kept
    assert _delivered(tmp_path) == {"job": "private", "report": "private"}


@pytest.mark.parametrize("pruned_first", [False, True])
def test_pruned_vote_on_other_characters_leaves_a_disjoint_excerpt_alone(
        tmp_path: Path, pruned_first: bool) -> None:
    cli, home = _setup(tmp_path)
    survivors = [_claim(JOB, quote=JOB), _claim(REPORT, quote=REPORT)]
    vote = _claim(UNSUPPORTED, quote=REPORT, recommended_lane="private")
    reply = _run(cli, home, [vote, *survivors] if pruned_first else [*survivors, vote],
                 tmp_path)
    _assert_pruned_without_text(tmp_path, reply, "C10_grounding")
    assert _lanes(tmp_path) == {"job": ("general_dev", "local_only"),
                                "report": ("general_dev", "private")}
    assert _delivered(tmp_path) == {"job": "local_only", "report": "private"}


@pytest.mark.parametrize("pruned_first", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_pruned_bucket_vote_applies_the_configured_floor(
        tmp_path: Path, pruned_first: bool, configured: bool) -> None:
    extra = '[privacy.bucket_floors]\ninfra_ops = "private"\n' if configured else ""
    cli, home = _setup(tmp_path, extra)
    survivors = [_claim(JOB), _claim(REPORT, kind="workflow")]
    vote = _claim(UNSUPPORTED, bucket="infra_ops")
    _run(cli, home, [vote, *survivors] if pruned_first else [*survivors, vote], tmp_path)
    lane = "private" if configured else "local_only"  # built-in infra_ops floor: local_only
    assert _lanes(tmp_path) == {"job": ("general_dev", lane), "report": ("general_dev", lane)}


def test_several_votes_keep_the_strictest_and_a_loose_vote_never_loosens(
        tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    loose = _claim(UNSUPPORTED, recommended_lane="cloud")
    strict = _claim("In src/catalog.py the invoice imports never touch archived reports.",
                    bucket="work_confidential")
    reply = _run(cli, home, [loose, _claim(JOB), strict, _claim(REPORT)], tmp_path)
    assert reply["pruned_count"] == 2
    assert _lanes(tmp_path) == {"job": ("general_dev", "private"),
                                "report": ("general_dev", "private")}


def test_a_lone_loose_vote_changes_nothing(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    _run(cli, home, [_claim(JOB), _claim(UNSUPPORTED, recommended_lane="cloud")], tmp_path)
    assert _lanes(tmp_path) == {"job": ("general_dev", "local_only")}
    with closing(_board(tmp_path)) as conn:
        assert [r[0] for r in conn.execute("SELECT recommended_lane FROM candidates")] == [None]


def test_unlocated_vote_has_no_evidence_to_protect(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    missing = _claim(UNSUPPORTED, quote="In src/catalog.py route invoice imports through "
                     "one shared queue each night.", recommended_lane="private")
    reply = _run(cli, home, [_claim(JOB), missing], tmp_path)
    _assert_pruned_without_text(tmp_path, reply, "C3_quote")
    assert _lanes(tmp_path) == {"job": ("general_dev", "local_only")}


def test_no_surviving_candidate_keeps_the_retry_contract(tmp_path: Path) -> None:
    cli, home = _setup(tmp_path)
    run_id = cli("plan-run", "--root", str(home))["plan_id"]
    code, reply = _submit(cli, run_id,
                          [_claim(UNSUPPORTED, recommended_lane="private")], tmp_path)
    assert code != 0
    assert SECRET_WORDS not in json.dumps(reply)
    with closing(_board(tmp_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


# -- commit helper: the protection is ephemeral and keyed to evidence -----------------------
def _commit(board: sqlite3.Connection, run: str, decision: UnitDecision,
            floors: dict[str, str] | None) -> list[tuple[str, str | None, str | None]]:
    from aitopsy.board.connection import immediate

    view = UnitView("c2", 0, 0, 10, ((0, "human_typed", BOTH),), project_key="p1")
    with immediate(board):
        _insert_candidates(board, run, view, decision, "t", floors, [])
    return sorted((r[0], r[1], r[2]) for r in board.execute(
        "SELECT claim, bucket, recommended_lane FROM candidates"))


@pytest.mark.parametrize("floors", [None, {"general_dev": "cloud", "infra_ops": "private"}])
def test_commit_raises_only_overlapping_rows_with_the_known_floors(
        board: sqlite3.Connection, run: str, floors: dict[str, str] | None) -> None:
    job = SpanRef.from_text("c2", 0, 0, BOTH, 0, len(JOB))
    report = SpanRef.from_text("c2", 0, 0, BOTH, len(JOB) + 1, len(BOTH))
    decision = UnitDecision("c2/0", LedgerState.MAPPED_SIGNAL, KnowledgeVerdict.SIGNAL, [
        MintedCandidate("knowledge_doc", JOB, JOB, job, ("src/catalog.py",),
                        bucket="general_dev"),
        MintedCandidate("knowledge_doc", REPORT, REPORT, report, ("src/catalog.py",),
                        bucket="general_dev")])
    decision.protections = [(report, None, "infra_ops")]
    lane = "private" if floors else "local_only"
    assert _commit(board, run, decision, floors) == [
        (REPORT, "general_dev", lane), (JOB, "general_dev", None)]
