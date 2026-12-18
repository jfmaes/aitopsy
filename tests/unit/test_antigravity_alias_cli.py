"""Antigravity trajectory databases next to same-id brain transcripts, through the real CLI.

Every store is generated under the test's temporary directory: a ``brain/<id>`` transcript
(valid, malformed, empty or shorter) and a ``conversations/<id>.db`` trajectory with
schema-less protobuf step payloads. A shared native id is only a *hint*: the database is
skipped only when its visible prose is a proven copy of the transcript; otherwise its
distinct content (a later correction) is recovered, a damaged transcript is accounted on
its own, the role-guessed database rows never become trusted typed instructions, and the
relation stays inspectable (``derived_from`` edge, ``alias`` record, copied-prefix
overlap). Incremental runs keep the result without re-charging unchanged chats.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from pull_session_fixtures import Cli, drain, finish

from aitopsy.pipeline.prompts import parse_data_block

SID = "6f1d2c3b-4a5e-4f60-8a7b-9c0d1e2f3a4b"
ASK = "Trace why the ledger VAT rounding differs in src/ledger/vat.py before the nightly export."
REPLY = "I will compare the rounding mode in src/ledger/vat.py with the nightly export job."
FIX = "Correction: round VAT half-even in src/ledger/vat.py and leave the export job unchanged."
STEP_NOTE = "Internal planner checkpoint: cached tool manifest refreshed for the workspace."


def _pb(text: str) -> bytes:
    raw = text.encode("utf-8")
    assert len(raw) < 128
    return bytes((10, len(raw))) + raw


def _profile(root: Path, transcript: str | list[tuple[str, str]] | None,
             steps: list[tuple[int, str]]) -> Path:
    home = root / "profile"
    workspace = root / "ledger"
    workspace.mkdir(parents=True, exist_ok=True)
    if transcript is not None:
        logs = home / ".gemini" / "antigravity" / "brain" / SID / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        if isinstance(transcript, str):
            body = transcript
        else:
            kinds = {"user": ("USER_INPUT", "text"), "assistant": ("PLANNER_RESPONSE",
                                                                 "content")}
            body = "".join(json.dumps({"step_index": i, "type": kinds[r][0], kinds[r][1]: t,
                                       "cwd": str(workspace)}) + "\n"
                           for i, (r, t) in enumerate(transcript))
        (logs / "transcript.jsonl").write_text(body, encoding="utf-8")
    db_path = home / ".gemini" / "antigravity" / "conversations" / f"{SID}.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE trajectory_meta (trajectory_id TEXT, cascade_id TEXT, "
                   "trajectory_type TEXT, source TEXT)")
        db.execute("CREATE TABLE steps (idx INT, step_type INT, status TEXT, metadata BLOB, "
                   "step_payload BLOB)")
        db.execute("INSERT INTO trajectory_meta VALUES (?, ?, 'cascade', 'cli')", (SID, SID))
        for idx, (step_type, text) in enumerate(steps):
            db.execute("INSERT INTO steps VALUES (?, ?, 'done', X'', ?)",
                       (idx, step_type, _pb(text)))
        db.commit()
    return home


def _append_step(home: Path, step_type: int, text: str) -> None:
    db_path = home / ".gemini" / "antigravity" / "conversations" / f"{SID}.db"
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        idx = db.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        db.execute("INSERT INTO steps VALUES (?, ?, 'done', X'', ?)", (idx, step_type, _pb(text)))
        db.commit()


def _cli(root: Path) -> Cli:
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n',
                      encoding="utf-8")
    return Cli(root / "state", config)


def _visible(cli: Cli, run_id: str) -> list[str]:
    texts: list[str] = []
    while True:
        lease = cli("work", "claim", "--worker", "alias-check", "--run", run_id)["lease"]
        if not lease:
            return texts
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            texts.extend(t["text"] for t in unit["turns"] if t.get("quotable", True))


def _board(cli: Cli) -> sqlite3.Connection:
    path = cli.state_dir / "blackboard.sqlite"
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _antigravity_convs(cli: Cli) -> dict[str, dict[str, Any]]:
    """``brain`` / ``db`` -> conversation row (metadata parsed), by store kind."""
    with contextlib.closing(_board(cli)) as conn:
        rows = conn.execute(
            "SELECT c.conv_id, c.project_key, c.metadata_json, s.kind FROM conversations c "
            "JOIN source_stores s ON s.store_id = c.store_id WHERE s.adapter_id = 'antigravity'"
        ).fetchall()
    return {("brain" if kind == "brain_dir" else "db"): {
        "conv_id": cid, "project": project, "meta": json.loads(meta or "{}")}
        for cid, project, meta, kind in rows}


def _authors(cli: Cli, conv_id: str) -> list[tuple[str, str]]:
    with contextlib.closing(_board(cli)) as conn:
        return [tuple(r) for r in conn.execute(
            "SELECT author_kind, message_kind FROM events WHERE conv_id = ? ORDER BY turn_index",
            (conv_id,))]


def _edges(cli: Cli) -> set[tuple[str, str, str]]:
    with contextlib.closing(_board(cli)) as conn:
        return {tuple(r) for r in conn.execute("SELECT src_id, dst_id, kind FROM edges")}


def test_damaged_transcript_never_hides_the_readable_database(tmp_path: Path) -> None:
    home = _profile(tmp_path, '{"step_index": 0, "type": "USER_INPUT", "text":\n',
                    [(14, ASK), (15, REPLY), (14, FIX)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"PENDING": 1, "UNPARSEABLE": 1}
    visible = _visible(cli, plan["plan_id"])
    assert sum(ASK in t for t in visible) == 1 and any(FIX in t for t in visible)
    convs = _antigravity_convs(cli)
    db, brain = convs["db"], convs["brain"]
    assert brain["meta"].get("unparseable") is True  # the damaged source, counted on its own
    assert db["meta"]["alias"] == {"of": brain["conv_id"], "verified": False,
                                   "relation": "target_unavailable"}
    assert (db["conv_id"], brain["conv_id"], "derived_from") in _edges(cli)


def test_partially_damaged_transcript_keeps_its_readable_rows_and_reports_them(
    tmp_path: Path,
) -> None:
    good = [{"step_index": 0, "type": "USER_INPUT", "text": ASK,
             "cwd": str(tmp_path / "ledger")},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": REPLY,
             "cwd": str(tmp_path / "ledger")}]
    body = json.dumps(good[0]) + "\n" + '{"step_index": 2, "type":\n' + json.dumps(good[1])
    home = _profile(tmp_path, body + "\n", [(14, ASK), (15, REPLY), (14, FIX)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"PENDING": 2}
    damaged = [i for i in plan["ingest"]["issues"] if i.get("code") == "damaged_rows"]
    assert damaged and damaged[0]["rows"] == 1
    assert any(FIX in t for t in _visible(cli, plan["plan_id"]))


def test_empty_transcript_is_not_proof_of_redundancy(tmp_path: Path) -> None:
    home = _profile(tmp_path, "", [(14, ASK), (15, REPLY), (14, FIX)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"].get("PENDING") == 1
    visible = _visible(cli, plan["plan_id"])
    assert any(FIX in t for t in visible) and any(ASK in t for t in visible)


def test_later_correction_held_only_by_the_database_is_recovered(tmp_path: Path) -> None:
    home = _profile(tmp_path, [("user", ASK), ("assistant", REPLY)],
                    [(14, ASK), (15, REPLY), (21, STEP_NOTE), (14, FIX)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"PENDING": 2}
    visible = _visible(cli, plan["plan_id"])
    assert any(FIX in t for t in visible)
    assert not any(STEP_NOTE in t for t in visible)  # auxiliary rows are never quotable
    convs = _antigravity_convs(cli)
    db, brain = convs["db"], convs["brain"]
    assert db["meta"]["alias"] == {"of": brain["conv_id"], "verified": False,
                                   "relation": "extends", "shared_prose_turns": 2}
    assert db["meta"]["lineage"]["of"] == brain["conv_id"]  # copied prefix is not support
    assert db["meta"]["lineage"]["shared_turns"] == 2
    assert {(db["conv_id"], brain["conv_id"], "derived_from"),
            (db["conv_id"], brain["conv_id"], "fork")} <= _edges(cli)
    assert db["project"] != brain["project"]  # never re-homed into the transcript's workspace
    assert db["project"].startswith("__unknown__")
    authors = _authors(cli, db["conv_id"])
    assert ("human_typed", "text") not in authors  # schema-less role guesses stay untrusted
    assert authors.count(("human_pasted", "text")) == 2
    assert ("system", "meta") in authors
    assert ("human_typed", "text") in _authors(cli, brain["conv_id"])  # transcript keeps its own


def test_verified_identical_database_copy_is_skipped(tmp_path: Path) -> None:
    home = _profile(tmp_path, [("user", ASK), ("assistant", REPLY)], [(14, ASK), (15, REPLY)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"EXCLUDED_DUPLICATE_LINEAGE": 1,
                                                    "PENDING": 1}
    assert sum(ASK in t for t in _visible(cli, plan["plan_id"])) == 1
    db = _antigravity_convs(cli)["db"]
    assert db["meta"]["duplicate"]["reason"] == "verified alias copy"
    assert db["meta"]["alias"]["verified"] is True


def test_stale_database_prefix_is_skipped_but_a_diverging_one_is_kept(tmp_path: Path) -> None:
    home = _profile(tmp_path / "a", [("user", ASK), ("assistant", REPLY), ("user", FIX)],
                    [(14, ASK), (15, REPLY)])
    cli = _cli(tmp_path / "a")
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"EXCLUDED_DUPLICATE_PREFIX": 1,
                                                    "PENDING": 1}
    home = _profile(tmp_path / "b", [("user", ASK), ("assistant", REPLY)],
                    [(14, ASK), (15, REPLY.replace("nightly", "weekly"))])
    cli = _cli(tmp_path / "b")
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["segment_states"] == {"PENDING": 2}
    db = _antigravity_convs(cli)["db"]
    assert db["meta"]["alias"]["relation"] == "diverges"


def _incremental(cli: Cli, work: Path) -> dict[str, Any]:
    first = out = cli("run", "--incremental")
    for _ in range(5):
        if out["status"] != "AWAITING_WORKERS":
            keep = ("bootstrap", "frozen_chats", "proven_unchanged")
            return {**out, **{k: first[k] for k in keep if k in first}}
        drain(cli, out["run_id"], work)
        out = cli("run", "--incremental")
    raise AssertionError("incremental run never completed")


def test_alias_results_survive_incremental_runs_without_recharging(tmp_path: Path) -> None:
    home = _profile(tmp_path, [("user", ASK), ("assistant", REPLY)],
                    [(14, ASK), (15, REPLY), (14, FIX)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert finish(cli, plan["plan_id"], tmp_path / "w1")["status"] == "COMPLETED"
    boot = _incremental(cli, tmp_path / "w2")
    assert boot["bootstrap"] is True and boot["frozen_chats"] == 0  # nothing re-charged
    assert boot["proven_unchanged"] == 2
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"
    _append_step(home, 14, "Also log the VAT rounding mode at startup in src/ledger/vat.py.")
    grown = _incremental(cli, tmp_path / "w3")
    assert grown["frozen_chats"] == 1  # only the database chat is re-planned
    db = _antigravity_convs(cli)["db"]
    assert db["meta"]["alias"]["relation"] == "extends" and db["meta"]["lineage"]


def test_identical_copy_stays_excluded_across_incremental_runs(tmp_path: Path) -> None:
    home = _profile(tmp_path, [("user", ASK), ("assistant", REPLY)], [(14, ASK), (15, REPLY)])
    cli = _cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    assert finish(cli, plan["plan_id"], tmp_path / "w1")["status"] == "COMPLETED"
    boot = _incremental(cli, tmp_path / "w2")
    assert boot["frozen_chats"] == 0 and boot["proven_unchanged"] == 2
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"
    db = _antigravity_convs(cli)["db"]
    assert db["meta"]["duplicate"]["state"] == "EXCLUDED_DUPLICATE_LINEAGE"
