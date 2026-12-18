"""Counted, text-free omissions for mixed Map submissions (board migration 012).

Synthetic sessions and fixture workers only. A unit that keeps at least one valid
candidate commits it and records every pruned sibling as codes and ids; a unit with no
valid candidate, a malformed candidate or a structural failure keeps the retry contract.
Receipts commit atomically with the ledger, repeat submissions add nothing, and the
counts are reproducible across boards. Older boards without the tables read as
unavailable, never migrated by a reader.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.pipeline import map_receipts
from aitopsy.pipeline.prompts import parse_data_block

FACT = "Keep the colour tokens in src/palette.py next to the weekly report generator."
SETTING = "Set the export batch size in src/export.py to 250 rows for the nightly job."
ROLE = "I co-founded Northpine."
DENIAL = "I never co-founded Northpine."
FAKE = "the exporter was rewritten from scratch to stream rows lazily"


def _ag_session(home: Path, repo: Path, sid: str, records: list[dict[str, Any]]) -> None:
    logs = home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = [dict(step_index=k, cwd=str(repo), ts=f"2026-03-01T10:0{k}:00Z", **r)
            for k, r in enumerate(records)]
    for name in ("transcript.jsonl", "transcript_full.jsonl"):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _setup(tmp_path: Path, *, lane: str = "local_only") -> tuple[Cli, dict[str, Any]]:
    config = tmp_path / "config.toml"
    config.write_text(f'[inference]\nmode = "work_pull"\nworker_lane = "{lane}"\n',
                      encoding="utf-8")
    repo = tmp_path / "design"
    repo.mkdir(exist_ok=True)
    home = tmp_path / "home"
    _ag_session(home, repo, "30101010-7777-4888-8456-121212121212", [
        dict(type="USER_INPUT", text=FACT),
        dict(type="PLANNER_RESPONSE", text=ROLE),
        dict(type="USER_INPUT", text=DENIAL),
        dict(type="USER_INPUT", text=SETTING),
    ])
    cli = Cli(tmp_path / "state", config)
    return cli, cli("plan-run", "--root", str(home))


def _answer(lease: dict[str, Any], quotes: list[str], *, receipt_ok: bool = True,
            kinds: dict[str, str] | None = None) -> dict[str, Any]:
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    t = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == t)
    cands = []
    for q in quotes:
        row = next((r for r in unit["turns"] if q in r.get("text", "")), None)
        cand = {"kind": (kinds or {}).get(q, "knowledge_doc"), "claim": q, "quote": q,
                "anchors": [w.rstrip(".") for w in q.split() if "/" in w],
                "bucket": "general_dev"}
        if row is not None:
            cand["quote_turn"] = row["turn"]
        cands.append(cand)
    words = " ".join(first.split()[:8]) if receipt_ok else "nothing to see here at all ok"
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": words},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review palette", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def _submit(cli: Cli, tmp_path: Path, lease: dict[str, Any], body: dict[str, Any],
            name: str = "sub.json") -> tuple[int, dict[str, Any]]:
    path = tmp_path / name
    path.write_text(json.dumps(body), encoding="utf-8")
    return cli.raw("work", "submit", lease["lease_id"], str(path))


def _rows(tmp_path: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        return list(db.execute(sql))


def _claim(cli: Cli, run_id: str) -> dict[str, Any]:
    lease = cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
    assert lease
    return lease


def test_pull_mixed_unit_keeps_valid_claims_and_counts_the_pruned_ones(tmp_path) -> None:
    cli, plan = _setup(tmp_path)
    lease = _claim(cli, plan["plan_id"])
    body = _answer(lease, [FACT, ROLE, FAKE, SETTING])
    code, reply = _submit(cli, tmp_path, lease, body)
    assert code == 0, reply
    data = reply["data"]
    assert data["accepted"] and data["candidates"] == 2 and data["pruned_count"] == 2
    assert {(p["candidate_index"], p["check"], p["reason"]) for p in data["pruned"]} == {
        (1, "C3_quote", "quote.not_found"), (2, "C3_quote", "quote.not_found")}
    claims = [c for (c,) in _rows(tmp_path, "SELECT claim FROM candidates ORDER BY claim")]
    assert claims == sorted([FACT, SETTING])
    omissions = _rows(tmp_path, "SELECT candidate_index, check_code, reason, kind, quote_turn, "
                                "evidence_ref FROM map_candidate_omissions ORDER BY 1")
    assert omissions == [(1, "C3_quote", "quote.not_found", "knowledge_doc", None, None),
                         (2, "C3_quote", "quote.not_found", "knowledge_doc", None, None)]
    (receipt,) = _rows(tmp_path, "SELECT outcome, reader, submitted, accepted, pruned, "
                                 "withheld_turns FROM map_unit_receipts")
    assert receipt == ("COMMITTED", "ordinary", 4, 2, 2, 2)
    turns = _rows(tmp_path, "SELECT turn_index, reason FROM map_turn_omissions ORDER BY 1")
    assert turns == [(1, "profile_withheld"), (2, "profile_withheld")]
    with closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        dump = "\n".join(str(cell) for table in map_receipts.RECEIPT_TABLES
                         for row in db.execute(f"SELECT * FROM {table}") for cell in row)
        summary = map_receipts.omission_summary(db, plan["plan_id"])
        deferred = map_receipts.deferred_profile_turns(db, run_id=plan["plan_id"])
    for text in (FACT, SETTING, ROLE, DENIAL, FAKE, "Northpine", "palette", "export"):
        assert text not in dump  # codes and ids only, never claim or transcript text
    assert summary["candidates"] == {"submitted": 4, "accepted": 2, "pruned": 2}
    assert summary["pruned_by_reason"] == {"quote.not_found": 2}
    assert summary["turns"]["profile_withheld"]["turns"] == 2
    assert len(deferred) == 2 and all(isinstance(t, int) for _c, t in deferred)


def test_private_pull_reader_prunes_the_unsupported_profile_with_a_reason(tmp_path) -> None:
    cli, plan = _setup(tmp_path, lane="private")
    lease = _claim(cli, plan["plan_id"])
    body = _answer(lease, [FACT, DENIAL, ROLE], kinds={DENIAL: "preference", ROLE: "preference"})
    code, reply = _submit(cli, tmp_path, lease, body)
    assert code == 0, reply
    assert reply["data"]["pruned"] == [{"unit": reply["data"]["pruned"][0]["unit"],
                                        "candidate_index": 2, "check": "C10_grounding",
                                        "reason": "profile.self_report"}]
    rows = _rows(tmp_path, "SELECT claim, recommended_lane FROM candidates ORDER BY claim")
    assert rows == sorted([(FACT, None), (DENIAL, "private")], key=lambda r: r[0])
    (ref,) = _rows(tmp_path, "SELECT evidence_ref FROM map_candidate_omissions")
    assert ref == (None,)  # a disputed profile statement gets no pointer in telemetry
    (receipt,) = _rows(tmp_path, "SELECT reader, withheld_turns FROM map_unit_receipts")
    assert receipt == ("private", 0)


def test_invalid_only_malformed_and_structural_failures_keep_the_retry_contract(
    tmp_path,
) -> None:
    cli, plan = _setup(tmp_path)
    run_id = plan["plan_id"]
    lease = _claim(cli, run_id)
    code, reply = _submit(cli, tmp_path, lease, _answer(lease, [FAKE, ROLE]), "only-bad.json")
    assert code == 4 and reply["error"]["details"]["released_to"] == "RETRY_PENDING"
    lease = _claim(cli, run_id)
    malformed = _answer(lease, [FACT])
    malformed["dispositions"][0]["candidates"].append({"kind": 7, "claim": None})
    code, reply = _submit(cli, tmp_path, lease, malformed, "malformed.json")
    assert code == 4 and "C0_schema" in {v["check"] for v in reply["error"]["details"]
                                         ["violations"]}
    lease = _claim(cli, run_id)
    code, reply = _submit(cli, tmp_path, lease, _answer(lease, [FACT], receipt_ok=False),
                          "tail.json")
    assert code == 4 and reply["error"]["details"]["released_to"] == "QUARANTINED"
    assert _rows(tmp_path, "SELECT COUNT(*) FROM candidates") == [(0,)]
    assert _rows(tmp_path, "SELECT COUNT(*) FROM map_candidate_omissions") == [(0,)]
    receipts = _rows(tmp_path, "SELECT attempt, outcome, ledger_state, checks FROM "
                               "map_unit_receipts ORDER BY attempt")
    assert [r[:3] for r in receipts] == [(1, "RETRY", "RETRY_PENDING"),
                                         (2, "RETRY", "RETRY_PENDING"),
                                         (3, "QUARANTINED", "QUARANTINED")]
    assert "C3_quote" in receipts[0][3] and "C0_schema" in receipts[1][3]
    assert "C2_tail_receipt" in receipts[2][3]


def test_commit_and_receipts_roll_back_together(tmp_path, monkeypatch) -> None:
    cli, plan = _setup(tmp_path)
    lease = _claim(cli, plan["plan_id"])
    body = _answer(lease, [FACT, FAKE])

    def boom(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise RuntimeError("injected failure after candidates were written")

    monkeypatch.setattr(map_receipts, "record_committed", boom)
    code, _reply = _submit(cli, tmp_path, lease, body)
    assert code != 0
    assert _rows(tmp_path, "SELECT COUNT(*) FROM candidates") == [(0,)]
    assert _rows(tmp_path, "SELECT COUNT(*) FROM map_unit_receipts") == [(0,)]
    assert _rows(tmp_path, "SELECT state FROM work_packs") == [("LEASED",)]
    monkeypatch.undo()
    code, reply = _submit(cli, tmp_path, lease, body)
    assert code == 0 and reply["data"]["pruned_count"] == 1
    again = _submit(cli, tmp_path, lease, body, "again.json")
    assert again[0] == 0 and again[1]["data"]["duplicate"] is True
    assert _rows(tmp_path, "SELECT COUNT(*) FROM map_candidate_omissions") == [(1,)]
    assert _rows(tmp_path, "SELECT COUNT(*) FROM map_unit_receipts") == [(1,)]


def _counts(tmp_path: Path) -> dict[str, Any]:
    cli, plan = _setup(tmp_path)
    lease = _claim(cli, plan["plan_id"])
    assert _submit(cli, tmp_path, lease, _answer(lease, [FACT, FAKE, SETTING, ROLE]))[0] == 0
    with closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        summary = map_receipts.omission_summary(db, plan["plan_id"])
        rows = [r[5:11] for r in db.execute(
            "SELECT * FROM map_candidate_omissions ORDER BY candidate_index")]
    summary.pop("run_id")
    return {"summary": summary, "rows": rows}


def test_counts_are_reproducible_across_independent_boards(tmp_path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _counts(tmp_path / "a") == _counts(tmp_path / "b")


def test_readers_never_migrate_a_board_planned_before_012(tmp_path) -> None:
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    migrate(conn, [m for m in load_migrations() if m.version <= 11])
    conn.commit()
    before = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
    assert not map_receipts.has_receipts(conn)
    assert map_receipts.omission_summary(conn, "r") == {"run_id": "r", "available": False}
    assert map_receipts.unit_omissions(conn, "r", "c", 0) == {"available": False}
    assert map_receipts.deferred_profile_turns(conn) == []
    assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == before
    assert migrate(conn) == [12, 13, 14, 15, 16, 17]
    assert conn.execute("SELECT COUNT(*) FROM evidence_restrictions").fetchone()[0] == 0
    assert map_receipts.has_receipts(conn)
    conn.close()


@pytest.mark.parametrize("version", [9, 11])
def test_012_is_additive_on_earlier_boards(tmp_path, version) -> None:
    conn = sqlite3.connect(tmp_path / f"v{version}.sqlite")
    migrate(conn, [m for m in load_migrations() if m.version <= version])
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    migrate(conn)
    after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert after - tables >= set(map_receipts.RECEIPT_TABLES) and tables <= after
    conn.close()
