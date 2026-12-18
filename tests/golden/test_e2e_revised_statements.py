"""Corrections that keep every word but change its role reach the knowledge base.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit with
Map acceptance, run, verify, replay, sync) into a local SQLite knowledge base, once in
chronological order and once with the older statement imported later (backfill). Both
statements of a pair are verbatim and supported in their own turn. A reversed direction,
exchanged assignment values or roles, negation moved between scopes, a changed rate unit
or version qualifier leaves exactly the newer statement current in both orders; a true
paraphrase stays one document; parallel instructions about other settings, cases or
scripts, and an unrelated fact, stay current beside them.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.pipeline import parse_data_block

CHANGED = {
    "direction": ("Write the invoice summaries from source.csv to staged.csv with src/cache.py "
                  "before sorting.",
                  "Write the invoice summaries from staged.csv to source.csv with src/cache.py "
                  "before sorting."),
    "assignment": ("In src/cache.py set format=json for export and format=csv for the import "
                   "step.",
                   "In src/cache.py set format=csv for export and format=json for the import "
                   "step."),
    "scope": ("In src/cache.py enable verbose logging in tests but disable verbose logging in "
              "production.",
              "In src/cache.py disable verbose logging in tests but enable verbose logging in "
              "production."),
    "roles": ("In src/cache.py read ledger.csv as input and write report.csv as output each "
              "night.",
              "In src/cache.py read report.csv as input and write ledger.csv as output each "
              "night."),
    "rate": ("Limit invoice generation in src/cache.py to 30 tasks per hour for this service.",
             "Limit invoice generation in src/cache.py to 30 tasks per minute for this service."),
    "qualifier": ("Use Python 3.13 or newer with src/cache.py for the local reporting jobs.",
                  "Use Python 3.13 or older with src/cache.py for the local reporting jobs."),
}
PARAPHRASE = ("Copy the nightly ledger dump in src/cache.py from staging to the archive "
              "bucket.",
              "Copy the nightly ledger dump in src/cache.py to the archive bucket from "
              "staging.")
DISTINCT = {
    "setting": ("In src/cache.py set input_format=json for the customer import step today.",
                "In src/cache.py set output_format=json for the customer import step today."),
    "case": ("Cache the imported records in src/Cache.py until the next session starts.",
             "Cache the imported records in src/cache.py until the next session starts."),
    "script": ("Keep the 請求書 columns in src/cache.py after verifying the daily import "
               "totals.",
               "Keep the 注文確認 columns in src/cache.py after verifying the daily import "
               "totals."),
}
UNRELATED = "Rotate the audit journals in src/cache.py after every successful nightly export."


def _session(root: Path, folder: str, day: int, text: str) -> Path:
    workspace = root / "alpha"
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{day:012d}"
    log = root / folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    turns = [("user", text), ("assistant", f"I will check the configuration for step {day}.")]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"case-{day}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": body},
        "timestamp": f"2026-03-{day:02d}T12:0{i}:00Z"}) + "\n"
        for i, (role, body) in enumerate(turns)), encoding="utf-8")
    return root / folder


def _feed(cli: gd.Cli, root: Path, day: int, texts: list[str]) -> dict[str, Any]:
    """One run: an honest worker cites each statement verbatim from the user's turn."""
    folder = f"feed{day}"
    for offset, text in enumerate(texts):
        _session(root, folder, day + offset * 10, text)
    plan = cli("plan-run", "--root", str(root / folder))
    while True:
        lease = cli("work", "claim", "--worker", "revised", "--run", plan["plan_id"])["lease"]
        if not lease:
            break
        disps = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            said = next(t["text"] for t in unit["turns"] if t["text"] in texts)
            tail = next(t["text"] for t in unit["turns"]
                        if t["turn"] == unit["tail_challenge"]["turn"])
            disps.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": unit["tail_challenge"]["turn"],
                                 "first_words": " ".join(tail.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "Review configuration", "outcome": "unknown"}],
                "candidates": [{"kind": "knowledge_doc", "claim": said, "quote": said,
                                "anchors": ["src/cache.py"], "bucket": "general_dev"}],
            })
        sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": disps}
        got = cli("work", "submit", lease["lease_id"], cli.write_json(f"{lease['pack_id']}.json",
                                                                       sub))
        assert got["accepted"], got  # Map acceptance: every statement is supported
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED"
    assert cli("verify", "--run", plan["plan_id"], "--level", "all")["ok"]
    assert cli("replay", "--verify")["ok"]
    assert cli("sync")["ok"]
    return run["fold"]["ops"]


def _documents(root: Path) -> list[str]:
    path = root / "kb.sqlite"
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return [str(b) for (b,) in kb.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc' ORDER BY body")]


def _history(tmp_path: Path, steps: list[tuple[int, list[str]]]) -> tuple[list[str], list[Any]]:
    cli = gd.pull_cli(tmp_path, sink={"kind": "sqlite", "destination": str(tmp_path / "kb.sqlite"),
                                      "options": {"accept_private": True}})
    ops = [_feed(cli, tmp_path, day, texts) for day, texts in steps]
    return _documents(tmp_path), ops


def _holding(docs: list[str], *texts: str) -> list[list[int]]:
    return [[i for i, text in enumerate(texts) if text in body] for body in docs]


@pytest.mark.parametrize("order", ["chronological", "backfill"])
@pytest.mark.parametrize("case", sorted(CHANGED))
def test_the_newer_of_two_incompatible_statements_is_the_only_current_one(
    tmp_path: Path, case: str, order: str,
) -> None:
    old, new = CHANGED[case]
    steps = [(1, [old]), (2, [new])] if order == "chronological" else [(2, [new]), (1, [old])]
    docs, ops = _history(tmp_path, steps)
    assert _holding(docs, old, new) == [[1]], (case, order, ops)
    assert ops[1] == ({"SUPERSEDE": 1} if order == "chronological" else {"NOOP": 1})


def test_an_unrelated_fact_survives_a_reversal_in_the_same_run(tmp_path: Path) -> None:
    old, new = CHANGED["direction"]
    docs, ops = _history(tmp_path, [(1, [old, UNRELATED]), (2, [new])])
    assert ops == [{"ADD_DECISION": 2}, {"SUPERSEDE": 1}]
    assert sorted(_holding(docs, old, new, UNRELATED)) == [[1], [2]]


@pytest.mark.parametrize("order", ["chronological", "backfill"])
def test_a_true_paraphrase_stays_one_document(tmp_path: Path, order: str) -> None:
    first, second = PARAPHRASE if order == "chronological" else PARAPHRASE[::-1]
    docs, ops = _history(tmp_path, [(1, [first]), (2, [second])])
    assert ops[1] == {"NOOP": 1}
    assert len(docs) == 1 and first in docs[0]


@pytest.mark.parametrize("case", sorted(DISTINCT))
def test_parallel_statements_about_other_settings_cases_or_scripts_both_stay(
    tmp_path: Path, case: str,
) -> None:
    one, two = DISTINCT[case]
    docs, ops = _history(tmp_path, [(1, [one]), (2, [two])])
    assert ops[1] == {"ADD_DECISION": 1}
    assert sorted(_holding(docs, one, two)) == [[0], [1]]
