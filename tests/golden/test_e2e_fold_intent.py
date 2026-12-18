"""Golden: a requested, intended or refused action and its delivery both stay current.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit with
Map acceptance, run, verify, sync, replay) into a local SQLite knowledge base. Each
statement is typed verbatim in its own run. "We asked the courier to redeliver the parcel"
and "The courier redelivered the parcel" report a request and a delivery: whichever comes
first, and when the older one is imported later, both are current, search lists both and
both citations reopen verified. A replacement cue that is the framed verb itself ("intended
to replace" / "replaced") supersedes nothing. A changed value, a real replacement and a
changed modality still replace the earlier statement, and a repeated request stays one.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline import parse_data_block

ANCHOR = "src/work.py"
# (framed action, the same action reported done)
PAIRS = {
    "quantity": ("The auditor planned to sign 6 forms in src/work.py.",
                 "The auditor signed 4 forms in src/work.py."),
    "due_date": ("We asked the courier to return the order by Friday in src/work.py.",
                 "The courier returned the order on Friday in src/work.py."),
    "asked": ("We asked the courier to redeliver the parcel in src/work.py.",
              "The courier redelivered the parcel in src/work.py."),
    "intended_replace": ("The team intended to replace the damaged primary office monitor in "
                         "src/work.py.",
                         "The team replaced the damaged primary office monitor in "
                         "src/work.py."),
    "promised": ("The landlord promised to repaint the north stairwell in src/work.py.",
                 "The landlord repainted the north stairwell in src/work.py."),
}
# (earlier, later, fold ops of the later run); the later statement is the only current one
CONTROLS = {
    "revised_plan": ("The auditor planned to sign 6 forms in src/work.py.",
                     "The auditor planned to sign 4 forms in src/work.py.", {"SUPERSEDE": 1}),
    "value_edit": ("Set the delay to 4 seconds in src/work.py.",
                   "Set the delay to 10 seconds in src/work.py.", {"SUPERSEDE": 1}),
    "correction": ("Use the old driver in src/work.py.",
                   "Replace the old driver in src/work.py with the vendor driver.",
                   {"SUPERSEDE": 1}),
    "modality": ("The site operator should review the draft in src/work.py.",
                 "The site operator must review the draft in src/work.py.", {"SUPERSEDE": 1}),
    "duplicate": (PAIRS["asked"][0], PAIRS["asked"][0], {"NOOP": 1}),
}


def _cli(tmp_path: Path) -> gd.Cli:
    return gd.pull_cli(tmp_path, sink={"kind": "sqlite",
                                       "destination": str(tmp_path / "kb.sqlite"),
                                       "options": {"accept_private": True}})


def _key(tmp_path: Path) -> str:
    workspace = tmp_path / "alpha"
    workspace.mkdir(exist_ok=True)
    key = project_key_for_path(str(workspace))
    assert key is not None
    return key


def _run(cli: gd.Cli, tmp_path: Path, n: int, day: int, text: str) -> dict[str, Any]:
    """One session typed on ``day`` and one honest Map submission citing it verbatim."""
    workspace = tmp_path / "alpha"
    sid = f"51510000-2000-4000-8000-{n:012d}"
    home = tmp_path / f"intent{n}"
    log = home / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", text), ("assistant", "Noted.")]
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"i{n}t{i}",
        "timestamp": f"2026-06-{day:02d}T10:0{i}:00Z",
        "message": {"role": role, "content": body}}) + "\n"
        for i, (role, body) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "intent", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": text, "quote": text,
                        "anchors": [ANCHOR], "bucket": "general_dev"}],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Record office errands", "outcome": "unknown"}]}]}
    submitted = cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))
    assert submitted["accepted"] and not submitted["pruned_count"], submitted
    run = cli("run", "--plan", plan)
    assert run["status"] == "COMPLETED", run
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync", "--run", plan)["ok"]
    assert cli("replay", "--verify", "--run", plan)["ok"]
    return run["fold"]["ops"]


def _current(cli: gd.Cli, key: str) -> set[str]:
    return {d["statement"] for d in cli("report", "--full")["projects"][key]["active_decisions"]}


def _documents(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(body) for (body,) in kb.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]


def _reopened(cli: gd.Cli, key: str) -> set[str]:
    hits = [h for h in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if h["kind"] == "knowledge_doc"]
    shown = set()
    for hit in hits:
        for ref in hit["citations"]:
            got = cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
            assert got["verified"], got
            shown.add(got["text"])
    return shown


ORDERS = {"chronological": (1, 2), "reverse": (1, 2), "backfill": (2, 1)}


@pytest.mark.parametrize("order", sorted(ORDERS))
@pytest.mark.parametrize("case", sorted(PAIRS))
def test_a_framed_action_and_its_delivery_both_stay_current(
    tmp_path: Path, case: str, order: str,
) -> None:
    framed, done = PAIRS[case]
    first, second = (done, framed) if order == "reverse" else (framed, done)
    day_one, day_two = ORDERS[order]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, day_one, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, day_two, second) == {"ADD_DECISION": 1}, (case, order)
    assert _current(cli, key) == {framed, done}
    bodies = _documents(tmp_path)
    assert len(bodies) == 2
    for text in (framed, done):
        assert sum(text in body for body in bodies) == 1, text
    assert _reopened(cli, key) == {framed, done}


@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_value_edits_corrections_modality_and_duplicates_keep_their_fold(
    tmp_path: Path, case: str,
) -> None:
    earlier, later, ops = CONTROLS[case]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, 1, earlier) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, 2, later) == ops
    assert _current(cli, key) == {later}
    assert len(_documents(tmp_path)) == 1
    assert _reopened(cli, key) >= {later}
