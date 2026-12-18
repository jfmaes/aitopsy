"""Golden: measurements whose subject holds a number or a range stay current (synthetic).

"Set tier 2 when idle is 4" and "Use tier 2 when idle is 10" (or "count for 10 to 20
workers") are two measurements: each run goes through plan-run, work claim/submit, run,
verify, sync into a local SQLite knowledge base and replay, in either import order. Both
stay active decisions, search finds both measured values and both are delivered. The same
measurement with another value, and an imperative that assigns with "to", still replace
the earlier statement in the report, search and the delivered documents.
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

MEASUREMENTS = {
    "range": ("Set count for 10 to 20 workers when idle is 4 in src/c.py.",
              "Use count for 10 to 20 workers when idle is 10 in src/c.py."),
    "label": ("Set tier 2 when idle is 4 in src/c.py.",
              "Use tier 2 when idle is 10 in src/c.py."),
    "number_words": ("Set tier two when idle is four in src/c.py.",
                     "Use tier two when idle is ten in src/c.py."),
}
UPDATES = {
    "same_metric": ("Set tier 2 when idle is 4 in src/c.py.",
                    "Set tier 2 when idle is 10 in src/c.py."),
    "assignment": ("Set tier to 2 when idle is 4 in src/c.py.",
                   "Configure tier to 3 when idle is 4 in src/c.py."),
}


def _cli(tmp_path: Path) -> gd.Cli:
    return gd.pull_cli(tmp_path, sink={"kind": "sqlite",
                                       "destination": str(tmp_path / "kb.sqlite"),
                                       "options": {"accept_private": True}})


def _key(tmp_path: Path) -> str:
    workspace = tmp_path / "app"
    workspace.mkdir(exist_ok=True)
    key = project_key_for_path(str(workspace))
    assert key is not None
    return key


def _run(cli: gd.Cli, tmp_path: Path, n: int, text: str) -> dict[str, Any]:
    workspace = tmp_path / "app"
    sid = f"47470000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"version{n}"
    log = home / ".claude" / "projects" / "test" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", text), ("assistant", "Understood.")]
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"u{n}t{i}",
        "timestamp": f"2026-03-{n:02d}T15:0{i}:00Z",
        "message": {"role": role, "content": body}}) + "\n"
        for i, (role, body) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "subjectnumber", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "quote": text, "claim": text,
                        "anchors": ["src/c.py"], "bucket": "general_dev"}],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Tune workers", "outcome": "unknown"}]}]}
    got = cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))
    assert got["accepted"] and not got.get("pruned_count"), got
    run = cli("run", "--plan", plan)
    assert run["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync", "--run", plan)["ok"]
    assert cli("replay", "--verify", "--run", plan)["ok"]
    return run["fold"]["ops"]


def _current(cli: gd.Cli, key: str) -> set[str]:
    return {d["statement"] for d in cli("report", "--full")["projects"][key]["active_decisions"]}


def _answers(cli: gd.Cli, key: str) -> list[str]:
    hits = cli("search", "idle", "--project", key, "--limit", "25")["results"]
    return [h["snippet"] for h in hits if h["source"] == "kb"]


def _bodies(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(b) for (b,) in kb.execute("SELECT body FROM documents")]


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_two_numbered_measurements_stay_current_searchable_and_delivered(
    tmp_path: Path, case: str, order: str,
) -> None:
    first, second = MEASUREMENTS[case]
    if order == "reverse":
        first, second = second, first
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"ADD_DECISION": 1}
    assert _current(cli, key) == {first, second}
    answers = " ".join(_answers(cli, key))
    for text in (first, second):
        measured = text.split(" when ")[1].split(" in ")[0]
        assert measured in answers, (measured, answers)
    bodies = _bodies(tmp_path)
    assert any(first in body for body in bodies)
    assert any(second in body for body in bodies)


@pytest.mark.parametrize("case", sorted(UPDATES))
def test_a_changed_measurement_or_assignment_still_replaces_the_earlier(
    tmp_path: Path, case: str,
) -> None:
    first, second = UPDATES[case]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"SUPERSEDE": 1}
    assert _current(cli, key) == {second}
    bodies = _bodies(tmp_path)
    assert any(second in body for body in bodies)
    assert not any(first in body for body in bodies)
    answers = " ".join(_answers(cli, key))
    assert first not in answers
