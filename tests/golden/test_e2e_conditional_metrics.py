"""Golden: two labelled measurements with a condition stay current through the CLI (synthetic).

Run 1 records "Set count for shard 3 when idle is 4"; run 2 records "Use count for shard 3
when idle is 10", another measurement sharing every word but its head word and value. Each
run goes through plan-run, work claim/submit, run, verify, sync into a local SQLite
knowledge base and replay. Both stay active decisions, search finds both values and both
are delivered. An imperative that assigns a value before a condition ("Configure
max_workers ... to 4 when batching is active" / "Set ... to 8") still replaces the earlier
value in the report, search and the delivered documents.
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
    "identifier": ("Set count for shard 3 when idle is 4 in src/shard.py.",
                   "Use count for shard 3 when idle is 10 in src/shard.py."),
    "condition_copula": ("Keep limit for shard 2 when batching is active is 4 in src/shard.py.",
                         "Set limit for shard 2 when batching is active is 10 in "
                         "src/shard.py."),
}
UPDATE = ("Configure max_workers in src/shard.py to 4 when batching is active.",
          "Set max_workers in src/shard.py to 8 when batching is active.")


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
    sid = f"39390000-1000-4000-8000-{n:012d}"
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
    lease = cli("work", "claim", "--worker", "conditional", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "quote": text, "claim": text,
                        "anchors": ["src/shard.py"], "bucket": "general_dev"}],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Tune shards", "outcome": "unknown"}]}]}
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
    hits = cli("search", "shard", "--project", key, "--limit", "25")["results"]
    return [h["snippet"] for h in hits if h["source"] == "kb"]


def _bodies(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(b) for (b,) in kb.execute("SELECT body FROM documents")]


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_two_conditional_measurements_stay_current_searchable_and_delivered(
    tmp_path: Path, case: str,
) -> None:
    first, second = MEASUREMENTS[case]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"ADD_DECISION": 1}
    assert _current(cli, key) == {first, second}
    answers = _answers(cli, key)
    assert any("is 4" in s for s in answers), answers
    assert any("is 10" in s for s in answers), answers
    bodies = _bodies(tmp_path)
    assert any(first in body for body in bodies)
    assert any(second in body for body in bodies)


def test_a_conditional_assignment_still_replaces_the_earlier_value(tmp_path: Path) -> None:
    first, second = UPDATE
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"SUPERSEDE": 1}
    assert _current(cli, key) == {second}
    answers = _answers(cli, key)
    assert any("to 8" in s for s in answers), answers
    assert not any("to 4" in s for s in answers), answers
    bodies = _bodies(tmp_path)
    assert any(second in body for body in bodies)
    assert not any(first in body for body in bodies)
