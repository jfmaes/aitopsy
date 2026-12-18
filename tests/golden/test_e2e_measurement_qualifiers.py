"""Golden: qualified measurements stay current through the CLI (synthetic, plan 42).

Run 1 records a measurement such as "Set count at 09:00 when idle is at most 4"; run 2
records "Use count ... is at most 10", another measurement sharing every word but its
head word and value. The value carries a comparison or an adverb, or the subject carries
a time range or a number before the head noun. Each run goes through plan-run, work
claim/submit, run, verify, sync into a local SQLite knowledge base and replay. Both stay
active decisions, search finds both, both are delivered and both citations reopen to the
original wording. A corrected reading of the same measurement and an imperative that
assigns a value before a condition still replace the earlier value.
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
    "comparison": ("Set count at 09:00 when idle is at most 4 in src/c.py.",
                   "Use count at 09:00 when idle is at most 10 in src/c.py."),
    "symbol": ("Set count at 09:00 when idle is >= 4 in src/c.py.",
               "Use count at 09:00 when idle is >= 10 in src/c.py."),
    "adverb": ("Set count at 09:00 when idle is still 4 in src/c.py.",
               "Use count at 09:00 when idle is still 10 in src/c.py."),
    "range": ("Set count from 09:00 to 10:00 when idle is 4 in src/c.py.",
              "Use count from 09:00 to 10:00 when idle is 10 in src/c.py."),
    "label": ("Set shard 3 count when idle is 4 in src/c.py.",
              "Use shard 3 count when idle is 10 in src/c.py."),
}
REPLACEMENTS = {
    "corrected": ("Set count from 09:00 to 10:00 when idle is at most 4 in src/c.py.",
                  "Set count from 09:00 to 10:00 when idle is at most 10 in src/c.py."),
    "imperative": ("Set max_workers for shard 3 to 4 if load is at least 80% in src/c.py.",
                   "Configure max_workers for shard 3 to 8 if load is at least 80% in "
                   "src/c.py."),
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
    sid = f"42420000-1000-4000-8000-{n:012d}"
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
    lease = cli("work", "claim", "--worker", "qualifiers", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "quote": text, "claim": text,
                        "anchors": ["src/c.py"], "bucket": "general_dev"}],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Tune counts", "outcome": "unknown"}]}]}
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


def _hits(cli: gd.Cli, key: str) -> list[dict[str, Any]]:
    hits = cli("search", "--browse", "--project", key, "--limit", "25")["results"]
    return [h for h in hits if h["kind"] == "knowledge_doc"]


def _reopened(cli: gd.Cli, key: str, hits: list[dict[str, Any]]) -> set[str]:
    texts = set()
    for hit in hits:
        for ref in hit["citations"]:
            shown = cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
            assert shown["verified"], shown
            texts.add(shown["text"])
    return texts


def _bodies(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(b) for (b,) in kb.execute("SELECT body FROM documents")]


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_two_qualified_measurements_stay_current_searchable_and_delivered(
    tmp_path: Path, case: str,
) -> None:
    first, second = MEASUREMENTS[case]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"ADD_DECISION": 1}
    assert _current(cli, key) == {first, second}
    hits = _hits(cli, key)
    assert len(hits) == 2, hits
    assert _reopened(cli, key, hits) == {first, second}
    bodies = _bodies(tmp_path)
    assert sum(first in body for body in bodies) == 1
    assert sum(second in body for body in bodies) == 1


@pytest.mark.parametrize("case", sorted(REPLACEMENTS))
def test_a_corrected_reading_or_an_assignment_still_replaces_the_earlier_value(
    tmp_path: Path, case: str,
) -> None:
    first, second = REPLACEMENTS[case]
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    assert _run(cli, tmp_path, 1, first) == {"ADD_DECISION": 1}
    assert _run(cli, tmp_path, 2, second) == {"SUPERSEDE": 1}
    assert _current(cli, key) == {second}
    hits = _hits(cli, key)
    assert len(hits) == 1, hits
    assert _reopened(cli, key, hits) == {second}
    bodies = _bodies(tmp_path)
    assert any(second in body for body in bodies)
    assert not any(first in body for body in bodies)
