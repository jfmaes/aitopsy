"""Golden: a named deadline keeps its order from a typed note to search (synthetic, real CLI).

Run 1 records typed office deadlines: a named day closing the sentence, a clock time opening
it, a calendar boundary, a start after a day and a point in time. A worker submits each one
verbatim and a copy that keeps the citation but trades the order ("by" and "after", "on" and
"by"). Map validation keeps the verbatim facts and prunes every copy as
``support.direction``; the knowledge base holds the facts only, search lists them and every
citation reopens. Run 2 types the first deadline again: another order replaces the earlier
statement instead of being merged with it, and the same deadline with the phrase moved to
the front consolidates with it.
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

DAY = "Send the weekly activity report from src/sales.py by Friday."
CLOCK = "By 16:00 UTC, upload the payroll file from src/payroll.py."
EDGE = "Reconcile the petty cash in src/cash.py by the end of the month."
START = "The office sends the export in src/export.py after Friday."
POINT = "Return the signed lease from src/lease.py on Monday."
# fact -> (anchor, cited words, replacement)
FACTS = {
    DAY: ("src/sales.py", "by Friday", "after Friday"),
    CLOCK: ("src/payroll.py", "By 16:00", "After 16:00"),
    EDGE: ("src/cash.py", "by the end", "after the end"),
    START: ("src/export.py", "after Friday", "by Friday"),
    POINT: ("src/lease.py", "on Monday", "by Monday"),
}
ON_FRIDAY = DAY.replace("by Friday", "on Friday")
FRONTED = "By Friday, send the weekly activity report from src/sales.py."


def _altered(fact: str) -> str:
    _anchor, old, new = FACTS[fact]
    assert fact.count(old) == 1
    return fact.replace(old, new)


def _cli(tmp_path: Path) -> gd.Cli:
    return gd.pull_cli(tmp_path, sink={"kind": "sqlite",
                                       "destination": str(tmp_path / "kb.sqlite"),
                                       "options": {"accept_private": True}})


def _project(tmp_path: Path) -> tuple[Path, str]:
    workspace = tmp_path / "office"
    workspace.mkdir(exist_ok=True)
    key = project_key_for_path(str(workspace))
    assert key is not None
    return workspace, key


def _run(cli: gd.Cli, tmp_path: Path, n: int, turns: list[tuple[str, str]],
         candidates: list[tuple[str, str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """One synthetic session and one Map submission of ``(claim, quote, anchor)``."""
    workspace, _key = _project(tmp_path)
    sid = f"42420000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"deadlines{n}"
    log = home / ".claude" / "projects" / "office" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"d{n}t{i}",
        "timestamp": f"2026-05-{n:02d}T09:{i:02d}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "named-deadlines", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}
                       for claim, quote, anchor in candidates],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Hand over office deadlines", "outcome": "unknown"}]}]}
    submitted = cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))
    assert submitted["accepted"], submitted
    run = cli("run", "--plan", plan)
    assert run["status"] == "COMPLETED", run
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync", "--run", plan)["ok"]
    assert cli("replay", "--verify", "--run", plan)["ok"]
    return submitted, run


def _documents(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(body) for (body,) in kb.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]


def _current(cli: gd.Cli, key: str) -> set[str]:
    return {d["statement"] for d in cli("report", "--full")["projects"][key]["active_decisions"]}


def _first_run(cli: gd.Cli, tmp_path: Path, *, altered: bool = True
               ) -> tuple[dict[str, Any], dict[str, Any]]:
    turns: list[tuple[str, str]] = []
    for fact in FACTS:
        turns += [("user", fact), ("assistant", "Noted for the handoff.")]
    candidates = [(fact, fact, FACTS[fact][0]) for fact in FACTS]
    if altered:
        candidates += [(_altered(fact), fact, FACTS[fact][0]) for fact in FACTS]
    return _run(cli, tmp_path, 1, turns, candidates)


def test_traded_deadline_orders_are_pruned_and_the_deadlines_are_found(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    submitted, run = _first_run(cli, tmp_path)
    assert submitted["pruned_count"] == len(FACTS), submitted
    pruned = {p["candidate_index"]: p["reason"] for p in submitted["pruned"]}
    assert pruned == {len(FACTS) + i: "support.direction" for i in range(len(FACTS))}
    assert run["fold"]["ops"] == {"ADD_DECISION": len(FACTS)}
    assert _current(cli, key) == set(FACTS)

    bodies = _documents(tmp_path)
    assert len(bodies) == len(FACTS)
    for fact in FACTS:
        assert sum(fact in body for body in bodies) == 1, fact
        assert not any(_altered(fact) in body for body in bodies), fact

    hits = [h for h in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if h["kind"] == "knowledge_doc"]
    assert len(hits) == len(FACTS)
    reopened = set()
    for hit in hits:
        for ref in hit["citations"]:
            shown = cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
            assert shown["verified"], shown
            reopened.add(shown["text"])
    assert reopened == set(FACTS)


@pytest.mark.parametrize(("later", "ops", "current"), [
    (ON_FRIDAY, {"SUPERSEDE": 1}, ON_FRIDAY),
    (FRONTED, {"NOOP": 1}, DAY),
], ids=["another_order_replaces", "moved_deadline_consolidates"])
def test_a_later_statement_of_the_deadline_replaces_or_joins_the_earlier_one(
    tmp_path: Path, later: str, ops: dict[str, int], current: str,
) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    _first_run(cli, tmp_path, altered=False)
    _submitted, run = _run(cli, tmp_path, 2, [("user", later), ("assistant", "Understood.")],
                           [(later, later, "src/sales.py")])
    assert run["fold"]["ops"] == ops
    assert _current(cli, key) == (set(FACTS) - {DAY}) | {current}
    bodies = _documents(tmp_path)
    assert sum(current in body for body in bodies) == 1
    if current != DAY:
        assert not any(DAY in body for body in bodies)
