"""Golden: a recurrence is kept, never invented, and a later schedule becomes current (real CLI).

Run 1 records a typed instruction that repeats "every month". A worker submits it verbatim
and rewrites that keep the citation but drop the recurrence, replace it ("weekly") or turn a
recurring day into one day: Map validation keeps the instruction and prunes each rewrite as
``support.condition``. On a later occasion the user types the same instruction with a schedule
added ("weekly", "twice a week", "on Fridays"), removed, or with one Friday turned into every
Friday: the new statement replaces the earlier one, is delivered, listed by search and reopens
its own turn, never folded away as the same statement. The same schedule in other words
consolidates with the earlier statement.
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

ANCHOR = "src/records.py"
PLAIN = "Send the approved sales report in src/records.py to the regional managers."


def _with(suffix: str) -> str:
    return f"{PLAIN[:-1]}{suffix}."


def _cli(tmp_path: Path) -> gd.Cli:
    return gd.pull_cli(tmp_path, sink={"kind": "sqlite",
                                       "destination": str(tmp_path / "kb.sqlite"),
                                       "options": {"accept_private": True}})


def _key(tmp_path: Path) -> str:
    workspace = tmp_path / "office"
    workspace.mkdir(exist_ok=True)
    key = project_key_for_path(str(workspace))
    assert key is not None
    return key


def _run(cli: gd.Cli, tmp_path: Path, n: int, typed: str, claims: list[str]
         ) -> tuple[dict[str, Any], dict[str, Any], str]:
    """One typed turn on day ``n`` and a Map submission of ``claims`` citing it."""
    _key(tmp_path)
    workspace = tmp_path / "office"
    sid = f"52440000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"schedules{n}"
    log = home / ".claude" / "projects" / "office" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", typed), ("assistant", "Understood.")]
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"r{n}t{i}",
        "timestamp": f"2026-08-{n:02d}T09:{i:02d}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "recurrence-followups", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": typed,
                        "anchors": [ANCHOR], "bucket": "general_dev"} for claim in claims],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Schedule the sales report", "outcome": "unknown"}]}]}
    submitted = cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))
    assert submitted["accepted"], submitted
    run = cli("run", "--plan", plan)
    assert run["status"] == "COMPLETED", run
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync", "--run", plan)["ok"]
    assert cli("replay", "--verify", "--run", plan)["ok"]
    return submitted, run, plan


def _documents(tmp_path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [str(body) for (body,) in kb.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]


def _current(cli: gd.Cli, key: str) -> set[str]:
    return {d["statement"] for d in cli("report", "--full")["projects"][key]["active_decisions"]}


def _reopened(cli: gd.Cli, key: str) -> dict[str, str]:
    """Every listed citation, reopened: ``typed text -> run that froze it``."""
    hits = [h for h in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if h["kind"] == "knowledge_doc"]
    out: dict[str, str] = {}
    for hit in hits:
        for ref in hit["citations"]:
            run = hit["citation_runs"][ref]
            shown = cli("show", ref, "--run", run, "--project", key)
            assert shown["verified"], shown
            out[shown["text"]] = run
    return out


def test_a_worker_cannot_drop_replace_or_invent_a_recurrence(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    typed = _with(" every month")
    rewrites = [PLAIN, _with(" weekly"), _with(" on Friday")]
    submitted, run, plan = _run(cli, tmp_path, 1, typed, [typed, *rewrites])
    pruned = {p["candidate_index"]: p["reason"] for p in submitted["pruned"]}
    assert set(pruned) == {1, 2, 3}, submitted
    # dropped and invented schedules are conditions; the slot check may see the replaced word
    assert pruned[1] == pruned[3] == "support.condition", pruned
    assert pruned[2] in ("support.condition", "support.subject"), pruned
    assert run["fold"]["ops"] == {"ADD_DECISION": 1}
    assert _current(cli, key) == {typed}
    bodies = _documents(tmp_path)
    assert sum(typed in body for body in bodies) == 1
    for claim in rewrites:
        assert not any(claim in body for body in bodies), claim
    assert _reopened(cli, key) == {typed: plan}


@pytest.mark.parametrize(("first", "later"), [
    ("", " weekly"),
    ("", " twice a week"),
    (" weekly", ""),
    (" on Friday", " on Fridays"),
    (" on Fridays", " on Friday"),
], ids=["weekly_added", "count_added", "weekly_removed", "one_to_every_friday",
        "every_to_one_friday"])
def test_a_later_typed_schedule_replaces_the_earlier_instruction(
    tmp_path: Path, first: str, later: str,
) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    _run(cli, tmp_path, 1, _with(first), [_with(first)])
    _submitted, run, plan = _run(cli, tmp_path, 2, _with(later), [_with(later)])
    assert run["fold"]["ops"] == {"SUPERSEDE": 1}, run["fold"]
    assert _current(cli, key) == {_with(later)}
    bodies = _documents(tmp_path)
    assert sum(_with(later) in body for body in bodies) == 1
    assert not any(_with(first) in body for body in bodies)
    assert _reopened(cli, key) == {_with(later): plan}


def test_the_same_schedule_in_other_words_joins_the_earlier_statement(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    first = _with(" on Fridays")
    _s1, _r1, plan1 = _run(cli, tmp_path, 1, first, [first])
    _s2, run, _plan2 = _run(cli, tmp_path, 2, _with(" every Friday"), [_with(" every Friday")])
    assert run["fold"]["ops"] == {"NOOP": 1}, run["fold"]
    assert _current(cli, key) == {first}
    assert sum(first in body for body in _documents(tmp_path)) == 1
    assert _reopened(cli, key) == {first: plan1}
