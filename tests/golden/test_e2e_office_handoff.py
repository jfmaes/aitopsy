"""Golden: an office handoff keeps how often, in which order, by when and who tells whom.

Synthetic, through the real CLI. Run 1 records a typed handoff note: a recurrence ("twice a
week"), a dependency ("once payroll has closed"), a deadline ("within 10 days of the
monthly close") and two multi-word roles ("the vendor manager notifies the account
officer"). A worker submits each fact verbatim and an altered copy of each one that keeps
the citation but changes only the count, the direction, the comparison or the places of
the roles. Map validation keeps the verbatim facts and prunes every altered copy with its
own reason; the knowledge base holds the facts only and every citation reopens. Run 2
types the roles reversed, which replaces the earlier statement, or restates them in the
passive voice, which consolidates with it.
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

RATE = "The reconciliation process in ops/export.py must run twice a week."
DEPENDENCY = "The scheduler in jobs/monthly.py stops sending reminders once payroll has closed."
WINDOW = "In src/invoices.py, notify every vendor within 10 days of the monthly close."
ROLES = "The vendor manager notifies the account officer about changes in src/codes.py."
# fact -> (anchor, cited words, replacement, expected Map reason)
FACTS = {
    RATE: ("ops/export.py", "twice", "once", "support.literal"),
    DEPENDENCY: ("jobs/monthly.py", "once", "before", "support.direction"),
    WINDOW: ("src/invoices.py", "within", "after", "support.operator"),
    ROLES: ("src/codes.py", "vendor manager notifies the account officer",
            "account officer notifies the vendor manager", "support.role"),
}
REVERSED = "The account officer notifies the vendor manager about changes in src/codes.py."
PASSIVE = ("The account officer is notified by the vendor manager about changes in "
           "src/codes.py.")


def _altered(fact: str) -> str:
    _anchor, old, new, _reason = FACTS[fact]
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
    sid = f"41410000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"handoff{n}"
    log = home / ".claude" / "projects" / "office" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"h{n}t{i}",
        "timestamp": f"2026-04-{n:02d}T09:{i:02d}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "office-handoff", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}
                       for claim, quote, anchor in candidates],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Hand over office routines", "outcome": "unknown"}]}]}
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


def _first_run(cli: gd.Cli, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    turns: list[tuple[str, str]] = []
    for fact in FACTS:
        turns += [("user", fact), ("assistant", "Noted for the handoff.")]
    candidates = [(fact, fact, FACTS[fact][0]) for fact in FACTS]
    candidates += [(_altered(fact), fact, FACTS[fact][0]) for fact in FACTS]
    return _run(cli, tmp_path, 1, turns, candidates)


def test_altered_handoff_facts_are_pruned_and_the_facts_are_found(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    submitted, run = _first_run(cli, tmp_path)
    assert submitted["pruned_count"] == len(FACTS), submitted
    pruned = {p["candidate_index"]: p["reason"] for p in submitted["pruned"]}
    assert pruned == {len(FACTS) + i: FACTS[fact][3] for i, fact in enumerate(FACTS)}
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
    (REVERSED, {"SUPERSEDE": 1}, REVERSED),
    (PASSIVE, {"NOOP": 1}, ROLES),
], ids=["reversed_roles_replace", "passive_voice_consolidates"])
def test_a_later_statement_of_the_roles_replaces_or_joins_the_earlier_one(
    tmp_path: Path, later: str, ops: dict[str, int], current: str,
) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    _first_run(cli, tmp_path)
    _submitted, run = _run(cli, tmp_path, 2, [("user", later), ("assistant", "Understood.")],
                           [(later, later, "src/codes.py")])
    assert run["fold"]["ops"] == ops
    assert _current(cli, key) == (set(FACTS) - {ROLES}) | {current}
    bodies = _documents(tmp_path)
    assert sum(current in body for body in bodies) == 1
    if current != ROLES:
        assert not any(ROLES in body for body in bodies)
