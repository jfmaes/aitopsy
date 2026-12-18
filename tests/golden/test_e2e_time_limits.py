"""Golden: a whole time limit is neither dropped nor invented on the way to search (real CLI).

Run 1 records a typed office handoff: a deadline, a relative window, a plain rule without
any time and a sentence whose deadline belongs to its first clause only. A worker submits
each fact (the last one shortened to its second clause, which has no deadline of its own),
and copies that keep the citation but leave out the deadline or the window, give the plain
rule a deadline, or lend the first clause's deadline to the second. Map validation keeps
the facts and the faithful shortening and prunes every copy as ``support.condition``; the
knowledge base holds the kept statements only, search lists them and every citation reopens
the typed turn. Run 2 types a real deadline for the plain rule: the new statement is kept
and replaces the earlier one.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline import parse_data_block

DEADLINE = ("The payroll clerk sends the signed timesheets from src/payroll.py to the branch "
            "office by Friday.")
WINDOW = "Reconcile the vendor invoices in src/bills.py within 10 business days."
PLAIN = "The night porter locks the side door in src/door.py."
SIBLING = ("Send the weekly report from src/sales.py to the managers by Friday, and archive the "
           "paper receipts in src/box.py.")
SECOND = "Archive the paper receipts in src/box.py."
LATER = "The night porter locks the side door in src/door.py by midnight."
TYPED = [DEADLINE, WINDOW, PLAIN, SIBLING]
# (claim, quote, anchor) the Map validation keeps
KEPT = [(DEADLINE, DEADLINE, "src/payroll.py"), (WINDOW, WINDOW, "src/bills.py"),
        (PLAIN, PLAIN, "src/door.py"), (SECOND, SIBLING, "src/box.py")]
# (claim, quote, anchor) it prunes: a dropped deadline, a dropped window, an invented
# deadline and a deadline lent by another clause
ALTERED = [
    (DEADLINE.replace(" by Friday", ""), DEADLINE, "src/payroll.py"),
    (WINDOW.replace(" within 10 business days", ""), WINDOW, "src/bills.py"),
    (LATER, PLAIN, "src/door.py"),
    ("Archive the paper receipts in src/box.py by Friday.", SIBLING, "src/box.py"),
]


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
    sid = f"42430000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"limits{n}"
    log = home / ".claude" / "projects" / "office" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"l{n}t{i}",
        "timestamp": f"2026-06-{n:02d}T09:{i:02d}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "time-limits", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}
                       for claim, quote, anchor in candidates],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Hand over office time limits", "outcome": "unknown"}]}]}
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
    for fact in TYPED:
        turns += [("user", fact), ("assistant", "Noted for the handoff.")]
    return _run(cli, tmp_path, 1, turns, KEPT + (ALTERED if altered else []))


def test_dropped_invented_and_lent_time_limits_never_reach_search(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    submitted, run = _first_run(cli, tmp_path)
    pruned = {p["candidate_index"]: p["reason"] for p in submitted["pruned"]}
    assert pruned == {len(KEPT) + i: "support.condition" for i in range(len(ALTERED))}, submitted
    assert run["fold"]["ops"] == {"ADD_DECISION": len(KEPT)}
    kept = {claim for claim, _quote, _anchor in KEPT}
    assert _current(cli, key) == kept

    bodies = _documents(tmp_path)
    assert len(bodies) == len(KEPT)
    for claim in kept:
        assert sum(claim in body for body in bodies) == 1, claim
    for claim, _quote, _anchor in ALTERED:
        assert not any(claim in body for body in bodies), claim

    hits = [h for h in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if h["kind"] == "knowledge_doc"]
    assert len(hits) == len(KEPT)
    reopened = set()
    for hit in hits:
        for ref in hit["citations"]:
            shown = cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
            assert shown["verified"], shown
            reopened.add(shown["text"])
    assert reopened == set(TYPED)


def test_a_typed_deadline_replaces_the_rule_without_one(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _workspace, key = _project(tmp_path)
    _first_run(cli, tmp_path, altered=False)
    _submitted, run = _run(cli, tmp_path, 2, [("user", LATER), ("assistant", "Understood.")],
                           [(LATER, LATER, "src/door.py")])
    assert run["fold"]["ops"] == {"SUPERSEDE": 1}
    assert _current(cli, key) == ({claim for claim, _q, _a in KEPT} - {PLAIN}) | {LATER}
    bodies = _documents(tmp_path)
    assert sum(LATER in body for body in bodies) == 1
    assert not any(PLAIN in body for body in bodies)
