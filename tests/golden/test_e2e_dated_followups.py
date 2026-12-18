"""Golden: a later dated instruction becomes current and reopens its own citation (real CLI).

Run 1 records a typed instruction without any time. A worker submits it verbatim and a
rewrite that keeps the citation but adds "this week": Map validation keeps the instruction
and prunes the rewrite as ``support.condition`` (a worker may not add a time the source never
gave). Run 2 is a later occasion on which the user types the same instruction with a named
point or a relative period ("on Friday", "at noon", "tomorrow", "this weekend", "this week",
"next month"): the new statement replaces the earlier one, is delivered, listed by search and
reopens the run-2 turn. Dropping the time later replaces the dated statement the same way.
Another day or period is kept beside the earlier one as an independent occasion, and the
same time with its phrase moved consolidates with the earlier statement.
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

ANCHOR = "src/sales.py"
PLAIN = "Send the approved weekly activity report from src/sales.py to the regional managers."
FRONT = "send the approved weekly activity report from src/sales.py to the regional managers."


def _dated(suffix: str) -> str:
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
    sid = f"42440000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"followups{n}"
    log = home / ".claude" / "projects" / "office" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", typed), ("assistant", "Understood.")]
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"f{n}t{i}",
        "timestamp": f"2026-07-{n:02d}T09:{i:02d}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "dated-followups", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": typed,
                        "anchors": [ANCHOR], "bucket": "general_dev"} for claim in claims],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Schedule the weekly report", "outcome": "unknown"}]}]}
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


def test_a_worker_cannot_add_a_time_the_user_never_gave(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    invented = [_dated(" this week"), _dated(" next month"), _dated(" on Friday")]
    submitted, run, plan = _run(cli, tmp_path, 1, PLAIN, [PLAIN, *invented])
    pruned = {p["candidate_index"]: p["reason"] for p in submitted["pruned"]}
    assert pruned == {1 + i: "support.condition" for i in range(len(invented))}, submitted
    assert run["fold"]["ops"] == {"ADD_DECISION": 1}
    assert _current(cli, key) == {PLAIN}
    bodies = _documents(tmp_path)
    assert sum(PLAIN in body for body in bodies) == 1
    for claim in invented:
        assert not any(claim in body for body in bodies), claim
    assert _reopened(cli, key) == {PLAIN: plan}


@pytest.mark.parametrize("suffix", [
    " on Friday", " at noon", " tomorrow", " this weekend", " this week", " next month",
], ids=["named_day", "noon", "tomorrow", "weekend", "this_week", "next_month"])
def test_a_later_typed_time_replaces_the_instruction_without_one(
    tmp_path: Path, suffix: str,
) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    _run(cli, tmp_path, 1, PLAIN, [PLAIN])
    later = _dated(suffix)
    _submitted, run, plan = _run(cli, tmp_path, 2, later, [later])
    assert run["fold"]["ops"] == {"SUPERSEDE": 1}, run["fold"]
    assert _current(cli, key) == {later}
    bodies = _documents(tmp_path)
    assert sum(later in body for body in bodies) == 1
    assert not any(PLAIN in body for body in bodies)
    assert _reopened(cli, key) == {later: plan}


def test_a_later_instruction_without_the_time_replaces_the_dated_one(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    dated = _dated(" this week")
    _run(cli, tmp_path, 1, dated, [dated])
    _submitted, run, plan = _run(cli, tmp_path, 2, PLAIN, [PLAIN])
    assert run["fold"]["ops"] == {"SUPERSEDE": 1}, run["fold"]
    assert _current(cli, key) == {PLAIN}
    assert not any(dated in body for body in _documents(tmp_path))
    assert _reopened(cli, key) == {PLAIN: plan}


@pytest.mark.parametrize(("first", "second"), [
    (" on Friday", " on Tuesday"),
    (" this week", " next week"),
], ids=["another_day", "another_week"])
def test_another_day_or_period_keeps_both_occasions(
    tmp_path: Path, first: str, second: str,
) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    _s1, _r1, plan1 = _run(cli, tmp_path, 1, _dated(first), [_dated(first)])
    _s2, run, plan2 = _run(cli, tmp_path, 2, _dated(second), [_dated(second)])
    assert run["fold"]["ops"] == {"ADD_DECISION": 1}, run["fold"]
    assert _current(cli, key) == {_dated(first), _dated(second)}
    assert _reopened(cli, key) == {_dated(first): plan1, _dated(second): plan2}


def test_the_same_time_with_its_phrase_moved_joins_the_earlier_statement(
    tmp_path: Path,
) -> None:
    cli = _cli(tmp_path)
    key = _key(tmp_path)
    dated = _dated(" on Friday")
    _s1, _r1, plan1 = _run(cli, tmp_path, 1, dated, [dated])
    moved = f"On Friday, {FRONT}"
    _s2, run, _plan2 = _run(cli, tmp_path, 2, moved, [moved])
    assert run["fold"]["ops"] == {"NOOP": 1}, run["fold"]
    assert _current(cli, key) == {dated}
    assert sum(dated in body for body in _documents(tmp_path)) == 1
    assert _reopened(cli, key) == {dated: plan1}
