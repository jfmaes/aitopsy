"""Golden: a setting corrected with another generic verb, through the real CLI (synthetic).

Run 1 records a typed setting ("Configure the ... delay ... to 10 minutes"), a worker's
summary of the same setting cut from that turn and an unrelated fact. Run 2 corrects the
value with another verb ("Define ... to 25 minutes", "is configured to" -> "is specified
to", "Set" -> "Keep", "uses" -> "applies"). Every run goes through plan-run, work
claim/submit with Map acceptance, run, verify, replay and a run-scoped or full sync into a
local SQLite knowledge base. Afterwards the report lists the correction and the unrelated fact only,
search finds the new value and neither the stale setting nor its stale summary, and the
superseded turn is history. Imported in the other order the older setting never becomes
current, and a correction for another environment keeps both settings.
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

REWORDED = {
    "conditional": ("Configure stock export delay in src/stock.py to 10 minutes unless "
                    "offline_mode is enabled.", "Configure", "Set"),
    "configure_define": ("Configure the nightly stock export transfer retry delay in "
                         "src/stock.py to 10 minutes in staging.", "Configure", "Define"),
    "declarative": ("The stock export delay in src/stock.py is configured to 10 minutes.",
                    "configured", "specified"),
    "set_keep": ("Set the stock export delay in src/stock.py to 10 minutes.", "Set", "Keep"),
    "uses_applies": ("The stock export job in src/stock.py uses a delay of 10 minutes.",
                     "uses", "applies"),
}
SUMMARY = ("For the weekly reconciliation team, the delay in src/stock.py between stock "
           "export attempts is 10 minutes.")
SIBLING = "The importer in src/orders.py requires the original order date before pricing."


def _corrected(text: str, verb: str, other: str) -> str:
    return text.replace(verb, other).replace("10", "25")


def _cli(tmp_path: Path) -> gd.Cli:
    return gd.pull_cli(tmp_path, sink={"kind": "sqlite",
                                       "destination": str(tmp_path / "kb.sqlite"),
                                       "options": {"accept_private": True}})


def _workspace(tmp_path: Path) -> tuple[Path, str]:
    workspace = tmp_path / "app"
    workspace.mkdir(exist_ok=True)
    key = project_key_for_path(str(workspace))
    assert key is not None
    return workspace, key


def _run(cli: gd.Cli, tmp_path: Path, n: int, day: int,
         turns: list[tuple[str, str]], candidates: list[tuple[str, str, str]], *,
         scoped: bool = True) -> dict[str, Any]:
    """One synthetic session and one honest Map submission (kind, quote, anchor)."""
    workspace, _key = _workspace(tmp_path)
    sid = f"35350000-1000-4000-8000-{n:012d}"
    home = tmp_path / f"version{n}"
    log = home / ".claude" / "projects" / "test" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({
        "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"u{n}t{i}",
        "timestamp": f"2026-03-{day:02d}T15:0{i}:00Z",
        "message": {"role": role, "content": text}}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "rewording", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][-1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(turns[tail][1].split()[:8])},
        "candidates": [{"kind": kind, "quote": text, "claim": text, "anchors": [anchor],
                        "bucket": "general_dev"} for kind, text, anchor in candidates],
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Review exports", "outcome": "unknown"}]}]}
    got = cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))
    assert got["accepted"] and not got.get("pruned_count"), got
    run = cli("run", "--plan", plan)
    assert run["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync", *(("--run", plan) if scoped else ()))["ok"]
    assert cli("replay", "--verify", "--run", plan)["ok"]
    return run["fold"]["ops"]


def _current(cli: gd.Cli, key: str) -> set[str]:
    return {d["statement"] for d in cli("report", "--full")["projects"][key]["active_decisions"]}


def _search(cli: gd.Cli, key: str) -> list[dict[str, Any]]:
    return cli("search", "stock", "--project", key, "--limit", "25")["results"]


def _documents(tmp_path: Path) -> list[tuple[str, str]]:
    with contextlib.closing(sqlite3.connect((tmp_path / "kb.sqlite").as_uri() + "?mode=ro",
                                            uri=True)) as kb:
        return [(str(k), str(b)) for k, b in kb.execute("SELECT kind, body FROM documents")]


def _first_run(cli: gd.Cli, tmp_path: Path, old: str, *, scoped: bool = True
               ) -> dict[str, Any]:
    turns = [("user", f"{old} {SUMMARY}"), ("assistant", "I will check."), ("user", SIBLING)]
    return _run(cli, tmp_path, 1, 1, turns, [("knowledge_doc", old, "src/stock.py"),
                                             ("memory_map", SUMMARY, "src/stock.py"),
                                             ("memory_map", SIBLING, "src/orders.py")],
                scoped=scoped)


@pytest.mark.parametrize("sync", ["run_scoped", "full"])
@pytest.mark.parametrize("case", sorted(REWORDED))
def test_a_reworded_correction_retires_the_setting_and_its_summary(
    tmp_path: Path, case: str, sync: str,
) -> None:
    old, verb, other = REWORDED[case]
    new = _corrected(old, verb, other)
    scoped = sync == "run_scoped"
    cli = _cli(tmp_path)
    _workspace_path, key = _workspace(tmp_path)
    assert _first_run(cli, tmp_path, old, scoped=scoped) == {"ADD_DECISION": 3}
    assert _current(cli, key) == {old, SUMMARY, SIBLING}
    ops = _run(cli, tmp_path, 2, 2, [("user", new), ("assistant", "Understood.")],
               [("knowledge_doc", new, "src/stock.py")], scoped=scoped)
    assert ops == {"SUPERSEDE": 1}
    assert _current(cli, key) == {new, SIBLING}
    hits = _search(cli, key)
    answers = [h["snippet"] for h in hits if h["source"] == "kb"]
    assert any("25 minutes" in s for s in answers)
    assert not any("10 minutes" in s for s in answers), answers
    raw = {h["status"] for h in hits if h["source"] == "projection" and "10 minutes" in
           h["snippet"]}
    assert raw == {"historical"}
    docs = _documents(tmp_path)
    assert not any("10 minutes" in body for _kind, body in docs)
    assert any(new in body for _kind, body in docs)
    assert any(SIBLING in body for _kind, body in docs)


def test_the_older_setting_imported_later_never_becomes_current(tmp_path: Path) -> None:
    old, verb, other = REWORDED["configure_define"]
    new = _corrected(old, verb, other)
    cli = _cli(tmp_path)
    _workspace_path, key = _workspace(tmp_path)
    assert _run(cli, tmp_path, 1, 2, [("user", new), ("assistant", "Understood.")],
                [("knowledge_doc", new, "src/stock.py")]) == {"ADD_DECISION": 1}
    ops = _run(cli, tmp_path, 2, 1, [("user", old), ("assistant", "I will check.")],
               [("knowledge_doc", old, "src/stock.py")])
    assert ops == {"NOOP": 1}
    assert _current(cli, key) == {new}
    answers = [h["snippet"] for h in _search(cli, key) if h["source"] == "kb"]
    assert any("25 minutes" in s for s in answers)
    assert not any("10 minutes" in s for s in answers), answers


def test_a_reworded_setting_for_another_environment_keeps_both(tmp_path: Path) -> None:
    old, verb, other = REWORDED["configure_define"]
    new = _corrected(old, verb, other).replace("staging", "production")
    cli = _cli(tmp_path)
    _workspace_path, key = _workspace(tmp_path)
    _first_run(cli, tmp_path, old)
    ops = _run(cli, tmp_path, 2, 2, [("user", new), ("assistant", "Understood.")],
               [("knowledge_doc", new, "src/stock.py")])
    assert ops == {"ADD_DECISION": 1}
    assert _current(cli, key) == {old, SUMMARY, SIBLING, new}
    answers = [h["snippet"] for h in _search(cli, key) if h["source"] == "kb"]
    assert any("25 minutes" in s for s in answers)
    assert any("10 minutes" in s for s in answers)
