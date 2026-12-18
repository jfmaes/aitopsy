"""Founding-role history and fix binding through the real CLI (synthetic sessions only).

Each step writes one generated Claude Code session, plans it, submits an honest pull
worker's candidate (the typed turn, verbatim), runs, verifies, replays and syncs into a
local SQLite knowledge base, exactly like a contributor would:

* a dated founding role and a late re-import of it never survive a later typed denial,
  while another organization whose name merely starts with the same word survives;
* a fix of another problem in the same file, or a backfilled older fix, never closes an
  open problem, and the supported fix is still delivered as knowledge.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd

from aitopsy.pipeline import parse_data_block

ORG = "Larkspur"


def _cli(root: Path) -> gd.Cli:
    return gd.pull_cli(root, inference={"mode": "work_pull", "worker_lane": "private"},
                       sink={"kind": "sqlite", "destination": str(root / "kb.sqlite"),
                             "options": {"accept_private": True}})


def _feed(cli: gd.Cli, root: Path, n: int, message: str, *, anchor: str,
          project: str = "alpha") -> dict[str, Any]:
    workspace = root / project
    workspace.mkdir(exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    folder = root / f"feed{n}"
    log = folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", message), ("assistant", f"I will check the notes for step {n}.")]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-03-{n:02d}T12:0{i}:00Z"}) + "\n"
        for i, (role, text) in enumerate(turns)), encoding="utf-8")
    plan = cli("plan-run", "--root", str(folder))
    lease = cli("work", "claim", "--worker", "golden", "--run", plan["plan_id"])["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    tail_turn = unit["tail_challenge"]["turn"]
    tail = next(t["text"] for t in unit["turns"] if t["turn"] == tail_turn)
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail_turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Record the note", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": message, "quote": message,
                        "anchors": [anchor], "bucket": "general_dev"}]}]}
    assert cli("work", "submit", lease["lease_id"], cli.write_json(f"s{n}.json", sub))["accepted"]
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED", run.get("verify")
    assert cli("verify", "--run", plan["plan_id"], "--level", "all")["ok"]
    assert cli("replay", "--verify")["ok"]
    assert cli("sync")["ok"]
    return run


def _bodies(root: Path) -> list[str]:
    path = root / "kb.sqlite"
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return [str(b) for (b,) in kb.execute("SELECT body FROM documents")]


def _mysteries(cli: gd.Cli) -> dict[str, str]:
    board = cli.state_dir / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(board.as_uri() + "?mode=ro", uri=True)) as db:
        return {str(q): str(s) for q, s in db.execute(
            "SELECT question, status FROM open_mysteries")}


def test_a_typed_denial_retires_a_dated_role_and_its_late_reimport(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    dated = f"I co-founded {ORG} in 2018."
    denial = f"I never co-founded {ORG}."
    other = f"I co-founded {ORG} Health."
    _feed(cli, tmp_path, 1, dated, anchor=ORG)
    _feed(cli, tmp_path, 2, other, anchor=ORG)
    assert any(dated in b for b in _bodies(tmp_path))
    _feed(cli, tmp_path, 9, denial, anchor=ORG)
    late = _feed(cli, tmp_path, 3, f"I was the co-founder of {ORG} in 2018.", anchor=ORG)
    assert late["fold"]["ops"] == {"NOOP": 1}  # kept as history, never current again
    bodies = _bodies(tmp_path)
    assert any(denial in b for b in bodies)
    assert not any(dated in b or f"co-founder of {ORG} in 2018" in b for b in bodies)
    assert any(other in b for b in bodies)  # another organization is untouched


def test_a_fix_closes_only_its_own_problem(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    problem = "The cache rebuild in src/cache.py is flaky during concurrent initialization."
    other_fix = "The currency rounding in src/cache.py was fixed by using decimal arithmetic."
    old_fix = "The cache rebuild in src/cache.py was fixed by sorting rows before initialization."
    _feed(cli, tmp_path, 8, problem, anchor="src/cache.py")
    _feed(cli, tmp_path, 9, other_fix, anchor="src/cache.py")
    _feed(cli, tmp_path, 2, old_fix, anchor="src/cache.py")  # backfilled, older than the problem
    assert _mysteries(cli) == {problem: "OPEN"}
    bodies = _bodies(tmp_path)
    assert any(other_fix in b for b in bodies) and any(old_fix in b for b in bodies)
    fix = "The cache rebuild in src/cache.py was fixed by locking rows before initialization."
    _feed(cli, tmp_path, 12, fix, anchor="src/cache.py")
    assert _mysteries(cli) == {problem: "RESOLVED"}
