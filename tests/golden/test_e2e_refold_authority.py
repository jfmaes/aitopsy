"""``replay --refold`` reconstructs who typed each cited turn, through the real CLI.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit with Map
acceptance, run, replay). Two chronological runs set a pool timeout of 30 and then 60
seconds, each statement typed by the user or suggested by the assistant: Fold keeps a typed
value against an unconfirmed suggestion and updates it otherwise. The read-only refold must
report exactly those decisions and supersessions, with no model and no byte written (a
sealed profile included), also after a later import rewrote who typed the cited turn of
either run: the original author comes from the run's verified pin, never from the rewritten
transcript.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.board.connection import connect
from aitopsy.pipeline import parse_data_block
from aitopsy.pipeline.replay_fold import refold_run

SHORT = ("Set the database connection pool timeout in src/cache.py to 30 seconds before "
         "retrying failed requests during staging deployments.")
NEW = SHORT.replace("30", "60")
AT = {"user": 0, "assistant": 1}  # the statement's turn in its session


def _session(root: Path, day: int, text: str, role: str, at: int) -> Path:
    """Session ``day``: a request and a reply, with ``text`` at turn ``at`` from ``role``."""
    workspace = root / "alpha"
    workspace.mkdir(exist_ok=True)
    sid = f"00000000-0000-4000-8000-{day:012d}"
    folder = root / f"feed{day}"
    log = folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    turns = [("user", f"Investigate the configuration for component {day}."),
             ("assistant", f"I will check the configuration for component {day}.")]
    turns[at] = (role, text)
    log.write_text("".join(json.dumps({
        "type": kind, "uuid": f"case-{day}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": kind, "content": body},
        "timestamp": f"2026-03-{day:02d}T12:0{i}:00Z"}) + "\n"
        for i, (kind, body) in enumerate(turns)), encoding="utf-8")
    return folder


def _cite(unit: dict[str, Any], text: str) -> dict[str, Any]:
    turn = unit["tail_challenge"]["turn"]
    tail = next(t["text"] for t in unit["turns"] if t["turn"] == turn)
    return {
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Set pool timeout", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": text, "quote": text,
                        "anchors": ["src/cache.py"], "bucket": "general_dev"}],
    }


def _run(cli: gd.Cli, folder: Path, text: str | None) -> tuple[str, dict[str, int]]:
    """One completed run; an honest worker cites ``text`` verbatim (``None``: no signal)."""
    plan = cli("plan-run", "--root", str(folder))
    while lease := cli("work", "claim", "--worker", "refold-check", "--run",
                       plan["plan_id"])["lease"]:
        units = parse_data_block(lease["messages"][1]["content"])["units"]
        sub = {"schema": "map.v1", "pack_id": lease["pack_id"],
               "dispositions": [_cite(u, text) if text else gd.unit_disposition(u, recipes=())
                                for u in units]}
        got = cli("work", "submit", lease["lease_id"],
                  cli.write_json(f"{lease['pack_id']}.json", sub))
        assert got["accepted"], got
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED", run
    assert cli("replay", "--verify")["ok"]
    return plan["plan_id"], run["fold"]["ops"]


def _two_runs(cli: gd.Cli, root: Path, first: str, second: str) -> tuple[str, dict[str, int]]:
    _run(cli, _session(root, 1, SHORT, first, AT[first]), SHORT)
    return _run(cli, _session(root, 2, NEW, second, AT[second]), NEW)


def _same(out: dict[str, Any]) -> bool:
    edges = out["supersede_edges"]
    return (out["decisions"]["delta"] == 0 and edges["added"] == [] == edges["removed"]
            and edges["recorded"] == edges["refolded"] and out["llm_calls"] == 0)


def _tree(root: Path) -> dict[str, str]:
    """Every state file (SQLite's shared-memory index and an empty WAL excluded)."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith("-shm")
            and not (p.name.endswith("-wal") and p.stat().st_size == 0)}


@pytest.mark.parametrize(("first", "second", "recorded"), [
    ("user", "assistant", {"NOOP": 1}),
    ("assistant", "user", {"SUPERSEDE": 1}),
    ("user", "user", {"SUPERSEDE": 1}),
    ("assistant", "assistant", {"SUPERSEDE": 1}),
])
def test_cli_refold_reconstructs_the_recorded_authority(
        tmp_path: Path, first: str, second: str, recorded: dict[str, int]) -> None:
    cli = gd.pull_cli(tmp_path)
    run_id, ops = _two_runs(cli, tmp_path, first, second)
    assert ops == recorded
    before = _tree(cli.state_dir)
    out = cli("replay", "--refold")
    assert out["run_id"] == run_id and out["basis"] == "prefix_before_first_run_op"
    assert _same(out), out
    assert _tree(cli.state_dir) == before


@pytest.mark.parametrize("rewritten", [1, 2])  # the earlier run's session, or the run's own
@pytest.mark.parametrize(("first", "second"), [
    ("user", "assistant"), ("assistant", "assistant"), ("assistant", "user"), ("user", "user"),
])
def test_a_later_import_never_becomes_the_original_author(
        tmp_path: Path, first: str, second: str, rewritten: int) -> None:
    cli = gd.pull_cli(tmp_path)
    run_id, _ops = _two_runs(cli, tmp_path, first, second)
    want = cli("replay", "--refold", "--run", run_id)
    role, text = (first, SHORT) if rewritten == 1 else (second, NEW)
    flipped = "assistant" if role == "user" else "user"
    # The same words at the same turn, now written by the other role; nothing new to learn.
    _run(cli, _session(tmp_path, rewritten, text, flipped, AT[role]), None)
    with contextlib.closing(connect(cli.state_dir / "blackboard.sqlite", readonly=True)) as db:
        kinds = {str(r[0]) for r in db.execute(
            "SELECT e.author_kind FROM events e JOIN conversations c ON c.conv_id = e.conv_id "
            "WHERE e.turn_index = ? AND c.native_id LIKE ?", (AT[role], f"%{rewritten:012d}%"))}
        assert kinds == {"human_typed" if flipped == "user" else "assistant"}
    got = cli("replay", "--refold", "--run", run_id)
    assert _same(got), (want, got)
    assert got["decisions"] == want["decisions"]


def test_without_the_projection_a_rewritten_source_is_reported(tmp_path: Path) -> None:
    """Conservative on lost evidence: the refold reports the gap instead of guessing."""
    cli = gd.pull_cli(tmp_path)
    run_id, ops = _two_runs(cli, tmp_path, "assistant", "assistant")
    assert ops == {"SUPERSEDE": 1}
    _run(cli, _session(tmp_path, 1, SHORT, "user", AT["assistant"]), None)
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(
            connect(cli.state_dir / "blackboard.sqlite", readonly=True)))
        proj = stack.enter_context(contextlib.closing(
            connect(cli.state_dir / "projection.sqlite", readonly=True)))
        assert _same(refold_run(db, run_id=run_id, proj=proj))
        lost = refold_run(db, run_id=run_id)
    assert lost["decisions"]["delta"] == -1 and len(lost["supersede_edges"]["removed"]) == 1


@contextlib.contextmanager
def _sealed(root: Path) -> Iterator[None]:
    """Every file 0400 and directory 0500 (as a read-only snapshot of a profile)."""
    for name in ("blackboard.sqlite", "projection.sqlite"):
        with contextlib.closing(sqlite3.connect(root / "state" / name)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    modes = {p: p.stat().st_mode & 0o777 for p in [*root.rglob("*"), root]}
    for path in modes:
        path.chmod(0o500 if path.is_dir() else 0o400)
    try:
        yield
    finally:
        for path, mode in reversed(list(modes.items())):
            path.chmod(mode)


def test_refold_reads_a_sealed_profile(tmp_path: Path) -> None:
    cli = gd.pull_cli(tmp_path)
    run_id, ops = _two_runs(cli, tmp_path, "user", "assistant")
    assert ops == {"NOOP": 1}
    with _sealed(tmp_path):
        if os.access(tmp_path, os.W_OK):
            pytest.skip("this account can write a 0500 directory")
        before = _tree(tmp_path)
        out = cli("replay", "--refold", "--run", run_id)
        assert _same(out), out
        assert _tree(tmp_path) == before
