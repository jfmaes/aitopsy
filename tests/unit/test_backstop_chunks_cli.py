"""Recurrence classes stay consistent when a repeated block crosses an ingest chunk.

Real CLI, generated Claude-Code-style sessions only. Stage-0 ingest normalizes unlinked
chats in bounded chunks of 250; a block may only reach the recurrence threshold after its
first sessions were already normalized. Those sessions must end with the same final
classification as the later ones: a repeated standalone request is visible review-tier
evidence everywhere, and recurring boilerplate is stripped everywhere.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path

from pull_session_fixtures import Cli

REQUEST = ("Rebuild the invoice index with scripts/reindex.py and compare the row counts in "
           "reports/index_counts.csv before merging.")
NOTE = ("Workspace policy for this repository: keep generated invoices out of version control "
        "and never commit files under build/.")
EARLY, LATE, TOTAL = range(0, 6), range(255, 261), 262


def _write(home: Path, workspace: Path, n: int, prompt: str) -> None:
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = home / ".claude" / "projects" / "-ledger" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [("user", prompt), ("assistant", [  # thinking-capable harness: emit some reasoning
        {"type": "thinking", "thinking": f"Plan the invoice step {n} carefully."},
        {"type": "text", "text": f"Done with step {n} of the invoice work."}])]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"u-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-04-01T{n // 60 % 24:02d}:{n % 60:02d}:0{i}Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _prompt(n: int) -> str:
    if n in EARLY[:3] or n in LATE[:3]:
        return REQUEST
    if n in EARLY[3:] or n in LATE[3:]:
        return f"{NOTE}\n\nPlease rename invoice batch {n} in src/batches.py."
    return f"Check invoice shard {n} totals in src/shards/shard_{n}.py against the ledger."


def test_recurrence_class_is_consistent_across_chunk_boundaries(tmp_path: Path) -> None:
    home, workspace = tmp_path / "profile", tmp_path / "ledger"
    workspace.mkdir()
    for n in range(TOTAL):
        _write(home, workspace, n, _prompt(n))
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))
    assert plan["ingest"]["conversations"] == TOTAL
    board = cli.state_dir / "blackboard.sqlite"
    proj = cli.state_dir / "projection.sqlite"
    with contextlib.closing(sqlite3.connect(board.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as conn, contextlib.closing(
            sqlite3.connect(proj.resolve().as_uri() + "?mode=ro", uri=True)) as pdb:
        firsts = {}
        for native, conv_id in conn.execute("SELECT native_id, conv_id FROM conversations"):
            n = int(str(native).rsplit("-", 1)[-1])
            (author,) = conn.execute(
                "SELECT author_kind FROM events WHERE conv_id = ? AND turn_index = 0",
                (conv_id,)).fetchone()
            (text,) = pdb.execute("SELECT text FROM projection_turns WHERE conv_id = ? "
                                  "AND turn_index = 0", (conv_id,)).fetchone()
            firsts[n] = (author, text)
    repeated = [n for n in range(TOTAL) if _prompt(n) == REQUEST]
    boiler = [n for n in range(TOTAL) if _prompt(n).startswith(NOTE)]
    assert {firsts[n] for n in repeated} == {("human_pasted", REQUEST)}  # early == late
    for n in boiler:
        author, text = firsts[n]
        assert NOTE not in text and text == f"Please rename invoice batch {n} in src/batches.py."
        assert author == "human_typed"
    assert firsts[100][0] == "human_typed"  # ordinary prompts keep their classification
