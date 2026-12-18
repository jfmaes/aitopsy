"""Golden ``carry-withdrawals`` from an older profile that re-imported a changed transcript.

The older profile is real: Mode A on synthetic sessions, owner withdrawals through
``aitopsy suppress`` (an explicit turn range on two chats and a decision whose evidence is
one of them), then a second ``plan-run`` after one transcript changed. 0.1.0 replaced the
re-imported events in place and kept every recorded range at its original turn numbers;
the ``legacy`` layout returns the profile to that state (migrations 001-009, the withdrawal
rows exactly as the owner recorded them). A fresh profile then plans the same transcripts
from another root, carries through the real CLI and claims every pack.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.pipeline import carry_withdrawals as cw

OPENING = "Before anything else, which Python version does the demo repo target"
FOLLOW_UP = "Thanks, please add a changelog line for the loader fix as well"
CURRENT_TABLES = ("decision_outcomes", "outbox_successors", "map_unit_receipts",
                  "map_candidate_omissions", "map_turn_omissions")  # 010 and 012 (0.2.0)
WITHDRAWN = (fr.LONG[4][1], fr.LONG[5][1], fr.HEAD_TEXT, fr.CODEX_DIALOG[2][1])
NEIGHBOUR = fr.LONG[0][1]  # same chat as the withdrawn range, never withdrawn itself
CODEX_KEPT = fr.CODEX_DIALOG[0][1]  # another store whose transcript never changed
# (layout, change) -> the re-imported chat is withheld whole
CASES = {
    ("legacy", "insert"): True,  # the defect: turn numbers moved under the recorded range
    ("legacy", "append"): True,  # 0.1.0 cannot tell an append from a shift: conservative
    ("legacy", "none"): False,  # an unchanged rescan keeps one revision: exact, neighbours kept
    ("current", "append"): False,  # 0.2.0 moves ranges on re-import: an append keeps context
    ("current", "none"): False,
}


def _rows(state: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{state / 'blackboard.sqlite'}?mode=ro&immutable=1", uri=True)
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _change(path: Path, change: str) -> None:
    """Insert a turn ahead of the withdrawn range, append one, or keep the transcript."""
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    early = change == "insert"
    row.update(uuid=f"{change}-turn", type="user",
               timestamp="2026-01-02T09:59:00Z" if early else "2026-01-02T11:00:00Z",
               message={"role": "user", "content": OPENING if early else FOLLOW_UP})
    extra = json.dumps(row)
    lines = {"insert": [extra, *lines], "append": [*lines, extra], "none": lines}[change]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def _as_0_1_0(state: Path, recorded: list[tuple[Any, ...]]) -> None:
    """The board 0.1.0 leaves behind: no 010-012 tables, ranges exactly as recorded."""
    conn = sqlite3.connect(state / "blackboard.sqlite", isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM evidence_suppressions")
        conn.executemany("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, ?, ?, ?, ?, ?)", recorded)
        for table in CURRENT_TABLES:
            conn.execute(f'DROP TABLE "{table}"')
        conn.execute("DELETE FROM schema_migrations WHERE version > 9")
        conn.execute("COMMIT")
    finally:
        conn.close()


def _older_profile(tmp_path: Path, change: str) -> tuple[gd.Cli, Path, str, str,
                                                          list[tuple[Any, ...]]]:
    home = tmp_path / "old-root" / "home"
    transcript = fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.codex_rollout(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    old = gd.pull_cli(tmp_path / "old")
    _plan, run = gd.mode_a(old, home)
    assert run["status"] == "COMPLETED", run
    ids = dict(_rows(old.state_dir, "SELECT native_id, conv_id FROM conversations"))
    main, codex = ids[fr.SESSION_MAIN], ids[fr.SESSION_CODEX]
    decision = next(d for d, s, r in _rows(
        old.state_dir, "SELECT decision_id, statement, span_refs_json FROM decision_records")
        if "load_config" in s and main in r)
    old("suppress", "--evidence", f"{main}:4-5", "--reason", "PROJECT_STOPPED")
    old("suppress", "--evidence", f"{codex}:2-2")
    assert old("suppress", "--ids", decision)["applied"]["decisions_suppressed"] == 1
    recorded = _rows(old.state_dir, "SELECT conv_id, turn_start, turn_end, cohort, reason, "
                                    "suppressed_at FROM evidence_suppressions ORDER BY 1, 2, 3")
    _change(transcript, change)
    assert old("plan-run", "--root", str(home))["status"] == "FROZEN"
    return old, home, main, codex, recorded


@pytest.mark.parametrize(("layout", "change"), sorted(CASES))
def test_carry_after_an_older_profile_reimported_a_changed_transcript(
    tmp_path: Path, layout: str, change: str,
) -> None:
    old, home, main, codex, recorded = _older_profile(tmp_path, change)
    revisions = dict(_rows(old.state_dir, "SELECT conv_id, COUNT(DISTINCT source_revision) "
                                          "FROM run_evidence_pins GROUP BY conv_id"))
    assert revisions[main] == (1 if change == "none" else 2)  # what the re-import recorded
    assert revisions[codex] == 1  # its store did not change
    if layout == "legacy":
        _as_0_1_0(old.state_dir, recorded)
    whole = CASES[(layout, change)]

    target_home = tmp_path / "new-root" / "moved" / "home"
    shutil.copytree(home, target_home)
    new = gd.pull_cli(tmp_path / "new")
    plan = new("plan-run", "--root", str(target_home))
    assert plan["status"] == "FROZEN", plan
    before = _tree(old.state_dir)
    argv = ("carry-withdrawals", "--from-state", str(old.state_dir))
    preview = new(*argv)
    done = new(*argv, "--commit")
    again = new(*argv)
    assert _tree(old.state_dir) == before  # the older profile is never written

    # A whole hold replaces every block of the chat: it plus the codex range, else 3+.
    assert preview["target"]["additions"] == done["target"]["added"] >= (2 if whole else 3)
    assert again["target"]["additions"] == 0
    matched = done["matched"]
    assert done["source"]["range_blocks"] == 2 and done["source"]["tombstones"] >= 1
    assert done["absent"]["conversations"] == 0 and done["ambiguous"]["conversations"] == 0
    assert done["target"]["conservative_blocks"] == int(whole)
    if whole:  # every range of the re-imported chat; the unchanged codex range stays exact
        assert matched["ranges_exact"] == 1
        assert matched["ranges_withheld"] == matched["ranges_unanchored"] == matched["ranges"] - 1
    else:
        assert matched["ranges_withheld"] == 0 and matched["ranges_exact"] == matched["ranges"]
    cohorts = {c for (c,) in _rows(new.state_dir, "SELECT cohort FROM evidence_suppressions")}
    assert (cw.CONSERVATIVE_COHORT in cohorts) is whole

    seen = []
    for _ in range(50):
        lease = new("work", "claim", "--worker", "golden-carry")["lease"]
        if lease is None:
            break
        seen.append(json.dumps(lease))
    text = "\n".join(seen)
    assert seen and CODEX_KEPT in text
    for withdrawn in WITHDRAWN:
        assert withdrawn not in text, withdrawn
    assert (NEIGHBOUR in text) is not whole
    if change == "append":
        assert (FOLLOW_UP in text) is not whole
