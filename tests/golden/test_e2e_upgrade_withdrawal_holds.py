"""Golden upgrade of an older profile that re-read a transcript under a withdrawn decision.

The older profile is real: Mode A on synthetic sessions, then the owner withdraws a decision
whose evidence is one turn of the main session (``aitopsy suppress --ids``), a new transcript
inserts an opening turn ahead of that evidence and the profile is planned again. A build
before migration 013 kept the decision's recorded turn numbers, which now name the turn
before the withdrawn one; the board is returned to that state (0.1.0: migrations 001-009, a
0.2.0 candidate: 001-012) with its withdrawal rows exactly as the owner recorded them. The
current CLI reads it without migrating, upgrades it with an ordinary write command, hands
its work to a worker and carries its withdrawals into a fresh profile.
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

from aitopsy.board import carry_source as cs
from aitopsy.board import withdrawal_upgrade as wu
from aitopsy.domain.evidence import SpanRef

OPENING = "Before anything else, which Python version does the demo repo target"
UNDO_0_2_0 = (  # what migrations 010-012 added
    "DROP TABLE decision_outcomes",
    "DROP TABLE outbox_successors",
    "DROP INDEX idx_decisions_superseded_by",
    "DROP INDEX ix_canonical_docs_project",
    *(f"ALTER TABLE canonical_docs DROP COLUMN {column}" for column in (
        "project_key", "workspace", "route_id", "sink_kind", "destination", "destination_fp",
        "content_hash")),
    "DROP TABLE map_unit_receipts",
    "DROP TABLE map_candidate_omissions",
    "DROP TABLE map_turn_omissions",
)

pytestmark = pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 35),
                                reason="the older layouts need ALTER TABLE DROP COLUMN")


def _rows(state: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{state / 'blackboard.sqlite'}?mode=ro", uri=True)
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _insert_opening(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row.update(uuid="opening-turn", type="user", timestamp="2026-01-02T09:59:00Z",
               message={"role": "user", "content": OPENING})
    path.write_text("".join(f"{line}\n" for line in (json.dumps(row), *lines)),
                    encoding="utf-8")


def _as_older(state: Path, recorded: list[tuple[Any, ...]], layout: str) -> None:
    conn = sqlite3.connect(state / "blackboard.sqlite", isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM evidence_suppressions")
        conn.executemany("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, ?, ?, ?, ?, ?)", recorded)
        conn.execute("DROP TABLE outbox_privacy_retracts")
        conn.execute("DROP TABLE evidence_restrictions")
        conn.execute(f'DROP INDEX "{cs.UPGRADE_INDEX}"')
        conn.execute("DELETE FROM schema_migrations WHERE version >= 13")
        if layout == "0.1.0":
            for statement in UNDO_0_2_0:
                conn.execute(statement)
            conn.execute("DELETE FROM schema_migrations WHERE version > 9")
        conn.execute("COMMIT")
    finally:
        conn.close()
    for name in ("blackboard.sqlite", "projection.sqlite"):
        db = sqlite3.connect(state / name)
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        finally:
            db.close()


def _claims(cli: gd.Cli, worker: str) -> str:
    seen = []
    for _ in range(50):
        lease = cli("work", "claim", "--worker", worker)["lease"]
        if lease is None:
            break
        seen.append(json.dumps(lease))
    return "\n".join(seen)


@pytest.mark.parametrize("layout", ["0.1.0", "0.2.0-candidate"])
def test_upgrade_withholds_a_decision_whose_evidence_an_older_build_shifted(
    tmp_path: Path, layout: str,
) -> None:
    home = tmp_path / "old-root" / "home"
    transcript = fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.codex_rollout(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    old = gd.pull_cli(tmp_path / "old")
    _plan, run = gd.mode_a(old, home)
    assert run["status"] == "COMPLETED", run
    state = old.state_dir
    ids = dict(_rows(state, "SELECT native_id, conv_id FROM conversations"))
    main, codex = ids[fr.SESSION_MAIN], ids[fr.SESSION_CODEX]
    projects = dict(_rows(state, "SELECT conv_id, project_key FROM conversations"))
    decision, refs = next((d, json.loads(r)) for d, s, r in _rows(
        state, "SELECT decision_id, statement, span_refs_json FROM decision_records")
        if "load_config" in s and main in r)
    cited = sorted({SpanRef.parse(r).turn_start for r in refs if r.startswith(main + ":")})
    assert old("suppress", "--ids", decision, "--reason", "BIO_CORRECTION")[
        "applied"]["decisions_suppressed"] == 1
    recorded = _rows(state, "SELECT conv_id, turn_start, turn_end, cohort, reason, "
                            "suppressed_at FROM evidence_suppressions")
    assert not [r for r in recorded if r[0] == main]  # only the decision names main's turns
    _insert_opening(transcript)
    assert old("plan-run", "--root", str(home))["status"] == "FROZEN"
    _as_older(state, recorded, layout)
    texts = {i + 1: text for i, (_role, text) in enumerate(fr.LONG)}  # after the opening

    # Read-only commands never migrate: main is withheld whole in memory, codex is served.
    files = [state / "blackboard.sqlite", state / "projection.sqlite"]
    before = [_digest(f) for f in files]
    found = old("search", "loader", "--project", projects[main], "--max-lane", "private")
    assert "loader" not in json.dumps(found["results"]).lower()
    found = old("search", "retry decorator", "--project", projects[codex],
                "--max-lane", "private")
    assert "retry_with_backoff" in json.dumps(found["results"]) or "retry decorator" in (
        json.dumps(found["results"]).lower())
    for turn in cited:  # the withdrawn evidence where the older build left it
        moved = SpanRef.from_text(main, turn + 1, turn + 1, texts[turn + 1], 0,
                                  len(texts[turn + 1])).format()
        refused = old("show", moved, expect=6)
        assert refused["error"]["details"]["rule"] == "evidence.withdrawn"
    assert [_digest(f) for f in files] == before

    # The first write command upgrades the board: the hold is recorded before anything else.
    assert old("plan-run", "--root", str(home))["status"] == "FROZEN"
    held = _rows(state, "SELECT conv_id, turn_start, turn_end, reason FROM "
                        "evidence_suppressions WHERE cohort = ?", (wu.COHORT,))
    assert held == [(main, -1, -1, "BIO_CORRECTION")]
    seen = _claims(old, "golden-upgraded")
    for turn in cited:
        assert texts[turn + 1] not in seen
    assert fr.LONG[0][1] not in seen  # conservative: the whole chat is withheld

    # A fresh profile carries the upgraded profile's withdrawals and keeps codex available.
    target_home = tmp_path / "new-root" / "home"
    shutil.copytree(home, target_home)
    new = gd.pull_cli(tmp_path / "new")
    assert new("plan-run", "--root", str(target_home))["status"] == "FROZEN"
    sealed = _digest(files[0])
    done = new("carry-withdrawals", "--from-state", str(state), "--commit")
    assert _digest(files[0]) == sealed
    assert done["target"]["whole_blocks"] == 1 and done["target"]["conservative_blocks"] == 0
    carried = _claims(new, "golden-carry")
    assert fr.CODEX_DIALOG[0][1] in carried
    for turn in cited:
        assert texts[turn + 1] not in carried
    assert fr.LONG[0][1] not in carried
