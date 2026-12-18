"""Seeding accounts for fork prefixes and unusable segments; G0 halts only on real faults.

Synthetic archives, sessions and boards only; every plan uses an explicit empty root.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli
from test_lineage_cli import NEW, OLD, _chat, _zip
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.connection import connect
from aitopsy.board.migrate import migrate
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import VerificationError
from aitopsy.evidence.projection import open_projection
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import watchdog as wd
from aitopsy.pipeline.triage import FORK_PREFIX_REASON, _seed_fork_prefixes


def _plan(tmp_path: Path, *exclude: str, archive: Path | None = None
          ) -> tuple[Cli, dict[str, Any]]:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n'
                      '[sources]\nsegment_turns = 5\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    if archive is None:
        archive = _zip(tmp_path / "logs.zip", [_chat("gpt-fork", OLD, fork=NEW)])
    cli("import-export", str(archive))
    (tmp_path / "empty").mkdir()
    args = [a for pattern in exclude for a in ("--exclude", pattern)]
    return cli, cli("plan-run", "--root", str(tmp_path / "empty"), *args)


def _segments(tmp_path: Path, run_id: str | None = None) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    with closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        for conv, idx, lo, hi, state, of, reason in db.execute(
                "SELECT conv_id, segment_idx, turn_start, turn_end, state, lineage_of, reason "
                "FROM segment_ledger WHERE ? IS NULL OR run_id = ? ORDER BY conv_id, segment_idx",
                (run_id, run_id)):
            out.setdefault(conv, []).append((idx, lo, hi, state, of, reason))
    return out


def _fork_and_owner(tmp_path: Path) -> tuple[str, str]:
    with closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        (fork, meta), = db.execute("SELECT conv_id, metadata_json FROM conversations "
                                   "WHERE json_extract(metadata_json, '$.lineage') IS NOT NULL")
    return fork, json.loads(meta)["lineage"]["of"]


def test_wholly_shared_fork_segments_are_mapped_once_by_their_owner(tmp_path) -> None:
    _cli, plan = _plan(tmp_path)
    fork, owner = _fork_and_owner(tmp_path)
    segs = _segments(tmp_path)
    assert [s[3] for s in segs[owner]] == ["PENDING"] * 3
    assert segs[fork][0][3:] == ("EXCLUDED_DUPLICATE_PREFIX", owner, FORK_PREFIX_REASON)
    assert segs[fork][1][3:] == ("EXCLUDED_DUPLICATE_PREFIX", owner, FORK_PREFIX_REASON)
    assert segs[fork][2][3] == "PENDING"  # straddles the divergence: the new ending is mapped
    assert plan["seeded"]["fork_prefix"] == 2
    assert plan["accounting"]["segment_states"] == {"EXCLUDED_DUPLICATE_PREFIX": 2,
                                                    "PENDING": 4}


def test_an_excluded_owner_never_suppresses_the_only_eligible_copy(tmp_path) -> None:
    cli, _first = _plan(tmp_path)
    _fork, owner = _fork_and_owner(tmp_path)
    plan = cli("plan-run", "--root", str(tmp_path / "empty"), "--exclude", owner)
    segs = _segments(tmp_path, plan["plan_id"])
    assert {s[3] for s in segs[owner]} == {"EXCLUDED_USER"}
    fork = next(c for c in segs if c != owner)
    assert [s[3] for s in segs[fork]] == ["PENDING"] * 3  # the fork keeps its own copy
    assert "fork_prefix" not in plan["seeded"]


@dataclass
class _Seg:
    segment_idx: int
    turn_start: int
    turn_end: int


@dataclass
class _Overlap:
    of: str
    shared_turns: int


@dataclass
class _Label:
    lane: PrivacyLane
    project_id: str | None


@dataclass
class _Conv:
    conv_id: str
    segments: tuple[_Seg, ...]
    label: _Label
    lineage: _Overlap | None = None


def test_fork_chains_resolve_to_the_chat_that_actually_maps_the_range(tmp_path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrate(conn)
    conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                 "discovered_at) VALUES ('s', 'x', 'r', 'jsonl_dir', 'READY', 'n')")
    for cid in "abcd":
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id) VALUES "
                     "(?, 's', ?)", (cid, cid))
    ledger.create_run(conn, "r1", segment_turns=5)
    ledger.freeze_run(conn, "r1", [("a", 15), ("b", 15), ("c", 15), ("d", 15)])
    segs = tuple(_Seg(i, 5 * i, 5 * i + 5) for i in range(3))
    local = _Label(PrivacyLane.LOCAL_ONLY, "proj")
    convs = [_Conv("a", segs, local), _Conv("b", segs, local, _Overlap("a", 10)),
             _Conv("c", segs, local, _Overlap("b", 15)),
             _Conv("d", segs, _Label(PrivacyLane.PRIVATE, "proj"), _Overlap("a", 15))]
    assert _seed_fork_prefixes(conn, "r1", convs) == 5
    rows = {(c, i): (s, of) for c, i, s, of in conn.execute(
        "SELECT conv_id, segment_idx, state, lineage_of FROM segment_ledger")}
    assert rows[("b", 0)] == rows[("b", 1)] == ("EXCLUDED_DUPLICATE_PREFIX", "a")
    assert rows[("b", 2)] == ("PENDING", None)  # b diverges from a after turn 10
    assert rows[("c", 0)] == rows[("c", 1)] == ("EXCLUDED_DUPLICATE_PREFIX", "a")
    assert rows[("c", 2)] == ("EXCLUDED_DUPLICATE_PREFIX", "b")
    assert {rows[("d", i)] for i in range(3)} == {("PENDING", None)}  # other lane: kept
    conn.close()


def test_tool_only_and_hidden_only_segments_are_told_apart_from_empty(tmp_path) -> None:
    from aitopsy.pipeline.triage import (
        EMPTY_REASON,
        HIDDEN_ONLY_REASON,
        TOOL_ONLY_REASON,
        segment_content_reason,
    )

    conn = connect(tmp_path / "b.sqlite")
    migrate(conn)
    conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                 "discovered_at) VALUES ('s', 'x', 'r', 'jsonl_dir', 'READY', 'n')")
    conn.execute("INSERT INTO conversations (conv_id, store_id, native_id) VALUES ('c','s','c')")
    rows = [(0, "tool_call", "command"), (1, "tool_result", "tool_io"),
            (2, "assistant", "thinking"), (3, "harness_injected", "text"),
            (4, "human_typed", "text")]
    for turn, author, kind in rows:
        conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                     "message_kind, text_hash, char_len) VALUES (?, 'c', ?, ?, ?, 'h', 5)",
                     (f"e{turn}", turn, author, kind))
    assert segment_content_reason(conn, "c", 0, 2) == TOOL_ONLY_REASON
    assert segment_content_reason(conn, "c", 0, 3) == HIDDEN_ONLY_REASON
    assert segment_content_reason(conn, "c", 3, 4) == EMPTY_REASON
    assert segment_content_reason(conn, "c", 0, 5) is None
    conn.close()


# -- G0 -------------------------------------------------------------------------------
@pytest.fixture()
def g0(tmp_path: Path):
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = connect(paths.board_path)
    migrate(conn)
    proj = open_projection(tmp_path / "projection.sqlite")
    yield conn, proj
    proj.close()
    conn.close()


def test_g0_warns_but_never_halts_on_missing_optional_thinking(g0) -> None:
    conn, proj = g0
    _seed_board(conn, proj, "2026-03-01", 210)
    proj.commit()
    conn.commit()
    metrics = wd.check_ingest_health(conn, proj, "r1")
    assert metrics["thinking_events"] == 0 and metrics["thinking_capable_events"] == 210
    assert any(w.startswith("W0_thinking_absent") for w in metrics["warnings"])
    status = conn.execute("SELECT status FROM watchdog_events WHERE gate = 'G0'").fetchone()[0]
    assert status == "WARNED"
    assert conn.execute("SELECT status FROM runs WHERE run_id = 'r1'").fetchone()[0] != "FAILED"


def test_g0_counts_only_this_runs_events(g0) -> None:
    conn, proj = g0
    _seed_board(conn, proj, "2026-03-01", 30)
    conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, harness) VALUES "
                 "('other', 'st1', 'other', 'claude_code')")
    for i in range(300):
        conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                     "message_kind, text_hash, char_len) VALUES (?, 'other', ?, 'assistant', "
                     "'thinking', 'h', 9)", (f"x{i}", i))
    conn.commit()
    proj.commit()
    metrics = wd.check_ingest_health(conn, proj, "r1")
    assert metrics["thinking_events"] == 0 and metrics["thinking_capable_events"] == 30


def _leaky(row: dict[str, Any]):
    def render(view):
        from aitopsy.pipeline.map_view import render_map_turns

        return [*render_map_turns(view), dict(row)]
    return render


@pytest.mark.parametrize(("row", "violation"), [
    ({"turn": 0, "author": "system", "quotable": True, "text": "x"}, "W0_system_zero"),
    ({"turn": 0, "author": "human_typed", "quotable": True, "text": "nope",
      "char_start": 3}, "W0_render_integrity"),
    ({"turn": 0, "author": "tool_result", "quotable": False, "summary": "y" * 1700},
     "W0_tool_compaction"),
    ({"turn": 0, "author": "assistant", "quotable": True, "text": "I co-founded Northpine."},
     "W0_profile_egress"),
])
def test_g0_halts_on_real_egress_or_integrity_faults(g0, monkeypatch, row, violation) -> None:
    conn, proj = g0
    _seed_board(conn, proj, "2026-03-01", 30)
    conn.commit()
    proj.commit()
    monkeypatch.setattr(wd, "render_map_turns", _leaky(row))
    with pytest.raises(VerificationError, match=violation):
        wd.check_ingest_health(conn, proj, "r1")
    assert conn.execute("SELECT status FROM runs WHERE run_id = 'r1'").fetchone()[0] == "FAILED"


def test_g0_still_halts_on_corpus_decoding_failures(g0) -> None:
    conn, proj = g0
    _seed_board(conn, proj, "2026-03-01", 30)
    conn.execute("UPDATE chat_ledger SET state = 'UNPARSEABLE' WHERE conv_id IN "
                 "('c-000', 'c-001')")
    conn.commit()
    proj.commit()
    with pytest.raises(VerificationError, match="W0_corpus_health"):
        wd.check_ingest_health(conn, proj, "r1")


def test_g0_samples_across_projects(g0) -> None:
    conn, proj = g0
    _seed_board(conn, proj, "2026-03-01", 30)
    conn.execute("UPDATE segment_ledger SET pinned_project = 'p2' WHERE conv_id >= 'c-025'")
    conn.commit()
    proj.commit()
    sample = wd._g0_sample(conn, "r1")
    assert {p for _c, _s, p in sample[:2]} == {"p2", "proj-demo-12345678"}
    assert LedgerState.PENDING.value == "PENDING"
