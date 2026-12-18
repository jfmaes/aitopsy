"""D6 utilization: canonical scopes, global collapse, support gates, D16 valuation, prose-safe
rule commands, OPEN refresh, and ``proposals compact``."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aitopsy.board import interventions as iv
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.tier0 import persist_proposals
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.utilization.compact import compact_proposals
from aitopsy.utilization.project_scope import (
    EPHEMERAL,
    EXCLUDED,
    ScopeResolver,
    canonical_scope,
    worktree_repo,
)
from aitopsy.utilization.rule_sources import command_pattern, is_executable, predicates_from_text
from aitopsy.utilization.scoring import rank_proposals


def test_canonical_scope_collapses_worktrees_twins_and_drops_noise() -> None:
    assert canonical_scope("sample-site-1111aaaa") == canonical_scope("sample-site-2222bbbb") == (
        "sample-site")
    assert worktree_repo("/home/user/.t3/worktrees/aitopsy/t3-1a2b") == "aitopsy"
    assert worktree_repo("/home/user/src/aitopsy-wt/feature-x") == "aitopsy"
    assert worktree_repo("/home/user/src/aitopsy/.worktrees/fix") == "aitopsy"
    assert canonical_scope("t3-1a2b-1234abcd",
                           workspace="/home/user/.t3/worktrees/aitopsy/t3-1a2b") == "aitopsy"
    assert canonical_scope("agent7-refactor-1234abcd") == EXCLUDED
    assert canonical_scope("ws-1a2b3c4d-1234abcd") == EPHEMERAL
    assert canonical_scope("0123456789abcdef0123456789abcdef-1234abcd") == EPHEMERAL
    matcher = RestrictedMatcher.with_terms(["clientco"])
    assert canonical_scope("clientco-app-1234abcd", matcher=matcher) == EXCLUDED
    assert canonical_scope("__unknown__:st1") == "__unknown__:st1"
    assert canonical_scope(None) is None and canonical_scope("global") is None
    resolver = ScopeResolver({"t3-1a2b-1234abcd": "/home/user/.t3/worktrees/aitopsy/t3-1a2b"})
    assert resolver("t3-1a2b-1234abcd") == "aitopsy"


def _event(fid: str, detector: DetectorId, conv: str, payload: dict[str, Any],
           episode: str | None = None) -> FrictionEvent:
    return FrictionEvent(fid, detector, conv, 0.7, episode,
                         span_ref=SpanRef.parse(f"{conv}:0-0#0-4@0000abcd"), payload=payload)


def test_scoring_global_collapse_support_gate_and_corpus_d16() -> None:
    d1 = [_event(f"a{i}", DetectorId.D1, f"c{i}",
                 {"command": "ls", "project_key": f"p{i}-1234abcd"}) for i in range(3)]
    ranked = [r for r in rank_proposals(d1) if r.proposal.detector is DetectorId.D1]
    assert len(ranked) == 1 and "[" not in ranked[0].proposal.title  # one global proposal
    lone = [_event("s1", DetectorId.D2, "c1", {"kind": "REPEATED_WORKFLOW_MANUAL",
                                               "prompt": "release", "project_key": "r-1234abcd"})]
    assert rank_proposals(lone) == []  # a 1-session skill is never proposed
    twins = [_event(f"t{i}", DetectorId.D2, f"c{i}",
                    {"kind": "REPEATED_WORKFLOW_MANUAL", "prompt": "release",
                     "project_key": f"r-{i}234abcd"}, episode=f"e{i}") for i in range(3)]
    assert len(rank_proposals(twins)) == 1  # path-hash twins of one repo pool together
    d16 = [_event("d", DetectorId.D16, "c1", {"feature": "unused_mcp:x", "corpus_sessions": 40,
                                              "actuator": "A7"})]
    single = [_event("d", DetectorId.D16, "c1", {"feature": "unused_mcp:x", "actuator": "A7"})]
    assert rank_proposals(d16)[0].score > rank_proposals(single)[0].score
    assert rank_proposals(d16)[0].support_sessions == 40


def test_rule_commands_need_executable_structure() -> None:
    assert is_executable("git push --force") and is_executable("orsub", "never invoke ")
    assert is_executable("--no-verify") and not is_executable("SECRET_NAME")
    assert not is_executable("config.toml") and not is_executable("orsub")
    prose = "- never send RESTRICTED (`CLIENTX`, `projy`) content or `RETIRED` spaces anywhere\n"
    assert predicates_from_text(prose) == []
    preds = predicates_from_text("- Never run `git push --force` on main\n")
    assert preds and preds[0].commands == ("git push --force",)


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'x', 'r', 'd', 'READY', 'n')")
        for i, project in enumerate(("repo-1234abcd", "repo-5678abcd", "agent3-x-1234abcd",
                                     "ws-1a2b3c4d-1234abcd", "solo-1234abcd")):
            conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key) "
                         "VALUES (?, 'st', ?, ?)", (f"c{i}", f"c{i}", project))
    yield conn
    conn.close()


def _seed(conn: sqlite3.Connection, pid: str, detector: str, actuator: str,
          events: list[FrictionEvent], *, rank: float = 1.0, status: str = "OPEN") -> None:
    for event in events:
        iv.record_friction(conn, event)
    refs = json.dumps([e.span_ref.format() for e in events if e.span_ref])
    with immediate(conn):
        conn.execute(
            "INSERT INTO utilization_proposals (proposal_id, detector_id, actuator_id, title, "
            "opportunity_predicate, target_metric, guardrail_metric, context_token_cost, "
            "evidence_json, status, rank_score, created_at, updated_at) VALUES "
            "(?, ?, ?, ?, 'p', 't', 'g', 0, ?, ?, ?, ?, 'n')",
            (pid, detector, actuator, pid, refs, status, rank, pid))


def _ev(i: int, conv: str, detector: DetectorId, payload: dict[str, Any]) -> FrictionEvent:
    return FrictionEvent(f"fx-{conv}-{detector.value}-{i}", detector, conv, 0.6, None,
                         span_ref=SpanRef.parse(f"{conv}:{i}-{i}#0-4@0000abc{i}"),
                         payload=payload)


def test_proposals_compact_supersedes_noise_and_keeps_history(board, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cmd = {"command": "make test"}
    _seed(board, "pr-best", "D10", "A5", [_ev(0, "c0", DetectorId.D10,
                                              {**cmd, "project_key": "repo-1234abcd"})], rank=5)
    _seed(board, "pr-dup", "D10", "A5", [_ev(1, "c1", DetectorId.D10,
                                             {**cmd, "project_key": "repo-5678abcd"})], rank=2)
    _seed(board, "pr-agent", "D10", "A5", [_ev(2, "c2", DetectorId.D10,
                                               {**cmd, "project_key": "agent3-x-1234abcd"})])
    _seed(board, "pr-ws", "D10", "A5", [_ev(3, "c3", DetectorId.D10,
                                            {**cmd, "project_key": "ws-1a2b3c4d-1234abcd"})])
    _seed(board, "pr-oneoff", "D11", "A3", [_ev(4, "c4", DetectorId.D11,
                                                {"command": "npm run build"})])
    prose = {"rule_id": "ws-0123456789", "pattern": command_pattern("CLIENTX")}
    _seed(board, "pr-prose", "D12", "A5", [_ev(5, "c4", DetectorId.D12, prose)])
    _seed(board, "pr-applied", "D11", "A3", [_ev(6, "c4", DetectorId.D11,
                                                 {"command": "x"})], status="APPLIED")
    iv.start_intervention(board, "iv-1", "pr-applied", opportunity_signature="p")
    evidence_before = dict(board.execute(
        "SELECT proposal_id, evidence_json FROM utilization_proposals").fetchall())
    ctx = SimpleNamespace(paths=resolve_paths(state_dir=tmp_path / "state",
                                              config=tmp_path / "c.toml", env={}),
                          config=AitopsyConfig())
    dry = compact_proposals(board, ctx, dry_run=True, preview_check=False)
    assert dry["open_after"] == dry["open_before"] == 6  # a dry run writes nothing
    out = compact_proposals(board, ctx, preview_check=False)
    reasons = out["superseded_ids"]
    assert reasons["pr-dup"] == "duplicate_of:pr-best"
    assert reasons["pr-agent"] == "excluded_scope" and reasons["pr-ws"] == "ephemeral_scope"
    assert reasons["pr-oneoff"] == "unsupported_one_off"
    assert reasons["pr-prose"] == "non_executable_rule"
    assert "pr-best" not in reasons and out["open_after"] == 1
    status = dict(board.execute("SELECT proposal_id, status FROM utilization_proposals"))
    assert status["pr-applied"] == "APPLIED" and status["pr-best"] == "OPEN"
    assert dict(board.execute("SELECT proposal_id, evidence_json FROM utilization_proposals")
                ) == evidence_before  # I10 evidence untouched
    assert board.execute("SELECT COUNT(*) FROM interventions").fetchone()[0] == 1
    assert out["friction_deleted"] == 1  # the restricted agent-scope event, uncited now
    # A repo-scoped hook proposal with no rule/pattern and no known root fails to compile
    # against the cwd: inconclusive (reported as unrooted), never a reason to drop it.
    again = compact_proposals(board, ctx, preview_check=True)
    assert again["preview"]["checked"] == 1 and again["superseded"] == {}
    assert again["preview"]["unrooted"][0]["proposal_id"] == "pr-best"
    # With a known target root the same compile failure supersedes it as dead weight.
    with immediate(board):
        board.execute("UPDATE friction_events SET payload_json = json_set(payload_json, "
                      "'$.target_root', ?) WHERE detector_id = 'D10'", (str(tmp_path),))
    final = compact_proposals(board, ctx, preview_check=True)
    assert final["superseded"] == {"preview_failed": 1} and final["open_after"] == 0
    assert final["preview"]["failed"][0]["proposal_id"] == "pr-best"
    assert not list(tmp_path.glob(".claude/**/*"))  # the preview never writes a target


def test_tier0_does_not_rescan_all_events_per_proposal(board) -> None:
    class Events(list[FrictionEvent]):
        passes = 0

        def __iter__(self) -> Iterator[FrictionEvent]:
            self.passes += 1
            return super().__iter__()

    events = Events(_ev(i, "c0", DetectorId.D10, {"command": f"make target-{i}"})
                    for i in range(8))
    proposals = persist_proposals(board, events)
    assert len(proposals) == 8
    assert events.passes <= 3


def test_tier0_refreshes_open_rows_in_place(board) -> None:
    events = [_ev(i, "c0", DetectorId.D10, {"command": "make lint"}) for i in range(2)]
    persist_proposals(board, events[:1])
    (pid, ev1, score1) = board.execute(
        "SELECT proposal_id, evidence_json, rank_score FROM utilization_proposals").fetchone()
    persist_proposals(board, events)
    ev2, score2 = board.execute("SELECT evidence_json, rank_score FROM utilization_proposals "
                                "WHERE proposal_id = ?", (pid,)).fetchone()
    assert len(json.loads(ev2)) == 2 > len(json.loads(ev1)) and score2 > score1
    with immediate(board):
        board.execute("UPDATE utilization_proposals SET status = 'REJECTED'")
    persist_proposals(board, [*events, _ev(9, "c0", DetectorId.D10, {"command": "make lint"})])
    assert len(json.loads(board.execute(
        "SELECT evidence_json FROM utilization_proposals").fetchone()[0])) == 2  # history kept


def test_compaction_builds_the_scope_resolver_once(board, tmp_path, monkeypatch) -> None:
    from aitopsy.utilization import project_scope

    monkeypatch.chdir(tmp_path)
    for i in range(9):  # _ev's span hash is 8 hex chars: single-digit ids only
        _seed(board, f"pr-{i}", "D10", "A5", [_ev(i, f"c{i}", DetectorId.D10,
                                                  {"command": "make test",
                                                   "project_key": f"repo{i}-1234abcd"})])
    calls: list[int] = []
    real = project_scope.ScopeResolver.from_board.__func__

    def counting(cls, conn, matcher=None):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(cls, conn, matcher)

    monkeypatch.setattr(project_scope.ScopeResolver, "from_board", classmethod(counting))
    ctx = SimpleNamespace(paths=resolve_paths(state_dir=tmp_path / "state",
                                              config=tmp_path / "c.toml", env={}),
                          config=AitopsyConfig())
    out = compact_proposals(board, ctx, dry_run=True, preview_check=False)
    assert out["open_before"] == 9
    assert len(calls) <= 2  # independent of the backlog size (was one per proposal)
