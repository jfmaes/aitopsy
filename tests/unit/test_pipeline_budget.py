"""Token/USD budgets, pilot sampling, oversize splitting, metering and hard caps."""

from __future__ import annotations

import itertools
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_pipeline_runner import LONG, SESSION_A, SESSION_B, SHORT, MockBackend, _session

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.errors import BudgetExceededError, PolicyBlockedError, UsageError, exit_code_for
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import budget, execute_run, ingest, plan_run
from aitopsy.pipeline.triage import freeze_and_seed


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, AppPaths, Path]]:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-demo"
    _session(proj / f"{SESSION_A}.jsonl", SESSION_A, LONG)
    _session(proj / f"{SESSION_B}.jsonl", SESSION_B, SHORT)
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, home
    conn.close()


def _states(conn: sqlite3.Connection, run_id: str) -> dict[str, str]:
    return {f"{r[0]}/{r[1]}": r[2] for r in conn.execute(
        "SELECT conv_id, segment_idx, state FROM segment_ledger WHERE run_id = ? "
        "ORDER BY conv_id, segment_idx", (run_id,))}


def _long_conv(conn: sqlite3.Connection, run_id: str) -> str:
    return conn.execute(
        "SELECT conv_id FROM segment_ledger WHERE run_id = ? ORDER BY char_count DESC",
        (run_id,)).fetchone()[0]


def test_resolve_caps_defaults_and_overrides() -> None:
    pull = config_from_mapping({"inference": {"mode": "work_pull"}})
    assert budget.resolve_caps(pull, "fast").max_tokens == budget.DEFAULT_FAST_CAP_TOKENS
    assert budget.resolve_caps(pull, "deep").max_tokens == 0  # deep stays uncapped
    assert budget.resolve_caps(AitopsyConfig(), "fast").max_tokens == 0  # unmetered mode
    caps = budget.resolve_caps(pull, "fast", max_tokens_per_run=1234, budget_usd=2.5, pilot=True)
    assert (caps.max_tokens, caps.budget_usd, caps.pilot, caps.pilot_fraction) == (
        1234, 2.5, True, 0.03)
    with pytest.raises(UsageError):
        budget.resolve_caps(pull, "fast", max_tokens_per_run=-1)


def test_plan_admits_highest_signal_first_and_defers_tail(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home], max_tokens_per_run=2000)
    run_id = plan["run_id"]
    states = _states(conn, run_id)
    long_unit = f"{_long_conv(conn, run_id)}/0"
    assert states[long_unit] == "PENDING"  # higher Stage-0 signal ranked first
    assert sorted(states.values()) == ["EXCLUDED_BUDGET_DEFERRED", "PENDING"]
    assert plan["budget"]["deferred_budget"] == 1 and plan["budget"]["admitted"] == 1
    assert plan["accounting"]["UNACCOUNTED"] == 2 and plan["estimates"]["packs"] == 1
    stored = json.loads(conn.execute("SELECT budget_json FROM runs").fetchone()[0])
    assert stored["max_tokens"] == 2000
    est = conn.execute("SELECT est_tokens FROM work_packs").fetchone()[0]
    assert 0 < est <= int(2000 * (1 - budget.HEADROOM))
    reason = conn.execute("SELECT reason FROM segment_ledger WHERE state = "
                          "'EXCLUDED_BUDGET_DEFERRED'").fetchone()[0]
    assert reason.startswith("budget:")


def test_pilot_samples_high_signal_slice(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home], pilot=True)
    assert plan["budget"]["deferred_pilot"] == 1 and plan["budget"]["pilot"] is True
    deferred = conn.execute("SELECT reason FROM segment_ledger WHERE state = "
                            "'EXCLUDED_BUDGET_DEFERRED'").fetchall()
    assert [r[0] for r in deferred] == ["pilot: outside the high-signal sample"]


class GreedyBackend(MockBackend):
    """Honest map answers that report (and therefore meter) a huge token bill."""

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        out = super().complete(request)
        return InferenceResponse(out.cache_key, out.payload, input_tokens=5000,
                                 output_tokens=10, cost_usd=0.25)


def test_metered_overrun_of_hard_cap_raises_policy_blocked(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home], max_tokens_per_run=2000)
    with pytest.raises(BudgetExceededError) as err:
        execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"],
                    backend=GreedyBackend())
    assert isinstance(err.value, PolicyBlockedError) and exit_code_for(err.value) == 6
    row = conn.execute("SELECT tokens_spent, cost_spent_usd FROM runs").fetchone()
    assert tuple(row) == (5010, 0.25)
    states = _states(conn, plan["run_id"])
    assert states[f"{_long_conv(conn, plan['run_id'])}/0"] == "MAPPED_SIGNAL"  # paid work kept


def test_runtime_admission_defers_over_budget_pack(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home], max_tokens_per_run=2000)
    budget.charge(conn, plan["run_id"], tokens=1000)
    backend = MockBackend()
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"], backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert backend.calls["map.v1"] == 0 and out["map"]["budget_deferred_units"] == 1
    assert set(_states(conn, plan["run_id"]).values()) == {"EXCLUDED_BUDGET_DEFERRED"}
    assert out["verify"]["accounting"]["UNACCOUNTED"] == 0


def test_metered_backend_records_real_usage(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"],
                      backend=GreedyBackend())
    assert out["status"] == "COMPLETED" and out["usage"]["tokens_spent"] >= 5010
    caps = budget.BudgetCaps(max_tokens=1)
    metered = budget.MeteredBackend(GreedyBackend(), conn, plan["run_id"], caps)
    with pytest.raises(BudgetExceededError):  # cap already spent: refuse before calling
        metered.complete(InferenceRequest("k", "map.v1/p1", "m", (), "map.v1"))


def test_split_oversized_resegments_at_freeze(env) -> None:
    conn, paths, home = env
    cfg = AitopsyConfig()
    ledger.create_run(conn, "rs", segment_turns=cfg.sources.segment_turns)
    result = ingest(conn, paths, cfg, roots=[home], run_id="rs")
    freeze_and_seed(conn, "rs", result, cfg)
    conv = _long_conv(conn, "rs")
    before = conn.execute("SELECT char_count, pinned_lane, source_rev FROM segment_ledger "
                          "WHERE run_id = 'rs' AND conv_id = ?", (conv,)).fetchone()
    assert before[0] > 300 and before[1] == "local_only" and before[2]
    added = budget.split_oversized(conn, "rs", 300)
    rows = conn.execute("SELECT segment_idx, turn_start, turn_end, char_count, pinned_lane, "
                        "source_rev, state FROM segment_ledger WHERE run_id = 'rs' AND "
                        "conv_id = ? ORDER BY segment_idx", (conv,)).fetchall()
    assert added == len(rows) - 1 and len(rows) > 1
    assert rows[0][1] == 0 and rows[-1][2] == len(LONG)
    assert all(a[2] == b[1] for a, b in itertools.pairwise(rows))  # contiguous
    assert all(r[3] <= 300 or r[2] - r[1] == 1 for r in rows)
    assert {(r[4], r[5], r[6]) for r in rows} == {("local_only", before[2], "PENDING")}
    assert sum(r[3] for r in rows) == before[0]
    count = conn.execute("SELECT segment_count FROM chat_ledger WHERE run_id = 'rs' AND "
                         "conv_id = ?", (conv,)).fetchone()[0]
    assert count == len(rows) and ledger.accounting(conn, "rs").unaccounted_segments == len(
        rows) + 1
