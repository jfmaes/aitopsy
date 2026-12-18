"""Plans, claims and repacks are estimated for the reader that actually receives the work.

Synthetic, fictional statements only. A conversation mixes one technical fact with many
profile-like statements that only an explicitly private worker may read. Planning measures
units as the configured worker will see them (``estimates.reader``); every claim, pull or
direct, renders the pack again for the worker that actually takes it and admits *that*
estimate. A worker-trust upgrade after planning never leases over the cap, a downgrade
never receives (or learns the size of) the withheld turns, and old plans, tail packs and
repacks are re-checked at the claim. Admission, packing and the plan estimates render each
unit once and reuse that summary only while no other connection changed either store;
the G0 watchdog keeps its own independent rendering.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli, answer_pack
from test_pipeline_runner import MockBackend

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import open_projection
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    budget,
    claim_work,
    execute_run,
    ingest,
    plan_run,
    submit_work,
    watchdog,
)
from aitopsy.pipeline import pack_builder as packs
from aitopsy.pipeline.delta_sources import private_profile_reader
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.map_view import map_char_len, render_map_turns
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.suppress import SuppressRequest, suppress
from aitopsy.pipeline.triage import UnitView, freeze_and_seed
from aitopsy.pipeline.worker import reader_for

PROFILES = 24
MARK = "Fernwick"


def fact(n: int) -> str:
    return (f"Set the database connection pool timeout in src/cache{n}.py to 30 seconds before "
            "retrying failed requests during staging deployments.")


def profile(n: int, i: int) -> str:
    return (f"I previously worked at {MARK}{n}{i:02d} as an employee on the summer inventory "
            "programme for the main warehouse and helped review the interim purchasing plan "
            "before the tooling was moved to the new office.")


def _session(home: Path, n: int, *, profiles: int = PROFILES, project: str | None = None) -> str:
    sid = f"00000000-0000-4000-8000-{n:012d}"
    cwd = home.parent / "work" / (project or f"repo{n}")
    cwd.mkdir(parents=True, exist_ok=True)
    texts = [fact(n), *(profile(n, i) for i in range(profiles))]
    rows = [{"type": "user", "uuid": f"u{n}-{i}", "sessionId": sid, "cwd": str(cwd),
             "timestamp": f"2026-03-{n:02d}T10:{i // 60:02d}:{i % 60:02d}Z",
             "message": {"role": "user", "content": text}} for i, text in enumerate(texts)]
    log = home / ".claude" / "projects" / f"-repo{n}" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return sid


def _pull(lane: str) -> AitopsyConfig:
    return config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": lane}})


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, AppPaths, Path]]:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, tmp_path / "home"
    conn.close()


def _views(conn: sqlite3.Connection, paths: AppPaths, row: sqlite3.Row,
           reader: str) -> list[UnitView]:
    proj = open_run_projection(paths)
    try:
        return packs.pack_views(conn, proj, row, reader_lane=reader)
    finally:
        proj.close()


def _live_packs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM work_packs WHERE state IN ('PENDING', 'LEASED') "
                        "ORDER BY created_at, pack_id").fetchall()


def _segments(conn: sqlite3.Connection, run_id: str) -> list[tuple[str, str]]:
    return [(str(r[0]), str(r[1] or "")) for r in conn.execute(
        "SELECT state, reason FROM segment_ledger WHERE run_id = ? ORDER BY conv_id",
        (run_id,))]


def _conv(conn: sqlite3.Connection, sid: str) -> str:
    return str(conn.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                            (sid,)).fetchone()[0])


def _shown(lease: dict[str, Any]) -> list[str]:
    units = parse_data_block(lease["messages"][-1]["content"])["units"]
    return [str(r.get("text") or "") for u in units for r in u["turns"]]


# -- who reads ---------------------------------------------------------------------------
@pytest.mark.parametrize(("inference", "privacy", "reader"), [
    ({"mode": "work_pull", "worker_lane": "private"}, {}, "private"),
    ({"mode": "work_pull", "worker_lane": "local_only"}, {}, "local_only"),
    ({"mode": "work_pull", "worker_lane": "cloud"}, {}, "local_only"),
    ({"mode": "openai_compat", "endpoint": "http://127.0.0.1:8099/v1"}, {}, "local_only"),
    ({"mode": "openai_compat", "endpoint": "http://127.0.0.1:8099/v1"},
     {"private_backend": "http://127.0.0.1:8099/v1"}, "private"),
    ({"mode": "none"}, {"private_backend": "http://127.0.0.1:8099/v1"}, "local_only"),
])
def test_planned_reader_is_the_shared_private_profile_predicate(inference, privacy,
                                                                 reader) -> None:
    config = config_from_mapping({"inference": inference, "privacy": privacy})
    assert reader_for(config) == reader
    assert (reader == "private") is private_profile_reader(config)  # cursors agree


def test_an_actual_backend_reads_with_its_own_lane() -> None:
    trusting = _pull("private")
    assert reader_for(trusting, SimpleNamespace(lane=PrivacyLane.LOCAL_ONLY)) == "local_only"
    assert reader_for(_pull("local_only"), SimpleNamespace(lane=PrivacyLane.PRIVATE)) == "private"
    assert reader_for(trusting, SimpleNamespace(lane="cloud")) == "cloud"
    for unknown in ("bogus", None):  # never widened: an unknown lane is an ordinary reader
        assert reader_for(trusting, SimpleNamespace(lane=unknown)) == "local_only"


# -- planning ----------------------------------------------------------------------------
@pytest.mark.parametrize(("lane", "label"), [("local_only", "ordinary"), ("private", "private")])
def test_plan_estimates_what_the_configured_worker_receives(env, lane, label) -> None:
    conn, paths, home = env
    _session(home, 1)
    config = _pull(lane)
    plan = plan_run(conn, paths, config, roots=[home])
    assert plan["estimates"]["reader"] == label
    (row,) = _live_packs(conn)
    ordinary = _views(conn, paths, row, "local_only")
    private = _views(conn, paths, row, "private")
    assert packs.pack_est_tokens(ordinary) < packs.pack_est_tokens(private)
    seen = private if lane == "private" else ordinary
    assert int(row["est_tokens"]) == packs.pack_est_tokens(seen)
    assert plan["estimates"]["input_tokens"] == map_char_len(seen[0]) // 4 + 700
    rendered = json.dumps(render_map_turns(seen[0]))
    assert fact(1) in rendered and (MARK in rendered) is (lane == "private")


# -- pull claims -------------------------------------------------------------------------
def test_upgrade_after_planning_never_leases_over_the_cap(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    plan = plan_run(conn, paths, _pull("local_only"), roots=[home], max_tokens_per_run=2000)
    run_id = plan["run_id"]
    assert plan["budget"]["admitted"] == 1  # fits the ordinary reader it was planned for
    assert claim_work(conn, paths, _pull("private"), worker_id="w", run_id=run_id) is None
    ((state, reason),) = _segments(conn, run_id)
    assert state == "EXCLUDED_BUDGET_DEFERRED" and reason.startswith("budget:")
    assert ledger.accounting(conn, run_id).unaccounted_segments == 0
    assert budget.spent(conn, run_id) == (0, 0.0)


def test_upgrade_with_room_leases_and_charges_the_true_estimate(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    run_id = plan_run(conn, paths, _pull("local_only"), roots=[home],
                      max_tokens_per_run=8000)["run_id"]
    planned = int(_live_packs(conn)[0]["est_tokens"])
    private = _pull("private")
    lease = claim_work(conn, paths, private, worker_id="w", run_id=run_id)
    assert lease is not None
    row = packs.pack_row(conn, token=lease["lease_id"])
    true_est = packs.pack_est_tokens(_views(conn, paths, row, "private"))
    assert lease["est_tokens"] == int(row["est_tokens"]) == true_est > planned
    shown = _shown(lease)
    assert sum(MARK in text for text in shown) == PROFILES and fact(1) in shown
    reply = submit_work(conn, paths, private, lease_id=lease["lease_id"],
                        submission=answer_pack(lease))
    assert reply["accepted"], reply
    assert budget.spent(conn, run_id)[0] == true_est  # no usage reported: the bound estimate


def test_downgrade_never_sends_or_sizes_the_withheld_turns(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    run_id = plan_run(conn, paths, _pull("private"), roots=[home])["run_id"]
    planned = int(_live_packs(conn)[0]["est_tokens"])
    lease = claim_work(conn, paths, _pull("local_only"), worker_id="w", run_id=run_id)
    assert lease is not None
    assert MARK not in json.dumps(lease) and fact(1) in _shown(lease)
    row = packs.pack_row(conn, token=lease["lease_id"])
    ordinary = packs.pack_est_tokens(_views(conn, paths, row, "local_only"))
    assert lease["est_tokens"] == int(row["est_tokens"]) == ordinary < planned


@pytest.mark.parametrize(("cap", "leased"), [(2000, False), (8000, True)])
def test_old_plans_and_unsized_packs_are_rechecked_at_the_claim(env, cap, leased) -> None:
    conn, paths, home = env
    _session(home, 1)
    run_id = plan_run(conn, paths, _pull("local_only"), roots=[home],
                      max_tokens_per_run=cap)["run_id"]
    # A plan from before reader-aware estimates, and a pack created without one (tail).
    conn.execute("UPDATE runs SET plan_json = json_remove(plan_json, '$.estimates.reader')")
    conn.execute("UPDATE work_packs SET est_tokens = 0")
    conn.commit()
    assert budget.planned_reader(conn, run_id) is None
    lease = claim_work(conn, paths, _pull("private"), worker_id="w", run_id=run_id)
    assert (lease is not None) is leased
    if lease is None:
        assert _segments(conn, run_id)[0][0] == "EXCLUDED_BUDGET_DEFERRED"
        return
    row = packs.pack_row(conn, token=lease["lease_id"])
    assert lease["est_tokens"] == int(row["est_tokens"]) == packs.pack_est_tokens(
        _views(conn, paths, row, "private")) <= cap


def test_bound_estimates_are_fenced_and_budget_requeues_are_free(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    run_id = plan_run(conn, paths, _pull("local_only"), roots=[home])["run_id"]
    lease = claim_work(conn, paths, _pull("local_only"), worker_id="w", run_id=run_id)
    row = packs.pack_row(conn, token=lease["lease_id"])
    stale = {**dict(row), "fence": int(row["fence"]) + 1}
    assert not packs.bind_estimate(conn, stale, 99_999)
    assert not packs.requeue_for_budget(conn, stale, 99_999, reason="budget: test")
    assert int(packs.pack_row(conn, pack_id=row["pack_id"])["est_tokens"]) == lease["est_tokens"]
    assert packs.requeue_for_budget(conn, row, 4321, reason="budget: wait for in-flight")
    again = packs.pack_row(conn, pack_id=row["pack_id"])
    assert (again["state"], int(again["attempts"]), int(again["est_tokens"])) == (
        "PENDING", 0, 4321)
    assert _segments(conn, run_id)[0][0] == "RETRY_PENDING"


# -- direct backends ---------------------------------------------------------------------
class PrivateBackend(MockBackend):
    """A private-lane double answering each map pack with its first typed sentence."""

    backend_id = "private-double"

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema != "map.v1":
            return super().complete(request)
        self.calls[request.response_schema] += 1
        pack = {"messages": list(request.messages), "pack_id": "direct"}
        return InferenceResponse(request.cache_key, answer_pack(pack))


def test_direct_backend_admits_the_estimate_of_its_own_reader(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    config = AitopsyConfig()  # planned for an ordinary reader
    plan = plan_run(conn, paths, config, roots=[home], max_tokens_per_run=2000)
    assert plan["estimates"]["reader"] == "ordinary" and plan["budget"]["admitted"] == 1
    backend = PrivateBackend()
    out = execute_run(conn, paths, config, plan_id=plan["plan_id"], backend=backend)
    assert backend.calls["map.v1"] == 0 and out["map"]["budget_deferred_units"] == 1
    assert out["verify"]["accounting"]["UNACCOUNTED"] == 0


def test_direct_backend_waits_for_in_flight_packs_instead_of_overcommitting(env) -> None:
    conn, paths, home = env
    _session(home, 1)
    _session(home, 2)
    config = config_from_mapping({"inference": {"standard_slots": 2}})
    run_id = plan_run(conn, paths, config, roots=[home])["run_id"]
    rows = _live_packs(conn)
    assert len(rows) == 2  # two projects, two packs, both sized for an ordinary reader
    ordinary = max(int(r["est_tokens"]) for r in rows)
    private = max(packs.pack_est_tokens(_views(conn, paths, r, "private")) for r in rows)
    cap = private + ordinary + 50  # one private pack plus a forecast fits; two do not
    assert 2 * private > cap
    conn.execute("UPDATE runs SET budget_json = json_set(budget_json, '$.max_tokens', ?) "
                 "WHERE run_id = ?", (cap, run_id))
    conn.commit()
    backend = PrivateBackend()
    out = execute_run(conn, paths, config, plan_id=run_id, backend=backend)
    assert out["map"]["budget_requeued_packs"] == 1 and backend.calls["map.v1"] == 2
    assert {s for s, _r in _segments(conn, run_id)} == {"MAPPED_SIGNAL"}
    done = conn.execute("SELECT attempts, est_tokens FROM work_packs WHERE run_id = ? "
                        "AND state = 'DONE'", (run_id,)).fetchall()
    assert sorted(tuple(r) for r in done) == [(1, private), (1, private)]  # attempt refunded


# -- repacks -----------------------------------------------------------------------------
def test_pilot_repacks_are_sized_for_the_reader_now(env) -> None:
    conn, paths, home = env
    for n in (1, 2, 3):
        _session(home, n, project="shared")
    run_id = plan_run(conn, paths, _pull("local_only"), roots=[home])["run_id"]
    execute_run(conn, paths, _pull("private"), plan_id=run_id, pilot=True)
    (row,) = _live_packs(conn)  # the sampled unit, re-packed after its siblings deferred
    assert len(json.loads(row["units_json"])) == 1
    assert int(row["est_tokens"]) == packs.pack_est_tokens(_views(conn, paths, row, "private"))


def test_withdrawal_repacks_are_sized_for_the_reader(env) -> None:
    conn, paths, home = env
    keep, gone = _session(home, 1, project="shared"), _session(home, 2, project="shared")
    run_id = plan_run(conn, paths, _pull("private"), roots=[home])["run_id"]
    assert len(json.loads(_live_packs(conn)[0]["units_json"])) == 2
    suppress(conn, SuppressRequest(conv_ids=[_conv(conn, gone)], reason="TIER0_COMPLIANCE"))
    execute_run(conn, paths, _pull("private"), plan_id=run_id)  # sweep before any claim
    (row,) = _live_packs(conn)
    assert json.loads(row["units_json"]) == [[_conv(conn, keep), 0]]
    assert int(row["est_tokens"]) == packs.pack_est_tokens(_views(conn, paths, row, "private"))


# -- one rendering per planning step ---------------------------------------------------------
def _plan_board(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch, label: str, *,
                reuse: bool) -> tuple[dict[str, Any], list[Any], list[Any], Counter[str]]:
    paths = resolve_paths(state_dir=tmp_path / label, config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    calls: Counter[str] = Counter()

    def counted(module: Any, name: str) -> None:
        real = module.load_view

        def wrapper(*args: Any, **kwargs: Any) -> UnitView:
            calls[name] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, "load_view", wrapper)

    counted(budget, "plan")
    counted(watchdog, "g0")
    if not reuse:  # no change evidence: every step renders again, like before
        monkeypatch.setattr(budget, "_store_stamp", lambda _conn, _proj: None)
    try:
        plan = plan_run(conn, paths, _pull("private"), roots=[home], max_tokens_per_run=30_000)
        made = sorted(tuple(r) for r in conn.execute(
            "SELECT kind, units_json, priority, est_tokens, state FROM work_packs"))
        ledger_rows = sorted(tuple(r) for r in conn.execute(
            "SELECT conv_id, segment_idx, state, reason FROM segment_ledger"))
    finally:
        monkeypatch.undo()
        conn.close()
    keep = ("estimates", "budget", "accounting", "seeded", "status")
    out = {k: plan[k] for k in keep}
    out["accounting"] = {k: v for k, v in plan["accounting"].items() if k != "run_id"}
    return out, made, ledger_rows, calls


def test_one_render_per_unit_gives_the_same_plan_as_rendering_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    for n in range(1, 27):  # enough chats for the independent G0 sample to run
        _session(home, n, profiles=4, project=f"team{n % 3}")
    reused = _plan_board(tmp_path, home, monkeypatch, "reuse", reuse=True)
    fresh = _plan_board(tmp_path, home, monkeypatch, "fresh", reuse=False)
    assert reused[:3] == fresh[:3]  # same admission, deferrals, packs, priorities, estimates
    plan, made, _ledger, calls = reused
    pending = plan["accounting"]["segment_states"]["PENDING"]
    assert plan["budget"]["deferred_budget"] > 0 and pending >= 20  # G0 samples >= 20 units
    # Reused: every unit rendered once. Re-rendered: admission, packing and estimates each.
    assert calls["plan"] == 26 and fresh[3]["plan"] == 26 + 2 * pending
    assert calls["g0"] == fresh[3]["g0"] == pending  # G0 still renders on its own
    assert all(m[4] == "PENDING" for m in made)


def _frozen(conn: sqlite3.Connection, paths: AppPaths, home: Path, run_id: str) -> None:
    config = _pull("private")
    ledger.create_run(conn, run_id, segment_turns=config.sources.segment_turns)
    freeze_and_seed(conn, run_id, ingest(conn, paths, config, roots=[home], run_id=run_id),
                    config)


def test_a_commit_by_another_connection_drops_every_summary(env) -> None:
    conn, paths, home = env
    one = _session(home, 1, profiles=2, project="shared")
    two = _session(home, 2, profiles=2, project="shared")
    _frozen(conn, paths, home, "rm")
    proj = open_run_projection(paths)
    try:
        measures = budget.PlanMeasures("rm", "private")
        assert len(budget.measure_units(conn, proj, measures)) == 2
        budget.measure_units(conn, proj, measures, packed=False)
        assert measures.stats() == {"rendered": 2, "reused": 2, "dropped": 0}
        other = open_board(paths.board_path)  # another process withdraws one conversation
        try:
            suppress(other, SuppressRequest(conv_ids=[_conv(other, two)],
                                            reason="TIER0_COMPLIANCE"))
        finally:
            other.close()
        kept = budget.measure_units(conn, proj, measures, packed=False)
        assert [m.unit.conv_id for m in kept] == [_conv(conn, one)]  # never a stale summary
        assert measures.stats() == {"rendered": 3, "reused": 2, "dropped": 2}
        assert ("EXCLUDED_USER", "withdrawn:TIER0_COMPLIANCE") in _segments(conn, "rm")
        writer = open_projection(paths.state_dir / "projection.sqlite")
        try:  # any commit to the projection by another connection also drops them
            writer.execute("CREATE TABLE probe_drop (x)")
            writer.execute("DROP TABLE probe_drop")
            writer.commit()
        finally:
            writer.close()
        budget.measure_units(conn, proj, measures, packed=False)
        assert measures.stats() == {"rendered": 4, "reused": 2, "dropped": 3}
    finally:
        proj.close()


# -- the real CLI ------------------------------------------------------------------------
def test_cli_worker_trust_change_after_planning(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, 1)
    config = tmp_path / "config.toml"

    def select(lane: str) -> None:
        config.write_text(f'[inference]\nmode = "work_pull"\nworker_lane = "{lane}"\n',
                          encoding="utf-8")

    cli = Cli(tmp_path / "state", config)
    select("local_only")
    tight = cli("plan-run", "--root", str(home), "--budget", "2000")
    roomy = cli("plan-run", "--root", str(home), "--budget", "8000")
    assert tight["estimates"]["reader"] == roomy["estimates"]["reader"] == "ordinary"
    select("private")
    assert cli("work", "claim", "--worker", "w", "--run", tight["plan_id"])["lease"] is None
    lease = cli("work", "claim", "--worker", "w", "--run", roomy["plan_id"])["lease"]
    shown = _shown(lease)
    chars = sum(len(text) for text in shown)
    assert sum(MARK in text for text in shown) == PROFILES
    assert chars // 4 + 600 + 700 <= lease["est_tokens"] <= 8000
