"""Wave 1 kernel, domain, and blackboard tests (synthetic data only)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from aitopsy.board import interventions as iv
from aitopsy.board import jobs, ledger, outbox
from aitopsy.board.connection import connect, immediate, pragmas
from aitopsy.board.migrate import load_migrations, migrate, open_board, schema_version
from aitopsy.board.objects import ObjectStore, canonical_json
from aitopsy.config import AitopsyConfig, load_config
from aitopsy.domain import LedgerState, SpanRef, WorkUnit, segment_bounds
from aitopsy.domain.utilization import ActuatorId, DetectorId, EvalVerdict, Proposal
from aitopsy.errors import (
    AccessError,
    AitopsyError,
    BudgetExceededError,
    ConfigError,
    CoverageError,
    InvalidTransitionError,
    LeaseError,
    SinkError,
    UsageError,
    VerificationError,
    exit_code_for,
)
from aitopsy.paths import is_windows_drive_mount, resolve_paths, wal_unsafe_reason

L = LedgerState


# -- kernel: errors, paths, config ---------------------------------------------------
@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (None, 0),
        (UsageError("x"), 2),
        (ConfigError("x"), 2),
        (AccessError("x"), 3),
        (CoverageError("x"), 4),
        (VerificationError("x"), 4),
        (SinkError("x"), 5),
        (LeaseError("x"), 5),
        (BudgetExceededError("x"), 6),
        (RuntimeError("x"), 1),
    ],
)
def test_error_exit_code_mapping(exc: BaseException | None, code: int) -> None:
    assert exit_code_for(exc) == code
    if isinstance(exc, AitopsyError):
        assert exc.to_dict()["exit_code"] == code


def test_in_memory_replay_leaves_permissions_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import closing

    def unexpected_chmod(path: str, mode: int) -> None:
        pytest.fail(f"unexpected chmod({path!r}, {mode:o}) on in-memory replay")

    monkeypatch.setattr("aitopsy.board.connection.os.chmod", unexpected_chmod)
    with closing(connect(":memory:")) as scratch:
        assert pragmas(scratch)["journal_mode"] == "memory"


def test_path_resolution_precedence(tmp_path: Path) -> None:
    home = tmp_path / "home"
    linux = resolve_paths(env={}, platform="linux", home=home)
    assert linux.state_dir == home / ".local" / "state" / "aitopsy"
    assert linux.config_file == home / ".config" / "aitopsy" / "config.toml"
    xdg = resolve_paths(env={"XDG_STATE_HOME": str(tmp_path / "xs")}, platform="linux", home=home)
    assert xdg.state_dir == tmp_path / "xs" / "aitopsy"
    mac = resolve_paths(env={}, platform="darwin", home=home)
    assert mac.cache_dir == home / "Library" / "Caches" / "aitopsy"
    win_env = {"LOCALAPPDATA": str(tmp_path / "local"), "APPDATA": str(tmp_path / "roaming")}
    win = resolve_paths(env=win_env, platform="win32", home=home)
    assert win.state_dir == tmp_path / "local" / "aitopsy" / "state"
    assert win.config_file == tmp_path / "roaming" / "aitopsy" / "config.toml"
    env = {"AITOPSY_STATE_DIR": str(tmp_path / "env"), "AITOPSY_CONFIG": str(tmp_path / "e.toml")}
    via_env = resolve_paths(env=env, platform="linux", home=home)
    assert via_env.state_dir == tmp_path / "env"
    assert via_env.cache_dir == tmp_path / "env" / "cache"
    explicit = resolve_paths(tmp_path / "flag", tmp_path / "f.toml", env=env, home=home)
    assert (explicit.state_dir, explicit.config_file) == (tmp_path / "flag", tmp_path / "f.toml")
    assert explicit.board_path.name == "blackboard.sqlite"
    assert is_windows_drive_mount("/mnt/c/data") and not is_windows_drive_mount("/mnt/data")
    assert wal_unsafe_reason("/mnt/d/x") and wal_unsafe_reason(tmp_path, fstype="9p")
    assert wal_unsafe_reason(tmp_path, fstype="ext4") is None


def test_config_defaults_and_validation(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.toml")
    assert isinstance(cfg, AitopsyConfig)
    assert (cfg.inference.mode, cfg.privacy.default_lane, cfg.sink.kind) == (
        "none",
        "local_only",
        "markdown_vault",
    )
    assert (
        cfg.privacy.allow_cloud_egress is False and cfg.onboarding.initial_state == "S0_BOOTSTRAP"
    )
    good = tmp_path / "config.toml"
    good.write_text(
        '[inference]\nmode = "openai_compat"\nendpoint = "http://localhost:8000/v1"\n'
        'timeout_s = 30\nbudget_usd = 5\n[sources]\nroots = ["fixtures"]\n'
        '[sink]\nkind = "jsonl_bundle"\ndestination = "out"\n',
        encoding="utf-8",
    )
    cfg = load_config(good)
    assert cfg.inference.timeout_s == 30.0 and isinstance(cfg.inference.timeout_s, float)
    assert cfg.sources.roots == ["fixtures"] and cfg.source_path == str(good)
    for body in (
        "[bogus]\n",
        "[inference]\nmode = 3\n",
        '[inference]\nmode = "nope"\n',
        '[privacy]\ndefault_lane = "cloud"\n',
        "[inference\n",
        "[sink]\ntypo = 1\n",
    ):
        good.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(good)


# -- domain --------------------------------------------------------------------------
def test_spanref_roundtrip_and_verification() -> None:
    joined = "first turn text\nsecond turn has the needle"
    ref = SpanRef.from_text("codex:sess-1", 3, 4, joined, 16, len(joined))
    text = ref.format()
    assert text.startswith("codex:sess-1:3-4#16-") and SpanRef.parse(text) == ref
    assert ref.verify(joined) and not ref.verify(joined.replace("needle", "hay"))
    for bad in ("nope", "c:4-3#0-1@abcdef12", "c:1-2#5-1@abcdef12", "c:1-2#0-1@ABCDEF12"):
        with pytest.raises(UsageError):
            SpanRef.parse(bad)
    assert segment_bounds(120) == [(0, 50), (50, 100), (100, 120)] and segment_bounds(0) == []


# -- board: migrations, pragmas, objects ---------------------------------------------
def test_migrations_wal_and_idempotency(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    conn = open_board(db)
    info = pragmas(conn)
    assert (info["journal_mode"], info["foreign_keys"], info["busy_timeout"]) == ("wal", 1, 5000)
    assert info["synchronous"] == 1  # NORMAL
    latest = len(load_migrations())
    assert schema_version(conn) == latest
    assert migrate(conn) == []
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "conversations",
        "chat_ledger",
        "sink_outbox",
        "interventions",
        "onboarding_state",
        "snapshot_manifests",
        "false_neg_audit",
        "decision_outcomes",
        "outbox_successors",
    } <= tables
    columns = {r[1] for r in conn.execute("PRAGMA table_info(canonical_docs)")}
    assert {"project_key", "destination_fp", "content_hash"} <= columns
    conn.close()
    again = open_board(db)
    assert schema_version(again) == latest
    again.close()


def test_transaction_rollback_and_nesting(board: sqlite3.Connection) -> None:
    with pytest.raises(RuntimeError), immediate(board):
        board.execute("INSERT INTO runs (run_id, created_at) VALUES ('tx', 'now')")
        raise RuntimeError("boom")
    assert board.execute("SELECT COUNT(*) FROM runs WHERE run_id = 'tx'").fetchone()[0] == 0
    with immediate(board):
        board.execute("INSERT INTO runs (run_id, created_at) VALUES ('outer', 'now')")
        with pytest.raises(RuntimeError), immediate(board):
            board.execute("INSERT INTO runs (run_id, created_at) VALUES ('inner', 'now')")
            raise RuntimeError("inner")
    ids = {r[0] for r in board.execute("SELECT run_id FROM runs")}
    assert "outer" in ids and "inner" not in ids


def test_content_addressed_objects(board: sqlite3.Connection, tmp_path: Path) -> None:
    store = ObjectStore(board, overflow_dir=tmp_path / "objects", inline_limit=16)
    small = store.put_json({"b": 1, "a": [1, 2]})
    assert small == store.put_json({"a": [1, 2], "b": 1})
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'
    assert store.get_json(small) == {"a": [1, 2], "b": 1}
    big = store.put_bytes(b"x" * 64)
    row = board.execute("SELECT body, external_path FROM objects WHERE hash = ?", (big,)).fetchone()
    assert row["body"] is None and row["external_path"]
    assert store.get_bytes(big) == b"x" * 64 and store.verify_all() == []
    (tmp_path / "objects" / row["external_path"]).write_bytes(b"tampered")
    assert store.verify_all() == [big]


# -- board: coverage ledgers ---------------------------------------------------------
def test_ledger_freeze_transitions_and_accounting(board: sqlite3.Connection, run: str) -> None:
    report = ledger.accounting(board, run)
    assert (report.chats_total, report.segments_total) == (4, 5)
    assert report.chat_states["EXCLUDED_EMPTY"] == 1 and report.unaccounted == 3 + 5
    with pytest.raises(CoverageError):
        ledger.assert_fully_accounted(board, run)
    with pytest.raises(CoverageError):
        ledger.freeze_run(board, run, [("c1", 1)])
    with pytest.raises(InvalidTransitionError):
        ledger.transition_segment(board, run, "c2", 0, L.PENDING)
    ledger.transition_segment(board, run, "c1", 0, L.MAPPED_SIGNAL)
    assert ledger.transition_segment(board, run, "c1", 1, L.MAPPED_NO_SIGNAL) is L.PENDING
    with pytest.raises(InvalidTransitionError):
        ledger.transition_segment(board, run, "c1", 2, L.EXCLUDED_DUPLICATE_PREFIX)
    chat = ledger.transition_segment(
        board, run, "c1", 2, L.EXCLUDED_DUPLICATE_PREFIX, lineage_of="c2"
    )
    assert chat is L.MAPPED_SIGNAL
    with pytest.raises(InvalidTransitionError):
        ledger.transition_segment(board, run, "c1", 0, L.MAPPED_NO_SIGNAL)
    root = ledger.exclude_chat(board, run, "c4", L.EXCLUDED_DUPLICATE_LINEAGE, lineage_of="c2")
    assert root == "c2"
    with pytest.raises(InvalidTransitionError):
        ledger.exclude_chat(board, run, "c2", L.EXCLUDED_DUPLICATE_LINEAGE, lineage_of="c4")
    ledger.transition_segment(board, run, "c2", 0, L.MAPPED_NO_SIGNAL)
    final = ledger.assert_fully_accounted(board, run)
    assert final.unaccounted == 0 and final.ok
    assert final.to_dict()["UNACCOUNTED"] == 0
    assert final.chat_states == {
        "EXCLUDED_DUPLICATE_LINEAGE": 1,
        "EXCLUDED_EMPTY": 1,
        "MAPPED_NO_SIGNAL": 1,
        "MAPPED_SIGNAL": 1,
    }


# -- board: leases ------------------------------------------------------------------
def test_lease_claim_expiry_reclaim_and_idempotent_submit(
    board: sqlite3.Connection, run: str
) -> None:
    units = [WorkUnit("c2", 0), WorkUnit("c4", 0)]
    pack = jobs.create_pack(board, run, "map", units)
    assert jobs.create_pack(board, run, "map", list(reversed(units))) == pack
    first = jobs.claim(board, "worker-a", ttl_s=10, now=1000.0)
    assert first is not None and first.fence == 1
    assert first.lease_token == jobs.lease_token_for(pack, 1, "worker-a")
    assert jobs.claim(board, "worker-b", now=1001.0) is None
    seg = board.execute("SELECT state FROM segment_ledger WHERE conv_id='c2'").fetchone()[0]
    assert seg == "LEASED"
    second = jobs.claim(board, "worker-b", ttl_s=10, now=1011.5)  # sweeps the stale lease
    assert second is not None and second.fence == 2 and second.lease_token != first.lease_token
    disp = {("c2", 0): L.MAPPED_NO_SIGNAL, ("c4", 0): L.MAPPED_SIGNAL}
    with pytest.raises(LeaseError):
        jobs.submit(board, first.lease_token, disp, payload_hash="h1", now=1012.0)
    with pytest.raises(VerificationError):
        jobs.submit(
            board, second.lease_token, {("c2", 0): L.MAPPED_SIGNAL}, payload_hash="h1", now=1012.0
        )
    done = jobs.submit(board, second.lease_token, disp, payload_hash="h1", now=1012.0)
    assert not done.duplicate and done.units == 2
    again = jobs.submit(board, second.lease_token, disp, payload_hash="h1", now=1013.0)
    assert again.duplicate
    with pytest.raises(LeaseError):
        jobs.submit(board, second.lease_token, disp, payload_hash="other", now=1013.0)


def test_lease_quarantine_after_max_attempts(board: sqlite3.Connection, run: str) -> None:
    jobs.create_pack(board, run, "map", [WorkUnit("c2", 0)])
    now = 0.0
    for _ in range(3):
        assert jobs.claim(board, "w", ttl_s=1, now=now) is not None
        now += 5
    assert jobs.sweep_stale(board, now=now, max_attempts=3) == 1
    seg = board.execute("SELECT state FROM segment_ledger WHERE conv_id='c2'").fetchone()[0]
    assert seg == "QUARANTINED"
    assert jobs.claim(board, "w", now=now) is None


def test_false_negative_audit_sampling(board: sqlite3.Connection, run: str) -> None:
    for idx in range(3):
        ledger.transition_segment(board, run, "c1", idx, L.MAPPED_NO_SIGNAL)
    ledger.transition_segment(board, run, "c2", 0, L.MAPPED_NO_SIGNAL)
    samples = jobs.sample_false_negatives(board, run, rate=0.05, seed="s")
    assert {s.stratum for s in samples} == {"st1|long", "st1|short"} and len(samples) == 2
    assert [s.audit_id for s in jobs.sample_false_negatives(board, run, seed="s")] == [
        s.audit_id for s in samples
    ]
    target = samples[0]
    assert jobs.record_audit(board, target.audit_id, missed=True, auditor="tier-a").value == (
        "AUDITED_MISS"
    )
    state = board.execute(
        "SELECT state FROM segment_ledger WHERE conv_id = ? AND segment_idx = ?",
        (target.conv_id, target.segment_idx),
    ).fetchone()[0]
    assert state == "PENDING"
    assert target.stratum in jobs.strata_to_escalate(board, run)
    assert jobs.wilson_upper(0, 50) < 0.1 < jobs.wilson_upper(1, 2)


def test_onboarding_state_roundtrip(board: sqlite3.Connection) -> None:
    assert jobs.onboarding_get(board)["state"] == "S0_BOOTSTRAP"
    jobs.onboarding_record_answer(board, "include_web_exports", True)
    state = jobs.onboarding_set_state(board, "S1_DISCOVER", note="doctor green")
    assert state["index"] == 1 and state["answers"] == {"include_web_exports": True}
    assert state["history"][0]["from"] == "S0_BOOTSTRAP"
    with pytest.raises(UsageError):
        jobs.onboarding_set_state(board, "S99")


# -- board: outbox ------------------------------------------------------------------
def test_outbox_idempotency_and_state_machine(board: sqlite3.Connection) -> None:
    item, created = outbox.enqueue(board, "vault", "art-1", "p" * 64)
    dup, created_again = outbox.enqueue(board, "vault", "art-1", "p" * 64)
    assert created and not created_again and dup.outbox_id == item.outbox_id
    assert len(item.idempotency_key) == 64
    assert outbox.claim_next(board, "vault", now=0).state is outbox.OutboxState.IN_FLIGHT
    assert outbox.claim_next(board, "vault", now=0) is None
    failed = outbox.mark_failed(board, item.outbox_id, "timeout", now=100.0)
    assert failed.state is outbox.OutboxState.FAILED_RETRYABLE
    assert outbox.claim_next(board, "vault", now=101.0) is None  # still backing off
    retry = outbox.claim_next(board, "vault", now=200.0)
    assert retry is not None and retry.attempts == 2
    assert outbox.recover_in_flight(board, now=200.0) == 1
    outbox.claim_next(board, "vault", now=201.0)
    committed = outbox.mark_committed(board, item.outbox_id, remote_id="doc-1")
    assert committed.state is outbox.OutboxState.COMMITTED
    with pytest.raises(InvalidTransitionError):
        outbox.mark_failed(board, item.outbox_id, "late")
    outbox.mark_retracted(board, item.outbox_id)
    statuses = [r["status"] for r in outbox.receipts(board, item.outbox_id)]
    assert statuses == ["COMMITTED", "RETRACTED"]


# -- board: interventions -----------------------------------------------------------
def test_beta_binomial_intervention_updates(board: sqlite3.Connection) -> None:
    proposal = Proposal(
        "p1",
        DetectorId.D1,
        ActuatorId.A1,
        "Allow read-only git",
        "approval_rate>=0.95",
        "permission_prompts_per_session",
        "unsafe_command_rate",
        40,
    )
    iv.create_proposal(board, proposal)
    iv.start_intervention(board, "i1", "p1", opportunity_signature="git-read")
    stats = iv.observe(board, "i1", successes=18, failures=2)
    assert (stats.alpha, stats.beta, stats.observations) == (19.0, 3.0, 20)
    assert stats.mean == pytest.approx(19 / 22) and stats.lower95 < stats.mean < stats.upper95
    iv.observe(board, "i1", successes=5, failures=15, arm="baseline")
    assert iv.evaluate(board, "i1").verdict is EvalVerdict.EFFECTIVE
    assert iv.prob_greater(1, 1, 1, 1) == pytest.approx(0.5)
    assert iv.prob_greater(3, 7, 6, 4) == pytest.approx(0.0767, abs=1e-3)
    rows = board.execute(
        "SELECT alpha_after, beta_after FROM intervention_observations "
        "WHERE intervention_id='i1' ORDER BY observation_id"
    ).fetchall()
    assert [tuple(r) for r in rows] == [(19.0, 3.0), (6.0, 16.0)]
    iv.observe(board, "i1", successes=1, failures=0, guardrail_ok=False)
    assert iv.evaluate(board, "i1").verdict is EvalVerdict.HARMFUL
    iv.transition(board, "i1", iv.InterventionState.SHADOW_ACTIVE)
    with pytest.raises(InvalidTransitionError):
        iv.transition(board, "i1", iv.InterventionState.REVERTED)


def test_connect_readonly_rejects_missing_db(tmp_path: Path) -> None:
    with pytest.raises(AccessError):
        connect(tmp_path / "nope" / "missing.sqlite", readonly=True)
