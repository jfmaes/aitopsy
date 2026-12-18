"""Wave 5.0 shared-kernel spine: routing config, migration 005, fenced leases/outbox."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from aitopsy.board import jobs, ledger, outbox
from aitopsy.board.connection import connect, epoch_now, immediate
from aitopsy.board.migrate import Migration, load_migrations, migrate, schema_version
from aitopsy.config import DEFAULT_BUCKET_FLOORS, AitopsyConfig, config_from_mapping, load_config
from aitopsy.domain import Artifact, ArtifactKind, CandidateClaim, LedgerState, SpanRef, WorkUnit
from aitopsy.domain.coverage import (
    EXCLUSION_STATES,
    ROLLUP_PRECEDENCE,
    TERMINAL_STATES,
    can_transition,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, InvariantError, LeaseError, UsageError

L = LedgerState
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas" / "v1"


# -- config ------------------------------------------------------------------------
def test_sink_routes_worker_lane_and_buckets_from_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """
[inference]
mode = "work_pull"
worker_lane = "local_only"

[privacy]
buckets = ["general_dev", "personal"]
bucket_floors = { personal = "private", general_dev = "cloud" }

[sink]
kind = "jsonl_bundle"

[[sink.routes]]
route_id = "private-vault"
kind = "markdown_vault"
destination = "vault"
lanes = ["private", "local_only"]
buckets = ["personal"]

[[sink.routes]]
route_id = "shared"
kind = "external_http"
lanes = ["cloud"]
options = { timeout_s = 5 }
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.inference.worker_lane == "local_only"
    assert cfg.sink.kind == "jsonl_bundle"
    assert [r.route_id for r in cfg.sink_routes] == ["private-vault", "shared"]
    assert cfg.sink_routes[0].lanes == ["private", "local_only"]
    assert cfg.sink_routes[0].buckets == ["personal"]
    assert cfg.sink_routes[1].options == {"timeout_s": 5}
    assert cfg.privacy.bucket_floors == {"personal": "private", "general_dev": "cloud"}
    assert cfg.to_dict()["sink_routes"][1]["kind"] == "external_http"


def test_wave5_config_defaults() -> None:
    cfg = AitopsyConfig()
    assert cfg.inference.worker_lane == "cloud" and cfg.sink_routes == []
    assert cfg.privacy.buckets == [
        "general_dev",
        "offsec_tradecraft",
        "work_confidential",
        "personal",
        "infra_ops",
    ]
    assert cfg.privacy.bucket_floors == DEFAULT_BUCKET_FLOORS
    assert config_from_mapping({"sink": {"kind": "markdown_vault"}}).sink_routes == []
    # defaults are per-instance copies, never shared mutable state
    cfg.privacy.bucket_floors["personal"] = "cloud"
    assert AitopsyConfig().privacy.bucket_floors["personal"] == "private"


@pytest.mark.parametrize(
    "data",
    [
        {"privacy": {"bucket_floors": {"personal": "public"}}},
        {"privacy": {"bucket_floors": {"personal": 3}}},
        {"inference": {"worker_lane": "anywhere"}},
        {"sink": {"routes": [{"route_id": "r", "lanes": ["internet"]}]}},
        {"sink": {"routes": [{"route_id": "r", "kind": "dropbox"}]}},
        {"sink": {"routes": [{"kind": "markdown_vault"}]}},
        {"sink": {"routes": [{"route_id": "r"}, {"route_id": "r"}]}},
        {"sink": {"routes": [{"route_id": "r", "kind": "plugin"}]}},
        {"sink": {"routes": [{"route_id": "r", "bogus": 1}]}},
        {"sink": {"routes": {"route_id": "r"}}},
    ],
)
def test_invalid_wave5_config_is_rejected(data: dict) -> None:
    with pytest.raises(ConfigError):
        config_from_mapping(data)


# -- domain & schema contracts -------------------------------------------------------
def test_budget_deferred_state_and_optional_contract_fields() -> None:
    s = L.EXCLUDED_BUDGET_DEFERRED
    assert s in TERMINAL_STATES and s in EXCLUSION_STATES and s in ROLLUP_PRECEDENCE
    idx = ROLLUP_PRECEDENCE.index
    assert idx(L.EXCLUDED_PRIVATE_DEFERRED) < idx(s) < idx(L.EXCLUDED_USER)
    for src in (L.PENDING, L.LEASED, L.RETRY_PENDING):
        assert can_transition(src, s)
    assert can_transition(s, L.PENDING) and not can_transition(s, L.MAPPED_SIGNAL)
    ref = SpanRef.from_text("c:s", 0, 1, "hello world", 0, 5)
    claim = CandidateClaim("cd1", "r1", "c1", 0, ArtifactKind.RULE, "x", "q", ref)
    assert (claim.recommended_lane, claim.bucket, claim.sensitivity_reason) == (None,) * 3
    art = Artifact("a1", ArtifactKind.SKILL, "t", "h" * 64, PrivacyLane.LOCAL_ONLY)
    assert (art.bucket, art.project_key) == (None, None)
    routed = Artifact("a2", ArtifactKind.SKILL, "t", "h", PrivacyLane.PRIVATE, bucket="personal")
    assert routed.bucket == "personal"
    map_schema = json.loads((SCHEMA_DIR / "map-v1.json").read_text(encoding="utf-8"))
    props = map_schema["$defs"]["candidate"]["properties"]
    assert "preference" in props["kind"]["enum"]
    assert props["recommended_lane"]["enum"] == ["cloud", "local_only", "private", None]
    assert "EXCLUDED_BUDGET_DEFERRED" in map_schema["$defs"]["terminalState"]["enum"]
    art_schema = json.loads((SCHEMA_DIR / "artifact.json").read_text(encoding="utf-8"))
    assert {"bucket", "project_key"} <= set(art_schema["properties"])
    assert "bucket" not in art_schema["required"]


# -- migration 005 upgrade path ------------------------------------------------------
def _populate_v4(conn: sqlite3.Connection) -> None:
    now = "2026-01-01T00:00:00.000000Z"
    with immediate(conn):
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl_dir', 'READY', ?)",
            (now,),
        )
        for conv in ("c1", "c2"):
            conn.execute(
                "INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                "VALUES (?, 'st1', ?, 60)",
                (conv, conv),
            )
    ledger.create_run(conn, "r1")
    ledger.freeze_run(conn, "r1", [("c1", 60), ("c2", 60)])
    ledger.transition_segment(conn, "r1", "c1", 0, L.MAPPED_SIGNAL)
    with immediate(conn):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, created_at) VALUES ('cd1', 'r1', 'c1', 0, 'rule', 'x', 'q', 's', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO false_neg_audit (audit_id, run_id, conv_id, segment_idx, stratum, seed, "
            "sampled_at) VALUES ('au1', 'r1', 'c1', 1, 'st1|long', 'seed', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, payload_hash, "
            "created_at, updated_at) VALUES (?, 'vault', 'art-1', 'UPSERT', ?, ?, ?)",
            (outbox.idempotency_key("vault", "art-1", "UPSERT", "p" * 64), "p" * 64, now, now),
        )


def test_migration_005_upgrades_populated_v4_board(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrations = load_migrations()
    assert [m.version for m in migrations][:5] == [1, 2, 3, 4, 5]
    assert migrations[-1].version == len(migrations)
    assert migrate(conn, migrations[:4]) == [1, 2, 3, 4]
    _populate_v4(conn)
    with pytest.raises(sqlite3.IntegrityError):  # v4 CHECK rejects the new state
        conn.execute(
            "UPDATE segment_ledger SET state = 'EXCLUDED_BUDGET_DEFERRED' WHERE conv_id = 'c2'"
        )
    before = {
        t: conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall()
        for t in ("chat_ledger", "segment_ledger")
    }
    assert migrate(conn, migrations[:5]) == [5] and migrate(conn, migrations[:5]) == []
    assert schema_version(conn) == 5
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    after_chat = conn.execute("SELECT * FROM chat_ledger ORDER BY 1, 2").fetchall()
    assert [tuple(r) for r in after_chat] == [tuple(r) for r in before["chat_ledger"]]
    after_seg = conn.execute("SELECT * FROM segment_ledger ORDER BY 1, 2").fetchall()
    assert [tuple(r)[:12] for r in after_seg] == [tuple(r) for r in before["segment_ledger"]]
    assert {tuple(r)[12:] for r in after_seg} == {(0, None, None, None)}
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_chat_ledger_state", "idx_segment_ledger_state", "idx_segment_ledger_pack"} <= (
        indexes
    )
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM false_neg_audit").fetchone()[0] == 1
    # rebuilt parents still enforce foreign keys for their children
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, "
            "state, updated_at) VALUES ('r1', 'ghost', 0, 0, 1, 'PENDING', 'now')"
        )
    ledger.exclude_chat(conn, "r1", "c2", L.EXCLUDED_BUDGET_DEFERRED, reason="budget")
    assert ledger.accounting(conn, "r1").chat_states["EXCLUDED_BUDGET_DEFERRED"] == 1
    assert ledger.transition_segment(conn, "r1", "c2", 0, L.PENDING) is L.PENDING
    with immediate(conn):
        conn.execute(
            "UPDATE segment_ledger SET char_count = 4200, pinned_lane = 'private', "
            "pinned_project = 'proj', source_rev = 'rev1' WHERE conv_id = 'c2'"
        )
        conn.execute(
            "INSERT INTO episode_annotations (run_id, conv_id, segment_idx, turn_start, "
            "turn_end, intent, outcome, corrections_json) "
            "VALUES ('r1', 'c1', 0, 0, 10, 'fix build', 'resolved', '[\"FALSE_DONE\"]')"
        )
        conn.execute("UPDATE conversations SET harness = 'codex', model = 'm' WHERE conv_id='c1'")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE segment_ledger SET pinned_lane = 'public' WHERE conv_id = 'c2'")
    row = conn.execute(
        "SELECT r.tokens_spent, r.cost_spent_usd, w.est_tokens FROM runs r "
        "LEFT JOIN work_packs w ON w.run_id = r.run_id WHERE r.run_id = 'r1'"
    ).fetchone()
    assert (row[0], row[1]) == (0, 0.0)
    meta = conn.execute("SELECT DISTINCT meta_json FROM events").fetchall()
    assert meta == []  # column exists; no events were populated
    assert outbox.get(conn, 1).route_id is None
    conn.close()


# -- fenced outbox ---------------------------------------------------------------------
def test_outbox_claim_token_rejects_stale_worker(board: sqlite3.Connection) -> None:
    item, _ = outbox.enqueue(board, "vault", "art-1", "p" * 64)
    first = outbox.claim_item(board, item.outbox_id)
    assert first is not None and first.claim_token and len(first.claim_token) == 32
    assert outbox.claim_item(board, item.outbox_id) is None  # never steals a live claim
    # a retry sweep with a stale cutoff leaves the fresh claim alone
    assert outbox.recover_in_flight(board, stale_before=epoch_now() - 600) == 0
    assert outbox.recover_in_flight(board, stale_before=epoch_now() + 1) == 1
    with pytest.raises(LeaseError):
        outbox.mark_committed(board, item.outbox_id, claim_token=first.claim_token)
    second = outbox.claim_item(board, item.outbox_id, force=True)
    assert second is not None and second.claim_token != first.claim_token
    with pytest.raises(LeaseError):
        outbox.mark_failed(board, item.outbox_id, "late", claim_token=first.claim_token)
    done = outbox.mark_committed(board, item.outbox_id, claim_token=second.claim_token)
    assert done.state is outbox.OutboxState.COMMITTED and done.claim_token is None
    assert [r["status"] for r in outbox.receipts(board, item.outbox_id)] == ["COMMITTED"]


def test_outbox_route_ids_never_collide(board: sqlite3.Connection) -> None:
    legacy = outbox.idempotency_key("vault", "art-1", "UPSERT", "p" * 64)
    assert outbox.idempotency_key("vault", "art-1", "UPSERT", "p" * 64, route_id=None) == legacy
    a, created_a = outbox.enqueue(board, "vault", "art-1", "p" * 64, route_id="ra")
    b, created_b = outbox.enqueue(board, "vault", "art-1", "p" * 64, route_id="rb")
    plain, created_plain = outbox.enqueue(board, "vault", "art-1", "p" * 64)
    assert created_a and created_b and created_plain
    assert len({a.idempotency_key, b.idempotency_key, plain.idempotency_key}) == 3
    assert plain.idempotency_key == legacy and (a.route_id, b.route_id) == ("ra", "rb")
    picked = outbox.claim_next(board, "vault", now=0, route_id="rb")
    assert picked is not None and picked.outbox_id == b.outbox_id


# -- fenced jobs, deferral, usage ------------------------------------------------------
def test_release_lease_is_fenced_and_requeues(board: sqlite3.Connection, run: str) -> None:
    jobs.create_pack(board, run, "map", [WorkUnit("c2", 0)])
    lease = jobs.claim(board, "w1", now=1000.0, run_id=run)
    assert lease is not None
    assert not jobs.release_lease(board, lease.pack_id, lease_token="0" * 32)
    assert not jobs.release_lease(
        board, lease.pack_id, lease_token=lease.lease_token, fence=lease.fence + 1
    )
    assert jobs.release_lease(
        board, lease.pack_id, lease_token=lease.lease_token, fence=lease.fence, reason="yield"
    )
    assert not jobs.release_lease(board, lease.pack_id, lease_token=lease.lease_token)
    seg = board.execute("SELECT state FROM segment_ledger WHERE conv_id = 'c2'").fetchone()
    assert seg[0] == "RETRY_PENDING"
    again = jobs.claim(board, "w2", now=1001.0, run_id=run)
    assert again is not None and again.pack_id == lease.pack_id and again.fence == 2
    assert jobs.release_lease(
        board, again.pack_id, lease_token=again.lease_token, target_state=L.EXCLUDED_BUDGET_DEFERRED
    )
    with pytest.raises(UsageError):
        jobs.release_lease(board, again.pack_id, lease_token="x", target_state=L.MAPPED_SIGNAL)


def test_defer_unit_readmit_and_run_usage(board: sqlite3.Connection, run: str) -> None:
    pack = jobs.create_pack(board, run, "map", [WorkUnit("c1", 0), WorkUnit("c1", 1)])
    assert jobs.defer_unit(board, run, "c1", 0, reason="budget cap")
    states = dict(board.execute("SELECT segment_idx, state FROM segment_ledger WHERE conv_id='c1'"))
    assert states[0] == "EXCLUDED_BUDGET_DEFERRED" and states[1] == "PENDING"
    pack_row = board.execute("SELECT state FROM work_packs WHERE pack_id = ?", (pack,)).fetchone()
    assert pack_row[0] == "FAILED"
    sibling = board.execute(
        "SELECT pack_id FROM segment_ledger WHERE conv_id = 'c1' AND segment_idx = 1"
    ).fetchone()
    assert sibling[0] is None  # unbound, so it can be re-packed
    assert not jobs.defer_unit(board, run, "c1", 0)  # already terminal
    ledger.transition_segment(board, run, "c1", 0, L.PENDING, reason="preset deep")
    assert ledger.accounting(board, run).segment_states.get("EXCLUDED_BUDGET_DEFERRED") is None
    usage = jobs.record_run_usage(board, run, tokens=1200, cost_usd=0.25)
    usage = jobs.record_run_usage(board, run, tokens=300, cost_usd=0.5)
    assert usage == {"run_id": run, "tokens_spent": 1500, "cost_spent_usd": 0.75}
    with pytest.raises(UsageError):
        jobs.record_run_usage(board, "nope", tokens=1, cost_usd=0)
    with pytest.raises(UsageError):
        jobs.record_run_usage(board, run, tokens=-1, cost_usd=0)


def test_claim_and_sweep_are_scoped_to_run(board: sqlite3.Connection, run: str) -> None:
    ledger.create_run(board, "r2")
    ledger.freeze_run(board, "r2", [("c4", 10)])
    jobs.create_pack(board, run, "map", [WorkUnit("c2", 0)], priority=9)
    jobs.create_pack(board, "r2", "map", [WorkUnit("c4", 0)])
    r1_lease = jobs.claim(board, "w1", now=100.0, ttl_s=1.0, run_id=run)
    assert r1_lease is not None
    r2_lease = jobs.claim(board, "w2", now=500.0, run_id="r2")
    assert r2_lease is not None and {u.conv_id for u in r2_lease.units} == {"c4"}
    # the expired r1 lease was NOT swept by the r2-scoped claim
    r1_state = board.execute(
        "SELECT state FROM work_packs WHERE pack_id = ?", (r1_lease.pack_id,)
    ).fetchone()
    assert r1_state[0] == "LEASED"
    assert jobs.claim(board, "w3", now=500.0, run_id="r2") is None


def test_migration_breaking_foreign_keys_rolls_back(tmp_path: Path) -> None:
    conn = connect(tmp_path / "b.sqlite")
    migrations = load_migrations()
    migrate(conn, migrations)
    bad = Migration(
        len(migrations) + 1,
        "orphan_rows",
        "CREATE TABLE scratch_t (x TEXT);\n"
        "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, updated_at) "
        "VALUES ('ghost-run', 'ghost-conv', 'PENDING', 1, 1, 'now');",
    )
    with pytest.raises(InvariantError):
        migrate(conn, [*migrations, bad])
    assert schema_version(conn) == len(migrations) and not conn.in_transaction
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "scratch_t" not in tables
    assert conn.execute("SELECT COUNT(*) FROM chat_ledger").fetchone()[0] == 0
    conn.close()
