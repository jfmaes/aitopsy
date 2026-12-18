"""Destination ownership of queued deliveries (synthetic board, local SQLite stores).

A delivery is bound, at enqueue time, to a digest of the store its route or default
``[sink]`` named (:mod:`aitopsy.sinks.ownership`). Sync never writes earlier queued work
into, nor confirms a withdrawal at, a store the configuration points at later: a renamed
sink, a removed route or a repointed route or ``[sink]`` leaves the item queued and the
sync not ``ok`` until the original configuration is back. Legacy envelopes keep the earlier
matching and are reported as unverified; a scoped sync is never failed by another run's
work; a deliberate move to another store retires the old copy at the old store; a move from
the default ``[sink]`` to routes still withdraws through the original ``[sink]``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, SinkConfig, SinkRouteConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import delivery
from aitopsy.sinks.ownership import OWNER_KEY, Owners, configured_owner, sink_fingerprint
from aitopsy.sinks.sync_engine import sync_outbox

BODY = "Run `make test` in src/app.py before pushing a release branch."


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state").ensure()


def _config(dest: Path, *, routed: bool, sink_id: str | None = None,
            route_id: str = "r1") -> AitopsyConfig:
    opts = {"sink_id": sink_id} if sink_id else {}
    if routed:
        return AitopsyConfig(sink_routes=[SinkRouteConfig(
            route_id=route_id, kind="sqlite", destination=str(dest),
            lanes=["local_only", "private"], options=opts)])
    return AitopsyConfig(sink=SinkConfig(kind="sqlite", destination=str(dest), options=opts))


def _doc(aid: str, *, version: int = 1, body: str = BODY) -> dict[str, Any]:
    return {"artifact_id": aid, "version": version, "kind": "knowledge_doc",
            "project_key": "proj-own", "lane": "local_only", "bucket": "general_dev",
            "title": f"Release check {aid}", "body": body}


def _artifact(conn: sqlite3.Connection, aid: str, run_id: str) -> None:
    from aitopsy.board import ledger

    if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        ledger.create_run(conn, run_id)
    body = ObjectStore(conn).put_text(f"# {aid}", kind="artifact")
    with immediate(conn):
        conn.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "run_id, created_at, updated_at, project_key, bucket) VALUES (?, 'knowledge_doc', "
            "'T', ?, 'local_only', 'VERIFIED', ?, 'n', 'n', 'proj-own', 'general_dev')",
            (aid, body, run_id))


def _enqueue(conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
             doc: dict[str, Any], stats: Counter[str] | None = None) -> int | None:
    status, oid = delivery.enqueue_delivery_result(
        conn, ObjectStore(conn, paths.objects_dir), config, paths, doc,
        PrivacyLane.LOCAL_ONLY, Counter() if stats is None else stats)
    assert status in ("enqueued", "existing")
    return oid


def _bodies(path: Path) -> list[str]:
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return [str(r[0]) for r in kb.execute("SELECT body FROM documents")]


def _state(conn: sqlite3.Connection, oid: int) -> str:
    return outbox.get(conn, oid).state.value


@pytest.mark.parametrize(("kind", "key", "prior", "moved"), [
    ("qdrant", "collection", "alpha", "beta"),
    ("ragflow", "dataset_id", "alpha", "beta"),
    ("pgvector", "table", "imports", "exports"),
    ("pgvector", "dsn_env", "DEMO_DB_A", "DEMO_DB_B"),
    ("lancedb", "table", "imports", "exports"),
    ("llamaindex", "bridge_url", "https://a.example.test", "https://b.example.test"),
    ("external_exec", "command", ["one", "run"], ["two", "run"]),
    ("external_exec", "args", ["--id", "alpha"], ["--id", "beta"]),
])
def test_same_address_does_not_make_two_physical_stores_interchangeable(
        kind: str, key: str, prior: Any, moved: Any, paths: AppPaths) -> None:
    def fingerprint(target: Any, timeout: int) -> str | None:
        cfg = SinkConfig(kind=kind, destination="https://example.test",
                         options={key: target, "timeout_s": timeout})
        return sink_fingerprint(cfg, paths)

    before = fingerprint(prior, 10)
    assert before and before == fingerprint(prior, 60)
    assert before != fingerprint(moved, 10)


@pytest.mark.parametrize("kind", ["jsonl_bundle", "lancedb", "llamaindex"])
def test_default_local_sink_moves_with_state_dir(
        kind: str, paths: AppPaths, tmp_path: Path) -> None:
    cfg = SinkConfig(kind=kind)
    other = resolve_paths(state_dir=tmp_path / "different-state", env={})
    assert sink_fingerprint(cfg, paths) != sink_fingerprint(cfg, other)


def test_owner_digest_is_local_and_never_a_raw_destination(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    kb = tmp_path / "stores" / "original.sqlite"
    config = _config(kb, routed=False)
    owner = configured_owner(config, paths, None)
    assert owner is not None and len(owner) == 64 and str(kb) not in owner
    assert owner == sink_fingerprint(SinkConfig(kind="sqlite", destination=str(kb),
                                                options={"sink_id": "renamed"}), paths)
    assert owner != configured_owner(_config(tmp_path / "other.sqlite", routed=False), paths,
                                     None)
    # The digest names the physical store, so a route to the same file is the same owner.
    assert owner == configured_owner(_config(kb, routed=True), paths, "r1")
    oid = _enqueue(board, paths, config, _doc("ar_own1"))
    assert oid is not None
    stored = ObjectStore(board, paths.objects_dir).get_text(outbox.get(board, oid).payload_hash)
    assert json.loads(stored)[OWNER_KEY] == owner and str(kb) not in stored
    assert sync_outbox(board, paths, config)["ok"]
    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        dump = json.dumps([list(r) for r in sink.execute("SELECT * FROM documents")])
    assert OWNER_KEY not in dump and owner not in dump  # never on the sink's wire document


@pytest.mark.parametrize("routed", [True, False])
@pytest.mark.parametrize("committed", [False, True])
def test_repointed_destination_never_receives_or_confirms_earlier_work(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths, routed: bool,
        committed: bool) -> None:
    original, other = tmp_path / "original.sqlite", tmp_path / "other.sqlite"
    before, after = _config(original, routed=routed), _config(other, routed=routed)
    oid = _enqueue(board, paths, before, _doc("ar_own2"))
    assert oid is not None
    if committed:
        assert sync_outbox(board, paths, before)["ok"] and _bodies(original)
        outbox.retire_routes(board, "ar_own2", "local_only", reason="suppressed:test")
    attempt = sync_outbox(board, paths, after, retry_failed=True)
    assert attempt["ok"] is False and attempt["owner_mismatch"] == 1 and attempt["remedy"]
    assert attempt["committed"] == attempt["retracted"] == 0
    assert _bodies(other) == [] and bool(_bodies(original)) is committed  # nothing moved
    restored = sync_outbox(board, paths, before, retry_failed=True)
    assert restored["ok"] and restored["owner_mismatch"] == 0
    assert bool(_bodies(original)) is not committed and _bodies(other) == []


def test_renamed_sink_and_removed_route_are_reported_not_skipped(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    kb = tmp_path / "kb.sqlite"
    oid = _enqueue(board, paths, _config(kb, routed=True), _doc("ar_own3"))
    assert oid is not None
    renamed = sync_outbox(board, paths, _config(kb, routed=True, sink_id="kb2"))
    assert renamed["ok"] is False and renamed["owner_mismatch"] == 1
    assert [i.get("detail") for i in renamed["items"]] == ["sink_changed"]
    moved = sync_outbox(board, paths, _config(kb, routed=True, route_id="r2"))
    assert moved["ok"] is False and moved["unrouted"] == 1 and moved["unrouted_routes"] == ["r1"]
    switched = sync_outbox(board, paths, _config(kb, routed=False))  # routes -> [sink]
    assert switched["ok"] is False and switched["unrouted"] == 1
    assert _state(board, oid) == "PENDING" and _bodies(kb) == []
    assert sync_outbox(board, paths, _config(kb, routed=True))["ok"] and _bodies(kb)


def test_scoped_sync_is_not_failed_by_another_runs_work(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    original, other = tmp_path / "original.sqlite", tmp_path / "other.sqlite"
    now = _config(other, routed=False)
    _artifact(board, "ar_runa", "run-a")
    _artifact(board, "ar_runb", "run-b")
    _enqueue(board, paths, _config(original, routed=False), _doc("ar_runa"))  # queued earlier
    # run-b's own work at the current store: the withdrawal of a copy it delivered there.
    env = delivery.write_envelope(ObjectStore(board, paths.objects_dir), **_doc("ar_runb"),
                                  owner_fp=configured_owner(now, paths, None))
    outbox.enqueue(board, "sqlite", "ar_runb", env, op=outbox.OutboxOp.RETRACT)
    scoped = sync_outbox(board, paths, now, run_id="run-b")
    assert scoped["ok"] and scoped["retracted"] == 1 and scoped["owner_mismatch"] == 0
    full = sync_outbox(board, paths, now)
    assert full["ok"] is False and full["owner_mismatch"] == 1  # run-a's store is elsewhere
    assert _bodies(other) == [] and _bodies(original) == []


def test_legacy_unbound_rows_keep_route_matching_and_are_reported_unverified(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    kb = tmp_path / "kb.sqlite"
    env = delivery.write_envelope(ObjectStore(board, paths.objects_dir), **_doc("ar_legacy"))
    item, _ = outbox.enqueue(board, "sqlite", "ar_legacy", env)  # written before binding
    assert Owners(ObjectStore(board, paths.objects_dir))(env) is None
    result = sync_outbox(board, paths, _config(kb, routed=False))
    assert result["ok"] and result["committed"] == 1 and result["owner_unverified"] == 1
    assert _state(board, item.outbox_id) == "COMMITTED"


def test_moving_a_route_to_another_store_retires_the_old_copy_there(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    original, other = tmp_path / "original.sqlite", tmp_path / "other.sqlite"
    before, after = _config(original, routed=True), _config(other, routed=True)
    first = _enqueue(board, paths, before, _doc("ar_move"))
    assert sync_outbox(board, paths, before)["ok"] and _bodies(original)
    stats: Counter[str] = Counter()
    second = _enqueue(board, paths, after, _doc("ar_move", version=2), stats)
    assert stats["owner_retired"] == 1 and first is not None and second is not None
    (retract,) = board.execute("SELECT outbox_id, payload_hash FROM sink_outbox "
                               "WHERE op = 'RETRACT'").fetchall()
    assert retract[0] < second  # the old store's withdrawal is ordered first
    assert retract[1] == outbox.get(board, first).payload_hash  # bound to the old store
    moved = sync_outbox(board, paths, after)
    assert moved["committed"] == 1 and moved["owner_mismatch"] == 1 and not moved["ok"]
    assert _bodies(original) and _bodies(other)  # the old copy waits for its own store
    cleanup = sync_outbox(board, paths, before)
    assert cleanup["ok"] and cleanup["retracted"] == 1
    assert _bodies(original) == [] and _bodies(other)
    assert _state(board, second) == "COMMITTED"  # never settled by the other store's retract
    assert sync_outbox(board, paths, after)["ok"]


def test_default_to_routes_migration_withdraws_through_the_original_sink(
        board: sqlite3.Connection, tmp_path: Path, paths: AppPaths) -> None:
    original, other = tmp_path / "original.sqlite", tmp_path / "other.sqlite"
    default = _config(original, routed=False)
    _enqueue(board, paths, default, _doc("ar_migrate"))
    assert sync_outbox(board, paths, default)["ok"] and _bodies(original)
    migrated = AitopsyConfig(sink=default.sink, sink_routes=[SinkRouteConfig(
        route_id="main", kind="sqlite", destination=str(other), lanes=["local_only"])])
    _enqueue(board, paths, migrated, _doc("ar_migrate"))
    result = sync_outbox(board, paths, migrated)
    assert result["ok"] and result["committed"] == 1 and result["retracted"] == 1
    assert result["legacy_retract_route"] == "sqlite"
    assert _bodies(original) == [] and _bodies(other)
