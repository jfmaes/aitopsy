"""Wave 9 W9-4: backend-free PRIVATE delivery to the built-in local SQLite sink only."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import compile as comp
from aitopsy.pipeline import delivery
from aitopsy.sinks.private_delivery import can_deliver_private, local_path_ok
from aitopsy.sinks.registry import delivery_key_for
from aitopsy.sinks.routing import select_route_for_doc
from aitopsy.sinks.sqlite_kb import SqliteKbSink
from aitopsy.sinks.sync_engine import sync_outbox

DOC = {"artifact_id": "ar_1", "version": 1, "kind": "rule", "project_key": "atlas-1234abcd",
       "lane": "private", "bucket": "work_confidential", "title": "t", "body": "b"}
OK_SINK = {"kind": "sqlite", "options": {"accept_private": True}}


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})


def _cfg(sink: dict[str, Any] | None = None, routes: list[dict[str, Any]] | None = None,
         **privacy: Any) -> AitopsyConfig:
    data: dict[str, Any] = {"sink": dict(sink or OK_SINK)}
    if routes is not None:
        data["sink"]["routes"] = routes
    if privacy:
        data["privacy"] = privacy
    return config_from_mapping(data)


def _ok(cfg: AitopsyConfig, paths: AppPaths, *, sink_id: str = "sqlite",
        route_id: str | None = None, doc: dict[str, Any] | None = None) -> bool:
    return can_deliver_private(cfg, paths, sink_id=sink_id, route_id=route_id,
                               document=doc or DOC)


def test_default_sqlite_sink_is_eligible_without_private_backend(paths) -> None:
    cfg = _cfg()
    assert not cfg.privacy.private_backend
    assert _ok(cfg, paths)
    assert _ok(cfg, paths, doc={**DOC, "lane": "local_only"})  # bucket floor -> private
    assert not _ok(cfg, paths, doc={**DOC, "lane": "local_only", "bucket": "general_dev"})
    assert not _ok(cfg, paths, doc={**DOC, "bucket": "no_such_bucket"})
    assert not _ok(cfg, paths, doc={**DOC, "project_key": "__unknown__:st1"})
    assert not _ok(cfg, paths, doc={**DOC, "project_key": None})
    sqlite_dest = _cfg({"kind": "sqlite", "destination": "kb/private.sqlite",
                        "options": {"accept_private": True, "embedder": "fts5_bm25"}})
    assert _ok(sqlite_dest, paths)


@pytest.mark.parametrize("sink", [
    {"kind": "sqlite"},
    {"kind": "sqlite", "options": {"accept_private": "true"}},
    {"kind": "sqlite", "destination": "https://kb.example.com/db",
     "options": {"accept_private": True}},
    {"kind": "sqlite", "destination": "file:///tmp/kb.sqlite",
     "options": {"accept_private": True}},
    {"kind": "sqlite", "destination": "\\\\fileserver\\share\\kb.sqlite",
     "options": {"accept_private": True}},
    {"kind": "sqlite", "destination": "$HOME/kb.sqlite", "options": {"accept_private": True}},
    {"kind": "sqlite", "options": {"accept_private": True, "embedder": "openai_http",
                                   "embedding_endpoint": "https://emb.example.com/v1",
                                   "embedding_model": "m"}},
    {"kind": "sqlite", "options": {"accept_private": True, "lanes": ["local_only"]}},
    {"kind": "markdown_vault", "options": {"accept_private": True}},
    {"kind": "jsonl_bundle", "options": {"accept_private": True}},
    {"kind": "external_http", "destination": "https://kb.example.com",
     "options": {"accept_private": True}},
])
def test_fail_closed_destinations(paths, sink: dict[str, Any]) -> None:
    cfg = _cfg(sink)
    assert not _ok(cfg, paths, sink_id=sink["kind"])


def test_routes_identity_lanes_and_compartments(paths) -> None:
    routes = [
        {"route_id": "vault", "kind": "markdown_vault", "lanes": ["private"]},
        {"route_id": "kb", "kind": "sqlite", "lanes": ["private"],
         "options": {"accept_private": True, "projects": ["atlas-1234abcd"]}},
        {"route_id": "kb-local", "kind": "sqlite", "lanes": ["local_only"],
         "options": {"accept_private": True}},
        {"route_id": "rag", "kind": "external_http", "destination": "http://127.0.0.1:9",
         "lanes": ["private"], "options": {"accept_private": True}},
    ]
    cfg = _cfg({"kind": "markdown_vault"}, routes)
    assert _ok(cfg, paths, route_id="kb")
    assert not _ok(cfg, paths, sink_id="external_http", route_id="kb")  # spoofed sink id
    assert not _ok(cfg, paths, route_id="kb-local")  # route lanes exclude private
    assert not _ok(cfg, paths, sink_id="markdown_vault", route_id="vault")
    assert not _ok(cfg, paths, sink_id="external_http", route_id="rag")  # network endpoint
    assert not _ok(cfg, paths, route_id="ghost")
    assert not _ok(cfg, paths, route_id="kb", doc={**DOC, "project_key": "other-00000000"})
    assert not _ok(cfg, paths, sink_id="markdown_vault")  # default [sink] is no sqlite
    chosen = select_route_for_doc(cfg, DOC)
    assert chosen is not None and chosen.route_id == "kb"  # deliverable route preferred
    backed = _cfg({"kind": "markdown_vault"}, routes, private_backend="vault-host")
    chosen = select_route_for_doc(backed, DOC)
    assert chosen is not None and chosen.route_id == "vault"  # legacy first match kept
    claimed = _cfg(OK_SINK, [{"route_id": "kb", "kind": "sqlite", "lanes": ["private"],
                              "options": {"accept_private": True}}])
    assert not _ok(claimed, paths)  # a route claims the doc: default [sink] is not it


def _seed(conn: sqlite3.Connection, project: str) -> dict[str, Any]:
    span = "c2:0-0#0-4@0000abcd"
    with immediate(conn):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, "
            "bucket) VALUES ('kp', 'r1', 'c2', 0, 'rule', 'keep secrets local', 'q', ?, '[]', "
            "?, 't', 'now', 'private', 'work_confidential')", (span, project))
        conn.execute(
            "INSERT INTO decision_records (decision_id, project_key, statement, span_refs_json, "
            "created_at) VALUES ('dr_p', ?, 'keep secrets local', ?, 'now')",
            (project, json.dumps([span])))
        conn.execute(
            "INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, payload_json, "
            "created_at) VALUES (?, 0, 'r1', 'ADD_DECISION', 'dr_p', ?, 'now')",
            (project, json.dumps({"candidate_ids": ["kp"], "floor_lane": "private"})))
    row = conn.execute("SELECT d.*, f.payload_json FROM decision_records d JOIN project_folds f "
                       "ON f.new_id = d.decision_id").fetchone()
    return dict(row)


@pytest.mark.parametrize(("sink", "held"), [(OK_SINK, False),
                                             ({"kind": "markdown_vault"}, True)])
def test_compile_enqueues_private_only_to_eligible_sqlite(
    board, run, paths, monkeypatch, sink: dict[str, Any], held: bool,
) -> None:
    project = "atlas-1234abcd"
    dec = _seed(board, project)
    monkeypatch.setattr(comp, "_pull", lambda *a, **k: (
        [(json.loads(dec["span_refs_json"])[0], "keep secrets local")], [PrivacyLane.PRIVATE]))
    stats: Counter[str] = Counter()
    comp._compile_decision(board, None, ObjectStore(board, paths.objects_dir), _cfg(sink),
                           run, dec, stats, paths=paths)
    rows = board.execute("SELECT sink_id, privacy_lane FROM sink_outbox").fetchall()
    if held:
        assert stats["held_private"] == 1 and rows == []
    else:
        assert stats["enqueued"] == 1 and [tuple(r) for r in rows] == [("sqlite", "private")]


def _enqueue(conn: sqlite3.Connection, paths: AppPaths, sink_id: str, doc: dict[str, Any]
             ) -> int:
    store = ObjectStore(conn, paths.objects_dir)
    body = store.put_text(doc["body"], kind="artifact")
    with immediate(conn):
        conn.execute(
            "INSERT OR IGNORE INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
            "status, created_at, updated_at, project_key, bucket) VALUES (?, 'rule', 't', ?, "
            "?, 'VERIFIED', 'now', 'now', ?, ?)",
            (doc["artifact_id"], body, doc["lane"], doc["project_key"], doc["bucket"]))
    env = delivery.write_envelope(store, **doc, route_id=None)
    item, _ = outbox.enqueue(conn, sink_id, doc["artifact_id"], env, lane=doc["lane"])
    return item.outbox_id


def test_sync_blocks_ineligible_private_and_reads_back_sqlite(board, paths, tmp_path) -> None:
    oid = _enqueue(board, paths, "markdown_vault", DOC)
    blocked = sync_outbox(board, paths, _cfg({"kind": "markdown_vault"}))
    assert blocked["blocked"] == 1
    assert blocked["items"][0]["error"]["details"]["rule"] == "private.backend_required"
    assert outbox.get(board, oid).state is outbox.OutboxState.PENDING
    kb = tmp_path / "kb.sqlite"
    doc = {**DOC, "artifact_id": "ar_2"}
    _enqueue(board, paths, "sqlite", doc)
    cfg = _cfg({"kind": "sqlite", "destination": str(kb), "options": {"accept_private": True}})
    done = sync_outbox(board, paths, cfg)
    assert done["committed"] == 1 and done["blocked"] == 0
    hit = SqliteKbSink(kb).lookup(delivery_key_for("sqlite", "ar_2", None))
    assert hit is not None and hit.content_hash
    no_optin = _cfg({"kind": "sqlite", "destination": str(kb)})
    doc3 = {**DOC, "artifact_id": "ar_3"}
    _enqueue(board, paths, "sqlite", doc3)
    assert sync_outbox(board, paths, no_optin)["blocked"] == 1


def test_local_path_rules() -> None:
    assert local_path_ok(None) and local_path_ok("kb/x.sqlite") and local_path_ok("C:\\kb\\x.db")
    for bad in ("", ":memory:", "s3://bucket/x", "file:x.db", "//host/share", "a\x00b", "`x`"):
        assert not local_path_ok(bad)
