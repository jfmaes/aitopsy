"""Wave 5B: ``[[sink.routes]]`` dispatch, per-operation route policy, strict sink lanes."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from aitopsy.board import outbox
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, PrivacyConfig, SinkConfig, SinkRouteConfig
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.sinks import (
    SinkRoute,
    check_route,
    resolve_routes,
    resolve_sinks,
    route_from_sink,
    select_route_for_doc,
    sync_outbox,
)
from aitopsy.sinks.external_http import ExternalHttpSink
from aitopsy.sinks.jsonl_bundle import JsonlBundleSink
from aitopsy.sinks.registry import remote_lanes
from aitopsy.sinks.sqlite_kb import SqliteKbSink
from aitopsy.sinks.vector_common import (
    VectorSinkBase,
    dsn_destination,
    dsn_is_local,
    strict_lanes,
    uri_is_remote,
)

CLOUD_OK = PrivacyConfig(default_lane="cloud", allow_cloud_egress=True)
LAN_HOST = ".".join(("10", "1", "2", "3"))


class _Kb(BaseHTTPRequestHandler):
    docs: ClassVar[dict[str, dict[str, Any]]] = {}

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, body: Any = None) -> None:
        raw = json.dumps(body or {}).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_PUT(self) -> None:
        env = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = self.path.rsplit("/", 1)[1]
        type(self).docs[key] = {"content_hash": env["content_hash"], "doc": env["document"]}
        self._send(200, {"content_hash": env["content_hash"]})

    def do_GET(self) -> None:
        doc = type(self).docs.get(self.path.rsplit("/", 1)[1])
        self._send(200, doc) if doc else self._send(404)

    def do_DELETE(self) -> None:
        gone = type(self).docs.pop(self.path.rsplit("/", 1)[1], None)
        self._send(200 if gone else 404)


@pytest.fixture()
def kb_url() -> Iterator[str]:
    _Kb.docs = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Kb)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state").ensure()


def _routed(tmp_path: Path, kb_url: str = "http://127.0.0.1:9", **privacy: Any) -> AitopsyConfig:
    return AitopsyConfig(
        privacy=PrivacyConfig(default_lane="cloud", allow_cloud_egress=True, **privacy),
        sink_routes=[
            SinkRouteConfig(
                route_id="private-kb",
                kind="sqlite",
                destination=str(tmp_path / "kb.sqlite"),
                lanes=["local_only", "private"],
                buckets=["general_dev", "work_confidential", "personal"],
                options={"projects": ["proj-a"]},
            ),
            SinkRouteConfig(
                route_id="cloud-kb",
                kind="external_http",
                destination=kb_url,
                buckets=["general_dev"],
                options={"lanes": ["cloud"]},  # a loopback stand-in treated as cloud
            ),
        ],
    )


def _env(**kw: Any) -> dict[str, Any]:
    base = {"artifact_id": "ar1", "version": 1, "project_key": "proj-a", "lane": "cloud",
            "bucket": "general_dev", "route_id": None, "kind": "rule", "title": "T",
            "body": "Run `make test` before pushing."}  # fmt: skip
    return {**base, **kw}


def test_routes_resolve_to_their_own_sinks_and_fall_back_to_sink(
    tmp_path: Path, paths: AppPaths
) -> None:
    routes = resolve_routes(_routed(tmp_path), paths)
    assert [r.route_id for r in routes] == ["private-kb", "cloud-kb"]
    private, cloud = routes
    assert isinstance(private.sink, SqliteKbSink) and isinstance(cloud.sink, ExternalHttpSink)
    assert private.lanes == (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)
    assert cloud.lanes == (PrivacyLane.CLOUD,)
    assert [s.route_id for s in resolve_sinks(_routed(tmp_path), paths)] == [  # type: ignore[attr-defined]
        "private-kb", "cloud-kb",
    ]  # fmt: skip
    (legacy,) = resolve_routes(AitopsyConfig(), paths)
    assert legacy.route_id is None and legacy.sink_id == "markdown_vault"


def test_route_policy_enforces_bucket_floor_lane_and_compartment(
    tmp_path: Path, paths: AppPaths
) -> None:
    cfg = _routed(tmp_path)
    private, cloud = resolve_routes(cfg, paths)
    assert check_route(cloud, _env(), scan=True)[0] is PrivacyLane.CLOUD
    assert check_route(private, _env())[0] is PrivacyLane.LOCAL_ONLY

    def rule(route: SinkRoute, env: dict[str, Any]) -> str:
        with pytest.raises(PolicyBlockedError) as exc:
            check_route(route, env, scan=True)
        return str(exc.value.details["rule"])

    assert rule(cloud, _env(bucket="personal")) == "route.bucket_not_eligible"
    assert rule(cloud, _env(lane="local_only")) == "sink.lane_not_accepted"
    assert rule(private, _env(project_key="proj-b", lane="local_only")) == "taint.compartment_cross"
    floored = route_from_sink(cloud.sink, cfg.privacy)  # no bucket restriction of its own
    assert rule(floored, _env(bucket="infra_ops")) == "sink.lane_not_accepted"  # floor local_only
    assert rule(floored, _env(bucket="mystery")) == "sink.lane_not_accepted"  # unknown -> private
    secret = "sk-" + "live-" + "W3" * 10
    assert rule(cloud, _env(body=f"export KEY={secret}")) == "airlock.residual_secret"
    assert select_route_for_doc(cfg, _env()).route_id == "private-kb"  # type: ignore[union-attr]
    assert select_route_for_doc(cfg, _env(project_key="proj-b")).route_id == "private-kb"  # type: ignore[union-attr]  # cloud knowledge is compartment-free
    assert select_route_for_doc(cfg, _env(project_key="proj-b", lane="local_only")) is None
    assert select_route_for_doc(cfg, _env(bucket="personal", project_key="proj-z")) is None


def test_route_config_rejects_ineligible_buckets_and_embedders(
    tmp_path: Path, paths: AppPaths
) -> None:
    bad = AitopsyConfig(
        privacy=CLOUD_OK,
        sink_routes=[SinkRouteConfig(route_id="c", kind="external_http",
                                     destination="https://kb.example.com",
                                     buckets=["personal"])],
    )  # fmt: skip
    with pytest.raises(ConfigError, match="floor private"):
        resolve_routes(bad, paths)

    class _CloudEmbedded(JsonlBundleSink):
        embedder = type("E", (), {"embedder_id": "remote", "lane": PrivacyLane.CLOUD})()

    with pytest.raises(ConfigError, match="embedder lane cloud"):
        route_from_sink(_CloudEmbedded(tmp_path / "x.jsonl"))


# Delivery ids compile queues under for each route of ``_routed`` (``configured_sink_id``):
# sync only lets a route act on rows queued under a sink id it answers to (a renamed sink
# never inherits earlier work), so the fixture rows use the real ids.
_ROUTE_SINK_IDS = {"private-kb": "sqlite", "cloud-kb": "external_http"}


def _put(board: sqlite3.Connection, paths: AppPaths, route_id: str | None, env: dict) -> int:
    digest = ObjectStore(board, paths.objects_dir).put_json({**env, "route_id": route_id})
    sink_id = _ROUTE_SINK_IDS.get(route_id or "", "s")
    item, _ = outbox.enqueue(board, sink_id, env["artifact_id"], digest, lane=env["lane"],
                             route_id=route_id)  # fmt: skip
    return item.outbox_id


def test_sync_dispatches_per_route_and_compartments_search(
    board: sqlite3.Connection, tmp_path: Path, paths: AppPaths, kb_url: str
) -> None:
    cfg = _routed(tmp_path, kb_url)
    a = _put(board, paths, "private-kb", _env(artifact_id="a1", lane="local_only"))
    b = _put(board, paths, "cloud-kb", _env(artifact_id="b1"))
    stray = _put(board, paths, "cloud-kb", _env(artifact_id="c1", bucket="personal"))
    unrouted = _put(board, paths, None, _env(artifact_id="d1"))
    result = sync_outbox(board, paths, cfg)
    assert result["routes"] == ["private-kb", "cloud-kb"] and result["unrouted"] == 1
    assert result["committed"] == 2 and result["blocked"] == 1
    assert outbox.get(board, a).state is outbox.OutboxState.COMMITTED
    assert outbox.get(board, b).state is outbox.OutboxState.COMMITTED
    assert outbox.get(board, stray).state is outbox.OutboxState.PENDING
    assert outbox.get(board, unrouted).state is outbox.OutboxState.PENDING
    (remote,) = _Kb.docs.values()
    assert remote["doc"]["route_id"] == "cloud-kb" and remote["doc"]["version"] == 1
    kb = SqliteKbSink(tmp_path / "kb.sqlite")
    hits = kb.search("make test", project_key="proj-a")
    assert [h.meta["project_key"] for h in hits] == ["proj-a"]
    assert kb.search("make test", project_key="proj-b") == []
    row = kb.conn.execute("SELECT version, bucket FROM documents").fetchone()
    assert (row["version"], row["bucket"]) == ("1", "general_dev")


def test_sink_lanes_derive_from_addresses_and_only_narrow() -> None:
    loop = "http://127.0.0.1:9"
    assert remote_lanes(loop) == (PrivacyLane.LOCAL_ONLY,)
    assert remote_lanes(loop, {"lanes": ["cloud"]}) == (PrivacyLane.CLOUD,)
    assert PrivacyLane.PRIVATE in remote_lanes(loop, {"accept_private": True})
    with pytest.raises(ConfigError):
        remote_lanes(loop, {"lanes": ["private"]})  # widening needs accept_private
    with pytest.raises(ConfigError):
        remote_lanes("https://kb.example.com", {"lanes": ["local_only"]})
    assert dsn_is_local("postgresql:///kb?host=/var/run/postgresql")
    assert dsn_is_local("dbname=kb host=127.0.0.1 port=5432", env={})
    assert dsn_is_local("dbname=kb", env={})
    assert not dsn_is_local("dbname=kb", env={"PGHOST": "db.example.com"})
    assert not dsn_is_local(f"host=127.0.0.1,{LAN_HOST} dbname=kb", env={})
    assert not dsn_is_local("postgresql://u:pw@db.example.com:5432/kb")
    assert not dsn_is_local(f"postgresql://u@localhost/kb?host={LAN_HOST}")
    assert "pw" not in dsn_destination("postgresql://u:pw@db.example.com/kb")
    remote = strict_lanes(False, {}, "pgvector")
    assert remote == (PrivacyLane.CLOUD,)
    with pytest.raises(ConfigError):
        strict_lanes(False, {"lanes": ["local_only"]}, "pgvector")  # no config override
    assert strict_lanes(True, {}, "lancedb", default_private=True)[-1] is PrivacyLane.PRIVATE
    assert uri_is_remote("s3://bucket/kb") and uri_is_remote("db://cloud-kb")
    assert not uri_is_remote("file:///tmp/kb") and not uri_is_remote("./kb")


@pytest.mark.parametrize("default_private", [True, False])
def test_local_vector_privacy_options_require_literal_booleans(default_private: bool) -> None:
    for bad in ("false", "true", 1):
        with pytest.raises(ConfigError):
            strict_lanes(True, {"accept_private": bad}, "test", default_private=default_private)
    for opted_in in (False, True):
        lanes = strict_lanes(
            True, {"accept_private": opted_in}, "test", default_private=default_private
        )
        assert (PrivacyLane.PRIVATE in lanes) is opted_in


class _Probe(VectorSinkBase):
    def __init__(self, embedder: Any) -> None:
        self.sink_id, self.embedder, self.privacy = "probe", embedder, PrivacyConfig()


def test_vector_sinks_require_provenance_before_embedding() -> None:
    from aitopsy.embedding import Fts5Bm25Embedder
    from aitopsy.policy.taint import TaintLabel

    probe = _Probe(Fts5Bm25Embedder(16))
    with pytest.raises(PolicyBlockedError) as exc:
        probe._label({"title": "no lane"}, None)
    assert exc.value.details["rule"] == "sink.label_required"
    label = probe._label({"lane": "local_only", "project_key": "p"}, None)
    assert len(probe._vector({"title": "t", "body": "b"}, label)) == 16
    supplied = TaintLabel(PrivacyLane.PRIVATE, "p")
    assert probe._label({}, supplied) is supplied
    assert ReceiptStatus.COMMITTED  # ABI import sanity
    assert SinkConfig().kind == "markdown_vault"


def test_stricter_lane_cannot_strand_old_copy(board, tmp_path, paths, kb_url, monkeypatch):
    from types import SimpleNamespace

    from aitopsy.pipeline.delivery import retract_abandoned_routes
    from aitopsy.pipeline.verify import _i6

    cfg = _routed(tmp_path, kb_url)
    doc = _env(route_id="cloud-kb")
    store = ObjectStore(board, paths.objects_dir)
    body = store.put_text(doc["body"])
    board.execute(
        "INSERT INTO artifacts(artifact_id,kind,title,body_hash,privacy_lane,status,created_at,"
        "updated_at,project_key,bucket) VALUES('ar1','rule','T',?,'cloud','VERIFIED','n','n',"
        "'proj-a','general_dev')", (body,))
    outbox.enqueue(board, "external_http", "ar1", store.put_json(doc),
                   lane="cloud", route_id="cloud-kb")
    assert sync_outbox(board, paths, cfg)["committed"] == 1 and _Kb.docs
    board.execute("UPDATE artifacts SET privacy_lane='private', bucket='personal'")
    assert retract_abandoned_routes(board, "ar1", "private", keep=("sqlite", "private-kb")) == 1

    def unexpected(*args):
        raise AssertionError("a key-only retract read an envelope")

    monkeypatch.setattr("aitopsy.sinks.sync_engine.load_envelope", unexpected)
    result = sync_outbox(board, paths, cfg)
    assert result["retracted"] == 1 and not result["blocked"] and not _Kb.docs
    assert _i6(SimpleNamespace(conn=board, private_backend=False)) == []


@pytest.mark.parametrize("kind", ["plugin", "sqlite"])
def test_default_custom_sink_dispatches_new_and_legacy_rows(kind, board, tmp_path, paths):
    from aitopsy.config import SinkConfig
    from aitopsy.pipeline.delivery import resolve_destination

    sink = SqliteKbSink(tmp_path / "custom.sqlite", sink_id="demo")
    opts = {"sink_id": "demo"} if kind == "sqlite" else {}
    cfg = AitopsyConfig(sink=SinkConfig(kind, plugin="demo", options=opts))
    doc = _env(lane="local_only")
    assert resolve_destination(cfg, PrivacyLane.LOCAL_ONLY, "general_dev", doc) == ("demo", None)
    for count, name in enumerate(("demo", kind)):
        aid = f"doc_{count}"
        env = ObjectStore(board, paths.objects_dir).put_json({**doc, "artifact_id": aid})
        outbox.enqueue(board, name, aid, env)
    assert sync_outbox(board, paths, cfg, sinks=[sink])["committed"] == 2


def test_retirals_cover_ambiguous_attempts_and_leave_kept_route_alone(board):
    from aitopsy.pipeline.delivery import retract_abandoned_routes

    for idx, route in enumerate(("inflight", "retry", "pending", "current")):
        row, _ = outbox.enqueue(board, "sqlite", "x", f"{idx:064x}", route_id=route)
        if route != "pending":
            outbox.claim_item(board, row.outbox_id)
        if route == "retry":
            outbox.mark_failed(board, row.outbox_id, "timeout")
    assert retract_abandoned_routes(board, "x", "private", keep=("sqlite", "current")) == 2
    assert retract_abandoned_routes(board, "x", "private", keep=("sqlite", "current")) == 0
    assert dict(board.execute("SELECT route_id,state FROM sink_outbox WHERE op='UPSERT'")) == {
        "inflight": "IN_FLIGHT", "retry": "RETRACTED", "pending": "RETRACTED",
        "current": "IN_FLIGHT"}
    assert {r[0] for r in board.execute("SELECT route_id FROM sink_outbox WHERE op='RETRACT'")} == {
        "inflight", "retry"}
