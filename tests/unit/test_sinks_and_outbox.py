"""BYO-RAG sinks (round trips, plugins, optional extras, airlock) and outbox sync."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

import pytest

from aitopsy.board import outbox
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, PrivacyConfig, SinkConfig, load_config
from aitopsy.domain.backend import KnowledgeSink, ReceiptStatus
from aitopsy.errors import ExitCode, MissingDependencyError, PolicyBlockedError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.sinks import (
    build_sink,
    delivery_key_for,
    list_sink_descriptors,
    resolve_sinks,
    sync_outbox,
)
from aitopsy.sinks import registry as sink_registry
from aitopsy.sinks.external_exec import ExternalExecSink
from aitopsy.sinks.external_http import ExternalHttpSink
from aitopsy.sinks.markdown_vault import MarkdownVaultSink
from aitopsy.sinks.ragflow_http import RagflowHttpSink
from aitopsy.sinks.sqlite_kb import SqliteKbSink

REPO = Path(__file__).resolve().parents[2]
SK = "sk-" + "test" * 8  # assembled at runtime (OSS hygiene gate)
KEY = delivery_key_for("test-sink", "art-1")
DOC = {
    "artifact_id": "art-1",
    "kind": "knowledge_doc",
    "title": "WAL Checkpoints",
    "body": "Run `PRAGMA wal_checkpoint(TRUNCATE)` before copying.",
    "lane": "local_only",
}
CLOUD_OK = PrivacyConfig(default_lane="cloud", allow_cloud_egress=True)


class _FakeRag(BaseHTTPRequestHandler):
    """In-memory external_http (``/documents/{key}``) and RAGFlow dataset API."""

    docs: ClassVar[dict[str, dict[str, Any]]] = {}
    rag: ClassVar[dict[str, dict[str, Any]]] = {}
    calls: ClassVar[list[str]] = []
    fail_put: ClassVar[str | None] = None  # "503" or "timeout": store, then fail the response once

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, body: Any = None) -> None:
        raw = json.dumps(body if body is not None else {}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _route(self, method: str) -> None:
        cls, url = type(self), urlsplit(self.path)
        cls.calls.append(f"{method} {url.path}")
        if url.path.startswith("/documents/"):
            key = url.path.rsplit("/", 1)[1]
            if method == "PUT":
                env = json.loads(self._body())
                cls.docs[key] = {"remote_id": f"r-{key[:8]}", "content_hash": env["content_hash"]}
                mode, cls.fail_put = cls.fail_put, None
                if mode == "timeout":
                    time.sleep(1.5)
                return self._send(503 if mode == "503" else 200, cls.docs[key])
            if key not in cls.docs:
                return self._send(404)
            if method == "DELETE":
                cls.docs.pop(key)
            return self._send(200, cls.docs.get(key, {}))
        if url.path.endswith("/chunks"):
            return self._send(200, {"code": 0})
        if method == "GET":
            name = parse_qs(url.query).get("name", [""])[0]
            hits = [d for d in cls.rag.values() if d["name"] == name]
            return self._send(200, {"code": 0, "data": {"docs": hits, "total": len(hits)}})
        if method == "POST":
            raw = self._body()
            name = raw.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
            doc_id = f"d{len(cls.rag) + 1}-{name[8:16]}"
            cls.rag[doc_id] = {"id": doc_id, "name": name, "meta_fields": {}}
            return self._send(200, {"code": 0, "data": [cls.rag[doc_id]]})
        if method == "PUT":
            cls.rag[url.path.rsplit("/", 1)[1]]["meta_fields"] = json.loads(self._body())[
                "meta_fields"
            ]
            return self._send(200, {"code": 0})
        for doc_id in json.loads(self._body())["ids"]:  # DELETE
            cls.rag.pop(doc_id, None)
        return self._send(200, {"code": 0})

    def do_GET(self) -> None:
        self._route("GET")

    def do_PUT(self) -> None:
        self._route("PUT")

    def do_POST(self) -> None:
        self._route("POST")

    def do_DELETE(self) -> None:
        self._route("DELETE")


@pytest.fixture()
def rag_server() -> Iterator[str]:
    _FakeRag.docs, _FakeRag.rag, _FakeRag.calls, _FakeRag.fail_put = {}, {}, [], None
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeRag)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state").ensure()


SINK_FACTORIES: dict[str, Callable[[Path, str], KnowledgeSink]] = {
    "markdown_vault": lambda tmp, url: MarkdownVaultSink(tmp / "vault"),
    "jsonl_bundle": lambda tmp, url: build_sink(
        SinkConfig(kind="jsonl_bundle", destination=str(tmp / "b.jsonl")), resolve_paths(tmp)
    ),
    "sqlite": lambda tmp, url: SqliteKbSink(tmp / "kb.sqlite"),
    "external_http": lambda tmp, url: ExternalHttpSink(url),
    "ragflow": lambda tmp, url: RagflowHttpSink(url, "ds1"),
    "external_exec": lambda tmp, url: ExternalExecSink(
        [
            sys.executable,
            str(REPO / "examples" / "external_exec_sink.py"),
            "--store",
            str(tmp / "ext.json"),
        ]
    ),
}


@pytest.mark.parametrize("kind", sorted(SINK_FACTORIES))
def test_builtin_sink_round_trip(kind: str, tmp_path: Path, rag_server: str) -> None:
    sink = SINK_FACTORIES[kind](tmp_path, rag_server)
    assert isinstance(sink, KnowledgeSink)
    first = sink.upsert(KEY, DOC)
    assert first.status in (ReceiptStatus.COMMITTED, ReceiptStatus.ACCEPTED_ASYNC)
    match = sink.lookup(KEY)
    assert match is not None and match.content_hash == first.content_hash
    assert sink.verify([KEY]).ok
    again = sink.upsert(KEY, DOC)  # idempotent re-delivery
    assert again.content_hash == first.content_hash
    if kind == "ragflow":
        assert len(_FakeRag.rag) == 1
    if kind == "external_http":
        assert len(_FakeRag.docs) == 1
    assert sink.retract(KEY).status is ReceiptStatus.RETRACTED
    after = sink.verify([KEY])
    assert not after.ok and after.missing == (KEY,)
    assert sink.lookup(KEY) is None


def test_local_sink_extras(tmp_path: Path) -> None:
    vault = MarkdownVaultSink(tmp_path / "vault")
    rel = vault.upsert(KEY, DOC).remote_id
    text = (vault.root / str(rel)).read_text(encoding="utf-8")
    assert text.startswith("---\naitopsy_delivery_key:") and "# WAL Checkpoints" in text
    (vault.root / str(rel)).write_text(text + "\nmy own note\n", encoding="utf-8")
    conflict = vault.upsert(KEY, {**DOC, "body": "new version"})
    assert conflict.status is ReceiptStatus.REJECTED
    assert conflict.detail["reason"] == "user_edit_conflict"
    assert "my own note" in (vault.root / str(rel)).read_text(encoding="utf-8")
    kb = SqliteKbSink(tmp_path / "kb.sqlite")
    kb.upsert(KEY, DOC)
    assert kb.search("wal_checkpoint truncate")[0].meta["delivery_key"] == KEY
    bundle = build_sink(
        SinkConfig(kind="jsonl_bundle", destination=str(tmp_path / "b.jsonl")),
        resolve_paths(tmp_path),
    )
    other = delivery_key_for("test-sink", "art-2")
    bundle.upsert(KEY, DOC)
    bundle.upsert(other, {**DOC, "artifact_id": "art-2"})
    bundle.retract(KEY)
    assert bundle.compact() == {"live": 1, "dropped": 2, "torn": 0}
    assert bundle.verify([other]).ok


def test_sink_entry_point_plugin(
    tmp_path: Path, paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "aitopsy_demo_sink_plugin.py").write_text(
        "from aitopsy.sinks.jsonl_bundle import JsonlBundleSink\n"
        "def factory(sink_config, paths):\n"
        "    return JsonlBundleSink(paths.state_dir / 'plugin.jsonl', sink_id='demo')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    ep = EntryPoint("demo", "aitopsy_demo_sink_plugin:factory", "aitopsy.sinks.v1")
    monkeypatch.setattr(sink_registry, "entry_points", lambda group: [ep])
    listed = [d for d in list_sink_descriptors() if d["kind"] == "plugin"]
    assert listed == [
        {
            "kind": "plugin",
            "source": "entry_point",
            "name": "demo",
            "value": ep.value,
            "distribution": None,
        }
    ]
    assert "aitopsy_demo_sink_plugin" not in sys.modules  # listing never imports
    cfg = AitopsyConfig(sink=SinkConfig(kind="plugin", plugin="demo"))
    (sink,) = resolve_sinks(cfg, paths)
    assert sink.sink_id == "demo" and sink.upsert(KEY, DOC).status is ReceiptStatus.COMMITTED
    kinds = {d["kind"] for d in list_sink_descriptors()}
    assert set(SinkConfig.CHOICES["kind"]) == kinds


@pytest.mark.parametrize(
    ("kind", "modules", "extra"),
    [
        ("pgvector", ("psycopg",), "pgvector"),
        ("lancedb", ("lancedb",), "lancedb"),
        ("llamaindex", ("llama_index", "llama_index.core"), "llamaindex"),
    ],
)
def test_optional_sinks_exit_3_when_extra_missing(
    kind: str,
    modules: tuple[str, ...],
    extra: str,
    paths: AppPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)
    cfg = SinkConfig(
        kind=kind, destination="postgresql://127.0.0.1/kb" if kind == "pgvector" else None
    )
    with pytest.raises(MissingDependencyError) as exc:
        build_sink(cfg, paths)
    assert exc.value.exit_code == ExitCode.DEPENDENCY
    assert f"uv sync --extra {extra}" in exc.value.message


# -- outbox sync -----------------------------------------------------------------------
def _enqueue(
    board: sqlite3.Connection,
    paths: AppPaths,
    sink_id: str,
    doc: dict[str, Any],
    lane: str = "local_only",
    op: outbox.OutboxOp = outbox.OutboxOp.UPSERT,
) -> int:
    digest = ObjectStore(board, paths.objects_dir).put_json(doc)
    item, _ = outbox.enqueue(board, sink_id, doc["artifact_id"], digest, op=op, lane=lane)
    return item.outbox_id


@pytest.mark.parametrize("failure", ["503", "timeout"])
def test_sync_outbox_retry_after_transient_failure_converges_to_one_doc(
    failure: str, board: sqlite3.Connection, paths: AppPaths, rag_server: str
) -> None:
    sink = ExternalHttpSink(rag_server, sink_id="kb", timeout_s=0.5)
    oid = _enqueue(board, paths, "kb", DOC)
    _FakeRag.fail_put = failure  # the remote write lands, the ACK is lost
    first = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])
    assert first["failed"] == 1 and not first["ok"]
    assert outbox.get(board, oid).state is outbox.OutboxState.FAILED_RETRYABLE
    assert sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])["failed"] == 0  # backoff
    second = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink], retry_failed=True)
    assert second["reconciled"] == 1 and second["ok"]
    assert outbox.get(board, oid).state is outbox.OutboxState.COMMITTED
    assert len(_FakeRag.docs) == 1
    assert sum(c.startswith("PUT") for c in _FakeRag.calls) == 1  # never written twice
    retract_id = _enqueue(board, paths, "kb", DOC, op=outbox.OutboxOp.RETRACT)
    third = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])
    assert third["retracted"] == 1 and _FakeRag.docs == {}
    assert outbox.get(board, retract_id).state is outbox.OutboxState.COMMITTED
    assert outbox.get(board, oid).state is outbox.OutboxState.RETRACTED


def test_sync_outbox_default_vault_writes_receipts(
    board: sqlite3.Connection, paths: AppPaths
) -> None:
    oid = _enqueue(board, paths, "markdown_vault", DOC)
    result = sync_outbox(board, paths, AitopsyConfig())
    assert result["committed"] == 1 and result["sinks"] == ["markdown_vault"]
    (receipt,) = outbox.receipts(board, oid)
    assert receipt["status"] == "COMMITTED" and receipt["content_hash"]
    assert sync_outbox(board, paths, AitopsyConfig())["items"] == []  # nothing left to do


def test_airlock_blocks_private_and_secret_docs_from_cloud_sinks(
    board: sqlite3.Connection, paths: AppPaths, rag_server: str
) -> None:
    cfg = AitopsyConfig(privacy=CLOUD_OK)
    remote = ExternalHttpSink("https://kb.example.com/v1", sink_id="cloud", privacy=CLOUD_OK)
    private_id = _enqueue(board, paths, "cloud", {**DOC, "lane": "private"}, lane="private")
    blocked = sync_outbox(board, paths, cfg, sinks=[remote])
    assert blocked["blocked"] == 1 and blocked["items"][0]["error"]["exit_code"] == 6
    assert outbox.get(board, private_id).state is outbox.OutboxState.PENDING
    # A loopback server declared as cloud lane: the secret never reaches the wire.
    cloud = ExternalHttpSink(
        rag_server, sink_id="c2", privacy=CLOUD_OK, options={"lanes": ["cloud"]}
    )
    secret = {**DOC, "artifact_id": "art-9", "lane": "cloud", "body": f"export KEY={SK}"}
    _enqueue(board, paths, "c2", secret, lane="cloud")
    result = sync_outbox(board, paths, cfg, sinks=[cloud])
    assert result["blocked"] == 1
    assert result["items"][0]["error"]["details"]["rule"] == "airlock.residual_secret"
    assert _FakeRag.calls == []
    with pytest.raises(PolicyBlockedError):  # direct use outside sync is gated too
        cloud.upsert(delivery_key_for("c2", "art-9"), secret)
    clean = {**DOC, "artifact_id": "art-10", "lane": "cloud"}
    _enqueue(board, paths, "c2", clean, lane="cloud")
    assert sync_outbox(board, paths, cfg, sinks=[cloud])["committed"] == 1
    assert sync_outbox(board, paths, AitopsyConfig(), sinks=[remote])["blocked"] == 1


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_sync_closes_command_owned_sqlite_on_return(
    paths: AppPaths, tmp_path: Path, routed: bool, failure: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from aitopsy.commands.verify_sync import run_sync
    from aitopsy.sinks.routing import route_from_sink

    sink = SqliteKbSink(tmp_path / "out.sqlite")
    handle = sink.conn  # keep a strong reference so garbage collection cannot hide a leak
    target = route_from_sink(sink) if routed else sink
    monkeypatch.setattr("aitopsy.sinks.resolve_sinks", lambda *_: [target])
    ctx = SimpleNamespace(paths=paths, config=AitopsyConfig())
    args = SimpleNamespace(run_id=None, retry=False)
    if failure:
        def interrupt(*args, **kwargs):
            raise OSError("interrupted sync")

        monkeypatch.setattr("aitopsy.sinks.sync_outbox", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            run_sync(args, ctx)
    else:
        assert run_sync(args, ctx)["ok"]
    with pytest.raises(sqlite3.ProgrammingError):
        handle.execute("SELECT 1")


def test_example_config_parses() -> None:
    cfg = load_config(REPO / "examples" / "config.example.toml")
    from aitopsy.federation.manifest import load_manifest

    assert cfg.inference.mode == "none" and cfg.inference.endpoint is None
    assert cfg.sink.kind == "markdown_vault"
    manifest = load_manifest(REPO / "examples" / "federation.example.toml",
                             buckets=cfg.privacy.buckets)
    assert manifest.sources
    assert cfg.privacy.allow_cloud_egress is False
    assert cfg.sink.options["embedder"] == "fts5_bm25"
