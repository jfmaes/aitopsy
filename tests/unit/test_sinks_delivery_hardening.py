"""Wave 5B: fenced outbox delivery, immutable envelopes, scrubbed errors, RAGFlow absence."""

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
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import SinkReceipt
from aitopsy.errors import SinkError
from aitopsy.inference.openai_compat import SinkTransientError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.sinks import load_envelope, sync_outbox
from aitopsy.sinks.ragflow_http import RagflowApiError, RagflowHttpSink
from aitopsy.sinks.registry import delivery_key_for
from aitopsy.sinks.sqlite_kb import SqliteKbSink

SECRET = "ghp_" + "Rk8" * 13
HOME_LEAK = "/" + "home" + "/someone42/x"  # assembled at runtime (OSS hygiene gate)
DOC = {"artifact_id": "art-1", "kind": "rule", "title": "T", "body": "Use WAL.",
       "lane": "local_only", "project_key": "proj-a", "version": 1}  # fmt: skip
State = outbox.OutboxState


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state").ensure()


def _put(board: sqlite3.Connection, paths: AppPaths, doc: dict[str, Any], sink: str = "kb") -> int:
    digest = ObjectStore(board, paths.objects_dir).put_json(doc)
    item, _ = outbox.enqueue(board, sink, doc["artifact_id"], digest, lane=doc["lane"])
    return item.outbox_id


def test_retry_recovers_only_stale_claims(
    board: sqlite3.Connection, paths: AppPaths, tmp_path: Path
) -> None:
    sink = SqliteKbSink(tmp_path / "kb.sqlite", sink_id="kb")
    oid = _put(board, paths, DOC)
    live = outbox.claim_item(board, oid)  # another worker is delivering right now
    assert live is not None and live.claim_token
    result = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink], retry_failed=True)
    assert result["recovered_in_flight"] == 0 and result["items"] == []
    assert outbox.get(board, oid).claim_token == live.claim_token  # never stolen
    stale = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink], retry_failed=True,
                        stale_after_s=0.0)  # fmt: skip
    assert stale["recovered_in_flight"] == 1 and stale["committed"] == 1
    with pytest.raises(Exception, match="stale outbox claim"):  # the orphan's late ACK
        outbox.mark_committed(board, oid, claim_token=live.claim_token)


class _Hijacked(SqliteKbSink):
    """Simulates a sweep + re-claim by another worker while our upsert is in flight."""

    board: sqlite3.Connection

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        receipt = super().upsert(delivery_key, document)
        oid = self.board.execute("SELECT outbox_id FROM sink_outbox").fetchone()[0]
        outbox.recover_in_flight(self.board)
        outbox.claim_item(self.board, int(oid), force=True)
        return receipt


def test_late_completion_after_reclaim_is_fenced(
    board: sqlite3.Connection, paths: AppPaths, tmp_path: Path
) -> None:
    sink = _Hijacked(tmp_path / "kb.sqlite", sink_id="kb")
    sink.board = board
    oid = _put(board, paths, DOC)
    result = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])
    (item,) = result["items"]
    assert item["outcome"] == "skipped" and item["reason"] == "stale_claim"
    current = outbox.get(board, oid)
    assert current.state is State.IN_FLIGHT and current.claim_token  # the new owner's claim
    assert outbox.receipts(board, oid) == []


def test_superseded_versions_never_overwrite_newer_ones(
    board: sqlite3.Connection, paths: AppPaths, tmp_path: Path
) -> None:
    sink = SqliteKbSink(tmp_path / "kb.sqlite", sink_id="kb")
    old = _put(board, paths, DOC)
    new = _put(board, paths, {**DOC, "version": 2, "body": "Use WAL2."})
    result = sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])
    assert [i["outcome"] for i in result["items"]] == ["superseded", "committed"]
    assert result["items"][0]["superseded_by"] == new
    (receipt,) = outbox.receipts(board, old)
    assert json.loads(receipt["receipt_json"])["superseded_by"] == new
    row = sink.conn.execute("SELECT body, version FROM documents").fetchone()
    assert (row["body"], row["version"]) == ("Use WAL2.", "2")


class _Leaky(SqliteKbSink):
    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        raise SinkError(f"remote said: bad token {SECRET} for {HOME_LEAK}")


def test_last_error_and_reported_errors_are_scrubbed(
    board: sqlite3.Connection, paths: AppPaths, tmp_path: Path
) -> None:
    oid = _put(board, paths, DOC)
    leaky = _Leaky(tmp_path / "k", sink_id="kb")
    result = sync_outbox(board, paths, AitopsyConfig(), sinks=[leaky])
    assert result["failed"] == 1
    last_error = board.execute(
        "SELECT last_error FROM sink_outbox WHERE outbox_id = ?", (oid,)
    ).fetchone()[0]
    assert SECRET not in last_error and "someone42" not in last_error
    assert SECRET not in json.dumps(result)


def test_envelope_body_is_pinned_to_the_enqueued_payload(
    board: sqlite3.Connection, paths: AppPaths
) -> None:
    store = ObjectStore(board, paths.objects_dir)
    v1, v2 = store.put_text("first body"), store.put_text("second body")
    now = utc_now_iso()
    with immediate(board):
        board.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, version, "
            "project_key, bucket, created_at, updated_at) "
            "VALUES ('ar9', 'rule', 'T', ?, 'local_only', 2, 'proj-a', 'infra_ops', ?, ?)",
            (v2, now, now),
        )
    stale, _ = outbox.enqueue(board, "kb", "ar9", v1, lane="cloud")
    env = load_envelope(board, paths, stale)
    assert env["body"] == "first body" and env["version"] is None  # not the current version
    assert (env["project_key"], env["bucket"], env["lane"]) == ("proj-a", "infra_ops", "local_only")
    current, _ = outbox.enqueue(board, "kb", "ar9", v2, lane="local_only")
    assert load_envelope(board, paths, current)["version"] == 2
    misrouted = store.put_json({**DOC, "artifact_id": "ar8", "route_id": "other"})
    routed, _ = outbox.enqueue(board, "kb", "ar8", misrouted, lane="local_only", route_id="mine")
    with pytest.raises(Exception, match="misrouted"):
        load_envelope(board, paths, routed)


class _Rag(BaseHTTPRequestHandler):
    mode: ClassVar[str] = "ok"

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        status, body = {
            "500": (500, {"code": 100}),
            "404": (404, {}),
            "gone": (200, {"code": 102, "message": "Document not found!"}),
            "denied": (200, {"code": 109, "message": "No authorization."}),
        }[type(self).mode]
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def rag_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Rag)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_ragflow_distinguishes_absence_from_failures(rag_url: str) -> None:
    sink = RagflowHttpSink(rag_url, "ds1", timeout_s=2.0)
    key = delivery_key_for("ragflow", "art-1")
    _Rag.mode = "500"
    with pytest.raises(SinkTransientError):
        sink.lookup(key)
    for definitive in ("404", "gone"):
        _Rag.mode = definitive
        assert sink.lookup(key) is None
    _Rag.mode = "denied"
    with pytest.raises(RagflowApiError):
        sink.lookup(key)
    unreachable = RagflowHttpSink("http://127.0.0.1:9", "ds1", timeout_s=0.5)
    with pytest.raises(SinkTransientError):
        unreachable.verify([key])
