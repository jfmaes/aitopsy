"""Sync batching of sink index writes and who closes which sink (synthetic board).

* The serial drain opens a sink's optional ``batch_save()`` once per sync, like the
  parallel drain, and never nests it (both passes of a route share one batch).
* A flush error raised when the batch closes fails the sync instead of reading as
  success, while every claim was still committed or failed one by one.
* ``sync_outbox`` closes the sinks it builds (configured routes when no ``sinks`` are
  passed, and the legacy retract route) on success and in scoped syncs; a caller's sinks
  stay open.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import ledger, outbox
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, InferenceConfig, SinkConfig, SinkRouteConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import SinkError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import delivery
from aitopsy.sinks.registry import document_hash
from aitopsy.sinks.routing import resolve_routes
from aitopsy.sinks.sqlite_kb import SqliteKbSink
from aitopsy.sinks.sync_engine import sync_outbox


@pytest.fixture()
def paths(tmp_path: Path) -> AppPaths:
    return resolve_paths(state_dir=tmp_path / "state").ensure()


class _BatchSink:
    """In-memory sink that records ``batch_save`` use and can fail its final flush."""

    capabilities = SinkCapabilities(upsert=True, retract=True, readback=True,
                                    lanes=(PrivacyLane.LOCAL_ONLY,))

    def __init__(self, *, flush_error: Exception | None = None, parallel: bool = False) -> None:
        self.sink_id = "mem"
        self.docs: dict[str, str] = {}
        self.batches = self.depth = self.max_depth = self.closed = 0
        self.flush_error = flush_error
        if parallel:
            self.thread_safe_http = True

    @contextlib.contextmanager
    def batch_save(self) -> Iterator[None]:
        self.batches += 1
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        try:
            yield
        finally:
            self.depth -= 1
        if self.flush_error is not None:
            raise self.flush_error

    def upsert(self, delivery_key: str, document: dict[str, Any], **_kw: Any) -> SinkReceipt:
        self.docs[delivery_key] = document_hash(document)
        return SinkReceipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED,
                           f"mem-{delivery_key[:8]}", self.docs[delivery_key])

    def retract(self, delivery_key: str) -> SinkReceipt:
        self.docs.pop(delivery_key, None)
        return SinkReceipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED)

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        chash = self.docs.get(delivery_key)
        return LookupMatch(delivery_key, f"mem-{delivery_key[:8]}", chash) if chash else None

    def verify(self, delivery_keys: Any) -> VerifyResult:
        missing = tuple(k for k in delivery_keys if k not in self.docs)
        return VerifyResult(self.sink_id, not missing, len(delivery_keys), missing)

    def close(self) -> None:
        self.closed += 1


def _queue(conn: Any, paths: AppPaths, n: int, *, sink_id: str = "mem",
           op: outbox.OutboxOp = outbox.OutboxOp.UPSERT) -> list[int]:
    store = ObjectStore(conn, paths.objects_dir)
    ids = []
    for i in range(n):
        env = delivery.write_envelope(
            store, artifact_id=f"ar_b{i}", version=1, kind="knowledge_doc", project_key="p",
            lane="local_only", bucket="general_dev", title=f"Batch {i}",
            body=f"Run `make check-{i}` in src/batch_{i}.py before merging.")
        item, _ = outbox.enqueue(conn, sink_id, f"ar_b{i}", env, op=op)
        ids.append(item.outbox_id)
    return ids


@pytest.mark.parametrize("parallel", [False, True])
def test_drain_opens_one_batch_per_sink_and_never_nests(
        board: Any, paths: AppPaths, parallel: bool) -> None:
    ids = _queue(board, paths, 5)
    sink = _BatchSink(parallel=parallel)
    config = AitopsyConfig(inference=InferenceConfig(standard_slots=4 if parallel else 1))
    result = sync_outbox(board, paths, config, sinks=[sink])
    assert result["ok"] and result["committed"] == 5
    assert (sink.batches, sink.max_depth) == (1, 1)
    assert all(outbox.get(board, i).state is outbox.OutboxState.COMMITTED for i in ids)
    assert sink.closed == 0  # a caller's sink stays open


def test_flush_error_fails_the_sync_after_per_claim_commits(board: Any, paths: AppPaths) -> None:
    ids = _queue(board, paths, 3)
    sink = _BatchSink(flush_error=SinkError("synthetic index flush failure"))
    with pytest.raises(SinkError, match="flush"):
        sync_outbox(board, paths, AitopsyConfig(), sinks=[sink])
    receipts = [len(outbox.receipts(board, i)) for i in ids]
    assert receipts == [1, 1, 1]  # every claim settled on its own, none left IN_FLIGHT
    assert not board.execute("SELECT 1 FROM sink_outbox WHERE state = 'IN_FLIGHT'").fetchone()


class _CloseSpy:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.closed: list[Path] = []
        real = SqliteKbSink.close

        def close(sink: SqliteKbSink) -> None:
            self.closed.append(Path(sink.path))
            real(sink)

        monkeypatch.setattr(SqliteKbSink, "close", close)


def test_sync_closes_the_sinks_it_builds_and_not_a_callers(
        board: Any, paths: AppPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _CloseSpy(monkeypatch)
    kb = tmp_path / "kb.sqlite"
    config = AitopsyConfig(sink=SinkConfig(kind="sqlite", destination=str(kb)))
    _queue(board, paths, 1, sink_id="sqlite")
    assert sync_outbox(board, paths, config)["ok"]
    assert spy.closed == [kb]  # built here, released here (native Windows file locks)
    caller = SqliteKbSink(kb)
    _queue(board, paths, 2, sink_id="sqlite")
    assert sync_outbox(board, paths, config, sinks=[caller])["ok"]
    assert spy.closed == [kb]
    caller.close()


@pytest.mark.parametrize("scoped", [False, True])
def test_legacy_retract_route_is_closed_by_its_owner(
        board: Any, paths: AppPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        scoped: bool) -> None:
    spy = _CloseSpy(monkeypatch)
    legacy, routed = tmp_path / "legacy.sqlite", tmp_path / "routed.sqlite"
    config = AitopsyConfig(
        sink=SinkConfig(kind="sqlite", destination=str(legacy)),
        sink_routes=[SinkRouteConfig(route_id="main", kind="sqlite", destination=str(routed),
                                     lanes=["local_only"])])
    ledger.create_run(board, "r-close")
    body = ObjectStore(board).put_text("# ar_b0", kind="artifact")
    with immediate(board):
        board.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "run_id, created_at, updated_at, project_key, bucket) VALUES ('ar_b0', "
            "'knowledge_doc', 'T', ?, 'local_only', 'RETRACTED', 'r-close', 'n', 'n', 'p', "
            "'general_dev')", (body,))
    (retract,) = _queue(board, paths, 1, sink_id="sqlite", op=outbox.OutboxOp.RETRACT)
    routes = resolve_routes(config, paths)
    result = sync_outbox(board, paths, config, sinks=routes,
                         run_id="r-close" if scoped else None)
    assert result["ok"] and result["legacy_retract_route"] == "sqlite"
    assert result["retracted"] == 1 and outbox.get(board, retract).state.value == "COMMITTED"
    assert spy.closed == [legacy]  # the route sinks belong to the caller
    for route in routes:
        route.sink.close()  # type: ignore[attr-defined]
