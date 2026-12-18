"""Bounded tool-status categories and per-copy identity in persisted evidence.

Synthetic records and generated stores only. A free-form adapter step status becomes one
fixed category, so a cancelled, timed-out or still running tool is never confused with an
explicit success or with a missing status, and an ambiguous "done" is never a success
claim. When two stores observe one session, every persisted event keeps the call/result
id and outcome of the copy whose text it carries: one tool use never inherits another
use's status, and an explicit failure survives a mirror that lost it. One provider session
id claimed by two named workspaces stays two separate, stable conversations through the
real ingest, chunking and a re-import.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import MessageKind
from aitopsy.domain.source import (
    ChatManifest,
    NativeChatRef,
    SchemaMatch,
    Snapshot,
    SnapshotMethod,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
    StoreStatus,
)
from aitopsy.evidence import RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.lineage_proof import material_meta, prove_duplicates, turn_fingerprint
from aitopsy.evidence.status import TOOL_STATUS_CATEGORIES, tool_status_category
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.ingest import ingest
from aitopsy.pipeline.ingest_helpers import status_meta


@pytest.mark.parametrize("label,category", [
    ("success", "succeeded"), ("OK", "succeeded"), ("passed", "succeeded"),
    ("done", "completed"), ("COMPLETED", "completed"), ("finished", "completed"),
    ("error", "failed"), ("Failure", "failed"),
    ("CANCELLED", "cancelled"), ("canceled", "cancelled"), ("aborted", "cancelled"),
    ("timed_out", "timeout"), ("TIMEOUT", "timeout"), ("deadline-exceeded", "timeout"),
    ("running", "incomplete"), ("in_progress", "incomplete"), ("queued", "incomplete"),
    ("frobnicated", "other"), ("x" * 500, "other"),
])
def test_free_form_statuses_map_onto_fixed_categories(label: str, category: str) -> None:
    assert tool_status_category(label) == category
    assert category in TOOL_STATUS_CATEGORIES


@pytest.mark.parametrize("junk", [None, "", "   ", 0, True, 3.5, {"status": "ok"}, "-- !!"])
def test_missing_or_untyped_statuses_stay_absent(junk: object) -> None:
    assert tool_status_category(junk) is None
    assert "tool_status" not in status_meta({"tool_status": junk}, hosts=True, secrets=True)


def test_persisted_status_carries_the_category_never_adapter_text() -> None:
    meta = status_meta({"tool_status": "Timed Out (runner killed it)", "exit_code": 0},
                       hosts=True, secrets=True)
    assert meta == {"tool_status": "other", "exit_code": 0}
    assert status_meta({"tool_status": "TIMED_OUT"}, hosts=True, secrets=True) == {
        "tool_status": "timeout"}


def _tool(text: str, loc: str, **meta: object) -> RawTurn:
    return RawTurn("tool", text, loc, {"author_kind": "tool_result"}, meta=dict(meta))


def test_stopped_tools_are_failures_and_done_is_not_a_success_claim() -> None:
    conv = normalize_batch([RawConversation("c1", "s1", "claude_code", [
        _tool("Export queued for shard 4.", "L0", tool_status="cancelled"),
        _tool("Export queued for shard 4.", "L1", tool_status="timed_out"),
        _tool("Export queued for shard 4.", "L2", tool_status="done"),
        _tool("Export queued for shard 4.", "L3", tool_status="running"),
        _tool("Export queued for shard 4.", "L4", tool_status="success", exit_code=0),
    ], project_id="alpha")]).conversations[0]
    got = [(e.kind, e.blocks[0].meta.get("tool_status"), e.blocks[0].meta.get("exit_code"))
           for e in conv.events]
    assert got == [
        (MessageKind.ERROR, "cancelled", None),
        (MessageKind.ERROR, "timeout", None),
        (MessageKind.TOOL_IO, "completed", None),  # ran; its outcome is still unknown
        (MessageKind.TOOL_IO, "incomplete", None),
        (MessageKind.TOOL_IO, "succeeded", 0),
    ]


def test_status_categories_take_part_in_copy_proofs() -> None:
    def chat(cid: str, **meta: object) -> RawConversation:
        return RawConversation(cid, f"s-{cid}", "claude_code", [
            RawTurn("user", "Export the VAT ledger for March.", f"{cid}#0",
                    {"author_kind": "human_typed"}),
            _tool("Export queued for shard 4.", f"{cid}#1", **meta)], project_id="alpha")

    batch = normalize_batch([chat("plain"), chat("stopped", tool_status="cancelled"),
                             chat("plain-copy")])
    dups = {c.conv_id for c in batch.conversations if c.duplicate is not None}
    assert dups == {"plain-copy"}  # a cancelled run is never a copy of an unknown outcome
    assert material_meta({"tool_status": "aborted"}) == {"tool_status": "cancelled"}
    a = turn_fingerprint("tool_result", "tool_io", "x", {"tool_status": "done"})
    b = turn_fingerprint("tool_result", "tool_io", "x", {})
    assert a != b and not prove_duplicates([]).duplicates


# -- persisted per-copy binding through the real ingest ------------------------------------


class _Store:
    """Generated single-chat store for one built-in adapter id (synthetic records)."""

    def __init__(self, adapter_id: str, root: Path, records: list[dict[str, Any]]) -> None:
        self.descriptor = SourceDescriptor(adapter_id, adapter_id, "cli")
        self.adapter_id, self.root, self.records = adapter_id, root, records

    def discover(self, roots: Any) -> list[StoreCandidate]:
        return [StoreCandidate(f"{self.adapter_id}-store", self.adapter_id, str(self.root),
                               "jsonl_dir", StoreStatus.READY, 10)]

    def fingerprint(self, candidate: Any) -> SchemaMatch:
        return SchemaMatch(self.adapter_id, "1", "fp", 1.0, True)

    def snapshot_spec(self, candidate: Any, target_dir: str) -> SnapshotSpec:
        return SnapshotSpec(candidate.store_id, SnapshotMethod.FILE_COPY, candidate.path,
                            target_dir)

    def take_snapshot(self, spec: Any) -> Snapshot:
        return Snapshot(f"snap-{self.adapter_id}", spec.store_id, spec.method,
                        spec.source_path, "d" * 64, 10, "2026-01-01T00:00:00Z")

    def manifest(self, snap: Any) -> ChatManifest:
        ref = NativeChatRef(snap.store_id, snap.snapshot_id, f"{self.adapter_id}-chat",
                            "L", None, None)
        return ChatManifest(snap.snapshot_id, snap.store_id, self.adapter_id, (ref,),
                            "2026-01-01T00:00:00Z")

    def read_chat(self, snap: Any, ref: Any) -> Iterator[dict[str, Any]]:
        yield from self.records


def _records(results: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = [{"seq": 0, "locator": "L0", "role": "user", "author": "human_typed",
             "text": "Run the ledger export twice and report both outcomes.",
             "ts": "2026-01-01T00:00:00Z",
             "meta": {"provider_session_id": "sess-ledger", "cwd": "/work/ledger"}}]
    for i, (text, meta) in enumerate(results, 1):
        rows.append({"seq": i, "locator": f"L{i}", "role": "tool", "author": "tool_result",
                     "text": text, "ts": f"2026-01-01T00:00:0{i}Z",
                     "meta": {"provider_session_id": "sess-ledger", "cwd": "/work/ledger",
                              **meta}})
    return rows


def test_persisted_events_keep_their_own_tool_use_and_outcome(tmp_path: Path) -> None:
    native = _Store("claude_code", tmp_path / "cc", _records([
        ("Ledger export finished.", {"exit_code": 0, "tool_use_id": "toolu_first"}),
        ("Ledger export finished.", {"tool_use_id": "toolu_second", "is_error": True}),
        ("Ledger checksum verified.", {"exit_code": 0, "tool_use_id": "toolu_third"}),
    ]))
    mirror = _Store("t3_code", tmp_path / "t3", _records([
        ("Ledger export finished.", {"tool_use_id": "call_mirror"}),  # status lost
        ("Ledger export finished.", {}),  # mirror without id or status
        ("Ledger checksum verified.", {"exit_code": 0, "tool_use_id": "call_third"}),
    ]))
    for store in (native, mirror):
        store.root.mkdir()
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    conn = open_board(paths.board_path)
    try:
        result = ingest(conn, paths, AitopsyConfig(), roots=[tmp_path],
                        adapters={"claude_code": native, "t3_code": mirror})
        (conv,) = result.conversations
        rows = [json.loads(r[0]) for r in conn.execute(
            "SELECT meta_json FROM events WHERE conv_id = ? AND author_kind = 'tool_result' "
            "ORDER BY turn_index", (conv.conv_id,))]
        kinds = [r[0] for r in conn.execute(
            "SELECT message_kind FROM events WHERE conv_id = ? AND author_kind = 'tool_result' "
            "ORDER BY turn_index", (conv.conv_id,))]
    finally:
        conn.close()
    bound = sorted((r.get("tool_use_id"), r.get("exit_code"), r.get("is_error")) for r in rows)
    # The first use (exit 0) never absorbs the mirror's id-only copy: different ids, and
    # the statuses differ (explicit 0 vs absent), so the mirror copy stays on its own.
    assert ("toolu_first", 0, None) in bound and ("call_mirror", None, None) in bound
    # The explicit failure survives the mirror copy that carries neither id nor status.
    assert ("toolu_second", None, True) in bound
    # Only unstable transport ids differ: one event, carrying the preferred copy's id.
    assert ("toolu_third", 0, None) in bound and ("call_third", 0, None) not in bound
    assert all(r.get("exit_code") is not None or "exit_code" not in r for r in rows)
    assert "error" in kinds and len(rows) == 4


def test_one_session_claimed_by_two_workspaces_stays_apart_across_reimports(
    tmp_path: Path,
) -> None:
    from aitopsy.pipeline.incremental import iter_linked_chunks

    def records(cwd: str, text: str) -> list[dict[str, Any]]:
        meta = {"provider_session_id": "sess-shared", "cwd": cwd}
        return [{"seq": 0, "locator": "L0", "role": "user", "author": "human_typed",
                 "text": text, "ts": "2026-01-01T00:00:00Z", "meta": meta},
                {"seq": 1, "locator": "L1", "role": "assistant", "author": "assistant",
                 "text": "Noted for this workspace.", "ts": "2026-01-01T00:00:01Z",
                 "meta": meta}]

    alpha = _Store("claude_code", tmp_path / "cc", records(
        "/work/alpha", "Keep the alpha export at 30 rows per page in src/export.py."))
    beta = _Store("t3_code", tmp_path / "t3", records(
        "/work/beta", "Keep the beta export at 60 rows per page in src/export.py."))
    for store in (alpha, beta):
        store.root.mkdir()
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    conn = open_board(paths.board_path)
    try:
        seen = []
        for _ in range(2):  # a re-import must reproduce the same separate identities
            result = ingest(conn, paths, AitopsyConfig(), roots=[tmp_path],
                            adapters={"claude_code": alpha, "t3_code": beta})
            seen.append(sorted((c.conv_id, c.label.project_id, len(c.events))
                               for c in result.conversations))
        rows = conn.execute("SELECT conv_id, project_key FROM conversations").fetchall()
    finally:
        conn.close()
    assert seen[0] == seen[1] and len(seen[0]) == 2
    assert len({p for _c, p, _n in seen[0]}) == 2 and all(n == 2 for _c, _p, n in seen[0])
    assert len(rows) == 2 and len({p for _c, p in rows}) == 2
    raws = [RawConversation("a", "s", "claude_code", [RawTurn("user", "x", "L0")],
                            provider_session_id="sess-shared", project_id="alpha"),
            RawConversation("b", "s", "t3_code", [RawTurn("user", "y", "L0")],
                            provider_session_id="sess-shared", project_id="beta")]
    assert [len(c) for c in iter_linked_chunks(raws, chunk_size=1)] == [2]  # never split
