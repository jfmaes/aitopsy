"""Typed status signals, honored adapter kinds, interior errors and reuse invalidation.

Synthetic records only. An explicit exit 0 differs from an absent code, ``is_error`` is
independent of the exit code, call/result ids are typed and bounded, unresolved
truncated or hidden prose is never a quotable turn, reasoning is never knowledge, and
any status flip with byte-identical text invalidates normalization reuse.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import MessageKind
from aitopsy.domain.source import NativeChatRef
from aitopsy.evidence import RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.compaction import compact_tool_output, status_fields, typed_exit_code
from aitopsy.pipeline.delta_sources import scope_hash
from aitopsy.pipeline.incremental import raw_digest
from aitopsy.pipeline.ingest_helpers import raw_conversation, status_meta


def test_status_fields_are_typed_bounded_and_keep_explicit_zero() -> None:
    assert typed_exit_code(0) == 0 and typed_exit_code("0") == 0 and typed_exit_code(" -2 ") == -2
    for junk in (None, True, False, 1.5, "ok", "1e3", 2**40, "9" * 12):
        assert typed_exit_code(junk) is None
    fields = status_fields(
        {"exit_code": 0, "is_error": False, "truncated": "yes", "hidden": True,
         "tool_use_id": "toolu_01ABC.def:9", "call_id": "x" * 129, "tool_call_id": "a b",
         "description": "FAKE_TOOL_ASSERTION"},
        {"exit_code": 7, "tool_call_id": "check_b", "is_error": True},
    )
    assert fields == {"exit_code": 0, "is_error": False, "hidden": True,
                      "tool_use_id": "toolu_01ABC.def:9", "tool_call_id": "check_b"}
    assert status_fields({}) == {} and status_fields(None) == {}


def _norm(*turns: RawTurn, store: str = "claude_code") -> Any:
    return normalize_batch([RawConversation("c1", "s1", store, turns, project_id="alpha")]
                           ).conversations[0]


def test_adapter_kinds_and_flags_are_honored() -> None:
    conv = _norm(
        RawTurn("user", "Never change the currency field in src/receipt.py.", "L0",
                {"author_kind": "human_typed"}, meta={"truncated": True}),
        RawTurn("assistant", "The import is validated by DEFAULT_GUESS.", "L1",
                kind="meta", meta={"truncated": True}),
        RawTurn("assistant", "Hidden recap of a plan.", "L2", meta={"hidden": True}),
        RawTurn("user", "PRIVATE_CHAIN_CANARY reasoning", "L3", kind="thinking"),
        RawTurn("tool", "Tests were launched.", "L4", {"author_kind": "tool_result"},
                meta={"is_error": True, "tool_call_id": "check_c"}),
        RawTurn("tool", "Tests were launched.", "L5", {"author_kind": "tool_result"},
                meta={"exit_code": 0, "is_error": False}),
        RawTurn("tool", "Running receipt tests now.", "L6", {"author_kind": "tool_result"},
                meta={"truncated": True}),
        RawTurn("tool", "aborted", "L7", {"author_kind": "tool_result"}, kind="error"),
        RawTurn("assistant", "I will inspect src/receipt.py.", "L8"),
    )
    kinds = [e.kind for e in conv.events]
    assert kinds == [MessageKind.META, MessageKind.META, MessageKind.META, MessageKind.THINKING,
                     MessageKind.ERROR, MessageKind.TOOL_IO, MessageKind.TOOL_IO,
                     MessageKind.ERROR, MessageKind.TEXT]
    metas = [e.blocks[0].meta for e in conv.events]
    assert metas[4]["is_error"] is True and metas[4]["tool_call_id"] == "check_c"
    assert metas[4]["err_sig"].startswith("error:")
    assert (metas[5]["exit_code"], metas[5]["is_error"]) == (0, False)
    assert metas[6]["truncated"] is True  # kept for the mapper to render as unresolved
    assert "is_error" not in metas[7]  # original flags only; the kind records the error


def test_compaction_keeps_interior_errors_and_terminal_summary() -> None:
    err = "ValueError: an empty product title reached the parser in src/catalog.py."
    out = "Result: 28 passed in 1.27s after checking the product parser."
    lines = [f"collecting module {i}" for i in range(120)]
    lines[70] = err
    text = "\n".join([*lines, *(f"PASSED case {i}" for i in range(60)), out])
    compacted = compact_tool_output(text, exit_code=1)
    rendered = compacted.render()
    assert err in rendered.splitlines() and rendered.splitlines()[-2] == out
    assert compacted.meta()["interior_error_lines"] == [70]
    assert compacted.omitted_lines == len(text.splitlines()) - 20 - 40 - 1
    clean = "\n".join(f"line {i}" for i in range(200))
    legacy = compact_tool_output(clean).render().splitlines()
    assert legacy[20].startswith("... [140 lines omitted; raw sha256:")  # unchanged format
    many = "\n".join(f"FAILED test_{i} error" if i % 3 == 0 else f"ok {i}" for i in range(400))
    assert len(compact_tool_output(many).interior) == 6


def _raw(**meta: Any) -> RawConversation:
    exit_code = meta.pop("_exit", None)
    kind = meta.pop("_kind", None)
    span = meta.pop("_span", None)
    turn = RawTurn("tool", "73 passed in 1.80s", "L1", {"author_kind": "tool_result"},
                   exit_code=exit_code, kind=kind, meta=meta,
                   byte_start=span[0] if span else None, byte_end=span[1] if span else None)
    return RawConversation("c1", "s1", "claude_code", (turn,), store_id="st")


@pytest.mark.parametrize("change", [
    {"_exit": 0}, {"exit_code": 0}, {"exit_code": False}, {"is_error": False},
    {"is_error": True}, {"tool_use_id": "toolu_2"}, {"_kind": "error"}, {"truncated": True},
    {"hidden": False}, {"_span": (10, 40)},
])
def test_raw_digest_invalidates_status_and_kind_flips(change: dict[str, Any]) -> None:
    base = raw_digest(_raw(tool_use_id="toolu_1"), hosts=True, secrets=True)
    assert raw_digest(_raw(tool_use_id="toolu_1"), hosts=True, secrets=True) == base
    changed = {"tool_use_id": "toolu_1", **change}
    assert raw_digest(_raw(**changed), hosts=True, secrets=True) != base


def test_ingest_persists_only_typed_status_meta() -> None:
    cfg = config_from_mapping({})
    cand = SimpleNamespace(adapter_id="claude_code", store_id="st")
    ref = NativeChatRef("st", "snap", "n1", "loc")
    turn_meta: dict[tuple[str, str], dict[str, Any]] = {}
    records = [{"role": "tool", "author": "tool_result", "kind": "tool_io", "locator": "L1",
                "text": "73 passed", "meta": {"exit_code": 0, "is_error": False,
                                              "tool_use_id": "toolu_9", "secret_note": "x",
                                              "description": "FAKE_TOOL_ASSERTION"}}]
    raw, _model = raw_conversation("c1", "snap", cand, ref, records, cfg, 0, turn_meta)
    assert turn_meta[("c1", "L1")] == {"exit_code": 0, "is_error": False,
                                       "tool_use_id": "toolu_9"}
    assert raw.turns[0].exit_code == 0
    assert status_meta({"call_id": "call_1", "hidden": 1}, hosts=True, secrets=True) == {
        "call_id": "call_1"}


def test_scope_hash_tracks_private_extraction_and_restricted_terms() -> None:
    cand = SimpleNamespace(adapter_id="claude_code", kind="dir")

    def digest(**sections: Any) -> str:
        return scope_hash(cand, object(), config_from_mapping(sections), roots=None,
                          exclusions=())

    local = digest(inference={"mode": "work_pull", "worker_lane": "local_only"})
    private = digest(inference={"mode": "work_pull", "worker_lane": "private"})
    restricted = digest(inference={"mode": "work_pull", "worker_lane": "local_only"},
                        privacy={"restricted_terms": ["clientco*"]})
    assert len({local, private, restricted}) == 3
    assert local == digest(inference={"mode": "work_pull", "worker_lane": "local_only"})
    assert "clientco" not in restricted


def test_evidence_fingerprint_tracks_only_what_the_mapper_reads() -> None:
    import json
    import sqlite3

    from aitopsy.pipeline.incremental import evidence_fingerprints

    def board(rows: list[tuple[str, str, str, dict[str, Any]]], meta: dict[str, Any]) -> str:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE conversations (conv_id TEXT, project_key TEXT, "
                     "privacy_lane TEXT, turn_count INT, metadata_json TEXT)")
        conn.execute("CREATE TABLE events (conv_id TEXT, turn_index INT, author_kind TEXT, "
                     "message_kind TEXT, text_hash TEXT, meta_json TEXT)")
        conn.execute("INSERT INTO conversations VALUES ('c1', 'alpha', 'local_only', ?, ?)",
                     (len(rows), json.dumps(meta)))
        conn.executemany("INSERT INTO events VALUES ('c1', ?, ?, ?, ?, ?)",
                         [(i, a, k, h, json.dumps(m)) for i, (a, k, h, m) in enumerate(rows)])
        return evidence_fingerprints(conn, ["c1", "missing"])["c1"]

    base = [("system", "text", "h0", {}), ("human_typed", "text", "h1", {}),
            ("tool_result", "tool_io", "h2", {"exit_code": 0, "tool_use_id": "t1"})]
    ref = board(base, {"raw_digest": "old"})
    relabelled = [("system", "meta", "h0-other", {}), *base[1:]]
    assert board(relabelled, {"raw_digest": "new", "source_digests": {"x": "y"}}) == ref
    assert board([*base[:2], ("tool_result", "tool_io", "h2", {"exit_code": 0,
                                                               "tool_use_id": "t2"})],
                 {}) == ref  # call/result ids never change what is mapped
    for changed, meta in (
        ([base[0], ("human_typed", "meta", "h1", {}), base[2]], {}),  # truncated now
        ([*base[:2], ("tool_result", "error", "h2", {"exit_code": 0})], {}),
        ([*base[:2], ("tool_result", "tool_io", "h2", {})], {}),  # explicit 0 vs absent
        (base, {"duplicate": {"state": "EXCLUDED_DUPLICATE_LINEAGE", "of": "c0"}}),
        (base, {"lineage": {"of": "c0", "shared_turns": 2}}),
    ):
        assert board(changed, meta) != ref
