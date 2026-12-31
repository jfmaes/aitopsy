"""Synthetic tests for independent batch partitioning, per-store isolation, and auth probes."""

from __future__ import annotations

import ast
import io
import json
import socket
import sqlite3
import sys
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from test_swarm_sync_perf import (
    _MACHINE,
    _SOURCES,
    _assert_matches_full,
    _build_mixed_home,
    _md_tree,
    _settle,
    _sid,
)

from aitopsy import cli
from aitopsy import transcripts as tr
from aitopsy import transcripts_parallel as tpar
from aitopsy.config import config_from_mapping
from aitopsy.evidence.normalization_types import RawConversation, RawTurn
from aitopsy.sources.antigravity import AntigravityAdapter
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.t3_code import T3CodeAdapter
from aitopsy.transcripts_cache import TranscriptCache, cache_file


def _raw(
    cid: str,
    native_id: str,
    turns: list[tuple[str, str, str]],
    *,
    store_kind: str = "claude_code",
    provider_session_id: str | None = None,
    links: tuple[dict[str, Any], ...] = (),
) -> RawConversation:
    return RawConversation(
        conv_id=cid,
        snapshot_id="s1",
        store_id="st1",
        store_kind=store_kind,
        native_id=native_id,
        cwd="/work/demo",
        provider_session_id=provider_session_id,
        links=links,
        turns=tuple(
            RawTurn(role=role, text=text, locator=f"l{i}", ts=ts)
            for i, (role, text, ts) in enumerate(turns)
        ),
    )


def _facts(raw: RawConversation, ws: str = "/work/demo") -> tpar.ChatFacts:
    return tpar.ChatFacts(
        native_id=raw.native_id,
        locator=f"{raw.native_id}.jsonl",
        state=tpar.OK,
        conv_id=raw.conv_id,
        gkey=tpar.encode_group_key(ws, tpar.chat_peer_tags(raw)),
        rbytes=2048,
    )


def test_plan_linked_batches_groups_components_and_splits_independent() -> None:
    indep = [
        _facts(_raw(f"ind-{i}", f"n-ind-{i}", [
            ("user", f"Distinct question {i}", f"2026-12-10T08:00:{i:02d}Z"),
            ("assistant", f"Distinct reply {i}", f"2026-12-10T08:01:{i:02d}Z"),
        ]))
        for i in range(10)
    ]
    # Pair linked by shared turn 0 (fork overlap) across different workspaces
    fork_a = _facts(_raw("fork-a", "n-fa", [
        ("user", "Shared opening prompt", "2026-12-10T09:00:00Z"),
        ("assistant", "Branch A", "2026-12-10T09:00:10Z"),
    ]), ws="/work/alpha")
    fork_b = _facts(_raw("fork-b", "n-fb", [
        ("user", "Shared opening prompt", "2026-12-10T09:00:00Z"),
        ("assistant", "Branch B", "2026-12-10T09:00:10Z"),
    ]), ws="/work/beta")
    # Pair linked by shared provider_session_id
    sid_a = _facts(_raw("sid-a", "n-sa", [
        ("user", "Alpha session", "2026-12-10T10:00:00Z"),
    ], provider_session_id="prov-1"), ws="/work/alpha")
    sid_b = _facts(_raw("sid-b", "n-sb", [
        ("user", "Beta session", "2026-12-10T10:05:00Z"),
    ], provider_session_id="prov-1"), ws="/work/gamma")
    # Pair linked by explicit raw.links dst_native_id
    lnk_a = _facts(_raw("lnk-a", "n-la", [
        ("user", "Parent chat", "2026-12-10T11:00:00Z"),
    ]))
    lnk_b = _facts(_raw("lnk-b", "n-lb", [
        ("user", "Child chat", "2026-12-10T11:05:00Z"),
    ], links=({"kind": "wrapper", "dst_native_id": "n-la"},)))
    # Pair linked by store-level links
    sto_a = _facts(_raw("sto-a", "n-xa", [
        ("user", "Store link src", "2026-12-10T12:00:00Z"),
    ]))
    sto_b = _facts(_raw("sto-b", "n-xb", [
        ("user", "Store link dst", "2026-12-10T12:05:00Z"),
    ]))
    # Pair linked by untrusted export ignoring timestamps on identical turn 0
    exp_a = _facts(_raw("exp-a", "n-ea", [
        ("user", "Exported prompt", "2026-12-10T01:00:00Z"),
    ], store_kind="chatgpt_export"))
    exp_b = _facts(_raw("exp-b", "n-eb", [
        ("user", "Exported prompt", "2026-12-11T02:00:00Z"),
    ], store_kind="chatgpt_export"))

    all_facts = [*indep, fork_a, fork_b, sid_a, sid_b, lnk_a, lnk_b, sto_a, sto_b, exp_a, exp_b]
    items = list(enumerate(all_facts))
    batches = tpar.plan_linked_batches(items, links=[["n-xa", "n-xb", "fork"]])

    assert sorted(p for grp in batches for p in grp) == list(range(len(all_facts)))
    batch_sets = [set(grp) for grp in batches]
    # Every coupled pair shares a batch; independent chats stay bounded at <= 4.
    for a, b in ((10, 11), (12, 13), (14, 15), (16, 17), (18, 19)):
        assert any({a, b} <= s for s in batch_sets), (a, b, batches)
    indep_batches = [s for s in batch_sets if s <= set(range(10))]
    assert len(indep_batches) == 3
    assert all(len(s) <= tpar.INDEPENDENT_BATCH_CONVS for s in indep_batches)
    # Deterministic ordering by first position.
    assert [grp[0] for grp in batches] == sorted(grp[0] for grp in batches)


def test_plan_linked_batches_groups_sanitized_secret_ip_and_command_peers() -> None:
    from aitopsy.evidence.normalize import normalize_batch

    def _pair(
        store_kind: str,
        t1: RawTurn,
        t2: RawTurn,
        *,
        tail: tuple[RawTurn, RawTurn] | None = None,
    ) -> tuple[RawConversation, RawConversation]:
        turns1 = (t1, tail[0]) if tail else (t1,)
        turns2 = (t2, tail[1]) if tail else (t2,)
        return (
            RawConversation(
                conv_id="c1", snapshot_id="s1", store_id="st1", store_kind=store_kind,
                native_id="n1", cwd="/work/demo", turns=turns1,
            ),
            RawConversation(
                conv_id="c2", snapshot_id="s1", store_id="st1", store_kind=store_kind,
                native_id="n2", cwd="/work/demo", turns=turns2,
            ),
        )

    key_a, key_b = "sk-" + "A" * 28, "sk-" + "B" * 28
    ip_a, ip_b = (f"10.0.0.{host}" for host in (1, 2))
    cases = [
        ("sk_prefix", "codex",
         RawTurn("user", f"Use key {key_a} please", "l0",
                 ts="2026-12-10T09:00:00Z"),
         RawTurn("user", f"Use key {key_b} please", "l0",
                 ts="2026-12-10T09:00:00Z"),
         (RawTurn("assistant", "Branch A", "l1", ts="2026-12-10T09:00:10Z"),
          RawTurn("assistant", "Branch B", "l1", ts="2026-12-10T09:00:10Z"))),
        ("ghp_prefix", "codex",
         RawTurn("user", "Token: ghp_" + "A" * 36, "l0", ts="2026-12-10T09:00:00Z"),
         RawTurn("user", "Token: ghp_" + "B" * 36, "l0", ts="2026-12-10T09:00:00Z"),
         (RawTurn("assistant", "Branch A", "l1", ts="2026-12-10T09:00:10Z"),
          RawTurn("assistant", "Branch B", "l1", ts="2026-12-10T09:00:10Z"))),
        ("ip_dup", "codex",
         RawTurn("user", f"Run with {ip_a}", "l0", ts="2026-12-10T09:00:00Z"),
         RawTurn("user", f"Run with {ip_b}", "l0", ts="2026-12-10T09:00:00Z"), None),
        ("url_dup", "codex",
         RawTurn("user", f"Open http://{ip_a}:8080", "l0", ts="2026-12-10T09:00:00Z"),
         RawTurn("user", f"Open http://{ip_b}:8080", "l0", ts="2026-12-10T09:00:00Z"), None),
        ("export_sk", "chatgpt_export",
         RawTurn("user", f"Use key {key_a} please", "l0",
                 ts="2026-12-10T01:00:00Z"),
         RawTurn("user", f"Use key {key_b} please", "l0",
                 ts="2026-12-11T02:00:00Z"), None),
        ("cmd_ip", "codex",
         RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                 command=f"curl http://{ip_a}", transport={"author_kind": "tool_call"}),
         RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                 command=f"curl http://{ip_b}", transport={"author_kind": "tool_call"}), None),
        ("meta_cmd_ip", "codex",
         RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                 meta={"command": f"curl http://{ip_a}"},
                 transport={"author_kind": "tool_call"}),
         RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                 meta={"command": f"curl http://{ip_b}"},
                 transport={"author_kind": "tool_call"}), None),
    ]
    for name, store_kind, t1, t2, tail in cases:
        r1, r2 = _pair(store_kind, t1, t2, tail=tail)
        # Pad with 6 independent chats so broken peer tags would split r1/r2 across batches.
        filler_raws = [
            _raw(f"f{i}", f"nf{i}", [
                ("user", f"Unrelated filler prompt {i}", f"2026-12-10T07:00:{i:02d}Z"),
            ], store_kind=store_kind)
            for i in range(6)
        ]
        all_raws = [r1, *filler_raws, r2]
        items = list(enumerate(_facts(r) for r in all_raws))
        batches = tpar.plan_linked_batches(items)
        assert any({0, 7} <= set(grp) for grp in batches), (name, batches)
        full = normalize_batch(all_raws)
        full_map = {c.conv_id: (c.duplicate, c.lineage) for c in full.conversations}
        sub_map = {
            c.conv_id: (c.duplicate, c.lineage)
            for grp in batches
            for c in normalize_batch([all_raws[idx] for idx in grp]).conversations
        }
        assert sub_map == full_map, name
        assert any(dup is not None or lin is not None for dup, lin in full_map.values()), name

    # Distinct non-redacted tool commands MUST stay independent (no over-grouping).
    d1, d2 = _pair(
        "codex",
        RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                meta={"command": "echo alpha"}, transport={"author_kind": "tool_call"}),
        RawTurn("tool", "ok", "l0", ts="2026-12-10T09:00:00Z",
                meta={"command": "echo beta"}, transport={"author_kind": "tool_call"}),
    )
    assert not (set(tpar.chat_peer_tags(d1)) & set(tpar.chat_peer_tags(d2)))

    # hosts=False, secrets=True mode also links secret-only differences.
    s1, s2 = _pair(
        "codex",
        RawTurn("user", f"Use key {key_a} please", "l0",
                ts="2026-12-10T09:00:00Z"),
        RawTurn("user", f"Use key {key_b} please", "l0",
                ts="2026-12-10T09:00:00Z"),
    )
    b_hs = normalize_batch([s1, s2], hosts=False, secrets=True)
    assert any(c.duplicate is not None for c in b_hs.conversations)
    assert set(tpar.chat_peer_tags(s1)) & set(tpar.chat_peer_tags(s2))


def test_warm_1pct_480_chats_reads_at_most_24_and_matches_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspaces, t3_db = _build_mixed_home(tmp_path, n_per_source=120)
    # Spread timestamps slightly so independent chats remain distinct canonical turns.
    for i in range(120):
        s = _sid(i)
        cxp = (home / ".codex" / "sessions" / "2026" / "12" / "10"
               / f"rollout-2026-12-10T09-00-00-{s}.jsonl")
        txt = cxp.read_text(encoding="utf-8").replace(
            "2026-12-10T09:01:00Z", f"2026-12-10T09:{i % 60:02d}:{i // 60:02d}Z"
        )
        cxp.write_text(txt, encoding="utf-8")
        _settle(cxp)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({"transcripts": {"workers": 1}})
    cold = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert cold["complete"] and cold["conversations"]["open"] == 480

    # Mutate 1 chat per source (4/480 = <1%).
    cc0 = home / ".claude" / "projects" / "-ws-0" / "cc-0000.jsonl"
    cc0.write_text(
        cc0.read_text(encoding="utf-8")
        + json.dumps({
            "type": "user", "sessionId": "cc-0000", "cwd": str(workspaces[0]),
            "uuid": "cc-0000-2", "timestamp": "2026-12-10T14:00:00Z",
            "message": {"role": "user", "content": "Updated claude"},
        }) + "\n",
        encoding="utf-8",
    )
    _settle(cc0)
    cx0 = (home / ".codex" / "sessions" / "2026" / "12" / "10"
           / f"rollout-2026-12-10T09-00-00-{_sid(0)}.jsonl")
    cx0.write_text(
        cx0.read_text(encoding="utf-8")
        + json.dumps({
            "timestamp": "2026-12-10T14:00:00Z", "type": "response_item",
            "payload": {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": "Updated codex"}]},
        }) + "\n",
        encoding="utf-8",
    )
    _settle(cx0)
    ag0 = (home / ".gemini" / "antigravity" / "brain" / "ag-0000"
           / ".system_generated" / "logs" / "transcript.jsonl")
    ag0.write_text(
        ag0.read_text(encoding="utf-8")
        + json.dumps({
            "type": "USER_INPUT", "step_index": 2, "created_at": "2026-12-10T14:00:00Z",
            "cwd": str(workspaces[0]), "content": "Updated brain",
        }) + "\n",
        encoding="utf-8",
    )
    _settle(ag0)
    with closing(sqlite3.connect(t3_db)) as conn, conn:
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("t3-0000-2", "t3-0000", "r0", "n0", "pt-0", "turn-2", None, 2,
             "user_message", "completed", "2026-12-10T14:00:00Z",
             json.dumps({"type": "user_message", "text": "Updated t3"})),
        )
    _settle(t3_db)

    reads = {"cc": 0, "cx": 0, "ag": 0, "t3": 0}
    for key, cls in (
        ("cc", ClaudeCodeAdapter),
        ("cx", CodexAdapter),
        ("ag", AntigravityAdapter),
        ("t3", T3CodeAdapter),
    ):
        orig = cls.read_chat
        monkeypatch.setattr(cls, "read_chat", lambda self, *a, _o=orig, _k=key, **k: (
            reads.__setitem__(_k, reads[_k] + 1) or _o(self, *a, **k)
        ))

    warm = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert warm["complete"] and warm["incremental"]["warm"]
    assert sum(reads.values()) <= 24, reads
    assert all(1 <= v <= 6 for v in reads.values()), reads
    assert warm["incremental"]["files_built"] == 4
    assert warm["incremental"]["files_reused"] == 476
    _assert_matches_full(home, out, warm, tmp_path)


def test_single_store_unsettled_metadata_preserves_healthy_store_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspaces, _t3_db = _build_mixed_home(tmp_path, n_per_source=4)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({
        "transcripts": {"workers": 1, "isolated": "hidden"},
        "sources": {"exclude": [str(tmp_path / "forbidden")]},
    })
    first = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert first["complete"] and first["conversations"]["open"] == 16

    # Add a new Claude chat whose member_links fails transiently; healthy stores stay intact.
    cc_new = home / ".claude" / "projects" / "-ws-0" / "cc-new.jsonl"
    cc_new.write_text(
        "".join(json.dumps(r) + "\n" for r in (
            {
                "type": "user", "sessionId": "cc-new", "cwd": str(workspaces[0]),
                "uuid": "cc-new-0", "timestamp": "2026-12-10T14:00:00Z",
                "message": {"role": "user", "content": "New chat while failing"},
            },
            {
                "type": "assistant", "sessionId": "cc-new", "cwd": str(workspaces[0]),
                "uuid": "cc-new-1", "timestamp": "2026-12-10T14:00:10Z",
                "message": {"role": "assistant", "model": "claude-sonnet-4-5",
                            "content": "Pending reply"},
            },
        )),
        encoding="utf-8",
    )
    _settle(cc_new)

    # Case 1: transient member_links failure on claude_code only (healthy stores untouched).
    real_links = ClaudeCodeAdapter.member_links
    fail_flag = {"active": True}

    def maybe_fail(self: Any, snap: Any, rel: str) -> Any:
        if fail_flag["active"] and rel.endswith("cc-new.jsonl"):
            raise OSError("transient link error")
        return real_links(self, snap, rel)

    monkeypatch.setattr(ClaudeCodeAdapter, "member_links", maybe_fail)
    frozen = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not frozen["complete"] and frozen["open_frozen"]
    assert b"New chat while failing" not in b"".join(_md_tree(out / "open" / _MACHINE).values())

    with closing(TranscriptCache(cache_file(cache, out, _MACHINE))) as tc:
        assert tc.meta()["valid"] == "0"
        saved_adapters = {st.adapter_id for st in tc.load_stores().values()}
        assert "claude_code" not in saved_adapters
        assert saved_adapters == {"codex", "antigravity", "t3_code"}

    # Retry while claude_code still fails: healthy stores stay warm in Pass 1/2
    # (only claude_code's 5 members are re-read in Pass 1; all 12 healthy batches reused).
    retry = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not retry["complete"] and retry["open_frozen"]
    assert retry["incremental"]["stores_reused"] == 1
    assert retry["incremental"]["members_read"] == 5
    assert retry["incremental"]["batches_reused"] == 12
    assert retry["incremental"]["batches_normalized"] == 0

    # Also update one Antigravity chat while claude_code still fails: open/ stays frozen
    # while healthy stores (including ag-0000's new facts) remain saved in cache.
    ag0 = (home / ".gemini" / "antigravity" / "brain" / "ag-0000"
           / ".system_generated" / "logs" / "transcript.jsonl")
    ag0.write_text(
        ag0.read_text(encoding="utf-8")
        + json.dumps({
            "type": "USER_INPUT", "step_index": 2, "created_at": "2026-12-10T14:00:00Z",
            "cwd": str(workspaces[0]), "content": "Healthy update",
        }) + "\n",
        encoding="utf-8",
    )
    _settle(ag0)
    frozen_dirty = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert not frozen_dirty["complete"] and frozen_dirty["open_frozen"]
    assert frozen_dirty["incremental"]["stores_reused"] == 1
    assert frozen_dirty["incremental"]["members_read"] == 6  # 5 claude + 1 changed ag-0000
    assert b"Healthy update" not in b"".join(_md_tree(out / "open" / _MACHINE).values())
    with closing(TranscriptCache(cache_file(cache, out, _MACHINE))) as tc:
        saved_adapters = {st.adapter_id for st in tc.load_stores().values()}
        assert "claude_code" not in saved_adapters
        assert saved_adapters == {"codex", "antigravity", "t3_code"}

    # Recover: healthy stores (including ag-0000) hit cache; claude_code is re-read cleanly
    # and final output matches full forced export.
    fail_flag["active"] = False
    recovered = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert recovered["complete"] and not recovered["open_frozen"]
    assert recovered["incremental"]["stores_reused"] == 1
    assert recovered["incremental"]["members_read"] == 5  # claude_code only; ag-0000 cached!
    assert recovered["incremental"]["batches_reused"] == 12
    assert b"Healthy update" in b"".join(_md_tree(out / "open" / _MACHINE).values())
    assert b"New chat while failing" in b"".join(_md_tree(out / "open" / _MACHINE).values())
    _assert_matches_full(home, out, recovered, tmp_path)


def test_single_store_strict_for_failure_preserves_healthy_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspaces, _t3_db = _build_mixed_home(tmp_path, n_per_source=2)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = config_from_mapping({
        "transcripts": {"workers": 1, "isolated": "hidden"},
        "sources": {"exclude": [str(tmp_path / "forbidden")]},
    })
    assert tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )["complete"]

    cc0 = home / ".claude" / "projects" / "-ws-0" / "cc-0000.jsonl"
    cc0.write_text(
        cc0.read_text(encoding="utf-8")
        + json.dumps({
            "type": "user", "sessionId": "cc-0000", "cwd": str(workspaces[0]),
            "uuid": "cc-0000-2", "timestamp": "2026-12-10T14:00:00Z",
            "message": {"role": "user", "content": "Strict retry"},
        }) + "\n",
        encoding="utf-8",
    )
    _settle(cc0)

    real_freeze = ClaudeCodeAdapter.freeze_members
    calls = {"n": 0}

    def fail_strict(self: Any, spec: Any, rels: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("strict freeze failure")
        return real_freeze(self, spec, rels)

    with monkeypatch.context() as patcher:
        patcher.setattr(ClaudeCodeAdapter, "freeze_members", fail_strict)
        frozen = tr.export_transcripts(
            cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
            sources=_SOURCES, cache_dir=cache,
        )
    assert frozen["open_frozen"] and calls["n"] == 2
    with closing(TranscriptCache(cache_file(cache, out, _MACHINE))) as tc:
        saved_adapters = {st.adapter_id for st in tc.load_stores().values()}
        assert "claude_code" not in saved_adapters
        assert saved_adapters == {"codex", "antigravity", "t3_code"}

    recovered = tr.export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine=_MACHINE,
        sources=_SOURCES, cache_dir=cache,
    )
    assert recovered["complete"]
    _assert_matches_full(home, out, recovered, tmp_path)


@contextmanager
def _http_server(handler_cls: type[BaseHTTPRequestHandler]):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _run_cli(tmp_path: Path, *argv: str) -> dict[str, Any]:
    out = io.StringIO()
    cmd = [*argv, "--state-dir", str(tmp_path / "state"), "--json"]
    cfg = tmp_path / "config.toml"
    if cfg.exists():
        cmd.extend(["--config", str(cfg)])
    code = cli.run(cmd, out=out, err=io.StringIO())
    assert code == 0, out.getvalue()
    return json.loads(out.getvalue())["data"]


def test_live_sync_auth_probe_statuses_no_redirect_and_no_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "opaque-CANARY-TOKEN-9911"
    body_canary = "RAW_SERVER_BODY_CANARY_8822"
    redir_hits = {"n": 0}
    mode = {"value": "ok"}

    class _TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            redir_hits["n"] += 1
            self.send_response(200)
            self.end_headers()

    with _http_server(_TargetHandler) as target_url:
        class _SyncHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                assert self.path == "/v1/machines"
                assert self.headers.get("Authorization") == f"Bearer {secret_token}"
                cur = mode["value"]
                if cur == "ok":
                    raw = b'{"lane":"open","machines":[]}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif cur in ("401", "403"):
                    raw = body_canary.encode("utf-8")
                    self.send_response(int(cur))
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif cur in ("cf302", "cf303"):
                    code = 302 if cur == "cf302" else 303
                    loc = (
                        f"https://example-team.cloudflareaccess.com/cdn-cgi/access/login/app"
                        f"?token={body_canary}"
                    )
                    self.send_response(code)
                    self.send_header("Location", loc)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif cur == "redir":
                    self.send_response(302)
                    self.send_header("Location", f"{target_url}/leak?x={body_canary}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif cur == "500":
                    raw = body_canary.encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        with _http_server(_SyncHandler) as sync_url:
            (tmp_path / "config.toml").write_text(
                f'[sync]\nbackend="aitopsy_server"\nlanes=["open"]\n'
                f'endpoint="{sync_url}"\ntoken_env="FIXTURE_OPAQUE_TOKEN"\n',
                encoding="utf-8",
            )
            monkeypatch.setenv("FIXTURE_OPAQUE_TOKEN", secret_token)

            # `aitopsy status` stays strictly offline even with an endpoint configured.
            with patch("socket.socket.connect", side_effect=AssertionError("status is offline")):
                status_data = _run_cli(tmp_path, "status")
            assert status_data["warnings"] == []

            # `aitopsy probe --offline` skips the live sync auth probe.
            empty_root = tmp_path / "empty-home"
            empty_root.mkdir()
            with patch("socket.socket.connect", side_effect=AssertionError("probe --offline")):
                probe_off = _run_cli(
                    tmp_path, "probe", "--offline", "--no-record", "--root", str(empty_root)
                )
            assert probe_off["sync_auth"]["skipped"] is True

            # Valid opaque bearer -> pass
            doc_ok = _run_cli(tmp_path, "doctor")
            chk_ok = next(c for c in doc_ok["checks"] if c["id"] == "sync.auth")
            assert chk_ok["status"] == "pass"
            assert secret_token not in json.dumps(doc_ok)

            probe_ok = _run_cli(tmp_path, "probe", "--no-record", "--root", str(empty_root))
            assert probe_ok["sync_auth"]["lanes"][0]["status"] == "pass"
            assert secret_token not in json.dumps(probe_ok)

            # 401 and 403 -> fail with reauth remediation, zero secret/body leaks
            for cur in ("401", "403"):
                mode["value"] = cur
                doc = _run_cli(tmp_path, "doctor")
                raw_json = json.dumps(doc)
                chk = next(c for c in doc["checks"] if c["id"] == "sync.auth")
                assert chk["status"] == "fail"
                assert f"HTTP {cur}" in chk["message"]
                assert "FIXTURE_OPAQUE_TOKEN" in chk["remediation"]
                assert secret_token not in raw_json and body_canary not in raw_json

            # Cloudflare Access 302/303 -> fail, never followed, zero leaks
            for cur in ("cf302", "cf303"):
                mode["value"] = cur
                doc = _run_cli(tmp_path, "doctor")
                raw_json = json.dumps(doc)
                chk = next(c for c in doc["checks"] if c["id"] == "sync.auth")
                assert chk["status"] == "fail"
                assert "Cloudflare Access login" in chk["message"]
                assert "cloudflared access login" in chk["remediation"]
                assert secret_token not in raw_json and body_canary not in raw_json

            # Generic 302 redirect -> warn, NOT followed!
            mode["value"] = "redir"
            doc_redir = _run_cli(tmp_path, "doctor")
            chk_redir = next(c for c in doc_redir["checks"] if c["id"] == "sync.auth")
            assert chk_redir["status"] == "warn"
            assert redir_hits["n"] == 0
            assert secret_token not in json.dumps(doc_redir)
            assert body_canary not in json.dumps(doc_redir)

            # 500 server error -> warn, no body leak
            mode["value"] = "500"
            doc_500 = _run_cli(tmp_path, "doctor")
            chk_500 = next(c for c in doc_500["checks"] if c["id"] == "sync.auth")
            assert chk_500["status"] == "warn"
            assert body_canary not in json.dumps(doc_500)


def test_live_sync_auth_probe_unreachable_degrades_to_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret_token = "opaque-unreachable-CANARY"
    (tmp_path / "config.toml").write_text(
        f'[sync]\nbackend="aitopsy_server"\nlanes=["open"]\n'
        f'endpoint="http://127.0.0.1:{port}"\ntoken_env="FIXTURE_OPAQUE_TOKEN"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("FIXTURE_OPAQUE_TOKEN", secret_token)
    doc = _run_cli(tmp_path, "doctor")
    chk = next(c for c in doc["checks"] if c["id"] == "sync.auth")
    assert chk["status"] == "warn"
    assert "unreachable" in chk["message"]
    assert secret_token not in json.dumps(doc)


def test_owned_modules_remain_stdlib_only() -> None:
    root = Path(__file__).resolve().parents[2] / "src"
    stdlib = set(sys.stdlib_module_names)
    for rel in (
        "aitopsy/transcripts.py",
        "aitopsy/transcripts_parallel.py",
        "aitopsy/commands/probe_doctor.py",
        "aitopsy/commands/ux_cmd.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in stdlib or top == "aitopsy", (rel, top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in stdlib or top == "aitopsy", (rel, top)
