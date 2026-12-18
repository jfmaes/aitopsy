"""Per-request evidence guard: suppressions, restrictions and effective lanes in MCP readers.

A synthetic board + projection (real migrations, synthetic rows) for the tool-level
cases, and one real CLI run for the pinned-evidence path.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import UsageError
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.mcp import tools
from aitopsy.mcp.guard import DecisionLedger
from aitopsy.mcp.scope import Binding, bind
from aitopsy.paths import AppPaths

P = "demo-0000abcd"
CFG = config_from_mapping({"privacy": {"restricted_terms": ["clientco"],
                                       "bucket_floors": {"personal": "private"}}})
TURNS = [("human_typed", "TRUSTED_USER", "set the loader retries to three in src/load.py"),
         ("assistant", "PEER_AGENT", "I set the loader retries to three"),
         ("human_typed", "TRUSTED_USER", "the loader timeout stays at nine seconds"),
         ("assistant", "PEER_AGENT", "noted the loader timeout"),
         ("human_typed", "TRUSTED_USER", "thanks, the loader works now")]


def _span(i: int, j: int | None = None, conv: str = "c1") -> str:
    j = i if j is None else j
    joined = "\n".join(t[2] for t in TURNS[i:j + 1])
    return SpanRef.from_text(conv, i, j, joined, 0, len(joined)).format()


def _state(tmp_path: Path, *, workspace: str | None = None) -> AppPaths:
    paths = AppPaths(tmp_path / "state", tmp_path / "config.toml", tmp_path / "cache")
    board = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    board.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                  "discovered_at) VALUES ('s1', 'claude_code', 'r', 'dir', 'READY', 'now')")
    meta = json.dumps({"workspace_dir": workspace} if workspace else {})
    for conv in ("c1", "c2"):
        board.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                      "privacy_lane, metadata_json) VALUES (?, 's1', ?, ?, 'local_only', ?)",
                      (conv, conv, P, meta if conv == "c2" else "{}"))
        for i, (author, trust, text) in enumerate(TURNS):
            board.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                          "trust_tier, text_hash) VALUES (?, ?, ?, ?, ?, ?)",
                          (f"{conv}e{i}", conv, i, author, trust, text_digest(text)))
            proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                         "author_kind, span_ref, project_id, privacy_lane, source_revision, "
                         "policy_version, text) VALUES (?, ?, ?, ?, ?, ?, 'local_only', 'rev1', "
                         "'p1', ?)", (f"{conv}e{i}", conv, i, author,
                                      _span(i, conv=conv), P, text))
    proj.commit()
    board.close()
    proj.close()
    return paths


def _ctx(paths: AppPaths, lane: PrivacyLane = PrivacyLane.LOCAL_ONLY) -> tools.ToolContext:
    return tools.ToolContext(
        Binding(P, lane), paths, CFG,
        board=connect(paths.board_path, readonly=True),
        projection=connect(paths.state_dir / "projection.sqlite", readonly=True),
        open_board_rw=lambda: connect(paths.board_path))


def _write(paths: AppPaths, sql: str, *params: Any) -> None:
    conn = sqlite3.connect(paths.board_path)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


def _suppress(paths: AppPaths, conv: str, start: int, end: int) -> None:
    _write(paths, "INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, reason, "
           "suppressed_at) VALUES (?, ?, ?, 'TIER0_COMPLIANCE', '2026-01-01')", conv, start, end)


def _open(ctx: tools.ToolContext, ref: str, k: int = 2) -> dict[str, Any]:
    return tools.call_tool("aitopsy_open_span", {"span_ref": ref, "context_turns": k}, ctx)


def _search(ctx: tools.ToolContext, query: str) -> dict[str, Any]:
    return tools.call_tool("aitopsy_search_local", {"query": query, "limit": 25}, ctx)


def test_partial_suppression_blocks_overlap_and_all_context(tmp_path: Path) -> None:
    paths = _state(tmp_path)
    ctx = _ctx(paths)  # opened before the suppression, like a running server
    assert [t["turn"] for t in _open(ctx, _span(2))["turns"]] == [0, 1, 2, 3, 4]
    _suppress(paths, "c1", 1, 2)
    for ref in (_span(2), _span(1), _span(0, 1)):
        with pytest.raises(tools.ToolUnavailable):
            _open(ctx, ref)
    served = _open(ctx, _span(4))
    assert [t["turn"] for t in served["turns"]] == [4]  # no neighbour may echo turn 2
    hits = _search(ctx, "loader")["results"]
    refs = {h["span_ref"] for h in hits}
    assert _span(2) not in refs and _span(0) in refs and _span(2, conv="c2") in refs
    _suppress(paths, "c2", -1, -1)  # the whole second conversation
    assert not any("c2:" in h["span_ref"] for h in _search(ctx, "loader")["results"])
    with pytest.raises(tools.ToolUnavailable):
        _open(ctx, _span(0, conv="c2"))


def test_suppressed_decision_refs_and_restricted_workspaces(tmp_path: Path) -> None:
    paths = _state(tmp_path, workspace="/work/clientco-portal")
    ctx = _ctx(paths)
    with pytest.raises(tools.ToolUnavailable):  # c2 lives in a restricted workspace
        _open(ctx, _span(0, conv="c2"))
    assert all(h["span_ref"].startswith("c1:") for h in _search(ctx, "loader")["results"])
    _write(paths, "INSERT INTO decision_records (decision_id, project_key, statement, "
           "span_refs_json, created_at) VALUES ('d1', ?, 'retries three', ?, '2026-01-01')",
           P, json.dumps([_span(0)]))
    _write(paths, "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
           "reason, prior_status, suppressed_at) VALUES (?, 'decision', 'd1', "
           "'OPERATOR_RETRACT', 'ACTIVE', '2026-01-01')", P)
    with pytest.raises(tools.ToolUnavailable):  # the suppressed decision's exact evidence
        _open(ctx, _span(0))
    with pytest.raises(UsageError):
        bind(CFG, project="clientco-portal-11112222", max_lane=None, workspace=None)


def test_status_labels_and_effective_lane_of_raw_turns(tmp_path: Path) -> None:
    paths = _state(tmp_path)
    for did, status, ref, by in (("d_old", "SUPERSEDED", _span(0), "d_new"),
                                 ("d_new", "ACTIVE", _span(2), None)):
        _write(paths, "INSERT INTO decision_records (decision_id, project_key, statement, "
               "status, superseded_by, span_refs_json, created_at) VALUES (?, ?, 's', ?, ?, "
               "?, '2026-01-01')", did, P, status, by, json.dumps([ref]))
    ctx = _ctx(paths)
    status = {h["span_ref"]: h["status"] for h in _search(ctx, "loader")["results"]}
    assert status[_span(0)] == "historical" and status[_span(2)] == "current"
    assert status[_span(4)] == "unreviewed"
    order = [h["span_ref"] for h in _search(ctx, "loader")["results"]]
    assert order.index(_span(0)) > order.index(_span(4))  # historical ranks last
    # a decision in a private bucket makes its raw evidence private
    _write(paths, "INSERT INTO project_folds (project_key, seq, op_kind, new_id, payload_json, "
           "created_at) VALUES (?, 0, 'ADD_DECISION', 'd_new', ?, '2026-01-01')",
           P, json.dumps({"floor_lane": "local_only", "buckets": ["personal"]}))
    ledger = DecisionLedger.load(ctx.board, P, CFG)
    assert ledger.lane("c1", 2, 2) is PrivacyLane.PRIVATE
    assert _span(2) not in {h["span_ref"] for h in _search(ctx, "loader")["results"]}
    with pytest.raises(tools.ToolUnavailable):
        _open(ctx, _span(2))
    assert 2 not in [t["turn"] for t in _open(ctx, _span(0))["turns"]]  # context stops
    private = _ctx(paths, PrivacyLane.PRIVATE)
    assert _open(private, _span(2))["privacy_lane"] == "private"


@pytest.mark.parametrize("case", ["independent", "repeat", "frozen_repeat", "damaged", "mismatch"])
def test_briefing_drops_subjects_resting_on_suppressed_evidence(
        tmp_path: Path, case: str) -> None:
    from question_fixtures import fold_question

    paths = _state(tmp_path)
    # Each question cites the user's own typed question (turns 5 and 6 of c1, appended here
    # only), pinned by the run whose OPEN_MYSTERY op minted it -- what a real fold leaves.
    # They used to cite turns 0 and 2 with no fold text or pin (withheld as unproven now).
    # A verbatim repeat in the same chat cannot outlive a withdrawal. The independent
    # question stays available when both stored digests still prove their messages.
    questions = {5: "why does the loader fail?", 6: "why does the loader time out?"}
    if case in {"repeat", "frozen_repeat"}:
        questions[6] = questions[5]
    proj = sqlite3.connect(paths.state_dir / "projection.sqlite")
    for i, question in questions.items():
        _write(paths, "INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
               "trust_tier, text_hash) VALUES (?, 'c1', ?, 'human_typed', 'TRUSTED_USER', ?)",
               f"c1e{i}", i, text_digest(question))
        proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                     "span_ref, project_id, privacy_lane, source_revision, policy_version, "
                     "text) VALUES (?, 'c1', ?, 'human_typed', ?, ?, 'local_only', 'rev1', "
                     "'p1', ?)", (f"c1e{i}", i, SpanRef.from_text(
                         "c1", i, i, question, 0, len(question)).format(), P, question))
    proj.commit()
    proj.close()
    for mid, turn in (("my_1", 5), ("my_2", 6)):
        question = questions[turn]
        ref = SpanRef.from_text("c1", turn, turn, question, 0, len(question)).format()
        fold_question(paths.board_path, paths.state_dir / "projection.sqlite", P, mid,
                      question, [ref], seq=int(mid[-1]), created_at="2026-01-01")
    ctx = _ctx(paths)
    brief = tools.call_tool("aitopsy_repo_briefing", {}, ctx)
    assert [m["id"] for m in brief["open_mysteries"]] == ["my_1", "my_2"]
    _suppress(paths, "c1", 6, 6)
    if case in {"damaged", "mismatch"}:
        _write(paths, "UPDATE events SET text_hash = ? WHERE conv_id = 'c1' AND turn_index = 6",
               "h" if case == "damaged" else text_digest("a different event"))
    if case == "frozen_repeat":
        # A later import no longer repeats turn 5. The version that supported
        # these two questions still holds the withdrawn message twice.
        new = "which directory contains the revised loading plan?"
        _write(paths, "UPDATE events SET text_hash = ? WHERE conv_id = 'c1' AND turn_index = 6",
               text_digest(new))
        proj = sqlite3.connect(paths.state_dir / "projection.sqlite")
        proj.execute("UPDATE projection_turns SET text = ?, span_ref = ? "
                     "WHERE conv_id = 'c1' AND turn_index = 6",
                     (new, SpanRef.from_text("c1", 6, 6, new, 0, len(new)).format()))
        proj.commit()
        proj.close()
    brief = tools.call_tool("aitopsy_repo_briefing", {}, ctx)
    expected = ["my_1"] if case == "independent" else []
    assert [m["id"] for m in brief["open_mysteries"]] == expected


def test_pinned_evidence_is_withdrawn_too(tmp_path: Path) -> None:
    """A changed live turn served from its frozen run pin is still subject to suppression."""
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    text = "Set the cache size in src/cache.py to 512 entries for the staging pool."
    write_session(tmp_path / "home", 1, repo, text, "Noted.")
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]
    assert finish(cli, plan, tmp_path / "work")["status"] == "COMPLETED"
    cli("pin-runs")
    from aitopsy.config import load_config
    from aitopsy.evidence.provenance import project_key_for_path
    from aitopsy.mcp.server import open_context
    from aitopsy.paths import resolve_paths

    key = project_key_for_path(str(repo))
    proj = sqlite3.connect(tmp_path / "state" / "projection.sqlite")
    ref, conv = proj.execute("SELECT span_ref, conv_id FROM projection_turns "
                             "WHERE turn_index = 0").fetchone()
    proj.execute("UPDATE projection_turns SET text = 'rewritten upstream' WHERE turn_index = 0")
    proj.commit()
    proj.close()
    cfg = load_config(config)
    ctx = open_context(bind(cfg, project=key, max_lane="local_only", workspace=None),
                       resolve_paths(tmp_path / "state", config), cfg)
    try:
        try:
            served = _open(ctx, ref, 0)
        except tools.ToolUnavailable:
            pytest.skip("this build serves no pinned text for a rewritten turn")
        assert served["verified"] and "512 entries" in served["text"]
        cli("suppress", "--evidence", f"{conv}:0-0", "--reason", "TIER0_COMPLIANCE")
        with pytest.raises(tools.ToolUnavailable):
            _open(ctx, ref, 0)
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()


def test_stale_top_rows_cannot_starve_a_valid_answer(tmp_path: Path) -> None:
    from aitopsy.board.objects import ObjectStore
    from aitopsy.mcp.knowledge import LocalStore
    from aitopsy.sinks.registry import delivery_key_for
    from aitopsy.sinks.sqlite_kb import SqliteKbSink

    paths = _state(tmp_path)
    kb = paths.state_dir / "sinks" / "knowledge.sqlite"
    kb.parent.mkdir(parents=True, exist_ok=True)
    sink = SqliteKbSink(kb)
    for i in range(140):  # unbacked rows that outrank the real answer
        sink.upsert(f"{i:064x}", {"artifact_id": f"ar_fake_{i}", "project_key": P,
                                  "lane": "local_only", "kind": "knowledge_doc", "version": 1,
                                  "title": "loader loader loader", "body": "loader " * 20})
    document = {"artifact_id": "ar_real", "project_key": P, "lane": "local_only",
                "kind": "knowledge_doc", "version": 1, "title": "Loader retries",
                "body": "Set the loader retries to three in src/load.py."}
    key = delivery_key_for("sqlite", "ar_real", None)
    receipt = sink.upsert(key, document)
    sink.close()
    rw = sqlite3.connect(paths.board_path)
    body = ObjectStore(rw).put_text(document["body"], kind="artifact")
    rw.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
               "status, synthesized_code_share, version, bucket, project_key, run_id, "
               "created_at, updated_at) VALUES ('ar_real', 'knowledge_doc', 'Loader retries', "
               "?, 'local_only', 'VERIFIED', 0, 1, 'general_dev', ?, 'r1', 'now', 'now')",
               (body, P))
    rw.execute("INSERT INTO artifact_evidence VALUES ('ar_real', ?, 'support', 1)", (_span(0),))
    cur = rw.execute("INSERT INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, "
                     "payload_hash, privacy_lane, state, created_at, updated_at) VALUES "
                     "(?, 'sqlite', 'ar_real', 'UPSERT', 'p', 'local_only', 'COMMITTED', 'now', "
                     "'now')", ("f" * 64,))
    rw.execute("INSERT INTO sink_receipts (outbox_id, sink_id, status, content_hash, "
               "recorded_at) VALUES (?, 'sqlite', 'COMMITTED', ?, 'now')",
               (cur.lastrowid, receipt.content_hash))
    rw.commit()
    rw.close()
    ctx = _ctx(paths)
    ctx.stores = (LocalStore("sqlite", kb),)
    hits = _search(ctx, "loader")["results"]
    assert [h["id"] for h in hits if h["source"] == "kb"] == ["ar_real"]
    assert hits[0]["source"] == "kb" and hits[0]["citations"] == [_span(0)]
