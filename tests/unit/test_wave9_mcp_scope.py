"""Wave 9: MCP launch binding, scoped KB search, and tool-level compartment isolation."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AccessError, UsageError
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.mcp import tools
from aitopsy.mcp.scope import Binding, bind
from aitopsy.paths import AppPaths
from aitopsy.sinks.sqlite_kb import SqliteKbSink

P = "demo-0000abcd"
CFG = config_from_mapping({})


# -- binding ----------------------------------------------------------------------------
def test_bind_explicit_workspace_and_rejections(tmp_path: Path) -> None:
    assert bind(CFG, project=P, max_lane=None, workspace=None) == Binding(P, PrivacyLane.CLOUD)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg").mkdir()
    derived = project_key_for_path(str(repo.resolve()))
    got = bind(CFG, project=None, max_lane="private", workspace=repo / "pkg")
    assert got.project_key == derived and got.max_lane is PrivacyLane.PRIVATE
    assert bind(CFG, project=derived, max_lane=None, workspace=repo).project_key == derived
    for bad in ("", "  ", "*", "demo*", "a%b", "__unknown__", "__unknown__:store", "a b"):
        with pytest.raises(UsageError):
            bind(CFG, project=bad, max_lane=None, workspace=None)
    with pytest.raises(UsageError):
        bind(CFG, project="other-11112222", max_lane=None, workspace=repo)
    with pytest.raises(UsageError):
        bind(CFG, project=None, max_lane=None, workspace=None)
    with pytest.raises(UsageError):
        bind(CFG, project=P, max_lane="public", workspace=None)
    with pytest.raises(UsageError):
        bind(CFG, project=None, max_lane=None, workspace=tmp_path / "nowhere")


# -- sqlite kb ----------------------------------------------------------------------------
def _kb(tmp_path: Path) -> SqliteKbSink:
    kb = SqliteKbSink(tmp_path / "kb.sqlite")
    rows = [("a1", P, "private", "alpha deploy private"),
            ("a2", P, "local_only", "alpha deploy local"),
            ("a3", "other-99999999", "cloud", "alpha deploy foreign"),
            ("a4", P, None, "alpha deploy nolane"),
            ("a5", P, "weird", "alpha deploy weird"),
            ("a6", P, "cloud", "alpha 50% deploy")]
    for n, (aid, proj, lane, body) in enumerate(rows):
        kb.upsert(f"{n:064x}", {"artifact_id": aid, "title": aid, "body": body,
                                "project_key": proj, "lane": lane})
    return kb


def test_kb_search_scoped_before_limit(tmp_path: Path) -> None:
    kb = _kb(tmp_path)
    got = kb.search("alpha deploy", 10, project_key=P, max_lane=PrivacyLane.LOCAL_ONLY)
    assert sorted(r.meta["artifact_id"] for r in got) == ["a2", "a6"]
    assert len(kb.search("alpha", 1, project_key=P, max_lane=PrivacyLane.CLOUD)) == 1
    assert [r.meta["artifact_id"] for r in kb.search(
        "alpha", 1, project_key=P, max_lane=PrivacyLane.CLOUD)] == ["a6"]
    assert {r.meta["artifact_id"] for r in kb.search("alpha", 10)} >= {"a3", "a4", "a5"}
    kb.fts = False
    like = kb.search("50%", 10, project_key=P, max_lane=PrivacyLane.PRIVATE)
    assert [r.meta["artifact_id"] for r in like] == ["a6"]
    assert kb.search("a_pha", 10, project_key=P) == []  # '_' is literal, not a wildcard
    kb.close()


def test_kb_readonly_never_creates_or_writes(tmp_path: Path) -> None:
    missing = SqliteKbSink(tmp_path / "none.sqlite", readonly=True)
    with pytest.raises(AccessError):
        missing.search("x", project_key=P, max_lane=PrivacyLane.PRIVATE)
    assert not (tmp_path / "none.sqlite").exists()
    _kb(tmp_path).close()
    ro = SqliteKbSink(tmp_path / "kb.sqlite", readonly=True)
    assert ro.search("alpha", 5, project_key=P, max_lane=PrivacyLane.LOCAL_ONLY)
    with pytest.raises(sqlite3.OperationalError):
        ro.conn.execute("DELETE FROM documents")
    ro.close()


# -- synthetic board + projection ---------------------------------------------------------
TURNS = [("human_typed", "TRUSTED_USER", "please fix the loader in config"),
         ("assistant", "PEER_AGENT", "I will fix the loader now"),
         ("human_typed", "TRUSTED_USER", "keep retries at three, token ghp_" + "Q" * 36),
         ("tool_result", "UNTRUSTED_TOOL_OR_WEB", "loader traceback output"),
         ("human_typed", "TRUSTED_USER", "thanks the loader works")]


def _state(tmp_path: Path, *, lane: str = "local_only", project: str = P) -> AppPaths:
    paths = AppPaths(tmp_path / "state", tmp_path / "config.toml", tmp_path / "cache")
    board = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    board.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                  "discovered_at) VALUES ('s1', 'claude_code', 'r', 'dir', 'READY', 'now')")
    board.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                  "privacy_lane) VALUES ('c1', 's1', 'n1', ?, ?)", (project, lane))
    for i, (author, trust, text) in enumerate(TURNS):
        board.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                      "trust_tier, text_hash) VALUES (?, 'c1', ?, ?, ?, ?)",
                      (f"e{i}", i, author, trust, text_digest(text)))
        ref = SpanRef.from_text("c1", i, i, text, 0, len(text)).format()
        proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                     "span_ref, project_id, privacy_lane, source_revision, policy_version, "
                     "text) VALUES (?, 'c1', ?, ?, ?, ?, ?, 'rev1', 'p1', ?)",
                     (f"e{i}", i, author, ref, project, lane, text))
    proj.commit()
    board.close()
    proj.close()
    return paths


def _ctx(paths: AppPaths, *, lane: PrivacyLane = PrivacyLane.LOCAL_ONLY,
         project: str = P) -> tools.ToolContext:
    return tools.ToolContext(
        Binding(project, lane), paths, CFG,
        board=connect(paths.board_path, readonly=True),
        projection=connect(paths.state_dir / "projection.sqlite", readonly=True),
        open_board_rw=lambda: connect(paths.board_path))


def _span(i: int, j: int | None = None) -> str:
    j = i if j is None else j
    joined = "\n".join(t[2] for t in TURNS[i:j + 1])
    return SpanRef.from_text("c1", i, j, joined, 0, len(joined)).format()


def _open(ctx: tools.ToolContext, ref: str, k: int = 3) -> dict[str, Any]:
    return tools.call_tool("aitopsy_open_span", {"span_ref": ref, "context_turns": k}, ctx)


def test_open_span_trusted_center_context_and_redaction(tmp_path: Path) -> None:
    ctx = _ctx(_state(tmp_path))
    out = _open(ctx, _span(2))
    assert out["verified"] and out["project_key"] == P and out["privacy_lane"] == "local_only"
    assert [t["turn"] for t in out["turns"]] == [0, 1, 2]  # stops at the tool_result turn
    assert "ghp_" not in out["text"] and all("ghp_" not in t["text"] for t in out["turns"])
    assert [t["turn"] for t in _open(ctx, _span(2), 0)["turns"]] == [2]


@pytest.mark.parametrize("ref", [_span(1), _span(0, 1), _span(3), _span(0)[:-8] + "00000000",
                                 "c1:0-40#0-1@00000000", "garbage"])
def test_open_span_refuses_untrusted_mixed_or_unverified(tmp_path: Path, ref: str) -> None:
    ctx = _ctx(_state(tmp_path))
    with pytest.raises(tools.ToolUnavailable):
        _open(ctx, ref)


def test_open_span_scope_isolation(tmp_path: Path) -> None:
    paths = _state(tmp_path, lane="private")
    with pytest.raises(tools.ToolUnavailable):
        _open(_ctx(paths, lane=PrivacyLane.LOCAL_ONLY), _span(0))  # private > local_only
    assert _open(_ctx(paths, lane=PrivacyLane.PRIVATE), _span(0))["privacy_lane"] == "private"
    with pytest.raises(tools.ToolUnavailable):
        _open(_ctx(paths, lane=PrivacyLane.PRIVATE, project="other-11112222"), _span(0))
    rw = sqlite3.connect(paths.board_path)
    rw.execute("UPDATE events SET trust_tier = 'UNTRUSTED_TOOL_OR_WEB' WHERE event_id = 'e0'")
    rw.commit()
    rw.close()
    with pytest.raises(tools.ToolUnavailable):  # event identity / trust must match
        _open(_ctx(paths, lane=PrivacyLane.PRIVATE), _span(0))


def test_search_filters_project_lane_and_authorship(tmp_path: Path) -> None:
    ctx = _ctx(_state(tmp_path))
    out = tools.call_tool("aitopsy_search_local", {"query": "loader", "limit": 25}, ctx)
    turns = sorted(r["span_ref"] for r in out["results"])
    assert turns == sorted([_span(0), _span(4)]) and out["count"] == 2
    assert all(r["source"] == "projection" for r in out["results"])
    other = _ctx(_state(tmp_path / "b", project="other-11112222"))
    assert tools.call_tool("aitopsy_search_local", {"query": "loader"}, other)["count"] == 0
    one = tools.call_tool("aitopsy_search_local", {"query": "loader", "limit": 1}, ctx)
    assert one["count"] == 1


def test_briefing_and_feedback_fail_closed_without_provenance(tmp_path: Path) -> None:
    from question_fixtures import fold_question

    paths = _state(tmp_path)
    # my_1 is what a real run leaves behind: the user's typed question, pinned by the run
    # whose OPEN_MYSTERY op minted this exact text. (It used to cite nothing at all, which
    # a briefing now withholds as unproven: my_legacy keeps that shape.)
    question = "why does the loader fail?"
    rw = sqlite3.connect(paths.board_path)
    rw.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, trust_tier, "
               "text_hash) VALUES ('e5', 'c1', 5, 'human_typed', 'TRUSTED_USER', 'h')")
    rw.commit()
    rw.close()
    proj = sqlite3.connect(paths.state_dir / "projection.sqlite")
    asked = SpanRef.from_text("c1", 5, 5, question, 0, len(question)).format()
    proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                 "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                 "VALUES ('e5', 'c1', 5, 'human_typed', ?, ?, 'local_only', 'rev1', 'p1', ?)",
                 (asked, P, question))
    proj.commit()
    proj.close()
    fold_question(paths.board_path, paths.state_dir / "projection.sqlite", P, "my_1", question,
                  [asked], seq=0, created_at="2026-01-01")
    rw = sqlite3.connect(paths.board_path)
    rw.execute("INSERT INTO open_mysteries (mystery_id, project_key, question, created_at) "
               "VALUES ('my_legacy', ?, 'why does the loader fail?', '2026-01-01')", (P,))
    rw.execute("INSERT INTO project_folds (project_key, seq, op_kind, new_id, payload_json, "
               "created_at) VALUES (?, 1, 'OPEN_MYSTERY', 'my_legacy', ?, '2026-01-01')",
               (P, '{"floor_lane": "local_only"}'))
    rw.execute("INSERT INTO open_mysteries (mystery_id, project_key, question, created_at) "
               "VALUES ('my_2', ?, 'private question', '2026-01-02')", (P,))
    rw.commit()
    rw.close()
    ctx = _ctx(paths)
    brief = tools.call_tool("aitopsy_repo_briefing", {}, ctx)
    # my_2: unknown lane (no fold op) -> hidden; my_legacy: a lane but no evidence -> hidden
    assert [m["id"] for m in brief["open_mysteries"]] == ["my_1"]
    assert brief["covered_but_violated"] == {"days": 30, "events": 0, "sessions": 0}
    with pytest.raises(tools.ToolUnavailable):
        tools.call_tool("aitopsy_record_feedback",
                        {"target_id": "missing", "verdict": "stale"}, ctx)


def test_search_hides_stale_drift_kb_artifact(tmp_path: Path) -> None:
    from aitopsy.board.objects import ObjectStore
    from aitopsy.sinks.sqlite_kb import SqliteKbSink

    paths = _state(tmp_path)
    kb = paths.state_dir / "sinks" / "knowledge.sqlite"
    kb.parent.mkdir(parents=True, exist_ok=True)
    sink = SqliteKbSink(kb)
    sink.upsert("a" * 64, {"artifact_id": "ar-stale", "project_key": P, "bucket": "engineering",
                           "lane": "cloud", "title": "Stale note", "body": "loader token uniq99"})
    sink.close()
    rw = sqlite3.connect(paths.board_path)
    obj = ObjectStore(rw).put_text("loader token uniq99", kind="artifact")
    rw.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
               "synthesized_code_share, version, bucket, project_key, run_id, created_at, "
               "updated_at) VALUES ('ar-stale','knowledge_doc','Stale note',?,'cloud','VERIFIED',"
               "0,1,'engineering',?,'r1','2026-01-01','2026-01-01')", (obj, P))
    rw.execute("INSERT INTO artifact_evidence VALUES ('ar-stale', ?, 'support', 1)", (_span(0),))
    rw.execute("INSERT INTO liveness_checks (project_key, target_kind, target_id, subject_hash, "
               "git_head, privacy_lane, status, live_n, missing_n, unknown_n, checked_at) VALUES "
               "(?, 'artifact', 'ar-stale', ?, ?, 'cloud', 'STALE_DRIFT', 0, 1, 0, '2026-01-02')",
               (P, "1" * 64, "2" * 40))
    rw.commit()
    rw.close()
    ctx = _ctx(paths)
    ctx_with_kb = tools.ToolContext(
        binding=ctx.binding, paths=ctx.paths, config=ctx.config,
        board=ctx.board, projection=ctx.projection, open_board_rw=ctx.open_board_rw,
        kb_paths=(kb,),
    )
    assert tools.call_tool("aitopsy_search_local", {"query": "uniq99"}, ctx_with_kb)["count"] == 0
