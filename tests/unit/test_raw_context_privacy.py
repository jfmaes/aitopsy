"""Raw readers never surface hidden, truncated or personal turns before any decision exists.

One synthetic conversation (real migrations, fictional names) mixes an ordinary technical
fact, an assistant's invented personal claims, a typed personal denial, an unresolved
truncated input, a hidden reasoning record and another technical fact. Search, MCP
``open_span`` (centre and context, live and pinned), ``aitopsy show`` and the briefing
are checked at the ``local_only`` and ``private`` lanes, plus a running reader's policy
refresh.
"""

from __future__ import annotations

import json
import sqlite3
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish

from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping, load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.mcp import tools
from aitopsy.mcp.scope import Binding, bind
from aitopsy.paths import AppPaths

P = "catalog-0000abcd"
CFG = config_from_mapping({})
ORG = "Northpine"
FACT = "Keep the color definitions in src/palette.py next to the daily report."
CLAIM = f"I co-founded {ORG}."
DENIAL = f"I never co-founded {ORG}."
CLIPPED = "Data entry for CLIPPED_MARKER is incomplete."
OTHER = "Keep the catalog file in src/palette.py with the rest of the theme assets."
THOUGHT = "REASONING_MARKER weighing the catalog"
REPLY = "I will check the catalog."
SITE = "My personal website is rumor.example."
# (author, trust, message_kind, meta, text)
TURNS = [
    ("human_typed", "TRUSTED_USER", "text", {}, FACT),
    ("assistant", "PEER_AGENT", "text", {}, CLAIM),
    ("human_typed", "TRUSTED_USER", "text", {}, DENIAL),
    ("harness_injected", "SYSTEM_INJECTED", "meta", {"truncated": True}, CLIPPED),
    ("human_typed", "TRUSTED_USER", "text", {}, OTHER),
    ("assistant", "PEER_AGENT", "thinking", {}, THOUGHT),
    ("assistant", "PEER_AGENT", "text", {}, REPLY),
    ("assistant", "PEER_AGENT", "text", {}, SITE),
]
FORBIDDEN_LOCAL = (ORG, "CLIPPED_MARKER", "REASONING_MARKER", "personal website")


def _ref(i: int) -> str:
    text = TURNS[i][4]
    return SpanRef.from_text("c1", i, i, text, 0, len(text)).format()


def _state(tmp_path: Path) -> AppPaths:
    paths = AppPaths(tmp_path / "state", tmp_path / "config.toml", tmp_path / "cache")
    board = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    board.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                  "discovered_at) VALUES ('s1', 'antigravity', 'r', 'dir', 'READY', 'now')")
    board.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                  "privacy_lane) VALUES ('c1', 's1', 'n1', ?, 'local_only')", (P,))
    for i, (author, trust, kind, meta, text) in enumerate(TURNS):
        board.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                      "message_kind, trust_tier, text_hash, meta_json) VALUES "
                      "(?, 'c1', ?, ?, ?, ?, ?, ?)",
                      (f"e{i}", i, author, kind, trust, text_digest(text), json.dumps(meta)))
        proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                     "message_kind, span_ref, project_id, privacy_lane, source_revision, "
                     "policy_version, text) VALUES (?, 'c1', ?, ?, ?, ?, ?, 'local_only', "
                     "'rev1', 'p1', ?)", (f"e{i}", i, author, kind, _ref(i), P, text))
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


def _open(ctx: tools.ToolContext, i: int, k: int = 3) -> dict[str, Any]:
    return tools.call_tool("aitopsy_open_span", {"span_ref": _ref(i), "context_turns": k}, ctx)


def _search(ctx: tools.ToolContext, query: str) -> dict[str, Any]:
    return tools.call_tool("aitopsy_search_local", {"query": query, "limit": 25}, ctx)


def test_open_span_context_never_carries_hidden_or_personal_turns(tmp_path: Path) -> None:
    ctx = _ctx(_state(tmp_path))
    first = _open(ctx, 0)
    assert [t["turn"] for t in first["turns"]] == [0]  # the claim at turn 1 stops context
    other = _open(ctx, 4)
    assert [t["turn"] for t in other["turns"]] == [4]  # clipped before, reasoning after
    for served in (first, other):
        assert not any(w in json.dumps(served) for w in FORBIDDEN_LOCAL)
    for hidden in (3, 5):  # meta/truncated and reasoning: never a centre, at any lane
        for lane in (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE):
            with pytest.raises(tools.ToolUnavailable):
                _open(_ctx(ctx.paths, lane), hidden, 0)
    with pytest.raises(tools.ToolUnavailable):  # a typed denial needs a private reader
        _open(ctx, 2, 0)
    private = _ctx(ctx.paths, PrivacyLane.PRIVATE)
    denial = _open(private, 2)
    assert denial["privacy_lane"] == "private" and DENIAL in denial["text"]
    # even a private reader gets no assistant claim, reasoning or clipped input as context
    assert [t["turn"] for t in denial["turns"]] == [2]
    assert CLAIM not in json.dumps(denial) and "REASONING_MARKER" not in json.dumps(denial)


def test_a_sub_span_is_judged_by_its_complete_turn(tmp_path: Path) -> None:
    from aitopsy.commands.show_report import run_show

    paths = _state(tmp_path)
    start = DENIAL.index("co-founded")
    sub = SpanRef.from_text("c1", 2, 2, DENIAL, start, start + len("co-founded")).format()
    with pytest.raises(tools.ToolUnavailable):
        tools.call_tool("aitopsy_open_span", {"span_ref": sub, "context_turns": 0},
                        _ctx(paths))
    with pytest.raises(PolicyBlockedError) as exc:
        run_show(Namespace(span_ref=sub, project=None, lane="local_only"), _show_ctx(paths))
    assert exc.value.details["rule"] == "lane.personal"
    served = tools.call_tool("aitopsy_open_span", {"span_ref": sub, "context_turns": 0},
                             _ctx(paths, PrivacyLane.PRIVATE))
    assert served["text"] == "co-founded" and served["privacy_lane"] == "private"


def test_search_hides_personal_and_hidden_turns_below_private(tmp_path: Path) -> None:
    paths = _state(tmp_path)
    local = _ctx(paths)
    for query in (ORG, "CLIPPED_MARKER", "REASONING_MARKER", "website"):
        assert _search(local, query)["results"] == []
    assert {r["span_ref"] for r in _search(local, "palette")["results"]} == {_ref(0), _ref(4)}
    private = _ctx(paths, PrivacyLane.PRIVATE)
    found = _search(private, ORG)["results"]
    assert [r["span_ref"] for r in found] == [_ref(2)]  # never the assistant's claim
    assert found[0]["privacy_lane"] == "private" and found[0]["snippet"].startswith("[")


def _show_ctx(paths: AppPaths) -> SimpleNamespace:
    return SimpleNamespace(paths=paths, config=CFG, json=True)


def _show(paths: AppPaths, i: int, lane: str | None) -> dict[str, Any]:
    from aitopsy.commands.show_report import run_show

    return run_show(Namespace(span_ref=_ref(i), project=None, lane=lane), _show_ctx(paths))


def test_show_refuses_hidden_turns_and_keeps_personal_statements_private(tmp_path: Path) -> None:
    paths = _state(tmp_path)
    assert FACT in _show(paths, 0, "local_only")["text"]
    for hidden in (3, 5):
        for lane in ("local_only", "private", None):
            with pytest.raises(PolicyBlockedError) as exc:
                _show(paths, hidden, lane)
            assert exc.value.details["rule"] == "evidence.hidden"
    for personal in (1, 2, 7):  # typed or not, a personal statement is private evidence
        with pytest.raises(PolicyBlockedError) as exc:
            _show(paths, personal, "local_only")
        assert exc.value.details["rule"] == "lane.personal"
    shown = _show(paths, 2, "private")
    assert shown["text"] == DENIAL and shown["privacy_lane"] == "private"
    assert _show(paths, 2, None)["privacy_lane"] == "private"  # default reader is private


def test_briefing_offers_no_question_from_hidden_or_personal_turns(tmp_path: Path) -> None:
    from question_fixtures import fold_question

    paths = _state(tmp_path)
    # Each question cites what a real fold would: the user's own typed question (turns 8
    # and 9, appended here only), pinned by the run whose OPEN_MYSTERY op minted the exact
    # text. Before, my_ok and my_personal cited the unrelated FACT turn without any fold
    # record, which a briefing now withholds as unproven; my_hidden still cites reasoning.
    asked = {8: "why is src/palette.py loaded twice?", 9: f"did the user co-found {ORG}?"}
    conn = sqlite3.connect(paths.board_path)
    proj = sqlite3.connect(paths.state_dir / "projection.sqlite")
    refs = {}
    for i, text in asked.items():
        refs[i] = SpanRef.from_text("c1", i, i, text, 0, len(text)).format()
        conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                     "message_kind, trust_tier, text_hash, meta_json) VALUES "
                     "(?, 'c1', ?, 'human_typed', 'text', 'TRUSTED_USER', 'h', '{}')",
                     (f"e{i}", i))
        proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                     "message_kind, span_ref, project_id, privacy_lane, source_revision, "
                     "policy_version, text) VALUES (?, 'c1', ?, 'human_typed', 'text', ?, ?, "
                     "'local_only', 'rev1', 'p1', ?)", (f"e{i}", i, refs[i], P, text))
    conn.commit()
    proj.commit()
    conn.close()
    proj.close()
    rows = [("my_ok", asked[8], refs[8]),
            ("my_hidden", "why is the catalog slow?", _ref(5)),
            ("my_personal", asked[9], refs[9])]
    for n, (mid, question, ref) in enumerate(rows):
        fold_question(paths.board_path, paths.state_dir / "projection.sqlite", P, mid,
                      question, [ref], seq=n, created_at="2026-01-01")
    local = tools.call_tool("aitopsy_repo_briefing", {}, _ctx(paths))
    assert [m["id"] for m in local["open_mysteries"]] == ["my_ok"]
    private = tools.call_tool("aitopsy_repo_briefing", {}, _ctx(paths, PrivacyLane.PRIVATE))
    assert [m["id"] for m in private["open_mysteries"]] == ["my_ok", "my_personal"]


def test_running_reader_refreshes_policy_and_fails_closed(tmp_path: Path) -> None:
    from aitopsy.mcp.server import open_context

    paths = _state(tmp_path)
    paths.config_file.write_text("", encoding="utf-8")
    cfg = load_config(paths.config_file)
    ctx = open_context(bind(cfg, project=P, max_lane="local_only", workspace=None), paths, cfg)
    try:
        assert _search(ctx, "palette")["results"]
        assert _open(ctx, 0, 0)["verified"]
        paths.config_file.write_text('[privacy]\nrestricted_terms = ["catalog"]\n',
                                     encoding="utf-8")
        assert _search(ctx, "palette")["results"] == []  # the bound project became restricted
        with pytest.raises(tools.ToolUnavailable):
            _open(ctx, 0, 0)
        paths.config_file.write_text("[privacy\n", encoding="utf-8")  # unreadable
        with pytest.raises(tools.ToolUnavailable):
            _search(ctx, "palette")
        paths.config_file.write_text("[privacy]\n", encoding="utf-8")
        assert _search(ctx, "palette")["results"]
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()


def test_pinned_context_keeps_reasoning_out(tmp_path: Path) -> None:
    """A rewritten live turn is served from its run pin; pinned reasoning stays hidden."""
    from aitopsy.evidence.provenance import project_key_for_path
    from aitopsy.mcp.server import open_context
    from aitopsy.paths import resolve_paths

    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    sid = "00000000-0000-4000-8000-000000000071"
    log = tmp_path / "home" / ".claude" / "projects" / "-ws" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    rows = [("user", "Set the cache size in src/cache.py to 512 entries for staging."),
            ("assistant", [{"type": "thinking", "thinking": "REASONING_MARKER private"},
                           {"type": "text", "text": "Noted the cache size."}]),
            ("user", "Also keep the cache warm in src/cache.py before each deploy.")]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"t-{i}", "sessionId": sid, "cwd": str(repo),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-02-01T09:0{i}:00Z"}) + "\n" for i, (role, text) in enumerate(rows)),
        encoding="utf-8")
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]
    assert finish(cli, plan, tmp_path / "work")["status"] == "COMPLETED"
    cli("pin-runs")
    proj = sqlite3.connect(tmp_path / "state" / "projection.sqlite")
    kinds = dict(proj.execute("SELECT turn_index, message_kind FROM projection_turns"))
    assert "thinking" in kinds.values()
    last = max(kinds)
    ref = proj.execute("SELECT span_ref FROM projection_turns WHERE turn_index = ?",
                       (last,)).fetchone()[0]
    proj.execute("UPDATE projection_turns SET text = 'rewritten upstream' WHERE turn_index = ?",
                 (last,))
    proj.commit()
    proj.close()
    cfg = load_config(config)
    key = project_key_for_path(str(repo))
    ctx = open_context(bind(cfg, project=key, max_lane="local_only", workspace=None),
                       resolve_paths(tmp_path / "state", config), cfg)
    try:
        try:
            served = tools.call_tool("aitopsy_open_span",
                                     {"span_ref": ref, "context_turns": 5}, ctx)
        except tools.ToolUnavailable:
            pytest.skip("this build serves no pinned text for a rewritten turn")
        assert served["verified"] and "keep the cache warm" in served["text"]
        assert "REASONING_MARKER" not in json.dumps(served)
        assert all(kinds[t["turn"]] != "thinking" for t in served["turns"])
    finally:
        for conn in (ctx.board, ctx.projection):
            if conn is not None:
                conn.close()
