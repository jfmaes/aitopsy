"""Golden multi-source ingest: Claude Code + Codex + T3 wrapper + live WAL + ChatGPT branches."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import fixture_recipes as fr
import golden_driver as gd

from aitopsy.commands._common import update_config

PRE_COMMITTED = 12


def _ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def test_unassigned_archive_citations_remain_private_live_and_frozen(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    cli = gd.pull_cli(tmp_path)
    cli("import-export", str(fr.chatgpt_export_zip(tmp_path / "downloads" / "chatgpt.zip")))
    run = cli("plan-run", "--root", str(home))["plan_id"]
    proj = _ro(cli.state_dir / "projection.sqlite")
    try:
        ref, key = proj.execute(
            "SELECT span_ref, project_id FROM projection_turns "
            "WHERE message_kind='text' AND author_kind='assistant' LIMIT 1"
        ).fetchone()
    finally:
        proj.close()
    assert key.startswith("__unknown__:")
    for opts in ([], ["--run", run]):
        base = ["show", ref, "--project", key, *opts]
        shown = cli(*base, "--lane", "private")
        assert shown["verified"] and shown["privacy_lane"] == "private"
        for lane in ("local_only", "cloud"):
            code, refusal = cli.raw(*base, "--lane", lane)
            assert code == 6 and shown["text"] not in json.dumps(refusal)
    assert cli.raw("show", ref, "--lane", "local_only")[0] == 6


def test_multi_source_live_wal_lineage_collapse_and_branching_export(tmp_path: Path) -> None:
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.codex_rollout(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    t3_db = fr.t3_statev2(home, "t3-wrap", fr.SESSION_CODEX, fr.CODEX_DIALOG)
    export = fr.chatgpt_export_zip(tmp_path / "downloads" / "chatgpt-export.zip")
    cli = gd.Cli(tmp_path / "state", tmp_path / "config.toml")
    update_config(cli.config, gd.LOCAL_PULL)
    staged = cli("import-export", str(export))
    assert staged["adapter_id"] == "chatgpt_export" and staged["members"] == 2

    # Committed rows that so far live only in the -wal file, then a writer racing plan-run.
    writer = fr.WalWriter(t3_db, "t3-live", rows=80)
    for n in range(PRE_COMMITTED):
        writer.write_one(n)
    wal = t3_db.with_name(t3_db.name + "-wal")
    assert wal.stat().st_size > 0
    writer.start()
    try:
        plan = cli("plan-run", "--root", str(home))
    finally:
        writer.close()
    assert writer.error is None, writer.error
    written = list(writer.committed)
    assert len(written) > PRE_COMMITTED

    stores = {s["adapter_id"] for s in plan["ingest"]["stores"] if s["status"] == "READY"}
    assert {"claude_code", "codex", "t3_code", "chatgpt_export"} <= stores
    assert not plan["ingest"]["unparseable"] and not plan["ingest"]["issues"]
    acct = plan["accounting"]
    # claude + (codex <- T3 wrapper, collapsed via adapter.links()) + T3 live + 2 ChatGPT
    assert acct["chats_total"] == 5 and plan["ingest"]["collapsed_links"] >= 1
    assert "EXCLUDED_DUPLICATE_LINEAGE" not in acct["chat_states"]

    state = cli.state_dir
    board, proj = _ro(state / "blackboard.sqlite"), _ro(state / "projection.sqlite")
    try:
        convs = {r["conv_id"]: dict(r) for r in board.execute(
            "SELECT c.conv_id, c.native_id, c.metadata_json, s.adapter_id FROM conversations c "
            "JOIN source_stores s ON s.store_id = c.store_id")}
        ledger = {r["conv_id"]: dict(r) for r in board.execute(
            "SELECT conv_id, state, lineage_of FROM chat_ledger WHERE run_id = ?",
            (plan["run_id"],))}
        assert not any(v["native_id"] == "t3-wrap" for v in convs.values())
        codex = next(c for c, v in convs.items() if v["adapter_id"] == "codex")
        sources = json.loads(convs[codex]["metadata_json"])["source_conv_ids"]
        wrap = next(c for c in sources if c != codex)
        assert wrap not in ledger and ledger[codex]["state"] == "PENDING"
        edges = board.execute("SELECT src_id, dst_id, kind FROM edges").fetchall()
        assert (wrap, codex, "wrapper") in [tuple(e) for e in edges]
        # One canonical conversation carries the shared provider session's text, not two.
        holders = {r[0] for r in proj.execute(
            "SELECT DISTINCT conv_id FROM projection_turns WHERE text LIKE '%retry_with_backoff%'")}
        assert holders == {codex}

        branches = sorted(v["native_id"] for v in convs.values()
                          if v["adapter_id"] == "chatgpt_export")
        assert branches == ["gpt-conv-1", "gpt-conv-1~n4a"]

        live = next(c for c, v in convs.items() if v["native_id"] == "t3-live")
        captured = [r[0] for r in proj.execute(
            "SELECT text FROM projection_turns WHERE conv_id = ? ORDER BY turn_index", (live,))]
    finally:
        board.close()
        proj.close()
    assert captured == written[: len(captured)]  # a clean, ordered committed prefix
    assert len(captured) >= PRE_COMMITTED  # every row committed before the snapshot survived

    src = sqlite3.connect(t3_db)
    try:
        assert src.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        n = src.execute("SELECT COUNT(*) FROM orchestration_v2_projection_messages "
                        "WHERE thread_id = 't3-live'").fetchone()[0]
        assert n == len(written)  # the live source was never corrupted or truncated
    finally:
        src.close()

    gd.drain_queue(cli)
    run = gd.finish_run(cli, plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    verify = cli("verify", "--level", "all")
    final = verify["accounting"]
    assert verify["ok"] and final["UNACCOUNTED"] == 0
    assert final["segments_total"] == sum(final["segment_states"].values())
    assert final["chats_total"] == sum(final["chat_states"].values()) == 5
    assert not any(s in ("PENDING", "RETRY_PENDING", "LEASED") for s in final["segment_states"])
