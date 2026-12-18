"""Golden: scheduled/hook incremental deltas through the real CLI (pull workers)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd

# The golden worker quotes the user turns, so they carry the details its claims restate
# (path, settings): a citation must support the values in the claim it backs.
DIALOG_A = [
    ("user", "Please fix the loader in src/demo/config.py, load_config moved out of "
             "demo.settings and imports break"),
    ("assistant", "I updated the imports in src/demo/config.py so load_config resolves again."),
]
DIALOG_B = [
    ("user", "Deploy fails with 401 when I run make deploy; the GH_TOKEN and DATABASE_URL "
             "settings look wrong"),
    ("assistant", "The 401 comes from the GH_TOKEN and DATABASE_URL settings; export both."),
]
APPEND = ("user", "Always run `uv run pytest -q --maxfail=1` before saying the loader is fixed")


def _board(cli: gd.Cli) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{cli.state_dir / 'blackboard.sqlite'}?mode=ro", uri=True)


def _count(cli: gd.Cli, sql: str, *args: Any) -> int:
    conn = _board(cli)
    try:
        return int(conn.execute(sql, args).fetchone()[0])
    finally:
        conn.close()


def _incremental(cli: gd.Cli, *extra: str) -> dict[str, Any]:
    """``run --incremental`` until it leaves AWAITING_WORKERS (pull workers drain between)."""
    for _ in range(5):
        out = cli("run", "--incremental", *extra)
        if out["status"] != "AWAITING_WORKERS":
            return out
        gd.drain_queue(cli, worker="delta-worker")
    raise AssertionError("incremental run never completed")


def _append(path: Path, session: str, text: str, n: int) -> None:
    row = {"type": "user", "uuid": f"{session[:8]}-x{n}", "sessionId": session,
           "timestamp": f"2026-01-02T11:{n:02d}:00Z", "cwd": "/work/demo",
           "message": {"role": "user", "content": text}}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _baseline(tmp_path: Path) -> tuple[gd.Cli, Path, Path, dict[str, Any]]:
    home = tmp_path / "home"
    path_a = fr.claude_session(home, "sess-aaaa1111", DIALOG_A)
    path_b = fr.claude_session(home, "sess-bbbb2222", DIALOG_B)
    cli = gd.pull_cli(tmp_path)
    _plan, run = gd.mode_a(cli, home)
    assert run["status"] == "COMPLETED"
    boot = cli("run", "--incremental")
    assert boot["status"] == "COMPLETED" and boot["bootstrap"] is True
    assert boot["frozen_chats"] == 0 and boot["proven_unchanged"] == 2
    assert boot["cursor_committed"] is True
    return cli, path_a, path_b, run


def test_no_changes_is_a_true_noop(tmp_path: Path) -> None:
    cli, _a, _b, _run = _baseline(tmp_path)
    before = {t: _count(cli, f"SELECT COUNT(*) FROM {t}")
              for t in ("runs", "chat_ledger", "sink_outbox", "run_store_deltas")}
    gens = _count(cli, "SELECT SUM(cursor_generation) FROM source_stores")
    for argv in (("run", "--incremental"), ("hook", "session-end"), ("run", "--resume")):
        out = cli(*argv)
        assert out["status"] == "NO_CHANGES" and out["run_id"] is None, argv
    after = {t: _count(cli, f"SELECT COUNT(*) FROM {t}") for t in before}
    assert after == before
    assert _count(cli, "SELECT SUM(cursor_generation) FROM source_stores") == gens


def test_t3_incremental_keeps_verified_sibling_and_reports_quarantine(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = fr.t3_statev2(home, "seed", "seed-provider", [
        ("user", "Please explain how to change the display colour in this workspace."),
        ("assistant", "Select the palette from the display preferences panel."),
    ])
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE projection_projects (project_id TEXT, workspace_root TEXT)")
        db.execute("INSERT INTO projection_projects VALUES ('p', '/work/demo')")
        db.commit()
    finally:
        db.close()
    cli = gd.pull_cli(tmp_path)
    gd.mode_a(cli, home)
    assert _incremental(cli)["cursor_committed"]
    db = sqlite3.connect(path)
    try:
        for thread, turns in (("fix", [*DIALOG_A, APPEND]), ("deploy", DIALOG_B)):
            db.execute("INSERT INTO orchestration_v2_projection_threads VALUES "
                       "(?, 'p', 'New work', '2026-01-04', NULL)", (thread,))
            for idx, (role, text) in enumerate(turns):
                fr.t3_insert(db, thread, f"{thread}-{idx}", role, text,
                             f"2026-01-04T10:0{idx}:00Z")
        db.commit()
    finally:
        db.close()
    start = cli("run", "--incremental")
    assert start["status"] == "AWAITING_WORKERS" and start["added"] == 2
    run = start["run_id"]
    for attempt in range(3):
        lease = cli("work", "claim", "--worker", "fixture", "--run", run)["lease"]
        assert lease is not None
        response = gd.submission_for(lease)
        if attempt:
            (unit,) = lease["payload"]["units"]
            assert unit["retry_checks"] == ["C2_tail_receipt"]
        for disp in response["dispositions"]:
            if any("GH_TOKEN" in c["claim"] for c in disp.get("candidates", [])):
                disp["tail_receipt"]["first_words"] = "wrong"
        result = cli("work", "submit", lease["lease_id"], cli.write_json("reply.json", response),
                     expect=4 if attempt else 0)
        if not attempt:
            assert result["partial"] and result["candidates"] >= 1
    done = cli("run", "--incremental")
    assert done["run_id"] == run and done["status"] == "COMPLETED"
    assert done["cursor_committed"] and done["quality_warnings"] == ["Map_quarantined"]
    assert done["accounting"]["UNACCOUNTED"] == 0
    review = cli("review-loss", "--quarantine", "--run", run)["run"]
    assert review["t3_segments"] == review["segments"] == 1
    assert review["checks"] == {"C2_tail_receipt": 1}
    assert cli("verify", "--level", "all", "--run", run)["ok"]
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"


def test_append_waits_for_workers_resumes_and_keeps_history(tmp_path: Path) -> None:
    cli, path_a, _b, full = _baseline(tmp_path)
    _append(path_a, "sess-aaaa1111", APPEND[1], 1)
    first = cli("run", "--incremental")
    assert first["status"] == "AWAITING_WORKERS" and first["changed"] == 1
    assert first["frozen_chats"] == 1 and first["cursor_committed"] is False
    staged = _count(cli, "SELECT COUNT(*) FROM run_store_deltas WHERE phase = 'STAGED'")
    assert staged == 1
    gd.drain_queue(cli, worker="delta-worker")
    done = _incremental(cli)
    assert done["status"] == "COMPLETED" and done["run_id"] == first["run_id"]
    assert done["resumed"] is True and done["cursor_committed"] is True
    assert done["accounting"]["chats_total"] == 1
    assert cli("verify", "--level", "all", "--run", full["run_id"])["ok"] is True
    assert cli("verify", "--level", "all", "--run", done["run_id"])["ok"] is True
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"


def _rewrite(path: Path, transform: Any) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in transform(rows)), encoding="utf-8")


def test_edit_shrink_metadata_and_removal(tmp_path: Path) -> None:
    cli, path_a, path_b, full = _baseline(tmp_path)

    def edit(rows: list[dict]) -> list[dict]:
        rows[0]["message"]["content"] = DIALOG_A[0][1].replace("loader", "config loader")
        return rows

    _rewrite(path_a, edit)
    edited = _incremental(cli)
    assert edited["changed"] == 1 and edited["status"] == "COMPLETED"
    # the full run's evidence was pinned: its spans still verify after the edit
    hist = cli("verify", "--level", "all", "--run", full["run_id"])
    assert hist["ok"] is True, hist["violations"]
    pins = _count(cli, "SELECT COUNT(*) FROM run_evidence_pins WHERE run_id = ?", full["run_id"])
    assert pins == 2
    _rewrite(path_a, lambda rows: rows[:1])  # shrink
    shrunk = _incremental(cli)
    assert shrunk["changed"] == 1 and shrunk["status"] == "COMPLETED"

    def relabel(rows: list[dict]) -> list[dict]:  # metadata only: text is byte-identical
        rows[1]["uuid"] = "relabelled-uuid"
        return rows

    _rewrite(path_b, relabel)
    meta = _incremental(cli)
    assert meta["changed"] == 1 and meta["frozen_chats"] == 1
    path_b.unlink()
    gone = cli("run", "--incremental")
    assert gone["status"] == "COMPLETED" and gone["removed"] == 1
    assert gone["frozen_chats"] == 0 and gone["accounting"]["chats_total"] == 0
    assert _count(cli, "SELECT COUNT(*) FROM source_chat_members") == 1
    assert cli("verify", "--level", "all", "--run", gone["run_id"])["ok"] is True
    assert cli("verify", "--level", "all", "--run", full["run_id"])["ok"] is True


def test_linked_wrapper_alias_joins_the_delta_closure(tmp_path: Path) -> None:
    home = tmp_path / "home"
    rollout = fr.codex_rollout(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    fr.t3_statev2(home, "t3-wrap", fr.SESSION_CODEX, fr.CODEX_DIALOG)
    fr.claude_session(home, "sess-cccc3333", DIALOG_B)
    cli = gd.pull_cli(tmp_path)
    _plan, full = gd.mode_a(cli, home)
    assert full["status"] == "COMPLETED"
    assert _incremental(cli)["bootstrap"] is True
    rows = [json.loads(line) for line in rollout.read_text(encoding="utf-8").splitlines()]
    rows.append({"timestamp": "2026-01-03T10:00:00Z", "type": "response_item",
                 "payload": {"type": "message", "role": "user",
                             "content": [{"type": "input_text",
                                          "text": "added retry_with_backoff to fetch.py"}]}})
    rollout.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = _incremental(cli)
    assert out["status"] == "COMPLETED" and out["changed"] == 1
    conn = _board(cli)
    try:
        frozen = conn.execute(
            "SELECT v.store_id, c.state FROM chat_ledger c JOIN conversations v "
            "ON v.conv_id = c.conv_id WHERE c.run_id = ?", (out["run_id"],)).fetchall()
    finally:
        conn.close()
    assert frozen and not any(s.startswith("claude_code") for s, _ in frozen)
    assert out["accounting"]["chats_total"] >= 1 and out["accounting"]["dangling_lineage"] == []
    assert cli("verify", "--level", "all", "--run", out["run_id"])["ok"] is True


def test_store_and_harness_selectors(tmp_path: Path) -> None:
    cli, path_a, _b, _full = _baseline(tmp_path)
    store = cli("hook", "session-end", "--harness", "claude_code")
    assert store["status"] == "NO_CHANGES" and store["hook"] == "session-end"
    code, payload = cli.raw("run", "--incremental", "--store", "claude_code:unknown")
    assert code == 2 and payload["error"]["code"] == "usage_error"
    code, payload = cli.raw("hook", "session-end", "--harness", "no-such-harness")
    assert code == 2
    _append(path_a, "sess-aaaa1111", APPEND[1], 2)
    conn = _board(cli)
    try:
        store_id = conn.execute("SELECT store_id FROM source_stores WHERE adapter_id = "
                                "'claude_code'").fetchone()[0]
    finally:
        conn.close()
    out = cli("run", "--incremental", "--store", store_id)
    assert out["status"] == "AWAITING_WORKERS" and out["stores"] == 1
