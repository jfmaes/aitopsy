"""Synthetic unit tests for fast local ``find``, echo collapsing, and export diagnostics."""

from __future__ import annotations

import io
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from aitopsy import cli, telemetry
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_cache import StoreEntry, TranscriptCache, cache_file
from aitopsy.transcripts_mcp import TranscriptStore


def _run_cli(*argv: str, state_dir: Path | None = None, config: Path | None = None) -> tuple[int, str, str]:
    cmd: list[str] = []
    if state_dir is not None:
        cmd.extend(["--state-dir", str(state_dir)])
    if config is not None:
        cmd.extend(["--config", str(config)])
    cmd.extend(argv)
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(cmd, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _write_synth_db(
    mirror_root: Path,
    *,
    machine: str = "devbox",
    lane: str = "open",
    events: list[dict[str, Any]],
    harnesses: dict[str, str] | None = None,
) -> Path:
    mdir = mirror_root / lane / machine
    mdir.mkdir(parents=True, exist_ok=True)
    db_path = mdir / telemetry.TELEMETRY_DB_NAME
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(f"PRAGMA application_id = {telemetry.TELEMETRY_APP_ID}")
        conn.execute(f"PRAGMA user_version = {telemetry.TELEMETRY_SCHEMA_VERSION}")
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.executescript(telemetry._SCHEMA_SQL)
        conn.execute(
            "CREATE VIRTUAL TABLE events_fts USING fts5("
            "text, content='events', content_rowid='rowid', tokenize='unicode61')"
        )
        seen_convs: dict[str, str] = {}
        for ev in events:
            cid = str(ev["conv_id"])
            seen_convs.setdefault(cid, str(ev.get("harness") or (harnesses or {}).get(cid, "codex")))
        conn.executemany(
            "INSERT INTO conversations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    cid,
                    f"2026-12/{cid}.md",
                    f"Title {cid}",
                    harn,
                    "demo-app",
                    "/work/demo-app",
                    machine,
                    0,
                    "2026-12-19T00:00:00Z",
                    "2026-12-20T00:00:00Z",
                    "2026-12-19",
                    "2026-12-20",
                    "[]", "[]", "[]", "[]", "[]", "[]",
                    1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                )
                for cid, harn in seen_convs.items()
            ],
        )
        conn.executemany(
            "INSERT INTO events ("
            "conv_id,rel_path,turn_index,ts_utc,local_day,local_ts,event_role,author_kind,"
            "message_kind,model,model_observed,invocation_kind,tool_name,mcp_server,skill_name,"
            "plugin_name,subagent_target,tool_call_id,command,target_path,exit_code,is_error,"
            "tool_status,err_sig,char_len,input_tokens,output_tokens,reasoning_tokens,"
            "cache_read_tokens,text"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    ev["conv_id"],
                    f"2026-12/{ev['conv_id']}.md",
                    int(ev.get("turn_index", 0)),
                    ev.get("ts_utc"),
                    ev.get("local_day"),
                    ev.get("ts_utc"),
                    ev.get("event_role", "user"),
                    ev.get("author_kind", "human_typed"),
                    ev.get("message_kind", "text"),
                    "model-a",
                    1,
                    None, None, None, None, None, None, None, None, None,
                    ev.get("exit_code"),
                    ev.get("is_error"),
                    ev.get("tool_status"),
                    ev.get("err_sig"),
                    len(str(ev.get("text", ""))),
                    None, None, None, None,
                    str(ev.get("text", "")),
                )
                for ev in events
            ],
        )
        gen = "a" * 64
        conn.executemany(
            "INSERT INTO meta VALUES (?,?)",
            [
                ("schema_version", str(telemetry.TELEMETRY_SCHEMA_VERSION)),
                ("lane", lane),
                ("machine", machine),
                ("detail", "prose"),
                ("time_zone", "UTC"),
                ("generation", gen),
                ("fts5", "1"),
            ],
        )
        conn.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
        conn.commit()
    finally:
        conn.close()
    sha = telemetry._sha256_file(db_path)
    (mdir / telemetry.TELEMETRY_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema_version": telemetry.TELEMETRY_SCHEMA_VERSION,
                "lane": lane,
                "machine": machine,
                "detail": "prose",
                "time_zone": "UTC",
                "generation": "a" * 64,
                "markdown_digest": "b" * 64,
                "db_sha256": sha,
                "conversations": len(seen_convs),
                "events": len(events),
                "fts5": True,
            }
        ),
        encoding="utf-8",
    )
    return db_path


def _seed_export_status(
    state_dir: Path,
    mirror_dir: Path,
    machine: str,
    *,
    complete: bool,
    open_frozen: bool,
    unreadable: int = 0,
    pending_codex_gaps: int = 0,
    stale: bool = False,
) -> None:
    cache_dir = state_dir / "cache"
    cpath = cache_file(cache_dir, mirror_dir, machine)
    tc = TranscriptCache(cpath)
    try:
        result = {
            "detail": "prose",
            "time_zone": "UTC",
            "complete": complete,
            "open_frozen": open_frozen,
            "unreadable": unreadable,
            "hidden": {},
            "not_written": {},
            "conversations": {"open": 0 if open_frozen else 1, "hidden": 0},
            "recovered_codex_gaps": 0,
            "pending_codex_gaps": pending_codex_gaps,
            "resolved_history_workspaces": 0,
            "open_unknown_workspaces": {},
        }
        tc.record_export_status(result, [StoreEntry("s1", "codex", "/s1", "sqlite", "whole", None)])
        if stale:
            tc.invalidate()
        else:
            tc._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('valid', ?)",
                ("1" if complete else "0",),
            )
    finally:
        tc.close()


def test_find_fast_local_skips_sha_and_full_typeof_while_mcp_stays_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / "mirror"
    state = tmp_path / "state"
    db_path = _write_synth_db(
        mirror,
        events=[
            {
                "conv_id": "c1",
                "turn_index": 1,
                "ts_utc": "2026-12-20T10:00:00Z",
                "local_day": "2026-12-20",
                "text": "Investigate widget latency regression",
            }
        ],
    )

    sha_calls = 0
    real_sha = telemetry._sha256_file

    def count_sha(path: Path) -> str:
        nonlocal sha_calls
        sha_calls += 1
        return real_sha(path)

    monkeypatch.setattr(telemetry, "_sha256_file", count_sha)

    # Local `aitopsy find` must skip full-DB SHA-256 and still return hits cleanly.
    code, out, err = _run_cli("find", "widget", "--role", "user", "--out", str(mirror), "--json", state_dir=state)
    assert code == 0, err
    assert sha_calls == 0
    data = json.loads(out)["data"]
    assert data["total_matches"] == 1
    assert data["events"][0]["conv_id"] == "c1"

    # Untrusted MCP TranscriptStore must STILL run SHA-256 and reject same-size restored-mtime edits.
    store = TranscriptStore(mirror / "open")
    assert store.query_events(query="widget")["total_matches"] == 1
    assert sha_calls == 1

    st = db_path.stat()
    raw = bytearray(db_path.read_bytes())
    pos = raw.find(b"widget")
    assert pos > 0
    raw[pos : pos + 6] = b"tamper"
    db_path.write_bytes(bytes(raw))
    os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns))
    res_mcp = store.query_events(query="tamper")
    assert res_mcp["partial"] is True and res_mcp["events"] == []


def test_fast_local_still_enforces_header_manifest_trigger_and_row_checks(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    db_path = _write_synth_db(
        mirror,
        events=[
            {
                "conv_id": "c1",
                "turn_index": 1,
                "ts_utc": "2026-12-20T10:00:00Z",
                "local_day": "2026-12-20",
                "text": "hello trigger guard",
            }
        ],
    )
    # Corrupt generation in manifest -> fast_local MUST reject!
    man_path = db_path.parent / telemetry.TELEMETRY_MANIFEST_NAME
    orig_man = man_path.read_text(encoding="utf-8")
    bad_man = json.loads(orig_man)
    bad_man["generation"] = "0" * 64
    man_path.write_text(json.dumps(bad_man), encoding="utf-8")
    r_gen = telemetry.query_telemetry_events(mirror / "open", query="hello", fast_local=True)
    assert r_gen["partial"] is True and r_gen["events"] == []
    man_path.write_text(orig_man, encoding="utf-8")

    # Inject forbidden trigger -> fast_local MUST reject!
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute("CREATE TRIGGER t_bad AFTER INSERT ON meta BEGIN SELECT 1; END")
    r_trig = telemetry.query_telemetry_events(mirror / "open", query="hello", fast_local=True)
    assert r_trig["partial"] is True and r_trig["events"] == []
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute("DROP TRIGGER t_bad")

    # Corrupt integer column on returned row -> per-row _strict_sql_int MUST catch it!
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute("UPDATE events SET turn_index = 'oops' WHERE rowid = 1")
    r_row = telemetry.query_telemetry_events(mirror / "open", query="hello", fast_local=True)
    assert r_row["partial"] is True and r_row["events"] == []


def test_fast_local_capped_count_and_role_ts_index_plan(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    events = [
        {
            "conv_id": f"c{i % 20}",
            "turn_index": i,
            "ts_utc": f"2026-12-20T{(i // 60) % 24:02d}:{i % 60:02d}:00Z",
            "local_day": "2026-12-20",
            "text": f"commonword distinct-{i}",
        }
        for i in range(2150)
    ]
    db_path = _write_synth_db(mirror, events=events)

    with closing(sqlite3.connect(str(db_path))) as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT e.rowid FROM events e "
            "JOIN conversations c ON c.conv_id = e.conv_id "
            "WHERE c.delegated = 0 AND e.event_role = 'user' "
            "ORDER BY e.ts_utc DESC, e.conv_id ASC, e.turn_index DESC LIMIT 50"
        ).fetchall()
    plan_text = " ".join(str(r[3]) for r in plan)
    assert "idx_events_role_ts" in plan_text
    assert "TEMP B-TREE" not in plan_text

    code, out, err = _run_cli(
        "find", "commonword", "--role", "user", "--no-dedupe", "--limit", "5",
        "--out", str(mirror), "--json", state_dir=tmp_path / "state",
    )
    assert code == 0, err
    data = json.loads(out)["data"]
    assert data["total_matches"] == 2000
    assert data["total_matches_exact"] is False
    assert data["has_more"] is True
    assert len(data["events"]) == 5

    code_h, hout, _ = _run_cli(
        "find", "commonword", "--role", "user", "--no-dedupe", "--limit", "5",
        "--out", str(mirror), state_dir=tmp_path / "state",
    )
    assert code_h == 0 and "2,000+ matching event(s)" in hout


def test_cross_harness_echo_collapsing_and_no_dedupe_flag(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    state = tmp_path / "state"
    long_prefix = "common " + ("x" * 820)
    events = [
        # Duplicate wrapper echo across codex + t3_code (whitespace + case variance)
        {"conv_id": "c-t3-1", "harness": "t3_code", "turn_index": 0, "ts_utc": "2026-12-20T12:00:05Z", "local_day": "2026-12-20", "text": "Fix the widget retry bug"},
        {"conv_id": "c-cx-1", "harness": "codex", "turn_index": 0, "ts_utc": "2026-12-20T12:00:01Z", "local_day": "2026-12-20", "text": "  fix the  widget\nretry bug "},
        {"conv_id": "c-cl-1", "harness": "claude_code", "turn_index": 0, "ts_utc": "2026-12-20T12:00:02Z", "local_day": "2026-12-20", "text": "Fix the widget retry bug"},
        # Cross-midnight echo within 300s MUST collapse
        {"conv_id": "c-mid-1", "harness": "t3_code", "turn_index": 0, "ts_utc": "2026-12-20T00:00:10Z", "local_day": "2026-12-20", "text": "Widget midnight prompt"},
        {"conv_id": "c-mid-2", "harness": "codex", "turn_index": 0, "ts_utc": "2026-12-19T23:59:50Z", "local_day": "2026-12-19", "text": "Widget midnight prompt"},
        # Different day (>300s apart) MUST NOT collapse
        {"conv_id": "c-day-1", "harness": "codex", "turn_index": 0, "ts_utc": "2026-12-18T10:00:00Z", "local_day": "2026-12-18", "text": "Fix the widget retry bug"},
        # Long texts sharing >800-char prefix with different endings MUST NOT collapse
        {"conv_id": "c-long-1", "harness": "codex", "turn_index": 0, "ts_utc": "2026-12-20T11:00:00Z", "local_day": "2026-12-20", "text": long_prefix + " widget alpha"},
        {"conv_id": "c-long-2", "harness": "t3_code", "turn_index": 0, "ts_utc": "2026-12-20T11:00:01Z", "local_day": "2026-12-20", "text": long_prefix + " widget beta"},
        # Empty text MUST NOT collapse
        {"conv_id": "c-err-1", "harness": "codex", "turn_index": 1, "event_role": "tool_result", "is_error": 1, "ts_utc": "2026-12-20T09:00:00Z", "local_day": "2026-12-20", "text": "widget failed"},
        {"conv_id": "c-err-2", "harness": "t3_code", "turn_index": 1, "event_role": "tool_result", "is_error": 1, "ts_utc": "2026-12-20T09:00:01Z", "local_day": "2026-12-20", "text": "widget failed"},
    ]
    _write_synth_db(mirror, events=events)

    # Default find collapses user echoes across wrapper harnesses
    code, out, err = _run_cli("find", "widget", "--role", "user", "--out", str(mirror), "--json", state_dir=state)
    assert code == 0, err
    data = json.loads(out)["data"]
    assert data["deduped"] is True
    assert data["duplicates_collapsed"] == 3
    assert data["returned"] == 5  # retry(x3), midnight(x2), long-beta, long-alpha, day-18
    retry_hit = data["events"][0]
    assert retry_hit["echo_count"] == 3
    assert retry_hit["echo_harnesses"] == ["claude_code", "codex", "t3_code"]
    mid_hit = next(e for e in data["events"] if "midnight" in e["text"].lower())
    assert mid_hit["echo_count"] == 2
    assert mid_hit["echo_harnesses"] == ["codex", "t3_code"]

    # Human output shows duplicate count tag
    code_h, hout, _ = _run_cli("find", "widget", "--role", "user", "--out", str(mirror), state_dir=state)
    assert code_h == 0
    assert "(+2 duplicates: claude_code, codex, t3_code)" in hout
    assert "3 duplicate echo(es) collapsed" in hout

    # Tool results NEVER collapse even with identical text
    code_e, out_e, _ = _run_cli("find", "widget", "--errors", "--out", str(mirror), "--json", state_dir=state)
    assert code_e == 0
    assert len(json.loads(out_e)["data"]["events"]) == 2

    # --no-dedupe returns every raw user row
    code_nd, out_nd, _ = _run_cli(
        "find", "widget", "--role", "user", "--no-dedupe", "--out", str(mirror), "--json", state_dir=state
    )
    assert code_nd == 0
    nd = json.loads(out_nd)["data"]
    assert nd["returned"] == 8
    assert "deduped" not in nd
    assert all("echo_count" not in e for e in nd["events"])

    # --no-dedupe rejected with --files / --summary / --days
    for flag in ("--files", "--summary", "--days"):
        bad_code, _, _ = _run_cli("find", flag, "--no-dedupe", "--out", str(mirror), "--json", state_dir=state)
        assert bad_code == 2

    # Schema & docs parity for --no-dedupe
    repo_root = Path(__file__).resolve().parents[2]
    cli_schema = (repo_root / "schemas" / "v1" / "cli.json").read_text(encoding="utf-8")
    cli_docs = (repo_root / "docs" / "cli-and-config.md").read_text(encoding="utf-8")
    assert "--no-dedupe" in cli_schema
    assert "--no-dedupe" in cli_docs


def test_open_frozen_and_stale_warnings_in_find_audit_mirror_and_doctor(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    state = tmp_path / "state"
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[transcripts]\nout = "{mirror.as_posix()}"\n', encoding="utf-8")

    # 1. Missing open/ mirror with first run frozen -> actionable UsageError (not silent/generic)
    mirror.mkdir()
    (mirror / ".transcripts.devbox.lock").write_text("", encoding="utf-8")
    _seed_export_status(
        state, mirror, "devbox", complete=False, open_frozen=True, unreadable=3, pending_codex_gaps=2
    )
    code_miss, out_miss, _ = _run_cli(
        "find", "widget", "--out", str(mirror), "--json", state_dir=state, config=cfg
    )
    assert code_miss == 2
    msg = json.loads(out_miss)["error"]["message"]
    assert "OPEN FROZEN" in msg and "3 unreadable" in msg and "2 interrupted Codex" in msg
    assert f"aitopsy transcripts --out {mirror} --explain --json" in msg

    # 2. doctor reports mirror.export warn with exact remediation
    code_doc, out_doc, _ = _run_cli("doctor", "--json", state_dir=state, config=cfg)
    assert code_doc == 0
    checks = {c["id"]: c for c in json.loads(out_doc)["data"]["checks"]}
    assert checks["mirror.export"]["status"] == "warn"
    assert "OPEN FROZEN" in checks["mirror.export"]["message"]
    assert "--explain --json" in checks["mirror.export"]["remediation"]

    # 3. Existing open/ mirror with open_frozen=True -> find & audit-mirror emit warnings
    _write_synth_db(
        mirror,
        events=[
            {
                "conv_id": "c1",
                "turn_index": 0,
                "ts_utc": "2026-12-20T10:00:00Z",
                "local_day": "2026-12-20",
                "text": "Earlier open event",
            }
        ],
    )
    code_f, out_f, _ = _run_cli("find", "nonexistentterm", "--out", str(mirror), "--json", state_dir=state, config=cfg)
    assert code_f == 0
    fdata = json.loads(out_f)["data"]
    assert fdata["total_matches"] == 0
    assert any("OPEN FROZEN" in w and "--explain --json" in w for w in fdata["warnings"])

    code_fh, fhout, _ = _run_cli("find", "nonexistentterm", "--out", str(mirror), state_dir=state, config=cfg)
    assert code_fh == 0 and "OPEN FROZEN" in fhout and "--explain --json" in fhout

    code_a, out_a, _ = _run_cli("audit-mirror", "--out", str(mirror), "--json", state_dir=state, config=cfg)
    assert code_a == 0
    assert any("OPEN FROZEN" in w for w in json.loads(out_a)["data"]["warnings"])

    code_ah, ahout, _ = _run_cli("audit-mirror", "--out", str(mirror), state_dir=state, config=cfg)
    assert code_ah == 0 and "OPEN FROZEN" in ahout

    # 4. Stale export warns with status command
    _seed_export_status(state, mirror, "devbox", complete=True, open_frozen=False, stale=True)
    code_st, out_st, _ = _run_cli("find", "Earlier", "--out", str(mirror), "--json", state_dir=state, config=cfg)
    assert code_st == 0
    assert any("STALE EXPORT" in w and "aitopsy status" in w for w in json.loads(out_st)["data"]["warnings"])

    # 5. Healthy complete export -> doctor pass, find & audit-mirror omit warnings
    _seed_export_status(state, mirror, "devbox", complete=True, open_frozen=False, stale=False)
    code_ok, out_ok, _ = _run_cli("doctor", "--json", state_dir=state, config=cfg)
    assert code_ok == 0
    checks_ok = {c["id"]: c for c in json.loads(out_ok)["data"]["checks"]}
    assert checks_ok["mirror.export"]["status"] == "pass"

    code_fok, out_fok, _ = _run_cli("find", "Earlier", "--out", str(mirror), "--json", state_dir=state, config=cfg)
    assert code_fok == 0 and "warnings" not in json.loads(out_fok)["data"]
