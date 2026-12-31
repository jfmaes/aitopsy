"""Regression cases for incremental placement, local search and SQLite staging."""

from __future__ import annotations

import json
import os
import shlex
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_source_adapters_hosts import _snap
from test_swarm_find_doctor import _run_cli, _seed_export_status, _write_synth_db
from test_swarm_sync_perf import _build_mixed_home, _md_tree, _settle
from test_transcripts_incremental import _claude

from aitopsy import telemetry
from aitopsy import transcripts as tr
from aitopsy.config import config_from_mapping
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.t3_code import T3CodeAdapter
from aitopsy.transcripts_cache import TranscriptCache, cache_file

_MACHINE = "samplebox"
_RUNS = "orchestration_v2_projection_runs"
_ITEMS = "orchestration_v2_projection_turn_items"
_THREADS = "orchestration_v2_projection_threads"


def _export(root: Path, source: str = "claude_code", *, force: bool = False,
            **options: Any) -> dict[str, Any]:
    cfg = config_from_mapping({
        "transcripts": {"workers": 1, "isolated": "hidden", **options},
        "privacy": {"restricted_terms": ["amberstone"]},
        "sources": {"exclude": [str(root / "forbidden")]},
    })
    return tr.export_transcripts(
        cfg, root / "out", roots=[root / "home"], time_zone="UTC", machine=_MACHINE,
        sources=(source,), cache_dir=root / "cache", force=force,
    )


def _only_hidden(root: Path, source: str, **options: Any) -> None:
    result = _export(root, source, **options)
    assert result["complete"] and result["conversations"] == {"open": 0, "hidden": 1}
    assert not _md_tree(root / "out/open")
    assert result["generations"] == _export(root, source, force=True, **options)["generations"]


def test_transient_member_link_failure_cannot_publish_child(tmp_path: Path, monkeypatch) -> None:
    home, ws = tmp_path / "home", tmp_path / "app"
    ws.mkdir()
    parent = _claude(home, ws, "main", [("user", "/private"), ("assistant", "Parent reply")])
    child = _claude(home, ws, "agent-one",
                    [("user", "Child request"), ("assistant", "Child reply")])
    folder = parent.parent / "main/subagents"
    folder.mkdir(parents=True)
    child.rename(folder / child.name)
    real = ClaudeCodeAdapter.member_links

    def fail_child(self, snap, rel):
        if rel.endswith(child.name):
            raise OSError("transient read")
        return real(self, snap, rel)

    with monkeypatch.context() as patch:
        patch.setattr(ClaudeCodeAdapter, "member_links", fail_child)
        assert _export(tmp_path)["open_frozen"]
    healthy = _export(tmp_path)
    assert healthy["complete"] and healthy["conversations"]["hidden"] == 2
    assert not _md_tree(tmp_path / "out/open")
    assert healthy["generations"] == _export(tmp_path, force=True)["generations"]


def test_strict_snapshot_failure_cannot_cache_an_exclusion(tmp_path: Path, monkeypatch) -> None:
    _build_mixed_home(tmp_path, 1)
    real = ClaudeCodeAdapter.freeze_members
    calls = 0

    def fail_first(self, spec, rels):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("strict read")
        return real(self, spec, rels)

    with monkeypatch.context() as patch:
        patch.setattr(ClaudeCodeAdapter, "freeze_members", fail_first)
        assert _export(tmp_path)["open_frozen"] and calls == 2
    healthy = _export(tmp_path)
    assert healthy["complete"] and healthy["conversations"]["open"] == 1
    assert healthy["generations"] == _export(tmp_path, force=True)["generations"]


def test_t3_run_model_overrides_provider_and_invalidates_fingerprint(tmp_path: Path) -> None:
    _, _, db = _build_mixed_home(tmp_path, 1)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"CREATE TABLE {_RUNS}(thread_id, run_id, executed_model, model)")
        conn.execute(f"INSERT INTO {_RUNS} VALUES ('t3-0000','r0','hosted','fallback')")
    _settle(db)
    options = {"local_models": ["private-engine"]}
    assert _export(tmp_path, "t3_code", **options)["conversations"]["open"] == 1
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"UPDATE {_RUNS} SET executed_model = 'private-engine'")
    _settle(db)
    _only_hidden(tmp_path, "t3_code", **options)
    adapter = T3CodeAdapter()
    _, snap, refs = _snap(adapter, db, tmp_path)
    plain = list(adapter.read_chat(snap, refs["t3-0000"]))
    adapter.open_snapshot_cache(snap)
    try:
        assert plain == list(adapter.read_chat(snap, refs["t3-0000"]))
        assert plain[-1]["meta"]["model"] == "private-engine"
    finally:
        adapter.close_snapshot_cache()


@pytest.mark.parametrize("frozen", [False, True])
def test_dynamic_git_remote_after_warm_or_frozen_run(tmp_path: Path, frozen: bool) -> None:
    home, workspaces, _ = _build_mixed_home(tmp_path, 1)
    dot = workspaces[0] / ".git"
    dot.mkdir()
    cfg = dot / "config"
    cfg.write_text('[remote "origin"]\nurl = https://example.invalid/sample.git\n')
    assert _export(tmp_path)["conversations"]["open"] == 1
    assert _export(tmp_path)["fast_path"]
    if frozen:
        broken = next((home / ".claude").rglob("*.jsonl")).with_name("broken.jsonl")
        broken.write_text("{\n")
        assert _export(tmp_path)["open_frozen"]
        broken.unlink()
    cfg.write_text('[remote "origin"]\nurl = https://example.invalid/amberstone.git\n')
    _only_hidden(tmp_path, "claude_code")
    cfg.unlink()
    assert _export(tmp_path)["conversations"]["open"] == 1


@pytest.mark.parametrize("source", ["codex", "t3_code"])
def test_secondary_alias_is_private_and_primary_stays_first(tmp_path: Path, source: str) -> None:
    home, workspaces, db = _build_mixed_home(tmp_path, 1)
    primary, secondary = workspaces[:2]
    (secondary / ".aitopsy-private").touch()
    assert _export(tmp_path, source)["conversations"]["open"] == 1
    if source == "codex":
        path = next((home / ".codex").rglob("*.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["payload"].update(
            workspace_root=str(workspaces[2]), project_root=secondary.as_uri()
        )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        _settle(path)
    else:
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute(f"ALTER TABLE {_THREADS} ADD COLUMN cwd TEXT")
            conn.execute(f"UPDATE {_THREADS} SET cwd = ?", (secondary.as_uri(),))
        _settle(db)
    _only_hidden(tmp_path, source)
    with closing(TranscriptCache(cache_file(tmp_path / "cache", tmp_path / "out", _MACHINE))) as c:
        paths = c.batch(next(iter(c.batch_keys())))[0]["workspaces"]
        assert paths[0] == str(primary) and str(secondary) in paths


def test_brain_directory_rename_to_hidden_id(tmp_path: Path) -> None:
    home, _, _ = _build_mixed_home(tmp_path, 1)
    brain = home / ".gemini/antigravity/brain"
    assert _export(tmp_path, "antigravity", hide=["withdrawn"])["conversations"]["open"] == 1
    (brain / "ag-0000").rename(brain / "withdrawn")
    _only_hidden(tmp_path, "antigravity", hide=["withdrawn"])


def test_same_size_restored_mtime_member_edit(tmp_path: Path) -> None:
    home, _, _ = _build_mixed_home(tmp_path, 1)
    file = next((home / ".claude").rglob("*.jsonl"))
    assert _export(tmp_path)["conversations"]["open"] == 1
    st = file.stat()
    file.write_text(file.read_text().replace("Claude prompt 0", "/private       "))
    os.utime(file, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert file.stat().st_size == st.st_size
    _only_hidden(tmp_path, "claude_code")


@pytest.mark.parametrize("suffix", ["", "-wal"])
def test_sqlite_and_wal_identity_survives_preserved_mtime(tmp_path: Path, suffix) -> None:
    db = tmp_path / "sample.sqlite"
    db.write_bytes(b"fixture")
    target = db.with_name(db.name + suffix)
    target.write_bytes(b"example")
    st = target.stat()
    before = tr._fast_store_sig(str(db), "sqlite")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"changed")
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(target)
    assert tr._fast_store_sig(str(db), "sqlite") != before


def test_v1_cache_upgrades_while_remaining_cold(tmp_path: Path) -> None:
    _build_mixed_home(tmp_path, 1)
    assert _export(tmp_path)["complete"]
    path = cache_file(tmp_path / "cache", tmp_path / "out", _MACHINE)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE chats DROP COLUMN fp")
        conn.execute("UPDATE meta SET value = 'transcripts-cache.v1' WHERE key = 'version'")
    with closing(TranscriptCache(path)) as cache:
        assert not cache.is_warm(cache.meta()["rules_fp"])
        assert [r[1] for r in cache._conn.execute("PRAGMA table_info(chats)")].count("fp") == 1
    result = _export(tmp_path)
    assert result["complete"] and not result["incremental"]["warm"]
    assert _export(tmp_path)["fast_path"]


def test_t3_without_rowid_items_decode_without_fingerprinting_error(tmp_path: Path) -> None:
    _, _, db = _build_mixed_home(tmp_path, 1)
    with closing(sqlite3.connect(db)) as conn, conn:
        ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (_ITEMS,)).fetchone()[0]
        conn.execute(f"ALTER TABLE {_ITEMS} RENAME TO old_items")
        conn.execute(ddl.replace("turn_item_id TEXT", "turn_item_id TEXT PRIMARY KEY")
                     + " WITHOUT ROWID")
        conn.execute(f"INSERT INTO {_ITEMS} SELECT * FROM old_items")
        conn.execute("DROP TABLE old_items")
    _settle(db)
    result = _export(tmp_path, "t3_code")
    assert result["complete"] and result["conversations"]["open"] == 1
    assert result["generations"] == _export(tmp_path, "t3_code", force=True)["generations"]


def _event(cid: str, harness: str, ts: str | None, text: str = "yes") -> dict[str, Any]:
    return {"conv_id": cid, "harness": harness, "ts_utc": ts, "local_day": ts and ts[:10],
            "text": text}


def _query(root: Path, **options: Any) -> dict[str, Any]:
    return telemetry.query_telemetry_events(root / "open", fast_local=True, **options)


def test_confirmations_and_repeated_prompts_stay_in_scope(tmp_path: Path) -> None:
    ts = "2026-03-04T10:00:00Z"
    events = [_event(str(i), f"host{i}", ts) for i in range(5)]
    events.append(_event("5", "wrapper", "2026-03-04T10:01:01Z"))
    db = _write_synth_db(tmp_path, events=events)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE conversations SET project = 'p' || (CAST(conv_id AS INT) % 5)")
    other = _write_synth_db(tmp_path, machine="other", events=[_event("6", "native", ts)])
    with closing(sqlite3.connect(other)) as conn, conn:
        conn.execute("UPDATE conversations SET project = 'p0'")
    result = _query(tmp_path, dedupe=True)
    assert result["returned"] == 7 and result["duplicates_collapsed"] == 0


def test_echo_requires_distinct_harness_and_anchored_time(tmp_path: Path) -> None:
    prompt = "Review the example project changes carefully"
    stamps = ["2026-03-05T22:00:00Z", "2026-03-05T00:01:00Z",
              "2026-03-04T23:59:00Z", "2026-03-04T01:00:00Z"]
    events = [_event(str(i), f"host{i}", t, prompt) for i, t in enumerate(stamps)]
    events += [_event("aa", "native", stamps[0]), _event("ab", "native", stamps[0]),
               _event("ac", "wrapper", "2026-03-05T21:59:00Z")]
    _write_synth_db(tmp_path, events=events)
    result = _query(tmp_path, dedupe=True)
    assert result["duplicates_collapsed"] == 2
    assert [r["conv_id"] for r in result["events"]] == ["0", "aa", "ab", "1", "3"]
    bridge = [_event(str(i), f"host{i}", f"2026-03-01T10:0{i * 4}:00Z", prompt)
              for i in range(3)]
    _write_synth_db(tmp_path, events=bridge)
    assert _query(tmp_path, dedupe=True)["returned"] == 2


def test_refill_after_201_echoes_and_exact_last_page(tmp_path: Path) -> None:
    events = [_event(f"a{i:03}", f"channel{i}", "2026-01-02T00:00:00Z",
                     "Build the small example package again") for i in range(201)]
    events.append(_event("older", "native", "2026-01-01T12:00:00Z", "Second result"))
    _write_synth_db(tmp_path, events=events)
    page = _query(tmp_path, offset=1, limit=1, dedupe=True)
    assert [r["conv_id"] for r in page["events"]] == ["older"]
    assert page["duplicates_collapsed"] == 200 and not page["has_more"]
    assert _query(tmp_path, limit=1, dedupe=True)["has_more"]


@pytest.mark.parametrize("dedupe", [True, False])
def test_has_more_uses_real_hit_beyond_count_cap(tmp_path: Path, dedupe: bool) -> None:
    events = [_event(f"row{i:04}", "native", "2026-03-01T00:00:00Z",
                     f"common search token {i}") for i in range(2005)]
    _write_synth_db(tmp_path, events=events)
    opts = dict(dedupe=dedupe, event_role="user", query="common", offset=2000)
    last = _query(tmp_path, **opts, limit=5)
    assert last["returned"] == 5 and not last["has_more"]
    assert last["total_matches"] == 2000 and not last["total_matches_exact"]
    assert _query(tmp_path, **opts, limit=4)["has_more"]


@pytest.mark.parametrize("column,value", [
    ("model_observed", 2), ("is_error", -1), ("ts_utc", b"bad"),
    ("local_day", b"bad"), ("tool_status", b"bad"), ("delegated", 3),
])
def test_fast_search_and_summary_skip_only_corrupt_machine(tmp_path: Path, column, value) -> None:
    ev = [_event("a", "native", "2026-03-01T00:00:00Z")]
    _write_synth_db(tmp_path, machine="good", events=ev)
    db = _write_synth_db(tmp_path, machine="broken", events=ev)
    table = "conversations" if column == "delegated" else "events"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"UPDATE {table} SET {column} = ?", (value,))
    opts = {"include_delegated": True, "fast_local": True}
    for read in (telemetry.query_telemetry_events, telemetry.summarize_telemetry_root):
        result = read(tmp_path / "open", **opts)
        assert result["partial"] and result["machines_queried"] == ["good"]
        assert result["skipped_machines"][0].startswith("broken:")
        json.dumps(result)


def test_empty_timestamp_sorts_ahead_of_null_across_machines(tmp_path: Path) -> None:
    _write_synth_db(tmp_path, machine="aaa", events=[_event("a", "native", None)])
    _write_synth_db(tmp_path, machine="bbb", events=[_event("b", "native", "")])
    assert [r["ts_utc"] for r in _query(tmp_path)["events"]] == ["", None]


def test_missing_open_lane_filters_warnings_and_quotes_remedies(tmp_path: Path) -> None:
    out, state = tmp_path / "some 'folder' & more", tmp_path / "state"
    for machine in ("chosen", "unrelated"):
        (out / "hidden" / machine).mkdir(parents=True)
        _seed_export_status(state, out, machine, complete=False, open_frozen=True)
    code, stdout, _ = _run_cli("find", "widget", "--out", str(out), "--machine", "chosen",
                               "--json", state_dir=state)
    message = json.loads(stdout)["error"]["message"]
    assert code == 2 and "chosen" in message and "unrelated" not in message
    remedy = "--out " + shlex.quote(str(out))
    assert remedy in message
    config = tmp_path / "config.toml"
    config.write_text("[transcripts]\nout = " + json.dumps(str(out)))
    _, stdout, _ = _run_cli("doctor", "--json", state_dir=state, config=config)
    check = next(c for c in json.loads(stdout)["data"]["checks"] if c["id"] == "mirror.export")
    assert remedy in check["remediation"]


@pytest.mark.parametrize("role", ["user", "tool_result"])
def test_find_startup_skips_adapters_workers_and_policy(tmp_path: Path, role: str) -> None:
    ev = _event("a", "native", "2026-03-01T00:00:00Z")
    _write_synth_db(tmp_path, events=[{**ev, "event_role": role}])
    # Old status summaries predate workspace counts. Finding a message does not
    # require a policy import or a scan of all previously published files.
    state = tmp_path / "state"
    _seed_export_status(state, tmp_path, "devbox", complete=True, open_frozen=False)
    with closing(sqlite3.connect(cache_file(state / "cache", tmp_path, "devbox"))) as conn, conn:
        conn.execute("UPDATE meta SET value=json_remove(value, '$.open_unknown_workspaces') "
                     "WHERE key='export_status'")
    script = """
import io, json, sys
from aitopsy.cli import run
assert run(sys.argv[1:], out=io.StringIO()) == 0
print(json.dumps(sorted(sys.modules)))
"""
    cmd = [sys.executable, "-c", script, "find", "yes", "--role", role, "--out", str(tmp_path),
           "--state-dir", str(tmp_path / "state")]
    modules = set(json.loads(subprocess.check_output(cmd, text=True)))
    assert not modules.intersection({
        "aitopsy.sources", "aitopsy.pipeline", "aitopsy.policy.pii", "aitopsy.transcripts_parallel",
        "aitopsy.commands.run_work", "aitopsy.commands.probe_doctor", "aitopsy.transcripts_mcp",
    })


def test_staging_schema_and_fts_are_part_of_the_write_transaction(tmp_path: Path) -> None:
    db = tmp_path / "staging.sqlite"
    writer = telemetry.StreamingTelemetryWriter(
        db, lane="open", machine=_MACHINE, detail="prose", zone_name="UTC"
    )
    try:
        conn = writer._ensure_open()
        assert conn.in_transaction and conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
        assert conn.execute("PRAGMA application_id").fetchone()[0] == 0
    finally:
        writer.abort()


def test_turn_context_only_secondary_path_is_not_lost(tmp_path: Path) -> None:
    home, workspaces, _ = _build_mixed_home(tmp_path, 1)
    (workspaces[1] / ".aitopsy-private").touch()
    rollout = next((home / ".codex").rglob("*.jsonl"))
    context = {"type": "turn_context", "payload": {"workspace": str(workspaces[1])}}
    with rollout.open("a") as stream:
        stream.write(json.dumps(context) + "\n")
    _settle(rollout)
    _only_hidden(tmp_path, "codex")


def test_tool_path_fact_survives_removal_of_remote_restriction(tmp_path: Path) -> None:
    from test_transcripts import _session

    ws = tmp_path / "workspace"
    git = ws / ".git"
    git.mkdir(parents=True)
    (git / "config").write_text('[remote "origin"]\nurl = https://example.invalid/amberstone.git\n')
    tool = {"type": "tool_use", "id": "tool", "name": "Read",
            "input": {"file_path": str(tmp_path / "forbidden/notes.md")}}
    _settle(_session(tmp_path / "home", "session", ws, [
        ("user", "Check the example"), ("assistant", [tool]), ("assistant", "Reviewed it.")
    ]))
    assert _export(tmp_path)["hidden"] == {"isolated": 1}
    (git / "config").unlink()
    warm = _export(tmp_path)
    assert warm["hidden"] == {"tool_paths": 1} and warm["incremental"]["batches_reused"] == 1
    assert warm["generations"] == _export(tmp_path, force=True)["generations"]


def test_dense_probe_and_selective_fallback_preserve_order(tmp_path: Path, monkeypatch) -> None:
    events = [
        _event(f"row{i:05}", "native", f"2026-03-{1 + i // 100:02d}T00:00:00Z",
               f"common example {i}" + (" scarce" if i == 7 else ""))
        for i in range(2200)
    ]
    db = _write_synth_db(tmp_path, events=events)
    calls = []
    real = telemetry._recent_fts_ids

    def recent(*args, **kwargs):
        rows = real(*args, **kwargs)
        calls.append(len(rows))
        return rows

    monkeypatch.setattr(telemetry, "_recent_fts_ids", recent)
    opts = {"event_role": "user", "query": "common", "limit": 10, "offset": 3, "dedupe": True}
    strict = telemetry.query_telemetry_events(tmp_path / "open", **opts)
    assert _query(tmp_path, **opts)["events"] == strict["events"]
    assert calls and calls[0] > 0
    assert _query(tmp_path, event_role="user", query="scarce")["returned"] == 1
    assert len(calls) == 1
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP INDEX idx_events_role_ts")
    assert _query(tmp_path, **opts)["events"] == strict["events"]
    assert calls[-1] == 0


def test_status_is_atomic_with_sources_and_complete_run(tmp_path: Path, monkeypatch) -> None:
    home, _, _ = _build_mixed_home(tmp_path, 1)
    calls = []
    real = TranscriptCache.record_export_status

    def record(self, result, stores):
        with closing(sqlite3.connect(self.path)) as conn:
            valid, = conn.execute("SELECT value FROM meta WHERE key='valid'").fetchone()
        calls.append((result["complete"], self._conn.in_transaction, valid))
        real(self, result, stores)

    monkeypatch.setattr(TranscriptCache, "record_export_status", record)
    assert _export(tmp_path, "codex")["complete"]
    good = next((home / ".codex").rglob("*.jsonl"))
    bad = good.with_name(good.name.replace("0000.jsonl", "0001.jsonl"))
    bad.write_text("{\n")
    assert _export(tmp_path, "codex")["open_frozen"]
    assert calls == [(True, True, "0"), (False, True, "0")]


@pytest.mark.parametrize("retained", [1, 9])
def test_seed_copy_scan_tracks_retained_event_share(tmp_path: Path, retained: int) -> None:
    from aitopsy.telemetry_incremental import SeededTelemetryWriter

    events = [_event(str(i), "native", "2026-01-02T03:04:05Z") for i in range(10)]
    seed = _write_synth_db(tmp_path, events=events)
    writer = SeededTelemetryWriter(tmp_path / "staging.sqlite", seed_db=seed,
                                  lane="open", machine="devbox", detail="prose", zone_name="UTC")
    statements = []
    try:
        for i in range(retained):
            writer.keep(str(i), f"2026-12/{i}.md", "a" * 64, 1)
        writer.open()
        conn = writer._ensure_open()
        conn.set_trace_callback(statements.append)
        writer._copy_kept(conn)
        assert conn.execute("SELECT COUNT(*) FROM main.events").fetchone()[0] == retained
        copy, = [s for s in statements if s.startswith("INSERT INTO main.events ")]
        assert ("seed.events NOT INDEXED" in copy) == (retained == 9)
    finally:
        writer.abort()


def test_ordered_aliases_participate_in_chat_digest(tmp_path: Path) -> None:
    from test_transcript_workspaces import _chat

    x, y = str(tmp_path / "alpha"), str(tmp_path / "beta")
    primary = str(tmp_path / "app")
    first, a = _chat({"cwd": primary, "workspace_aliases": (x, y)})
    second, b = _chat({"cwd": primary, "workspace_aliases": (y, x)})
    assert tr._workspaces([first]) == [primary, x, y]
    assert tr._workspaces([second]) == [primary, y, x]
    assert a != b


def test_strict_snapshot_allows_known_opaque_diagnostics(tmp_path: Path, monkeypatch) -> None:
    from aitopsy.sources import antigravity

    monkeypatch.setattr(antigravity, "protobuf_available", lambda: True)
    folder = tmp_path / "home/.gemini/antigravity/conversations"
    folder.mkdir(parents=True)
    (folder / "opaque.pb").write_bytes(b"\x08\x01")
    _build_mixed_home(tmp_path, 1)
    result = _export(tmp_path, "antigravity")
    assert result["complete"] and not result["open_frozen"]
    assert result["conversations"]["open"] == 1
