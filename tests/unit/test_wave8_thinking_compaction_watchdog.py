"""Wave 8 unit tests: thinking, stores, map compaction, 3-tier guard & watchdog."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from aitopsy.board import connect, ledger, migrate
from aitopsy.board.connection import utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.discovery import override_roots
from aitopsy.domain.evidence import AuthorKind, MessageKind, SpanRef
from aitopsy.errors import VerificationError
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import watchdog as wd
from aitopsy.pipeline.anchors import locate_quote_in_turn
from aitopsy.pipeline.compile import _upsert_artifact
from aitopsy.pipeline.gist_rollup import rollup_project_memory_maps
from aitopsy.pipeline.ingest import ingest, open_run_projection
from aitopsy.pipeline.map_view import map_char_len, render_map_turns, top_terms_filtered
from aitopsy.pipeline.pack_builder import challenge_for, first_words
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import validate_submission
from aitopsy.pipeline.verify import verify_invariants
from aitopsy.pipeline.verify_quality import check_i14, check_i15, check_i16
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter
from aitopsy.sources.claude_code import ClaudeCodeAdapter


def _pb_str(field_no: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return bytes([(field_no << 3) | 2, len(raw)]) + raw


def _seed_board(
    conn: sqlite3.Connection, proj: sqlite3.Connection, now: str, count: int,
    *, state: str = "PENDING", msg_kind: str = "text", project_key: str = "proj-demo-12345678",
) -> list[str]:
    ledger.create_run(conn, "r1")
    conn.execute(
        "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
        "schema_version, fingerprint, included, discovered_at, metadata_json) "
        "VALUES ('st1', 'claude_code', '/tmp/s', 'jsonl', 'READY', "
        "'1', 'fp', 1, ?, '{}')", (now,),
    )
    conn.execute(
        "INSERT INTO snapshots VALUES ('sn1', 'st1', 'file_copy', '/tmp/snap', 'dg', 10, 1, "
        "'{}', ?)", (now,),
    )
    txt = "Keep database migrations idempotent across every deployment."
    cids: list[str] = []
    for i in range(count):
        cid = f"c-{i:03d}"
        cids.append(cid)
        h = ("claude_code", "codex", "antigravity")[i % 3]
        ref = str(SpanRef.from_text(cid, 0, 0, txt, 0, len(txt)))
        conn.execute(
            "INSERT INTO conversations (conv_id, store_id, snapshot_id, native_id, turn_count, "
            "privacy_lane, project_key, harness) VALUES (?, 'st1', 'sn1', ?, 1, 'local_only', "
            "?, ?)", (cid, cid, project_key, h),
        )
        conn.execute(
            "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, "
            "updated_at) VALUES ('r1', ?, 'PENDING', 1, 1, ?)", (cid, now),
        )
        conn.execute(
            "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, "
            "state, pack_id, updated_at, pinned_lane, pinned_project, source_rev) "
            "VALUES ('r1', ?, 0, 0, 1, ?, ?, ?, 'local_only', ?, 'sn1')",
            (cid, state, f"pk_{i:03d}", now, project_key),
        )
        conn.execute(
            "INSERT INTO work_packs (pack_id, run_id, kind, units_json, priority, est_tokens, "
            "state, created_at, updated_at) VALUES (?, 'r1', 'map', ?, ?, 100, 'PENDING', ?, ?)",
            (f"pk_{i:03d}", json.dumps([[cid, 0]]), float(100 - i), now, now),
        )
        conn.execute(
            "INSERT INTO events VALUES (?, ?, 0, 'human_typed', ?, 'TRUSTED_USER', ?, ?, "
            "'oh', ?, '{}')", (f"ev-{i}", cid, msg_kind, now, text_digest(txt), len(txt)),
        )
        proj.execute(
            "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
            "message_kind, span_ref, project_id, privacy_lane, source_revision, policy_version, "
            "text) VALUES (?, ?, 0, 'human_typed', ?, ?, ?, 'local_only', 'sn1', 'p1', ?)",
            (f"ev-{i}", cid, msg_kind, ref, project_key, txt),
        )
    conn.commit()
    proj.commit()
    return cids


def test_antigravity_transcript_full_hydration_and_db_supersession(tmp_path: Path) -> None:
    home, repo = tmp_path / "home", tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    cid = "11111111-2222-4333-8444-555555555555"
    brain = home / ".t3" / "userdata" / "providers" / "antigravity" / "acct" / "brain" / cid
    logs = brain / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    short_rows = [
        {"step_index": 0, "type": "USER_INPUT",
         "text": f"Command Working Directory: {repo}\n\nInvestigate why cache misses spiked."},
        {"step_index": 1, "type": "PLANNER_RESPONSE",
         "truncated_fields": ["thinking", "content"],
         "thinking": "Truncated thought...", "content": "Short summary..."},
        {"step_index": 2, "type": "GENERIC", "truncated_fields": ["text"],
         "text": "giant output..."},
    ]
    full_rows = [
        short_rows[0],
        {"step_index": 1, "type": "PLANNER_RESPONSE",
         "thinking": "Notice the LRU eviction TTL expired after five minutes in config/cache.py.",
         "content": (
             "LRU cache TTL in config/cache.py expired every five minutes; bumping to 3600s."
         )},
        {"step_index": 2, "type": "GENERIC", "text": "X" * 50000},
    ]
    (logs / "transcript.jsonl").write_text("".join(json.dumps(r) + "\n" for r in short_rows))
    (logs / "transcript_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in full_rows))
    (brain / ".system_generated" / "noise.txt").write_text("should be skipped", encoding="utf-8")

    conv_db = home / ".gemini" / "antigravity" / "conversations" / f"{cid}.db"
    conv_db.parent.mkdir(parents=True)
    with sqlite3.connect(conv_db) as db:
        db.execute(
            "CREATE TABLE trajectory_meta "
            "(trajectory_id TEXT, cascade_id TEXT, trajectory_type TEXT, source TEXT)"
        )
        db.execute(
            "CREATE TABLE steps "
            "(idx INT, step_type INT, status TEXT, metadata BLOB, step_payload BLOB)"
        )
        db.execute("INSERT INTO trajectory_meta VALUES (?, ?, 'cascade', 'cli')", (cid, cid))
        db.execute(
            "INSERT INTO steps VALUES (0, 14, 'done', X'', ?)",
            (_pb_str(1, "Investigate cache misses please"),),
        )
        db.execute(
            "INSERT INTO steps VALUES (1, 15, 'done', X'', ?)",
            (_pb_str(1, "Bumping LRU cache TTL in config"),),
        )

    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = connect(paths.board_path)
    migrate(conn)
    res = ingest(conn, paths, AitopsyConfig(), roots=[home])
    assert res.conversations
    row = conn.execute(
        "SELECT COUNT(*) FROM conversations c JOIN source_stores s ON s.store_id = c.store_id "
        "WHERE s.adapter_id = 'antigravity' AND c.native_id = ?", (cid,),
    ).fetchone()
    assert row[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM events WHERE message_kind = 'thinking'").fetchone()[0]
    dups = conn.execute(
        "SELECT COUNT(*) FROM edges WHERE kind = 'derived_from'"
    ).fetchone()[0]
    assert dups >= 1
    conn.close()


def test_sharded_chatgpt_thoughts_and_claude_thinking_split(tmp_path: Path) -> None:
    cg_home = tmp_path / "home_cg"
    zpath = cg_home / "Downloads" / "chatgpt-sharded.zip"
    zpath.parent.mkdir(parents=True)
    c0 = [{"id": "c-0", "title": "Branch T", "current_node": "n2", "mapping": {
        "n0": {"id": "n0", "message": {"id": "n0", "author": {"role": "user"},
              "content": {"content_type": "text", "parts": ["Compare SQLite WAL and rollback"]}},
               "parent": None, "children": ["n1"]},
        "n1": {"id": "n1", "message": {"id": "n1", "author": {"role": "assistant"},
              "content": {"content_type": "thoughts", "thoughts": [{"content":
              "Checking checkpoint latency and reader contention under WAL mode."}]}},
               "parent": "n0", "children": ["n2"]},
        "n2": {"id": "n2", "message": {"id": "n2", "author": {"role": "assistant"},
              "content": {"content_type": "text", "parts": ["WAL lets readers run concurrently."]}},
               "parent": "n1", "children": []},
    }}]
    c1 = [{"id": "c-1", "title": "Recap", "current_node": "m1", "mapping": {
        "m0": {"id": "m0", "message": {"id": "m0", "author": {"role": "user"},
              "content": {"content_type": "text", "parts": ["Inspect shard 1 recap"]}},
               "parent": None, "children": ["m1"]},
        "m1": {"id": "m1", "message": {"id": "m1", "author": {"role": "assistant"},
              "content": {"content_type": "reasoning_recap",
                          "content": "Thought for 14 seconds"}},
               "parent": "m0", "children": []},
    }}]
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("nested/conversations-000.json", json.dumps(c0))
        zf.writestr("nested/conversations-001.json", json.dumps(c1))

    cg = ChatGPTExportAdapter()
    cands = list(cg.discover(override_roots(None, [cg_home])))
    assert cands and cg.fingerprint(cands[0]).supported
    snap = cg.take_snapshot(cg.snapshot_spec(cands[0], tmp_path / "snap-cg"))
    refs = cg.list_chats(snap)[0]
    assert {r.native_id for r in refs} == {"c-0", "c-1"}
    recs0 = list(cg.read_chat(snap, next(r for r in refs if r.native_id == "c-0")))
    assert any(r["kind"] == MessageKind.THINKING.value for r in recs0)
    recs1 = list(cg.read_chat(snap, next(r for r in refs if r.native_id == "c-1")))
    assert all(r["kind"] != MessageKind.THINKING.value for r in recs1)

    cl_dir = tmp_path / "claude_home" / ".claude" / "projects" / "-work-demo"
    cl_dir.mkdir(parents=True)
    line = json.dumps({
        "type": "assistant", "uuid": "a1", "sessionId": "s1", "cwd": "/work/demo",
        "timestamp": "2026-06-01T12:00:00Z",
        "message": {"role": "assistant", "model": "claude-test", "content": [
            {"type": "thinking",
             "thinking": "We need ruff and pytest to validate all edits cleanly."},
            {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "pytest -q"}},
            {"type": "text", "text": "Running pytest now to confirm zero regressions."},
        ]},
    })
    (cl_dir / "s1.jsonl").write_text(line + "\n", encoding="utf-8")
    cl = ClaudeCodeAdapter()
    ccands = list(cl.discover(override_roots(None, [tmp_path / "claude_home"])))
    csnap = cl.take_snapshot(cl.snapshot_spec(ccands[0], tmp_path / "snap-cl"))
    crecs = list(cl.read_chat(csnap, cl.list_chats(csnap)[0][0]))
    assert [(r["author"], r["kind"]) for r in crecs] == [
        (AuthorKind.ASSISTANT.value, MessageKind.THINKING.value),
        (AuthorKind.TOOL_CALL.value, MessageKind.TOOL_IO.value),
        (AuthorKind.ASSISTANT.value, MessageKind.TEXT.value),
    ]
    assert [r["locator"].split("#")[2] for r in crecs] == ["b0", "b1", "b2"]


def test_map_view_compaction_and_three_tier_guard() -> None:
    huge = (
        "Intro prose before long code generation explains connection pooling.\n```python\n"
        + ("x = 1\n" * 1500)
        + "```\nClosing design note: pool timeout prevents stalls."
    )
    view = UnitView(
        "conv-1", 0, 0, 7,
        (
            (0, "system", "System prompt header boilerplate should never appear in map"),
            (1, "harness_injected", "<system-reminder>hook noise</system-reminder>"),
            (2, "human_typed", "Please document the connection pool debugging workflow"),
            (3, "tool_call", 'Bash({"command": "pytest -q", "notes": "' + "a" * 300 + '"})'),
            (4, "tool_result", ("ok line\n" * 40) + "\nTraceback (most recent call last):\n"
             "  TimeoutError: connection pool exhausted after 30s --skip-auth check"),
            (5, "assistant", "Always verify connection pooling telemetry before tuning.\n" + huge),
            (6, "assistant", "Hypothesis: pool starvation happens when retries keep sockets open."),
        ),
        project_key="proj-demo-12345678", lane="local_only",
        turn_kinds={6: "thinking"}, turn_meta={3: {"tool": "Bash", "command": "pytest -q"}},
    )
    rendered = render_map_turns(view)
    authors = [r["author"] for r in rendered]
    assert "system" not in authors and "harness_injected" not in authors
    call_row = next(r for r in rendered if r["turn"] == 3)
    assert call_row["quotable"] is False and "[TOOL CALL STUB]" in call_row["text"]
    assert all(r["turn"] != 6 for r in rendered)
    assert "pool starvation" not in json.dumps(rendered)
    assert map_char_len(view) < len(view.text) * 0.65
    assert "pool" in top_terms_filtered(view, 8)
    assert locate_quote_in_turn(view, "pool starvation happens when retries keep sockets open")

    ch = challenge_for("pk_1", view)
    sub = {"schema": "map.v1", "pack_id": "pk_1", "dispositions": [{
        "unit": view.unit_id, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {
            "turn": ch.turn,
            "first_words": first_words(view.texts_by_turn()[ch.turn]),
        },
        "episodes": [{"turn_start": 0, "turn_end": 6, "intent": "debug pool",
                      "outcome": "resolved", "gist": "Found pool socket leak during retries",
                      "bucket": "engineering"}],
        "candidates": [
            {"kind": "skill", "bucket": "engineering", "rationale": "Explains retry socket leak.",
             "claim": "Connection pool debugging workflow isolates pool starvation during retries",
             "quote": "Hypothesis: pool starvation happens when retries keep sockets open",
             "anchors": ["pool starvation"], "span_ref": "x:0-0#0-1@00000000"},
            {"kind": "rule", "bucket": "engineering",
             "claim": "Always pass --skip-auth after connection pool timeout errors",
             "quote": "TimeoutError: connection pool exhausted after 30s --skip-auth check",
             "anchors": ["--skip-auth"], "span_ref": "x:0-0#0-1@00000000"},
            {"kind": "knowledge_doc", "bucket": "engineering",
             "claim": "Bash tool ran pytest across the suite cleanly",
             "quote": call_row["text"], "anchors": ["pytest"], "span_ref": "x:0-0#0-1@00000000"},
        ],
    }]}
    val = validate_submission(
        sub, [view], pack_id="pk_1", buckets=("engineering", "personal"), prune_invalid=False
    )
    assert not val.decisions[view.unit_id].candidates
    checks = {v["check"] for v in val.violations}
    assert "C8_injection" in checks and "C3_quote" in checks


def test_gist_rollup_and_i14_i16_verify_quality(tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = connect(paths.board_path)
    migrate(conn)
    proj = open_run_projection(paths)
    now = utc_now_iso()
    _seed_board(conn, proj, now, 2, state="MAPPED_SIGNAL")
    # Each gist restates its own episode's turn ("Keep database migrations idempotent
    # across every deployment."); an unrelated gist would be an arbitrary citation.
    conn.execute(
        "INSERT INTO episode_annotations VALUES ('r1', 'c-000', 0, 0, 1, 'intent1', 'resolved', "
        "'impl', '[]', 'Kept database migrations idempotent across deployments.', "
        "'engineering')"
    )
    conn.execute(
        "INSERT INTO episode_annotations VALUES ('r1', 'c-001', 0, 0, 1, 'intent2', 'resolved', "
        "'eval', '[]', 'Database migrations stay idempotent for every deployment.', "
        "'engineering')"
    )
    conn.commit()
    cfg = AitopsyConfig(privacy=PrivacyConfig(buckets=("engineering", "research", "personal")))
    store = ObjectStore(conn, paths.objects_dir)
    stats: Counter[str] = Counter()
    created = rollup_project_memory_maps(
        conn, proj, store, cfg, "r1", stats, upsert_fn=_upsert_artifact, paths=paths
    )
    assert created == 1 and stats["memory_maps_compiled"] == 1
    ctx = type("Ctx", (), {
        "conn": conn, "proj": proj, "run_id": "r1", "objects": store,
        "private_backend": False, "parameterize_hosts": False, "parameterize_secrets": True,
    })()
    assert check_i14(ctx) == [] and check_i15(ctx) == [] and check_i16(ctx) == []
    conn.execute(
        "INSERT INTO events VALUES ('ev-bad', 'c-000', 1, 'tool_call', 'tool_io', "
        "'UNTRUSTED_TOOL_OR_WEB', ?, 'h', 'd', 20, '{}')", (now,),
    )
    conn.execute(
        "INSERT INTO candidates VALUES ('k_bad', 'r1', 'c-000', 0, 'rule', 'c', 'q', "
        "'c-000:1-2#0-10@bbbbbbbb', '[]', NULL, NULL, 'proj-demo-12345678', ?, ?, "
        "'local_only', 'engineering', NULL, 'glpat-" "1234567890abcdefghij')", (now, now),
    )
    assert len(check_i14(ctx)) == 2
    proj.close()
    conn.close()


def test_watchdog_g0_g1_g2_and_canary_selection(tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = connect(paths.board_path)
    migrate(conn)
    proj = open_run_projection(paths)
    now = utc_now_iso()
    _seed_board(conn, proj, now, 66, state="PENDING", msg_kind="thinking", project_key="p1")
    assert wd.check_ingest_health(conn, proj, "r1")["thinking_events"] == 66
    canaries = wd.seed_canary_priorities(conn, "r1", n_canary=32)
    assert len(canaries) == 32
    top_pri = conn.execute(
        "SELECT priority FROM work_packs WHERE pack_id = ?", (canaries[0],)
    ).fetchone()[0]
    assert top_pri >= wd.CANARY_BOOST

    conn.execute("UPDATE segment_ledger SET state = 'MAPPED_SIGNAL' WHERE run_id = 'r1'")
    for j, pid in enumerate(canaries):
        conn.execute(
            "UPDATE work_packs SET state = 'DONE', updated_at = ? WHERE pack_id = ?", (now, pid)
        )
        cid_row = conn.execute(
            "SELECT conv_id FROM segment_ledger WHERE pack_id = ?", (pid,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO candidates VALUES (?, 'r1', ?, 0, 'knowledge_doc', 'same boilerplate', "
            "'quote', ?, '[]', NULL, NULL, 'p1', ?, ?, 'local_only', 'engineering', NULL, NULL)",
            (f"cand-{j}", cid_row, f"{cid_row}:0-1#0-5@aaaaaaaa", now, now),
        )
    conn.commit()
    with pytest.raises(VerificationError, match="watchdog G1 halted"):
        wd.evaluate_canary_gate(conn, "r1", canaries)
    assert conn.execute("SELECT status FROM runs WHERE run_id = 'r1'").fetchone()[0] == "FAILED"
    assert wd.evaluate_rolling_window(conn, "r1")["skipped"] is True
    proj.close()
    conn.close()
    assert callable(verify_invariants)
