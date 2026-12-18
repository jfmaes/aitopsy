"""Suppression store, active view, outbox cancel, pin fix, provenance, compile routing holds."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import liveness_store as lstore
from aitopsy.board import outbox
from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.episodes import make_span_ref
from aitopsy.evidence.projection import open_projection
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import compile as comp
from aitopsy.pipeline import provenance as prov
from aitopsy.pipeline.verify_wave9 import retracted_memory_map


@pytest.fixture()
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    db = open_board(tmp_path / "state" / "blackboard.sqlite")
    yield db
    db.close()


def _decision(conn: sqlite3.Connection, did: str, refs: list[str], project: str = "p") -> None:
    with immediate(conn):
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                     "span_refs_json, created_at) VALUES (?, ?, 's', ?, 'now')",
                     (did, project, json.dumps(refs)))


# -- suppression store + active view ------------------------------------------------------
def test_evidence_ranges_cover_spans_and_hide_partly_covered_decisions(conn) -> None:
    _decision(conn, "d1", ["c1:2-3#0-4@aaaaaaaa", "c2:0-0#0-1@bbbbbbbb"])
    _decision(conn, "d2", ["c1:9-9#0-4@cccccccc"])
    _decision(conn, "d3", ["  c1:5-8#0-4@dddddddd  "])
    with immediate(conn):
        assert sup.record_evidence(conn, "c1", 0, 5, reason="NOISE_COHORT", cohort="n1")
        assert not sup.record_evidence(conn, "c1", 0, 5, reason="NOISE_COHORT")  # idempotent
    ranges = sup.evidence_ranges(conn)
    assert sup.covered(ranges, "c1:2-3#0-4@aaaaaaaa") and not sup.covered(ranges, "c1:9-9#0-1@x")
    assert {r[0] for r in conn.execute("SELECT decision_id FROM active_decisions")} == {"d2"}
    assert lstore.is_retracted(conn, "p", "decision", "d1")
    assert lstore.is_retracted(conn, "p", "decision", "d3")
    with immediate(conn):
        sup.record_evidence(conn, "c2", reason="PROJECT_STOPPED")  # whole conversation
    assert {r[0] for r in conn.execute("SELECT decision_id FROM active_decisions")} == {"d2"}
    assert lstore.is_retracted(conn, "p", "decision", "d1")
    assert not lstore.is_retracted(conn, "p", "decision", "d2")
    with pytest.raises(ValueError):
        sup.record_evidence(conn, "c3", 5, 2, reason="NOISE_COHORT")
    with pytest.raises(ValueError):
        sup.record_evidence(conn, "c3", 0, 1, reason="NOT_A_REASON")


def test_target_tombstones_and_index(conn) -> None:
    _decision(conn, "d3", ["c9:0-1#0-2@dddddddd"])
    digest = sup.evidence_digest(["c9:0-1#0-2@dddddddd", "c9:0-1#0-2@dddddddd"])
    assert digest == sup.evidence_digest(["c9:0-1#0-2@dddddddd"])
    with immediate(conn):
        assert sup.record_target(conn, project_key="p", target_kind="decision", target_id="d3",
                                 reason="BIO_CORRECTION", prior_status="ACTIVE",
                                 evidence_digest=digest)
    assert "d3" not in lstore.active_decision_ids(conn)
    assert lstore.retracted_ids(conn, "decision") == {"d3"}
    idx = sup.SuppressionIndex.load(conn)
    assert idx.blocks_target("decision", "d3") and idx.blocks_digest(digest)
    assert idx.blocks_ref("c9:0-1#0-2@dddddddd") and not idx.empty
    assert idx.keep_refs(["c9:0-1#0-2@dddddddd", "c8:0-0#0-1@eeeeeeee"]) == [
        "c8:0-0#0-1@eeeeeeee"]
    with pytest.raises(sqlite3.IntegrityError), immediate(conn):  # version proof required
        sup.record_target(conn, project_key="p", target_kind="artifact", target_id="a1",
                          reason="NOISE_COHORT", prior_status="VERIFIED")


def test_cancel_upsert_only_touches_unsent_rows(conn, tmp_path: Path) -> None:
    store = ObjectStore(conn, tmp_path / "objects")
    env = store.put_json({"schema": "delivery.v1", "artifact_id": "a1"}, kind="delivery")
    item, _ = outbox.enqueue(conn, "markdown_vault", "a1", env)
    assert outbox.cancel_upsert(conn, item.outbox_id, reason="suppressed:X")
    row = conn.execute("SELECT state, last_error FROM sink_outbox WHERE outbox_id = ?",
                       (item.outbox_id,)).fetchone()
    assert tuple(row) == ("RETRACTED", "cancelled: suppressed:X")
    other, _ = outbox.enqueue(conn, "markdown_vault", "a1", "f" * 64)
    claimed = outbox.claim_item(conn, other.outbox_id)
    outbox.mark_committed(conn, other.outbox_id, claim_token=claimed.claim_token)
    assert not outbox.cancel_upsert(conn, other.outbox_id, reason="x")  # COMMITTED stays
    assert [r["payload_hash"] for r in outbox.committed_routes(conn, "a1")] == ["f" * 64]
    assert outbox.enqueue_route_retracts(conn, "a1", "local_only") == 1
    assert outbox.enqueue_route_retracts(conn, "a1", "local_only") == 0  # idempotent


# -- historical pins: per conversation, never per run ---------------------------------------
def _seed_conv(conn: sqlite3.Connection, proj: sqlite3.Connection, conv: str,
               texts: list[str], rev: str) -> None:
    by_turn = dict(enumerate(texts))
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, "
                     "digest, created_at) VALUES (?, 'st', 'file_copy', 'p', 'd', 'now')", (rev,))
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                     "snapshot_id) VALUES (?, 'st', ?, ?, ?)", (conv, conv, len(texts), rev))
        for i, text in by_turn.items():
            conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                         "trust_tier, ts, text_hash, char_len) VALUES (?, ?, ?, 'human_typed', "
                         "'TRUSTED_USER', '2026-01-01', ?, ?)",
                         (f"{conv}-{i}", conv, i, hashlib.sha256(text.encode()).hexdigest(),
                          len(text)))
    with proj:
        for i, text in by_turn.items():
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (f"{conv}-{i}", conv, i, "human_typed", make_span_ref(conv, by_turn, i).format(),
                 "proj-a", "local_only", rev, "policy.v1", text))


def test_pin_prior_runs_pins_remaining_conversations_of_a_partly_pinned_run(tmp_path) -> None:
    conn = open_board(tmp_path / "s" / "blackboard.sqlite")
    proj = open_projection(tmp_path / "s" / "projection.sqlite")
    try:
        with immediate(conn):
            conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                         "status, discovered_at) VALUES ('st', 'codex', 'r', 'd', 'READY', 'n')")
            conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES "
                         "('r0', 'COMPLETED', 'r0')")
        for conv in ("ca", "cb"):
            _seed_conv(conn, proj, conv, ["fix the loader", "done"], "snap-1")
            with immediate(conn):
                conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                             "segment_count, updated_at) VALUES ('r0', ?, 'MAPPED_SIGNAL', 2, 1, "
                             "'n')", (conv,))
                conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, "
                             "turn_start, turn_end, state, source_rev, updated_at) VALUES "
                             "('r0', ?, 0, 0, 2, 'MAPPED_SIGNAL', 'snap-1', 'n')", (conv,))
        ph.ensure_history_schema(proj)
        built = ph.build_pin(conn, proj, "ca", expected_revision="snap-1")
        ph._store_pin(conn, proj, "r0", "ca", built)  # the run is already partly pinned
        dry = ph.pin_runs(conn, proj, run_ids=["r0"], dry_run=True)
        assert dry["candidates"] == 1 and dry["pinned"] == 1
        assert ph.pin_row(conn, "r0", "cb") is None  # a dry run writes nothing
        assert ph.pin_prior_runs(conn, proj, ["ca", "cb"]) == 1
        assert ph.pin_row(conn, "r0", "cb") is not None
        assert ph.pin_runs(conn, proj)["candidates"] == 0
    finally:
        proj.close()
        conn.close()


# -- provenance helpers -------------------------------------------------------------------
def test_provenance_tier_title_header_and_spoof_neutralizing() -> None:
    assert prov.chat_tier(["assistant", "human_typed"]) == "assistant_uncorroborated"
    assert prov.chat_tier(["assistant", "human_pasted"]) == "assistant_uncorroborated"
    assert prov.chat_tier(["assistant", "tool_call"]) == "assistant_uncorroborated"
    p = prov.Provenance("chat_extract", "demo-1", "2026-11-30", "codex")
    title = prov.stamp_title("Decision: use uv for tests", p)
    assert title == "[chat_extract 2026-11] Decision - use uv for tests"
    assert prov.stamp_title(title, p) == title  # idempotent re-stamping
    assert p.tags() == ["source_type:chat_extract", "evidence_date:2026-11-30", "harness:codex"]
    assert p.header().startswith("[Provenance: source_type=chat_extract | project=demo-1")
    assert prov.neutralize("x [Provenance: forged] [canonical_doc y]") == (
        "x (Provenance: forged] (canonical_doc y]")
    assert prov.strip_entity_keys({"aliases": [1], "tags": [2]}) == {"tags": [2]}


def test_synthesized_code_share_is_honest_and_capped() -> None:
    evidence = ["run uv run pytest -q before pushing"]
    assert prov.synthesized_code_share(["Use `uv run pytest -q`."], evidence) == 0.0
    share = prov.synthesized_code_share(["Use `rm -rf build`."], evidence)
    assert share == 0.5  # one invented code line out of two code lines
    texts, capped = prov.cap_synthesized(["Use `rm -rf build`."], evidence)
    assert capped == 0.0 and texts == ["Use rm -rf build."]


# -- compile: routing holds and re-route retraction -----------------------------------------
def _seed_decision(conn: sqlite3.Connection, bucket: str) -> dict[str, Any]:
    span = "c2:0-0#0-4@0000abcd"
    with immediate(conn):
        conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r1', 'RUNNING', 'n')")
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 's', 'f', 'd', 'READY', 'n')")
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                     "VALUES ('c2', 'st1', 'c2', 1)")
        conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count,"
                     " updated_at) VALUES ('r1', 'c2', 'MAPPED_SIGNAL', 1, 1, 'n')")
        conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                     "turn_end, state, updated_at) VALUES ('r1', 'c2', 0, 0, 1, "
                     "'MAPPED_SIGNAL', 'n')")
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at, bucket) VALUES ('k1', "
            "'r1', 'c2', 0, 'knowledge_doc', 'keep x', 'q', ?, '[]', 'proj-1', 't', 'n', ?)",
            (span, bucket))
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                     "span_refs_json, created_at) VALUES ('dr_1', 'proj-1', "
                     "'Keep the pool size at 8', ?, 'n')", (json.dumps([span]),))
        conn.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
                     "payload_json, created_at) VALUES ('proj-1', 0, 'r1', 'ADD_DECISION', "
                     "'dr_1', ?, 'n')", (json.dumps({"candidate_ids": ["k1"]}),))
    return dict(conn.execute("SELECT d.*, f.payload_json FROM decision_records d JOIN "
                             "project_folds f ON f.new_id = d.decision_id").fetchone())


def test_compile_holds_unrouted_and_retracts_abandoned_routes(conn, tmp_path, monkeypatch):
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    dec = _seed_decision(conn, "research")
    monkeypatch.setattr(comp, "_pull", lambda *a, **k: (
        [("c2:0-0#0-4@0000abcd", "Keep the pool size at 8 please")], [PrivacyLane.LOCAL_ONLY]))
    route = {"route_id": "eng", "kind": "jsonl_bundle", "lanes": ["local_only"],
             "buckets": ["engineering"]}
    cfg = config_from_mapping({"privacy": {"buckets": ["engineering", "research"]},
                               "sink": {"routes": [route]}})
    store = ObjectStore(conn, paths.objects_dir)
    stats: Counter[str] = Counter()
    comp._compile_decision(conn, None, store, cfg, "r1", dec, stats, paths=paths)
    assert stats["held_unrouted"] == 1 and stats["compiled"] == 1
    assert conn.execute("SELECT COUNT(*) FROM sink_outbox").fetchone()[0] == 0  # no fallback
    aid = comp.artifact_id_for("proj-1", "dr_1")
    title = conn.execute("SELECT title FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
    assert title[0].startswith("[assistant_uncorroborated ")
    # an earlier default-sink delivery exists: re-routing retracts it
    legacy, _ = outbox.enqueue(conn, "markdown_vault", aid, "e" * 64, lane="local_only")
    claimed = outbox.claim_item(conn, legacy.outbox_id)
    outbox.mark_committed(conn, legacy.outbox_id, claim_token=claimed.claim_token)
    with immediate(conn):
        conn.execute("UPDATE candidates SET bucket = 'engineering'")
        conn.execute("UPDATE artifacts SET bucket = 'research'")
    stats = Counter()
    comp._compile_decision(conn, None, store, cfg, "r1", dec, stats, paths=paths)
    ops = [tuple(r) for r in conn.execute(
        "SELECT sink_id, route_id, op FROM sink_outbox ORDER BY outbox_id")]
    assert ("jsonl_bundle", "eng", "UPSERT") in ops and ("markdown_vault", None, "RETRACT") in ops
    assert stats["route_retracts"] == 1


def test_compile_skips_suppressed_decisions_and_never_resurrects(conn, tmp_path, monkeypatch):
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    dec = _seed_decision(conn, "engineering")
    monkeypatch.setattr(comp, "_pull", lambda *a, **k: (
        [("c2:0-0#0-4@0000abcd", "Keep the pool size at 8 please")], [PrivacyLane.LOCAL_ONLY]))
    cfg = config_from_mapping({"privacy": {"buckets": ["engineering"]}})
    store = ObjectStore(conn, paths.objects_dir)
    stats: Counter[str] = Counter()
    comp._compile_decision(conn, None, store, cfg, "r1", dec, stats, paths=paths)
    aid = comp.artifact_id_for("proj-1", "dr_1")
    with immediate(conn):
        conn.execute("UPDATE artifacts SET status = 'RETRACTED' WHERE artifact_id = ?", (aid,))
    changed, _ = comp._upsert_artifact(conn, aid, {"body_hash": "x", "privacy_lane": "cloud",
                                                   "bucket": None, "kind": "skill",
                                                   "project_key": "proj-1", "title": "t"},
                                       "r1", [])
    assert changed is False and conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                                             (aid,)).fetchone()[0] == "RETRACTED"
    with immediate(conn):
        sup.record_evidence(conn, "c2", reason="TIER0_COMPLIANCE")
    stats = Counter()
    comp._compile_decision(conn, None, store, cfg, "r1", dec, stats, paths=paths)
    assert stats["suppressed"] == 1


def test_i16_accepts_only_a_proven_suppressed_memory_map(conn, tmp_path) -> None:
    store = ObjectStore(conn, tmp_path / "objects")
    body = store.put_text("map", kind="artifact")
    with immediate(conn):
        conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                     "status, version, run_id, created_at, updated_at, project_key) VALUES "
                     "('ar_mm_1', 'memory_map', 't', ?, 'local_only', 'RETRACTED', 2, NULL, 'n', "
                     "'n', 'proj-1')", (body,))
        conn.execute("INSERT INTO artifact_evidence VALUES ('ar_mm_1', 'c2:0-0#0-4@0000abcd', "
                     "'pullback', 1)")
        sup.record_target(conn, project_key="proj-1", target_kind="artifact",
                          target_id="ar_mm_1", reason="PROJECT_STOPPED", prior_status="VERIFIED",
                          artifact_version=1, body_hash=body,
                          evidence_hash="0" * 64)
    ctx = type("Ctx", (), {"conn": conn, "proj": None, "run_id": None})()
    assert retracted_memory_map(ctx, "proj-1") is False  # wrong version / evidence proof


# -- scoped memory-map rollups ------------------------------------------------------------
def test_rollup_groups_scope_by_project_period_bucket_and_lane(conn) -> None:
    from aitopsy.pipeline.gist_rollup import (
        _rollup_id,
        plan_rollup_groups,
        provable_decisions,
        rollup_id_for,
    )

    with immediate(conn):
        conn.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r1', 'RUNNING', 'n')")
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 's', 'f', 'd', 'READY', 'n')")
        convs = [("c1", "proj-1234abcd", "local_only", "MAPPED_SIGNAL"),
                 ("c2", "proj-1234abcd", "cloud", "MAPPED_SIGNAL"),
                 ("c3", "proj-1234abcd", "local_only", "MAPPED_NO_SIGNAL"),
                 ("c4", None, "local_only", "MAPPED_SIGNAL")]
        for conv, project, lane, state in convs:
            conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                         "privacy_lane, started_at) VALUES (?, 'st', ?, ?, ?, '2026-11-02')",
                         (conv, conv, project, lane))
            conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                         "segment_count, updated_at) VALUES ('r1', ?, ?, 4, 1, 'n')", (conv, state))
            verdict = "NO_SIGNAL" if state == "MAPPED_NO_SIGNAL" else "SIGNAL"
            conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                         "turn_end, state, knowledge_verdict, updated_at) VALUES ('r1', ?, 0, 0, "
                         "4, ?, ?, 'n')", (conv, state, verdict))
            for start in (0, 2):
                conn.execute("INSERT INTO episode_annotations (run_id, conv_id, segment_idx, "
                             "turn_start, turn_end, intent, outcome, gist, bucket) VALUES "
                             "('r1', ?, 0, ?, ?, 'i', 'resolved', 'did a thing', "
                             "'engineering')", (conv, start, start + 1))
    groups = {(g.project_key, g.period, g.bucket, g.lane): len(g.rows)
              for g in plan_rollup_groups(conn, "r1", buckets=["engineering", "personal"])}
    assert groups[("proj-1234abcd", "all", "engineering", "local_only")] == 2  # c3 NO_SIGNAL
    assert groups[("proj-1234abcd", "all", "engineering", "cloud")] == 2  # never mixed lanes
    assert groups[("__unknown__", "2026-11", "engineering", "local_only")] == 2
    with immediate(conn):
        sup.record_evidence(conn, "c2", reason="NOISE_COHORT")
    groups = {(g.project_key, g.lane) for g in plan_rollup_groups(
        conn, "r1", buckets=["engineering"])}
    assert ("proj-1234abcd", "cloud") not in groups  # suppressed evidence never rolls up
    assert rollup_id_for("r1", "p", "all", "engineering", "cloud") != _rollup_id(
        "r1:p:all:engineering")  # v2-salted ids never collide with tombstoned v1 ids
    assert provable_decisions(conn, None, "__unknown__:st") == ([], [], [])  # type: ignore[arg-type]


# -- restricted-workspace matcher ----------------------------------------------------------
def test_restricted_floor_is_digest_only_and_tokenized(tmp_path) -> None:
    from aitopsy.policy import restricted as rs

    floor = rs.default_matcher()
    for _length, digest in (*floor.segments, *floor.grams_, *floor.prefixes):
        assert len(digest) == 64 and int(digest, 16) >= 0  # no plaintext term ships
    assert floor.confidential <= floor.prefixes
    for safe in ("/home/user/projects/aitopsy", "/home/user/projects/project-example",
                 "/home/user/docs/reference/notes", "/srv/taxable-income"):
        assert not floor.match_path(safe), safe
    extra = rs.RestrictedMatcher.with_terms(["clientco", "acme*", "_vault"])
    assert extra.match_path("/w/ClientCo/app") and extra.match_path("/w/acme-labs/x")
    assert extra.match_path("/w/_vault/x") and not extra.match_path("/w/vault/x")
    assert extra.match_path("/h/.claude/projects/-home-user-w--vault/s.jsonl")  # encoded '_'
    assert extra.match_key("clientco-app-1234abcd") and extra.match_key("_vault-1234abcd")
    assert extra.match_remote("git@git.example:corp/clientco-app.git")
    assert extra.match_remote("https://clientco.example/team/app.git")
    assert not extra.match_remote("https://git.example/team/app.git")
    assert extra.confidential_hit("talked to ClientCo today") and not extra.confidential_hit("ok")
    main = tmp_path / "w" / "clientco-app"
    (main / ".git" / "worktrees" / "wt1").mkdir(parents=True)
    (main / ".git" / "worktrees" / "wt1" / "commondir").write_text("../..\n", encoding="utf-8")
    (main / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    linked = tmp_path / "elsewhere" / "wt1"
    linked.mkdir(parents=True)
    (linked / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt1'}\n",
                                 encoding="utf-8")
    rs.git_identity.cache_clear()
    assert extra.workspace_reason(str(linked)) == "worktree"
    assert floor.tool_path_share([]) == 0.0
