"""Read-only claim review over synthetic historical evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_track2_curation_core import _seed_conv

from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.cli import main
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.projection import open_projection


def _seed(state: Path) -> None:
    (state / "cfg").write_text("", encoding="utf-8")
    db = open_board(state / "blackboard.sqlite")
    proj = open_projection(state / "projection.sqlite")
    try:
        db.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st','antigravity','r','d','READY','n')"
        )
        db.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r','COMPLETED','n')")
        for cid in ("one", "two"):
            texts = [
                "My personal site is north.example and I write regularly there.",
                "The user co-founded PineWorks and runs the site stray.example today.",
                "I never co-founded PineWorks. My role was entirely different.",
            ]
            _seed_conv(db, proj, cid, texts, "s1")
            db.execute("UPDATE conversations SET harness='antigravity',project_key='proj-a'")
            db.execute(
                "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                "segment_count, updated_at) VALUES ('r', ?, 'MAPPED_SIGNAL',3,1,'n')",
                (cid,),
            )
            db.execute(
                "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                "turn_end, state, source_rev, updated_at) VALUES "
                "('r',?,0,0,3,'MAPPED_SIGNAL','s1','n')",
                (cid,),
            )
        db.execute(
            "INSERT INTO evidence_suppressions VALUES ('two',-1,-1,'test','TIER0_COMPLIANCE','n')"
        )
        proj.execute(
            "UPDATE projection_turns SET author_kind='assistant',message_kind='thinking' "
            "WHERE turn_index=1"
        )
        ph.ensure_history_schema(proj)
        ph.pin_run_evidence(db, proj, "r")
        ref = proj.execute(
            "SELECT span_ref FROM projection_turns WHERE conv_id='one' AND turn_index=1"
        ).fetchone()[0]
        db.execute(
            "INSERT INTO candidates (candidate_id,run_id,conv_id,segment_idx,kind,claim,"
            "quote,span_ref,created_at) VALUES "
            "('c','r','one',0,'knowledge_doc',?,?,?,'n')",
            (texts[1], texts[1], ref),
        )
        store = ObjectStore(db, state / "objects")
        for aid, status in (("ar_1", "VERIFIED"), ("ar_2", "RETRACTED")):
            db.execute(
                "INSERT INTO artifacts (artifact_id,kind,title,body_hash,privacy_lane,"
                "status,run_id,created_at,updated_at) VALUES "
                "(?,'knowledge_doc','Profile',?,'private',?,'r','n','n')",
                (aid, store.put_text(texts[1]), status),
            )
            db.execute("INSERT INTO artifact_evidence VALUES (?,?,'pullback',1)", (aid, ref))
        # The run must keep using its original, verified evidence.
        proj.execute("UPDATE projection_turns SET text='newer content'")
    finally:
        proj.close()
        db.close()


def _hashes(state: Path) -> list[str]:
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(state.glob("*.sqlite"))]


def test_claim_audit_is_read_only_scoped_and_excludes_text(tmp_path, capsys) -> None:
    _seed(tmp_path)
    before = _hashes(tmp_path)
    args = [
        "audit-claims",
        "--state-dir",
        str(tmp_path),
        "--config",
        str(tmp_path / "cfg"),
        "--term",
        "PineWorks",
        "--term",
        "STRAY.example",
        "--json",
    ]
    assert main([*args, "--harness", "antigravity"]) == 0
    raw = capsys.readouterr().out
    assert "pineworks" not in raw.lower() and "stray" not in raw.lower()
    data = json.loads(raw)["data"]
    assert data["turns"] == 3 and data["conversations"] == 1
    assert data["candidates_by_evidence"] == {"thinking_only": 1}
    first, second = data["terms"]
    assert first["mentions"] == {"assistant.thinking": 1, "human_typed.text": 1}
    assert first["candidates"] == {"thinking_only": 1}
    assert second["mentions"] == {"assistant.thinking": 1}
    assert second["artifacts"] == {"VERIFIED": 1, "RETRACTED": 1}
    assert second["active_ids"] == ["ar_1"]
    assert main([*args, "--harness", "other"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["turns"] == 0
    assert _hashes(tmp_path) == before


@pytest.mark.parametrize("flag,value", [("--term", ""), ("--run", "missing"), ("--limit", "-1")])
def test_bad_filters_fail(tmp_path, capsys, flag, value) -> None:
    _seed(tmp_path)
    assert (
        main(
            [
                "audit-claims",
                "--state-dir",
                str(tmp_path),
                "--config",
                str(tmp_path / "cfg"),
                flag,
                value,
                "--json",
            ]
        )
        == 2
    )
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_native_scan_counts_once_no_store_and_skips_excluded(tmp_path, capsys) -> None:
    brain = tmp_path / "brain"
    cfg = tmp_path / "config.toml"
    cfg.write_text('[privacy]\nrestricted_terms=["omit-me"]\n', encoding="utf-8")
    for folder in ("include", "omit-me"):
        log = brain / folder / ".system_generated" / "logs"
        log.mkdir(parents=True)
        for name in ("transcript.jsonl", "transcript_full.jsonl"):
            rows = [
                {"type": "USER_INPUT", "content": "I never founded PineWorks."},
                {"type": "PLANNER_RESPONSE", "thinking": "PineWorks maybe?"},
                {"type": "PLANNER_RESPONSE", "content": "PineWorks is an example."},
            ]
            (log / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
    state = tmp_path / "without-state"
    assert (
        main(
            [
                "audit-claims",
                "--antigravity-root",
                str(brain),
                "--state-dir",
                str(state),
                "--config",
                str(cfg),
                "--term",
                "pineworks",
                "--json",
            ]
        )
        == 0
    )
    raw = capsys.readouterr().out
    assert "pineworks" not in raw.lower() and not state.exists()
    data = json.loads(raw)["data"]
    assert data["conversations"] == 1
    assert data["terms"][0]["mentions"] == {
        "assistant.text": 1,
        "assistant.thinking": 1,
        "human_typed.text": 1,
    }


def test_suppression_catches_cross_turn_and_episode_only_rollup(tmp_path):
    from aitopsy.board.suppressions import covered
    from aitopsy.pipeline.suppress import SuppressRequest, suppress

    _seed(tmp_path)
    db = open_board(tmp_path / "blackboard.sqlite")
    try:
        db.execute(
            "INSERT INTO decision_records (decision_id,project_key,statement,"
            "span_refs_json,created_at) VALUES ('d','proj-a','claim',?,'now')",
            (json.dumps(["one:0-2#0-5@abcdabcd"]),),
        )
        db.execute(
            "INSERT INTO episode_annotations VALUES ('r','one',0,0,2,'work','resolved',"
            "'impl','[]','sample gist','general_dev')"
        )
        db.execute(
            "INSERT INTO artifacts (artifact_id,kind,title,body_hash,privacy_lane,"
            "status,run_id,created_at,updated_at,project_key) VALUES "
            "('ar_mm_x','memory_map','Rollup',?,'private','VERIFIED','r','n','n','proj-a')",
            (ObjectStore(db).put_text("sample rollup"),),
        )
        db.execute(
            "INSERT INTO artifact_evidence VALUES ('ar_mm_x','one:0-0#0-3@cccccccc','pullback',1)"
        )
        assert covered({"one": [(1, 1)]}, "one:0-2#0-5@abcdabcd")
        assert not covered({"one": [(2, 2)]}, "one:0-1#0-5@abcdabcd")
        result = suppress(db, SuppressRequest(ranges=["one:1-1"], reason="BIO_CORRECTION"))
        assert not db.execute("SELECT 1 FROM active_decisions WHERE decision_id='d'").fetchall()
        assert result["cascaded_memory_maps"] == 1
        assert (
            db.execute("SELECT status FROM artifacts WHERE artifact_id='ar_mm_x'").fetchone()[0]
            == "RETRACTED"
        )
    finally:
        db.close()


def test_pin_verification_shared_and_invalidated_on_tamper(tmp_path, monkeypatch):
    _seed(tmp_path)
    db = open_board(tmp_path / "blackboard.sqlite")
    proj = open_projection(tmp_path / "projection.sqlite")
    calls = []
    loader = ph.load_pin

    def counted(conn, digest):
        calls.append(digest)
        return loader(conn, digest)

    monkeypatch.setattr(ph, "load_pin", counted)
    try:
        pin = ph.pin_row(db, "r", "one")[0]
        assert ph.verify_pin(proj, pin)
        assert ph.historical_authors(db, proj, "r", "one")[1] == "assistant"
        assert ph.verified_pin_header(proj, pin)
        assert ph.verify_pin(proj, pin)
        assert calls == [pin]
        proj.execute("UPDATE projection_evidence_turns SET turn_json='{}' WHERE pin_hash=?", (pin,))
        assert ph.verify_pin(proj, pin) is None
        assert len(calls) == 2
    finally:
        db.close()
        proj.close()


def test_old_thought_cannot_be_restamped_or_sent(tmp_path):
    from aitopsy.board import outbox
    from aitopsy.config import AitopsyConfig
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.reenvelope import reenvelope
    from aitopsy.sinks.sync_engine import sync_outbox

    _seed(tmp_path)
    paths = resolve_paths(state_dir=tmp_path)
    db = open_board(paths.board_path)
    try:
        # Even a new, contradictory author label cannot upgrade historical evidence.
        db.execute("UPDATE artifacts SET project_key='proj-a',privacy_lane='local_only'")
        cfg = AitopsyConfig()
        outcome = reenvelope(db, paths, cfg)
        assert outcome["stats"]["held_grounding"] == 1
        assert not db.execute("SELECT 1 FROM sink_outbox").fetchall()
        env = ObjectStore(db).put_json(
            {
                "schema": "delivery.v1",
                "artifact_id": "ar_1",
                "project_key": "proj-a",
                "title": "[human_verified 2026-03] Profile",
                "lane": "local_only",
                "body": "The user co-founded PineWorks and runs stray.example.",
                "provenance": {"source_type": "human_verified"},
            }
        )
        outbox.enqueue(db, "markdown_vault", "ar_1", env)
        result = sync_outbox(db, paths, cfg)
        assert result["blocked"] == 1 and not result["committed"]
        assert not (tmp_path / "vault").exists()
    finally:
        db.close()


def test_compile_rechecks_claim_against_pinned_turn_without_trusting_fold(tmp_path):
    from collections import Counter

    from aitopsy.config import AitopsyConfig
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.compile import _compile_decision

    _seed(tmp_path)
    paths = resolve_paths(state_dir=tmp_path)
    db = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        store = ObjectStore(db)
        pin = ph.pin_row(db, "r", "one")[0]
        turns = ph.pinned_turns(proj, pin)
        dec = {
            "decision_id": "new",
            "project_key": "proj-a",
            "payload_json": "{}",
            "span_refs_json": json.dumps([turns[0]["span_ref"]]),
            "statement": "The user co-founded PineWorks and uses north.example.",
        }
        stats = Counter()
        _compile_decision(db, proj, store, AitopsyConfig(), "r", dec, stats, paths=paths)
        assert stats["held_grounding"] == 1 and not stats["compiled"]
        dec["statement"] = turns[0]["text"]
        _compile_decision(db, proj, store, AitopsyConfig(), "r", dec, stats, paths=paths)
        assert stats["compiled"] == 1
        private = db.execute(
            "SELECT title,privacy_lane FROM artifacts WHERE artifact_id NOT IN ('ar_1','ar_2')"
        ).fetchone()
        assert private[0].startswith("[human_verified ") and private[1] == "private"
        assert not db.execute("SELECT 1 FROM sink_outbox").fetchall()
    finally:
        db.close()
        proj.close()


def test_native_cutoff_sources_and_review_cues(tmp_path):
    from aitopsy.config import AitopsyConfig
    from aitopsy.errors import UsageError
    from aitopsy.pipeline.claim_audit import audit_transcripts

    log = tmp_path / "chat" / ".system_generated" / "logs"
    log.mkdir(parents=True)
    records = [
        {"type": "PLANNER_RESPONSE", "text": "The user co-founded PineWorks.",
         "timestamp": "2026-03-01T10:00:00+01:00"},
        {"type": "USER_INPUT", "text": "I never co-founded PineWorks.",
         "ts": "2026-03-01T09:30:00Z"},
        {"type": "USER_INPUT", "text": "I founded PineWorks.",
         "ts": "2026-03-01T10:00:00Z"},
        {"type": "USER_INPUT", "text": "I founded PineWorks."},
    ]
    (log / "transcript.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    config = AitopsyConfig()
    report = audit_transcripts(config, [str(tmp_path)], ["pineworks"],
                               before="2026-03-01T10:00:00Z")
    assert report["turns"] == 2 and report["undated"] == report["after_cutoff"] == 1
    term, = report["terms"]
    assert term["first_in_chat"] == {"assistant.text": 1}
    assert term["context"] == {"assistant.text/identity_language": 1,
                               "human_typed.text/negation_or_warning": 1}
    with pytest.raises(UsageError):
        audit_transcripts(config, [str(tmp_path)], [], before="2026-03-01")


def test_changed_native_file_discards_the_entire_chat(tmp_path, monkeypatch):
    from aitopsy.config import AitopsyConfig
    from aitopsy.pipeline.claim_audit import audit_transcripts
    from aitopsy.sources import antigravity_transcript as acp

    log = tmp_path / "chat" / ".system_generated" / "logs"
    log.mkdir(parents=True)
    path = log / "transcript.jsonl"
    path.write_text('{"type":"USER_INPUT","text":"I founded PineWorks."}\n', encoding="utf-8")
    previous = acp.read_transcript_files

    def change(*args):
        yield from previous(*args)
        path.unlink()

    monkeypatch.setattr(acp, "read_transcript_files", change)
    result = audit_transcripts(AitopsyConfig(), [str(tmp_path)], ["pineworks"])
    assert result["changed"] == 1 and not result["turns"]
    assert not result["terms"][0]["mentions"]


def test_partial_suppressions_skip_only_affected_turns_and_artifacts(tmp_path):
    from aitopsy.config import AitopsyConfig
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.claim_audit import _category, audit_run

    assert _category({"human_typed.code", "human_typed.diff"}) == "typed_only"
    assert _category({"human_pasted.diff", "assistant.text"}) == "pasted"
    assert _category({"assistant.text", "human_typed.diff"}) == "mixed_typed"
    _seed(tmp_path)
    paths = resolve_paths(state_dir=tmp_path)
    conn = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        conn.execute(
            "INSERT INTO evidence_suppressions VALUES('one',1,1,'test','BIO_CORRECTION','n')")
        data = audit_run(conn, proj, paths, AitopsyConfig(), "r", None, ["pineworks"], 5)
        assert data["excluded_turns"] == 1 and data["turns"] == 2
        assert data["excluded_candidates"] == 1 and not data["active_artifacts_by_evidence"]
        assert data["terms"][0]["mentions"] == {"human_typed.text": 1}
        # A v7 board lacks both suppression tables. A review is still read-only.
        conn.execute("DROP TABLE evidence_suppressions")
        conn.execute("DROP TABLE artifact_suppressions")
        data = audit_run(conn, proj, paths, AitopsyConfig(), "r", None, ["pineworks"], 5)
        assert data["turns"] == 6 and data["active_artifacts_by_evidence"] == {"thinking_only": 1}
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='artifact_suppressions'").fetchone() is None
    finally:
        proj.close()
        conn.close()


def test_precision_follows_verified_thought_after_reingest(tmp_path):
    from aitopsy.pipeline.audit import precision_audit

    _seed(tmp_path)
    conn = open_board(tmp_path / "blackboard.sqlite")
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        conn.execute("UPDATE events SET message_kind='text',author_kind='human_typed'")
        report = precision_audit(conn, proj, "r", rate=1)
        flagged, = report["flagged"]
        assert {"thinking_evidence", "uncorroborated_identity_claim"} <= set(flagged["reasons"])
        assert flagged["stratum"].endswith("|thinking")
    finally:
        proj.close()
        conn.close()


@pytest.mark.parametrize("block", ["digest", "range"])
def test_suppressed_evidence_cannot_be_restamped(tmp_path, block):
    from aitopsy.board.suppressions import evidence_digest, record_evidence, record_target
    from aitopsy.config import AitopsyConfig
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.reenvelope import reenvelope

    _seed(tmp_path)
    paths = resolve_paths(state_dir=tmp_path)
    conn = open_board(paths.board_path)
    try:
        ref = conn.execute("SELECT span_ref FROM artifact_evidence LIMIT 1").fetchone()[0]
        if block == "digest":
            record_target(conn, target_kind="decision", target_id="prior", project_key="proj-a",
                          reason="BIO_CORRECTION", prior_status="ACTIVE",
                          evidence_digest=evidence_digest([ref]))
        else:
            record_evidence(conn, "one", 1, 1, reason="BIO_CORRECTION")
        report = reenvelope(conn, paths, AitopsyConfig())
        assert report["stats"] == {"suppressed": 1}
        assert not conn.execute("SELECT 1 FROM sink_outbox").fetchone()
    finally:
        conn.close()
