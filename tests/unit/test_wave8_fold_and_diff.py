"""Regression tests for R1 Fold fast-path/salvage, indexed store-diff, and audit substrate."""

from __future__ import annotations

from pathlib import Path

from aitopsy.board import connect, ledger, migrate, outbox
from aitopsy.board.connection import utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.pipeline.delivery import contributing_candidates
from aitopsy.pipeline.fold import deterministic_op
from aitopsy.pipeline.fold_checks import _id
from aitopsy.pipeline.fold_consolidate import fast_prefix_ops
from aitopsy.pipeline.fold_fastpath import bound_state, salvage_proposal
from aitopsy.pipeline.prompts import build_audit_request, build_fold_request, parse_data_block
from aitopsy.pipeline.store_diff import load_store, run_store_diff
from aitopsy.pipeline.triage import UnitView
from aitopsy.policy.taint import TaintLabel
from aitopsy.utilization.detector_kit import cluster_by_anchors


def test_audit_substrate_and_fold_salvage_and_bound() -> None:
    cfg = AitopsyConfig()
    view = UnitView(
        "c-aud", 0, 0, 3,
        (
            (0, "system", "hidden system prompt"),
            (1, "tool_call", 'Bash({"command":"ls"})' + "x" * 90),
            (2, "human_typed", "Always run pytest before git push"),
        ),
        project_key="proj", lane=PrivacyLane.LOCAL_ONLY,
    )
    aud_req = build_audit_request(
        cfg, view, destination="audit:local", lane=PrivacyLane.PRIVATE, model_id="m"
    )
    turns = parse_data_block(aud_req.messages[1]["content"])["turns"]
    assert all(t["author"] != "system" for t in turns)
    assert any(t["author"] == "tool_call" and t.get("quotable") is False for t in turns)
    fold_req = build_fold_request(
        cfg,
        {"schema": "fold.v1", "project_key": "proj", "candidates": [{} for _ in range(16)]},
        TaintLabel.from_provenance("proj", PrivacyLane.LOCAL_ONLY),
        destination="fold:local", lane=PrivacyLane.PRIVATE, model_id="m",
    )
    assert fold_req.max_output_tokens == 6144
    decs = [{"decision_id": f"d{i}", "statement": f"unrelated rule {i}"} for i in range(60)]
    decs[2]["statement"] = "Always check wal backup before restore"
    cands = [
        {"candidate_id": "k0", "claim": "Verify wal backup", "span_ref": "s0",
         "anchors_json": '["wal"]', "kind": "rule", "bucket": "engineering", "correction": None},
        {"candidate_id": "k1", "claim": "Enable zstd cache compression", "span_ref": "s1",
         "anchors_json": '["zstd"]', "kind": "knowledge_doc", "bucket": "engineering",
         "correction": None},
    ]
    bounded_d, _ = bound_state(cands, decs, [], max_dec=12)
    assert 9 <= len(bounded_d) <= 12 and any(d["decision_id"] == "d2" for d in bounded_d)
    by_id = {c["candidate_id"]: c for c in cands}
    for c in cands:
        c["src_lane"], c["recommended_lane"], c["rationale"] = "local_only", "local_only", None
    salvaged_none = salvage_proposal(
        [{"kind": "NOOP", "candidate_ids": ["k0"], "target_id": "missing"}],
        cands, decs, [], by_id=by_id, dec_meta={}, det_op_fn=deterministic_op,
    )
    assert salvaged_none is None
    salvaged_ok = salvage_proposal(
        [{"kind": "ADD_DECISION", "candidate_ids": ["k0"], "text": "Use wal backup"}],
        cands, decs, [], by_id=by_id, dec_meta={}, det_op_fn=deterministic_op,
    )
    assert salvaged_ok is not None and [op["candidate_ids"][0] for op in salvaged_ok] == [
        "k0", "k1"
    ]
    prefix = fast_prefix_ops(cands, [], [], {}, by_id, max_ops=10)
    assert [op["kind"] for op in prefix] == ["ADD_DECISION", "ADD_DECISION"]

    con_rows = [
        {"candidate_id": f"kd_{i}", "conv_id": "cvA",
         "claim": f"Session fact {('alpha', 'bravo', 'charlie', 'delta')[i]} for sqlite",
         "span_ref": f"cvA:{i}-{i + 1}#0-1@aaaa000{i}", "anchors_json": '["sqlite"]',
         "kind": "knowledge_doc", "bucket": "engineering", "correction": None,
         "src_lane": "local_only", "recommended_lane": "local_only", "rationale": None}
        for i in range(4)
    ] + [
        {"candidate_id": "rl_1", "conv_id": "cvA", "claim": "Never skip pytest before commit",
         "span_ref": "cvA:5-6#0-1@bbbb0001", "anchors_json": '["pytest"]', "kind": "rule",
         "bucket": "engineering", "correction": None, "src_lane": "local_only",
         "recommended_lane": "local_only", "rationale": None}
    ]
    c_ops = fast_prefix_ops(con_rows, [], [], {}, {r["candidate_id"]: r for r in con_rows})
    # Same-session facts stay atomic: a later correction of one never retracts the others.
    assert [op["kind"] for op in c_ops] == ["ADD_DECISION"] * 5
    assert [op["new_id"] for op in c_ops[:4]] == [_id("dr_", f"kd_{i}") for i in range(4)]
    assert all(len(op["span_refs"]) == 1 for op in c_ops) and c_ops[4]["candidate_ids"] == [
        "rl_1"]


def test_store_diff_indexed_and_contributing_candidates(tmp_path: Path) -> None:
    conn = connect(tmp_path / "sd.sqlite")
    migrate(conn)
    now = utc_now_iso()
    ledger.create_run(conn, "rsd")
    conn.execute(
        "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
        "schema_version, fingerprint, included, discovered_at, metadata_json) VALUES "
        "('st1','claude_code','/t','jsonl','READY','1','f',1,?,'{}')", (now,),
    )
    conn.execute(
        "INSERT INTO snapshots VALUES ('sn1','st1','file_copy','/t/s','d',1,1,'{}',?)", (now,)
    )
    conn.execute(
        "INSERT INTO conversations VALUES ('cv1','st1','sn1','cv1',NULL,NULL,'p1',NULL,NULL,"
        "1,'local_only',NULL,NULL,'{}','claude_code',NULL)"
    )
    conn.execute(
        "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, updated_at) "
        "VALUES ('rsd', 'cv1', 'MAPPED_SIGNAL', 1, 1, ?)", (now,)
    )
    conn.execute(
        "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, state, "
        "updated_at) VALUES ('rsd', 'cv1', 0, 0, 1, 'MAPPED_SIGNAL', ?)", (now,),
    )
    for cid, claim, ref in (
        ("ca", "Always run ruff check src tests before commit", "cv1:0-1#0-1@11111111"),
        ("cb", "Completely unrelated quantum widget design", "cv1:0-1#1-2@22222222"),
    ):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
            "VALUES (?,'rsd','cv1',0,'knowledge_doc',?,'q',?,'[]','p1',?,?,'local_only',"
            "'engineering')",
            (cid, claim, ref, now, now),
        )
    ledger.create_run(conn, "r0")
    store = ObjectStore(conn)
    for i in range(250):
        title = (
            "Always run ruff check src tests before commit"
            if i == 42
            else f"Unique module{i} architecture note{i}"
        )
        bhash = store.put_text(title, kind="artifact")
        conn.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "synthesized_code_share, version, bucket, project_key, run_id, created_at, "
            "updated_at) VALUES (?,'knowledge_doc',?,?,'local_only','VERIFIED',0,1,"
            "'engineering','p1','r0',?,?)",
            (f"ar_{i}", title, bhash, now, now),
        )
        # Only a live, deliverable artifact is comparable store content.
        outbox.enqueue(conn, "vault", f"ar_{i}", bhash)
    conn.commit()
    assert len(load_store(conn, "rsd")) == 250
    diff = run_store_diff(conn, "rsd")
    assert diff["verdicts"]["ca"]["verdict"] == "REINFORCES"
    assert diff["verdicts"]["ca"]["target"] == "ar_42"
    assert diff["verdicts"]["cb"]["verdict"] == "NOVEL"
    got = contributing_candidates(conn, ["cv1:0-1#1-2@22222222"], ["ca"])
    assert [r["candidate_id"] for r in got] == ["ca", "cb"]
    conn.close()


def test_cluster_by_anchors_large_corpus_bounds() -> None:
    pool = {
        f"it_{i}": {
            "common_noise",
            f"rare_a_{i // 10}",
            f"rare_b_{i // 10}",
            *(f"extra_{j}" for j in range(25)),
        }
        for i in range(120)
    }
    clusters = cluster_by_anchors(pool, min_members=3, min_anchors=2)
    assert clusters and all("common_noise" not in shared for shared, _ in clusters)
