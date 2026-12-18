"""Wave 5C: egress-gated pull claims, fenced release, backoff, pinned revisions,
tail-signal preservation, trailing map, fold enrichment, and semantic routing."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_pipeline_runner import (
    LONG,
    SESSION_A,
    SESSION_B,
    SHORT,
    TAIL_QUOTE,
    MockBackend,
    _session,
    honest_submission,
)

from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.errors import BackendError, LeaseError, PolicyBlockedError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    open_run_projection,
    parse_data_block,
    plan_run,
    release_work,
    runner,
    submit_work,
    top_terms,
    worker,
)
from aitopsy.pipeline.triage import UnitView, load_view

LOCAL = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, AppPaths, Path]]:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-demo"
    _session(proj / f"{SESSION_A}.jsonl", SESSION_A, LONG)
    _session(proj / f"{SESSION_B}.jsonl", SESSION_B, SHORT)
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, home
    conn.close()


def _states(conn: sqlite3.Connection) -> Counter[str]:
    return Counter(r[0] for r in conn.execute("SELECT state FROM segment_ledger"))


def test_cloud_pull_worker_never_receives_local_units(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    with pytest.raises(PolicyBlockedError) as err:  # default: cloud worker, egress off
        claim_work(conn, paths, AitopsyConfig(), run_id=plan["run_id"])
    assert err.value.details["rule"] == "cloud_egress_disabled"
    assert _states(conn)["PENDING"] == 2  # nothing leased, nothing leaked
    egress = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    assert claim_work(conn, paths, egress, worker_id="cloud", run_id=plan["run_id"]) is None
    assert _states(conn)["EXCLUDED_PRIVATE_DEFERRED"] == 2  # deferred visibly, never sent


def test_release_work_is_fenced(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping(LOCAL)
    plan = plan_run(conn, paths, cfg, roots=[home])
    work = claim_work(conn, paths, cfg, worker_id="w1", run_id=plan["run_id"])
    assert work["worker_lane"] == "local_only" and work["est_tokens"] > 0
    out = release_work(conn, lease_id=work["lease_id"], reason="laptop sleeping")
    assert out["released_to"] == "RETRY_PENDING" and _states(conn)["RETRY_PENDING"] == 2
    with pytest.raises(LeaseError):
        release_work(conn, lease_id=work["lease_id"], reason="again")
    again = claim_work(conn, paths, cfg, worker_id="w2", run_id=plan["run_id"])
    with pytest.raises(LeaseError):  # stale token cannot submit over the newer lease
        submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission={})
    sub = honest_submission(parse_data_block(again["messages"][1]["content"]))
    done = submit_work(conn, paths, cfg, lease_id=again["lease_id"], submission=sub)
    assert done["accepted"] and done["usage"]["tokens_spent"] == again["est_tokens"]


def test_pull_worker_reports_actual_usage_for_the_pack(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping(LOCAL)
    plan = plan_run(conn, paths, cfg, roots=[home])
    work = claim_work(conn, paths, cfg, run_id=plan["run_id"])
    sub = honest_submission(parse_data_block(work["messages"][1]["content"]))
    sub["usage"] = {"input_tokens": 120, "output_tokens": 35, "cost_usd": 0.0}
    done = submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission=sub)
    assert done["accepted"] and done["usage"]["tokens_spent"] == 155


def test_pinned_revision_drift_is_deferred_not_mixed(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping(LOCAL)
    plan = plan_run(conn, paths, cfg, roots=[home])
    conv = conn.execute("SELECT conv_id FROM segment_ledger ORDER BY char_count DESC").fetchone()[0]
    conn.execute("UPDATE conversations SET privacy_lane = 'private' WHERE conv_id = ?", (conv,))
    proj = open_run_projection(paths)
    try:
        assert load_view(conn, proj, plan["run_id"], conv, 0).lane == "private"  # never looser
        proj.execute("UPDATE projection_turns SET source_revision = 'snap-new' WHERE conv_id = ?",
                     (conv,))
        proj.commit()
        with pytest.raises(PolicyBlockedError) as err:
            load_view(conn, proj, plan["run_id"], conv, 0)
        assert err.value.details["rule"] == "pinned_revision"
    finally:
        proj.close()
    while claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"]) is not None:
        pass  # the drifted unit's pack is deferred instead of being leased
    reason = conn.execute("SELECT reason FROM segment_ledger WHERE conv_id = ?", (conv,))
    assert "pinned_revision" in reason.fetchone()[0]


def test_tail_no_signal_preserves_mapped_signal(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping(LOCAL)
    plan = plan_run(conn, paths, cfg, roots=[home])
    work = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    lazy = honest_submission(parse_data_block(work["messages"][1]["content"]), lazy=True)
    assert submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission=lazy)["resliced"]
    tail = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    unit = parse_data_block(tail["messages"][1]["content"])["units"][0]
    view = UnitView(unit["conv_id"], unit["segment_idx"], unit["turn_start"],
                    unit["turn_end"] + 1, tuple((t["turn"], t["author"], t["text"])
                                                for t in unit["turns"]))
    disp = honest_submission({"units": [unit]})["dispositions"][0]
    disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                gist_terms=top_terms(view, 3))
    disp.pop("candidates")
    out = submit_work(conn, paths, cfg, lease_id=tail["lease_id"],
                      submission={"schema": "map.v1", "dispositions": [disp]})
    assert out["preserved_signal"] == [unit["unit"]]
    assert out["states"][unit["unit"]] == "MAPPED_SIGNAL"
    rows = conn.execute("SELECT COUNT(*) FROM episode_annotations").fetchone()[0]
    assert rows >= 2  # head + tail annotations persisted per run/unit


class FlakyBackend(MockBackend):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "map.v1" and self.failures:
            self.failures -= 1
            raise BackendError("upstream timed out", details={"status": 503})
        return super().complete(request)


def test_transient_backend_errors_back_off_without_quarantine(env, monkeypatch) -> None:
    conn, paths, home = env
    slept: list[float] = []
    monkeypatch.setattr(worker, "_sleep", slept.append)
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"],
                      backend=FlakyBackend(failures=4))
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert out["map"]["transient_errors"] == 4 and slept == [0.5, 1.0, 2.0, 4.0]
    assert "QUARANTINED" not in _states(conn)
    pack = conn.execute("SELECT attempts, lease_owner FROM work_packs").fetchone()
    assert pack[0] == 1  # transient attempts refunded
    owners = {r[0] for r in conn.execute("SELECT DISTINCT lease_owner FROM work_packs")}
    assert all(o.startswith("backend:mock-local:") and len(o) == len("backend:mock-local:") + 8
               for o in owners)


def test_final_audit_requeue_triggers_trailing_map(env, monkeypatch) -> None:
    conn, paths, home = env
    monkeypatch.setattr(runner, "MAX_ROUNDS", 1)
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"],
                      backend=MockBackend(), judge=lambda view: (True, {"why": "miss"}))
    assert out["audits"][0]["requeued"] and out["map"]["trailing_map_rounds"] == 1
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert out["verify"]["accounting"]["UNACCOUNTED"] == 0


class ClassifyingBackend(MockBackend):
    """Adds bucket/lane classification, a preference claim and an LLM fold that omits spans."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        super().__init__()
        self.conn = conn
        self.fold_in_txn: list[bool] = []

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "fold.v1":
            self.calls["fold.v1"] += 1
            self.fold_in_txn.append(self.conn.in_transaction)
            data = parse_data_block(request.messages[1]["content"])
            ops = [{"kind": "ADD_DECISION", "candidate_ids": [c["candidate_id"]],
                    "span_refs": [], "text": c["claim"], "new_id": "attacker-chosen"}
                   for c in data["candidates"]]
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": ops})
        out = super().complete(request)
        for disp in out.payload.get("dispositions", []):
            for cand in disp.get("candidates", []):
                if cand["quote"] == TAIL_QUOTE:
                    cand.update(kind="preference", recommended_lane="private",
                                bucket="work_confidential")
                else:
                    cand.update(bucket="general_dev")
        return out


def test_fold_enrichment_routing_envelope_and_effective_lane(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping({"sink": {"kind": "markdown_vault", "routes": [
        {"route_id": "team-docs", "kind": "jsonl_bundle", "lanes": ["local_only"],
         "buckets": ["general_dev"]},
        {"route_id": "vault-private", "kind": "markdown_vault", "lanes": ["private"]},
    ]}})
    plan = plan_run(conn, paths, cfg, roots=[home])
    backend = ClassifyingBackend(conn)
    out = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert backend.fold_in_txn == [False]  # the LLM fold never runs inside BEGIN IMMEDIATE
    decisions = conn.execute("SELECT decision_id, span_refs_json FROM decision_records").fetchall()
    assert decisions and all(d[0].startswith("dr_") and json.loads(d[1]) for d in decisions)
    floors = sorted(json.loads(r[0]).get("floor_lane") for r in conn.execute(
        "SELECT payload_json FROM project_folds"))
    assert floors == ["local_only", "private"]
    arts = {r["kind"]: r for r in conn.execute(
        "SELECT * FROM artifacts WHERE artifact_id NOT LIKE 'ar_mm_%'")}
    assert set(arts) == {"knowledge_doc", "memory_map"}  # preference -> MEMORY_MAP, never RULE
    assert (arts["memory_map"]["privacy_lane"], arts["memory_map"]["bucket"]) == (
        "private", "work_confidential")
    assert arts["knowledge_doc"]["privacy_lane"] == "local_only"
    projects = {a["project_key"] for a in arts.values()}
    assert len(projects) == 1 and next(iter(projects)).startswith("demo")
    rows = conn.execute("SELECT * FROM sink_outbox").fetchall()
    assert len(rows) == 1 and out["compile"]["artifacts"]["held_private"] == 1  # no private sink
    row = rows[0]
    assert (row["route_id"], row["sink_id"], row["privacy_lane"]) == (
        "team-docs", "jsonl_bundle", "local_only")
    envelope = ObjectStore(conn, paths.objects_dir).get_json(row["payload_hash"])
    assert envelope["schema"] == "delivery.v1" and envelope["route_id"] == "team-docs"
    assert {k: envelope[k] for k in ("artifact_id", "version", "bucket", "lane")} == {
        "artifact_id": row["artifact_id"], "version": 1, "bucket": "general_dev",
        "lane": "local_only"}
    assert out["verify"]["invariants"]["I6"]["ok"]  # route-aware idempotency key


def _fake_records() -> list[dict[str, Any]]:
    return [
        {"seq": 0, "locator": "L0", "role": "user", "author": "human_typed",
         "text": "please run the failing deploy script again", "ts": "2026-01-01T00:00:00Z",
         "meta": {"model": "model-x"}},
        {"seq": 1, "locator": "L1", "role": "tool", "author": "tool_result",
         "text": "deploy failed with exit code 2", "ts": "2026-01-01T00:00:01Z",
         "meta": {"tool": "Bash", "command": "make deploy", "exit_code": 2, "path": "Makefile",
                  "model": "model-x"}},
    ]


class FakeAdapter:
    """Synthetic adapter: one readable chat, one unreadable entry, and a wrapper link."""

    from aitopsy.domain.source import SourceDescriptor

    descriptor = SourceDescriptor("fake_src", "Fake", "cli")

    def __init__(self, root: Path) -> None:
        self.root = root

    def discover(self, roots: Any) -> list[Any]:
        from aitopsy.domain.source import StoreCandidate, StoreStatus

        return [StoreCandidate("fake-store", "fake_src", str(self.root), "jsonl_dir",
                               StoreStatus.READY, 10)]

    def fingerprint(self, candidate: Any) -> Any:
        from aitopsy.domain.source import SchemaMatch

        return SchemaMatch("fake_src", "1", "fp", 1.0, True)

    def snapshot_spec(self, candidate: Any, target_dir: str) -> Any:
        from aitopsy.domain.source import SnapshotMethod, SnapshotSpec

        return SnapshotSpec(candidate.store_id, SnapshotMethod.FILE_COPY, candidate.path,
                            target_dir)

    def take_snapshot(self, spec: Any) -> Any:
        from aitopsy.domain.source import Snapshot

        return Snapshot("snap-fake", spec.store_id, spec.method, spec.source_path, "d" * 64,
                        10, "2026-01-01T00:00:00Z")

    def manifest(self, snap: Any) -> Any:
        from aitopsy.domain.source import ChatManifest, NativeChatRef

        chats = tuple(NativeChatRef(snap.store_id, snap.snapshot_id, n, n, None, "/work/demo")
                      for n in ("chat-a", "wrap-a"))
        return ChatManifest(snap.snapshot_id, snap.store_id, "fake_src", chats,
                            "2026-01-01T00:00:00Z", unreadable=("broken-1",))

    def read_chat(self, snap: Any, ref: Any) -> Iterator[dict[str, Any]]:
        records = _fake_records()
        if ref.native_id == "wrap-a":
            records = [{**r, "text": r["text"] + " (wrapped view)"} for r in records]
        yield from records

    def links(self, snap: Any) -> list[dict[str, Any]]:
        return [{"src_native_id": "wrap-a", "dst_native_id": "chat-a", "kind": "wrapper",
                 "evidence": {}}]


def test_ingest_persists_meta_links_and_unreadable_entries(tmp_path: Path) -> None:
    from aitopsy.board import ledger
    from aitopsy.pipeline import freeze_and_seed, ingest

    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    conn = open_board(paths.board_path)
    root = tmp_path / "src"
    root.mkdir()
    cfg = AitopsyConfig()
    ledger.create_run(conn, "ri")
    result = ingest(conn, paths, cfg, roots=[root], adapters={"fake_src": FakeAdapter(root)},
                    run_id="ri")
    seeded = freeze_and_seed(conn, "ri", result, cfg)
    conv = conn.execute("SELECT * FROM conversations WHERE native_id = 'chat-a'").fetchone()
    assert (conv["harness"], conv["model"]) == ("fake_src", "model-x")
    metas = [json.loads(r[0]) for r in conn.execute(
        "SELECT meta_json FROM events WHERE conv_id = ? ORDER BY turn_index", (conv["conv_id"],))]
    expected_bash = {"tool": "Bash", "command": "make deploy", "exit_code": 2, "path": "Makefile"}
    assert any(
        m.items() >= expected_bash.items()
        and m.get("invocation_kind") == "builtin_tool"
        and m.get("tool_name") == "Bash"
        for m in metas
    )
    # The explicit wrapper link collapses the drifted wrapper onto chat-a (one session).
    assert result.links == 1 and result.collapsed_links == 1 and len(result.conversations) == 1
    assert "EXCLUDED_DUPLICATE_LINEAGE" not in seeded
    assert len(json.loads(conv["metadata_json"])["source_conv_ids"]) == 2
    edge = conn.execute("SELECT dst_id FROM edges WHERE kind = 'wrapper'").fetchone()
    assert edge is not None and edge[0] == conv["conv_id"]
    unreadable = conn.execute(
        "SELECT s.state, s.reason FROM segment_ledger s JOIN conversations v "
        "ON v.conv_id = s.conv_id WHERE v.native_id = 'broken-1'").fetchone()
    assert tuple(unreadable) == ("UNPARSEABLE", "unreadable manifest entry")
    assert ledger.accounting(conn, "ri").unaccounted_chats == 1  # only chat-a still owed
    conn.close()
