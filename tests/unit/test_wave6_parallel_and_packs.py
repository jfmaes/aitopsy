"""Wave 6C tests: parallel 4-slot map loop, partial-pack isolation, C6 acronyms/numbers,
audit escalation balance, lane-aware compile, and finalized quarantined_units."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import VerificationError
from aitopsy.evidence import open_projection
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    first_words,
    parse_data_block,
    plan_run,
    run_false_negative_audit,
    submit_work,
    top_terms,
)
from aitopsy.pipeline.audit import _filter_escalated_strata
from aitopsy.pipeline.compile import compile_run
from aitopsy.pipeline.parallel_map import submit_pack_result
from aitopsy.pipeline.prompts import AUDIT_RULES, PROMPT_VERSIONS, airlock_for
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import validate_submission

LONG = [
    ("user", "The test suite fails on import, please fix the loader in src/demo/config.py"),
    ("assistant", "I will run uv run pytest -q to reproduce the failure first."),
    ("tool", "ImportError: cannot import name load_config from demo.settings"),
    ("assistant", "The function load_config moved; I updated the import in src/demo/config.py."),
    ("user", "no, that is wrong, the ImportError still fails when running uv run pytest -q"),
    ("assistant", "The cache module also imports load_config from demo.settings directly."),
    ("user", "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."),
]
SHORT = [
    ("user", "What does the acronym YAML stand for again"),
    ("assistant", "YAML stands for YAML Ain't Markup Language, a recursive acronym."),
    ("user", "Cool, and is indentation significant in YAML documents"),
    ("assistant", "Yes, indentation defines structure in YAML documents."),
]
HEAD_QUOTE = "The function load_config moved; I updated the import in src/demo/config.py."
TAIL_QUOTE = "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."


def _write_session(path: Path, session: str, dialog: list[tuple[str, str]], cwd: str) -> None:
    rows = []
    for i, (role, text) in enumerate(dialog):
        content: Any = [{"type": "tool_result", "content": text}] if role == "tool" else text
        rows.append({
            "type": "assistant" if role == "assistant" else "user",
            "uuid": f"{session}-{i}",
            "sessionId": session,
            "timestamp": f"2026-01-02T10:{i:02d}:00Z",
            "cwd": cwd,
            "message": {"role": "assistant" if role == "assistant" else "user", "content": content},
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _honest_disp(unit: dict[str, Any]) -> dict[str, Any]:
    texts = {t["turn"]: t["text"] for t in unit["turns"]}
    turn = unit["tail_challenge"]["turn"]
    base: dict[str, Any] = {
        "unit": unit["unit"],
        "tail_receipt": {"turn": turn, "first_words": first_words(texts[turn])},
        "episodes": [{
            "turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
            "intent": "resolve request", "outcome": "resolved",
        }],
    }
    joined = "\n".join(texts.values())
    if "load_config" in joined:
        cands = [{
            "kind": "knowledge_doc",
            "claim": "`load_config` moved out of demo.settings; update src/demo/config.py",
            "quote": HEAD_QUOTE, "span_ref": "x:0-0#0-1@00000000", "anchors": ["load_config"],
        }]
        if TAIL_QUOTE in joined:
            cands.append({
                "kind": "rule",
                "claim": "Run `uv run pytest -q --maxfail=1` before saying the loader is fixed",
                "quote": TAIL_QUOTE, "span_ref": "x:0-0#0-1@00000000", "anchors": ["--maxfail=1"],
            })
        return {
            **base, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "candidates": cands,
        }
    rows = tuple((t["turn"], t["author"], t["text"]) for t in unit["turns"])
    view = UnitView(unit["conv_id"], unit["segment_idx"], unit["turn_start"],
                    unit["turn_end"] + 1, rows)
    return {
        **base, "state": "MAPPED_NO_SIGNAL", "knowledge_verdict": "NO_SIGNAL",
        "gist_terms": top_terms(view, 3),
    }


def _setup_board(tmp_path: Path, sessions: list[tuple[str, list[tuple[str, str]], str]]
                 ) -> tuple[sqlite3.Connection, AppPaths, Path]:
    home = tmp_path / "home"
    for idx, (sid, dialog, cwd) in enumerate(sessions):
        _write_session(home / ".claude" / "projects" / f"-proj-{idx}" / f"{sid}.jsonl",
                       sid, dialog, cwd)
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    return conn, paths, home


class _ParallelSleepingBackend:
    backend_id = "spark-4x"
    lane = PrivacyLane.PRIVATE
    context_window = 200_000

    def __init__(self, delay_s: float = 0.08) -> None:
        self.delay_s = delay_s
        self._lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.calls: Counter[str] = Counter()

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "audit.v1":
            with self._lock:
                self.calls["audit.v1"] += 1
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"},
                                     input_tokens=10, output_tokens=5, cost_usd=0.001)
        if request.response_schema == "fold.v1":
            with self._lock:
                self.calls["fold.v1"] += 1
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": []})
        with self._lock:
            self.calls["map.v1"] += 1
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            time.sleep(self.delay_s)
            data = parse_data_block(request.messages[1]["content"])
            payload = {"schema": "map.v1",
                       "dispositions": [_honest_disp(u) for u in data["units"]]}
            return InferenceResponse(request.cache_key, payload,
                                     input_tokens=100, output_tokens=20, cost_usd=0.01)
        finally:
            with self._lock:
                self.inflight -= 1


def test_parallel_slots_overlap_and_thread_safe_charging(tmp_path: Path) -> None:
    sessions = [(f"aaaaaaaa-0000-4000-8000-00000000000{i}", LONG, f"/work/p{i}")
                for i in range(4)]
    conn, paths, home = _setup_board(tmp_path, sessions)
    try:
        cfg = config_from_mapping({"inference": {"standard_slots": 4}})
        plan = plan_run(conn, paths, cfg, roots=[home])
        assert plan["estimates"]["packs"] == 4
        backend = _ParallelSleepingBackend(delay_s=0.08)
        out = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], backend=backend)
        assert out["status"] == "COMPLETED", out["verify"]["violations"]
        assert out["verify"]["ok"] and out["quarantined_units"] == 0
        assert backend.calls["map.v1"] == 4
        assert backend.max_inflight >= 2
        assert out["usage"]["tokens_spent"] == 480
        assert out["usage"]["cost_spent_usd"] == pytest.approx(0.04)
    finally:
        conn.close()


class _PartialPackBackend:
    backend_id = "partial-mock"
    lane = PrivacyLane.PRIVATE
    context_window = 200_000

    def __init__(self, *, heal_on_retry: bool) -> None:
        self.heal_on_retry = heal_on_retry
        self.seen_pack_units: list[list[str]] = []

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "audit.v1":
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"})
        if request.response_schema == "fold.v1":
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": []})
        data = parse_data_block(request.messages[1]["content"])
        units = data["units"]
        self.seen_pack_units.append([u["unit"] for u in units])
        disps = []
        for u in units:
            disp = _honest_disp(u)
            is_short = disp["knowledge_verdict"] == "NO_SIGNAL"
            if is_short and (len(units) > 1 or not self.heal_on_retry):
                disp["tail_receipt"]["first_words"] = "corrupted tail receipt words"
            disps.append(disp)
        return InferenceResponse(request.cache_key, {"schema": "map.v1", "dispositions": disps})


def test_partial_pack_commits_healthy_unit_and_isolates_failing_unit(tmp_path: Path) -> None:
    sessions = [
        ("aaaaaaaa-0000-4000-8000-000000000010", LONG, "/work/shared"),
        ("bbbbbbbb-0000-4000-8000-000000000011", SHORT, "/work/shared"),
    ]
    conn, paths, home = _setup_board(tmp_path / "heal", sessions)
    try:
        cfg = AitopsyConfig()
        plan = plan_run(conn, paths, cfg, roots=[home])
        assert plan["estimates"]["packs"] == 1
        backend = _PartialPackBackend(heal_on_retry=True)
        out = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], backend=backend)
        assert out["status"] == "COMPLETED", out["verify"]["violations"]
        assert out["quarantined_units"] == 0
        assert out["map"]["partial_packs"] == 1 and out["map"]["isolated_units"] == 1
        assert len(backend.seen_pack_units) == 2
        assert len(backend.seen_pack_units[0]) == 2 and len(backend.seen_pack_units[1]) == 1
        packs = conn.execute(
            "SELECT state, units_json FROM work_packs ORDER BY created_at"
        ).fetchall()
        assert len(packs) == 2 and all(p["state"] == "DONE" for p in packs)
    finally:
        conn.close()

    conn2, paths2, home2 = _setup_board(tmp_path / "quarantine", sessions)
    try:
        plan2 = plan_run(conn2, paths2, AitopsyConfig(), roots=[home2])
        backend2 = _PartialPackBackend(heal_on_retry=False)
        out2 = execute_run(conn2, paths2, AitopsyConfig(), plan_id=plan2["plan_id"],
                           backend=backend2)
        assert out2["status"] == "COMPLETED", out2["verify"]["violations"]
        assert out2["quarantined_units"] == 1
        states = dict(conn2.execute(
            "SELECT state, COUNT(*) FROM segment_ledger WHERE run_id = ? GROUP BY state",
            (plan2["run_id"],),
        ).fetchall())
        assert states == {"MAPPED_SIGNAL": 1, "QUARANTINED": 1}
    finally:
        conn2.close()


def test_single_unit_pack_still_raises_verification_error(tmp_path: Path) -> None:
    conn, paths, home = _setup_board(
        tmp_path, [("aaaaaaaa-0000-4000-8000-000000000020", LONG, "/work/one")]
    )
    try:
        cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
        plan = plan_run(conn, paths, cfg, roots=[home])
        work = claim_work(conn, paths, cfg, worker_id="w1", run_id=plan["run_id"])
        assert work is not None and len(work["units"]) == 1
        data = parse_data_block(work["messages"][1]["content"])
        bad = {"schema": "map.v1", "dispositions": [_honest_disp(data["units"][0])]}
        bad["dispositions"][0]["tail_receipt"]["first_words"] = "wrong opening words"
        with pytest.raises(VerificationError) as err:
            submit_pack_result(conn, paths, cfg, lease_id=work["lease_id"], submission=bad)
        assert err.value.details["released_to"] == "RETRY_PENDING"
        with pytest.raises(VerificationError):
            claim2 = claim_work(conn, paths, cfg, worker_id="w1", run_id=plan["run_id"])
            assert claim2 is not None
            submit_work(conn, paths, cfg, lease_id=claim2["lease_id"], submission=bad)
    finally:
        conn.close()


def test_c6_gist_accepts_acronyms_and_numeric_codes() -> None:
    turns = (
        (0, "human_typed", "Wait, what are RFC 2324 and HTTP 418?"),
        (1, "assistant", "RFC 2324 defines HTTP 418 I'm a teapot as an April Fools spec."),
    )
    view = UnitView("cv-rfc", 0, 0, 2, turns, "demo", "local_only")
    extracted = set(top_terms(view, 20))
    assert {"rfc", "2324", "http", "418"} <= extracted
    sub = {
        "schema": "map.v1",
        "pack_id": "pk_rfc",
        "dispositions": [{
            "unit": view.unit_id,
            "state": "MAPPED_NO_SIGNAL",
            "knowledge_verdict": "NO_SIGNAL",
            "tail_receipt": {"turn": 1, "first_words": first_words(turns[1][2])},
            "gist_terms": ["RFC 2324", "HTTP 418"],
            "episodes": [{"turn_start": 0, "turn_end": 1, "intent": "ask spec",
                          "outcome": "resolved"}],
        }],
    }
    res = validate_submission(sub, [view], pack_id="pk_rfc")
    assert res.ok, res.violations


def test_audit_avoids_single_sample_escalation_and_prompt_updated(tmp_path: Path) -> None:
    assert PROMPT_VERSIONS["audit.v1"] == "audit.v1/p2"
    assert "concrete reusable technical fix" in AUDIT_RULES
    assert "trivial Q&A" in AUDIT_RULES
    cfg_no_sec = config_from_mapping({"privacy": {"parameterize_secrets": False}})
    gate = airlock_for(cfg_no_sec, destination="d", lane=PrivacyLane.PRIVATE, project="p")
    assert gate.secrets is False

    conn = open_board(tmp_path / "audit.sqlite")
    try:
        with immediate(conn):
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl', 'READY', 'now')"
            )
            for i in range(10):
                conn.execute(
                    "INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                    "VALUES (?, 'st1', ?, 10)", (f"c{i}", f"c{i}")
                )
        ledger.create_run(conn, "r-aud")
        ledger.freeze_run(conn, "r-aud", [(f"c{i}", 10) for i in range(10)])
        for i in range(10):
            ledger.transition_segment(conn, "r-aud", f"c{i}", 0, LedgerState.MAPPED_NO_SIGNAL)
        proj = open_projection(None)
        out = run_false_negative_audit(
            conn, proj, "r-aud", rate=0.05, seed="s",
            judge=lambda v: (True, {"why": "single miss"}),
        )
        assert out["sampled"] == 1 and out["misses"] == 1
        assert out["escalated_strata"] == {} and out["escalation_samples"] == 0
        assert _filter_escalated_strata(conn, "r-aud", {"st1|short": 0.9}) == {}
    finally:
        conn.close()


def test_compile_is_lane_aware_for_hosts(tmp_path: Path) -> None:
    from aitopsy.domain.evidence import SpanRef

    def _run_case(sub: str, lane: str) -> tuple[dict[str, Any], str]:
        sub_dir = tmp_path / sub
        conn = open_board(sub_dir / "board.sqlite")
        paths = resolve_paths(state_dir=sub_dir / "state", config=sub_dir / "cfg.toml", env={})
        try:
            with immediate(conn):
                conn.execute(
                    "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                    "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl', 'READY', 'now')"
                )
                conn.execute(
                    "INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                    "project_key, privacy_lane) VALUES ('c1', 'st1', 'c1', 1, 'proj', ?)",
                    (lane,),
                )
            ledger.create_run(conn, "r-cmp")
            ledger.freeze_run(conn, "r-cmp", [("c1", 1)])
            ledger.transition_segment(conn, "r-cmp", "c1", 0, LedgerState.MAPPED_SIGNAL)
            text = "ssh db.internal works"
            ref = SpanRef.from_text("c1", 0, 0, text, 0, len(text)).format()
            proj = open_projection(paths.state_dir / "projection.sqlite")
            try:
                with immediate(proj):
                    proj.execute(
                        "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                        "span_ref, project_id, privacy_lane, source_revision, policy_version, text)"
                        " VALUES ('ev1', 'c1', 0, 'human_typed', ?, 'proj', ?, 'rev1', 'v1', ?)",
                        (ref, lane, text),
                    )
            finally:
                proj.close()
            with immediate(conn):
                conn.execute(
                    "INSERT INTO decision_records (decision_id, project_key, status, statement, "
                    "span_refs_json, created_at) VALUES ('dr_1', 'proj', 'ACTIVE', "
                    "'Use ssh db.internal for staging', ?, 'now')",
                    (json.dumps([ref]),),
                )
                conn.execute(
                    "INSERT INTO project_folds (run_id, project_key, seq, op_kind, new_id, "
                    "payload_json, created_at) VALUES ('r-cmp', 'proj', 0, 'ADD_DECISION', "
                    "'dr_1', ?, 'now')",
                    (json.dumps({"candidate_ids": [], "floor_lane": lane}),),
                )
            cfg = config_from_mapping({
                "privacy": {"default_lane": "local_only", "allow_cloud_egress": True,
                            "parameterize_hosts": False}
            })
            out = compile_run(conn, paths, cfg, "r-cmp", {"verdicts": {}})
            row = conn.execute("SELECT body_hash FROM artifacts LIMIT 1").fetchone()
            body = ObjectStore(conn, paths.objects_dir).get_text(row[0]) if row else ""
            return out, body
        finally:
            conn.close()

    cloud_out, cloud_body = _run_case("cloud_case", "cloud")
    assert cloud_out["artifacts"].get("blocked_secret", 0) == 0
    assert cloud_out["artifacts"].get("compiled") == 1 and "db.internal" not in cloud_body
    local_out, local_body = _run_case("local_case", "local_only")
    assert local_out["artifacts"].get("compiled") == 1
    assert local_out["artifacts"].get("blocked_secret", 0) == 0 and "db.internal" in local_body
