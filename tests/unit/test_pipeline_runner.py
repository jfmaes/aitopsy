"""plan_run -> execute_run -> verify on synthetic stores, the pull queue, and the FN audit."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceBackend, InferenceRequest, InferenceResponse
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import MissingDependencyError, VerificationError
from aitopsy.evidence import open_projection
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    first_words,
    parse_data_block,
    plan_run,
    resolve_span_for_show,
    run_false_negative_audit,
    submit_work,
    top_terms,
    verify_state,
)
from aitopsy.pipeline.triage import UnitView

SESSION_A = "aaaaaaaa-0000-4000-8000-000000000001"
SESSION_B = "bbbbbbbb-0000-4000-8000-000000000002"
LONG = [
    ("user", "The test suite fails on import, please fix the loader in src/demo/config.py"),
    ("assistant", "I will run uv run pytest -q to reproduce the failure first."),
    ("tool", "ImportError: cannot import name load_config from demo.settings"),
    ("assistant", "The function load_config moved; I updated the import in src/demo/config.py "
                  "accordingly."),
    ("user", "ok, also keep the retries setting in pyproject.toml unchanged please"),
    ("assistant", "Understood, retries stays at three in pyproject.toml."),
    ("tool", "collected 12 items, 12 passed in 0.4s"),
    ("assistant", "All tests pass now with uv run pytest -q."),
    ("user", "no, that is wrong, the ImportError still fails when I run uv run pytest -q "
             "--maxfail=1"),
    ("assistant", "You are right, the cache module also imports load_config from demo.settings."),
    ("tool", "ImportError: cannot import name load_config from demo.settings"),
    ("user", "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."),
]
SHORT = [
    ("user", "What does the acronym YAML stand for again"),
    ("assistant", "YAML stands for YAML Ain't Markup Language, a recursive acronym."),
    ("user", "Cool, and is indentation significant in YAML documents"),
    ("assistant", "Yes, indentation defines structure in YAML documents."),
]
HEAD_QUOTE = "The function load_config moved; I updated the import in src/demo/config.py"
TAIL_QUOTE = "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."


def _session(path: Path, session: str, dialog: list[tuple[str, str]]) -> None:
    rows = []
    for i, (role, text) in enumerate(dialog):
        content: Any = [{"type": "tool_result", "content": text}] if role == "tool" else text
        rows.append({
            "type": "assistant" if role == "assistant" else "user", "uuid": f"{session[:8]}-{i}",
            "sessionId": session, "timestamp": f"2026-01-02T10:{i:02d}:00Z", "cwd": "/work/demo",
            "message": {"role": "assistant" if role == "assistant" else "user", "content": content},
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, AppPaths, Path]]:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-demo"
    _session(proj / f"{SESSION_A}.jsonl", SESSION_A, LONG)
    _session(proj / f"{SESSION_B}.jsonl", SESSION_B, SHORT)
    _session(home / ".claude" / "projects" / "-work-copy" / "copy-b.jsonl", "copy-b", SHORT)
    (proj / "empty-c.jsonl").write_text(
        json.dumps({"type": "summary", "summary": "Session title only"}) + "\n", encoding="utf-8")
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, home
    conn.close()


def _unit_disposition(unit: dict[str, Any], *, lazy: bool = False) -> dict[str, Any]:
    texts = {t["turn"]: t["text"] for t in unit["turns"]}
    turn = unit["tail_challenge"]["turn"]
    disp: dict[str, Any] = {
        "unit": unit["unit"],
        "tail_receipt": {"turn": turn, "first_words": first_words(texts[turn])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "work on the request", "outcome": "resolved"}],
    }
    joined = "\n".join(texts.values())
    if "load_config" in joined:
        cands = [{"kind": "knowledge_doc", "claim": "`load_config` moved out of demo.settings; "
                  "fix imports in src/demo/config.py", "quote": HEAD_QUOTE,
                  "span_ref": "x:0-0#0-1@00000000", "anchors": ["load_config"]}]
        if not lazy and TAIL_QUOTE in joined:
            cands.append({"kind": "rule", "claim": "Run `uv run pytest -q --maxfail=1` before "
                          "claiming the loader fix is done", "quote": TAIL_QUOTE,
                          "span_ref": "x:0-0#0-1@00000000", "anchors": ["--maxfail=1"]})
        return {**disp, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "candidates": cands}
    rows = tuple((t["turn"], t["author"], t["text"]) for t in unit["turns"])
    view = UnitView(unit["conv_id"], unit["segment_idx"], unit["turn_start"],
                    unit["turn_end"] + 1, rows)
    return {**disp, "state": "MAPPED_NO_SIGNAL", "knowledge_verdict": "NO_SIGNAL",
            "gist_terms": top_terms(view, 3)}


def honest_submission(data: dict[str, Any], *, lazy: bool = False) -> dict[str, Any]:
    return {"schema": "map.v1",
            "dispositions": [_unit_disposition(u, lazy=lazy) for u in data["units"]]}


class MockBackend:
    backend_id = "mock-local"
    lane = PrivacyLane.PRIVATE
    context_window = 200_000

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        self.calls[request.response_schema] += 1
        if request.response_schema == "audit.v1":
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"})
        if request.response_schema == "fold.v1":
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": "bogus"})
        data = parse_data_block(request.messages[1]["content"])
        return InferenceResponse(request.cache_key, honest_submission(data))


def test_plan_run_freezes_full_denominator_and_seeds_exclusions(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    acct = plan["accounting"]
    assert acct["chats_total"] == 4 and plan["ingest"]["projected_turns"] >= len(LONG) + 4
    states = acct["segment_states"]
    assert states.get("EXCLUDED_EMPTY") == 1
    assert sum(n for s, n in states.items() if s.startswith("EXCLUDED_DUPLICATE")) == 1
    assert states.get("PENDING") == 2 and acct["UNACCOUNTED"] == 4  # 2 chats + 2 segments
    assert plan["estimates"]["packs"] == 1 and plan["estimates"]["units"] == 2
    quick = verify_state(conn, paths, AitopsyConfig(), run_id=plan["run_id"])
    assert not quick["ok"] and not quick["invariants"]["I1"]["ok"]
    with pytest.raises(VerificationError):
        verify_state(conn, paths, AitopsyConfig(), level="quick", raise_on_failure=True)
    assert not any(Path(r).resolve() == Path.home().resolve() for r in json.loads(
        conn.execute("SELECT plan_json FROM runs").fetchone()[0])["roots"])


def test_execute_run_without_backend_is_tier0_or_dependency_error(env) -> None:
    conn, paths, home = env
    plan = plan_run(conn, paths, AitopsyConfig(), roots=[home])
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=plan["plan_id"])
    assert out["status"] == "TIER0_ONLY" and out["tier0"]["llm_calls"] == 0
    endpoint = "http://" + "localhost" + ":8000/v1"
    cfg = config_from_mapping({"inference": {"mode": "openai_compat", "endpoint": endpoint}})
    with pytest.raises(MissingDependencyError):
        execute_run(conn, paths, cfg, plan_id=plan["plan_id"])


def test_execute_run_end_to_end_with_mock_backend(env) -> None:
    conn, paths, home = env
    cfg = AitopsyConfig()
    plan = plan_run(conn, paths, cfg, roots=[home])
    backend = MockBackend()
    assert isinstance(backend, InferenceBackend)
    out = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert out["verify"]["level"] == "all" and out["verify"]["accounting"]["UNACCOUNTED"] == 0
    assert all(inv["ok"] for inv in out["verify"]["invariants"].values())
    assert out["map"]["accepted_packs"] == 1 and backend.calls["map.v1"] == 1
    assert out["audits"][0]["sampled"] == 1 and out["audits"][0]["misses"] == 0
    assert out["fold"]["ops"] == {"ADD_DECISION": 2}  # bogus LLM fold -> deterministic fallback
    artifacts = conn.execute("SELECT * FROM artifacts").fetchall()
    assert len(artifacts) == 2 and {a["status"] for a in artifacts} == {"VERIFIED"}
    rows = conn.execute("SELECT * FROM sink_outbox ORDER BY outbox_id").fetchall()
    assert len(rows) == 2 and all(len(r["idempotency_key"]) == 64 for r in rows)
    assert {r["sink_id"] for r in rows} == {"markdown_vault"}
    ref = conn.execute("SELECT span_ref FROM artifact_evidence LIMIT 1").fetchone()[0]
    shown = resolve_span_for_show(paths, ref)
    assert shown["verified"] and shown["text"] in (HEAD_QUOTE, TAIL_QUOTE)
    full = verify_state(conn, paths, cfg, run_id=out["run_id"], level="all")
    assert full["ok"] and full["accounting"]["UNACCOUNTED"] == 0
    again = execute_run(conn, paths, cfg, plan_id=plan["plan_id"], backend=backend)
    assert again["status"] == "COMPLETED" and backend.calls["map.v1"] == 1


LOCAL_WORKERS = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}


def test_claim_submit_pull_worker_and_lazy_tail_reslice(env) -> None:
    conn, paths, home = env
    cfg = config_from_mapping(LOCAL_WORKERS)
    plan = plan_run(conn, paths, cfg, roots=[home])
    work = claim_work(conn, paths, cfg, worker_id="agent-1", run_id=plan["run_id"])
    assert work is not None and len(work["units"]) == 2 and work["schema"] == "map.v1"
    data = parse_data_block(work["messages"][1]["content"])
    assert data == work["payload"]
    lazy = honest_submission(data, lazy=True)
    lazy["dispositions"][0]["tail_receipt"]["first_words"] = "nothing to see here at all ok"
    # Exercise the all-or-nothing option here so this fixture retries both siblings
    # together before testing the separate tail lease and duplicate submission.
    with pytest.raises(VerificationError) as err:
        submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission=lazy,
                    isolate_partial=False)
    assert err.value.details["released_to"] == "RETRY_PENDING"
    work = claim_work(conn, paths, cfg, worker_id="agent-1", run_id=plan["run_id"])
    lazy = honest_submission(parse_data_block(work["messages"][1]["content"]), lazy=True)
    done = submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission=lazy)
    assert done["accepted"] and len(done["resliced"]) == 1 and len(done["tail_packs"]) == 1
    dup = submit_work(conn, paths, cfg, lease_id=work["lease_id"], submission=lazy)
    assert dup["duplicate"]
    tail = claim_work(conn, paths, cfg, worker_id="agent-2", run_id=plan["run_id"])
    tail_data = parse_data_block(tail["messages"][1]["content"])
    assert tail_data["kind"] == "map_tail" and tail_data["units"][0]["turn_start"] == 8
    sub = honest_submission(tail_data)
    sub["dispositions"][0]["candidates"] = sub["dispositions"][0]["candidates"][1:]
    assert submit_work(conn, paths, cfg, lease_id=tail["lease_id"], submission=sub)["accepted"]
    assert claim_work(conn, paths, cfg, worker_id="agent-2", run_id=plan["run_id"]) is None
    assert ledger.accounting(conn, plan["run_id"]).unaccounted == 0


def _audit_board(tmp_path: Path, n: int) -> tuple[sqlite3.Connection, str]:
    conn = open_board(tmp_path / "audit" / "blackboard.sqlite")
    with immediate(conn):
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl', 'READY', 'now')")
        conn.executemany(
            "INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
            "VALUES (?, 'st1', ?, 10)", [(f"n{i:02d}", f"n{i:02d}") for i in range(n)])
    ledger.create_run(conn, "ra")
    ledger.freeze_run(conn, "ra", [(f"n{i:02d}", 10) for i in range(n)])
    for i in range(n):
        ledger.transition_segment(conn, "ra", f"n{i:02d}", 0, ledger.LedgerState.MAPPED_NO_SIGNAL)
    return conn, "ra"


def test_false_negative_audit_requeues_misses_and_escalates(tmp_path: Path) -> None:
    conn, run_id = _audit_board(tmp_path, 40)
    proj = open_projection(None)
    clean = run_false_negative_audit(conn, proj, run_id, rate=0.05, seed="s",
                                     judge=lambda view: (False, {"why": "clean"}))
    assert clean["sampled"] == 2 and clean["misses"] == 0 and not clean["escalated_strata"]
    conn.close()
    conn, run_id = _audit_board(tmp_path / "b", 40)
    out = run_false_negative_audit(conn, proj, run_id, rate=0.05, seed="s",
                                   judge=lambda view: (True, {"why": "missed anchors"}))
    assert out["misses"] == out["audited"] == len(out["requeued"]) == 2 + 8
    assert out["escalated_strata"]["st1|short"]["rate"] == pytest.approx(0.2)
    assert out["escalation_samples"] == 8
    pending = conn.execute(
        "SELECT COUNT(*) FROM segment_ledger WHERE run_id = ? AND state = 'PENDING'", (run_id,)
    ).fetchone()[0]
    assert pending == 10
    conn.close()
