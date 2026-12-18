"""Regression tests covering 4-eyes Gate #1 findings (H1-H2, M1-M6, L1-L11)."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import ledger, outbox
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.run_work import run_plan
from aitopsy.config import config_from_mapping
from aitopsy.domain import backend as dom
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import open_projection
from aitopsy.inference.openai_compat import BackendRejectedError, OpenAICompatBackend
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import budget
from aitopsy.pipeline.anchors import locate_quote_with_tier, receipt_matches
from aitopsy.pipeline.audit import backend_judge, run_false_negative_audit
from aitopsy.pipeline.compile import compile_run
from aitopsy.pipeline.pack_builder import challenge_for
from aitopsy.pipeline.prompts import build_map_request
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import validate_submission
from aitopsy.sinks import sync_outbox
from aitopsy.sinks.routing import SinkRoute
from aitopsy.snapshot.jsonl_freeze import _prior_frozen_index

HT, AS, PACK = "human_typed", "assistant", "pack-gate1"


@contextlib.contextmanager
def _serve(srv: ThreadingHTTPServer) -> Iterator[Any]:
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


@contextlib.contextmanager
def _env(tmp_path: Path) -> Iterator[tuple[Any, Any, Any]]:
    conn = open_board(tmp_path / "board.sqlite")
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    proj = open_projection(paths.state_dir / "projection.sqlite")
    try:
        yield conn, paths, proj
    finally:
        proj.close()
        conn.close()


def _view(turns: list[tuple[str, str]], *, cid: str = "cv-g1") -> UnitView:
    return UnitView(cid, 0, 0, len(turns), [(i, a, t) for i, (a, t) in enumerate(turns)],
                    "demo", "local_only", False)


def _disp(v: UnitView, quote: str, claim: str = "Always run `uv sync` cleanly") -> dict[str, Any]:
    ch = challenge_for(PACK, v)
    return {
        "unit": v.unit_id, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": ch.turn,
                         "first_words": " ".join(v.texts_by_turn()[ch.turn].split()[:8])},
        "episodes": [{"turn_start": 0, "turn_end": len(v.turns) - 1,
                      "intent": "setup", "outcome": "resolved"}],
        "candidates": [{"kind": "rule", "claim": claim, "quote": quote,
                        "span_ref": f"{v.conv_id}:0-0#0-1@00000000", "anchors": ["uv sync"]}],
        "gist_terms": [],
    }


def _seed(conn: Any, proj: Any, cid: str, text: str) -> str:
    ref = SpanRef.from_text(cid, 0, 0, text, 0, len(text)).format()
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO source_stores (store_id,adapter_id,root_path,kind,"
                     "status,discovered_at) VALUES ('s1','syn','fix','jsonl','READY','t')")
        conn.execute("INSERT INTO conversations (conv_id,store_id,native_id,turn_count,"
                     "project_key,privacy_lane) VALUES (?,'s1',?,1,'p','local_only')", (cid, cid))
    with immediate(proj):
        proj.execute("INSERT INTO projection_turns (event_id,conv_id,turn_index,author_kind,"
                     "span_ref,project_id,privacy_lane,source_revision,policy_version,text) "
                     "VALUES (?,?,0,'human_typed',?,'p','local_only','r','v',?)",
                     (f"e_{cid}", cid, ref, text))
    return ref


def test_h1_rejects_dash_padded_and_non_ascii_fabricated_quotes() -> None:
    v = _view([
        (HT, "Always run `uv sync` before checking config.yaml or running because docker compose."),
        (AS, "Verified setup steps cleanly across staging environment."),
    ])
    for fake in (
        "— — — — — — uv sync",
        "поддельный один два три четыре пять шесть config.yaml",
        "这 是 完 全 编 造 because docker compose",
    ):
        assert locate_quote_with_tier(v, fake) is None
        sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [_disp(v, fake)]}
        res = validate_submission(sub, [v], pack_id=PACK)
        assert not res.ok and any(x["check"] == "C3_quote" for x in res.violations)
    v_md = _view([
        (HT, "Always pass `--strict` when running **load_config** across staged [repos](x)."),
        (AS, "Verified `--strict` behavior across staging runs cleanly."),
    ], cid="cv-md2")
    found = locate_quote_with_tier(
        v_md, "Always pass --strict when running load_config across staged repos x"
    )
    assert found is not None and found[2] == "token_sep"
    tech_q = "uv sync here on /var/log/aitopsy/pipeline/validators.py?mode=ro&strict=1."
    v_t = _view([(HT, f"Always run {tech_q}"),
                 (AS, "Verified uv sync pipeline validators cleanly today.")], cid="cv-tech")
    assert validate_submission({"schema": "map.v1", "pack_id": PACK,
                                "dispositions": [_disp(v_t, tech_q)]}, [v_t], pack_id=PACK).ok
    res_s = validate_submission({"schema": "map.v1", "pack_id": PACK,
                                 "dispositions": [_disp(v_t, "Always run uv sync here")]},
                                [v_t], pack_id=PACK)
    assert any(x["check"] == "C3_quote" for x in res_s.violations)


def test_m1_cyrillic_tail_receipt_blocks_short_fake_and_allows_real_cyrillic() -> None:
    assert not receipt_matches("Здравствуйте API v2 работает", "Здравствуйте API v2 фальшивка")
    assert receipt_matches("Здравствуйте API v2 работает", "Здравствуйте API v2 работает")
    turns = [(HT, "Проверяем конфигурацию перед запуском сервиса на узле."),
             (AS, "Здравствуйте API v2 работает стабильно после перезапуска сервиса сегодня утром")]
    v = _view(turns, cid="cv-ru")
    ch = challenge_for(PACK, v)
    bad = _disp(v, "Проверяем конфигурацию перед запуском сервиса на узле", "Check service")
    bad["candidates"][0]["kind"] = "preference"
    ok_open = " ".join(v.texts_by_turn()[ch.turn].split()[:8])
    for words, should_fail in (("Здравствуйте API v2 фальшивка", True), (ok_open, False)):
        u_sub = {**bad, "tail_receipt": {"turn": ch.turn, "first_words": words}}
        viol = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [u_sub]},
                                   [v], pack_id=PACK).violations
        assert any(x["check"] == "C2_tail_receipt" for x in viol) is should_fail


def test_h2_compile_sanitizes_secret_crossing_title_boundary(tmp_path: Path) -> None:
    with _env(tmp_path) as (conn, paths, proj):
        tok = "sk-" + "Q" * 32
        stmt = "Prefer clean configuration steps in helper " + "x" * 24 + " " + tok
        # Give the synthetic decision exact support, including the boundary-spanning
        # canary. A rejected invented setting would never reach the renderer.
        assert stmt.index(tok) < 80 < len(stmt)
        ref = _seed(conn, proj, "c1", stmt)
        ledger.create_run(conn, "r1")
        ledger.freeze_run(conn, "r1", [("c1", 1)])
        ledger.transition_segment(conn, "r1", "c1", 0, LedgerState.MAPPED_SIGNAL)
        with immediate(conn):
            sql_d = ("INSERT INTO decision_records (decision_id,project_key,statement,status,"
                     "span_refs_json,created_at) VALUES ('d1','p',?,'ACTIVE',?,'t')")
            conn.execute(sql_d, (stmt, json.dumps([ref])))
            sql_f = ("INSERT INTO project_folds (run_id,project_key,seq,op_kind,new_id,"
                     "payload_json,created_at) VALUES ('r1','p',0,'ADD_DECISION','d1',?,'t')")
            conn.execute(sql_f, (json.dumps({"candidate_ids": []}),))
        cfg = config_from_mapping({"privacy": {"parameterize_secrets": True}})
        assert compile_run(conn, paths, cfg, "r1", {"verdicts": {}})["artifacts"]["compiled"] == 1
        title, bhash = conn.execute("SELECT title, body_hash FROM artifacts LIMIT 1").fetchone()
        assert "sk-" not in title and "QQQQ" not in title
        body = ObjectStore(conn, paths.objects_dir).get_text(bhash)
        assert "Prefer clean configuration steps" in body
        assert tok not in body and "QQQQ" not in body


def test_m5_l1_sync_wave_exception_leaves_no_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _env(tmp_path) as (conn, paths, _):
        store = ObjectStore(conn, paths.objects_dir)

        class _Sink:
            sink_id, thread_safe_http = "mem", True
            capabilities = dom.SinkCapabilities(upsert=True, retract=True, readback=True,
                                                lanes=(PrivacyLane.LOCAL_ONLY,))

            def _noop(self, *a: Any, **k: Any) -> Any:
                return None

            upsert = retract = lookup = verify = _noop

        cfg = config_from_mapping({
            "inference": {"standard_slots": 3}, "privacy": {"buckets": ["engineering"]},
        })
        route = SinkRoute("r1", _Sink(), (PrivacyLane.LOCAL_ONLY,), cfg.privacy,
                          buckets=("engineering",))
        for i in range(6):
            doc = {"artifact_id": f"a{i}", "version": 1, "kind": "rule", "project_key": "p",
                   "lane": "local_only", "bucket": "engineering", "route_id": "r1",
                   "title": f"T{i}", "body": f"Rule {i}"}
            outbox.enqueue(conn, "mem", f"a{i}", store.put_json(doc, kind="delivery"),
                           lane="local_only", route_id="r1")
        ok = ("committed", {"remote_id": "r", "content_hash": "h",
                            "detail": {}, "status": dom.ReceiptStatus.COMMITTED})
        monkeypatch.setattr("aitopsy.sinks.sync_engine._remote_op", lambda *a, **k: ok)
        calls, orig = 0, outbox.mark_committed

        def boom(*a: Any, **k: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("db-boom")
            return orig(*a, **k)

        monkeypatch.setattr(outbox, "mark_committed", boom)
        with pytest.raises(RuntimeError, match="db-boom"):
            sync_outbox(conn, paths, cfg, sinks=[route])
        q = "SELECT state, last_error FROM sink_outbox ORDER BY outbox_id"
        rows = conn.execute(q).fetchall()
        assert all(r[0] != "IN_FLIGHT" for r in rows)
        assert any("RuntimeError" in (r[1] or "") for r in rows)
        assert sum(1 for r in rows if r[0] == "PENDING") >= 3


def test_m6_parallel_audit_sliding_window_respects_budget(tmp_path: Path) -> None:
    with _env(tmp_path) as (conn, paths, proj):
        ledger.create_run(conn, "ra")
        convs = [(f"ca{i}", 1) for i in range(8)]
        for i, (cid, _) in enumerate(convs):
            _seed(conn, proj, cid, f"Run pytest {i}")
        ledger.freeze_run(conn, "ra", convs)
        for cid, _ in convs:
            ledger.transition_segment(conn, "ra", cid, 0, LedgerState.MAPPED_NO_SIGNAL)
        seen_calls = 0

        class _Be:
            backend_id, lane, context_window = "b1", PrivacyLane.LOCAL_ONLY, 32768

            def complete(self, req: dom.InferenceRequest) -> dom.InferenceResponse:
                nonlocal seen_calls
                seen_calls += 1
                pl = {"missed": False, "reason": "ok", "anchors": []}
                return dom.InferenceResponse(req.cache_key, pl, input_tokens=60, output_tokens=40)

        cfg = config_from_mapping({"inference": {"max_tokens_per_run": 150}})
        metered_be = budget.MeteredBackend(_Be(), conn, "ra", budget.BudgetCaps(max_tokens=150))
        aud = run_false_negative_audit(
            conn, proj, "ra", rate=1.0, seed="s",
            judge=backend_judge(cfg, metered_be, paths.cache_dir), auditor="t", workers=2,
        )
        assert aud["audited"] == 8 and seen_calls <= 4


def test_l4_l7_l9_misc_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []

    class _H(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
            bodies.append(json.loads(raw.decode("utf-8")))
            msg = {"role": "assistant", "content": "", "reasoning_content": 'Draft {"bad": 1} here'}
            out = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
            self.send_response(200)
            for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(out)))):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(out)

    with _serve(ThreadingHTTPServer(("127.0.0.1", 0), _H)) as srv:
        be = OpenAICompatBackend(f"http://127.0.0.1:{srv.server_port}/v1", model="m",
                                 extra_body={"stream": True, "response_format": "bad"})
        req = dom.InferenceRequest("h", "map.v1", "m", ({"role": "user", "content": "x"},), "{}")
        with pytest.raises(BackendRejectedError):
            be.complete(req)
        assert "stream" not in bodies[0]
        assert bodies[0]["response_format"]["type"] == "json_schema"
    snaps = tmp_path / "snaps"
    (snaps / "snap-1" / "files").mkdir(parents=True)
    (snaps / "snap-1" / "manifest.json").write_text(json.dumps({
        "store_id": "s1", "files": [{"rel": "a.jsonl", "inode": "bad", "byte_length": 10}],
    }), encoding="utf-8")
    assert _prior_frozen_index(snaps, "s1") == {}
    called: dict[str, Any] = {}

    def _fake_plan(*a: Any, **k: Any) -> Any:
        return lambda c, p, cfg, **kw: called.update(kw) or {"run_id": "r"}

    monkeypatch.setattr(importlib.import_module("aitopsy.commands.run_work"), "require", _fake_plan)
    paths = resolve_paths(state_dir=tmp_path / "st", config=tmp_path / "c.toml", env={})
    open_board(paths.board_path).close()
    ctx = argparse.Namespace(config=config_from_mapping({}), paths=paths)
    args = argparse.Namespace(preset="balanced", budget=None, roots=["", "  "], exclude=[])
    run_plan(args, ctx)
    assert called["roots"] is None
    v = _view([(HT, "First turn context"), (AS, "Second turn reply"), (HT, "Tail turn note")])
    req, _, _ = build_map_request(config_from_mapping({}), pack_id=PACK, kind="map", views=[v],
                                  destination="bench:x", lane=PrivacyLane.LOCAL_ONLY, model_id="m")
    body = req.messages[1]["content"].split("RULES")[0]
    assert body.index('"turn":') < body.index('"text":')
    assert '"is_tail_challenge": true' in body
    assert body.index('"turns":') < body.index('"tail_challenge":')


def test_parallel_delivery_reuses_slots_before_straggler_finishes(tmp_path, monkeypatch):
    from threading import Event

    with _env(tmp_path) as (conn, paths, _):
        store = ObjectStore(conn, paths.objects_dir)

        class _Sink:
            sink_id, thread_safe_http = "mem", True
            capabilities = dom.SinkCapabilities(upsert=True, retract=True, readback=True,
                                                lanes=(PrivacyLane.LOCAL_ONLY,))

        cfg = config_from_mapping({"inference": {"standard_slots": 2}})
        route = SinkRoute("r1", _Sink(), (PrivacyLane.LOCAL_ONLY,), cfg.privacy)
        for i in range(3):
            doc = {"artifact_id": f"a{i}", "project_key": "p", "lane": "local_only",
                   "route_id": "r1", "title": f"T{i}", "body": "Technical content"}
            outbox.enqueue(conn, "mem", f"a{i}", store.put_json(doc, kind="delivery"),
                           lane="local_only", route_id="r1")
        third_started = Event()

        def run(route, key, env, upsert):
            if env["artifact_id"] == "a0":
                assert third_started.wait(timeout=3)
            if env["artifact_id"] == "a2":
                third_started.set()
            return "committed", {"remote_id": "r", "content_hash": "h", "detail": {},
                                 "status": dom.ReceiptStatus.COMMITTED}

        monkeypatch.setattr("aitopsy.sinks.sync_engine._remote_op", run)
        result = sync_outbox(conn, paths, cfg, sinks=[route])
        assert [row["artifact_id"] for row in result["items"]] == ["a0", "a1", "a2"]
        assert result["committed"] == 3
