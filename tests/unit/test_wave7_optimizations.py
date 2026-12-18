"""Wave 7 tests: hardlink snapshots, HTTP keep-alive/extra_body, parallel ops."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import jobs, ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import open_projection
from aitopsy.inference.openai_compat import OpenAICompatBackend
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.audit import backend_judge, run_false_negative_audit
from aitopsy.pipeline.compile import compile_run
from aitopsy.pipeline.fold import backend_proposer, fold_run
from aitopsy.pipeline.parallel_map import prepare_pack_request
from aitopsy.snapshot._common import remove_tree
from aitopsy.snapshot.jsonl_freeze import freeze_path


@contextlib.contextmanager
def _serve(cls: type[ThreadingHTTPServer]) -> Iterator[Any]:
    srv = cls(("127.0.0.1", 0))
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


class _OpenAIMock(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int]) -> None:
        self.lock, self.connections, self.requests = threading.Lock(), set(), []
        super().__init__(addr, _OpenAIHandler)


class _OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _OpenAIMock

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        raw_in = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        body = json.loads(raw_in.decode("utf-8"))
        with self.server.lock:
            self.server.connections.add(id(self.connection))
            self.server.requests.append(body)
            idx = len(self.server.requests)
        msg = (
            {"role": "assistant", "content": "", "reasoning_content": '{"ok":2}'}
            if idx == 2
            else {"role": "assistant", "content": '<think>x</think>\n{"schema":"map.v1","ok":1}'}
        )
        raw = json.dumps({
            "id": f"cmp-{idx}", "model": body.get("model"), "choices": [{"message": msg}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29,
                      "prompt_tokens_details": {"cached_tokens": 14},
                      "completion_tokens_details": {"reasoning_tokens": 3}},
        }).encode("utf-8")
        self.send_response(200)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(raw)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)


def _seed_conv(conn: Any, proj: Any, conv_id: str, project: str, text: str) -> str:
    ref = SpanRef.from_text(conv_id, 0, 0, text, 0, len(text)).format()
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, "
                     "status, discovered_at) VALUES ('s1','synthetic','fix','jsonl','READY','now')")
        conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                     "project_key, privacy_lane) VALUES (?, 's1', ?, 1, ?, 'local_only')",
                     (conv_id, conv_id, project))
    with immediate(proj):
        proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                     "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                     "VALUES (?, ?, 0, 'human_typed', ?, ?, 'local_only', 'rev1', 'v1', ?)",
                     (f"ev_{conv_id}", conv_id, ref, project, text))
    return ref


def test_freeze_path_single_pass_and_hardlink_reuse(tmp_path: Path) -> None:
    src, snap_dir = tmp_path / "src", tmp_path / "snaps"
    src.mkdir()
    good, partial = src / "a.jsonl", src / "b.jsonl"
    good.write_bytes(b'{"a":1}\n{"b":2}\n')
    partial.write_bytes(b'{"p":1}\n{"incomplete":')
    snap1 = freeze_path(src, snap_dir, store_id="st1")
    by_rel = {
        f["rel"]: f for f in json.loads((Path(snap1.path) / "manifest.json").read_text())["files"]
    }
    assert by_rel["a.jsonl"]["partial_tail_bytes"] == 0
    assert by_rel["a.jsonl"]["sha256"] == hashlib.sha256(good.read_bytes()).hexdigest()
    assert by_rel["b.jsonl"]["partial_tail_bytes"] == len(b'{"incomplete":')
    (src / "c.jsonl").write_bytes(b'{"c":3}\n')
    snap2 = freeze_path(src, snap_dir, store_id="st1")
    g1, g2 = Path(snap1.path) / "files" / "a.jsonl", Path(snap2.path) / "files" / "a.jsonl"
    assert snap2.path != snap1.path and g1.stat().st_ino == g2.stat().st_ino
    mask = 0o777 if os.name == "posix" else 0o600
    assert g2.stat().st_ino != good.stat().st_ino and (g1.stat().st_mode & mask) == 0o400
    assert (Path(snap1.path) / "files" / "b.jsonl").stat().st_ino != (
        Path(snap2.path) / "files" / "b.jsonl"
    ).stat().st_ino
    remove_tree(Path(snap2.path))
    assert not Path(snap2.path).exists()
    assert g1.exists() and (g1.stat().st_mode & mask) == 0o400


def test_http_keepalive_extra_body_and_think_strip() -> None:
    with _serve(_OpenAIMock) as srv:
        be = OpenAICompatBackend(
            f"http://127.0.0.1:{srv.server_port}/v1", model="test-pico",
            extra_body={"chat_template_kwargs": {"thinking": False}},
            escalated_extra_body={"reasoning_effort": "low"},
        )
        msg1, msg2 = ({"role": "user", "content": "hi"},), ({"role": "user", "content": "hi2"},)
        r1 = be.complete(InferenceRequest("h1", "map.v1", "test-pico", msg1, "{}"))
        r2 = be.complete(InferenceRequest("h2", "map.v1", "test-pico", msg2, "{}", escalated=True))
    assert len(srv.connections) == 1
    assert srv.requests[0]["chat_template_kwargs"] == {"thinking": False}
    assert srv.requests[1]["reasoning_effort"] == "low"
    assert r1.payload == {"schema": "map.v1", "ok": 1}
    assert r1.cached_tokens == 14 and r1.reasoning_tokens == 3
    assert r2.payload == {"ok": 2}


def test_parallel_audit_and_fold_use_multiple_workers(tmp_path: Path) -> None:
    with _env(tmp_path) as (conn, paths, proj):
        refs = {
            f"c{i}": _seed_conv(conn, proj, f"c{i}", f"proj{i % 2}", f"Always check script {i}")
            for i in range(4)
        }
        ledger.create_run(conn, "r-par")
        ledger.freeze_run(conn, "r-par", [(f"c{i}", 1) for i in range(4)])
        for i in range(4):
            ledger.transition_segment(conn, "r-par", f"c{i}", 0, LedgerState.MAPPED_NO_SIGNAL)
            with immediate(conn):
                conn.execute(
                    "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, "
                    "claim, quote, span_ref, project_key, created_at) VALUES "
                    "(?, 'r-par', ?, 0, 'rule', ?, ?, ?, ?, 'now')",
                    (f"cand{i}", f"c{i}", f"Always check script {i}",
                     f"Always check script {i}", refs[f"c{i}"], f"proj{i % 2}"),
                )
        barrier = threading.Barrier(2, timeout=3.0)

        class _BarrierBackend:
            backend_id, lane, context_window = "par-be", PrivacyLane.LOCAL_ONLY, 32768

            def complete(self, req: InferenceRequest) -> InferenceResponse:
                barrier.wait()
                pl = (
                    {"missed": False, "reason": "ok", "anchors": []}
                    if req.prompt_version.startswith("audit")
                    else {"schema": "fold.v1", "ops": []}
                )
                return InferenceResponse(req.cache_key, pl)

        cfg, be = config_from_mapping({}), _BarrierBackend()
        aud = run_false_negative_audit(
            conn, proj, "r-par", rate=1.0, seed="1",
            judge=backend_judge(cfg, be, paths.cache_dir), auditor="test", workers=2,
        )
        assert aud["audited"] == 4
        assert fold_run(conn, "r-par", propose=backend_proposer(conn, paths, cfg, be), workers=2)[
            "projects"
        ] == 2


def test_compile_scrubs_secrets_and_blocks_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _env(tmp_path) as (conn, paths, proj):
        tok = "sk-" + "A" * 28
        ref = _seed_conv(conn, proj, "c1", "proj", f"Export token {tok} safely")
        ledger.create_run(conn, "r1")
        ledger.freeze_run(conn, "r1", [("c1", 1)])
        ledger.transition_segment(conn, "r1", "c1", 0, LedgerState.MAPPED_SIGNAL)
        with immediate(conn):
            conn.execute(
                "INSERT INTO decision_records (decision_id, project_key, status, statement, "
                "span_refs_json, created_at) VALUES ('d1', 'proj', 'ACTIVE', ?, ?, 'now')",
                (f"Export token {tok} safely", json.dumps([ref])),  # restates its evidence
            )
            conn.execute(
                "INSERT INTO project_folds (run_id, project_key, seq, op_kind, new_id, "
                "payload_json, created_at) VALUES ('r1', 'proj', 0, 'ADD_DECISION', 'd1', ?, "
                "'now')",
                (json.dumps({"candidate_ids": []}),),
            )
        cfg = config_from_mapping({"privacy": {"parameterize_secrets": True}})
        res = compile_run(conn, paths, cfg, "r1", {"verdicts": {}})
        row = conn.execute("SELECT body_hash FROM artifacts LIMIT 1").fetchone()
        assert res["artifacts"]["compiled"] == 1 and row is not None
        assert tok not in ObjectStore(conn, paths.objects_dir).get_text(row[0])
        monkeypatch.setattr("aitopsy.pipeline.compile.residual_findings", lambda *a, **k: ["leak"])
        res2 = compile_run(conn, paths, cfg, "r1", {"verdicts": {}})
        assert res2["artifacts"]["blocked_secret"] == 1


def test_prepare_pack_request_escalates_only_on_retries(tmp_path: Path) -> None:
    with _env(tmp_path) as (conn, paths, proj):
        _seed_conv(conn, proj, "c1", "proj", "Always check config strict mode cleanly.")
        ledger.create_run(conn, "r1")
        ledger.freeze_run(conn, "r1", [("c1", 1)])
        pid = jobs.create_pack(conn, "r1", "map", [jobs.WorkUnit("c1", 0)])
        cfg = config_from_mapping({"inference": {"escalated_extra_body": {"temperature": 0.2}}})
        kw: dict[str, Any] = {
            "destination": "bench:x", "lane": PrivacyLane.LOCAL_ONLY, "model_id": "m", "proj": proj,
        }
        assert not prepare_pack_request(conn, paths, cfg, pid, **kw)[0].escalated
        assert jobs.claim(conn, "w1", run_id="r1") is not None
        assert not prepare_pack_request(conn, paths, cfg, pid, **kw)[0].escalated
        with immediate(conn):
            conn.execute("UPDATE work_packs SET attempts = 2 WHERE pack_id = ?", (pid,))
        assert prepare_pack_request(conn, paths, cfg, pid, **kw)[0].escalated
