"""Wave 6 Fable 5.2 remediation regression tests (UC1-UC7 gaps)."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any

from aitopsy import cli
from aitopsy.actuators.compiler_registry import compile_proposal
from aitopsy.board import interventions as iv
from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.tier0_sweep import sweep
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceResponse
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind, SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent, Proposal
from aitopsy.evidence import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import execute_run, ingest, parse_data_block, plan_run, verify_state
from aitopsy.pipeline.verify import verify_invariants
from aitopsy.utilization.board_sessions import workspace_dirs
from aitopsy.utilization.customization_audit import customization_events
from aitopsy.utilization.detectors import DetectorContext, run_detectors
from aitopsy.utilization.features import Session
from aitopsy.utilization.scoring import rank_proposals

PRIV_IP = ".".join(("10", "99", "8", "7"))
PRIV_HOME = "/ho" + "me/alice" + "box"


def _ev(conv: str, turn: int, author: AuthorKind, text: str, **meta: object) -> CanonicalEvent:
    kind = MessageKind.COMMAND if author is AuthorKind.TOOL_CALL else MessageKind.TEXT
    return CanonicalEvent(
        f"{conv}-{turn}", conv, turn, author, kind, (ContentBlock(kind, text, meta=meta),)
    )


def _run_cli(state: Path, *argv: str) -> tuple[int, dict[str, Any]]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run([*argv, "--json", "--state-dir", str(state)], out=out, err=err)
    return code, json.loads(out.getvalue())


class _PrivateMapFoldBackend:
    """Fake private local backend emitting raw secret literals in PRIVATE lane."""

    backend_id = "fake-priv"
    lane = PrivacyLane.PRIVATE
    context_window = 200_000

    def __init__(self, secret_tok: str) -> None:
        self.secret_tok = secret_tok

    def complete(self, req: Any) -> InferenceResponse:
        if req.response_schema == "audit.v1":
            return InferenceResponse(req.cache_key, {"missed": False, "reason": "clean"})
        if req.response_schema == "fold.v1":
            return InferenceResponse(req.cache_key, {"schema": "fold.v1", "ops": []})
        data = parse_data_block(req.messages[1]["content"])
        disps = []
        for unit in data["units"]:
            texts = {t["turn"]: t["text"] for t in unit["turns"]}
            t_last = unit["tail_challenge"]["turn"]
            first_w = " ".join(texts[t_last].split()[:6])
            quote = next(t["text"] for t in unit["turns"] if "postgres://" in t["text"])
            disps.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL",
                "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": t_last, "first_words": first_w},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "connect private service", "outcome": "resolved"}],
                "candidates": [{
                    "kind": "knowledge_doc", "recommended_lane": "private",
                    "claim": f"Service uses `postgres://svc:{self.secret_tok}@{PRIV_IP}/app`",
                    "quote": quote, "span_ref": "x:0-0#0-1@00000000", "anchors": ["postgres"],
                }],
            })
        return InferenceResponse(req.cache_key, {"schema": "map.v1", "dispositions": disps})


def test_verify_i7_is_lane_aware_and_private_execute_run_passes(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-work-priv"
    proj.mkdir(parents=True)
    pw = "pw$ecret!99"
    line = f"connect via `postgres://svc:{pw}@{PRIV_IP}/app` from {PRIV_HOME}/env"
    msgs = [
        {"type": "user", "uuid": "u0", "sessionId": "s-priv", "cwd": "/work/priv",
         "timestamp": "2026-03-01T10:00:00Z", "message": {"role": "user", "content": line}},
        {"type": "assistant", "uuid": "a1", "sessionId": "s-priv",
         "timestamp": "2026-03-01T10:01:00Z",
         "message": {"role": "assistant", "content": "Connected and verified `src/db.py`."}},
    ]
    (proj / "s-priv.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in msgs), encoding="utf-8"
    )
    cfg = config_from_mapping({
        "privacy": {
            "default_lane": "private", "private_backend": "local_vault",
            "parameterize_hosts": False, "parameterize_secrets": False,
        },
        "sink": {"kind": "jsonl_bundle"},
    })
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    try:
        plan = plan_run(conn, paths, cfg, roots=[home])
        out = execute_run(
            conn, paths, cfg, plan_id=plan["plan_id"], backend=_PrivateMapFoldBackend(pw)
        )
        assert out["status"] == "COMPLETED", out["verify"]["violations"]
        assert out["verify"]["ok"] is True
        full = verify_state(conn, paths, cfg, run_id=out["run_id"], level="all")
        assert full["ok"] is True and full["invariants"]["I7"]["ok"] is True

        store = ObjectStore(conn, paths.objects_dir)
        ip_h, sec_h = store.put_text(f"host={PRIV_IP}", kind="artifact"), store.put_text(
            f"PGPASSWORD={pw}", kind="artifact"
        )
        run_id = out["run_id"]
        art_sql = (
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
            "status, run_id, created_at, updated_at) "
            "VALUES (?, 'knowledge_doc', 't', ?, ?, 'VERIFIED', ?, 'now', 'now')"
        )
        with immediate(conn):
            conn.execute(art_sql, ("ar-loc-ip", ip_h, "local_only", run_id))
        p_obj = open_projection(paths.state_dir / "projection.sqlite")
        try:
            kw = dict(objects=store, level="all", parameterize_hosts=False,
                      parameterize_secrets=False)
            assert verify_invariants(conn, p_obj, run_id, **kw)["invariants"]["I7"]["ok"] is True
            with immediate(conn):
                conn.execute(art_sql, ("ar-loc-sec", sec_h, "local_only", run_id))
            assert not verify_invariants(conn, p_obj, run_id, **kw)["invariants"]["I7"]["ok"]
            with immediate(conn):
                conn.execute("DELETE FROM artifacts WHERE artifact_id = 'ar-loc-sec'")
                conn.execute(art_sql, ("ar-cld-ip", ip_h, "cloud", run_id))
            assert not verify_invariants(conn, p_obj, run_id, **kw)["invariants"]["I7"]["ok"]
        finally:
            p_obj.close()
    finally:
        conn.close()


def test_external_cwd_discovers_workspace_dir_d12_and_customizations(
    tmp_path: Path, monkeypatch
) -> None:
    ws, other = tmp_path / "target-repo", tmp_path / "elsewhere"
    ws.mkdir()
    other.mkdir()
    (ws / "AGENTS.md").write_text("# Rules\n\n- Never run `git push --force`.\n", encoding="utf-8")
    sk = ws / ".claude" / "skills" / "stale-skill" / "SKILL.md"
    sk.parent.mkdir(parents=True)
    sk.write_text("---\nname: stale-skill\ndescription: Old.\n---\n\n1. Wait.\n", encoding="utf-8")
    (ws / ".claude" / "settings.json").write_text(
        json.dumps({"enabledPlugins": {"dead-plugin@mkt": True}}) + "\n", encoding="utf-8"
    )
    monkeypatch.chdir(other)

    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    try:
        with immediate(conn):
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES ('st1', 'claude_code', ?, 'jsonl_dir', 'READY', 'now')",
                (str(tmp_path / "stores"),),
            )
            for idx in range(5):
                cid = f"cv-{idx}"
                conn.execute(
                    "INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                    "turn_count, started_at, metadata_json, harness) VALUES "
                    "(?, 'st1', ?, 'proj-ext', 2, ?, ?, 'claude_code')",
                    (cid, cid, f"2026-02-0{idx + 1}T10:00:00Z",
                     json.dumps({"workspace_dir": str(ws)})),
                )
                turns = [
                    ("human_typed", "text", "push branch", {}),
                    ("tool_call", "command", "git push --force",
                     {"tool": "bash", "command": "git push --force"}),
                ]
                for ti, (auth, mk, txt, meta) in enumerate(turns):
                    conn.execute(
                        "INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                        "message_kind, text_hash, ts, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (f"{cid}-{ti}", cid, ti, auth, mk, text_digest(txt),
                         f"2026-02-0{idx + 1}T10:0{ti}:00Z", json.dumps(meta)),
                    )
                    ref = SpanRef.from_text(cid, ti, ti, txt, 0, len(txt)).format()
                    proj.execute(
                        "INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                        "author_kind, span_ref, project_id, privacy_lane, source_revision, "
                        "policy_version, text) VALUES "
                        "(?, ?, ?, ?, ?, 'proj-ext', 'local_only', 'r1', 'p1', ?)",
                        (f"{cid}-{ti}", cid, ti, auth, ref, txt),
                    )
            proj.commit()
        ledger.create_run(conn, "r-ext")
        ledger.freeze_run(conn, "r-ext", [(f"cv-{i}", 2) for i in range(5)])
        assert ws.resolve() in [p.resolve() for p in workspace_dirs(conn)]
        proj.close()

        sw = sweep(cli.CommandContext(paths, AitopsyConfig(), True), conn)
        assert sw["ran"] is True and sw["rules"] >= 1
        dets = {r[0] for r in conn.execute("SELECT DISTINCT detector_id FROM friction_events")}
        assert "D12" in dets
        titles = [r[0] for r in conn.execute("SELECT title FROM utilization_proposals")]
        assert any("stale-skill" in t for t in titles)
        assert any("dead-plugin@mkt" in t for t in titles)
    finally:
        conn.close()


def test_kill_skill_and_plugin_real_patches_scrubbing_and_d2_filter(
    tmp_path: Path, monkeypatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    skill_md = ws / ".claude" / "skills" / "dead-skill" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    orig_skill = "---\nname: dead-skill\ndescription: Unused.\n---\n\n1. Unused step.\n"
    skill_md.write_text(orig_skill, encoding="utf-8")
    settings = ws / ".claude" / "settings.json"
    settings.write_text(
        json.dumps({"enabledPlugins": {"dead-plugin@mkt": True, "keep@mkt": True}}) + "\n",
        encoding="utf-8",
    )
    sessions = [
        Session(f"s{i}", (
            _ev(f"s{i}", 0, AuthorKind.HUMAN_TYPED, "ok thanks please do it"),
            _ev(f"s{i}", 1, AuthorKind.ASSISTANT, "Done."),
            _ev(f"s{i}", 2, AuthorKind.HUMAN_TYPED, "run pytest --maxfail=1 tests/unit"),
            _ev(f"s{i}", 3, AuthorKind.TOOL_CALL, "pytest --maxfail=1",
                tool="bash", command="pytest --maxfail=1"),
        ), project_key="proj-clean", day=f"2026-01-0{i + 1}")
        for i in range(5)
    ]
    events = customization_events([ws], sessions)
    ranked = rank_proposals(events)
    state = tmp_path / "state"
    conn = open_board(state / "blackboard.sqlite")
    try:
        for ev in events:
            iv.record_friction(conn, ev)
        for rp in ranked:
            iv.create_proposal(conn, rp.proposal, rank_score=rp.score)
    finally:
        conn.close()

    kill_sk = next(r.proposal for r in ranked if "unused_skill:dead-skill" in r.proposal.title)
    c_prev, p_prev = _run_cli(state, "apply", "--proposal", kill_sk.proposal_id, "--preview")
    assert c_prev == 0 and p_prev["data"]["files"][0]["op"] == "delete"
    c_app, p_app = _run_cli(state, "apply", "--proposal", kill_sk.proposal_id, "--commit")
    assert c_app == 0 and not skill_md.exists()
    c_rev, p_rev = _run_cli(state, "revert", p_app["data"]["journal_id"])
    assert c_rev == 0 and p_rev["data"]["restored"] and skill_md.read_text() == orig_skill

    kill_pl = next(
        r.proposal for r in ranked if "unused_plugin:dead-plugin@mkt" in r.proposal.title
    )
    c_pl, _ = _run_cli(state, "apply", "--proposal", kill_pl.proposal_id, "--commit")
    assert c_pl == 0 and json.loads(settings.read_text())["enabledPlugins"] == {
        "dead-plugin@mkt": False, "keep@mkt": True,
    }

    d2_evs = [e for e in run_detectors(sessions, DetectorContext()) if e.detector is DetectorId.D2]
    assert d2_evs and all("ok thanks" not in str(e.payload.get("prompt", "")) for e in d2_evs)
    assert all(e.payload.get("skill_name") and "d2-a4" not in str(e.payload["skill_name"])
               for e in d2_evs)

    raw_path = f"{PRIV_HOME}/app/config.py"
    d3_evs = [
        FrictionEvent(
            f"fx-d3-{i}", DetectorId.D3, f"c{i}", 0.7,
            span_ref=SpanRef.from_text(f"c{i}", 0, 0, f"read {raw_path} on {PRIV_IP}", 0, 10),
            payload={"kind": "STALE_MEMORY_OR_PATH", "path": raw_path,
                     "project_key": f"p-{PRIV_IP}"},
        )
        for i in range(3)
    ]
    d3_prop = rank_proposals(d3_evs)[0].proposal
    assert PRIV_HOME not in d3_prop.title and PRIV_IP not in d3_prop.title
    assert PRIV_IP not in d3_prop.opportunity_predicate
    a8_diff = compile_proposal(d3_prop, evidence=d3_evs, target_root=tmp_path).patch_set.patches[0]
    assert PRIV_HOME not in a8_diff.unified_diff and "<USER_HOME>" in a8_diff.unified_diff


def test_d16_all_five_default_features_compile_cleanly(tmp_path: Path) -> None:
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{}\n", encoding="utf-8")
    sessions = [
        Session("d1", (
            _ev("d1", 0, AuthorKind.HUMAN_TYPED, "list files"),
            *[_ev("d1", i + 1, AuthorKind.TOOL_CALL, "git status", tool="bash",
                  command="git status", approval="approved") for i in range(20)],
        ), day="2026-01-01"),
        *[Session(f"d2_{i}", (
            _ev(f"d2_{i}", 0, AuthorKind.HUMAN_TYPED, "run pytest --maxfail=1 tests/unit"),
            _ev(f"d2_{i}", 1, AuthorKind.TOOL_CALL, "pytest --maxfail=1",
                tool="bash", command="pytest --maxfail=1"),
        ), day=f"2026-01-0{i + 2}") for i in range(3)],
        Session("d3", (
            _ev("d3", 0, AuthorKind.TOOL_CALL, "cat src/missing.py",
                tool="bash", command="cat src/missing.py"),
            CanonicalEvent("d3-1", "d3", 1, AuthorKind.TOOL_RESULT, MessageKind.ERROR, (
                ContentBlock(MessageKind.ERROR, "cat: src/missing.py: No such file or directory",
                             meta={"exit_code": 1}),)),
        ), day="2026-01-05"),
        Session("d5", (
            _ev("d5", 0, AuthorKind.HUMAN_TYPED, "refactor `core.py`"),
            _ev("d5", 1, AuthorKind.HARNESS_INJECTED, "Conversation compacted: summary",
                compaction=True),
            _ev("d5", 2, AuthorKind.ASSISTANT, "Done."),
            _ev("d5", 3, AuthorKind.HUMAN_TYPED, "no, that's wrong"),
        ), day="2026-01-06"),
        Session("d10", (
            _ev("d10", 0, AuthorKind.HUMAN_TYPED, "fix `app.py`"),
            _ev("d10", 1, AuthorKind.ASSISTANT, "All tests pass now."),
            _ev("d10", 2, AuthorKind.HUMAN_TYPED, "still fails, did you actually run pytest"),
        ), day="2026-01-07"),
    ]
    d16_evs = [e for e in run_detectors(sessions, DetectorContext())
               if e.detector is DetectorId.D16]
    features = {str(e.payload["feature"]) for e in d16_evs}
    assert {"permission_allowlist", "slash_commands_or_skills", "project_memory_file",
            "lifecycle_hooks", "session_compact_or_clear"} <= features
    for ev in d16_evs:
        prop = Proposal(f"pr-{ev.payload['feature']}", DetectorId.D16,
                        ActuatorId(str(ev.payload["actuator"])), "title", "pred", "t", "g", 0)
        assert compile_proposal(prop, evidence=[ev], target_root=tmp_path).patch_set.patches


def test_streaming_ingest_flushes_large_unlinked_and_preserves_links(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj_dir = home / ".claude" / "projects" / "-work-stream"
    proj_dir.mkdir(parents=True)
    for i in range(260):
        row = {
            "type": "user", "uuid": f"u-{i}", "sessionId": f"s-{i:04d}", "cwd": "/work/stream",
            "timestamp": "2026-03-01T10:00:00Z",
            "message": {"role": "user", "content": f"task item {i}"},
        }
        (proj_dir / f"s-{i:04d}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    codex_dir = home / ".codex" / "sessions" / "2026" / "03" / "01"
    codex_dir.mkdir(parents=True)
    (codex_dir / "rollout-w.jsonl").write_text(
        json.dumps({"type": "session_meta",
                    "payload": {"id": "codex-linked-1", "cwd": "/work/stream"}}) + "\n"
        + json.dumps({"type": "response_item",
                      "payload": {"type": "message", "role": "user",
                                  "content": "shared linked msg"}}) + "\n",
        encoding="utf-8",
    )
    t3_dir = home / ".t3" / "userdata"
    t3_dir.mkdir(parents=True)
    db = sqlite3.connect(t3_dir / "state.v2.sqlite")
    try:
        db.executescript(
            "CREATE TABLE projects (project_id TEXT PRIMARY KEY, workspace_root TEXT);"
            "CREATE TABLE threads (thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, "
            "created_at TEXT, deleted_at TEXT);"
            "CREATE TABLE thread_sessions (thread_id TEXT PRIMARY KEY, provider_name TEXT, "
            "provider_session_id TEXT, thread_session_id TEXT);"
            "CREATE TABLE messages (message_id TEXT PRIMARY KEY, thread_id TEXT, role TEXT, "
            "text TEXT, created_at TEXT);"
            "INSERT INTO projects VALUES ('p1', '/work/stream');"
            "INSERT INTO threads VALUES ('t3-w1', 'p1', 't', '2026-03-01', NULL);"
            "INSERT INTO thread_sessions VALUES ('t3-w1', 'codex', 'codex-linked-1', 'ts1');"
            "INSERT INTO messages VALUES ('m1', 't3-w1', 'user', 'shared linked msg', "
            "'2026-03-01');"
        )
        db.commit()
    finally:
        db.close()

    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    try:
        r1 = ingest(conn, paths, AitopsyConfig(), roots=[home], run_id="r-stream-1")
        active = [c for c in r1.conversations if c.duplicate is None]
        assert len(active) == 261 and len(r1.conversations) >= 261
        r2 = ingest(conn, paths, AitopsyConfig(), roots=[home], run_id="r-stream-2")
        assert len(r2.conversations) == len(r1.conversations)
    finally:
        conn.close()
