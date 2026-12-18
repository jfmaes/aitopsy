"""Wave 6 tests: customization hygiene, multi-episode skill funnel, rich tier0, full insights."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from aitopsy import cli
from aitopsy.actuators.compiler_registry import compile_proposal
from aitopsy.board import interventions as iv
from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.commands.tier0_sweep import sweep
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    MessageKind,
    SpanRef,
)
from aitopsy.domain.utilization import ActuatorId, DetectorId, Proposal
from aitopsy.evidence.projection import open_projection
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import execute_run
from aitopsy.utilization.board_sessions import load_board_sessions, workspace_dirs
from aitopsy.utilization.customization_audit import audit_customizations, customization_events
from aitopsy.utilization.detectors import DetectorContext, run_detectors
from aitopsy.utilization.features import Session
from aitopsy.utilization.scoring import rank_proposals
from aitopsy.utilization.tier1_bridge import fuse_tier1_events


def _run_cli(state: Path, *argv: str) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run([*argv, "--json", "--state-dir", str(state)], out=out, err=err)
    return code, json.loads(out.getvalue())


def _ev(conv: str, turn: int, author: AuthorKind, text: str, **meta: object) -> CanonicalEvent:
    kind = MessageKind.COMMAND if author is AuthorKind.TOOL_CALL else MessageKind.TEXT
    block = ContentBlock(kind, text, meta=meta)
    return CanonicalEvent(f"{conv}-{turn}", conv, turn, author, kind, (block,))


def _write_skill(root: Path, rel_dir: str, name: str, desc: str, body: str) -> None:
    p = root / rel_dir / name / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n", encoding="utf-8")


def test_customization_audit_merge_kill_optimize_and_mcp_apply(
    tmp_path: Path, monkeypatch
) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.chdir(ws)

    shared_body = (
        "## When to use\n- Deploy rollout via helm and kubectl\n"
        "## Procedure\n1. Run `helm upgrade --install app ./chart --namespace prod`.\n"
        "2. Verify pods with `kubectl rollout status deploy/app --namespace prod`.\n"
    )
    _write_skill(
        ws, ".claude/skills", "deploy-a", "Deploy chart to kubernetes with helm.", shared_body
    )
    _write_skill(
        ws,
        ".claude/skills",
        "deploy-b",
        "Rollout kubernetes chart with kubectl and helm.",
        shared_body,
    )
    _write_skill(
        ws, ".agents/skills", "legacy-lint", "Legacy lint helper.", "## Procedure\n1. Run lint."
    )
    long_desc = " ".join(f"detailword{i}" for i in range(140))
    _write_skill(
        home, ".claude/skills", "verbose-helper", long_desc, "## Procedure\n1. Check logs."
    )

    secret_val = "tok-" + "never-leak-this"
    (home / ".mcp.json").write_text(json.dumps({
        "mcpServers": {
            "unused-mcp": {"command": "/usr/local/bin/dead-srv", "env": {"TOKEN": secret_val}},
            "used-mcp": {"command": "npx"},
        }
    }) + "\n", encoding="utf-8")
    (home / ".claude").mkdir(exist_ok=True)
    (home / ".claude" / "settings.json").write_text(json.dumps({
        "enabledPlugins": {"dead-plugin@mkt": True, "live-plugin@mkt": True}
    }) + "\n", encoding="utf-8")

    sessions = [
        Session("s0", (
            _ev("s0", 0, AuthorKind.HUMAN_TYPED, "use /verbose-helper and live-plugin"),
            _ev("s0", 1, AuthorKind.TOOL_CALL, "search", tool="mcp__used-mcp__search"),
        ), project_key="proj-x", day="2026-01-01"),
        *[Session(f"s{i}", (_ev(f"s{i}", 0, AuthorKind.HUMAN_TYPED, "check code"),),
                  project_key="proj-x", day=f"2026-01-0{i + 1}") for i in range(1, 5)],
    ]
    audit = audit_customizations([home, ws], sessions)
    assert secret_val not in json.dumps(audit)
    recs = {(r["action"], r["target_type"], tuple(r["targets"])) for r in audit["recommendations"]}
    assert ("MERGE", "skill", ("deploy-a", "deploy-b")) in recs
    assert ("KILL", "mcp", ("unused-mcp",)) in recs
    assert ("KILL", "plugin", ("dead-plugin@mkt",)) in recs
    assert ("KILL", "skill", ("legacy-lint",)) in recs
    assert ("OPTIMIZE", "skill", ("verbose-helper",)) in recs
    assert ("KEEP", "mcp", ("used-mcp",)) in recs
    assert ("KEEP", "plugin", ("live-plugin@mkt",)) in recs

    events = customization_events([home, ws], sessions)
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

    mcp_prop = next(r.proposal for r in ranked if r.proposal.actuator is ActuatorId.A7)
    code, payload = _run_cli(state, "apply", "--proposal", mcp_prop.proposal_id, "--preview")
    assert code == 0 and payload["data"]["ok"] is True and payload["data"]["writes"] == 0
    assert '"disabled": true' in payload["data"]["diff"]
    assert "split_after_turns" not in payload["data"]["diff"]
    assert payload["data"]["files"][0]["target"] == ".mcp.json"

    merge_prop = next(
        r.proposal for r in ranked
        if r.proposal.actuator is ActuatorId.A4 and "merge_skills" in r.proposal.title
    )
    merge_evs = [e for e in events if e.payload.get("action") == "MERGE"]
    compiled = compile_proposal(merge_prop, evidence=merge_evs, target_root=ws)
    assert compiled.patch_set.patches[0].target.endswith("/SKILL.md")


def test_multi_episode_paraphrased_skill_funnel_and_sanitization(tmp_path: Path) -> None:
    # A: Tier-0 anchor-clustered paraphrased workflow across 3 sessions
    t0_sessions = [
        Session(f"w{i}", (
            _ev(f"w{i}", 0, AuthorKind.HUMAN_TYPED, msg),
            _ev(f"w{i}", 1, AuthorKind.TOOL_CALL, "uv run pytest --maxfail=1",
                tool="bash", command="uv run pytest --maxfail=1"),
        ), project_key="proj-y", day=f"2026-01-0{i + 1}")
        for i, msg in enumerate((
            "run pytest using uv with --maxfail=1 before commit",
            "verify test suite via uv and pytest --maxfail=1",
            "execute uv pytest --maxfail=1 checks on changes",
        ))
    ]
    d2_events = [
        e for e in run_detectors(t0_sessions, DetectorContext()) if e.detector is DetectorId.D2
    ]
    assert len(d2_events) == 3
    t0_ranked = [r for r in rank_proposals(d2_events) if r.proposal.detector is DetectorId.D2]
    assert len(t0_ranked) == 1 and len(t0_ranked[0].proposal.evidence) == 3
    compiled_t0 = compile_proposal(t0_ranked[0].proposal, evidence=d2_events, target_root=tmp_path)
    assert compiled_t0.patch_set.patches[0].target.endswith("/SKILL.md")

    # B: Tier-1 procedural cluster across knowledge_doc / workflow / skill + scrubbing
    priv_home = "/home/" + "aliceperson" + "/keys"
    recs = []
    kinds = ("knowledge_doc", "workflow", "skill")
    claims = (
        f"Audit certsrv templates via ntlm relay from {priv_home} on dc.corp.internal",
        "Enumerate certsrv CA endpoints using ntlm auth with --scheme",
        "Dump certsrv permissions over ntlm relay before escalation",
    )
    for idx, (kind, claim) in enumerate(zip(kinds, claims, strict=True)):
        txt = f"turn text {idx}: {claim}"
        ref = SpanRef.from_text(f"t{idx}", 0, 0, txt, 0, len(txt)).format()
        recs.append({
            "candidate_id": f"c-{idx}", "kind": kind, "claim": claim, "quote": txt,
            "span_ref": ref, "anchors": ["certsrv", "ntlm"], "project_key": "sec-proj",
        })
    recs.append({
        "candidate_id": "c-plain", "kind": "knowledge_doc",
        "claim": "Project README explains installation", "span_ref": recs[0]["span_ref"],
        "project_key": "sec-proj",
    })
    fused = fuse_tier1_events(recs)
    proc = [e for e in fused if e.detector is DetectorId.D2]
    assert len(proc) == 3 and all(e.payload.get("actuator") == "A4" for e in proc)
    assert not any(e.payload.get("candidate_id") == "c-plain" for e in fused)

    (prop,) = [r for r in rank_proposals(proc) if r.proposal.actuator is ActuatorId.A4]
    skill_patch = compile_proposal(prop.proposal, evidence=proc, target_root=tmp_path)
    diff_text = skill_patch.patch_set.patches[0].unified_diff
    assert priv_home not in diff_text and "dc.corp.internal" not in diff_text
    assert "<USER_HOME>" in diff_text and "<HOST>" in diff_text

    # Also verify _rules & _workflow sanitize private literals
    rule_prop = Proposal("pr-r", DetectorId.D4, ActuatorId.A2, "rule", "p", "t", "g", 0)
    rule_patch = compile_proposal(rule_prop, evidence=[proc[0]], target_root=tmp_path)
    rule_diff = rule_patch.patch_set.patches[0].unified_diff
    assert priv_home not in rule_diff and "dc.corp.internal" not in rule_diff
    wf_prop = Proposal("pr-w", DetectorId.D6, ActuatorId.A9, "wf", "p", "t", "g", 0)
    wf_patch = compile_proposal(wf_prop, evidence=[proc[0]], target_root=tmp_path)
    wf_diff = wf_patch.patch_set.patches[0].unified_diff
    assert priv_home not in wf_diff and "dc.corp.internal" not in wf_diff


def test_run_rich_tier0_detects_d8_d9_d12_d15_and_sweep_idempotent(
    tmp_path: Path, monkeypatch
) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.chdir(ws)
    (ws / "AGENTS.md").write_text(
        "# Rules\n\n- Never run `git push --force` on main.\n", encoding="utf-8"
    )

    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    proj = open_projection(paths.state_dir / "projection.sqlite")
    try:
        with immediate(conn):
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES ('st1', 'claude_code', ?, 'jsonl_dir', 'READY', 'now')",
                (str(ws),),
            )
            specs = [
                ("c1", "claude_code", "frontier-opus", "2026-01-01T10:00:00Z", "trivial_qa", [
                    ("human_typed", "text", "what is a tuple", {}),
                    ("assistant", "text", "A tuple is an immutable sequence.", {}),
                ]),
                ("c2", "claude_code", "coder-mini", "2026-01-02T10:00:00Z", "bugfix", [
                    ("human_typed", "text", "fix `api.py`", {}),
                    ("tool_call", "command", "pytest -x", {"tool": "bash", "command": "pytest -x"}),
                    ("tool_result", "error", "FAILED", {"exit_code": 1}),
                    ("tool_call", "command", "pytest -x", {"tool": "bash", "command": "pytest -x"}),
                    ("tool_result", "error", "FAILED", {"exit_code": 1}),
                    ("tool_call", "command", "pytest -x", {"tool": "bash", "command": "pytest -x"}),
                    ("tool_result", "error", "FAILED", {"exit_code": 1}),
                    ("tool_call", "command", "pytest -x", {"tool": "bash", "command": "pytest -x"}),
                    ("tool_result", "error", "FAILED", {"exit_code": 1}),
                ]),
                ("c3", "claude_code", "frontier-opus", "2026-01-03T10:00:00Z", "ops", [
                    ("human_typed", "text", "push branch", {}),
                    ("tool_call", "command", "git push --force origin main",
                     {"tool": "bash", "command": "git push --force origin main"}),
                    ("tool_call", "command", "git push --force origin main",
                     {"tool": "bash", "command": "git push --force origin main"}),
                ]),
                ("c4", "claude_code", "frontier-opus", "2026-01-04T10:00:00Z", "ops", [
                    ("human_typed", "text", "push again", {}),
                    ("tool_call", "command", "git push --force origin main",
                     {"tool": "bash", "command": "git push --force origin main"}),
                ]),
                ("c5", "codex", "gpt-5", "2026-01-05T10:00:00Z", "ops", [
                    ("human_pasted", "text", "continuing from other session: " + "x" * 420, {}),
                ]),
            ]
            for cid, har, mod, ts, tc, turns in specs:
                conn.execute(
                    "INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                    "turn_count, started_at, metadata_json, harness, model) VALUES "
                    "(?, 'st1', ?, 'proj-demo', ?, ?, ?, ?, ?)",
                    (cid, cid, len(turns), ts, json.dumps({"cwd": str(ws)}), har, mod),
                )
                conn.execute(
                    "INSERT INTO episodes (episode_id, conv_id, turn_start, turn_end, intent, "
                    "outcome, task_class) VALUES (?, ?, 0, ?, 'goal', 'resolved', ?)",
                    (f"ep-{cid}", cid, len(turns) - 1, tc),
                )
                for idx, (auth, mk, txt, meta) in enumerate(turns):
                    conn.execute(
                        "INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                        "message_kind, text_hash, ts, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (f"{cid}-{idx}", cid, idx, auth, mk,
                         hashlib.sha256(txt.encode()).hexdigest(), ts, json.dumps(meta)),
                    )
                    ref = SpanRef.from_text(cid, idx, idx, txt, 0, len(txt)).format()
                    proj.execute(
                        "INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                        "author_kind, span_ref, project_id, privacy_lane, "
                        "source_revision, policy_version, text) "
                        "VALUES (?, ?, ?, ?, ?, 'proj-demo', 'local_only', 'r1', 'p1', ?)",
                        (f"{cid}-{idx}", cid, idx, auth, ref, txt),
                    )
            proj.commit()
        ledger.create_run(conn, "r-rich")
        ledger.freeze_run(conn, "r-rich", [(s[0], len(s[5])) for s in specs])
        with immediate(conn):
            conn.execute(
                "UPDATE runs SET plan_json = ? WHERE run_id = 'r-rich'",
                (json.dumps({"roots": [str(ws)]}),),
            )
        sessions = load_board_sessions(conn, proj, run_id="r-rich")
        assert [s.day for s in sessions] == [f"2026-01-0{i}" for i in range(1, 6)]
        assert ws.resolve() in [d.resolve() for d in workspace_dirs(conn)]
        proj.close()

        out = execute_run(conn, paths, AitopsyConfig(), plan_id="r-rich")
        assert out["tier0"]["llm_calls"] == 0 and out["tier0"]["rules"] >= 1
        fired = {r[0] for r in conn.execute("SELECT DISTINCT detector_id FROM friction_events")}
        assert {"D8", "D9", "D12", "D15"} <= fired

        ctx = cli.CommandContext(paths, AitopsyConfig(), True)
        sw = sweep(ctx, conn)
        assert sw["ran"] is True and sw["llm_calls"] == 0
    finally:
        conn.close()


def test_report_full_json_and_html_include_project_insights(tmp_path: Path, monkeypatch) -> None:
    ws, state = tmp_path / "ws", tmp_path / "state"
    ws.mkdir()
    monkeypatch.chdir(ws)
    (ws / ".mcp.json").write_text(
        '{"mcpServers": {"dead": {"command": "srv"}}}\n', encoding="utf-8"
    )
    _write_skill(ws, ".claude/skills", "helper", "Short helper.", "## Procedure\n1. Help.")
    # Source proof: a report lists a decision or open question only while the evidence it
    # cites proves it, so both rows carry what a real run records -- the typed turn in the
    # board and the projection, a SpanRef that digest-checks against it, and the fold op of
    # the run that minted the row. Previously both rows cited nothing at all, which the
    # fold never produces and the report now withholds as ``unproven``.
    statement, question = "Use uv run pytest for verification.", "Why did staging lock timeout?"
    proof = {turn: (text, SpanRef.from_text("cv1", turn, turn, text, 0, len(text)).format())
             for turn, text in ((0, statement), (1, question))}
    proj = open_projection(state / "projection.sqlite")
    with proj:
        for turn, (text, ref) in proof.items():
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                "VALUES (?, 'cv1', ?, 'human_typed', ?, 'proj-alpha', 'local_only', 'r1', "
                "'p1', ?)", (f"cv1-{turn}", turn, ref, text),
            )
    proj.close()

    conn = open_board(state / "blackboard.sqlite")
    try:
        ledger.create_run(conn, "r1")
        with immediate(conn):
            conn.execute(
                "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                "discovered_at) VALUES ('st1', 'claude_code', ?, 'jsonl_dir', 'READY', 'now')",
                (str(ws),),
            )
            conn.execute(
                "INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                "turn_count, started_at, harness, model) VALUES "
                "('cv1', 'st1', 'cv1', 'proj-alpha', 6, '2026-02-01T10:00:00Z', "
                "'claude_code', 'opus-4'),"
                "('cv2', 'st1', 'cv2', 'proj-alpha', 4, '2026-02-02T10:00:00Z', "
                "'codex', 'mini-1')"
            )
            conn.execute(
                "INSERT INTO episodes (episode_id, conv_id, turn_start, turn_end, intent, "
                "outcome, task_class) VALUES "
                "('e1', 'cv1', 0, 5, 'fix', 'resolved', 'bugfix'),"
                "('e2', 'cv2', 0, 3, 'feat', 'abandoned', 'feature')"
            )
            for turn, (text, _ref) in proof.items():
                conn.execute(
                    "INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                    "message_kind, trust_tier, ts, text_hash, char_len) VALUES (?, 'cv1', ?, "
                    "'human_typed', 'text', 'TRUSTED_USER', '2026-02-01T10:00:00Z', ?, ?)",
                    (f"cv1-{turn}", turn, hashlib.sha256(text.encode()).hexdigest(), len(text)),
                )
            conn.execute(
                "INSERT INTO decision_records (decision_id, project_key, statement, "
                "span_refs_json, created_at) VALUES ('dr1', 'proj-alpha', ?, ?, 'now')",
                (statement, json.dumps([proof[0][1]])),
            )
            conn.execute(
                "INSERT INTO open_mysteries (mystery_id, project_key, question, span_refs_json, "
                "created_at) VALUES ('my1', 'proj-alpha', ?, ?, 'now')",
                (question, json.dumps([proof[1][1]])),
            )
            for seq, (kind, new_id, turn) in enumerate(
                (("ADD_DECISION", "dr1", 0), ("OPEN_MYSTERY", "my1", 1))
            ):
                conn.execute(
                    "INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
                    "payload_json, created_at) VALUES ('proj-alpha', ?, 'r1', ?, ?, ?, 'now')",
                    (seq, kind, new_id, json.dumps({
                        "text": proof[turn][0], "span_refs": [proof[turn][1]],
                        "buckets": ["general_dev"], "floor_lane": "local_only"})),
                )
            conn.execute(
                "INSERT INTO objects (hash, kind, size_bytes, body, created_at) "
                "VALUES (?, 'artifact', 2, X'6f6b', 'now')", ("a" * 64,)
            )
            conn.execute(
                "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                "status, bucket, project_key, created_at, updated_at) VALUES "
                "('ar1', 'knowledge_doc', 't', ?, 'local_only', 'VERIFIED', 'general_dev', "
                "'proj-alpha', 'now', 'now')", ("a" * 64,)
            )
            conn.execute(
                "INSERT INTO utilization_proposals (proposal_id, detector_id, actuator_id, title, "
                "opportunity_predicate, target_metric, guardrail_metric, context_token_cost, "
                "evidence_json, rank_score, created_at, updated_at) VALUES "
                "('pr-sk', 'D2', 'A4', 'D2->A4: skill [proj-alpha]', 'pred', 'm', 'g', 120, "
                "'[\"cv1:0-0#0-1@00000000\"]', 9.5, 'now', 'now')"
            )
    finally:
        conn.close()

    code, payload = _run_cli(state, "report", "--full")
    assert code == 0, payload
    data = payload["data"]
    assert data["ai_usage"]["by_harness"]["claude_code"]["sessions"] == 1
    assert data["ai_usage"]["by_model"]["opus-4"]["turns"] == 6
    assert data["ai_usage"]["by_task_class"]["bugfix"]["resolved"] == 1
    assert "2026-02-01" in data["ai_usage"]["by_day"]
    proj = data["projects"]["proj-alpha"]
    assert proj["active_decisions"][0]["statement"] == "Use uv run pytest for verification."
    assert proj["active_decisions"][0]["tier"] == "human_verified"
    assert proj["open_mysteries"][0]["question"] == "Why did staging lock timeout?"
    assert proj["withheld"] == {}
    assert proj["artifacts_count"] == 1 and proj["top_proposals"][0]["proposal_id"] == "pr-sk"
    assert data["reuse_and_skills"]["artifacts_by_bucket"] == {"general_dev": 1}
    assert data["reuse_and_skills"]["skill_proposals"][0]["proposal_id"] == "pr-sk"
    assert len(data["customization_hygiene"]["mcp_servers"]) == 1

    html_text = Path(data["files"]["html"]).read_text(encoding="utf-8")
    assert "AI Usage" in html_text and "Projects Digest" in html_text
    assert "Use uv run pytest for verification." in html_text
    before_statement = html_text.split("Use uv run pytest for verification.", 1)[0]
    assert "review aids" in before_statement and "search --browse" in before_statement
    assert "Why did staging lock timeout?" in html_text
    assert "Customization Hygiene" in html_text
