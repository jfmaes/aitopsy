"""Golden S0 -> S10 Mode A lifecycle through the real CLI spine and every real subsystem."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd

import aitopsy
from aitopsy.commands._common import update_config

REPO_ROOT = Path(__file__).resolve().parents[2]
EXEC_SINK = REPO_ROOT / "examples" / "external_exec_sink.py"


def tree_state(root: Path) -> dict[str, tuple[str, int]]:
    """Content hash + mtime of every file below ``root`` (detects any disk write)."""
    return {
        str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def answer(cli: gd.Cli, qid: str, value: str, *, to: str | None = None) -> dict[str, Any]:
    out = cli("answer", qid, value)
    if to is not None:
        assert out["state"] == to, (qid, out["state"], out.get("gate_blocked"))
    return out


def test_full_cli_onboarding_mode_a_lifecycle(tmp_path: Path) -> None:
    home, repo = tmp_path / "home", fr.demo_repo(tmp_path / "work" / "demo")
    # Both sessions run inside the temporary repository that holds the AGENTS.md rule, so the
    # rule's applicability is demonstrable. (They used to record a nonexistent ``/work/demo``
    # cwd outside the declared test workspace.)
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG, cwd=str(repo))
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT, cwd=str(repo))
    export = fr.chatgpt_export_zip(tmp_path / "downloads" / "chatgpt-export.zip")
    vault = tmp_path / "vault"
    cli = gd.Cli(tmp_path / "state", tmp_path / "cfg" / "config.toml")
    original_agents = (repo / "AGENTS.md").read_bytes()

    # S0: fresh state -> doctor gate.
    first = cli("next")
    assert first["state"] == "S0_BOOTSTRAP" and first["blocking_question"]["id"] == "bootstrap_ack"
    assert first["facts"]["runs"] == 0 and not first["complete"]
    doctor = cli("doctor")
    assert doctor["status"] in ("pass", "warn")
    assert {c["id"]: c["status"] for c in doctor["checks"]}["state.wal_safe"] == "pass"
    answer(cli, "bootstrap_ack", "yes", to="S1_DISCOVER")

    # S1: hermetic probe of the synthetic home only.
    probe = cli("probe", "--root", str(home), "--offline")
    adapters = {c["adapter_id"] for c in probe["stores"]["candidates"]}
    assert "claude_code" in adapters and probe["summary"]["by_status"].get("READY", 0) >= 1
    assert probe["roots"]["home"] == str(home)
    answer(cli, "inventory_confirm", "confirm", to="S2_EXPORT_WIZARD")

    # S2: stage the official ChatGPT export (idempotent re-import).
    staged = cli("import-export", str(export))
    assert staged["provider"] == "chatgpt" and staged["adapter_id"] == "chatgpt_export"
    assert cli("import-export", str(export))["already_registered"] is True
    answer(cli, "web_exports", "chatgpt", to="S3_INGEST")

    # S3: freeze the denominator over home + repo + the import inbox.
    plan = cli("plan-run", "--root", str(home), "--root", str(repo))
    plan_id = plan["plan_id"]
    adapters_ingested = {s["adapter_id"] for s in plan["ingest"]["stores"]}
    assert {"claude_code", "chatgpt_export"} <= adapters_ingested
    assert plan["accounting"]["chats_total"] == 4  # 2 sessions + 2 ChatGPT branches
    assert plan["accounting"]["UNACCOUNTED"] > 0 and plan["estimates"]["packs"] >= 1
    answer(cli, "ingest_done", "yes", to="S4_TIER0_REPORT")

    # S4: zero-LLM Tier-0 report.
    tier0 = cli("report", "--tier0")
    assert tier0["tier"] == "tier0" and tier0["llm_calls"] == 0
    assert Path(tier0["files"]["html"]).is_file()
    answer(cli, "tier0_reviewed", "yes", to="S5_COMPUTE_PLAN")

    # S5/S6: subscription pull worker, local-only lane, Markdown vault sink.
    answer(cli, "inference_mode", "work_pull")
    answer(cli, "worker_lane", "local_only")  # Mythos C1: cloud workers need cloud egress
    answer(cli, "privacy_lane", "local_only")
    answer(cli, "run_preset", "balanced", to="S6_RAG_SINK")
    answer(cli, "sink_kind", "markdown_vault")
    answer(cli, "sink_destination", str(vault), to="S7_PILOT")

    # S7: Mode A pull queue (claim/submit through the CLI) then finalize the frozen plan.
    waiting = cli("run", "--plan", plan_id)
    assert waiting["status"] == "AWAITING_WORKERS"
    submits = gd.drain_queue(cli)
    assert submits and all(s["accepted"] and not s["duplicate"] for s in submits)
    assert cli("work", "claim")["lease"] is None
    done = gd.finish_run(cli, plan_id)
    assert done["status"] == "COMPLETED", done["verify"]["violations"]
    assert done["audits"] and done["audits"][0]["sampled"] >= 1
    answer(cli, "pilot_approve", "yes", to="S8_FULL_RUN")

    # S8: full invariant verification.
    verify = cli("verify", "--level", "all")
    assert verify["ok"] and verify["accounting"]["UNACCOUNTED"] == 0
    assert sorted(verify["invariants"]) == sorted(f"I{i}" for i in range(1, 19))
    assert all(inv["ok"] for inv in verify["invariants"].values())
    answer(cli, "full_run_verified", "yes", to="S9_PROMOTE")

    # S9a: evidence pullback via `show` and the full report.
    proposals = cli("proposals", "list", "--ranked")["proposals"]
    d12 = next(p for p in proposals if p["detector_id"] == "D12" and p["patch_hash"])
    assert d12["evidence"]
    # No confusing duplicate patch-less rule proposal for the same COVERED_BUT_VIOLATED claim.
    assert not [p for p in proposals if p["actuator_id"] == "A2" and not p["patch_hash"]
                and p["proposal_id"] != d12["proposal_id"]]
    # Mythos M9 / Astra H4: a single-compartment span infers its project without --project...
    shown = cli("show", d12["evidence"][0])
    assert shown["verified"] and fr.RULE_TEXT.split()[0] in shown["text"]
    assert shown["project_source"] == "inferred" and shown["project_id"].startswith("demo-")
    assert cli("show", d12["evidence"][0], "--project", shown["project_id"])["verified"]
    # ...but naming a different compartment is a cross-compartment read -> airlocked.
    blocked = cli("show", d12["evidence"][0], "--project", "wrong", expect=6)
    assert blocked["error"]["code"] == "policy_blocked", blocked["error"]
    full = cli("report", "--full")
    assert full["tier"] == "full" and full["outbox"].get("PENDING", 0) >= 1
    assert full["artifacts"].get("knowledge_doc", 0) >= 1

    # S9b: BYO-RAG sync to the Markdown vault, SQLite KB, and an out-of-tree exec sink.
    synced = cli("sync")
    assert synced["ok"] and synced["committed"] >= 1 and synced["sinks"] == ["markdown_vault"]
    notes = [p for p in vault.rglob("*.md")]
    assert notes and any("load_config" in p.read_text(encoding="utf-8") for p in notes)
    assert cli("sync")["committed"] == 0  # idempotent: nothing left to deliver

    kb_path = tmp_path / "kb" / "knowledge.sqlite"
    update_config(cli.config, {"sink": {"kind": "sqlite", "destination": str(kb_path)}})
    assert gd.finish_run(cli, plan_id, resume=True)["status"] == "COMPLETED"
    kb_sync = cli("sync")
    assert kb_sync["committed"] >= 1 and kb_sync["sinks"] == ["sqlite"]
    # Replacing [sink] strands the vault copies' withdrawals: they stay queued for the vault
    # (never "confirmed" at the new store) and the sync says so instead of reporting ok.
    assert not kb_sync["ok"] and kb_sync["owner_mismatch"] >= 1 and kb_sync["remedy"]
    assert "load_config" in gd.sqlite_text_dump(kb_path)

    store = tmp_path / "exec-store" / "docs.json"
    update_config(cli.config, {"sink": {"kind": "external_exec", "destination": None,
                                        "options": {"command": [sys.executable, str(EXEC_SINK)],
                                                    "args": ["--store", str(store)]}}})
    assert gd.finish_run(cli, plan_id, resume=True)["status"] == "COMPLETED"
    ext_sync = cli("sync")
    assert ext_sync["committed"] >= 1 and ext_sync["sinks"] == ["external_exec"]
    assert not ext_sync["ok"] and ext_sync["owner_mismatch"] > kb_sync["owner_mismatch"]
    docs = json.loads(store.read_text(encoding="utf-8"))
    assert docs and all(d["remote_id"].startswith("ext-") for d in docs.values())
    assert any("load_config" in json.dumps(d["document"]) for d in docs.values())
    assert cli("verify", "--level", "all")["ok"]

    # S9c: proposal preview writes nothing; commit patches AGENTS.md; revert restores bytes.
    detail = cli("proposals", "show", d12["proposal_id"])
    assert detail["targets"] == ["AGENTS.md"] and detail["default_root"] == str(repo.resolve())
    journal = cli.state_dir / "journal"
    before = tree_state(repo)
    preview = cli("apply", "--proposal", d12["proposal_id"], "--preview")
    assert preview["mode"] == "preview" and preview["ok"] and preview["writes"] == 0
    assert "IMPORTANT" in preview["diff"]
    assert tree_state(repo) == before and not journal.exists()
    commit = cli("apply", "--proposal", d12["proposal_id"], "--commit")
    patched = (repo / "AGENTS.md").read_bytes()
    assert patched != original_agents and b"IMPORTANT" in patched
    status = {p["proposal_id"]: p["status"] for p in cli("proposals", "list")["proposals"]}
    assert status[d12["proposal_id"]] == "APPLIED"
    reverted = cli("revert", commit["journal_id"])
    assert reverted["restored"] == ["AGENTS.md"] and not reverted["skipped_user_edited"]
    restored = (repo / "AGENTS.md").read_bytes()
    assert hashlib.sha256(restored).hexdigest() == hashlib.sha256(original_agents).hexdigest()
    answer(cli, "promote_done", "yes", to="S10_CONTINUOUS")

    # S10: continuous mode; onboarding completes.
    final = answer(cli, "schedule_cadence", "off")
    assert final["state"] == "S10_CONTINUOUS" and final["complete"] is True
    assert final["progress"]["percent"] == 100.0


def test_python_dash_m_entrypoint_drives_the_same_state(tmp_path: Path) -> None:
    state, cfg = tmp_path / "state", tmp_path / "config.toml"
    cfg.write_text("", encoding="utf-8")
    src = str(Path(aitopsy.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    base = [sys.executable, "-m", "aitopsy"]
    flags = ["--json", "--state-dir", str(state), "--config", str(cfg)]
    proc = subprocess.run([*base, "next", *flags], capture_output=True, text=True, env=env,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] and payload["data"]["state"] == "S0_BOOTSTRAP"
    bad = subprocess.run([*base, "answer", "bootstrap_ack", "maybe", *flags], capture_output=True,
                         text=True, env=env, timeout=120, check=False)
    assert bad.returncode == 2 and json.loads(bad.stdout)["error"]["code"] == "usage_error"
    conn = sqlite3.connect(state / "blackboard.sqlite")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()
