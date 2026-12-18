"""Onboarding with pull workers: explicit worker trust, no dead ends, real first run.

Synthetic sessions and temporary state only. The pull worker is deterministic: it
quotes the typed sentence it was handed, so no model or network is involved.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy.config import ONBOARDING_STATES, load_config
from aitopsy.paths import resolve_paths

FIRST = "Keep the parser cache in src/parser_cache.py bounded to 128 entries per process."
SECOND = "Retry the upload client in src/upload_client.py at most 3 times with backoff."


def _cli(tmp_path: Path) -> Cli:
    return Cli(tmp_path / "state")


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    write_session(home, 1, tmp_path / "ws" / "alpha", FIRST,
                  "I will keep the parser cache in src/parser_cache.py bounded.")
    write_session(home, 2, tmp_path / "ws" / "alpha", SECOND,
                  "I will cap the upload client retries in src/upload_client.py.")
    return home


def _to_s5(cli: Cli, home: Path) -> None:
    assert cli("next")["state"] == "S0_BOOTSTRAP"
    assert cli("answer", "bootstrap_ack", "yes")["state"] == "S1_DISCOVER"
    assert cli("probe", "--root", str(home), "--offline")["summary"]["recorded"] >= 1
    assert cli("answer", "inventory_confirm", "confirm")["state"] == "S2_EXPORT_WIZARD"
    assert cli("answer", "web_exports", "none")["state"] == "S3_INGEST"
    cli("plan-run", "--root", str(home), "--preset", "fast")
    assert cli("answer", "ingest_done", "yes")["state"] == "S4_TIER0_REPORT"
    assert cli("answer", "tier0_reviewed", "yes")["state"] == "S5_COMPUTE_PLAN"


def _config(cli: Cli):
    return load_config(resolve_paths(cli.state_dir).config_file)


def test_first_run_local_pull_worker_onboarding_end_to_end(tmp_path: Path) -> None:
    """next/answer through S10 with plan, claim, submit, finalize, verify and sync."""
    cli, home = _cli(tmp_path), _home(tmp_path)
    _to_s5(cli, home)
    data = cli("answer", "inference_mode", "work_pull")
    assert data["blocking_question"]["id"] == "worker_lane"  # trust is never defaulted
    assert "remote model" in data["blocking_question"]["prompt"]
    cli("answer", "privacy_lane", "local_only")
    data = cli("answer", "run_preset", "fast")
    assert data["state"] == "S5_COMPUTE_PLAN" and data["blocking_question"]["id"] == "worker_lane"
    assert "worker_lane" not in (resolve_paths(cli.state_dir).config_file.read_text())

    data = cli("answer", "worker_lane", "local_only")
    assert data["state"] == "S6_RAG_SINK" and data["gate_blocked"] is None
    cli("answer", "sink_kind", "sqlite")
    data = cli("answer", "sink_destination", "default")
    assert data["state"] == "S7_PILOT"
    steps = "\n".join(data["worker_steps"])
    for needle in ("plan-run --preset fast", "--pilot", "work claim --run <plan_id>",
                   "work submit <lease_id>", "run --plan <plan_id>", "verify --run <plan_id>"):
        assert needle in steps

    # S7: the pilot exactly as the worker steps describe it.
    pilot = cli("plan-run", "--root", str(home), "--preset", "fast")["plan_id"]
    assert cli("run", "--plan", pilot, "--pilot")["status"] == "AWAITING_WORKERS"
    assert finish(cli, pilot, tmp_path / "packs-pilot")["status"] == "COMPLETED"
    assert cli("verify", "--run", pilot, "--level", "all")["ok"] is True
    data = cli("answer", "pilot_approve", "yes")
    assert data["state"] == "S8_FULL_RUN"
    assert data["command_hint"].startswith("aitopsy plan-run --preset fast --json")
    assert "pilot" in data["gate_blocked"]

    # S8: a fresh plan re-admits the pilot remainder; finalize and verify it.
    full = cli("plan-run", "--root", str(home), "--preset", "fast")["plan_id"]
    assert cli("run", "--plan", full)["status"] == "AWAITING_WORKERS"
    assert finish(cli, full, tmp_path / "packs-full")["status"] == "COMPLETED"
    report = cli("verify", "--run", full, "--level", "all")
    assert report["ok"] is True and report["accounting"]["UNACCOUNTED"] == 0
    data = cli("answer", "full_run_verified", "yes")
    assert data["state"] == "S9_PROMOTE"
    assert any(step.startswith("aitopsy sync") for step in data["worker_steps"])

    # S9: deliver verified knowledge, then optional scheduling (nothing is installed).
    synced = cli("sync")
    assert synced["ok"] is True and synced["committed"] >= 1
    kb = cli.state_dir / "sinks" / "knowledge.sqlite"
    with sqlite3.connect(kb.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        bodies = [r[0] for r in conn.execute("SELECT body FROM documents")]
    assert all(any(name in b for b in bodies) for name in ("src/parser_cache.py",
                                                           "src/upload_client.py"))
    assert cli("answer", "promote_done", "yes")["state"] == "S10_CONTINUOUS"
    final = cli("answer", "schedule_cadence", "off")
    assert final["state"] == ONBOARDING_STATES[-1] and final["complete"] is True
    assert "manual" in final["next_step"].lower()
    assert "worker" in final["next_step"].lower()
    assert final["command_hint"] == "aitopsy schedule status --json"
    assert not (cli.state_dir / "schedules").exists()

    cfg = _config(cli)
    assert (cfg.inference.mode, cfg.inference.worker_lane) == ("work_pull", "local_only")
    assert cfg.privacy.allow_cloud_egress is False and cfg.privacy.default_lane == "local_only"


def test_worker_trust_is_explicit_and_never_derived_from_privacy_lane(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _to_s5(cli, _home(tmp_path))
    cli("answer", "inference_mode", "work_pull")
    data = cli("answer", "privacy_lane", "private")
    cli("answer", "run_preset", "fast")
    data = cli("next")
    assert data["state"] == "S5_COMPUTE_PLAN" and data["blocking_question"]["id"] == "worker_lane"
    assert _config(cli).inference.worker_lane == "cloud"  # untouched runtime default
    # A private default lane with a local_only worker could never release a unit.
    data = cli("answer", "worker_lane", "local_only")
    assert data["state"] == "S5_COMPUTE_PLAN"
    assert data["repair"]["question_id"] == "worker_lane"
    assert "no unit could ever be processed" in data["gate_blocked"]
    data = cli("answer", "worker_lane", "private")  # explicit private trust
    assert data["state"] == "S6_RAG_SINK" and data["repair"] is None


def test_cloud_worker_needs_explicit_egress_consent(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _to_s5(cli, _home(tmp_path))
    cli("answer", "inference_mode", "work_pull")
    cli("answer", "worker_lane", "cloud")
    cli("answer", "privacy_lane", "local_only")
    data = cli("answer", "run_preset", "fast")
    assert data["state"] == "S5_COMPUTE_PLAN" and data["blocking_question"]["id"] == "worker_lane"
    assert "aitopsy answer privacy_lane cloud" in data["gate_blocked"]
    code, _ = cli.raw("work", "claim")  # the dead end the gate prevents
    assert code == 6
    data = cli("answer", "privacy_lane", "cloud")
    assert data["state"] == "S6_RAG_SINK"
    assert _config(cli).privacy.allow_cloud_egress is True


def test_cli_driver_names_an_allowlisted_command_and_its_fixed_lane(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _to_s5(cli, _home(tmp_path))
    data = cli("answer", "inference_mode", "cli_driver")
    question = data["blocking_question"]
    assert question["id"] == "cli_worker" and "ollama:" in question["prefixes"]
    assert "cloud lane" in question["prompt"] and "local_only lane" in question["prompt"]
    for bad in ("ollama", "ollama:--help", "/usr/bin/claude", "claude --x", "unknown"):
        assert cli.raw("answer", "cli_worker", bad)[0] == 2, bad
    cli("answer", "privacy_lane", "local_only")
    cli("answer", "run_preset", "fast")
    data = cli("answer", "cli_worker", "claude")  # hosted CLI: text leaves the machine
    assert data["state"] == "S5_COMPUTE_PLAN" and "cloud egress consent" in data["gate_blocked"]
    data = cli("answer", "cli_worker", "ollama:qwen3:8b")
    assert data["state"] == "S6_RAG_SINK"
    cfg = _config(cli)
    assert (cfg.inference.worker, cfg.inference.model) == ("ollama", "qwen3:8b")
    assert cfg.inference.worker_lane == "cloud"  # never assigned private authority


def _force(cli: Cli, state: str, answers: dict[str, str]) -> None:
    """Simulate a setup saved by an older build (it skipped now-required questions)."""
    cli("next")
    conn = sqlite3.connect(cli.state_dir / "blackboard.sqlite")
    with conn:
        conn.execute("UPDATE onboarding_state SET state = ?, answers_json = ?",
                     (state, json.dumps(answers)))
    conn.close()


OLD_PULL = {"bootstrap_ack": "yes", "inventory_confirm": "confirm", "web_exports": "none",
            "ingest_done": "yes", "tier0_reviewed": "yes", "inference_mode": "work_pull",
            "privacy_lane": "local_only", "run_preset": "fast", "sink_kind": "sqlite",
            "sink_destination": "default"}


def test_pre_existing_incomplete_pull_setup_is_repaired_not_advanced(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    config = resolve_paths(cli.state_dir).config_file
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[inference]\nmode = "work_pull"\n', encoding="utf-8")
    _force(cli, "S7_PILOT", OLD_PULL)
    data = cli("next")
    assert data["state"] == "S7_PILOT" and data["auto_advanced"] == []
    assert data["blocking_question"]["id"] == "worker_lane"
    assert data["repair"] == {"state": "S5_COMPUTE_PLAN", "question_id": "worker_lane",
                              "reason": data["repair"]["reason"]}
    assert "worker_lane" in data["next_step"]
    data = cli("answer", "pilot_approve", "yes")  # recorded, but the repair still blocks
    assert data["state"] == "S7_PILOT" and data["repair"]["question_id"] == "worker_lane"
    data = cli("answer", "worker_lane", "local_only")  # answerable from a later state
    assert data["repair"] is None and data["auto_advanced"] == ["S8_FULL_RUN"]
    assert data["blocking_question"]["id"] == "full_run_verified"
    assert _config(cli).inference.worker_lane == "local_only"


@pytest.mark.parametrize(("lane", "repaired"), [("local_only", False), ("cloud", True)])
def test_explicit_config_choices_count_as_answers(tmp_path: Path, lane: str,
                                                  repaired: bool) -> None:
    cli = _cli(tmp_path)
    config = resolve_paths(cli.state_dir).config_file
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(f'[inference]\nmode = "work_pull"\nworker_lane = "{lane}"\n',
                      encoding="utf-8")
    _force(cli, "S7_PILOT", OLD_PULL)
    data = cli("next")
    assert data["answers_from_config"] == {"worker_lane": lane}
    assert "worker_lane" not in data["answers"]  # saved answers stay untouched
    if repaired:  # an explicit cloud worker without consent is still a dead end
        assert data["repair"]["question_id"] == "worker_lane"
        assert "cloud egress consent" in data["repair"]["reason"]
    else:
        assert data["repair"] is None and data["blocking_question"]["id"] == "pilot_approve"


def test_non_pull_modes_replan_after_pilot(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    _to_s5(cli, _home(tmp_path))
    data = cli("answer", "inference_mode", "openai_compat:http://127.0.0.1:9/v1")
    assert data["blocking_question"]["id"] == "privacy_lane"  # no worker question
    cli("answer", "privacy_lane", "local_only")
    assert cli("answer", "run_preset", "fast")["state"] == "S6_RAG_SINK"
    cli("answer", "sink_kind", "jsonl_bundle")
    data = cli("answer", "sink_destination", "default")
    pilot_hint = "aitopsy plan-run --preset fast --json && aitopsy run --pilot --json"
    assert data["command_hint"] == pilot_hint
    assert data["worker_steps"] == [] and data["repair"] is None
    data = cli("answer", "pilot_approve", "yes")
    assert data["command_hint"].startswith("aitopsy plan-run --preset fast --json")
    assert "run --plan <plan_id>" in data["command_hint"]
    assert "verify --run <plan_id> --level all" in data["command_hint"]
