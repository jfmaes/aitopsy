"""Wave 3 CLI commands: S0..S10 onboarding, probe, doctor, import, proposals/apply/revert,
report, schedule, verify (all hermetic, synthetic fixtures only)."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

from aitopsy import cli
from aitopsy.actuators.diffing import file_patch
from aitopsy.board import interventions, ledger
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.bench_schedule import render
from aitopsy.commands.probe_doctor import mount_fstype
from aitopsy.commands.proposals_apply import patch_set_to_doc
from aitopsy.commands.verify_sync import kernel_verify
from aitopsy.config import ONBOARDING_STATES, AitopsyConfig, load_config
from aitopsy.domain.change import PatchSet
from aitopsy.domain.evidence import SpanRef, hash8
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent, Proposal
from aitopsy.errors import CoverageError
from aitopsy.paths import resolve_paths


def _run(state: Path, *argv: str) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run([*argv, "--json", "--state-dir", str(state)], out=out, err=err)
    return code, json.loads(out.getvalue())


def _answer(state: Path, qid: str, value: str) -> dict:
    code, payload = _run(state, "answer", qid, value)
    assert code == 0, payload
    return payload["data"]


def _board(state: Path) -> sqlite3.Connection:
    return open_board(state / "blackboard.sqlite")


def test_onboarding_walks_s0_to_s10(tmp_path: Path) -> None:
    state = tmp_path / "state"
    code, payload = _run(state, "next")
    assert code == 0 and payload["data"]["state"] == "S0_BOOTSTRAP"
    assert payload["data"]["progress"] == {
        "index": 0,
        "total": 11,
        "percent": 0.0,
        "completed_states": [],
    }
    assert _answer(state, "bootstrap_ack", "yes")["state"] == "S1_DISCOVER"
    extra = tmp_path / "extra-root"
    data = _answer(state, "inventory_confirm", f"add_root:{extra}")
    assert data["state"] == "S1_DISCOVER" and not data["advanced"]
    assert data["effects"]["config_updates"]["sources"]["roots"] == [str(extra)]
    assert _answer(state, "inventory_confirm", "confirm")["state"] == "S2_EXPORT_WIZARD"
    data = _answer(state, "web_exports", "ChatGPT, claude")
    assert data["state"] == "S3_INGEST" and Path(data["effects"]["inbox_dir"]).is_dir()
    assert data["effects"]["export_guides"] == ["docs/exports/chatgpt.md", "docs/exports/claude.md"]
    blocked = _answer(state, "ingest_done", "yes")
    assert blocked["state"] == "S3_INGEST" and "plan-run" in blocked["gate_blocked"]
    conn = _board(state)
    ledger.create_run(conn, "r1")
    ledger.freeze_run(conn, "r1", [])
    conn.close()
    assert _answer(state, "ingest_done", "yes")["state"] == "S4_TIER0_REPORT"
    assert _answer(state, "tier0_reviewed", "yes")["state"] == "S5_COMPUTE_PLAN"
    _answer(state, "inference_mode", "openai_compat:http://127.0.0.1:8000/v1")
    _answer(state, "privacy_lane", "local_only")
    assert _answer(state, "run_preset", "fast")["state"] == "S6_RAG_SINK"
    code, payload = _run(state, "answer", "sink_kind", "not-a-sink")
    assert code == 2 and payload["error"]["code"] == "usage_error"
    code, payload = _run(state, "answer", "pilot_approve", "yes")
    assert code == 2 and "sink_kind" in payload["error"]["details"]["expected"]
    _answer(state, "sink_kind", "jsonl_bundle")
    assert _answer(state, "sink_destination", "default")["state"] == "S7_PILOT"
    assert _answer(state, "pilot_approve", "no")["state"] == "S7_PILOT"
    assert _answer(state, "pilot_approve", "yes")["state"] == "S8_FULL_RUN"
    assert _answer(state, "full_run_verified", "yes")["state"] == "S9_PROMOTE"
    assert _answer(state, "promote_done", "yes")["state"] == "S10_CONTINUOUS"
    final = _answer(state, "schedule_cadence", "weekly")
    assert final["state"] == ONBOARDING_STATES[-1] and final["complete"] is True
    assert final["blocking_question"] is None and final["progress"]["percent"] == 100.0
    assert "activation" in final["next_step"].lower()
    assert final["command_hint"] == "aitopsy schedule install --cadence weekly --json"
    assert not (state / "schedules").exists()
    cfg = load_config(resolve_paths(state).config_file)
    assert cfg.inference.mode == "openai_compat" and cfg.inference.endpoint
    assert cfg.sink.kind == "jsonl_bundle" and cfg.sources.roots == [str(extra)]


def _synthetic_claude_home(root: Path) -> None:
    project = root / ".claude" / "projects" / "demo-project"
    project.mkdir(parents=True)
    line = {"type": "user", "sessionId": "s1", "message": {"role": "user", "content": "hello"}}
    (project / "s1.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")


def test_probe_is_hermetic_and_records_stores(tmp_path: Path) -> None:
    state, home = tmp_path / "state", tmp_path / "home"
    _synthetic_claude_home(home)
    code, payload = _run(state, "probe", "--root", str(home), "--offline")
    assert code == 0
    data = payload["data"]
    assert data["roots"]["home"] == str(home) and data["roots"]["windows_home"] is None
    paths = [c["path"] for c in data["stores"]["candidates"]]
    assert paths and all(p.startswith(str(home)) for p in paths)
    assert data["summary"]["recorded"] == len(paths)
    assert data["host"]["python"]["ok"] is True and data["endpoints"]["skipped"] is True
    _, nxt = _run(state, "next")
    assert sum(nxt["data"]["facts"]["stores"].values()) == len(paths)


def test_doctor_reports_structured_checks(tmp_path: Path) -> None:
    code, payload = _run(tmp_path / "state", "doctor")
    assert code == 0
    data = payload["data"]
    ids = {c["id"] for c in data["checks"]}
    assert {"python.version", "state.wal_safe", "board.wal", "board.migrations"} <= ids
    assert data["status"] in {"pass", "warn"} and data["summary"]["fail"] == 0


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX mount table semantics")
def test_mount_fstype_picks_longest_prefix(tmp_path: Path) -> None:
    mounts = tmp_path / "mounts"
    mounts.write_text("root / ext4 rw 0 0\ndrive /mnt/c 9p rw 0 0\n", encoding="utf-8")
    assert mount_fstype(Path("/mnt/c/state"), mounts) == "9p"
    assert mount_fstype(Path("/var/state"), mounts) == "ext4"


def _seed_proposal(state: Path, root: Path) -> str:
    target = root / "settings.json"
    target.write_text('{"allow": []}\n', encoding="utf-8")
    original = target.read_bytes().decode("utf-8")
    patch = file_patch("settings.json", original, '{"allow": ["git status"]}\n')
    patch_set = PatchSet("ps-1", "prop-1", (patch,))
    conn = _board(state)
    try:
        digest = ObjectStore(conn).put_json(patch_set_to_doc(patch_set))
        interventions.create_proposal(
            conn,
            Proposal(
                "prop-1",
                DetectorId.D1,
                ActuatorId.A1,
                "Allow git status",
                "approval rate >= 95%",
                "prompts_per_session",
                "denied_commands",
                12,
                patch_hash=digest,
            ),
            rank_score=0.9,
        )
    finally:
        conn.close()
    return str(target)


def test_proposals_apply_preview_commit_and_revert(tmp_path: Path) -> None:
    state, root = tmp_path / "state", tmp_path / "harness"
    root.mkdir()
    _board(state).close()
    target = Path(_seed_proposal(state, root))
    original = target.read_bytes()
    code, payload = _run(state, "proposals", "list", "--ranked")
    assert code == 0 and payload["data"]["proposals"][0]["rank"] == 1
    code, payload = _run(state, "proposals", "show", "prop-1")
    assert code == 0 and "git status" in payload["data"]["diff"]
    code, payload = _run(state, "apply", "--proposal", "prop-1", "--root", str(root))
    assert code == 0 and payload["data"]["mode"] == "preview" and payload["data"]["ok"]
    assert target.read_bytes() == original
    code, payload = _run(state, "apply", "--proposal", "prop-1", "--preview", "--commit")
    assert code == 2
    code, payload = _run(state, "apply", "--proposal", "prop-1", "--commit", "--root", str(root))
    assert code == 0 and "git status" in target.read_text()
    journal = payload["data"]["journal_id"]
    code, again = _run(state, "apply", "--proposal", "prop-1", "--commit", "--root", str(root))
    assert code == 2 and "APPLIED" in again["error"]["message"]
    code, payload = _run(state, "revert", journal)
    assert code == 0 and payload["data"]["restored"] == ["settings.json"]
    assert target.read_bytes() == original
    conn = _board(state)
    row = conn.execute("SELECT status FROM utilization_proposals").fetchone()
    iv = conn.execute("SELECT state FROM interventions").fetchone()
    conn.close()
    assert row["status"] == "REVERTED" and iv["state"] == "RETIRED"


def test_import_export_zip_json_and_idempotency(tmp_path: Path) -> None:
    state = tmp_path / "state"
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("conversations.json", json.dumps([{"title": "synthetic", "mapping": {}}]))
        zf.writestr("chat.html", "<html></html>")
    code, payload = _run(state, "import-export", str(archive))
    assert code == 0, payload
    data = payload["data"]
    assert data["provider"] == "chatgpt" and data["adapter_id"] == "chatgpt_export"
    assert Path(data["path"]).is_dir() and data["already_registered"] is False
    code, payload = _run(state, "import-export", str(archive))
    assert code == 0 and payload["data"]["already_registered"] is True
    single = tmp_path / "prod-grok-backend.json"
    single.write_text("[]", encoding="utf-8")
    code, payload = _run(state, "import-export", str(single))
    assert code == 0 and payload["data"]["adapter_id"] == "grok_export"
    bad = tmp_path / "notes.txt"
    bad.write_text("x", encoding="utf-8")
    assert _run(state, "import-export", str(bad))[0] == 2
    assert _run(state, "import-export", str(tmp_path / "missing.zip"))[0] == 2


def test_schedule_install_status_uninstall(tmp_path: Path) -> None:
    state = tmp_path / "state"
    code, payload = _run(state, "schedule", "status")
    assert code == 0 and payload["data"]["installed"] is False
    assert payload["data"]["host_active"] is None
    code, payload = _run(
        state, "schedule", "install", "--flavor", "systemd", "--cadence", "nightly"
    )
    data = payload["data"]
    assert (
        code == 0 and data["valid"] and set(data["files"]) == {"aitopsy.service", "aitopsy.timer"}
    )
    assert data["host_active"] is None
    assert _run(state, "schedule", "status")[1]["data"]["host_active"] is None
    assert all(Path(data["directory"]).joinpath(n).is_file() for n in data["files"])
    (state / "schedules" / "aitopsy.timer").write_text("tampered", encoding="utf-8")
    assert _run(state, "schedule", "status")[1]["data"]["valid"] is False
    code, payload = _run(state, "schedule", "uninstall")
    assert code == 0 and "aitopsy.timer" in payload["data"]["removed"]
    assert not any((state / "schedules").iterdir())


def test_schedule_renderers_emit_well_formed_specs() -> None:
    argv = ["aitopsy", "--state-dir", "<STATE_DIR>", "run", "--resume", "--json"]
    plist = render("launchd", argv, "weekly")
    ElementTree.fromstring(next(iter(plist.values())).split("\n", 1)[1])
    task = render("windows", argv, "nightly")["aitopsy-task.xml"]
    assert "ScheduleByDay" in ElementTree.tostring(
        ElementTree.fromstring(task.split("\n", 1)[1]), encoding="unicode"
    )
    assert render("cron", argv, "weekly")["aitopsy.cron"].startswith("0 3 * * 0 ")
    assert "OnCalendar=*-*-* 03:00:00" in render("systemd", argv, "nightly")["aitopsy.timer"]


def test_report_tier0_files_and_usage(tmp_path: Path) -> None:
    state = tmp_path / "state"
    code, payload = _run(state, "report", "--tier0")
    data = payload["data"]
    assert code == 0 and data["llm_calls"] == 0
    assert set(data["metrics"]) == {d.value for d in DetectorId}
    assert Path(data["files"]["html"]).read_text(encoding="utf-8").startswith("<!doctype html>")
    assert _run(state, "report", "--tier0", "--full")[0] == 2
    code, payload = _run(state, "report", "--full")
    assert code == 0 and "interventions" in payload["data"]


def test_usage_guards_before_pipeline(tmp_path: Path) -> None:
    state = tmp_path / "state"
    assert _run(state, "work", "submit")[0] == 2
    assert _run(state, "run")[0] == 2
    code, payload = _run(state, "show", "c1:0-0#0-1@abcdef12")
    assert code == 2 and "projection" in payload["error"]["details"]


def test_kernel_verify_detects_unaccounted(tmp_path: Path, run: str, board) -> None:
    ctx = cli.CommandContext(resolve_paths(tmp_path / "state"), AitopsyConfig(), True)
    with pytest.raises(CoverageError):
        kernel_verify(ctx, board, run, "quick")


def _walk_to_s5(state: Path) -> None:
    _answer(state, "bootstrap_ack", "yes")
    _answer(state, "inventory_confirm", "confirm")
    _answer(state, "web_exports", "none")
    conn = _board(state)
    ledger.create_run(conn, "r1")
    ledger.freeze_run(conn, "r1", [])
    conn.close()
    _answer(state, "ingest_done", "yes")
    assert _answer(state, "tier0_reviewed", "yes")["state"] == "S5_COMPUTE_PLAN"


def test_onboarding_tier0_only_completes_and_next_auto_advances(tmp_path: Path) -> None:
    state = tmp_path / "state"
    _walk_to_s5(state)
    _answer(state, "inference_mode", "none")
    _answer(state, "privacy_lane", "local_only")
    data = _answer(state, "buckets", "general_dev,personal=private")
    assert data["state"] == "S5_COMPUTE_PLAN" and not data["advanced"]
    assert data["effects"]["config_updates"]["privacy"]["bucket_floors"]["personal"] == "private"
    assert _answer(state, "run_preset", "fast")["state"] == "S6_RAG_SINK"
    _answer(state, "sink_kind", "jsonl_bundle")
    data = _answer(state, "sink_destination", "default")
    assert data["state"] == "S9_PROMOTE" and data["auto_advanced"][-1] == "S9_PROMOTE"
    assert {"S7_PILOT", "S8_FULL_RUN"} <= set(data["auto_advanced"])
    _answer(state, "promote_done", "yes")
    assert _answer(state, "schedule_cadence", "off")["complete"] is True
    # a state whose questions were answered earlier never deadlocks: `next` advances it
    conn = _board(state)
    conn.execute("UPDATE onboarding_state SET state = 'S4_TIER0_REPORT'")
    conn.commit()
    conn.close()
    code, payload = _run(state, "next")
    assert code == 0 and payload["data"]["state"] == "S10_CONTINUOUS"
    assert payload["data"]["auto_advanced"][0] == "S5_COMPUTE_PLAN"


def test_onboarding_pull_worker_lane_and_pilot_hint(tmp_path: Path) -> None:
    state = tmp_path / "state"
    _walk_to_s5(state)
    _answer(state, "inference_mode", "work_pull")
    _answer(state, "privacy_lane", "local_only")  # a local_only worker cannot run private chats
    _code, payload = _run(state, "next")
    assert payload["data"]["blocking_question"]["id"] == "worker_lane"  # explicit trust, no default
    assert [q["id"] for q in payload["data"]["optional_questions"]] == ["buckets"]
    assert _run(state, "answer", "worker_lane", "bogus")[0] == 2
    assert _answer(state, "worker_lane", "local_only")["state"] == "S5_COMPUTE_PLAN"
    assert _answer(state, "run_preset", "deep")["state"] == "S6_RAG_SINK"
    _answer(state, "sink_kind", "jsonl_bundle")
    data = _answer(state, "sink_destination", "default")
    assert data["state"] == "S7_PILOT" and "--preset deep" in data["command_hint"]
    assert "run --pilot" in data["command_hint"]
    data = _answer(state, "run_preset", "fast")  # earlier answers stay revisable
    assert data["state"] == "S7_PILOT" and "--preset fast" in data["command_hint"]
    # A completed pilot makes `run --resume` incremental: the pull full run re-plans first.
    full = _answer(state, "pilot_approve", "yes")["command_hint"]
    assert full.startswith("aitopsy plan-run --preset fast --json && aitopsy run --plan")
    cfg = load_config(resolve_paths(state).config_file)
    assert cfg.inference.mode == "work_pull" and cfg.inference.worker_lane == "local_only"


def _seed_uncompiled(state: Path) -> None:
    span = "c9:0-0#0-10@" + hash8("git status")
    conn = _board(state)
    try:
        interventions.create_proposal(
            conn,
            Proposal("pr-lazy", DetectorId.D1, ActuatorId.A1, "Allow git status", "D1[x]",
                     "prompts", "denied", 0, evidence=(SpanRef.parse(span),)),
            rank_score=1.0,
        )  # fmt: skip
        interventions.record_friction(
            conn,
            FrictionEvent("fx-lazy", DetectorId.D1, "c9", 0.5, span_ref=SpanRef.parse(span),
                          payload={"family": "git status", "kind": "APPROVAL_FRICTION"}),
        )  # fmt: skip
    finally:
        conn.close()


def test_apply_lazily_compiles_and_journals_before_board(tmp_path: Path, monkeypatch) -> None:
    state, root = tmp_path / "state", tmp_path / "home"
    (root / ".claude").mkdir(parents=True)
    settings = root / ".claude" / "settings.json"
    settings.write_bytes(b'{\r\n  "permissions": {"allow": []}\r\n}\r\n')
    original = settings.read_bytes()
    _seed_uncompiled(state)
    code, payload = _run(state, "apply", "--proposal", "pr-lazy", "--preview", "--root", str(root))
    assert code == 0 and payload["data"]["compiled"] and payload["data"]["ok"], payload
    assert settings.read_bytes() == original
    conn = _board(state)
    patch_hash = conn.execute("SELECT patch_hash FROM utilization_proposals").fetchone()[0]
    conn.close()
    assert patch_hash

    def boom(*_a, **_k):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(interventions, "start_intervention", boom)
    code, payload = _run(state, "apply", "--proposal", "pr-lazy", "--commit", "--root", str(root))
    assert code == 4 and payload["error"]["details"]["files_restored"] is True
    assert settings.read_bytes() == original
    jid = payload["error"]["details"]["journal_id"]
    assert (state / "journal" / jid / "cli_meta.json").is_file()
    monkeypatch.undo()
    code, payload = _run(state, "apply", "--proposal", "pr-lazy", "--commit", "--root", str(root))
    assert code == 0 and "Bash(git status:*)" in settings.read_text()
    assert _run(state, "revert", payload["data"]["journal_id"])[1]["data"]["restored"]
    assert settings.read_bytes() == original
