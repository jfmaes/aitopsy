"""Synthetic, disposable mirrors, drop folders, sync credentials and host timers."""

from __future__ import annotations

import base64
import io
import json
import shlex
import sqlite3
import subprocess
import sys
import tarfile
import time
import zipfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from test_swarm_find_doctor import _write_synth_db

from aitopsy import cli, telemetry
from aitopsy.transcripts_cache import TranscriptCache, cache_file, read_export_status


def _run(root: Path, *args: str, expected: int = 0, human: bool = False):
    argv = [*args, "--state-dir", str(root / "state")]
    config = root / "config.toml"
    if config.exists():
        argv.extend(("--config", str(config)))
    if not human:
        argv.append("--json")
    out = io.StringIO()
    assert cli.run(argv, out=out, err=io.StringIO()) == expected, out.getvalue()
    if human:
        return out.getvalue()
    return json.loads(out.getvalue())["data" if expected == 0 else "error"]


def _mirror(root: Path) -> Path:
    mirror = root / "mirror"
    (root / "config.toml").write_text("[transcripts]\nout = " + json.dumps(str(mirror)))
    return mirror


def test_publish_harness_watermarks_and_legacy_read_only_fallback(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    stage = _write_synth_db(tmp_path / "stage", events=[
        {"conv_id": "first", "harness": "chatgpt_export"},
        {"conv_id": "second", "harness": "chatgpt_export"},
        {"conv_id": "local", "harness": "codex"},
    ])
    old = "2001-02-01T04:00:00Z"
    with closing(sqlite3.connect(stage)) as conn, conn:
        conn.execute("UPDATE conversations SET first_ts_utc=?, last_ts_utc=NULL", (old,))
        conn.execute("UPDATE conversations SET last_ts_utc=? WHERE conv_id='first'",
                     ("2001-02-02T04:00:00Z",))
    folder = mirror / "hidden" / "sample"
    telemetry.publish_staged_telemetry(
        folder, stage, lane="hidden", machine="sample", detail="prose", zone_name="UTC",
        generation="a" * 64, md_digest="b" * 64, db_sha256=telemetry._sha256_file(stage),
        conversations_count=3, events_count=3,
    )
    manifest = folder / telemetry.TELEMETRY_MANIFEST_NAME
    data = json.loads(manifest.read_text())
    expected = {
        "codex": {"conversations": 1, "latest_activity": old},
        "chatgpt_export": {"conversations": 2, "latest_activity": "2001-02-02T04:00:00Z"},
    }
    assert data.pop("harnesses") == expected
    with patch("sqlite3.connect", side_effect=AssertionError("manifest must suffice")):
        status = _run(tmp_path, "status")
    assert status["mirror"]["hidden"][0]["harnesses"] == expected
    stale = [w for w in status["warnings"] if "WEB EXPORT STALE" in w]
    assert len(stale) == 1 and "chatgpt_export" in stale[0] and "--scan-drops" in stale[0]
    human = _run(tmp_path, "status", human=True)
    assert "chatgpt_export" in human and expected["chatgpt_export"]["latest_activity"] in human
    checks = _run(tmp_path, "doctor")["checks"]
    assert any("WEB EXPORT STALE" in c["message"] and c["status"] == "warn"
               and "--scan-drops" in c["remediation"] for c in checks)

    manifest.write_text(json.dumps(data))
    db = folder / telemetry.TELEMETRY_DB_NAME
    before = db.stat().st_mtime_ns, db.read_bytes()
    with patch("sqlite3.connect", wraps=sqlite3.connect) as connect:
        assert _run(tmp_path, "status")["mirror"]["hidden"][0]["harnesses"] == expected
    assert "mode=ro" in connect.call_args.args[0]
    assert (db.stat().st_mtime_ns, db.read_bytes()) == before
    assert set(folder.iterdir()) == {db, manifest}
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE conversations RENAME COLUMN first_ts_utc TO started_at")
        conn.execute("ALTER TABLE conversations RENAME COLUMN last_ts_utc TO last_activity")
    assert _run(tmp_path, "status")["mirror"]["hidden"][0]["harnesses"] == expected
    db.write_bytes(b"broken")
    assert _run(tmp_path, "status")["mirror"]["hidden"][0]["harnesses"] == {}


def test_only_warn_when_newest_web_activity_is_over_thirty_days_old(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    now = datetime.now(UTC)
    for lane, age in (("open", 31), ("hidden", 29)):
        folder = mirror / lane / "sample"
        folder.mkdir(parents=True)
        harnesses = {
            name: {"conversations": 1, "latest_activity": (now - timedelta(days=days)).isoformat()}
            for name, days in (("claude_export", age), ("gemini_export", 31),
                               ("perplexity_export", 33), ("grok_export", 34), ("codex", 99))
        }
        harnesses["chatgpt_export"] = {"conversations": 1, "latest_activity": "invalid"}
        (folder / telemetry.TELEMETRY_MANIFEST_NAME).write_text(json.dumps({
            "harnesses": harnesses,
        }))
    warnings = " ".join(_run(tmp_path, "status")["warnings"])
    for name in ("gemini_export", "perplexity_export", "grok_export"):
        assert warnings.count(name) == 1
    assert all(name not in warnings for name in ("claude_export", "codex", "chatgpt_export"))


def test_cached_freeze_reasons_are_bounded_and_do_not_echo_free_text(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    mirror.mkdir()
    (mirror / ".transcripts.sample.lock").touch()
    cache = cache_file(tmp_path / "state" / "cache", mirror, "sample")
    result = {
        "complete": False, "open_frozen": True, "detail": "prose", "time_zone": "UTC",
        "unreadable": 0, "hidden": {}, "conversations": {}, "open_unknown_workspaces": {},
        "pending_codex_gaps": 0, "recovered_codex_gaps": 0, "resolved_history_workspaces": 0,
        "issues": ["codex: snapshot failed (OSError)", "discovery: discovery_truncated",
                   "/example/never_echo", {"code": "never_echo", "message": "never_echo"}] * 30,
        "incomplete": {"fingerprint_failed": 1, "never_echo": 4},
        "not_written": {"unknown_workspace": 2, "never_echo": 9},
    }
    with closing(TranscriptCache(cache)) as writer:
        writer.invalidate()
        writer.record_export_status(result, [])
    assert "never_echo" not in str(read_export_status(cache)["issues"])
    for cmd in ("status", "doctor"):
        data = _run(tmp_path, cmd)
        assert "never_echo" not in str(data)
        warnings = data["warnings"] if cmd == "status" else [
            c["message"] for c in data["checks"] if c["id"] == "mirror.export"
        ]
        frozen = next(w for w in warnings if "OPEN FROZEN" in w)
        assert len(frozen) < 600 and frozen.count("discovery_truncated") == 1
        assert "snapshot_failed" in frozen and "fingerprint_failed" in frozen
        assert "unknown_workspace" in frozen and "--explain" in frozen

    # Legacy summary with no recorded cause must give an honest diagnosis and next step.
    with closing(TranscriptCache(cache)) as writer:
        legacy = {**result, "issues": [], "incomplete": {}, "not_written": {}}
        writer.record_export_status(legacy, [])
    warning, = _run(tmp_path, "status")["warnings"]
    assert "OPEN FROZEN" in warning and "unavailable" in warning and "--explain" in warning


def test_server_auth_offline_missing_expired_and_opaque_tokens(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "config.toml").write_text(
        '[sync]\nbackend="aitopsy_server"\nlanes=["open","private"]\n'
        'token_env="FIXTURE_OPEN"\nprivate_token_env="FIXTURE_PRIVATE"\n'
    )
    monkeypatch.delenv("FIXTURE_OPEN", raising=False)
    payload = base64.urlsafe_b64encode(json.dumps({"exp": time.time() - 10}).encode())
    token = "head." + payload.decode().rstrip("=") + ".tail"
    monkeypatch.setenv("FIXTURE_PRIVATE", token)
    with patch("socket.socket.connect", side_effect=AssertionError("offline only")):
        for cmd in ("status", "doctor"):
            data = _run(tmp_path, cmd)
            notes = str(data["warnings" if cmd == "status" else "checks"])
            assert "missing" in notes and "expired" in notes and token not in notes
            assert "FIXTURE_OPEN" in notes and "FIXTURE_PRIVATE" in notes
            assert "aitopsy status" in notes
        monkeypatch.setenv("FIXTURE_OPEN", "opaque-example")
        monkeypatch.setenv("FIXTURE_PRIVATE", "another-opaque-example")
        assert _run(tmp_path, "status")["warnings"] == []


def test_schedule_discovers_external_timers_without_a_local_spec(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    units = tmp_path / ".config" / "systemd" / "user"
    units.mkdir(parents=True)
    wanted = ["aitopsy-sync.timer", "aitopsy.timer"]
    for name in (*wanted, "another.timer", "aitopsy.service"):
        (units / name).touch()
    with patch("subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess([], 0, "inactive\nactive\n")
        status = _run(tmp_path, "schedule", "status")
        assert not status["installed"] and status["host_active"] is True
        assert status["host_units"] == wanted
        assert run.call_args.args[0] == ["systemctl", "--user", "is-active", *wanted]
        assert run.call_args.kwargs["timeout"] == 1.5
        assert _run(tmp_path, "status")["schedule"]["host_active"] is True
        assert "aitopsy-sync.timer" in _run(tmp_path, "status", human=True)
        run.return_value = subprocess.CompletedProcess([], 3, "inactive\ninactive\n")
        assert _run(tmp_path, "schedule", "status")["host_active"] is False
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("systemctl", 1.5)):
            run.side_effect = error
            unavailable = _run(tmp_path, "schedule", "status")
            assert unavailable["host_units"] == wanted and unavailable["host_active"] is None


def _zip(path: Path, payload: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("chat.html", "<html></html>")
        archive.writestr("conversations.json", payload)


def test_scan_drops_filters_before_open_and_only_publishes_verified_exports(
    tmp_path: Path, monkeypatch,
) -> None:
    home, other = tmp_path / "home", tmp_path / "other"
    downloads, desktop = home / "Downloads", other / "Desktop"
    downloads.mkdir(parents=True)
    desktop.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("AITOPSY_WINDOWS_HOME", str(other))
    monkeypatch.setattr("aitopsy.discovery.roots.detect_platform_key", lambda **_: "wsl")
    blocked = [downloads / "sealed-folder.zip", downloads / "exclude.zip"]
    (tmp_path / "config.toml").write_text(
        '[privacy]\nrestricted_terms=["sealed"]\n[sources]\nexclude='
        + json.dumps([str(blocked[1])])
        + '\n[transcripts]\nprivate_sources=["chatgpt_export"]\nunknown_workspace="open"\n'
    )
    good = downloads / "complete.zip"
    payload = json.dumps([{"id": "sample", "mapping": {
        "one": {"id": "one", "parent": None, "children": [], "message": {
            "author": {"role": "user"}, "create_time": 1,
            "content": {"content_type": "text", "parts": ["Fixture question"]},
        }},
    }}])
    _zip(good, payload)
    for path in blocked:
        _zip(path, '[{"mapping": {}}]')
    for suffix in (".crdownload", ".part", ".partial", ".download", ".tmp"):
        tmp = downloads / ("pending.zip" + suffix)
        tmp.write_bytes(good.read_bytes())
        blocked.append(tmp)
    (downloads / "short.zip").write_bytes(good.read_bytes()[:30])
    _zip(downloads / "damaged.zip", '[{"mapping":')
    (downloads / "other.json").write_text('{"theme":"blue"}')
    (desktop / "renamed.json").write_text('[{"chat_messages":[]}]')
    with zipfile.ZipFile(desktop / "unrelated.zip", "w") as z:
        z.writestr("notes.txt", "unrelated")
    with zipfile.ZipFile(downloads / "unsafe.zip", "w") as z:
        z.writestr("../conversations.json", payload)
        z.writestr("chat.html", "ignored")
    for suffix in ("tar", "tar.gz", "tgz"):
        part = json.dumps([{"conversation": {"id": suffix}, "responses": []}]).encode()
        with tarfile.open(desktop / ("archive." + suffix), "w" if suffix == "tar" else "w:gz") as t:
            member = tarfile.TarInfo("prod-grok-backend.json")
            member.size = len(part)
            t.addfile(member, io.BytesIO(part))

    def guard(opener):
        def checked(target, *args, **kwargs):
            if isinstance(target, (Path, str)):
                assert Path(target) not in blocked
            return opener(target, *args, **kwargs)
        return checked

    with patch("builtins.open", guard(open)), patch("io.open", guard(io.open)):
        first = _run(tmp_path, "import-export", "--scan-drops")
        assert first == dict(scanned_dirs=2, imported=5, already_registered=0, skipped_incomplete=8)
        inbox = tmp_path / "state" / "inbox"
        assert len(list(inbox.iterdir())) == 5
        again = _run(tmp_path, "import-export", "--scan-drops")
        assert again == {**first, "imported": 0, "already_registered": 5}
        assert _run(tmp_path, "import-export", str(good))["already_registered"] is True
        assert len(list(inbox.iterdir())) == 5
    mirror = tmp_path / "mirror"
    profile = tmp_path / "empty-profile"
    profile.mkdir()
    result = _run(tmp_path, "transcripts", "--root", str(profile), "--root", str(inbox),
                  "--out", str(mirror), "--source", "chatgpt_export", "--machine", "sample")
    assert result["complete"] and result["conversations"] == {"open": 0, "hidden": 1}
    assert not (mirror / "open" / "sample" / telemetry.TELEMETRY_DB_NAME).exists()


def test_scan_drops_cli_contract(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = cli.build_parser()
    help_text = subprocess.check_output(
        [sys.executable, "-m", "aitopsy", "import-export", "--help"], text=True
    )
    schema = json.loads((repo / "schemas/v1/cli.json").read_text())["$defs"]["arguments"]
    docs = (repo / "docs/cli-and-config.md").read_text(encoding="utf-8")
    assert "--scan-drops" in help_text and "[path]" in help_text
    assert "--scan-drops" in schema["properties"]["import-export"]["const"]
    example = "aitopsy import-export --scan-drops --json"
    assert example in docs and parser.parse_args(shlex.split(example)[1:]).scan_drops
    assert parser.parse_args(["import-export", "sample.zip"]).path == "sample.zip"
    for extra in ([], ["sample.zip", "--scan-drops"], ["--scan-drops", "--provider", "grok"]):
        assert _run(tmp_path, "import-export", *extra, expected=2)["code"] == "usage_error"


def test_drop_layouts_and_tar_end_markers(tmp_path: Path, monkeypatch) -> None:
    for key in ("HOME", "USERPROFILE", "AITOPSY_WINDOWS_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    with zipfile.ZipFile(downloads / "renamed.zip", "w") as archive:
        archive.writestr("renamed.json", '[{"chat_messages":[]}]')
    with zipfile.ZipFile(downloads / "official.zip", "w") as archive:
        archive.writestr("threads.json", '[{"entries":[{"query":"synthetic"}]}]')
    payload = b'[{"mapping":{}}]'
    for suffix in ("tar", "tgz"):
        path = downloads / ("short." + suffix)
        with tarfile.open(path, "w" if suffix == "tar" else "w:gz") as bundle:
            member = tarfile.TarInfo("conversations.json")
            member.size = len(payload)
            bundle.addfile(member, io.BytesIO(payload))
        data = path.read_bytes()
        path.write_bytes(data[:1024] if suffix == "tar" else data[:-6])
    (downloads / "conversations.json").write_text("[{")
    counts = _run(tmp_path, "import-export", "--scan-drops")
    inbox = tmp_path / "state" / "inbox"
    manifests = inbox.glob("*/manifest.json")
    staged = sorted(json.loads(p.read_bytes())["source_name"] for p in manifests)
    assert staged == ["official.zip", "renamed.zip"]
    assert counts["skipped_incomplete"] == 3


def test_inbox_only_generic_web_exports_keep_provider_watermarks(tmp_path: Path, monkeypatch):
    for key in ("HOME", "USERPROFILE", "AITOPSY_WINDOWS_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    with zipfile.ZipFile(downloads / "threads.zip", "w") as archive:
        archive.writestr("threads.json", json.dumps([{"entries": [{
            "query": "Synthetic question", "created_at": "2001-02-01T04:00:00Z",
        }]}]))
    activity = [{"header": "Gemini Apps", "title": "Prompted fixture",
                 "time": "2001-02-01T04:00:00Z"}]
    with zipfile.ZipFile(downloads / "takeout.zip", "w") as archive:
        archive.writestr("Takeout/My Activity/Gemini Apps/MyActivity.json", json.dumps(activity))
    (downloads / "renamed.json").write_text(json.dumps([
        {**activity[0], "title": "Prompted second sample", "time": "2001-02-02T04:00:00Z"}
    ]))
    assert _run(tmp_path, "import-export", "--scan-drops")["imported"] == 3
    profile = tmp_path / "empty-profile"
    profile.mkdir()
    plan = _run(tmp_path, "plan-run", "--root", str(profile))
    assert plan["accounting"]["chats_total"] == 3
    mirror = _mirror(tmp_path)
    result = _run(tmp_path, "transcripts", "--root", str(profile), "--root",
                  str(tmp_path / "state" / "inbox"), "--out", str(mirror), "--machine", "sample",
                  "--source", "generic_export", "--unknown-workspace", "hidden")
    assert result["complete"] and result["conversations"] == {"open": 0, "hidden": 3}
    status = _run(tmp_path, "status")
    indexed = status["mirror"]["hidden"][0]["harnesses"]
    assert indexed["gemini_export"]["conversations"] == 2
    assert indexed["perplexity_export"]["conversations"] == 1
    assert sum("WEB EXPORT STALE" in w for w in status["warnings"]) == 2
