"""Tests for zero-daemon ``aitopsy hook mirror`` (cold/busy skip, push-on-change, detach)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from aitopsy import cli
from aitopsy.errors import RetryableError


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_hook_mirror_skips_cold_and_busy_and_pushes_only_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aitopsy.remote.client as remote_client
    import aitopsy.transcripts as transcripts_mod

    state = tmp_path / "state"
    mirror = tmp_path / "mirror"
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f'[transcripts]\nout = "{mirror.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setenv("AITOPSY_CACHE_DIR", str(tmp_path / "cache"))

    def outcome() -> str:
        code, raw, _ = _run_cli("--config", str(cfg_file), "--state-dir", str(state),
                                "hook", "status", "--dir", str(tmp_path), "--json")
        assert code == 0
        last = json.loads(raw)["data"]["last_mirror"]
        assert set(last) == {"outcome", "at"} and last["at"].endswith("Z")
        return last["outcome"]

    # 1) Cold cache -> exits 0 with skipped="cold", never pushes
    calls: list[dict[str, Any]] = []
    pushes: list[dict[str, Any]] = []

    def _fake_export_cold(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"skipped": "cold", "complete": False}

    def _fake_push(*args: Any, **kwargs: Any) -> dict[str, Any]:
        pushes.append(kwargs)
        return {"pushed": True}

    monkeypatch.setattr(transcripts_mod, "export_transcripts", _fake_export_cold)
    monkeypatch.setattr(remote_client, "push_lane", _fake_push)

    code, out, _ = _run_cli(
        "--config", str(cfg_file), "--state-dir", str(state),
        "hook", "mirror", "--machine", "box1", "--push", "--json",
    )
    assert code == 0, out
    data = json.loads(out)["data"]
    assert data["hook"] == "mirror"
    assert data["skipped"] == "cold"
    assert outcome() == "cold"
    assert calls and calls[0]["require_warm"] is True
    assert calls[0]["cache_dir"] is not None
    assert pushes == []

    # 2) Busy lock (RetryableError) -> exits 0 with skipped="busy"
    def _fake_export_busy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RetryableError("another run holds the lock")

    monkeypatch.setattr(transcripts_mod, "export_transcripts", _fake_export_busy)
    code2, out2, _ = _run_cli(
        "--config", str(cfg_file), "--state-dir", str(state),
        "hook", "mirror", "--machine", "box1", "--json",
    )
    assert code2 == 0, out2
    assert json.loads(out2)["data"]["skipped"] == "busy"
    assert outcome() == "busy"

    # 3) Warm refresh that updates open manifest generation -> triggers push_lane once
    man_dir = mirror / "open" / "box1"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / ".telemetry.manifest.json").write_text(
        json.dumps({"generation": "a" * 64}), encoding="utf-8"
    )

    def _fake_export_warm_same(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"complete": True, "fast_path": True}

    monkeypatch.setattr(transcripts_mod, "export_transcripts", _fake_export_warm_same)
    code3, out3, _ = _run_cli(
        "--config", str(cfg_file), "--state-dir", str(state),
        "hook", "mirror", "--machine", "box1", "--push", "--json",
    )
    assert code3 == 0, out3
    d3 = json.loads(out3)["data"]
    assert d3["generation_changed"] is False and d3["pushed"] is None and pushes == []

    def _fake_export_warm_changed(*args: Any, **kwargs: Any) -> dict[str, Any]:
        (man_dir / ".telemetry.manifest.json").write_text(
            json.dumps({"generation": "b" * 64}), encoding="utf-8"
        )
        return {"complete": True, "written": {"open": 1, "hidden": 0}}

    monkeypatch.setattr(transcripts_mod, "export_transcripts", _fake_export_warm_changed)
    code4, out4, _ = _run_cli(
        "--config", str(cfg_file), "--state-dir", str(state),
        "hook", "mirror", "--machine", "box1", "--push", "--json",
    )
    assert code4 == 0, out4
    d4 = json.loads(out4)["data"]
    assert d4["generation_changed"] is True
    assert d4["pushed"] == {"pushed": True}
    assert len(pushes) == 1 and pushes[0]["machine"] == "box1"
    assert outcome() == "complete"
    monkeypatch.setattr(transcripts_mod, "export_transcripts", lambda *a, **k: {"complete": False})
    _run_cli("--config", str(cfg_file), "--state-dir", str(state),
             "hook", "mirror", "--machine", "box1", "--json")
    assert outcome() == "incomplete"


def test_hook_mirror_detach_spawns_one_shot_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aitopsy.commands.hook_cmd as hook_cmd

    spawned: list[list[str]] = []

    class _FakeProc:
        pid = 42424

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(hook_cmd.subprocess, "Popen", _fake_popen)
    code, out, _ = _run_cli(
        "--state-dir", str(tmp_path / "state"),
        "hook", "mirror", "--out", str(tmp_path / "m"), "--push", "--detach", "--json",
    )
    assert code == 0, out
    data = json.loads(out)["data"]
    assert data["detached"] is True and data["pid"] == 42424
    assert len(spawned) == 1
    assert "--detach" not in spawned[0] and "--push" in spawned[0]


def test_hook_mirror_handles_dotted_hostname_and_push_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default hostname with dots (e.g. macOS *.local) must sanitize cleanly without --machine."""
    import socket

    import aitopsy.remote.client as remote_client
    import aitopsy.transcripts as transcripts_mod
    from aitopsy.errors import BackendError

    monkeypatch.setattr(socket, "gethostname", lambda: "Jeans-MacBook-Pro.local")

    mirror = tmp_path / "mirror"
    state = tmp_path / "state"
    # 1) Real export_transcripts with require_warm=True on cold cache succeeds (exits 0, cold)
    code_cold, out_cold, _ = _run_cli(
        "--state-dir", str(state),
        "hook", "mirror", "--out", str(mirror), "--json",
    )
    assert code_cold == 0, out_cold
    cold_data = json.loads(out_cold)["data"]
    assert cold_data["skipped"] == "cold"
    assert cold_data["machine"] == "Jeans-MacBook-Pro"

    # 2) Push failure after successful warm refresh returns push_error without crashing hook
    man_dir = mirror / "open" / "Jeans-MacBook-Pro"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / ".telemetry.manifest.json").write_text(
        json.dumps({"generation": "1" * 64}), encoding="utf-8"
    )

    def _fake_warm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assert kwargs.get("machine") is None
        (man_dir / ".telemetry.manifest.json").write_text(
            json.dumps({"generation": "2" * 64}), encoding="utf-8"
        )
        return {"complete": True, "machine": "Jeans-MacBook-Pro"}

    def _failing_push(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise BackendError("remote unreachable")

    monkeypatch.setattr(transcripts_mod, "export_transcripts", _fake_warm)
    monkeypatch.setattr(remote_client, "push_lane", _failing_push)

    code_err, out_err, _ = _run_cli(
        "--state-dir", str(state),
        "hook", "mirror", "--out", str(mirror), "--push", "--json",
    )
    assert code_err == 0, out_err
    err_data = json.loads(out_err)["data"]
    assert err_data["machine"] == "Jeans-MacBook-Pro"
    assert err_data["generation_changed"] is True
    assert err_data["pushed"] is None
    assert "remote unreachable" in err_data["push_error"]
