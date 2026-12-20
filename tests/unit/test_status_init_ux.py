"""Tests for v0.3.0 CLI UX: fast status, symlink-safe init, grouped help, human renderers."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest

from aitopsy import cli
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _make_claude_chat(home: Path, *, cwd: Path, text: str, conv_id: str) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:00Z",
            "message": {"role": "user", "content": f"Question about {text}"},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": f"Answer for {text}"}],
            },
        }),
    ]
    p = proj_dir / f"{conv_id}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_grouped_help_lists_all_sections_and_commands() -> None:
    help_text = cli.build_parser().format_help()
    assert "command groups:" in help_text
    assert "Quickstart & Local Mirror:" in help_text
    assert "Multi-Machine Sync:" in help_text
    assert "Forensic Audit & Review:" in help_text
    assert "find" in help_text
    assert "import-export" in help_text


def test_init_symlink_exists_and_force_template_vs_custom(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    real_cfg = tmp_path / "real" / "config.toml"
    real_cfg.parent.mkdir(parents=True)
    mirror_dir = tmp_path / "mirror"

    # 1) Initial init writes starter template with detail="prose"
    code, out, _ = _run_cli(
        "init",
        "--config-out", str(real_cfg),
        "--mirror-dir", str(mirror_dir),
        "--root", str(home),
        "--detail", "prose",
        "--json",
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["data"]["config_action"] == "written"
    assert payload["data"]["detail"] == "prose"

    # 2) --force succeeds on unmodified starter template (updates prose -> full)
    code2, out2, _ = _run_cli(
        "init",
        "--force",
        "--config-out", str(real_cfg),
        "--mirror-dir", str(mirror_dir),
        "--root", str(home),
        "--detail", "full",
        "--json",
    )
    assert code2 == 0
    payload2 = json.loads(out2)
    assert payload2["data"]["config_action"] == "written"
    assert payload2["data"]["detail"] == "full"
    assert 'detail = "full"' in real_cfg.read_text(encoding="utf-8")

    # 3) Symlink pointing to existing config reports "exists" without error when not writing
    if not sys.platform.startswith("win"):
        link_cfg = tmp_path / "xdg" / "config.toml"
        link_cfg.parent.mkdir(parents=True)
        os.symlink(real_cfg, link_cfg)

        code3, out3, _ = _run_cli(
            "init",
            "--config-out", str(link_cfg),
            "--mirror-dir", str(mirror_dir),
            "--root", str(home),
            "--json",
        )
        assert code3 == 0, out3
        assert json.loads(out3)["data"]["config_action"] == "exists"

        # --force STILL refuses overwriting through a symlink
        code4, out4, _ = _run_cli(
            "init",
            "--force",
            "--config-out", str(link_cfg),
            "--mirror-dir", str(mirror_dir),
            "--root", str(home),
            "--json",
        )
        assert code4 == 2
        assert json.loads(out4)["ok"] is False

    # 4) Human-readable init output has no raw Python dict repr
    code5, human_out, _ = _run_cli(
        "init",
        "--config-out", str(real_cfg),
        "--mirror-dir", str(mirror_dir),
        "--root", str(home),
    )
    assert code5 == 0
    assert "Config:" in human_out and "Next steps:" in human_out
    assert "{'harness':" not in human_out


def test_status_fast_default_scan_optin_symlink_and_open_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "proj"
    ws.mkdir()
    _make_claude_chat(home, cwd=ws, text="STATUS_TEST", conv_id="c-st")
    mirror_dir = tmp_path / "mirror"

    cfg_path = tmp_path / "real-config.toml"
    cfg_path.write_text(
        '[transcripts]\nisolated = "open"\nunknown_workspace = "hidden"\ntool_paths = "hidden"\n',
        encoding="utf-8",
    )
    export_transcripts(
        config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}}),
        mirror_dir,
        roots=[home],
        machine="devbox",
        sources=("claude_code",),
    )

    # Default status must NOT invoke live harness scanner
    import aitopsy.commands.ux_cmd as ux_cmd

    def _boom(*_a: object, **_kw: object) -> object:
        raise AssertionError("live scanner should not run without --scan or --root")

    monkeypatch.setattr(ux_cmd, "_discover_harness_summary", _boom)

    cfg_arg = cfg_path
    if not sys.platform.startswith("win"):
        link = tmp_path / "link-config.toml"
        os.symlink(cfg_path, link)
        cfg_arg = link

    code, out, _ = _run_cli("--config", str(cfg_arg), "status", "--out", str(mirror_dir), "--json")
    assert code == 0, out
    data = json.loads(out)["data"]
    assert data["harnesses_scanned"] is False
    assert data["harnesses_detected"] == []
    assert data["config_source"] == "flag"
    assert data["config_resolved"] == str(cfg_path.resolve())
    if not sys.platform.startswith("win"):
        assert data["config_symlink_target"] == str(cfg_path)
    assert data["mirror"]["open"][0]["conversations"] == 1
    assert any("transcripts.isolated='open'" in w for w in data["warnings"])
    assert data["privacy"]["unknown_workspace"] == "hidden"

    # Inherited unknown_workspace/tool_paths show effective values (never None)
    inh_cfg = tmp_path / "inh-config.toml"
    inh_cfg.write_text('[transcripts]\nisolated = "open"\n', encoding="utf-8")
    code_i, out_i, _ = _run_cli(
        "--config", str(inh_cfg), "status", "--out", str(mirror_dir), "--json"
    )
    assert code_i == 0
    idata = json.loads(out_i)["data"]
    assert idata["privacy"]["unknown_workspace"] == "open"
    assert idata["privacy"]["tool_paths"] == "open"
    assert all(
        f"transcripts.{k}='open'" in idata["warnings"][0]
        for k in ("isolated", "unknown_workspace", "tool_paths")
    )

    # Human renderer prints clean summary + privacy warning, zero dict repr
    code_h, human_out, _ = _run_cli("--config", str(cfg_arg), "status", "--out", str(mirror_dir))
    assert code_h == 0
    assert "Config:" in human_out
    assert "Mirror (" in human_out
    assert "PRIVACY WARNING" in human_out
    assert "{'machine':" not in human_out
    assert "pass --scan" in human_out
