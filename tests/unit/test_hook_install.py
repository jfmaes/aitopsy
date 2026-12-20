"""Tests for preview-first, reversible ``aitopsy hook install`` / ``uninstall``."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

from aitopsy import cli


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_hook_install_preview_commit_idempotent_and_uninstall_preserves_user_hooks(
    tmp_path: Path,
) -> None:
    base = tmp_path / "home"
    claude_dir = base / ".claude"
    codex_dir = base / ".codex"
    claude_dir.mkdir(parents=True)
    codex_dir.mkdir(parents=True)

    # Seed existing user settings & hooks that MUST be preserved intact
    claude_cfg = claude_dir / "settings.json"
    claude_cfg.write_text(
        json.dumps(
            {
                "theme": "dark",
                "hooks": {
                    "SessionStart": [
                        {"matcher": "", "hooks": [{"type": "command", "command": "echo hi"}]}
                    ],
                    "Stop": [
                        {
                            "matcher": "",
                            "hooks": [{"type": "command", "command": "echo custom-stop"}],
                        }
                    ],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    codex_cfg = codex_dir / "hooks.json"
    codex_cfg.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {"matcher": "", "hooks": [{"type": "command", "command": "echo codex"}]}
                    ]
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    orig_claude = claude_cfg.read_text(encoding="utf-8")
    orig_codex = codex_cfg.read_text(encoding="utf-8")

    mirror = tmp_path / "my mirror"

    # 1) Preview-only by default: zero writes, returns unified diffs & commit_hint
    code, out, _ = _run_cli(
        "hook", "install", "--target", "all", "--dir", str(base),
        "--out", str(mirror), "--json",
    )
    assert code == 0, out
    data = json.loads(out)["data"]
    assert data["mode"] == "preview" and data["writes"] == 0
    assert "commit_hint" in data
    assert len(data["files"]) == 2
    assert all(
        f["op"] == "added" and f["changed"] and "aitopsy hook mirror" in f["diff"]
        for f in data["files"]
    )
    assert claude_cfg.read_text(encoding="utf-8") == orig_claude
    assert codex_cfg.read_text(encoding="utf-8") == orig_codex

    # 2) Commit writes both files and preserves all existing settings & hooks
    code_c, out_c, _ = _run_cli(
        "hook", "install", "--target", "all", "--dir", str(base),
        "--out", str(mirror), "--commit", "--json",
    )
    assert code_c == 0, out_c
    cdata = json.loads(out_c)["data"]
    assert cdata["mode"] == "commit" and cdata["writes"] == 2
    assert "revert_hint" in cdata

    after_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert after_claude["theme"] == "dark"
    assert len(after_claude["hooks"]["SessionStart"]) == 1
    assert len(after_claude["hooks"]["Stop"]) == 2
    assert after_claude["hooks"]["Stop"][0]["hooks"][0]["command"] == "echo custom-stop"
    import shlex

    installed_cmd = after_claude["hooks"]["Stop"][1]["hooks"][0]["command"]
    tokens = shlex.split(installed_cmd)
    assert tokens[:4] == ["aitopsy", "hook", "mirror", "--detach"]
    assert f"--out={mirror.resolve()}" in tokens

    after_codex = json.loads(codex_cfg.read_text(encoding="utf-8"))
    assert len(after_codex["hooks"]["SessionStart"]) == 1
    assert len(after_codex["hooks"]["Stop"]) == 1

    # 3) Repeat install is idempotent (unchanged, 0 writes, no duplicate Stop entries)
    code_id, out_id, _ = _run_cli(
        "hook", "install", "--target", "all", "--dir", str(base),
        "--out", str(mirror), "--commit", "--json",
    )
    assert code_id == 0
    id_data = json.loads(out_id)["data"]
    assert id_data["writes"] == 0
    assert all(f["op"] == "unchanged" for f in id_data["files"])

    # 4) Updating flags (--push) updates existing entry in place (still 2 Stop entries, not 3)
    code_up, out_up, _ = _run_cli(
        "hook", "install", "--target", "claude", "--dir", str(base),
        "--out", str(mirror), "--push", "--commit", "--json",
    )
    assert code_up == 0
    assert json.loads(out_up)["data"]["files"][0]["op"] == "updated"
    updated_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert len(updated_claude["hooks"]["Stop"]) == 2
    assert "--push" in updated_claude["hooks"]["Stop"][1]["hooks"][0]["command"]

    # 5) Uninstall removes ONLY aitopsy entries and keeps all user hooks untouched
    code_un, out_un, _ = _run_cli(
        "hook", "uninstall", "--target", "all", "--dir", str(base), "--commit", "--json",
    )
    assert code_un == 0, out_un
    undata = json.loads(out_un)["data"]
    assert undata["writes"] == 2
    assert all(f["op"] == "removed" for f in undata["files"])

    final_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert final_claude["theme"] == "dark"
    assert len(final_claude["hooks"]["SessionStart"]) == 1
    assert len(final_claude["hooks"]["Stop"]) == 1
    assert final_claude["hooks"]["Stop"][0]["hooks"][0]["command"] == "echo custom-stop"

    final_codex = json.loads(codex_cfg.read_text(encoding="utf-8"))
    assert len(final_codex["hooks"]["SessionStart"]) == 1
    assert "Stop" not in final_codex["hooks"]

    # 6) Human output renders cleanly
    code_h, hout, _ = _run_cli("hook", "install", "--target", "claude", "--dir", str(base))
    assert code_h == 0 and "Hook install (preview" in hout and "Preview only." in hout


def test_hook_install_security_guards_symlink_and_malformed_json(tmp_path: Path) -> None:
    base = tmp_path / "home"
    (base / ".claude").mkdir(parents=True)

    # 1) Malformed JSON rejected cleanly (exit 2)
    bad_cfg = base / ".claude" / "settings.json"
    bad_cfg.write_text("{not valid json", encoding="utf-8")
    code_bad, _, _ = _run_cli("hook", "install", "--target", "claude", "--dir", str(base), "--json")
    assert code_bad == 2

    # 2) Newline injection in --out rejected cleanly (exit 2)
    bad_cfg.write_text("{}\n", encoding="utf-8")
    code_nl, _, _ = _run_cli(
        "hook", "install", "--target", "claude", "--dir", str(base),
        "--out", "/tmp/a\nb", "--json",
    )
    assert code_nl == 2

    # 3) Symlinked target file refused on POSIX
    if not sys.platform.startswith("win"):
        real = tmp_path / "real.json"
        real.write_text("{}\n", encoding="utf-8")
        bad_cfg.unlink()
        os.symlink(real, bad_cfg)
        code_sym, _, _ = _run_cli(
            "hook", "install", "--target", "claude", "--dir", str(base), "--commit", "--json"
        )
        assert code_sym == 2
        bad_cfg.unlink()

    # 4) Directory at settings.json path rejected cleanly in preview (exit 2)
    dir_base = tmp_path / "dir_home"
    (dir_base / ".claude" / "settings.json").mkdir(parents=True)
    code_dir, _, _ = _run_cli(
        "hook", "install", "--target", "claude", "--dir", str(dir_base), "--json"
    )
    assert code_dir == 2


def test_hook_install_resolves_relative_paths_and_preserves_hint_flags(
    tmp_path: Path, monkeypatch
) -> None:
    """Relative --out, --config, and --state-dir MUST be written as absolute paths."""
    import shlex

    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "rel.toml"
    cfg.write_text('[transcripts]\nout = "./cfg-mirror"\n', encoding="utf-8")
    base = tmp_path / "home"
    base.mkdir()

    code, out, _ = _run_cli(
        "--config", "rel.toml", "--state-dir", "./st",
        "hook", "install", "--target", "claude", "--dir", str(base),
        "--out", "./mirror-rel", "--push", "--json",
    )
    assert code == 0, out
    data = json.loads(out)["data"]
    cmd = data["command"]
    tokens = shlex.split(cmd)
    parsed = cli.build_parser().parse_args(tokens[1:])
    assert Path(parsed.out).is_absolute()
    assert Path(parsed.out) == (tmp_path / "mirror-rel").resolve()
    assert Path(parsed.config).is_absolute()
    assert Path(parsed.config) == cfg.resolve()
    assert Path(parsed.state_dir).is_absolute()
    assert Path(parsed.state_dir) == (tmp_path / "st").resolve()
    assert parsed.push is True and parsed.detach is True

    # commit_hint preserves all preview flags (--dir, --out, --config, --state-dir, --push)
    hint = data["commit_hint"]
    assert str(base.resolve()) in hint
    assert str((tmp_path / "mirror-rel").resolve()) in hint
    assert "--push" in hint and "--commit" in hint
