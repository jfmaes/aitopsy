"""Tests for preview-first, reversible ``aitopsy hook install`` / ``uninstall``."""

from __future__ import annotations

import io
import json
import os
import shlex
import sys
from pathlib import Path

from aitopsy import cli


def _split_cmd(cmd: str) -> list[str]:
    if os.name == "nt":
        return [
            tok[1:-1] if len(tok) >= 2 and tok[0] == '"' == tok[-1] else tok
            for tok in shlex.split(cmd, posix=False)
        ]
    return shlex.split(cmd, posix=True)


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
    installed_cmd = after_claude["hooks"]["Stop"][1]["hooks"][0]["command"]
    tokens = _split_cmd(installed_cmd)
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


def test_direct_wsl_execution_is_detected_without_parsing_shell_commands() -> None:
    from aitopsy.commands.hook_install import _is_aitopsy_mirror_cmd

    prefix = "wsl.exe --distribution Ubuntu --exec "
    command = "/home/example/.local/bin/aitopsy hook mirror --detach"
    assert _is_aitopsy_mirror_cmd(prefix + command)
    assert not _is_aitopsy_mirror_cmd(prefix + "echo " + command)
    assert not _is_aitopsy_mirror_cmd(prefix + "bash -c '" + command + "'")
    assert not _is_aitopsy_mirror_cmd(prefix + command.replace("mirror", "recall"))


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
    tokens = _split_cmd(cmd)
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

    # Relative [transcripts].out from config file (no --out CLI flag) also resolves absolute
    code_cfg, out_cfg, _ = _run_cli(
        "--config", "rel.toml",
        "hook", "install", "--target", "claude", "--dir", str(base), "--json",
    )
    assert code_cfg == 0, out_cfg
    cfg_cmd = json.loads(out_cfg)["data"]["command"]
    cfg_parsed = cli.build_parser().parse_args(_split_cmd(cfg_cmd)[1:])
    assert Path(cfg_parsed.out) == (tmp_path / "cfg-mirror").resolve()


def test_hook_install_antigravity_cursor_grok_and_all_autodetect(tmp_path: Path) -> None:
    """Antigravity, Cursor, and Grok Build targets match each harness's native hook schema."""
    base = tmp_path / "home"
    (base / ".claude").mkdir(parents=True)
    (base / ".codex").mkdir(parents=True)
    (base / ".gemini" / "config").mkdir(parents=True)
    (base / ".cursor").mkdir(parents=True)
    (base / ".grok").mkdir(parents=True)

    # Seed unrelated hooks that MUST survive install & uninstall
    agy_path = base / ".gemini" / "config" / "hooks.json"
    agy_path.write_text(
        json.dumps(
            {
                "lint-checker": {
                    "PostToolUse": [
                        {
                            "matcher": "run_command",
                            "hooks": [{"type": "command", "command": "./lint.sh"}],
                        }
                    ]
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    cur_path = base / ".cursor" / "hooks.json"
    cur_path.write_text(
        json.dumps(
            {"version": 1, "hooks": {"stop": [{"command": "echo existing-cursor"}]}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    mirror = tmp_path / "mirror"
    code, out, _ = _run_cli(
        "hook", "install", "--target", "all", "--dir", str(base),
        "--out", str(mirror), "--commit", "--json",
    )
    assert code == 0, out
    data = json.loads(out)["data"]
    assert data["writes"] == 5
    targets = [f["target"] for f in data["files"]]
    assert targets == ["claude", "codex", "antigravity", "cursor", "grok"]

    # 1) Antigravity: top-level named key with flat Stop list + --protocol=antigravity
    agy_doc = json.loads(agy_path.read_text(encoding="utf-8"))
    assert "lint-checker" in agy_doc
    agy_stop = agy_doc["aitopsy-mirror"]["Stop"]
    assert isinstance(agy_stop, list) and len(agy_stop) == 1
    agy_tokens = _split_cmd(agy_stop[0]["command"])
    agy_parsed = cli.build_parser().parse_args(agy_tokens[1:])
    assert agy_parsed.action == "mirror" and agy_parsed.detach is True
    assert agy_parsed.protocol == "antigravity"
    assert Path(agy_parsed.out) == mirror.resolve()

    # 2) Cursor: version=1, lowercase flat hooks.stop + --protocol=cursor
    cur_doc = json.loads(cur_path.read_text(encoding="utf-8"))
    assert cur_doc["version"] == 1
    assert len(cur_doc["hooks"]["stop"]) == 2
    assert cur_doc["hooks"]["stop"][0]["command"] == "echo existing-cursor"
    cur_tokens = _split_cmd(cur_doc["hooks"]["stop"][1]["command"])
    cur_parsed = cli.build_parser().parse_args(cur_tokens[1:])
    assert cur_parsed.protocol == "cursor" and cur_parsed.detach is True

    # 3) Grok Build: standalone ~/.grok/hooks/aitopsy-mirror.json
    grok_path = base / ".grok" / "hooks" / "aitopsy-mirror.json"
    assert grok_path.is_file()
    grok_doc = json.loads(grok_path.read_text(encoding="utf-8"))
    assert len(grok_doc["hooks"]["Stop"]) == 1

    # 4) Idempotent re-install across all 5 targets -> 0 writes
    code_id, out_id, _ = _run_cli(
        "hook", "install", "--target", "all", "--dir", str(base),
        "--out", str(mirror), "--commit", "--json",
    )
    assert code_id == 0 and json.loads(out_id)["data"]["writes"] == 0

    # 5) Uninstall cleans all 5 targets, preserving unrelated hooks & deleting empty grok file
    code_un, out_un, _ = _run_cli(
        "hook", "uninstall", "--target", "all", "--dir", str(base), "--commit", "--json",
    )
    assert code_un == 0 and json.loads(out_un)["data"]["writes"] == 5
    agy_after = json.loads(agy_path.read_text(encoding="utf-8"))
    assert "lint-checker" in agy_after and "aitopsy-mirror" not in agy_after
    cur_after = json.loads(cur_path.read_text(encoding="utf-8"))
    assert cur_after["hooks"]["stop"] == [{"command": "echo existing-cursor"}]
    assert not grok_path.exists()


def test_hook_mirror_protocol_stdout_and_windows_quoting(
    tmp_path: Path, monkeypatch
) -> None:
    """Antigravity/Cursor --protocol emits strict Stop JSON; Windows uses double-quoting."""
    from aitopsy.commands.hook_install import _is_aitopsy_mirror_cmd, build_mirror_hook_command

    state = tmp_path / "state"
    mirror = tmp_path / "mirror"

    # Antigravity protocol emits exact strict protojson {"decision": ""}
    code_a, out_a, _ = _run_cli(
        "--state-dir", str(state),
        "hook", "mirror", "--out", str(mirror), "--protocol", "antigravity",
    )
    assert code_a == 0
    assert out_a == '{"decision": ""}\n'
    assert json.loads(out_a) == {"decision": ""}

    # Cursor protocol emits exact empty JSON object {}
    code_c, out_c, _ = _run_cli(
        "--state-dir", str(state),
        "hook", "mirror", "--out", str(mirror), "--protocol", "cursor",
    )
    assert code_c == 0
    assert out_c == "{}\n"
    assert json.loads(out_c) == {}

    # Windows cmd /c quoting uses double quotes (never POSIX single quotes)
    win_cmd = build_mirror_hook_command(
        out_dir=tmp_path / "my mirror",
        protocol="antigravity",
        shell_style="windows",
    )
    assert "'" not in win_cmd
    assert '"' in win_cmd
    assert _is_aitopsy_mirror_cmd(win_cmd)
    # Cross-platform Windows executable path detection (hand-edited Windows config read on POSIX)
    assert _is_aitopsy_mirror_cmd(r'"C:\Program Files\aitopsy\aitopsy.exe" hook mirror --detach')


def test_pypi_listing_metadata_and_readme_links() -> None:
    """pyproject.toml and README.md stay clean for PyPI rendering (no 404 relative links)."""
    import re
    import tomllib

    repo_root = Path(__file__).resolve().parents[2]
    meta = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta.get("authors"), "pyproject.toml must declare authors for PyPI metadata"
    urls = meta.get("urls") or {}
    for key in ("Homepage", "Repository", "Documentation", "Issues"):
        assert urls.get(key, "").startswith("https://"), f"missing project.urls.{key}"

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "raw.githubusercontent.com/jfmaes/aitopsy/assets/aitopsy-banner.png" in readme
    assert "releases/download/v0.2.0/aitopsy-banner.png" not in readme
    # Every markdown link target in README must be absolute (http/https/mailto) or anchor-only
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", readme):
        href = match.group(1).strip()
        assert href.startswith(("https://", "http://", "#", "mailto:")), (
            f"relative README link breaks on PyPI: {href!r}"
        )
