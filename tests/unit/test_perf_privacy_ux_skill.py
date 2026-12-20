"""Tests for performance fast-path, enhanced privacy classification, UX commands & Agent Skill."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from aitopsy.cli import main as cli_main
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import _is_sensitive_secret_path, export_transcripts


def _make_claude_chat(
    home: Path, *, cwd: Path, text: str, conv_id: str, tool_path: str | None = None
) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    assistant_blocks: list[dict[str, object]] = [{"type": "text", "text": f"Done: {text}"}]
    if tool_path:
        assistant_blocks.insert(
            0,
            {
                "type": "tool_use",
                "id": f"tu-{conv_id}",
                "name": "Read",
                "input": {"file_path": tool_path},
            },
        )
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:00Z",
            "message": {"role": "user", "content": f"Check {text}"},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": assistant_blocks,
            },
        }),
    ]
    p = proj_dir / f"{conv_id}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _run_cli_json(argv: list[str]) -> tuple[int, dict[str, object]]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = cli_main([*argv, "--json"])
    return code, json.loads(buf.getvalue())


def test_private_marker_sensitive_paths_and_explain(tmp_path: Path) -> None:
    # Unit checks for high-precision sensitive secret paths
    assert _is_sensitive_secret_path("/home/alice/.ssh/id_ed25519")
    assert _is_sensitive_secret_path("/home/alice/.aws/credentials")
    assert _is_sensitive_secret_path("/srv/app/.env.production")
    assert not _is_sensitive_secret_path("/srv/app/.env.example")
    assert not _is_sensitive_secret_path("/srv/app/README.md")

    home = tmp_path / "home"
    pub_ws = tmp_path / "public-app"
    pub_ws.mkdir()
    priv_ws = tmp_path / "marked-private"
    priv_sub = priv_ws / "nested" / "pkg"
    priv_sub.mkdir(parents=True)
    (priv_ws / ".aitopsy-private").write_text("", encoding="utf-8")

    # 1) Public workspace -> open
    _make_claude_chat(home, cwd=pub_ws, text="PUBLIC_OK", conv_id="c-pub")
    # 2) Ancestor .aitopsy-private marker -> hidden
    _make_claude_chat(home, cwd=priv_sub, text="MARKER_PRIVATE", conv_id="c-marker")
    # 3) Public workspace touching ~/.ssh/id_ed25519 -> hidden (tool_paths)
    _make_claude_chat(
        home, cwd=pub_ws, text="TOUCHED_SSH", conv_id="c-ssh",
        tool_path="/home/alice/.ssh/id_ed25519",
    )
    # 4) Public workspace touching .env.example -> stays open!
    _make_claude_chat(
        home, cwd=pub_ws, text="TOUCHED_ENV_EXAMPLE", conv_id="c-env-ex",
        tool_path=str(pub_ws / ".env.example"),
    )

    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}})
    out = tmp_path / "mirror"
    res = export_transcripts(
        cfg, out, roots=[home], machine="devbox", sources=("claude_code",), explain=True
    )
    assert res["conversations"] == {"open": 2, "hidden": 2}
    assert "explain" in res
    assert len(res["explain"]["open"]) == 2
    assert len(res["explain"]["hidden"]) == 2

    # Fast-path hits on unchanged repeat run, and bypasses when force=True
    res_fast = export_transcripts(
        cfg, out, roots=[home], machine="devbox", sources=("claude_code",)
    )
    assert res_fast.get("fast_path") is True
    assert res_fast["written"] == {"open": 0, "hidden": 0}

    res_forced = export_transcripts(
        cfg, out, roots=[home], machine="devbox", sources=("claude_code",), force=True
    )
    assert res_forced.get("fast_path") is None


def test_ux_init_status_and_skill_commands(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "proj"
    ws.mkdir()
    _make_claude_chat(home, cwd=ws, text="HELLO_UX", conv_id="c-ux")

    cfg_file = tmp_path / "cfg" / "config.toml"
    mirror_dir = tmp_path / "mirror"

    # 1) aitopsy init creates starter config.toml & hide.txt (respects --detail toggle)
    code, env = _run_cli_json([
        "init", "--config-out", str(cfg_file), "--mirror-dir", str(mirror_dir),
        "--root", str(home), "--detail", "full",
    ])
    assert code == 0 and env["ok"] is True
    data = env["data"]
    assert isinstance(data, dict)
    assert data["config_action"] == "written"
    assert data["detail"] == "full"
    assert data["hide_action"] == "written"
    assert cfg_file.is_file()
    assert 'detail = "full"' in cfg_file.read_text(encoding="utf-8")
    assert (mirror_dir / "hide.txt").is_file()

    # Re-running init without --force preserves existing files
    code2, env2 = _run_cli_json([
        "init", "--config-out", str(cfg_file), "--mirror-dir", str(mirror_dir),
        "--root", str(home),
    ])
    assert code2 == 0 and env2["data"]["config_action"] == "exists"

    # 2) aitopsy status reports harnesses & mirror counts
    export_transcripts(
        config_from_mapping({"transcripts": {"isolated": "hidden"}}),
        mirror_dir,
        roots=[home],
        machine="devbox",
        sources=("claude_code",),
    )
    code3, env3 = _run_cli_json([
        "--config", str(cfg_file), "status", "--out", str(mirror_dir), "--root", str(home)
    ])
    assert code3 == 0 and env3["ok"] is True
    st = env3["data"]
    assert st["mirror"]["open"][0]["conversations"] == 1
    assert any(h["harness"] == "claude_code" for h in st["harnesses_detected"])

    # 3) aitopsy skill show & install
    code4, env4 = _run_cli_json(["skill", "show"])
    assert code4 == 0 and "name: aitopsy" in env4["data"]["content"]

    skills_dir = tmp_path / "my-skills"
    code5, env5 = _run_cli_json(["skill", "install", "--dir", str(skills_dir)])
    assert code5 == 0 and env5["data"]["action"] == "installed"
    installed = skills_dir / "aitopsy" / "SKILL.md"
    assert installed.is_file()
    assert "name: aitopsy" in installed.read_text(encoding="utf-8")

    # Idempotent without --force
    code6, env6 = _run_cli_json(["skill", "install", "--dir", str(skills_dir)])
    assert code6 == 0 and env6["data"]["action"] == "exists"


def test_p0_fast_path_invalidates_on_marker_md_tamper_and_deep_ancestor(tmp_path: Path) -> None:
    from aitopsy.sources._visibility import is_redacted
    from aitopsy.transcripts import _has_private_marker

    # Non-ASCII / soft-hyphen and punctuated visibility check
    assert is_redacted({"type": "redacted\u00ad_thinking"})
    assert is_redacted({"type": "re-dacted_thinking"})

    # Refined secret-file rules (P2)
    assert _is_sensitive_secret_path("/app/.env.test")
    assert _is_sensitive_secret_path("/home/alice/.git-credentials")
    assert _is_sensitive_secret_path("/etc/ssl/server.pem")
    assert not _is_sensitive_secret_path("/home/alice/.ssh/known_hosts")
    assert not _is_sensitive_secret_path("/home/alice/.ssh/id_ed25519.pub")

    # Deep 10-level workspace finds ancestor .aitopsy-private (P1-3)
    deep_root = tmp_path / "deep-priv"
    deep_leaf = deep_root.joinpath(*[f"d{i}" for i in range(10)])
    deep_leaf.mkdir(parents=True)
    (deep_root / ".aitopsy-private").write_text("", encoding="utf-8")
    assert _has_private_marker(str(deep_leaf))
    # Relative workspace never matches process CWD
    assert not _has_private_marker("relative/path/only")

    home = tmp_path / "home"
    ws = tmp_path / "app"
    ws.mkdir()
    _make_claude_chat(home, cwd=ws, text="ALPHA_WORK", conv_id="c-alpha")

    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}})
    out = tmp_path / "mirror"

    r1 = export_transcripts(cfg, out, roots=[home], machine="box", sources=("claude_code",))
    assert r1["conversations"] == {"open": 1, "hidden": 0}
    open_root = out / "open" / "box"
    md_files = [p for p in open_root.rglob("*.md")]
    assert len(md_files) >= 1

    # P1-2a: deleting an open/ markdown file must invalidate fast-path and restore it
    md_files[0].unlink()
    r2 = export_transcripts(cfg, out, roots=[home], machine="box", sources=("claude_code",))
    assert r2.get("fast_path") is None
    assert md_files[0].is_file()

    # P1-2b: dropping a stray file into open/ must invalidate fast-path and prune it
    stray = open_root / "zz-stray.md"
    stray.write_text("stray", encoding="utf-8")
    r3 = export_transcripts(cfg, out, roots=[home], machine="box", sources=("claude_code",))
    assert r3.get("fast_path") is None
    assert not stray.exists()

    # P0-1: adding .aitopsy-private after export must bust fast-path and move chat to hidden/
    (ws / ".aitopsy-private").write_text("", encoding="utf-8")
    r4 = export_transcripts(cfg, out, roots=[home], machine="box", sources=("claude_code",))
    assert r4.get("fast_path") is None
    assert r4["conversations"] == {"open": 0, "hidden": 1}


def test_p1_init_force_refuses_active_rules_and_private_sources(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    mirror_dir = tmp_path / "mirror"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    # P1-6: init --force must refuse overwriting config.toml/hide.txt with active rules
    cfg_file.write_text('[sources]\nexclude = ["*secret-client*"]\n', encoding="utf-8")
    (mirror_dir / "hide.txt").write_text("model: ollama/*\n", encoding="utf-8")
    code, env = _run_cli_json([
        "init", "--force", "--config-out", str(cfg_file), "--mirror-dir", str(mirror_dir),
    ])
    assert code != 0 and env["ok"] is False
    assert "*secret-client*" in cfg_file.read_text(encoding="utf-8")
    assert "ollama/*" in (mirror_dir / "hide.txt").read_text(encoding="utf-8")

    # Per-harness privacy via config private_sources AND hide.txt harness:
    home = tmp_path / "home"
    ws = tmp_path / "public-ws"
    ws.mkdir()
    _make_claude_chat(home, cwd=ws, text="CLAUDE_CHAT", conv_id="c-claude")

    cfg_priv = config_from_mapping({
        "transcripts": {
            "isolated": "open",
            "unknown_workspace": "open",
            "tool_paths": "open",
            "private_sources": ["claude_code"],
        }
    })
    out1 = tmp_path / "out-cfg"
    res1 = export_transcripts(
        cfg_priv, out1, roots=[home], machine="box", sources=("claude_code",)
    )
    assert res1["conversations"] == {"open": 0, "hidden": 1}
    assert res1["hidden"] == {"private_source": 1}

    # Same via hide.txt `harness: claude_code`
    cfg_open = config_from_mapping({
        "transcripts": {"isolated": "open", "unknown_workspace": "open", "tool_paths": "open"}
    })
    out2 = tmp_path / "out-hide"
    out2.mkdir()
    (out2 / "hide.txt").write_text("harness: claude_code\n", encoding="utf-8")
    res2 = export_transcripts(
        cfg_open, out2, roots=[home], machine="box", sources=("claude_code",)
    )
    assert res2["conversations"] == {"open": 0, "hidden": 1}
    assert res2["hidden"] == {"private_source": 1}


def test_scrub_hidden_toggle_and_parallel_exact_parity(tmp_path: Path) -> None:
    home = tmp_path / "home"
    pub_ws = tmp_path / "pub-app"
    priv_ws = tmp_path / "priv-app"
    pub_ws.mkdir()
    priv_ws.mkdir()
    (priv_ws / ".aitopsy-private").write_text("", encoding="utf-8")

    # Synthetic token (safe dummy format matching github_token rule)
    dummy_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    _make_claude_chat(home, cwd=pub_ws, text=f"Public token {dummy_tok}", conv_id="c-open-tok")
    _make_claude_chat(home, cwd=priv_ws, text=f"Private token {dummy_tok}", conv_id="c-priv-tok")

    # 1) Default scrub_hidden=True scrubs BOTH open/ and hidden/
    cfg_default = config_from_mapping({"transcripts": {"isolated": "hidden", "workers": 1}})
    out_def = tmp_path / "out-def"
    export_transcripts(cfg_default, out_def, roots=[home], machine="box", sources=("claude_code",))
    open_txt = "\n".join(p.read_text(encoding="utf-8") for p in (out_def / "open").rglob("*.md"))
    hid_txt = "\n".join(p.read_text(encoding="utf-8") for p in (out_def / "hidden").rglob("*.md"))
    assert dummy_tok not in open_txt
    assert dummy_tok not in hid_txt

    # 2) scrub_hidden=False preserves raw token in hidden/ while open/ stays scrubbed!
    cfg_keep = config_from_mapping({
        "transcripts": {"isolated": "hidden", "scrub_hidden": False, "workers": 1}
    })
    out_keep = tmp_path / "out-keep"
    export_transcripts(cfg_keep, out_keep, roots=[home], machine="box", sources=("claude_code",))
    open_txt2 = "\n".join(p.read_text(encoding="utf-8") for p in (out_keep / "open").rglob("*.md"))
    hid_txt2 = "\n".join(p.read_text(encoding="utf-8") for p in (out_keep / "hidden").rglob("*.md"))
    assert dummy_tok not in open_txt2
    assert dummy_tok in hid_txt2

    # 2b) [privacy].disabled_rules selectively disables a rule & rejects typos
    import pytest

    from aitopsy.errors import ConfigError

    with pytest.raises(ConfigError):
        config_from_mapping({"privacy": {"disabled_rules": ["not_a_real_rule_id"]}})
    cfg_dis = config_from_mapping({
        "privacy": {"disabled_rules": ["github_token"]},
        "transcripts": {"isolated": "hidden", "workers": 1},
    })
    out_dis = tmp_path / "out-dis"
    export_transcripts(cfg_dis, out_dis, roots=[home], machine="box", sources=("claude_code",))
    open_dis = "\n".join(p.read_text(encoding="utf-8") for p in (out_dis / "open").rglob("*.md"))
    assert dummy_tok in open_dis

    # 3) Parallel (workers=2 on 52 chats) matches serial (workers=1) byte-for-byte!
    par_home = tmp_path / "par-home"
    for i in range(52):
        _make_claude_chat(
            par_home,
            cwd=pub_ws if i % 4 else priv_ws,
            text=f"Parallel parity turn {i} hello world",
            conv_id=f"c-par-{i:03d}",
        )
    out_ser = tmp_path / "out-ser"
    out_par = tmp_path / "out-par"
    res_ser = export_transcripts(
        config_from_mapping({"transcripts": {"isolated": "hidden", "workers": 1}}),
        out_ser,
        roots=[par_home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    res_par = export_transcripts(
        config_from_mapping({"transcripts": {"isolated": "hidden", "workers": 2}}),
        out_par,
        roots=[par_home],
        time_zone="UTC",
        machine="box",
        sources=("claude_code",),
    )
    assert res_ser["conversations"] == res_par["conversations"] == {"open": 39, "hidden": 13}
    for lane in ("open", "hidden"):
        ser_mds = {
            p.relative_to(out_ser / lane).as_posix(): p.read_bytes()
            for p in (out_ser / lane).rglob("*.md")
        }
        par_mds = {
            p.relative_to(out_par / lane).as_posix(): p.read_bytes()
            for p in (out_par / lane).rglob("*.md")
        }
        assert ser_mds == par_mds
        ser_man = json.loads((out_ser / lane / "box" / ".telemetry.manifest.json").read_text())
        par_man = json.loads((out_par / lane / "box" / ".telemetry.manifest.json").read_text())
        assert ser_man["generation"] == par_man["generation"]


