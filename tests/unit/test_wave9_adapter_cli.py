"""Wave 9: adapter list / init / verify CLI building blocks."""

from __future__ import annotations

import builtins
import os
import sys
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aitopsy.adapters import catalog, scaffold
from aitopsy.adapters.conformance import resolve_target, verify_adapter
from aitopsy.commands.adapter_cmd import run_adapter
from aitopsy.config import config_from_mapping
from aitopsy.errors import UsageError


def _ep(name: str, value: str, group: str = "aitopsy.sources.v1") -> EntryPoint:
    return EntryPoint(name, value, group)


def test_list_never_imports_and_flags_shadowing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "wave9_never_imported", raising=False)
    srcs = [_ep("codex", "wave9_never_imported:A"), _ep("mine", "wave9_never_imported:B"),
            _ep("dup", "wave9_never_imported:C"), _ep("dup", "wave9_never_imported:D")]
    sinks = [_ep("sqlite", "wave9_never_imported:S", "aitopsy.sinks.v1")]
    monkeypatch.setattr("aitopsy.sources.registry.builtin_adapters",
                        lambda: pytest.fail("builtin_adapters() must not run"))
    cfg = config_from_mapping({"sources": {"max_trust": {"mine": "PEER_AGENT"}}})
    out = catalog.list_catalog(config=cfg, source_eps=srcs, sink_eps=sinks)
    assert "wave9_never_imported" not in sys.modules
    rows = {(r["kind"], r["id"], r["origin"], r["target"]): r for r in out["adapters"]}
    assert rows[("source", "codex", "entry_point", "wave9_never_imported:A")]["shadowed"]
    assert rows[("sink", "sqlite", "entry_point", "wave9_never_imported:S")]["shadowed"]
    assert rows[("source", "dup", "entry_point", "wave9_never_imported:C")]["shadowed"]
    mine = rows[("source", "mine", "entry_point", "wave9_never_imported:B")]
    assert mine["configured"] and mine["max_trust"] == "PEER_AGENT" and not mine["shadowed"]
    keys = [(r["kind"], r["id"]) for r in out["adapters"]]
    assert keys == sorted(keys) and out["count"] == len(out["adapters"])


@pytest.mark.parametrize("name", ["", "Bad", "1abc", "a-b", "../x", "a" * 49, "a/b", "a b"])
def test_init_rejects_bad_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(UsageError):
        scaffold.init_adapter(name, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("require_symlinks")
def test_init_rejects_existing_symlink_and_bad_dir(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    with pytest.raises(UsageError):
        scaffold.init_adapter("taken", tmp_path)
    os.symlink(tmp_path / "elsewhere", tmp_path / "linked")
    with pytest.raises(UsageError):
        scaffold.init_adapter("linked", tmp_path)
    with pytest.raises(UsageError):
        scaffold.init_adapter("ok_name", tmp_path / "missing")
    real = tmp_path / "real"
    real.mkdir()
    os.symlink(real, tmp_path / "dirlink")
    with pytest.raises(UsageError):
        scaffold.init_adapter("ok_name", tmp_path / "dirlink")


def test_init_writes_package_and_rolls_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = scaffold.init_adapter("good_one", tmp_path)
    root = Path(out["path"])
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == sorted(
        ["pyproject.toml", "src/good_one/__init__.py", "src/good_one/adapter.py",
         "tests/fixtures/sample.json", "tests/test_adapter.py"])
    assert '"aitopsy.sources.v1"' in (root / "pyproject.toml").read_text()
    real_open = builtins.open
    calls = {"n": 0}

    def flaky(path: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if mode == "x":
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk full")
        return real_open(path, mode, *args, **kwargs)

    keep = tmp_path / "keep.txt"
    keep.write_text("pre-existing")
    monkeypatch.setattr(builtins, "open", flaky)
    with pytest.raises(OSError):
        scaffold.init_adapter("rolled", tmp_path)
    monkeypatch.setattr(builtins, "open", real_open)
    assert not (tmp_path / "rolled").exists() and keep.read_text() == "pre-existing"


def test_resolve_target_kinds() -> None:
    src = [_ep("both", "m:A")]
    snk = [_ep("both", "m:S", "aitopsy.sinks.v1")]
    assert resolve_target("codex", source_eps=[], sink_eps=[])[:2] == ("source", "codex")
    assert resolve_target("sink:sqlite", source_eps=[], sink_eps=[])[:2] == ("sink", "sqlite")
    assert resolve_target("source:both", source_eps=src, sink_eps=snk)[2] is src[0]
    for bad in ("both", "nope", "source:", "weird:codex", "sink:codex"):
        with pytest.raises(UsageError):
            resolve_target(bad, source_eps=src, sink_eps=snk)


def test_verify_source_needs_fixture_and_loads_only_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delitem(sys.modules, "wave9_other_plugin", raising=False)
    with pytest.raises(UsageError):
        verify_adapter("source:codex", source_eps=[], sink_eps=[])
    other = _ep("other", "wave9_other_plugin:X")
    with pytest.raises(UsageError):
        verify_adapter("source:codex", fixture=tmp_path / "missing", source_eps=[other],
                       sink_eps=[])
    assert "wave9_other_plugin" not in sys.modules


def test_run_adapter_dispatch(tmp_path: Path) -> None:
    ctx = SimpleNamespace(config=config_from_mapping({}))
    listed = run_adapter(SimpleNamespace(action="list"), ctx)
    assert listed["count"] >= 1
    made = run_adapter(SimpleNamespace(action="init", name="dispatch_me", dir=str(tmp_path)), ctx)
    assert Path(made["path"]).name == "dispatch_me"
    with pytest.raises(UsageError):
        run_adapter(SimpleNamespace(action="verify"), ctx)
    with pytest.raises(UsageError):
        run_adapter(SimpleNamespace(action="explode", name="x"), ctx)


def test_adapter_cli_kind_and_roots_roundtrip(tmp_path: Path, capsys) -> None:
    import json

    from aitopsy.cli import run as cli_run

    cfg = tmp_path / "cfg.toml"
    cfg.write_text("", encoding="utf-8")
    st = tmp_path / "st"
    assert cli_run([
        "adapter", "init", "cli_plug", "--kind", "source", "--dir", str(tmp_path),
        "--config", str(cfg), "--state-dir", str(st), "--json",
    ]) == 0
    init_res = json.loads(capsys.readouterr().out)["data"]
    assert init_res["kind"] == "source"
    toml = (Path(init_res["path"]) / "pyproject.toml").read_text(encoding="utf-8")
    assert '"aitopsy.sources.v1"' in toml and '"aitopsy.sinks.v1"' not in toml
    fx = tmp_path / "fx"
    proj = fx / ".claude" / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "sess1.jsonl").write_text(
        '{"type":"user","uuid":"u1","message":{"role":"user","content":"hello"}}\n',
        encoding="utf-8",
    )
    assert cli_run([
        "adapter", "verify", "claude_code", "--roots", str(fx),
        "--config", str(cfg), "--state-dir", str(st), "--json",
    ]) == 0
    ver = json.loads(capsys.readouterr().out)["data"]
    assert ver["ok"] and ver["target"] == "source:claude_code"
