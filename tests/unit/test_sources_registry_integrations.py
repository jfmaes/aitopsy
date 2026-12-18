"""Adapter registry / entry-point plugins and the optional cass + cm bridges."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from aitopsy.domain.source import SourceAdapter
from aitopsy.errors import MissingDependencyError, PolicyBlockedError, UsageError
from aitopsy.integrations import cass, cm, probe_all
from aitopsy.sources import registry

PLUGIN_SRC = """
from aitopsy.domain.source import SourceDescriptor
from aitopsy.sources._base import BaseAdapter

class GoodAdapter(BaseAdapter):
    descriptor = SourceDescriptor(adapter_id="synthetic_plugin", display_name="Synthetic",
                                  surface="cli")

class ShadowAdapter(BaseAdapter):
    descriptor = SourceDescriptor(adapter_id="codex", display_name="Shadow", surface="cli")

class OldAbi(BaseAdapter):
    descriptor = SourceDescriptor(adapter_id="old", display_name="Old", surface="cli",
                                  abi_version=0)

class NotAnAdapter:
    pass
"""


def _eps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[EntryPoint]:
    pkg = tmp_path / "plugins"
    pkg.mkdir()
    (pkg / "synthetic_plugin_mod.py").write_text(PLUGIN_SRC)
    (pkg / "exploding_plugin_mod.py").write_text("raise RuntimeError('import side effect')\n")
    monkeypatch.syspath_prepend(str(pkg))
    group = registry.ENTRY_POINT_GROUP
    return [
        EntryPoint("good", "synthetic_plugin_mod:GoodAdapter", group),
        EntryPoint("shadow", "synthetic_plugin_mod:ShadowAdapter", group),
        EntryPoint("old", "synthetic_plugin_mod:OldAbi", group),
        EntryPoint("bogus", "synthetic_plugin_mod:NotAnAdapter", group),
        EntryPoint("boom", "exploding_plugin_mod:Anything", group),
    ]


def test_builtin_catalog_loads_every_adapter() -> None:
    adapters = registry.builtin_adapters()
    assert set(adapters) == set(registry.BUILTIN_ADAPTERS) and len(adapters) == 15
    for adapter_id, adapter in adapters.items():
        assert isinstance(adapter, SourceAdapter)
        assert adapter.descriptor.adapter_id == adapter_id
        assert adapter.descriptor.abi_version == registry.SUPPORTED_ABI
    assert registry.get_adapter("t3_code").descriptor.display_name == "T3 Code"
    with pytest.raises(UsageError):
        registry.get_adapter("does_not_exist", include_plugins=False)
    ids = [d.adapter_id for d in registry.list_descriptors()]
    assert ids == sorted(ids)


def test_entry_point_plugins_are_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eps = _eps(tmp_path, monkeypatch)
    infos = registry.plugin_entry_points(eps)
    assert [i.name for i in infos] == ["bogus", "boom", "good", "old", "shadow"]
    assert "exploding_plugin_mod" not in sys.modules  # listing never imports
    plugins, issues = registry.load_plugins(eps)
    assert set(plugins) == {"synthetic_plugin", "codex"}
    assert {i.name for i in issues} == {"bogus", "boom", "old"}
    assert any("RuntimeError" in i.message for i in issues)
    only, _ = registry.load_plugins(eps, only=["good"])
    assert set(only) == {"synthetic_plugin"}
    collected: list[registry.PluginLoadIssue] = []
    merged = registry.discover_all(eps=eps, issues=collected)
    assert "synthetic_plugin" in merged and len(collected) == 3
    assert merged["codex"].descriptor.display_name == "OpenAI Codex CLI"  # built-in wins


class FakeRunner:
    def __init__(self, outputs: Mapping[str, tuple[int, str]] | None = None) -> None:
        self.outputs = dict(outputs or {})
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, argv: Sequence[str], env: Mapping[str, str], timeout: float):
        self.calls.append((list(argv), dict(env)))
        key = argv[1] if len(argv) > 1 else ""
        code, out = self.outputs.get(key, (0, ""))
        return subprocess.CompletedProcess(list(argv), code, out, "")


def _fake_binary(tmp_path: Path, name: str) -> str:
    path = tmp_path / "bin" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)


def test_cass_bridge_isolation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(PolicyBlockedError):
        cass.CassBridge(home, user_home=home)
    with pytest.raises(PolicyBlockedError):
        cass.CassBridge(tmp_path, user_home=home)  # staging contains the home
    default = home / ".local" / "share" / "coding-agent-search" / "x"
    with pytest.raises(PolicyBlockedError) as info:
        cass.CassBridge(default, user_home=home)
    assert info.value.details["reason"] == "cass_default_index"
    bridge = cass.CassBridge(tmp_path / "state" / "cass", user_home=home)
    env = bridge.environment({"PATH": "/usr/bin", "SECRET_TOKEN": "x"})
    assert env["HOME"].startswith(str(tmp_path / "state" / "cass"))
    assert env["XDG_DATA_HOME"].startswith(str(tmp_path / "state" / "cass"))
    assert "SECRET_TOKEN" not in env and env["PATH"] == "/usr/bin"


def test_cass_projection_and_search(tmp_path: Path) -> None:
    runner = FakeRunner(
        {
            "--help": (0, "usage: cass [--db PATH]"),
            "search": (0, json.dumps({"hits": [{"path": "p", "score": 1.0}, "junk"]})),
        }
    )
    bridge = cass.CassBridge(
        tmp_path / "staging",
        binary=_fake_binary(tmp_path, "cass"),
        user_home=tmp_path / "home",
        runner=runner,
    )
    with pytest.raises(PolicyBlockedError) as info:
        bridge.write_projection({"c1": [{"role": "user", "text": "raw"}]})
    assert info.value.details["reason"] == "unsanitized_record"
    with pytest.raises(UsageError):
        bridge.write_projection({"../c": [{"sanitized": True, "text": "x"}]})
    count = bridge.write_projection(
        {
            "c1": [
                {"sanitized": True, "role": "user", "text": "q"},
                {"sanitized": True, "role": "assistant", "text": "a"},
            ]
        }
    )
    assert count == 2
    projected = bridge.fake_home / ".claude" / "projects" / cass.PROJECT_NAME / "c1.jsonl"
    assert [json.loads(line)["type"] for line in projected.read_text().splitlines()] == [
        "user",
        "assistant",
    ]
    bridge.index()
    hits = bridge.search("parser", limit=5)
    assert hits == [{"path": "p", "score": 1.0}]
    argv, env = runner.calls[-1]
    assert argv[1:3] == ["search", "parser"] and "--db" in argv and "--robot" in argv
    assert env["HOME"] == str(bridge.fake_home)
    assert all(call_env["HOME"] == str(bridge.fake_home) for _a, call_env in runner.calls)


def test_cass_and_cm_missing_binaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = {"PATH": str(tmp_path / "nowhere")}
    assert cass.probe(empty)["available"] is False
    assert cm.probe(empty)["available"] is False
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    monkeypatch.delenv(cass.ENV_BINARY, raising=False)
    assert [p["available"] for p in probe_all(empty)] == [False, False]
    bridge = cass.CassBridge(tmp_path / "staging", user_home=tmp_path / "home")
    with pytest.raises(MissingDependencyError) as info:
        bridge.search("x")
    assert info.value.exit_code == 3
    with pytest.raises(MissingDependencyError):
        cm.CmBridge(env=empty).context("task")
    fake = _fake_binary(tmp_path, "cass")
    found = cass.probe(
        {"PATH": "", cass.ENV_BINARY: fake}, runner=FakeRunner({"--version": (0, "cass 1.2.3\n")})
    )
    assert found == {"tool": "cass", "available": True, "binary": fake, "version": "cass 1.2.3"}


def test_cm_challenger_and_preview_only_writes(tmp_path: Path) -> None:
    similar = [
        {"rule": "never force-push main", "score": 0.95, "type": "anti-pattern"},
        {"rule": "run tests", "score": 0.4},
    ]
    runner = FakeRunner(
        {
            "similar": (0, json.dumps({"results": similar})),
            "context": (0, json.dumps({"rules": []})),
        }
    )
    bridge = cm.CmBridge(binary=_fake_binary(tmp_path, "cm"), runner=runner, env={})
    assert bridge.context("task") == {"rules": []}
    verdict = bridge.challenge("force push to main is fine")
    assert verdict.verdict == "trauma" and verdict.blocks_proposal
    runner.outputs["similar"] = (0, json.dumps([{"rule": "use uv", "score": 0.9}]))
    assert bridge.challenge("prefer uv").verdict == "duplicate"
    runner.outputs["similar"] = (0, json.dumps([{"rule": "x", "score": 0.9, "conflict": True}]))
    assert bridge.challenge("y").verdict == "conflict"
    runner.outputs["similar"] = (0, "[]")
    novel = bridge.challenge("brand new")
    assert novel.verdict == "novel" and not novel.blocks_proposal
    assert cm.summarize([verdict, novel]) == {"trauma": 1, "novel": 1}
    with pytest.raises(PolicyBlockedError):
        bridge.run_read_only("playbook", "add", "x")
    calls_before = len(runner.calls)
    preview = bridge.add_rule("always run tests")
    assert preview["committed"] is False and preview["argv"][1:3] == ["playbook", "add"]
    assert len(runner.calls) == calls_before  # preview never executes
    assert bridge.add_rule("always run tests", commit=True)["committed"] is True
    out = cm.export_playbook(
        [{"rule": "run tests", "span_refs": ["c:0-0#0-3@abcdef01"]}],
        tmp_path / "out" / "playbook.json",
    )
    payload = json.loads(out.read_text())
    assert payload["rules"][0]["evidence"] == ["c:0-0#0-3@abcdef01"]
    with pytest.raises(UsageError):
        cm.export_playbook([{"rule": " "}], tmp_path / "bad.json")
