"""Golden Wave 9: scaffold -> unittest -> conformance -> catalog for a third-party adapter."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from aitopsy.adapters.catalog import list_catalog
from aitopsy.adapters.conformance import FixtureTransportRequired, verify_adapter
from aitopsy.commands.adapter_cmd import run_adapter
from aitopsy.config import config_from_mapping
from aitopsy.errors import ExitCode, UsageError, VerificationError

REPO = Path(__file__).resolve().parents[2]


def _scaffold(tmp_path: Path, name: str = "acme_notes") -> Path:
    out = run_adapter(SimpleNamespace(action="init", name=name, dir=str(tmp_path)),
                      SimpleNamespace(config=config_from_mapping({})))
    assert out["files"] == sorted(out["files"]) and Path(out["path"]).is_dir()
    return Path(out["path"])


def _fixture(root: Path, name: str) -> Path:
    fixture = root.parent / f"{name}-fixture"
    store = fixture / f".{name}"
    store.mkdir(parents=True)
    shutil.copy(root / "tests" / "fixtures" / "sample.json", store / "sample.json")
    return fixture


def test_scaffold_unittests_pass_and_conformance_is_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _scaffold(tmp_path)
    env_path = os.pathsep.join(map(str, (root / "src", REPO / "src")))
    done = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
        cwd=root, capture_output=True, text=True, timeout=120,
        env={**{k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR") if k in os.environ},
             "PYTHONPATH": env_path, "PYTHONUTF8": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    monkeypatch.syspath_prepend(str(root / "src"))
    src_ep = EntryPoint("acme_notes", "acme_notes.adapter:Adapter", "aitopsy.sources.v1")
    sink_ep = EntryPoint("acme_notes", "acme_notes.adapter:build_sink", "aitopsy.sinks.v1")
    cfg = config_from_mapping({"sources": {"max_trust": {"acme_notes": "PEER_AGENT"}}})
    fixture = _fixture(root, "acme_notes")
    src = verify_adapter("source:acme_notes", fixture=fixture, config=cfg,
                         source_eps=[src_ep], sink_eps=[sink_ep])
    assert src["ok"] and src["max_trust"] == "PEER_AGENT" and src["origin"] == "entry_point"
    assert {"snapshot_invariant", "second_changes_empty", "root_containment",
            "strictly_increasing_turns", "unique_native_ids"} <= set(src["passed"])
    assert (fixture / ".acme_notes" / "sample.json").read_bytes() != b""  # fixture untouched
    sink = verify_adapter("sink:acme_notes", source_eps=[src_ep], sink_eps=[sink_ep])
    assert sink["ok"] and {"double_upsert", "double_retract"} <= set(sink["passed"])
    with pytest.raises(UsageError):  # bare id matches a source and a sink
        verify_adapter("acme_notes", source_eps=[src_ep], sink_eps=[sink_ep])
    listed = list_catalog(config=cfg, source_eps=[src_ep], sink_eps=[sink_ep])
    mine = [a for a in listed["adapters"] if a["id"] == "acme_notes"]
    assert {a["kind"] for a in mine} == {"source", "sink"}
    assert json.dumps(listed) and listed["count"] == len(listed["adapters"])


def test_builtin_sink_conformance_and_network_sinks_need_fixture(tmp_path: Path) -> None:
    out = verify_adapter("sink:sqlite", source_eps=[], sink_eps=[])
    assert out["ok"] and out["origin"] == "builtin"
    with pytest.raises(FixtureTransportRequired) as err:
        verify_adapter("sink:ragflow", source_eps=[], sink_eps=[])
    assert err.value.exit_code == ExitCode.DEPENDENCY


def test_broken_adapter_reports_exit_4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _scaffold(tmp_path, "flaky_src")
    adapter = root / "src" / "flaky_src" / "adapter.py"
    adapter.write_text(adapter.read_text().replace(
        "seq=seq, locator", "seq=0, locator"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(root / "src"))
    ep = EntryPoint("flaky_src", "flaky_src.adapter:Adapter", "aitopsy.sources.v1")
    with pytest.raises(VerificationError) as err:
        verify_adapter("source:flaky_src", fixture=_fixture(root, "flaky_src"),
                       source_eps=[ep], sink_eps=[])
    report = err.value.details
    assert report["ok"] is False and report["max_trust"] == "UNTRUSTED_TOOL_OR_WEB"
    assert {"check": "strictly_increasing_turns", "reason": "failed"} in report["failures"]
