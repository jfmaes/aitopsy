"""Hermetic tests for Slice 3: private remote LanceDB over S3 / Azure / LAN."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import SinkConfig, config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.paths import AppPaths
from aitopsy.sinks.vector_common import lancedb_remote_is_private
from aitopsy.sinks.vector_factories import build_lancedb_sink


def _install_fake_lancedb(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    mod = types.ModuleType("lancedb")

    def _connect(uri: str, **kwargs: Any) -> Any:
        calls.append((uri, kwargs))
        return type("FakeDb", (), {"table_names": lambda _self: []})()

    mod.connect = _connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lancedb", mod)
    return calls


def test_lancedb_remote_is_private_exact_origin_and_loopback() -> None:
    priv_ep = "https://garage.example.test:3900"
    # Public S3 / Azure without matching private_endpoint -> False
    assert not lancedb_remote_is_private("s3://my-bucket/lancedb", private_endpoint=priv_ep)
    assert not lancedb_remote_is_private(
        "s3://my-bucket/lancedb",
        storage_options={"aws_endpoint": "https://garage.example.test:9999"},
        private_endpoint=priv_ep,
    )
    # Exact-origin private_endpoint match -> True
    assert lancedb_remote_is_private(
        "s3://my-bucket/lancedb",
        storage_options={"aws_endpoint": priv_ep},
        private_endpoint=priv_ep,
    )
    # Loopback endpoint -> True
    assert lancedb_remote_is_private(
        "az://aitopsy/lancedb",
        storage_options={"azure_storage_endpoint": "http://127.0.0.1:10000"},
    )
    # Direct HTTPS URI matching private_endpoint -> True
    assert lancedb_remote_is_private(priv_ep + "/db", private_endpoint=priv_ep)

    # P0-3: Cross-scheme endpoint spoofing MUST return False
    assert not lancedb_remote_is_private(
        "az://c/t", storage_options={"aws_endpoint": "http://127.0.0.1:9"}
    )
    assert not lancedb_remote_is_private(
        "s3://bkt/t", storage_options={"account_url": "http://127.0.0.1:9"}
    )
    assert not lancedb_remote_is_private(
        "gs://bkt/t", storage_options={"endpoint": "http://127.0.0.1:9"}
    )
    with pytest.raises(ConfigError, match="case-colliding"):
        lancedb_remote_is_private(
            "s3://bkt/t",
            storage_options={"aws_endpoint": "http://127.0.0.1:9", "AWS_ENDPOINT": "http://x"},
        )


def test_build_lancedb_sink_remote_private_and_cloud_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fake_lancedb(monkeypatch)
    paths = AppPaths(
        config_file=tmp_path / "config.toml",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
    )
    priv_ep = "https://garage.example.test:3900"

    # 1) Public s3:// cannot unlock private even with accept_private=True
    cfg_pub = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    sink_pub_cfg = SinkConfig(
        kind="lancedb",
        destination="s3://public-bucket/lancedb",
        options={"accept_private": True, "lanes": ["private"]},
    )
    with pytest.raises((ConfigError, PolicyBlockedError)):
        build_lancedb_sink(sink_pub_cfg, paths, cfg_pub)

    # 2) Self-hosted s3:// with exact-origin [sync].private_endpoint + accept_private=True works
    cfg_priv = config_from_mapping({
        "sync": {"private_endpoint": priv_ep, "region": "garage"},
    })
    sink_priv_cfg = SinkConfig(
        kind="lancedb",
        destination="s3://private-bucket/lancedb",
        options={
            "accept_private": True,
            "storage_options": {"aws_endpoint": priv_ep},
        },
    )
    sink = build_lancedb_sink(sink_priv_cfg, paths, cfg_priv)
    assert PrivacyLane.PRIVATE in sink.capabilities.lanes
    assert PrivacyLane.LOCAL_ONLY in sink.capabilities.lanes
    assert calls[-1][0] == "s3://private-bucket/lancedb"
    assert calls[-1][1]["storage_options"] == {
        "aws_endpoint": priv_ep,
        "region": "garage",
    }

    # 3) Non-string storage_options rejected cleanly
    bad_cfg = SinkConfig(
        kind="lancedb",
        destination="s3://private-bucket/lancedb",
        options={"storage_options": {"bad": 123}},
    )
    with pytest.raises(ConfigError, match="storage_options"):
        build_lancedb_sink(bad_cfg, paths, cfg_priv)

    # 4) P1-4: proxy_url option or HTTPS_PROXY env var blocked on private-lane LanceDB
    proxy_opt_cfg = SinkConfig(
        kind="lancedb",
        destination="s3://private-bucket/lancedb",
        options={
            "accept_private": True,
            "storage_options": {"aws_endpoint": priv_ep, "proxy_url": "http://127.0.0.1:8888"},
        },
    )
    with pytest.raises(PolicyBlockedError, match="proxy option"):
        build_lancedb_sink(proxy_opt_cfg, paths, cfg_priv)

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    with pytest.raises(PolicyBlockedError, match="environment proxy"):
        build_lancedb_sink(sink_priv_cfg, paths, cfg_priv)
