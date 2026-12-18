"""Route pre-selection honors derived lanes; private extraction stays separate from delivery.

Config-only checks plus one synthetic real-CLI run; loopback addresses are never
contacted (route selection performs no I/O).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy import deployment
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.delivery import held_private, resolve_destination
from aitopsy.pipeline.triage import private_extraction_allowed
from aitopsy.sinks.lanes import remote_lanes
from aitopsy.sinks.private_delivery import can_deliver_private, connector_private_capable
from aitopsy.sinks.routing import configured_lanes, select_route_for_doc

LOOP = "http://127.0.0.1:9"
SHARED = {"route_id": "team", "kind": "external_http", "destination": LOOP}
PRIVATE = {"route_id": "mine", "kind": "external_http", "destination": LOOP,
           "options": {"accept_private": True}}
DOC = {"artifact_id": "ar1", "version": 1, "kind": "rule", "project_key": "proj-a",
       "lane": "private", "bucket": "general_dev", "title": "t", "body": "b"}


def _cfg(*routes: dict[str, Any], **privacy: Any) -> AitopsyConfig:
    data: dict[str, Any] = {"sink": {"routes": [dict(r) for r in routes]}}
    if privacy:
        data["privacy"] = privacy
    return config_from_mapping(data)


def _picked(cfg: AitopsyConfig, **doc: Any) -> str | None:
    route = select_route_for_doc(cfg, {**DOC, **doc})
    return route.route_id if route is not None else None


def test_configured_lanes_follow_address_literal_opt_in_and_kind() -> None:
    cfg = _cfg(SHARED, PRIVATE,
               {"route_id": "far", "kind": "external_http", "destination": "https://kb.example.com"},
               {"route_id": "kb", "kind": "sqlite"},
               {"route_id": "ext", "kind": "plugin", "plugin": "custom"},
               {"route_id": "str", "kind": "external_http", "destination": LOOP,
                "options": {"accept_private": "false"}})
    lanes = {r.route_id: configured_lanes(r) for r in cfg.sink_routes}
    assert lanes["team"] == (PrivacyLane.LOCAL_ONLY,)
    assert lanes["mine"] == (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)
    assert lanes["far"] == (PrivacyLane.CLOUD,)
    assert lanes["kb"] == (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)
    assert lanes["ext"] is None  # plugins are only known once built
    assert lanes["str"] is None  # invalid opt-in: unprovable, never widened
    for value in ("false", "true", 1, "yes"):
        with pytest.raises(ConfigError, match="boolean"):
            remote_lanes(LOOP, {"accept_private": value})


def test_omitted_route_lanes_no_longer_select_a_route_that_refuses_the_document() -> None:
    backed = _cfg(SHARED, PRIVATE, private_backend="gpu.example.com")
    assert _picked(backed) == "mine"  # was "team", which delivery then blocked
    assert _picked(backed, lane="local_only") == "team"  # shared path unchanged
    assert _picked(backed, lane="cloud") == "team"
    assert _picked(backed, lane="local_only", bucket="personal") == "mine"  # bucket floor
    bound = _cfg(SHARED, {**PRIVATE, "options": {"accept_private": True, "projects": ["x"]}},
                 private_backend="gpu.example.com")
    assert _picked(bound) is None  # project binding is respected
    only_shared = _cfg(SHARED, private_backend="gpu.example.com")
    assert _picked(only_shared) is None


def test_backend_free_private_delivery_keeps_its_strict_checks(tmp_path: Path) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state", env={})
    kb = {"route_id": "kb", "kind": "sqlite", "options": {"accept_private": True}}
    cfg = _cfg(SHARED, PRIVATE, kb)
    assert _picked(cfg) == "kb"
    assert resolve_destination(cfg, PrivacyLane.PRIVATE, "general_dev", DOC) == ("sqlite", "kb")
    assert not held_private(cfg, paths, PrivacyLane.PRIVATE, sink_id="sqlite", route_id="kb",
                            document=DOC)
    # A loopback network endpoint, a string opt-in, a plugin posing as the local sink,
    # an unknown compartment and a remote embedder all stay held.
    assert held_private(cfg, paths, PrivacyLane.PRIVATE, sink_id="external_http",
                        route_id="mine", document=DOC)
    for route in (
        {"route_id": "kb", "kind": "sqlite", "options": {"accept_private": "true"}},
        {"route_id": "kb", "kind": "plugin", "plugin": "sqlite",
         "options": {"accept_private": True, "sink_id": "sqlite"}},
        {"route_id": "kb", "kind": "sqlite", "options": {
            "accept_private": True, "embedder": "openai_http",
            "embedding_endpoint": "https://emb.example.com/v1", "embedding_model": "m"}},
    ):
        assert not can_deliver_private(_cfg(route), paths, sink_id="sqlite", route_id="kb",
                                       document=DOC), route
    assert not can_deliver_private(_cfg(kb), paths, sink_id="sqlite", route_id="kb",
                                   document={**DOC, "project_key": "__unknown__:store"})
    assert not connector_private_capable("sqlite", None, {"accept_private": True})
    assert not connector_private_capable("plugin", LOOP, {"accept_private": True})


def test_site_hooks_only_come_from_the_package_local_settings(monkeypatch) -> None:
    fake = ("posing_kind", "tests.unit.anything", "Factory", "not package-local")
    monkeypatch.setattr(deployment, "SINKS", (*deployment.SINKS, fake))
    assert deployment.site_hook("posing_kind", "private_capable") is None
    assert deployment.site_hook("sqlite", "private_capable") is None  # built-ins have none
    assert "posing_kind" not in deployment.PRIVATE_CONNECTORS


@pytest.mark.parametrize(("inference", "privacy", "allowed"), [
    ({}, {}, False),
    ({"mode": "work_pull", "worker_lane": "private"}, {}, True),
    ({"mode": "work_pull", "worker_lane": "local_only"}, {}, False),
    ({"mode": "work_pull", "worker_lane": "cloud"}, {}, False),
    ({"mode": "cli_driver", "worker": "ollama", "model": "m", "worker_lane": "private"}, {},
     False),  # a command may talk to a remote model: worker_lane is not its trust
    ({"mode": "openai_compat", "endpoint": "http://127.0.0.1:8000/v1"}, {}, False),
    ({"mode": "openai_compat", "endpoint": "http://127.0.0.1:8000/v1"},
     {"private_backend": "http://127.0.0.1:8000/v1"}, True),  # unchanged explicit backend
])
def test_private_extraction_needs_an_explicitly_private_inference_path(
    inference: dict[str, Any], privacy: dict[str, Any], allowed: bool
) -> None:
    cfg = config_from_mapping({"inference": inference, "privacy": privacy})
    assert private_extraction_allowed(cfg) is allowed


def _private_run(tmp_path: Path, sink: str) -> tuple[Cli, dict[str, Any]]:
    home = tmp_path / "home"
    write_session(home, 1, tmp_path / "ws" / "diary",
                  "Keep the backup script in src/backup_job.py running at 02:00 nightly.",
                  "I will schedule src/backup_job.py for 02:00.")
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "private"\n'
                      '[privacy]\ndefault_lane = "private"\n' + sink, encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home), "--preset", "fast")
    assert "EXCLUDED_PRIVATE_DEFERRED" not in plan["seeded"]  # extraction is permitted
    return cli, finish(cli, plan["plan_id"], tmp_path / "packs")


def test_private_worker_extraction_does_not_unlock_delivery(tmp_path: Path) -> None:
    cli, run = _private_run(tmp_path, "")  # default markdown vault: not a private target
    assert run["status"] == "COMPLETED"
    assert run["compile"]["artifacts"].get("held_private", 0) >= 1
    assert cli("sync")["committed"] == 0
    vault = cli.state_dir / "vault"
    assert not vault.exists() or not any(vault.rglob("*.md"))


def test_private_worker_reaches_an_opted_in_local_private_sink(tmp_path: Path) -> None:
    cli, run = _private_run(tmp_path, '[sink]\nkind = "sqlite"\n'
                                      '[sink.options]\naccept_private = true\n')
    assert run["status"] == "COMPLETED"
    assert cli("verify", "--level", "all")["ok"] is True
    assert cli("sync")["committed"] >= 1
    kb = cli.state_dir / "sinks" / "knowledge.sqlite"
    with sqlite3.connect(kb.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        lanes = {r[0] for r in conn.execute("SELECT lane FROM documents")}
    assert lanes == {"private"}
