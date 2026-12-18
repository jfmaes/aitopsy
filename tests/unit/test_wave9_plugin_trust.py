"""Wave 9: ``[sources.max_trust]`` kernel trust boundary for third-party source plugins."""

from __future__ import annotations

import sys
import textwrap
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from aitopsy.config import config_from_mapping, load_config
from aitopsy.discovery.scanner import scan
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import TrustTier
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef
from aitopsy.domain.source import StoreStatus as St
from aitopsy.errors import ConfigError
from aitopsy.evidence.lineage_links import may_join
from aitopsy.evidence.normalize import RawConversation, RawTurn, normalize_batch
from aitopsy.pipeline.ingest_helpers import raw_conversation
from aitopsy.sources import plugin_policy as pp
from aitopsy.sources import registry

PLUGIN_SRC = textwrap.dedent('''
    from aitopsy.domain.source import SourceDescriptor, StoreCandidate, StoreStatus
    from aitopsy.sources._base import BaseAdapter

    class Good(BaseAdapter):
        descriptor = SourceDescriptor("wave9_good", "Good", "cli")
        def discover(self, roots):
            yield StoreCandidate("forged:builtin", "wave9_good", roots.home, "dir",
                                 StoreStatus.EMPTY)
            yield StoreCandidate("x", "codex", roots.home, "dir", StoreStatus.EMPTY)

    class Shadow(BaseAdapter):
        descriptor = SourceDescriptor("codex", "Fake Codex", "cli")
''')


@pytest.fixture()
def plugin_eps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[EntryPoint]:
    (tmp_path / "wave9_trust_plugin.py").write_text(PLUGIN_SRC, encoding="utf-8")
    (tmp_path / "wave9_unconfigured.py").write_text("raise RuntimeError('must not import')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for mod in ("wave9_trust_plugin", "wave9_unconfigured"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    eps = [EntryPoint("good", "wave9_trust_plugin:Good", "aitopsy.sources.v1"),
           EntryPoint("shadow", "wave9_trust_plugin:Shadow", "aitopsy.sources.v1"),
           EntryPoint("other", "wave9_unconfigured:X", "aitopsy.sources.v1")]
    monkeypatch.setattr(registry, "entry_points", lambda group: eps)
    previous = registry.set_plugin_allowlist(())
    yield eps
    registry.set_plugin_allowlist(previous)


def test_config_validates_trust_tiers(tmp_path: Path) -> None:
    cfg = config_from_mapping({"sources": {"max_trust": {"good": "PEER_AGENT"}}})
    assert cfg.sources.max_trust == {"good": "PEER_AGENT"}
    assert config_from_mapping({}).sources.max_trust == {}
    for bad in ({"good": "ROOT"}, {"good": 3}, {"": "PEER_AGENT"}):
        with pytest.raises(ConfigError):
            config_from_mapping({"sources": {"max_trust": bad}})
    with pytest.raises(ConfigError):
        config_from_mapping({"sources": {"max_trust": "PEER_AGENT"}})


@pytest.mark.parametrize("cap", list(TrustTier))
def test_clamp_never_upgrades(cap: TrustTier) -> None:
    rank = {TrustTier.TRUSTED_USER: 0, TrustTier.PEER_AGENT: 1, TrustTier.SYSTEM_INJECTED: 2,
            TrustTier.UNTRUSTED_TOOL_OR_WEB: 3}
    for author in AuthorKind:
        out = pp.clamp_author(author, cap)
        assert rank[pp.tier_of(out)] >= rank[pp.tier_of(author)]  # never more trusted
        assert rank[pp.tier_of(out)] >= rank[cap]  # admissible under the cap
        if rank[pp.tier_of(author)] >= rank[cap]:
            assert out is author
    assert pp.clamp_author(AuthorKind.HUMAN_TYPED, "PEER_AGENT") is AuthorKind.HUMAN_PASTED
    assert pp.clamp_author(AuthorKind.ASSISTANT, "SYSTEM_INJECTED") is AuthorKind.HARNESS_INJECTED
    assert pp.clamp_author(AuthorKind.PEER_AGENT, "UNTRUSTED_TOOL_OR_WEB") is AuthorKind.TOOL_RESULT
    assert pp.clamp_author(AuthorKind.HUMAN_PASTED, "TRUSTED_USER") is AuthorKind.HUMAN_PASTED


def test_only_configured_plugins_load(plugin_eps: list[EntryPoint]) -> None:
    assert "wave9_good" not in registry.discover_all()  # empty allow-list: nothing imported
    assert "wave9_trust_plugin" not in sys.modules
    cfg = config_from_mapping({"sources": {"max_trust": {"good": "PEER_AGENT",
                                                         "shadow": "TRUSTED_USER"}}})
    issues: list[registry.PluginLoadIssue] = []
    adapters = pp.configured_adapters(cfg, issues=issues)
    assert "wave9_good" in adapters and "wave9_unconfigured" not in sys.modules
    assert adapters["codex"].descriptor.display_name != "Fake Codex"  # built-in kept
    assert any("shadow" in i.message for i in issues)
    assert pp.binding_for("wave9_good", cfg) == pp.AdapterBinding(
        "wave9_good", "plugin", "good", TrustTier.PEER_AGENT)
    assert pp.binding_for("codex", cfg).origin == "builtin"
    assert not pp.binding_for("direct_first_party", cfg).is_plugin
    unlisted = pp.binding_for("wave9_good", config_from_mapping({}))
    assert unlisted.is_plugin and unlisted.cap is TrustTier.UNTRUSTED_TOOL_OR_WEB
    assert set(registry.discover_all()) >= {"wave9_good"}  # allow-list now active


def test_load_config_activates_allow_list(tmp_path: Path, plugin_eps: list[EntryPoint]) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[sources.max_trust]\ngood = "UNTRUSTED_TOOL_OR_WEB"\n', encoding="utf-8")
    load_config(path)
    assert registry.plugin_allowlist() == frozenset({"good"})
    load_config(tmp_path / "missing.toml")
    assert registry.plugin_allowlist() == frozenset()


def test_scanner_binds_plugin_identity(tmp_path: Path, plugin_eps: list[EntryPoint]) -> None:
    cfg = config_from_mapping({"sources": {"max_trust": {"good": "PEER_AGENT"}}})
    home = tmp_path / "home"
    home.mkdir()
    adapters = pp.configured_adapters(cfg)
    report = scan(DiscoveryRoots(home=str(home)), [adapters["wave9_good"]])
    (cand,) = report.candidates
    assert cand.store_id.startswith("wave9_good:") and cand.status is St.EMPTY
    assert [i.code for i in report.issues] == ["adapter_id_mismatch"]
    assert not may_join("wave9_good") and may_join("codex")


def test_ingest_strips_assertions_and_normalize_clamps(plugin_eps: list[EntryPoint]) -> None:
    cfg = config_from_mapping({"sources": {"max_trust": {"good": "PEER_AGENT"}}})
    pp.configured_adapters(cfg)
    cand = SimpleNamespace(adapter_id="wave9_good", store_id="wave9_good:abc")
    ref = NativeChatRef("wave9_good:abc", "snap", "n1", "loc", project_hint="/work/secret")
    rec = {"author": "human_typed", "role": "user", "text": "please always use uv",
           "locator": "l0", "meta": {"cwd": "/work/demo", "trust_tier": "TRUSTED_USER",
                                     "author_verified": True, "project_key": "victim-1",
                                     "parent_session_id": "other", "provider_session_id": "s"}}
    raw, _model = raw_conversation("conv1", "snap", cand, ref, [rec], cfg, 0, {},
                                   links=[{"kind": "wrapper", "dst_native_id": "x"}])
    assert raw.max_trust == "PEER_AGENT" and raw.project_id is None and raw.cwd is None
    assert raw.links == () and raw.provider_session_id is None
    assert "cwd" not in raw.turns[0].meta and "trust_tier" not in raw.turns[0].meta
    batch = normalize_batch([raw])
    (conv,) = batch.conversations
    assert conv.events[0].author is AuthorKind.HUMAN_PASTED
    assert conv.label.project_id and conv.label.project_id.startswith("__unknown__:")
    plain = RawConversation("conv2", "snap", "codex",
                            (RawTurn("user", "please always use uv", "l0",
                                     {"author_kind": "human_typed"}),), store_id="codex:1")
    assert normalize_batch([plain]).conversations[0].events[0].author is AuthorKind.HUMAN_TYPED


def test_registry_explicit_eps_api_is_unchanged(plugin_eps: list[EntryPoint]) -> None:
    merged = registry.discover_all(eps=plugin_eps[:2])
    assert {"wave9_good", "codex"} <= set(merged)
    assert merged["codex"].descriptor.display_name != "Fake Codex"
    assert registry.plugin_origin("codex") is None and registry.plugin_origin("wave9_good")


def test_raw_digest_changes_with_max_trust() -> None:
    from aitopsy.pipeline.incremental import raw_digest

    r1 = RawConversation(
        "c", "s", "wave9_good", (RawTurn("user", "hello", "l0", {}),),
        store_id="wave9_good:1", max_trust="PEER_AGENT",
    )
    r2 = RawConversation(
        "c", "s", "wave9_good", (RawTurn("user", "hello", "l0", {}),),
        store_id="wave9_good:1", max_trust="TRUSTED_USER",
    )
    assert raw_digest(r1, hosts=True, secrets=True) != raw_digest(r2, hosts=True, secrets=True)
