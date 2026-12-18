"""Kernel trust boundary for third-party ``aitopsy.sources.v1`` plugins.

``[sources.max_trust]`` maps an entry-point name to the most trusted
:class:`~aitopsy.domain.policy.TrustTier` its records may ever reach. Only listed
entry points are loaded by ``probe`` / ``plan-run`` / ``run``; everything else
stays unimported. The binding ``(origin, cap)`` is decided by the kernel from the
entry point it loaded, never from anything a plugin record asserts: a plugin may
not shadow a built-in adapter id, claim a ``trust_tier``, a ``project_key``, a
workspace path, or wrapper/session links (see :func:`strip_assertions`). A loaded
entry point missing from ``[sources.max_trust]`` gets :data:`DEFAULT_PLUGIN_CAP`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import TrustTier
from aitopsy.domain.source import SourceAdapter
from aitopsy.sources import registry

DEFAULT_PLUGIN_CAP = TrustTier.UNTRUSTED_TOOL_OR_WEB
ORIGIN_BUILTIN = "builtin"
ORIGIN_PLUGIN = "plugin"

_RANK = {
    TrustTier.TRUSTED_USER: 0,
    TrustTier.PEER_AGENT: 1,
    TrustTier.SYSTEM_INJECTED: 2,
    TrustTier.UNTRUSTED_TOOL_OR_WEB: 3,
}
_AUTHOR_TIER = {
    AuthorKind.HUMAN_TYPED: TrustTier.TRUSTED_USER,
    AuthorKind.HUMAN_PASTED: TrustTier.UNTRUSTED_TOOL_OR_WEB,
    AuthorKind.HARNESS_INJECTED: TrustTier.SYSTEM_INJECTED,
    AuthorKind.SYSTEM: TrustTier.SYSTEM_INJECTED,
    AuthorKind.ASSISTANT: TrustTier.PEER_AGENT,
    AuthorKind.PEER_AGENT: TrustTier.PEER_AGENT,
    AuthorKind.TOOL_CALL: TrustTier.UNTRUSTED_TOOL_OR_WEB,
    AuthorKind.TOOL_RESULT: TrustTier.UNTRUSTED_TOOL_OR_WEB,
}
# Record keys a third-party adapter may never use to assert provenance.
ASSERTION_KEYS = frozenset({
    "trust", "trust_tier", "trustTier", "project", "project_id", "project_key", "projectKey",
    "cwd", "workspace", "workspace_root", "project_root", "parent_session_id",
    "parentSessionId", "provider_session_id", "providerSessionId", "delegation_id",
    "peer_thread_id", "harness", "author_verified", "links", "wrapper_of", "superseded_by",
})


@dataclass(frozen=True, slots=True)
class AdapterBinding:
    """Kernel-bound provenance of an adapter id: ``(origin, cap)``."""

    adapter_id: str
    origin: str
    entry_point: str | None = None
    cap: TrustTier | None = None

    @property
    def is_plugin(self) -> bool:
        return self.origin != ORIGIN_BUILTIN


def tier_of(author: AuthorKind) -> TrustTier:
    return _AUTHOR_TIER[author]


def clamp_author(author: AuthorKind, max_trust: TrustTier | str) -> AuthorKind:
    """Downgrade ``author`` until its tier is admissible under ``max_trust``; never upgrade.

    Inadmissible typed human text becomes ``human_pasted`` (untrusted); inadmissible
    assistant/peer text becomes ``harness_injected`` under a ``SYSTEM_INJECTED`` cap and
    ``tool_result`` otherwise. Pasted/tool/system text is never promoted.
    """
    cap = TrustTier(max_trust)
    if _RANK[_AUTHOR_TIER[author]] >= _RANK[cap]:
        return author
    if author.is_human:
        return AuthorKind.HUMAN_PASTED
    if cap is TrustTier.SYSTEM_INJECTED and author in (AuthorKind.ASSISTANT,
                                                       AuthorKind.PEER_AGENT):
        return AuthorKind.HARNESS_INJECTED
    return AuthorKind.TOOL_RESULT


def configured_caps(config: AitopsyConfig) -> dict[str, TrustTier]:
    return {str(k): TrustTier(v) for k, v in sorted(config.sources.max_trust.items())}


def activate(config: AitopsyConfig) -> frozenset[str]:
    """Make ``[sources.max_trust]`` the production plugin allow-list; returns it."""
    names = frozenset(configured_caps(config))
    registry.set_plugin_allowlist(names)
    return names


def binding_for(adapter_id: str, config: AitopsyConfig) -> AdapterBinding:
    """Kernel binding for ``adapter_id``.

    Entry-point plugins (recorded by the registry when it loaded them) are capped at
    their configured tier, or :data:`DEFAULT_PLUGIN_CAP` when unlisted. Built-ins and
    adapters handed in directly by first-party Python callers are uncapped.
    """
    entry = None if adapter_id in registry.BUILTIN_ADAPTERS else registry.plugin_origin(
        adapter_id)
    if entry is None:
        return AdapterBinding(adapter_id, ORIGIN_BUILTIN)
    cap = configured_caps(config).get(entry, DEFAULT_PLUGIN_CAP)
    return AdapterBinding(adapter_id, ORIGIN_PLUGIN, entry, cap)


def strip_assertions(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of plugin record metadata without provenance-asserting keys."""
    return {k: v for k, v in meta.items() if k not in ASSERTION_KEYS}


def configured_adapters(
    config: AitopsyConfig,
    *,
    eps: Iterable[EntryPoint] | None = None,
    issues: list[registry.PluginLoadIssue] | None = None,
) -> dict[str, SourceAdapter]:
    """Built-ins plus *only* the entry points configured under ``[sources.max_trust]``.

    A configured plugin whose adapter id shadows a built-in (or another configured
    plugin) is refused and reported as a :class:`~aitopsy.sources.registry.PluginLoadIssue`.
    """
    names = activate(config)
    adapters: dict[str, SourceAdapter] = dict(registry.builtin_adapters())
    if names:
        loaded, load_issues = registry.load_plugins(eps, only=sorted(names))
        found: list[registry.PluginLoadIssue] = list(load_issues)
        for adapter_id, adapter in sorted(loaded.items()):
            if adapter_id in registry.BUILTIN_ADAPTERS or registry.plugin_origin(
                adapter_id
            ) not in names:
                found.append(registry.PluginLoadIssue(
                    adapter_id, "", f"plugin may not shadow adapter id {adapter_id!r}"
                ))
                continue
            adapters[adapter_id] = adapter
        if issues is not None:
            issues.extend(found)
    return dict(sorted(adapters.items()))


__all__ = [
    "ASSERTION_KEYS",
    "DEFAULT_PLUGIN_CAP",
    "ORIGIN_BUILTIN",
    "ORIGIN_PLUGIN",
    "AdapterBinding",
    "activate",
    "binding_for",
    "clamp_author",
    "configured_adapters",
    "configured_caps",
    "strip_assertions",
    "tier_of",
]
