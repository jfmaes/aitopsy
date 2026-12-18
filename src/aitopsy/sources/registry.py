"""Source adapter catalog: built-ins plus ``aitopsy.sources.v1`` entry-point plugins.

Built-ins are referenced by ``module:Class`` strings and imported on demand, so
listing metadata stays cheap. Plugins are discovered through
:func:`importlib.metadata.entry_points`; :func:`plugin_entry_points` lists them
*without importing* (unconfigured plugins never execute), while
:func:`load_plugins` imports and validates them against ABI v1. A broken plugin is
reported as a :class:`PluginLoadIssue` and never breaks discovery of the others.

Production enumeration (no explicit ``eps``) loads only the entry points on the
active allow-list (``[sources.max_trust]``, see :mod:`aitopsy.sources.plugin_policy`);
the default allow-list is empty, so unconfigured third-party code never executes.
The kernel records which entry point produced each plugin ``adapter_id``
(:func:`plugin_origin`); a plugin may never shadow a built-in id.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from aitopsy.domain.backend import ENTRY_POINT_GROUPS
from aitopsy.domain.source import SourceAdapter, SourceDescriptor
from aitopsy.errors import UsageError

ENTRY_POINT_GROUP = ENTRY_POINT_GROUPS["sources"]
SUPPORTED_ABI = 1

BUILTIN_ADAPTERS: dict[str, str] = {
    "claude_code": "aitopsy.sources.claude_code:ClaudeCodeAdapter",
    "codex": "aitopsy.sources.codex:CodexAdapter",
    "t3_code": "aitopsy.sources.t3_code:T3CodeAdapter",
    "opencode": "aitopsy.sources.opencode:OpenCodeAdapter",
    "cursor": "aitopsy.sources.cursor:CursorAdapter",
    "antigravity": "aitopsy.sources.antigravity:AntigravityAdapter",
    "vscode_chat": "aitopsy.sources.vscode_chat:VSCodeChatAdapter",
    "gemini_cli": "aitopsy.sources.gemini_cli:GeminiCliAdapter",
    "aider": "aitopsy.sources.aider:AiderAdapter",
    "grok_build": "aitopsy.sources.grok_build:GrokBuildAdapter",
    "claude_desktop": "aitopsy.sources.claude_desktop:ClaudeDesktopAdapter",
    "chatgpt_export": "aitopsy.sources.chatgpt_export:ChatGPTExportAdapter",
    "claude_export": "aitopsy.sources.claude_export:ClaudeExportAdapter",
    "grok_export": "aitopsy.sources.grok_export:GrokExportAdapter",
    "generic_export": "aitopsy.sources.generic_export:GenericExportAdapter",
}


@dataclass(frozen=True, slots=True)
class PluginLoadIssue:
    name: str
    value: str
    message: str


@dataclass(frozen=True, slots=True)
class PluginInfo:
    """Entry-point metadata (no import performed)."""

    name: str
    value: str
    distribution: str | None


_ACTIVE_ALLOW: frozenset[str] = frozenset()
_ORIGINS: dict[str, str] = {}  # kernel-bound plugin adapter_id -> entry-point name


def set_plugin_allowlist(names: Iterable[str]) -> frozenset[str]:
    """Set the entry-point names production discovery may load; returns the old list."""
    global _ACTIVE_ALLOW
    previous = _ACTIVE_ALLOW
    _ACTIVE_ALLOW = frozenset(str(n) for n in names)
    return previous


def plugin_allowlist() -> frozenset[str]:
    return _ACTIVE_ALLOW


def plugin_origin(adapter_id: str) -> str | None:
    """Entry-point name the kernel loaded ``adapter_id`` from (``None``: not a plugin)."""
    return _ORIGINS.get(adapter_id)


def _import_target(target: str) -> Any:
    module_name, _, attr = target.partition(":")
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in attr.split(".") if attr else ():
        obj = getattr(obj, part)
    return obj


def _instantiate(obj: Any) -> SourceAdapter:
    instance = obj() if isinstance(obj, type) else obj
    if callable(instance) and not isinstance(instance, SourceAdapter):
        instance = instance()  # factory function
    if not isinstance(instance, SourceAdapter):
        raise TypeError(f"{obj!r} does not implement the SourceAdapter ABI")
    descriptor = getattr(instance, "descriptor", None)
    if not isinstance(descriptor, SourceDescriptor):
        raise TypeError(f"{obj!r} has no SourceDescriptor")
    if descriptor.abi_version != SUPPORTED_ABI:
        raise TypeError(
            f"{descriptor.adapter_id}: ABI v{descriptor.abi_version} unsupported "
            f"(expected v{SUPPORTED_ABI})"
        )
    return instance


def builtin_adapter(adapter_id: str) -> SourceAdapter:
    try:
        target = BUILTIN_ADAPTERS[adapter_id]
    except KeyError as exc:
        raise UsageError(
            f"unknown built-in source adapter: {adapter_id!r}",
            details={"adapter_id": adapter_id, "known": sorted(BUILTIN_ADAPTERS)},
        ) from exc
    return _instantiate(_import_target(target))


def builtin_adapters() -> dict[str, SourceAdapter]:
    return {adapter_id: builtin_adapter(adapter_id) for adapter_id in BUILTIN_ADAPTERS}


def _source_entry_points(eps: Iterable[EntryPoint] | None = None) -> list[EntryPoint]:
    if eps is not None:
        return sorted(eps, key=lambda e: e.name)
    return sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name)


def plugin_entry_points(eps: Iterable[EntryPoint] | None = None) -> list[PluginInfo]:
    """List ``aitopsy.sources.v1`` plugins without importing any of them."""
    infos = []
    for ep in _source_entry_points(eps):
        dist = getattr(ep, "dist", None)
        infos.append(PluginInfo(ep.name, ep.value, getattr(dist, "name", None)))
    return infos


def load_plugins(
    eps: Iterable[EntryPoint] | None = None,
    *,
    only: Iterable[str] | None = None,
) -> tuple[dict[str, SourceAdapter], list[PluginLoadIssue]]:
    """Import and validate plugins (optionally only the named ones)."""
    wanted = set(only) if only is not None else None
    adapters: dict[str, SourceAdapter] = {}
    issues: list[PluginLoadIssue] = []
    for ep in _source_entry_points(eps):
        if wanted is not None and ep.name not in wanted:
            continue
        try:
            adapter = _instantiate(ep.load())
        except Exception as exc:
            issues.append(PluginLoadIssue(ep.name, ep.value, f"{type(exc).__name__}: {exc}"))
            continue
        adapter_id = adapter.descriptor.adapter_id
        if adapter_id not in BUILTIN_ADAPTERS:  # a built-in id is never re-bound to a plugin
            _ORIGINS[adapter_id] = ep.name
        adapters[adapter_id] = adapter
    return adapters, issues


def discover_all(
    *,
    include_plugins: bool = True,
    eps: Iterable[EntryPoint] | None = None,
    issues: list[PluginLoadIssue] | None = None,
) -> dict[str, SourceAdapter]:
    """Every available adapter keyed by id. Built-ins win over same-id plugins."""
    adapters: dict[str, SourceAdapter] = {}
    if include_plugins:
        only = None if eps is not None else _ACTIVE_ALLOW
        plugins, plugin_issues = load_plugins(eps, only=only)
        if issues is not None:
            issues.extend(plugin_issues)
        adapters.update(plugins)
    adapters.update(builtin_adapters())
    return dict(sorted(adapters.items()))


def get_adapter(adapter_id: str, *, include_plugins: bool = True) -> SourceAdapter:
    """Look up one adapter by id (built-in first, then plugins)."""
    if adapter_id in BUILTIN_ADAPTERS:
        return builtin_adapter(adapter_id)
    if include_plugins:
        plugins, _issues = load_plugins(only=_ACTIVE_ALLOW)
        if adapter_id in plugins:
            return plugins[adapter_id]
    raise UsageError(
        f"unknown source adapter: {adapter_id!r}",
        details={"adapter_id": adapter_id, "known": sorted(BUILTIN_ADAPTERS)},
    )


def list_descriptors(*, include_plugins: bool = False) -> list[SourceDescriptor]:
    return [a.descriptor for a in discover_all(include_plugins=include_plugins).values()]


__all__ = [
    "BUILTIN_ADAPTERS",
    "ENTRY_POINT_GROUP",
    "SUPPORTED_ABI",
    "PluginInfo",
    "PluginLoadIssue",
    "builtin_adapter",
    "builtin_adapters",
    "discover_all",
    "get_adapter",
    "list_descriptors",
    "load_plugins",
    "plugin_allowlist",
    "plugin_entry_points",
    "plugin_origin",
    "set_plugin_allowlist",
]
