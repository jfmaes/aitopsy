"""Source adapters (ABI v1): read-only decoders over closed snapshots.

Adapter modules are imported lazily through :mod:`aitopsy.sources.registry` so that
importing this package stays cheap and optional extras are never touched.
"""

from aitopsy.sources.registry import (
    BUILTIN_ADAPTERS,
    ENTRY_POINT_GROUP,
    PluginInfo,
    PluginLoadIssue,
    builtin_adapter,
    builtin_adapters,
    discover_all,
    get_adapter,
    list_descriptors,
    load_plugins,
    plugin_entry_points,
)

__all__ = [
    "BUILTIN_ADAPTERS",
    "ENTRY_POINT_GROUP",
    "PluginInfo",
    "PluginLoadIssue",
    "builtin_adapter",
    "builtin_adapters",
    "discover_all",
    "get_adapter",
    "list_descriptors",
    "load_plugins",
    "plugin_entry_points",
]
