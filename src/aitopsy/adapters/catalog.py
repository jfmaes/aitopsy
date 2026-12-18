"""Static adapter catalog for ``aitopsy adapter list``.

Reads only static tables (``BUILTIN_ADAPTERS``, ``BUILTIN_SINKS``) and entry-point
*metadata* (``aitopsy.sources.v1`` / ``aitopsy.sinks.v1``): no entry point is ever
``.load()``-ed and no adapter factory or ``builtin_adapters()`` is called, so listing
can never execute third-party code. Entry points whose name collides with a built-in
or with another entry point are flagged ``shadowed``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import ENTRY_POINT_GROUPS
from aitopsy.sinks.registry import BUILTIN_SINKS
from aitopsy.sources.registry import BUILTIN_ADAPTERS

SOURCE_GROUP = ENTRY_POINT_GROUPS["sources"]
SINK_GROUP = ENTRY_POINT_GROUPS["sinks"]


def _eps(group: str, given: Iterable[EntryPoint] | None) -> list[EntryPoint]:
    found = list(given) if given is not None else list(entry_points(group=group))
    return sorted(found, key=lambda e: (e.name, e.value))


def _dist(ep: EntryPoint) -> str | None:
    dist = getattr(ep, "dist", None)
    return getattr(dist, "name", None)


def list_catalog(
    *,
    config: AitopsyConfig | None = None,
    source_eps: Iterable[EntryPoint] | None = None,
    sink_eps: Iterable[EntryPoint] | None = None,
) -> dict[str, Any]:
    """Sorted ``{"adapters": [...], "count": N}`` without importing any implementation."""
    caps = dict(config.sources.max_trust) if config is not None else {}
    rows: list[dict[str, Any]] = []
    for adapter_id, target in BUILTIN_ADAPTERS.items():
        rows.append({"kind": "source", "id": adapter_id, "origin": "builtin", "target": target,
                     "distribution": None, "shadowed": False, "configured": True,
                     "max_trust": None})
    for kind, spec in BUILTIN_SINKS.items():
        rows.append({"kind": "sink", "id": kind, "origin": "builtin",
                     "target": f"{spec.module}:{spec.factory}", "distribution": None,
                     "shadowed": False, "configured": True, "max_trust": None})
    for kind, group, builtins, given in (
        ("source", SOURCE_GROUP, set(BUILTIN_ADAPTERS), source_eps),
        ("sink", SINK_GROUP, set(BUILTIN_SINKS), sink_eps),
    ):
        eps = _eps(group, given)
        names = Counter(ep.name for ep in eps)
        for ep in eps:
            shadowed = ep.name in builtins or names[ep.name] > 1
            configured = kind == "sink" or ep.name in caps
            rows.append({
                "kind": kind, "id": ep.name, "origin": "entry_point", "target": ep.value,
                "distribution": _dist(ep), "shadowed": shadowed,
                "configured": bool(configured and not shadowed),
                "max_trust": caps.get(ep.name) if kind == "source" else None,
            })
    rows.sort(key=lambda r: (r["kind"], r["id"], r["origin"] != "builtin", r["target"]))
    return {"adapters": rows, "count": len(rows)}


__all__ = ["SINK_GROUP", "SOURCE_GROUP", "list_catalog"]
