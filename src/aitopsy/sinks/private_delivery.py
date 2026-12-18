"""Backend-free ``PRIVATE`` delivery eligibility for the built-in local SQLite sink.

Without ``[privacy].private_backend`` every ``PRIVATE`` artifact is HELD. The one
exception is the zero-dependency, on-disk SQLite knowledge base: a ``PRIVATE``
document may be delivered to it when *all* of the following hold, fail-closed:

* the exact configured route (``route_id``) -- or, with ``route_id = None``, the
  default ``[sink]`` -- resolves, and the caller's ``sink_id`` names that sink;
* the sink kind is the built-in SQLite sink (``sqlite``/``sqlite_kb``) whose
  identity is proven by :data:`~aitopsy.sinks.registry.BUILTIN_SINKS` (module and
  factory), never a plugin or another kind reusing the id;
* the destination is a plain local file path (no URI scheme, UNC share,
  ``:memory:`` or shell expansion);
* the sink class declares the ``PRIVATE`` capability and every declared route/option
  lane list admits ``private``;
* ``options.accept_private`` is literally ``true``;
* the embedder is absent or local (``fts5_bm25``/``local``) with no endpoint;
* the document names one project compartment the route serves, its lane resolves to
  ``private`` after the bucket floor, and its bucket is eligible for the route.

Network endpoints (``ragflow``, ``external_http``, vector services),
``markdown_vault`` and ``jsonl_bundle`` are never eligible here: they keep needing an
explicit ``private_backend``.

Optional downstream seam: a build may ship a package-local connector listed in
:data:`aitopsy.deployment.PRIVATE_CONNECTORS`. Such a kind is eligible only when its
registry identity matches the package-local descriptor exactly (never a plugin or a
re-registered kind) and its own config-only ``private_capable`` hook confirms an
explicitly opted-in private destination; the document checks above apply unchanged.
Public builds declare no connectors, so this path is inert there.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping
from typing import Any

from aitopsy.config import AitopsyConfig, SinkConfig, SinkRouteConfig
from aitopsy.deployment import PRIVATE_CONNECTORS, SINKS, site_hook
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import is_unknown_compartment, lane_of
from aitopsy.sinks.registry import BUILTIN_SINKS

SQLITE_KINDS = frozenset({"sqlite", "sqlite_kb"})
LOCAL_EMBEDDERS = frozenset({"fts5_bm25", "local"})
_SQLITE_MODULE = "aitopsy.sinks.sqlite_kb"
_SQLITE_FACTORY = "SqliteKbSink"
_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:(//|[^\\/])")
_BAD_CHARS = re.compile(r"[\x00-\x1f\x7f$`]")


def _builtin_sqlite(kind: str) -> Any | None:
    """The built-in SQLite sink class when ``kind`` is genuinely that sink, else ``None``."""
    if kind not in SQLITE_KINDS:
        return None
    spec = BUILTIN_SINKS.get("sqlite")
    if spec is None or spec.module != _SQLITE_MODULE or spec.factory != _SQLITE_FACTORY:
        return None
    try:
        module = importlib.import_module(spec.module)
    except ImportError:
        return None
    return getattr(module, spec.factory, None)


def local_path_ok(destination: str | None) -> bool:
    """``None`` (the state-dir default) or a plain local filesystem path."""
    if destination is None:
        return True
    text = destination.strip()
    if not text or text == ":memory:" or _BAD_CHARS.search(text):
        return False
    if text.startswith(("\\\\", "//")) or text.lower().startswith("file:"):
        return False
    if _URI.match(text) and not re.match(r"^[A-Za-z]:[\\/]", text):
        return False
    return "://" not in text


def _lanes_allow_private(*declared: Any) -> bool:
    """Every declared lane list (``None``/empty = unrestricted) must admit ``private``."""
    for lanes in declared:
        if lanes is None or lanes == []:
            continue
        if not isinstance(lanes, list):
            return False
        if not any(isinstance(v, str) and lane_of(v) is PrivacyLane.PRIVATE for v in lanes):
            return False
    return True


def _embedder_ok(options: Mapping[str, Any]) -> bool:
    kind = options.get("embedder")
    if kind is not None and (not isinstance(kind, str) or kind.strip() not in LOCAL_EMBEDDERS):
        return False
    return not options.get("embedding_endpoint")


def sqlite_private_capable(
    kind: str, destination: str | None, options: Mapping[str, Any], lanes: Any = None
) -> bool:
    """Config-only check: built-in SQLite + local path + opt-in + local embedder + lanes."""
    cls = _builtin_sqlite(kind)
    if cls is None:
        return False
    caps = getattr(cls, "capabilities", None)
    if caps is None or PrivacyLane.PRIVATE not in tuple(lane_of(v) for v in caps.lanes):
        return False
    if options.get("accept_private") is not True:
        return False
    return (
        local_path_ok(destination)
        and _embedder_ok(options)
        and _lanes_allow_private(lanes, options.get("lanes"))
    )


def connector_private_capable(
    kind: str, destination: str | None, options: Mapping[str, Any], lanes: Any = None
) -> bool:
    """Config-only check for a package-local private connector (see module docstring)."""
    if kind not in PRIVATE_CONNECTORS:
        return False
    declared = next((item for item in SINKS if item[0] == kind), None)
    spec = BUILTIN_SINKS.get(kind)
    if declared is None or spec is None or (spec.module, spec.factory) != declared[1:3]:
        return False
    hook = site_hook(kind, "private_capable")
    if hook is None:
        return False
    try:
        return hook(destination, dict(options), lanes) is True
    except Exception:  # any doubt about a private destination fails closed
        return False


def private_capable(
    kind: str, destination: str | None, options: Mapping[str, Any], lanes: Any = None
) -> bool:
    """The local SQLite sink, or an explicitly opted-in package-local private connector."""
    return sqlite_private_capable(kind, destination, options, lanes) or (
        connector_private_capable(kind, destination, options, lanes)
    )


def route_private_capable(cfg: SinkRouteConfig) -> bool:
    return private_capable(cfg.kind, cfg.destination, dict(cfg.options), cfg.lanes)


def _resolve(
    config: AitopsyConfig, route_id: str | None
) -> tuple[SinkRouteConfig | SinkConfig, tuple[str, ...]] | None:
    if route_id is not None:
        matches = [r for r in config.sink_routes if r.route_id == route_id]
        if len(matches) != 1:
            return None
        return matches[0], tuple(matches[0].buckets)
    return config.sink, ()


def _sink_ids(cfg: SinkRouteConfig | SinkConfig) -> set[str]:
    ids = {cfg.kind}
    override = cfg.options.get("sink_id")
    if isinstance(override, str) and override:
        ids.add(override)
    return ids


def _document_ok(
    config: AitopsyConfig, cfg: SinkRouteConfig | SinkConfig, buckets: tuple[str, ...],
    document: Mapping[str, Any],
) -> bool:
    project = document.get("project_key") or document.get("project_id")
    if not isinstance(project, str) or not project.strip():
        return False
    lane = lane_of(document.get("lane"))
    bucket = document.get("bucket")
    if bucket not in (None, ""):
        if bucket not in config.privacy.buckets:
            return False  # an unknown bucket is never provably routable
        floor = config.privacy.bucket_floors.get(str(bucket))
        if floor:
            lane = PrivacyLane.strictest(lane, lane_of(floor))
    if lane is not PrivacyLane.PRIVATE:
        return False
    if buckets and bucket not in buckets:
        return False
    projects = cfg.options.get("projects")
    if projects and (not isinstance(projects, list) or project not in projects):
        return False
    return not is_unknown_compartment(project)


def can_deliver_private(
    config: AitopsyConfig,
    paths: AppPaths,
    *,
    sink_id: str,
    route_id: str | None,
    document: Mapping[str, Any],
) -> bool:
    """``True`` only when ``document`` may go to a local SQLite sink without a backend."""
    del paths  # the default destination always lives under the CLI-owned state dir
    resolved = _resolve(config, route_id)
    if resolved is None:
        return False
    cfg, buckets = resolved
    if route_id is None and config.sink_routes:
        # The default [sink] is only deliverable when no route claimed the document.
        from aitopsy.sinks.routing import select_route_for_doc

        try:
            if select_route_for_doc(config, dict(document)) is not None:
                return False
        except (TypeError, ValueError, KeyError, AttributeError):
            return False
    if sink_id not in _sink_ids(cfg):
        return False
    lanes = cfg.lanes if isinstance(cfg, SinkRouteConfig) else None
    if not private_capable(cfg.kind, cfg.destination, dict(cfg.options), lanes):
        return False
    return _document_ok(config, cfg, buckets, document)


__all__ = [
    "LOCAL_EMBEDDERS",
    "SQLITE_KINDS",
    "can_deliver_private",
    "connector_private_capable",
    "local_path_ok",
    "private_capable",
    "route_private_capable",
    "sqlite_private_capable",
]
