"""Destination ownership of queued deliveries: a local, digest-only binding.

Compile binds every new ``delivery.v1`` envelope to the physical destination that its
``[[sink.routes]]`` entry, or the default ``[sink]``, named when the delivery was queued.
``owner_fp`` is :func:`aitopsy.sinks.canonical.destination_fingerprint` of the sink family
and the resolved local path, or the normalized address and space. Where applicable it
includes the configured collection, table, dataset or command. A plugin sink also names
its plugin. Federation records the same identity as the owner of canonical copies. A
``RETRACT`` reuses the payload of the ``UPSERT`` it undoes, so the withdrawal of a committed
earlier delivery is bound to that delivery's owner.

The binding is a SHA-256 digest. It never holds an address, path, credential or option,
and it stays on the board: :func:`aitopsy.sinks.envelope.load_envelope` never copies it
into the document a sink receives.

Sync lets a route act on an item only when the route owns it (:func:`refusal`): the same
``route_id``, a sink id the route answers to, and, for a bound item, the route's current
fingerprint. A renamed sink, a removed route, or a route or default ``[sink]`` repointed
at another store therefore never receives earlier queued work and never confirms a
withdrawal it did not perform. The item stays queued and is reported until the original
configuration is restored.

Envelopes written before this binding carry no owner. They keep the earlier route and sink
matching and are reported as ``owner_unverified``, never as proven.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, SinkConfig, SinkRouteConfig, configured_sink_id
from aitopsy.errors import AitopsyError
from aitopsy.paths import AppPaths
from aitopsy.sinks.canonical import destination_fingerprint

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.sinks.routing import SinkRoute

OWNER_KEY = "owner_fp"
# Reasons a route may not act on a queued item (reported as ``owner_mismatch``).
SINK_CHANGED = "sink_changed"
DESTINATION_CHANGED = "destination_changed"
UNPROVABLE = "destination_unprovable"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_INVALID = "invalid"


def sink_fingerprint(cfg: SinkConfig | SinkRouteConfig, paths: AppPaths | None) -> str | None:
    """Owner digest of one configured destination, or ``None`` when it cannot be derived."""
    if paths is None:
        return None
    kind = f"plugin:{cfg.plugin or ''}" if cfg.kind == "plugin" else str(cfg.kind)
    try:
        return destination_fingerprint(kind, cfg.destination, dict(cfg.options or {}), paths)
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def configured_owner(config: AitopsyConfig, paths: AppPaths | None,
                     route_id: str | None) -> str | None:
    """Owner digest of ``[[sink.routes]]`` entry ``route_id`` (``None``: the ``[sink]``)."""
    if route_id is None:
        return sink_fingerprint(config.sink, paths)
    for cfg in config.sink_routes:
        if cfg.route_id == route_id:
            return sink_fingerprint(cfg, paths)
    return None


def route_owner(route: SinkRoute, config: AitopsyConfig, paths: AppPaths | None) -> str | None:
    """Current owner digest of ``route`` (its own config, else the configured one)."""
    if route.config is not None:
        return sink_fingerprint(route.config, paths)
    return configured_owner(config, paths, route.route_id)


def route_sink_ids(route: SinkRoute, config: AitopsyConfig) -> frozenset[str]:
    """Sink ids a route answers to: its sink's id and the configured delivery id.

    The default ``[sink]`` also answers to the bare sink kind that older boards queued
    under, as the earlier default sync path did.
    """
    ids = {str(route.sink_id)}
    if route.config is not None:
        ids.add(configured_sink_id(route.config))
    elif route.route_id is None and route.sink_id == configured_sink_id(config.sink):
        ids.add(str(config.sink.kind))
    return frozenset(ids)


class Owners:
    """Owner digests of queued payloads, read once per compile or sync pass.

    ``None`` means the payload predates the binding (or is not a readable ``delivery.v1``
    envelope): such an item is legacy and unverified. A present but malformed owner never
    matches any destination.
    """

    def __init__(self, store: ObjectStore) -> None:
        self.store = store
        self._known: dict[str, str | None] = {}

    def __call__(self, payload_hash: str) -> str | None:
        if payload_hash in self._known:
            return self._known[payload_hash]
        owner: str | None = None
        try:
            value: Any = self.store.get_json(payload_hash) if self.store.has(
                payload_hash) else None
        except (AitopsyError, OSError, TypeError, ValueError, UnicodeDecodeError):
            value = None
        if isinstance(value, dict) and value.get("schema") == "delivery.v1" and (
                OWNER_KEY in value):
            raw = value.get(OWNER_KEY)
            owner = raw if isinstance(raw, str) and _HEX64.fullmatch(raw) else _INVALID
        self._known[payload_hash] = owner
        return owner

    @staticmethod
    def compatible(first: str | None, second: str | None) -> bool:
        """Two rows may share a destination: equal owners, or one is legacy (unknown)."""
        return first is None or second is None or first == second


def refusal(sink_id: str, payload_hash: str, *, ids: frozenset[str], owner: str | None,
            owners: Owners) -> str | None:
    """Why a route (answering to ``ids`` at ``owner``) may not act on an item, else ``None``."""
    if sink_id not in ids:
        return SINK_CHANGED
    bound = owners(payload_hash)
    if bound is None:
        return None  # legacy, unverified: the earlier matching applies
    if owner is None:
        return UNPROVABLE
    return None if bound == owner else DESTINATION_CHANGED


__all__ = [
    "DESTINATION_CHANGED",
    "OWNER_KEY",
    "SINK_CHANGED",
    "UNPROVABLE",
    "Owners",
    "configured_owner",
    "refusal",
    "route_owner",
    "route_sink_ids",
    "sink_fingerprint",
]
