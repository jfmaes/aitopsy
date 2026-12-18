"""BYO-RAG knowledge sinks (``KnowledgeSink`` ABI v1) and the outbox sync engine.

Public contract:

* :func:`resolve_sinks` builds the sink configured in ``[sink]`` or, with
  ``[[sink.routes]]``, one guarded :class:`SinkRoute` (sink + embedder) per route.
* :func:`resolve_routes` / :func:`check_route` / :func:`eligible_routes` expose the
  multi-route dispatch and its per-operation lane/bucket/compartment policy.
* :func:`list_sink_descriptors` lists built-in kinds plus ``aitopsy.sinks.v1``
  plugins (plugin code is not imported).
* :func:`sync_outbox` drains ``sink_outbox`` through the airlock with readback
  reconciliation and receipts.
"""

from __future__ import annotations

from typing import Any

from aitopsy.sinks.registry import (
    BUILTIN_SINKS,
    SINK_GROUP,
    build_sink,
    builtin_descriptors,
    delivery_key_for,
    document_hash,
    load_plugin_sink,
    plugin_descriptors,
    resolve_sinks,
)
from aitopsy.sinks.routing import (
    SinkRoute,
    build_route,
    check_route,
    effective_label,
    eligible_routes,
    resolve_routes,
    route_from_sink,
    select_route_for_doc,
)
from aitopsy.sinks.sync_engine import deliver_one, load_envelope, sync_outbox


def list_sink_descriptors() -> list[dict[str, Any]]:
    return [*builtin_descriptors(), *plugin_descriptors()]


__all__ = [
    "BUILTIN_SINKS",
    "SINK_GROUP",
    "SinkRoute",
    "build_route",
    "build_sink",
    "check_route",
    "deliver_one",
    "delivery_key_for",
    "document_hash",
    "effective_label",
    "eligible_routes",
    "list_sink_descriptors",
    "load_envelope",
    "load_plugin_sink",
    "resolve_routes",
    "resolve_sinks",
    "route_from_sink",
    "select_route_for_doc",
    "sync_outbox",
]
