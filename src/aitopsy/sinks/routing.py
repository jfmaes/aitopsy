"""Multi-route sink/embedder dispatch for ``[[sink.routes]]`` (legacy ``[sink]`` fallback).

Each :class:`SinkRoute` binds one ``route_id`` to its own sink *and* its own
embedder (built from the route's ``options``; a route never inherits
``[inference].endpoint``). With no routes configured, ``[sink]`` is the single
route with ``route_id = None``.

:func:`check_route` is re-run before *every* ``lookup``/``upsert``/``verify``/
``retract`` a route performs for a delivery envelope. It enforces, fail-closed:

* bucket eligibility (``route.buckets``) and the bucket floor
  (``privacy.bucket_floors``; an unknown bucket floors at ``private``);
* the lane lattice: the effective label lane must flow to one of the route lanes;
* the project compartment (``options.projects`` restricts which compartments a
  route may hold; ``cloud`` knowledge is compartment-free);
* the route embedder's lane (it sees the full text, so it must accept the label);
* the full egress airlock (secret/PII scan, allowlist) for ``cloud`` destinations.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.config import AitopsyConfig, PrivacyConfig, SinkConfig, SinkRouteConfig
from aitopsy.deployment import SINK_KINDS, site_hook
from aitopsy.domain.backend import (
    EmbedderBackend,
    KnowledgeSink,
    LookupMatch,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.inference.openai_compat import egress_gate
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import TaintLabel, join_lanes, lane_of
from aitopsy.sinks.lanes import remote_lanes
from aitopsy.sinks.registry import build_sink, sink_lanes


def _destination_lane(value: Any) -> PrivacyLane:
    try:
        return value if isinstance(value, PrivacyLane) else PrivacyLane(str(value))
    except ValueError:
        return PrivacyLane.CLOUD  # unknown destination lanes fail closed


def accepts_label(method: Any) -> bool:
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "label" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def effective_label(envelope: dict[str, Any], privacy: PrivacyConfig) -> TaintLabel:
    """Provenance label raised to the bucket floor (unknown bucket -> ``private``)."""
    project = envelope.get("project_key") or envelope.get("project_id")
    lane = lane_of(envelope.get("lane"))
    bucket = envelope.get("bucket")
    if bucket not in (None, ""):
        if bucket not in privacy.buckets:
            floor = PrivacyLane.PRIVATE
        else:
            floor = lane_of(privacy.bucket_floors.get(str(bucket), PrivacyLane.CLOUD.value))
        lane = join_lanes(lane, floor)
    return TaintLabel.from_provenance(project, lane.value)


@dataclass(slots=True)
class SinkRoute:
    """A sink + embedder pair keyed by ``route_id`` (``None`` = legacy ``[sink]``)."""

    route_id: str | None
    sink: KnowledgeSink
    lanes: tuple[PrivacyLane, ...]
    privacy: PrivacyConfig
    buckets: tuple[str, ...] = ()
    projects: tuple[str, ...] = ()
    embedder: EmbedderBackend | None = None
    config: SinkRouteConfig | None = None

    @property
    def sink_id(self) -> str:
        return self.sink.sink_id

    @property
    def capabilities(self) -> SinkCapabilities:
        return dataclasses.replace(self.sink.capabilities, lanes=self.lanes)

    @property
    def destination(self) -> str:
        for attr in ("base_url", "destination"):
            value = getattr(self.sink, attr, None)
            if isinstance(value, str) and value:
                return value
        return f"sink://{self.sink_id}"

    def check(self, envelope: dict[str, Any], *, scan: bool = False) -> TaintLabel:
        return check_route(self, envelope, scan=scan)[1]

    # -- KnowledgeSink ABI (every call with an envelope is re-verified) -------------------
    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        checked = self.check(document, scan=True)
        if label is not None and label != checked:
            checked = label.join(checked)
        if accepts_label(self.sink.upsert):
            return self.sink.upsert(delivery_key, document, label=checked)  # type: ignore[call-arg]
        return self.sink.upsert(delivery_key, document)

    def retract(self, delivery_key: str, envelope: dict[str, Any] | None = None) -> SinkReceipt:
        if envelope is not None:
            self.check(envelope)
        return self.sink.retract(delivery_key)

    def lookup(
        self, delivery_key: str, envelope: dict[str, Any] | None = None
    ) -> LookupMatch | None:
        if envelope is not None:
            self.check(envelope)
        return self.sink.lookup(delivery_key)

    def verify(
        self, delivery_keys: Sequence[str], envelope: dict[str, Any] | None = None
    ) -> VerifyResult:
        if envelope is not None:
            self.check(envelope)
        return self.sink.verify(delivery_keys)


def _block(message: str, rule: str, route: SinkRoute, **details: Any) -> PolicyBlockedError:
    return PolicyBlockedError(
        message,
        details={"rule": rule, "route_id": route.route_id, "sink_id": route.sink_id, **details},
    )


def check_route(
    route: SinkRoute, envelope: dict[str, Any], *, scan: bool = False
) -> tuple[PrivacyLane, TaintLabel]:
    """Destination lane + effective label for ``envelope`` on ``route``, or raise."""
    label = effective_label(envelope, route.privacy)
    bucket = envelope.get("bucket")
    if route.buckets and bucket not in route.buckets:
        raise _block(
            f"bucket {bucket!r} is not eligible for route {route.route_id}",
            "route.bucket_not_eligible",
            route,
            bucket=bucket,
        )
    accepted = [lane for lane in route.lanes if label.lane.allows(lane)]
    if not accepted:
        raise _block(
            f"sink {route.sink_id} does not accept {label.lane.value} documents",
            "sink.lane_not_accepted",
            route,
            lane=label.lane.value,
            sink_lanes=[lane.value for lane in route.lanes],
        )
    destination = min(accepted, key=lambda lane: lane.rank)
    compartment = label.compartment
    if route.projects and compartment is not None and compartment not in route.projects:
        raise _block("project compartment not served by route", "taint.compartment_cross", route)
    if route.embedder is not None:
        embedder_lane = _destination_lane(getattr(route.embedder, "lane", None))
        if not label.lane.allows(embedder_lane):
            raise _block(
                f"route embedder lane {embedder_lane.value} cannot receive {label.lane.value} text",
                "embedder.lane_downgrade",
                route,
            )
    if scan and destination is PrivacyLane.CLOUD:
        egress_gate(
            destination=route.destination,
            lane=PrivacyLane.CLOUD,
            payload=envelope,
            label=label,
            privacy=route.privacy,
            require_label=True,
        )
    return destination, label


# -- resolution --------------------------------------------------------------------------
def _check_embedder(route: SinkRoute) -> SinkRoute:
    if route.embedder is None:
        return route
    embedder_lane = _destination_lane(getattr(route.embedder, "lane", None))
    widest = max(route.lanes, key=lambda lane: lane.rank)
    if not widest.allows(embedder_lane):
        raise ConfigError(
            f"route {route.route_id or '[sink]'}: embedder lane {embedder_lane.value} cannot "
            f"receive {widest.value} documents; configure a {widest.value}-capable embedder "
            "in this route's options",
            details={"route_id": route.route_id, "embedder": route.embedder.embedder_id},
        )
    return route


def route_from_sink(sink: KnowledgeSink, privacy: PrivacyConfig | None = None) -> SinkRoute:
    """Wrap a plain sink as the legacy ``route_id = None`` route."""
    if isinstance(sink, SinkRoute):
        return sink
    embedder = getattr(sink, "embedder", None)
    return _check_embedder(
        SinkRoute(None, sink, sink_lanes(sink), privacy or PrivacyConfig(), embedder=embedder)
    )


def _str_list(value: Any, what: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ConfigError(f"{what} must be a list of non-empty strings")
    return tuple(value)


def build_route(cfg: SinkRouteConfig, config: AitopsyConfig, paths: AppPaths) -> SinkRoute:
    label = f"sink.routes[{cfg.route_id}]"
    sink_cfg = SinkConfig(
        kind=cfg.kind, destination=cfg.destination, plugin=cfg.plugin, options=dict(cfg.options)
    )
    # Factories read embedder/sink options from config.sink: hand them this route's only.
    sink = build_sink(sink_cfg, paths, dataclasses.replace(config, sink=sink_cfg))
    declared = tuple(PrivacyLane(v) for v in cfg.lanes)
    lanes = tuple(lane for lane in sink_lanes(sink) if not declared or lane in declared)
    if not lanes:
        raise ConfigError(f"[{label}] lanes do not intersect the sink's lanes")
    buckets = tuple(cfg.buckets)
    unknown = sorted(set(buckets) - set(config.privacy.buckets))
    if unknown:
        raise ConfigError(f"[{label}] unknown bucket(s): {', '.join(unknown)}")
    for bucket in buckets:
        floor = lane_of(config.privacy.bucket_floors.get(bucket, PrivacyLane.CLOUD.value))
        if not any(floor.allows(lane) for lane in lanes):
            raise ConfigError(
                f"[{label}] bucket {bucket!r} has floor {floor.value}, above every route lane",
                details={"route_id": cfg.route_id, "bucket": bucket},
            )
    projects = _str_list(cfg.options.get("projects"), f"[{label}].options.projects")
    route = SinkRoute(
        cfg.route_id,
        sink,
        lanes,
        config.privacy,
        buckets=buckets,
        projects=projects,
        embedder=getattr(sink, "embedder", None),
        config=cfg,
    )
    return _check_embedder(route)


def resolve_routes(config: AitopsyConfig, paths: AppPaths) -> list[SinkRoute]:
    """Every configured route; ``[sink]`` alone (``route_id = None``) without routes."""
    if not config.sink_routes:
        return [route_from_sink(build_sink(config.sink, paths, config), config.privacy)]
    return [build_route(cfg, config, paths) for cfg in config.sink_routes]


def eligible_routes(routes: Sequence[SinkRoute], envelope: dict[str, Any]) -> list[SinkRoute]:
    """Routes that would accept ``envelope`` (lane/bucket/compartment; no egress scan)."""
    out: list[SinkRoute] = []
    for route in routes:
        try:
            check_route(route, envelope)
        except PolicyBlockedError:
            continue
        out.append(route)
    return out


_FILE_SINK_LANES = (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)
_FILE_KINDS = frozenset({"markdown_vault", "jsonl_bundle", "sqlite"})
_ADDRESS_KINDS = frozenset({"ragflow", "external_http"})


def configured_lanes(cfg: SinkRouteConfig) -> tuple[PrivacyLane, ...] | None:
    """Lanes the route's sink derives for itself, from configuration alone (no I/O).

    Network sinks derive lanes from their address (loopback is ``local_only``; private
    needs a literal ``accept_private = true``; anything else is ``cloud``), file sinks
    are on-machine, and a downstream sink kind answers through its own ``config_lanes``
    hook (which also applies its destination tier). ``None`` means "not provable from
    configuration" (plugins, optional extras, invalid settings): such a route keeps its
    legacy, declared-lanes-only eligibility and delivery re-checks the built sink.
    """
    options = dict(cfg.options)
    try:
        if cfg.kind in _FILE_KINDS:
            return _FILE_SINK_LANES
        if cfg.kind in _ADDRESS_KINDS:
            return remote_lanes(str(cfg.destination or ""), options) if cfg.destination else None
        if cfg.kind in SINK_KINDS:
            hook = site_hook(cfg.kind, "config_lanes")
            lanes = hook(cfg.destination, options) if hook is not None else None
            return tuple(lane_of(v) for v in lanes) if lanes else None
    except (ConfigError, PolicyBlockedError, TypeError, ValueError):
        return None
    return None


def select_route_for_doc(
    config: AitopsyConfig, document: dict[str, Any]
) -> SinkRouteConfig | None:
    """First ``[[sink.routes]]`` entry eligible for ``document`` (config only, no I/O).

    Applies the same bucket, bucket-floor, lane and compartment rules as
    :func:`check_route` to the declared lanes (route ``lanes`` and ``options.lanes``)
    intersected with the lanes the sink derives for itself (:func:`configured_lanes`),
    so a route whose own address or tier refuses the document is never chosen just
    because ``lanes`` was omitted; ``None`` means no route qualifies (legacy
    ``[sink]``). Delivery still re-checks with :func:`check_route` and blocks anything
    this pre-selection could not prove.
    """
    label = effective_label(document, config.privacy)
    eligible = [cfg for cfg in config.sink_routes if _cfg_eligible(cfg, document, label)]
    if label.lane is PrivacyLane.PRIVATE and not config.privacy.private_backend:
        # Backend-free PRIVATE delivery: prefer a route that can actually hold it.
        from aitopsy.sinks.private_delivery import route_private_capable

        local = next((cfg for cfg in eligible if route_private_capable(cfg)), None)
        if local is not None:
            return local
    return eligible[0] if eligible else None


def _cfg_eligible(cfg: SinkRouteConfig, document: dict[str, Any], label: TaintLabel) -> bool:
    if cfg.buckets and document.get("bucket") not in cfg.buckets:
        return False
    lanes = set(PrivacyLane)
    for declared in (cfg.lanes, cfg.options.get("lanes")):
        if isinstance(declared, list) and declared:
            lanes &= {_destination_lane(v) for v in declared}
    derived = configured_lanes(cfg)
    if derived is not None:
        lanes &= set(derived)
    if not any(label.lane.allows(lane) for lane in lanes):
        return False
    projects = cfg.options.get("projects") or ()
    return not (projects and label.compartment is not None and label.compartment not in projects)


__all__ = [
    "SinkRoute",
    "accepts_label",
    "build_route",
    "check_route",
    "configured_lanes",
    "effective_label",
    "eligible_routes",
    "resolve_routes",
    "route_from_sink",
    "select_route_for_doc",
]
