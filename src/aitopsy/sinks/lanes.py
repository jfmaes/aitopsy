"""Sink lane derivation and provenance labels shared by every network sink.

Lanes are derived from the destination address (loopback is on-machine,
anything else is ``cloud``); ``options.lanes`` may only narrow them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from aitopsy.config import PrivacyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.inference.openai_compat import egress_gate, is_loopback
from aitopsy.policy.taint import TaintLabel


def narrow_lanes(
    declared: Iterable[Any], permitted: Sequence[PrivacyLane], what: str
) -> tuple[PrivacyLane, ...]:
    """Validate ``options.lanes``: it may only narrow the address-derived lanes."""
    try:
        lanes = tuple(dict.fromkeys(PrivacyLane(str(v)) for v in declared))
    except ValueError as exc:
        raise ConfigError(f"{what}: unknown lane in options.lanes") from exc
    widened = [lane.value for lane in lanes if lane not in permitted]
    if widened or not lanes:
        raise ConfigError(
            f"{what} may not declare lane(s) {', '.join(widened) or '<none>'}: lanes derive "
            "from the destination address and options can only narrow them",
            details={"permitted": [lane.value for lane in permitted]},
        )
    return lanes


def accept_private_option(options: dict[str, Any] | None, what: str = "sink") -> bool:
    """``options.accept_private`` as a literal boolean opt-in.

    Only TOML ``true`` opts in. A string such as ``"false"`` or ``"true"`` (or any other
    non-boolean) is a :class:`ConfigError`, never a truthy widening of privacy lanes.
    """
    value = (options or {}).get("accept_private", False)
    if value is None or value is False:
        return False
    if value is True:
        return True
    raise ConfigError(
        f"{what}: options.accept_private must be the boolean true or false",
        details={"type": type(value).__name__},
    )


def remote_lanes(url: str, options: dict[str, Any] | None = None) -> tuple[PrivacyLane, ...]:
    """Lanes a network sink may receive: loopback is on-machine, anything else is cloud.

    ``options["lanes"]`` may only *narrow* the default (e.g. treat a loopback server
    as cloud); ``private`` needs a literal ``accept_private = true`` on a loopback server.
    """
    opts = options or {}
    if not is_loopback(url):
        default: tuple[PrivacyLane, ...] = (PrivacyLane.CLOUD,)
        permitted = default
    else:
        accept = accept_private_option(opts)
        default = (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE) if accept else (
            PrivacyLane.LOCAL_ONLY,
        )
        permitted = (PrivacyLane.CLOUD, *default)
    declared = opts.get("lanes")
    if not declared:
        return default
    return narrow_lanes(declared, permitted, "sink")


def document_label(document: dict[str, Any]) -> TaintLabel:
    return TaintLabel.from_provenance(
        document.get("project_key") or document.get("project_id"), document.get("lane")
    )


def require_document_label(document: dict[str, Any], label: TaintLabel | None) -> TaintLabel:
    """The caller's label, else the document's own provenance; neither fails closed."""
    if isinstance(label, TaintLabel):
        return label
    if document.get("lane") in (None, ""):
        raise PolicyBlockedError(
            "document carries no provenance lane and no TaintLabel was supplied",
            details={"rule": "sink.label_required"},
        )
    return document_label(document)


def gate_document(
    destination: str,
    lanes: tuple[PrivacyLane, ...],
    document: dict[str, Any],
    privacy: PrivacyConfig | None,
    *,
    label: TaintLabel | None = None,
) -> None:
    """Defence-in-depth airlock for network sinks used outside :func:`sync_outbox`."""
    label = label if isinstance(label, TaintLabel) else document_label(document)
    target = min(
        (lane for lane in lanes if label.lane.allows(lane)),
        key=lambda lane: lane.rank,
        default=PrivacyLane.CLOUD,
    )
    egress_gate(
        destination=destination, lane=target, payload=document, label=label, privacy=privacy
    )


__all__ = [
    "accept_private_option",
    "document_label",
    "gate_document",
    "narrow_lanes",
    "remote_lanes",
    "require_document_label",
]
