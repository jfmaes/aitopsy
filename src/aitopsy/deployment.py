"""Optional build-local settings. Public builds have no site-specific defaults.

Third-party integrations use entry points. A downstream distribution can also
bundle its own immutable restrictions and lazy sink descriptors inside this
package. Never discover policy code from cwd, environment or user config.

A downstream sink class may expose two optional, config-only hooks, looked up
lazily through :func:`site_hook` and only for kinds its own package declares:

* ``config_lanes(destination, options)`` -> the lanes the sink would accept, so
  route selection can respect address-derived lanes and the destination tier
  before anything is built or contacted;
* ``private_capable(destination, options, lanes)`` -> ``True`` only for an
  unambiguous, explicitly opted-in private destination. It is consulted solely
  for kinds listed in ``PRIVATE_CONNECTORS``.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

try:
    _site = import_module("aitopsy._deployment")
except ModuleNotFoundError as exc:
    if exc.name != "aitopsy._deployment":
        raise
    _site = None

_SITE_PACKAGE = "aitopsy._deployment"

# Each descriptor is (kind, module, factory, description). Configured adapters
# remain lazy and are treated as network sinks in the conformance suite.
SINKS: tuple[tuple[str, str, str, str], ...] = _site.SINKS if _site else ()
SINK_KINDS = tuple(item[0] for item in SINKS)
RESTRICTIONS: dict[str, frozenset[tuple[int, str]]] = _site.RESTRICTIONS if _site else {}
CLAIM_HOLDS: dict[str, frozenset[str]] = _site.CLAIM_HOLDS if _site else {}
# Downstream kinds whose ``private_capable`` hook may admit backend-free PRIVATE delivery.
PRIVATE_CONNECTORS: frozenset[str] = (
    frozenset(getattr(_site, "PRIVATE_CONNECTORS", ())) & frozenset(SINK_KINDS)
    if _site else frozenset()
)


def site_hook(kind: str, name: str) -> Callable[..., Any] | None:
    """Hook ``name`` of the package-local sink class declared for ``kind``, else ``None``.

    Only descriptors whose module lives inside this package's own ``_deployment``
    sub-package qualify, so neither plugins nor configuration can register a hook.
    """
    spec = next((item for item in SINKS if item[0] == kind), None)
    if spec is None or not spec[1].startswith(_SITE_PACKAGE + "."):
        return None
    try:
        factory = getattr(import_module(spec[1]), spec[2], None)
    except ImportError:
        return None
    hook = getattr(factory, name, None)
    return hook if callable(hook) else None
