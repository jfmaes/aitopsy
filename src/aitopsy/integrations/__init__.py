"""Optional external-tool bridges (``cass`` search, ``cm`` memory). Never required."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aitopsy.integrations import cass, cm


def probe_all(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Availability of every optional integration, for ``doctor``/``probe``."""
    return [cass.probe(env), cm.probe(env)]


__all__ = ["cass", "cm", "probe_all"]
