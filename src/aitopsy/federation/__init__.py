"""Canonical spec & brand-kit federation (``aitopsy federate-specs``).

:mod:`.manifest` (user-local TOML), :mod:`.sources` (restricted gate + committed blobs),
:mod:`.render` (provenance stamping, CSS tokens, strict SVG summaries, registry cards) and
:mod:`.engine` (airlock, alias policy, routing, in-place sync, ``canonical_docs``).
"""

from __future__ import annotations

from aitopsy.federation.engine import federate
from aitopsy.federation.manifest import Manifest, SourceSpec, load_manifest

__all__ = ["Manifest", "SourceSpec", "federate", "load_manifest"]
