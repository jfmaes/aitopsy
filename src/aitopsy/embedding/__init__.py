"""Embedding backends, resolution from config, and the gated :func:`embed_texts` call.

There is no dedicated ``[embedding]`` config section; embedders serve the RAG
sink, so they are selected through ``[sink.options]`` (or a route's ``options``):

* ``embedder``: ``"fts5_bm25"`` (default, zero-dep), ``"openai_http"``, ``"local"``,
  or ``"plugin:<entry point name>"`` (group ``aitopsy.embedders.v1``)
* ``embedding_endpoint`` / ``embedding_model`` / ``embedding_dimensions``

Only the legacy single ``[sink]`` may inherit ``[inference].endpoint`` for
embeddings; a ``[[sink.routes]]`` route must name its embedding endpoint itself.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from importlib.metadata import entry_points
from typing import Any

from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.domain.backend import ENTRY_POINT_GROUPS, EmbedderBackend
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import Fts5Bm25Embedder, lexical_search
from aitopsy.embedding.http_openai import OpenAIHttpEmbedder
from aitopsy.embedding.local_optional import INSTALL_HINT, LocalOptionalEmbedder
from aitopsy.errors import ConfigError, PolicyBlockedError
from aitopsy.inference.openai_compat import egress_gate
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.policy.taint import TaintLabel

EMBEDDER_KINDS = ("fts5_bm25", "openai_http", "local")


def _int_option(options: dict[str, Any], key: str, default: int) -> int:
    value = options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"[sink.options].{key} must be a non-negative integer")
    return value


def resolve_embedder(
    config: AitopsyConfig,
    paths: AppPaths | None = None,
    *,
    options: dict[str, Any] | None = None,
    inherit_inference_endpoint: bool | None = None,
) -> EmbedderBackend:
    """Build the embedder named by ``options`` (default: ``[sink.options]``).

    ``inherit_inference_endpoint`` defaults to ``True`` only for the legacy single
    ``[sink]`` (no routes configured): a route never silently reuses the inference
    endpoint, whose lane may not match the route's.
    """
    options = dict(config.sink.options if options is None else options)
    if inherit_inference_endpoint is None:
        inherit_inference_endpoint = not config.sink_routes
    kind = str(options.get("embedder", "fts5_bm25")).strip()
    dims = _int_option(options, "embedding_dimensions", 0)
    if kind.startswith("plugin:"):
        name = kind.split(":", 1)[1]
        group = ENTRY_POINT_GROUPS["embedders"]
        for ep in entry_points(group=group):
            if ep.name == name:
                embedder = ep.load()(config, paths or resolve_paths())
                if not isinstance(embedder, EmbedderBackend):
                    raise ConfigError(f"embedder plugin {name!r} is not an EmbedderBackend")
                return embedder
        raise ConfigError(f"no {group} entry point named {name!r}")
    if kind == "fts5_bm25":
        return Fts5Bm25Embedder(dims or 256)
    if kind == "openai_http":
        endpoint = options.get("embedding_endpoint")
        if not endpoint and inherit_inference_endpoint:
            endpoint = config.inference.endpoint
        model = options.get("embedding_model")
        if not endpoint or not model:
            raise ConfigError(
                "embedder = 'openai_http' needs embedding_endpoint and embedding_model in the "
                "sink (or route) options; routes never inherit [inference].endpoint"
            )
        return OpenAIHttpEmbedder(
            str(endpoint),
            str(model),
            dimensions=dims,
            privacy=config.privacy,
            timeout_s=config.inference.timeout_s,
        )
    if kind == "local":
        model = options.get("embedding_model")
        return LocalOptionalEmbedder(str(model) if model else None)
    raise ConfigError(
        f"unknown [sink.options].embedder {kind!r}",
        details={"allowed": [*EMBEDDER_KINDS, "plugin:<name>"]},
    )


def destination_lane(value: Any) -> PrivacyLane:
    """A *destination's* declared lane; anything unknown is ``CLOUD`` (fail closed)."""
    if isinstance(value, PrivacyLane):
        return value
    try:
        return PrivacyLane(str(value).strip().lower())
    except ValueError:
        return PrivacyLane.CLOUD


def embedder_destination(embedder: EmbedderBackend) -> str:
    url = getattr(embedder, "url", None)
    return str(url) if url else f"embedder://{embedder.embedder_id}"


def _accepts_label(embedder: EmbedderBackend) -> bool:
    try:
        params = inspect.signature(embedder.embed).parameters
    except (TypeError, ValueError):
        return False
    return "label" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def embed_texts(
    embedder: EmbedderBackend,
    texts: Sequence[str],
    *,
    label: TaintLabel | None,
    privacy: PrivacyConfig | None = None,
    canaries: tuple[str, ...] = (),
) -> list[list[float]]:
    """Fail-closed embedding call used by every sink.

    Requires a :class:`TaintLabel`, runs :func:`egress_gate` against the embedder's
    own destination and lane, then calls ``embed(texts, label=label)``. A legacy
    plugin whose ``embed`` cannot take ``label`` is refused unless it is in-process
    ``PRIVATE``.
    """
    if not isinstance(label, TaintLabel):
        raise PolicyBlockedError(
            "embedding requires a TaintLabel (provenance) for every call",
            details={"rule": "embedder.label_required", "embedder": embedder.embedder_id},
        )
    lane = destination_lane(getattr(embedder, "lane", None))
    egress_gate(
        destination=embedder_destination(embedder),
        lane=lane,
        payload={"input": list(texts)},
        label=label,
        privacy=privacy,
        canaries=canaries,
        require_label=True,
    )
    if _accepts_label(embedder):
        return embedder.embed(list(texts), label=label)
    if lane is not PrivacyLane.PRIVATE:
        raise PolicyBlockedError(
            "embedder plugin does not accept a TaintLabel; refusing non-private egress",
            details={"rule": "embedder.label_unsupported", "embedder": embedder.embedder_id},
        )
    return embedder.embed(list(texts))  # type: ignore[call-arg]


__all__ = [
    "EMBEDDER_KINDS",
    "INSTALL_HINT",
    "Fts5Bm25Embedder",
    "LocalOptionalEmbedder",
    "OpenAIHttpEmbedder",
    "destination_lane",
    "embed_texts",
    "embedder_destination",
    "lexical_search",
    "resolve_embedder",
]
