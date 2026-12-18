"""Built-in sink factory, ``aitopsy.sinks.v1`` plugin discovery, and shared sink helpers.

Built-in sink modules are imported lazily (inside :func:`build_sink`) so optional
extras are only touched when configured. Plugin metadata is listed without
importing plugin code; a plugin factory is called as ``factory(sink_config, paths)``
and must return an object satisfying :class:`KnowledgeSink`.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.deployment import SINKS
from aitopsy.domain.backend import (
    ENTRY_POINT_GROUPS,
    KnowledgeSink,
    ReceiptStatus,
    SinkReceipt,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import lane_of
from aitopsy.sinks.lanes import (
    document_label,
    gate_document,
    narrow_lanes,
    remote_lanes,
    require_document_label,
)

SINK_GROUP = ENTRY_POINT_GROUPS["sinks"]
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# -- shared helpers ------------------------------------------------------------------
def document_hash(document: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON document, excluding any embedded ``content_hash``."""
    body = {k: v for k, v in document.items() if k != "content_hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def delivery_key_for(sink_id: str, artifact_id: str, route_id: str | None = None) -> str:
    """Stable per-(sink, [route,] artifact) key: new versions replace one remote doc.

    ``route_id`` joins the material only when set, so un-routed keys are unchanged
    while two routes onto the same store can never collide.
    """
    parts = ["aitopsy.delivery.v1", sink_id, artifact_id]
    if route_id is not None:
        parts = ["aitopsy.delivery.v2", sink_id, route_id, artifact_id]
    material = json.dumps(parts, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def remote_id_for(delivery_key: str) -> str:
    return f"aitopsy-{delivery_key[:32]}"


def doc_body(document: dict[str, Any]) -> str:
    return str(document.get("body") or document.get("text") or "")


def safe_key(delivery_key: str) -> str:
    """Delivery keys reach URLs, filenames and SQL literals: accept only 64-char hex."""
    if not _HEX64.match(delivery_key or ""):
        raise ConfigError("delivery keys must be 64 lowercase hex characters")
    return delivery_key


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def receipt(
    sink_id: str,
    delivery_key: str,
    status: ReceiptStatus,
    remote_id: str | None = None,
    content_hash: str | None = None,
    **detail: Any,
) -> SinkReceipt:
    return SinkReceipt(sink_id, delivery_key, status, remote_id, content_hash, dict(detail))


def option_str(options: dict[str, Any], key: str, default: str | None = None) -> str | None:
    value = options.get(key, default)
    if value is not None and not isinstance(value, str):
        raise ConfigError(f"[sink.options].{key} must be a string")
    return value


def expand(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(str(path))).expanduser()


# -- built-in catalogue --------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BuiltinSink:
    kind: str
    module: str
    factory: str
    description: str
    extra: str | None = None
    probe_module: str | None = None


_PKG = "aitopsy.sinks"
BUILTIN_SINKS: dict[str, BuiltinSink] = {
    s.kind: s
    for s in (
        BuiltinSink(
            "markdown_vault",
            f"{_PKG}.markdown_vault",
            "MarkdownVaultSink",
            "Obsidian/Git-friendly Markdown vault (zero-dep default)",
        ),
        BuiltinSink(
            "jsonl_bundle",
            f"{_PKG}.jsonl_bundle",
            "JsonlBundleSink",
            "Portable append-only JSONL bundle with tombstones",
        ),
        BuiltinSink(
            "sqlite", f"{_PKG}.sqlite_kb", "SqliteKbSink", "Standalone SQLite + FTS5 knowledge base"
        ),
        BuiltinSink(
            "ragflow",
            f"{_PKG}.ragflow_http",
            "RagflowHttpSink",
            "RAGFlow dataset over its HTTP REST API",
        ),
        *(BuiltinSink(*spec) for spec in SINKS),
        BuiltinSink(
            "llamaindex",
            f"{_PKG}.llamaindex_sink",
            "build_llamaindex_sink",
            "LlamaIndex docstore (HTTP bridge or optional library)",
            "llamaindex",
            "llama_index",
        ),
        BuiltinSink(
            "qdrant",
            f"{_PKG}.vector_factories",
            "build_qdrant_sink",
            "Qdrant over HTTP REST (or embedded via optional client)",
        ),
        BuiltinSink(
            "pgvector",
            f"{_PKG}.vector_factories",
            "build_pgvector_sink",
            "PostgreSQL + pgvector",
            "pgvector",
            "psycopg",
        ),
        BuiltinSink(
            "lancedb",
            f"{_PKG}.vector_factories",
            "build_lancedb_sink",
            "LanceDB embedded vector table",
            "lancedb",
            "lancedb",
        ),
        BuiltinSink(
            "external_exec",
            f"{_PKG}.external_exec",
            "ExternalExecSink",
            "Any program speaking NDJSON over stdin/stdout",
        ),
        BuiltinSink(
            "external_http",
            f"{_PKG}.external_http",
            "ExternalHttpSink",
            "Any authenticated REST/webhook endpoint",
        ),
    )
}


def _sink_entry_points(eps: Iterable[EntryPoint] | None = None) -> list[EntryPoint]:
    found = eps if eps is not None else entry_points(group=SINK_GROUP)
    return sorted(found, key=lambda e: e.name)


def _available(spec: BuiltinSink) -> bool:
    if spec.probe_module is None:
        return True
    return importlib.util.find_spec(spec.probe_module) is not None


def builtin_descriptors() -> list[dict[str, Any]]:
    return [
        {
            "kind": s.kind,
            "source": "builtin",
            "description": s.description,
            "extra": s.extra,
            "zero_dependency": s.extra is None,
            "available": _available(s),
        }
        for s in BUILTIN_SINKS.values()
    ]


def plugin_descriptors(eps: Iterable[EntryPoint] | None = None) -> list[dict[str, Any]]:
    """List ``aitopsy.sinks.v1`` plugins without importing them."""
    out = []
    for ep in _sink_entry_points(eps):
        dist = getattr(ep, "dist", None)
        out.append(
            {
                "kind": "plugin",
                "source": "entry_point",
                "name": ep.name,
                "value": ep.value,
                "distribution": getattr(dist, "name", None),
            }
        )
    return out


def load_plugin_sink(
    name: str, sink_config: SinkConfig, paths: AppPaths, eps: Iterable[EntryPoint] | None = None
) -> KnowledgeSink:
    for ep in _sink_entry_points(eps):
        if ep.name != name:
            continue
        sink = ep.load()(sink_config, paths)
        if not isinstance(sink, KnowledgeSink):
            raise ConfigError(f"sink plugin {name!r} did not return a KnowledgeSink")
        return sink
    raise ConfigError(
        f"no {SINK_GROUP} entry point named {name!r}",
        details={"available": [ep.name for ep in _sink_entry_points(eps)]},
    )


def build_sink(
    sink_config: SinkConfig,
    paths: AppPaths,
    config: AitopsyConfig | None = None,
    *,
    eps: Iterable[EntryPoint] | None = None,
) -> KnowledgeSink:
    cfg = config or AitopsyConfig(sink=sink_config)
    if sink_config.kind == "plugin":
        if not sink_config.plugin:
            raise ConfigError("sink.kind = 'plugin' requires sink.plugin")
        return load_plugin_sink(sink_config.plugin, sink_config, paths, eps)
    spec = BUILTIN_SINKS.get(sink_config.kind)
    if spec is None:
        raise ConfigError(f"unknown sink kind {sink_config.kind!r}")
    factory = getattr(importlib.import_module(spec.module), spec.factory)
    builder = getattr(factory, "from_config", factory)
    return builder(sink_config, paths, cfg)


def resolve_sinks(config: AitopsyConfig, paths: AppPaths) -> list[KnowledgeSink]:
    """The ``[sink]`` sink, or one guarded :class:`SinkRoute` per ``[[sink.routes]]``."""
    if not config.sink_routes:
        return [build_sink(config.sink, paths, config)]
    from aitopsy.sinks.routing import resolve_routes

    return list(resolve_routes(config, paths))


def sink_lanes(sink: KnowledgeSink) -> tuple[PrivacyLane, ...]:
    return tuple(lane_of(v) for v in sink.capabilities.lanes)


__all__ = [
    "BUILTIN_SINKS",
    "SINK_GROUP",
    "BuiltinSink",
    "atomic_write_text",
    "build_sink",
    "builtin_descriptors",
    "delivery_key_for",
    "doc_body",
    "document_hash",
    "document_label",
    "expand",
    "gate_document",
    "load_plugin_sink",
    "narrow_lanes",
    "option_str",
    "plugin_descriptors",
    "receipt",
    "remote_id_for",
    "remote_lanes",
    "require_document_label",
    "resolve_sinks",
    "safe_key",
    "sink_lanes",
]
