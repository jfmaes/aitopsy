"""Shared helpers for vector sinks: label-gated embedding and strict DSN/URI lanes.

Lanes of a vector store are *derived* from its address, never trusted from
config: a loopback/unix-socket PostgreSQL or a local LanceDB directory is
on-machine; anything else is ``cloud``. ``options.lanes`` may only narrow that
set. A local file store may default to private-capable. An explicit
``accept_private = false`` always narrows it. Network stores need a literal
opt-in even when on-machine. Widening raises :class:`ConfigError`.
"""

from __future__ import annotations

import importlib
import os
import re
import uuid
from collections.abc import Sequence
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import EmbedderBackend, SinkCapabilities, VerifyResult
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, MissingDependencyError
from aitopsy.inference.http_guard import is_loopback, normalize_host
from aitopsy.policy.taint import TaintLabel
from aitopsy.sinks.lanes import accept_private_option
from aitopsy.sinks.registry import doc_body, narrow_lanes, require_document_label, safe_key

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
LOCAL_LANES = (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)
_KV = re.compile(r"(\w+)\s*=\s*('(?:[^'\\]|\\.)*'|\S+)")


def require(module: str, extra: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(
            f"the {extra} sink needs the optional '{module}' package; "
            f"install with `uv sync --extra {extra}`",
            details={"missing": module, "install": f"uv sync --extra {extra}"},
        ) from exc


def point_id(delivery_key: str) -> str:
    return str(uuid.UUID(hex=safe_key(delivery_key)[:32]))


def ident(value: str, what: str) -> str:
    if not _IDENT.match(value):
        raise ConfigError(f"{what} must match {_IDENT.pattern}")
    return value


def vector_payload(delivery_key: str, document: dict[str, Any], chash: str) -> dict[str, Any]:
    keys = ("artifact_id", "title", "kind", "lane", "project_key", "bucket", "route_id")
    fields = {k: str(document.get(k) or "") for k in keys}
    return {
        "delivery_key": delivery_key,
        "content_hash": chash,
        "version": str(document.get("version") or ""),
        **fields,
        "text": doc_body(document),
    }


# -- DSN / URI classification ------------------------------------------------------------
def _kv_hosts(dsn: str) -> list[str]:
    hosts: list[str] = []
    for key, raw in _KV.findall(dsn):
        if key.lower() in ("host", "hostaddr"):
            value = raw[1:-1] if raw.startswith("'") else raw
            hosts.extend(h.strip() for h in value.split(","))
    return hosts


def _url_hosts(dsn: str) -> list[str]:
    parts = urlsplit(dsn)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    hosts: list[str] = []
    for chunk in netloc.split(","):
        chunk = chunk.strip()
        if chunk.startswith("["):
            hosts.append(chunk[1 : chunk.find("]")] if "]" in chunk else chunk)
        elif chunk:
            hosts.append(chunk.rsplit(":", 1)[0] if chunk.count(":") == 1 else chunk)
    for key, values in parse_qs(parts.query).items():
        if key.lower() in ("host", "hostaddr"):
            for value in values:
                hosts.extend(h.strip() for h in value.split(","))
    return [unquote(h) for h in hosts]


def dsn_hosts(dsn: str, env: dict[str, str] | None = None) -> list[str]:
    """Every host a libpq DSN may connect to (``PGHOST`` applies when none is given)."""
    environ = os.environ if env is None else env
    hosts = _url_hosts(dsn) if "://" in dsn else _kv_hosts(dsn)
    hosts = [h for h in hosts if h]
    if not hosts and environ.get("PGHOST"):
        hosts = [h.strip() for h in environ["PGHOST"].split(",") if h.strip()]
    return hosts


def dsn_is_local(dsn: str, env: dict[str, str] | None = None) -> bool:
    """True only when *every* candidate host is a unix socket or loopback."""
    hosts = dsn_hosts(dsn, env)
    if not hosts:
        return True  # libpq default: local unix-domain socket
    return all(h.startswith("/") or is_loopback(normalize_host(h)) for h in hosts)


def dsn_destination(dsn: str) -> str:
    """Credential-free label for receipts and the airlock (``sink://pgvector/<hosts>``)."""
    hosts = sorted({normalize_host(h) for h in dsn_hosts(dsn) if not h.startswith("/")})
    return "sink://pgvector/" + (",".join(hosts) or "local-socket")


def uri_is_remote(uri: str) -> bool:
    """LanceDB: any scheme other than ``file://`` (s3, gs, az, db, http...) is remote."""
    if "://" not in uri:
        return False
    return urlsplit(uri).scheme.lower() != "file"


def uri_destination(uri: str) -> str:
    parts = urlsplit(uri)
    return f"sink://lancedb/{parts.scheme.lower()}/{normalize_host(parts.hostname or '')}"


def strict_lanes(
    local: bool, options: dict[str, Any] | None, what: str, *, default_private: bool = False
) -> tuple[PrivacyLane, ...]:
    """Lanes derived from the address; ``options.lanes`` may only narrow them."""
    opts = options or {}
    if not local:
        permitted: tuple[PrivacyLane, ...] = (PrivacyLane.CLOUD,)
        default = permitted
    else:
        private_ok = (
            accept_private_option(opts, what) if "accept_private" in opts else default_private
        )
        default = LOCAL_LANES if private_ok else (PrivacyLane.LOCAL_ONLY,)
        permitted = (PrivacyLane.CLOUD, *default)
    declared = opts.get("lanes")
    if not declared:
        return default
    return narrow_lanes(declared, permitted, what)


class VectorSinkBase:
    """Label-gated embedding plus readback-based verify for vector stores."""

    sink_id: str
    capabilities: SinkCapabilities
    embedder: EmbedderBackend
    privacy: PrivacyConfig

    def _label(self, document: dict[str, Any], label: TaintLabel | None) -> TaintLabel:
        return require_document_label(document, label)

    def _vector(self, document: dict[str, Any], label: TaintLabel) -> list[float]:
        from aitopsy.embedding import embed_texts

        text = f"{document.get('title') or ''}\n\n{doc_body(document)}"
        vectors = embed_texts(self.embedder, [text], label=label, privacy=self.privacy)
        return [float(x) for x in vectors[0]]

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        found = {k: self.lookup(k) for k in delivery_keys}  # type: ignore[attr-defined]
        missing = tuple(k for k, m in found.items() if m is None)
        mismatched = tuple(k for k, m in found.items() if m is not None and not m.content_hash)
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(delivery_keys),
            missing=missing,
            mismatched=mismatched,
        )


__all__ = [
    "LOCAL_LANES",
    "VectorSinkBase",
    "dsn_destination",
    "dsn_hosts",
    "dsn_is_local",
    "ident",
    "point_id",
    "require",
    "strict_lanes",
    "uri_destination",
    "uri_is_remote",
    "vector_payload",
]
