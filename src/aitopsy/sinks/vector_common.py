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


_LANCEDB_SCHEME_ENDPOINT_KEYS: dict[str, tuple[str, ...]] = {
    "s3": ("aws_endpoint", "endpoint"),
    "s3a": ("aws_endpoint", "endpoint"),
    "az": ("azure_storage_endpoint", "azure_endpoint"),
    "abfs": ("azure_storage_endpoint", "azure_endpoint"),
    "abfss": ("azure_storage_endpoint", "azure_endpoint"),
}
_LANCEDB_PROXY_OPTION_KEYS = frozenset(
    {"proxy_url", "aws_proxy_url", "http_proxy", "https_proxy", "all_proxy"}
)


def lancedb_remote_endpoint(
    uri: str, storage_options: dict[str, str] | None = None
) -> str | None:
    """Return the scheme-matched HTTP(S) endpoint backing a remote LanceDB URI, if any.

    Strictly binds endpoint keys to the URI scheme so e.g. ``az://`` with
    ``aws_endpoint=http://127.0.0.1:9`` or ``gs://`` with ``endpoint=...`` can
    never spoof a private endpoint. Case-colliding keys in ``storage_options``
    are rejected.
    """
    opts = storage_options or {}
    lowered: dict[str, str] = {}
    for k, v in opts.items():
        lk = k.strip().lower()
        if lk in lowered:
            raise ConfigError(f"duplicate case-colliding lancedb storage_options key: {k!r}")
        lowered[lk] = str(v).strip()

    parsed = urlsplit(uri)
    scheme = parsed.scheme.lower()
    if scheme in ("http", "https") and parsed.hostname:
        return uri.rstrip("/")
    allowed_keys = _LANCEDB_SCHEME_ENDPOINT_KEYS.get(scheme)
    if not allowed_keys:
        return None
    found = [lowered[k].rstrip("/") for k in allowed_keys if lowered.get(k)]
    if len(set(found)) > 1:
        raise ConfigError(
            f"conflicting lancedb endpoint storage_options for scheme {scheme!r}"
        )
    return found[0] if found else None


def check_lancedb_private_proxy_guard(
    uri: str, storage_options: dict[str, str] | None = None
) -> None:
    """Fail closed if an env proxy or ``proxy_url`` option would intercept private LanceDB."""
    import urllib.request

    from aitopsy.errors import PolicyBlockedError
    from aitopsy.inference.openai_compat import try_origin

    opts = storage_options or {}
    for k, v in opts.items():
        if k.strip().lower() in _LANCEDB_PROXY_OPTION_KEYS and str(v).strip():
            raise PolicyBlockedError(
                f"refusing proxy option {k!r} on a private-lane LanceDB sink",
                details={"rule": "lancedb.private_proxy_blocked"},
            )
    ep = lancedb_remote_endpoint(uri, opts)
    if not ep:
        return
    origin = try_origin(ep)
    if origin is None:
        return
    proxies = urllib.request.getproxies()
    if not proxies:
        return
    scheme = origin.scheme.lower()
    has_scheme_proxy = bool(proxies.get(scheme) or proxies.get("all"))
    if has_scheme_proxy and not urllib.request.proxy_bypass(origin.host):
        raise PolicyBlockedError(
            "refusing to route private-lane LanceDB traffic through environment proxy; "
            "unset HTTP_PROXY/HTTPS_PROXY or add the host to NO_PROXY",
            details={"rule": "lancedb.private_env_proxy_blocked"},
        )


def lancedb_remote_is_private(
    uri: str,
    *,
    storage_options: dict[str, str] | None = None,
    private_endpoint: str | None = None,
) -> bool:
    """True iff a remote LanceDB URI targets loopback or ``[sync].private_endpoint``."""
    from aitopsy.inference.openai_compat import matches_entry, try_origin

    ep = lancedb_remote_endpoint(uri, storage_options)
    if not ep:
        return False
    origin = try_origin(ep)
    if origin is None:
        return False
    if is_loopback(origin.host):
        return True
    priv = (private_endpoint or "").strip()
    return bool(priv and "://" in priv and matches_entry(ep, priv))


def strict_lanes(
    local: bool,
    options: dict[str, Any] | None,
    what: str,
    *,
    default_private: bool = False,
    private_remote: bool = False,
) -> tuple[PrivacyLane, ...]:
    """Lanes derived from the address; ``options.lanes`` may only narrow them."""
    opts = options or {}
    if not local and not private_remote:
        permitted: tuple[PrivacyLane, ...] = (PrivacyLane.CLOUD,)
        default = permitted
    elif private_remote:
        private_ok = accept_private_option(opts, what) if "accept_private" in opts else False
        default = LOCAL_LANES if private_ok else (PrivacyLane.CLOUD,)
        permitted = (PrivacyLane.CLOUD, *LOCAL_LANES) if private_ok else (PrivacyLane.CLOUD,)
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
