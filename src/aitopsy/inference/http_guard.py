"""Parsed URL origins, strict allowlist matching, and a no-redirect HTTP opener.

Every outbound URL check (cloud allowlist, ``privacy.private_backend``, loopback
detection) compares a normalized :class:`Origin` -- ``(scheme, hostname, port,
path_prefix)`` -- instead of string prefixes, so ``https://gpu.example.com`` can
never match ``https://gpu.example.com.attacker.test`` or ``https://gpu.example.com@x``.

:func:`build_opener` refuses every HTTP redirect: a 3xx answer surfaces as an
error instead of silently re-sending the body (and ``Authorization`` header) to a
different origin. Loopback traffic also bypasses environment proxies.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import os
import posixpath
import ssl
import threading
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

from aitopsy.errors import ConfigError, PolicyBlockedError

DEFAULT_PORTS = {"http": 80, "https": 443}
_LOOPBACK_NAMES = frozenset({"localhost", "ip6-localhost", "ip6-loopback"})
_FORBIDDEN_CHARS = frozenset(" \t\r\n\\\x00")


@dataclass(frozen=True, slots=True)
class Origin:
    """Normalized ``(scheme, host, port, path_prefix)`` of an http(s) URL."""

    scheme: str
    host: str
    port: int
    path: str = "/"

    @property
    def netloc(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return host if DEFAULT_PORTS.get(self.scheme) == self.port else f"{host}:{self.port}"

    def same_origin(self, other: Origin) -> bool:
        return (self.scheme, self.host, self.port) == (other.scheme, other.host, other.port)

    def covers(self, other: Origin) -> bool:
        """``other`` is this origin and lies under this path prefix (segment boundary)."""
        if not self.same_origin(other):
            return False
        prefix = self.path.rstrip("/")
        return not prefix or other.path == prefix or other.path.startswith(prefix + "/")


def normalize_host(host: str) -> str:
    """Lowercase, strip IPv6 brackets and a trailing root dot, canonicalize IP literals."""
    cleaned = host.strip().strip("[]").rstrip(".").lower()
    try:
        return ipaddress.ip_address(cleaned).compressed
    except ValueError:
        return cleaned


def _normalize_path(raw: str) -> str:
    path = unquote(raw or "/")
    if any(ch in _FORBIDDEN_CHARS for ch in path):
        raise ConfigError("URL path contains forbidden characters")
    normalized = posixpath.normpath("/" + path.lstrip("/"))
    normalized = "/" + normalized.lstrip("/")
    return normalized + "/" if path.endswith("/") and normalized != "/" else normalized


def parse_origin(url: str) -> Origin:
    """Parse ``url`` into an :class:`Origin`; raise :class:`ConfigError` when unsafe."""
    if not isinstance(url, str) or any(ch in _FORBIDDEN_CHARS for ch in url.strip()):
        raise ConfigError("URL contains forbidden characters (whitespace, backslash, NUL)")
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise ConfigError(f"only http(s) URLs are allowed, got scheme {scheme or '<none>'!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ConfigError("URLs must not embed userinfo (credentials belong in env vars)")
    host = normalize_host(parts.hostname or "")
    if not host:
        raise ConfigError("URL has no host")
    try:
        port = parts.port or DEFAULT_PORTS[scheme]
    except ValueError as exc:
        raise ConfigError("URL has an invalid port") from exc
    return Origin(scheme, host, port, _normalize_path(parts.path))


def try_origin(url: str) -> Origin | None:
    try:
        return parse_origin(url)
    except ConfigError:
        return None


def host_of(url: str) -> str:
    """Normalized hostname of ``url`` (or the normalized value when it is a bare host)."""
    if "://" not in url:
        return normalize_host(url)
    return normalize_host(urlsplit(url.strip()).hostname or "")


def is_loopback(url_or_host: str) -> bool:
    host = host_of(url_or_host)
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def redact_url(url: str) -> str:
    """Drop query string, fragment and userinfo so errors/receipts never carry tokens."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        port = None
    if port:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def matches_entry(url: str, entry: str) -> bool:
    """Strict allowlist match.

    ``entry`` with a scheme (``https://api.example.com/v1``) must cover the URL's
    exact origin and path prefix; a bare host (``api.example.com``) matches that
    host or a subdomain on a label boundary. Unparseable URLs never match.
    """
    origin = try_origin(url)
    if origin is None or not entry.strip():
        return False
    if "://" in entry:
        allowed = try_origin(entry)
        return allowed is not None and allowed.covers(origin)
    host = normalize_host(entry.lstrip("."))
    return origin.host == host or origin.host.endswith("." + host)


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect; the 3xx response is raised as an ``HTTPError``."""

    def redirect_request(  # type: ignore[override]
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def build_opener(url: str) -> urllib.request.OpenerDirector:
    """No-redirect opener; loopback destinations never go through an environment proxy."""
    handlers: list[Any] = [NoRedirectHandler()]
    if is_loopback(url):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def require_http_url(url: str, what: str) -> str:
    """Validate a configured http(s) base URL (no userinfo, no forbidden chars)."""
    try:
        parse_origin(url)
    except ConfigError as exc:
        raise ConfigError(f"{what} must be a plain http(s) URL: {exc.message}") from exc
    return url.strip().rstrip("/")


def refuse_redirect(status: int, url: str) -> PolicyBlockedError:
    return PolicyBlockedError(
        f"HTTP {status} redirect refused from {redact_url(url)}",
        details={"rule": "http.redirect_refused", "status": status, "url": redact_url(url)},
    )


_TLS_CTX = ssl.create_default_context()
_POOL = threading.local()
_PROXY_ENVS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


def _pool_map() -> dict[tuple[str, str, int, float], http.client.HTTPConnection]:
    conns = getattr(_POOL, "conns", None)
    if conns is None:
        conns = {}
        _POOL.conns = conns
    return conns


def _new_conn(scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout_s, context=_TLS_CTX)
    return http.client.HTTPConnection(host, port, timeout=timeout_s)


def _has_proxy(url: str, origin: Origin) -> bool:
    if is_loopback(url):
        return False
    if any(os.environ.get(k) for k in _PROXY_ENVS):
        return True
    proxies = {k.lower(): v for k, v in urllib.request.getproxies().items() if v}
    if any(k in proxies for k in (origin.scheme, "all")):
        return not urllib.request.proxy_bypass(origin.host)
    return False


def pooled_request(
    method: str, url: str, *, body: bytes | None, headers: dict[str, str], timeout_s: float
) -> tuple[int, bytes] | None:
    """Thread-local HTTP/1.1 keep-alive request (never follows 3xx; falls back when proxied)."""
    origin = try_origin(url)
    if origin is None or _has_proxy(url, origin):
        return None
    parts = urlsplit(url.strip())
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    conns = _pool_map()
    key = (origin.scheme, origin.host, origin.port, float(timeout_s))
    req_headers = {"Connection": "keep-alive", **headers}
    retry_errs = (
        http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError,
        ssl.SSLEOFError, ConnectionAbortedError,
    )
    for attempt in range(2):
        conn = conns.get(key)
        reused = conn is not None
        if conn is None:
            conn = _new_conn(origin.scheme, origin.host, origin.port, float(timeout_s))
        try:
            conn.request(method.upper(), target, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            will_close = resp.will_close or (resp.getheader("connection", "").lower() == "close")
            if will_close or status >= 500:
                with contextlib.suppress(Exception):
                    conn.close()
                conns.pop(key, None)
            else:
                conns[key] = conn
            return status, raw
        except retry_errs:
            with contextlib.suppress(Exception):
                conn.close()
            conns.pop(key, None)
            if not reused or attempt == 1:
                raise
        except BaseException:
            with contextlib.suppress(Exception):
                conn.close()
            conns.pop(key, None)
            raise
    return None


__all__ = [
    "DEFAULT_PORTS",
    "NoRedirectHandler",
    "Origin",
    "build_opener",
    "host_of",
    "is_loopback",
    "matches_entry",
    "normalize_host",
    "parse_origin",
    "pooled_request",
    "redact_url",
    "refuse_redirect",
    "require_http_url",
    "try_origin",
]
