"""Cloudflare Zero Trust Access JWT (RS256) verifier for ``aitopsy transcripts-mcp``.

Standard-library only: verifies RSA PKCS#1 v1.5 SHA-256 signatures against Cloudflare's
JWKS endpoint (``<team_domain>/cdn-cgi/access/certs``) with in-memory key caching.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.errors import UsageError

# ASN.1 DER DigestInfo prefix for SHA-256 (RFC 8017 §9.2)
_SHA256_DER_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")
_TEAM_RE = re.compile(r"^https://[a-z0-9-]+\.cloudflareaccess\.com$")
_JWKS_TTL_S = 600.0
_JWKS_MIN_REFRESH_S = 30.0
_MAX_JWKS_BYTES = 262_144
_CLOCK_SKEW_S = 60.0


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "redirects disallowed", headers, fp)


_JWKS_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant disallowed: {constant}")


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int | float) and math.isfinite(float(val))


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def _rsa_verify_rs256(signing_input: bytes, signature: bytes, n_b64: str, e_b64: str) -> bool:
    """Verify an RS256 (PKCS#1 v1.5 + SHA-256) signature using stdlib modular exponentiation."""
    try:
        n_bytes = _b64url_decode(n_b64)
        e_bytes = _b64url_decode(e_b64)
    except (ValueError, UnicodeEncodeError):
        return False
    k = len(n_bytes)
    if k < 128 or len(signature) != k:
        return False
    n = int.from_bytes(n_bytes, "big")
    e = int.from_bytes(e_bytes, "big")
    s = int.from_bytes(signature, "big")
    if s >= n or e < 3:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    digest = hashlib.sha256(signing_input).digest()
    t = _SHA256_DER_PREFIX + digest
    ps_len = k - len(t) - 3
    if ps_len < 8:
        return False
    expected = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
    return hmac.compare_digest(em, expected)


@dataclass(frozen=True, slots=True)
class CfAccessConfig:
    """Cloudflare Zero Trust Access policy parameters."""

    team_domain: str  # https://<team>.cloudflareaccess.com
    audience: str  # Application Audience (AUD) tag
    email: str  # Allowed owner email
    hostname: str = ""  # Optional public hostname (added to Host/Origin allowlist)

    def __post_init__(self) -> None:
        td = self.team_domain.strip().rstrip("/")
        if not _TEAM_RE.match(td):
            raise UsageError(f"invalid Cloudflare Access team_domain: {self.team_domain}")
        if not self.audience.strip():
            raise UsageError("Cloudflare Access audience (AUD) is required")
        if not self.email.strip() or "@" not in self.email:
            raise UsageError("Cloudflare Access owner email is required")
        object.__setattr__(self, "team_domain", td)
        object.__setattr__(self, "audience", self.audience.strip())
        object.__setattr__(self, "email", self.email.strip().lower())
        object.__setattr__(self, "hostname", self.hostname.strip().lower())


def load_cf_access_config(path: Path) -> CfAccessConfig:
    """Load ``CfAccessConfig`` from a JSON file (e.g. ``~/.config/aitopsy/cf-access.json``)."""
    try:
        raw = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"cannot read Cloudflare Access config: {path}") from exc
    if not isinstance(raw, dict):
        raise UsageError(f"Cloudflare Access config must be a JSON object: {path}")
    return CfAccessConfig(
        team_domain=str(raw.get("team_domain") or raw.get("teamDomain") or ""),
        audience=str(raw.get("audience") or ""),
        email=str(raw.get("email") or ""),
        hostname=str(raw.get("hostname") or ""),
    )


class CfAccessVerifier:
    """Verifies ``Cf-Access-Jwt-Assertion`` RS256 tokens against Cloudflare JWKS."""

    def __init__(
        self,
        cfg: CfAccessConfig,
        *,
        static_jwks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._static_jwks = static_jwks
        self._lock = threading.Lock()
        self._keys: dict[str, dict[str, Any]] = {}
        self._fetched_at: float = 0.0
        self._last_attempt_at: float = 0.0
        if static_jwks is not None:
            self._index_keys(static_jwks)

    def _index_keys(self, keys: list[dict[str, Any]]) -> None:
        self._keys = {
            str(k["kid"]): k
            for k in keys
            if isinstance(k, dict) and k.get("kty") == "RSA" and k.get("kid")
        }

    def _refresh_jwks(self, now: float) -> None:
        if self._static_jwks is not None:
            return
        url = f"{self.cfg.team_domain}/cdn-cgi/access/certs"
        req = urllib.request.Request(url, headers={"User-Agent": "aitopsy-cf-access/0.2"})
        with _JWKS_OPENER.open(req, timeout=5.0) as resp:
            raw = resp.read(_MAX_JWKS_BYTES + 1)
        if len(raw) > _MAX_JWKS_BYTES:
            raise ValueError("JWKS response exceeds size limit")
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        keys = data.get("keys") if isinstance(data, dict) else None
        if isinstance(keys, list):
            self._index_keys(keys)
            self._fetched_at = now

    def _get_key(self, kid: str, now: float) -> dict[str, Any] | None:
        with self._lock:
            if self._static_jwks is None:
                expired = not self._keys or (now - self._fetched_at) > _JWKS_TTL_S
                unknown_ready = (
                    kid not in self._keys
                    and (now - self._last_attempt_at) >= _JWKS_MIN_REFRESH_S
                )
                if expired or unknown_ready:
                    self._last_attempt_at = now
                    with contextlib.suppress(Exception):
                        self._refresh_jwks(now)
            return self._keys.get(kid)

    def verify(self, token: str, *, now: float | None = None) -> dict[str, Any] | None:
        """Return verified JWT payload dict if valid, otherwise ``None``."""
        if not token or token.count(".") != 2:
            return None
        ts = time.time() if now is None else now
        h_b64, p_b64, s_b64 = token.split(".")
        try:
            header = json.loads(
                _b64url_decode(h_b64).decode("utf-8"), parse_constant=_reject_nonfinite
            )
            payload = json.loads(
                _b64url_decode(p_b64).decode("utf-8"), parse_constant=_reject_nonfinite
            )
            sig = _b64url_decode(s_b64)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(header, dict) or not isinstance(payload, dict):
            return None
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            return None
        jwk = self._get_key(header["kid"], ts)
        if jwk is None or not isinstance(jwk.get("n"), str) or not isinstance(jwk.get("e"), str):
            return None
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        if not _rsa_verify_rs256(signing_input, sig, jwk["n"], jwk["e"]):
            return None
        if str(payload.get("iss") or "").rstrip("/") != self.cfg.team_domain:
            return None
        aud = payload.get("aud")
        aud_list = [aud] if isinstance(aud, str) else (aud if isinstance(aud, list) else [])
        if self.cfg.audience not in aud_list:
            return None
        exp = payload.get("exp")
        if not _is_finite_number(exp) or float(exp) < ts - _CLOCK_SKEW_S:
            return None
        if "nbf" in payload and payload["nbf"] is not None:
            nbf = payload["nbf"]
            if not _is_finite_number(nbf) or float(nbf) > ts + _CLOCK_SKEW_S:
                return None
        if payload.get("type") != "app":
            return None
        email = str(payload.get("email") or "").strip().lower()
        if not email or not hmac.compare_digest(email, self.cfg.email):
            return None
        return payload


__all__ = [
    "CfAccessConfig",
    "CfAccessVerifier",
    "load_cf_access_config",
]
