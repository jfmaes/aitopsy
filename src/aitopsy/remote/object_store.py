"""Shared object-store layout and fail-closed egress authorization for S3 & Azure Blob.

Object layout (strictly segregated per lane):
    <prefix>/<lane>/generations/<machine>/<generation>.tar.gz   (immutable)
    <prefix>/<lane>/pointers/<machine>.json                     (atomic pointer)

Generations are ALWAYS uploaded before the pointer JSON is updated. Withdrawing a
machine writes a ``withdrawn`` pointer AND physically deletes all generation blobs
under ``<prefix>/<lane>/generations/<machine>/``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from aitopsy.config import AitopsyConfig
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.inference.openai_compat import (
    is_loopback,
    matches_entry,
    redact_url,
    try_origin,
)
from aitopsy.remote.bundle import validate_generation_id, validate_machine_name


def utc_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_prefix(prefix: str | None) -> str:
    raw = (prefix or "aitopsy").strip().strip("/")
    if not raw:
        return "aitopsy"
    parts = [p for p in raw.split("/") if p]
    if "\x00" in raw or any(p in (".", "..") for p in parts):
        raise UsageError(f"invalid object-store prefix: {prefix!r}")
    return "/".join(parts)


def validate_bucket_name(bucket: str | None) -> str:
    clean = (bucket or "").strip()
    if not clean or "/" in clean or "\\" in clean or "\x00" in clean or ".." in clean:
        raise UsageError(f"invalid bucket/container name: {bucket!r}")
    return clean


def pointer_key(prefix: str, lane: str, machine: str) -> str:
    validate_machine_name(machine)
    return f"{prefix}/{lane}/pointers/{machine}.json"


def pointers_prefix(prefix: str, lane: str) -> str:
    return f"{prefix}/{lane}/pointers/"


def generation_key(prefix: str, lane: str, machine: str, generation: str) -> str:
    validate_machine_name(machine)
    validate_generation_id(generation)
    return f"{prefix}/{lane}/generations/{machine}/{generation}.tar.gz"


def machine_generations_prefix(prefix: str, lane: str, machine: str) -> str:
    validate_machine_name(machine)
    return f"{prefix}/{lane}/generations/{machine}/"


def parse_pointer_bytes(
    raw: bytes, *, expected_lane: str, expected_machine: str | None = None
) -> dict[str, Any] | None:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("lane") != expected_lane:
        return None
    mach = data.get("machine")
    if not isinstance(mach, str):
        return None
    try:
        validate_machine_name(mach)
    except UsageError:
        return None
    if expected_machine is not None and mach != expected_machine:
        return None
    return data


def verify_bundle_sha256(bundle_bytes: bytes, expected_sha: str | None) -> bool:
    if not expected_sha or not isinstance(expected_sha, str):
        return True
    actual = hashlib.sha256(bundle_bytes).hexdigest()
    return actual == expected_sha.strip().lower()


def authorize_object_store(
    cfg: AitopsyConfig,
    *,
    backend: str,
    lane: str,
    endpoint_url: str | None,
    destination_label: str,
) -> str | None:
    """Fail-closed egress gate for S3 / S3-compatible / Azure Blob backends.

    - ``lane == "private"``: requires loopback OR an exact-origin match against
      ``[sync].private_endpoint`` (never public cloud AWS/Azure without explicit
      private endpoint authorization).
    - ``lane == "open"``: loopback is allowed; any cloud or non-loopback endpoint
      requires ``privacy.allow_cloud_egress = true`` (and ``privacy.cloud_allowlist``
      when configured).
    """
    if lane not in ("open", "private"):
        raise UsageError(f"sync lane must be 'open' or 'private', got {lane!r}")

    clean_ep = (endpoint_url or "").strip().rstrip("/") or None
    if clean_ep is not None:
        parsed = urlsplit(clean_ep)
        origin = try_origin(clean_ep)
        if (
            origin is None
            or parsed.scheme.lower() not in ("http", "https")
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise UsageError(
                f"{backend} endpoint must be an exact http(s) origin URL without "
                "credentials, query, or fragment"
            )
        if is_loopback(origin.host):
            return clean_ep

    if lane == "private":
        priv_ep = (cfg.sync.private_endpoint or "").strip()
        if (
            clean_ep is None
            or not priv_ep
            or "://" not in priv_ep
            or not matches_entry(clean_ep, priv_ep)
        ):
            raise PolicyBlockedError(
                f"private lane replication to {backend} requires loopback or an exact-origin "
                "[sync].private_endpoint match in config.toml",
                details={
                    "rule": "sync.private_object_store_blocked",
                    "backend": backend,
                    "lane": "private",
                    "destination": redact_url(clean_ep) if clean_ep else destination_label,
                },
            )
        return clean_ep

    # lane == "open" to cloud or non-loopback object store
    if not cfg.privacy.allow_cloud_egress:
        raise PolicyBlockedError(
            f"syncing open lane to {backend} requires privacy.allow_cloud_egress = true",
            details={
                "rule": "sync.cloud_egress_disabled",
                "backend": backend,
                "lane": "open",
                "destination": redact_url(clean_ep) if clean_ep else destination_label,
            },
        )
    allow = [a for a in cfg.privacy.cloud_allowlist if a.strip()]
    if allow and (clean_ep is None or not any(matches_entry(clean_ep, a) for a in allow)):
        raise PolicyBlockedError(
            f"{backend} endpoint is not in privacy.cloud_allowlist",
            details={
                "rule": "sync.host_not_allowlisted",
                "backend": backend,
                "lane": "open",
                "destination": redact_url(clean_ep) if clean_ep else destination_label,
            },
        )
    return clean_ep


__all__ = [
    "authorize_object_store",
    "generation_key",
    "machine_generations_prefix",
    "normalize_prefix",
    "parse_pointer_bytes",
    "pointer_key",
    "pointers_prefix",
    "utc_now",
    "validate_bucket_name",
    "verify_bundle_sha256",
]
