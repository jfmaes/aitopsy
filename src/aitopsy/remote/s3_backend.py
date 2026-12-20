"""S3 and S3-compatible (Cloudflare R2, Garage, RustFS) ``RemoteMirrorBackend``.

``boto3`` is optional and lazy-imported only when instantiating a real client.
Supports dependency-injected S3 clients for 100% hermetic testing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.errors import MissingDependencyError, PolicyBlockedError, UsageError
from aitopsy.inference.http_guard import Origin
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    BackendTransientError,
    is_loopback,
    try_origin,
)
from aitopsy.remote.bundle import (
    DEFAULT_MAX_UPLOAD_BYTES,
    validate_generation_id,
    validate_machine_name,
)
from aitopsy.remote.object_store import (
    authorize_object_store,
    generation_key,
    machine_generations_prefix,
    normalize_prefix,
    parse_pointer_bytes,
    pointer_key,
    pointers_prefix,
    utc_now,
    validate_bucket_name,
    verify_bundle_sha256,
)


def _exact_origin_guard(authorized: Origin) -> Callable[..., None]:
    """A botocore ``before-send`` hook: refuse any request not sent to ``authorized``.

    Path-style addressing keeps the bucket out of the host, so every request the SDK
    sends must go to exactly the scheme, host and port that were authorized; a
    virtual-hosted rewrite, a redirect-driven region switch or a plugin endpoint swap
    would otherwise carry signed requests to another host.
    """

    def _guard(request: Any = None, **_kwargs: Any) -> None:
        url = str(getattr(request, "url", "") or "")
        sent = try_origin(url)
        if sent is None or not authorized.same_origin(sent):
            raise PolicyBlockedError(
                "refusing S3 request to an origin other than the authorized endpoint",
                details={
                    "rule": "sync.s3_origin_drift",
                    "authorized": f"{authorized.scheme}://{authorized.netloc}",
                    "sent": f"{sent.scheme}://{sent.netloc}" if sent else "(unparsable)",
                },
            )

    return _guard


def _install_origin_guard(client: Any, resolved_ep: str) -> None:
    """Register :func:`_exact_origin_guard` for ``resolved_ep`` on ``client`` (fail closed)."""
    authorized = try_origin(resolved_ep) if resolved_ep else None
    if authorized is None:
        raise PolicyBlockedError(
            "refusing S3 sync: the SDK endpoint could not be resolved to one http(s) origin",
            details={"rule": "sync.s3_origin_unresolved"},
        )
    client.meta.events.register("before-send.s3", _exact_origin_guard(authorized))


def _create_boto3_client(
    *,
    cfg: AitopsyConfig | None = None,
    lane: str = "open",
    bucket: str = "",
    endpoint_url: str | None = None,
    region_name: str | None = None,
    timeout_s: float = 60.0,
) -> Any:
    try:
        import boto3
        from botocore.config import Config
        from botocore.utils import get_environ_proxies
    except ImportError as exc:
        raise MissingDependencyError(
            "S3 sync requires boto3; install with: pip install 'aitopsy[s3]'",
            details={"extra": "s3", "package": "boto3"},
        ) from exc
    bcfg = Config(
        connect_timeout=min(timeout_s, 15.0),
        read_timeout=timeout_s,
        retries={"max_attempts": 3, "mode": "standard"},
        s3={"addressing_style": "path"},  # the bucket never moves into the host name
    )
    kwargs: dict[str, Any] = {"config": bcfg}
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if region_name:
        kwargs["region_name"] = region_name
    client = boto3.client("s3", **kwargs)

    # Re-authorize the actual resolved SDK endpoint (catches AWS_ENDPOINT_URL_S3,
    # ~/.aws/config endpoint_url, and default AWS S3 endpoints against cloud_allowlist).
    resolved_ep = str(getattr(getattr(client, "meta", None), "endpoint_url", "") or "").strip()
    if resolved_ep and cfg is not None:
        authorize_object_store(
            cfg,
            backend="s3",
            lane=lane,
            endpoint_url=resolved_ep,
            destination_label=f"s3://{bucket}",
        )
    # Fail closed if an environment proxy would intercept private or loopback S3 traffic.
    origin = try_origin(resolved_ep) if resolved_ep else None
    if resolved_ep and (lane == "private" or (origin is not None and is_loopback(origin.host))):
        proxies = get_environ_proxies(resolved_ep)
        if proxies:
            raise PolicyBlockedError(
                "refusing to route private or loopback S3 sync through environment proxy; "
                "unset HTTP_PROXY/HTTPS_PROXY or add the host to NO_PROXY",
                details={"rule": "sync.s3_proxy_blocked", "lane": lane},
            )
    _install_origin_guard(client, resolved_ep)
    return client


class S3MirrorBackend:
    """Immutable-generation ``RemoteMirrorBackend`` over S3 / S3-compatible storage."""

    def __init__(
        self,
        bucket: str,
        *,
        lane: str = "open",
        prefix: str = "aitopsy",
        endpoint_url: str | None = None,
        region_name: str | None = None,
        timeout_s: float = 60.0,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        cfg: AitopsyConfig | None = None,
        client: Any | None = None,
    ) -> None:
        if lane not in ("open", "private"):
            raise UsageError(f"lane must be 'open' or 'private', got {lane!r}")
        self.bucket = validate_bucket_name(bucket)
        self.lane = lane
        self.prefix = normalize_prefix(prefix)
        self.endpoint_url = endpoint_url
        self.max_upload_bytes = max_upload_bytes
        self._client = (
            client
            if client is not None
            else _create_boto3_client(
                cfg=cfg,
                lane=lane,
                bucket=self.bucket,
                endpoint_url=endpoint_url,
                region_name=region_name,
                timeout_s=timeout_s,
            )
        )

    def _list_keys(self, key_prefix: str) -> list[str]:
        keys: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": key_prefix}
            if token:
                kwargs["ContinuationToken"] = token
            try:
                resp = self._client.list_objects_v2(**kwargs)
            except PolicyBlockedError:
                raise
            except Exception as exc:
                raise BackendTransientError(f"S3 list_objects_v2 failed: {exc}") from exc
            for item in resp.get("Contents") or ():
                k = item.get("Key")
                if isinstance(k, str):
                    keys.append(k)
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
            if not token:
                raise BackendTransientError(
                    "S3 list_objects_v2 returned IsTruncated=True without NextContinuationToken"
                )
        return keys

    def _object_exists(self, key: str) -> bool:
        if hasattr(self._client, "head_object"):
            try:
                self._client.head_object(Bucket=self.bucket, Key=key)
                return True
            except PolicyBlockedError:
                raise
            except Exception as exc:
                code = getattr(exc, "response", {}).get("Error", {}).get("Code")
                if code in ("NoSuchKey", "404", "NotFound") or isinstance(exc, KeyError):
                    return False
                raise BackendTransientError(f"S3 head_object failed for {key!r}: {exc}") from exc
        return key in set(self._list_keys(key))

    def _get_bytes(self, key: str, *, max_bytes: int) -> bytes | None:
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
        except PolicyBlockedError:
            raise
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404", "NotFound") or isinstance(exc, KeyError):
                return None
            raise BackendTransientError(f"S3 get_object failed for {key!r}: {exc}") from exc
        content_len = resp.get("ContentLength")
        if isinstance(content_len, int) and content_len > max_bytes:
            raise BackendRejectedError(
                f"S3 object {key!r} ({content_len} B) exceeds max_upload_bytes ({max_bytes})"
            )
        body = resp["Body"]
        try:
            raw = body.read(max_bytes + 1)
        finally:
            if hasattr(body, "close"):
                body.close()
        if len(raw) > max_bytes:
            raise BackendRejectedError(
                f"S3 object {key!r} exceeds max_upload_bytes ({max_bytes})"
            )
        return bytes(raw)

    def _put_bytes(self, key: str, data: bytes, *, content_type: str) -> None:
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except PolicyBlockedError:
            raise
        except Exception as exc:
            raise BackendTransientError(f"S3 put_object failed for {key!r}: {exc}") from exc

    def _delete_key(self, key: str) -> None:
        try:
            self._client.delete_object(Bucket=self.bucket, Key=key)
        except PolicyBlockedError:
            raise
        except Exception as exc:
            raise BackendTransientError(f"S3 delete_object failed for {key!r}: {exc}") from exc

    def list_machines(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pfx = pointers_prefix(self.prefix, self.lane)
        for key in sorted(self._list_keys(pfx)):
            if not key.endswith(".json"):
                continue
            expected_mach = PurePosixPath(key).stem
            raw = self._get_bytes(key, max_bytes=65_536)
            if raw is None:
                continue
            ptr = parse_pointer_bytes(
                raw, expected_lane=self.lane, expected_machine=expected_mach
            )
            if ptr is not None:
                if ptr.get("status") == "active" and isinstance(ptr.get("generation"), str):
                    try:
                        gk = generation_key(
                            self.prefix, self.lane, ptr["machine"], ptr["generation"]
                        )
                        if not self._object_exists(gk):
                            ptr = {**ptr, "object_missing": True}
                    except UsageError:
                        ptr = {**ptr, "object_missing": True}
                rows.append(ptr)
        rows.sort(key=lambda r: str(r.get("machine", "")).lower())
        return rows

    def upload_generation(
        self, machine: str, generation: str, bundle_bytes: bytes
    ) -> dict[str, Any]:
        validate_machine_name(machine)
        validate_generation_id(generation)
        if len(bundle_bytes) > self.max_upload_bytes:
            raise UsageError(f"bundle exceeds max_upload_bytes ({self.max_upload_bytes})")

        ptr_k = pointer_key(self.prefix, self.lane, machine)
        gen_k = generation_key(self.prefix, self.lane, machine, generation)
        existing_raw = self._get_bytes(ptr_k, max_bytes=65_536)
        existing = (
            parse_pointer_bytes(
                existing_raw, expected_lane=self.lane, expected_machine=machine
            )
            if existing_raw is not None
            else None
        )
        if (
            existing is not None
            and existing.get("status") == "active"
            and existing.get("generation") == generation
            and self._object_exists(gen_k)
        ):
            return {**existing, "committed": False, "noop": True}

        # 1) Upload immutable generation object FIRST
        self._put_bytes(gen_k, bundle_bytes, content_type="application/gzip")

        # 2) Atomically update pointer JSON LAST
        bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
        pointer = {
            "machine": machine,
            "lane": self.lane,
            "generation": generation,
            "status": "active",
            "updated_at": utc_now(),
            "bundle_sha256": bundle_sha,
        }
        self._put_bytes(
            ptr_k,
            (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            content_type="application/json",
        )

        # 3) GC superseded generation blobs for this machine
        mach_pfx = machine_generations_prefix(self.prefix, self.lane, machine)
        for key in self._list_keys(mach_pfx):
            if key != gen_k:
                self._delete_key(key)

        return {**pointer, "committed": True, "noop": False}

    def withdraw_machine(self, machine: str) -> dict[str, Any]:
        validate_machine_name(machine)
        ptr_k = pointer_key(self.prefix, self.lane, machine)
        pointer = {
            "machine": machine,
            "lane": self.lane,
            "generation": None,
            "status": "withdrawn",
            "updated_at": utc_now(),
            "bundle_sha256": None,
        }
        # 1) Write withdrawn pointer first so concurrent readers stop immediately
        self._put_bytes(
            ptr_k,
            (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            content_type="application/json",
        )
        # 2) Physically delete all generation blobs for this machine
        mach_pfx = machine_generations_prefix(self.prefix, self.lane, machine)
        for key in self._list_keys(mach_pfx):
            self._delete_key(key)
        return pointer

    def download_generation(self, machine: str, generation: str) -> bytes:
        validate_machine_name(machine)
        validate_generation_id(generation)
        ptr_raw = self._get_bytes(pointer_key(self.prefix, self.lane, machine), max_bytes=65_536)
        ptr = (
            parse_pointer_bytes(ptr_raw, expected_lane=self.lane, expected_machine=machine)
            if ptr_raw is not None
            else None
        )
        if ptr is None or ptr.get("status") != "active" or ptr.get("generation") != generation:
            raise BackendRejectedError(
                f"S3 pointer for {machine!r} does not reference active generation {generation!r}"
            )
        gen_k = generation_key(self.prefix, self.lane, machine, generation)
        raw = self._get_bytes(gen_k, max_bytes=self.max_upload_bytes)
        if raw is None:
            raise BackendRejectedError(f"S3 generation object missing: {gen_k!r}")
        if not verify_bundle_sha256(raw, ptr.get("bundle_sha256")):
            raise BackendRejectedError(
                f"downloaded S3 bundle for {machine!r} failed SHA-256 verification"
            )
        return raw


__all__ = ["S3MirrorBackend"]
