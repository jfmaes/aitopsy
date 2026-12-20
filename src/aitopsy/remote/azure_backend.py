"""Azure Blob Storage ``RemoteMirrorBackend``.

``azure-storage-blob`` is optional and lazy-imported only when instantiating a
real container client. Supports dependency-injected container clients for 100%
hermetic testing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from aitopsy.config import AitopsyConfig
from aitopsy.errors import MissingDependencyError, UsageError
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

_SAFE_ERROR_CODE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _strip_query(url: str) -> str:
    """``url`` without query, fragment or userinfo: a SAS token never travels further."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _azure_failure(op: str, exc: BaseException, blob_name: str | None = None) -> (
    BackendTransientError
):
    """A transient error naming only the operation, exception type, HTTP status and the
    Azure error code. The SDK's own message can quote the request URL, and with it a SAS
    ``sig=``; it is never repeated, and the original exception is not chained.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    raw_code = getattr(exc, "error_code", None)
    code = str(raw_code) if raw_code is not None else ""
    code = code if _SAFE_ERROR_CODE.fullmatch(code) else ""
    where = f" for {blob_name!r}" if blob_name is not None else ""
    bits = [type(exc).__name__]
    if isinstance(status, int):
        bits.append(f"HTTP {status}")
    if code:
        bits.append(code)
    return BackendTransientError(
        f"Azure {op} failed{where}: {', '.join(bits)}",
        details={
            "operation": op,
            "exception": type(exc).__name__,
            "status": status if isinstance(status, int) else None,
            "error_code": code or None,
        },
    )


def extract_azure_connection_endpoint(conn_str: str) -> str | None:
    """Derive the exact HTTP(S) blob endpoint origin from an Azure connection string.

    Matches ``azure-storage-blob``'s exact key parsing (never strips whitespace
    around keys, so leading-space keys like ``" BlobEndpoint=..."`` cannot spoof
    the resolved account URL).
    """
    parts: dict[str, str] = {}
    for seg in conn_str.split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            parts[k] = v
    if parts.get("BlobEndpoint"):
        return parts["BlobEndpoint"].strip().rstrip("/")
    acct = parts.get("AccountName", "").strip()
    if acct:
        proto = parts.get("DefaultEndpointsProtocol", "https").strip().lower()
        suffix = parts.get("EndpointSuffix", "core.windows.net").strip()
        return f"{proto}://{acct}.blob.{suffix}"
    if parts.get("UseDevelopmentStorage", "").strip().lower() == "true":
        return "http://127.0.0.1:10000"
    return None


def _is_connection_string(val: str) -> bool:
    low = val.lower()
    return (
        "accountname=" in low
        or "defaultendpointsprotocol=" in low
        or "blobendpoint=" in low
        or "usedevelopmentstorage=" in low
    )


def _create_azure_container_client(
    container: str,
    *,
    cfg: AitopsyConfig | None = None,
    lane: str = "open",
    account_url: str | None = None,
    credential_env: str | None = None,
) -> Any:
    try:
        from azure.core.pipeline.transport import RequestsTransport
        from azure.storage.blob import BlobServiceClient, ContainerClient
    except ImportError as exc:
        raise MissingDependencyError(
            "Azure Blob sync requires azure-storage-blob; install with: "
            "pip install 'aitopsy[azure]'",
            details={"extra": "azure", "package": "azure-storage-blob"},
        ) from exc

    cred_val = os.environ.get(credential_env, "").strip() if credential_env else ""
    if credential_env and not cred_val:
        raise UsageError(f"environment variable {credential_env!r} is not set or empty")

    conn_str = (
        cred_val
        if _is_connection_string(cred_val)
        else os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    )
    if conn_str:
        # Build with proxies disabled first so the SDK parses the exact target URL
        # before any network call is ever made, then authorize svc.url!
        svc = BlobServiceClient.from_connection_string(
            conn_str,
            transport=RequestsTransport(use_env_settings=False),
            permit_redirects=False,
        )
        sdk_url = _strip_query(str(getattr(svc, "url", "") or "").strip()).rstrip("/")
        if not sdk_url:
            raise UsageError("cannot determine blob endpoint from Azure connection string")
        if cfg is not None:
            authorize_object_store(
                cfg,
                backend="azure_blob",
                lane=lane,
                endpoint_url=sdk_url,
                destination_label=f"azure_blob://{container}",
            )
            sec_url = _strip_query(
                str(getattr(svc, "secondary_endpoint", "") or "").strip()
            ).rstrip("/")
            if sec_url:
                authorize_object_store(
                    cfg,
                    backend="azure_blob",
                    lane=lane,
                    endpoint_url=sec_url,
                    destination_label=f"azure_blob://{container}",
                )
        origin = try_origin(sdk_url)
        disable_proxy = lane == "private" or (origin is not None and is_loopback(origin.host))
        if not disable_proxy:
            svc = BlobServiceClient.from_connection_string(
                conn_str,
                transport=RequestsTransport(use_env_settings=True),
                permit_redirects=False,
            )
        return svc.get_container_client(container)

    if not account_url:
        raise UsageError(
            "Azure Blob sync requires [sync].account_url (or a connection string in "
            "[sync].credential_env / AZURE_STORAGE_CONNECTION_STRING)"
        )
    origin = try_origin(account_url)
    disable_proxy = lane == "private" or (origin is not None and is_loopback(origin.host))
    transport = RequestsTransport(use_env_settings=not disable_proxy)
    if cred_val:
        return ContainerClient(
            account_url=account_url,
            container_name=container,
            credential=cred_val,
            transport=transport,
            permit_redirects=False,
        )
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError as exc:
        raise MissingDependencyError(
            "Passwordless Azure Blob auth requires azure-identity, or set "
            "[sync].credential_env / AZURE_STORAGE_CONNECTION_STRING",
            details={"extra": "azure", "package": "azure-identity"},
        ) from exc
    return ContainerClient(
        account_url=account_url,
        container_name=container,
        credential=DefaultAzureCredential(),
        transport=transport,
        permit_redirects=False,
    )


class AzureBlobMirrorBackend:
    """Immutable-generation ``RemoteMirrorBackend`` over Azure Blob Storage."""

    def __init__(
        self,
        container: str,
        *,
        lane: str = "open",
        prefix: str = "aitopsy",
        account_url: str | None = None,
        credential_env: str | None = None,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        cfg: AitopsyConfig | None = None,
        container_client: Any | None = None,
    ) -> None:
        if lane not in ("open", "private"):
            raise UsageError(f"lane must be 'open' or 'private', got {lane!r}")
        self.container = validate_bucket_name(container)
        self.lane = lane
        self.prefix = normalize_prefix(prefix)
        self.account_url = account_url
        self.max_upload_bytes = max_upload_bytes
        self._container = (
            container_client
            if container_client is not None
            else _create_azure_container_client(
                self.container,
                cfg=cfg,
                lane=lane,
                account_url=account_url,
                credential_env=credential_env,
            )
        )

    def _list_names(self, name_prefix: str) -> list[str]:
        try:
            blobs = self._container.list_blobs(name_starts_with=name_prefix)
            return [str(b.name if hasattr(b, "name") else b["name"]) for b in blobs]
        except Exception as exc:
            raise _azure_failure("list_blobs", exc) from None

    def _blob_exists(self, blob_name: str) -> bool:
        blob = self._container.get_blob_client(blob_name)
        try:
            blob.get_blob_properties()
            return True
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            err_code = getattr(exc, "error_code", None)
            if status == 404 or err_code == "BlobNotFound" or isinstance(exc, KeyError):
                return False
            raise _azure_failure("get_blob_properties", exc, blob_name) from None

    def _get_bytes(self, blob_name: str, *, max_bytes: int) -> bytes | None:
        blob = self._container.get_blob_client(blob_name)
        try:
            props = blob.get_blob_properties()
            size = getattr(props, "size", None)
            if isinstance(size, int) and size > max_bytes:
                raise BackendRejectedError(
                    f"Azure blob {blob_name!r} ({size} B) exceeds max_upload_bytes ({max_bytes})"
                )
            dl_kwargs: dict[str, Any] = {
                "offset": 0,
                "length": max_bytes + 1,
                "max_concurrency": 1,
            }
            etag = getattr(props, "etag", None)
            if etag:
                try:
                    from azure.core import MatchConditions

                    dl_kwargs["etag"] = etag
                    dl_kwargs["match_condition"] = MatchConditions.IfNotModified
                except ImportError:
                    pass
            stream = blob.download_blob(**dl_kwargs)
            raw = stream.readall()
        except BackendRejectedError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            err_code = getattr(exc, "error_code", None)
            if status == 404 or err_code == "BlobNotFound" or isinstance(exc, KeyError):
                return None
            raise _azure_failure("download_blob", exc, blob_name) from None
        if len(raw) > max_bytes:
            raise BackendRejectedError(
                f"Azure blob {blob_name!r} exceeds max_upload_bytes ({max_bytes})"
            )
        return bytes(raw)

    def _put_bytes(self, blob_name: str, data: bytes) -> None:
        blob = self._container.get_blob_client(blob_name)
        try:
            blob.upload_blob(data, overwrite=True)
        except Exception as exc:
            raise _azure_failure("upload_blob", exc, blob_name) from None

    def _delete_blob(self, blob_name: str) -> None:
        blob = self._container.get_blob_client(blob_name)
        try:
            blob.delete_blob()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 404 or isinstance(exc, KeyError):
                return
            raise _azure_failure("delete_blob", exc, blob_name) from None

    def list_machines(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pfx = pointers_prefix(self.prefix, self.lane)
        for name in sorted(self._list_names(pfx)):
            if not name.endswith(".json"):
                continue
            expected_mach = PurePosixPath(name).stem
            raw = self._get_bytes(name, max_bytes=65_536)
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
                        if not self._blob_exists(gk):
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
            and self._blob_exists(gen_k)
        ):
            return {**existing, "committed": False, "noop": True}

        # 1) Upload immutable generation blob FIRST
        self._put_bytes(gen_k, bundle_bytes)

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
            ptr_k, (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )

        # 3) GC superseded generation blobs for this machine
        mach_pfx = machine_generations_prefix(self.prefix, self.lane, machine)
        for name in self._list_names(mach_pfx):
            if name != gen_k:
                self._delete_blob(name)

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
        # 1) Write withdrawn pointer first
        self._put_bytes(
            ptr_k, (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        # 2) Physically delete all generation blobs for this machine
        mach_pfx = machine_generations_prefix(self.prefix, self.lane, machine)
        for name in self._list_names(mach_pfx):
            self._delete_blob(name)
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
                f"Azure pointer for {machine!r} does not reference active generation {generation!r}"
            )
        gen_k = generation_key(self.prefix, self.lane, machine, generation)
        raw = self._get_bytes(gen_k, max_bytes=self.max_upload_bytes)
        if raw is None:
            raise BackendRejectedError(f"Azure generation blob missing: {gen_k!r}")
        if not verify_bundle_sha256(raw, ptr.get("bundle_sha256")):
            raise BackendRejectedError(
                f"downloaded Azure bundle for {machine!r} failed SHA-256 verification"
            )
        return raw


__all__ = ["AzureBlobMirrorBackend"]
