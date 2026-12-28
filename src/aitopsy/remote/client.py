"""Client sync protocol, ``AitopsyHttpBackend``, and ``aitopsy push`` / ``pull``.

100% Python stdlib. Enforces fail-closed egress authorization:
  - ``lane="private"`` requires loopback OR an exact parsed-origin match against
    ``[sync].private_endpoint`` (never bare-host ``privacy.private_backend``).
  - ``lane="open"`` on non-loopback hosts requires ``privacy.allow_cloud_egress = true``
    (and ``privacy.cloud_allowlist`` when set).
  - HTTP 3xx redirects are unconditionally refused so bearer tokens and bundles
    can never be redirected to an unauthorized origin.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlsplit

from aitopsy.config import AitopsyConfig
from aitopsy.errors import (
    PolicyBlockedError,
    UsageError,
)
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    BackendTransientError,
    is_loopback,
    matches_entry,
    redact_url,
    try_origin,
)
from aitopsy.remote.bundle import (
    pack_machine_dir,
    unpack_machine_bundle,
    validate_generation_id,
    validate_machine_name,
)
from aitopsy.remote.delta import build_delta_bundle, compute_machine_delta_index
from aitopsy.remote.object_store import authorize_object_store, validate_bucket_name
from aitopsy.telemetry import (
    TELEMETRY_MANIFEST_NAME,
    validate_machine_telemetry_dir,
)


class RemoteMirrorBackend(Protocol):
    """Transport-agnostic mirror sync contract (HTTP server, S3, Azure Blob, ...)."""

    def list_machines(self) -> list[dict[str, Any]]: ...

    def upload_generation(
        self, machine: str, generation: str, bundle_bytes: bytes
    ) -> dict[str, Any]: ...

    def withdraw_machine(self, machine: str) -> dict[str, Any]: ...

    def download_generation(self, machine: str, generation: str) -> bytes: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        raise PolicyBlockedError(
            f"sync endpoint attempted HTTP {code} redirect (refused)",
            details={"rule": "sync.redirect_refused", "status": code},
        )


def authorize_sync_endpoint(url: str, *, lane: str, cfg: AitopsyConfig) -> str:
    """Validate and authorize a sync endpoint URL for ``lane`` (fail-closed)."""
    if lane not in ("open", "private"):
        raise UsageError(f"sync lane must be 'open' or 'private', got {lane!r}")
    clean = (url or "").strip().rstrip("/")
    parsed = urlsplit(clean)
    origin = try_origin(clean)
    if (
        origin is None
        or parsed.scheme.lower() not in ("http", "https")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise UsageError(
            "sync endpoint must be an exact http(s) origin URL without credentials, "
            "query, or fragment"
        )

    if is_loopback(origin.host):
        return clean

    if lane == "private":
        priv_ep = (cfg.sync.private_endpoint or "").strip()
        if not priv_ep or "://" not in priv_ep or not matches_entry(clean, priv_ep):
            raise PolicyBlockedError(
                "private lane replication to a non-loopback host requires an exact-origin "
                "[sync].private_endpoint match in config.toml",
                details={
                    "rule": "sync.private_endpoint_required",
                    "lane": "private",
                    "destination": redact_url(clean),
                },
            )
        return clean

    # lane == "open" on non-loopback host
    if not cfg.privacy.allow_cloud_egress:
        raise PolicyBlockedError(
            "pushing/pulling open lane over a non-loopback endpoint requires "
            "privacy.allow_cloud_egress = true",
            details={
                "rule": "sync.cloud_egress_disabled",
                "lane": "open",
                "destination": redact_url(clean),
            },
        )
    allow = [a for a in cfg.privacy.cloud_allowlist if a.strip()]
    if allow and not any(matches_entry(clean, a) for a in allow):
        raise PolicyBlockedError(
            "sync endpoint is not in privacy.cloud_allowlist",
            details={
                "rule": "sync.host_not_allowlisted",
                "lane": "open",
                "destination": redact_url(clean),
            },
        )
    return clean


class AitopsyHttpBackend:
    """Stdlib HTTP client for ``aitopsy server``."""

    def __init__(
        self,
        endpoint: str,
        *,
        lane: str = "open",
        token: str | None = None,
        timeout_s: float = 60.0,
        max_upload_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.lane = lane
        self.token = token
        self.timeout_s = timeout_s
        self.max_upload_bytes = max_upload_bytes
        origin = try_origin(self.endpoint)
        disable_proxy = lane == "private" or (origin is not None and is_loopback(origin.host))
        handlers: list[Any] = [_NoRedirectHandler()]
        if disable_proxy:
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json"}
        if content_type:
            hdrs["Content-Type"] = content_type
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        return hdrs

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
        expect_json: bool = True,
    ) -> Any:
        url = f"{self.endpoint}{path}"
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(content_type=content_type),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read(self.max_upload_bytes + 1)
                if len(raw) > self.max_upload_bytes:
                    raise BackendRejectedError(
                        f"remote response exceeds max_upload_bytes ({self.max_upload_bytes})"
                    )
                if not expect_json:
                    expected_sha = resp.headers.get("X-Aitopsy-Bundle-Sha256")
                    if expected_sha:
                        actual_sha = hashlib.sha256(raw).hexdigest()
                        if actual_sha != expected_sha.strip().lower():
                            raise BackendRejectedError(
                                "downloaded bundle SHA-256 mismatch against server header"
                            )
                    return raw
                try:
                    return json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise BackendRejectedError(f"invalid JSON from server: {exc}") from exc
        except PolicyBlockedError:
            raise
        except urllib.error.HTTPError as exc:
            err_body = b""
            with contextlib.suppress(OSError):
                err_body = exc.read(1024)
            detail = err_body.decode("utf-8", errors="replace").strip()
            if exc.code in (401, 403):
                raise PolicyBlockedError(
                    f"remote server rejected authorization (HTTP {exc.code}): {detail}",
                    details={"status": exc.code, "destination": redact_url(url)},
                ) from exc
            if exc.code in (408, 429, 500, 502, 503, 504):
                raise BackendTransientError(
                    f"remote server transient error (HTTP {exc.code}): {detail}",
                    details={"status": exc.code, "destination": redact_url(url)},
                ) from exc
            raise BackendRejectedError(
                f"remote server rejected request (HTTP {exc.code}): {detail}",
                details={"status": exc.code, "destination": redact_url(url)},
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendTransientError(
                f"cannot reach sync endpoint {redact_url(self.endpoint)}: {exc}",
                details={"destination": redact_url(self.endpoint)},
            ) from exc

    def list_machines(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/v1/machines", expect_json=True)
        if not isinstance(data, dict) or not isinstance(data.get("machines"), list):
            raise BackendRejectedError("malformed /v1/machines response from server")
        return list(data["machines"])

    def upload_generation(
        self, machine: str, generation: str, bundle_bytes: bytes
    ) -> dict[str, Any]:
        validate_machine_name(machine)
        validate_generation_id(generation)
        path = f"/v1/machines/{quote(machine, safe='')}/generations/{quote(generation, safe='')}"
        data = self._request(
            "PUT", path, data=bundle_bytes, content_type="application/gzip", expect_json=True
        )
        if not isinstance(data, dict):
            raise BackendRejectedError("malformed upload response from server")
        return data

    def withdraw_machine(self, machine: str) -> dict[str, Any]:
        validate_machine_name(machine)
        path = f"/v1/machines/{quote(machine, safe='')}"
        data = self._request("DELETE", path, expect_json=True)
        if not isinstance(data, dict):
            raise BackendRejectedError("malformed withdrawal response from server")
        return data

    def download_generation(self, machine: str, generation: str) -> bytes:
        validate_machine_name(machine)
        validate_generation_id(generation)
        path = f"/v1/machines/{quote(machine, safe='')}/generations/{quote(generation, safe='')}"
        raw = self._request("GET", path, expect_json=False)
        if not isinstance(raw, bytes):
            raise BackendRejectedError("malformed bundle download from server")
        return raw

    def plan_delta(
        self,
        machine: str,
        generation: str,
        files: dict[str, str],
        conv_digests: dict[str, str],
    ) -> dict[str, Any] | None:
        """Negotiate missing files/conversations; returns None if server lacks delta support."""
        validate_machine_name(machine)
        validate_generation_id(generation)
        path = f"/v1/machines/{quote(machine, safe='')}/delta/plan"
        payload = json.dumps(
            {"generation": generation, "files": files, "conv_digests": conv_digests},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        try:
            data = self._request(
                "POST", path, data=payload, content_type="application/json", expect_json=True
            )
        except BackendRejectedError as exc:
            if exc.details.get("status") in (404, 405):
                return None  # older server without delta endpoints
            raise
        if not isinstance(data, dict):
            raise BackendRejectedError("malformed delta plan response from server")
        return data

    def commit_delta(
        self, machine: str, base_generation: str, generation: str, delta_bytes: bytes
    ) -> dict[str, Any]:
        validate_machine_name(machine)
        validate_generation_id(base_generation)
        validate_generation_id(generation)
        path = (
            f"/v1/machines/{quote(machine, safe='')}/delta/commit/"
            f"{quote(base_generation, safe='')}/{quote(generation, safe='')}"
        )
        data = self._request(
            "POST", path, data=delta_bytes, content_type="application/gzip", expect_json=True
        )
        if not isinstance(data, dict):
            raise BackendRejectedError("malformed delta commit response from server")
        return data


def _read_local_manifest(machine_dir: Path) -> dict[str, Any] | None:
    mp = machine_dir / TELEMETRY_MANIFEST_NAME
    if not mp.is_file() or mp.is_symlink():
        return None
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_lane_endpoint_and_token(
    cfg: AitopsyConfig,
    *,
    lane: str,
    endpoint_override: str | None = None,
    token_env_override: str | None = None,
) -> tuple[str, str | None]:
    if lane == "private":
        raw_ep = endpoint_override or cfg.sync.private_endpoint
        t_env = token_env_override or cfg.sync.private_token_env
    else:
        raw_ep = endpoint_override or cfg.sync.endpoint
        t_env = token_env_override or cfg.sync.token_env
    if not raw_ep:
        key = "[sync].private_endpoint" if lane == "private" else "[sync].endpoint"
        raise UsageError(f"--endpoint (or {key} in config.toml) is required for lane {lane!r}")
    authorized = authorize_sync_endpoint(raw_ep, lane=lane, cfg=cfg)
    token = os.environ.get(t_env, "").strip() if t_env else None
    if t_env and not token:
        raise UsageError(f"environment variable {t_env!r} is not set or empty")
    return authorized, token


def _build_sync_backend(
    cfg: AitopsyConfig,
    *,
    lane: str,
    backend_kind: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    max_upload: int,
) -> tuple[RemoteMirrorBackend, str]:
    kind = backend_kind or (
        cfg.sync.backend if cfg.sync.backend != "none" else "aitopsy_server"
    )
    if kind == "aitopsy_server":
        auth_ep, resolved_token = _resolve_lane_endpoint_and_token(
            cfg,
            lane=lane,
            endpoint_override=endpoint,
            token_env_override=token_env,
        )
        eff_token = token if token is not None else resolved_token
        return (
            AitopsyHttpBackend(
                auth_ep,
                lane=lane,
                token=eff_token,
                timeout_s=cfg.sync.timeout_s,
                max_upload_bytes=max_upload,
            ),
            auth_ep,
        )

    if kind == "s3":
        from aitopsy.remote.s3_backend import S3MirrorBackend

        bkt = validate_bucket_name(bucket or cfg.sync.bucket)
        raw_ep = (
            endpoint
            or (cfg.sync.private_endpoint if lane == "private" else cfg.sync.endpoint)
        )
        auth_ep = authorize_object_store(
            cfg,
            backend="s3",
            lane=lane,
            endpoint_url=raw_ep,
            destination_label=f"s3://{bkt}",
        )
        return (
            S3MirrorBackend(
                bkt,
                lane=lane,
                prefix=prefix or cfg.sync.prefix,
                endpoint_url=auth_ep,
                region_name=cfg.sync.region,
                timeout_s=cfg.sync.timeout_s,
                max_upload_bytes=max_upload,
                cfg=cfg,
            ),
            auth_ep or f"s3://{bkt}",
        )

    if kind == "azure_blob":
        from aitopsy.remote.azure_backend import AzureBlobMirrorBackend

        bkt = validate_bucket_name(bucket or cfg.sync.bucket)
        raw_ep = (
            endpoint
            or (
                cfg.sync.private_endpoint
                if lane == "private"
                else (cfg.sync.account_url or cfg.sync.endpoint)
            )
        )
        auth_ep = authorize_object_store(
            cfg,
            backend="azure_blob",
            lane=lane,
            endpoint_url=raw_ep,
            destination_label=f"azure_blob://{bkt}",
        )
        return (
            AzureBlobMirrorBackend(
                bkt,
                lane=lane,
                prefix=prefix or cfg.sync.prefix,
                account_url=auth_ep,
                credential_env=token_env or cfg.sync.credential_env,
                max_upload_bytes=max_upload,
                cfg=cfg,
            ),
            auth_ep or f"azure_blob://{bkt}",
        )

    raise UsageError(f"unsupported sync backend: {kind!r}")


def _isolation_modes_open(cfg: AitopsyConfig) -> list[str]:
    """The ``[transcripts]`` isolation modes that are effectively ``open``."""
    tcfg = cfg.transcripts
    isolated = tcfg.isolated
    effective = {
        "isolated": isolated,
        "unknown_workspace": (
            tcfg.unknown_workspace if tcfg.unknown_workspace is not None else isolated
        ),
        "tool_paths": tcfg.tool_paths if tcfg.tool_paths is not None else isolated,
        "unknown_model": tcfg.unknown_model,
    }
    return [name for name, mode in effective.items() if mode == "open"]


def push_lane(
    cfg: AitopsyConfig,
    mirror_root: Path,
    *,
    lane: str = "open",
    backend_kind: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    machine: str | None = None,
    dry_run: bool = False,
    backend: RemoteMirrorBackend | None = None,
    withdraw: bool = False,
    allow_isolated_open: bool = False,
) -> dict[str, Any]:
    """Push one local lane (``open`` or ``private``) to the configured remote backend.

    Withdrawing (and erasing) a remote machine is never implied: it needs ``withdraw``
    together with a ``machine`` that is absent locally. Pushing ``open`` while any
    transcript isolation mode is ``open`` needs ``allow_isolated_open``.
    """
    if lane not in ("open", "private"):
        raise UsageError(f"lane must be 'open' or 'private', got {lane!r}")
    if withdraw and not machine:
        raise UsageError("--withdraw needs --machine: name the one machine to withdraw")
    if lane == "open" and not allow_isolated_open:
        open_modes = _isolation_modes_open(cfg)
        if open_modes:
            raise UsageError(
                "refusing to push the open lane: [transcripts] "
                f"{', '.join(open_modes)} = \"open\" allows these categories into open/. "
                "Set them to \"hidden\" and re-export, "
                "or pass --allow-isolated-open to push anyway",
                details={"open_isolation_modes": open_modes},
            )
    manifest_lane = "open" if lane == "open" else "hidden"
    max_upload = int(cfg.sync.max_upload_mb) * 1024 * 1024
    max_expanded = int(cfg.sync.max_expanded_mb) * 1024 * 1024

    if backend is None:
        backend, auth_ep = _build_sync_backend(
            cfg,
            lane=lane,
            backend_kind=backend_kind,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            bucket=bucket,
            prefix=prefix,
            max_upload=max_upload,
        )
    else:
        auth_ep = endpoint or "(injected)"

    lane_dir = mirror_root.expanduser().resolve() / manifest_lane
    remote_by_machine = {
        str(item["machine"]): item
        for item in backend.list_machines()
        if isinstance(item, dict) and isinstance(item.get("machine"), str)
    }

    local_machines: dict[str, Path] = {}
    if lane_dir.is_dir():
        for entry in sorted(lane_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith(".") or not entry.is_dir() or entry.is_symlink():
                continue
            if machine and entry.name != machine:
                continue
            if _read_local_manifest(entry) is not None:
                local_machines[entry.name] = entry

    if machine:
        validate_machine_name(machine)
        rem = remote_by_machine.get(machine)
        absent_here = machine not in local_machines
        if withdraw and not absent_here:
            raise UsageError(
                f"--withdraw refused: machine {machine!r} still exists locally below "
                f"{manifest_lane}/; remove it locally first or drop --withdraw"
            )
        if (
            absent_here
            and not withdraw
            and rem is not None
            and rem.get("status") in ("active", "withdrawn")
        ):
            raise UsageError(
                f"machine {machine!r} is absent locally but present on the remote; pushing "
                "it would withdraw and erase it there. Pass --withdraw to do that on purpose",
                details={"machine": machine, "remote_status": rem.get("status")},
            )

    results: list[dict[str, Any]] = []
    for mach, mdir in local_machines.items():
        validate_machine_name(mach)
        manifest = _read_local_manifest(mdir)
        assert manifest is not None
        gen = str(manifest.get("generation") or "")
        validate_generation_id(gen)
        ok, reason = validate_machine_telemetry_dir(
            lane_dir,
            mdir,
            expected_lane=manifest_lane,
            machine_name=mach,
            verify_markdown_digest=True,
        )
        if not ok:
            raise UsageError(f"local machine {mach!r} failed verification before push: {reason}")
        rem = remote_by_machine.get(mach)
        if (
            rem is not None
            and rem.get("status") == "active"
            and rem.get("generation") == gen
            and not rem.get("object_missing")
        ):
            results.append({"machine": mach, "generation": gen, "action": "noop"})
            continue
        if dry_run:
            results.append({"machine": mach, "generation": gen, "action": "would_push"})
            continue

        # Attempt content-addressed HTTP delta sync when remote already has a base generation
        if (
            isinstance(backend, AitopsyHttpBackend)
            and rem is not None
            and rem.get("status") == "active"
            and isinstance(rem.get("generation"), str)
            and not rem.get("object_missing")
        ):
            local_idx = compute_machine_delta_index(mdir, expected_lane=manifest_lane)
            plan = backend.plan_delta(mach, gen, local_idx["files"], local_idx["conv_digests"])
            if plan is not None and plan.get("already_committed"):
                results.append({"machine": mach, "generation": gen, "action": "noop"})
                continue
            if (
                plan is not None
                and not plan.get("need_full")
                and isinstance(plan.get("base_generation"), str)
            ):
                base_gen = str(plan["base_generation"])
                delta_bytes, delta_sha = build_delta_bundle(
                    mdir,
                    expected_lane=manifest_lane,
                    base_generation=base_gen,
                    generation=gen,
                    needed_files=list(plan.get("needed_files") or []),
                    delete_files=list(plan.get("delete_files") or []),
                    needed_convs=list(plan.get("needed_convs") or []),
                    delete_convs=list(plan.get("delete_convs") or []),
                    max_expanded_bytes=max_expanded,
                )
                if len(delta_bytes) <= max_upload:
                    try:
                        resp = backend.commit_delta(mach, base_gen, gen, delta_bytes)
                        results.append({
                            "machine": mach,
                            "generation": gen,
                            "action": "noop" if resp.get("noop") else "pushed",
                            "mode": "delta",
                            "bundle_sha256": delta_sha,
                            "bytes": len(delta_bytes),
                            "unchanged_files": int(plan.get("unchanged_files") or 0),
                            "unchanged_convs": int(plan.get("unchanged_convs") or 0),
                            "upserted_files": len(plan.get("needed_files") or []),
                            "upserted_convs": len(plan.get("needed_convs") or []),
                        })
                        continue
                    except BackendRejectedError as exc:
                        if exc.details.get("status") != 409:
                            raise
                        # Concurrent push changed base_generation; fall through to full upload

        bundle_bytes, bundle_sha = pack_machine_dir(
            mdir, expected_lane=manifest_lane, max_expanded_bytes=max_expanded
        )
        if len(bundle_bytes) > max_upload:
            raise UsageError(
                f"packed bundle for {mach!r} ({len(bundle_bytes)} B) exceeds "
                f"sync.max_upload_mb ({cfg.sync.max_upload_mb} MB)"
            )
        resp = backend.upload_generation(mach, gen, bundle_bytes)
        results.append({
            "machine": mach,
            "generation": gen,
            "action": "noop" if resp.get("noop") else "pushed",
            "mode": "full",
            "bundle_sha256": bundle_sha,
            "bytes": len(bundle_bytes),
        })

    # Authenticated withdrawal: only with --withdraw and --machine, when that machine is
    # absent/empty locally, push an explicit withdrawal tombstone (and retry blob erasure if
    # a prior withdrawal left generation objects behind).
    if machine and withdraw:
        rem = remote_by_machine.get(machine)
        if (
            machine not in local_machines
            and rem is not None
            and rem.get("status") in ("active", "withdrawn")
        ):
            if dry_run:
                results.append({"machine": machine, "action": "would_withdraw"})
            else:
                backend.withdraw_machine(machine)
                results.append({"machine": machine, "action": "withdrawn"})

    return {
        "lane": lane,
        "endpoint": redact_url(auth_ep),
        "dry_run": dry_run,
        "machines": results,
    }


def pull_lane(
    cfg: AitopsyConfig,
    cache_root: Path,
    *,
    lane: str = "open",
    backend_kind: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    machine: str | None = None,
    dry_run: bool = False,
    backend: RemoteMirrorBackend | None = None,
) -> dict[str, Any]:
    """Pull committed generations (and withdrawal tombstones) into a local cache."""
    if lane not in ("open", "private"):
        raise UsageError(f"lane must be 'open' or 'private', got {lane!r}")
    manifest_lane = "open" if lane == "open" else "hidden"
    max_upload = int(cfg.sync.max_upload_mb) * 1024 * 1024
    max_expanded = int(cfg.sync.max_expanded_mb) * 1024 * 1024

    if backend is None:
        backend, auth_ep = _build_sync_backend(
            cfg,
            lane=lane,
            backend_kind=backend_kind,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            bucket=bucket,
            prefix=prefix,
            max_upload=max_upload,
        )
    else:
        auth_ep = endpoint or "(injected)"

    lane_dir = cache_root.expanduser().resolve() / manifest_lane
    cache_marker = lane_dir / ".aitopsy-pull-cache"
    if lane_dir.is_dir() and not cache_marker.is_file():
        existing_machines = [
            e
            for e in lane_dir.iterdir()
            if not e.name.startswith(".") and e.is_dir() and not e.is_symlink()
        ]
        if existing_machines:
            raise UsageError(
                f"refusing to pull into {lane_dir}: directory contains existing machine "
                f"exports without a .aitopsy-pull-cache marker (use a dedicated cache --out)"
            )
    if not dry_run:
        lane_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(lane_dir, 0o700)
        if not cache_marker.is_file():
            cache_marker.write_text(
                json.dumps({"lane": lane}, indent=2) + "\n", encoding="utf-8"
            )
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(cache_marker, 0o600)

    results: list[dict[str, Any]] = []
    for item in backend.list_machines():
        if not isinstance(item, dict) or not isinstance(item.get("machine"), str):
            continue
        mach = item["machine"]
        if machine and mach != machine:
            continue
        validate_machine_name(mach)
        target_dir = lane_dir / mach
        status = item.get("status")

        if status == "withdrawn":
            if not dry_run and lane_dir.is_dir():
                for leftover in list(lane_dir.iterdir()):
                    if leftover.name.startswith((f".staging-{mach}-", f".old-{mach}-")):
                        shutil.rmtree(leftover, ignore_errors=True)
            if target_dir.exists() or target_dir.is_symlink():
                if dry_run:
                    results.append({"machine": mach, "action": "would_purge"})
                else:
                    if target_dir.is_symlink():
                        target_dir.unlink()
                    else:
                        shutil.rmtree(target_dir)
                    results.append({"machine": mach, "action": "purged"})
            else:
                results.append({"machine": mach, "action": "withdrawn_absent"})
            continue

        if status != "active":
            continue
        gen = str(item.get("generation") or "")
        validate_generation_id(gen)
        local_manifest = _read_local_manifest(target_dir)
        if local_manifest is not None and local_manifest.get("generation") == gen:
            results.append({"machine": mach, "generation": gen, "action": "noop"})
            continue
        if dry_run:
            results.append({"machine": mach, "generation": gen, "action": "would_pull"})
            continue

        bundle_bytes = backend.download_generation(mach, gen)
        stage_dir = lane_dir / f".staging-{mach}-{uuid.uuid4().hex}"
        backup_dir = lane_dir / f".old-{mach}-{uuid.uuid4().hex}"
        try:
            stage_dir.mkdir(parents=True, exist_ok=False)
            unpack_machine_bundle(
                bundle_bytes,
                stage_dir,
                expected_lane=manifest_lane,
                max_upload_bytes=max_upload,
                max_expanded_bytes=max_expanded,
            )
            staged_manifest = _read_local_manifest(stage_dir)
            if staged_manifest is None or staged_manifest.get("generation") != gen:
                raise BackendRejectedError(
                    f"pulled bundle for {mach!r} has generation mismatch against server listing"
                )
            ok, reason = validate_machine_telemetry_dir(
                lane_dir,
                stage_dir,
                expected_lane=manifest_lane,
                machine_name=mach,
                verify_markdown_digest=True,
            )
            if not ok:
                raise BackendRejectedError(
                    f"pulled bundle for {mach!r} failed local verification: {reason}"
                )
            if target_dir.exists():
                os.replace(target_dir, backup_dir)
            os.replace(stage_dir, target_dir)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            results.append({
                "machine": mach,
                "generation": gen,
                "action": "pulled",
                "bytes": len(bundle_bytes),
            })
        except Exception:
            if not target_dir.exists() and backup_dir.exists():
                with contextlib.suppress(OSError):
                    os.replace(backup_dir, target_dir)
            raise
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "lane": lane,
        "endpoint": redact_url(auth_ep),
        "cache_dir": str(lane_dir),
        "dry_run": dry_run,
        "machines": results,
    }


def run_push(args: Any, ctx: Any) -> dict[str, Any]:
    """CLI handler for ``aitopsy push``."""
    return push_lane(
        ctx.config,
        Path(args.root),
        lane=getattr(args, "lane", "open"),
        backend_kind=getattr(args, "backend", None),
        endpoint=getattr(args, "endpoint", None),
        token_env=getattr(args, "token_env", None),
        bucket=getattr(args, "bucket", None),
        prefix=getattr(args, "prefix", None),
        machine=getattr(args, "machine", None),
        dry_run=bool(getattr(args, "dry_run", False)),
        withdraw=bool(getattr(args, "withdraw", False)),
        allow_isolated_open=bool(getattr(args, "allow_isolated_open", False)),
    )


def run_pull(args: Any, ctx: Any) -> dict[str, Any]:
    """CLI handler for ``aitopsy pull``."""
    return pull_lane(
        ctx.config,
        Path(args.out),
        lane=getattr(args, "lane", "open"),
        backend_kind=getattr(args, "backend", None),
        endpoint=getattr(args, "endpoint", None),
        token_env=getattr(args, "token_env", None),
        bucket=getattr(args, "bucket", None),
        prefix=getattr(args, "prefix", None),
        machine=getattr(args, "machine", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )


__all__ = [
    "AitopsyHttpBackend",
    "RemoteMirrorBackend",
    "authorize_sync_endpoint",
    "pull_lane",
    "push_lane",
    "run_pull",
    "run_push",
]
