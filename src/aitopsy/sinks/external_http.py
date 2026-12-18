"""Generic authenticated REST/webhook sink (``aitopsy.sink.http.v1``).

Protocol, relative to the configured base URL (``{key}`` = 64-hex delivery key)::

    PUT    {base}/documents/{key}  {"delivery_key", "content_hash", "document"}
                                   -> 2xx {"remote_id"?, "content_hash"?, "status"?}
    GET    {base}/documents/{key}  -> 200 {"remote_id", "content_hash"} | 404
    DELETE {base}/documents/{key}  -> 2xx | 404

``PUT`` must be idempotent per key. Redirects are refused (the bearer token is
never replayed to another origin). A bearer token is read from the environment
variable named by ``[sink.options].token_env`` (never from the config file).
Non-loopback destinations are cloud lane and pass the egress airlock first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aitopsy.config import AitopsyConfig, PrivacyConfig, SinkConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AccessError, ConfigError
from aitopsy.inference.http_guard import require_http_url
from aitopsy.inference.openai_compat import api_key_from_env, http_json, redact_url
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import TaintLabel
from aitopsy.sinks.registry import (
    document_hash,
    gate_document,
    option_str,
    receipt,
    remote_id_for,
    remote_lanes,
    safe_key,
)

PROTOCOL = "aitopsy.sink.http.v1"


class ExternalHttpSink:
    def __init__(
        self,
        base_url: str,
        *,
        sink_id: str = "external_http",
        token_env: str | None = None,
        timeout_s: float = 30.0,
        privacy: PrivacyConfig | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError("external_http sink destination must be an http(s) URL")
        self.base_url = require_http_url(base_url, "external_http sink destination")
        self.sink_id = sink_id
        self.token_env = token_env
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        lanes = remote_lanes(self.base_url, options)
        self.capabilities = SinkCapabilities(upsert=True, retract=True, readback=True, lanes=lanes)

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> ExternalHttpSink:
        if not sink.destination:
            raise ConfigError(f"sink.kind = '{sink.kind}' requires sink.destination (base URL)")
        opts = dict(sink.options)
        return cls(
            sink.destination,
            sink_id=str(opts.get("sink_id") or sink.kind),
            token_env=option_str(opts, "token_env"),
            timeout_s=float(opts.get("timeout_s", 30.0)),
            privacy=config.privacy if config else None,
            options=opts,
        )

    @property
    def is_cloud(self) -> bool:
        return PrivacyLane.CLOUD in self.capabilities.lanes

    def _url(self, delivery_key: str) -> str:
        return f"{self.base_url}/documents/{safe_key(delivery_key)}"

    def _headers(self) -> dict[str, str]:
        headers = {"X-Aitopsy-Protocol": PROTOCOL}
        if self.token_env:
            token = api_key_from_env(self.token_env)
            if token is None:
                raise AccessError(f"set {self.token_env} for sink {self.sink_id}")
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _call(self, method: str, url: str, body: Any = None) -> tuple[int, Any]:
        return http_json(
            method,
            url,
            body=body,
            headers=self._headers(),
            timeout_s=self.timeout_s,
            allow_404=method in ("GET", "DELETE"),
            sink=True,
        )

    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        url = self._url(delivery_key)
        gate_document(url, self.capabilities.lanes, document, self.privacy, label=label)
        chash = document_hash(document)
        envelope = {"delivery_key": delivery_key, "content_hash": chash, "document": document}
        _, data = self._call("PUT", url, envelope)
        data = data if isinstance(data, dict) else {}
        status = ReceiptStatus.COMMITTED
        if str(data.get("status", "")).upper() == ReceiptStatus.ACCEPTED_ASYNC.value:
            status = ReceiptStatus.ACCEPTED_ASYNC
        return receipt(
            self.sink_id,
            delivery_key,
            status,
            str(data.get("remote_id") or remote_id_for(delivery_key)),
            str(data.get("content_hash") or chash),
            endpoint=redact_url(url),
        )

    def retract(self, delivery_key: str) -> SinkReceipt:
        status, _ = self._call("DELETE", self._url(delivery_key))
        return receipt(
            self.sink_id,
            delivery_key,
            ReceiptStatus.RETRACTED,
            remote_id_for(delivery_key),
            absent=status == 404,
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        status, data = self._call("GET", self._url(delivery_key))
        if status == 404 or not isinstance(data, dict):
            return None
        return LookupMatch(
            delivery_key,
            str(data.get("remote_id") or remote_id_for(delivery_key)),
            data.get("content_hash"),
        )

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        missing: list[str] = []
        mismatched: list[str] = []
        for key in delivery_keys:
            match = self.lookup(key)
            if match is None:
                missing.append(key)
            elif not match.content_hash:
                mismatched.append(key)
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(delivery_keys),
            missing=tuple(missing),
            mismatched=tuple(mismatched),
        )


__all__ = ["PROTOCOL", "ExternalHttpSink"]
