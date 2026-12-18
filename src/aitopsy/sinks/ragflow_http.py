"""RAGFlow dataset sink over the RAGFlow HTTP API (stdlib ``urllib`` only).

Each delivery key maps to one RAGFlow document named ``aitopsy-<key32>.md``.
Upserts are idempotent: an existing document whose ``meta_fields.content_hash``
matches is left alone; a stale or half-written one (no hash yet) is deleted and
re-uploaded, so a crash between upload and acknowledgement converges to one
document. Parsing is asynchronous in RAGFlow, so new uploads return
``ACCEPTED_ASYNC`` receipts.

Absence is only ever concluded from a *definitive* answer (HTTP 404, an empty
listing, or a RAGFlow "not found" error). Network failures, timeouts and 5xx
raise :class:`SinkTransientError`; any other RAGFlow error raises
:class:`RagflowApiError` -- neither is mistaken for "document absent".

Options: ``dataset_id`` (required), ``api_key_env`` (default ``RAGFLOW_API_KEY``),
``timeout_s``, ``parse`` (default true).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from aitopsy.config import AitopsyConfig, PrivacyConfig, SinkConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AccessError, ConfigError, SinkError
from aitopsy.inference.http_guard import require_http_url
from aitopsy.inference.openai_compat import api_key_from_env, http_json
from aitopsy.paths import AppPaths
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import TaintLabel
from aitopsy.sinks.markdown_vault import render_markdown
from aitopsy.sinks.registry import (
    document_hash,
    gate_document,
    option_str,
    receipt,
    remote_lanes,
    safe_key,
)

_NOT_FOUND = re.compile(r"(?i)\b(?:not\s+found|no\s+such|does\s*n[o']t\s+exist|not\s+exist)")


class RagflowApiError(SinkError):
    """RAGFlow answered with an application error (``code != 0``)."""

    code = "ragflow_api_error"

    @property
    def not_found(self) -> bool:
        return bool(_NOT_FOUND.search(str((self.details or {}).get("message", ""))))


def ragflow_name(delivery_key: str) -> str:
    return f"aitopsy-{safe_key(delivery_key)[:32]}.md"


def _multipart(field: str, filename: str, content: bytes, boundary: str) -> bytes:
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
        f'filename="{filename}"\r\nContent-Type: text/markdown\r\n\r\n'
    ).encode()
    return head + content + f"\r\n--{boundary}--\r\n".encode()


_ABSENT: Any = object()  # sentinel: HTTP 404 from the RAGFlow API


class RagflowHttpSink:
    def __init__(
        self,
        base_url: str,
        dataset_id: str,
        *,
        sink_id: str = "ragflow",
        api_key_env: str = "RAGFLOW_API_KEY",
        timeout_s: float = 60.0,
        parse: bool = True,
        privacy: PrivacyConfig | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError("ragflow sink destination must be an http(s) base URL")
        if not dataset_id:
            raise ConfigError("ragflow sink requires [sink.options].dataset_id")
        self.base_url = require_http_url(base_url, "ragflow sink destination")
        self.dataset_id = dataset_id
        self.sink_id = sink_id
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.parse = parse
        self.privacy = privacy or PrivacyConfig()
        lanes = remote_lanes(self.base_url, options)
        self.capabilities = SinkCapabilities(
            upsert=True,
            retract=True,
            readback=True,
            retrieval=True,
            async_ingest=True,
            lanes=lanes,
        )

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> RagflowHttpSink:
        if not sink.destination:
            raise ConfigError("sink.kind = 'ragflow' requires sink.destination (base URL)")
        opts = dict(sink.options)
        return cls(
            sink.destination,
            str(option_str(opts, "dataset_id") or ""),
            sink_id=str(opts.get("sink_id") or sink.kind),
            api_key_env=str(option_str(opts, "api_key_env", "RAGFLOW_API_KEY")),
            timeout_s=float(opts.get("timeout_s", 60.0)),
            parse=bool(opts.get("parse", True)),
            privacy=config.privacy if config else None,
            options=opts,
        )

    @property
    def _docs_url(self) -> str:
        return f"{self.base_url}/api/v1/datasets/{quote(self.dataset_id, safe='')}/documents"

    def _headers(self) -> dict[str, str]:
        key = api_key_from_env(self.api_key_env)
        if key is None:
            if PrivacyLane.CLOUD in self.capabilities.lanes:
                raise AccessError(f"set {self.api_key_env} for the RAGFlow sink")
            return {}
        return {"Authorization": f"Bearer {key}"}

    def _api(self, method: str, url: str, **kwargs: Any) -> Any:
        status, data = http_json(
            method, url, headers=self._headers(), timeout_s=self.timeout_s, sink=True, **kwargs
        )
        if status == 404:
            return _ABSENT
        if isinstance(data, dict) and data.get("code", 0) != 0:
            message = sanitize(str(data.get("message", ""))[:200]).text
            raise RagflowApiError(
                f"RAGFlow error {data.get('code')}: {message}",
                details={"code": data.get("code"), "message": message},
            )
        return data.get("data") if isinstance(data, dict) else None

    def _find(self, delivery_key: str) -> dict[str, Any] | None:
        """Remote document for ``delivery_key``; ``None`` only on definitive absence."""
        name = ragflow_name(delivery_key)
        url = f"{self._docs_url}?name={quote(name)}&page=1&page_size=30"
        try:
            data = self._api("GET", url, allow_404=True)
        except RagflowApiError as exc:
            if exc.not_found:  # RAGFlow answers code != 0 for "no such document"
                return None
            raise
        if data is _ABSENT:
            return None
        docs = (data or {}).get("docs") if isinstance(data, dict) else data
        for doc in docs or []:
            if isinstance(doc, dict) and doc.get("name") == name:
                return doc
        return None

    def _delete(self, doc_id: str) -> None:
        self._api("DELETE", self._docs_url, body={"ids": [doc_id]})

    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        lanes = self.capabilities.lanes
        gate_document(self._docs_url, lanes, document, self.privacy, label=label)
        chash = document_hash(document)
        existing = self._find(delivery_key)
        if existing is not None:
            meta = existing.get("meta_fields") or {}
            if meta.get("content_hash") == chash:
                return receipt(
                    self.sink_id,
                    delivery_key,
                    ReceiptStatus.COMMITTED,
                    str(existing["id"]),
                    chash,
                    unchanged=True,
                )
            self._delete(str(existing["id"]))
        content = render_markdown(delivery_key, document, chash).encode("utf-8")
        boundary = "aitopsy" + hashlib.sha256(content).hexdigest()[:24]
        uploaded = self._api(
            "POST",
            self._docs_url,
            raw_body=_multipart("file", ragflow_name(delivery_key), content, boundary),
            content_type=f"multipart/form-data; boundary={boundary}",
        )
        docs = uploaded if isinstance(uploaded, list) else [uploaded]
        if not docs or not isinstance(docs[0], dict) or not docs[0].get("id"):
            raise SinkError("RAGFlow upload response did not include a document id")
        doc_id = str(docs[0]["id"])
        meta = {
            "content_hash": chash,
            "delivery_key": delivery_key,
            "artifact_id": str(document.get("artifact_id") or ""),
        }
        self._api("PUT", f"{self._docs_url}/{quote(doc_id, safe='')}", body={"meta_fields": meta})
        status = ReceiptStatus.COMMITTED
        if self.parse:
            chunks_url = self._docs_url.rsplit("/documents", 1)[0] + "/chunks"
            self._api("POST", chunks_url, body={"document_ids": [doc_id]})
            status = ReceiptStatus.ACCEPTED_ASYNC
        return receipt(self.sink_id, delivery_key, status, doc_id, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        existing = self._find(delivery_key)
        if existing is None:
            return receipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED, absent=True)
        self._delete(str(existing["id"]))
        return receipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED, str(existing["id"]))

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        doc = self._find(delivery_key)
        if doc is None:
            return None
        meta = doc.get("meta_fields") or {}
        return LookupMatch(delivery_key, str(doc["id"]), meta.get("content_hash"))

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


__all__ = ["RagflowApiError", "RagflowHttpSink", "ragflow_name"]
