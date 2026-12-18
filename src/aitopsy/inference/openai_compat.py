"""OpenAI-compatible chat backend plus the shared stdlib HTTP + egress-gate helpers.

The helpers here (:func:`http_json`, :func:`endpoint_lane`, :func:`egress_gate`,
:func:`parse_json_object`) are reused by every HTTP inference backend, embedder,
and remote knowledge sink so that transport errors map onto one retry taxonomy
and nothing reaches a cloud destination without passing :class:`policy.Airlock`.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.policy import EgressReceipt, PrivacyLane
from aitopsy.errors import AccessError, BackendError, PolicyBlockedError, SinkError
from aitopsy.inference.http_guard import (
    build_opener,
    host_of,
    is_loopback,
    matches_entry,
    normalize_host,
    pooled_request,
    redact_url,
    refuse_redirect,
    try_origin,
)
from aitopsy.policy.airlock import Airlock
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import TaintLabel

USER_AGENT = "aitopsy/0.1"
# Non-HTTP destinations (plugin sinks/embedders) named for receipts and allowlists.
PSEUDO_SCHEMES = ("sink://", "embedder://")


class BackendTransientError(BackendError):
    """Network failure, timeout, 408/425/429 or 5xx: safe to retry later (exit 5)."""

    code = "backend_transient"


class BackendRejectedError(BackendError):
    """The backend answered but refused the request or returned unusable output."""

    code = "backend_rejected"


class SinkTransientError(SinkError):
    code = "sink_transient"


class PullQueueWait(BackendTransientError):
    """The work pack was queued for an out-of-process worker; resume after it submits."""

    code = "pull_queue_wait"


def endpoint_lane(url: str, privacy: PrivacyConfig | None = None) -> PrivacyLane:
    """Loopback is on-machine (``LOCAL_ONLY``); a declared private backend is ``PRIVATE``.

    ``privacy.private_backend`` is matched by parsed origin: a URL entry must cover
    the endpoint's exact ``(scheme, host, port)`` and path prefix, a bare host entry
    must equal the endpoint host. Unparseable endpoints are ``CLOUD`` (fail closed).
    """
    private = ((privacy.private_backend if privacy else None) or "").strip()
    origin = try_origin(url)
    if origin is None:
        return PrivacyLane.CLOUD
    if private:
        if "://" in private:
            if matches_entry(url, private):
                return PrivacyLane.PRIVATE
        elif origin.host == normalize_host(private):
            return PrivacyLane.PRIVATE
    return PrivacyLane.LOCAL_ONLY if is_loopback(origin.host) else PrivacyLane.CLOUD


def egress_gate(
    *,
    destination: str,
    lane: PrivacyLane,
    payload: Any,
    label: TaintLabel | None = None,
    privacy: PrivacyConfig | None = None,
    canaries: tuple[str, ...] = (),
    require_label: bool = False,
) -> EgressReceipt | None:
    """Fail-closed gate before any outbound request.

    Cloud destinations require ``allow_cloud_egress``, an allowlisted origin (when
    an allowlist is configured; matched by parsed origin, never string prefix), a
    permitted taint flow, and a clean residual scan. On-machine destinations only
    enforce the lane lattice. ``require_label`` refuses an unlabeled payload.
    """
    privacy = privacy or PrivacyConfig()
    if label is None and require_label:
        raise PolicyBlockedError(
            "outbound payload has no TaintLabel (provenance required)",
            details={"rule": "airlock.label_required", "destination": redact_url(destination)},
        )
    if lane is not PrivacyLane.CLOUD:
        if label is not None and not label.lane.allows(lane):
            raise PolicyBlockedError(
                f"privacy flow blocked ({label.lane.value} -> {lane.value})",
                details={"rule": "taint.lane_downgrade", "destination": redact_url(destination)},
            )
        return None
    if try_origin(destination) is None and not destination.startswith(PSEUDO_SCHEMES):
        raise PolicyBlockedError(
            "cloud destination is not a plain http(s) URL",
            details={"rule": "airlock.bad_destination", "destination": redact_url(destination)},
        )
    allow = [a for a in privacy.cloud_allowlist if a.strip()]
    if allow and not any(matches_entry(destination, a) for a in allow):
        raise PolicyBlockedError(
            "destination host is not in privacy.cloud_allowlist",
            details={"rule": "airlock.host_not_allowlisted", "host": host_of(destination)},
        )
    airlock = Airlock(
        destination=redact_url(destination),
        destination_lane=PrivacyLane.CLOUD,
        allow_cloud_egress=privacy.allow_cloud_egress,
        canaries=canaries,
        hosts=privacy.parameterize_hosts,
    )
    return airlock.check(payload, label or TaintLabel(PrivacyLane.CLOUD))


def _http_error(status: int, raw: bytes, url: str, allow_404: bool, sink: bool) -> Any:
    raw_snippet = raw[:200].decode("utf-8", errors="replace")
    snippet = sanitize(raw_snippet).text  # remote echoes must not re-leak secrets
    if status == 404 and allow_404:
        return (404, None)
    if 300 <= status < 400:
        raise refuse_redirect(status, url)
    safe = redact_url(url)
    details = {"url": safe, "status": status, "body": snippet}
    transient: type[Exception] = SinkTransientError if sink else BackendTransientError
    rejected: type[Exception] = SinkError if sink else BackendRejectedError
    if status in (408, 425, 429) or status >= 500:
        raise transient(f"HTTP {status} from {safe}", details=details)
    if status in (401, 403):
        raise AccessError(f"HTTP {status}: credentials rejected by {safe}", details=details)
    raise rejected(f"HTTP {status} from {safe}", details=details)


def http_json(
    method: str,
    url: str,
    *,
    body: Any = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    allow_404: bool = False,
    sink: bool = False,
) -> tuple[int, Any]:
    """Send one JSON request; return ``(status, parsed_json_or_None)``.

    Uses keep-alive connections via :func:`pooled_request` when eligible, refuses 3xx
    redirects, and maps transport/HTTP faults onto ``transient`` / ``AccessError`` /
    ``rejected``.
    """
    transient: type[Exception] = SinkTransientError if sink else BackendTransientError
    rejected: type[Exception] = SinkError if sink else BackendRejectedError
    data = raw_body if raw_body is not None else None
    if data is None and body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if data is not None:
        hdrs["Content-Type"] = content_type or "application/json"
    hdrs.update(headers or {})
    safe = redact_url(url)
    try:
        pooled = pooled_request(method, url, body=data, headers=hdrs, timeout_s=timeout_s)
        if pooled is not None:
            status, raw = pooled
            if status >= 300:
                return _http_error(status, raw, url, allow_404, sink)
        else:
            request = urllib.request.Request(url, data=data, method=method.upper(), headers=hdrs)
            with build_opener(url).open(request, timeout=timeout_s) as resp:
                status, raw = int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return _http_error(int(exc.code), exc.read() or b"", url, allow_404, sink)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError,
            ConnectionError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise transient(
            f"cannot reach {safe}: {reason}", details={"url": safe, "error": type(exc).__name__}
        ) from exc
    if not raw.strip():
        return status, None
    try:
        return status, json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise rejected(f"non-JSON response from {safe}", details={"url": safe}) from exc


_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract one JSON object from model output (strips ``<think>`` and fences)."""
    stripped = _THINK_RE.sub("", text).strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0].strip()
    candidates = [stripped]
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise BackendRejectedError(
        "model output is not a JSON object", details={"preview": stripped[:120]}
    )


def schema_object(response_schema: str) -> dict[str, Any] | None:
    """JSON Schema for guided decoding: a registered name (``map.v1``) or inline JSON."""
    from aitopsy.inference.response_schemas import response_schema_for

    return response_schema_for(response_schema)


def _schema_name(response_schema: str) -> str:
    name = "".join(ch if ch.isalnum() else "_" for ch in str(response_schema or ""))[:48]
    return name if name and len(str(response_schema)) <= 48 else "aitopsy_response"


def api_key_from_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


class OpenAICompatBackend:
    """``/v1/chat/completions`` client for vLLM, SGLang, llama.cpp, Ollama, LM Studio, OpenAI."""

    def __init__(
        self,
        endpoint: str,
        model: str | None = None,
        *,
        timeout_s: float = 120.0,
        privacy: PrivacyConfig | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        context_window: int = 32_768,
        canaries: tuple[str, ...] = (),
        backend_id: str | None = None,
        extra_body: dict[str, Any] | None = None,
        escalated_extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        self.api_key_env = api_key_env
        self.context_window = context_window
        self.canaries = canaries
        self.lane = endpoint_lane(self.endpoint, self.privacy)
        self.backend_id = backend_id or f"openai_compat:{host_of(self.endpoint)}"
        self.extra_body = dict(extra_body or {})
        self.escalated_extra_body = dict(escalated_extra_body or {})

    @property
    def url(self) -> str:
        if self.endpoint.endswith("/chat/completions"):
            return self.endpoint
        return f"{self.endpoint}/chat/completions"

    def _headers(self) -> dict[str, str]:
        key = api_key_from_env(self.api_key_env)
        if key is None and self.lane is PrivacyLane.CLOUD:
            raise AccessError(f"set {self.api_key_env} to call {host_of(self.endpoint)}")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def complete(
        self, request: InferenceRequest, *, label: TaintLabel | None = None
    ) -> InferenceResponse:
        messages = [{"role": m["role"], "content": m["content"]} for m in request.messages]
        egress_gate(
            destination=self.url,
            lane=self.lane,
            payload={"messages": messages},
            label=label,
            privacy=self.privacy,
            canaries=self.canaries,
        )
        schema = schema_object(request.response_schema)
        json_object: dict[str, Any] = {"type": "json_object"}
        response_format = json_object
        if schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": _schema_name(request.response_schema), "schema": schema},
            }
        body: dict[str, Any] = {
            "model": self.model or request.model_id,
            "messages": messages,
            "max_tokens": request.max_output_tokens,
            "temperature": 0,
            "response_format": response_format,
        }
        extras = (
            self.escalated_extra_body
            if request.escalated and self.escalated_extra_body
            else self.extra_body
        )
        for k, v in extras.items():
            if k not in ("model", "messages", "stream", "response_format"):
                body[k] = v
        started = time.monotonic()
        try:
            _, data = http_json(
                "POST", self.url, body=body, headers=self._headers(), timeout_s=self.timeout_s
            )
        except BackendRejectedError:
            if response_format is json_object:
                raise
            # A server without json_schema guided decoding rejects the request (4xx):
            # retry once with plain JSON mode rather than failing the unit.
            body["response_format"] = json_object
            _, data = http_json(
                "POST", self.url, body=body, headers=self._headers(), timeout_s=self.timeout_s
            )
        latency = time.monotonic() - started
        try:
            msg = data["choices"][0]["message"]
            raw_content = msg.get("content")
            if str(raw_content or "").strip():
                payload = parse_json_object(str(raw_content))
            elif isinstance(msg.get("reasoning_content"), str):
                rc = msg["reasoning_content"].strip()
                if not (rc.startswith("{") and rc.endswith("}")):
                    raise BackendRejectedError("reasoning_content is not a pure JSON object")
                parsed_rc = json.loads(rc)
                if not isinstance(parsed_rc, dict):
                    raise BackendRejectedError("reasoning_content JSON root must be an object")
                payload = parsed_rc
            else:
                payload = parse_json_object("")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise BackendRejectedError("malformed chat completion response") from exc
        usage = (data or {}).get("usage") or {}
        ptd = usage.get("prompt_tokens_details") or {}
        ctd = usage.get("completion_tokens_details") or {}
        return InferenceResponse(
            cache_key=request.cache_key,
            payload=payload,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=latency,
            cached_tokens=int(ptd.get("cached_tokens") or 0),
            reasoning_tokens=int(ctd.get("reasoning_tokens") or 0),
        )


__all__ = [
    "BackendRejectedError",
    "BackendTransientError",
    "OpenAICompatBackend",
    "PullQueueWait",
    "SinkTransientError",
    "api_key_from_env",
    "build_opener",
    "egress_gate",
    "endpoint_lane",
    "host_of",
    "http_json",
    "is_loopback",
    "parse_json_object",
    "redact_url",
    "schema_object",
]
