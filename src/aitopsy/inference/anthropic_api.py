"""Anthropic Messages API backend (stdlib ``urllib``; key from the environment only)."""

from __future__ import annotations

import time
from typing import Any

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.errors import AccessError, ConfigError
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    api_key_from_env,
    egress_gate,
    endpoint_lane,
    http_json,
    parse_json_object,
    schema_object,
)
from aitopsy.policy.taint import TaintLabel

DEFAULT_BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"
KEY_ENV = "ANTHROPIC_API_KEY"


class AnthropicApiBackend:
    def __init__(
        self,
        model: str | None,
        *,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        privacy: PrivacyConfig | None = None,
        context_window: int = 200_000,
        canaries: tuple[str, ...] = (),
        api_key_env: str = KEY_ENV,
    ) -> None:
        if not model:
            raise ConfigError("the Anthropic backend requires [inference].model")
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        self.context_window = context_window
        self.canaries = canaries
        self.api_key_env = api_key_env
        self.lane = endpoint_lane(self.base_url, self.privacy)
        self.backend_id = f"anthropic:{model}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/v1/messages"

    def _body(self, request: InferenceRequest) -> dict[str, Any]:
        system = [m["content"] for m in request.messages if m.get("role") == "system"]
        turns = [
            {"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]}
            for m in request.messages
            if m.get("role") != "system"
        ]
        instruction = "Respond with exactly one JSON object and nothing else."
        schema = schema_object(request.response_schema)
        if schema is not None:
            instruction += " It must validate against this JSON schema: " + request.response_schema
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens,
            "temperature": 0,
            "system": "\n\n".join([*system, instruction]),
            "messages": turns or [{"role": "user", "content": instruction}],
        }
        return body

    def complete(
        self, request: InferenceRequest, *, label: TaintLabel | None = None
    ) -> InferenceResponse:
        body = self._body(request)
        egress_gate(
            destination=self.url,
            lane=self.lane,
            payload={"system": body["system"], "messages": body["messages"]},
            label=label,
            privacy=self.privacy,
            canaries=self.canaries,
        )
        key = api_key_from_env(self.api_key_env)
        if key is None:
            raise AccessError(f"set {self.api_key_env} to use the Anthropic backend")
        headers = {"x-api-key": key, "anthropic-version": API_VERSION}
        started = time.monotonic()
        _, data = http_json("POST", self.url, body=body, headers=headers, timeout_s=self.timeout_s)
        latency = time.monotonic() - started
        try:
            text = "".join(
                block.get("text", "") for block in data["content"] if block.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise BackendRejectedError("malformed Anthropic Messages response") from exc
        usage = (data or {}).get("usage") or {}
        return InferenceResponse(
            cache_key=request.cache_key,
            payload=parse_json_object(text),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            latency_s=latency,
        )


__all__ = ["API_VERSION", "DEFAULT_BASE_URL", "KEY_ENV", "AnthropicApiBackend"]
