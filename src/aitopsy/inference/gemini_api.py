"""Google Gemini ``generateContent`` backend (stdlib ``urllib``; key from the environment)."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote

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
)
from aitopsy.policy.taint import TaintLabel

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


class GeminiApiBackend:
    def __init__(
        self,
        model: str | None,
        *,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        privacy: PrivacyConfig | None = None,
        context_window: int = 1_000_000,
        canaries: tuple[str, ...] = (),
    ) -> None:
        if not model:
            raise ConfigError("the Gemini backend requires [inference].model")
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        self.context_window = context_window
        self.canaries = canaries
        self.lane = endpoint_lane(self.base_url, self.privacy)
        self.backend_id = f"gemini:{model}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/v1beta/models/{quote(self.model, safe='')}:generateContent"

    def _body(self, request: InferenceRequest) -> dict[str, Any]:
        system = [m["content"] for m in request.messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in request.messages
            if m.get("role") != "system"
        ]
        system.append("Respond with exactly one JSON object and nothing else.")
        return {
            "systemInstruction": {"parts": [{"text": "\n\n".join(system)}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": request.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }

    def complete(
        self, request: InferenceRequest, *, label: TaintLabel | None = None
    ) -> InferenceResponse:
        body = self._body(request)
        egress_gate(
            destination=self.url,
            lane=self.lane,
            payload={"system": body["systemInstruction"], "contents": body["contents"]},
            label=label,
            privacy=self.privacy,
            canaries=self.canaries,
        )
        key = api_key_from_env(*KEY_ENVS)
        if key is None:
            raise AccessError("set GEMINI_API_KEY (or GOOGLE_API_KEY) to use the Gemini backend")
        started = time.monotonic()
        _, data = http_json(
            "POST", self.url, body=body, headers={"x-goog-api-key": key}, timeout_s=self.timeout_s
        )
        latency = time.monotonic() - started
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendRejectedError("malformed Gemini generateContent response") from exc
        usage = (data or {}).get("usageMetadata") or {}
        return InferenceResponse(
            cache_key=request.cache_key,
            payload=parse_json_object(text),
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            latency_s=latency,
        )


__all__ = ["DEFAULT_BASE_URL", "KEY_ENVS", "GeminiApiBackend"]
