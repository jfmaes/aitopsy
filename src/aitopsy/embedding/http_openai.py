"""``/v1/embeddings`` client for OpenAI-compatible servers (llama-server, vLLM, Ollama, OpenAI).

Fail-closed provenance: :meth:`OpenAIHttpEmbedder.embed` refuses to run without a
:class:`TaintLabel`, and every batch passes :func:`egress_gate` against the
embedder's *own* URL and lane before any text leaves the process.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from aitopsy.config import PrivacyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AccessError, PolicyBlockedError
from aitopsy.inference.http_guard import require_http_url
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    api_key_from_env,
    egress_gate,
    endpoint_lane,
    host_of,
    http_json,
    redact_url,
)
from aitopsy.policy.taint import TaintLabel


class OpenAIHttpEmbedder:
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        dimensions: int = 0,
        privacy: PrivacyConfig | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60.0,
        batch_size: int = 64,
        canaries: tuple[str, ...] = (),
    ) -> None:
        self.endpoint = require_http_url(endpoint, "embedding_endpoint")
        self.model = model
        self.dimensions = dimensions
        self.privacy = privacy or PrivacyConfig()
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.batch_size = max(1, batch_size)
        self.canaries = canaries
        self.lane: PrivacyLane = endpoint_lane(self.endpoint, self.privacy)
        self.embedder_id = f"openai_http:{host_of(self.endpoint)}:{model}"

    @property
    def url(self) -> str:
        if self.endpoint.endswith("/embeddings"):
            return self.endpoint
        return f"{self.endpoint}/embeddings"

    def fingerprint(self) -> str:
        # Endpoint host is excluded: the same model must partition identically anywhere.
        material = f"openai_http|{self.model}|{self.dimensions}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _headers(self) -> dict[str, str]:
        key = api_key_from_env(self.api_key_env)
        if key is None and self.lane is PrivacyLane.CLOUD:
            raise AccessError(f"set {self.api_key_env} to call {host_of(self.endpoint)}")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _embed_batch(self, batch: list[str], label: TaintLabel) -> list[list[float]]:
        egress_gate(
            destination=self.url,
            lane=self.lane,
            payload={"input": batch},
            label=label,
            privacy=self.privacy,
            canaries=self.canaries,
            require_label=True,
        )
        body = {"model": self.model, "input": batch}
        _, data = http_json(
            "POST", self.url, body=body, headers=self._headers(), timeout_s=self.timeout_s
        )
        try:
            rows = sorted(data["data"], key=lambda r: int(r.get("index", 0)))
            vectors = [[float(x) for x in row["embedding"]] for row in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendRejectedError("malformed /embeddings response") from exc
        if len(vectors) != len(batch):
            raise BackendRejectedError("embedding count does not match input count")
        return vectors

    def embed(self, texts: Sequence[str], *, label: TaintLabel | None = None) -> list[list[float]]:
        if not isinstance(label, TaintLabel):
            raise PolicyBlockedError(
                "remote embedding requires a TaintLabel (provenance) for every call",
                details={"rule": "embedder.label_required", "destination": redact_url(self.url)},
            )
        out: list[list[float]] = []
        items = list(texts)
        for start in range(0, len(items), self.batch_size):
            out.extend(self._embed_batch(items[start : start + self.batch_size], label))
        if out:
            width = len(out[0])
            if self.dimensions and width != self.dimensions:
                raise BackendRejectedError(
                    f"embedding width {width} != configured dimensions {self.dimensions}"
                )
            self.dimensions = width
        return out


__all__ = ["OpenAIHttpEmbedder"]
