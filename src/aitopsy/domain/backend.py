"""Pluggable backend ABIs: inference, embeddings, reranking, and BYO-RAG sinks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from aitopsy.domain.policy import PrivacyLane

ENTRY_POINT_GROUPS: dict[str, str] = {
    "sources": "aitopsy.sources.v1",
    "inference": "aitopsy.inference.v1",
    "embedders": "aitopsy.embedders.v1",
    "rerankers": "aitopsy.rerankers.v1",
    "sinks": "aitopsy.sinks.v1",
}


class CapabilityTier(StrEnum):
    A = "A"
    B = "B"
    C = "C"


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """A pure-function call: identical inputs must yield a cacheable response."""

    input_hash: str
    prompt_version: str
    model_id: str
    messages: tuple[dict[str, str], ...]
    response_schema: str
    max_output_tokens: int = 4096
    long_context: bool = False
    escalated: bool = False

    @property
    def cache_key(self) -> str:
        return f"{self.input_hash}:{self.prompt_version}:{self.model_id}"


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    cache_key: str
    payload: dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached_tokens: int = 0
    reasoning_tokens: int = 0


@runtime_checkable
class InferenceBackend(Protocol):
    backend_id: str
    lane: PrivacyLane
    context_window: int

    def complete(self, request: InferenceRequest) -> InferenceResponse: ...


@runtime_checkable
class EmbedderBackend(Protocol):
    embedder_id: str
    lane: PrivacyLane
    dimensions: int

    def fingerprint(self) -> str: ...

    def embed(self, texts: Sequence[str], *, label: Any | None = None) -> list[list[float]]:
        """Embed ``texts``; ``label`` is an optional egress/audit tag (lane, bucket, run)."""
        ...


@runtime_checkable
class Reranker(Protocol):
    reranker_id: str
    lane: PrivacyLane

    def rerank(
        self, query: str, documents: Sequence[str], top_k: int
    ) -> list[tuple[int, float]]: ...


@dataclass(frozen=True, slots=True)
class SinkCapabilities:
    upsert: bool = True
    retract: bool = True
    readback: bool = False
    retrieval: bool = False
    async_ingest: bool = False
    max_doc_bytes: int = 1_000_000
    lanes: tuple[PrivacyLane, ...] = (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE)


@dataclass(frozen=True, slots=True)
class LookupMatch:
    delivery_key: str
    remote_id: str
    content_hash: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    remote_id: str
    score: float
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


class ReceiptStatus(StrEnum):
    COMMITTED = "COMMITTED"
    ACCEPTED_ASYNC = "ACCEPTED_ASYNC"
    RETRACTED = "RETRACTED"
    REJECTED = "REJECTED"


@dataclass(frozen=True, slots=True)
class SinkReceipt:
    sink_id: str
    delivery_key: str
    status: ReceiptStatus
    remote_id: str | None = None
    content_hash: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VerifyResult:
    sink_id: str
    ok: bool
    checked: int
    missing: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()


@runtime_checkable
class KnowledgeSink(Protocol):
    """ABI v1 for ``aitopsy.sinks.v1``; every write is keyed by an idempotent delivery key."""

    sink_id: str
    capabilities: SinkCapabilities

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt: ...

    def retract(self, delivery_key: str) -> SinkReceipt: ...

    def lookup(self, delivery_key: str) -> LookupMatch | None: ...

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult: ...


__all__ = [
    "ENTRY_POINT_GROUPS",
    "CapabilityTier",
    "EmbedderBackend",
    "InferenceBackend",
    "InferenceRequest",
    "InferenceResponse",
    "KnowledgeSink",
    "LookupMatch",
    "ReceiptStatus",
    "Reranker",
    "RetrievalResult",
    "SinkCapabilities",
    "SinkReceipt",
    "VerifyResult",
]
