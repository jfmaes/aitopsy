"""Stage-0 normalization data types (split out of :mod:`.normalize` for the line budget).

``RawConversation.max_trust`` is set only by the kernel (ingest) for third-party
source plugins: authorship is clamped to that :class:`TrustTier` cap right after
classification and before any canonical event exists.

``NormalizedConversation.lineage`` is set on a *kept* conversation whose leading turns
are proven copies of a better-ranked kept conversation (a fork / branch / resumed
copy); its unique remainder stays in the denominator (see :mod:`.lineage_proof`).
``NormalizedConversation.alias`` records an adapter alias hint and what was (not) proven
about it (see :mod:`.alias_proof`). ``NormalizedBatch.primary`` maps each canonical event
id to the occurrence whose text and metadata it carries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import CanonicalEvent, Episode, Occurrence, TurnSegment
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.authorship import AuthorshipResult
from aitopsy.evidence.lineage import DuplicateDisposition, Edge, PrefixOverlap
from aitopsy.policy.taint import TaintLabel


@dataclass(frozen=True, slots=True)
class RawTurn:
    role: str
    text: str
    locator: str
    transport: Mapping[str, Any] = field(default_factory=dict)
    ts: str | None = None
    native_message_id: str | None = None
    command: str | None = None
    exit_code: int | None = None
    byte_start: int | None = None
    byte_end: int | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)  # adapter record metadata
    kind: str | None = None


@dataclass(frozen=True, slots=True)
class RawConversation:
    conv_id: str
    snapshot_id: str
    store_kind: str
    turns: Sequence[RawTurn]
    project_id: str | None = None
    privacy_lane: PrivacyLane | str | None = None
    provider_session_id: str | None = None
    delegation_id: str | None = None
    cwd: str | None = None
    native_id: str | None = None
    snapshot_rank: int = 0
    store_id: str | None = None
    harness: str | None = None
    model: str | None = None
    links: Sequence[Mapping[str, Any]] = ()  # adapter links whose src is this conversation
    max_trust: str | None = None  # kernel-bound TrustTier cap (third-party plugins only)


@dataclass(frozen=True, slots=True)
class NormalizedConversation:
    conv_id: str
    label: TaintLabel
    source_conv_ids: tuple[str, ...]
    events: tuple[CanonicalEvent, ...]
    episodes: tuple[Episode, ...]
    segments: tuple[TurnSegment, ...]
    redactions: tuple[dict[str, Any], ...] = ()
    duplicate: DuplicateDisposition | None = None
    harness: str | None = None
    model: str | None = None
    lineage: PrefixOverlap | None = None  # copied leading turns of a kept fork
    alias: Mapping[str, Any] | None = None  # adapter alias hint and its proof status


@dataclass(slots=True)
class NormalizedBatch:
    conversations: list[NormalizedConversation] = field(default_factory=list)
    occurrences: list[Occurrence] = field(default_factory=list)
    authorship: dict[str, AuthorshipResult] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    primary: dict[str, str] = field(default_factory=dict)  # event id -> carried occurrence

    def by_id(self) -> dict[str, NormalizedConversation]:
        return {c.conv_id: c for c in self.conversations}


__all__ = ["NormalizedBatch", "NormalizedConversation", "RawConversation", "RawTurn"]
