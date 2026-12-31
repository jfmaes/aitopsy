"""Evidence identity: occurrences, canonical events, segments, spans, and episodes."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from aitopsy.errors import UsageError

TOOL_STATUS_KEY = "tool_status"
NON_SUCCESS = frozenset({"failed", "cancelled", "timeout"})


def is_non_success(status: Mapping[str, Any]) -> bool:
    """An explicit failure: ``is_error``, a non-zero exit or a failed/stopped category."""
    code = status.get("exit_code")
    return (status.get("is_error") is True
            or (isinstance(code, int) and not isinstance(code, bool) and code != 0)
            or status.get(TOOL_STATUS_KEY) in NON_SUCCESS)


def timestamp_key(value: str | None) -> str | None:
    """Sortable ISO instant in UTC, leaving the original evidence string intact.

    An unzoned source keeps its wall time. Fixed precision prevents the final
    'Z' in a whole second from sorting after a fraction of that same second.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        when = datetime.fromisoformat(value.strip())
        if when.tzinfo is not None:
            when = when.astimezone(UTC).replace(tzinfo=None)
        return when.isoformat(timespec="microseconds")
    except (ValueError, OverflowError):
        return None


class AuthorKind(StrEnum):
    """Transport-first authorship (decided from envelopes before text parsing)."""

    HUMAN_TYPED = "human_typed"
    HUMAN_PASTED = "human_pasted"
    HARNESS_INJECTED = "harness_injected"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    PEER_AGENT = "peer_agent"
    SYSTEM = "system"

    @property
    def is_human(self) -> bool:
        return self in (AuthorKind.HUMAN_TYPED, AuthorKind.HUMAN_PASTED)


class MessageKind(StrEnum):
    TEXT = "text"
    THINKING = "thinking"
    CODE = "code"
    COMMAND = "command"
    DIFF = "diff"
    ERROR = "error"
    TOOL_IO = "tool_io"
    ATTACHMENT = "attachment"
    META = "meta"


@dataclass(frozen=True, slots=True)
class ContentBlock:
    kind: MessageKind
    text: str
    language: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One exact observation of a message inside a snapshot."""

    occurrence_id: str
    snapshot_id: str
    conv_id: str
    locator: str
    object_hash: str
    byte_start: int | None = None
    byte_end: int | None = None


@dataclass(frozen=True, slots=True)
class CanonicalEvent:
    """Logical message revision merging duplicate wrapper occurrences."""

    event_id: str
    conv_id: str
    turn_index: int
    author: AuthorKind
    kind: MessageKind
    blocks: tuple[ContentBlock, ...]
    ts: str | None = None
    occurrence_ids: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass(frozen=True, slots=True)
class TurnSegment:
    """Half-open turn interval ``[turn_start, turn_end)`` used as a coverage unit."""

    conv_id: str
    segment_idx: int
    turn_start: int
    turn_end: int

    def __post_init__(self) -> None:
        if self.segment_idx < 0 or not 0 <= self.turn_start < self.turn_end:
            raise ValueError(f"invalid segment bounds [{self.turn_start}, {self.turn_end})")

    @property
    def unit_id(self) -> str:
        return f"{self.conv_id}/{self.segment_idx}"


_SPAN_RE = re.compile(
    r"^(?P<conv>.+):(?P<ts>\d+)-(?P<te>\d+)#(?P<cs>\d+)-(?P<ce>\d+)@(?P<h>[0-9a-f]{8})$"
)


def hash8(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()[:8]


@dataclass(frozen=True, slots=True)
class SpanRef:
    """Immutable pointer ``conv_id:turn_start-turn_end#char_start-char_end@hash8``.

    Turn indices are inclusive (``5-5`` is a single turn). The character range is
    half-open over the turns' text joined with ``\\n``. ``hash8`` is the first eight
    hex digits of the SHA-256 of the referenced UTF-8 text.
    """

    conv_id: str
    turn_start: int
    turn_end: int
    char_start: int
    char_end: int
    digest: str

    def __post_init__(self) -> None:
        if not self.conv_id or any(ch in self.conv_id for ch in "#@\n"):
            raise UsageError(f"invalid SpanRef conversation id: {self.conv_id!r}")
        if not 0 <= self.turn_start <= self.turn_end:
            raise UsageError("SpanRef turn range must satisfy 0 <= turn_start <= turn_end")
        if not 0 <= self.char_start <= self.char_end:
            raise UsageError("SpanRef char range must satisfy 0 <= char_start <= char_end")
        if not re.fullmatch(r"[0-9a-f]{8}", self.digest):
            raise UsageError("SpanRef digest must be 8 lowercase hex characters")

    @classmethod
    def parse(cls, value: str) -> SpanRef:
        match = _SPAN_RE.match(value.strip())
        if match is None:
            raise UsageError(
                f"malformed SpanRef {value!r}; expected conv_id:t0-t1#c0-c1@hash8",
                details={"span_ref": value},
            )
        return cls(
            conv_id=match["conv"],
            turn_start=int(match["ts"]),
            turn_end=int(match["te"]),
            char_start=int(match["cs"]),
            char_end=int(match["ce"]),
            digest=match["h"],
        )

    def format(self) -> str:
        return (
            f"{self.conv_id}:{self.turn_start}-{self.turn_end}"
            f"#{self.char_start}-{self.char_end}@{self.digest}"
        )

    __str__ = format

    @classmethod
    def from_text(
        cls,
        conv_id: str,
        turn_start: int,
        turn_end: int,
        joined: str,
        char_start: int,
        char_end: int,
    ) -> SpanRef:
        """Build a SpanRef over ``joined[char_start:char_end]``."""
        if char_end > len(joined):
            raise UsageError("SpanRef char_end exceeds the joined turn text length")
        excerpt = joined[char_start:char_end]
        return cls(conv_id, turn_start, turn_end, char_start, char_end, hash8(excerpt))

    def verify(self, joined: str) -> bool:
        """True when the joined turn text still hashes to this ref's digest."""
        if self.char_end > len(joined):
            return False
        return hash8(joined[self.char_start : self.char_end]) == self.digest


class EpisodeOutcome(StrEnum):
    RESOLVED = "resolved"
    PARTIAL = "partial"
    ABANDONED = "abandoned"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Episode:
    """Goal-bounded interaction span (intent -> resolution | abandonment)."""

    episode_id: str
    conv_id: str
    turn_start: int
    turn_end: int
    intent: str
    outcome: EpisodeOutcome = EpisodeOutcome.UNKNOWN
    task_class: str | None = None
    span_refs: tuple[SpanRef, ...] = ()


__all__ = [
    "NON_SUCCESS",
    "TOOL_STATUS_KEY",
    "AuthorKind",
    "CanonicalEvent",
    "ContentBlock",
    "Episode",
    "EpisodeOutcome",
    "MessageKind",
    "Occurrence",
    "SpanRef",
    "TurnSegment",
    "hash8",
    "is_non_success",
    "timestamp_key",
]
