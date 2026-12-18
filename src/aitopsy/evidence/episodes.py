"""Deterministic episode boundaries, fixed 50-turn segments, and ``SpanRef`` math.

``SpanRef`` text convention (shared with :mod:`aitopsy.evidence.projection`):
the referenced turns' *sanitized canonical text* joined with ``\\n`` — exactly
what the FTS projection stores and what any LLM saw — so a ref minted here
resolves byte-for-byte from the projection.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from datetime import datetime

from aitopsy.domain.coverage import segment_bounds
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    Episode,
    EpisodeOutcome,
    SpanRef,
    TurnSegment,
)
from aitopsy.errors import UsageError

SEGMENT_TURNS = 50
IDLE_GAP_SECONDS = 30 * 60
INTENT_MAX_CHARS = 160

_NEW_TASK_RE = re.compile(
    r"(?im)^\s*(?:/clear\b|/new\b|new (?:task|topic|question)\b|next task\b|"
    r"(?:ok(?:ay)?|now|next),? (?:let'?s|can you|please) (?:move on|switch|work on|do)\b|"
    r"switching (?:to|gears)\b|unrelated(?: question)?\b|different (?:question|topic|task)\b)"
)
_RESOLVED_RE = re.compile(
    r"(?i)\b(?:thanks?(?: you)?|works now|that (?:fixed|worked|did) it|it works|"
    r"lgtm|perfect|great,? (?:that|it) works|all (?:tests )?(?:pass|green)|solved|resolved)\b"
)
_ABANDONED_RE = re.compile(
    r"(?i)\b(?:never ?mind|forget it|give up|giving up|abandon|stop(?: here)?|"
    r"revert (?:everything|all)|this is (?:going )?nowhere|doesn'?t matter)\b"
)


def segment_conversation(
    conv_id: str, turn_count: int, size: int = SEGMENT_TURNS
) -> list[TurnSegment]:
    """Fixed half-open ``[0,size), [size,2*size), ...`` coverage segments."""
    return [
        TurnSegment(conv_id, idx, start, end)
        for idx, (start, end) in enumerate(segment_bounds(turn_count, size))
    ]


def turn_texts(events: Sequence[CanonicalEvent]) -> dict[int, str]:
    return {e.turn_index: e.text for e in events}


def joined_text(texts_by_turn: Mapping[int, str], turn_start: int, turn_end: int) -> str:
    """Inclusive turn range joined with ``\\n``; missing turns are an error."""
    missing = [t for t in range(turn_start, turn_end + 1) if t not in texts_by_turn]
    if missing:
        raise UsageError(
            f"turns {missing[:5]} missing for span", details={"missing_turns": missing[:20]}
        )
    return "\n".join(texts_by_turn[t] for t in range(turn_start, turn_end + 1))


def make_span_ref(
    conv_id: str,
    texts_by_turn: Mapping[int, str],
    turn_start: int,
    turn_end: int | None = None,
    char_start: int = 0,
    char_end: int | None = None,
) -> SpanRef:
    turn_end = turn_start if turn_end is None else turn_end
    joined = joined_text(texts_by_turn, turn_start, turn_end)
    end = len(joined) if char_end is None else char_end
    return SpanRef.from_text(conv_id, turn_start, turn_end, joined, char_start, end)


def span_for_substring(
    conv_id: str,
    texts_by_turn: Mapping[int, str],
    turn_start: int,
    turn_end: int,
    needle: str,
) -> SpanRef:
    """SpanRef over the first exact occurrence of ``needle`` in the turn range."""
    joined = joined_text(texts_by_turn, turn_start, turn_end)
    pos = joined.find(needle)
    if pos < 0 or not needle:
        raise UsageError("quote not found inside the cited turn range")
    return SpanRef.from_text(conv_id, turn_start, turn_end, joined, pos, pos + len(needle))


def _parse_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _intent(text: str) -> str:
    for line in text.splitlines():
        stripped = " ".join(line.split())
        if stripped:
            return stripped[:INTENT_MAX_CHARS]
    return "(empty)"


def _outcome(events: Sequence[CanonicalEvent]) -> EpisodeOutcome:
    human = [e for e in events if e.author.is_human]
    if not human:
        return EpisodeOutcome.UNKNOWN
    if _ABANDONED_RE.search(human[-1].text):
        return EpisodeOutcome.ABANDONED
    if any(_RESOLVED_RE.search(e.text) for e in human[1:]):
        return EpisodeOutcome.RESOLVED
    if len(human) > 1 and any(e.author is AuthorKind.ASSISTANT for e in events):
        return EpisodeOutcome.PARTIAL
    return EpisodeOutcome.UNKNOWN


def episode_boundaries(
    events: Sequence[CanonicalEvent], *, idle_gap_seconds: int = IDLE_GAP_SECONDS
) -> list[int]:
    """Turn indices that open a new episode (always includes the first turn)."""
    ordered = sorted(events, key=lambda e: e.turn_index)
    if not ordered:
        return []
    starts = [ordered[0].turn_index]
    seen_human = False
    prev_human_resolved = False
    prev_ts: float | None = None
    for event in ordered:
        ts = _parse_ts(event.ts)
        if event.author.is_human:
            gap = ts is not None and prev_ts is not None and ts - prev_ts >= idle_gap_seconds
            explicit = _NEW_TASK_RE.search(event.text) is not None
            boundary = seen_human and (gap or explicit or prev_human_resolved)
            if boundary and event.turn_index != starts[-1]:
                starts.append(event.turn_index)
            prev_human_resolved = _RESOLVED_RE.search(event.text) is not None
            seen_human = True
        if ts is not None:
            prev_ts = ts
    return starts


def split_episodes(
    conv_id: str,
    events: Sequence[CanonicalEvent],
    *,
    idle_gap_seconds: int = IDLE_GAP_SECONDS,
) -> list[Episode]:
    """Deterministically split one conversation's canonical events into episodes."""
    ordered = sorted(events, key=lambda e: e.turn_index)
    if not ordered:
        return []
    texts = turn_texts(ordered)
    starts = episode_boundaries(ordered, idle_gap_seconds=idle_gap_seconds)
    last_turn = ordered[-1].turn_index
    episodes: list[Episode] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] - 1 if idx + 1 < len(starts) else last_turn
        members = [e for e in ordered if start <= e.turn_index <= end]
        opener = next((e for e in members if e.author.is_human), members[0])
        episode_id = hashlib.sha256(f"{conv_id}\x00{start}\x00{end}".encode()).hexdigest()[:24]
        episodes.append(
            Episode(
                episode_id=episode_id,
                conv_id=conv_id,
                turn_start=start,
                turn_end=end,
                intent=_intent(opener.text),
                outcome=_outcome(members),
                span_refs=(make_span_ref(conv_id, texts, opener.turn_index),),
            )
        )
    return episodes


__all__ = [
    "IDLE_GAP_SECONDS",
    "SEGMENT_TURNS",
    "episode_boundaries",
    "joined_text",
    "make_span_ref",
    "segment_conversation",
    "span_for_substring",
    "split_episodes",
    "turn_texts",
]
