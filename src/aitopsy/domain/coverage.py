"""Coverage accounting contracts (frozen denominator, ledger states, leases, audits)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class LedgerState(StrEnum):
    # Non-terminal: unit still owes a disposition.
    PENDING = "PENDING"
    LEASED = "LEASED"
    RETRY_PENDING = "RETRY_PENDING"
    # Terminal: unit is accounted for.
    MAPPED_SIGNAL = "MAPPED_SIGNAL"
    MAPPED_NO_SIGNAL = "MAPPED_NO_SIGNAL"
    EXCLUDED_DUPLICATE_LINEAGE = "EXCLUDED_DUPLICATE_LINEAGE"
    EXCLUDED_DUPLICATE_PREFIX = "EXCLUDED_DUPLICATE_PREFIX"
    EXCLUDED_USER = "EXCLUDED_USER"
    EXCLUDED_PRIVATE_DEFERRED = "EXCLUDED_PRIVATE_DEFERRED"
    EXCLUDED_BUDGET_DEFERRED = "EXCLUDED_BUDGET_DEFERRED"
    EXCLUDED_EMPTY = "EXCLUDED_EMPTY"
    UNPARSEABLE = "UNPARSEABLE"
    QUARANTINED = "QUARANTINED"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_STATES


NON_TERMINAL_STATES: frozenset[LedgerState] = frozenset(
    {LedgerState.PENDING, LedgerState.LEASED, LedgerState.RETRY_PENDING}
)
TERMINAL_STATES: frozenset[LedgerState] = frozenset(set(LedgerState) - NON_TERMINAL_STATES)
EXCLUSION_STATES: frozenset[LedgerState] = frozenset(
    s for s in LedgerState if s.value.startswith("EXCLUDED_")
)

# Re-queue edges out of terminal states are deliberate (false-negative audit
# misses, quarantine release, and budget re-admission via ``--preset deep`` or a
# raised budget); everything else terminal is final.
ALLOWED_TRANSITIONS: dict[LedgerState, frozenset[LedgerState]] = {
    LedgerState.PENDING: frozenset({LedgerState.LEASED} | TERMINAL_STATES),
    LedgerState.LEASED: frozenset(
        {LedgerState.PENDING, LedgerState.RETRY_PENDING} | TERMINAL_STATES
    ),
    LedgerState.RETRY_PENDING: frozenset({LedgerState.LEASED} | TERMINAL_STATES),
    LedgerState.MAPPED_NO_SIGNAL: frozenset({LedgerState.PENDING}),
    LedgerState.QUARANTINED: frozenset({LedgerState.PENDING}),
    LedgerState.EXCLUDED_BUDGET_DEFERRED: frozenset({LedgerState.PENDING}),
}

# Chat roll-up precedence: flagged problems dominate, then signal, then exclusions.
ROLLUP_PRECEDENCE: tuple[LedgerState, ...] = (
    LedgerState.QUARANTINED,
    LedgerState.UNPARSEABLE,
    LedgerState.MAPPED_SIGNAL,
    LedgerState.MAPPED_NO_SIGNAL,
    LedgerState.EXCLUDED_PRIVATE_DEFERRED,
    LedgerState.EXCLUDED_BUDGET_DEFERRED,
    LedgerState.EXCLUDED_USER,
    LedgerState.EXCLUDED_DUPLICATE_LINEAGE,
    LedgerState.EXCLUDED_DUPLICATE_PREFIX,
    LedgerState.EXCLUDED_EMPTY,
)


def can_transition(current: LedgerState, target: LedgerState) -> bool:
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def segment_bounds(turn_count: int, size: int = 50) -> list[tuple[int, int]]:
    """Half-open intervals ``[0,size), [size,2*size), ...`` covering ``turn_count`` turns."""
    if turn_count < 0 or size < 1:
        raise ValueError("turn_count must be >= 0 and size >= 1")
    return [(start, min(start + size, turn_count)) for start in range(0, turn_count, size)]


class KnowledgeVerdict(StrEnum):
    SIGNAL = "SIGNAL"
    NO_SIGNAL = "NO_SIGNAL"


@dataclass(frozen=True, slots=True)
class ChatLedgerRow:
    run_id: str
    conv_id: str
    state: LedgerState
    turn_count: int
    segment_count: int
    lineage_of: str | None = None
    reason: str | None = None
    version: int = 0


@dataclass(frozen=True, slots=True)
class SegmentLedgerRow:
    run_id: str
    conv_id: str
    segment_idx: int
    turn_start: int
    turn_end: int
    state: LedgerState
    pack_id: str | None = None
    knowledge_verdict: KnowledgeVerdict | None = None
    lineage_of: str | None = None
    reason: str | None = None
    version: int = 0


@dataclass(frozen=True, slots=True)
class WorkUnit:
    conv_id: str
    segment_idx: int

    @property
    def unit_id(self) -> str:
        return f"{self.conv_id}/{self.segment_idx}"


class PackState(StrEnum):
    PENDING = "PENDING"
    LEASED = "LEASED"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class WorkPack:
    pack_id: str
    run_id: str
    kind: str
    units: tuple[WorkUnit, ...]
    state: PackState = PackState.PENDING
    attempts: int = 0
    fence: int = 0


@dataclass(frozen=True, slots=True)
class WorkLease:
    pack_id: str
    lease_token: str
    worker: str
    fence: int
    lease_until: float
    units: tuple[WorkUnit, ...]


@dataclass(frozen=True, slots=True)
class FoldTask:
    """One sequential per-project fold pass over candidate tuples."""

    run_id: str
    project_key: str
    candidate_ids: tuple[str, ...]
    from_seq: int = 0


class AuditState(StrEnum):
    SAMPLED = "SAMPLED"
    AUDITED_CLEAN = "AUDITED_CLEAN"
    AUDITED_MISS = "AUDITED_MISS"


@dataclass(frozen=True, slots=True)
class AuditSample:
    audit_id: str
    run_id: str
    conv_id: str
    segment_idx: int
    stratum: str
    state: AuditState = AuditState.SAMPLED


__all__ = [
    "ALLOWED_TRANSITIONS",
    "EXCLUSION_STATES",
    "NON_TERMINAL_STATES",
    "ROLLUP_PRECEDENCE",
    "TERMINAL_STATES",
    "AuditSample",
    "AuditState",
    "ChatLedgerRow",
    "FoldTask",
    "KnowledgeVerdict",
    "LedgerState",
    "PackState",
    "SegmentLedgerRow",
    "WorkLease",
    "WorkPack",
    "WorkUnit",
    "can_transition",
    "segment_bounds",
]
