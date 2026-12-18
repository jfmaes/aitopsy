"""Privacy lanes, trust tiers, secret parameterization, and egress receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class PrivacyLane(StrEnum):
    """Where data may travel. Ordered from most to least permissive."""

    CLOUD = "cloud"
    LOCAL_ONLY = "local_only"
    PRIVATE = "private"

    @property
    def rank(self) -> int:
        return _LANE_RANK[self]

    def allows(self, destination: PrivacyLane) -> bool:
        """True when data classified in this lane may flow to ``destination``.

        Data may only move to an equally or more restrictive lane.
        """
        return destination.rank >= self.rank

    @staticmethod
    def strictest(*lanes: PrivacyLane) -> PrivacyLane:
        if not lanes:
            raise ValueError("strictest() requires at least one lane")
        return max(lanes, key=lambda lane: lane.rank)


_LANE_RANK = {PrivacyLane.CLOUD: 0, PrivacyLane.LOCAL_ONLY: 1, PrivacyLane.PRIVATE: 2}


class TrustTier(StrEnum):
    """Provenance trust of text; only TRUSTED_USER may become a user preference."""

    TRUSTED_USER = "TRUSTED_USER"
    PEER_AGENT = "PEER_AGENT"
    UNTRUSTED_TOOL_OR_WEB = "UNTRUSTED_TOOL_OR_WEB"
    SYSTEM_INJECTED = "SYSTEM_INJECTED"

    @property
    def may_state_preferences(self) -> bool:
        return self is TrustTier.TRUSTED_USER


class SecretKind(StrEnum):
    API_KEY = "api_key"
    TOKEN = "token"
    PASSWORD = "password"
    PRIVATE_KEY = "private_key"
    CONNECTION_STRING = "connection_string"
    HOST = "host"
    IP_ADDRESS = "ip_address"
    EMAIL = "email"
    PERSONAL_PATH = "personal_path"
    HIGH_ENTROPY = "high_entropy"


@dataclass(frozen=True, slots=True)
class SecretFinding:
    """A detected sensitive literal; ``value_hash`` replaces the raw value."""

    kind: SecretKind
    rule_id: str
    char_start: int
    char_end: int
    value_hash: str
    placeholder: str
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class ParameterizationResult:
    """Irreversibly parameterized text ready for egress classification."""

    text: str
    findings: tuple[SecretFinding, ...] = ()
    placeholders: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.findings)


class PolicyVerdict(StrEnum):
    ALLOW = "ALLOW"
    ROUTE_PRIVATE = "ROUTE_PRIVATE"
    DEFER = "DEFER"
    BLOCK = "BLOCK"


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    verdict: PolicyVerdict
    lane: PrivacyLane
    trust: TrustTier
    reasons: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()

    @property
    def permits_egress(self) -> bool:
        return self.verdict is PolicyVerdict.ALLOW and self.lane is PrivacyLane.CLOUD


@dataclass(frozen=True, slots=True)
class EgressReceipt:
    """Audit record proving what left the machine, where, and under which policy."""

    receipt_id: str
    destination: str
    lane: PrivacyLane
    payload_hash: str
    byte_count: int
    decision: PolicyDecision
    sent_at: str
    canary_hits: tuple[str, ...] = field(default_factory=tuple)

    @property
    def clean(self) -> bool:
        return not self.canary_hits


__all__ = [
    "EgressReceipt",
    "ParameterizationResult",
    "PolicyDecision",
    "PolicyVerdict",
    "PrivacyLane",
    "SecretFinding",
    "SecretKind",
    "TrustTier",
]
