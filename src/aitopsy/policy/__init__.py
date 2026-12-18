"""Stage-0 privacy policy: secrets/PII parameterization, taint, trust, and egress airlock."""

from aitopsy.errors import PolicyBlockedError
from aitopsy.policy.airlock import Airlock, sanitize_payload
from aitopsy.policy.injection import (
    EvidenceItem,
    assert_promotable,
    guard_promotion,
    propagate,
    trust_for_author,
)
from aitopsy.policy.pii import PiiKind, residual_findings, sanitize, scrub_pii
from aitopsy.policy.secrets import detect, parameterize, redaction_events
from aitopsy.policy.taint import (
    UNKNOWN_PROJECT,
    TaintLabel,
    assert_flow,
    can_flow,
    join_labels,
    join_lanes,
    lane_of,
)

POLICY_VERSION = "policy.v1"

# Spec-name alias; the frozen error contract names the class ``PolicyBlockedError``.
PolicyBlockError = PolicyBlockedError

__all__ = [
    "POLICY_VERSION",
    "UNKNOWN_PROJECT",
    "Airlock",
    "EvidenceItem",
    "PiiKind",
    "PolicyBlockError",
    "PolicyBlockedError",
    "TaintLabel",
    "assert_flow",
    "assert_promotable",
    "can_flow",
    "detect",
    "guard_promotion",
    "join_labels",
    "join_lanes",
    "lane_of",
    "parameterize",
    "propagate",
    "redaction_events",
    "residual_findings",
    "sanitize",
    "sanitize_payload",
    "scrub_pii",
    "trust_for_author",
]
