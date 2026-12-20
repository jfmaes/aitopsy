"""High-precision deterministic secret detector and irreversible parameterizer.

Only the sensitive literal is replaced; surrounding technical context (commands,
flags, header names, error text, URL schemes, hosts) stays intact so recovered
fixes remain reusable after egress, e.g.::

    curl -H "Authorization: Bearer ${BEARER_TOKEN}" https://api.example.com

Raw values are never stored: each finding keeps a domain-separated SHA-256 of
the value plus its character span in the *input* text.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.domain.policy import ParameterizationResult, SecretFinding
from aitopsy.errors import PolicyBlockedError
from aitopsy.policy.secret_patterns import (
    API_KEY,
    BEARER_TOKEN,
    CREDENTIAL_RULES,
    DB_PASSWORD,
    HOST_RULES,
    INFRA_CORE_RULES,
    INFRA_RULES,
    PASSWORD,
    PRIVATE_HOST,
    PRIVATE_IP,
    PRIVATE_KEY,
    SECRET_RULES,
    USER_HOME,
    Rule,
    needle_haystack,
)
from aitopsy.policy.secret_patterns import _r as _r
from aitopsy.policy.secret_patterns import _secretish as _secretish

_HASH_DOMAIN = b"aitopsy-redaction-v1\x00"
# Scanner bounds: inputs or hit counts beyond these fail closed instead of
# degrading into unbounded CPU/memory use on adversarial text.
MAX_SCAN_CHARS = 16 * 1024 * 1024
MAX_RAW_MATCHES = 200_000


@dataclass(frozen=True, slots=True)
class Match:
    start: int
    end: int
    rule: Rule
    priority: int

    @property
    def length(self) -> int:
        return self.end - self.start


def value_hash(value: str) -> str:
    return hashlib.sha256(_HASH_DOMAIN + value.encode("utf-8")).hexdigest()


class ScanLimitError(PolicyBlockedError):
    """Input or finding count exceeds the scanner bounds (fails closed, exit 6)."""

    code = "scan_limit_exceeded"


def check_scan_bounds(text: str) -> None:
    if len(text) > MAX_SCAN_CHARS:
        raise ScanLimitError(
            "text exceeds the secret scanner input bound",
            details={"rule": "scan.input_too_large", "chars": len(text), "max": MAX_SCAN_CHARS},
        )


def find_matches(
    text: str,
    rules: Sequence[Rule],
    *,
    base_priority: int = 0,
    disabled_rules: Collection[str] = (),
) -> list[Match]:
    """Every raw rule hit (overlaps unresolved) with its priority (bounded).

    A rule whose ``rule_id`` is in ``disabled_rules`` is skipped (the others keep their
    priorities); a rule whose needles ``text`` lacks cannot match and is not run.
    """
    check_scan_bounds(text)
    if not text or not rules:
        return []
    off = disabled_rules if isinstance(disabled_rules, (set, frozenset)) else frozenset(
        disabled_rules)
    found: list[Match] = []
    hay: str | None = None  # case-folded text, built once for the first ``needles_ci`` gate
    for offset, rule in enumerate(rules):
        if off and rule.rule_id in off:
            continue
        if (rule.needles or rule.needles_ci) and not any(n in text for n in rule.needles):
            if not rule.needles_ci:
                continue
            if hay is None:
                hay = needle_haystack(text)
            if not any(n in hay for n in rule.needles_ci):
                continue
        for m in rule.pattern.finditer(text):
            start, end = m.span(rule.group)
            if start < 0 or start == end:
                continue
            if rule.validator is not None and not rule.validator(text[start:end]):
                continue
            found.append(Match(start, end, rule, base_priority + offset))
            if len(found) > MAX_RAW_MATCHES:
                raise ScanLimitError(
                    "too many sensitive-literal candidates in one text",
                    details={"rule": "scan.too_many_findings", "max": MAX_RAW_MATCHES},
                )
    return found


def resolve_overlaps(matches: Iterable[Match]) -> list[Match]:
    """Deterministically keep the highest-priority (then longest) non-overlapping hits.

    Accepted spans are kept as a sorted, disjoint interval list so each candidate is
    checked against at most its two neighbours via bisection: ``O(M log M)`` overall.
    """
    starts: list[int] = []
    accepted: list[Match] = []
    for cand in sorted(matches, key=lambda m: (m.priority, -m.length, m.start)):
        idx = bisect.bisect_left(starts, cand.start)
        if idx > 0 and accepted[idx - 1].end > cand.start:
            continue  # overlaps the interval starting before it
        if idx < len(accepted) and accepted[idx].start < cand.end:
            continue  # overlaps the interval starting at/after it
        starts.insert(idx, cand.start)
        accepted.insert(idx, cand)
    return accepted


def apply_matches(text: str, matches: Iterable[Match]) -> ParameterizationResult:
    """Replace resolved matches in one linear pass; findings keep input-text offsets."""
    chosen = resolve_overlaps(matches)
    findings = tuple(
        SecretFinding(
            kind=m.rule.kind,
            rule_id=m.rule.rule_id,
            char_start=m.start,
            char_end=m.end,
            value_hash=value_hash(text[m.start : m.end]),
            placeholder=m.rule.placeholder,
        )
        for m in chosen
    )
    pieces: list[str] = []
    cursor = 0
    for m in chosen:
        pieces.append(text[cursor : m.start])
        pieces.append(m.rule.placeholder)
        cursor = m.end
    pieces.append(text[cursor:])
    placeholders = tuple(sorted({f.placeholder for f in findings}))
    return ParameterizationResult(
        text="".join(pieces), findings=findings, placeholders=placeholders
    )


def secret_rules(*, hosts: bool = True, secrets: bool = True) -> tuple[Rule, ...]:
    return (CREDENTIAL_RULES if secrets else ()) + (INFRA_RULES if hosts else ())


def detect(
    text: str, *, hosts: bool = True, secrets: bool = True, disabled_rules: Collection[str] = ()
) -> list[SecretFinding]:
    """Non-mutating scan returning resolved findings."""
    rules = secret_rules(hosts=hosts, secrets=secrets)
    matches = find_matches(text, rules, disabled_rules=disabled_rules)
    return list(apply_matches(text, matches).findings)


def parameterize(
    text: str, *, hosts: bool = True, secrets: bool = True, disabled_rules: Collection[str] = ()
) -> ParameterizationResult:
    """Irreversibly replace secrets/infra literals with stable placeholders."""
    rules = secret_rules(hosts=hosts, secrets=secrets)
    return apply_matches(text, find_matches(text, rules, disabled_rules=disabled_rules))


def redaction_events(
    result: ParameterizationResult, *, event_id: str | None, created_at: str
) -> list[dict[str, Any]]:
    """Rows shaped for the ``redaction_events`` table (never carrying raw values)."""
    return [
        {
            "event_id": event_id,
            "rule_id": f.rule_id,
            "secret_kind": str(getattr(f.kind, "value", f.kind)),
            "placeholder": f.placeholder,
            "value_hash": f.value_hash,
            "char_start": f.char_start,
            "char_end": f.char_end,
            "created_at": created_at,
        }
        for f in result.findings
    ]


__all__ = [
    "API_KEY",
    "BEARER_TOKEN",
    "CREDENTIAL_RULES",
    "DB_PASSWORD",
    "HOST_RULES",
    "INFRA_CORE_RULES",
    "INFRA_RULES",
    "MAX_RAW_MATCHES",
    "MAX_SCAN_CHARS",
    "PASSWORD",
    "PRIVATE_HOST",
    "PRIVATE_IP",
    "PRIVATE_KEY",
    "SECRET_RULES",
    "USER_HOME",
    "Match",
    "Rule",
    "ScanLimitError",
    "apply_matches",
    "check_scan_bounds",
    "detect",
    "find_matches",
    "parameterize",
    "redaction_events",
    "resolve_overlaps",
    "secret_rules",
    "value_hash",
]
