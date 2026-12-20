"""Deterministic personal-data scrubbing (emails, phones, national IDs, cards, IBANs).

Checksum-bearing identifiers (cards via Luhn, IBANs via mod-97) are validated so
build hashes, epoch timestamps, version strings, and public package names stay
intact. Reserved/documentation email domains and service addresses (``git@``,
``noreply@``) are not personal data and are preserved.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from enum import StrEnum

from aitopsy.domain.policy import ParameterizationResult, SecretKind
from aitopsy.errors import PolicyBlockedError
from aitopsy.policy.secrets import (
    CREDENTIAL_RULES,
    HOST_RULES,
    INFRA_CORE_RULES,
    Rule,
    apply_matches,
    find_matches,
    secret_rules,
)

MAX_SANITIZE_PASSES = 4


class PiiKind(StrEnum):
    """PII categories (the frozen ``SecretKind`` only names ``email``)."""

    EMAIL = SecretKind.EMAIL.value
    PHONE = "phone"
    NATIONAL_ID = "national_id"
    CARD_NUMBER = "card_number"
    IBAN = "iban"


EMAIL = "<EMAIL>"
PHONE = "<PHONE>"
NATIONAL_ID = "<NATIONAL_ID>"
CARD_NUMBER = "<CARD_NUMBER>"
IBAN = "<IBAN>"

_SERVICE_LOCALS = frozenset(
    {"git", "noreply", "no-reply", "donotreply", "mailer-daemon", "postmaster", "security"}
)
_PUBLIC_DOMAIN_SUFFIXES = (
    "example.com",
    "example.org",
    "example.net",
    "example",
    "test",
    "invalid",
    "localhost",
    "users.noreply.github.com",
    "noreply.github.com",
    "anthropic.com",
    "openai.com",
)


def _personal_email(value: str) -> bool:
    local, _, domain = value.rpartition("@")
    domain = domain.lower()
    if local.lower() in _SERVICE_LOCALS:
        return False
    return not any(domain == s or domain.endswith("." + s) for s in _PUBLIC_DOMAIN_SUFFIXES)


def luhn_ok(digits: str) -> bool:
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _card_ok(value: str) -> bool:
    digits = re.sub(r"[ -]", "", value)
    if not 13 <= len(digits) <= 19 or digits[0] not in "23456":
        return False
    has_separators = digits != value
    return (has_separators or len(digits) in (15, 16)) and luhn_ok(digits)


def iban_ok(value: str) -> bool:
    compact = value.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rotated = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rotated)
    return int(numeric) % 97 == 1


def _phone_ok(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 8 <= len(digits) <= 15 and len(set(digits)) > 2


def _ssn_ok(value: str) -> bool:
    area, group, serial = value.split("-")
    bad_area = area in ("000", "666") or area.startswith("9")
    return not bad_area and group != "00" and serial != "0000"


PII_RULES: tuple[Rule, ...] = (
    Rule(
        "email",
        PiiKind.EMAIL,
        re.compile(r"(?<![\w.%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b"),
        EMAIL,
        validator=_personal_email,
        needles=("@",),
    ),
    Rule(
        "iban",
        PiiKind.IBAN,
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
        IBAN,
        validator=iban_ok,
    ),
    Rule(
        "card_number",
        PiiKind.CARD_NUMBER,
        re.compile(r"(?<![\w.\-])\d(?:[ -]?\d){12,18}(?![\w-]|\.\d)"),
        CARD_NUMBER,
        validator=_card_ok,
    ),
    Rule(
        "us_ssn",
        PiiKind.NATIONAL_ID,
        re.compile(r"(?<![\w.\-])\d{3}-\d{2}-\d{4}(?![\w-]|\.\d)"),
        NATIONAL_ID,
        validator=_ssn_ok,
        needles=("-",),
    ),
    Rule(
        "be_national_number",
        PiiKind.NATIONAL_ID,
        re.compile(r"(?<![\w.])\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}(?![\w.])"),
        NATIONAL_ID,
        needles=("-",),
    ),
    Rule(
        "uk_ni_number",
        PiiKind.NATIONAL_ID,
        re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b"),
        NATIONAL_ID,
    ),
    Rule(
        "phone_international",
        PiiKind.PHONE,
        re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .\-]?\(?\d{1,4}\)?){2,5}(?![\w.]\d|\d)"),
        PHONE,
        validator=_phone_ok,
        needles=("+",),
    ),
    Rule(
        "phone_nanp",
        PiiKind.PHONE,
        re.compile(r"(?<![\w.\-+])(?:\(\d{3}\) ?|\d{3}[.\- ])\d{3}[.\- ]\d{4}(?![\w-]|\.\d)"),
        PHONE,
        validator=_phone_ok,
    ),
)


def detect_pii(text: str) -> list:
    return list(apply_matches(text, find_matches(text, PII_RULES)).findings)


def scrub_pii(text: str) -> ParameterizationResult:
    """Replace personal identifiers with typed placeholders."""
    return apply_matches(text, find_matches(text, PII_RULES))


def all_rule_ids() -> tuple[str, ...]:
    """Every ``rule_id`` :func:`sanitize` can apply (what ``disabled_rules`` may name)."""
    rules = CREDENTIAL_RULES + INFRA_CORE_RULES + HOST_RULES + PII_RULES
    return tuple(dict.fromkeys(rule.rule_id for rule in rules))


def _sanitize_once(
    text: str, *, hosts: bool = True, secrets: bool = True, disabled_rules: Collection[str] = ()
) -> ParameterizationResult:
    """Single-pass secrets + PII parameterization (findings use input offsets)."""
    if not hosts and not secrets:
        return ParameterizationResult(text, (), ())
    rules = secret_rules(hosts=hosts, secrets=secrets)
    matches = find_matches(text, rules, disabled_rules=disabled_rules)
    if secrets:
        matches += find_matches(
            text, PII_RULES, base_priority=len(rules), disabled_rules=disabled_rules)
    return apply_matches(text, matches)


def sanitize(
    text: str, *, hosts: bool = True, secrets: bool = True, disabled_rules: Collection[str] = ()
) -> ParameterizationResult:
    """Convergent secrets + PII parameterization (bounded fixed point, fail-closed).

    ``disabled_rules`` names rules (see :func:`all_rule_ids`) left out of every pass.
    """
    off = frozenset(disabled_rules)
    first = _sanitize_once(text, hosts=hosts, secrets=secrets, disabled_rules=off)
    if not first.findings:
        return first
    current = first.text
    all_findings = list(first.findings)
    for _ in range(MAX_SANITIZE_PASSES - 1):
        step = _sanitize_once(current, hosts=hosts, secrets=secrets, disabled_rules=off)
        if not step.findings:
            return ParameterizationResult(
                text=current,
                findings=tuple(all_findings),
                placeholders=tuple(sorted({f.placeholder for f in all_findings})),
            )
        all_findings.extend(step.findings)
        current = step.text
    if _sanitize_once(current, hosts=hosts, secrets=secrets, disabled_rules=off).findings:
        raise PolicyBlockedError(
            "text failed to converge under secret parameterization",
            details={"rule": "sanitize.non_convergent", "passes": MAX_SANITIZE_PASSES},
        )
    return ParameterizationResult(
        text=current,
        findings=tuple(all_findings),
        placeholders=tuple(sorted({f.placeholder for f in all_findings})),
    )


def residual_findings(
    text: str, *, hosts: bool = True, secrets: bool = True, disabled_rules: Collection[str] = ()
) -> list:
    """What a fresh single-pass scan would still parameterize (empty means clean)."""
    once = _sanitize_once(text, hosts=hosts, secrets=secrets, disabled_rules=disabled_rules)
    return list(once.findings)


__all__ = [
    "CARD_NUMBER",
    "EMAIL",
    "IBAN",
    "NATIONAL_ID",
    "PHONE",
    "PII_RULES",
    "PiiKind",
    "all_rule_ids",
    "detect_pii",
    "iban_ok",
    "luhn_ok",
    "residual_findings",
    "sanitize",
    "scrub_pii",
]
