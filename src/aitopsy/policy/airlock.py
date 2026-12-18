"""Outbound egress gate: nothing leaves without a clean scan and an ``EgressReceipt``.

Every string anywhere in an outbound payload (prompt text, titles, metadata,
tool arguments, paths, mapping *keys*, and the text form of numbers/booleans,
nested dataclasses and sets included) is rescanned for secrets and PII,
checked against configured canaries, and the payload's taint label is checked
against the destination lane and project compartment. Any residual finding,
canary hit, lane/compartment violation, or scanner fault raises
:class:`PolicyBlockedError` (exit 6) — the gate fails closed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from aitopsy.domain.policy import (
    EgressReceipt,
    PolicyDecision,
    PolicyVerdict,
    PrivacyLane,
    TrustTier,
)
from aitopsy.errors import PolicyBlockedError
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.secrets import MAX_SCAN_CHARS
from aitopsy.policy.taint import TaintLabel, flow_violation

MAX_SCAN_DEPTH = 32
MAX_SCAN_LEAVES = 200_000
MAX_SCAN_TOTAL_CHARS = MAX_SCAN_CHARS


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scalar_text(value: Any) -> str | None:
    """Uniform text coercion: str/bytes/numbers are scanned; ``None`` is not text."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value) if isinstance(value, float) else str(value)
    return None


def _children(payload: Any) -> list[tuple[str | None, Any]] | None:
    """``(key_text, value)`` pairs for containers (``None`` key for sequence items)."""
    if dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        payload = {f.name: getattr(payload, f.name) for f in dataclasses.fields(payload)}
    if isinstance(payload, Mapping):
        return [(_scalar_text(k) or str(k), v) for k, v in payload.items()]
    if isinstance(payload, set | frozenset):
        return [(None, v) for v in sorted(payload, key=repr)]
    if isinstance(payload, list | tuple):
        return [(None, v) for v in payload]
    return None


def iter_strings(payload: Any, path: str = "$", depth: int = 0) -> Iterator[tuple[str, str]]:
    """Yield ``(json_path, text)`` for every key, string, number, and nested value.

    Paths use positional indices (``$[0]``, ``$[0].<key>``) so a sensitive mapping key
    never leaks into an error's diagnostic path. Bounded by depth, leaf count, and
    total characters; exceeding any bound fails closed.
    """
    budget = {"leaves": 0, "chars": 0}
    yield from _walk(payload, path, depth, budget)


def _emit(path: str, text: str, budget: dict[str, int]) -> tuple[str, str]:
    budget["leaves"] += 1
    budget["chars"] += len(text)
    if budget["leaves"] > MAX_SCAN_LEAVES or budget["chars"] > MAX_SCAN_TOTAL_CHARS:
        raise PolicyBlockedError(
            "payload exceeds egress scanner bounds",
            details={"rule": "airlock.scan_bounds", "max_leaves": MAX_SCAN_LEAVES},
        )
    return path, text


def _walk(payload: Any, path: str, depth: int, budget: dict[str, int]) -> Iterator[tuple[str, str]]:
    if depth > MAX_SCAN_DEPTH:
        raise PolicyBlockedError("payload nesting exceeds scanner depth", details={"path": path})
    text = _scalar_text(payload)
    if text is not None:
        yield _emit(path, text, budget)
        return
    if payload is None:
        return
    children = _children(payload)
    if children is None:
        yield _emit(path, str(payload), budget)
        return
    for idx, (key, value) in enumerate(children):
        child = f"{path}[{idx}]"
        if key is not None:
            yield _emit(f"{child}.<key>", key, budget)
        yield from _walk(value, child, depth + 1, budget)


def sanitize_payload(
    payload: Any, *, hosts: bool = True, secrets: bool = True, depth: int = 0
) -> Any:
    """Return a deep copy with every string, key, and sensitive scalar parameterized.

    Numbers stay numbers unless their text form holds a sensitive literal (e.g. a
    card number stored as an int), in which case the sanitized string replaces them.
    """
    if depth > MAX_SCAN_DEPTH:
        raise PolicyBlockedError("payload nesting exceeds scanner depth")
    if payload is None or isinstance(payload, bool):
        return payload
    if isinstance(payload, int | float):
        text = _scalar_text(payload) or ""
        cleaned = sanitize(text, hosts=hosts, secrets=secrets)
        return cleaned.text if cleaned.findings else payload
    text = _scalar_text(payload)
    if text is not None:
        return sanitize(text, hosts=hosts, secrets=secrets).text
    if dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        payload = {f.name: getattr(payload, f.name) for f in dataclasses.fields(payload)}
    if isinstance(payload, Mapping):
        return {
            sanitize(_scalar_text(k) or str(k), hosts=hosts, secrets=secrets).text:
            sanitize_payload(v, hosts=hosts, secrets=secrets, depth=depth + 1)
            for k, v in payload.items()
        }
    if isinstance(payload, set | frozenset):
        payload = sorted(payload, key=repr)
    if isinstance(payload, list | tuple):
        return [
            sanitize_payload(v, hosts=hosts, secrets=secrets, depth=depth + 1) for v in payload
        ]
    return sanitize(str(payload), hosts=hosts, secrets=secrets).text


def canonical_payload(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8")


@dataclass(slots=True)
class Airlock:
    """Gate bound to one destination (remote LLM, embedder, or RAG sink)."""

    destination: str
    destination_lane: PrivacyLane
    destination_project: str | None = None
    allow_cloud_egress: bool = False
    canaries: tuple[str, ...] = ()
    hosts: bool = True
    secrets: bool = True
    clock: Callable[[], str] = _utc_now
    receipts: list[EgressReceipt] = field(default_factory=list)

    def _effective_policy(self) -> tuple[bool, bool]:
        if self.destination_lane is PrivacyLane.PRIVATE:
            return self.hosts, self.secrets
        if self.destination_lane is PrivacyLane.LOCAL_ONLY:
            return self.hosts, True
        return True, True

    def _block(self, message: str, rule: str, **details: Any) -> PolicyBlockedError:
        return PolicyBlockedError(
            message, details={"rule": rule, "destination": self.destination, **details}
        )

    def check(
        self,
        payload: Any,
        label: TaintLabel,
        *,
        trust: TrustTier = TrustTier.UNTRUSTED_TOOL_OR_WEB,
    ) -> EgressReceipt:
        """Scan ``payload`` as-is; return a receipt or raise ``PolicyBlockedError``."""
        if self.destination_lane is PrivacyLane.CLOUD and not self.allow_cloud_egress:
            raise self._block("cloud egress is disabled by policy", "airlock.cloud_disabled")
        rule = flow_violation(
            label,
            destination_lane=self.destination_lane,
            destination_project=self.destination_project,
        )
        if rule is not None:
            raise self._block(f"taint flow refused ({rule})", rule, lane=label.lane.value)
        try:
            leaves = list(iter_strings(payload))
            residual = self._scan(leaves)
            body = canonical_payload(payload)
        except PolicyBlockedError:
            raise
        except Exception as exc:  # scanner faults must fail closed
            raise self._block(
                f"egress scanner failed: {type(exc).__name__}", "airlock.scanner_error"
            ) from exc
        canary_hits = tuple(c for c in self.canaries if c and any(c in t for _, t in leaves))
        if canary_hits:
            raise self._block(
                "private canary present in outbound payload",
                "airlock.canary",
                canary_count=len(canary_hits),
            )
        if residual:
            raise self._block(
                "unparameterized sensitive literal in outbound payload",
                "airlock.residual_secret",
                findings=residual,
            )
        payload_hash = hashlib.sha256(body).hexdigest()
        decision = PolicyDecision(
            PolicyVerdict.ALLOW,
            self.destination_lane,
            trust,
            ("scanned clean",),
            ("airlock.v1",),
        )
        receipt = EgressReceipt(
            receipt_id=hashlib.sha256(
                f"{self.destination}\x00{payload_hash}\x00{len(self.receipts)}".encode()
            ).hexdigest()[:24],
            destination=self.destination,
            lane=self.destination_lane,
            payload_hash=payload_hash,
            byte_count=len(body),
            decision=decision,
            sent_at=self.clock(),
        )
        self.receipts.append(receipt)
        return receipt

    def _scan(self, leaves: Iterable[tuple[str, str]]) -> list[dict[str, Any]]:
        eff_hosts, eff_secrets = self._effective_policy()
        if not eff_hosts and not eff_secrets:
            return []
        residual: list[dict[str, Any]] = []
        for path, text in leaves:
            for finding in residual_findings(text, hosts=eff_hosts, secrets=eff_secrets):
                residual.append(
                    {"path": path, "rule_id": finding.rule_id, "placeholder": finding.placeholder}
                )
        return residual

    def prepare(
        self,
        payload: Any,
        label: TaintLabel,
        *,
        trust: TrustTier = TrustTier.UNTRUSTED_TOOL_OR_WEB,
    ) -> tuple[Any, EgressReceipt]:
        """Parameterize every string, then gate the sanitized payload."""
        eff_hosts, eff_secrets = self._effective_policy()
        try:
            cleaned = sanitize_payload(payload, hosts=eff_hosts, secrets=eff_secrets)
        except PolicyBlockedError:
            raise
        except Exception as exc:
            raise self._block(
                f"egress sanitizer failed: {type(exc).__name__}", "airlock.scanner_error"
            ) from exc
        return cleaned, self.check(cleaned, label, trust=trust)


__all__ = [
    "MAX_SCAN_DEPTH",
    "MAX_SCAN_LEAVES",
    "MAX_SCAN_TOTAL_CHARS",
    "Airlock",
    "canonical_payload",
    "iter_strings",
    "sanitize_payload",
]
