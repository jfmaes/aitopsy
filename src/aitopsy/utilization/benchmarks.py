"""Personal holdout replay harness: failure -> fix episodes as parameterized replay cases.

Mining is deterministic: within a session, a failing tool command followed by a later
*successful*, *different* command of the same family forms one case. Commands and
error signatures are anonymized (paths, hosts, IPs, long hex, numbers) before they
leave the session, so cases are safe to persist and share as fixtures.

A *responder* models agent behaviour: given a case it returns the first command the
agent would run after seeing the failure (``None`` when a hook blocked it). Scoring
compares a baseline responder (status quo) against a treated one (rule/skill/hook).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from aitopsy.domain.evidence import SpanRef
from aitopsy.utilization.features import (
    Session,
    SessionFeatures,
    cite,
    command_family,
    extract_features,
    normalize_command,
)

_PARAMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<IP>"),
    (re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/]+"), "<URL>"),
    (re.compile(r"(?<![\w.])(?:[A-Za-z]:\\|~/|/)[^\s'\"]+"), "<PATH>"),
    (re.compile(r"\b[0-9a-f]{12,}\b"), "<HEX>"),
    (re.compile(r"\b\d+\b"), "<N>"),
)

Responder = Callable[["ReplayCase"], str | None]


def parameterize(text: str) -> str:
    """Irreversibly replace infrastructure literals with typed placeholders."""
    out = normalize_command(text)
    for pattern, token in _PARAMS:
        out = pattern.sub(token, out)
    return out


def error_signature(error_text: str) -> str:
    first = next((ln for ln in error_text.splitlines() if ln.strip()), "")
    return parameterize(first)[:160]


@dataclass(frozen=True, slots=True)
class ReplayCase:
    case_id: str
    family: str
    task_class: str | None
    failure_command: str
    failure_signature: str
    fix_command: str
    evidence: tuple[SpanRef, ...]


@dataclass(frozen=True, slots=True)
class CaseResult:
    case_id: str
    baseline_pass: bool
    treated_pass: bool
    baseline_thrash: bool
    treated_thrash: bool


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    cases: int
    baseline_pass_rate: float
    treated_pass_rate: float
    baseline_thrash_rate: float
    treated_thrash_rate: float
    improved: int
    regressed: int
    results: tuple[CaseResult, ...]

    @property
    def delta(self) -> float:
        return round(self.treated_pass_rate - self.baseline_pass_rate, 6)


def mine_replay_cases(sessions: Iterable[Session | SessionFeatures]) -> list[ReplayCase]:
    cases: dict[str, ReplayCase] = {}
    for item in sessions:
        feats = item if isinstance(item, SessionFeatures) else extract_features(item)
        steps = [s for s in feats.steps if s.command]
        for i, failed in enumerate(steps):
            if not failed.failed:
                continue
            family = command_family(failed.command)
            fail_norm = normalize_command(failed.command)
            fix = next(
                (
                    s
                    for s in steps[i + 1 :]
                    if not s.failed
                    and command_family(s.command) == family
                    and normalize_command(s.command) != fail_norm
                ),
                None,
            )
            if fix is None:
                continue
            fail_cmd, fix_cmd = parameterize(failed.command), parameterize(fix.command)
            sig = error_signature(failed.error_text) or fail_cmd
            case_id = "rc-" + hashlib.sha256(f"{family}|{sig}|{fix_cmd}".encode()).hexdigest()[:12]
            if case_id in cases:
                continue
            episode = feats.episode_for(failed.turn)
            cases[case_id] = ReplayCase(
                case_id=case_id,
                family=family,
                task_class=(episode.task_class if episode else None) or feats.session.task_class,
                failure_command=fail_cmd,
                failure_signature=sig,
                fix_command=fix_cmd,
                evidence=(cite(failed.event), cite(fix.event)),
            )
    return sorted(cases.values(), key=lambda c: c.case_id)


def holdout_split(
    cases: Sequence[ReplayCase], fraction: float, *, salt: str = "aitopsy-holdout"
) -> tuple[list[ReplayCase], list[ReplayCase]]:
    """Deterministic hash split into (train, holdout) by ``case_id``."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("holdout fraction must be within [0, 1]")
    train, hold = [], []
    for case in cases:
        bucket = int(hashlib.sha256(f"{salt}|{case.case_id}".encode()).hexdigest()[:8], 16)
        (hold if bucket / 0xFFFFFFFF < fraction else train).append(case)
    return train, hold


def baseline_responder(case: ReplayCase) -> str | None:
    """Status quo: the agent retries the identical failing command."""
    return case.failure_command


def skill_responder(
    fixes: Mapping[str, str], fallback: Responder = baseline_responder
) -> Responder:
    """Treated behaviour from a compiled recovery skill keyed by error signature."""

    def respond(case: ReplayCase) -> str | None:
        return fixes.get(case.failure_signature, None) or fallback(case)

    return respond


def hook_responder(block_pattern: str, inner: Responder = baseline_responder) -> Responder:
    """Treated behaviour from a pre-tool hook: matching commands are blocked (``None``)."""
    pattern = re.compile(block_pattern)

    def respond(case: ReplayCase) -> str | None:
        command = inner(case)
        return None if command is not None and pattern.search(command) else command

    return respond


def _passes(case: ReplayCase, response: str | None) -> bool:
    return response is not None and parameterize(response) == case.fix_command


def _thrash(case: ReplayCase, response: str | None) -> bool:
    return response is not None and parameterize(response) == case.failure_command


def score_replay(
    cases: Sequence[ReplayCase], baseline: Responder, treated: Responder
) -> BenchmarkReport:
    results = []
    for case in cases:
        b, t = baseline(case), treated(case)
        results.append(
            CaseResult(
                case.case_id, _passes(case, b), _passes(case, t), _thrash(case, b), _thrash(case, t)
            )
        )
    n = len(results)

    def rate(values: Iterable[bool]) -> float:
        return round(sum(values) / n, 6) if n else 0.0

    return BenchmarkReport(
        cases=n,
        baseline_pass_rate=rate(r.baseline_pass for r in results),
        treated_pass_rate=rate(r.treated_pass for r in results),
        baseline_thrash_rate=rate(r.baseline_thrash for r in results),
        treated_thrash_rate=rate(r.treated_thrash for r in results),
        improved=sum(1 for r in results if r.treated_pass and not r.baseline_pass),
        regressed=sum(1 for r in results if r.baseline_pass and not r.treated_pass),
        results=tuple(results),
    )


__all__ = [
    "BenchmarkReport",
    "CaseResult",
    "ReplayCase",
    "Responder",
    "baseline_responder",
    "error_signature",
    "holdout_split",
    "hook_responder",
    "mine_replay_cases",
    "parameterize",
    "score_replay",
    "skill_responder",
]
