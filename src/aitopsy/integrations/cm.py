"""Optional ``cm`` (cass memory) bridge: rule-challenger and trauma-guard helpers.

aitopsy uses ``cm`` non-invasively:

* read-only queries (``context``, ``similar``) are run directly and parsed as JSON;
  they let a candidate rule be *challenged* against the user's existing playbook
  (duplicate, contradiction, or prior harmful outcome) before it is proposed;
* write commands (adding rules, marking feedback) are only ever *previewed* as an
  argv list unless the caller passes ``commit=True`` after explicit user consent;
* exports are written as a JSON playbook file the user can import themselves.

Binary absence is reported by :func:`probe` (for ``doctor``) and raises
:class:`MissingDependencyError` (exit 3) only when a command is actually requested.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.errors import MissingDependencyError, PolicyBlockedError, UsageError
from aitopsy.integrations.cass import Runner, _default_runner, find_binary

ENV_BINARY = "AITOPSY_CM_BIN"
READ_ONLY_COMMANDS = frozenset({"context", "similar", "doctor", "stats", "--version", "--help"})
TRAUMA_MARKERS = ("harmful", "anti-pattern", "anti_pattern", "avoid", "never", "trauma")


def probe(env: Mapping[str, str] | None = None, runner: Runner | None = None) -> dict[str, Any]:
    """Availability report for ``doctor``/``probe`` (never raises)."""
    binary = find_binary("cm", ENV_BINARY, env)
    info: dict[str, Any] = {
        "tool": "cm",
        "available": bool(binary),
        "binary": binary,
        "version": None,
    }
    if binary:
        try:
            done = (runner or _default_runner)([binary, "--version"], dict(os.environ), 10.0)
            lines = (done.stdout or done.stderr or "").strip().splitlines()
            info["version"] = lines[0] if lines else None
        except (OSError, subprocess.SubprocessError) as exc:
            info["available"] = False
            info["error"] = str(exc)
    return info


@dataclass(frozen=True, slots=True)
class Challenge:
    """Outcome of challenging a candidate rule against the existing ``cm`` playbook."""

    rule: str
    verdict: str  # "novel" | "duplicate" | "conflict" | "trauma"
    matches: tuple[dict[str, Any], ...] = ()

    @property
    def blocks_proposal(self) -> bool:
        return self.verdict in ("duplicate", "trauma")


@dataclass(slots=True)
class CmBridge:
    binary: str | None = None
    runner: Runner = _default_runner
    timeout_s: float = 60.0
    env: dict[str, str] = field(default_factory=lambda: dict(os.environ))

    def _require_binary(self) -> str:
        binary = self.binary or find_binary("cm", ENV_BINARY, self.env)
        if not binary:
            raise MissingDependencyError(
                "optional 'cm' binary not found on PATH",
                details={"tool": "cm", "remediation": f"install cm or set {ENV_BINARY}"},
            )
        self.binary = binary
        return binary

    def argv(self, *args: str) -> list[str]:
        return [self._require_binary(), *args]

    def run_read_only(self, *args: str) -> Any:
        """Run a read-only ``cm`` command with ``--json`` and parse its output."""
        if not args or args[0] not in READ_ONLY_COMMANDS:
            raise PolicyBlockedError(
                f"cm command {args[:1]} is not in the read-only allow-list",
                details={"reason": "cm_write_command"},
            )
        done = self.runner(self.argv(*args, "--json"), self.env, self.timeout_s)
        if done.returncode != 0:
            raise UsageError(f"cm {args[0]} failed: {(done.stderr or '').strip()[:500]}")
        try:
            return json.loads(done.stdout or "null")
        except ValueError as exc:
            raise UsageError(f"cm {args[0]} did not return JSON") from exc

    def context(self, task: str) -> Any:
        return self.run_read_only("context", task)

    def similar(self, text: str) -> list[dict[str, Any]]:
        payload = self.run_read_only("similar", text)
        items = payload.get("results", payload) if isinstance(payload, dict) else payload
        return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []

    def challenge(self, rule: str, *, threshold: float = 0.85) -> Challenge:
        """Challenge ``rule``: trauma-guard hits and near-duplicates block a proposal."""
        matches = tuple(self.similar(rule))
        strong = tuple(
            m for m in matches if float(m.get("score", m.get("similarity", 0))) >= threshold
        )
        for match in strong or matches:
            labels = " ".join(
                str(match.get(k, "")) for k in ("type", "kind", "category", "feedback", "status")
            ).lower()
            if any(marker in labels for marker in TRAUMA_MARKERS):
                return Challenge(rule, "trauma", (match,))
        if strong:
            contradicts = [m for m in strong if m.get("contradicts") or m.get("conflict")]
            if contradicts:
                return Challenge(rule, "conflict", tuple(contradicts))
            return Challenge(rule, "duplicate", strong)
        return Challenge(rule, "novel", matches)

    def add_rule(
        self, rule: str, *, category: str = "aitopsy", commit: bool = False
    ) -> dict[str, Any]:
        """Preview (default) or, with explicit consent, execute a playbook addition."""
        argv = self.argv("playbook", "add", rule, "--category", category)
        if not commit:
            return {"committed": False, "argv": argv}
        done = self.runner(argv, self.env, self.timeout_s)
        return {
            "committed": done.returncode == 0,
            "argv": argv,
            "returncode": done.returncode,
            "stderr": (done.stderr or "").strip()[:500],
        }


def export_playbook(rules: Iterable[Mapping[str, Any]], dest: str | os.PathLike[str]) -> Path:
    """Write verified rules as a JSON playbook for manual ``cm`` import (no cm call)."""
    path = Path(dest)
    items: list[dict[str, Any]] = []
    for rule in rules:
        text = str(rule.get("rule") or rule.get("text") or "").strip()
        if not text:
            raise UsageError("playbook rule is missing its text")
        items.append(
            {
                "rule": text,
                "category": str(rule.get("category") or "aitopsy"),
                "evidence": list(rule.get("span_refs", ())),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"format": "aitopsy.cm-playbook.v1", "rules": items}, indent=2, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def summarize(challenges: Sequence[Challenge]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in challenges:
        counts[item.verdict] = counts.get(item.verdict, 0) + 1
    return counts


__all__ = ["ENV_BINARY", "Challenge", "CmBridge", "export_playbook", "probe", "summarize"]
