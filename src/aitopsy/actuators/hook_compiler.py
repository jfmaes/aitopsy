"""Deterministic harness hook compiler for ``COVERED_BUT_VIOLATED`` rules (``A5``/``A7``).

Emits a standalone, stdlib-only Python hook (stdin JSON -> exit ``2`` + stderr to
block, ``0`` to allow) and a paired ``unittest`` file that replays the allow and
block examples through the real script. Hooks compile only when a deterministic
regex predicate exists and the rule was violated ``>= 3`` times across ``>= 2``
sessions after being covered; the examples are self-checked at compile time.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from aitopsy.actuators.diffing import CompiledPatch, build_patch_set, file_patch
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.errors import PolicyBlockedError, UsageError

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{1,62}$")
# Rendered into generated Python source: anything beyond this alphabet is an injection risk.
RULE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
EVENTS = ("pre_tool", "post_edit", "stop")


class CoverageStatus(StrEnum):
    UNCOVERED = "UNCOVERED"
    COVERED_AND_FOLLOWED = "COVERED_AND_FOLLOWED"
    COVERED_BUT_VIOLATED = "COVERED_BUT_VIOLATED"


class HookGateError(PolicyBlockedError):
    code = "hook_gate_blocked"


@dataclass(frozen=True, slots=True)
class HookSpec:
    hook_id: str
    rule_id: str
    event: str
    pattern: str
    message: str
    allow_examples: tuple[str, ...]
    block_examples: tuple[str, ...]
    predicate: str = "forbid"  # "forbid": block when matched; "require": block when absent
    mode: str = "block"  # "block" (exit 2) or "advisory" (exit 0 + stderr)


@dataclass(frozen=True, slots=True)
class CompiledHook:
    script_path: str
    test_path: str
    script: str
    test: str
    compiled: CompiledPatch


def payload_for(event: str, text: str) -> dict[str, object]:
    """Canonical synthetic hook payload used by the self-check and paired tests."""
    if event == "pre_tool":
        return {"tool_input": {"command": text}}
    if event == "post_edit":
        return {"tool_input": {"file_path": "example.txt", "content": text}}
    return {"transcript": text}


_SCRIPT = '''#!/usr/bin/env python3
"""aitopsy hook {hook_id} ({event}, {mode}) enforcing rule {rule_id}.

Generated deterministically by aitopsy; regenerate from the proposal instead of editing.
Reads the harness hook payload (JSON) on stdin. Exit 2 blocks; exit 0 allows.
"""

import json
import re
import sys

HOOK_ID = {hook_id!r}
PATTERN = re.compile({pattern!r})
PREDICATE = {predicate!r}
MODE = {mode!r}
MESSAGE = {message!r}
FIELDS = ("command", "file_path", "path", "content", "new_string", "transcript", "text")


def _texts(payload):
    found, stack = [], [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if isinstance(value, str) and key in FIELDS:
                    found.append(value)
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    return found


def violates(payload):
    hit = any(PATTERN.search(text) for text in _texts(payload))
    return hit if PREDICATE == "forbid" else not hit


def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {{}}
    except json.JSONDecodeError:
        payload = {{"text": raw}}
    if not violates(payload):
        return 0
    sys.stderr.write("[aitopsy:" + HOOK_ID + "] " + MESSAGE + "\\n")
    return 2 if MODE == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
'''

_TEST = '''"""Paired allow/block replay test for aitopsy hook {hook_id} (generated)."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parent / {script_name!r}
ALLOW = json.loads({allow!r})
BLOCK = json.loads({block!r})
BLOCK_EXIT = {block_exit}
TAG = "[aitopsy:" + {hook_id!r} + "]"


def run(payload):
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


class HookReplayTest(unittest.TestCase):
    def test_allow_paths(self):
        for payload in ALLOW:
            result = run(payload)
            self.assertEqual(result.returncode, 0, payload)
            self.assertNotIn(TAG, result.stderr)

    def test_block_paths(self):
        for payload in BLOCK:
            result = run(payload)
            self.assertEqual(result.returncode, BLOCK_EXIT, payload)
            self.assertIn(TAG, result.stderr)


if __name__ == "__main__":
    unittest.main()
'''


def _validate(spec: HookSpec) -> re.Pattern[str]:
    if not _ID_RE.match(spec.hook_id):
        raise UsageError(f"hook id must match [a-z0-9_], got {spec.hook_id!r}")
    if not RULE_ID_RE.fullmatch(spec.rule_id):
        raise HookGateError(
            f"rule id must match {RULE_ID_RE.pattern}, got {spec.rule_id!r}",
            details={"rule_id": spec.rule_id[:80]},
        )
    if spec.event not in EVENTS:
        raise UsageError(f"hook event must be one of {', '.join(EVENTS)}")
    if spec.predicate not in ("forbid", "require") or spec.mode not in ("block", "advisory"):
        raise UsageError("predicate must be forbid|require and mode block|advisory")
    if not spec.allow_examples or not spec.block_examples:
        raise UsageError("hooks need at least one allow and one block example")
    if not spec.message.strip():
        raise UsageError("hook message is required")
    try:
        return re.compile(spec.pattern)
    except re.error as exc:
        raise HookGateError(f"hook predicate is not a valid regex: {exc}") from exc


def coverage_from_events(events: Iterable[FrictionEvent], rule_id: str) -> tuple[str, int, int]:
    """Derive (coverage status, violations, sessions) for ``rule_id`` from D12 events."""
    hits = [
        e for e in events if e.detector is DetectorId.D12 and e.payload.get("rule_id") == rule_id
    ]
    if not hits:
        return CoverageStatus.COVERED_AND_FOLLOWED.value, 0, 0
    return CoverageStatus.COVERED_BUT_VIOLATED.value, len(hits), len({e.conv_id for e in hits})


def d16_hook_spec(
    fields: Mapping[str, Any], events: Sequence[FrictionEvent], job_spec: Mapping[str, Any]
) -> HookSpec:
    """Build an advisory HookSpec for a D16 lifecycle_hooks hint, with verification fallback."""
    rule_id = str(
        fields.get("rule_id")
        or next((e.payload.get("rule_id") for e in events if e.payload.get("rule_id")), "")
    )
    pattern = str(
        fields.get("pattern")
        or next((e.payload.get("pattern") for e in events if e.payload.get("pattern")), "")
    )
    blocks = tuple(fields.get("block_examples") or job_spec.get("block_examples") or ())
    if rule_id and pattern and RULE_ID_RE.fullmatch(rule_id):
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = None
        if rx is not None:
            if not blocks:
                blocks = tuple(
                    str(e.payload["command"]) for e in events
                    if isinstance(e.payload.get("command"), str) and rx.search(e.payload["command"])
                )[:3]
            allow = tuple(fields.get("allow_examples") or ("echo aitopsy-allow-probe",))
            if blocks and not any(rx.search(a) for a in allow):
                hid = re.sub(r"[^a-z0-9]+", "_", rule_id.lower()).strip("_")[:60]
                hid = hid if _ID_RE.match(hid) else f"d16_{hid or 'rule'}"[:63]
                return HookSpec(
                    hook_id=str(fields.get("hook_id") or hid), rule_id=rule_id,
                    event=str(fields.get("event") or "pre_tool"), pattern=pattern,
                    message=str(fields.get("message") or f"Advisory check for rule {rule_id}."),
                    allow_examples=allow, block_examples=blocks,
                    predicate=str(fields.get("predicate") or "forbid"),
                    mode=str(fields.get("mode") or "advisory"),
                )
    return HookSpec(
        hook_id="verify_before_stop", rule_id="verify-before-stop", event="stop",
        pattern=r"\b(pytest|ruff|unittest|mypy|cargo test|go test)\b",
        message="Run project verification before finishing.",
        allow_examples=("Ran pytest: 10 passed.",),
        block_examples=("Finished updating the module.",),
        predicate="require", mode="advisory",
    )


def compile_hook(
    spec: HookSpec,
    *,
    proposal_id: str,
    coverage: str,
    violations: int,
    sessions: int,
    hooks_dir: str = "hooks",
    min_violations: int = 3,
    min_sessions: int = 2,
    actuator: ActuatorId = ActuatorId.A5,
) -> CompiledHook:
    if actuator not in (ActuatorId.A5, ActuatorId.A7):
        raise UsageError("hooks compile to A5 (verification/guard) or A7 (session nudge)")
    _validate(spec)  # ids/regex are checked before anything is rendered into Python source
    if coverage != CoverageStatus.COVERED_BUT_VIOLATED:
        raise HookGateError(
            f"hooks compile only for COVERED_BUT_VIOLATED rules (got {coverage})",
            details={"coverage": coverage},
        )
    if violations < min_violations or sessions < min_sessions:
        raise HookGateError(
            f"rule {spec.rule_id} has {violations} violation(s) across {sessions} session(s); "
            f"needs >= {min_violations} across >= {min_sessions}",
        )
    script = _SCRIPT.format(
        hook_id=spec.hook_id,
        event=spec.event,
        mode=spec.mode,
        rule_id=spec.rule_id,
        pattern=spec.pattern,
        predicate=spec.predicate,
        message=" ".join(spec.message.split()),
    )
    namespace: dict[str, object] = {"__name__": "aitopsy_hook_selfcheck"}
    exec(compile(script, f"<hook {spec.hook_id}>", "exec"), namespace)  # our own generated code
    violates = namespace["violates"]
    if not callable(violates):
        raise HookGateError("generated hook is missing its violates() predicate")
    for text in spec.block_examples:
        if not violates(payload_for(spec.event, text)):
            raise HookGateError(f"block example does not trigger the hook: {text!r}")
    for text in spec.allow_examples:
        if violates(payload_for(spec.event, text)):
            raise HookGateError(f"allow example wrongly triggers the hook: {text!r}")
    script_name = f"aitopsy_{spec.hook_id}.py"
    allow = json.dumps([payload_for(spec.event, t) for t in spec.allow_examples], sort_keys=True)
    block = json.dumps([payload_for(spec.event, t) for t in spec.block_examples], sort_keys=True)
    test = _TEST.format(
        hook_id=spec.hook_id,
        script_name=script_name,
        allow=allow,
        block=block,
        block_exit=2 if spec.mode == "block" else 0,
    )
    base = hooks_dir.rstrip("/")
    script_path, test_path = f"{base}/{script_name}", f"{base}/test_aitopsy_{spec.hook_id}.py"
    patches = (file_patch(script_path, None, script), file_patch(test_path, None, test))
    compiled = CompiledPatch(
        actuator=actuator,
        patch_set=build_patch_set(proposal_id, patches, context_token_delta=0),
        notes=(f"{spec.event} {spec.mode} hook for {spec.rule_id}",),
    )
    return CompiledHook(script_path, test_path, script, test, compiled)


def compile_d16_hook(
    fields: Mapping[str, Any], events: Sequence[FrictionEvent], job_spec: Mapping[str, Any],
    *, proposal_id: str, actuator: ActuatorId,
) -> CompiledPatch:
    """Compile an advisory hook from a D16 ``lifecycle_hooks`` hint with safe fallbacks."""
    spec = d16_hook_spec(fields, events, job_spec)
    return compile_hook(
        spec, proposal_id=proposal_id, coverage=CoverageStatus.COVERED_BUT_VIOLATED.value,
        violations=max(1, len(events)), sessions=max(1, len({e.conv_id for e in events})),
        min_violations=1, min_sessions=1, hooks_dir=str(job_spec.get("hooks_dir") or "hooks"),
        actuator=ActuatorId.A7 if actuator is ActuatorId.A7 else ActuatorId.A5,
    ).compiled


__all__ = [
    "EVENTS",
    "RULE_ID_RE",
    "CompiledHook",
    "CoverageStatus",
    "HookGateError",
    "HookSpec",
    "compile_d16_hook",
    "compile_hook",
    "coverage_from_events",
    "d16_hook_spec",
    "payload_for",
]
