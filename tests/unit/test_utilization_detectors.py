"""Tier-0 utilization engine: features, D1-D16 detectors, scoring, evaluator, benchmarks.

All sessions are synthetic, built in-test; no real transcripts.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Callable

import pytest

from aitopsy.board import interventions as iv
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    Episode,
    EpisodeOutcome,
    MessageKind,
    SpanRef,
)
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.utilization.detectors import (
    DetectorContext,
    FrictionKind,
    RulePredicate,
    run_detectors,
)
from aitopsy.utilization.features import Session, extract_features, tier0_metrics
from aitopsy.utilization.scoring import actuator_for, rank_proposals


class SB:
    """Synthetic session builder."""

    def __init__(self, conv: str, **kw: object) -> None:
        self.conv, self.kw, self.events = conv, kw, []  # type: ignore[var-annotated]
        self.episodes: list[Episode] = []

    def _add(self, author: AuthorKind, kind: MessageKind, text: str, **meta: object) -> SB:
        turn = len(self.events)
        block = ContentBlock(kind, text, meta=meta)
        self.events.append(
            CanonicalEvent(f"{self.conv}-{turn}", self.conv, turn, author, kind, (block,))
        )
        return self

    def human(self, text: str, pasted: bool = False) -> SB:
        author = AuthorKind.HUMAN_PASTED if pasted else AuthorKind.HUMAN_TYPED
        return self._add(author, MessageKind.TEXT, text)

    def say(self, text: str) -> SB:
        return self._add(AuthorKind.ASSISTANT, MessageKind.TEXT, text)

    def inject(self, text: str, **meta: object) -> SB:
        return self._add(AuthorKind.HARNESS_INJECTED, MessageKind.META, text, **meta)

    def tool(self, tool: str, command: str = "", *, error: str | None = None, **meta: object) -> SB:
        if command:
            meta["command"] = command
        self._add(
            AuthorKind.TOOL_CALL,
            MessageKind.COMMAND,
            command or str(meta.get("path", "")),
            tool=tool,
            **meta,
        )
        if error is not None:
            self._add(AuthorKind.TOOL_RESULT, MessageKind.ERROR, error, exit_code=1)
        else:
            self._add(AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO, "ok", exit_code=0)
        return self

    def episode(self, outcome: EpisodeOutcome, task_class: str) -> SB:
        n = len(self.episodes)
        self.episodes.append(
            Episode(
                f"{self.conv}-ep{n}",
                self.conv,
                0,
                max(0, len(self.events) - 1),
                "goal",
                outcome,
                task_class,
            )
        )
        return self

    def build(self) -> Session:
        return Session(self.conv, tuple(self.events), tuple(self.episodes), **self.kw)  # type: ignore[arg-type]


def assert_cited(event: FrictionEvent, sessions: list[Session]) -> None:
    span = event.span_ref
    assert span is not None
    assert event.payload["span_ref"] == span.format()
    assert SpanRef.parse(span.format()) == span
    source = next(s for s in sessions if s.conv_id == span.conv_id)
    turn = next(e for e in source.events if e.turn_index == span.turn_start)
    assert span.verify(turn.text), f"{span} does not verify"
    assert 0.0 <= event.severity <= 1.0


R_FORCE = RulePredicate("no-force-push", "Never force push.", r"git push (-f|--force)")
R_DEAD = RulePredicate("graphql-regen", "Always regenerate the GraphQL schema.", r"graphql")


def c_d1() -> list[Session]:
    b = SB("s1").human("check the repo state")
    for _ in range(20):
        b.tool("bash", "git status", approval="approved")
    return [b.build()]


def c_d2() -> list[Session]:
    out = []
    for i, reps in enumerate((2, 2, 1)):
        b = SB(f"s{i}")
        for j in range(reps):
            b.human(f"run the release checklist for version {i}{j}")
        out.append(b.build())
    return out


def c_d3() -> list[Session]:
    out = [
        SB(f"s{i}", project_key="p").tool("read", path="src/core/app.py").build() for i in range(3)
    ]
    out.append(
        SB("s9")
        .tool("bash", "cat docs/old.md", error="cat: docs/old.md: No such file or directory")
        .build()
    )
    return out


def c_d4() -> list[Session]:
    return [
        SB("s1")
        .human("fix it")
        .say("Rewrote the parser.")
        .human("that's not what I asked")
        .build(),
        SB("s2").human("make it run").say("Using apt.").human("I'm on windows, use winget").build(),
    ]


def c_d5() -> list[Session]:
    b = (
        SB("s1")
        .human("refactor `core/db.py`")
        .inject("Conversation compacted: summary", compaction=True)
    )
    return [b.say("Done refactor.").human("no, that's wrong").build()]


def c_d6() -> list[Session]:
    b = SB("s1").human("add logging to `api.py`").tool("edit", path="src/other.py")
    return [b.human("why did you change src/other.py?").build()]


def c_d7() -> list[Session]:
    b = SB("s1").human("what is 2+2")
    for _ in range(4):
        b.tool("task", "explore")
    return [b.build()]


def c_d8() -> list[Session]:
    return [
        SB("s1", model="frontier-xl", task_class="trivial_qa")
        .human("what is a tuple")
        .say("A sequence.")
        .build()
    ]


def c_d9() -> list[Session]:
    b = SB("s1", model="coder-mini", task_class="bugfix").human("fix `test_api.py` failure")
    for _ in range(4):
        b.tool("bash", "pytest -x", error="FAILED test_api.py::test_get - AssertionError")
    return [b.build()]


def c_d10() -> list[Session]:
    return [
        SB("s1").human("fix `x.py`").say("All tests pass now.").human("it still fails").build(),
        SB("s2")
        .human("port `y.py`")
        .tool("bash", "pytest")
        .say("It's done.")
        .human("you stopped, keep going")
        .build(),
    ]


def c_d11() -> list[Session]:
    b = SB("s1").human("build it")
    for _ in range(3):
        b.tool("bash", "npm run build", error="Error: Cannot find module 'x'")
    return [b.build()]


def c_d12() -> list[Session]:
    a = SB("s1").tool("bash", "git push --force origin main").tool("bash", "git push -f origin dev")
    return [a.build(), SB("s2").tool("bash", "git push --force origin main").build()]


def c_d13() -> list[Session]:
    return [
        SB(f"s{i}").inject(f"Rules:\n{R_DEAD.text}\n").human("tidy `README.md`").build()
        for i in range(3)
    ]


def c_d14() -> list[Session]:
    out = [
        SB(f"s{i}")
        .human("load the csv")
        .say("Loaded.")
        .episode(EpisodeOutcome.ABANDONED, "data")
        .build()
        for i in range(2)
    ]
    fmt = SB("s9").human("summarize").say("Summary...").human("wrong format, as json please")
    return [*out, fmt.episode(EpisodeOutcome.ABANDONED, "data").build()]


def c_d15() -> list[Session]:
    a = (
        SB("s1", project_key="p", harness="harness-a", day="2026-01-01")
        .human("design the cache")
        .build()
    )
    b = SB("s2", project_key="p", harness="harness-b", day="2026-01-02").human(
        "context: " + "x" * 500, pasted=True
    )
    return [a, b.build()]


CASES: dict[DetectorId, tuple[Callable[[], list[Session]], set[FrictionKind]]] = {
    DetectorId.D1: (c_d1, {FrictionKind.APPROVAL_FRICTION}),
    DetectorId.D2: (c_d2, {FrictionKind.REPEATED_WORKFLOW_MANUAL}),
    DetectorId.D3: (c_d3, {FrictionKind.STALE_MEMORY_OR_PATH}),
    DetectorId.D4: (c_d4, {FrictionKind.SPEC_GAP, FrictionKind.ENVIRONMENT_GUESSING}),
    DetectorId.D5: (c_d5, {FrictionKind.CONTEXT_BLOAT_CHURN}),
    DetectorId.D6: (c_d6, {FrictionKind.SCOPE_DRIFT}),
    DetectorId.D7: (c_d7, {FrictionKind.SUBAGENT_MISUSE}),
    DetectorId.D8: (c_d8, {FrictionKind.MODEL_TIER_MISMATCH}),
    DetectorId.D9: (c_d9, {FrictionKind.MODEL_TIER_MISMATCH}),
    DetectorId.D10: (c_d10, {FrictionKind.VERIFICATION_MISSING, FrictionKind.PREMATURE_STOP}),
    DetectorId.D11: (c_d11, {FrictionKind.TOOL_THRASHING}),
    DetectorId.D12: (c_d12, {FrictionKind.UNSAFE_OR_BYPASS_IMPULSE}),
    DetectorId.D13: (c_d13, {FrictionKind.CONTEXT_BLOAT_CHURN}),
    DetectorId.D14: (c_d14, {FrictionKind.PREMATURE_STOP, FrictionKind.OUTPUT_FORMAT_MISMATCH}),
    DetectorId.D15: (c_d15, {FrictionKind.HANDOFF_DROP}),
    DetectorId.D16: (c_d1, {FrictionKind.APPROVAL_FRICTION}),
}
CTX = DetectorContext(rules=(R_FORCE, R_DEAD))


def test_cases_cover_all_sixteen_detectors() -> None:
    assert set(CASES) == set(DetectorId)
    assert len(FrictionKind) == 16


@pytest.mark.parametrize("detector", list(CASES), ids=lambda d: d.value)
def test_detector_fires_with_exact_span_citations(detector: DetectorId) -> None:
    build, kinds = CASES[detector]
    sessions = build()
    events = [e for e in run_detectors(sessions, CTX) if e.detector is detector]
    assert events, f"{detector} did not fire"
    assert {FrictionKind(e.payload["kind"]) for e in events} == kinds
    for event in events:
        assert_cited(event, sessions)
    assert run_detectors(sessions, CTX) == run_detectors(list(reversed(sessions)), CTX)


def test_d16_names_feature_and_d12_carries_escalation() -> None:
    d16 = [e for e in run_detectors(c_d1(), CTX) if e.detector is DetectorId.D16]
    assert d16[0].payload["feature"] == "permission_allowlist"
    assert actuator_for(d16[0]) is ActuatorId.A1
    d12 = [e for e in run_detectors(c_d12(), CTX) if e.detector is DetectorId.D12]
    assert {e.payload["coverage"] for e in d12} == {"COVERED_BUT_VIOLATED"}
    assert d12[0].payload["escalation"] == "checklist_skill" and len(d12) == 3


def test_clean_session_triggers_nothing() -> None:
    clean = (
        SB("ok", model="frontier-xl", task_class="feature")
        .human("add `--json` flag to `cli.py` main()")
        .tool("read", path="src/cli.py")
        .tool("edit", path="src/cli.py")
        .tool("bash", "pytest tests/unit")
        .say("All tests pass now.")
        .build()
    )
    assert run_detectors([clean], CTX) == []


def test_tier0_metrics_are_deterministic() -> None:
    b = SB("m").human("fix `a.py`").tool("read", path="a.py").tool("read", path="a.py")
    b.tool("bash", "ruff check", error="E1").tool("bash", "ruff check", error="E1").tool(
        "bash", "pytest"
    )
    metrics = tier0_metrics(extract_features(b.build()))
    assert metrics["turns_to_first_verification"] == 5.0  # ruff check at event turn 5
    assert metrics["repeated_identical_failures"] == 2.0
    assert metrics["reread_churn"] == 1.0 and metrics["tool_calls"] == 5.0


def _repeat(sessions: list[Session], times: int) -> list[Session]:
    """The same pattern in ``times`` distinct sessions (fresh conv ids)."""
    return [dataclasses.replace(s, conv_id=f"{s.conv_id}-r{i}",
                                events=tuple(dataclasses.replace(e, conv_id=f"{s.conv_id}-r{i}")
                                             for e in s.events))
            for i in range(times) for s in sessions]


def test_scoring_ranks_and_maps_to_actuators(board: sqlite3.Connection) -> None:
    one_off = rank_proposals(run_detectors(c_d11(), CTX))
    assert not [r for r in one_off if r.proposal.actuator is ActuatorId.A3]  # 1 session
    d12 = [SB(f"v{i}").tool("bash", "git push --force origin main").build() for i in range(3)]
    sessions = c_d1() + c_d9() + _repeat(c_d11(), 3) + d12 + c_d13()
    events = run_detectors(sessions, CTX)
    ranked = rank_proposals(events)
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
    mapping = {r.proposal.detector: r.proposal.actuator for r in ranked}
    assert mapping[DetectorId.D1] is ActuatorId.A1
    assert mapping[DetectorId.D9] is ActuatorId.A6
    assert mapping[DetectorId.D11] is ActuatorId.A3
    assert mapping[DetectorId.D12] is ActuatorId.A4  # checklist rung at 3 violations
    assert mapping[DetectorId.D13] is ActuatorId.A2
    for r in ranked:
        assert r.proposal.evidence and r.proposal.target_metric and r.proposal.guardrail_metric
        assert 0 < r.precision_risk < 1 and r.intrusion_cost >= 0
        iv.create_proposal(board, r.proposal, rank_score=r.score)
    for event in events:
        iv.record_friction(board, event)
    assert board.execute("SELECT COUNT(*) FROM friction_events").fetchone()[0] == len(events)
    assert len(rank_proposals(events, min_sessions=2, require_support=True)) < len(ranked)
