"""Single-session deterministic detectors (D4-D11)."""

from __future__ import annotations

from aitopsy.domain.artifact import CorrectionType
from aitopsy.domain.evidence import EpisodeOutcome
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.utilization.detector_kit import DetectorContext, FrictionKind, emit
from aitopsy.utilization.features import (
    DONE_CLAIM_RE,
    EDIT_TOOLS,
    READ_TOOLS,
    SEARCH_TOOLS,
    SessionFeatures,
)
from aitopsy.utilization.outcomes import OutcomeStatus, ToolOutcome, verification_gap

_HEAVY_CLASSES = frozenset({"refactor", "bugfix", "feature"})
_LOW_EFFORT = frozenset({"low", "minimal", "none"})


def _task_class(feats: SessionFeatures) -> str | None:
    if feats.session.task_class:
        return feats.session.task_class
    return next((e.task_class for e in feats.session.episodes if e.task_class), None)


def _model_has(feats: SessionFeatures, markers: tuple[str, ...]) -> bool:
    model = (feats.session.model or "").lower()
    return bool(model) and any(marker in model for marker in markers)


def d4_context_starvation(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    if (
        not feats.human
        or feats.first_prompt_specificity > ctx.thresholds.starvation_max_specificity
    ):
        return []
    kinds = {
        CorrectionType.MISREAD_INTENT: FrictionKind.SPEC_GAP,
        CorrectionType.WRONG_ENV_ASSUMPTION: FrictionKind.ENVIRONMENT_GUESSING,
    }
    out = []
    for corr in feats.corrections:
        if corr.kind in kinds:
            out.append(
                emit(
                    DetectorId.D4,
                    kinds[corr.kind],
                    feats,
                    corr.event,
                    severity=0.6,
                    key=corr.kind.value,
                    payload={
                        "correction": corr.kind.value,
                        "first_prompt_specificity": feats.first_prompt_specificity,
                    },
                )
            )
    return out


def d5_context_bloat(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    share = feats.injected_share
    if feats.compactions:
        first = feats.compactions[0].turn_index
        after = len(feats.corrections_after(first))
        before = len(feats.corrections) - after
        if after > before:
            return [
                emit(
                    DetectorId.D5,
                    FrictionKind.CONTEXT_BLOAT_CHURN,
                    feats,
                    feats.compactions[0],
                    severity=min(1.0, 0.4 + 0.1 * (after - before)),
                    key="compaction_knee",
                    payload={"corrections_before": before, "corrections_after": after},
                )
            ]
    if share >= ctx.thresholds.bloat_injected_share and feats.injected:
        largest = max(feats.injected, key=lambda e: len(e.text))
        return [
            emit(
                DetectorId.D5,
                FrictionKind.CONTEXT_BLOAT_CHURN,
                feats,
                largest,
                severity=share,
                key="injected_share",
                payload={"injected_share": round(share, 4), "reread_churn": feats.reread_churn},
            )
        ]
    return []


def d6_premature_edits(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    first_edit = feats.first_index(EDIT_TOOLS)
    if first_edit is None:
        return []
    first_look = feats.first_index(READ_TOOLS | SEARCH_TOOLS)
    if first_look is not None and first_look < first_edit:
        return []
    edit = feats.steps[first_edit]
    later = feats.corrections_after(edit.turn)
    if not later:
        return []
    scope = any(c.kind is CorrectionType.SCOPE_CREEP for c in later)
    return [
        emit(
            DetectorId.D6,
            FrictionKind.SCOPE_DRIFT if scope else FrictionKind.SPEC_GAP,
            feats,
            edit.event,
            severity=0.55,
            key="edit_before_read",
            payload={"edit_path": edit.path or "", "corrections_after": len(later)},
        )
    ]


def d7_ceremony(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    subagents = feats.subagent_steps
    th = ctx.thresholds
    if len(subagents) < th.ceremony_min_subagents:
        return []
    trivial = _task_class(feats) == "trivial_qa" or len(feats.human) <= th.ceremony_max_human_turns
    abandoned = any(e.outcome is EpisodeOutcome.ABANDONED for e in feats.session.episodes)
    if not (trivial or abandoned):
        return []
    return [
        emit(
            DetectorId.D7,
            FrictionKind.SUBAGENT_MISUSE,
            feats,
            subagents[0].event,
            severity=min(1.0, 0.1 * len(subagents)),
            key="fanout",
            payload={"subagents": len(subagents), "human_turns": len(feats.human)},
        )
    ]


def d8_frontier_on_trivial(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    if not feats.human or _task_class(feats) != "trivial_qa":
        return []
    if not _model_has(feats, ctx.frontier_markers):
        return []
    if len(feats.steps) > ctx.thresholds.trivial_max_tool_calls:
        return []
    return [
        emit(
            DetectorId.D8,
            FrictionKind.MODEL_TIER_MISMATCH,
            feats,
            feats.human[0],
            severity=0.3,
            key=feats.session.model or "",
            payload={"model": feats.session.model or "", "tool_calls": len(feats.steps)},
        )
    ]


def d9_underpowered(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    small = _model_has(feats, ctx.small_markers)
    low_effort = (feats.session.effort or "").lower() in _LOW_EFFORT
    if not (small or low_effort) or _task_class(feats) not in _HEAVY_CLASSES:
        return []
    loops = max((len(v) for v in feats.repeated_failures().values()), default=0)
    false_done = [c for c in feats.corrections if c.kind is CorrectionType.FALSE_DONE]
    if loops < ctx.thresholds.repair_loop_min and not false_done:
        return []
    anchor = false_done[0].event if false_done else feats.steps[-1].event
    return [
        emit(
            DetectorId.D9,
            FrictionKind.MODEL_TIER_MISMATCH,
            feats,
            anchor,
            severity=0.7,
            key=feats.session.model or feats.session.effort or "",
            payload={
                "model": feats.session.model or "",
                "effort": feats.session.effort or "",
                "repair_loop": loops,
                "false_done": len(false_done),
            },
        )
    ]


def _verification(feats: SessionFeatures) -> list[ToolOutcome]:
    return [
        ToolOutcome(s.event, s.result, " ".join(s.command.split()), OutcomeStatus(s.status))
        for s in feats.steps
    ]


def d10_false_done(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    """A completion claim without a *passing* typed verification in the claim's episode.

    A verification command alone proves nothing: its own paired result must have passed
    (:func:`~aitopsy.utilization.outcomes.verification_gap`). A failed, unknown, timed out,
    skipped or denied check, a later failure, a different command passing after a failure,
    or an edit after the last pass all leave the claim unverified. Hidden reasoning, peer
    agents and success quoted in prose never count as a result.
    """
    out = []
    outcomes = _verification(feats)
    edits = [s.turn for s in feats.steps if s.tool in EDIT_TOOLS]
    for claim in feats.done_claims:
        turn = claim.turn_index
        episode = feats.episode_for(turn)
        gap = verification_gap(outcomes, start=episode.turn_start if episode else 0, end=turn,
                               edit_turns=edits)
        unverified = gap is not None
        refuted = any(
            c.kind is CorrectionType.FALSE_DONE and c.event.turn_index > turn
            for c in feats.corrections
        )
        nudged = any(n.turn_index > turn for n in feats.continue_nudges)
        if not (unverified or refuted or nudged):
            continue
        match = DONE_CLAIM_RE.search(claim.text)
        kind = (
            FrictionKind.PREMATURE_STOP
            if nudged and not refuted
            else FrictionKind.VERIFICATION_MISSING
        )
        out.append(
            emit(
                DetectorId.D10,
                kind,
                feats,
                claim,
                needle=match.group(0) if match else None,
                severity=0.8 if refuted else 0.5,
                key=f"claim@{turn}",
                payload={"verified_before": not unverified, "verification": gap or "passed",
                         "refuted": refuted, "nudged": nudged},
            )
        )
    return out


def d11_tool_failure_loops(feats: SessionFeatures, ctx: DetectorContext) -> list[FrictionEvent]:
    out = []
    for command, steps in sorted(feats.repeated_failures().items()):
        if len(steps) < ctx.thresholds.failure_loop_min:
            continue
        out.append(
            emit(
                DetectorId.D11,
                FrictionKind.TOOL_THRASHING,
                feats,
                steps[-1].event,
                severity=min(1.0, 0.2 * len(steps)),
                key=command,
                payload={"command": command, "repeats": len(steps)},
            )
        )
    return out


SESSION_DETECTORS = {
    DetectorId.D4: d4_context_starvation,
    DetectorId.D5: d5_context_bloat,
    DetectorId.D6: d6_premature_edits,
    DetectorId.D7: d7_ceremony,
    DetectorId.D8: d8_frontier_on_trivial,
    DetectorId.D9: d9_underpowered,
    DetectorId.D10: d10_false_done,
    DetectorId.D11: d11_tool_failure_loops,
}

__all__ = ["SESSION_DETECTORS"]
