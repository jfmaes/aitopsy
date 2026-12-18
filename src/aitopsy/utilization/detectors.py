"""Deterministic Tier-0 detectors ``D1``-``D16``: public entry point and registry.

Detectors are pure functions over :class:`SessionFeatures`. Single-session detectors
live in :mod:`aitopsy.utilization.detectors_session`; cross-session detectors in
:mod:`aitopsy.utilization.detectors_corpus`. Every emitted ``FrictionEvent`` cites an
exact ``SpanRef`` (``payload['span_ref']`` mirrors ``span_ref.format()``) and carries a
human-facing :class:`FrictionKind` in ``payload['kind']``.

Detector -> friction kind map (Wave 1 ``DetectorId`` semantics are authoritative):

==== ====================================== ======================================
D1   permission friction                    APPROVAL_FRICTION
D2   manual prompt macro                    REPEATED_WORKFLOW_MANUAL
D3   exploration tax / stale paths          STALE_MEMORY_OR_PATH
D4   context starvation                     SPEC_GAP | ENVIRONMENT_GUESSING
D5   context bloat / compaction tax         CONTEXT_BLOAT_CHURN
D6   premature edits                        SCOPE_DRIFT | SPEC_GAP
D7   ceremony without gain                  SUBAGENT_MISUSE
D8   frontier model on trivial work         MODEL_TIER_MISMATCH
D9   under-powered model/effort             MODEL_TIER_MISMATCH
D10  false-done                             VERIFICATION_MISSING | PREMATURE_STOP
D11  tool-failure loops                     TOOL_THRASHING
D12  covered-but-violated                   RULE_VIOLATION | UNSAFE_OR_BYPASS_IMPULSE
D13  dead rules                             CONTEXT_BLOAT_CHURN
D14  abandonment clusters                   PREMATURE_STOP | OUTPUT_FORMAT_MISMATCH
D15  cross-harness handoff tax              HANDOFF_DROP
D16  friction-matched unused features       (kind of the matched friction)
==== ====================================== ======================================
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.utilization.detector_kit import (
    DEFAULT_FEATURES,
    DetectorContext,
    FeatureHint,
    FrictionKind,
    RulePredicate,
    Thresholds,
    kind_of,
)
from aitopsy.utilization.detectors_corpus import (
    CORPUS_DETECTORS,
    ESCALATION_LADDER,
    d16_unused_features,
)
from aitopsy.utilization.detectors_session import SESSION_DETECTORS
from aitopsy.utilization.features import Session, SessionFeatures, extract_features

ALL_DETECTORS: tuple[DetectorId, ...] = tuple(DetectorId)


def run_detectors(
    sessions: Iterable[Session] | Sequence[SessionFeatures],
    ctx: DetectorContext | None = None,
    *,
    only: Iterable[DetectorId] | None = None,
) -> list[FrictionEvent]:
    """Run the selected detectors (default: all 16) and return de-duplicated events.

    Output order is deterministic: detector id order, then emission order.
    """
    ctx = ctx or DetectorContext()
    selected = set(only) if only is not None else set(ALL_DETECTORS)
    corpus = [s if isinstance(s, SessionFeatures) else extract_features(s) for s in sessions]
    corpus.sort(key=lambda f: f.session.conv_id)
    events: list[FrictionEvent] = []
    for detector in ALL_DETECTORS:
        if detector not in selected:
            continue
        if detector in SESSION_DETECTORS:
            for feats in corpus:
                events.extend(SESSION_DETECTORS[detector](feats, ctx))
        elif detector in CORPUS_DETECTORS:
            events.extend(CORPUS_DETECTORS[detector](corpus, ctx))
    if DetectorId.D16 in selected:
        events.extend(d16_unused_features(corpus, ctx, events))
    seen: set[str] = set()
    unique: list[FrictionEvent] = []
    for event in events:
        if event.friction_id not in seen:
            seen.add(event.friction_id)
            unique.append(event)
    return unique


__all__ = [
    "ALL_DETECTORS",
    "DEFAULT_FEATURES",
    "ESCALATION_LADDER",
    "DetectorContext",
    "FeatureHint",
    "FrictionKind",
    "RulePredicate",
    "Thresholds",
    "kind_of",
    "run_detectors",
]
