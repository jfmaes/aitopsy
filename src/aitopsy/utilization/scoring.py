"""Rank friction patterns and map each to a typed ``Proposal`` targeting ``A1``-``A10``.

Score = value x (1 - precision_risk) - intrusion_cost, where value blends expected
tokens saved (per 1K), turns saved, and corrections avoided (x2). Every proposal is
preregistered with an opportunity predicate, target metric, guardrail metric, and
always-loaded context-token cost (Invariant 9: no finding without a proposal).

Grouping uses the utilization-only canonical scope (:mod:`.project_scope`): worktrees
and path-hash twins of one repository share a proposal, restricted / sub-agent /
throwaway scopes are never proposed, and user-scoped home-config actuators (``D1->A1``,
``D5->A7``, repo-less ``D8/D9->A6``) collapse to one ``global`` proposal. Skill and
command proposals (``A3``/``A4``) need real repetition -- ``>= 3`` sessions and ``>= 3``
distinct episodes -- unless they come from the customization audit (``D16``) or merge
existing skills. ``D16`` is valued over the corpus-wide sessions that pay the
always-loaded cost, not the single session its finding is anchored to.

Support is counted over *independent* evidence: a fork's copied prefix carries its owner's
conversation in ``payload['support_conv']`` and never adds a session or an episode.

**Consolidation.** One recurring workflow surfaces through several channels (the exact
typed-prompt macro, the Tier-0 anchor cluster, the Tier-1 Map procedure cluster, and a
``D16`` "unused skills" hint copying the macro's skill name). Within one scope, skill and
command proposals (``A3``/``A4``) that rest on overlapping independent sessions *and*
share a technical anchor are one suggestion: a single keeper survives (a proposal that
already exists on the board first -- applied or open -- then the Map-grounded procedure,
the anchor cluster, the exact macro) and lists the others in ``absorbed``. A ``D16``
feature hint never writes a skill itself and is absorbed by the surviving proposal of the
friction it matched. Unrelated workflows that merely share sessions, and same-named
repositories in different scopes, are never merged.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent, Proposal
from aitopsy.policy.pii import sanitize
from aitopsy.utilization.detector_kit import FrictionKind, canonical_anchors
from aitopsy.utilization.eligibility import support_conv
from aitopsy.utilization.observation_match import KEY_FIELDS, build_observation_spec
from aitopsy.utilization.project_scope import (
    DROPPED_SCOPES,
    EXCLUDED,
    ScopeResolver,
    canonical_scope,
)

A = ActuatorId
D = DetectorId

DEFAULT_ACTUATOR: dict[DetectorId, ActuatorId] = {
    D.D1: A.A1, D.D2: A.A3, D.D3: A.A8, D.D4: A.A4, D.D5: A.A7, D.D6: A.A9, D.D7: A.A9,
    D.D8: A.A6, D.D9: A.A6, D.D10: A.A5, D.D11: A.A3, D.D12: A.A5, D.D13: A.A2, D.D14: A.A10,
    D.D15: A.A8, D.D16: A.A8,
}  # fmt: skip

# (tokens saved, turns saved, corrections avoided) per occurrence.
SAVINGS: dict[DetectorId, tuple[int, float, float]] = {
    D.D1: (150, 0.5, 0.0), D.D2: (400, 1.0, 0.0), D.D3: (2500, 1.5, 0.0),
    D.D4: (3000, 2.0, 1.0), D.D5: (8000, 2.0, 1.0), D.D6: (4000, 2.0, 1.0),
    D.D7: (12000, 1.0, 0.0), D.D8: (1500, 0.0, 0.0), D.D9: (6000, 3.0, 1.0),
    D.D10: (5000, 2.5, 1.0), D.D11: (3500, 2.0, 0.5), D.D12: (3000, 1.5, 1.0),
    D.D13: (600, 0.0, 0.0), D.D14: (9000, 3.0, 0.5), D.D15: (4000, 1.5, 0.0),
    D.D16: (1000, 0.5, 0.0),
}  # fmt: skip

# (always-loaded context tokens, intrusion cost) per actuator.
ACTUATOR_COST: dict[ActuatorId, tuple[int, float]] = {
    A.A1: (0, 0.1), A.A2: (0, 0.1), A.A3: (60, 0.2), A.A4: (120, 0.3), A.A5: (0, 0.6),
    A.A6: (0, 0.2), A.A7: (0, 0.3), A.A8: (250, 0.2), A.A9: (80, 0.5), A.A10: (40, 0.2),
}  # fmt: skip

METRICS: dict[DetectorId, tuple[str, str]] = {
    D.D1: ("permission_pauses_per_session", "denied_command_rate"),
    D.D2: ("manual_macro_prompts_per_week", "skill_misfire_rate"),
    D.D3: ("early_rediscovery_reads", "stale_memory_corrections"),
    D.D4: ("misread_or_env_corrections_per_episode", "first_prompt_latency_turns"),
    D.D5: ("corrections_after_compaction", "context_tokens_per_session"),
    D.D6: ("corrections_after_first_edit", "turns_to_first_edit"),
    D.D7: ("subagent_tokens_per_trivial_task", "resolution_rate"),
    D.D8: ("frontier_tokens_on_trivial_qa", "trivial_qa_resolution_rate"),
    D.D9: ("repair_loops_per_episode", "cost_per_episode"),
    D.D10: ("false_done_corrections", "turns_to_completion"),
    D.D11: ("repeated_identical_failures", "hook_override_rate"),
    D.D12: ("post_rule_violations", "hook_override_rate"),
    D.D13: ("always_loaded_rule_tokens", "rule_relevant_corrections"),
    D.D14: ("abandonment_rate", "session_count"),
    D.D15: ("handoff_repaste_chars", "handoff_resolution_rate"),
    D.D16: ("matched_friction_rate", "feature_disable_rate"),
}
_KEY_FIELDS = KEY_FIELDS
# User-scoped home-config actuators: one global proposal, never one per project.
GLOBAL_PAIRS: frozenset[tuple[DetectorId, ActuatorId]] = frozenset({
    (D.D1, A.A1), (D.D5, A.A7), (D.D8, A.A6), (D.D9, A.A6),
})
SUPPORTED_ACTUATORS = frozenset({A.A3, A.A4})
MIN_SUPPORT_SESSIONS = 3
MIN_SUPPORT_EPISODES = 3


@dataclass(frozen=True, slots=True)
class RankedProposal:
    proposal: Proposal
    score: float
    tokens_saved: int
    turns_saved: float
    corrections_avoided: float
    precision_risk: float
    intrusion_cost: float
    support_sessions: int
    support_ok: bool
    friction_ids: tuple[str, ...]
    # Full contributing group (never capped like ``proposal.evidence``) for provenance.
    conv_ids: tuple[str, ...] = ()
    observation_spec: dict | None = None
    # Ids of equivalent proposals folded into this one (see module docstring).
    absorbed: tuple[str, ...] = ()


def actuator_for(event: FrictionEvent) -> ActuatorId:
    """Map one friction event to its actuator (kind- and payload-aware overrides)."""
    explicit = event.detector is D.D16 or event.payload.get("source") == "tier1"
    if explicit and "actuator" in event.payload:
        return ActuatorId(str(event.payload["actuator"]))
    if event.detector is D.D4 and event.payload.get("kind") == FrictionKind.ENVIRONMENT_GUESSING:
        return A.A10
    if event.detector is D.D12 and event.payload.get("escalation") in (
        "prose_rule",
        "emphasized_rule",
    ):
        return A.A2
    if event.detector is D.D12 and event.payload.get("escalation") == "checklist_skill":
        return A.A4
    return DEFAULT_ACTUATOR[event.detector]


def pattern_key(event: FrictionEvent) -> str:
    for name in _KEY_FIELDS:
        if name in event.payload:
            return f"{name}={event.payload[name]}"
    return f"kind={event.payload.get('kind', '')}"


def scope_of(event: FrictionEvent) -> str:
    """Proposal scope: the event's project compartment (``global`` when unscoped)."""
    for name in ("scope", "project_key"):
        value = event.payload.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "global"


def grouping_scope(event: FrictionEvent, resolver: Any = None) -> str | None:
    """Canonical proposal scope of ``event`` (``None`` = never proposed)."""
    actuator = actuator_for(event)
    raw = scope_of(event)
    canon = None if raw == "global" else (resolver(raw) if resolver else canonical_scope(raw))
    if canon == EXCLUDED:
        return None  # restricted / sub-agent scopes feed no proposal at all
    if (event.detector, actuator) in GLOBAL_PAIRS:
        return "global"
    if canon in DROPPED_SCOPES:
        return None
    return canon or "global"


def proposal_id_for_event(event: FrictionEvent, resolver: Any = None) -> str | None:
    scope = grouping_scope(event, resolver)
    if scope is None:
        return None
    return proposal_id_for(scope, event.detector, actuator_for(event), pattern_key(event))


def _is_merge(members: list[FrictionEvent]) -> bool:
    return any(m.payload.get("merge_skills") or m.payload.get("action") == "MERGE"
               for m in members)


def _sessions(members: list[FrictionEvent]) -> set[str]:
    """Independent conversations behind ``members`` (fork prefixes collapse)."""
    return {support_conv(m.payload, m.conv_id) for m in members}


def _episodes(members: list[FrictionEvent]) -> int:
    return len({
        str(m.payload.get("support_episode") or "") or m.episode_id
        or f"{support_conv(m.payload, m.conv_id)}:{m.span_ref.turn_start if m.span_ref else -1}"
        for m in members
    })


_SKILL_TEXT_KEYS = ("claim", "prompt", "command", "intent")


def _anchors(members: list[FrictionEvent]) -> frozenset[str]:
    found: set[str] = set()
    for m in members:
        for key in _SKILL_TEXT_KEYS:
            value = m.payload.get(key)
            if isinstance(value, str) and value:
                found |= canonical_anchors(value)
        declared = m.payload.get("anchors")
        if isinstance(declared, list):
            found |= canonical_anchors("", [str(a) for a in declared])
    return frozenset(found)


def _channel(detector: DetectorId, key: str) -> int:
    """Keeper preference among equivalent workflow skills (0-2), most grounded first.

    3+ are other families (recovery ``D11``, checklist ``D12``...), never merged with a
    workflow skill: they are distinct actions.
    """
    if detector is not D.D2:
        return 3 + list(DetectorId).index(detector)
    if key.startswith("rule_id=proc-"):
        return 0  # Map procedure cluster: anchored, quoted user claims
    if key.startswith("cluster="):
        return 1  # Tier-0 anchor cluster
    return 2  # exact typed-prompt macro


def proposal_id_for(scope: str, detector: DetectorId, actuator: ActuatorId, key: str) -> str:
    """Stable id: identical patterns in unrelated repos never collide (scope is hashed in)."""
    digest = hashlib.sha256(f"{scope}|{detector}|{actuator}|{key}".encode()).hexdigest()[:12]
    return f"pr-{digest}"


def _title(detector: DetectorId, actuator: ActuatorId, key: str, scope: str = "global") -> str:
    where = "" if scope == "global" else f" [{scope}]"
    raw = f"{detector.value}->{actuator.value}: address {key}{where}"
    return sanitize(raw, hosts=True, secrets=True).text[:160]


def rank_proposals(
    events: Iterable[FrictionEvent],
    *,
    min_sessions: int = 1,
    require_support: bool = False,
    max_evidence: int = 5,
    scope_resolver: Any = None,
    prefer: Iterable[str] = (),
) -> list[RankedProposal]:
    """Group events into patterns, score them, consolidate, return proposals best-first.

    ``prefer`` names proposal ids that already exist on the board; among equivalent
    skill/command proposals one of those keeps its id (idempotent, never a second copy of
    an applied skill).
    """
    events = list(events)
    if scope_resolver is None:  # the events' own recorded workspaces still split namesakes
        roots = {str(e.payload["project_key"]): str(e.payload["target_root"]) for e in events
                 if isinstance(e.payload.get("project_key"), str)
                 and isinstance(e.payload.get("target_root"), str)}
        scope_resolver = ScopeResolver(roots) if roots else None
    groups: dict[tuple[str, DetectorId, ActuatorId, str], list[FrictionEvent]] = defaultdict(list)
    for event in events:
        scope = grouping_scope(event, scope_resolver)
        if scope is None:
            continue
        groups[(scope, event.detector, actuator_for(event), pattern_key(event))].append(event)
    ranked: list[RankedProposal] = []
    facts: dict[str, tuple[str, int, set[str], frozenset[str], set[str]]] = {}
    for (scope, detector, actuator, key), members in groups.items():
        n = len(members)
        sessions = len(_sessions(members))
        if (actuator in SUPPORTED_ACTUATORS and detector is not D.D16 and not _is_merge(members)
                and (sessions < MIN_SUPPORT_SESSIONS or _episodes(members) < MIN_SUPPORT_EPISODES)):
            continue  # a one-off is not a reusable skill/command
        if detector is D.D16:  # valued over every session paying the always-loaded cost
            corpus = max((int(m.payload.get("corpus_sessions") or 0) for m in members),
                         default=0)
            n, sessions = max(n, corpus), max(sessions, corpus)
        tokens, turns, corrections = SAVINGS[detector]
        ctx_tokens, intrusion = ACTUATOR_COST[actuator]
        mean_sev = sum(m.severity for m in members) / n
        tokens_saved = int(tokens * n * mean_sev)
        turns_saved = round(turns * n, 3)
        corr_avoided = round(corrections * n, 3)
        precision_risk = round(1.0 / (1.0 + sessions), 4)
        intrusion_cost = round(intrusion + ctx_tokens / 1000, 4)
        value = tokens_saved / 1000 + turns_saved + 2 * corr_avoided
        score = round(value * (1 - precision_risk) - intrusion_cost, 4)
        support_ok = sessions >= min_sessions
        if require_support and not support_ok:
            continue
        target, guardrail = METRICS[detector]
        evidence: tuple[SpanRef, ...] = tuple(
            dict.fromkeys(m.span_ref for m in members if m.span_ref is not None)
        )[:max_evidence]
        proposal = Proposal(
            proposal_id=proposal_id_for(scope, detector, actuator, key),
            detector=detector,
            actuator=actuator,
            title=_title(detector, actuator, key, scope),
            opportunity_predicate=sanitize(
                f"{detector.value}[{key}] in >= {sessions} session(s)", hosts=True, secrets=True
            ).text,
            target_metric=target,
            guardrail_metric=guardrail,
            context_token_cost=ctx_tokens,
            evidence=evidence,
        )
        ranked.append(
            RankedProposal(
                proposal=proposal,
                score=score,
                tokens_saved=tokens_saved,
                turns_saved=turns_saved,
                corrections_avoided=corr_avoided,
                precision_risk=precision_risk,
                intrusion_cost=intrusion_cost,
                support_sessions=sessions,
                support_ok=support_ok,
                friction_ids=tuple(m.friction_id for m in members),
                conv_ids=tuple(sorted({m.conv_id for m in members})),
                observation_spec=build_observation_spec(
                    detector.value,
                    key,
                    [m.payload for m in members],
                    [m.task_class for m in members],
                    project_key=None if scope == "global" else scope,
                ),
            )
        )
        hints = {str(m.payload["matched_friction"]) for m in members
                 if detector is D.D16 and m.payload.get("matched_friction")}
        facts[proposal.proposal_id] = (scope, _channel(detector, key), _sessions(members),
                                       _anchors(members), hints)
    ranked = _consolidate(ranked, facts, set(prefer))
    ranked.sort(key=lambda r: (-r.score, r.proposal.proposal_id))
    return ranked


def _equivalent(a: tuple[str, int, set[str], frozenset[str], set[str]],
                b: tuple[str, int, set[str], frozenset[str], set[str]]) -> bool:
    """Same scope and family, overlapping independent sessions and a shared anchor."""
    same_family = (a[1] <= 2 and b[1] <= 2) or a[1] == b[1]
    if a[0] != b[0] or not same_family:
        return False  # a workflow skill never absorbs a recovery or checklist skill
    shared = len(a[2] & b[2])
    need = max(1, (min(len(a[2]), len(b[2])) + 1) // 2)
    return shared >= need and bool(a[3] & b[3])


def _consolidate(ranked: list[RankedProposal],
                 facts: dict[str, tuple[str, int, set[str], frozenset[str], set[str]]],
                 prefer: set[str]) -> list[RankedProposal]:
    """Fold equivalent skill proposals and redundant ``D16`` hints into one keeper."""
    by_id = {r.proposal.proposal_id: r for r in ranked}
    skills = sorted(
        (r for r in ranked if r.proposal.actuator in SUPPORTED_ACTUATORS
         and r.proposal.detector is not D.D16),
        key=lambda r: (r.proposal.proposal_id not in prefer, facts[r.proposal.proposal_id][1],
                       -r.score, r.proposal.proposal_id),
    )
    absorbed: dict[str, list[str]] = defaultdict(list)
    keepers: list[str] = []
    for r in skills:
        pid = r.proposal.proposal_id
        keeper = next((k for k in keepers if _equivalent(facts[k], facts[pid])), None)
        if keeper is None:
            keepers.append(pid)
        else:
            absorbed[keeper].append(pid)
    dropped = {pid for ids in absorbed.values() for pid in ids}
    owner_of = {fid: r.proposal.proposal_id for r in ranked if r.proposal.proposal_id
                not in dropped for fid in r.friction_ids}
    for r in ranked:
        pid = r.proposal.proposal_id
        hints = facts[pid][4]
        if r.proposal.detector is not D.D16 or not hints:
            continue  # only feature hints (customization findings stand on their own)
        owners = {owner_of[f] for f in hints if f in owner_of}
        same = [o for o in sorted(owners) if by_id[o].proposal.actuator is r.proposal.actuator]
        if r.proposal.actuator in SUPPORTED_ACTUATORS:
            dropped.add(pid)  # a hint never writes a skill: the matched proposal does
            if owners:
                absorbed[sorted(owners)[0]].append(pid)
        elif same:
            dropped.add(pid)
            absorbed[same[0]].append(pid)
    out = []
    for r in ranked:
        pid = r.proposal.proposal_id
        if pid in dropped:
            continue
        extra = tuple(sorted(absorbed.get(pid, ())))
        out.append(dataclasses.replace(r, absorbed=extra) if extra else r)
    return out


__all__ = [
    "ACTUATOR_COST",
    "DEFAULT_ACTUATOR",
    "GLOBAL_PAIRS",
    "METRICS",
    "MIN_SUPPORT_EPISODES",
    "MIN_SUPPORT_SESSIONS",
    "SAVINGS",
    "RankedProposal",
    "actuator_for",
    "grouping_scope",
    "pattern_key",
    "proposal_id_for",
    "proposal_id_for_event",
    "rank_proposals",
    "scope_of",
]
