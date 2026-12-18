"""Pillar 4 Tier-0 utilization engine: features, detectors D1-D16, scoring, evaluation.

Everything here is deterministic and stdlib-only (zero LLM calls).
"""

from aitopsy.utilization.benchmarks import (
    BenchmarkReport,
    ReplayCase,
    mine_replay_cases,
    score_replay,
)
from aitopsy.utilization.detectors import (
    ALL_DETECTORS,
    DetectorContext,
    FeatureHint,
    FrictionKind,
    RulePredicate,
    Thresholds,
    run_detectors,
)
from aitopsy.utilization.evaluator import LoopDecision, LoopPolicy, decide, run_loop, step
from aitopsy.utilization.features import Session, SessionFeatures, extract_features, tier0_metrics
from aitopsy.utilization.rule_sources import predicates_from_text, rule_id_for
from aitopsy.utilization.scoring import RankedProposal, actuator_for, rank_proposals
from aitopsy.utilization.tier1_bridge import (
    fuse_tier1_events,
    load_board_sessions,
    load_workspace_rule_predicates,
    tier1_records,
)

__all__ = [
    "ALL_DETECTORS",
    "BenchmarkReport",
    "DetectorContext",
    "FeatureHint",
    "FrictionKind",
    "LoopDecision",
    "LoopPolicy",
    "RankedProposal",
    "ReplayCase",
    "RulePredicate",
    "Session",
    "SessionFeatures",
    "Thresholds",
    "actuator_for",
    "decide",
    "extract_features",
    "fuse_tier1_events",
    "load_board_sessions",
    "load_workspace_rule_predicates",
    "mine_replay_cases",
    "predicates_from_text",
    "rank_proposals",
    "rule_id_for",
    "run_detectors",
    "run_loop",
    "score_replay",
    "step",
    "tier0_metrics",
    "tier1_records",
]
