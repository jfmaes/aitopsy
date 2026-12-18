"""Accountable Map/Fold/Compile pipeline over the SQLite blackboard.

Public contract (used by ``aitopsy`` commands and golden tests):

* :func:`plan_run` — Stage-0 ingest + frozen denominator + work packs.
* :func:`execute_run` — Map -> audit -> Fold -> Store-Diff -> Compile -> outbox -> verify.
* :func:`claim_work` / :func:`submit_work` / :func:`release_work` — pull-queue interface
  for external workers (egress-gated by ``inference.worker_lane``).
* :func:`resolve_caps` / :class:`BudgetCaps` — token/USD budgets and pilot sampling.
* :func:`verify_state` — invariants ``I1``-``I13`` (``quick`` or ``all``).
* :func:`run_tier0_report` / :func:`resolve_span_for_show` — zero-LLM report and
  ``aitopsy show <span_ref>``.
"""

from aitopsy.pipeline.audit import audit_status, heuristic_judge, run_false_negative_audit
from aitopsy.pipeline.budget import BudgetCaps, resolve_caps
from aitopsy.pipeline.compile import artifact_document, compile_run, run_tier0_report
from aitopsy.pipeline.fold import fold_project, fold_run
from aitopsy.pipeline.ingest import (
    IngestResult,
    discovery_roots,
    ingest,
    open_run_projection,
    projection_path,
    resolve_span_for_show,
)
from aitopsy.pipeline.pack_builder import PRESETS, build_packs, challenge_for, first_words
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.runner import (
    claim_work,
    execute_run,
    plan_run,
    release_work,
    submit_work,
    verify_state,
)
from aitopsy.pipeline.store_diff import DiffVerdict, classify_claim, run_store_diff
from aitopsy.pipeline.triage import UnitView, freeze_and_seed, load_view, score_view, top_terms
from aitopsy.pipeline.validators import Validation, validate_submission
from aitopsy.pipeline.verify import CHECKS, LEVELS, verify_invariants

__all__ = [
    "CHECKS",
    "LEVELS",
    "PRESETS",
    "BudgetCaps",
    "DiffVerdict",
    "IngestResult",
    "UnitView",
    "Validation",
    "artifact_document",
    "audit_status",
    "build_packs",
    "challenge_for",
    "claim_work",
    "classify_claim",
    "compile_run",
    "discovery_roots",
    "execute_run",
    "first_words",
    "fold_project",
    "fold_run",
    "freeze_and_seed",
    "heuristic_judge",
    "ingest",
    "load_view",
    "open_run_projection",
    "parse_data_block",
    "plan_run",
    "projection_path",
    "release_work",
    "resolve_caps",
    "resolve_span_for_show",
    "run_false_negative_audit",
    "run_store_diff",
    "run_tier0_report",
    "score_view",
    "submit_work",
    "top_terms",
    "validate_submission",
    "verify_invariants",
    "verify_state",
]
