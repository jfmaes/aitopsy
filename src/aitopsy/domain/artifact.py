"""Synthesis contracts: Map claims, Project Fold operations, and compiled artifacts.

A Map quote is an excerpt of ``MIN_QUOTE_WORDS``-``MAX_QUOTE_WORDS`` words. The one
supported extension is a *whole sentence*: a complete visible sentence of more than
``MAX_QUOTE_WORDS`` and at most ``MAX_VERBATIM_WORDS`` words (``MAX_VERBATIM_CHARS``
characters) whose claim repeats it exactly, so a qualification ("only when", "until",
"except") that grounds the claim is never clipped. :data:`VERBATIM_KINDS` lists the
authors and claim kinds it may serve; :mod:`aitopsy.pipeline.whole_sentence` holds the
complete contract the Map validator enforces.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.domain.policy import PrivacyLane

MAX_CLAIM_WORDS = 40
MIN_QUOTE_WORDS = 8
MAX_QUOTE_WORDS = 20
MAX_VERBATIM_WORDS = 40
MAX_VERBATIM_CHARS = 420
# Who may be quoted by a whole sentence, and as which claim kinds: the user's own typed
# statement, rule or preference, or an assistant's technical observation. Never pasted
# text, tool output, peer agents, workflows, skills, hooks, patches or templates.
VERBATIM_KINDS: Mapping[str, frozenset[str]] = MappingProxyType({
    AuthorKind.HUMAN_TYPED.value: frozenset({"knowledge_doc", "memory_map", "rule",
                                             "preference"}),
    AuthorKind.ASSISTANT.value: frozenset({"knowledge_doc", "memory_map"}),
})
MAX_SYNTHESIZED_CODE_SHARE = 0.20
_WORD_CHAR = re.compile(r"[^\W_]")


def verbatim_words(text: str) -> int:
    """Space-separated words of ``text`` holding a letter or digit (punctuation never counts)."""
    return sum(1 for word in text.split() if _WORD_CHAR.search(word))


def whole_sentence_budget(claim: str, quote: str) -> bool:
    """The size of a whole-sentence quote, whose claim repeats it exactly.

    Surrounding whitespace aside, ``claim == quote``, with more than ``MAX_QUOTE_WORDS``
    and at most ``MAX_VERBATIM_WORDS`` words (each holding a letter or digit) and at most
    ``MAX_VERBATIM_CHARS`` characters. Being one complete visible sentence by an eligible
    author is checked against the source by the Map validator.
    """
    text = quote.strip()
    return (claim.strip() == text and len(text) <= MAX_VERBATIM_CHARS
            and len(text.split()) <= MAX_VERBATIM_WORDS
            and verbatim_words(text) > MAX_QUOTE_WORDS)


class ArtifactKind(StrEnum):
    KNOWLEDGE_DOC = "knowledge_doc"
    SKILL = "skill"
    WORKFLOW = "workflow"
    HOOK = "hook"
    RULE = "rule"
    PROMPT_TEMPLATE = "prompt_template"
    MEMORY_MAP = "memory_map"
    CONFIG_PATCH = "config_patch"


class TaskClass(StrEnum):
    BUGFIX = "bugfix"
    FEATURE = "feature"
    REFACTOR = "refactor"
    RESEARCH = "research"
    OPS = "ops"
    DATA = "data"
    WRITING = "writing"
    TRIVIAL_QA = "trivial_qa"
    PLANNING = "planning"
    OTHER = "other"


class CorrectionType(StrEnum):
    MISREAD_INTENT = "MISREAD_INTENT"
    WRONG_ENV_ASSUMPTION = "WRONG_ENV_ASSUMPTION"
    FALSE_DONE = "FALSE_DONE"
    HALLUCINATED_API = "HALLUCINATED_API"
    SCOPE_CREEP = "SCOPE_CREEP"
    STYLE_VIOLATION = "STYLE_VIOLATION"
    RULE_VIOLATION = "RULE_VIOLATION"
    TOOL_MISUSE = "TOOL_MISUSE"
    OTHER = "OTHER"


@dataclass(frozen=True, slots=True)
class CandidateClaim:
    """Map output: a short, anchored claim plus its verbatim quote."""

    candidate_id: str
    run_id: str
    conv_id: str
    segment_idx: int
    kind: ArtifactKind
    claim: str
    quote: str
    span_ref: SpanRef
    anchors: tuple[str, ...] = ()
    task_class: TaskClass | None = None
    correction: CorrectionType | None = None
    project_key: str | None = None
    ts: str | None = None
    # Wave 5 routing hints: the Map worker's recommended egress lane and bucket.
    recommended_lane: str | None = None
    bucket: str | None = None
    sensitivity_reason: str | None = None

    def word_budget_ok(self) -> bool:
        from aitopsy.policy.identity import direct_self_report, identity_claim

        quote_words = len(self.quote.split())
        if self.recommended_lane == "private" and identity_claim(self.claim):
            return (len(self.quote) <= 300 and quote_words <= MAX_CLAIM_WORDS
                    and direct_self_report(self.claim, self.quote, self.quote))
        kind = str(getattr(self.kind, "value", self.kind))
        if (not identity_claim(self.claim)
                and any(kind in kinds for kinds in VERBATIM_KINDS.values())
                and whole_sentence_budget(self.claim, self.quote)):
            return True
        return (
            len(self.claim.split()) <= MAX_CLAIM_WORDS
            and MIN_QUOTE_WORDS <= quote_words <= MAX_QUOTE_WORDS
        )


class FoldOpKind(StrEnum):
    ADD_DECISION = "ADD_DECISION"
    SUPERSEDE = "SUPERSEDE"
    OPEN_MYSTERY = "OPEN_MYSTERY"
    RESOLVE_MYSTERY = "RESOLVE_MYSTERY"
    NOOP = "NOOP"


@dataclass(frozen=True, slots=True)
class FoldOp:
    """Append-only Project Fold operation (``R1``)."""

    project_key: str
    seq: int
    kind: FoldOpKind
    target_id: str | None = None
    new_id: str | None = None
    text: str | None = None
    candidate_ids: tuple[str, ...] = ()
    span_refs: tuple[SpanRef, ...] = ()


class DecisionStatus(StrEnum):
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    decision_id: str
    project_key: str
    statement: str
    status: DecisionStatus = DecisionStatus.ACTIVE
    superseded_by: str | None = None
    span_refs: tuple[SpanRef, ...] = ()


@dataclass(frozen=True, slots=True)
class OpenMystery:
    mystery_id: str
    project_key: str
    question: str
    resolved_by: str | None = None
    span_refs: tuple[SpanRef, ...] = ()

    @property
    def is_open(self) -> bool:
        return self.resolved_by is None


class ArtifactStatus(StrEnum):
    DRAFT = "DRAFT"
    VERIFIED = "VERIFIED"
    PUBLISHED = "PUBLISHED"
    RETRACTED = "RETRACTED"
    ARCHIVED = "ARCHIVED"


@dataclass(frozen=True, slots=True)
class Artifact:
    artifact_id: str
    kind: ArtifactKind
    title: str
    body_hash: str
    lane: PrivacyLane
    status: ArtifactStatus = ArtifactStatus.DRAFT
    version: int = 1
    evidence: tuple[SpanRef, ...] = ()
    synthesized_code_share: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    bucket: str | None = None
    project_key: str | None = None

    def within_synthesis_cap(self) -> bool:
        return self.synthesized_code_share <= MAX_SYNTHESIZED_CODE_SHARE


__all__ = [
    "MAX_CLAIM_WORDS",
    "MAX_QUOTE_WORDS",
    "MAX_SYNTHESIZED_CODE_SHARE",
    "MAX_VERBATIM_CHARS",
    "MAX_VERBATIM_WORDS",
    "MIN_QUOTE_WORDS",
    "VERBATIM_KINDS",
    "Artifact",
    "ArtifactKind",
    "ArtifactStatus",
    "CandidateClaim",
    "CorrectionType",
    "DecisionRecord",
    "DecisionStatus",
    "FoldOp",
    "FoldOpKind",
    "OpenMystery",
    "TaskClass",
    "verbatim_words",
    "whole_sentence_budget",
]
