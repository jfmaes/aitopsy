"""Stage-0 evidence normalization: authorship, lineage, compaction, episodes, projection."""

from aitopsy.evidence.authorship import (
    AuthorshipResult,
    InjectedSpan,
    MessageEnvelope,
    backstop_hashes,
    block_hash,
    classify,
)
from aitopsy.evidence.compaction import CompactedOutput, compact_tool_output, error_signature
from aitopsy.evidence.episodes import (
    make_span_ref,
    segment_conversation,
    span_for_substring,
    split_episodes,
)
from aitopsy.evidence.lineage import (
    ConversationSummary,
    DuplicateDisposition,
    ObservedTurn,
    ThreadInfo,
    collapse_occurrences,
    detect_duplicate_conversations,
    fold_subagent_threads,
)
from aitopsy.evidence.lineage_links import LinkNode, compatible, plan_sessions
from aitopsy.evidence.normalize import (
    NormalizedBatch,
    NormalizedConversation,
    RawConversation,
    RawTurn,
    assign_compartment,
    normalize_batch,
)
from aitopsy.evidence.projection import (
    open_projection,
    project_batch,
    project_conversation,
    resolve_span_ref,
    resolve_span_single_compartment,
    search,
)
from aitopsy.evidence.provenance import project_key_for_path, unknown_compartment

__all__ = [
    "AuthorshipResult",
    "CompactedOutput",
    "ConversationSummary",
    "DuplicateDisposition",
    "InjectedSpan",
    "LinkNode",
    "MessageEnvelope",
    "NormalizedBatch",
    "NormalizedConversation",
    "ObservedTurn",
    "RawConversation",
    "RawTurn",
    "ThreadInfo",
    "assign_compartment",
    "backstop_hashes",
    "block_hash",
    "classify",
    "collapse_occurrences",
    "compact_tool_output",
    "compatible",
    "detect_duplicate_conversations",
    "error_signature",
    "fold_subagent_threads",
    "make_span_ref",
    "normalize_batch",
    "open_projection",
    "plan_sessions",
    "project_batch",
    "project_conversation",
    "project_key_for_path",
    "resolve_span_ref",
    "resolve_span_single_compartment",
    "search",
    "segment_conversation",
    "span_for_substring",
    "split_episodes",
    "unknown_compartment",
]
