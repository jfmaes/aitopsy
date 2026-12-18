"""Unambiguous chronological Fold prefix for large projects (model-assisted runs).

Before a model is asked to fold a large project, the kernel folds the leading run of
candidates whose outcome needs no judgement: an atomic ``ADD_DECISION`` for a new fact, a
``NOOP`` for a candidate that is the ``SAME`` as an active decision of its compartment, and
``OPEN_MYSTERY``. It uses the exact procedure of
:func:`~aitopsy.pipeline.fold_fastpath.deterministic_op`, so the prefix can never decide
differently from the deterministic folder. The prefix stops at the first candidate that
would supersede, resolve a mystery, restate history or concern a profile fact, leaving it
to the bounded model batch (re-validated by the kernel) or the deterministic folder.

Every fact keeps its own decision record: consecutive same-session facts are no longer
concatenated into one multi-bullet record, so a later correction of one setting supersedes
that setting alone.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from aitopsy.domain.artifact import FoldOpKind
from aitopsy.pipeline.fold_checks import enrich
from aitopsy.pipeline.fold_fastpath import RESOLVE_RE, apply_in_memory, deterministic_op
from aitopsy.pipeline.fold_index import FoldIndex
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.injection import content_words

_SAFE = frozenset({FoldOpKind.ADD_DECISION.value, FoldOpKind.OPEN_MYSTERY.value})


def fast_prefix_ops(
    cands: Sequence[Any],
    decisions: Sequence[Any],
    mysteries: Sequence[Any],
    dec_meta: Mapping[str, Any],
    by_id: Mapping[str, sqlite3.Row],
    *,
    max_ops: int = 2048,
    lookahead: int = 64,
    index: FoldIndex | None = None,
) -> list[dict[str, Any]]:
    """Fold the unambiguous leading candidates (``index`` is updated in place when given)."""
    del lookahead
    decs, myss, meta = list(decisions), list(mysteries), dict(dec_meta)
    work = index if index is not None else FoldIndex(decs)
    ops: list[dict[str, Any]] = []
    for row in cands[:max_ops]:
        claim = str(row["claim"])
        if identity_claim(claim):
            break  # leave profile facts to the exact, single-candidate path
        if RESOLVE_RE.search(claim) and _may_resolve(claim, myss):
            break  # a possible resolution is a judgement call
        op = deterministic_op(row, decs, myss, dec_meta=meta, index=work)
        safe = op["kind"] in _SAFE or (op["kind"] == FoldOpKind.NOOP.value
                                       and op.get("target_id") and not op.get("reason"))
        if not safe:
            break
        op = enrich(op, by_id)
        apply_in_memory(op, decs, myss, meta, index=work,
                        rows=[by_id[c] for c in op["candidate_ids"] if c in by_id])
        ops.append(op)
    return ops


def _may_resolve(claim: str, mysteries: Sequence[Any]) -> bool:
    words = content_words(claim)
    for m in mysteries:
        other = content_words(str(m["question"]))
        if words and other and len(words & other) / len(words | other) >= 0.30:
            return True
    return False


__all__ = ["fast_prefix_ops"]
