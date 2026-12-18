"""Fold inputs withdrawn after their Map commit (``R1`` Project Fold).

Map never shows withdrawn evidence to a worker (:mod:`aitopsy.pipeline.withdrawal`), but a
candidate committed *before* its evidence was withdrawn still reaches the Fold, and so does
the context a Fold request shows a proposer. :class:`FoldGate` answers, from the board as it
is now, which of one project's Fold inputs are withheld:

* a **candidate** that cites a turn withheld now (a suppressed range or conversation, a turn
  a suppressed decision or artifact cites, a verbatim echo of withdrawn words), whose own
  claim, quote or rationale copies withdrawn words of its conversation, or whose
  conversation or pinned project is restricted under the live policy;
* a **context record** (an active decision or open mystery a request would show) that
  cites such evidence, copies withdrawn words of a conversation it cites, or cites a
  conversation restricted now.

A withheld candidate is folded as history only (:func:`held_op`: a targetless ``NOOP`` that
records just its id and ``reason = withdrawn_before_fold``). It never reaches a proposer,
never supersedes, merges into, opens or resolves anything, and nothing is compiled from it.
A withheld context record stays on the board for the deterministic folder (which sees
exactly what ``active_decisions`` shows) but is never put into a proposer request.

Answers hold for one Fold state load (:meth:`FoldGate.reset` once the suppression tables or
the Fold log moved). Which conversations have any withdrawal is read in indexed batches,
their blocks and restriction once per load, and echo fingerprints through the shared,
budgeted cache of :mod:`aitopsy.pipeline.withdrawal`. Without a projection the echo rule
cannot be evaluated, so anything citing a conversation with a withdrawal is withheld
(failing closed). Paraphrase is not detected (the same limit as Map).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from aitopsy.board import withdrawal_copies
from aitopsy.domain.artifact import FoldOpKind
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import UsageError
from aitopsy.pipeline import withdrawal
from aitopsy.policy.restricted import RestrictedMatcher

WITHDRAWN_REASON = "withdrawn_before_fold"
_OWN_TEXT = ("claim", "quote", "rationale")


def held_op(candidate_id: str) -> dict[str, Any]:
    """History-only Fold op of a withheld candidate: its id and the reason, nothing else."""
    return {"kind": FoldOpKind.NOOP.value, "candidate_ids": [str(candidate_id)],
            "span_refs": [], "text": None, "target_id": None, "new_id": None,
            "reason": WITHDRAWN_REASON}


def recorded_held(conn: sqlite3.Connection, run_id: str) -> set[str]:
    """Candidates ``run_id`` folded as withdrawn history (so a refold reproduces the run)."""
    out: set[str] = set()
    for (raw,) in conn.execute(
        "SELECT payload_json FROM project_folds WHERE run_id = ? AND op_kind = 'NOOP' "
        "AND target_id IS NULL", (run_id,),
    ):
        try:
            payload = json.loads(raw or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("reason") == WITHDRAWN_REASON:
            out.update(str(c) for c in payload.get("candidate_ids") or () if c)
    return out


def _get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def _refs(raw: Any) -> list[str] | None:
    """Span refs of a ``span_refs_json`` value (``None``: unreadable)."""
    if raw is None or raw == "":
        return []
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list):
        return None
    return [str(r) for r in value if r]


class FoldGate:
    """Which Fold inputs of one project are withheld now (one Fold state load).

    ``matcher`` (with ``planned``, the restricted-policy fingerprint the run was planned
    under) applies the live restricted-workspace policy; ``held`` names candidates already
    known to be withheld, as when a refold reproduces a recorded run.
    """

    def __init__(self, conn: sqlite3.Connection, proj: sqlite3.Connection | None = None, *,
                 matcher: RestrictedMatcher | None = None, planned: str | None = None,
                 held: Iterable[str] = ()) -> None:
        self.conn, self.proj, self.matcher, self.planned = conn, proj, matcher, planned
        self.fixed = frozenset(str(c) for c in held)
        self.reset()

    def reset(self) -> None:
        """Forget every answer (the suppression tables or the Fold log moved)."""
        counts = withdrawal.stamp(self.conn)
        self.withdrawals = bool(counts) and any(counts[0::2])  # any suppression row at all
        self._known: set[str] = set()  # conversations whose withdrawal state is loaded
        self._blocked: dict[str, withdrawal.ConvWithdrawal] = {}
        self._revisions: dict[str, str | None] = {}
        self._restricted: dict[str, bool] = {}
        self._keys: dict[str, bool] = {}
        self._records: dict[tuple[str, str], bool] = {}

    @property
    def idle(self) -> bool:
        """Nothing can be withheld: no withdrawal, no live policy, no recorded hold."""
        return not self.withdrawals and self.matcher is None and not self.fixed

    def prime(self, convs: Iterable[Any]) -> None:
        """Learn in indexed batches which of ``convs`` carry any withdrawal."""
        if not self.withdrawals:
            return
        todo = {str(c) for c in convs if c} - self._known
        if not todo:
            return
        # A writer transaction cannot retain a shared cache across a rollback.
        # Read the branch relationships once for this batch and discard the view
        # at the end of the call. A subsequent batch can observe a new withdrawal.
        copies = withdrawal_copies.view(self.conn)
        for conv in withdrawal.conversations_with_blocks(self.conn, todo, copies=copies):
            self._blocked[conv] = withdrawal.for_conversation(self.conn, conv, copies=copies)
        self._known |= todo

    def candidate(self, row: Any) -> bool:
        """``row`` (a Fold candidate) is neither folded as knowledge nor shown to a proposer."""
        if str(_get(row, "candidate_id")) in self.fixed:
            return True
        if self.idle:
            return False
        if self._restricted_key(_get(row, "project_key")):
            return True
        texts = [str(_get(row, key) or "") for key in _OWN_TEXT]
        return self._held([_get(row, "span_ref")], [_get(row, "conv_id")], texts)

    def record(self, kind: str, record_id: Any, refs_json: Any, text: Any,
               convs: Iterable[Any] = ()) -> bool:
        """A context record (``decision`` or ``mystery``) a proposer may not be shown."""
        if self.idle:
            return False
        key = (kind, str(record_id))
        got = self._records.get(key)
        if got is None:
            refs = _refs(refs_json)
            got = (refs is None and self.withdrawals) or self._held(
                refs or [], list(convs), [str(text or "")])
            self._records[key] = got
        return got

    def prime_records(self, records: Iterable[Mapping[str, Any]],
                      convs_key: str | None = None) -> None:
        """Batch the withdrawal lookups of every conversation ``records`` cite."""
        if not self.withdrawals:
            return
        found: set[str] = set()
        for record in records:
            for raw in _refs(record.get("span_refs_json")) or ():
                conv = _conv_of(raw)
                if conv:
                    found.add(conv)
            if convs_key:
                found.update(str(c) for c in record.get(convs_key) or () if c)
        self.prime(found)

    # -- internals ----------------------------------------------------------------------
    def _restricted_key(self, key: Any) -> bool:
        """The candidate's pinned project key names a restricted workspace now."""
        if self.matcher is None or not key:
            return False
        got = self._keys.get(str(key))
        if got is None:
            got = self._keys[str(key)] = bool(self.matcher.match_key(str(key)))
        return got

    def _restricted_now(self, conv: str) -> bool:
        if self.matcher is None:
            return False
        got = self._restricted.get(conv)
        if got is None:
            got = withdrawal.restricted_now(self.conn, self.proj, conv, self.matcher,
                                            planned=self.planned) is not None
            self._restricted[conv] = got
        return got

    def _revision(self, conv: str) -> str | None:
        if conv not in self._revisions:
            self._revisions[conv] = withdrawal.revision_of(self.conn, conv)
        return self._revisions[conv]

    def _held(self, refs: Sequence[Any], convs: Iterable[Any], texts: Sequence[str]) -> bool:
        spans: list[SpanRef] = []
        for raw in refs:
            if not raw:
                continue
            try:
                spans.append(SpanRef.parse(str(raw)))
            except (UsageError, ValueError, TypeError, AttributeError):
                if self.withdrawals:
                    return True  # an unreadable citation is never vouched for
        names = sorted({s.conv_id for s in spans} | {str(c) for c in convs if c})
        if any(self._restricted_now(conv) for conv in names):
            return True
        if not self.withdrawals:
            return False
        self.prime(names)
        for conv in names:
            found = self._blocked.get(conv)
            if found is None or found.empty:
                continue
            if found.whole:
                return True
            mine = [s for s in spans if s.conv_id == conv]
            if any(found.covers(t) for s in mine for t in range(s.turn_start, s.turn_end + 1)):
                return True
            if self.proj is None:
                return True  # echoes cannot be ruled out without the text
            rows = [r for s in mine
                    for r in withdrawal.projection_rows(self.proj, conv, s.turn_start, s.turn_end)]
            # The record's own words are checked as extra rows no block covers, under the
            # same echo rule (ECHO_TOKENS-word runs, whole short passages) as its turns.
            rows += [(-1 - i, "assistant", text, "text")
                     for i, text in enumerate(texts) if text and text.strip()]
            if rows and withdrawal.withheld_turns(
                    self.conn, self.proj, conv, rows, revision=self._revision(conv),
                    withdrawal=found).turns:
                return True
        return False


def _conv_of(raw: str) -> str | None:
    try:
        return SpanRef.parse(str(raw)).conv_id
    except (UsageError, ValueError, TypeError, AttributeError):
        return None


__all__ = ["WITHDRAWN_REASON", "FoldGate", "held_op", "recorded_held"]
