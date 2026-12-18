"""What a shared ``aitopsy report`` (JSON and HTML) may show.

A report is a file the operator can pass on, so every branch is filtered *before* it is
rendered, against the operator's actual configuration (``--config``). Nothing here writes.

* **Restrictions** -- ``[privacy].restricted_terms`` plus the floor, through the shared
  :class:`~aitopsy.policy.restricted.RestrictedMatcher`. A project whose key names a
  restricted workspace, or whose conversations recorded one (path tokens, linked worktree,
  git remote), contributes nothing: no key, name, path, decision, question, prompt,
  proposal or customization finding. The conversation table is read once and every
  distinct workspace is judged once, so a large run pays per workspace, never per
  conversation or event. A restricted directory is never handed to a scanner
  (:func:`~aitopsy.utilization.board_sessions.scan_roots`), and any remaining text naming
  a confidential term, a restricted path or a restricted project key is withheld
  (:meth:`ReportView.scrub`, the last line of defence after the per-branch filters).
* **Withdrawals** -- the shared :class:`~aitopsy.mcp.guard.EvidenceGuard`, loaded fresh for
  every report: whole conversations, overlapping turn ranges, exact refs and evidence
  digests, target tombstones; plus its concealment rule (reasoning, ``meta``, hidden,
  truncated or unknown turns).
* **Proof** (:class:`KnowledgeProof`) -- an active decision is shown as current fact, and an
  open question as open, only when every SpanRef it cites belongs to its own project and
  resolves as frozen by the run whose fold op cited it
  (:func:`~aitopsy.evidence.grounding.cited_span`: digest-checked pins, never live edited
  text) to quotable, undisputed evidence that still supports the text under the shared
  support policy (:func:`~aitopsy.evidence.grounding.grounded_statement`; an open question
  through :func:`~aitopsy.policy.support.check_support` with ``allow_question``, as the
  fold checks it). The text must equal the fold op that minted it and be neither personal
  (:func:`~aitopsy.utilization.eligibility.personal_text`, a ``personal`` bucket) nor a
  legacy row without a fold record. A shown decision carries its honest tier
  (:func:`~aitopsy.pipeline.provenance.evidence_tier`): a supported paraphrase of typed
  turns is ``chat_extract``, never ``human_verified``.

An ineligible row is *withheld*: counted under one fixed reason code (:data:`REASONS`),
never quoted, and never deleted, re-labelled or re-statused on the board.

The same proof serves a bound one-project reader (the MCP briefing): :class:`GuardScope`
answers the scope questions by point lookups of the conversations a row cites (never the
whole conversation table), and ``strict`` proof additionally needs the fold op to record
the exact text and a run pin for every citation (no legacy live fallback).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from aitopsy.board.outbox import decision_artifact_id
from aitopsy.board.suppressions import WHOLE_CONVERSATION
from aitopsy.errors import AitopsyError, InvariantError, PolicyBlockedError
from aitopsy.mcp.guard import (
    WORKSPACE_KEYS,
    EvidenceGuard,
    conversation_sources,
    metadata_workspaces,
    names_restricted,
    parse_ref,
    superseded_maps,
)
from aitopsy.policy.restricted import RestrictedMatcher

WITHDRAWN = "withdrawn"  # suppressed or tombstoned evidence, or a restricted conversation
OUT_OF_SCOPE = "out_of_scope"  # cites another project's conversation
HIDDEN = "hidden"  # cites reasoning, meta, hidden, truncated, unknown or tool/system turns
PERSONAL = "personal"  # a personal statement (identity, biography, personal bucket)
UNPROVEN = "unproven"  # no citation, fold record, pin or projection to prove it with
MISMATCHED = "mismatched"  # evidence or statement no longer equal what was cited/folded
DISPUTED = "disputed"  # a typed correction disputes the cited turn
UNSUPPORTED = "unsupported"  # the evidence does not state it (values, polarity, outcome)
REASONS = (WITHDRAWN, OUT_OF_SCOPE, HIDDEN, PERSONAL, UNPROVEN, MISMATCHED, DISPUTED,
           UNSUPPORTED)
WITHHELD_TEXT = "[withheld]"
SHOWN = 20  # rows listed per project and kind (unchanged)
EXAMINED = 200  # rows examined per project and kind to fill them (bounded proof work)

_HIDDEN_RULES = frozenset({"grounding.thinking", "grounding.multi_turn", "grounding.source"})


def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def _refs(raw: Any) -> list[str] | None:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    return value


def _payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(slots=True)
class ReportView:
    """Restrictions and withdrawals for one report of one board (load once per report)."""

    conn: sqlite3.Connection
    guard: EvidenceGuard
    objects_dir: Path | None = None
    withheld: Counter[str] = field(default_factory=Counter)
    _convs: dict[str, tuple[str | None, bool]] | None = None
    _restricted_projects: set[str] = field(default_factory=set)
    _keys: dict[str, bool] = field(default_factory=dict)
    _texts: dict[str, bool] = field(default_factory=dict)
    _proposals: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def load(cls, conn: sqlite3.Connection, config: Any = None,
             objects_dir: str | Path | None = None) -> ReportView:
        """The operator's own restrictions (``config``) and every withdrawal recorded now."""
        return cls(conn, EvidenceGuard.load(conn, config, ""),
                   Path(objects_dir) if objects_dir else None)

    @property
    def matcher(self) -> RestrictedMatcher:
        return self.guard.matcher

    # -- workspaces, conversations, projects ---------------------------------------------
    def _conversations(self) -> dict[str, tuple[str | None, bool]]:
        """Only local stores can direct a report to inspect a checkout's git identity."""
        if self._convs is None:
            found: dict[str, tuple[str | None, bool]] = {}
            for conv, project, raw, trusted in conversation_sources(self.conn):
                spaces = metadata_workspaces(raw)
                blocked = spaces is None or any(
                    self.guard.workspace_blocked(s, trusted) for s in spaces)
                found[conv] = (project, blocked)
                if project and blocked and spaces is not None:
                    self._restricted_projects.add(project)
            self._convs = found
        return self._convs

    def key_restricted(self, key: Any) -> bool:
        if not key:
            return False
        text = str(key)
        known = self._keys.get(text)
        if known is None:
            known = self._keys[text] = bool(self.matcher.match_key(text))
        return known

    def conversation_project(self, conv_id: str) -> str | None:
        return self._conversations().get(conv_id, (None, False))[0]

    def conversation_restricted(self, conv_id: str) -> bool:
        project, blocked = self._conversations().get(conv_id, (None, False))
        return self.key_restricted(project) or blocked

    def conversation_hidden(self, conv_id: str) -> bool:
        """Suppressed as a whole conversation, or restricted (its project or a workspace).

        The same rule as :meth:`EvidenceGuard.conversation_blocked`, with every recorded
        workspace field and its git identity judged as well, once per distinct workspace.
        """
        ranges = self.guard.index.ranges.get(conv_id, ())
        return any(a == WHOLE_CONVERSATION for a, _ in ranges) or self.conversation_restricted(
            conv_id)

    def project_hidden(self, project_key: Any) -> bool:
        """A restricted key, or a project whose conversations recorded a restricted workspace."""
        if not project_key:
            return False
        key = str(project_key)
        self._conversations()
        return self.key_restricted(key) or key in self._restricted_projects

    # -- evidence ------------------------------------------------------------------------
    def refs_withdrawn(self, refs: Iterable[str]) -> bool:
        """Malformed, suppressed (range overlap, whole conversation, ref, digest) or restricted."""
        cited = list(refs)
        if self.guard.refs_blocked(self.conn, cited):
            return True
        return any(span is None or self.conversation_hidden(span.conv_id)
                   for span in map(parse_ref, cited))

    def refs_concealed(self, refs: Iterable[str]) -> bool:
        """Some cited turn is reasoning, ``meta``, hidden, truncated or unknown."""
        return self.guard.refs_hidden(self.conn, list(refs))

    # -- text ----------------------------------------------------------------------------
    def text_hit(self, value: Any) -> bool:
        """Text naming a confidential term, a restricted path or a restricted project key."""
        text = value if isinstance(value, str) else ""
        if not text.strip():
            return False
        known = self._texts.get(text)
        if known is None:
            known = self._texts[text] = names_restricted(self.matcher, text, self.key_restricted)
        return known

    def value_hit(self, value: Any, _depth: int = 0) -> bool:
        """Any key or text inside a JSON-like value is a :meth:`text_hit`."""
        if isinstance(value, str):
            return self.text_hit(value)
        if _depth > 16:
            return True  # implausibly deep: never shown
        if isinstance(value, Mapping):
            return any(self.text_hit(k) or self.value_hit(v, _depth + 1)
                       for k, v in value.items())
        if isinstance(value, list | tuple | set | frozenset):
            return any(self.value_hit(v, _depth + 1) for v in value)
        return False

    # -- proposals -----------------------------------------------------------------------
    def proposal_hidden(self, row: sqlite3.Row, proposals: Any) -> bool:
        """Withdrawn (:class:`~aitopsy.utilization.proposal_guard.ProposalGuard`) or about a
        restricted workspace: its project, title or predicate, a cited or member conversation,
        a member's recorded payload (target roots, paths, claims) or its cached patch."""
        pid = str(row["proposal_id"])
        known = self._proposals.get(pid)
        if known is None:
            known = not proposals.visible(row) or self._restricted_proposal(row, proposals)
            self._proposals[pid] = known
        return known

    def _restricted_proposal(self, row: sqlite3.Row, proposals: Any) -> bool:
        keys = set(row.keys())
        if "project_key" in keys and self.project_hidden(row["project_key"]):
            return True
        if any(self.text_hit(row[k]) for k in ("title", "opportunity_predicate") if k in keys):
            return True
        for raw in _refs(row["evidence_json"]) or ():
            span = parse_ref(raw)
            if span is None or self.conversation_hidden(span.conv_id):
                return True
        for member in proposals.members(row):
            if self.conversation_hidden(str(member["conv_id"])) or self.value_hit(
                _payload(member["payload_json"])
            ):
                return True
        patch = row["patch_hash"] if "patch_hash" in keys else None
        return bool(patch) and self.value_hit(self._patch(str(patch)))

    def _patch(self, digest: str) -> Any:
        from aitopsy.board.objects import ObjectStore

        try:
            return ObjectStore(self.conn, overflow_dir=self.objects_dir).get_json(digest)
        except Exception:  # a missing patch is never shown or applied from a report
            return None

    # -- output --------------------------------------------------------------------------
    def drop(self, count: int = 1) -> None:
        """Record ``count`` restricted entries a branch left out."""
        if count > 0:
            self.withheld["entries"] += count

    def scrub(self, value: Any) -> Any:
        """``value`` with every entry keyed by, and every text naming, a restricted workspace
        or confidential term withheld (after the per-branch filters, before rendering)."""
        if isinstance(value, str):
            if self.text_hit(value):
                self.drop()
                return WITHHELD_TEXT
            return value
        if isinstance(value, Mapping):
            out: dict[Any, Any] = {}
            for key, item in value.items():
                if isinstance(key, str) and self.text_hit(key):
                    self.drop()
                    continue
                out[key] = self.scrub(item)
            return out
        if isinstance(value, list | tuple):
            return [self.scrub(item) for item in value]
        return value

    def summary(self) -> dict[str, int]:
        """Counts only: restricted projects and entries this report left out."""
        return {"restricted_projects": int(self.withheld["projects"]),
                "restricted_entries": int(self.withheld["entries"])}


@dataclass(frozen=True, slots=True)
class _Fold:
    origin: str | None  # the run whose fold op minted the row
    text: str | None  # the text that op minted
    personal: bool  # a contributing candidate was bucketed personal
    runs: Mapping[str, str]  # each cited ref -> the run whose fold op cited it
    floor: str | None = None  # the floor lane the minting op folded
    buckets: tuple[str, ...] = ()  # every bucket the row's ops recorded

    def run_for(self, ref: str) -> str | None:
        return self.runs.get(ref, self.origin)


@dataclass(frozen=True, slots=True)
class Proof:
    """One row re-proven against the evidence it cites (``reason`` ``None``: it holds)."""

    reason: str | None
    tier: str | None = None  # a decision's honest evidence tier
    personal: bool = False  # personal text or a personal bucket: private readers only
    fold: _Fold | None = None  # the fold record that minted the row
    spans: tuple[Any, ...] = ()  # every citation as frozen by the run that cited it


@dataclass(slots=True)
class GuardScope:
    """What :class:`KnowledgeProof` asks of its scope, answered by point lookups.

    A bound reader re-proves a handful of rows of one project: each conversation consulted
    is one a row cites, read alone through the request's
    :class:`~aitopsy.mcp.guard.EvidenceGuard` (suppressions, restricted keys and recorded
    workspaces, unreadable metadata), never the whole conversation table. Evidence outside
    the guard's bound project is left to the scope check (``out_of_scope``) without being
    judged, so nothing of another workspace is read.
    """

    conn: sqlite3.Connection
    guard: EvidenceGuard

    def refs_withdrawn(self, refs: Iterable[str]) -> bool:
        """Malformed, suppressed (range overlap, whole conversation, ref, digest) or restricted."""
        cited = list(refs)
        spans = [span for span in map(parse_ref, cited) if span is not None]
        bound = self.guard.project_key
        if bound and len(spans) == len(cited) and any(
                self.conversation_project(span.conv_id) != bound for span in spans):
            return False  # not this reader's evidence: the scope check withholds it
        return self.guard.refs_blocked(self.conn, cited)

    def conversation_project(self, conv_id: str) -> str | None:
        return self.guard.conversation_project(self.conn, conv_id)

    def refs_concealed(self, refs: Iterable[str]) -> bool:
        """Some cited turn is reasoning, ``meta``, hidden, truncated or unknown."""
        return self.guard.refs_hidden(self.conn, list(refs))


class KnowledgeProof:
    """Re-proves active decisions and open questions against the evidence they cite.

    ``view`` is a :class:`ReportView` (a whole report) or a :class:`GuardScope` (one bound
    reader). ``strict`` proof also refuses a fold op that does not record the exact text
    and a citation its run never pinned (``unproven``): no live fallback at all.
    """

    def __init__(self, view: ReportView | GuardScope, proj: sqlite3.Connection | None, *,
                 strict: bool = False) -> None:
        self.view, self.conn, self.proj, self.strict = view, view.conn, proj, strict
        self._retired: dict[str, set[str]] = {}
        self._repeats = partial(view.guard.repeats, self.conn, projection=proj)

    def decision(self, row: sqlite3.Row) -> tuple[dict[str, Any] | None, str | None]:
        """``({decision_id, statement, tier}, None)`` or ``(None, reason)``."""
        did, project = str(row["decision_id"]), str(row["project_key"])
        if self.view.guard.target_blocked("decision", did):
            return None, WITHDRAWN
        if project not in self._retired:
            self._retired[project] = superseded_maps(self.conn, project)
        if self._retired[project] and decision_artifact_id(project, did) in self._retired[project]:
            return None, WITHDRAWN
        statement = str(row["statement"])
        proof = self._prove(project, did, statement, row["span_refs_json"],
                            ("ADD_DECISION", "SUPERSEDE"), question=False)
        if proof.reason is not None:
            return None, proof.reason
        return {"decision_id": did, "statement": statement, "tier": proof.tier}, None

    def mystery(self, row: sqlite3.Row) -> tuple[dict[str, Any] | None, str | None]:
        """``({mystery_id, question}, None)`` or ``(None, reason)``."""
        mid, project, question = str(row["mystery_id"]), str(row["project_key"]), str(
            row["question"])
        proof = self._prove(project, mid, question, row["span_refs_json"], ("OPEN_MYSTERY",),
                            question=True)
        if proof.reason is not None:
            return None, proof.reason
        return {"mystery_id": mid, "question": question}, None

    def question(self, row: sqlite3.Row) -> Proof:
        """An open question for a bound reader, with its fold record and frozen citations.

        A personal question is proven rather than withheld: the reader serves it to a
        ``private`` binding only (``Proof.personal``).
        """
        return self._prove(str(row["project_key"]), str(row["mystery_id"]),
                           str(row["question"]), row["span_refs_json"], ("OPEN_MYSTERY",),
                           question=True, personal_ok=True)

    def _prove(self, project: str, item: str, text: str, raw_refs: Any,
               kinds: tuple[str, ...], *, question: bool, personal_ok: bool = False) -> Proof:
        from aitopsy.evidence.grounding import withdrawn_repeat
        from aitopsy.evidence.projection_history import HistoricalEvidenceUnavailable
        from aitopsy.utilization.eligibility import personal_text

        refs = _refs(raw_refs)
        spans = [parse_ref(r) for r in refs or ()]
        if not refs or any(s is None for s in spans):
            return Proof(UNPROVEN)
        if self.view.refs_withdrawn(refs):
            return Proof(WITHDRAWN)
        for span in spans:
            owner = self.view.conversation_project(span.conv_id)  # type: ignore[union-attr]
            if owner is None:
                return Proof(UNPROVEN)
            if owner != project:
                return Proof(OUT_OF_SCOPE)  # a reference into another workspace
        if self.view.refs_concealed(refs):
            return Proof(HIDDEN)
        fold = self._fold(project, item, kinds)
        personal = personal_text(text) or (fold is not None and fold.personal)
        if personal and not personal_ok:
            return Proof(PERSONAL)
        if fold is None or fold.origin is None or self.proj is None:
            return Proof(UNPROVEN)
        if self.strict and fold.text is None:
            return Proof(UNPROVEN)  # the op never recorded the text it minted
        if fold.text is not None and fold.text != text:
            return Proof(MISMATCHED)
        resolved = []
        for ref, span in zip(refs, spans, strict=True):
            run = fold.run_for(ref)
            if self.strict and not self._pinned(run, span.conv_id):  # type: ignore[union-attr]
                return Proof(UNPROVEN)  # no frozen evidence for this exact citation
            try:
                evidence = self._cited(run, ref, project)
                # A pinned question or decision can repeat a withdrawn message even
                # after a later import has replaced the live text at that position.
                if withdrawn_repeat(self.conn, self.proj, run, [evidence], self._repeats):
                    return Proof(WITHDRAWN)
                resolved.append(evidence)
            except PolicyBlockedError as exc:
                rule = exc.details.get("rule")
                return Proof(DISPUTED if rule == "grounding.contested"
                             else HIDDEN if rule in _HIDDEN_RULES else OUT_OF_SCOPE)
            except HistoricalEvidenceUnavailable:
                return Proof(UNPROVEN)
            except InvariantError:
                return Proof(MISMATCHED)
            except (AitopsyError, ValueError, KeyError, TypeError, IndexError, sqlite3.Error):
                return Proof(UNPROVEN)
        if not self._supported(text, resolved, question=question):
            return Proof(UNSUPPORTED)
        tier = None
        if not question:
            from aitopsy.pipeline.provenance import display_statement, evidence_tier

            tier = evidence_tier(display_statement(text), resolved)
        return Proof(None, tier, bool(personal), fold, tuple(resolved))

    def _pinned(self, run_id: str | None, conv_id: str) -> bool:
        """``run_id`` froze ``conv_id`` (a ``run_evidence_pins`` row exists)."""
        if run_id is None or not _has(self.conn, "run_evidence_pins"):
            return False
        return self.conn.execute(
            "SELECT 1 FROM run_evidence_pins WHERE run_id = ? AND conv_id = ?",
            (run_id, conv_id)).fetchone() is not None

    def _cited(self, run_id: str | None, ref: str, project: str) -> Any:
        from aitopsy.evidence.grounding import cited_span

        if run_id is None or self.proj is None:
            raise AitopsyError("no run froze this citation")
        return cited_span(self.conn, self.proj, run_id, ref, project)

    @staticmethod
    def _supported(text: str, spans: list[Any], *, question: bool) -> bool:
        from aitopsy.evidence.grounding import grounded_statement, span_evidence
        from aitopsy.policy.identity import safe_synthesis
        from aitopsy.policy.support import check_support

        if not question:
            return grounded_statement(text, spans)
        return safe_synthesis(text, [s.text for s in spans]) and check_support(
            text, [span_evidence(s) for s in spans], allow_question=True).supported

    def _fold(self, project: str, item: str, kinds: tuple[str, ...]) -> _Fold | None:
        """The fold record that minted ``item`` (``None`` for a legacy row without one)."""
        from aitopsy.utilization.eligibility import PERSONAL_BUCKETS

        if not _has(self.conn, "project_folds"):
            return None
        marks = ", ".join("?" for _ in kinds)
        found, origin, text, personal, floor = False, None, None, False, None
        runs: dict[str, str] = {}
        recorded: list[str] = []
        for run_id, op, raw in self.conn.execute(
            "SELECT run_id, op_kind, payload_json FROM project_folds WHERE project_key = ? AND "
            f"((new_id = ? AND op_kind IN ({marks})) OR (target_id = ? AND op_kind = 'NOOP')) "
            "ORDER BY seq", (project, item, *kinds, item),
        ):
            payload = _payload(raw)
            if op != "NOOP" and not found:
                found, origin = True, (str(run_id) if run_id else None)
                text = payload["text"] if isinstance(payload.get("text"), str) else None
                lane = payload.get("floor_lane")
                floor = lane if isinstance(lane, str) and lane else None
            buckets = payload.get("buckets")
            if isinstance(buckets, list):
                recorded.extend(str(b) for b in buckets if b)
                if any(str(b).lower() in PERSONAL_BUCKETS for b in buckets):
                    personal = True
            cited = payload.get("span_refs")
            for ref in cited if isinstance(cited, list) else ():
                if isinstance(ref, str) and run_id:
                    runs.setdefault(ref, str(run_id))
        if not found:
            return None
        return _Fold(origin, text, personal, runs, floor, tuple(dict.fromkeys(recorded)))


def proven(rows: Iterable[sqlite3.Row],
           check: Callable[[sqlite3.Row], tuple[dict[str, Any] | None, str | None]]
           ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Up to :data:`SHOWN` eligible entries of ``rows`` plus the withheld count per reason."""
    shown: list[dict[str, Any]] = []
    held: Counter[str] = Counter()
    for row in rows:
        entry, reason = check(row)
        if reason is not None:
            held[reason] += 1
        elif entry is not None:
            shown.append(entry)
            if len(shown) >= SHOWN:
                break
    return shown, dict(sorted(held.items()))


@contextlib.contextmanager
def proof_projection(path: Path | None) -> Iterator[sqlite3.Connection | None]:
    """A read-only projection for :class:`KnowledgeProof` (``None`` when there is none)."""
    if path is None or not path.is_file():
        yield None
        return
    from aitopsy.evidence.projection_history import projection_reader

    with projection_reader(path) as proj:
        yield proj


__all__ = [
    "DISPUTED",
    "EXAMINED",
    "HIDDEN",
    "MISMATCHED",
    "OUT_OF_SCOPE",
    "PERSONAL",
    "REASONS",
    "SHOWN",
    "UNPROVEN",
    "UNSUPPORTED",
    "WITHDRAWN",
    "WITHHELD_TEXT",
    "WORKSPACE_KEYS",
    "GuardScope",
    "KnowledgeProof",
    "Proof",
    "ReportView",
    "proof_projection",
    "proven",
]
