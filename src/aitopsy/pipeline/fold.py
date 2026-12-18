"""``R1`` sequential Project Fold: chronological, append-only decision/mystery log per project.

Map tuples (``candidates``) are folded strictly in ``(ts, candidate_id)`` order per
project into ``project_folds`` ops that maintain ``decision_records`` and
``open_mysteries``. Supersession only ever targets an ``ACTIVE`` decision and always
mints a fresh id, so the supersession graph is acyclic by construction (``I8``).

An optional ``propose`` callable (an LLM speaking ``fold.v1``) may suggest the ops; the
kernel re-validates every proposed op against the statements it touches
(:func:`~aitopsy.pipeline.fold_checks.check_op`), keeps the valid ones of a partial
proposal and folds the rest deterministically. The LLM is called *outside* any write
transaction (bounded batches of :data:`FOLD_BATCH` candidates); the proposal is
re-validated against a fresh snapshot under ``BEGIN IMMEDIATE`` before applying. Every
applied op is enriched by the kernel with the union of its contributing candidates'
span refs and the strictest input floor lane, so an LLM omission can never downgrade
``private`` evidence to ``cloud``. Folding is idempotent: candidates already referenced
by this run's ops are skipped on resume. Active heads come from ``active_decisions``
(liveness and suppression tombstones hidden), and under the writer lock a candidate
exactly repeating previously folded evidence becomes a ``NOOP``
(:func:`~aitopsy.pipeline.fold_checks.repeat_ops`), keeping ``seq`` contiguous.

One project's state (active decisions with their subject index, open mysteries,
compartment metadata, the folded-candidate map and this run's pending candidates) is
loaded once and kept in memory across batches; each batch re-validates it under the
writer lock (fold log head and tombstone counts) and reloads only when another writer
moved the board, so the work per candidate no longer grows with the project's history.

Who typed a candidate's evidence is read from its run's frozen evidence (``proj``: the
runs' digest-verified pins once a source changed; see
:class:`~aitopsy.pipeline.fold_checks.AuthorityReader`), for the candidates being folded and
for those behind every existing decision, so a later re-import that rewrites ``events``
never changes which source outranks which.

Open mysteries carry the evidence that opened them (time, conversation, turn; see
:mod:`aitopsy.pipeline.fold_mysteries`), so a fix only resolves the problem it is grounded
on, and one resolution also closes the open repeats of that same problem. A denial that
retires a founding role also retires any further head of that role a legacy board holds
(:func:`~aitopsy.pipeline.fold_roles.retire_more`).

Evidence withdrawn after its Map commit is honored by every path (single, parallel and the
accelerated prefix; see :mod:`aitopsy.pipeline.fold_withheld`). A candidate withheld now is
folded as history only (a targetless ``NOOP``, ``reason = withdrawn_before_fold``, its id
and nothing else) before anything else of its batch, so it never reaches a proposer and
never supersedes, merges, opens or resolves. A request shows no decision or mystery that
cites withheld evidence. The board is rechecked right before every proposer call; a
withdrawal recorded while a model worked discards that answer (its cached copy too) and the
batch folds deterministically, since an already sent request cannot be recalled.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import itertools
import json
import sqlite3
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from aitopsy.board.connection import immediate
from aitopsy.board.liveness_store import active_source, has_object
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend, InferenceRequest, InferenceResponse
from aitopsy.errors import BackendError, BudgetExceededError, PolicyBlockedError
from aitopsy.paths import AppPaths
from aitopsy.pipeline import budget, withdrawal
from aitopsy.pipeline import fold_fastpath as _fp
from aitopsy.pipeline.fold_checks import (
    AuthorityReader,
    apply_op,
    decision_meta_map,
    enrich,
    fold_targets,
    repeat_ops,
    row_get,
    valid_proposal,
    with_authority,
)
from aitopsy.pipeline.fold_consolidate import fast_prefix_ops
from aitopsy.pipeline.fold_fastpath import (
    MYSTERY_RE,
    RESOLVE_RE,
    SUPERSEDE_RE,
    apply_in_memory,
    decision_op,
    deterministic_op,
)
from aitopsy.pipeline.fold_index import FoldIndex, norm_ts
from aitopsy.pipeline.fold_mysteries import CONVS, annotate, resolution_targets, same_issue
from aitopsy.pipeline.fold_roles import retire_more
from aitopsy.pipeline.fold_withheld import WITHDRAWN_REASON, FoldGate, held_op
from aitopsy.pipeline.prompts import (
    build_fold_request,
    complete_cached,
    invalidate_cached,
    model_id_for,
)
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import (
    UNKNOWN_PROJECT,
    TaintLabel,
    is_unknown_compartment,
    join_lanes,
    lane_of,
)

Proposer = Callable[[dict[str, Any]], list[dict[str, Any]] | None]
FOLD_BATCH = 16


_UNFOLDED_SQL = (
    "SELECT c.*, COALESCE(s.pinned_lane, v.privacy_lane, 'local_only') AS src_lane "
    "FROM candidates c LEFT JOIN segment_ledger s ON s.run_id = c.run_id "
    "AND s.conv_id = c.conv_id AND s.segment_idx = c.segment_idx "
    "LEFT JOIN conversations v ON v.conv_id = c.conv_id "
    "WHERE c.run_id = ? AND COALESCE(c.project_key, ?) = ?"
)
_TOMBSTONES = ("liveness_retractions", "artifact_suppressions", "evidence_suppressions")


def _unfolded(conn: sqlite3.Connection, run_id: str, project: str) -> list[sqlite3.Row]:
    folded: set[str] = set()
    for row in conn.execute(
        "SELECT payload_json FROM project_folds WHERE run_id = ? AND project_key = ?",
        (run_id, project),
    ):
        folded.update(json.loads(row[0]).get("candidate_ids", []))
    rows = conn.execute(_UNFOLDED_SQL, (run_id, UNKNOWN_PROJECT, project)).fetchall()
    return sorted((r for r in rows if r["candidate_id"] not in folded),
                  key=lambda r: (norm_ts(r["ts"]) or "", r["candidate_id"]))


def _state(conn: sqlite3.Connection, project: str) -> tuple[list[sqlite3.Row], list[sqlite3.Row]]:
    decisions = conn.execute(
        f"SELECT * FROM {active_source(conn)} WHERE project_key = ? AND status = 'ACTIVE' "
        "ORDER BY created_at, decision_id",
        (project,),
    ).fetchall()
    mysteries = conn.execute(
        "SELECT * FROM open_mysteries WHERE project_key = ? AND status = 'OPEN' "
        "ORDER BY created_at, mystery_id",
        (project,),
    ).fetchall()
    return decisions, mysteries


class _ProjectState:
    """One project's Fold state, kept in memory across bounded batches.

    Loaded once (next seq, active decisions + index, open mysteries, compartment metadata,
    folded-candidate map, this run's unfolded candidates) and maintained as ops apply.
    :meth:`validate` runs under the writer lock and reloads from the board when another
    writer advanced the project's Fold log or recorded a tombstone, so concurrent writers
    stay safe while a single folder never re-reads the whole log per batch.

    ``held`` holds the pending candidates withheld at the last load (``gate``); they are
    never part of a batch and :meth:`settle` folds them as history only.
    """

    def __init__(self, conn: sqlite3.Connection, run_id: str, project: str, *,
                 proj: sqlite3.Connection | None = None, gate: FoldGate | None = None) -> None:
        self.conn, self.run_id, self.project, self.proj = conn, run_id, project, proj
        self.gate = gate if gate is not None else FoldGate(conn, proj)
        self.load()

    def _seq(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq) + 1, 0) FROM project_folds WHERE project_key = ?",
            (self.project,),
        ).fetchone()
        return int(row[0])

    def _stamp(self) -> tuple[int, ...]:
        out = []
        for table in _TOMBSTONES:
            if has_object(self.conn, table):
                out.append(int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]))
        return tuple(out)

    def load(self) -> None:
        conn, project = self.conn, self.project
        self.seq, self.stamp = self._seq(), self._stamp()
        decisions, mysteries = _state(conn, project)
        self.decisions: list[dict[str, Any]] = [dict(d) for d in decisions]
        self.mysteries: list[dict[str, Any]] = [dict(m) for m in mysteries]
        annotate(conn, project, self.mysteries)
        reader = AuthorityReader(conn, self.proj)
        self.meta: dict[str, Any] = decision_meta_map(conn, project, reader=reader)
        self.index = FoldIndex(self.decisions)
        self.active = {d["decision_id"] for d in self.decisions}
        self.folded = fold_targets(conn, project)
        mine: set[str] = set()
        for (raw,) in conn.execute(
            "SELECT payload_json FROM project_folds WHERE run_id = ? AND project_key = ?",
            (self.run_id, project),
        ):
            mine.update(json.loads(raw or "{}").get("candidate_ids", []))
        rows = [r for r in conn.execute(_UNFOLDED_SQL, (self.run_id, UNKNOWN_PROJECT, project))
                if r["candidate_id"] not in mine]
        rows.sort(key=lambda r: (norm_ts(r["ts"]) or "", r["candidate_id"]))
        self.pending: deque[dict[str, Any]] = deque(with_authority(conn, rows, reader=reader))
        self.done: set[str] = set()
        self.gate.reset()
        self.gate.prime(r["conv_id"] for r in self.pending)
        self.held: dict[str, dict[str, Any]] = {
            str(r["candidate_id"]): r for r in self.pending if self.gate.candidate(r)}
        self._primed = False

    def current(self) -> bool:
        """The board is where this state left it (Fold log head and tombstones)."""
        return self._seq() == self.seq and self._stamp() == self.stamp

    def validate(self) -> None:
        """Reload when the board moved under us (call inside the writer transaction)."""
        if not self.current():
            self.load()

    refresh = validate  # outside a write: re-read before deciding what may be sent

    def settle(self, run_id: str, applied: list[dict[str, Any]],
               rows: Sequence[Mapping[str, Any]] | None = None) -> None:
        """Fold withheld candidates (all, or those among ``rows``) as history only.

        Call inside the writer lock. Nothing but the candidate id and the reason is
        recorded: no text, span, lane or target.
        """
        ids = list(self.held) if rows is None else [
            str(r["candidate_id"]) for r in rows if str(r["candidate_id"]) in self.held]
        for cid in ids:
            row = self.held.pop(cid)
            if cid in self.done or cid in self.folded:
                continue
            self.apply(run_id, held_op(cid), {cid: row}, applied)

    def context(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Active decisions and open mysteries a proposer may be shown (none withheld)."""
        gate = self.gate
        if gate.idle:
            return self.decisions, self.mysteries
        if not self._primed:
            gate.prime_records(self.decisions)
            gate.prime_records(self.mysteries, CONVS)
            self._primed = True
        decisions = [d for d in self.decisions if not gate.record(
            "decision", d["decision_id"], d.get("span_refs_json"), d.get("statement"))]
        mysteries = [m for m in self.mysteries if not gate.record(
            "mystery", m["mystery_id"], m.get("span_refs_json"), m.get("question"),
            m.get(CONVS) or ())]
        return decisions, mysteries

    def _compact(self) -> None:
        """Drop folded candidates (batches consume the chronological head first)."""
        while self.pending and self.pending[0]["candidate_id"] in self.done:
            self.done.discard(self.pending.popleft()["candidate_id"])
        if self.done:
            self.pending = deque(r for r in self.pending if r["candidate_id"] not in self.done)
            self.done.clear()

    def unfolded(self) -> list[sqlite3.Row]:
        self._compact()
        return list(self.pending)

    def remaining(self) -> int:
        self._compact()
        return len(self.pending)

    def head(self, count: int) -> list[sqlite3.Row]:
        """The next ``count`` candidates of a batch (withheld ones are never part of one)."""
        self._compact()
        rows = (r for r in self.pending if r["candidate_id"] not in self.held)
        return list(itertools.islice(rows, max(1, count)))

    def apply(self, run_id: str, op: dict[str, Any], by_id: Mapping[str, Any],
              applied: list[dict[str, Any]]) -> None:
        """``apply_op`` at the next seq and mirror it in memory (inside the writer lock)."""
        seq = self.seq
        _apply(self.conn, run_id, self.project, seq, op)
        applied.append({**op, "seq": seq})
        rows = [by_id[c] for c in op["candidate_ids"] if c in by_id]
        apply_in_memory(op, self.decisions, self.mysteries, self.meta, index=self.index,
                        rows=rows)
        kind = op["kind"]
        if kind == "SUPERSEDE" and op.get("target_id"):
            self.active.discard(op["target_id"])
        if kind in ("ADD_DECISION", "SUPERSEDE") and op.get("new_id"):
            self.active.add(op["new_id"])
        fed = op.get("new_id") if kind in ("ADD_DECISION", "SUPERSEDE") else (
            op.get("target_id") if kind == "NOOP" else None)
        for cid in op["candidate_ids"]:
            if self.folded.get(cid, (None, None))[1] is None:
                self.folded[cid] = (kind, fed)  # the decision a resolution fed wins
        self.done.update(op["candidate_ids"])
        self.seq = seq + 1


def _apply(conn: sqlite3.Connection, run_id: str, project: str, seq: int, op: dict) -> None:
    apply_op(conn, run_id, project, seq, op)


def _apply_repeats(
    conn: sqlite3.Connection, run_id: str, project: str, cands: list[sqlite3.Row],
    applied: list[dict[str, Any]], state: _ProjectState,
) -> list[sqlite3.Row]:
    """Record exact cross-run repeats as ``NOOP`` ops (inside the writer lock)."""
    by_id = {c["candidate_id"]: c for c in cands}
    repeats = repeat_ops(conn, project, cands, by_id, folded=state.folded, active=state.active)
    for cand in cands:
        op = repeats.get(cand["candidate_id"])
        if op is not None:
            state.apply(run_id, op, by_id, applied)
    return [c for c in cands if c["candidate_id"] not in repeats]


def _snapshot(conn: sqlite3.Connection, project: str) -> tuple[int, list, list]:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq) + 1, 0) FROM project_folds WHERE project_key = ?", (project,)
    ).fetchone()
    decisions, mysteries = _state(conn, project)
    return int(row[0]), decisions, mysteries


def _request(project: str, seq: int, cands: Sequence[sqlite3.Row], decisions: Sequence[Any],
             mysteries: Sequence[Any]) -> dict[str, Any]:
    # The model cannot improve a literal self-report. Avoid sending it or any
    # earlier profile conclusion as context for unrelated technical proposals.
    cands = [c for c in cands if not identity_claim(str(c["claim"]))
             and not identity_claim(str(row_get(c, "rationale") or ""))]
    decisions, mysteries = _fp.bound_state(cands, decisions, mysteries)
    decisions = [d for d in decisions if not identity_claim(str(d["statement"]))]
    mysteries = [m for m in mysteries if not identity_claim(str(m["question"]))]
    return {
        "schema": "fold.v1", "project_key": project, "from_seq": seq,
        "candidates": [
            {k: row_get(c, k) for k in ("candidate_id", "kind", "claim", "rationale",
                                       "bucket", "span_ref", "ts")
             if row_get(c, k) is not None or k in ("candidate_id", "claim", "span_ref", "ts")}
            for c in cands
        ],
        "decisions": [{"decision_id": d["decision_id"], "statement": d["statement"]}
                      for d in decisions],
        "mysteries": [{"mystery_id": m["mystery_id"], "question": m["question"]}
                      for m in mysteries],
    }


def _commit_held(
    conn: sqlite3.Connection, run_id: str, state: _ProjectState,
) -> list[dict[str, Any]]:
    """Fold every candidate withheld now as history only (rechecked against the board)."""
    state.refresh()
    if not state.held:
        return []
    applied: list[dict[str, Any]] = []
    with immediate(conn):
        state.validate()
        state.settle(run_id, applied)
    return applied


def _commit_fast_prefix(
    conn: sqlite3.Connection, run_id: str, project: str, state: _ProjectState,
) -> list[dict[str, Any]]:
    if state.remaining() <= FOLD_BATCH:
        return []
    applied: list[dict[str, Any]] = []
    with immediate(conn):
        state.validate()
        state.settle(run_id, applied)  # withheld since the last look: history only
        live = state.unfolded()
        if len(live) <= FOLD_BATCH:
            return applied
        live = _apply_repeats(conn, run_id, project, live, applied, state)
        by_id = {c["candidate_id"]: c for c in live}
        ops = fast_prefix_ops(live, state.decisions, state.mysteries, state.meta, by_id,
                              index=state.index.clone()) if live else []
        for op in ops:
            state.apply(run_id, op, by_id, applied)
    return applied


def _commit_batch(
    conn: sqlite3.Connection, run_id: str, project: str, cands: list[sqlite3.Row],
    seq: int, proposed: list[dict[str, Any]] | None, state: _ProjectState,
    stamp: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Apply one batch: a fresh proposal, else the deterministic folder.

    A proposal is used only against the board it was asked about: no Fold op since and,
    given the request's tombstone ``stamp``, no withdrawal or retraction recorded while
    the model worked. A candidate of the batch withheld meanwhile is folded as history.
    """
    by_id = {c["candidate_id"]: c for c in cands}
    applied: list[dict[str, Any]] = []
    with immediate(conn):
        state.validate()
        fresh = proposed is not None and state.seq == seq and (
            stamp is None or state.stamp == stamp)
        state.settle(run_id, applied, cands)
        live = {cid for cid in by_id if cid not in state.folded}
        cands = [c for c in cands if c["candidate_id"] in live]
        fresh = fresh and set(by_id) <= live
        cands = _apply_repeats(conn, run_id, project, cands, applied, state)
        if not cands:
            return applied
        ops = None
        if fresh:
            ops = valid_proposal(proposed, cands, state.decisions, state.mysteries,
                                 dec_meta=state.meta, index=state.index)
            if ops is None and proposed:
                ops = _fp.salvage_proposal(
                    proposed, cands, state.decisions, state.mysteries,
                    by_id=by_id, dec_meta=state.meta, det_op_fn=deterministic_op,
                    index=state.index,
                )
        start = len(applied)
        if ops is not None:
            for op in ops:
                op = enrich(op, by_id) if "floor_lane" not in op else op
                state.apply(run_id, op, by_id, applied)
                _retire_roles(state, run_id, op, by_id, applied)
        else:
            for cand in cands:
                op = enrich(deterministic_op(cand, state.decisions, state.mysteries,
                                             dec_meta=state.meta, index=state.index), by_id)
                state.apply(run_id, op, by_id, applied)
                _retire_roles(state, run_id, op, by_id, applied)
        _keep_resolutions(state, run_id, applied[start:], by_id, applied)
    return applied


def _retire_roles(
    state: _ProjectState, run_id: str, op: dict[str, Any], by_id: Mapping[str, Any],
    applied: list[dict[str, Any]],
) -> None:
    """After a denial's ``SUPERSEDE``, retire every further head of the role it covers."""
    if op["kind"] != "SUPERSEDE" or len(op["candidate_ids"]) != 1:
        return
    row = by_id.get(op["candidate_ids"][0])
    if row is None:
        return
    for extra in retire_more(row, op, state.index, state.meta):
        state.apply(run_id, enrich(extra, by_id), by_id, applied)


def _keep_resolutions(
    state: _ProjectState, run_id: str, ops: list[dict[str, Any]], by_id: Mapping[str, Any],
    applied: list[dict[str, Any]],
) -> None:
    """A candidate that resolved a mystery also folds its cause and fix as knowledge.

    It also resolves the still-open repeats of that same problem (another report of the
    resolved question it binds to), never a different problem that merely remains.
    """
    for op in ops:
        if op["kind"] != "RESOLVE_MYSTERY":
            continue
        question = _question(state.conn, state.project, op.get("target_id"))
        for cid in op["candidate_ids"]:
            row = by_id.get(cid)
            if row is None:
                continue
            if question:
                same = [m for m in state.mysteries if same_issue(question, str(m["question"]))]
                for mid in resolution_targets(row, same,
                                              unknown=is_unknown_compartment(state.project)):
                    again = {"kind": "RESOLVE_MYSTERY", "candidate_ids": [cid],
                             "span_refs": [row["span_ref"]], "text": op.get("text"),
                             "target_id": mid, "new_id": None}
                    state.apply(run_id, enrich(again, by_id), by_id, applied)
            follow = enrich(decision_op(row, state.decisions, dec_meta=state.meta,
                                        index=state.index), by_id)
            state.apply(run_id, follow, by_id, applied)


def _question(conn: sqlite3.Connection, project: str, mystery_id: Any) -> str:
    row = conn.execute("SELECT question FROM open_mysteries WHERE mystery_id = ? "
                       "AND project_key = ?", (mystery_id, project)).fetchone()
    return str(row[0]) if row else ""


def _forget(propose: Proposer, request: dict[str, Any]) -> None:
    """Drop a proposer's cached answer to ``request`` (it may echo withdrawn words)."""
    forget = getattr(propose, "_forget", None)
    if forget is not None:
        forget(request)


def _fold_batch(
    conn: sqlite3.Connection, run_id: str, project: str, cands: list[sqlite3.Row],
    propose: Proposer | None, state: _ProjectState,
) -> list[dict[str, Any]]:
    seq, stamp = state.seq, state.stamp
    proposed = None
    request: dict[str, Any] | None = None
    if propose is not None and cands:  # slow LLM call: never inside BEGIN IMMEDIATE
        request = _request(project, seq, cands, *state.context())
        # Recheck the board right before the call: once anything moved, nothing is sent
        # and the batch folds deterministically under the writer lock.
        if request["candidates"] and state.current():
            proposed = propose(request)
        else:
            request = None
    done = _commit_batch(conn, run_id, project, cands, seq, proposed, state, stamp=stamp)
    if request is not None and propose is not None and state.stamp != stamp:
        _forget(propose, request)
    return done


def fold_project(
    conn: sqlite3.Connection, run_id: str, project: str, *, propose: Proposer | None = None,
    batch_size: int = FOLD_BATCH, proj: sqlite3.Connection | None = None,
    gate: FoldGate | None = None,
) -> list[dict[str, Any]]:
    """Fold this run's unfolded candidates for ``project`` in bounded batches.

    ``proj`` (the projection holding the runs' evidence pins) lets authorship be read from
    frozen evidence; without it the board's ``events`` are used only while provably
    unchanged since the run froze them. ``gate`` decides what is withheld (by default the
    board's current withdrawals; see :class:`~aitopsy.pipeline.fold_withheld.FoldGate`).
    """
    applied: list[dict[str, Any]] = []
    state = _ProjectState(conn, run_id, project, proj=proj,
                          gate=gate if gate is not None else FoldGate(conn, proj))
    while True:
        applied.extend(_commit_held(conn, run_id, state))
        left = state.remaining()
        if not left:
            return applied
        if propose is not None and left > max(FOLD_BATCH, batch_size):
            fast = _commit_fast_prefix(conn, run_id, project, state)
            if fast:
                applied.extend(fast)
                continue
        cands = state.head(batch_size)
        done = _fold_batch(conn, run_id, project, cands, propose, state)
        applied.extend(done)
        if not done:
            return applied


def _fold_parallel(
    conn: sqlite3.Connection, run_id: str, projects: list[str], propose: Proposer,
    workers: int, batch_size: int = FOLD_BATCH,
    projection: sqlite3.Connection | None = None,
    gates: Callable[[], FoldGate] | None = None,
) -> dict[str, int]:
    _config, paths, backend, make_req = propose._fold_meta  # type: ignore[attr-defined]
    metered = isinstance(backend, budget.MeteredBackend)
    raw = backend.inner if metered else backend
    counts: dict[str, int] = {}

    states: dict[str, _ProjectState] = {}

    def _state_of(proj: str) -> _ProjectState:
        if proj not in states:
            gate = gates() if gates is not None else FoldGate(conn, projection)
            states[proj] = _ProjectState(conn, run_id, proj, proj=projection, gate=gate)
        return states[proj]

    def _count(ops: list[dict[str, Any]]) -> None:
        for op in ops:
            counts[op["kind"]] = counts.get(op["kind"], 0) + 1
            if op.get("reason") == WITHDRAWN_REASON:
                counts[WITHDRAWN_REASON] = counts.get(WITHDRAWN_REASON, 0) + 1

    def _submit_next(pool: concurrent.futures.ThreadPoolExecutor, futs: dict, proj: str) -> None:
        state = _state_of(proj)
        while True:
            _count(_commit_held(conn, run_id, state))
            left = state.remaining()
            if not left:
                return
            if left > max(FOLD_BATCH, batch_size):
                fast = _commit_fast_prefix(conn, run_id, proj, state)
                if fast:
                    _count(fast)
                    continue
            cands = state.head(batch_size)
            seq, stamp = state.seq, state.stamp
            req_dict = _request(proj, seq, cands, *state.context())
            if not req_dict["candidates"] or (metered and (
                not budget.admit_pack(backend.conn, backend.run_id, backend.caps, 0) or (
                    backend.caps.max_tokens
                    and budget.spent(backend.conn, backend.run_id)[0] >= backend.caps.max_tokens
                )
            )):
                req_obj = None
            else:
                req_obj = make_req(req_dict)
            # Recheck right before the request leaves: once the board moved, nothing is
            # sent and the batch folds deterministically under the writer lock.
            if req_obj is None or not state.current():
                _count(_commit_batch(conn, run_id, proj, cands, seq, None, state))
                continue
            futs[pool.submit(complete_cached, raw, req_obj, paths.cache_dir)] = (
                proj, seq, cands, stamp, req_obj)
            return

    queue = list(projects)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs: dict[concurrent.futures.Future[InferenceResponse], Any] = {}
        while queue and len(futs) < workers:
            _submit_next(pool, futs, queue.pop(0))
        while futs:
            with contextlib.closing(concurrent.futures.as_completed(futs)) as it:
                fut = next(it)
            proj, seq, cands, stamp, req_obj = futs.pop(fut)
            proposed: list[dict[str, Any]] | None = None
            try:
                resp = fut.result()
                if metered:
                    tok = int(resp.input_tokens or 0) + int(resp.output_tokens or 0)
                    usd = float(resp.cost_usd or 0.0)
                    if tok or usd:
                        budget.charge(backend.conn, backend.run_id, tokens=tok, cost_usd=usd)
                if resp.payload.get("schema") == "fold.v1" and isinstance(
                    resp.payload.get("ops"), list
                ):
                    proposed = resp.payload["ops"]
            except (BackendError, PolicyBlockedError, BudgetExceededError):
                proposed = None
            state = _state_of(proj)
            _count(_commit_batch(conn, run_id, proj, cands, seq, proposed, state, stamp=stamp))
            if state.stamp != stamp:  # withdrawn while the model worked: keep no copy
                invalidate_cached(paths.cache_dir, req_obj)
            _submit_next(pool, futs, proj)
            while queue and len(futs) < workers:
                _submit_next(pool, futs, queue.pop(0))
    return counts


def fold_run(
    conn: sqlite3.Connection, run_id: str, *, propose: Proposer | None = None, workers: int = 1,
    proj: sqlite3.Connection | None = None, config: AitopsyConfig | None = None,
    held: Iterable[str] = (),
) -> dict[str, Any]:
    """Fold every project of ``run_id`` (in parallel when the proposer allows it).

    Evidence withdrawn now is always honored; ``config`` also applies its live
    restricted-workspace policy, and ``held`` names candidates already known to be
    withheld (a refold of a recorded run). ``withdrawn_before_fold`` counts the
    candidates folded as history only.
    """
    rows = conn.execute(
        "SELECT COALESCE(project_key, ?) AS pk, COUNT(*) AS n FROM candidates "
        "WHERE run_id = ? GROUP BY pk ORDER BY n DESC, pk",
        (UNKNOWN_PROJECT, run_id),
    )
    projects = [r[0] for r in rows]
    matcher = matcher_for(config) if config is not None else None
    planned = withdrawal.planned_policy(conn, run_id) if matcher is not None else None
    fixed = frozenset(str(c) for c in held)

    def gates() -> FoldGate:
        return FoldGate(conn, proj, matcher=matcher, planned=planned, held=fixed)

    if workers > 1 and len(projects) > 1 and propose is not None and hasattr(propose, "_fold_meta"):
        counts = _fold_parallel(conn, run_id, projects, propose, workers, projection=proj,
                                gates=gates)
        withheld = counts.pop(WITHDRAWN_REASON, 0)
    else:
        counts, withheld = {}, 0
        for project in projects:
            for op in fold_project(conn, run_id, project, propose=propose, proj=proj,
                                   gate=gates()):
                counts[op["kind"]] = counts.get(op["kind"], 0) + 1
                withheld += op.get("reason") == WITHDRAWN_REASON
    out: dict[str, Any] = {"projects": len(projects), "ops": counts}
    if withheld:
        out[WITHDRAWN_REASON] = int(withheld)
    return out


def _request_builder(
    conn: sqlite3.Connection, config: AitopsyConfig, backend: InferenceBackend,
) -> Callable[[dict[str, Any]], InferenceRequest | None]:
    def make_req(request: dict[str, Any]) -> InferenceRequest | None:
        lanes = [lane_of(r[0]) for r in conn.execute(
            "SELECT DISTINCT privacy_lane FROM conversations WHERE project_key = ?",
            (request["project_key"],))]
        cids = [str(c["candidate_id"]) for c in request["candidates"]]
        if cids:
            marks = ",".join("?" for _ in cids)
            sql = (
                "SELECT COALESCE(s.pinned_lane, v.privacy_lane), c.recommended_lane "
                "FROM candidates c LEFT JOIN segment_ledger s ON s.run_id = c.run_id "
                "AND s.conv_id = c.conv_id AND s.segment_idx = c.segment_idx "
                f"LEFT JOIN conversations v ON v.conv_id = c.conv_id "
                f"WHERE c.candidate_id IN ({marks})"
            )
            for row in conn.execute(sql, cids):
                lanes.extend(lane_of(val) for val in row if val)
        for candidate in request["candidates"]:
            bucket = candidate.get("bucket")
            if bucket:
                floor = config.privacy.bucket_floors.get(bucket)
                if floor:
                    lanes.append(lane_of(floor))
        context_ids = [str(d["decision_id"]) for d in request["decisions"]]
        context_ids += [str(m["mystery_id"]) for m in request["mysteries"]]
        if context_ids:
            marks = ",".join("?" for _ in context_ids)
            for (raw,) in conn.execute(
                f"SELECT payload_json FROM project_folds WHERE project_key=? AND (new_id IN "
                f"({marks}) OR (target_id IN ({marks}) AND op_kind='NOOP'))",
                (request["project_key"], *context_ids, *context_ids),
            ):
                old = json.loads(raw)
                lanes.append(lane_of(old.get("floor_lane") or "private"))
                for bucket in old.get("buckets") or ():
                    if floor := config.privacy.bucket_floors.get(bucket):
                        lanes.append(lane_of(floor))
        label = TaintLabel.from_provenance(request["project_key"], join_lanes(*lanes))
        try:
            return build_fold_request(
                config, request, label, destination=f"fold:{backend.backend_id}",
                lane=lane_of(backend.lane), model_id=model_id_for(config, backend),
            )
        except (BackendError, PolicyBlockedError):
            return None

    return make_req


def backend_proposer(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, backend: InferenceBackend
) -> Proposer:
    """``fold.v1`` proposer backed by an inference backend (``None`` -> deterministic)."""
    make_req = _request_builder(conn, config, backend)

    def propose(request: dict[str, Any]) -> list[dict[str, Any]] | None:
        req = make_req(request)
        if req is None:
            return None
        try:
            payload = complete_cached(backend, req, paths.cache_dir).payload
        except (BackendError, PolicyBlockedError):
            return None
        ops = payload.get("ops") if payload.get("schema") == "fold.v1" else None
        return ops if isinstance(ops, list) else None

    def forget(request: dict[str, Any]) -> None:
        req = make_req(request)
        if req is not None:
            invalidate_cached(paths.cache_dir, req)

    propose._fold_meta = (config, paths, backend, make_req)  # type: ignore[attr-defined]
    propose._forget = forget  # type: ignore[attr-defined]
    return propose


__all__ = [
    "FOLD_BATCH", "MYSTERY_RE", "RESOLVE_RE", "SUPERSEDE_RE",
    "Proposer", "backend_proposer", "deterministic_op", "fold_project", "fold_run",
]
