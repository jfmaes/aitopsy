"""Incremental delta execution: only added/changed chats (plus linked companions) run.

:func:`execute_incremental` prepares one closed snapshot + validated change set per
selected store (:mod:`aitopsy.pipeline.delta_sources`), then:

* zero additions, changes, removals, and unreadable-set diffs on every in-scope
  cursor -> ``{"status": "NO_CHANGES"}`` with no run, ledger, outbox, cursor bump,
  or backend construction;
* otherwise reserves the delta atomically (``runs`` row + ``STAGED`` cursor rows
  under one ``BEGIN IMMEDIATE``), ingests only the change closure, freezes it via the
  shared :func:`~aitopsy.pipeline.run_plan.finish_plan`, and executes the run.
  Cursors commit only inside verified finalization (:mod:`aitopsy.pipeline.finalize`).

An in-flight reservation whose stores all fall inside the selection is *resumed*
(pull workers, crash recovery); a partial overlap raises the retryable
:class:`DeltaBusyError` without touching foreign stores. A reservation that never
froze (crash during ingest) is abandoned once older than
:data:`STALE_RESERVATION_S`. Stores without an in-scope cursor re-baseline
(``bootstrap``): chats whose raw digest -- or, across a normalizer upgrade, whose
version-independent evidence fingerprint -- is unchanged *and* whose latest completed
run finished every segment are proven and not re-mapped. The same proof applies to a
changed chat of a delta store that lands on a recorded, covered version (a session moved
back to the workspace it was recorded under: its identity per project is reused, see
:mod:`aitopsy.evidence.lineage_links`). A deferral (private, budget),
user/restricted exclusion, quarantine or parse failure is never proof of coverage, and a
chat the current restricted-workspace policy denies is always re-planned so triage can
exclude it.
"""

from __future__ import annotations

import dataclasses
import json
import secrets as pysecrets
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from aitopsy.board import ledger
from aitopsy.board import source_cursors as cursors
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend
from aitopsy.errors import AccessError, AitopsyError, RetryableError
from aitopsy.evidence import projection_identity as identity
from aitopsy.evidence.episodes import make_span_ref
from aitopsy.paths import AppPaths
from aitopsy.pipeline import budget
from aitopsy.pipeline import incremental as inc
from aitopsy.pipeline import links as plinks
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.codex_binding import (
    CODEX,
    READ,
    WITHHELD,
    evidence_digest,
    has_history_owner,
    is_history_ref,
    may_hold_thread,
    unread_link_stores,
)
from aitopsy.pipeline.delta_sources import (
    PreparedStore,
    prepare_stores,
    private_profile_reader,
    select_stores,
)
from aitopsy.pipeline.ingest import IngestResult, codex_binder, ingest, projection_path
from aitopsy.pipeline.run_plan import finish_plan
from aitopsy.sources._base import BaseAdapter
from aitopsy.sources._util import conv_id_for

STALE_RESERVATION_S = 3600
BackendFactory = Callable[[], InferenceBackend | None]


class DeltaBusyError(RetryableError):
    """Another in-flight delta reservation partially overlaps the selected stores."""

    code = "delta_busy"


def _cid(prep: PreparedStore, native_id: str) -> str:
    fn = getattr(prep.adapter, "conv_id", None)
    ref = next((r for r in prep.manifest.chats if r.native_id == native_id), None)
    if callable(fn) and ref is not None:
        return str(fn(ref))
    return conv_id_for(prep.candidate.adapter_id, native_id, prep.store_id)


def _changed_ids(prepared: Iterable[PreparedStore]) -> dict[str, dict[str, str]]:
    """``store_id -> {native_id: conv_id}`` for added/changed chats and new unreadables."""
    out: dict[str, dict[str, str]] = {}
    for p in prepared:
        natives = [r.native_id for r in (*p.changes.added, *p.changes.changed)]
        out[p.store_id] = {n: _cid(p, n) for n in [*natives, *p.unreadable_added]}
    return out


def _own_refs(conv_id: str, rows: Sequence[Any]) -> bool:
    """Does every projected row carry the reference of its own turn and text? (``rows``:
    turn index first, text third, reference last.)"""
    texts = {int(r[0]): str(r[2]) for r in rows}
    try:
        return all(str(r[-1]) == make_span_ref(conv_id, texts, int(r[0])).format()
                   for r in rows)
    except (AitopsyError, ValueError, TypeError):
        return False


def _unsound(conn: sqlite3.Connection, paths: AppPaths,
             receipts: Mapping[str, tuple[str, str, str, str]]) -> set[str]:
    """Chats whose receipt is not backed by the evidence it stands for.

    Every receipt records the digest of the conversation the board held for the chat when
    its run froze (:func:`evidence_digest`; empty for none). The board must still record
    that very state: an interrupted later run may have written another conversation in
    its place, consistently on both sides, also behind an ``empty`` or ``withheld``
    receipt. For a ``read`` receipt the projection must moreover hold exactly the recorded
    turns at the board's revision, project and lane: the same event, the same text (by
    its recorded digest), the same author and kind, position by position
    (:mod:`aitopsy.evidence.projection_identity`), each under the reference of its own
    turn and text (a reference of another turn would resolve, to the wrong words).
    Anything else is the trace of a foreign write, and the chat is settled again. Digests
    are compared; no text leaves the projection.
    """
    path = projection_path(paths)
    if not receipts:
        return set()
    out: set[str] = set()
    proj = sqlite3.connect(f"file:{path}?mode=ro", uri=True) if path.exists() else None
    try:
        for cid, (settlement, _outcome, _digest, mark) in sorted(receipts.items()):
            if evidence_digest(conn, cid) != mark:
                out.add(cid)
                continue
            if settlement != READ:
                continue
            row = conn.execute("SELECT turn_count, snapshot_id, project_key, privacy_lane "
                               "FROM conversations WHERE conv_id = ?", (cid,)).fetchone()
            if row is None or int(row[0] or 0) <= 0 or proj is None:
                out.add(cid)
                continue
            rows = proj.execute(
                "SELECT turn_index, event_id, text, author_kind, message_kind, "
                "source_revision, project_id, privacy_lane, span_ref FROM projection_turns "
                "WHERE conv_id = ?", (cid,)).fetchall()
            recorded = identity.recorded_events(conn, cid) or {}
            shown = {int(r[0]): (r[1], r[2], r[3], r[4]) for r in rows}
            if (len(recorded) != int(row[0]) or identity.disputed_turns(recorded, shown)
                    or any(r[5] != row[1] or (r[6] or None) != (row[2] or None)
                           or r[7] != row[3] for r in rows)
                    or not _own_refs(cid, rows)):
                out.add(cid)
    except sqlite3.Error:
        return set(receipts)  # an unreadable projection proves nothing
    finally:
        if proj is not None:
            proj.close()
    return out


def codex_dependents(conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
                     prepared: Sequence[PreparedStore], *,
                     adapters: Mapping[str, Any] | None = None,
                     problems: Sequence[str] = (),
                     discovered: Sequence[tuple[str, str, str, str]] = (),
                     ) -> tuple[dict[str, dict[str, str]], set[str], set[str]]:
    """``(store_id -> {native_id: conv_id}, stores not to read, chats to write again)``:
    what the Codex ownership rule needs settled, the stores whose links could not be
    read, and the chats whose recorded evidence does not back their receipt.

    Whether a thread-history chat is read, under which workspace and with which origin is
    decided from the state index, the other copies of its thread and the board, not from
    its own items, so its store's change set cannot see any of that change. This first
    makes the ownership facts of the prepared stores durable (claims and blocks:
    :func:`aitopsy.pipeline.ingest.codex_binder`), also when the run then has nothing else
    to do, and selects:

    * a thread-history chat with no receipt, with a receipt for another verdict or other
      items, or with a ``read`` receipt no evidence backs;
    * a blocked chat of any harness that no frozen run has settled as withheld yet (a
      wrapper whose binding changed while its messages did not);
    * a chat to read again without a source that is now blocked.

    It looks at no change set, so it covers a change of the index alone, an index that
    went away, changed restricted terms, a new competing copy, a store that came back,
    and a change an earlier run consumed without the thread-history store. A store whose
    snapshot is the one its cursor already proved has its links on record, unless they
    could not be read then: such a store is on record as outstanding and its links are
    read again by every run until that works. A store of another harness whose links
    cannot be read is left out of the run while any thread-history chat owns a thread: its
    cursor does not move, so nothing of it is read until its bindings can be.
    """
    probe = IngestResult()
    faults = list(problems)
    staged = []
    unlinked: set[str] = set()
    failed: set[str] = set()
    unprobed: set[str] = set()
    guarded = has_history_owner(conn)
    outstanding = unread_link_stores(conn)  # read again, proven snapshot or not
    for p in prepared:
        links: list[tuple[str, str, str]] = []
        if not p.proven_unchanged or p.store_id in outstanding:
            before = len(probe.issues)
            links = plinks.collect_links(p.adapter, p.snapshot, probe)
            if len(probe.issues) != before:
                faults.append("links")
                failed.add(p.store_id)
                if guarded and p.candidate.adapter_id != CODEX:
                    unlinked.add(p.store_id)
                    with immediate(conn):  # on record: its bindings are read once they can be
                        now = utc_now_iso()
                        ppers.upsert_store(conn, p.candidate, now)
                        ppers.insert_snapshot(conn, p.snapshot, p.manifest, now)
                    continue
        else:
            unprobed.add(p.store_id)
        staged.append((p.candidate, p.adapter, p.snapshot, p.manifest, links))
    binder = codex_binder(conn, config, staged, adapters=adapters, problems=faults,
                          discovered=discovered, unlinked=failed, unprobed=unprobed,
                          paths=paths)
    if not binder.enabled:
        return {}, unlinked, set()

    def cid_of(p: PreparedStore, ref: Any) -> str:
        fn = getattr(p.adapter, "conv_id", None)
        return str(fn(ref)) if callable(fn) else conv_id_for(
            p.candidate.adapter_id, ref.native_id, p.store_id)

    receipts = binder.receipts()
    unsound = _unsound(conn, paths, receipts)
    out: dict[str, dict[str, str]] = {}
    for p in prepared:
        if p.store_id in unlinked:
            continue
        adapter_id = p.candidate.adapter_id
        digests = BaseAdapter.cursor_digests(p.changes.next_cursor) or {}
        stale: dict[str, str] = {}
        for ref in p.manifest.chats:
            cid = cid_of(p, ref)
            if cid in binder.refresh:
                stale[ref.native_id] = cid
                continue
            verdict = binder.verdict(adapter_id, cid, ref.native_id, ref.locator)
            if verdict is None:
                continue
            held = receipts.get(cid)
            if (held is None or held[1] != verdict.outcome
                    or (held[0] == WITHHELD) != bool(verdict.withhold)
                    or (is_history_ref(ref.locator)
                        and held[2] != digests.get(ref.native_id, held[2]))
                    or cid in unsound):
                stale[ref.native_id] = cid
        if stale:
            out[p.store_id] = stale
    return out, unlinked, unsound


def _covered(conn: sqlite3.Connection, conv_id: str) -> bool:
    """Latest completed run finished every segment (deferrals/exclusions never count)."""
    return inc.final_coverage(conn, [conv_id]).get(conv_id, False)


def _digests(conn: sqlite3.Connection, conv_ids: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    ids = sorted(set(conv_ids))
    for i in range(0, len(ids), 400):
        batch = ids[i : i + 400]
        for cid, meta in conn.execute(
            f"SELECT conv_id, metadata_json FROM conversations WHERE conv_id IN "
            f"({','.join('?' * len(batch))})", batch,
        ):
            try:
                digest = json.loads(meta or "{}").get("raw_digest")
            except (ValueError, AttributeError):
                digest = None
            if isinstance(digest, str):
                out[str(cid)] = digest
    return out


def _scope(conn: sqlite3.Connection, result: IngestResult, changed: set[str],
           prior: Mapping[str, str], prior_evidence: Mapping[str, str] | None = None,
           config: AitopsyConfig | None = None) -> tuple[IngestResult, set[str]]:
    """Restrict ``result`` to the change closure; drop bootstrap chats proven unchanged."""
    ids = [c.conv_id for c in result.conversations]
    post = _digests(conn, ids)
    prior_evidence = prior_evidence or {}
    post_evidence = inc.evidence_fingerprints(conn, (c for c in ids if c in prior_evidence))
    unchanged = {
        c for c in ids if c in prior and (
            prior[c] == post.get(c)
            or (c in prior_evidence and prior_evidence[c] == post_evidence.get(c))
        )
    }
    coverage = inc.final_coverage(
        conn, unchanged, revisit_withheld=config is not None and private_profile_reader(config),
    )
    proven = {c for c in unchanged if coverage.get(c, False)}
    if proven and config is not None:
        from aitopsy.pipeline.triage import restricted_reason  # local: triage -> ingest
        from aitopsy.policy.restricted import matcher_for

        matcher = matcher_for(config)
        proven -= {c.conv_id for c in result.conversations if c.conv_id in proven
                   and restricted_reason(conn, c, matcher) is not None}
    by_id = {c.conv_id: c for c in result.conversations}
    keep = {c.conv_id for c in result.conversations if c.conv_id not in proven
            and (c.conv_id in changed or changed & set(c.source_conv_ids))}
    grew = True
    while grew:  # a kept copy (duplicate or fork) whose root no completed run covers
        grew = False  # pulls the root in
        for cid in list(keep):
            conv = by_id[cid]
            root = (conv.duplicate.lineage_of if conv.duplicate is not None
                    else conv.lineage.of if conv.lineage is not None else None)
            if root and root not in keep and root in by_id and not _covered(conn, root):
                keep.add(root)
                grew = True
    scoped = dataclasses.replace(
        result, conversations=[c for c in result.conversations if c.conv_id in keep],
        empty=[c for c in result.empty if c in changed],
        withheld=[w for w in result.withheld if w[0] in changed],
        codex_settlements=[r for r in result.codex_settlements if r[0] in changed],
        unparseable=[u for u in result.unparseable if u[0] in changed],
    )
    return scoped, proven


def _members(prep: PreparedStore, ids: Mapping[str, str],
             result: IngestResult) -> dict[str, str]:
    canon = {src: c.conv_id for c in result.conversations for src in c.source_conv_ids}
    return {cursors.native_hash(n): canon.get(cid, cid) for n, cid in ids.items()}


def _new_run_id() -> str:
    return f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{pysecrets.token_hex(3)}"


def _abandon(conn: sqlite3.Connection, run_id: str) -> None:
    with immediate(conn):
        conn.execute("UPDATE runs SET status = 'ABANDONED' WHERE run_id = ? "
                     "AND status <> 'COMPLETED'", (run_id,))
        cursors.abandon_cursors(conn, run_id)


def _stale(conn: sqlite3.Connection, run_id: str) -> bool:
    row = conn.execute("SELECT status, created_at FROM runs WHERE run_id = ?",
                       (run_id,)).fetchone()
    if row is None or row[0] != "PLANNED":
        return False
    try:
        made = datetime.strptime(str(row[1]), "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    except ValueError:
        return False  # unknown age: never steal a reservation that may still be live
    return datetime.now(UTC) - made > timedelta(seconds=STALE_RESERVATION_S)


def _retire_failed(conn: sqlite3.Connection, busy: Mapping[str, set[str]]) -> dict[str, set[str]]:
    live: dict[str, set[str]] = {}
    for run_id, staged in busy.items():
        row = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is not None and row[0] == "FAILED":
            cursors.abandon_cursors(conn, run_id)
        else:
            live[run_id] = staged
    return live


def _inflight(conn: sqlite3.Connection, store_ids: set[str]) -> str | None:
    """The run to resume, ``None`` when free; raises on a partial overlap."""
    pending = _retire_failed(conn, cursors.pending_runs(conn, store_ids))
    for run_id, staged in sorted(pending.items()):
        if _stale(conn, run_id):
            _abandon(conn, run_id)
            continue
        if not staged <= store_ids:
            raise DeltaBusyError(
                f"in-flight incremental run {run_id} covers other stores; retry later",
                details={"run_id": run_id, "staged_stores": sorted(staged),
                         "selected_stores": sorted(store_ids)},
            )
        return run_id
    return None


def _reserve(conn: sqlite3.Connection, config: AitopsyConfig,
             prepared: list[PreparedStore]) -> str:
    run_id = _new_run_id()
    try:
        with immediate(conn):
            busy = _retire_failed(conn, cursors.pending_runs(conn, {p.store_id for p in prepared}))
            if busy:
                raise DeltaBusyError("another incremental run reserved these stores first",
                                     details={"runs": sorted(busy)})
            ledger.create_run(conn, run_id, segment_turns=config.sources.segment_turns)
            now = utc_now_iso()
            for p in prepared:  # the staged rows reference the exact closed snapshots
                ppers.insert_snapshot(conn, p.snapshot, p.manifest, now)
            cursors.stage_cursors(conn, run_id, prepared, mode="DELTA")
    except sqlite3.IntegrityError as exc:
        if "run_store_deltas" not in str(exc):
            raise
        raise DeltaBusyError("another incremental run reserved these stores first") from exc
    return run_id


def _execute(conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str, *,
             resume: bool, backend_factory: BackendFactory | None, judge: Any) -> dict[str, Any]:
    from aitopsy.pipeline.runner import execute_run  # local: runner imports finalize

    backend = backend_factory() if backend_factory is not None else None
    return execute_run(conn, paths, config, plan_id=run_id, resume=resume, backend=backend,
                       judge=judge)


def _committed(conn: sqlite3.Connection, run_id: str) -> bool:
    row = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN phase = 'COMMITTED' THEN 1 ELSE 0 END) "
        "FROM run_store_deltas WHERE run_id = ?", (run_id,),
    ).fetchone()
    return bool(row and int(row[0]) and int(row[1] or 0) == int(row[0]))


def _receipt(conn: sqlite3.Connection, run_id: str) -> dict[str, int]:
    totals = dict.fromkeys(("stores", "added", "changed", "removed", "unreadable_changed"), 0)
    for (raw,) in conn.execute("SELECT changes_json FROM run_store_deltas WHERE run_id = ?",
                               (run_id,)):
        body = json.loads(raw or "{}")
        totals["stores"] += 1
        for key in ("added", "changed", "removed"):
            totals[key] += len(body.get(key) or ())
        totals["unreadable_changed"] += len(body.get("unreadable_added") or ()) + len(
            body.get("unreadable_removed") or ())
    return totals


def _payload(conn: sqlite3.Connection, run_id: str, out: Mapping[str, Any], *,
             bootstrap: bool, **extra: Any) -> dict[str, Any]:
    acct = ledger.accounting(conn, run_id)
    return {"status": out.get("status"), "run_id": run_id, **_receipt(conn, run_id),
            "frozen_chats": acct.chats_total, "bootstrap": bootstrap,
            "cursor_committed": _committed(conn, run_id), "accounting": acct.to_dict(),
            **({"quality_warnings": out["quality_warnings"]}
               if out.get("quality_warnings") else {}),
            **extra}


def execute_incremental(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    store_id: str | None = None, harness: str | None = None,
    backend_factory: BackendFactory | None = None, adapters: Mapping[str, Any] | None = None,
    judge: Any = None, preset: str = "balanced",
) -> dict[str, Any]:
    """Run (or resume) one incremental delta over the selected stores (see module doc)."""
    sel = select_stores(conn, paths, config, store_id=store_id, harness=harness,
                        adapters=adapters)
    ready = {c.store_id for c in sel.candidates if c.status.value == "READY"}
    resume_id = _inflight(conn, ready)
    if resume_id is not None:
        mode = conn.execute("SELECT COUNT(*) FROM run_store_deltas WHERE run_id = ? "
                            "AND mode = 'FULL'", (resume_id,)).fetchone()[0]
        out = _execute(conn, paths, config, resume_id, resume=True,
                       backend_factory=backend_factory, judge=judge)
        return _payload(conn, resume_id, out, bootstrap=bool(mode), resumed=True,
                        issues=sel.issues)
    prepared = prepare_stores(conn, paths, config, store_id=store_id, harness=harness,
                              selection=sel)
    if ready and not prepared and sel.issues:
        raise AccessError(sel.issues[0].get("message") or "selected stores failed to prepare",
                          details={"issues": sel.issues})
    # What keeps this run from seeing every selected store (a failed preparation, a
    # truncated discovery): no thread-history chat is admitted for the first time then.
    problems = ["stores"] if sel.truncated or any(
        may_hold_thread(str(i.get("adapter_id") or CODEX),
                        sel.adapters.get(str(i.get("adapter_id") or "")))
        for i in sel.issues) else []
    seen = [(c.store_id, c.adapter_id, c.path, c.status.value)
            for c in (sel.report.candidates if sel.report is not None else sel.candidates)]
    dependents, unlinked, unsound = codex_dependents(
        conn, paths, config, prepared, adapters=sel.adapters, problems=problems,
        discovered=seen)
    if unlinked:  # not read, cursor untouched: tried again by the next run
        prepared = [p for p in prepared if p.store_id not in unlinked]
        sel.issues.append({"code": "links_unread_store_skipped", "stores": len(unlinked),
                           "message": "store not read: its links could not be read"})
        problems = [*problems, "links"]
    if all(p.is_noop() for p in prepared) and not dependents:
        return {"status": "NO_CHANGES", "run_id": None, "stores": len(prepared), "added": 0,
                "stores_without_decode": sum(p.proven_unchanged for p in prepared),
                "changed": 0, "removed": 0, "unreadable_changed": 0, "frozen_chats": 0,
                "bootstrap": False, "cursor_committed": False, "issues": sel.issues}
    run_id = _reserve(conn, config, prepared)
    bootstrap = any(p.bootstrap for p in prepared)
    try:
        ids = _changed_ids(prepared)
        for store, per in dependents.items():  # settled by the index, not by their own items
            for native, cid in per.items():
                ids.setdefault(store, {}).setdefault(native, cid)
        changed = {cid for per in ids.values() for cid in per.values()}
        # Every planned chat (a bootstrap store's whole manifest, a delta store's changes)
        # and the identities derived from it for another project (``<id>~<digest>``): a
        # change that lands byte-for-byte on a recorded, covered version (a session moved
        # back to its workspace) is proven, not re-mapped. Only a re-baseline also proves
        # an equal evidence fingerprint (a delta change of metadata alone is re-planned).
        derived = inc.derived_ids(conn, changed)
        prior = _digests(conn, {*changed, *(d for ds in derived.values() for d in ds)})
        full = {c for p in prepared if p.bootstrap for c in ids[p.store_id].values()}
        rebaseline = {*full, *(d for c in full for d in derived.get(c, ()))}
        prior_evidence = inc.evidence_fingerprints(conn, (c for c in prior if c in rebaseline))
        result = ingest(conn, paths, config, run_id=run_id, prepared_stores=prepared,
                        only_natives={s: set(per) for s, per in ids.items()},
                        adapters=sel.adapters, source_problems=problems, discovered=seen,
                        rewrite=unsound, unlinked_stores=unlinked)
        scoped, proven = _scope(conn, result, changed, prior, prior_evidence, config)
        for p in prepared:
            cursors.record_members(conn, run_id, p.store_id, _members(p, ids[p.store_id], result))
        caps = budget.resolve_caps(config, preset)
        plan = finish_plan(
            conn, paths, config, run_id, scoped, preset=preset, exclusions=sel.exclusions,
            caps=caps, explicit_roots=sel.roots,
            extra={"incremental": {"stores": sorted(p.store_id for p in prepared),
                                   "bootstrap": bootstrap, "proven_unchanged": len(proven)}},
        )
    except BaseException:
        _abandon(conn, run_id)
        raise
    out = _execute(conn, paths, config, run_id, resume=False, backend_factory=backend_factory,
                   judge=judge)
    return _payload(conn, run_id, out, bootstrap=bootstrap, resumed=False,
                    proven_unchanged=len(proven), seeded=plan.get("seeded", {}),
                    issues=sel.issues)


__all__ = ["STALE_RESERVATION_S", "DeltaBusyError", "execute_incremental"]
