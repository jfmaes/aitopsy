"""Stage-0 blackboard ingest: discover -> snapshot -> decode -> normalize -> persist -> project.

Everything here is deterministic and zero-LLM. Discovery honors an explicit
``roots`` override strictly (the OS home is never consulted then), so tests and
temp-home onboarding never touch a real profile. Every discovered chat enters the
frozen denominator: empty chats freeze as ``EXCLUDED_EMPTY``, undecodable chats as
``UNPARSEABLE``, wrapper/fork copies as ``EXCLUDED_DUPLICATE_*``, private chats with
no private backend as ``EXCLUDED_PRIVATE_DEFERRED`` — so ``UNACCOUNTED`` only ever
counts work that still owes a disposition. Unreadable manifest entries freeze as
``UNPARSEABLE`` too, adapter ``links()`` wrapper edges collapse onto their canonical
chat, and an ``import-export`` archive staged in ``inbox/`` keeps its registered
``export-*`` store id instead of being registered twice.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.config import AitopsyConfig
from aitopsy.discovery import override_roots, resolve_roots, scan
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef, SourceAdapter, StoreStatus
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence import (
    RawConversation,
    normalize_batch,
    open_projection,
    project_conversation,
    resolve_span_ref,
)
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.evidence.normalize import NormalizedBatch, NormalizedConversation
from aitopsy.evidence.projection_history import pin_prior_runs
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.paths import AppPaths
from aitopsy.pipeline import codex_binding as cx
from aitopsy.pipeline import incremental as inc
from aitopsy.pipeline import ingest_helpers as ihelp
from aitopsy.pipeline import links as plinks
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.codex_binding import CodexWorkspaceBinder, is_history_ref
from aitopsy.policy.restricted import matcher_for
from aitopsy.snapshot import SnapshotDamagedError, SnapshotIncompleteError, take_snapshot
from aitopsy.sources._base import digest_records, unreadable_digest
from aitopsy.sources._util import conv_id_for

PROJECTION_FILENAME = "projection.sqlite"
_DECODE_ERRORS = (AitopsyError, OSError, sqlite3.Error, ValueError, KeyError, TypeError)


def projection_path(paths: AppPaths) -> Path:
    return paths.state_dir / PROJECTION_FILENAME


def open_run_projection(paths: AppPaths) -> sqlite3.Connection:
    return open_projection(projection_path(paths))


def _is_path_pattern(pattern: str) -> bool:
    return any(ch in pattern for ch in "/\\") or pattern.startswith("~")


def discovery_roots(
    config: AitopsyConfig, roots: Sequence[Path] | None = None, exclusions: Sequence[str] = ()
) -> DiscoveryRoots:
    """Resolve discovery roots; an explicit ``roots`` override replaces the OS home."""
    path_excl = tuple(p for p in exclusions if _is_path_pattern(p))
    if roots is not None:
        try:
            return override_roots(config.sources, roots, exclusions=path_excl)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
    base = resolve_roots(config.sources)
    return dataclasses.replace(base, exclude=(*base.exclude, *path_excl))


@dataclass(slots=True)
class IngestResult:
    conversations: list[NormalizedConversation] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)
    unparseable: list[tuple[str, str]] = field(default_factory=list)
    stores: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    excluded_paths: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    discovery_truncated: bool = False  # an inspection bound may have skipped sources
    restricted_excluded: int = 0  # stores refused as restricted workspaces (never named)
    projected_turns: int = 0
    link_duplicates: dict[str, str] = field(default_factory=dict)
    # Chats deliberately not read: ``(conv id, reason)`` (pipeline.codex_binding.REASONS).
    withheld: list[tuple[str, str]] = field(default_factory=list)
    # How each chat the Codex ownership rule decided on was settled; written as receipts
    # with the run's freeze: ``(conv id, store id, settlement, outcome, chat digest)``.
    codex_settlements: list[tuple[str, str, str, str, str]] = field(default_factory=list)
    # Prompts a chat of this run holds on the board and no other store owned before:
    # ``(thread, prompt digest, side)``, written as claims with the run's freeze.
    codex_prompts: list[tuple[str, str, str]] = field(default_factory=list)
    links: int = 0
    collapsed_links: int = 0

    def to_dict(self) -> dict[str, Any]:
        convs = self.conversations
        return {
            "conversations": len(convs),
            "duplicates": sum(1 for c in convs if c.duplicate is not None),
            "turns": sum(len(c.events) for c in convs),
            "empty": len(self.empty),
            "withheld": len(self.withheld),
            "unparseable": len(self.unparseable),
            **{k: getattr(self, k) for k in ("stores", "issues", "excluded_paths", "unreadable")},
            "discovery_truncated": self.discovery_truncated,
            "restricted_excluded": self.restricted_excluded,
            "projected_turns": self.projected_turns,
            "links": self.links, "link_duplicates": len(self.link_duplicates),
            "collapsed_links": self.collapsed_links,
        }


def _conv_id(adapter: Any, adapter_id: str, ref: NativeChatRef) -> str:
    conv_fn = getattr(adapter, "conv_id", None)
    return (
        conv_fn(ref)
        if callable(conv_fn)
        else conv_id_for(adapter_id, ref.native_id, ref.store_id)
    )


def _select_component_raws(
    raws: list[RawConversation], selected: set[str]
) -> list[RawConversation]:
    """Keep only linked components that contain a selected (added/changed) chat."""
    return [r for comp in inc.linked_components(raws)
            if any(r.conv_id in selected for r in comp) for r in comp]


def codex_binder(
    conn: sqlite3.Connection, config: AitopsyConfig,
    staged: Sequence[tuple[Any, Any, Any, Any, Sequence[tuple[str, str, str]]]], *,
    adapters: Mapping[str, Any] | None = None, problems: Sequence[str] = (),
    discovered: Sequence[tuple[str, str, str, str]] = (),
    unlinked: Iterable[str] = (), unprobed: Iterable[str] = (),
    paths: AppPaths | None = None,
) -> CodexWorkspaceBinder:
    """The Codex ownership rule over the stores a run stages, its facts made durable.

    ``staged`` holds ``(candidate, adapter, snapshot, manifest, links)`` per store.
    ``problems`` names what keeps the run from seeing everything (a failed snapshot or
    link extraction, a truncated discovery). ``discovered`` lists every store the run's
    discovery saw, staged or not, as ``(store id, adapter id, path, status)``.
    ``unlinked`` names the stores whose wrapper links could not be read (staged or not),
    ``unprobed`` the staged ones whose links were not asked for. ``paths`` locates the
    projection, where the turns of a write that never froze are put back.
    """
    codex = CodexWorkspaceBinder(
        conn, matcher_for(config), adapters=adapters,
        projection=None if paths is None else projection_path(paths))
    for why in problems:
        codex.incomplete(why)
    for store_id, adapter_id, path, status in discovered:
        codex.discover(store_id, adapter_id, path, status)
    failed, skipped = set(unlinked), set(unprobed)
    for store_id in failed:
        codex.linked(store_id, False)
    for cand, adapter, *_rest in staged:
        if (cand.adapter_id != cx.CODEX and callable(getattr(adapter, "links", None))
                and cand.store_id not in failed | skipped):
            codex.linked(cand.store_id, True)
    for cand, adapter, snap, manifest, links in staged:  # index facts, every copy of a thread
        codex.stage(cand.store_id)
        codex.learn(cand.adapter_id, adapter, snap)
        for ref in manifest.chats:
            codex.register(cand.adapter_id, cand.store_id,
                           _conv_id(adapter, cand.adapter_id, ref), ref.native_id, ref.locator)
        for item in manifest.unreadable:
            codex.unreadable(cand.adapter_id, item)
        for src, dst, kind in links:
            codex.link(cand.adapter_id, cand.store_id, src, dst, kind)
    codex.settle()
    return codex


def ingest(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    roots: Sequence[Path] | None = None, exclusions: Sequence[str] = (),
    adapters: Mapping[str, SourceAdapter] | None = None, run_id: str | None = None,
    prepared_stores: Sequence[Any] | None = None,
    only_natives: Mapping[str, set[str]] | None = None,
    source_problems: Sequence[str] = (),
    discovered: Sequence[tuple[str, str, str, str]] = (),
    rewrite: Iterable[str] = (), unlinked_stores: Iterable[str] = (),
) -> IngestResult:
    """Snapshot every READY store, normalize all chats, and persist evidence + projection.

    ``prepared_stores`` (from :func:`aitopsy.pipeline.delta_sources.prepare_stores`)
    skips discovery and reuses each store's exact closed snapshot and manifest.
    ``only_natives`` (``store_id -> native ids``) restricts the result to those chats
    plus the trusted wrapper/session companions linked to them; unrelated unchanged
    chats are read for link discovery only and never enter the result.
    ``source_problems`` names what kept the caller from preparing every selected store,
    and ``discovered`` the stores its discovery saw (:func:`codex_binder`). ``rewrite``
    names thread-history chats whose projection cannot be trusted (it does not match the
    board, or what their receipt stands for): it is dropped first, so they are written
    again instead of being reused. ``unlinked_stores`` names stores the caller left out
    because their wrapper links could not be read.
    """
    paths.ensure()
    result = IngestResult()
    problems = list(source_problems)
    seen_stores = list(discovered)
    if prepared_stores is None:
        if adapters is None:
            from aitopsy.sources import discover_all

            adapters = discover_all()
        found = discovery_roots(config, roots, exclusions)
        inbox = paths.state_dir / "inbox"
        if inbox.is_dir() and str(inbox) not in found.all_roots():
            found = dataclasses.replace(found, extra_roots=(*found.extra_roots, str(inbox)))
        report = scan(found, adapters.values(), config=config)  # the configured matcher
        result.excluded_paths = list(report.excluded)
        result.issues.extend(dataclasses.asdict(i) for i in report.issues)
        result.discovery_truncated = report.truncated
        result.restricted_excluded = report.restricted
    staged: list[tuple[Any, Any, Any, Any, list[tuple[str, str, str]], dict[str, Any], int]] = []
    native_counts: Counter[str] = Counter()
    refs: dict[str, dict[str, Any]] = {}
    turn_meta: dict[tuple[str, str], dict[str, Any]] = {}
    workspace_dirs: dict[str, str] = {}
    raw_links: list[tuple[str, str, str]] = []
    now = utc_now_iso()
    if prepared_stores is not None:
        frozen = [(p.candidate, p.adapter, p.snapshot, p.manifest) for p in prepared_stores]
    else:
        frozen = []
        for cand in plinks.dedupe_candidates(report.candidates, plinks.registered_imports(conn)):
            with immediate(conn):
                ppers.upsert_store(conn, cand, now)
            result.stores.append({"store_id": cand.store_id, "adapter_id": cand.adapter_id,
                                  "status": cand.status.value})
            seen_stores.append((cand.store_id, cand.adapter_id, cand.path, cand.status.value))
            if cand.status is not StoreStatus.READY:
                continue
            adapter = adapters[cand.adapter_id]
            try:
                spec = adapter.snapshot_spec(cand, str(paths.snapshots_dir))
                take = getattr(adapter, "take_snapshot", None)
                snap = take(spec) if callable(take) else take_snapshot(
                    spec, path_filter=report.member_filter(cand.path))  # kernel-side filter
                manifest = adapter.manifest(snap)
            except _DECODE_ERRORS as exc:
                specific = isinstance(exc, (SnapshotIncompleteError, SnapshotDamagedError))
                result.issues.append({"adapter_id": cand.adapter_id, "path": cand.path,
                                      "code": exc.code if specific else "snapshot_failed",
                                      "message": f"{type(exc).__name__}: {exc}"[:300]})
                if cx.may_hold_thread(cand.adapter_id, adapter):
                    problems.append("snapshot")  # it may hold or wrap a Codex thread
                continue
            frozen.append((cand, adapter, snap, manifest))
    guarded = cx.has_history_owner(conn)
    unlinked: set[str] = set(unlinked_stores)
    for rank, (cand, adapter, snap, manifest) in enumerate(frozen):
        seen_issues = len(result.issues)
        snap_links = plinks.collect_links(adapter, snap, result)
        if len(result.issues) != seen_issues:
            problems.append("links")
            unlinked.add(cand.store_id)  # outstanding until its links can be read
            if guarded and cand.adapter_id != cx.CODEX:
                # Its bindings cannot be read, so which of its chats wrap a thread a
                # thread-history chat owns is unknown: none of them is read in this run.
                result.issues.append({"code": "links_unread_store_skipped",
                                      "adapter_id": cand.adapter_id,
                                      "message": "store not read: its links could not be read"})
                with immediate(conn):  # on record: its bindings are read once they can be
                    ppers.upsert_store(conn, cand, now)
                    ppers.insert_snapshot(conn, snap, manifest, now)
                continue
        with immediate(conn):
            if prepared_stores is not None:
                ppers.upsert_store(conn, cand, now)
                result.stores.append({"store_id": cand.store_id, "adapter_id": cand.adapter_id,
                                      "status": cand.status.value})
            ppers.insert_snapshot(conn, snap, manifest, now)
        base = {"store_id": cand.store_id, "snapshot_id": snap.snapshot_id,
                "harness": cand.adapter_id}
        for item in manifest.unreadable:
            result.unreadable.append(f"{cand.store_id}:{item}")
            ref = NativeChatRef(cand.store_id, snap.snapshot_id, str(item), str(item))
            cid = _conv_id(adapter, cand.adapter_id, ref)
            if cid not in refs:
                refs[cid] = {**base, "native_id": ref.native_id, "locator": ref.locator,
                             "title": None}
                result.unparseable.append((cid, "unreadable manifest entry"))
        raw_links += snap_links
        # A thread-history chat is an island: its id is no reason to group other chats.
        history_store = cand.adapter_id == cx.CODEX
        native_counts.update(ref.native_id for ref in manifest.chats if ref.native_id
                             and not (history_store and is_history_ref(ref.locator)))
        staged.append((cand, adapter, snap, manifest, snap_links, base, rank))
    linked_natives = (
        {n for s, d, _ in raw_links for n in (s, d)}
        | {nid for nid, cnt in native_counts.items() if cnt > 1}
    )
    hosts, secrets = config.privacy.parameterize_hosts, config.privacy.parameterize_secrets
    if result.discovery_truncated:
        problems.append("discovery")
    codex = codex_binder(conn, config, [st[:5] for st in staged], adapters=adapters,
                         problems=problems, discovered=seen_stores, unlinked=unlinked,
                         paths=paths)
    prompt_logs: set[str] = set()  # prompt-log chats: read after the history chats
    # prompts a chat brings that nobody owns yet: chat -> (session, side, prompts); claimed
    # once the chat's evidence is on the board
    unclaimed: dict[str, tuple[Any, str, list[str]]] = {}
    distrusted = set(rewrite)
    late_stream: list[RawConversation] = []
    digests: dict[str, str] = {}  # thread-history chats read here -> the digest of their items
    late: set[str] = set()  # chats found to compete with a thread-history owner while read
    history_ids: set[str] = set()
    ag_map = ihelp.antigravity_transcript_map(staged, _conv_id)
    sup_edges: list[tuple[str, str, str]] = []
    backstop = ihelp.BackstopTracker()
    flushed: set[str] = set()  # chats normalized while reading (may need a class refresh)
    stale: set[str] = set()
    stream_buf: list[RawConversation] = []
    deferred_raws: list[RawConversation] = []
    companions: list[RawConversation] = []
    selected: set[str] = set()
    proj = open_run_projection(paths)
    try:
        if codex.enabled:
            cx.forget_kept_turns(conn, proj)  # of runs that froze since

        def _proj_chunk(pdb: sqlite3.Connection, chunk_batch: NormalizedBatch) -> int:
            pin_prior_runs(conn, pdb, [c.conv_id for c in chunk_batch.conversations])
            # held open: flush_raw_slice commits it only after the board recorded the chunk
            return ppers.project_chunk(
                pdb, chunk_batch, refs, config, result, project_fn=project_conversation,
                hold=True,
            )

        def _norm_with_backstop(
            chunk: Sequence[RawConversation], cfg: AitopsyConfig, ts: str, res: IngestResult
        ) -> NormalizedBatch:
            return ihelp.normalize_chunk(
                chunk, cfg, ts, res, injected_hashes=backstop.hashes(),
                repeated_hashes=backstop.repeated(), normalize_fn=normalize_batch,
                bound=inc.identity_bindings(conn, chunk),  # recorded identities keep projects
            )

        def _flush(buf: list[RawConversation], *, early: bool = False) -> None:
            if early:
                flushed.update(r.conv_id for r in buf)
            inc.flush_raw_slice(
                conn, proj, buf, config=config, run_id=run_id, now=now, result=result, refs=refs,
                turn_meta=turn_meta, workspace_dirs=workspace_dirs, hosts=hosts, secrets=secrets,
                normalize_fn=_norm_with_backstop, project_slice_fn=_proj_chunk,
                persist_fn=ppers.persist_batch, digest_extra=backstop.signature,
            )

        def _withhold(cand: Any, base: Mapping[str, Any], ref: NativeChatRef, cid: str,
                      verdict: cx.Verdict, digest: str = "") -> None:
            """Not read at all: no turn, title, companion or recurring block of it exists."""
            refs[cid] = {**base, "native_id": ref.native_id, "locator": ref.locator,
                         "title": None}
            result.withheld.append((cid, verdict.withhold))
            result.codex_settlements.append(
                (cid, cand.store_id, cx.WITHHELD, verdict.outcome, digest))

        def _read(cand: Any, adapter: Any, snap: Any, ref: NativeChatRef, cid: str,
                  snap_links: list[tuple[str, str, str]], rank: int, *, observe: bool = True,
                  verdict: cx.Verdict | None = None) -> tuple[RawConversation, int]:
            sup = ihelp.superseded_antigravity_target(
                cand.adapter_id, cand.kind, ref.native_id, ag_map
            )
            records = list(adapter.read_chat(snap, ref))
            own = [{"kind": k, "dst_native_id": d} for s, d, k in snap_links if s == ref.native_id]
            if sup:  # a hint only: normalization keeps the alias unless proven redundant
                own.append({"kind": "superseded_by", "dst_conv_id": sup})
                sup_edges.append((cid, sup, "derived_from"))
            raw, model = ihelp.raw_conversation(
                cid, snap.snapshot_id, cand, ref, records, config, rank, turn_meta, own
            )
            if sup:
                raw = dataclasses.replace(raw, native_id=None, provider_session_id=None)
            refs[cid]["model"] = model
            history = verdict is not None
            if verdict is not None:
                # An island: the index names its workspace and origin before anything sees
                # its turns, and nothing can join it to another conversation.
                digests[cid] = digest_records(records, ref)
                raw, fresh = codex.own_prompts(codex.bound(raw, verdict), ref.native_id,
                                               cx.HISTORY)
                unclaimed[cid] = (ref.native_id, cx.HISTORY, fresh)
            elif codex.session(cand.adapter_id, cid,
                               raw.provider_session_id or raw.delegation_id):
                late.add(cid)  # it names a thread a thread-history chat owns: not read
                return dataclasses.replace(raw, turns=()), 0
            if raw.cwd and not is_untrusted_store(cand.adapter_id):
                wdir = normalize_workspace_path(raw.cwd)
                if wdir:
                    workspace_dirs[cid] = wdir
                    if not history:  # an index fact is not a session's own workspace
                        codex.observe(cand.adapter_id, ref.native_id, wdir)
            # A thread-history chat is no witness: recurrence in it never changes how a
            # chat of another store is classified.
            for witness in backstop.observe([raw]) if observe and not history else ():
                if witness in flushed:
                    stale.add(witness)
            return raw, ihelp.damaged_records(records)

        history_later: list[tuple[Any, Any, Any, NativeChatRef, str, dict[str, Any], int]] = []
        for cand, adapter, snap, manifest, snap_links, base, rank in staged:
            keep = None if only_natives is None else only_natives.get(cand.store_id, set())
            for ref in manifest.chats:
                cid = _conv_id(adapter, cand.adapter_id, ref)
                # a chat read again without a blocked source is part of the run
                chosen = keep is None or ref.native_id in keep or cid in codex.refresh
                if cand.adapter_id == cx.CODEX and is_history_ref(ref.locator):
                    history_ids.add(cid)
                    if chosen:  # decided last, once every other copy of its thread is known
                        history_later.append((cand, adapter, snap, ref, cid, base, rank))
                    continue
                verdict = codex.verdict(cand.adapter_id, cid, ref.native_id, ref.locator)
                if verdict is not None and verdict.withhold:  # a blocked late arrival
                    if chosen:
                        selected.add(cid)
                        _withhold(cand, base, ref, cid, verdict)
                    continue
                if chosen:
                    selected.add(cid)
                refs[cid] = {
                    **base, "native_id": ref.native_id, "locator": ref.locator, "title": ref.title
                }
                try:
                    raw, damaged = _read(cand, adapter, snap, ref, cid, snap_links, rank)
                except Exception as exc:
                    if not ppers.is_isolated_error(exc):
                        raise
                    for k in [k for k in turn_meta if k[0] == cid]:
                        del turn_meta[k]
                    if chosen:
                        ihelp.mark_unparseable(result, cid, exc)
                    continue
                if cand.adapter_id == cx.CODEX and cx.chat_kind(
                        ref.native_id, ref.locator) == "prompts":
                    prompt_logs.add(cid)  # selected or a companion: the overlap rule applies
                if cid in late:
                    _forget(cid, refs, turn_meta, workspace_dirs)
                    if chosen:
                        _withhold(cand, base, ref, cid,
                                  cx.Verdict(withhold=codex.blocked(cid) or cx.COMPETING))
                elif not chosen:  # delta: link-discovery read only
                    if raw.turns and inc.is_linked_raw(raw, linked_natives):
                        companions.append(raw)
                    else:
                        _forget(cid, refs, turn_meta, workspace_dirs)
                elif not raw.turns and damaged:  # a damaged source, never "empty"
                    result.unparseable.append((cid, f"damaged source: {damaged} unreadable rows"))
                elif not raw.turns:
                    result.empty.append(cid)
                else:
                    if damaged:
                        result.issues.append({"code": "damaged_rows", "conv_id": cid,
                                              "rows": damaged, "message":
                                              f"{damaged} unreadable rows skipped"})
                    prompts = cid in prompt_logs
                    if inc.is_linked_raw(raw, linked_natives):
                        deferred_raws.append(raw)
                    elif codex.wants(cand.adapter_id, raw):
                        codex.hold(raw)  # bound once every session workspace has been seen
                    elif prompts:
                        late_stream.append(raw)  # after the history chats, like the held
                    else:
                        stream_buf.append(raw)
                        if len(stream_buf) >= 250:
                            _flush(stream_buf, early=True)
        for cand, adapter, snap, ref, cid, base, rank in history_later:
            # A thread-history chat: read last, admitted only as the one owner of its
            # thread, and normalized alone so no proof can tie it to another chat.
            selected.add(cid)
            verdict = codex.verdict(cx.CODEX, cid, ref.native_id, ref.locator) or cx.Verdict(
                withhold=cx.INCOMPLETE)
            if not verdict.withhold and not codex.claim(cid, ref.native_id):
                verdict = cx.Verdict(withhold=cx.COMPETING)
            if verdict.withhold:
                _withhold(cand, base, ref, cid, verdict, _digest_of(adapter, snap, ref))
                continue
            refs[cid] = {**base, "native_id": ref.native_id, "locator": ref.locator,
                         "title": None}
            settlement, before = cx.FAILED, len(result.conversations)
            try:
                raw, damaged = _read(cand, adapter, snap, ref, cid, [], rank, verdict=verdict)
            except Exception as exc:
                if not ppers.is_isolated_error(exc):
                    raise
                for k in [k for k in turn_meta if k[0] == cid]:
                    del turn_meta[k]
                ihelp.mark_unparseable(result, cid, exc)
                digests[cid] = unreadable_digest(exc)  # what change detection records too
            else:
                if raw.turns and codex.shielded(cid, ref.native_id, raw):
                    # It would record a turn withdrawn from a chat whose binding cannot be
                    # read: blocked instead, and nothing of this read is recorded.
                    _forget(cid, {}, turn_meta, workspace_dirs)
                    _withhold(cand, base, ref, cid, cx.Verdict(withhold=cx.COMPETING),
                              digests.get(cid, ""))
                    unclaimed.pop(cid, None)
                    continue
                if not raw.turns and damaged:
                    result.unparseable.append((cid, f"damaged source: {damaged} unreadable rows"))
                elif not raw.turns:
                    result.empty.append(cid)
                    settlement = cx.EMPTY
                else:
                    if damaged:
                        result.issues.append({"code": "damaged_rows", "conv_id": cid,
                                              "rows": damaged, "message":
                                              f"{damaged} unreadable rows skipped"})
                    # What the board records for it is kept first: should this run never
                    # freeze, the next one puts it back before it decides anything.
                    cx.remember(conn, proj, cid, cand.store_id, run_id)
                    if cid in distrusted:  # never reused from a projection in doubt
                        proj.execute("DELETE FROM projection_turns WHERE conv_id = ?", (cid,))
                        proj.commit()
                    _flush([raw])
                    # read: only when its evidence is on the board, rewritten or reused
                    if any(cid in c.source_conv_ids for c in result.conversations[before:]):
                        settlement = cx.READ
            owed = unclaimed.pop(cid, None)
            if owed is not None and settlement == cx.READ:
                codex.record_prompts(*owed)  # its prompts are on the board: they are its own
            result.codex_settlements.append(
                (cid, cand.store_id, settlement, verdict.outcome, digests.get(cid, "")))
        def _own(raw: RawConversation) -> RawConversation | None:
            """A prompt-log chat without the prompts its session's history chat owns
            (``None``: nothing of it is left). Every prompt-log chat passes here, however
            it is grouped, and only after the history chats were read."""
            session = cx.session_of(raw.native_id)
            mine, fresh = codex.own_prompts(raw, session, cx.PROMPT_LOG)
            if mine.turns:
                unclaimed[raw.conv_id] = (session, cx.PROMPT_LOG, fresh)
                return mine
            _forget(raw.conv_id, {}, turn_meta, workspace_dirs)
            result.empty.append(raw.conv_id)
            return None

        for bound, wdir in codex.release():
            if wdir:
                workspace_dirs[bound.conv_id] = wdir
            late_stream.append(bound)
        stream_buf.extend(mine for raw in late_stream if (mine := _own(raw)) is not None)
        _flush(stream_buf)
        if only_natives is not None:
            deferred_raws = _select_component_raws([*deferred_raws, *companions], selected)
        deferred_raws = [mine for raw in deferred_raws if (
            mine := _own(raw) if raw.conv_id in prompt_logs else raw) is not None]
        _flush(deferred_raws)
        recorded = {src for c in result.conversations for src in c.source_conv_ids}
        for chat, owed in sorted(unclaimed.items()):  # prompt-log chats that were recorded
            if chat in recorded:
                codex.record_prompts(*owed)
        result.codex_prompts = codex.prompt_rows()
        if codex.confirm():  # a rewrite that did not close a blocked chat's evidence
            result.issues.append({"code": "codex_blocked_evidence_withdrawn",
                                  "message": "evidence of a blocked chat withdrawn whole"})
        if stale:  # a block's recurrence class changed after these chats were normalized
            redo = [raw for raw in _reread(staged, stale, _read) if raw.turns]
            again = {raw.conv_id for raw in redo}  # an unreadable re-read keeps its first pass
            result.conversations = [c for c in result.conversations if c.conv_id not in again]
            for start in range(0, len(redo), 250):
                _flush(redo[start: start + 250])
    finally:
        proj.close()
    result.unparseable = list(dict.fromkeys(result.unparseable))
    result.empty = list(dict.fromkeys(result.empty))
    result.withheld = list(dict.fromkeys(result.withheld))
    with immediate(conn):
        ppers.persist_dispositions_rows(conn, result, refs, hosts=hosts, secrets=secrets)
    edges = plinks.resolve_links(  # a thread-history chat is the end of no link
        result, raw_links, {k: v for k, v in refs.items() if k not in history_ids},
        NormalizedBatch(conversations=result.conversations)
    )
    result.links = ppers.persist_links(conn, [*edges, *sup_edges]) + result.collapsed_links
    return result


def _reread(staged: Sequence[Any], wanted: set[str], read: Any) -> list[RawConversation]:
    """Re-read chats normalized before a recurring block's class was final (bounded set)."""
    out: list[RawConversation] = []
    for cand, adapter, snap, manifest, snap_links, _base, rank in staged:
        for ref in manifest.chats:
            cid = _conv_id(adapter, cand.adapter_id, ref)
            if cid not in wanted:
                continue
            try:
                out.append(read(cand, adapter, snap, ref, cid, snap_links, rank,
                                observe=False)[0])
            except Exception as exc:
                if not ppers.is_isolated_error(exc):
                    raise
    return out


def _digest_of(adapter: Any, snap: Any, ref: NativeChatRef) -> str:
    """The store digest of a chat that is not read (decoded for the digest alone)."""
    try:
        return str(adapter.chat_digest(snap, ref) or "")
    except Exception as exc:
        if not ppers.is_isolated_error(exc):
            raise
        return unreadable_digest(exc)


def _forget(cid: str, refs: dict[str, Any], turn_meta: dict[tuple[str, str], Any],
            workspace_dirs: dict[str, str]) -> None:
    refs.pop(cid, None)
    workspace_dirs.pop(cid, None)
    for key in [k for k in turn_meta if k[0] == cid]:
        del turn_meta[key]


def resolve_span_for_show(paths: AppPaths, span_ref: str) -> dict[str, Any]:
    """Resolve + digest-verify a ``SpanRef`` from the local projection (``aitopsy show``)."""
    proj = open_run_projection(paths)
    try:
        conv_id = SpanRef.parse(span_ref).conv_id
        row = proj.execute(
            "SELECT project_id FROM projection_turns WHERE conv_id = ? LIMIT 1", (conv_id,)
        ).fetchone()
        project = (row[0] or None) if row else None
        resolved = resolve_span_ref(proj, span_ref, project_id=project, lane=PrivacyLane.PRIVATE)
    finally:
        proj.close()
    return {
        "span_ref": resolved.span_ref.format(), "text": resolved.text,
        "project_id": resolved.project_id, "privacy_lane": resolved.privacy_lane.value,
        "author_kinds": [a.value for a in resolved.author_kinds], "verified": True,
    }


__all__ = [
    "PROJECTION_FILENAME", "IngestResult", "codex_binder", "discovery_roots", "ingest",
    "open_run_projection", "projection_path", "resolve_span_for_show",
]
