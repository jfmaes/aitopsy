"""Multi-core worker helpers for ``aitopsy transcripts`` (Pass 1/2/3).

Pure Python 3.11+ standard library only. Uses ``forkserver`` on POSIX (never ``fork``,
since SQLite handles may be open) and ``spawn`` on Windows. All inter-process payloads
stay small: workers read/write spill files and per-worker SQLite shards directly on
disk and return only compact metadata + deterministic ordering keys to the parent.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import pickle
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.discovery.roots import configured_filter
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.source import NativeChatRef, Snapshot, StoreCandidate
from aitopsy.errors import AitopsyError
from aitopsy.evidence.backstop import BackstopTracker
from aitopsy.evidence.normalization_types import RawConversation
from aitopsy.evidence.normalize import normalize_batch
from aitopsy.evidence.provenance import normalize_workspace_path, trusted_workspaces
from aitopsy.policy.restricted import matcher_for
from aitopsy.sources._base import digest_records
from aitopsy.telemetry import StreamingTelemetryWriter

CHUNK_MAX_CONVS = 256  # chats per normalization batch
CHUNK_MAX_BYTES = 32 * 1024 * 1024  # bytes per normalization batch
INDEPENDENT_BATCH_CONVS = 4  # bounded sub-batch size for proven independent chats
_GKEY_SEP = "\x1f"


def mp_context() -> mp.context.BaseContext:
    """Safe process start method: ``forkserver`` on POSIX, ``spawn`` on Windows."""
    if os.name == "posix":
        return mp.get_context("forkserver")
    return mp.get_context("spawn")


def resolve_workers(configured: int = 0, *, cap: int = 24) -> int:
    if configured > 0:
        return min(configured, cap)
    return min(cap, max(1, os.cpu_count() or 1))


def make_pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())


# ---------------------------------------------------------------------------
# Pass 1: one chat at a time, and one batch plan for serial and parallel runs
# ---------------------------------------------------------------------------

OK, EMPTY, UNREADABLE, RECOVERED = "ok", "empty", "unreadable", "recovered"


@dataclass(slots=True)
class ChatFacts:
    """What Pass 1 learned about one manifest chat: small, picklable and cacheable.

    ``obs`` are its :class:`BackstopTracker` observations, ``blocks`` the user-block
    digests :meth:`BackstopTracker.signature_of` reads, ``digest`` its
    :func:`aitopsy.pipeline.incremental.raw_digest` (only when a cache is kept) and
    ``member`` the store member it was read from (member-mode stores).
    """

    native_id: str
    locator: str
    title: str | None = None
    project_hint: str | None = None
    state: str = UNREADABLE
    conv_id: str = ""
    refused: bool = False
    gkey: str = ""
    rbytes: int = 0
    obs: list[tuple[bytes, int, str, bool, bool]] = field(default_factory=list)
    blocks: list[bytes] = field(default_factory=list)
    digest: str = ""
    member: str = ""
    gap_candidate: str = ""  # unapproved only, never cached

    @property
    def readable(self) -> bool:
        return self.state in (OK, RECOVERED)


class BatchPlanner:
    """The normalization batches of one store, decided online in manifest order.

    Chats are grouped by workspace (``gkey``); a group is emitted as a batch once it holds
    ``max_convs`` chats or ``max_bytes`` bytes, and the rest are emitted at the end in
    first-seen order. Serial and parallel runs, and incremental runs replaying cached
    facts, all use this one plan, so a fork always meets its parent in the same batch
    whichever process decoded either of them.
    """

    def __init__(self, *, max_convs: int = CHUNK_MAX_CONVS,
                 max_bytes: int = CHUNK_MAX_BYTES) -> None:
        self._max_convs = max_convs
        self._max_bytes = max_bytes
        self._buckets: dict[str, tuple[list[int], int]] = {}

    def add(self, idx: int, gkey: str, rbytes: int) -> list[int] | None:
        """Add chat ``idx``; returns the batch it completes, if any."""
        grp, gbytes = self._buckets.get(gkey, ([], 0))
        grp.append(idx)
        gbytes += rbytes
        if len(grp) >= self._max_convs or gbytes >= self._max_bytes:
            self._buckets[gkey] = ([], 0)
            return grp
        self._buckets[gkey] = (grp, gbytes)
        return None

    def finish(self) -> list[list[int]]:
        """The batches still open, in first-seen workspace order."""
        out = [grp for grp, _b in self._buckets.values() if grp]
        self._buckets.clear()
        return out


def plan_batches(
    chats: Sequence[tuple[str, int]], *, max_convs: int = CHUNK_MAX_CONVS,
    max_bytes: int = CHUNK_MAX_BYTES,
) -> list[list[int]]:
    """Batches (positions into ``chats``) of ``(gkey, rbytes)`` read in manifest order."""
    planner = BatchPlanner(max_convs=max_convs, max_bytes=max_bytes)
    out: list[list[int]] = []
    for idx, (gkey, rbytes) in enumerate(chats):
        done = planner.add(idx, gkey, rbytes)
        if done is not None:
            out.append(done)
    return out + planner.finish()


def _peer_tag(kind: str, value: str) -> str:
    """Compact opaque digest tag linking chats that may interact in ``normalize_batch``."""
    import hashlib

    digest = hashlib.sha256(f"{kind}:{value}".encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{kind}{digest}"


def encode_group_key(ws_key: str, peer_tags: Sequence[str] = ()) -> str:
    """Pack a workspace key and opaque peer-linkage tags into ``ChatFacts.gkey``."""
    clean_ws = ws_key.replace(_GKEY_SEP, "")
    if not peer_tags:
        return clean_ws
    return _GKEY_SEP.join((clean_ws, *dict.fromkeys(peer_tags)))


def decode_group_key(gkey: str) -> tuple[str, tuple[str, ...]]:
    """Inverse of :func:`encode_group_key` (legacy keys without separator have no tags)."""
    if _GKEY_SEP not in gkey:
        return gkey, ()
    parts = gkey.split(_GKEY_SEP)
    return parts[0], tuple(p for p in parts[1:] if p)


def _canonical_first_turns(raw: RawConversation, *, untrusted: bool) -> list[Any]:
    """Select turn(s) that can land at canonical index 0 after ``_order_session``."""
    from aitopsy.domain.evidence import timestamp_key

    if not raw.turns:
        return []
    if untrusted:
        return [raw.turns[0]]
    instants = [timestamp_key(t.ts) for t in raw.turns]
    if all(instants):
        earliest = min(instants)
        return [t for t, inst in zip(raw.turns, instants, strict=True) if inst == earliest]
    return [raw.turns[0]]


def chat_peer_tags(raw: RawConversation) -> tuple[str, ...]:
    """Opaque tags capturing every cross-chat dependency inside ``normalize_batch``.

    Two chats in the same store can only interact during ``normalize_batch`` through:
    shared ``provider_session_id``/``delegation_id``, explicit ``raw.links`` or
    ``parent_session_id`` metadata (including ``superseded_by`` alias hints), store-level
    links (applied in :func:`plan_linked_batches`), duplicate ``conv_id``/``native_id``,
    or a shared canonical turn-0 fingerprint (exact copy, prefix, or fork overlap).
    """
    from aitopsy.domain.evidence import MessageKind
    from aitopsy.errors import PolicyBlockedError
    from aitopsy.evidence.authorship import MessageEnvelope, classify
    from aitopsy.evidence.lineage_links import is_untrusted_store, may_join
    from aitopsy.evidence.lineage_proof import _observation_time, exact_text
    from aitopsy.evidence.lineage_turns import copy_class
    from aitopsy.evidence.normalize import _links, clamp_authorship
    from aitopsy.policy.pii import sanitize

    tags: dict[str, None] = {}
    if may_join(raw.store_kind):
        shared_id = raw.provider_session_id or raw.delegation_id
        if shared_id:
            tags[_peer_tag("s", str(shared_id))] = None
    for link in _links(raw):
        dst_cid = link.get("dst_conv_id")
        dst_nid = link.get("dst_native_id")
        if dst_cid:
            tags[_peer_tag("c", str(dst_cid))] = None
        if dst_nid:
            tags[_peer_tag("n", str(dst_nid))] = None
    untrusted = is_untrusted_store(raw.store_kind)
    for turn in _canonical_first_turns(raw, untrusted=untrusted):
        authorship = clamp_authorship(
            classify(MessageEnvelope(turn.role, turn.text, turn.transport)),
            raw.max_trust,
        )
        visible = authorship.visible_text(turn.text) if authorship.author.is_human else turn.text
        tkind = (
            MessageKind.THINKING
            if turn.kind == MessageKind.THINKING.value
            else MessageKind.META
            if turn.kind == MessageKind.META.value
            else MessageKind.TEXT
        )
        cls = copy_class(authorship.author, tkind)
        obs_time = (
            _observation_time(turn.ts)
            if not untrusted and isinstance(turn.ts, str) and turn.ts
            else ""
        )
        cmd_val: Any = None
        for source in (turn.meta or {}, turn.transport or {}):
            if source.get("command") not in (None, ""):
                cmd_val = source["command"]
                break
        if cmd_val is None and turn.command:
            cmd_val = turn.command
        cmd = "" if cmd_val is None else str(cmd_val)
        cmd_is_scalar = isinstance(cmd_val, bool | int | float)
        raw_pair = (visible, cmd)
        pairs: list[tuple[str, str]] = [raw_pair]

        def _san_pair(
            hosts: bool, secrets: bool,
            _vis: str = visible, _cmd: str = cmd, _scalar: bool = cmd_is_scalar,
        ) -> tuple[str, str] | None:
            try:
                s_vis = sanitize(_vis, hosts=hosts, secrets=secrets).text
                s_cmd = _cmd if (not _cmd or _scalar) else sanitize(
                    _cmd, hosts=hosts, secrets=secrets
                ).text
                return (s_vis, s_cmd)
            except PolicyBlockedError:
                return None

        # Match normalize._prepare_turn / _telemetry across all (hosts, secrets) modes.
        san_both = _san_pair(True, True)
        if san_both is not None and san_both != raw_pair:
            pairs.append(san_both)
            for h_flag, s_flag in ((False, True), (True, False)):
                san_alt = _san_pair(h_flag, s_flag)
                if san_alt is not None and san_alt not in pairs:
                    pairs.append(san_alt)
        for p_vis, p_cmd in pairs:
            tags[_peer_tag("t", f"{obs_time}\0{cls}\0{exact_text(p_vis)}\0{p_cmd}")] = None
        # Tool results are compacted and >=80-char human turns in trusted stores can lose
        # paragraphs to backstop stripping; over-group on (time, class).
        if authorship.author is AuthorKind.TOOL_RESULT:
            for _p_vis, p_cmd in pairs:
                tags[_peer_tag("r", f"{obs_time}\0{p_cmd}")] = None
        elif (
            not untrusted
            and authorship.author.is_human
            and len(visible) >= 80
        ):
            tags[_peer_tag("b", f"{obs_time}\0{cls}")] = None
    return tuple(tags)


def plan_linked_batches(
    items: Sequence[tuple[int, ChatFacts]],
    links: Sequence[Sequence[str]] = (),
    *,
    max_convs: int | None = None,
    max_bytes: int | None = None,
    indep_max_convs: int = INDEPENDENT_BATCH_CONVS,
) -> list[list[int]]:
    """Keep linked/fork/duplicate components together; sub-batch proven independent chats."""
    if not items:
        return []
    defaults = BatchPlanner()
    eff_max_convs = defaults._max_convs if max_convs is None else max_convs
    eff_max_bytes = defaults._max_bytes if max_bytes is None else max_bytes
    eff_indep = max(1, min(eff_max_convs, indep_max_convs))

    n = len(items)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    ws_keys: list[str] = []
    by_tag: dict[str, int] = {}
    for i, (_pos, facts) in enumerate(items):
        ws_key, peer_tags = decode_group_key(facts.gkey)
        ws_keys.append(ws_key)
        all_tags = list(peer_tags)
        if facts.conv_id:
            all_tags.append(_peer_tag("c", facts.conv_id))
        if facts.native_id:
            all_tags.append(_peer_tag("n", facts.native_id))
        for tag in all_tags:
            first = by_tag.setdefault(tag, i)
            if first != i:
                union(first, i)
    for edge in links:
        if len(edge) < 2:
            continue
        src, dst = str(edge[0] or ""), str(edge[1] or "")
        if not src or not dst:
            continue
        ia = by_tag.get(_peer_tag("n", src))
        ib = by_tag.get(_peer_tag("n", dst))
        if ia is not None and ib is not None:
            union(ia, ib)

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)

    out: list[list[int]] = []
    indep_indices: list[int] = []
    for comp in comps.values():
        if len(comp) == 1:
            indep_indices.append(comp[0])
        else:
            comp_pos = sorted(items[i][0] for i in comp)
            for start in range(0, len(comp_pos), eff_max_convs):
                out.append(comp_pos[start : start + eff_max_convs])

    if indep_indices:
        planner = BatchPlanner(max_convs=eff_indep, max_bytes=eff_max_bytes)
        for i in sorted(indep_indices):
            pos, facts = items[i]
            done = planner.add(pos, ws_keys[i], facts.rbytes)
            if done is not None:
                out.append(done)
        out.extend(planner.finish())

    out.sort(key=lambda grp: grp[0])
    return out


def _trim_prose_records(
    records: list[dict[str, Any]], *, call_cap: int
) -> list[dict[str, Any]]:
    """Prose mode never exports raw tool I/O: cap results at 256 and calls at ``call_cap``.

    Tool counts, exit codes and ``tool_paths`` isolation stay exact without hauling
    multi-GB heredocs and stdout through normalization.
    """
    trimmed: list[dict[str, Any]] = []
    for r in records:
        auth = r.get("author")
        txt = r.get("text")
        meta = r.get("meta")
        changed = False
        if auth == AuthorKind.TOOL_RESULT.value and isinstance(txt, str) and len(txt) > 256:
            txt = txt[:256]
            changed = True
        elif auth == AuthorKind.TOOL_CALL.value and isinstance(txt, str) and len(txt) > call_cap:
            txt = txt[:call_cap]
            changed = True
        if isinstance(meta, Mapping):
            new_meta = None
            for mkey in ("command", "cmd"):
                mval = meta.get(mkey)
                if isinstance(mval, str) and len(mval) > call_cap:
                    if new_meta is None:
                        new_meta = dict(meta)
                    new_meta[mkey] = mval[:call_cap]
            if new_meta is not None:
                meta = new_meta
                changed = True
        trimmed.append({**r, "text": txt, "meta": meta} if changed else r)
    return trimmed


def raw_group_key(raw: RawConversation, ref: NativeChatRef) -> str:
    """The workspace a chat is batched by (its cwd, else its project hint or folder)."""
    ws = (raw.cwd or "").strip()
    if ws and ("/" in ws or "\\" in ws):
        return normalize_workspace_path(ws) or ws
    hint = str(ref.project_hint or "").strip()
    if hint and ("/" in hint or "\\" in hint):
        return normalize_workspace_path(hint) or hint
    return hint or str(ref.locator).strip("/").split("/", 1)[0]


def read_records(
    adapter: Any, snap: Snapshot, ref: NativeChatRef, config: AitopsyConfig,
    facts: ChatFacts | None = None,
) -> tuple[list[dict[str, Any]], int] | None:
    """Apply the same checks to both the strict and full views of a chat."""
    from aitopsy.transcripts_recovery import codex_gap

    try:
        records = list(adapter.read_chat(snap, ref))
        bad = [i for i, r in enumerate(records)
               if isinstance(r.get("meta"), Mapping) and r["meta"].get("unparseable")]
        if not bad:
            return records, 0
        if len(bad) != 1 or not 0 < bad[0] < len(records) - 1:
            return None
        gap = codex_gap(adapter, snap, ref, records[bad[0]])
        if not gap:
            return None
        key, line = gap
        if key not in config.transcripts.recover_codex_gaps:
            if facts is not None:
                facts.gap_candidate = key
            return None
        # Retain the unparseable observation for digest comparison. raw_conversation
        # omits it from turns, just as it does for the other non-text observations.
        return records, line
    except (AitopsyError, OSError, ValueError, KeyError, RecursionError):
        return None


def decode_chat(
    adapter: Any,
    adapter_id: str,
    snap: Snapshot,
    cand: StoreCandidate,
    rank: int,
    ref: NativeChatRef,
    config: AitopsyConfig,
    *,
    isolated: str,
    detail: str,
    has_filters: bool,
    strict_digests: Mapping[str, str] | None,
    want_digest: bool = False,
    member: str = "",
) -> tuple[ChatFacts, RawConversation | None]:
    """Read one chat of a frozen snapshot: its facts, and its raw form when it has turns.

    The raw conversation carries the store id where a snapshot id would go: the snapshot
    id digests every member of the store, and nothing exported may depend on the bytes of
    unrelated chats (a re-read of some members must decode exactly as a full read).
    """
    from aitopsy.pipeline import ingest_helpers as ihelp
    from aitopsy.pipeline.ingest import _conv_id
    from aitopsy.transcripts import SHELL_MAX_CHARS, _plain_drive_path

    facts = ChatFacts(str(ref.native_id), str(ref.locator), ref.title, ref.project_hint,
                      member=member)
    observed = read_records(adapter, snap, ref, config, facts)
    if observed is None:
        return facts, None
    records, gap_line = observed
    is_refused = (
        isolated == "hidden"
        and strict_digests is not None
        and strict_digests.get(str(ref.native_id)) != digest_records(records, ref)
    )
    if detail == "prose":
        records = _trim_prose_records(
            records, call_cap=SHELL_MAX_CHARS if has_filters else 512
        )
    try:
        raw, _model = ihelp.raw_conversation(
            _conv_id(adapter, adapter_id, ref), cand.store_id, cand, ref, records, config,
            rank, {}, [],
        )
    except (AitopsyError, OSError, ValueError, KeyError):
        return facts, None
    facts.conv_id = raw.conv_id
    facts.refused = is_refused
    if adapter_id == "codex" and raw.cwd and (plain := _plain_drive_path(raw.cwd)) != raw.cwd:
        raw = replace(raw, cwd=plain)
    if adapter_id == "codex" and cand.kind == "dir":
        # Retain exactly one observed workspace for matching thread history.
        # An empty hint vetoes a match, including one offered by the state index.
        paths = {_plain_drive_path(path) for path in trusted_workspaces(raw)}
        facts.project_hint = next(iter(paths)) if len(paths) == 1 else "" if paths else None
    if not raw.turns:
        facts.state = EMPTY
        return facts, None
    if gap_line:
        first = raw.turns[0]
        marked = replace(first, transport={**first.transport, "codex_gap_line": gap_line})
        raw = replace(raw, turns=(marked, *raw.turns[1:]))
    facts.state = RECOVERED if gap_line else OK
    facts.obs = BackstopTracker.extract_observations([raw])
    facts.blocks = BackstopTracker.block_digests(raw)
    facts.gkey = encode_group_key(raw_group_key(raw, ref), chat_peer_tags(raw))
    facts.rbytes = sum(len(t.text) for t in raw.turns) + 2048
    if want_digest:
        from aitopsy.pipeline.incremental import raw_digest

        facts.digest = raw_digest(raw, hosts=False, secrets=False)
    return facts, raw


def bind_history(raws: list[RawConversation], bindings: Mapping[str, str]) -> list[RawConversation]:
    """Apply the same session evidence before normalization on every read path."""
    for i, raw in enumerate(raws):
        if (cwd := bindings.get(raw.conv_id)) and not raw.project_id and not raw.cwd:
            raws[i] = replace(raw, cwd=cwd)
    return raws


def load_raws(payload: Any) -> list[RawConversation]:
    """The raw chats of a batch payload (a list, one pickle, or one pickle per chat).

    Spill files are deleted once read.
    """
    if isinstance(payload, list):
        return payload
    paths = [payload] if isinstance(payload, Path) else list(payload)
    raws: list[RawConversation] = []
    for path in paths:
        with path.open("rb") as fh:
            loaded = pickle.load(fh)
        raws.extend(loaded if isinstance(loaded, list) else [loaded])
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
    return raws


_P1_STATE: dict[str, Any] = {}


def _init_pass1_worker(
    adapter_id: str,
    snap: Snapshot,
    cand: StoreCandidate,
    rank: int,
    config: AitopsyConfig,
    isolated: str,
    detail: str,
    has_filters: bool,
    strict_digests: dict[str, str] | None,
    raw_spill_dir: Path,
    want_digest: bool = False,
) -> None:
    from aitopsy.sources import discover_all

    adapter = discover_all()[adapter_id]
    if hasattr(adapter, "open_snapshot_cache"):
        adapter.open_snapshot_cache(snap)
    _P1_STATE.clear()
    _P1_STATE.update(
        adapter=adapter,
        adapter_id=adapter_id,
        snap=snap,
        cand=cand,
        rank=rank,
        config=config,
        isolated=isolated,
        detail=detail,
        has_filters=has_filters,
        strict_digests=strict_digests,
        raw_spill_dir=raw_spill_dir,
        want_digest=want_digest,
    )


def _pass1_decode_chunk(
    args: tuple[int, list[NativeChatRef]],
) -> tuple[int, list[tuple[ChatFacts, Path | None]]]:
    """Decode a chunk of refs of one frozen snapshot inside a worker process.

    Returns the facts of every ref in order, each read chat spilled to its own file. The
    worker decides no batch: the parent plans them over the whole store
    (:class:`BatchPlanner`), exactly as a serial run does.
    """
    chunk_idx, refs = args
    st = _P1_STATE
    out: list[tuple[ChatFacts, Path | None]] = []
    for pos, ref in enumerate(refs):
        facts, raw = decode_chat(
            st["adapter"], st["adapter_id"], st["snap"], st["cand"], st["rank"], ref,
            st["config"], isolated=st["isolated"], detail=st["detail"],
            has_filters=st["has_filters"], strict_digests=st["strict_digests"],
            want_digest=st["want_digest"],
        )
        spill: Path | None = None
        if raw is not None:
            spill = st["raw_spill_dir"] / f"p1_r{st['rank']}_c{chunk_idx}_{pos}.pkl"
            with spill.open("wb") as fh:
                pickle.dump(raw, fh, pickle.HIGHEST_PROTOCOL)
        out.append((facts, spill))
    return chunk_idx, out


# ---------------------------------------------------------------------------
# Pass 2: Parallel normalize_batch + isolation_reason
# ---------------------------------------------------------------------------

_P2_STATE: dict[str, Any] = {}


def _init_pass2_worker(
    config: AitopsyConfig,
    roots_strs: list[str] | None,
    injected: frozenset[str],
    repeated: frozenset[str],
    refused: frozenset[str],
    spill_dir: Path,
    want_key: bool = False,
    bindings: Mapping[str, str] | None = None,
) -> None:
    from aitopsy.pipeline.ingest import discovery_roots

    found = discovery_roots(config, [Path(r) for r in roots_strs] if roots_strs else None)
    path_filter = configured_filter(found, config)
    matcher = matcher_for(config)
    _P2_STATE.clear()
    _P2_STATE.update(
        config=config,
        path_filter=path_filter,
        matcher=matcher,
        injected=injected,
        repeated=repeated,
        refused=refused,
        spill_dir=spill_dir,
        want_key=want_key,
        bindings=bindings or {},
        known={},
        ws_seen={},
    )


def _pass2_normalize_group(
    args: tuple[int, str, Any],
) -> tuple[int, list[Any], str | None, dict[str, list[Any]]]:
    """Normalize one spilled raw batch in a worker, writing per-conv spill files.

    Also returns the marker and git state of every workspace of the batch as this worker
    saw it when placing its conversations, so the parent can tell a mid-run change.
    """
    from aitopsy.transcripts import _convs_of_batch

    idx, aid, payload = args
    st = _P2_STATE
    config: AitopsyConfig = st["config"]
    spill_dir: Path = st["spill_dir"]
    ws_seen: dict[str, list[Any] | None] = st["ws_seen"]
    group_ws: set[str] = set()

    raws = bind_history(load_raws(payload), st["bindings"])
    if not raws:
        return idx, [], None, {}
    try:
        # Defer secret/host scrubbing to Pass 3 (_build) so open/ sanitizes once on actual
        # exported prose/telemetry and hidden/ respects [transcripts].scrub_hidden.
        batch = normalize_batch(
            raws,
            injected_hashes=st["injected"],
            repeated_hashes=st["repeated"],
            segment_turns=config.sources.segment_turns,
            hosts=False,
            secrets=False,
            skip_secret_scan=True,
        )
    except (AitopsyError, ValueError) as exc:
        return idx, [], f"{aid}: {type(exc).__name__} in a group", {}

    convs_out = _convs_of_batch(
        batch, raws, aid, st["matcher"], st["path_filter"], st["refused"], st["known"],
        ws_seen, spill=lambda c_i: spill_dir / f"g{idx}_c{c_i}.pkl", want_key=st["want_key"],
    )
    for item in convs_out:
        group_ws.update(item.workspaces)
    seen_out = {ws: e for ws in group_ws if (e := ws_seen.get(ws)) is not None}
    return idx, convs_out, None, seen_out




# ---------------------------------------------------------------------------
# Pass 3: Parallel _build + staged Markdown + sharded SQLite
# ---------------------------------------------------------------------------

_P3_STATE: dict[str, Any] = {}


def _init_pass3_worker(
    time_zone_arg: str | None,
    zone_name: str,
    machine: str,
    detail: str,
    rules: Any,
    policy: Any,
    stage_md_open: Path,
    stage_md_hidden: Path,
    shard_dir: Path,
    scrub_open_hosts: bool,
    scrub_open_secrets: bool,
    scrub_hidden: bool,
    hidden_hosts: bool,
    hidden_secrets: bool,
    disabled_rules: tuple[str, ...],
    explain: bool,
    want_records: bool = False,
) -> None:
    from aitopsy.transcripts import _BuildEnv, zone_for

    zone, _ = zone_for(time_zone_arg)
    _P3_STATE.clear()
    _P3_STATE.update(
        env=_BuildEnv(zone, zone_name, machine, detail, rules, policy, scrub_hidden,
                      hidden_hosts, hidden_secrets, disabled_rules),
        stage_md={"open": stage_md_open, "hidden": stage_md_hidden},
        shard_dir=shard_dir,
        explain=explain,
        want_records=want_records,
    )


def _pass3_build_batch(
    args: tuple[int, list[list[Any]]],
) -> dict[str, Any]:
    """Build a batch of copy_groups into staged Markdown + per-batch SQLite shards."""
    from aitopsy.transcripts import HIDDEN, OPEN, _build_group, _BuildSink

    batch_id, groups = args
    st = _P3_STATE
    env = st["env"]
    shard_dir: Path = st["shard_dir"]
    writers = {
        lane: StreamingTelemetryWriter(
            shard_dir / f"shard-{lane}-{batch_id}.sqlite", lane=lane, machine=env.machine,
            detail=env.detail, zone_name=env.zone_name, build_fts=False,
        )
        for lane in (OPEN, HIDDEN)
    }
    sink = _BuildSink(st["stage_md"], writers, explain=st["explain"],
                      records=[] if st["want_records"] else None)

    def _hydrate(it: Any) -> None:
        if it.conv is None and it.spill_path is not None:
            with it.spill_path.open("rb") as fh:
                it.conv, it.raws, it.primaries, it.occ_by_id = pickle.load(fh)

    def _release(it: Any) -> None:
        if it.spill_path is not None:
            with contextlib.suppress(OSError):
                it.spill_path.unlink(missing_ok=True)
            it.spill_path = None
        it.conv, it.raws, it.primaries, it.occ_by_id = None, [], {}, {}

    try:
        for grp in groups:
            _build_group(grp, env, sink, lookup=None, hydrate=_hydrate, release=_release)
        open_shard = writers[OPEN].finalize_shard()
        hidden_shard = writers[HIDDEN].finalize_shard()
    except BaseException:
        for w in writers.values():
            w.abort()
        raise

    return {
        "batch_id": batch_id,
        "duplicates": sink.duplicates,
        "empty": sink.empty,
        "undated": sink.undated,
        "excluded": sink.excluded,
        "hidden": sink.hidden,
        "md_digests": sink.md_digests,
        "file_metas": sink.file_metas,
        "explain_rows": sink.explain_rows,
        "open_shard": open_shard,
        "hidden_shard": hidden_shard,
        "built": sink.built,
        "emitted": sink.emitted,
        "records": [(c, v, k, {x: y for x, y in r.items() if x != "_built"})
                    for c, v, k, r in (sink.records or [])],
    }


__all__ = [
    "CHUNK_MAX_BYTES",
    "CHUNK_MAX_CONVS",
    "INDEPENDENT_BATCH_CONVS",
    "BatchPlanner",
    "ChatFacts",
    "_init_pass1_worker",
    "_init_pass2_worker",
    "_init_pass3_worker",
    "_pass1_decode_chunk",
    "_pass2_normalize_group",
    "_pass3_build_batch",
    "chat_peer_tags",
    "decode_chat",
    "decode_group_key",
    "encode_group_key",
    "load_raws",
    "make_pool",
    "mp_context",
    "plan_batches",
    "plan_linked_batches",
    "raw_group_key",
    "resolve_workers",
]
