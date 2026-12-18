"""Incremental Stage-0 helpers: raw digests, linked chunks, DB reuse and coverage proof.

``norm.v6`` (including native message keys for copies seen in later plans) re-keys
every raw digest, so nothing normalized under an older version -- in particular an old
similarity-based duplicate exclusion -- is ever reused. :func:`evidence_fingerprints`
digests what extraction actually sees (labels, dispositions, per-turn author/kind/text
hash and material status) independently of the normalizer version, so an incremental
re-baseline re-maps only conversations whose evidence really changed, while
:func:`final_coverage` refuses to treat deferrals or policy exclusions as coverage.

Identity re-use: :func:`identity_bindings` reads the project every candidate key is
recorded under (the ``bound`` input that keeps a recorded identity in its project), reuse
also considers the identities derived from a key (``<key>~<digest>``: the same session
observed under another project), and :func:`refuse_rebinding` stops a slice before any
projection or board write when a conversation would still move to another project.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    Episode,
    EpisodeOutcome,
    MessageKind,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.episodes import SEGMENT_TURNS, segment_conversation
from aitopsy.evidence.lineage import DuplicateDisposition, PrefixOverlap
from aitopsy.evidence.lineage_links import rebinds
from aitopsy.evidence.lineage_proof import material_meta
from aitopsy.evidence.normalize import NormalizedConversation, RawConversation
from aitopsy.evidence.projection_identity import matches
from aitopsy.policy.taint import TaintLabel, lane_of
from aitopsy.telemetry import board_event_facets

_IN_SLICE = 400
NORMALIZE_VERSION = "norm.v7"
EVIDENCE_FINGERPRINT_VERSION = "evidence.v1"
# Segment states that finish a conversation's extraction for unchanged evidence. Deferrals
# (private, budget), user/restricted exclusions, quarantine and parse failures are
# policy- or capacity-dependent: a re-baseline must re-plan them, never prove them.
FINAL_COVERAGE_STATES = frozenset({
    LedgerState.MAPPED_SIGNAL.value, LedgerState.MAPPED_NO_SIGNAL.value,
    LedgerState.EXCLUDED_EMPTY.value, LedgerState.EXCLUDED_DUPLICATE_LINEAGE.value,
    LedgerState.EXCLUDED_DUPLICATE_PREFIX.value,
})
_EVIDENCE_META_KEYS = ("tool", "command", "path")
# Turns the mapper never reads (boilerplate authors, private reasoning, metadata): only
# their position counts, so re-labelling one (e.g. ``text`` -> ``meta``) is not a change.
_INVISIBLE_AUTHORS = frozenset({AuthorKind.SYSTEM.value, AuthorKind.HARNESS_INJECTED.value})
_INVISIBLE_KINDS = frozenset({MessageKind.THINKING.value, MessageKind.META.value})


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:  # non-string keys: order by their text form instead
        items = sorted(((str(k), v) for k, v in dict(value).items()), key=lambda kv: kv[0])
        return json.dumps(items, separators=(",", ":"), default=str)


def raw_digest(
    raw: RawConversation, *, hosts: bool, secrets: bool, extra: str | None = None
) -> str:
    """Deterministic SHA-256 over raw inputs, identity/trust metadata, and privacy flags.

    Every turn field the normalizer reads is covered: role, kind, locator and byte
    range, timestamp, text, authorship transport, the kernel-typed command and exit
    code (``0`` and absent differ) and the *complete* adapter ``meta`` (status flags,
    call/result ids, truncation, visibility...). A flip of any of them with
    byte-identical text invalidates normalization reuse. ``extra`` carries
    normalization inputs outside the chat itself (the recurrence class of its user blocks,
    :meth:`aitopsy.evidence.backstop.BackstopTracker.signature`); ``None`` leaves the
    digest unchanged.
    """
    lane = raw.privacy_lane.value if isinstance(raw.privacy_lane, PrivacyLane) else raw.privacy_lane
    turns = [
        (t.role, t.kind, t.locator, t.ts, hashlib.sha256(t.text.encode("utf-8")).hexdigest(),
         _canonical(dict(t.transport or {})), _canonical(dict(t.meta or {})), t.command,
         t.exit_code, t.byte_start, t.byte_end, t.native_message_id)
        for t in raw.turns
    ]
    links = sorted(_canonical(dict(x)) for x in raw.links)
    cap = getattr(raw, "max_trust", None)
    cap_val = cap.value if hasattr(cap, "value") else cap
    payload: tuple[Any, ...] = (
        NORMALIZE_VERSION, raw.store_id, raw.store_kind, raw.native_id, raw.cwd, lane,
        bool(hosts), bool(secrets), turns, raw.project_id, raw.provider_session_id,
        raw.delegation_id, raw.harness, links, cap_val,
    )
    if extra:
        payload = (*payload, extra)
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def linked_components(raws: Sequence[RawConversation]) -> list[list[RawConversation]]:
    """Partition ``raws`` into union-find components of linked wrapper/session chats."""
    if not raws:
        return []
    parent = list(range(len(raws)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_conv: dict[str, int] = {}
    by_native: dict[str, list[int]] = {}
    by_session: dict[str, list[int]] = {}
    by_deleg: dict[str, list[int]] = {}
    for idx, raw in enumerate(raws):
        by_conv[raw.conv_id] = idx
        if raw.native_id:
            by_native.setdefault(raw.native_id, []).append(idx)
        if raw.provider_session_id:
            by_session.setdefault(raw.provider_session_id, []).append(idx)
        if raw.delegation_id:
            by_deleg.setdefault(raw.delegation_id, []).append(idx)
    for group in (*by_native.values(), *by_session.values(), *by_deleg.values()):
        for other in group[1:]:
            union(group[0], other)
    for idx, raw in enumerate(raws):
        for link in raw.links:
            dst_c, dst_n = link.get("dst_conv_id"), link.get("dst_native_id")
            if isinstance(dst_c, str) and dst_c in by_conv:
                union(idx, by_conv[dst_c])
            for target in by_native.get(dst_n, ()) if isinstance(dst_n, str) else ():
                union(idx, target)
        for turn in raw.turns:
            for src in (turn.meta or {}, turn.transport or {}):
                for key in ("parent_session_id", "parentSessionId"):
                    pid = src.get(key)
                    if isinstance(pid, str) and pid != raw.native_id:
                        if pid in by_conv:
                            union(idx, by_conv[pid])
                        for target in by_native.get(pid, ()):
                            union(idx, target)
    grouped: dict[int, list[RawConversation]] = {}
    for idx, raw in enumerate(raws):
        grouped.setdefault(find(idx), []).append(raw)
    return list(grouped.values())


def iter_linked_chunks(
    raws: Sequence[RawConversation], chunk_size: int = 250
) -> Iterator[list[RawConversation]]:
    """Yield chunks up to ``chunk_size`` without splitting linked wrapper/session pairs."""
    limit, buf = max(1, chunk_size), []
    for comp in linked_components(raws):
        if buf and len(buf) + len(comp) > limit:
            yield buf
            buf = []
        buf.extend(comp)
        if len(buf) >= limit:
            yield buf
            buf = []
    if buf:
        yield buf


def _fetch_conv_rows(conn: sqlite3.Connection, ids: list[str]) -> dict[str, tuple[Any, ...]]:
    rows: dict[str, tuple[Any, ...]] = {}
    for i in range(0, len(ids), _IN_SLICE):
        batch = ids[i : i + _IN_SLICE]
        sql = (
            "SELECT conv_id, snapshot_id, project_key, turn_count, privacy_lane, metadata_json, "
            f"harness, model FROM conversations WHERE conv_id IN ({','.join('?' * len(batch))})"
        )
        for row in conn.execute(sql, batch):
            rows[str(row[0])] = tuple(row)
    return rows


def _evidence_bearing(turns: Any, raw_meta: Any) -> bool:
    """A recorded conversation holding evidence (not an empty or unparseable placeholder)."""
    if int(turns or 0) <= 0:
        return False
    try:
        meta = json.loads(raw_meta or "{}")
    except (TypeError, ValueError):
        return True  # unreadable metadata: never assume the evidence may be moved
    return not (isinstance(meta, Mapping) and (meta.get("empty") or meta.get("unparseable")))


def recorded_projects(conn: sqlite3.Connection, conv_ids: Iterable[str]
                      ) -> dict[str, str | None]:
    """``conv_id -> project`` of every evidence-bearing conversation the board records."""
    out: dict[str, str | None] = {}
    for batch in _id_slices(conv_ids):
        for cid, project, turns, raw_meta in conn.execute(
            "SELECT conv_id, project_key, turn_count, metadata_json FROM conversations "
            f"WHERE conv_id IN ({','.join('?' * len(batch))})", batch,
        ):
            if _evidence_bearing(turns, raw_meta):
                out[str(cid)] = None if project is None else str(project)
    return out


def identity_bindings(conn: sqlite3.Connection, raws: Iterable[RawConversation]
                      ) -> dict[str, str | None]:
    """The ``bound`` input of normalization: the recorded project of every id a chat of
    ``raws`` could be keyed as (its own id, its provider session or delegation id)."""
    return recorded_projects(conn, (k for r in raws for k in (
        r.conv_id, r.provider_session_id, r.delegation_id) if k))


def derived_ids(conn: sqlite3.Connection, keys: Iterable[str]) -> dict[str, list[str]]:
    """``key -> recorded ids derived from it`` (``<key>~...``: one index range per key)."""
    out: dict[str, list[str]] = {}
    for key in sorted({str(k) for k in keys if k}):
        found = [str(r[0]) for r in conn.execute(
            "SELECT conv_id FROM conversations WHERE conv_id > ? AND conv_id < ? "
            "ORDER BY conv_id", (f"{key}~", f"{key}\x7f"))]
        if found:
            out[key] = found
    return out


def refuse_rebinding(conn: sqlite3.Connection, batch: Any) -> None:
    """Fail closed before a slice is projected or persisted if it would move evidence.

    Normalization keys a re-observed session per project (``bound``), so this only trips
    on an ambiguity it could not qualify (a colliding derived identity, a caller without
    bindings): the conversation the board records keeps its project, its pins and its
    knowledge, and the run stops visibly instead of overwriting them.
    """
    convs = list(getattr(batch, "conversations", None) or ())
    if not convs:
        return
    recorded = recorded_projects(conn, [c.conv_id for c in convs])
    for conv in convs:
        if conv.conv_id in recorded and rebinds(recorded[conv.conv_id], conv.label.project_id):
            raise PolicyBlockedError(
                f"conversation {conv.conv_id} is recorded under another project; refusing "
                "to move its evidence",
                details={"rule": "identity.rebinding_refused", "conv_id": conv.conv_id,
                         "recorded_project": recorded[conv.conv_id],
                         "observed_project": conv.label.project_id,
                         "hint": "nothing was overwritten; report this identity collision"},
            )


def _reconstruct(
    conn: sqlite3.Connection, proj: sqlite3.Connection, comp: list[RawConversation],
    conv_row: tuple[Any, ...], digests: dict[str, str], segment_turns: int,
) -> NormalizedConversation | None:
    canon_id, snap_id, project_key, turn_count, lane_str, meta_raw, harness, model = conv_row
    meta = json.loads(meta_raw or "{}")
    if not isinstance(meta, dict):
        return None
    stored_sources = [str(s) for s in (meta.get("source_conv_ids") or [canon_id])]
    if set(stored_sources) != {r.conv_id for r in comp}:
        return None
    src_digests = meta.get("source_digests")
    if isinstance(src_digests, dict):
        if not all(src_digests.get(r.conv_id) == digests[r.conv_id] for r in comp):
            return None
    elif len(comp) != 1 or meta.get("raw_digest") != digests[comp[0].conv_id]:
        return None
    ev_rows = conn.execute(
        "SELECT event_id, turn_index, author_kind, message_kind, ts, meta_json, text_hash "
        "FROM events WHERE conv_id = ? ORDER BY turn_index", (canon_id,),
    ).fetchall()
    if not ev_rows or len(ev_rows) != int(turn_count):
        return None
    proj_rows = proj.execute(
        "SELECT turn_index, source_revision, project_id, privacy_lane, text, event_id "
        "FROM projection_turns WHERE conv_id = ? ORDER BY turn_index", (canon_id,),
    ).fetchall()
    dup_raw, duplicate = meta.get("duplicate"), None
    overlap = PrefixOverlap.from_meta(meta.get("lineage"))
    if meta.get("lineage") is not None and overlap is None:
        return None  # unreadable lineage metadata: re-normalize instead of guessing
    if dup_raw is None:
        if len(proj_rows) != len(ev_rows) or {int(p[0]) for p in proj_rows} != {
            int(e[1]) for e in ev_rows
        } or any(p[1] != snap_id or (p[2] or None) != (project_key or None)
                 or p[3] != lane_str for p in proj_rows):
            return None
        recorded = {int(e[1]): {"event_id": e[0], "text_hash": e[6]} for e in ev_rows}
        if not all(matches(recorded.get(int(p[0])), p[5], p[4]) for p in proj_rows):
            return None  # a projection left behind the board (crash): project it again
    elif isinstance(dup_raw, dict) and dup_raw.get("of") and dup_raw.get("state") and not proj_rows:
        duplicate = DuplicateDisposition(
            canon_id, LedgerState(str(dup_raw["state"])), str(dup_raw["of"]),
            str(dup_raw.get("reason") or "lineage"),
        )
    else:
        return None
    proj_texts = {int(p[0]): str(p[4]) for p in proj_rows}
    events = tuple(
        CanonicalEvent(
            str(e[0]), canon_id, int(e[1]), AuthorKind(str(e[2])), MessageKind(str(e[3])),
            (ContentBlock(MessageKind(str(e[3])), proj_texts.get(int(e[1]), ""),
                          meta=json.loads(e[5] or "{}") if isinstance(e[5], str) else {}),),
            ts=e[4],
        )
        for e in ev_rows
    )
    ep_rows = conn.execute(
        "SELECT episode_id, turn_start, turn_end, intent, outcome, task_class "
        "FROM episodes WHERE conv_id = ? ORDER BY turn_start, episode_id", (canon_id,),
    ).fetchall()
    episodes = tuple(
        Episode(str(ep[0]), canon_id, int(ep[1]), int(ep[2]), str(ep[3]),
                EpisodeOutcome(str(ep[4])), ep[5])
        for ep in ep_rows
    )
    alias = meta.get("alias") if isinstance(meta.get("alias"), dict) else None
    return NormalizedConversation(
        conv_id=canon_id, label=TaintLabel(lane_of(lane_str), project_key or None),
        source_conv_ids=tuple(stored_sources), events=events, episodes=episodes,
        segments=tuple(segment_conversation(canon_id, len(events), segment_turns)),
        duplicate=duplicate, harness=harness, model=model,
        lineage=None if duplicate is not None else overlap, alias=alias,
    )


def _reuse_one(
    conn: sqlite3.Connection, proj: sqlite3.Connection, comp: list[RawConversation],
    rows: Sequence[tuple[Any, ...]], digests: dict[str, str], segment_turns: int,
) -> NormalizedConversation | None:
    """The single recorded identity ``comp`` reconstructs from unchanged (else ``None``)."""
    found: list[NormalizedConversation] = []
    for row in rows:
        try:
            conv = _reconstruct(conn, proj, comp, row, digests, segment_turns)
        except (ValueError, KeyError, TypeError, sqlite3.Error):
            conv = None
        if conv is not None:
            found.append(conv)
    return found[0] if len(found) == 1 else None


def _digests_of(raws: Sequence[RawConversation], *, hosts: bool, secrets: bool,
                digest_extra: Any = None) -> dict[str, str]:
    return {r.conv_id: raw_digest(r, hosts=hosts, secrets=secrets,
                                  extra=digest_extra(r) if digest_extra else None)
            for r in raws}


def unchanged_conversations(
    conn: sqlite3.Connection, proj: sqlite3.Connection, candidates: Sequence[RawConversation],
    *, hosts: bool, secrets: bool, segment_turns: int = SEGMENT_TURNS, digest_extra: Any = None,
) -> tuple[dict[str, NormalizedConversation], list[RawConversation]]:
    """Reuse unchanged conversations whose digests and projection rows match.

    A component is reused from the one recorded identity its raw chats map to: the shared
    key itself or an identity derived from it for another project (``<key>~<digest>``);
    the stored source digests decide which. Ambiguity re-normalizes (never guesses).
    """
    if not candidates:
        return {}, []
    digests = _digests_of(candidates, hosts=hosts, secrets=secrets, digest_extra=digest_extra)
    components = linked_components(candidates)
    lookup = list(dict.fromkeys(
        k for r in candidates for k in (r.conv_id, r.provider_session_id, r.delegation_id) if k
    ))
    conv_rows = _fetch_conv_rows(conn, lookup)
    derived = derived_ids(conn, lookup)
    extra = [d for found in derived.values() for d in found if d not in conv_rows]
    if extra:
        conv_rows.update(_fetch_conv_rows(conn, extra))
    tentative: dict[str, tuple[NormalizedConversation, int]] = {}
    dirty_idxs: set[int] = set()
    for cidx, comp in enumerate(components):
        ids = [k for r in comp for k in (r.conv_id, r.provider_session_id, r.delegation_id) if k]
        keys = {k for k in ids if k in conv_rows}
        conv = None
        if len(keys) <= 1:
            options = sorted(keys | {d for k in ids for d in derived.get(k, ())})
            conv = _reuse_one(conn, proj, comp, [conv_rows[k] for k in options if k in conv_rows],
                              digests, segment_turns)
        if conv is None:
            dirty_idxs.add(cidx)
        else:
            tentative[conv.conv_id] = (conv, cidx)
    while True:  # a reused copy is only valid next to the reused chat it copies
        dropped = [
            cid for cid, (conv, _) in tentative.items()
            if (conv.duplicate is not None and conv.duplicate.lineage_of not in tentative)
            or (conv.lineage is not None and conv.lineage.of not in tentative)
        ]
        if not dropped:
            break
        for cid in dropped:
            dirty_idxs.add(tentative.pop(cid)[1])
    reused = {cid: conv for cid, (conv, _) in tentative.items()}
    dirty = [r for cidx, comp in enumerate(components) if cidx in dirty_idxs for r in comp]
    return reused, dirty


def _id_slices(conv_ids: Iterable[str]) -> Iterator[list[str]]:
    ids = sorted({str(c) for c in conv_ids})
    for i in range(0, len(ids), _IN_SLICE):
        yield ids[i : i + _IN_SLICE]


def _evidence_meta(raw: Any) -> dict[str, Any]:
    try:
        meta = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"unreadable": True}
    if not isinstance(meta, Mapping):
        return {"unreadable": True}
    out = material_meta(meta)
    out.update({k: meta[k] for k in _EVIDENCE_META_KEYS if isinstance(meta.get(k), str)})
    return out


def evidence_fingerprints(conn: sqlite3.Connection, conv_ids: Iterable[str]) -> dict[str, str]:
    """Normalizer-version-independent digest of the evidence extraction sees per chat.

    Covers the conversation label (project, lane), turn count, duplicate / fork lineage
    disposition and every mapper-visible event's author kind, message kind, text hash
    and material status (exit code, error, truncation, visibility, tool/command/path);
    an invisible turn (system / harness boilerplate, reasoning, metadata) counts only by
    position. Equal fingerprints before and after a re-normalization prove the mapper
    input unchanged.
    """
    out: dict[str, str] = {}
    for batch in _id_slices(conv_ids):
        marks = ",".join("?" * len(batch))
        heads: dict[str, list[Any]] = {}
        for cid, project, lane, turns, raw_meta in conn.execute(
            "SELECT conv_id, project_key, privacy_lane, turn_count, metadata_json "
            f"FROM conversations WHERE conv_id IN ({marks})", batch,
        ):
            try:
                meta = json.loads(raw_meta or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(meta, Mapping) or meta.get("empty") or meta.get("unparseable"):
                continue
            dup = meta.get("duplicate") if isinstance(meta.get("duplicate"), Mapping) else None
            heads[str(cid)] = [
                EVIDENCE_FINGERPRINT_VERSION, project or None, lane, int(turns or 0),
                [dup.get("state"), dup.get("of")] if dup else None,
                meta.get("lineage") if isinstance(meta.get("lineage"), Mapping) else None, [],
            ]
        if not heads:
            continue
        for cid, idx, author, kind, text_hash, raw_ev in conn.execute(
            "SELECT conv_id, turn_index, author_kind, message_kind, text_hash, meta_json "
            f"FROM events WHERE conv_id IN ({marks}) ORDER BY conv_id, turn_index", batch,
        ):
            head = heads.get(str(cid))
            if head is None:
                continue
            if author in _INVISIBLE_AUTHORS or kind in _INVISIBLE_KINDS:
                head[-1].append([int(idx), "invisible"])
            else:
                head[-1].append([int(idx), author, kind, text_hash, _evidence_meta(raw_ev)])
        for cid, head in heads.items():
            out[cid] = hashlib.sha256(_canonical(head).encode("utf-8")).hexdigest()
    return out


def final_coverage(conn: sqlite3.Connection, conv_ids: Iterable[str], *,
                   revisit_withheld: bool = False) -> dict[str, bool]:
    """``conv_id -> True`` when its latest *completed* run finished every segment.

    Only :data:`FINAL_COVERAGE_STATES` count: a private or budget deferral, a user or
    restricted-workspace exclusion, quarantine or a parse failure is re-planned (and
    re-decided by the current policy) instead of being proven covered.
    """
    # A mapped segment can still have withheld profile turns. Only the most
    # recent completed coverage counts, so earlier omissions do not trigger
    # repeated work once the authorized reader has seen them.
    withheld = "0"
    if revisit_withheld:
        from aitopsy.pipeline.map_receipts import has_receipts

        if has_receipts(conn):
            withheld = (
                "EXISTS (SELECT 1 FROM map_unit_receipts m WHERE m.run_id=s.run_id "
                "AND m.conv_id=s.conv_id AND m.segment_idx=s.segment_idx "
                "AND m.outcome IN ('COMMITTED','RESLICED') AND m.withheld_turns>0)"
            )
    latest: dict[str, tuple[str, str]] = {}
    states: dict[tuple[str, str], set[str]] = {}
    incomplete: set[tuple[str, str]] = set()
    for batch in _id_slices(conv_ids):
        marks = ",".join("?" * len(batch))
        for cid, run_id, created, state, omitted in conn.execute(
            f"SELECT s.conv_id, s.run_id, r.created_at, s.state, {withheld} FROM segment_ledger s "
            "JOIN runs r ON r.run_id = s.run_id WHERE r.status = 'COMPLETED' "
            f"AND s.conv_id IN ({marks})", batch,
        ):
            key = (str(created or ""), str(run_id))
            if key > latest.get(str(cid), ("", "")):
                latest[str(cid)] = key
            entry = (str(cid), str(run_id))
            states.setdefault(entry, set()).add(str(state))
            if omitted:
                incomplete.add(entry)
    return {
        cid: (cid, run_id) not in incomplete and states[(cid, run_id)] <= FINAL_COVERAGE_STATES
        for cid, (_created, run_id) in latest.items()
    }


def is_linked_raw(raw: RawConversation, linked_natives: set[str] | frozenset[str]) -> bool:
    """True when ``raw`` shares wrapper/session/parent links and must normalize together."""
    if raw.provider_session_id or raw.delegation_id or raw.links or raw.native_id in linked_natives:
        return True
    for turn in raw.turns:
        for src in (turn.meta or {}, turn.transport or {}):
            for key in ("parent_session_id", "parentSessionId"):
                pid = src.get(key)
                if isinstance(pid, str) and pid and pid != raw.native_id:
                    return True
    return False


def flush_raw_slice(
    conn: sqlite3.Connection, proj: sqlite3.Connection, slice_raws: list[RawConversation], *,
    config: Any, run_id: str | None, now: str, result: Any, refs: dict[str, Any],
    turn_meta: dict[tuple[str, str], dict[str, Any]], workspace_dirs: dict[str, str],
    hosts: bool, secrets: bool, normalize_fn: Any, project_slice_fn: Any, persist_fn: Any,
    digest_extra: Any = None,
) -> None:
    """Normalize, project, persist, and free per-slice metadata for one bounded raw chunk.

    The projection never runs ahead of the board: a ``project_slice_fn`` that leaves its
    projection transaction open (``project_chunk(hold=True)``) has it committed only after
    ``persist_fn`` committed the same chunk on the board, and rolled back when that fails,
    so an interrupted import leaves both files at their previous version. A crash between
    the two commits leaves the projection behind the board; :func:`unchanged_conversations`
    then rewrites the conversation on the next import (see
    :mod:`aitopsy.evidence.projection_identity`).
    """
    if not slice_raws:
        return
    digests = _digests_of(slice_raws, hosts=hosts, secrets=secrets, digest_extra=digest_extra)
    reused, dirty = unchanged_conversations(
        conn, proj, slice_raws, hosts=hosts, secrets=secrets,
        segment_turns=config.sources.segment_turns, digest_extra=digest_extra,
    )
    result.conversations.extend(reused.values())
    for chunk_raws in iter_linked_chunks(dirty):
        chunk_batch = normalize_fn(chunk_raws, config, now, result)
        facets = board_event_facets(chunk_batch, chunk_raws, hosts=hosts, secrets=secrets)
        refuse_rebinding(conn, chunk_batch)  # before anything recorded is overwritten
        projected = project_slice_fn(proj, chunk_batch)
        try:
            if chunk_batch.conversations or chunk_batch.edges:
                p_params = inspect.signature(persist_fn).parameters
                extra_kw: dict[str, Any] = {}
                if "event_facets" in p_params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in p_params.values()
                ):
                    extra_kw["event_facets"] = facets
                persist_fn(
                    conn, result, chunk_batch, refs, run_id, turn_meta,
                    raw_digests=digests, workspace_dirs=workspace_dirs,
                    persist_dispositions=False, hosts=hosts, secrets=secrets,
                    **extra_kw,
                )
        except BaseException:
            if proj.in_transaction:
                proj.rollback()  # the board kept the previous version: so does the projection
            raise
        if proj.in_transaction:
            proj.commit()
        result.projected_turns += projected
        result.conversations.extend(chunk_batch.conversations)
    flushed_ids = {r.conv_id for r in slice_raws}
    for key in [k for k in turn_meta if k[0] in flushed_ids]:
        del turn_meta[key]
    for cid in flushed_ids:
        workspace_dirs.pop(cid, None)
    slice_raws.clear()


__all__ = [
    "EVIDENCE_FINGERPRINT_VERSION",
    "FINAL_COVERAGE_STATES",
    "NORMALIZE_VERSION",
    "derived_ids",
    "evidence_fingerprints",
    "final_coverage",
    "flush_raw_slice",
    "identity_bindings",
    "is_linked_raw",
    "iter_linked_chunks",
    "linked_components",
    "raw_digest",
    "recorded_projects",
    "refuse_rebinding",
    "unchanged_conversations",
]
