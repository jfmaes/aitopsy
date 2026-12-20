"""Stage-0 blackboard persistence: stores, snapshots, conversations, events, edges.

Split out of :mod:`aitopsy.pipeline.ingest`. Events carry a sanitized ``meta_json``
(tool, command, path, approval, exit code, typed status) and conversations their
``harness`` (adapter id) and dominant ``model``. Adapter ``links()`` become typed
``edges``. A canonical event built from several copies persists the metadata of the copy
whose text it carries (``NormalizedBatch.primary``): other copies may only fill missing
tool/path/approval fields, and its typed status is the union normalization proved
compatible -- one tool use never inherits another use's id or outcome.

A session re-observed under another project is persisted as its own identity
(``<key>~<digest>``, see :mod:`aitopsy.evidence.lineage_links`). Such an identity carries
the evidence suppressions of the recorded identity it was derived from (same raw source
chat): the whole conversation, the same turn ranges, and every turn whose exact text a
suppressed turn held -- relocating a session never makes withdrawn evidence visible again.

Refreshing a recorded conversation keeps its withdrawals on their evidence: before its
recorded events are replaced, and in the same writer transaction, the exact digests of
every withdrawn turn are anchored in the new events
(:class:`~aitopsy.pipeline.withdrawal_refresh.RefreshGuard`). Turns that moved gain a block
at their new position, a withdrawn turn without an exact match withholds the conversation
whole, and no earlier block is ever dropped. The same guard keeps a refreshed conversation's
recorded copy link while its copied turns are unchanged (an append), and records on every copy
the batch does not read again the withdrawals the batch's old turns and links carried there.

A conversation whose leading messages are those of a conversation another import recorded
(the same native message ids, speakers, digests and times in one compartment) records that
link in the same transaction (:mod:`aitopsy.pipeline.native_copies`), so a withdrawal on
either side holds the shared messages on both.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sqlite3
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import json_hash
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.source import StoreStatus
from aitopsy.errors import AitopsyError, InvariantError, PolicyBlockedError
from aitopsy.evidence.lineage_proof import material_meta
from aitopsy.pipeline import native_copies
from aitopsy.pipeline.withdrawal_refresh import RefreshGuard
from aitopsy.policy.injection import trust_for_author
from aitopsy.policy.pii import sanitize
from aitopsy.policy.secrets import ScanLimitError

EDGE_KINDS = frozenset(
    {"lineage", "fork", "wrapper", "resume", "prefix_of", "derived_from", "supersedes"}
)
_REDACTION_COLS = (
    "event_id", "rule_id", "secret_kind", "placeholder", "value_hash", "char_start", "char_end",
    "created_at",
)
_META_KEYS = {"tool": "tool", "tool_name": "tool", "command": "command", "cmd": "command",
              "path": "path", "file_path": "path", "approval": "approval",
              "approval_status": "approval", "exit_code": "exit_code"}
_FILL_KEYS = ("tool", "path", "approval")  # descriptive fields other copies may complete
_STATUS_KEYS = ("exit_code", "is_error", "truncated", "tool_status")


@lru_cache(maxsize=16)
def _takes_secrets(fn: Any) -> bool:
    """Whether ``fn`` (the live, possibly monkeypatched ``sanitize``) accepts ``secrets``."""
    return "secrets" in inspect.signature(fn).parameters


def _sanitize_text(value: str, *, hosts: bool = True, secrets: bool = True) -> str:
    fn = sanitize  # looked up per call: a replaced module attribute is honoured
    try:
        takes = _takes_secrets(fn)
    except TypeError:  # an unhashable callable: inspect it directly
        takes = "secrets" in inspect.signature(fn).parameters
    if takes:
        return fn(value, hosts=hosts, secrets=secrets).text
    return fn(value, hosts=hosts).text


def turn_meta_of(
    meta: Mapping[str, Any], *, hosts: bool = True, secrets: bool = True
) -> dict[str, Any]:
    """Sanitized tool/command/path/approval/exit-code subset of an adapter record's meta."""
    out: dict[str, Any] = {}
    for key, name in _META_KEYS.items():
        value = meta.get(key)
        if name == "exit_code":
            if isinstance(value, int) and not isinstance(value, bool):
                out[name] = value
        elif isinstance(value, str) and value.strip() and name not in out:
            out[name] = _sanitize_text(value, hosts=hosts, secrets=secrets)[:300]
    return out


def persist_links(conn: sqlite3.Connection, edges: list[tuple[str, str, str]]) -> int:
    added = 0
    with immediate(conn):
        for src, dst, kind in edges:
            if kind in EDGE_KINDS and src != dst:
                added += conn.execute(
                    "INSERT OR IGNORE INTO edges (src_id, dst_id, kind, created_at) "
                    "VALUES (?,?,?,?)", (src, dst, kind, utc_now_iso())).rowcount
    return added


def upsert_store(conn: sqlite3.Connection, cand: Any, now: str) -> None:
    match = cand.match
    conn.execute(
        "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, schema_version, "
        "fingerprint, included, discovered_at, metadata_json) VALUES (?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT (store_id) DO UPDATE SET status = excluded.status, "
        "schema_version = excluded.schema_version, fingerprint = excluded.fingerprint, "
        "included = excluded.included, metadata_json = excluded.metadata_json",
        (cand.store_id, cand.adapter_id, cand.path, cand.kind, cand.status.value,
         match.schema_version if match else None, match.fingerprint if match else None,
         1 if cand.status is StoreStatus.READY else 0, now,
         json.dumps({"size_bytes": cand.size_bytes})),
    )


def insert_snapshot(conn: sqlite3.Connection, snap: Any, manifest: Any, now: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, digest, size_bytes, "
        "quick_check_ok, watermark_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (snap.snapshot_id, snap.store_id, snap.method.value, snap.path, snap.digest,
         int(snap.size_bytes),
         None if snap.quick_check_ok is None else int(bool(snap.quick_check_ok)),
         json.dumps(snap.watermark, sort_keys=True, default=str), snap.created_at or now),
    )
    listing = [[r.native_id, r.locator] for r in manifest.chats]
    conn.execute(
        "INSERT OR IGNORE INTO snapshot_manifests (manifest_id, snapshot_id, adapter_id, "
        "chat_count, unreadable_json, manifest_hash, created_at) VALUES (?,?,?,?,?,?,?)",
        ("mf_" + snap.snapshot_id, snap.snapshot_id, manifest.adapter_id, manifest.chat_count,
         json.dumps(list(manifest.unreadable)), json_hash(listing), now),
    )


def conversation_row(
    conn: sqlite3.Connection,
    conv_id: str,
    ref: Mapping[str, Any],
    *,
    hosts: bool = True,
    secrets: bool = True,
    **extra: Any,
) -> None:
    title = _sanitize_text(ref["title"], hosts=hosts, secrets=secrets) if ref.get("title") else None
    conn.execute(
        "INSERT INTO conversations (conv_id, store_id, snapshot_id, native_id, locator, title, "
        "project_key, turn_count, privacy_lane, started_at, ended_at, metadata_json, harness, "
        "model) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT (conv_id) DO UPDATE SET "
        "snapshot_id = excluded.snapshot_id, turn_count = excluded.turn_count, "
        "project_key = excluded.project_key, privacy_lane = excluded.privacy_lane, "
        "ended_at = excluded.ended_at, metadata_json = excluded.metadata_json, "
        "harness = COALESCE(excluded.harness, harness), "
        "model = COALESCE(excluded.model, model)",
        (conv_id, ref["store_id"], ref["snapshot_id"], ref["native_id"], ref.get("locator"),
         title, extra.get("project_key"),
         int(extra.get("turn_count", 0)), extra.get("lane", PrivacyLane.LOCAL_ONLY.value),
         extra.get("started_at"), extra.get("ended_at"),
         json.dumps(extra.get("meta", {}), sort_keys=True), extra.get("harness"),
         extra.get("model")),
    )


def _clear_conv_children(conn: sqlite3.Connection, conv_id: str) -> None:
    if conn.execute("SELECT 1 FROM events WHERE conv_id = ? LIMIT 1", (conv_id,)).fetchone() is None:  # noqa: E501
        return
    conn.execute(
        "DELETE FROM redaction_events WHERE event_id IN "
        "(SELECT event_id FROM events WHERE conv_id = ?)",
        (conv_id,),
    )
    conn.execute("DELETE FROM occurrences WHERE conv_id = ?", (conv_id,))
    conn.execute("DELETE FROM episodes WHERE conv_id = ?", (conv_id,))
    conn.execute("DELETE FROM events WHERE conv_id = ?", (conv_id,))


def persist_dispositions_rows(
    conn: sqlite3.Connection,
    result: Any,
    refs: Mapping[str, Mapping[str, Any]],
    *,
    hosts: bool = True,
    secrets: bool = True,
) -> None:
    for conv_id, _ in result.unparseable:
        if conv_id in refs and not _keeps_evidence(conn, result, conv_id, "unparseable"):
            _clear_conv_children(conn, conv_id)
            conversation_row(
                conn, conv_id, refs[conv_id], hosts=hosts, secrets=secrets,
                meta={"unparseable": True},
            )
    for conv_id in result.empty:
        if conv_id in refs and not _keeps_evidence(conn, result, conv_id, "empty"):
            _clear_conv_children(conn, conv_id)
            conversation_row(
                conn, conv_id, refs[conv_id], hosts=hosts, secrets=secrets, meta={"empty": True}
            )
    for conv_id, reason in getattr(result, "withheld", ()) or ():
        # Deliberately not read: a placeholder with no turn and no title, so nothing of it
        # is evidence. Recorded evidence of an earlier run is left exactly as it is.
        if conv_id in refs and not _keeps_evidence(conn, result, conv_id, "withheld"):
            _clear_conv_children(conn, conv_id)
            conversation_row(
                conn, conv_id, {**refs[conv_id], "title": None}, hosts=hosts, secrets=secrets,
                meta={"withheld": reason},
            )


def _keeps_evidence(conn: sqlite3.Connection, result: Any, conv_id: str, state: str) -> bool:
    """A recorded conversation with evidence is never blanked by a placeholder observation.

    The run still records the chat as empty/unparseable; its recorded events, project and
    pins stay intact (the placeholder carries no project, so it would move them).
    """
    row = conn.execute("SELECT turn_count FROM conversations WHERE conv_id = ?",
                       (conv_id,)).fetchone()
    if row is None or int(row[0] or 0) <= 0:  # placeholders record no turns
        return False
    issues = getattr(result, "issues", None)
    if isinstance(issues, list):
        issues.append({"code": "recorded_evidence_kept", "conv_id": conv_id, "state": state,
                       "message": f"this snapshot is {state}; the recorded evidence is kept"})
    return True


def persist_batch(
    conn: sqlite3.Connection,
    result: Any,
    batch: Any,
    refs: dict,
    run_id: str | None,
    turn_meta: Mapping[tuple[str, str], dict[str, Any]] | None = None,
    *,
    event_facets: Mapping[str, Mapping[str, str]] | None = None,
    raw_digests: Mapping[str, str] | None = None,
    workspace_dirs: Mapping[str, str] | None = None,
    persist_dispositions: bool = True,
    hosts: bool = True,
    secrets: bool = True,
) -> None:
    """Persist conversations, events (+ tool/command meta), occurrences, episodes, edges."""
    occ_by_id = {o.occurrence_id: o for o in batch.occurrences}
    primaries: Mapping[str, str] = getattr(batch, "primary", None) or {}
    turn_meta = turn_meta or {}
    facets_by_event = event_facets or {}
    with immediate(conn):
        guard = RefreshGuard(conn, [c.conv_id for c in batch.conversations])
        for conv in batch.conversations:
            ref = refs.get(conv.conv_id) or refs[conv.source_conv_ids[0]]
            events = sorted(conv.events, key=lambda e: e.turn_index)
            stamps = [e.ts for e in events if e.ts]
            meta: dict[str, Any] = {"source_conv_ids": list(conv.source_conv_ids)}
            if raw_digests:
                src_digests = {
                    sid: raw_digests[sid] for sid in conv.source_conv_ids if sid in raw_digests
                }
                if conv.conv_id in raw_digests:
                    meta["raw_digest"] = raw_digests[conv.conv_id]
                elif src_digests:
                    meta["raw_digest"] = hashlib.sha256(
                        json.dumps(src_digests, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                if src_digests:
                    meta["source_digests"] = src_digests
            if workspace_dirs:
                wdir = next(
                    (
                        workspace_dirs[sid]
                        for sid in (conv.conv_id, *conv.source_conv_ids)
                        if workspace_dirs.get(sid)
                    ),
                    None,
                )
                if wdir:
                    meta["workspace_dir"] = wdir
            dup = conv.duplicate
            if dup is not None:
                meta["duplicate"] = {
                    "state": dup.state.value,
                    "of": dup.lineage_of,
                    "reason": dup.reason,
                }
            overlap = getattr(conv, "lineage", None)
            if overlap is not None:  # kept fork: its leading turns copy ``overlap.of``
                meta["lineage"] = overlap.to_meta()
            alias = getattr(conv, "alias", None)
            if alias:  # adapter alias hint and what was (not) proven about it
                meta["alias"] = dict(alias)
            held = guard.capture(conv.conv_id)  # withdrawn turns, before they are replaced
            _clear_conv_children(conn, conv.conv_id)
            conversation_row(
                conn, conv.conv_id, ref, hosts=hosts, secrets=secrets,
                project_key=conv.label.project_id,
                turn_count=len(events), lane=conv.label.lane.value,
                started_at=min(stamps) if stamps else None,
                ended_at=max(stamps) if stamps else None, meta=meta,
                harness=ref.get("harness"), model=ref.get("model"),
            )
            for e in events:
                text = e.text
                primary = _primary_of(e, primaries, occ_by_id)
                obj = occ_by_id[primary].object_hash if primary else None
                ev_meta = _event_meta(e, primary, occ_by_id, turn_meta)
                for fkey, fval in facets_by_event.get(e.event_id, {}).items():
                    if fkey not in ev_meta and isinstance(fval, str) and fval:
                        ev_meta[fkey] = fval
                conn.execute(
                    "INSERT OR IGNORE INTO events (event_id, conv_id, turn_index, author_kind, "
                    "message_kind, trust_tier, ts, text_hash, object_hash, char_len, meta_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (e.event_id, conv.conv_id, e.turn_index, e.author.value, e.kind.value,
                     trust_for_author(e.author).value, e.ts,
                     hashlib.sha256(text.encode("utf-8")).hexdigest(), obj, len(text),
                     json.dumps(ev_meta, sort_keys=True)),
                )
                for occ_id in e.occurrence_ids:
                    occ = occ_by_id[occ_id]
                    conn.execute(
                        "INSERT OR IGNORE INTO occurrences (occurrence_id, snapshot_id, conv_id, "
                        "event_id, locator, object_hash, byte_start, byte_end) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (occ.occurrence_id, occ.snapshot_id, conv.conv_id, e.event_id,
                         occ.locator, occ.object_hash, occ.byte_start, occ.byte_end),
                    )
            for ep in conv.episodes:
                conn.execute(
                    "INSERT OR IGNORE INTO episodes (episode_id, conv_id, turn_start, turn_end, "
                    "intent, outcome, run_id, metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                    (ep.episode_id, conv.conv_id, ep.turn_start, ep.turn_end, ep.intent,
                     ep.outcome.value, run_id, json.dumps({"source": "stage0"})),
                )
            for red in conv.redactions:
                conn.execute(
                    "INSERT INTO redaction_events (event_id, rule_id, secret_kind, placeholder, "
                    "value_hash, char_start, char_end, created_at) SELECT ?,?,?,?,?,?,?,? "
                    "WHERE NOT EXISTS (SELECT 1 FROM redaction_events WHERE event_id IS ? "
                    "AND rule_id = ? AND char_start IS ? AND value_hash = ?)",
                    (*(red[k] for k in _REDACTION_COLS), red["event_id"], red["rule_id"],
                     red["char_start"], red["value_hash"]),
                )
            guard.apply(held, result)  # same transaction: moved turns stay withdrawn
            guard.relink(conv.conv_id)  # unchanged copied turns keep their recorded link
            inherit_suppressions(conn, conv.conv_id, conv.source_conv_ids)
        for edge in batch.edges:
            if edge.kind in EDGE_KINDS and edge.src_id != edge.dst_id:
                conn.execute(
                    "INSERT OR IGNORE INTO edges (src_id, dst_id, kind, created_at) "
                    "VALUES (?,?,?,?)",
                    (edge.src_id, edge.dst_id, edge.kind, utc_now_iso()),
                )
        # Every event of the batch is written: link copies of messages recorded elsewhere.
        native_copies.link(conn, [c.conv_id for c in batch.conversations])
        guard.finish(result)  # copies outside the batch keep what its old relations carried
        if persist_dispositions:
            persist_dispositions_rows(conn, result, refs, hosts=hosts, secrets=secrets)


_DERIVED_ID = re.compile(r"^(?P<base>.+)~[0-9a-f]{12}$")


def _sources(raw_meta: Any, conv_id: str) -> set[str]:
    try:
        meta = json.loads(raw_meta or "{}")
    except (TypeError, ValueError):
        return {conv_id}
    found = meta.get("source_conv_ids") if isinstance(meta, Mapping) else None
    return {str(s) for s in found} if isinstance(found, list) and found else {conv_id}


def _base_id(cid: str) -> str:
    match = _DERIVED_ID.match(cid)
    return match["base"] if match is not None else cid


def _proven_identity_link(
    cid_a: str, srcs_a: set[str], cid_b: str, srcs_b: set[str]
) -> tuple[bool, bool]:
    """Return ``(linked, keep_positions)`` for two recorded conversation rows.

    Two rows belong to the same underlying chat only when:
    1. They share a ``<root>~<12 hex>`` base identity AND share a raw ``source_conv_id``
       (``keep_positions=True``), or
    2. One row's root ``conv_id`` is directly named inside the other's ``source_conv_ids``
       AND their ``source_conv_ids`` overlap (e.g. a constituent wrapper chat split from
       or merged into a primary rollout; ``keep_positions=False``).
    """
    if cid_a == cid_b or not (srcs_a & srcs_b):
        return False, False
    root_a, root_b = _base_id(cid_a), _base_id(cid_b)
    if root_a == root_b:
        return True, True
    if root_a in srcs_b or root_b in srcs_a:
        return True, False
    return False, False


def inherit_suppressions(conn: sqlite3.Connection, conv_id: str,
                         source_conv_ids: Any = ()) -> int:
    """Copy the evidence blocks of any recorded identity proven to be the same chat.

    Covers both derived identities (``<base>~<12 hex>``) and constituent raw chats
    (e.g. a wrapper left on its own after a primary rollout is removed); a contested
    sibling or lookalike prefix does not inherit. Inherited rows keep their reason and
    carry the cohort ``identity:<base>``. Returns rows added.
    """
    if not sup.has_suppressions(conn):
        return 0
    own = {str(s) for s in source_conv_ids} if source_conv_ids else {conv_id}
    added = 0
    rows = conn.execute(
        "SELECT DISTINCT c.conv_id, c.metadata_json FROM evidence_suppressions es "
        "JOIN conversations c ON c.conv_id = es.conv_id WHERE c.conv_id != ? "
        "ORDER BY c.conv_id",
        (conv_id,),
    ).fetchall()
    for prior_id, raw_meta in rows:
        pid = str(prior_id)
        linked, keep_pos = _proven_identity_link(conv_id, own, pid, _sources(raw_meta, pid))
        if linked:
            added += carry_suppressions(conn, pid, conv_id, keep_positions=keep_pos)
    return added


def carry_suppressions(conn: sqlite3.Connection, base: str, conv_id: str, *,
                       keep_positions: bool = True) -> int:
    """Copy the evidence blocks of ``base`` onto ``conv_id``, which now holds its turns:
    the same ranges (when ``keep_positions``), and every turn whose exact text a withdrawn
    turn held. Rows added."""
    blocks = conn.execute("SELECT turn_start, turn_end, reason FROM evidence_suppressions "
                          "WHERE conv_id = ? ORDER BY turn_start, turn_end", (base,)).fetchall()
    return sum(sup.record_evidence(conn, conv_id, start, end, reason=reason,
                                   cohort=f"identity:{base}")
               for start, end, reason in _matching_ranges(
                   conn, base, conv_id, blocks, keep_positions=keep_positions))


def _matching_ranges(conn: sqlite3.Connection, base: str, conv_id: str,
                     blocks: list[tuple[int, int, str]], *,
                     keep_positions: bool = True) -> list[tuple[int, int, str]]:
    """Keep the original bounds (when ``keep_positions``) and include relocated copies of
    the withdrawn text."""
    out = [(int(a), int(b), str(reason)) for a, b, reason in blocks
           if keep_positions or int(a) < 0]
    texts: dict[str, str] = {}
    for start, end, reason in blocks:
        if int(start) >= 0:
            found = conn.execute(
                "SELECT text_hash FROM events WHERE conv_id = ? AND turn_index BETWEEN ? AND ?",
                (base, int(start), int(end)),
            ).fetchall()
            if not found and not keep_positions:
                out.append((-1, -1, str(reason)))
            for (digest,) in found:
                texts.setdefault(str(digest), str(reason))
    if texts:  # the same withdrawn text at another position of the new identity
        for idx, digest in conn.execute(
            "SELECT turn_index, text_hash FROM events WHERE conv_id = ? ORDER BY turn_index",
            (conv_id,),
        ):
            if str(digest) in texts:
                out.append((int(idx), int(idx), texts[str(digest)]))
    return list(dict.fromkeys(out))


def expand_relocated_blocks(conn: sqlite3.Connection,
                            blocks: dict[str, list[tuple[int, int]]]) -> None:
    """Apply a later evidence withdrawal to all recorded identities of that same chat.

    Sharing an identifier prefix is insufficient. A sibling must also refer to the same
    original source (either a valid ``<root>~<12 hex>`` derivation or a direct constituent
    ``source_conv_id``). Leave independent chats, lookalikes and contested provider ids alone.
    """
    all_rows = conn.execute(
        "SELECT conv_id, metadata_json FROM conversations ORDER BY conv_id"
    ).fetchall()
    all_sources = {str(cid): _sources(raw, str(cid)) for cid, raw in all_rows}
    for cid, ranges in [(k, v.copy()) for k, v in blocks.items() if k in all_sources]:
        own_srcs = all_sources[cid]
        for other, other_srcs in all_sources.items():
            linked, keep_pos = _proven_identity_link(cid, own_srcs, other, other_srcs)
            if not linked:
                continue
            mapped = _matching_ranges(
                conn, cid, other, [(a, b, "") for a, b in ranges],
                keep_positions=keep_pos,
            )
            combined = blocks.get(other, []) + [(a, b) for a, b, _ in mapped]
            blocks[other] = list(dict.fromkeys(combined))


def _primary_of(event: Any, primaries: Mapping[str, str], occ_by_id: Mapping[str, Any]) -> str:
    primary = primaries.get(event.event_id)
    if primary in occ_by_id:
        return str(primary)
    return event.occurrence_ids[0] if event.occurrence_ids else ""


def _event_meta(
    event: Any, primary: str, occ_by_id: Mapping[str, Any],
    turn_meta: Mapping[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """The carried copy's metadata, compatible status union, gaps filled from copies."""
    def of(occ_id: str) -> Mapping[str, Any]:
        occ = occ_by_id[occ_id]
        return turn_meta.get((occ.conv_id, occ.locator), {})

    meta: dict[str, Any] = dict(of(primary)) if primary else {}
    for occ_id in event.occurrence_ids:
        if occ_id == primary:
            continue
        for key, value in of(occ_id).items():
            if key in _FILL_KEYS and key not in meta:
                meta[key] = value
    block = material_meta(event.blocks[0].meta if event.blocks else {})
    have = material_meta(meta)  # typed values only: ``None`` is absent, never a status
    for key in _STATUS_KEYS:  # normalization proved these compatible across the copies
        if key not in have and key in block:
            meta[key] = block[key]
    return meta


_DECODE_ERRORS = (AitopsyError, OSError, sqlite3.Error, ValueError, KeyError, TypeError)


def is_isolated_error(exc: Exception) -> bool:
    """True for per-conversation faults; non-scan PolicyBlockedError still fails closed."""
    if isinstance(exc, PolicyBlockedError):
        return isinstance(exc, ScanLimitError)
    return isinstance(exc, _DECODE_ERRORS)


def project_chunk(
    proj: sqlite3.Connection,
    batch: Any,
    refs: Mapping[str, Mapping[str, Any]],
    config: Any,
    result: Any,
    *,
    project_fn: Any,
    hold: bool = False,
) -> int:
    """Project one normalized chunk with per-conversation fault isolation.

    ``hold`` leaves the chunk's projection transaction open: the caller commits it only after
    the board recorded the same chunk and rolls it back when that fails
    (:func:`aitopsy.pipeline.incremental.flush_raw_slice`), so a projection never runs ahead
    of the board's positions, labels and withdrawals.
    """
    params = inspect.signature(project_fn).parameters
    kwargs: dict[str, Any] = {
        k: v for k, v in (
            ("hosts", config.privacy.parameterize_hosts),
            ("secrets", config.privacy.parameterize_secrets),
        ) if k in params
    }
    takes_txn = "add_transaction" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    batched_txn = takes_txn and not proj.in_transaction
    if hold and not batched_txn:
        raise InvariantError("a held projection write needs its own projection transaction")
    if batched_txn:
        kwargs["add_transaction"] = False
        proj.execute("BEGIN")
    projected, failed = 0, set()
    try:
        for conv in batch.conversations:
            ref = refs.get(conv.conv_id) or refs[conv.source_conv_ids[0]]
            if batched_txn:
                proj.execute("SAVEPOINT proj_conv")
            try:
                projected += project_fn(proj, conv, source_revision=ref["snapshot_id"], **kwargs)
                if batched_txn:
                    proj.execute("RELEASE SAVEPOINT proj_conv")
            except Exception as exc:
                if batched_txn:
                    proj.execute("ROLLBACK TO SAVEPOINT proj_conv")
                    proj.execute("RELEASE SAVEPOINT proj_conv")
                if not is_isolated_error(exc):
                    raise
                failed.add(conv.conv_id)
                result.unparseable.append((conv.conv_id, f"{type(exc).__name__}: {exc}"[:200]))
        if batched_txn and not hold:
            proj.execute("COMMIT")
    except Exception:
        if batched_txn and proj.in_transaction:
            proj.execute("ROLLBACK")
        raise
    if failed:
        batch.conversations = [c for c in batch.conversations if c.conv_id not in failed]
        batch.edges = [e for e in batch.edges if e.src_id not in failed and e.dst_id not in failed]
    return projected


__all__ = [
    "EDGE_KINDS",
    "conversation_row",
    "expand_relocated_blocks",
    "inherit_suppressions",
    "insert_snapshot",
    "is_isolated_error",
    "persist_batch",
    "persist_dispositions_rows",
    "persist_links",
    "project_chunk",
    "turn_meta_of",
    "upsert_store",
]
