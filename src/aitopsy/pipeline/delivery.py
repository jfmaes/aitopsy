"""Semantic classification -> effective lane, dominant bucket, sink route, delivery envelope.

``effective_lane`` is monotone: the strictest of the lanes it is given (the compiler
passes the folded floor lanes, every resolved span lane and the source lane,
``recommended_lane`` and configured bucket floor of every member *and* every claim
sharing the cited text, see :mod:`aitopsy.pipeline.classification`) and the configured
``privacy.bucket_floors`` floor of the labeled bucket. :func:`dominant_bucket` prefers
the strictest configured floor and :func:`artifact_kind` the least promoted kind on
ties, so neither depends on row order. Routing matches
``[[sink.routes]]`` by lane/bucket (first match wins; no match -> the default
``[sink]`` with ``route_id = None``); when ``aitopsy.sinks.routing`` is installed its
``select_route_for_doc`` decides (it also enforces project compartments) and the
choice is re-checked against the lane lattice and bucket rules.
The delivery envelope is an immutable, content-addressed JSON object per artifact
version, so a re-route or re-classification always produces a new outbox key.
:func:`held_private` keeps ``PRIVATE`` artifacts HELD unless ``private_backend`` is
configured or the destination is the eligible built-in local SQLite sink.
With ``[[sink.routes]]`` configured, :func:`resolve_destination` never falls back to the
unrouted default ``[sink]``: an artifact no route accepts is held (``held_unrouted``).
:func:`enqueue_delivery` also retracts every destination an artifact was re-routed away
from (unsent UPSERTs are cancelled, committed ones get a ``RETRACT``). When a recompiled
artifact is held (no route accepts it any more, or it became ``PRIVATE`` without an
eligible destination) every copy it already has elsewhere is withdrawn at once: a stricter
classification never waits for a replacement. :func:`enqueue_delivery_result` reports the
outcome (``enqueued``, ``existing``, ``held_unrouted``, ``held_private``) for the compile
outcome ledger.

Ownership: each new envelope is bound to the physical destination its route (or the
default ``[sink]``) names at enqueue time (``owner_fp``, a digest only, kept on the board,
see :mod:`aitopsy.sinks.ownership`). When the same ``(sink, route)`` now names another
store, the copies queued or delivered for the old one are retired before the new delivery
is queued: unsent writes are cancelled and attempted or committed ones get a ``RETRACT``
bound to the store they went to, so a withdrawal is never confirmed at the wrong store.
"""

from __future__ import annotations

import inspect
import sqlite3
from collections import Counter
from collections.abc import Iterable
from typing import Any

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, SinkRouteConfig, configured_sink_id
from aitopsy.domain.artifact import ArtifactKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import AppPaths
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.taint import lane_of

# A user preference is a fact about the user (memory), never an enforceable rule: rules
# need a typed standing constraint, which the Map validator proves separately.
KIND_MAP = {"preference": ArtifactKind.MEMORY_MAP.value}
ARTIFACT_KINDS = frozenset(k.value for k in ArtifactKind)
# Ties between equally frequent kinds go to the least promoted one: a tie (or a row
# order) never turns a note into something an actuator would compile or execute.
KIND_PRECEDENCE: tuple[str, ...] = (
    ArtifactKind.KNOWLEDGE_DOC.value, ArtifactKind.MEMORY_MAP.value,
    ArtifactKind.PROMPT_TEMPLATE.value, ArtifactKind.WORKFLOW.value, ArtifactKind.SKILL.value,
    ArtifactKind.RULE.value, ArtifactKind.CONFIG_PATCH.value, ArtifactKind.HOOK.value,
)


def _kind_rank(kind: str) -> int:
    try:
        return KIND_PRECEDENCE.index(kind)
    except ValueError:
        return len(KIND_PRECEDENCE)


def artifact_kind(kinds: Iterable[str | None]) -> str:
    """Most frequent valid kind of a decision's own claims, independent of their order.

    Ties go to the least promoted kind (:data:`KIND_PRECEDENCE`); no valid kind is a
    ``knowledge_doc``.
    """
    mapped = [KIND_MAP.get(k, k) for k in kinds if k]
    valid = [k for k in mapped if k in ARTIFACT_KINDS]
    if not valid:
        return ArtifactKind.KNOWLEDGE_DOC.value
    counts = Counter(valid)
    return min(counts, key=lambda k: (-counts[k], _kind_rank(k), k))


def bucket_floor(config: AitopsyConfig, bucket: str | None) -> PrivacyLane | None:
    if bucket and bucket not in config.privacy.buckets:
        return PrivacyLane.PRIVATE
    floor = config.privacy.bucket_floors.get(bucket) if bucket else None
    return lane_of(floor) if floor else None


def dominant_bucket(config: AitopsyConfig, buckets: Iterable[str | None]) -> str | None:
    """The *configured* bucket a decision is labeled with, independent of row order.

    A stricter configured floor is preferred over another on equal statements (so the
    label never sits below a floor one of its own claims declared); among equal floors
    the most frequent bucket wins, then the name.
    """
    allowed = set(config.privacy.buckets)
    counts = Counter(b for b in buckets if b and b in allowed)
    if not counts:
        return None

    def key(item: tuple[str, int]) -> tuple[int, int, str]:
        floor = bucket_floor(config, item[0])
        return (-(floor.rank if floor else -1), -item[1], item[0])

    return sorted(counts.items(), key=key)[0][0]


def effective_lane(
    config: AitopsyConfig, *, lanes: Iterable[PrivacyLane | str | None], bucket: str | None,
) -> PrivacyLane:
    resolved = [lane_of(v) for v in lanes if v]
    floor = bucket_floor(config, bucket)
    if floor is not None:
        resolved.append(floor)
    return PrivacyLane.strictest(*resolved) if resolved else lane_of(config.privacy.default_lane)


def contributing_candidates(
    conn: sqlite3.Connection, span_refs: Iterable[str], candidate_ids: Iterable[str]
) -> list[sqlite3.Row]:
    """Every candidate whose span ref or id fed a decision (across runs, NOOP merges too).

    A general, privacy-side view: a candidate that merely cites the same span is returned
    next to the decision's own claims. The compiler keeps membership (kind, bucket,
    rationale) apart from privacy (:mod:`aitopsy.pipeline.classification`).
    """
    refs, cids = sorted(set(span_refs)), sorted(set(candidate_ids))
    if not refs and not cids:
        return []
    sql_head = (
        "SELECT c.candidate_id, c.kind, c.recommended_lane, c.bucket, c.rationale, c.project_key, "
        "COALESCE(s.pinned_lane, v.privacy_lane) AS src_lane FROM candidates c "
        "LEFT JOIN segment_ledger s ON s.run_id = c.run_id AND s.conv_id = c.conv_id "
        "AND s.segment_idx = c.segment_idx LEFT JOIN conversations v ON v.conv_id = c.conv_id "
    )
    by_id: dict[str, sqlite3.Row] = {}
    if cids:
        marks = ",".join("?" * len(cids))
        for row in conn.execute(sql_head + f"WHERE c.candidate_id IN ({marks})", cids):
            by_id[str(row["candidate_id"])] = row
    if refs:
        marks = ",".join("?" * len(refs))
        for row in conn.execute(sql_head + f"WHERE c.span_ref IN ({marks})", refs):
            by_id.setdefault(str(row["candidate_id"]), row)
    return [by_id[k] for k in sorted(by_id)]


def _route_ok(route: SinkRouteConfig, lane: PrivacyLane, bucket: str | None) -> bool:
    """Lane lattice (the route must be at least as strict) + bucket eligibility."""
    lane_ok = not route.lanes or any(lane.allows(lane_of(v)) for v in route.lanes)
    bucket_ok = not route.buckets or (bucket is not None and bucket in route.buckets)
    return lane_ok and bucket_ok


_MISSING = object()


def _external_route(config: AitopsyConfig, doc: dict[str, Any]) -> Any:
    """``sinks.routing.select_route_for_doc`` when available, else ``_MISSING``."""
    try:
        from aitopsy.sinks.routing import select_route_for_doc
    except ImportError:
        return _MISSING
    try:
        return select_route_for_doc(config, doc)
    except (TypeError, ValueError, AttributeError, KeyError):
        return _MISSING


def select_route(
    config: AitopsyConfig, lane: PrivacyLane, bucket: str | None, doc: dict[str, Any]
) -> SinkRouteConfig | None:
    """Route for ``doc``; the routing module decides when present (re-checked fail-closed)."""
    routes = {r.route_id: r for r in config.sink_routes}
    offered = _external_route(config, doc)
    if offered is _MISSING:
        return next((r for r in config.sink_routes if _route_ok(r, lane, bucket)), None)
    offered_id = getattr(offered, "route_id", offered)
    if isinstance(offered_id, str) and offered_id in routes and _route_ok(
        routes[offered_id], lane, bucket
    ):
        return routes[offered_id]
    return None


def held_private(
    config: AitopsyConfig, paths: AppPaths | None, lane: PrivacyLane, *, sink_id: str,
    route_id: str | None, document: dict[str, Any],
) -> bool:
    """``True`` when a ``PRIVATE`` artifact has no eligible destination and must be held."""
    if lane is not PrivacyLane.PRIVATE or config.privacy.private_backend:
        return False
    if paths is None:
        return True
    from aitopsy.sinks.private_delivery import can_deliver_private

    return not can_deliver_private(config, paths, sink_id=sink_id, route_id=route_id,
                                   document=document)


ENVELOPE_FIELDS = ("artifact_id", "version", "kind", "project_key", "lane", "bucket",
                   "route_id", "title", "body")


def write_envelope(store: ObjectStore, **fields: Any) -> str:
    """Store the immutable ``delivery.v1`` envelope; returns its content hash.

    ``provenance`` (tier, project, evidence date, harness) and ``owner_fp`` (the digest of
    the destination the delivery is queued for) join the envelope only when supplied, so
    envelopes of callers that predate them keep their exact hashes. The owner digest is
    local bookkeeping and is never part of the document a sink receives.
    """
    env = {"schema": "delivery.v1", **{k: fields.get(k) for k in ENVELOPE_FIELDS}}
    if fields.get("provenance"):
        env["provenance"] = dict(fields["provenance"])
    if fields.get("owner_fp"):
        env["owner_fp"] = str(fields["owner_fp"])
    return store.put_json(env, kind="delivery")


def scrub_kwargs(config: AitopsyConfig, lane: PrivacyLane) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(sanitize kwargs, residual_findings kwargs)`` for ``lane`` (monotone policy)."""
    hosts = True if lane is PrivacyLane.CLOUD else config.privacy.parameterize_hosts
    secrets = True if lane is not PrivacyLane.PRIVATE else config.privacy.parameterize_secrets
    san_kw: dict[str, Any] = {"hosts": hosts}
    if "secrets" in inspect.signature(sanitize).parameters:
        san_kw["secrets"] = secrets
    res_kw: dict[str, Any] = {"hosts": hosts}
    if "secrets" in inspect.signature(residual_findings).parameters:
        res_kw["secrets"] = secrets
    return san_kw, res_kw


def resolve_destination(
    config: AitopsyConfig, lane: PrivacyLane, bucket: str | None, doc: dict[str, Any],
) -> tuple[str, str | None] | None:
    """``(sink_id, route_id)``; ``None`` when routes exist but none accepts ``doc``."""
    route = select_route(config, lane, bucket, doc)
    if route is not None:
        return configured_sink_id(route), route.route_id
    if config.sink_routes:
        return None  # never fall back to the unrouted default sink
    return configured_sink_id(config.sink), None


def retract_abandoned_routes(
    conn: sqlite3.Connection, aid: str, lane: str, *, keep: tuple[str, str | None],
    stale: Iterable[int] = (), owner_of: Any = None,
) -> int:
    """Keep the selected route. Retire attempted, ambiguous and committed writes elsewhere.

    ``stale`` names rows behind the kept route that were queued for another store
    (``owner_of`` maps a payload to its owner digest); they are retired as well.
    """
    _, retracted = outbox.retire_routes(conn, aid, lane, keep=keep, reason="re-routed",
                                        stale=tuple(stale), owner_of=owner_of)
    return retracted


def _rehomed(conn: sqlite3.Connection, owners: Any, aid: str, dest: tuple[str, str | None],
             owner: str) -> list[int]:
    """Rows of ``aid`` behind ``dest`` that were queued for a different, known store."""
    return [int(r[0]) for r in conn.execute(
        "SELECT outbox_id, payload_hash FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "AND sink_id = ? AND route_id IS ? AND state <> 'RETRACTED' ORDER BY outbox_id",
        (aid, dest[0], dest[1]),
    ) if owners(str(r[1])) not in (None, owner)]


def _withdraw_held(conn: sqlite3.Connection, aid: str, lane: PrivacyLane, reason: str,
                   stats: Counter[str], owners: Any = None) -> None:
    """A held artifact keeps no copy at any former destination (never waits)."""
    with immediate(conn):
        cancelled, retracted = outbox.retire_routes(conn, aid, lane.value, reason=reason,
                                                    owner_of=owners)
    if cancelled:
        stats["held_cancelled"] += cancelled
    if retracted:
        stats["held_retracts"] += retracted


def enqueue_delivery_result(
    conn: sqlite3.Connection, store: ObjectStore, config: AitopsyConfig,
    paths: AppPaths | None, doc: dict[str, Any], lane: PrivacyLane, stats: Counter[str],
) -> tuple[str, int | None]:
    """Route + hold checks, envelope, enqueue, re-route retraction; ``(status, outbox_id)``.

    The envelope is bound to the destination's owner digest when it can be derived. Copies
    behind the same ``(sink, route)`` that were queued for another store are retired first,
    so their withdrawal is ordered before the new delivery of the same delivery key.
    """
    from aitopsy.sinks.ownership import Owners, configured_owner

    owners = Owners(store)
    dest = resolve_destination(config, lane, doc.get("bucket"), doc)
    if dest is None:
        stats["held_unrouted"] += 1
        _withdraw_held(conn, doc["artifact_id"], lane, "held:unrouted", stats, owners)
        return "held_unrouted", None
    sink_id, route_id = dest
    if held_private(config, paths, lane, sink_id=sink_id, route_id=route_id, document=doc):
        stats["held_private"] += 1
        _withdraw_held(conn, doc["artifact_id"], lane, "held:private", stats, owners)
        return "held_private", None
    owner = configured_owner(config, paths, route_id)
    envelope = write_envelope(store, **doc, route_id=route_id, owner_fp=owner)
    with immediate(conn):
        stale = (_rehomed(conn, owners, doc["artifact_id"], (sink_id, route_id), owner)
                 if owner else [])
        moved = retract_abandoned_routes(conn, doc["artifact_id"], lane.value,
                                         keep=(sink_id, route_id), stale=stale,
                                         owner_of=owners) if stale else 0
        item, created = outbox.enqueue(conn, sink_id, doc["artifact_id"], envelope,
                                       lane=lane.value, route_id=route_id)
        moved += retract_abandoned_routes(conn, doc["artifact_id"], lane.value,
                                          keep=(sink_id, route_id), owner_of=owners)
    stats["enqueued"] += int(created)
    stats[f"route:{route_id or 'default'}"] += int(created)
    if stale:
        stats["owner_retired"] += len(stale)
    if moved:
        stats["route_retracts"] += moved
    return ("enqueued" if created else "existing"), item.outbox_id


def unsent_map_writes(
    conn: sqlite3.Connection, aid: str, run_id: str,
) -> tuple[int, ...] | None:
    """Pending writes that a retry can cancel, or None if it must keep all citations.

    Both the preview and the writer use this test. Any attempt could have reached
    a destination. Even a retracted entry can have a receipt for its old version.
    """
    if not aid.startswith("ar_mm_") or not conn.execute(
        "SELECT 1 FROM artifacts WHERE artifact_id=? AND run_id=? "
        "AND status='VERIFIED' AND kind='memory_map'", (aid, run_id),
    ).fetchone():
        return None
    pending = []
    for oid, state, attempts, receipt in conn.execute(
        "SELECT o.outbox_id, o.state, o.attempts, "
        "EXISTS (SELECT 1 FROM sink_receipts r WHERE r.outbox_id=o.outbox_id) "
        "FROM sink_outbox o WHERE o.artifact_id=? AND o.op='UPSERT'", (aid,),
    ):
        if attempts or receipt or state not in ("PENDING", "RETRACTED"):
            return None
        if state == "PENDING":
            pending.append(oid)
    return tuple(pending)


def retained_map_refs(conn: sqlite3.Connection, aid: str, run_id: str) -> set[str]:
    """Every verified citation that a new map draft cannot replace on this run."""
    replace_pullbacks = unsent_map_writes(conn, aid, run_id) is not None
    return {ref for ref, role in conn.execute(
        "SELECT span_ref, role FROM artifact_evidence WHERE artifact_id=? AND verified=1",
        (aid,),
    ) if not replace_pullbacks or role != "pullback"}


def enqueue_delivery(
    conn: sqlite3.Connection, store: ObjectStore, config: AitopsyConfig,
    paths: AppPaths | None, doc: dict[str, Any], lane: PrivacyLane, stats: Counter[str],
) -> bool:
    """Route + hold checks, immutable envelope, enqueue, and re-route retraction."""
    status, _ = enqueue_delivery_result(conn, store, config, paths, doc, lane, stats)
    return status in ("enqueued", "existing")


__all__ = [
    "ENVELOPE_FIELDS",
    "KIND_MAP",
    "KIND_PRECEDENCE",
    "artifact_kind",
    "bucket_floor",
    "contributing_candidates",
    "dominant_bucket",
    "effective_lane",
    "enqueue_delivery",
    "enqueue_delivery_result",
    "held_private",
    "resolve_destination",
    "retained_map_refs",
    "retract_abandoned_routes",
    "scrub_kwargs",
    "select_route",
    "unsent_map_writes",
    "write_envelope",
]
