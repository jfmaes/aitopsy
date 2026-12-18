"""Drain the transactional sink outbox into configured routes (``KnowledgeSink`` + embedder).

Per ready item (``PENDING``, or ``FAILED_RETRYABLE`` whose backoff elapsed or
``retry_failed=True``) of each :class:`~aitopsy.sinks.routing.SinkRoute`:

0. ownership check *before anything else*: the route must own the item -- the same
   ``route_id``, a sink id the route answers to and, for an item bound to a destination
   at enqueue time, the same current destination fingerprint
   (:mod:`aitopsy.sinks.ownership`). A renamed sink or a route or default ``[sink]``
   repointed at another store is never written to, and never confirms a withdrawal, for
   work queued for the old one: the item is left untouched and reported as
   ``owner_mismatch``. Work whose route no longer exists is reported as ``unrouted``;
1. for a current UPSERT, load the immutable, versioned envelope (``artifact_id``, ``version``,
   ``project_key``, ``lane``, ``bucket``, ``route_id``, ``title``, ``body``) from the
   object addressed by ``payload_hash`` -- never from whatever the artifact row
   says *now*;
2. route policy check *before* claiming (lane lattice, bucket floor, project
   compartment, embedder lane, and the egress airlock for cloud destinations), then the
   delivery review (:func:`~aitopsy.evidence.grounding.review_artifact`): wording, tier
   and withdrawals, including a citation repeating a withdrawn turn of its own chat live
   or in the version its run pinned (``grounding.suppressed``, proven once per
   conversation and view). Blocked items are left untouched and reported as ``blocked``;
3. fenced claim via :func:`outbox.claim_item`; its ``claim_token`` fences every
   later ``mark_committed``/``mark_failed``, so a swept or re-claimed delivery can
   never be clobbered by a late worker. A write that sends content is claimed only while
   the state its review judged is still the state of both stores (claim-time proof,
   below);
4. an UPSERT superseded by a newer UPSERT/RETRACT of the same artifact on the
   same route and destination commits as ``superseded`` without any remote write, so a
   stale retry can never overwrite a newer version;
5. readback reconciliation: when the sink already holds this delivery key with the
   same content hash (the remote write landed but the ACK was lost), commit
   without writing again, so retries converge to exactly one remote document;
6. ``upsert``/``retract`` -> ``verify`` -> receipt (``COMMITTED``) or backoff
   (``FAILED_RETRYABLE``). A RETRACT sends only the delivery key. The route checks all
   outbound document content. ``last_error`` only ever stores scrubbed diagnostics.

With ``[[sink.routes]]`` configured, ``RETRACT`` rows still addressed to the legacy
default ``[sink]`` (``route_id IS NULL``, e.g. retracting an artifact that was once
delivered unrouted) are drained through that sink as retract-only work, so a tombstone
always reaches every destination that ever held the document (when the ``[sink]`` still
names the store it went to).

Per delivery key ``(sink_id, artifact_id, route_id)`` a ``RETRACT`` never overtakes an
earlier ``UPSERT`` still live ``IN_FLIGHT`` in another worker or process (checked
and claimed in one transaction), and a ``PRIVATE`` upsert without a configured
``private_backend`` is blocked unless the destination is the eligible local SQLite
sink (:mod:`aitopsy.sinks.private_delivery`). Remote ops live in
:mod:`aitopsy.sinks.sync_remote`.

Claim-time proof. The suppression index and the same-chat repeat proofs that reviews use
form one *view* of the board and the projection (:class:`_View`), read only after both
stores were stamped: ``PRAGMA data_version`` of each (it moves whenever *another*
connection commits, never for this connection's own claims, receipts and failures), the
identity of the board file and the identity check of the projection reader
(:func:`aitopsy.board.readonly.is_current`). The claim's ``BEGIN IMMEDIATE`` excludes
every other writer until the claim commits; inside it, unchanged stamps prove that each
read of the review -- index, proofs, citations, tombstones, pins -- saw the state the claim
commits against. A changed stamp (a withdrawal or any other commit from another connection
or process, a projection file changed, replaced, removed or unsealed) claims nothing: the
view is read anew, with a fresh projection connection, and the same item is judged again,
so a withdrawal recorded meanwhile holds it (``blocked``); a hold judged on a view that
went stale is judged again the same way (it claims nothing). After :data:`VIEW_ATTEMPTS`
views that each went stale before their claim, the item is refused unclaimed (``blocked``,
``board_busy`` with reason ``store_changed``) and stays queued for the next sync. An
unchanged store costs two ``PRAGMA`` reads and two ``stat`` calls per claim; one unrelated
commit costs one fresh view, which the rest of the sync shares. Retractions and superseded
writes send no content and are never held by this proof.

The boundary is the committed claim. A later withdrawal cannot stop that delivery.
An explicit ``aitopsy suppress`` can queue a retraction behind the write, including
for an overlapping citation or a proven repeat. A new evidence block alone can
hide a document from readers while a copy remains at its destination.
The projection shares no lock
with the board, so a projection-only commit landing between the claim-time check and the
claim's commit is not seen (a withdrawal is a board write, which the writer lock
excludes). A stale read snapshot of this connection cannot claim at all: SQLite refuses
the write, which surfaces as ``board_busy``. Withdrawals written through the sync's own
board connection while it runs are outside the protocol (``data_version`` does not move
for a connection's own commits).

Ordered replacements: the withdrawal of a superseded copy waits (``awaiting_replacement``)
until its replacement committed at the same destination; withdrawals that were waiting
get a second pass once the replacement landed in the same sync, so one sync leaves one
latest document. ``run_id`` scopes a sync to :func:`aitopsy.board.outbox.run_scope`: the
run's own deliveries and the earlier copies its replacements or privacy changes withdraw.
Either affected run can retry a privacy withdrawal until the destination confirms it.

A sync reports ``ok = false`` while any eligible item of its scope failed, is blocked, is
still waiting for its replacement, has no configured route (``unrouted``) or belongs to
another destination (``owner_mismatch``); work of other runs never fails a scoped sync.
Items whose envelope predates destination binding are processed with the earlier
matching and counted as ``owner_unverified``.

Each route's sink drains inside one optional ``batch_save()`` context (sinks that
coalesce local index writes), for serial and parallel drains alike, never nested. A flush
error raised when the batch closes propagates, so it can never read as a successful sync;
every claim is still committed or failed one by one. Sinks this module builds itself (the
configured routes when ``sinks`` is not given, and the legacy retract route) are closed on
return or error; sinks a caller passes in stay open.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import os
import sqlite3
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board import outbox
from aitopsy.board.connection import epoch_now
from aitopsy.board.objects import ObjectStore
from aitopsy.board.readonly import is_current
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.config import AitopsyConfig, configured_sink_id
from aitopsy.domain.backend import KnowledgeSink
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, BoardBusyError, LeaseError, PolicyBlockedError
from aitopsy.evidence.grounding import review_artifact
from aitopsy.evidence.projection_history import projection_reader
from aitopsy.evidence.withdrawn_repeats import Repeats, proofs
from aitopsy.paths import AppPaths
from aitopsy.sinks.envelope import ENVELOPE_KEYS, envelope_label, load_document, load_envelope
from aitopsy.sinks.ownership import Owners, refusal, route_owner, route_sink_ids
from aitopsy.sinks.registry import build_sink, delivery_key_for
from aitopsy.sinks.routing import SinkRoute, check_route, resolve_routes, route_from_sink
from aitopsy.sinks.sync_remote import (
    AWAITING_REPLACEMENT,
    ORDERED_BEHIND,
    STORE_CHANGED,
    _commit_remote,
    _error,
    _fail,
    _remote_op,
    claim_ordered_reason,
    hydrate_from_receipts,
    private_gate,
    scrub,
)

OUTCOMES = ("committed", "retracted", "reconciled", "superseded", "failed", "blocked", "skipped")
STALE_CLAIM_S = 600.0
VIEW_ATTEMPTS = 4  # views one delivery is judged on before an unsettled store refuses it
OWNER_MISMATCH = "owner_mismatch"
UNROUTED = "unrouted"
REMEDY = ("restore the [sink] or [[sink.routes]] destination these items were queued for "
          "(same route_id, sink_id and store), then run `aitopsy sync --retry`")


def as_route(sink: KnowledgeSink | SinkRoute, config: AitopsyConfig) -> SinkRoute:
    return sink if isinstance(sink, SinkRoute) else route_from_sink(sink, config.privacy)


def gate(sink: KnowledgeSink, document: dict[str, Any], config: AitopsyConfig) -> PrivacyLane:
    """Destination lane for ``document`` on ``sink`` or raise ``PolicyBlockedError``."""
    return check_route(as_route(sink, config), document, scan=True)[0]


@dataclass(slots=True)
class _Ownership:
    """What one route answers to, plus the payload-owner reader of this pass."""

    ids: frozenset[str]
    owner: str | None
    owners: Owners
    memo: dict[str, str] = field(default_factory=dict)
    unverified: int = 0

    @classmethod
    def of(cls, route: SinkRoute, config: AitopsyConfig, paths: AppPaths,
           owners: Owners, memo: dict[str, str] | None = None) -> _Ownership:
        return cls(route_sink_ids(route, config), route_owner(route, config, paths), owners,
                   {} if memo is None else memo)

    def same_owner(self, first: str, second: str) -> bool:
        return Owners.compatible(self.owners(first), self.owners(second))


def _version(conn: sqlite3.Connection) -> int:
    """``PRAGMA data_version``: moves whenever *another* connection commits to the file."""
    return int(conn.execute("PRAGMA data_version").fetchone()[0])


def _file_of(conn: sqlite3.Connection) -> str | None:
    """The main database file ``conn`` opened (``None``: an in-memory board)."""
    for row in conn.execute("PRAGMA database_list").fetchall():
        if row[1] == "main":
            return str(row[2] or "") or None
    return None


def _identity(path: str) -> tuple[int, int]:
    found = os.stat(path)
    return found.st_dev, found.st_ino


class _View:
    """One state of the board and the projection that delivery reviews judge.

    ``index`` and ``repeats`` (the per-conversation proofs of :func:`proofs`) are read
    after :meth:`read` stamped both stores, so :meth:`current`, asked inside a claim's
    writer transaction, proves they and every other read since still describe the state
    the claim commits against (module docstring, *claim-time proof*). :meth:`read` again
    replaces the whole view, with a fresh projection connection. A view belongs to one
    sync or one :func:`deliver_one` call and is dropped with it; nothing is kept across.
    """

    __slots__ = ("_board", "_board_id", "_stack", "_stamps", "conn", "index", "path",
                 "proj", "repeats", "views")

    def __init__(self, conn: sqlite3.Connection, path: Path) -> None:
        self.conn, self.path = conn, path
        self.proj: sqlite3.Connection | None = None
        self.index = SuppressionIndex()
        self.repeats: Callable[[str], Repeats] | None = None
        self.views = 0
        self._stamps: tuple[int, int | None] | None = None
        self._stack = contextlib.ExitStack()
        # The board file is the one this connection opened: identified once, never re-read
        # from the path, so a board replaced under the connection is never vouched for.
        self._board = _file_of(conn)
        try:
            self._board_id = _identity(self._board) if self._board else None
        except OSError:
            self._board_id = None if self._board is None else (-1, -1)

    def read(self, proj: sqlite3.Connection | None = None,
             index: SuppressionIndex | None = None,
             repeats: Callable[[str], Repeats] | None = None) -> None:
        """Read both stores anew; ``proj``/``index``/``repeats`` given are a caller's.

        A caller's projection connection, index or proofs carry no stamp of their own:
        the first claim judged with them is refused, and the item is judged again on a
        view this one reads itself.
        """
        self._stack.close()
        self._stack = contextlib.ExitStack()
        self.proj, self._stamps = None, None  # a read that fails leaves a view never current
        own = proj is None and index is None and repeats is None
        if proj is None:
            proj = self._stack.enter_context(projection_reader(self.path))
        board = _version(self.conn)  # stamped before anything the view vouches for is read
        seen = _version(proj) if proj is not None else None
        self.proj = proj
        self.index = SuppressionIndex.load(self.conn) if index is None else index
        self.repeats = repeats if repeats is not None else proofs(
            self.conn, proj, self.index.ranges, self.index.span_refs)
        self._stamps = (board, seen) if own else None
        self.views += 1

    def current(self) -> bool:
        """Whether nothing changed either store since :meth:`read` stamped them.

        Ask it inside the claim's writer transaction: no other connection can commit to the
        board between the answer and the claim. An unreadable stamp is a change.
        """
        if self._stamps is None:
            return False
        board, seen = self._stamps
        try:
            if _version(self.conn) != board:
                return False
            if self._board is not None and _identity(self._board) != self._board_id:
                return False
            if self.proj is not None:
                return is_current(self.proj) and _version(self.proj) == seen
        except (sqlite3.Error, OSError):
            return False
        return True

    def close(self) -> None:
        self._stack.close()


@contextlib.contextmanager
def _viewed(conn: sqlite3.Connection, path: Path, *, proj: sqlite3.Connection | None = None,
            index: SuppressionIndex | None = None,
            repeats: Callable[[str], Repeats] | None = None) -> Iterator[_View]:
    view = _View(conn, path)
    with contextlib.closing(view):
        view.read(proj, index, repeats)
        yield view


def _unsettled() -> BoardBusyError:
    return BoardBusyError(
        "the board or its projection kept changing while this delivery was checked; "
        "nothing was claimed or sent: run `aitopsy sync` again",
        details={"reason": STORE_CHANGED, "views": VIEW_ATTEMPTS})


def _superseded_by(conn: sqlite3.Connection, item: outbox.OutboxItem,
                   ownership: _Ownership | None = None) -> int | None:
    """A newer, not cancelled row of the same delivery key and destination, if any."""
    for oid, payload in conn.execute(
        "SELECT outbox_id, payload_hash FROM sink_outbox WHERE sink_id = ? AND artifact_id = ? "
        "AND route_id IS ? AND outbox_id > ? AND state <> 'RETRACTED' "
        "ORDER BY outbox_id DESC",
        (item.sink_id, item.artifact_id, item.route_id, item.outbox_id),
    ):
        if ownership is None or ownership.same_owner(item.payload_hash, str(payload)):
            return int(oid)
    return None


def _prepare_delivery(
    conn: sqlite3.Connection, paths: AppPaths, route: SinkRoute,
    outbox_id: int, now: float, force: bool, config: AitopsyConfig | None,
    view: _View, ownership: _Ownership | None = None,
) -> tuple[dict[str, Any], tuple[outbox.OutboxItem, str, dict[str, Any], bool] | None]:
    """Judge one item on ``view`` and claim it, or say why it is not sent now.

    A write that sends content is claimed only while ``view`` is current; otherwise the
    view is read again and the same item judged on it, at most :data:`VIEW_ATTEMPTS`
    times, before it is refused unclaimed.
    """
    item = outbox.get(conn, outbox_id)
    key = delivery_key_for(route.sink_id, item.artifact_id, item.route_id)
    base = {
        "outbox_id": item.outbox_id, "sink_id": route.sink_id, "route_id": item.route_id,
        "artifact_id": item.artifact_id, "op": item.op.value, "delivery_key": key,
    }
    if item.route_id != route.route_id:
        return {**base, "outcome": "skipped", "reason": "route_mismatch"}, None
    if ownership is None and config is not None:
        owners = Owners(ObjectStore(conn, paths.objects_dir))
        ownership = _Ownership.of(route, config, paths, owners)
    if ownership is not None:
        why = refusal(item.sink_id, item.payload_hash, ids=ownership.ids,
                      owner=ownership.owner, owners=ownership.owners)
        if why is not None:  # never act -- not even locally -- for another destination
            return {**base, "outcome": "skipped", "reason": OWNER_MISMATCH, "detail": why}, None
    upsert = item.op is outbox.OutboxOp.UPSERT
    for attempt in range(1, VIEW_ATTEMPTS + 1):
        newer = _superseded_by(conn, item, ownership) if upsert else None
        send = upsert and newer is None
        # A retract or superseded write must not send (or need to deserialize) the
        # envelope. A stricter current lane cannot strand yesterday's remote copy.
        env: dict[str, Any] = {}
        try:
            if send:
                env = load_envelope(conn, paths, item)
                check_route(route, env, scan=True)
                review_artifact(conn, view.proj, item.artifact_id,
                                str(env.get("title") or ""), str(env.get("body") or ""),
                                envelope_label(env).lane, config=config, envelope=env,
                                suppressed=view.index, repeats=view.repeats)
                blocked = private_gate(config, paths, item, env) if config else None
                if blocked is not None:
                    raise blocked
        except PolicyBlockedError as exc:
            # A hold judged on a view that went stale (say, a withdrawal removed again) is
            # judged once more on the stores' state; holding claims nothing either way.
            if attempt == VIEW_ATTEMPTS or view.current():
                return {**base, "outcome": "blocked", "error": _error(exc)}, None
            view.read()
            continue
        except AitopsyError as exc:
            return {**base, "outcome": "skipped", "error": _error(exc)}, None
        claimed, blocker, why_wait = claim_ordered_reason(
            conn, item, now=now, force=force,
            memo=ownership.memo if ownership is not None else None,
            owner_of=ownership.owners if ownership is not None else None,
            current=view.current if send else None)
        if why_wait != STORE_CHANGED:
            break
        view.read()  # another connection committed since the review: judge it again
    else:
        return {**base, "outcome": "blocked", "error": _error(_unsettled())}, None
    if blocker is not None:
        return {**base, "outcome": "skipped", "reason": why_wait or ORDERED_BEHIND,
                "blocked_by": blocker}, None
    if claimed is None:
        return {**base, "outcome": "skipped", "reason": "not claimable"}, None
    if ownership is not None and ownership.owners(item.payload_hash) is None:
        ownership.unverified += 1
    hydrate_from_receipts(conn, route.sink, claimed, key,
                          same_owner=ownership.same_owner if ownership is not None else None)
    if newer is not None:
        try:
            outbox.mark_committed(
                conn, claimed.outbox_id, detail={"delivery_key": key, "superseded_by": newer},
                claim_token=claimed.claim_token,
            )
            return {**base, "outcome": "superseded", "superseded_by": newer}, None
        except LeaseError as exc:
            err = {"outcome": "skipped", "reason": "stale_claim", "error": _error(exc)}
            return err | base, None
    return base, (claimed, key, env, upsert)


def deliver_one(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
    sink: KnowledgeSink | SinkRoute, outbox_id: int, *,
    now: float | None = None, force: bool = False, proj: sqlite3.Connection | None = None,
    suppressed: SuppressionIndex | None = None, ownership: _Ownership | None = None,
    repeats: Callable[[str], Repeats] | None = None,
) -> dict[str, Any]:
    """Deliver one outbox item through the checks a sync applies.

    The item is claimed against a view of both stores that this call reads (module
    docstring, *claim-time proof*). A caller's ``proj``, ``suppressed`` or ``repeats``
    (``repeats`` only with ``proj``) judge it first but carry no proven version, so the
    item is judged again on this call's own view before it can be claimed.
    """
    now = epoch_now() if now is None else now
    route = as_route(sink, config)
    with _viewed(conn, paths.state_dir / "projection.sqlite", proj=proj, index=suppressed,
                 repeats=repeats if proj is not None else None) as view:
        base, work = _prepare_delivery(conn, paths, route, outbox_id, now, force, config,
                                       view, ownership)
    return base if work is None else _send(conn, route, base, work, now, ownership)


def _send(conn: sqlite3.Connection, route: SinkRoute, base: dict[str, Any],
          work: tuple[outbox.OutboxItem, str, dict[str, Any], bool], now: float,
          ownership: _Ownership | None) -> dict[str, Any]:
    """The remote operation of a claimed item, then its fenced commit or failure."""
    claimed, key, env, upsert = work
    return _commit_remote(conn, base, claimed, key, env, _remote_op(route, key, env, upsert), now,
                          same_owner=ownership.same_owner if ownership is not None else None)


_WorkItem = tuple[int, dict[str, Any], outbox.OutboxItem, str, dict[str, Any], bool]


def _artifact_ids(conn: sqlite3.Connection, ready: list[int]) -> dict[int, str]:
    by_oid: dict[int, str] = {}
    for start in range(0, len(ready), 900):
        chunk = ready[start : start + 900]
        marks = ",".join("?" for _ in chunk)
        sql = f"SELECT outbox_id, artifact_id FROM sink_outbox WHERE outbox_id IN ({marks})"
        for oid, aid in conn.execute(sql, chunk):
            by_oid[int(oid)] = str(aid)
    return by_oid


@contextlib.contextmanager
def _batch(sink: Any, active: set[int]) -> Iterator[None]:
    """The sink's optional ``batch_save()`` once per sink object (nested uses are skipped)."""
    start = getattr(sink, "batch_save", None)
    if id(sink) in active or not callable(start):
        yield
        return
    active.add(id(sink))
    try:
        with start():
            yield
    finally:
        active.discard(id(sink))


def _drain_route_parallel(
    conn: sqlite3.Connection, paths: AppPaths, route: SinkRoute, ready: list[int],
    *, now: float, force: bool, workers: int, config: AitopsyConfig | None, view: _View,
    ownership: _Ownership | None = None, active: set[int] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any] | None] = [None] * len(ready)
    by_oid = _artifact_ids(conn, ready)
    by_key: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    for idx, oid in enumerate(ready):
        aid = by_oid.get(oid) or outbox.get(conn, oid).artifact_id
        key = delivery_key_for(route.sink_id, aid, route.route_id)
        by_key[key].append((idx, oid))
    available = deque(by_key)
    pending: dict[concurrent.futures.Future, _WorkItem] = {}
    unsettled: dict[int, outbox.OutboxItem] = {}
    same = ownership.same_owner if ownership is not None else None
    # Only the owning thread touches SQLite. A remote operation holds its
    # delivery key until commit, while unrelated keys can fill every free slot.
    with (_batch(route.sink, set() if active is None else active),
          concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool):
        try:
            while available or pending:
                while available and len(pending) < workers:
                    key = available.popleft()
                    queue = by_key[key]
                    while queue:
                        idx, oid = queue.popleft()
                        base, work = _prepare_delivery(
                            conn, paths, route, oid, now, force, config, view, ownership)
                        if work is None:
                            results[idx] = base
                            continue
                        claimed, key, env, upsert = work
                        unsettled[claimed.outbox_id] = claimed
                        future = pool.submit(_remote_op, route, key, env, upsert)
                        pending[future] = (idx, base, *work)
                        break
                if not pending:
                    break
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    idx, base, claimed, key, env, _ = pending.pop(future)
                    results[idx] = _commit_remote(
                        conn, base, claimed, key, env, future.result(), now, same_owner=same)
                    unsettled.pop(claimed.outbox_id)
                    if by_key[key]:
                        available.append(key)
        except BaseException as exc:
            for future in pending:
                future.cancel()
            for item in unsettled.values():
                with contextlib.suppress(Exception):
                    _fail(conn, item.outbox_id, f"aborted: {type(exc).__name__}",
                          now, item.claim_token)
            raise
    return [r for r in results if r is not None]


def _ready_rows(conn: sqlite3.Connection, now: float, retry: bool,
                owned: set[int] | None) -> list[sqlite3.Row]:
    """Every eligible item (all routes) in outbox order, restricted to ``owned`` if given."""
    rows = conn.execute(
        "SELECT outbox_id, sink_id, route_id, op, payload_hash FROM sink_outbox "
        "WHERE state = 'PENDING' OR (state = 'FAILED_RETRYABLE' AND (next_attempt_at <= ? "
        "OR ?)) ORDER BY outbox_id",
        (now, 1 if retry else 0),
    ).fetchall()
    return rows if owned is None else [r for r in rows if int(r[0]) in owned]


def _assign(
    rows: Sequence[sqlite3.Row], plan: Sequence[tuple[SinkRoute, bool, _Ownership]],
) -> tuple[list[list[int]], list[dict[str, Any]], list[sqlite3.Row]]:
    """``(work per plan entry, refused items, unrouted rows)`` for the eligible rows.

    A row goes to the route with its ``route_id`` (``None``: a default ``[sink]``, or the
    retract-only legacy route for a ``RETRACT``) whose sink ids include the row's sink id.
    The destination fingerprint is checked again just before any action.
    """
    work: list[list[int]] = [[] for _ in plan]
    refused: list[dict[str, Any]] = []
    unrouted: list[sqlite3.Row] = []
    for row in rows:
        oid, sink_id, route_id, op = int(row[0]), str(row[1]), row[2], str(row[3])
        entries = [(i, entry) for i, entry in enumerate(plan) if entry[0].route_id == route_id
                   and (not entry[1] or op == outbox.OutboxOp.RETRACT.value)]
        if not entries:
            unrouted.append(row)
            continue
        match = next((i for i, entry in entries if sink_id in entry[2].ids), None)
        if match is None:
            route = entries[0][1][0]
            refused.append({
                "outbox_id": oid, "sink_id": sink_id, "route_id": route_id,
                "op": op, "configured_sink_id": route.sink_id, "outcome": "skipped",
                "reason": OWNER_MISMATCH, "detail": "sink_changed",
            })
            continue
        work[match].append(oid)
    return work, refused, unrouted


def sync_outbox(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    sinks: Sequence[KnowledgeSink | SinkRoute] | None = None, run_id: str | None = None,
    retry_failed: bool = False, stale_after_s: float = STALE_CLAIM_S,
) -> dict[str, Any]:
    """Deliver ready outbox items per route; ``retry_failed`` recovers stale IN_FLIGHT claims."""
    with contextlib.ExitStack() as built:
        if sinks is None:
            routes = resolve_routes(config, paths)
            for route in routes:
                _close_later(built, route.sink)
        else:
            routes = [as_route(s, config) for s in sinks]
        return _sync(conn, paths, config, routes, built, run_id=run_id,
                     retry_failed=retry_failed, stale_after_s=stale_after_s)


def _close_later(stack: contextlib.ExitStack, sink: Any) -> None:
    close = getattr(sink, "close", None)
    if callable(close):
        stack.callback(close)


def _sync(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
    routes: Sequence[SinkRoute], built: contextlib.ExitStack, *, run_id: str | None,
    retry_failed: bool, stale_after_s: float,
) -> dict[str, Any]:
    now = epoch_now()
    rec = (
        outbox.recover_in_flight(conn, now=now, stale_before=now - stale_after_s)
        if retry_failed
        else 0
    )
    summary: dict[str, Any] = {
        "run_id": run_id, "retry_failed": retry_failed, "recovered_in_flight": rec,
        "sinks": [r.sink_id for r in routes], "routes": [r.route_id for r in routes],
        **{name: 0 for name in OUTCOMES}, UNROUTED: 0, OWNER_MISMATCH: 0, "items": [],
    }
    workers = max(1, min(16, int(config.inference.standard_slots)))
    legacy = _legacy_retract_route(conn, paths, config, routes)
    plan_routes = [(route, False) for route in routes]
    if legacy is not None:
        _close_later(built, legacy.sink)
        plan_routes.append((legacy, True))
        summary["legacy_retract_route"] = legacy.sink_id
    owners = Owners(ObjectStore(conn, paths.objects_dir))
    memo: dict[str, str] = {}
    plan = [(route, retract_only, _Ownership.of(route, config, paths, owners, memo))
            for route, retract_only in plan_routes]
    owned = outbox.run_scope(conn, run_id, memo=memo) if run_id is not None else None
    work, refused, unrouted = _assign(_ready_rows(conn, now, retry_failed, owned), plan)
    path = paths.state_dir / "projection.sqlite"
    active: set[int] = set()
    # One view for the whole sync: the suppression index and the same-chat repeat proofs
    # (each conversation proven once per view), read outside any transaction before a
    # claim, proven current inside every claim, read again only after another connection
    # committed, and dropped when the sync returns.
    with _viewed(conn, path) as view:
        for (route, _, ownership), ready in zip(plan, work, strict=True):
            if not ready:
                continue
            with _batch(route.sink, active):
                items = _drain(conn, paths, config, route, ready, now=now, force=retry_failed,
                               workers=workers, view=view, ownership=ownership, active=active)
                waiting = [r["outbox_id"] for r in items
                           if r.get("reason") == AWAITING_REPLACEMENT]
                if waiting:  # replacements that landed in this pass release their withdrawals
                    again = {r["outbox_id"]: r for r in _drain(
                        conn, paths, config, route, waiting, now=now, force=retry_failed,
                        workers=1, view=view, ownership=ownership, active=active)}
                    items = [again.get(r["outbox_id"], r) for r in items]
            for result in items:
                summary[result["outcome"]] += 1
                summary["items"].append(result)
    for result in refused:
        summary["skipped"] += 1
        summary["items"].append(result)
    summary["awaiting_replacement"] = sum(
        1 for r in summary["items"] if r.get("reason") == AWAITING_REPLACEMENT)
    summary[OWNER_MISMATCH] = sum(
        1 for r in summary["items"] if r.get("reason") == OWNER_MISMATCH)
    summary[UNROUTED] = len(unrouted)
    if unrouted:
        summary["unrouted_routes"] = sorted({str(r[2]) if r[2] is not None else "[sink]"
                                             for r in unrouted})
    summary["owner_unverified"] = sum(entry[2].unverified for entry in plan)
    summary["ok"] = (summary["failed"] == 0 and summary["blocked"] == 0
                     and summary["awaiting_replacement"] == 0
                     and summary[UNROUTED] == 0 and summary[OWNER_MISMATCH] == 0)
    if summary[UNROUTED] or summary[OWNER_MISMATCH]:
        summary["remedy"] = REMEDY
    return summary


def _drain(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, route: SinkRoute,
    ready: list[int], *, now: float, force: bool, workers: int, view: _View,
    ownership: _Ownership | None = None, active: set[int] | None = None,
) -> list[dict[str, Any]]:
    active = set() if active is None else active
    if workers > 1 and len(ready) > 1 and getattr(route.sink, "thread_safe_http", False):
        return _drain_route_parallel(
            conn, paths, route, ready, now=now, force=force, workers=workers,
            config=config, view=view, ownership=ownership, active=active,
        )
    results: list[dict[str, Any]] = []
    with _batch(route.sink, active):
        for oid in ready:
            base, work = _prepare_delivery(conn, paths, route, oid, now, force, config, view,
                                           ownership)
            results.append(base if work is None else _send(conn, route, base, work, now,
                                                           ownership))
    return results


def _legacy_retract_route(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
    routes: Sequence[SinkRoute],
) -> SinkRoute | None:
    """The default ``[sink]`` as a retract-only route when routes shadow it.

    The caller owns (and closes) the sink built here.
    """
    if not config.sink_routes or any(r.route_id is None for r in routes):
        return None
    pending = conn.execute(
        "SELECT 1 FROM sink_outbox WHERE sink_id IN (?,?) AND route_id IS NULL AND op = 'RETRACT' "
        "AND state IN ('PENDING', 'FAILED_RETRYABLE') LIMIT 1",
        (config.sink.kind, configured_sink_id(config.sink))
    ).fetchone()
    if pending is None:
        return None
    try:
        sink = build_sink(config.sink, paths, config)
    except AitopsyError:
        return None
    try:
        return route_from_sink(sink, config.privacy)
    except AitopsyError:
        close = getattr(sink, "close", None)
        if callable(close):
            close()
        return None


__all__ = [
    "ENVELOPE_KEYS", "OUTCOMES", "OWNER_MISMATCH", "STALE_CLAIM_S", "UNROUTED", "VIEW_ATTEMPTS",
    "as_route", "deliver_one", "envelope_label", "gate", "load_document", "load_envelope",
    "scrub", "sync_outbox",
]
