"""What the board proves about the delivery of documents that pass today's support check.

``documents_deliverable`` (``review-loss``) counts documents whose wording passes the
current support and grounding review. It does not say that a copy was queued, delivered or
can be found. :class:`DeliveryLedger` partitions exactly those documents, once each, into
``delivery_*`` codes from the board alone. It reads the artifact's current version, the
**latest** outbox operation of each destination ``(sink, route)`` and that row's receipts,
never an older ``UPSERT``, and it never contacts a sink: a receipt is board proof of a
committed write, not proof that the document is still present or searchable remotely.

* ``receipted`` -- some destination's latest operation is a ``COMMITTED`` ``UPSERT`` whose
  immutable envelope is the artifact's current version and body, bound to the destination
  that route names today (when the binding is recorded), with a ``COMMITTED`` receipt that
  refers to that version (not an asynchronous acceptance and not a no-write
  ``superseded`` commit);
* ``queued`` -- otherwise, an outstanding (pending, in flight or retryable) ``UPSERT`` of
  the current version to a route that is still configured: ``aitopsy sync`` would send it;
* ``unconfirmed`` -- otherwise, a latest ``UPSERT`` that is committed without that proof
  (no committed receipt for the version, another version or body, an unreadable envelope,
  or bound to a store its route no longer names), or an outstanding one of another
  version or with an unreadable envelope;
* ``held`` -- otherwise, the run's compile recorded ``HELD`` for the document's own
  decision (matched by run, decision and project: a guard, no route, no private
  destination or project), or, for a document with no outbox row at all, a placement hold
  proven by the current configuration: a ``private`` document without a project
  compartment, or a memory map no route or private destination accepts;
* ``unrouted`` -- everything else: nothing queued, only withdrawn or retired destinations
  (a ``RETRACT`` or cancelled write is a destination's latest operation), or an
  outstanding write to a route that no longer exists or now names another store.

A current receipt wins over another destination's pending write, and missing proof is
never counted as delivered. Each document costs one indexed receipt lookup per committed
destination and at most one envelope read per destination; the latest operations of the
whole run are read in one query.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from aitopsy.board.liveness_store import has_object
from aitopsy.board.objects import ObjectStore
from aitopsy.board.outbox import decision_artifact_id
from aitopsy.config import AitopsyConfig, configured_sink_id
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import is_unknown_compartment, lane_of

CODES = ("receipted", "queued", "unconfirmed", "held", "unrouted")
_OUTSTANDING = frozenset({"PENDING", "IN_FLIGHT", "FAILED_RETRYABLE"})


class DeliveryLedger:
    """Delivery codes of one run's documents (read-only; built once per review)."""

    def __init__(self, conn: sqlite3.Connection, store: ObjectStore, config: AitopsyConfig,
                 paths: AppPaths | None, run_id: str) -> None:
        self.conn, self.store, self.config, self.paths = conn, store, config, paths
        self._latest: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in conn.execute(
            "SELECT o.artifact_id, o.outbox_id, o.sink_id, o.route_id, o.op, o.state, "
            "o.payload_hash FROM sink_outbox o JOIN (SELECT MAX(x.outbox_id) AS oid "
            "FROM sink_outbox x JOIN artifacts a ON a.artifact_id = x.artifact_id "
            "WHERE a.run_id = ? GROUP BY x.artifact_id, x.sink_id, x.route_id) m "
            "ON m.oid = o.outbox_id ORDER BY o.artifact_id, o.outbox_id", (run_id,),
        ):
            self._latest[str(row["artifact_id"])].append(row)
        self._held: set[tuple[str, str]] = set()
        if has_object(conn, "decision_outcomes"):
            for project, decision, aid in conn.execute(
                "SELECT project_key, decision_id, artifact_id FROM decision_outcomes "
                "WHERE run_id = ? AND outcome = 'HELD' AND artifact_id IS NOT NULL", (run_id,),
            ):
                if decision_artifact_id(str(project), str(decision)) == str(aid):
                    self._held.add((str(aid), str(project)))
        self._envelopes: dict[str, Any] = {}
        self._owners: dict[str | None, Any] = {}

    # -- classification ----------------------------------------------------------------
    def classify(self, art: Mapping[str, Any]) -> str:
        """One of :data:`CODES` for an artifact that passed today's support review."""
        aid = str(art["artifact_id"])
        rows = self._latest.get(aid, [])
        found: set[str] = set()
        for row in rows:
            if row["op"] != "UPSERT" or row["state"] == "RETRACTED":
                continue  # withdrawn here, or a cancelled write: a retired destination
            env = self._envelope(str(row["payload_hash"]))
            current = self._current(art, str(row["payload_hash"]), env)
            moved = self._moved(row["route_id"], env)
            if row["state"] == "COMMITTED":
                proven = current is True and not moved and self._receipted(row, art)
                found.add("receipted" if proven else "unconfirmed")
            elif row["state"] in _OUTSTANDING:
                if current is not True:
                    found.add("unconfirmed")
                elif not moved and self._route_live(str(row["sink_id"]), row["route_id"]):
                    found.add("queued")
        for code in ("receipted", "queued", "unconfirmed"):
            if code in found:
                return code
        if (aid, str(art["project_key"] or "")) in self._held:
            return "held"
        if not rows and self._placement_held(art):
            return "held"
        return "unrouted"

    # -- proofs ------------------------------------------------------------------------
    def _envelope(self, payload: str) -> Any:
        if payload not in self._envelopes:
            value: Any = None
            try:
                if self.store.has(payload):
                    value = self.store.get_json(payload)
            except (AitopsyError, OSError, UnicodeDecodeError, ValueError):
                value = None
            self._envelopes[payload] = value if isinstance(value, dict) else None
        return self._envelopes[payload]

    @staticmethod
    def _current(art: Mapping[str, Any], payload: str, env: Any) -> bool | None:
        """The payload is this artifact's current version (``None``: cannot tell)."""
        if payload == str(art["body_hash"]):
            return True  # a legacy row queued the current body itself
        if not isinstance(env, dict):
            return None
        if str(env.get("artifact_id") or "") != str(art["artifact_id"]):
            return False
        version, body = env.get("version"), env.get("body")
        if not isinstance(version, int) or isinstance(version, bool) or not isinstance(
                body, str):
            return None
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return version == int(art["version"]) and digest == str(art["body_hash"])

    def _moved(self, route_id: str | None, env: Any) -> bool:
        """The envelope is bound to another store than the one its route names today."""
        bound = env.get("owner_fp") if isinstance(env, dict) else None
        if not isinstance(bound, str) or not bound:
            return False  # predates destination binding: the earlier matching applies
        if route_id not in self._owners:
            from aitopsy.sinks.ownership import configured_owner

            try:
                self._owners[route_id] = configured_owner(self.config, self.paths, route_id)
            except (AitopsyError, OSError, RuntimeError, TypeError, ValueError):
                self._owners[route_id] = None
        owner = self._owners[route_id]
        return owner is not None and owner != bound

    def _receipted(self, row: sqlite3.Row, art: Mapping[str, Any]) -> bool:
        for status, raw in self.conn.execute(
            "SELECT status, receipt_json FROM sink_receipts WHERE outbox_id = ? "
            "ORDER BY receipt_id", (int(row["outbox_id"]),),
        ):
            if status != "COMMITTED":
                continue  # an asynchronous acceptance, a rejection or a withdrawal
            try:
                detail = json.loads(raw or "{}")
            except ValueError:
                continue
            if not isinstance(detail, dict) or detail.get("superseded_by") is not None:
                continue  # committed without a remote write
            version = detail.get("version")
            if version is None or version == int(art["version"]):
                return True
        return False

    def _route_live(self, sink_id: str, route_id: str | None) -> bool:
        """A still configured route answering to ``sink_id`` (what ``sync`` would use)."""
        if route_id is None:
            if self.config.sink_routes:
                return False  # with routes, nothing is delivered to the default [sink]
            sink = self.config.sink
            return sink_id in (sink.kind, configured_sink_id(sink))
        for cfg in self.config.sink_routes:
            if cfg.route_id == route_id:
                return sink_id in (cfg.kind, configured_sink_id(cfg))
        return False

    def _placement_held(self, art: Mapping[str, Any]) -> bool:
        """A document without any outbox row that today's placement rules provably hold."""
        from aitopsy.pipeline import delivery

        aid = str(art["artifact_id"])
        lane = lane_of(art["privacy_lane"])
        project = str(art["project_key"] or "")
        memory_map = str(art["kind"]) == "memory_map" or aid.startswith("ar_mm_")
        projectless = not project.strip() or is_unknown_compartment(project)
        if not (memory_map or (projectless and lane is PrivacyLane.PRIVATE)):
            return False
        doc = {"artifact_id": aid, "version": int(art["version"]), "kind": str(art["kind"]),
               "project_key": project or None, "lane": lane.value, "bucket": art["bucket"]}
        try:
            dest = delivery.resolve_destination(self.config, lane, art["bucket"], doc)
            if dest is None:
                return True  # routes exist and none accepts it
            return delivery.held_private(self.config, self.paths, lane, sink_id=dest[0],
                                         route_id=dest[1], document=doc)
        except (AitopsyError, KeyError, TypeError, ValueError):
            return False


__all__ = ["CODES", "DeliveryLedger"]
