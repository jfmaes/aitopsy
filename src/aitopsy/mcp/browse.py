"""Browse one project's current, verified chat knowledge without a query (CLI only).

``aitopsy search --browse`` lists exactly the chat answers :mod:`aitopsy.mcp.search` would
serve for the bound project and lane -- compiled knowledge whose local copy the board proves
is the current delivered version, at its honest tier, with its citations and
``citation_runs`` (:meth:`~aitopsy.mcp.knowledge.BoardCheck.verify`) -- optionally only of
one compiled ``kind`` and/or one recorded ``bucket``, both read from the verified artifact
itself (filters intersect; a note without a recorded bucket matches no bucket filter). Raw
chat, canonical documents, historical answers, edited or outdated copies, pending or
failed deliveries and bodies the support review no longer accepts are never listed (and
nothing at all without the evidence projection, which the review needs). The MCP tools do
not offer browsing. Nothing here writes.

**Order.** Most recently updated first (``artifacts.updated_at``), then by artifact id.

**Positions.** Knowing how many earlier notes would pass verification would mean verifying
them all again on every page. ``offset`` / ``next_offset`` therefore count *positions*:
one per note the board-side screen (:meth:`~aitopsy.mcp.knowledge.BoardCheck.admits`)
admits for this reader, in that order. A page screens the notes before its offset on the
board alone (no note file, knowledge-base row or body is opened), verifies notes from its
offset on until it holds ``limit`` results, and returns as ``next_offset`` the position of
the first admitted note it did not examine. A note that then fails verification (an edited,
outdated or unprovable copy, a body the support review rejects) is skipped, so a page may
hold fewer than ``limit`` results and positions may advance faster than results. Every
admitted note is examined exactly once across pages, so while the board, the stores and
the policy are unchanged, pages neither repeat nor skip an answer. A note the board
withholds from this reader -- lane (stored, today's bucket floors and overlapping claims,
delivery), scope, withdrawal, restriction, expiry, supersession or no current receipt --
never occupies a position, so positions disclose nothing about it. A page verifies at most
``limit +`` :data:`~aitopsy.mcp.knowledge.MAX_VERIFY` notes; when it stops early it reports
``truncated: ["verify"]`` and ``next_offset`` continues exactly there. There is no other
bound on depth.

**Counts.** :func:`browse_counts` verifies every admitted note and tallies the ones a page
would list by kind and bucket: no ids, titles, excerpts, references, project keys or counts
of anything withheld.

**Cost.** A page at position ``P`` screens ``P`` earlier admitted notes (indexed board reads,
claims cached per conversation) plus the notes it verifies; reaching the end of a project of
``N`` notes ``L`` at a time therefore screens about ``N * N / (2 * L)`` notes in total but
verifies each one once. Memory holds one page and the per-request caches search also keeps.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.mcp import knowledge
from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard
from aitopsy.mcp.knowledge import BoardCheck, Doc
from aitopsy.mcp.search import Hit, answer_hit, attach_originals, stores_of
from aitopsy.mcp.tools import ToolContext
from aitopsy.sinks.sqlite_kb import permitted_lanes

MAX_POSITION = 1_000_000_000  # an offset sanity bound, far beyond any board (not a cap)
_NEED = frozenset({"artifacts", "artifact_evidence", "sink_outbox", "sink_receipts"})


@dataclass(slots=True)
class Page:
    """One page of verified answers (internal hits) and its diagnostics."""

    hits: list[Hit] = field(default_factory=list)
    next_offset: int | None = None
    truncated: list[str] = field(default_factory=list)
    withheld: dict[str, int] = field(default_factory=dict)
    notes: dict[str, int] = field(default_factory=dict)
    unverifiable: bool = False  # no evidence projection: no answer can be proven


@dataclass(slots=True)
class Counts:
    """Verified notes by ``(kind, bucket)`` and the strictest lane among them."""

    groups: Counter[tuple[str, str | None]] = field(default_factory=Counter)
    lane: PrivacyLane | None = None

    @property
    def total(self) -> int:
        return sum(self.groups.values())


def candidates(check: BoardCheck, kind: str | None = None,
               bucket: str | None = None) -> Iterator[sqlite3.Row]:
    """Live, once-delivered artifacts of the bound project at a permitted stored lane.

    Streamed in browse order. Boards without project-scoped artifacts or delivery tables
    (older schemas) yield nothing: no scope or receipt can be proven there.
    """
    if not check.tables >= _NEED:
        return iter(())
    cols = {str(r[1]) for r in check.board.execute("PRAGMA table_info(artifacts)")}
    if not {"project_key", "bucket", "updated_at"} <= cols:
        return iter(())
    lanes = permitted_lanes(check.max_lane)
    where = [f"a.project_key = ? AND a.status IN ('VERIFIED', 'PUBLISHED') AND "
             f"a.privacy_lane IN ({','.join('?' for _ in lanes)})"]
    params: list[Any] = [check.project_key, *lanes]
    if kind is not None:
        where.append("a.kind = ?")
        params.append(kind)
    if bucket is not None:
        where.append("a.bucket = ?")
        params.append(bucket)
    return check.board.execute(
        "SELECT a.artifact_id, a.kind, a.privacy_lane, a.bucket FROM artifacts a WHERE "
        + " AND ".join(where) + " AND EXISTS (SELECT 1 FROM sink_outbox x WHERE "
        "x.artifact_id = a.artifact_id AND x.op = 'UPSERT' AND x.state = 'COMMITTED') "
        "ORDER BY a.updated_at DESC, a.artifact_id", params)


def admitted(check: BoardCheck, kind: str | None = None, bucket: str | None = None,
             local: set[str] | None = None) -> Iterator[tuple[int, sqlite3.Row]]:
    """``(position, row)`` of every note the board admits for this reader, in browse order.

    ``local`` (artifacts some configured local store holds, ``None`` when unknowable) only
    leaves out notes no local store could serve; the board decides everything else.
    """
    position = 0
    for row in candidates(check, kind, bucket):
        aid = str(row["artifact_id"])
        if local is not None and aid not in local:
            continue
        if check.admits(aid, row["privacy_lane"], row["bucket"]):
            yield position, row
            position += 1


def open_check(ctx: ToolContext) -> BoardCheck | None:
    """A fresh per-request check of the bound project (``None``: nothing can be served)."""
    board = ctx.board
    if board is None:
        return None  # without the board no withdrawal can be honored: serve nothing
    guard = EvidenceGuard.load(board, ctx.config, ctx.binding.project_key)
    guard.projection = ctx.projection  # proves withdrawn text for same-chat repeats
    if guard.project_blocked():
        return None
    ledger = DecisionLedger.load(board, ctx.binding.project_key, ctx.config)
    return BoardCheck(board, guard, ledger, ctx.binding.project_key, ctx.binding.max_lane,
                      ctx.paths, projection=ctx.projection, config=ctx.config,
                      stores=stores_of(ctx))


def _verified(check: BoardCheck, row: sqlite3.Row, kind: str | None,
              bucket: str | None) -> Hit | None:
    cand = check.verify(Doc("kb", str(row["artifact_id"]), str(row["kind"] or ""), "", "", 0,
                            0))
    if cand is None or cand.source != "kb":
        return None
    if (kind is not None and cand.kind != kind) or (bucket is not None
                                                    and cand.bucket != bucket):
        return None  # reclassified since it was listed: the filters always hold
    hit = answer_hit(cand)
    hit["bucket"] = cand.bucket
    return hit


def browse_page(ctx: ToolContext, *, kind: str | None = None, bucket: str | None = None,
                limit: int = 10, offset: int = 0) -> Page:
    """Up to ``limit`` verified answers from position ``offset`` on (see the module doc)."""
    page = Page(unverifiable=ctx.projection is None)
    check = None if page.unverifiable else open_check(ctx)
    if check is None:
        return page  # without the projection the support review rejects every answer
    try:
        budget = limit + knowledge.MAX_VERIFY
        attempts = 0
        for position, row in admitted(check, kind, bucket, check.local_ids()):
            if position < offset:
                continue
            if len(page.hits) >= limit or attempts >= budget:
                page.next_offset = position
                if len(page.hits) < limit:
                    page.truncated.append("verify")
                break
            attempts += 1
            hit = _verified(check, row, kind, bucket)
            if hit is not None:
                page.hits.append(hit)
        # evidence first (see aitopsy.mcp.search), with this request's guard and ledger
        attach_originals(ctx, check.guard, check.ledger, page.hits, "")
        page.withheld = dict(sorted(check.withheld.items()))
        page.notes = dict(sorted(check.notes.items()))
    finally:
        check.close()
    return page


def browse_counts(ctx: ToolContext, *, kind: str | None = None,
                  bucket: str | None = None) -> Counts:
    """Every note a page would list, tallied by ``(kind, bucket)`` (verifies them all)."""
    out = Counts()
    check = open_check(ctx) if ctx.projection is not None else None
    if check is None:
        return out
    try:
        for _position, row in admitted(check, kind, bucket, check.local_ids()):
            hit = _verified(check, row, kind, bucket)
            if hit is not None:
                out.groups[(str(hit["kind"]), hit["bucket"])] += 1
                lane: PrivacyLane = hit["lane"]
                out.lane = lane if out.lane is None else PrivacyLane.strictest(out.lane, lane)
    finally:
        check.close()
    return out


__all__ = ["MAX_POSITION", "Counts", "Page", "admitted", "browse_counts", "browse_page",
           "candidates", "open_check"]
