"""Withdrawals carried onto proven copies of the same evidence: forks, prefixes, duplicates.

A ChatGPT branch, a resumed native session or a re-snapshot holds the *very same* turns as
the conversation it copies, under another ``conv_id``. A withdrawal names one ``conv_id``,
so without this module every other copy keeps offering the withdrawn turn. This is the one
read-time policy that every reader (:class:`~aitopsy.board.suppressions.SuppressionIndex`)
and every worker (:func:`aitopsy.pipeline.withdrawal.for_conversation`) applies. Nothing is
written; no text is read.

**Same evidence.** Inside one compartment (``project_key``), turn ``t`` of two conversations
is the same physical turn when their first ``t + 1`` recorded turns are equal one by one:
the same author *role* (the user-side kinds -- typed, pasted, injected -- are one role, so a
reclassification never splits a copy), the exact full-text digest (``events.text_hash``) and
the same timestamp, or none on both. This is the prefix-chain proof of
:mod:`aitopsy.evidence.lineage_proof`, recomputed from the board's event digests. The
copied part ends at the first turn that differs: every branch keeps its own ending. The
same words at another time, after another history, at another position or in another
project are not the same turn and stay available. Similarity is never consulted.

**Two proofs.** (1) *Anchored prefix*, no link needed: a web export (a ``*_export``
adapter) records every branch of one conversation tree as its own chat, so a branch
imported later or normalized in another batch -- which records no link -- is covered as
soon as it is recorded. The equal prefix must reach the conversation's first timed turn
(its *anchor*): equal untimed turns cannot tell a copy from an unrelated chat that repeats
the same words, and an export's chats may all open with the same untimed hidden turn.
Native sessions are independent files, and two unrelated sessions may repeat the same
words (even with the same recorded times), so for them (2) is the only proof.
(2) *Recorded links*: ``metadata.lineage``
(``{of, shared_turns}``) and ``metadata.duplicate`` (``{of}``), the ingest-time proofs,
found both ways (a copy's own metadata, and ``edges`` pointing at a conversation). The
claimed turns the digests still prove equal are carried, timed or not. Where a stale link
claims turns the digests no longer prove, that unproven part of the claim is withheld on the
other side whenever a withdrawal touches it there (the copy may now hold the withdrawn turn
at another position). An adapter alias (:mod:`aitopsy.evidence.alias_proof`, proven on
visible prose) pairs prose turns in order; an unprovable pair withholds the claimed part.
A link across compartments is never followed.

**What is carried.** Exactly what the board withdraws: ``evidence_suppressions`` ranges and
whole blocks, and the SpanRefs of suppressed decisions and of suppressed artifacts' verified
evidence -- memory-map rollups excluded, as in ``SuppressionIndex``. A carried block keeps
the original reason and ``suppressed_at``, so a lease rendered before the withdrawal is
still found stale. A whole block becomes the copied part, never the whole copy. A cited
SpanRef that lies wholly in the copied part becomes the same SpanRef on the copy (readers
block exact citations, workers whole turns); any other carried block is a turn range.
Transitive copies (parent -> child -> sibling, nested branches) follow: equal prefixes
chain, and blocks met through a stale or alias link are carried on from there.

**Cost.** A question about one conversation (a worker's lease, a submit, a reader's probe)
starts in that conversation's compartment and reads no other compartment's rows: none when
the conversation is held whole or its compartment holds no withdrawal (one indexed join from
the compartment's conversations, and no decision or artifact suppressed whose citations
could). Otherwise it collects the conversations a block could reach
it from -- its anchor class and recorded links, both ways, to any depth -- with one indexed
scan of the compartment per anchor position and one of its recorded links, reads only their
withdrawals (by ``conv_id``) and runs :func:`propagate` on them alone. The answer is the
whole compartment's, since no block reaches a conversation from outside that closure (it is
a superset of every step :func:`propagate` takes). Citations of suppressed decisions and
artifacts have no index from the conversations they cite: SQLite passes over the tombstones
and only those whose text can name a closure member are parsed (a closure of more than
:data:`CITED_SCOPE` conversations reads every citation once per view). A batch
(:meth:`CopyView.targets`) reads the board's withdrawals once -- a batch pin keeps them --
and settles one closure per compartment; readers' indexes (:meth:`CopyView.all`) propagate
whole compartments.

A view keeps what it read per board state: until its connection writes (``total_changes``)
or another connection commits (``PRAGMA data_version``), never inside a transaction, for at
most :data:`MAX_VIEWS` connections. Repeated questions in one state share its answers and
scans (a second anchor scan at one position indexes that position whole), so a bulk pass
never scans a compartment once per conversation. A view never holds its connection. Query
failures propagate: they are never taken for "no copy".
"""

from __future__ import annotations

import itertools
import json
import sqlite3
import threading
from collections import OrderedDict, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import UsageError

WHOLE = sup.WHOLE_CONVERSATION
MAX_VIEWS = 8  # connections whose view is kept (each until its board changes)
LINK_KINDS = ("fork", "prefix_of", "lineage")  # edges ingest records for proven copies
# The reasons :mod:`aitopsy.evidence.alias_proof` records (pinned by the unit tests): such a
# copy is proven on visible prose, so its turns pair in prose order, not by position.
ALIAS_REASONS = frozenset({
    "alias prose copy (unverified id)", "verified alias copy", "verified alias prefix"})
# Author kinds by transport role: a copy may be classified differently on another import.
ROLES = {
    "human_typed": "user", "human_pasted": "user", "harness_injected": "user",
    "assistant": "assistant", "tool_call": "tool_call", "tool_result": "tool_result",
    "peer_agent": "peer_agent", "system": "system",
}
_PROSE_KINDS = frozenset({"text", "code", "diff"})
_PROSE_AUTHORS = {"human_typed": "human", "human_pasted": "human", "assistant": "assistant"}
_FUNCTION = "aitopsy_withdrawal_copies_view"
_IN = 400  # ids per IN (...) list

Ident = tuple[str, str, str | None]  # (role, events.text_hash, ts)


@dataclass(frozen=True, slots=True)
class Held:
    """One withdrawal as the board records it (``start = -1``: the whole conversation)."""

    start: int
    end: int
    reason: str
    at: str  # suppressed_at (UTC ISO-8601, lexically ordered)
    ref: str | None = None  # the SpanRef a suppressed decision or artifact cites

    @property
    def whole(self) -> bool:
        return self.start == WHOLE


@dataclass(frozen=True, slots=True)
class Copy:
    """A withdrawal carried onto a proven copy: always a range of its copied part."""

    start: int
    end: int
    reason: str
    at: str
    ref: str | None = None  # a cited SpanRef re-addressed to the copy (exact copies only)
    cited: bool = False  # carried from a suppressed decision's or artifact's citation
    doubt: bool = False  # withheld because a recorded link no longer proves the copy

    @property
    def whole(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class _Link:
    """A recorded copy relation: the child's turns ``[0, claim)`` copy the parent's."""

    child: str
    parent: str
    claim: int
    alias: bool


def _chunks(items: Iterable[str]) -> Iterable[list[str]]:
    ordered = sorted(set(items))
    for lo in range(0, len(ordered), _IN):
        yield ordered[lo:lo + _IN]


def _ident(author: Any, digest: Any, ts: Any) -> Ident | None:
    role = ROLES.get(str(author))
    if role is None or not isinstance(digest, str) or not digest:
        return None  # an unknown author or a missing digest proves nothing
    return (role, digest, ts if isinstance(ts, str) and ts else None)


def _meta(raw: Any) -> Mapping[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, Mapping) else {}


def _recorded(conv: str, raw: Any, turns: Any) -> list[_Link]:
    """The copy relations ``conv``'s own metadata records (unreadable values: none)."""
    meta, out = _meta(raw), []
    lineage = meta.get("lineage")
    if isinstance(lineage, Mapping):
        of, shared = lineage.get("of"), lineage.get("shared_turns")
        if (isinstance(of, str) and of and of != conv and isinstance(shared, int)
                and not isinstance(shared, bool) and shared > 0):
            out.append(_Link(conv, of, shared, lineage.get("reason") in ALIAS_REASONS))
    duplicate = meta.get("duplicate")
    if isinstance(duplicate, Mapping):
        of = duplicate.get("of")
        count = turns if isinstance(turns, int) and not isinstance(turns, bool) else 0
        if isinstance(of, str) and of and of != conv and count > 0:
            out.append(_Link(conv, of, count, duplicate.get("reason") in ALIAS_REASONS))
    return out


def _carry(blk: Held | Copy, conv: str, shared: int) -> Copy | None:
    """``blk`` on a copy whose first ``shared`` turns are the same turns (else ``None``)."""
    if shared <= 0:
        return None
    if blk.whole:
        lo, hi = 0, shared - 1
    elif blk.start >= shared:
        return None
    else:
        lo, hi = blk.start, min(blk.end, shared - 1)
    ref = None
    if blk.ref is not None and (lo, hi) == (blk.start, blk.end):
        try:
            span = SpanRef.parse(blk.ref)
            ref = SpanRef(conv, span.turn_start, span.turn_end, span.char_start,
                          span.char_end, span.digest).format()
        except (UsageError, ValueError, TypeError, AttributeError):
            ref = None  # cannot be re-addressed: the turn range is withheld instead
    cited = blk.ref is not None or (isinstance(blk, Copy) and blk.cited)
    return Copy(lo, hi, blk.reason, blk.at, ref, cited, isinstance(blk, Copy) and blk.doubt)


def _touches(blk: Held | Copy, lo: int, hi: int) -> bool:
    return blk.whole or (blk.start <= hi and blk.end >= lo)


class _ClassState:
    """What :class:`_Classes` learned of one compartment (kept apart from any connection)."""

    __slots__ = ("anchors", "indexed", "members", "positions", "scanned")

    def __init__(self) -> None:
        self.anchors: dict[str, Anchor | None] = {}
        self.members: dict[Anchor, set[str]] = {}
        self.scanned: set[tuple[int, str]] = set()  # (position, digest) pairs scanned
        self.positions: set[int] = set()  # positions scanned at least once
        self.indexed: set[int] = set()  # positions whose every member is known


class _State:
    """Board reads memoized for one board state, without the connection that made them."""

    __slots__ = ("classes", "full", "links", "near", "prose", "seq", "where")

    def __init__(self) -> None:
        self.seq: dict[str, list[Ident]] = {}
        self.full: set[str] = set()
        self.prose: dict[str, list[tuple[int, str, str]]] = {}
        self.where: dict[str, str | None] = {}
        self.links: dict[str, list[_Link]] = {}
        self.classes: dict[str, _ClassState] = {}
        self.near: dict[str, dict[str, frozenset[str]]] = {}


class _Reader:
    """Event digests, prose rows, compartments and recorded links (memoized in a state)."""

    def __init__(self, conn: sqlite3.Connection, state: _State | None = None) -> None:
        self.conn = conn
        self.state = state if state is not None else _State()
        self._seq = self.state.seq
        self._full = self.state.full
        self._prose = self.state.prose
        self._where = self.state.where
        self._links = self.state.links

    def classes(self, key: str) -> _Classes:
        """The anchor classes of compartment ``key`` (shared by every reader of the state)."""
        found = self.state.classes.get(key)
        if found is None:
            found = self.state.classes[key] = _ClassState()
        return _Classes(self, key, found)

    def compartments(self, convs: Iterable[str]) -> dict[str, str | None]:
        todo = [c for c in set(convs) if c not in self._where]
        for chunk in _chunks(todo):
            marks = ",".join("?" * len(chunk))
            found = {str(c): (str(k) if k else None) for c, k in self.conn.execute(
                f"SELECT conv_id, project_key FROM conversations WHERE conv_id IN ({marks})",
                chunk)}
            for conv in chunk:
                self._where[conv] = found.get(conv)
        return {c: self._where.get(c) for c in convs}

    def where(self, conv: str) -> str | None:
        return self.compartments([conv])[conv]

    def seq(self, conv: str, need: int | None) -> list[Ident]:
        """``conv``'s identities from turn 0 (``need`` of them, ``None``: all of them)."""
        have = self._seq.get(conv)
        if have is not None and (conv in self._full or (need is not None and len(have) >= need)):
            return have
        sql = "SELECT turn_index, author_kind, text_hash, ts FROM events WHERE conv_id = ?"
        params: list[Any] = [conv]
        if need is not None:
            sql += " AND turn_index < ?"
            params.append(need)
        out: list[Ident] = []
        complete = True  # nothing past a gap or an unprovable turn can extend the prefix
        for index, author, digest, ts in self.conn.execute(sql + " ORDER BY turn_index", params):
            ident = _ident(author, digest, ts)
            if index != len(out) or ident is None:
                break
            out.append(ident)
        else:
            complete = need is None or len(out) < need
        self._seq[conv] = out
        if complete:
            self._full.add(conv)
        return out

    def prose(self, conv: str) -> list[tuple[int, str, str]]:
        """``(turn, human|assistant, text_hash)`` of every visible prose turn, in order."""
        found = self._prose.get(conv)
        if found is None:
            found = [(int(i), _PROSE_AUTHORS[str(a)], str(h)) for i, a, k, h in self.conn.execute(
                "SELECT turn_index, author_kind, message_kind, text_hash FROM events "
                "WHERE conv_id = ? ORDER BY turn_index", (conv,))
                if str(a) in _PROSE_AUTHORS and str(k or "text") in _PROSE_KINDS and h]
            self._prose[conv] = found
        return found

    def links(self, conv: str) -> list[_Link]:
        if conv not in self._links:
            self.prefetch([conv])
        return self._links[conv]

    def prefetch(self, convs: Iterable[str]) -> None:
        """Recorded links of ``convs``, both ways, in batches (cached per conversation)."""
        todo = [c for c in set(convs) if c not in self._links]
        if not todo:
            return
        found: dict[str, set[_Link]] = {c: set() for c in todo}
        children: dict[str, set[str]] = defaultdict(set)
        kinds = ",".join("?" * len(LINK_KINDS))
        for chunk in _chunks(todo):
            marks = ",".join("?" * len(chunk))
            for conv, raw, turns in self.conn.execute(
                "SELECT conv_id, metadata_json, turn_count FROM conversations "
                f"WHERE conv_id IN ({marks})", chunk,
            ):
                found[str(conv)].update(_recorded(str(conv), raw, turns))
            for src, dst in self.conn.execute(
                f"SELECT src_id, dst_id FROM edges WHERE dst_id IN ({marks}) "
                f"AND kind IN ({kinds})", [*chunk, *LINK_KINDS],
            ):
                if src != dst:
                    children[str(src)].add(str(dst))
        for chunk in _chunks(children):  # an edge is a hint: the child's metadata is the proof
            marks = ",".join("?" * len(chunk))
            for conv, raw, turns in self.conn.execute(
                "SELECT conv_id, metadata_json, turn_count FROM conversations "
                f"WHERE conv_id IN ({marks})", chunk,
            ):
                for link in _recorded(str(conv), raw, turns):
                    if link.parent in children[str(conv)] and link.parent in found:
                        found[link.parent].add(link)
        for conv, links in found.items():
            self._links[conv] = sorted(links, key=lambda k: (k.child, k.parent, k.claim, k.alias))


Anchor = tuple[int, Ident]  # (turn index, identity) of a conversation's first timed turn
_ANCHOR_PEEK = 4  # leading turns read in one batch to find an anchor (most have one there)
# A web or user export (the ``*_export`` adapters, as ``lineage_links.is_untrusted_store``)
# records every branch of one conversation tree as its own chat.
_EXPORT_JOIN = ("JOIN source_stores s ON s.store_id = c.store_id "
                "AND s.adapter_id LIKE '%\\_export' ESCAPE '\\'")


_CLASS_SCAN = (  # export chats of a compartment with a timed turn at one position
    "SELECT e.conv_id, e.author_kind, e.text_hash, e.ts FROM conversations c "
    "JOIN events e ON e.conv_id = c.conv_id AND e.turn_index = ? "
    "WHERE c.project_key = ? AND e.ts IS NOT NULL AND c.store_id IN (SELECT store_id FROM "
    "source_stores WHERE adapter_id LIKE '%\\_export' ESCAPE '\\')")


class _Classes:
    """Web-export chats of one compartment grouped by their *anchor*: the first turn that
    carries a timestamp, with its position (see the module doc: without a recorded link,
    only an anchored prefix of two branches of one export proves a copy)."""

    def __init__(self, reader: _Reader, key: str, state: _ClassState | None = None) -> None:
        self.reader, self.key = reader, key
        self.state = state if state is not None else _ClassState()
        self.anchors = self.state.anchors
        self.members = self.state.members
        self._scanned = self.state.scanned

    def _anchor_of(self, convs: list[str]) -> None:
        peeked: dict[str, list[tuple[int, Any, Any, Any]]] = defaultdict(list)
        tree: set[str] = set()  # conversations a web export recorded (branches of one tree)
        for chunk in _chunks(convs):
            marks = ",".join("?" * len(chunk))
            tree.update(str(r[0]) for r in self.reader.conn.execute(
                f"SELECT c.conv_id FROM conversations c {_EXPORT_JOIN} "
                f"WHERE c.conv_id IN ({marks})", chunk))
            for row in self.reader.conn.execute(
                "SELECT conv_id, turn_index, author_kind, text_hash, ts FROM events "
                f"WHERE turn_index < ? AND conv_id IN ({marks}) ORDER BY conv_id, turn_index",
                [_ANCHOR_PEEK, *chunk],
            ):
                peeked[str(row[0])].append(tuple(row[1:]))
        for conv in convs:
            if conv not in tree:
                self.anchors[conv] = None  # only its recorded links can prove a copy
                continue
            rows = peeked.get(conv, [])
            if not any(isinstance(r[3], str) and r[3] for r in rows) and len(rows) == _ANCHOR_PEEK:
                rows = [tuple(r) for r in self.reader.conn.execute(  # every turn up to it
                    "SELECT turn_index, author_kind, text_hash, ts FROM events WHERE conv_id = ? "
                    "AND turn_index <= (SELECT MIN(turn_index) FROM events WHERE conv_id = ? "
                    "AND ts IS NOT NULL AND ts <> '') ORDER BY turn_index", (conv, conv))]
            found: Anchor | None = None
            for position, (index, author, digest, ts) in enumerate(rows):
                ident = _ident(author, digest, ts)
                if index != position or ident is None:
                    break  # a gap or an unprovable turn before any timed turn: no anchor
                if ident[2] is not None:
                    found = (position, ident)
                    break
            self.anchors[conv] = found

    def prime(self, convs: Iterable[str]) -> None:
        """Anchor ``convs`` and, one indexed scan per new position, find every peer.

        The first scan at a position reads the new anchors' digests only; a later one in the
        same state indexes the position whole, so asking about many classes one at a time
        scans a compartment at most twice per position.
        """
        asked = sorted(set(convs))
        todo = [c for c in asked if c not in self.anchors]
        if todo:
            self._anchor_of(todo)
        wanted: dict[int, set[str]] = defaultdict(set)
        for conv in asked:  # an anchor whose scan never finished is scanned again
            anchor = self.anchors.get(conv)
            if (anchor is not None and anchor[0] not in self.state.indexed
                    and (anchor[0], anchor[1][1]) not in self._scanned):
                wanted[anchor[0]].add(anchor[1][1])
        for position, digests in sorted(wanted.items()):
            whole = position in self.state.positions
            if whole:
                rows = self.reader.conn.execute(_CLASS_SCAN, (position, self.key)).fetchall()
            else:
                rows = self.reader.conn.execute(
                    _CLASS_SCAN + " AND e.text_hash IN (SELECT value FROM json_each(?))",
                    (position, self.key, json.dumps(sorted(digests)))).fetchall()
            for conv, author, digest, ts in rows:
                ident = _ident(author, digest, ts)
                if ident is not None:
                    self.members.setdefault((position, ident), set()).add(str(conv))
            # Marked only once every row is in: a failed scan is never taken for a done one.
            self.state.positions.add(position)
            if whole:
                self.state.indexed.add(position)
            else:
                self._scanned |= {(position, d) for d in digests}

    def peers(self, conv: str) -> tuple[int, list[str]]:
        """``(anchor position, other members)`` of ``conv``'s class (``-1``: unanchored)."""
        self.prime([conv])
        anchor = self.anchors.get(conv)
        if anchor is None:
            return -1, []
        return anchor[0], sorted(self.members.get(anchor, set()) - {conv})


def propagate(reader: _Reader, key: str, sources: Mapping[str, Sequence[Held]]
              ) -> dict[str, tuple[Copy, ...]]:
    """Every block ``sources`` (one compartment's withdrawals) puts on a proven copy."""
    out: dict[str, dict[Copy, None]] = defaultdict(dict)
    classes = reader.classes(key)
    classes.prime(sources)
    reader.prefetch(sources)
    # (conversation, block, its class already explored, conversation it was carried from)
    queue: deque[tuple[str, Held | Copy, bool, str | None]] = deque(
        (conv, blk, False, None) for conv in sorted(sources) for blk in sources[conv])

    def put(conv: str, copy: Copy | None, closed: bool, origin: str) -> None:
        if copy is None or copy in out[conv] or any(  # its own row already holds these turns
                own.ref is None and (own.whole or own.start <= copy.start <= copy.end <= own.end)
                for own in sources.get(conv, ())):
            return
        out[conv][copy] = None
        queue.append((conv, copy, closed, origin))

    while queue:
        conv, blk, closed, origin = queue.popleft()
        anchor, peers = classes.peers(conv) if not closed else (-1, [])
        if peers:  # equal anchored prefixes chain: one class holds every copy
            need = None if blk.whole else max(blk.end, anchor) + 1
            mine = reader.seq(conv, need)
            for peer in peers:
                shared = 0
                for x, y in zip(mine, reader.seq(peer, need), strict=False):
                    if x != y:
                        break
                    shared += 1
                if shared > anchor:  # the timed anchor itself is part of the copied prefix
                    put(peer, _carry(blk, peer, shared), True, conv)
        if isinstance(blk, Copy) and blk.doubt:
            continue  # a doubtful part reaches its exact copies only, never another link
        for link in reader.links(conv):
            far = link.parent if conv == link.child else link.child
            if far == origin or reader.where(far) != key:
                continue  # not back where it came from; other compartments stay independent
            for target, copy in _over_link(reader, link, conv, blk):
                put(target, copy, False, conv)
    return {conv: tuple(sorted(found, key=lambda c: (c.start, c.end, c.at, c.reason)))
            for conv, found in out.items() if found}


def _over_link(reader: _Reader, link: _Link, conv: str, blk: Held | Copy
               ) -> list[tuple[str, Copy]]:
    """What a recorded link carries beyond the equal-prefix proof (see the module doc)."""
    near_child = conv == link.child
    far = link.parent if near_child else link.child
    cited = blk.ref is not None or (isinstance(blk, Copy) and blk.cited)
    if not link.alias:  # the claimed turns pair by position; the digests still prove some
        shared = 0
        for x, y in zip(reader.seq(link.child, link.claim), reader.seq(link.parent, link.claim),
                        strict=False):
            if x != y:
                break
            shared += 1
        out = []
        proven = _carry(blk, far, shared)
        if proven is not None:
            out.append((far, proven))
        lo, hi = shared, link.claim - 1
        if lo <= hi and _touches(blk, lo, hi):  # claimed, no longer proven: the copy's part
            out.append((far, Copy(lo, hi, blk.reason, blk.at, None, cited, True)))
        return out
    # An alias is proven on its visible prose: the k-th prose turn of the child's claimed
    # part is the k-th prose turn of the parent. Other turns were never compared.
    mine, theirs = reader.prose(link.child), reader.prose(link.parent)
    count = sum(1 for turn, _who, _digest in mine if turn < link.claim)
    pairs = list(zip(mine[:count], theirs[:count], strict=False))
    doubt = isinstance(blk, Copy) and blk.doubt
    out: list[tuple[str, Copy]] = []
    touched = unproven = False
    for child, parent in pairs:
        near, other = (child, parent) if near_child else (parent, child)
        if not _touches(blk, near[0], near[0]):
            continue
        touched = True
        if child[1:] == parent[1:]:
            out.append((far, Copy(other[0], other[0], blk.reason, blk.at, None, cited, doubt)))
        else:
            unproven = True
    if near_child and len(pairs) < count and _touches(blk, 0, link.claim - 1):
        touched = unproven = True  # the parent no longer holds every claimed prose turn
    if touched and unproven:  # withhold the other side's claimed part, never its ending
        hi = (pairs[-1][1][0] if pairs else -1) if near_child else link.claim - 1
        if hi >= 0:
            out.append((far, Copy(0, hi, blk.reason, blk.at, None, cited, True)))
    return out


# -- the conversations a block could reach a question from ---------------------------------
# Rows that can record a copy relation: every text naming the key "of" (literally, or with
# an escaped letter), and any value that is not text. ``_recorded`` decides on each.
_LINK_ROWS = (
    "SELECT conv_id, metadata_json, turn_count FROM conversations WHERE project_key = ? "
    "AND (typeof(metadata_json) <> 'text' OR instr(metadata_json, '\"of\"') > 0 "
    "OR instr(metadata_json, '\\u') > 0)")


def _near(reader: _Reader, key: str) -> Mapping[str, frozenset[str]]:
    """Both ends of every copy relation the metadata of compartment ``key`` records.

    One indexed scan per compartment and state. It finds a copy that names its parent
    without an edge too, which :func:`propagate` follows from the copy's side.
    """
    found = reader.state.near.get(key)
    if found is None:
        near: dict[str, set[str]] = defaultdict(set)
        for conv, raw, turns in reader.conn.execute(_LINK_ROWS, (key,)):
            for link in _recorded(str(conv), raw, turns):
                near[link.child].add(link.parent)
                near[link.parent].add(link.child)
        found = reader.state.near[key] = {c: frozenset(v) for c, v in near.items()}
    return found


def _closure(reader: _Reader, key: str, seeds: Iterable[str]) -> set[str]:
    """``seeds`` and every conversation of compartment ``key`` joined to them, either way and
    to any depth, by an anchor class or a recorded link: a superset of every step
    :func:`propagate` takes, so a block of any other conversation never reaches them.
    A new way for :func:`propagate` to carry a block must be followed here as well (the
    point-query tests compare both on varied and random boards)."""
    classes, near = reader.classes(key), _near(reader, key)
    members = set(seeds)
    frontier = sorted(members)
    while frontier:
        classes.prime(frontier)
        found: set[str] = set()
        for conv in frontier:
            found.update(classes.peers(conv)[1])
            found.update(near.get(conv, ()))
        found -= members
        where = reader.compartments(found)
        frontier = sorted(c for c in found if where.get(c) == key)
        members.update(frontier)
    return members


# -- the withdrawals a view starts from ----------------------------------------------------
_ROWS = "SELECT conv_id, turn_start, turn_end, reason, suppressed_at FROM evidence_suppressions"
# The same rows of the named conversations, in the board's own order (``rowid``).
_ROWS_OF = ("SELECT rowid, conv_id, turn_start, turn_end, reason, suppressed_at "
            "FROM evidence_suppressions WHERE conv_id IN ({})")
_WHOLE_OF = ("SELECT DISTINCT conv_id FROM evidence_suppressions WHERE conv_id IN ({}) "
             "AND turn_start = -1")
_HOLDS_IN = ("SELECT EXISTS (SELECT 1 FROM conversations c JOIN evidence_suppressions s "
             "ON s.conv_id = c.conv_id WHERE c.project_key = ?)")
_ROWS_IN = ("SELECT s.rowid, s.conv_id, s.turn_start, s.turn_end, s.reason, s.suppressed_at "
            "FROM conversations c JOIN evidence_suppressions s ON s.conv_id = c.conv_id "
            "WHERE c.project_key = ?")
WHOLE_AFTER = 8  # closures settled in one compartment and state before it is computed whole
# The same selection as SuppressionIndex.load and pipeline.withdrawal (rollups excluded), in
# the order of their indexes (tombstones by target, then each artifact's evidence).
_ARTIFACT_FROM = (
    "SELECT e.span_ref, s.reason, s.suppressed_at FROM artifact_suppressions s "
    "JOIN artifact_evidence e ON e.artifact_id = s.target_id "
    "WHERE s.target_kind = 'artifact' AND e.verified = 1 "
    "AND substr(s.target_id, 1, 6) <> 'ar_mm_'")
_ARTIFACT_ORDER = " ORDER BY s.target_id, s.rowid, e.span_ref, e.role"
_ARTIFACT_REFS = _ARTIFACT_FROM + _ARTIFACT_ORDER
_DECISION_FROM = (
    "SELECT d.span_refs_json, s.reason, s.suppressed_at FROM decision_records d "
    "JOIN artifact_suppressions s ON s.target_kind = 'decision' "
    "AND s.target_id = d.decision_id AND s.project_key = d.project_key")
_DECISION_ORDER = " ORDER BY s.target_id, s.rowid"
_DECISION_REFS = _DECISION_FROM + _DECISION_ORDER
CITED_SCOPE = 64  # a closure larger than this reads every citation of the board instead


def _cites_sql(count: int) -> tuple[str, str]:
    """Artifact and decision citations that can name one of ``count`` conversation ids.

    A SpanRef's text contains its conversation's id, and so does a JSON array holding it
    unless the array escapes a character (then the row is read and parsed whole), or the
    value is not text: the filter never drops a citation, it only spares parsing the rest.
    """
    def named(col: str) -> str:
        return " OR ".join([f"typeof({col}) <> 'text'", *[f"instr({col}, ?) > 0"] * count])

    return (f"{_ARTIFACT_FROM} AND ({named('e.span_ref')}){_ARTIFACT_ORDER}",
            f"{_DECISION_FROM} WHERE instr(d.span_refs_json, '\\') > 0 OR "
            f"{named('d.span_refs_json')}{_DECISION_ORDER}")


def _refs(raw: Any) -> list[str]:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [str(r) for r in value if r] if isinstance(value, list) else []


def _citations(conn: sqlite3.Connection, convs: Iterable[str] | None = None
               ) -> dict[str, tuple[Held, ...]]:
    """The SpanRefs of suppressed artifacts' verified evidence (rollups excluded), then of
    suppressed decisions, by cited conversation: of every one, or of ``convs`` only (read
    through their ids, the same SpanRefs in the same order)."""
    found: dict[str, dict[Held, None]] = defaultdict(dict)
    named = None if convs is None else set(convs)

    def cite(raw: str, reason: Any, at: Any) -> None:
        try:
            span = SpanRef.parse(raw)
        except (UsageError, ValueError, TypeError, AttributeError):
            return  # a malformed legacy ref cites no turn
        if named is None or span.conv_id in named:
            found[span.conv_id][Held(span.turn_start, span.turn_end, str(reason or ""),
                                     str(at or ""), span.format())] = None

    names = sorted(named or ())
    artifacts, decisions = (_ARTIFACT_REFS, _DECISION_REFS) if named is None else _cites_sql(
        len(names))
    for raw, reason, at in conn.execute(artifacts, names):
        cite(str(raw), reason, at)
    for raw, reason, at in conn.execute(decisions, names):
        for ref in _refs(raw):
            cite(ref, reason, at)
    return {conv: tuple(blocks) for conv, blocks in found.items()}


def board_withdrawals(conn: sqlite3.Connection) -> dict[str, tuple[Held, ...]]:
    """Every withdrawal the board records, by conversation (rows, then cited SpanRefs)."""
    found: dict[str, dict[Held, None]] = defaultdict(dict)
    for conv, start, end, reason, at in conn.execute(_ROWS):
        found[str(conv)][Held(int(start), int(end), str(reason or ""), str(at or ""))] = None
    for conv, blocks in _citations(conn).items():
        for held in blocks:
            found[conv][held] = None
    return {conv: tuple(blocks) for conv, blocks in found.items()}


def _gather(rows: Iterable[Sequence[Any]], convs: Iterable[str],
            cites: Mapping[str, Sequence[Held]]) -> dict[str, tuple[Held, ...]]:
    """Rows ``(rowid, conv, start, end, reason, at)`` in the board's order, then the cited
    SpanRefs of ``convs``: what :func:`board_withdrawals` gives each of them."""
    found: dict[str, dict[Held, None]] = defaultdict(dict)
    for _rowid, conv, start, end, reason, at in sorted(rows, key=lambda r: int(r[0])):
        found[str(conv)][Held(int(start), int(end), str(reason or ""), str(at or ""))] = None
    for conv in sorted(set(convs)):
        for held in cites.get(conv, ()):
            found[conv][held] = None
    return {conv: tuple(blocks) for conv, blocks in found.items() if blocks}


def _withdrawals_of(conn: sqlite3.Connection, convs: Iterable[str],
                    cites: Mapping[str, Sequence[Held]]) -> dict[str, tuple[Held, ...]]:
    """:func:`board_withdrawals` of ``convs`` only (read by ``conv_id``)."""
    rows: list[Sequence[Any]] = []
    wanted = sorted(set(convs))
    for chunk in _chunks(wanted):
        rows.extend(conn.execute(_ROWS_OF.format(",".join("?" * len(chunk))), chunk))
    return _gather(rows, wanted, cites)


@dataclass(frozen=True, slots=True)
class Board:
    """Every withdrawal of one board state by compartment (what readers' indexes start from)."""

    sources: dict[str, tuple[Held, ...]]
    by_key: dict[str, list[str]]
    whole: frozenset[str]  # conversations withheld whole by a recorded row


class CopyView:
    """Blocks carried onto copies, as of one board state, each answer read on demand.

    :meth:`of`, :meth:`targets` and :meth:`reach` start from the conversations asked about
    (module doc); :meth:`all` propagates whole compartments for a reader's index. Answers,
    scans and reads are kept for the view's state; the view never holds the connection.
    """

    __slots__ = ("_asked", "_board", "_cites", "_done", "_has", "_lock", "_passes", "_results",
                 "_state", "_whole", "empty", "tombstones")

    def __init__(self, *, empty: bool = False, tombstones: bool = True) -> None:
        self.empty = empty  # nothing is withdrawn at all: no row, no tombstone (or no table)
        self.tombstones = tombstones and not empty  # a decision or artifact is suppressed
        self._state = _State()
        self._asked: dict[str, int] = {}  # closures settled per compartment
        self._passes = 0  # passes over the tombstones for one closure's citations
        self._results: dict[str, tuple[Copy, ...]] = {}
        self._whole: dict[str, bool] = {}
        self._has: dict[str, bool] = {}  # compartment -> holds a withdrawal
        self._cites: dict[str, tuple[Held, ...]] | None = None
        self._board: Board | None = None
        self._done: dict[str, dict[str, tuple[Copy, ...]]] = {}
        self._lock = threading.RLock()

    @classmethod
    def build(cls, conn: sqlite3.Connection) -> CopyView:
        """A view of the board as ``conn`` reads it now (nothing but two existence probes)."""
        if not sup.has_suppressions(conn):
            return cls(empty=True)
        rows, tombstones = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM evidence_suppressions), "
            "EXISTS (SELECT 1 FROM artifact_suppressions)").fetchone()
        return cls(empty=not (rows or tombstones), tombstones=bool(tombstones))

    # -- whole compartments, for readers' indexes ------------------------------------------
    def board(self, conn: sqlite3.Connection) -> Board:
        with self._lock:
            if self._board is None:
                sources = {} if self.empty else board_withdrawals(conn)
                where = _Reader(conn).compartments(sources)
                by_key: dict[str, list[str]] = defaultdict(list)
                for conv in sorted(sources):
                    if where.get(conv):
                        by_key[str(where[conv])].append(conv)
                whole = frozenset(c for c, blocks in sources.items()
                                  if any(b.whole and b.ref is None for b in blocks))
                self._board = Board(sources, dict(by_key), whole)
            return self._board

    def compartment(self, conn: sqlite3.Connection, key: str) -> dict[str, tuple[Copy, ...]]:
        """Every block carried in compartment ``key`` (all of its withdrawals propagated).

        Its withdrawals come from the board read when this view has one, else from the
        compartment alone (an indexed join from its conversations, then its citations).
        """
        with self._lock:
            done = self._done.get(key)
            if done is None:
                if self._board is not None:
                    convs = self._board.by_key.get(key, [])
                    sources = {c: self._board.sources[c] for c in convs}
                else:
                    reader = _Reader(conn, self._state)
                    cites = self._citations(conn)
                    where = reader.compartments(cites)
                    sources = _gather(conn.execute(_ROWS_IN, (key,)),
                                      [c for c in cites if where.get(c) == key], cites)
                done = propagate(_Reader(conn), key, sources) if sources else {}
                self._done[key] = done
            return done

    def all(self, conn: sqlite3.Connection) -> dict[str, tuple[Copy, ...]]:
        out: dict[str, tuple[Copy, ...]] = {}
        for key in sorted(self.board(conn).by_key):
            out.update(self.compartment(conn, key))
        return out

    # -- questions about named conversations -----------------------------------------------
    def of(self, conn: sqlite3.Connection, conv_id: str) -> tuple[Copy, ...]:
        """Blocks carried onto ``conv_id`` from its proven copies (module doc: Cost)."""
        if self.empty:
            return ()
        with self._lock:
            reader = _Reader(conn, self._state)
            key = reader.where(conv_id)
            known = self._known(conv_id, key)
            if known is not None:
                return known
            if self._wholes(conn, [conv_id]) or not self._holds(reader, key):
                return ()
            self._settle(reader, str(key), [conv_id])
            return self._known(conv_id, key) or ()

    def targets(self, conn: sqlite3.Connection, conv_ids: Iterable[str]) -> set[str]:
        """The subset of ``conv_ids`` some withdrawal is carried onto.

        A batch reads the board's withdrawals once (a pin keeps them: every later question
        through this view starts from them) and settles one closure per compartment.
        """
        wanted = {str(c) for c in conv_ids}
        if self.empty or not wanted:
            return set()
        with self._lock:
            self.board(conn)
            reader = _Reader(conn, self._state)
            where = reader.compartments(wanted)
            asked = sorted(wanted - self._wholes(conn, wanted))
            todo: dict[str, list[str]] = defaultdict(list)
            for conv in asked:
                key = where.get(conv)
                if self._known(conv, key) is None:
                    todo[str(key)].append(conv)
            for key, convs in sorted(todo.items()):
                if self._holds(reader, key):
                    self._settle(reader, key, convs)
            return {c for c in asked if self._known(c, where.get(c))}

    def reach(self, conn: sqlite3.Connection, conv_ids: Iterable[str]
              ) -> dict[str, tuple[Copy, ...]]:
        """What is carried onto each conversation a block can travel between and ``conv_ids``.

        The closure of ``conv_ids`` in each of their compartments (module doc: Cost) and the
        blocks carried onto its members, as of this view's state: a writer about to replace
        ``conv_ids`` reads it first, so it can tell afterwards which copy lost a block that
        only their old turns or links carried (:mod:`aitopsy.pipeline.withdrawal_refresh`).
        A compartment without a withdrawal answers nothing; no other one is read.
        """
        wanted = {str(c) for c in conv_ids}
        if self.empty or not wanted:
            return {}
        out: dict[str, tuple[Copy, ...]] = {}
        with self._lock:
            reader = _Reader(conn, self._state)
            seeds: dict[str, list[str]] = defaultdict(list)
            for conv, key in reader.compartments(wanted).items():
                if key:
                    seeds[str(key)].append(conv)
            for key, convs in sorted(seeds.items()):
                if not self._holds(reader, key):
                    continue
                for member in sorted(_closure(reader, key, sorted(convs))):
                    found = self.of(conn, member)
                    if found:
                        out[member] = found
        return out

    # -- internals ------------------------------------------------------------------------
    def _known(self, conv: str, key: str | None) -> tuple[Copy, ...] | None:
        """The answer for ``conv`` already settled in this state (``None``: not yet)."""
        if key is None:
            return ()
        done = self._done.get(key)
        if done is not None:
            return done.get(conv, ())
        return self._results.get(conv)

    def _citations(self, conn: sqlite3.Connection) -> dict[str, tuple[Held, ...]]:
        """Every citation of the board (read once per view)."""
        if self._cites is None:
            self._cites = _citations(conn) if self.tombstones else {}
        return self._cites

    def _cited(self, conn: sqlite3.Connection, convs: set[str]) -> dict[str, tuple[Held, ...]]:
        """The citations of ``convs``: through their ids, unless a large closure or
        :data:`WHOLE_AFTER` such passes in this view made reading all of them cheaper."""
        if not self.tombstones:
            return {}
        self._passes += 1
        if self._cites is not None or len(convs) > CITED_SCOPE or self._passes > WHOLE_AFTER:
            return self._citations(conn)
        return _citations(conn, convs)

    def _wholes(self, conn: sqlite3.Connection, convs: Iterable[str]) -> set[str]:
        """Of ``convs``, those a recorded row withholds whole (no copy is carried onto them)."""
        todo = [c for c in set(convs) if c not in self._whole]
        for chunk in _chunks(todo):
            found = {str(r[0]) for r in conn.execute(
                _WHOLE_OF.format(",".join("?" * len(chunk))), chunk)}
            for conv in chunk:
                self._whole[conv] = conv in found
        return {c for c in convs if self._whole.get(c)}

    def _holds(self, reader: _Reader, key: str) -> bool:
        """Compartment ``key`` may hold a withdrawal: a row (one indexed join), or -- while
        any decision or artifact is suppressed -- a citation, which only the closure's own
        citations can rule out (no index leads from a conversation to what cites it)."""
        if self._board is not None:
            return key in self._board.by_key
        got = self._has.get(key)
        if got is None:
            got = bool(reader.conn.execute(_HOLDS_IN, (key,)).fetchone()[0])
            if not got and self.tombstones:
                got = (key in set(reader.compartments(self._cites).values())
                       if self._cites is not None else True)
            self._has[key] = got
        return got

    def _settle(self, reader: _Reader, key: str, seeds: Sequence[str]) -> None:
        """Answer ``seeds`` and every conversation of their closure (module doc: Cost).

        A compartment asked about :data:`WHOLE_AFTER` times in one state (a bulk pass over
        its conversations) is computed whole once instead, and answers the rest from that.
        """
        self._asked[key] = self._asked.get(key, 0) + 1
        if self._asked[key] > WHOLE_AFTER:
            self.compartment(reader.conn, key)
            return
        try:
            members = _closure(reader, key, seeds)
            if self._board is not None:  # read already: the same rows, in the same order
                sources = {c: self._board.sources[c] for c in sorted(members)
                           if c in self._board.sources}
            else:
                sources = _withdrawals_of(reader.conn, members, self._cited(reader.conn, members))
            found = propagate(reader, key, sources) if sources else {}
        except BaseException:
            self._state = _State()  # a failed read leaves no half-learned class or link
            raise
        for conv in members | set(found):
            self._results.setdefault(conv, found.get(conv, ()))


_VIEWS_LOCK = threading.Lock()
_VIEWS: OrderedDict[str, tuple[tuple[int, int], CopyView]] = OrderedDict()
_TOKENS = itertools.count(1)


def _token(conn: sqlite3.Connection) -> str:
    """This connection's own token (a function registered on it, so it dies with it)."""
    try:
        return str(conn.execute(f"SELECT {_FUNCTION}()").fetchone()[0])
    except sqlite3.OperationalError:
        token = f"view-{next(_TOKENS)}"
        conn.create_function(_FUNCTION, 0, lambda: token)
        return token


def view(conn: sqlite3.Connection) -> CopyView:
    """The carried blocks of the board as ``conn`` reads it now (see the module doc).

    Kept per connection until the connection writes (``total_changes``) or another
    connection commits (``PRAGMA data_version``); a view read inside a transaction is used
    once and never kept, since a rollback would leave it describing rows that are gone.
    """
    if not sup.has_suppressions(conn):
        return CopyView(empty=True)
    token = _token(conn)
    stamp = (int(conn.execute("PRAGMA data_version").fetchone()[0]), int(conn.total_changes))
    with _VIEWS_LOCK:
        hit = _VIEWS.get(token)
        if hit is not None and hit[0] == stamp:  # nothing written or committed since
            _VIEWS.move_to_end(token)
            return hit[1]
    built = CopyView.build(conn)
    if conn.in_transaction:
        return built
    with _VIEWS_LOCK:
        _VIEWS[token] = (stamp, built)
        _VIEWS.move_to_end(token)
        while len(_VIEWS) > MAX_VIEWS:
            _VIEWS.popitem(last=False)
    return built


# -- entry points --------------------------------------------------------------------------
def copies(conn: sqlite3.Connection, conv_id: str) -> tuple[Copy, ...]:
    """Blocks carried onto ``conv_id`` from proven copies of its turns."""
    return view(conn).of(conn, conv_id)


def targets(conn: sqlite3.Connection, conv_ids: Iterable[str]) -> set[str]:
    """The subset of ``conv_ids`` that receive a carried block."""
    return view(conn).targets(conn, conv_ids)


def extend_index(conn: sqlite3.Connection, ranges: dict[str, list[tuple[int, int]]],
                 refs: set[str]) -> None:
    """Add every carried block to a reader index (in place): ranges, or exact SpanRefs.

    A whole hold already in ``ranges`` that no recorded row explains (an in-memory hold of
    a board read before its upgrade) is carried as well, from a fresh, uncached view.
    """
    current = view(conn)
    board = current.board(conn)
    extra = {conv for conv, spans in ranges.items()
             if (WHOLE, WHOLE) in spans and conv not in board.whole}
    carried = dict(current.all(conn))
    if extra:
        reader = _Reader(conn)
        where = reader.compartments(extra)
        for key in sorted({str(k) for c, k in where.items() if k}):
            sources = {c: board.sources.get(c, ()) for c in board.by_key.get(key, [])}
            for conv in extra:
                if where.get(conv) == key:
                    sources[conv] = (*sources.get(conv, ()), Held(WHOLE, WHOLE, "", ""))
            carried.update(propagate(reader, key, sources))
    for conv, found in carried.items():
        for copy in found:
            if copy.ref is not None:
                refs.add(copy.ref)
            else:
                ranges.setdefault(conv, []).append((copy.start, copy.end))


def intersects(conn: sqlite3.Connection, refs: Iterable[str], *, cited: bool = False) -> bool:
    """A SpanRef of ``refs`` overlaps a block carried from a withdrawn range or chat.

    ``cited=False`` (the evidence-block probes) ignores blocks carried from citations.
    """
    current = view(conn)
    if current.empty:
        return False
    for raw in refs:
        try:
            span = SpanRef.parse(str(raw))
        except (UsageError, ValueError, TypeError, AttributeError):
            continue  # the caller judges malformed refs
        for copy in current.of(conn, span.conv_id):
            if (cited or not copy.cited) and _touches(copy, span.turn_start, span.turn_end):
                return True
    return False


def carried_ranges(conn: sqlite3.Connection, blocks: Mapping[str, Sequence[tuple[int, int]]]
                   ) -> dict[str, list[tuple[int, int]]]:
    """Ranges that ``blocks`` (not yet recorded) would put on proven copies (uncached)."""
    reader = _Reader(conn)
    where = reader.compartments(blocks)
    by_key: dict[str, dict[str, tuple[Held, ...]]] = defaultdict(dict)
    for conv, spans in blocks.items():
        key = where.get(conv)
        if key:
            by_key[key][conv] = tuple(Held(int(a), int(b), "", "") for a, b in spans)
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for key, sources in sorted(by_key.items()):
        for conv, found in propagate(reader, key, sources).items():
            out[conv].extend(dict.fromkeys((c.start, c.end) for c in found))
    return dict(out)


__all__ = [
    "ALIAS_REASONS",
    "CITED_SCOPE",
    "LINK_KINDS",
    "MAX_VIEWS",
    "ROLES",
    "WHOLE_AFTER",
    "Board",
    "Copy",
    "CopyView",
    "Held",
    "board_withdrawals",
    "carried_ranges",
    "copies",
    "extend_index",
    "intersects",
    "propagate",
    "targets",
    "view",
]
