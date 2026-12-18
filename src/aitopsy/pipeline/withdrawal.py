"""Withdrawn evidence for Map work: suppressed turns, verbatim echoes, live restrictions.

Every Map prompt, tail challenge, gist hint, audit or precision request and every
submit-side validation is built from a :class:`~aitopsy.pipeline.triage.UnitView`, and
:func:`~aitopsy.pipeline.triage.load_view` asks this module, on *each* call, what of the
unit's conversation is withdrawn right now. Nothing is cached across a change of the
suppression tables, so a planner, a still-open ``aitopsy run`` process or a pull worker
honors a suppression recorded by another process on its very next view.

A turn is withheld from every worker when

* an ``evidence_suppressions`` row covers it (a turn range, or the whole conversation);
* a suppressed decision or artifact cites it: the same exact SpanRefs
  :class:`~aitopsy.board.suppressions.SuppressionIndex` blocks (memory-map rollups excluded,
  so one retracted episode does not revoke a rollup's other citations), at turn grain;
* it repeats withdrawn words: any run of :data:`ECHO_TOKENS` consecutive word tokens (or a
  whole withdrawn passage of :data:`MIN_ECHO_TOKENS` or more tokens) of a withdrawn turn of
  the *same* conversation. An adjacent reply that echoes a withdrawn request, or a later
  turn that pastes it again, is not authorized by its own position. Paraphrase is not
  detected (see the limits in the module tests);
* it is a proven copy of a turn withdrawn in another conversation -- a fork, a copied
  prefix or a duplicate (:mod:`aitopsy.board.withdrawal_copies`): the carried block keeps
  that withdrawal's reason and time, and counts as this conversation's own for the echo
  rule. A whole withdrawal becomes the copied part of a copy, never its own ending.

A unit is *wholly* withdrawn when its conversation is suppressed, when its conversation is
restricted under the current policy (:func:`restricted_now`), or when nothing a worker
could quote is left after withholding: callers give such a unit the visible user
disposition ``EXCLUDED_USER`` with the stable reason ``withdrawn:<REASON>`` (or the
seeding code ``T0e:restricted_<signal>``). Partially covered units keep their eligible
turns with their true turn indexes.

Reads never modify the evidence stores. Per-call work is a handful of indexed lookups;
the citation snapshot of suppressed targets is shared per board file until the
``artifact_suppressions`` table changes, and echo fingerprints are memoized per
conversation revision within a fixed element budget (a conversation whose withdrawn text
exceeds it is withheld whole, failing closed).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import sqlite3
import threading
from array import array
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import LeaseError, PolicyBlockedError, UsageError
from aitopsy.policy.restricted import TOOL_PATH_SHARE, RestrictedMatcher

WITHDRAWN_RULE = "withdrawn"
REASON_PREFIX = "withdrawn:"
RESTRICTED_PREFIX = "T0e:restricted_"
ECHO_TOKENS = 8
MIN_ECHO_TOKENS = 4
_TOKEN_RE = re.compile(r"\w+")
# Rows a worker can never be shown, so they cannot carry an echo to it.
_UNRENDERED_AUTHORS = frozenset({"system", "harness_injected"})
_UNRENDERED_KINDS = frozenset({"thinking", "meta"})
# Authors whose text makes a unit worth mapping (same split as Stage-0 seeding).
_NON_PROSE_AUTHORS = frozenset({"harness_injected", "system", "tool_call", "tool_result"})

_CITED_MAX_BOARDS = 4
_ECHO_BUDGET = 2_000_000  # shingle hashes kept across conversations (8 bytes each)
_ECHO_PER_CONV = 1_000_000  # a larger withdrawn text withholds its conversation whole


class WithdrawnUnit(PolicyBlockedError):
    """A unit has nothing a worker may see: suppressed whole, restricted, or emptied.

    The message and details name no unit or text; ``unit`` stays on the instance for the
    caller that dispositions it. ``tail`` marks a lazy-tail reslice view whose final third
    alone was emptied (the unit's head pass already committed).
    """

    def __init__(self, unit: str, reason: str, *, tail: bool = False) -> None:
        super().__init__("unit withdrawn by an active suppression or restriction",
                         details={"rule": WITHDRAWN_RULE, "reason": reason})
        self.unit = unit
        self.reason = reason
        self.tail = tail


class WithdrawalChanged(LeaseError):
    """A suppression was recorded between validating a submission and committing it."""

    def __init__(self) -> None:
        super().__init__("evidence was withdrawn while the submission was checked; "
                         "submit again", details={"rule": WITHDRAWN_RULE})


@dataclass(frozen=True, slots=True)
class Block:
    """One withdrawn inclusive turn range (``start = -1``: the whole conversation)."""

    start: int
    end: int
    reason: str
    at: str  # suppressed_at (UTC ISO-8601, lexically ordered)
    copy: bool = False  # carried from a proven copy of these turns (never recorded here)

    @property
    def whole(self) -> bool:
        return self.start == sup.WHOLE_CONVERSATION

    def covers(self, turn: int) -> bool:
        return self.whole or self.start <= turn <= self.end


@dataclass(frozen=True, slots=True)
class ConvWithdrawal:
    """Everything withdrawn from one conversation, with when each block was recorded."""

    conv_id: str
    blocks: tuple[Block, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.blocks

    @property
    def whole(self) -> bool:
        return any(b.whole for b in self.blocks)

    def covers(self, turn: int) -> bool:
        return any(b.covers(turn) for b in self.blocks)

    def as_of(self, when: str | None) -> ConvWithdrawal:
        """Only the blocks recorded strictly before ``when`` (``None``: all of them)."""
        if when is None:
            return self
        return ConvWithdrawal(self.conv_id, tuple(b for b in self.blocks if b.at < when))

    def changed_since(self, when: str | None) -> bool:
        """A block was recorded at or after ``when`` (a lease rendered before it is stale)."""
        return when is not None and any(b.at >= when for b in self.blocks)

    @property
    def reason(self) -> str:
        """Stable disposition reason: ``withdrawn:<REASON>`` (whole blocks first)."""
        pool = [b for b in self.blocks if b.whole] or list(self.blocks)
        codes = sorted({b.reason for b in pool if b.reason})
        return REASON_PREFIX + (codes[0] if codes else "OPERATOR_RETRACT")

    def spans(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted({(b.start, b.end) for b in self.blocks}))


@dataclass(frozen=True, slots=True)
class Withheld:
    """Turns of one unit withheld from workers, and whether nothing usable is left."""

    turns: frozenset[int] = frozenset()
    whole: bool = False
    reason: str | None = None


NOTHING = Withheld()


# -- suppression reads -----------------------------------------------------------------
def _main_file(conn: sqlite3.Connection) -> str | None:
    try:
        for row in conn.execute("PRAGMA database_list"):
            if row[1] == "main":
                return str(row[2]) or None
    except sqlite3.Error:
        return None
    return None


_CITED_LOCK = threading.Lock()
_CITED: OrderedDict[tuple[str, tuple[int, int]], dict[str, tuple[Block, ...]]] = OrderedDict()


def _target_stamp(conn: sqlite3.Connection) -> tuple[int, int]:
    """Cheap change stamp of the append-only ``artifact_suppressions`` tombstones."""
    count = int(conn.execute("SELECT COUNT(*) FROM artifact_suppressions").fetchone()[0])
    top = conn.execute("SELECT MAX(rowid) FROM artifact_suppressions").fetchone()[0]
    return count, int(top or 0)


def _refs_of(raw: Any) -> list[str]:
    try:
        refs = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [str(r) for r in refs if r] if isinstance(refs, list) else []


def _load_cited(conn: sqlite3.Connection) -> dict[str, tuple[Block, ...]]:
    """Turn ranges cited by suppressed decisions and artifacts, by conversation.

    The same selection as :meth:`SuppressionIndex.load` (verified artifact evidence except
    memory-map rollups, plus suppressed decisions' SpanRefs), with each tombstone's time.
    """
    found: dict[str, set[Block]] = {}

    def add(raw: str, reason: str, at: str) -> None:
        try:
            ref = SpanRef.parse(raw)
        except (UsageError, ValueError, TypeError, AttributeError):
            return  # malformed legacy refs cite no turn
        found.setdefault(ref.conv_id, set()).add(
            Block(ref.turn_start, ref.turn_end, str(reason or ""), str(at or "")))

    for raw, reason, at in conn.execute(
        "SELECT e.span_ref, s.reason, s.suppressed_at FROM artifact_suppressions s "
        "JOIN artifact_evidence e ON e.artifact_id = s.target_id "
        "WHERE s.target_kind = 'artifact' AND e.verified = 1 "
        "AND substr(s.target_id, 1, 6) <> 'ar_mm_'"
    ):
        add(str(raw), reason, at)
    for raw, reason, at in conn.execute(
        "SELECT d.span_refs_json, s.reason, s.suppressed_at FROM decision_records d "
        "JOIN artifact_suppressions s ON s.target_kind = 'decision' "
        "AND s.target_id = d.decision_id AND s.project_key = d.project_key"
    ):
        for ref in _refs_of(raw):
            add(ref, reason, at)
    return {cid: tuple(sorted(blocks, key=lambda b: (b.start, b.end, b.at, b.reason)))
            for cid, blocks in found.items()}


def _cited_blocks(conn: sqlite3.Connection) -> dict[str, tuple[Block, ...]]:
    stamp = _target_stamp(conn)
    if stamp[0] == 0:
        return {}
    where = _main_file(conn)
    if where is None or conn.in_transaction:
        # In-memory boards are small. A snapshot read inside a transaction is never shared:
        # rolled back, its stamp (count, top rowid) is the next committed tombstone's too.
        return _load_cited(conn)
    key = (where, stamp)
    with _CITED_LOCK:
        hit = _CITED.get(key)
        if hit is not None:
            _CITED.move_to_end(key)
            return hit
    built = _load_cited(conn)
    with _CITED_LOCK:
        _CITED[key] = built
        while len(_CITED) > _CITED_MAX_BOARDS:
            _CITED.popitem(last=False)
    return built


def for_conversation(conn: sqlite3.Connection, conv_id: str, *,
                     copies: copied.CopyView | None = None) -> ConvWithdrawal:
    """Current withdrawal of ``conv_id`` (fresh: evidence blocks are read on every call).

    ``copies`` (a :func:`aitopsy.board.withdrawal_copies.view`) pins the carried blocks to
    one board state, as a caller about to rewrite conversations needs.
    """
    if not sup.has_suppressions(conn):
        return ConvWithdrawal(conv_id)
    blocks = [Block(int(a), int(b), str(r or ""), str(t or "")) for a, b, r, t in conn.execute(
        "SELECT turn_start, turn_end, reason, suppressed_at FROM evidence_suppressions "
        "WHERE conv_id = ?", (conv_id,))]
    blocks += _cited_blocks(conn).get(conv_id, ())
    if not any(b.whole for b in blocks):  # a whole block already covers every copy
        current = copied.view(conn) if copies is None else copies
        blocks += [Block(c.start, c.end, c.reason, c.at, True)
                   for c in current.of(conn, conv_id)]
    return ConvWithdrawal(conv_id, tuple(sorted(set(blocks),
                                                key=lambda b: (b.start, b.end, b.at, b.reason))))


def conversations_with_blocks(conn: sqlite3.Connection, conv_ids: Iterable[str], *,
                              copies: copied.CopyView | None = None) -> set[str]:
    """The subset of ``conv_ids`` with any withdrawal, carried ones included (indexed).

    Given ``copies`` (a pin), the carried blocks of every one of ``conv_ids`` are read now,
    so that later lookups through the pin answer as of this call even after the batch
    rewrites some of them.
    """
    wanted = {str(c) for c in conv_ids}
    if not wanted or not sup.has_suppressions(conn):
        return set()
    out = set(_cited_blocks(conn)) & wanted
    ids = sorted(wanted - out)
    for lo in range(0, len(ids), 400):
        chunk = ids[lo:lo + 400]
        marks = ",".join("?" * len(chunk))
        out.update(str(r[0]) for r in conn.execute(
            f"SELECT DISTINCT conv_id FROM evidence_suppressions WHERE conv_id IN ({marks})",
            chunk))
    current = copied.view(conn) if copies is None else copies
    return out | current.targets(conn, wanted if copies is not None else wanted - out)


def stamp(conn: sqlite3.Connection) -> tuple[int, ...]:
    """Change stamp of both suppression tables (for a pre-commit recheck)."""
    if not sup.has_suppressions(conn):
        return ()
    out: list[int] = []
    for table in ("evidence_suppressions", "artifact_suppressions"):
        out.append(int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]))
        out.append(int(conn.execute(f"SELECT MAX(rowid) FROM {table}").fetchone()[0] or 0))
    return tuple(out)


# -- verbatim echo of withdrawn words --------------------------------------------------
def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _grams(tokens: Sequence[str], k: int) -> Iterable[int]:
    for i in range(len(tokens) - k + 1):
        yield hash(tuple(tokens[i:i + k]))


@dataclass(frozen=True, slots=True)
class _Fingerprints:
    long: array  # sorted hashes of every ECHO_TOKENS-gram of withdrawn text
    short: Mapping[int, frozenset[int]]  # whole short passages by token length
    size: int

    def hit(self, text: str) -> bool:
        tokens = _tokens(text)
        if self.long and len(tokens) >= ECHO_TOKENS:
            for h in _grams(tokens, ECHO_TOKENS):
                pos = bisect.bisect_left(self.long, h)
                if pos < len(self.long) and self.long[pos] == h:
                    return True
        for k, hashes in self.short.items():
            if len(tokens) >= k and any(h in hashes for h in _grams(tokens, k)):
                return True
        return False


_ECHO_LOCK = threading.Lock()
_ECHO: OrderedDict[tuple[Any, ...], _Fingerprints | None] = OrderedDict()
_ECHO_SIZE = 0


def _withdrawn_texts(proj: sqlite3.Connection, conv_id: str,
                     spans: Sequence[tuple[int, int]]) -> Iterable[str]:
    for start, end in spans:
        for (text,) in proj.execute(
            "SELECT text FROM projection_turns WHERE conv_id = ? AND turn_index BETWEEN ? AND ? "
            "ORDER BY turn_index", (conv_id, start, end),
        ):
            if text:
                yield str(text)


def _build_fingerprints(proj: sqlite3.Connection, conv_id: str,
                        spans: Sequence[tuple[int, int]]) -> _Fingerprints | None:
    long: set[int] = set()
    short: dict[int, set[int]] = {}
    for text in _withdrawn_texts(proj, conv_id, spans):
        tokens = _tokens(text)
        if len(tokens) >= ECHO_TOKENS:
            long.update(_grams(tokens, ECHO_TOKENS))
            if len(long) > _ECHO_PER_CONV:
                return None
        elif len(tokens) >= MIN_ECHO_TOKENS:
            short.setdefault(len(tokens), set()).add(hash(tuple(tokens)))
    size = len(long) + sum(len(v) for v in short.values())
    return _Fingerprints(array("q", sorted(long)),
                         {k: frozenset(v) for k, v in sorted(short.items())}, size)


def _fingerprints(proj: sqlite3.Connection, w: ConvWithdrawal,
                  revision: str | None) -> _Fingerprints | None:
    """Echo fingerprints of ``w``'s withdrawn turns (``None``: too large, fail closed)."""
    global _ECHO_SIZE
    spans = tuple(s for s in w.spans() if s[0] >= 0)
    where = _main_file(proj)
    key = (where, w.conv_id, revision, spans) if where and revision else None
    if key is not None:
        with _ECHO_LOCK:
            if key in _ECHO:
                _ECHO.move_to_end(key)
                return _ECHO[key]
    built = _build_fingerprints(proj, w.conv_id, spans)
    if key is not None:
        with _ECHO_LOCK:
            prior = _ECHO.pop(key, None)
            _ECHO_SIZE -= prior.size if prior is not None else 0
            _ECHO[key] = built
            _ECHO_SIZE += built.size if built is not None else 0
            while _ECHO_SIZE > _ECHO_BUDGET and len(_ECHO) > 1:
                _old, dropped = _ECHO.popitem(last=False)
                _ECHO_SIZE -= dropped.size if dropped is not None else 0
    return built


def _renderable(author: str, kind: str) -> bool:
    return author not in _UNRENDERED_AUTHORS and kind not in _UNRENDERED_KINDS


def _prose(author: str, kind: str, text: str) -> bool:
    return author not in _NON_PROSE_AUTHORS and kind not in _UNRENDERED_KINDS and bool(
        text.strip())


Row = tuple[int, str, str, str]  # (turn, author, text, message_kind)


def withheld_turns(
    conn: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str, rows: Sequence[Row],
    *, revision: str | None = None, as_of: str | None = None,
    withdrawal: ConvWithdrawal | None = None,
) -> Withheld:
    """Turns of ``rows`` (one unit) that no worker may see, now or as of ``as_of``."""
    w = withdrawal if withdrawal is not None else for_conversation(conn, conv_id)
    w = w.as_of(as_of)
    if w.empty:
        return NOTHING
    if w.whole:
        return Withheld(frozenset(r[0] for r in rows), True, w.reason)
    direct = {r[0] for r in rows if w.covers(r[0])}
    candidates = [r for r in rows if r[0] not in direct and _renderable(r[1], r[3])
                  and r[2].strip()]
    echoes: set[int] = set()
    if candidates:
        prints = _fingerprints(proj, w, revision)
        if prints is None:
            echoes = {r[0] for r in candidates}
        else:
            echoes = {r[0] for r in candidates if prints.hit(r[2])}
    withheld = frozenset(direct | echoes)
    if not withheld:
        return NOTHING
    usable = any(_prose(r[1], r[3], r[2]) for r in rows if r[0] not in withheld)
    return Withheld(withheld, not usable, w.reason)


def revision_of(conn: sqlite3.Connection, conv_id: str) -> str | None:
    row = conn.execute("SELECT snapshot_id FROM conversations WHERE conv_id = ?",
                       (conv_id,)).fetchone()
    return str(row[0]) if row is not None and row[0] else None


def projection_rows(proj: sqlite3.Connection, conv_id: str, start: int, end: int
                    ) -> list[Row]:
    """``(turn, author, text, kind)`` of the inclusive turn range ``[start, end]``."""
    return [(int(r[0]), str(r[1]), str(r[2]), str(r[3] or "text")) for r in proj.execute(
        "SELECT turn_index, author_kind, text, message_kind FROM projection_turns "
        "WHERE conv_id = ? AND turn_index BETWEEN ? AND ? ORDER BY turn_index",
        (conv_id, start, end))]


def refs_withheld(conn: sqlite3.Connection, proj: sqlite3.Connection | None,
                  refs: Iterable[str]) -> bool:
    """True when any SpanRef in ``refs`` cites a turn no worker may see now.

    Malformed refs count as withheld. Without a projection, a cited turn in a conversation
    with any withdrawal is treated as withheld (echoes cannot be ruled out).
    """
    cache: dict[str, ConvWithdrawal] = {}
    for raw in refs:
        try:
            ref = SpanRef.parse(str(raw))
        except (UsageError, ValueError, TypeError, AttributeError):
            return True
        w = cache.get(ref.conv_id)
        if w is None:
            w = cache[ref.conv_id] = for_conversation(conn, ref.conv_id)
        if w.empty:
            continue
        if w.whole or any(w.covers(t) for t in range(ref.turn_start, ref.turn_end + 1)):
            return True
        if proj is None:
            return True
        rows = projection_rows(proj, ref.conv_id, ref.turn_start, ref.turn_end)
        held = withheld_turns(conn, proj, ref.conv_id, rows,
                              revision=revision_of(conn, ref.conv_id), withdrawal=w)
        if held.turns:
            return True
    return False


# -- live restrictions ------------------------------------------------------------------
def matcher_fingerprint(matcher: RestrictedMatcher) -> str:
    """Stable digest of the restricted terms a plan was seeded with."""
    parts = [sorted(getattr(matcher, name, ()) or ())
             for name in ("segments", "grams_", "prefixes")]
    material = json.dumps(parts, separators=(",", ":"), default=list)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


_TOOL_LOCK = threading.Lock()
_TOOL_SHARE: OrderedDict[tuple[str, str, str], float] = OrderedDict()
_TOOL_MAX = 512


def _tool_share(proj: sqlite3.Connection, conv_id: str, revision: str | None,
                matcher: RestrictedMatcher, fingerprint: str) -> float:
    key = (conv_id, str(revision or ""), fingerprint)
    if revision:
        with _TOOL_LOCK:
            if key in _TOOL_SHARE:
                _TOOL_SHARE.move_to_end(key)
                return _TOOL_SHARE[key]
    texts = [str(r[0]) for r in proj.execute(
        "SELECT text FROM projection_turns WHERE conv_id = ? AND author_kind = 'tool_call'",
        (conv_id,))]
    share = matcher.tool_path_share(texts) if texts else 0.0
    if revision:
        with _TOOL_LOCK:
            _TOOL_SHARE[key] = share
            while len(_TOOL_SHARE) > _TOOL_MAX:
                _TOOL_SHARE.popitem(last=False)
    return share


def restricted_now(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, conv_id: str,
    matcher: RestrictedMatcher, *, planned: str | None = None,
) -> str | None:
    """``T0e:restricted_<signal>`` when ``conv_id`` is restricted under current policy.

    Mirrors Stage-0 seeding (project key, recorded workspace, path-bearing tool calls).
    Tool paths are re-read only when the policy differs from the one the plan was seeded
    with (``planned``), since seeding already applied that exact policy to them.
    """
    row = conn.execute(
        "SELECT project_key, json_extract(metadata_json, '$.workspace_dir'), snapshot_id "
        "FROM conversations WHERE conv_id = ?", (conv_id,)).fetchone()
    if row is None:
        return None
    project, workspace, revision = row[0], row[1], row[2]
    if project and matcher.match_key(str(project)):
        return RESTRICTED_PREFIX + "project_key"
    if isinstance(workspace, str) and workspace.strip():
        reason = matcher.workspace_reason(workspace)
        if reason is not None:
            return RESTRICTED_PREFIX + "workspace_" + reason
    fingerprint = matcher_fingerprint(matcher)
    if proj is not None and fingerprint != planned and _tool_share(
            proj, conv_id, revision, matcher, fingerprint) >= TOOL_PATH_SHARE:
        return RESTRICTED_PREFIX + "tool_paths"
    return None


def planned_policy(conn: sqlite3.Connection, run_id: str) -> str | None:
    """The restricted-policy fingerprint recorded in ``run_id``'s plan, if any."""
    row = conn.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    try:
        value = json.loads(row[0] or "{}").get("restricted_policy") if row else None
    except (TypeError, ValueError, AttributeError):
        return None
    return str(value) if value else None


__all__ = [
    "ECHO_TOKENS",
    "MIN_ECHO_TOKENS",
    "NOTHING",
    "REASON_PREFIX",
    "RESTRICTED_PREFIX",
    "WITHDRAWN_RULE",
    "Block",
    "ConvWithdrawal",
    "WithdrawalChanged",
    "WithdrawnUnit",
    "Withheld",
    "conversations_with_blocks",
    "for_conversation",
    "matcher_fingerprint",
    "planned_policy",
    "projection_rows",
    "refs_withheld",
    "restricted_now",
    "revision_of",
    "stamp",
    "withheld_turns",
]
