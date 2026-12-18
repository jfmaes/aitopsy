"""Exact user messages repeated across independent conversations of one project (read-only).

The cross-session backstop (:mod:`aitopsy.evidence.backstop`) caps a standalone prompt
seen in five or more sessions at ``human_pasted``: frequency never grants authority, so
neither ``search`` nor any proposal surfaces a user's most frequent requests. This module
lets their owner recover them for review only (``aitopsy review-repeats``): nothing is
promoted, re-attributed, proposed or written, and Map, authority and trust are unchanged.

**Scope.** One project compartment (the shared binding) and the newest pinned version of
each of its conversations, or exactly the pins of one run. Every version is read from its
digest-verified pin (:mod:`aitopsy.evidence.projection_history`); live text never stands
in for it. A member is a whole visible ``human_typed`` / ``human_pasted`` text turn of a
named first-party local harness store -- never a web export, a plugin, a proven duplicate,
a user-excluded or unparseable chat, a block of a mixed tool message, reasoning, ``meta``,
hidden or truncated content, nor a turn whose pinned trust disagrees with its author.

**Visibility mirrors** ``aitopsy show SPAN --run RUN --project KEY --lane LANE`` and is
stricter where it can be: the shared suppressions (exact ref, digest, any overlapping range
or suppressed citation, the conversation, a turn holding the full text of a withdrawn turn
of the same conversation -- current or of the version read
(:mod:`aitopsy.evidence.withdrawn_repeats`) -- the withdrawn owner of a fork's copied
turn), restricted workspaces, and the effective lane
(pinned, live and decision floors) against the reader. A conversation whose live rows or
board row moved to another project, whose run row is missing, or whose live event changed
author is a stale binding and is skipped. The command re-opens every cited ref through
``show --run`` itself before printing it.

**Grouping** is by the exact digest of the text within one project and one effective lane
(evidence is never pooled across lanes): case, numbers, option values, order and negations
all distinguish messages and no similarity is ever used. One conversation counts once; a
fork's copied prefix (lineage ``{of, shared_turns}``, copied while the turns carry the
owner's timestamps and authors, or are unprovable) and copies sharing one timestamp (one act
sent twice) count once; the same words at another time are separate support. A group needs
:data:`MIN_SESSIONS` independent conversations (union-find over conversation, fork owner
and timestamp nodes).

**Cost.** Two read-only statements, digests not text. The selected pins are bound as one
JSON array (``json_each``). First SQLite groups the user-text digests with its own bounded
sorter and returns one row per digest present in :data:`MIN_SESSIONS` versions, with one
sample location; that sample's text, verified against its SHA-256 digest, is judged once by
:mod:`aitopsy.utilization.repeat_text`. Then only the occurrences of permitted digests are
read, so a withheld message -- however frequent -- never reaches Python nor uses the budget.
Each version is verified when first read (the shared verification memo is cleared every
:data:`MEMO_BATCH` versions), members are compact records, a text is re-read only for a
listed group, and :data:`MAX_TEXTS` / :data:`MAX_OCCURRENCES` bound one call at a digest
boundary (reported as ``truncated``, never silent).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.evidence.projection_history import clear_memo, pin_row, pinned_turn_range
from aitopsy.evidence.withdrawn_repeats import Repeats
from aitopsy.mcp.guard import HUMAN_AUTHORS, board_turn, hidden_turn, parse_ref
from aitopsy.policy.taint import lane_of
from aitopsy.sources.registry import BUILTIN_ADAPTERS
from aitopsy.utilization.lesson_view import latest_pins, query_terms
from aitopsy.utilization.repeat_text import (
    MAX_CHARS,
    MIN_CHARS,
    excerpt,
    matches,
    withheld_reason,
)

SCHEMA = "review-repeats.v1"
MIN_SESSIONS = 3
DEFAULT_LIMIT = 10
MAX_LIMIT = 50
MAX_OFFSET = 100_000
MAX_EVIDENCE = 3
MAX_TEXTS = 100_000  # permitted recurring messages examined per call
MAX_OCCURRENCES = 200_000  # occurrences of permitted messages examined per call
MEMO_BATCH = 64  # pinned versions verified between clears of the shared memo
MAX_CHAIN = 16  # fork lineage hops followed
COUNTERS = (
    "conversations_pinned", "conversations_verified", "conversations_in_groups", "groups",
    "groups_need_private_reader", "texts_withheld", "occurrences_withdrawn",
    "occurrences_excluded", "occurrences_historical", "versions_unverifiable",
)
_EXCLUDED_STATES = frozenset({"EXCLUDED_DUPLICATE_LINEAGE", "EXCLUDED_DUPLICATE_PREFIX",
                              "EXCLUDED_USER", "UNPARSEABLE"})
_TRUST = {"human_typed": "TRUSTED_USER", "human_pasted": "UNTRUSTED_TOOL_OR_WEB"}
_TOOL_AUTHORS = frozenset({"tool_call", "tool_result"})
_CONCEALED = ("hidden", "truncated", "is_meta")
_TIME_RE = re.compile(r"\d{2}:\d{2}")  # a timestamp precise enough to identify one act
_HARNESS_RE = re.compile(r"[a-z0-9_.-]{1,40}")
_TRUSTED_SOURCES = frozenset(a for a in BUILTIN_ADAPTERS if not is_untrusted_store(a))
_ERRORS = (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error)
_USER_TEXT = (  # whole user text turns of the selected versions (parameter: pins as JSON)
    "FROM json_each(?) AS s JOIN projection_evidence_turns AS t ON t.pin_hash = s.value "
    "WHERE json_valid(t.turn_json) "
    "AND json_extract(t.turn_json, '$.author_kind') IN ('human_typed', 'human_pasted') "
    "AND json_extract(t.turn_json, '$.message_kind') = 'text' "
    "AND json_type(t.turn_json, '$.text_hash') = 'text' "
)
_RECURRING = (  # one row per digest in >= N versions, with two sample locations
    "SELECT json_extract(t.turn_json, '$.text_hash') AS h, "
    "MIN(t.pin_hash || '/' || t.turn_index), MAX(t.pin_hash || '/' || t.turn_index) "
    + _USER_TEXT + "AND length(json_extract(t.turn_json, '$.text')) BETWEEN ? AND ? "
    "GROUP BY h HAVING COUNT(DISTINCT t.pin_hash) >= ? ORDER BY h"
)
_OCCURRENCES = (  # every occurrence of the permitted digests (parameter: digests as JSON)
    "SELECT t.pin_hash, t.turn_index, json_extract(t.turn_json, '$.text_hash') AS h "
    + _USER_TEXT + "AND json_extract(t.turn_json, '$.text_hash') IN "
    "(SELECT value FROM json_each(?)) ORDER BY h, t.pin_hash, t.turn_index LIMIT ?"
)


@dataclass(frozen=True, slots=True)
class Member:
    """One permitted occurrence: a whole visible user turn of one pinned version."""

    run_id: str
    conv: str
    turn: int
    ts: str | None
    author: str
    lane: PrivacyLane
    harness: str | None
    revision: str  # "current" or "changed" (the source moved on since this version)
    root: str  # the conversation independently owning it (a fork's copy: its owner)


@dataclass(frozen=True, slots=True)
class Text:
    """A permitted recurring message: where to re-read it, and whether the query matched."""

    sample: tuple[str, int]  # (pin, turn) holding it, verified against the digest
    matched: bool


@dataclass(slots=True)
class Group:
    gid: str
    digest: str
    members: list[Member]
    components: list[list[Member]]

    @property
    def sessions(self) -> int:
        return len(self.components)

    @property
    def last_at(self) -> str:
        return max((m.ts or "" for m in self.members), default="")


@dataclass(slots=True)
class _Conv:
    state: str  # "" (usable), "withdrawn", "excluded" or "stale"
    harness: str | None = None
    revision: str = "current"


@dataclass(slots=True)
class _Found:
    """Members and lane-withheld members of one text, by digest."""

    members: list[Member] = field(default_factory=list)
    lane_only: list[Member] = field(default_factory=list)


def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def _json_dict(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _lineage(meta: Mapping[str, Any]) -> tuple[str, int] | None:
    raw = meta.get("lineage")
    if not isinstance(raw, Mapping):
        return None
    owner, shared = raw.get("of"), raw.get("shared_turns")
    if not isinstance(owner, str) or not owner or isinstance(shared, bool):
        return None
    return (owner, shared) if isinstance(shared, int) and shared > 0 else None


def _location(raw: Any) -> tuple[str, int] | None:
    pin, _, turn = str(raw or "").rpartition("/")
    return (pin, int(turn)) if pin and turn.isdigit() else None


def recurring(proj: sqlite3.Connection, pins_json: str, *, min_sessions: int = MIN_SESSIONS
              ) -> Iterator[tuple[str, list[tuple[str, int]]]]:
    """``(digest, sample locations)`` of user text found in ``min_sessions`` versions.

    A necessary-condition prefilter in digest order: nothing it yields counts before the
    member checks verify it again.
    """
    for digest, low, high in proj.execute(
            _RECURRING, (pins_json, MIN_CHARS, MAX_CHARS, min_sessions)):
        found = [loc for loc in dict.fromkeys((_location(low), _location(high))) if loc]
        yield str(digest), found


def sample_text(proj: sqlite3.Connection, digest: str, location: tuple[str, int]
                ) -> str | None:
    """The text stored at ``location`` when it hashes to ``digest`` (else ``None``)."""
    row = proj.execute("SELECT turn_json FROM projection_evidence_turns WHERE pin_hash = ? "
                       "AND turn_index = ?", location).fetchone()
    try:
        text = json.loads(row[0]).get("text") if row is not None else None
    except (TypeError, ValueError, AttributeError):
        return None
    if not isinstance(text, str):
        return None
    return text if hashlib.sha256(text.encode("utf-8")).hexdigest() == digest else None


def occurrences(proj: sqlite3.Connection, pins_json: str, digests: Sequence[str], *,
                limit: int = MAX_OCCURRENCES) -> tuple[list[tuple[str, int, str]], bool]:
    """``(pin, turn, digest)`` of every occurrence of ``digests`` in the selected versions.

    Ordered by digest and cut at a digest boundary when ``limit`` is reached (``True``):
    a listed group is never partial. One string object is kept per pin and per digest.
    """
    if not digests:
        return [], False
    shared: dict[str, str] = {}
    found: list[tuple[str, int, str]] = []
    for pin, turn, digest in proj.execute(
            _OCCURRENCES, (pins_json, json.dumps(sorted(digests)), limit + 1)):
        found.append((shared.setdefault(str(pin), str(pin)), int(turn),
                      shared.setdefault(str(digest), str(digest))))
    if len(found) <= limit:
        return found, False
    last = found[limit][2]
    return [r for r in found[:limit] if r[2] != last], True


class _Reader:
    """Per-call, read-only member checks (memoized per conversation, run and fork)."""

    def __init__(self, board: sqlite3.Connection, proj: sqlite3.Connection, *, key: str,
                 reader: PrivacyLane, guard: Any, ledger: Any,
                 pins: Mapping[str, sqlite3.Row]) -> None:
        self.board, self.proj, self.key, self.reader = board, proj, key, reader
        self.guard, self.ledger, self.pins = guard, ledger, pins
        self._convs: dict[str, _Conv] = {}
        self._lineage: dict[str, tuple[str, int] | None] = {}
        self._runs: dict[str, bool] = {}
        self._copied: dict[tuple[str, str], int] = {}
        self._bindings: dict[str, sqlite3.Row | None] = {}
        self._cols = {str(r[1]) for r in board.execute("PRAGMA table_info(conversations)")}
        self._members = _has(board, "source_chat_members")
        self._occurrences = _has(board, "occurrences")
        self._cited = self._cited_ranges(guard)
        self._held: dict[str, Repeats] = {}

    # -- conversation level ----------------------------------------------------------
    @staticmethod
    def _cited_ranges(guard: Any) -> dict[str, list[tuple[int, int]]]:
        """Turn ranges of every SpanRef a suppressed artifact or decision cites."""
        out: dict[str, list[tuple[int, int]]] = {}
        for raw in getattr(guard.index, "span_refs", ()):
            span = parse_ref(raw)
            if span is not None:
                out.setdefault(span.conv_id, []).append((span.turn_start, span.turn_end))
        return out

    def lineage(self, conv: str) -> tuple[str, int] | None:
        """The kept fork's recorded ``(owner, shared_turns)`` (only this is remembered)."""
        if conv not in self._lineage:
            row = self.board.execute("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                                     (conv,)).fetchone()
            self._lineage[conv] = _lineage(_json_dict(row[0])) if row is not None else None
        return self._lineage[conv]

    def forget(self) -> None:
        """Drop per-version caches (with the shared memo) to bound memory."""
        self._bindings.clear()
        clear_memo(self.proj)

    def _trusted_sources(self, conv: str, store_id: Any) -> bool:
        """Every store behind the conversation is a named first-party local harness."""
        adapters: set[str] = set()
        row = self.board.execute("SELECT adapter_id FROM source_stores WHERE store_id = ?",
                                 (store_id,)).fetchone()
        if row is None:
            return False
        adapters.add(str(row[0]))
        if self._members:
            adapters.update(str(r[0]) for r in self.board.execute(
                "SELECT DISTINCT s.adapter_id FROM source_chat_members m JOIN source_stores s "
                "ON s.store_id = m.store_id WHERE m.conv_id = ?", (conv,)))
        return adapters <= _TRUSTED_SOURCES

    def _run_known(self, run_id: str) -> bool:
        if run_id not in self._runs:
            self._runs[run_id] = self.board.execute(
                "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is not None
        return self._runs[run_id]

    def conversation(self, conv: str, pin: sqlite3.Row) -> _Conv:
        found = self._convs.get(conv)
        if found is None:
            found = self._convs[conv] = self._load_conversation(conv, pin)
        return found

    def _load_conversation(self, conv: str, pin: sqlite3.Row) -> _Conv:
        if self.guard.conversation_blocked(self.board, conv):
            return _Conv("withdrawn")
        harness = "harness" if "harness" in self._cols else "NULL AS harness"
        row = self.board.execute(
            f"SELECT project_key, store_id, {harness}, metadata_json FROM conversations "
            "WHERE conv_id = ?", (conv,)).fetchone()
        if row is None or (row["project_key"] or None) != self.key:
            return _Conv("stale")  # the conversation moved to another compartment
        meta = _json_dict(row["metadata_json"])
        self._lineage[conv] = _lineage(meta)
        if isinstance(meta.get("duplicate"), dict) or not self._trusted_sources(
                conv, row["store_id"]):
            return _Conv("excluded")
        run_id = str(pin["run_id"])
        state = self.board.execute("SELECT state FROM chat_ledger WHERE run_id = ? AND "
                                   "conv_id = ?", (run_id, conv)).fetchone()
        if state is None or not self._run_known(run_id):
            return _Conv("stale")
        if str(state[0]) in _EXCLUDED_STATES:
            return _Conv("excluded")
        live = self.proj.execute(
            "SELECT COUNT(*), MIN(source_revision), MAX(source_revision), "
            "COALESCE(SUM(project_id <> ?), 0) FROM projection_turns WHERE conv_id = ?",
            (self.key, conv)).fetchone()
        if int(live[3]):
            return _Conv("stale")  # live rows now belong to another compartment
        same = (int(live[0]) == int(pin["turn_count"]) and live[1] == live[2]
                and str(live[1]) == str(pin["source_revision"]))
        value = str(row["harness"] or "")
        return _Conv("", value if _HARNESS_RE.fullmatch(value) else None,
                     "current" if same else "changed")

    # -- pinned versions -------------------------------------------------------------
    def binding(self, conv: str) -> sqlite3.Row | None:
        if conv not in self._bindings:
            pin = self.pins.get(conv)
            self._bindings[conv] = (pin_row(self.board, str(pin["run_id"]), conv)
                                    if pin is not None else None)
        return self._bindings[conv]

    def turns(self, conv: str, start: int, end: int) -> dict[int, Mapping[str, Any]]:
        """Digest-verified pinned turns ``start..end`` of ``conv``'s selected version."""
        pin, row = self.pins[conv], self.binding(conv)
        if row is None or str(row["pin_hash"]) != str(pin["pin_hash"]):
            raise KeyError(conv)
        picked = pinned_turn_range(self.proj, str(pin["pin_hash"]), max(0, start), end,
                                   binding=(row, conv))
        return {int(t["turn_index"]): t for t in picked}

    def _copied_prefix(self, conv: str, owner: str, shared: int) -> int:
        """Leading turns of ``conv`` that are its owner's very turns (F's lineage rule)."""
        key = (conv, owner)
        if key not in self._copied:
            value = shared  # owner out of scope or unreadable: unprovable, counted as a copy
            if conv in self.pins and owner in self.pins:
                try:
                    mine = self.turns(conv, 0, shared - 1)
                    theirs = self.turns(owner, 0, shared - 1)
                except _ERRORS:
                    pass
                else:
                    value = 0
                    for turn in range(shared):
                        a, b = mine.get(turn), theirs.get(turn)
                        if a is not None and b is not None and (
                                a.get("ts") != b.get("ts")
                                or a.get("author_kind") != b.get("author_kind")):
                            break  # a genuine repeat at another time is independent
                        value = turn + 1
            self._copied[key] = value
        return self._copied[key]

    def root(self, conv: str, turn: int) -> tuple[str, list[str]]:
        """``(independent owner, fork owners passed)`` of turn ``turn`` of ``conv``."""
        root, chain = conv, []
        for _ in range(MAX_CHAIN):
            found = self.lineage(root)
            if found is None:
                break
            owner, shared = found
            if owner in (root, conv) or owner in chain:
                break
            if turn >= self._copied_prefix(root, owner, shared):
                break
            chain.append(owner)
            root = owner
        return root, chain

    def _same_chat(self, conv: str) -> Repeats:
        """Same-chat repeats of ``conv``'s withdrawn turns for its selected version
        (:mod:`aitopsy.evidence.withdrawn_repeats`), kept per conversation; a version whose
        withdrawn positions cannot be read is withheld whole."""
        found = self._held.get(conv)
        if found is None:
            found = self.guard.repeats(self.board, conv, self.proj)
            if not found.empty and not found.refused:
                try:
                    pinned: dict[int, str] = {}
                    for a, b in found.intervals():
                        pinned.update({i: str(t.get("text_hash") or "")
                                       for i, t in self.turns(conv, a, b).items()})
                    found = found.version(pinned)
                except _ERRORS:
                    found = replace(found, refused=True)
            self._held[conv] = found
        return found

    # -- one turn --------------------------------------------------------------------
    def _withdrawn(self, conv: str, turn: int, ref: str, digest: str,
                   owners: Sequence[str]) -> bool:
        guard = self.guard
        if guard.index.blocks_evidence([ref]) or guard.turns_blocked(conv, turn, turn):
            return True
        if any(a <= turn <= b for a, b in self._cited.get(conv, ())):
            return True  # a suppressed artifact or decision cites this turn
        if self._same_chat(conv).withholds_turn(digest):
            return True  # the full text of a withdrawn turn, current or of this version
        return any(guard.conversation_blocked(self.board, owner)
                   or guard.turns_blocked(owner, turn, turn)
                   or any(a <= turn <= b for a, b in self._cited.get(owner, ()))
                   for owner in owners)

    def _mixed_block(self, event_id: str) -> bool:
        """A block split out of a mixed native message (``#b<i>`` occurrence locator)."""
        if not self._occurrences:
            return False
        return self.board.execute(
            "SELECT 1 FROM occurrences WHERE event_id = ? AND locator GLOB '*#b[0-9]*' LIMIT 1",
            (event_id,)).fetchone() is not None

    def _concealed(self, conv: str, turn: int, here: Mapping[str, Any],
                   near: Mapping[int, Mapping[str, Any]]) -> str | None:
        """``excluded``/``stale`` when the turn is not a whole visible user message."""
        author = str(here.get("author_kind"))
        if author not in HUMAN_AUTHORS or str(here.get("message_kind") or "text") != "text":
            return "excluded"
        if here.get("trust_tier") != _TRUST[author]:
            return "excluded"  # pinned trust must agree with the author it was pinned with
        if any((here.get("meta") or {}).get(flag) is True for flag in _CONCEALED):
            return "excluded"
        ts = here.get("ts") if isinstance(here.get("ts"), str) else None
        ev = board_turn(self.board, conv, turn)
        same = ev is not None and str(ev["event_id"]) == str(here.get("event_id"))
        if same:
            if hidden_turn(ev["message_kind"], ev["meta_json"]):
                return "excluded"
            if str(ev["author_kind"]) != author:
                return "stale"  # the live record of this very event disagrees
            if self._mixed_block(str(ev["event_id"])):
                return "excluded"  # text riding along with tool output (mixed transport)
        if author == "human_pasted":
            for side in (turn - 1, turn + 1):
                other = near.get(side)
                if (other is not None and str(other.get("author_kind")) in _TOOL_AUTHORS
                        and ts and other.get("ts") == ts):
                    return "excluded"  # one native message shared with a tool block
            if not same and not ts:
                return "excluded"  # mixed transport cannot be ruled out
        return None

    def member(self, conv: str, turn: int, digest: str,
               turns: Mapping[int, Mapping[str, Any]]) -> tuple[str, Member | None]:
        """``(state, member)``: state ``ok``, ``lane``, ``withdrawn``, ``excluded``, ``stale``."""
        pin = self.pins[conv]
        facts = self.conversation(conv, pin)
        if facts.state:
            return facts.state, None
        here = turns[turn]
        if str(here.get("text_hash")) != digest:
            return "stale", None
        concealed = self._concealed(conv, turn, here, turns)
        if concealed is not None:
            return concealed, None
        text = str(here["text"])
        ref = SpanRef.from_text(conv, turn, turn, text, 0, len(text)).format()
        root, owners = self.root(conv, turn)
        if self._withdrawn(conv, turn, ref, digest, owners):
            return "withdrawn", None
        live = [lane_of(r[0]) for r in self.proj.execute(
            "SELECT privacy_lane FROM projection_turns WHERE conv_id = ? AND turn_index = ?",
            (conv, turn))]
        own = PrivacyLane.strictest(lane_of(pin["privacy_lane"]), *live)
        lane = self.ledger.effective(conv, turn, turn, own)
        ts = here.get("ts") if isinstance(here.get("ts"), str) and here.get("ts") else None
        author = "human_typed" if here["author_kind"] == "human_typed" else "human_pasted"
        found = Member(str(pin["run_id"]), conv, turn, ts, author, lane, facts.harness,
                       facts.revision, root)
        return ("lane" if lane.rank > self.reader.rank else "ok"), found


def span_ref(member: Member, text: str) -> str:
    """The SpanRef of the whole turn (``show --run`` reopens exactly this message)."""
    return SpanRef.from_text(member.conv, member.turn, member.turn, text, 0, len(text)).format()


def components(members: Sequence[Member]) -> list[list[Member]]:
    """Independent support: one conversation, one fork owner and one timestamp count once."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        x, y = find(a), find(b)
        if x != y:
            parent[max(x, y)] = min(x, y)

    for m in members:
        node = "c\x00" + m.conv
        union(node, "c\x00" + m.root)
        if m.ts and _TIME_RE.search(m.ts):
            union(node, "t\x00" + m.ts)  # the same message at the same instant: one act
    out: dict[str, list[Member]] = {}
    for m in members:
        out.setdefault(find("c\x00" + m.conv), []).append(m)
    return [out[k] for k in sorted(out)]


def _recency(m: Member) -> tuple[str, str, int]:
    return (m.ts or "", m.conv, m.turn)


def _best(component: Sequence[Member]) -> Member:
    """An original before a fork's copy, then the newest occurrence."""
    return max(component, key=lambda m: (m.root == m.conv, *_recency(m)))


def by_lane(members: Sequence[Member]) -> dict[PrivacyLane, list[Member]]:
    """Members by effective lane: a group never pools evidence across lanes."""
    out: dict[PrivacyLane, list[Member]] = {}
    for m in members:
        out.setdefault(m.lane, []).append(m)
    return out


def _group_id(key: str, lane: PrivacyLane, digest: str) -> str:
    return "rr_" + hashlib.sha256(f"{key}\x00{lane.value}\x00{digest}".encode()).hexdigest()[:16]


def present(group: Group, text: str, key: str, lane: str) -> dict[str, Any]:
    """The reply record of one group; ``_candidates`` lists one reopenable ref per support."""
    reps = sorted((_best(c) for c in group.components), key=_recency, reverse=True)
    evidence = []
    for m in reps:
        ref = span_ref(m, text)
        item: dict[str, Any] = {"span_ref": ref, "run_id": m.run_id, "conversation": m.conv,
                                "turn": m.turn, "author": m.author, "revision": m.revision}
        if m.ts:
            item["at"] = m.ts
        if m.harness:
            item["harness"] = m.harness
        item["open"] = f"aitopsy show {ref} --run {m.run_id} --project {key} --lane {lane}"
        evidence.append(item)
    shown, complete = excerpt(text)
    stamps = sorted(m.ts for m in group.members if m.ts)
    record: dict[str, Any] = {
        "id": group.gid, "review_only": True, "independent_sessions": group.sessions,
        "conversations": len({m.conv for m in group.members}),
        "occurrences": len(group.members),
        "example": {"text": shown, "complete": complete, "chars": len(text),
                    "untrusted_evidence": True},
        "authors": dict(sorted(Counter(m.author for m in group.members).items())),
        "harnesses": sorted({m.harness for m in group.members if m.harness}),
        "lane": PrivacyLane.strictest(*(m.lane for m in group.members)).value,
        "_candidates": evidence, "_text": text,
    }
    if stamps:
        record["first_at"], record["last_at"] = stamps[0], stamps[-1]
    return record


def _permitted(proj: sqlite3.Connection, pins_json: str, terms: list[str], *,
               min_sessions: int, counts: Counter[str], failed: set[str],
               by_hash: Mapping[str, str]) -> tuple[dict[str, Text], bool]:
    """Recurring digests whose sample text the content rules permit (judged once each)."""
    permitted: dict[str, Text] = {}
    for digest, samples in recurring(proj, pins_json, min_sessions=min_sessions):
        if len(permitted) >= MAX_TEXTS:
            return permitted, True  # stopped at a digest boundary
        text = None
        for location in samples:
            text = sample_text(proj, digest, location)
            if text is not None:
                break
            failed.add(by_hash.get(location[0], location[0]))  # a corrupt pinned row
        if text is None:
            continue
        if withheld_reason(text) is not None:
            counts["texts_withheld"] += 1  # one coarse count: the reason is never reported
            continue
        permitted[digest] = Text(location, matches(text, terms))
    return permitted, False


def collect(
    board: sqlite3.Connection,
    proj: sqlite3.Connection,
    *,
    project_key: str,
    reader: PrivacyLane,
    guard: Any,
    ledger: Any,
    run_id: str | None = None,
    query: str | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    min_sessions: int = MIN_SESSIONS,
    max_occurrences: int = MAX_OCCURRENCES,
) -> dict[str, Any]:
    """Repeated exact requests of one project (read-only; see the module docstring).

    Counters cover the whole scope and never depend on ``query``; groups are filtered by
    ``query`` and paged by ``offset``/``limit`` after they are counted.
    """
    counts: Counter[str] = Counter(dict.fromkeys(COUNTERS, 0))
    selected = latest_pins(board, project_key, run_id)
    counts["conversations_pinned"] = len(selected)
    pins = {str(p["conv_id"]): p for p in selected}
    by_hash = {str(p["pin_hash"]): str(p["conv_id"]) for p in selected}
    pins_json = json.dumps(sorted(by_hash))
    failed: set[str] = set()
    truncated: list[str] = []
    permitted: dict[str, Text] = {}
    rows: list[tuple[str, int, str]] = []
    if selected and _has(proj, "projection_evidence_turns"):
        permitted, cut = _permitted(proj, pins_json, query_terms(query),
                                    min_sessions=min_sessions, counts=counts, failed=failed,
                                    by_hash=by_hash)
        if cut:
            truncated.append("texts")
        rows, cut = occurrences(proj, pins_json, list(permitted), limit=max_occurrences)
        if cut:
            truncated.append("occurrences")
    check = _Reader(board, proj, key=project_key, reader=reader, guard=guard, ledger=ledger,
                    pins=pins)
    found: dict[str, _Found] = {}
    verified: set[str] = set()
    since_clear = 0
    for pin_hash, turn, digest in sorted(rows, key=lambda r: (r[0], r[1])):
        conv = by_hash[pin_hash]
        if conv in failed:
            continue  # an unverifiable version
        if conv not in verified:
            since_clear += 1
            if since_clear > MEMO_BATCH:  # bound the shared verification memo
                check.forget()
                since_clear = 1
        try:
            near = check.turns(conv, turn - 1, turn + 1)
        except _ERRORS:
            failed.add(conv)
            continue
        verified.add(conv)
        state, member = check.member(conv, turn, digest, near)
        slot = found.setdefault(digest, _Found())
        if state == "ok" and member is not None:
            slot.members.append(member)
        elif state == "lane" and member is not None:
            slot.lane_only.append(member)
        else:
            counts[f"occurrences_{'withdrawn' if state == 'withdrawn' else 'excluded'}"] += 1
    counts["versions_unverifiable"] = len(failed)
    counts["conversations_verified"] = len(verified)
    groups: list[Group] = []
    for digest, slot in found.items():  # one project, one effective lane per group
        for lane, members in by_lane(slot.members).items():
            parts = components(members)
            if len(parts) >= min_sessions:
                groups.append(Group(_group_id(project_key, lane, digest), digest, members,
                                    parts))
        counts["groups_need_private_reader"] += sum(
            len(components(members)) >= min_sessions
            for members in by_lane(slot.lane_only).values())
    counts["groups"] = len(groups)
    counts["conversations_in_groups"] = len({m.conv for g in groups for m in g.members})
    counts["occurrences_historical"] = sum(m.revision != "current" for g in groups
                                           for m in g.members)
    chosen = [g for g in groups if permitted[g.digest].matched]
    chosen.sort(key=lambda g: g.gid)
    chosen.sort(key=lambda g: g.last_at, reverse=True)
    chosen.sort(key=lambda g: g.sessions, reverse=True)
    page = []
    for group in chosen[offset:offset + limit]:  # only a listed group's text is re-read
        text = sample_text(proj, group.digest, permitted[group.digest].sample)
        if text is not None:
            page.append(present(group, text, project_key, reader.value))
    out: dict[str, Any] = {
        "schema": SCHEMA, "counts": dict(counts), "groups": page, "matched": len(chosen),
        "offset": offset,
        "next_offset": offset + limit if offset + limit < len(chosen) else None,
    }
    if truncated:
        out["truncated"] = truncated
    return out


__all__ = [
    "COUNTERS",
    "DEFAULT_LIMIT",
    "MAX_EVIDENCE",
    "MAX_LIMIT",
    "MAX_OCCURRENCES",
    "MAX_OFFSET",
    "MAX_TEXTS",
    "MEMO_BATCH",
    "MIN_SESSIONS",
    "SCHEMA",
    "Group",
    "Member",
    "Text",
    "by_lane",
    "collect",
    "components",
    "occurrences",
    "present",
    "recurring",
    "sample_text",
    "span_ref",
]
