"""Short source observations of one scope, cited or not by the mapper (``review-signals``).

The mapper may cite one fact of a turn and miss three other decisions in it; a rendered
slice of a long message may never show its middle at all; and a web archive can be fully
processed yet expose nothing searchable, because an export never claims a project. This
module lets the owner review what the frozen evidence visibly says, sentence by sentence,
read-only and locally. Every observation is an *unverified, possibly obsolete source
observation*: nothing is promoted, proposed, delivered, written or run.

**Scope** (:class:`Scope`). One named project compartment (bound exactly like
``aitopsy lessons``), one verified web archive, or one native store's unbound
conversations (:mod:`aitopsy.utilization.signal_sources`). For each conversation the newest
pinned version is read (``--run``: exactly that run's pins), so a conversation revision
pinned by several runs is examined once. Every version is digest-verified and bound to its
board row (:func:`aitopsy.evidence.projection_history.load_pin`); live text never stands in
for a pin, and a conversation whose board row or live projection moved to another
compartment is skipped as stale.

**Visibility** mirrors ``aitopsy show SPAN --run RUN --project KEY --lane LANE``: only whole
visible prose turns of a known author (``human_typed``, ``human_pasted``, ``assistant``,
each with the trust tier its author implies) are read; reasoning, ``meta``, hidden,
truncated, diff, tool calls and results, injected, system and peer text, unknown roles and
text that rode along with a tool block are never read. A turn the normalizer stored as
``code`` (it holds three backticks somewhere) passes every one of these checks first and is
then read *outside* its fenced, indented and unclear code only
(:mod:`aitopsy.utilization.signal_mask`), at exact offsets; a turn of code alone yields
nothing, and the stored kind is never changed. Current withdrawals apply to
history: a suppressed conversation, range, exact ref or digest, a turn a suppressed
decision or document cites, a turn holding the full text of a withdrawn turn of the same
conversation (current or of the version read; a conversation whose withdrawn text cannot be
proven is not read: :mod:`aitopsy.evidence.withdrawn_repeats`), a fork's withdrawn
owner, restricted workspaces and tool paths. The effective lane joins the pinned and live
lanes, the decision floors and the personal-statement rule (judged on the complete turn,
code included, and once more on its text outside code and markup); an unknown compartment
is private, and there a turn with personal or identity content is withheld entirely.

**Units and coverage.** :mod:`aitopsy.utilization.signal_text` cuts each turn into exact
sentences and lines and classifies them. An observation is ``cited`` when the verified
``SpanRef`` of a Map candidate of the same run -- or, without ``--run``, of a run that froze
the same source revision of that conversation in the same compartment -- covers every word
character of the observation's own excerpt in the same turn (each ref is re-verified
against the selected version's text). A citation of another sentence of the turn, a
candidate of another revision or compartment, and a ref whose digest does not verify never
count. ``cited`` says only that the mapper pointed at these words: it never means
delivered, verified or true.

**Cost.** Conversations are read one at a time in a fixed order (newest conversation
first, then by id; within one, turn and offset order). A page stops reading as soon as one
item beyond it is found; ``--limit 0`` reads every selected conversation once for its
counters. Memory is one conversation plus the page and one compact row per selected
conversation; lookups are per conversation and use the board's indexes (events, ledger,
candidates by ``span_ref`` prefix, occurrences), never per observation.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import shlex
import sqlite3
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.authorship import peer_marker
from aitopsy.evidence.projection_history import check_binding, load_pin, pin_row
from aitopsy.mcp.guard import HUMAN_AUTHORS, hidden_turn, parse_ref, personal_turn
from aitopsy.policy.restricted import TOOL_PATH_SHARE
from aitopsy.policy.taint import lane_of
from aitopsy.utilization.eligibility import machine_boilerplate
from aitopsy.utilization.signal_mask import blanked
from aitopsy.utilization.signal_sources import (
    EXCLUDED_STATES,
    NATIVE_ADAPTERS,
    StoreScope,
    foreign_members,
    recorded_workspace,
    snapshot_store,
)
from aitopsy.utilization.signal_text import (
    CATEGORIES,
    SKIPS,
    WITHHOLDS,
    Reading,
    identity_text,
    judge,
    matches,
    read,
)

SCHEMA = "review-signals.v1"
DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_OFFSET = 1_000_000
MAX_TURN_CHARS = 2_000_000  # a longer turn is counted (turns_oversized), never read
COVERAGES = ("all", "cited", "uncited")
_PROSE = {"human_typed": "TRUSTED_USER", "human_pasted": "UNTRUSTED_TOOL_OR_WEB",
          "assistant": "PEER_AGENT"}
_TOOLS = frozenset({"tool_call", "tool_result"})
_OTHER = frozenset({"harness_injected", "system", "peer_agent"})
_FLAGS = ("hidden", "truncated", "is_meta")
_READ_KINDS = frozenset({"text", "code"})  # code: read outside its code only
_HARNESS_RE = re.compile(r"[a-z0-9_.-]{1,40}")
_WORD_CHAR = re.compile(r"\w")
_ERRORS = (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error)

CONVERSATION_COUNTERS = (
    "conversations_in_scope", "conversations_examined", "conversations_withdrawn",
    "conversations_excluded", "conversations_stale", "conversations_mixed",
    "versions_unverifiable", "versions_changed",
)
TURN_COUNTERS = (
    "turns_examined", "turns_hidden", "turns_code", "turns_tool", "turns_other_author",
    "turns_unknown_role", "turns_mixed", "turns_markup", "turns_withdrawn", "turns_copied",
    "turns_lane", "turns_personal", "turns_identity", "turns_oversized", "turns_code_prose",
    "turns_code_unclear",
)
UNIT_COUNTERS = (
    "units_examined", "units_repeated", *(f"skipped_{s}" for s in SKIPS),
    *(f"withheld_{w}" for w in WITHHOLDS), "withheld_withdrawn",
)
OBSERVATION_COUNTERS = (
    "observations", "observations_cited", "observations_uncited", "observations_partial",
    *(f"category_{c}" for c in CATEGORIES), "citations_verified", "citations_unverified",
)
COUNTERS: tuple[str, ...] = (*CONVERSATION_COUNTERS, *TURN_COUNTERS, *UNIT_COUNTERS,
                             *OBSERVATION_COUNTERS)


@dataclass(frozen=True, slots=True)
class Scope:
    """One compartment and one reader lane (``store`` set for a store scope)."""

    key: str
    reader: PrivacyLane
    run_id: str | None = None
    store: StoreScope | None = None


@dataclass(frozen=True, slots=True)
class Filters:
    terms: tuple[str, ...] = ()
    coverage: str = "all"
    category: str | None = None


@dataclass(frozen=True, slots=True)
class Selected:
    """The pinned version read for one conversation, and the runs that froze it."""

    conv: str
    run_id: str
    pin_hash: str
    revision: str
    lane: str
    turn_count: int
    runs: tuple[str, ...]
    recency: str


@dataclass(frozen=True, slots=True)
class Observation:
    conv: str
    run_id: str
    pin_hash: str
    turn: int
    start: int
    end: int
    text: str
    author: str
    category: str
    cue: str
    coverage: str
    overlap: str
    lane: PrivacyLane
    revision: str
    ref: str
    at: str | None = None
    harness: str | None = None
    code: bool = False  # read outside the code of a turn stored as ``code``


@dataclass(slots=True)
class _Conv:
    state: str  # "" (readable), withdrawn, excluded, stale or mixed
    harness: str | None = None
    lineage: tuple[str, int] | None = None
    live: dict[int, tuple[PrivacyLane, str]] = field(default_factory=dict)


def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def _json(raw: Any) -> dict[str, Any]:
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


def select(board: sqlite3.Connection, scope: Scope) -> list[Selected]:
    """The newest pinned version of each conversation of the scope (or one run's pins).

    One pass over the scope's pins (ordered by conversation, newest run first). The runs
    that froze the same source revision of the conversation in this compartment may cite
    the selected version (each ref is still verified against its text); with ``--run`` only
    that run may. Sorted newest conversation first, then by id.
    """
    if not _has(board, "run_evidence_pins"):
        return []
    sql = ("SELECT p.conv_id, p.run_id, p.pin_hash, p.source_revision, p.privacy_lane, "
           "p.turn_count, COALESCE(c.ended_at, c.started_at, '') AS recency "
           "FROM run_evidence_pins p JOIN runs r ON r.run_id = p.run_id "
           "LEFT JOIN conversations c ON c.conv_id = p.conv_id WHERE p.project_key = ?")
    params: list[Any] = [scope.key]
    if scope.run_id is not None:
        sql += " AND p.run_id = ?"
        params.append(scope.run_id)
    out: list[Selected] = []
    current: list[sqlite3.Row] = []

    def flush() -> None:
        if current:
            head = current[0]
            runs = tuple(dict.fromkeys(str(r["run_id"]) for r in current
                                       if r["source_revision"] == head["source_revision"]))
            out.append(Selected(str(head["conv_id"]), str(head["run_id"]),
                                str(head["pin_hash"]), str(head["source_revision"]),
                                str(head["privacy_lane"]), int(head["turn_count"]), runs,
                                str(head["recency"] or "")))
            current.clear()

    for row in board.execute(sql + " ORDER BY p.conv_id, r.created_at DESC, p.run_id DESC",
                             params):
        if current and current[0]["conv_id"] != row["conv_id"]:
            flush()
        current.append(row)
    flush()
    out.sort(key=lambda s: s.conv)
    out.sort(key=lambda s: s.recency, reverse=True)
    return out


def _merged(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted, disjoint union of ``ranges`` (touching ranges are joined)."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def coverage(start: int, end: int, text: str, ranges: Sequence[tuple[int, int]]
             ) -> tuple[str, str]:
    """``("cited", "full")`` when the union of ``ranges`` covers every word character of
    ``text[start:end]``; else ``("uncited", "partial" | "none")``."""
    spans = sorted((a, b) for a, b in ranges if a < end and b > start)
    if not spans:
        return "uncited", "none"
    cursor = start
    for a, b in spans:
        if a > cursor and _WORD_CHAR.search(text, cursor, min(a, end)):
            return "uncited", "partial"
        cursor = max(cursor, b)
        if cursor >= end:
            break
    if cursor < end and _WORD_CHAR.search(text, cursor, end):
        return "uncited", "partial"
    return "cited", "full"


def open_command(ref: str, run_id: str, key: str, lane: str) -> str:
    """The exact, shell-quoted ``aitopsy show`` command that reopens one excerpt."""
    return shlex.join(["aitopsy", "show", ref, "--run", run_id, "--project", key,
                       "--lane", lane])


class Review:
    """Read-only review of one scope (see the module docstring)."""

    def __init__(self, board: sqlite3.Connection, proj: sqlite3.Connection, scope: Scope, *,
                 guard: Any, ledger: Any, matcher: Any) -> None:
        self.board, self.proj, self.scope = board, proj, scope
        self.guard, self.ledger, self.matcher = guard, ledger, matcher
        self.counts: Counter[str] = Counter(dict.fromkeys(COUNTERS, 0))
        self.selected = select(board, scope)
        self.by_conv = {s.conv: s for s in self.selected}
        self.counts["conversations_in_scope"] = len(self.selected)
        self._states: dict[str, _Conv] = {}
        self._adapters: dict[str, str | None] = {}
        self._cols = {str(r[1]) for r in board.execute("PRAGMA table_info(conversations)")}
        self._event_cols = {str(r[1]) for r in board.execute("PRAGMA table_info(events)")}
        self._members = _has(board, "source_chat_members")
        self._occurrences = _has(board, "occurrences")
        self._candidates = _has(board, "candidates")
        self._cited_blocks: dict[str, list[tuple[int, int]]] = {}
        for raw in getattr(guard.index, "span_refs", ()):  # a suppressed citation's turns
            span = parse_ref(raw)
            if span is not None:
                self._cited_blocks.setdefault(span.conv_id, []).append(
                    (span.turn_start, span.turn_end))

    # -- conversation level --------------------------------------------------------------
    def _adapter(self, store_id: str) -> str | None:
        if store_id not in self._adapters:
            row = self.board.execute("SELECT adapter_id FROM source_stores WHERE store_id = ?",
                                     (store_id,)).fetchone()
            self._adapters[store_id] = str(row[0]) if row is not None else None
        return self._adapters[store_id]

    def _native(self, conv: str, store_id: str) -> bool:
        """Every store behind the conversation is a built-in local harness (no export or
        plugin may speak inside a named project)."""
        stores = {store_id}
        if self._members:
            stores.update(str(r[0]) for r in self.board.execute(
                "SELECT DISTINCT store_id FROM source_chat_members WHERE conv_id = ?", (conv,)))
        return all(self._adapter(s) in NATIVE_ADAPTERS for s in stores)

    def conversation(self, sel: Selected) -> _Conv:
        found = self._states.get(sel.conv)
        if found is None:
            try:
                found = self._load_conversation(sel)
            except sqlite3.Error:
                found = _Conv("stale")
            self._states[sel.conv] = found
        return found

    def _load_conversation(self, sel: Selected) -> _Conv:
        conv, scope, board = sel.conv, self.scope, self.board
        if self.guard.conversation_blocked(board, conv):
            return _Conv("withdrawn")
        harness = "harness" if "harness" in self._cols else "NULL AS harness"
        row = board.execute(f"SELECT store_id, project_key, {harness}, metadata_json "
                            "FROM conversations WHERE conv_id = ?", (conv,)).fetchone()
        if row is None or (row["project_key"] or None) != scope.key:
            return _Conv("stale")  # the conversation moved to another compartment
        meta = _json(row["metadata_json"])
        if isinstance(meta.get("duplicate"), dict):
            return _Conv("excluded")
        store = scope.store
        if store is None:
            if not self._native(conv, str(row["store_id"])):
                return _Conv("excluded")
        elif (str(row["store_id"]) != store.store_id
              or foreign_members(board, conv, store.store_id)
              or (store.unassigned and recorded_workspace(row["metadata_json"]))
              or snapshot_store(board, sel.revision) != store.store_id):
            return _Conv("mixed")  # recorded or frozen elsewhere, or merged across stores
        state = board.execute("SELECT state FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
                              (sel.run_id, conv)).fetchone()
        if state is None:
            return _Conv("stale")
        if str(state[0]) in EXCLUDED_STATES:
            return _Conv("excluded")
        live: dict[int, tuple[PrivacyLane, str]] = {}
        for idx, lane, project, revision in self.proj.execute(
                "SELECT turn_index, privacy_lane, project_id, source_revision "
                "FROM projection_turns WHERE conv_id = ?", (conv,)):
            if (project or None) != scope.key:
                return _Conv("stale")  # live rows now belong to another compartment
            live[int(idx)] = (lane_of(lane), str(revision))
        value = str(row["harness"] or "")
        return _Conv("", value if _HARNESS_RE.fullmatch(value) else None, _lineage(meta), live)

    def _slim(self, conv: str, facts: _Conv) -> None:
        """Keep only what later forks ask about a read conversation (bounded memory)."""
        self._states[conv] = _Conv(facts.state, facts.harness, facts.lineage)

    def reviewable(self) -> int:
        """Selected conversations whose metadata passes every check (no text is read)."""
        total = 0
        for sel in self.selected:
            facts = self.conversation(sel)
            self._slim(sel.conv, facts)
            if facts.state:
                continue
            row = pin_row(self.board, sel.run_id, sel.conv)
            total += row is not None and str(row["pin_hash"]) == sel.pin_hash
        return total

    # -- one conversation ------------------------------------------------------------------
    def _events(self, conv: str) -> dict[int, sqlite3.Row]:
        kind = "message_kind" if "message_kind" in self._event_cols else "'text' AS message_kind"
        meta = "meta_json" if "meta_json" in self._event_cols else "'{}' AS meta_json"
        return {int(r["turn_index"]): r for r in self.board.execute(
            f"SELECT event_id, turn_index, author_kind, {kind}, {meta}, text_hash FROM events "
            "WHERE conv_id = ?", (conv,))}

    def _mixed_events(self, conv: str) -> set[str]:
        """Events split out of a mixed native message (``#b<i>`` occurrence locators)."""
        if not self._occurrences:
            return set()
        return {str(r[0]) for r in self.board.execute(
            "SELECT DISTINCT event_id FROM occurrences WHERE conv_id = ? AND locator GLOB "
            "'*#b[0-9]*' AND event_id IS NOT NULL", (conv,))}

    def _citations(self, sel: Selected, turns: Mapping[int, Mapping[str, Any]]
                   ) -> dict[int, list[tuple[int, int]]]:
        """Per-turn ``[start, end)`` ranges of the verified candidate refs of this version."""
        out: dict[int, list[tuple[int, int]]] = {}
        if not self._candidates:
            return out
        runs = set(sel.runs)
        for run_id, project, raw in self.board.execute(
                "SELECT run_id, project_key, span_ref FROM candidates WHERE span_ref >= ? "
                "AND span_ref < ? AND conv_id = ?", (sel.conv + ":", sel.conv + ";", sel.conv)):
            if str(run_id) not in runs or (project or None) != self.scope.key:
                continue  # another run's version or another compartment never cites this one
            span = parse_ref(raw)
            texts = None
            if span is not None and span.conv_id == sel.conv:
                picked = [turns.get(i) for i in range(span.turn_start, span.turn_end + 1)]
                if all(t is not None for t in picked):
                    texts = [str(t["text"]) for t in picked if t is not None]
            if span is None or texts is None or not span.verify("\n".join(texts)):
                self.counts["citations_unverified"] += 1
                continue
            self.counts["citations_verified"] += 1
            offset = 0
            for i, text in zip(range(span.turn_start, span.turn_end + 1), texts, strict=True):
                a, b = max(span.char_start, offset), min(span.char_end, offset + len(text))
                if a < b:
                    out.setdefault(i, []).append((a - offset, b - offset))
                offset += len(text) + 1
        return {i: _merged(ranges) for i, ranges in out.items()}

    def _copied(self, sel: Selected, facts: _Conv, turns: Mapping[int, Mapping[str, Any]]
                ) -> tuple[int, bool]:
        """``(copied prefix length, owner withdrawn)`` of a kept fork.

        A leading turn is the owner's very turn while text digest, author and timestamp
        agree with the owner's selected version (the owner reports it once).
        """
        if facts.lineage is None:
            return 0, False
        owner, shared = facts.lineage
        if owner == sel.conv:
            return 0, False
        if self.guard.conversation_blocked(self.board, owner):
            return 0, True
        theirs = self.by_conv.get(owner)
        if theirs is None or self.conversation(theirs).state:
            return 0, False
        prints = {int(i): (h, ts, a) for i, h, ts, a in self.proj.execute(
            "SELECT turn_index, json_extract(turn_json, '$.text_hash'), "
            "json_extract(turn_json, '$.ts'), json_extract(turn_json, '$.author_kind') "
            "FROM projection_evidence_turns WHERE pin_hash = ? AND turn_index < ?",
            (theirs.pin_hash, shared))}
        copied = 0
        for idx in range(shared):
            mine = turns.get(idx)
            if mine is None or prints.get(idx) != (mine.get("text_hash"), mine.get("ts"),
                                                   mine.get("author_kind")):
                break
            copied = idx + 1
        return copied, False

    def _withdrawn_turn(self, conv: str, idx: int, digest: str, blocked: set[str],
                        owner: tuple[str, int] | None, owner_blocked: bool) -> bool:
        guard = self.guard
        if guard.turns_blocked(conv, idx, idx) or digest in blocked:
            return True
        if any(a <= idx <= b for a, b in self._cited_blocks.get(conv, ())):
            return True  # a suppressed decision or document cites this turn
        if owner is not None and idx < owner[1]:
            return owner_blocked or guard.turns_blocked(owner[0], idx, idx) or any(
                a <= idx <= b for a, b in self._cited_blocks.get(owner[0], ()))
        return False

    def observations(self, sel: Selected) -> Iterator[Observation]:
        """Eligible observations of one conversation (counters cover everything examined)."""
        counts, scope = self.counts, self.scope
        facts = self.conversation(sel)
        self._slim(sel.conv, facts)  # this call keeps the live rows; the cache does not
        if facts.state:
            counts[f"conversations_{facts.state}"] += 1
            return
        try:
            row = pin_row(self.board, sel.run_id, sel.conv)
            if row is None or str(row["pin_hash"]) != sel.pin_hash:
                raise KeyError(sel.conv)
            header, turns = load_pin(self.proj, sel.pin_hash)
            check_binding(header, row, sel.conv)
            if header.get("project_key") != scope.key:
                raise KeyError(sel.conv)
            events = self._events(sel.conv)
        except _ERRORS:
            counts["versions_unverifiable"] += 1
            return
        counts["conversations_examined"] += 1
        same = (len(facts.live) == sel.turn_count
                and {rev for _lane, rev in facts.live.values()} == {sel.revision})
        revision = "current" if same else "changed"
        counts["versions_changed"] += revision == "changed"
        calls = [str(t["text"]) for t in turns.values() if t.get("author_kind") == "tool_call"]
        if calls and self.matcher.tool_path_share(calls) >= TOOL_PATH_SHARE:
            counts["conversations_withdrawn"] += 1  # restricted tool paths (current policy)
            return
        mixed = self._mixed_events(sel.conv)
        blocked: set[str] = set()
        held = self.guard.repeats(self.board, sel.conv, self.proj)
        if held.refused:  # withdrawn text this board cannot prove: nothing of it is read
            counts["conversations_withdrawn"] += 1
            return
        if not held.empty:  # a withdrawn turn's full text, current or of this version
            version = held.version({i: str(t.get("text_hash") or "") for i, t in turns.items()})
            blocked = set(version.digests | version.cited_digests)
        copied, owner_blocked = self._copied(sel, facts, turns)
        citations = self._citations(sel, turns)
        pinned_lane = lane_of(sel.lane)
        seen: set[tuple[bool, str]] = set()  # (assistant?, excerpt) already decided
        for idx in range(sel.turn_count):
            turn = turns.get(idx)
            if turn is None:
                counts["turns_unknown_role"] += 1
                continue
            got = self._readable(sel, idx, turn, events.get(idx), mixed, blocked,
                                 facts.lineage, owner_blocked, copied)
            if got is None:
                continue
            text, code = got
            reading = read(text)  # every per-turn check above has already passed
            counts["turns_code_unclear"] += reading.mask.unclear is not None
            if code and not reading.outside:
                counts["turns_code"] += 1  # code alone: nothing outside its fences to read
                continue
            counts["turns_examined"] += 1
            counts["turns_code_prose"] += code
            yield from self._units(sel, idx, turn, text, reading, code, pinned_lane, revision,
                                   facts, citations, seen)

    def _readable(self, sel: Selected, idx: int, turn: Mapping[str, Any],
                  event: sqlite3.Row | None, mixed: set[str], blocked: set[str],
                  lineage: tuple[str, int] | None, owner_blocked: bool, copied: int
                  ) -> tuple[str, bool] | None:
        """``(text, stored as code)`` of a whole visible prose turn that may be read.

        A turn stored as ``code`` (prose with fenced code, or code alone) faces exactly the
        checks of any other prose turn; only a ``diff`` (a patch) is never read.
        """
        counts = self.counts
        author = str(turn.get("author_kind"))
        kind = str(turn.get("message_kind") or "text")
        if author in _TOOLS:
            counts["turns_tool"] += 1
            return None
        if author in _OTHER:
            counts["turns_other_author"] += 1
            return None
        if author not in _PROSE or turn.get("trust_tier") != _PROSE[author]:
            counts["turns_unknown_role"] += 1  # unknown role, or a trust its author never has
            return None
        meta = turn.get("meta") if isinstance(turn.get("meta"), Mapping) else {}
        if kind == "diff":
            counts["turns_code"] += 1  # a patch is never read
            return None
        if kind not in _READ_KINDS or any(meta.get(f) is True for f in _FLAGS):
            counts["turns_hidden"] += 1
            return None
        same = event is not None and (turn.get("event_id") is None
                                      or str(event["event_id"]) == str(turn.get("event_id")))
        if same and event is not None:
            if hidden_turn(event["message_kind"], event["meta_json"]):
                counts["turns_hidden"] += 1
                return None
            if str(event["author_kind"]) != author:
                counts["turns_unknown_role"] += 1  # the live record of this event disagrees
                return None
            if author in HUMAN_AUTHORS and str(event["event_id"]) in mixed:
                counts["turns_mixed"] += 1  # text riding along with a tool block
                return None
        text = str(turn.get("text") or "")
        if len(text) > MAX_TURN_CHARS:
            counts["turns_oversized"] += 1
            return None
        if self._withdrawn_turn(sel.conv, idx, str(turn.get("text_hash") or ""), blocked,
                                lineage, owner_blocked):
            counts["turns_withdrawn"] += 1
            return None
        if idx < copied:
            counts["turns_copied"] += 1  # the fork's owner reports this very turn
            return None
        if author in HUMAN_AUTHORS and (machine_boilerplate(text) or peer_marker(text)):
            counts["turns_markup"] += 1  # machine-sent text on the user role
            return None
        return text, kind == "code"

    def _lane(self, sel: Selected, idx: int, text: str, reading: Reading, pinned: PrivacyLane,
              facts: _Conv) -> PrivacyLane | None:
        """The turn's effective lane for this reader (``None``: withheld, counted).

        The personal and identity rules read the complete turn -- its code included, as
        ``aitopsy show`` does -- and once more its text with code and markup blanked, so a
        statement a fence interrupts still makes the whole turn private.
        """
        counts, scope = self.counts, self.scope
        own = pinned
        if idx in facts.live:
            own = PrivacyLane.strictest(own, facts.live[idx][0])
        lane = self.ledger.effective(sel.conv, idx, idx, own)
        ranges = reading.mask.ranges
        view = blanked(text, ranges) if ranges else None
        personal = personal_turn(text) or (view is not None and personal_turn(view))
        if scope.store is not None:
            if personal or identity_text(text) or (view is not None and identity_text(view)):
                counts["turns_identity"] += 1  # unknown provenance: identity text never shown
                return None
            lane = PrivacyLane.PRIVATE  # an unknown compartment is private-lane only
        elif personal:
            lane = PrivacyLane.PRIVATE
        if lane.rank > scope.reader.rank:
            counts["turns_lane"] += 1
            counts["turns_personal"] += personal
            return None
        return lane

    def _units(self, sel: Selected, idx: int, turn: Mapping[str, Any], text: str,
               reading: Reading, code: bool, pinned: PrivacyLane, revision: str,
               facts: _Conv, citations: Mapping[int, list[tuple[int, int]]],
               seen: set[tuple[bool, str]]) -> Iterator[Observation]:
        """Eligible units of one readable turn (``reading``: its units outside code).

        The turn-wide lane and identity rules (one scan of the complete turn) run once, at
        the turn's first eligible unit: a turn without any observation costs no such scan.
        A turn withheld by them adds nothing to the repeated-text memory, so the same words
        in a turn this reader may see are still reported there.
        """
        counts = self.counts
        author = str(turn["author_kind"])
        for reason, n in reading.skipped.items():
            counts[f"skipped_{reason}"] += n
        ts = turn.get("ts") if isinstance(turn.get("ts"), str) and turn.get("ts") else None
        cited = citations.get(idx, [])  # merged and sorted: a binary search per unit
        cited_ends = [b for _a, b in cited]
        lane: PrivacyLane | None = None
        for unit in reading.units:
            counts["units_examined"] += 1
            excerpt = text[unit.start:unit.end]
            key = (author == "assistant", excerpt)
            if key in seen:
                counts["units_repeated"] += 1  # the same words once per conversation version
                continue
            verdict = judge(excerpt, author=author, matcher=self.matcher)
            if verdict.skip is not None:
                seen.add(key)
                counts[f"skipped_{verdict.skip}"] += 1
                continue
            if verdict.withhold is not None or verdict.category is None:
                seen.add(key)
                counts[f"withheld_{verdict.withhold or 'secret'}"] += 1
                continue
            if lane is None:
                lane = self._lane(sel, idx, text, reading, pinned, facts)
                if lane is None:
                    return  # the whole turn is withheld from this reader (counted once)
            seen.add(key)
            ref = SpanRef.from_text(sel.conv, idx, idx, text, unit.start, unit.end).format()
            if self.guard.index.blocks_evidence([ref]):
                counts["withheld_withdrawn"] += 1
                continue
            at = bisect.bisect_right(cited_ends, unit.start)
            near = []
            while at < len(cited) and cited[at][0] < unit.end:
                near.append(cited[at])
                at += 1
            cover, overlap = coverage(unit.start, unit.end, text, near)
            counts["observations"] += 1
            counts[f"observations_{cover}"] += 1
            counts["observations_partial"] += overlap == "partial"
            counts[f"category_{verdict.category}"] += 1
            yield Observation(sel.conv, sel.run_id, sel.pin_hash, idx, unit.start, unit.end,
                              excerpt, author, verdict.category, verdict.cue or "none", cover,
                              overlap, lane, revision, ref, ts, facts.harness, code)

    # -- pages and counts --------------------------------------------------------------------
    @staticmethod
    def wanted(obs: Observation, filters: Filters) -> bool:
        if filters.coverage != "all" and obs.coverage != filters.coverage:
            return False
        if filters.category is not None and obs.category != filters.category:
            return False
        return matches(obs.text, list(filters.terms))

    def run(self, filters: Filters, *, limit: int, offset: int) -> dict[str, Any]:
        """One page (``limit > 0``: stops one item past it) or the full counters (``0``)."""
        matched = 0
        tally: Counter[str] = Counter()
        page: list[Observation] = []
        more = False
        examined = 0
        for sel in self.selected:
            examined += 1
            for obs in self.observations(sel):
                if not self.wanted(obs, filters):
                    continue
                if limit and matched >= offset + limit:
                    more = True
                    break
                if limit and matched >= offset:
                    page.append(obs)
                matched += 1
                tally[obs.coverage] += 1
                tally[f"category_{obs.category}"] += 1
            if more:
                break
        complete = not more and examined == len(self.selected)
        return {"page": page, "matched": matched, "tally": tally, "more": more,
                "examined": examined, "complete": complete}


def item(obs: Observation, key: str, reader: PrivacyLane) -> dict[str, Any]:
    """The reply record of one observation (``open`` reopens exactly ``text``)."""
    digest = hashlib.sha256(
        f"{key}\x00{obs.conv}\x00{obs.pin_hash}\x00{obs.turn}\x00{obs.start}\x00{obs.end}"
        .encode()).hexdigest()[:16]
    out: dict[str, Any] = {
        "id": f"rs_{digest}", "text": obs.text, "chars": len(obs.text),
        "untrusted_evidence": True, "review_only": True, "author": obs.author,
        "category": obs.category, "cue": obs.cue, "coverage": obs.coverage,
        "run_id": obs.run_id, "conversation": obs.conv, "turn": obs.turn,
        "revision": obs.revision, "lane": obs.lane.value, "span_ref": obs.ref,
        "open": open_command(obs.ref, obs.run_id, key, reader.value),
    }
    if obs.coverage == "uncited":
        out["cited_overlap"] = obs.overlap
    if obs.category in ("reported_failure", "reported_success"):
        out["status"] = "reported_unverified"
    if obs.at:
        out["at"] = obs.at
    if obs.harness:
        out["harness"] = obs.harness
    if obs.code:
        out["outside_code"] = True
    return out


__all__ = [
    "COUNTERS",
    "COVERAGES",
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "MAX_OFFSET",
    "MAX_TURN_CHARS",
    "SCHEMA",
    "Filters",
    "Observation",
    "Review",
    "Scope",
    "Selected",
    "coverage",
    "item",
    "open_command",
    "select",
]
