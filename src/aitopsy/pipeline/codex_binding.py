"""Workspace, origin and ownership of Codex chats that cannot state their own.

``~/.codex/history.jsonl`` only records the prompts a user typed, keyed by session id;
the workspace (``cwd``) of that session lives in its rollout (``session_meta`` /
``turn_context``) and in the state index (``threads.cwd``). Without a binding every
history chat lands in the store-wide ``__unknown__:<store>`` compartment.

:class:`CodexWorkspaceBinder` collects the workspaces this ingest observes for each
session (rollouts ``<uuid>``, index rows ``thread:<uuid>``) plus those recorded by
earlier runs on the board, and binds a history chat to its session's workspace only
when it is unambiguous (exactly one workspace), not restricted, and the chat is *new*
to the board -- a historical ``conversations.project_key`` is never rewritten.
Conflicting or restricted workspaces stay isolated; a restricted one is still recorded
as the chat's workspace so the ``T0e`` triage gate excludes the chat.

**The thread-history database** (:mod:`aitopsy.sources.codex_history`) is read as an
island and as the last resort. It records neither where a thread ran nor how it was
started, and another store may hold the same thread: a rollout file, a wrapper chat of
another harness (a T3 Code thread), the prompt log.

*One owner for life.* ``codex_thread_claims`` holds one row per provider thread id
(case-folded), written once and never changed. The owner is ``other`` as soon as any run
sees a rollout chat of the thread in any Codex store, a ``wrapper`` link to it from a chat
of another harness, a provider session id naming it, or evidence the board already holds
for it (found by the session's recorded identities and, on a board older than this rule,
by the wrapper links of its recorded snapshots). No thread-history chat of such a thread
is ever read. Otherwise the first thread-history chat that passes every check below
becomes the owner (``history`` and its raw conversation id): another history database
listing the thread never takes over, not even when the owner's database is gone.

*Admission.* A thread-history chat is read only when it owns the thread, every known Codex
store that still exists is staged in this run and every staged state index could be read,
the indexes name exactly one workspace for the thread and it is not restricted, and the
board does not hold the chat under another project. The first admission of a thread
further needs the whole picture: every store of another harness that can wrap a Codex
thread and that the board holds evidence from staged, no failed snapshot or link
extraction of such a store, no truncated discovery, and the wrapper links of an older
board recovered. Anything else withholds the chat for a reason of :data:`REASONS`.
A known store counts as missing while its path exists and it is not staged (left out by a
selector or an exclusion, locked, or in a layout the reader does not support). A store
whose path is gone does not: the board and its recorded snapshots are all that is left of
it. A store of another harness the board never read anything from cannot hold a chat that
was ever evidence, so it is not waited for; when it is read one day, its chats are late
arrivals.

*Bindings that cannot be read.* A store of another harness whose wrapper links cannot be
read stays on record as outstanding until they can: no thread is admitted for the first
time, every run reads its links again, and while a history chat owns any thread the store
is not read at all. Of what the board already holds from it, only a chat that repeats,
word for word, a turn withdrawn from a history owner is closed (every turn it has is
withdrawn), an owner that repeats a turn withdrawn from a chat of the store is blocked,
and no owner may gain a turn that a chat closed this way holds: that is all an unreadable
binding could let through, and nothing else of the store is touched.

*Late arrivals.* A rollout or wrapper chat that turns up for a thread a history chat owns
is blocked (``codex_thread_blocks``): it is never read again, whatever its bindings later
say, and evidence the board already holds for it is withdrawn whole, or rewritten without
it when the conversation has other sources. When such a chat carried a withdrawal, the
history owner is blocked with it: neither copy may offer the withdrawn turn. A wrapper of
several sessions is withheld as a whole (``multi_session_conflict``); what only it held
is no longer available.

*The island.* A chat that is read enters normalization with no native id, provider
session id or link, alone in its batch, so no session grouping, duplicate, prefix, fork
or alias proof can tie it to another conversation, in either direction.

*The prompt log.* ``history.jsonl`` may hold the same typed prompt for the same session.
``codex_prompt_claims`` gives each such prompt to the store that recorded it first (the
history chat when both arrive together); the other store's copy is dropped before it is
normalized, so a withdrawal of the one can never be bypassed through the other. A prompt
is claimed only once the chat that brings it has its evidence on the board, and the claim
is written with the run's freeze: a chat that could not be recorded owns no prompt, a run
that never froze leaves no claim, and the other store's copy stays eligible. Two things
hold whatever was frozen. While the board holds a prompt from the thread's history owner,
frozen or not, the prompt log's copy is not read. And when a write that never froze is
undone, the turns that were withdrawn from it are claimed for the history chat for good,
so a prompt an operator withdrew there is never read from the prompt log instead.

*The same turn.* Wherever this rule asks whether two stores hold the same turn (a prompt
of the prompt log and of a history chat, a turn of a wrapper and of a history owner), a
recorded turn is known under the digest of its text as recorded and under the digest of
its words: the projected text with compatibility forms folded together, format marks
dropped, case folded and every run of blanks read as one space
(:meth:`CodexWorkspaceBinder._turn_forms`, :func:`_canon`). An arriving turn is known
under the same digests of its text as written, with injected context and request tags
removed, and parameterized in each way a board may have done it (:func:`_recorded_forms`).
Blanks, case and invisible marks never make a second turn. Only turns a
user wrote count as prompts: an answer or a tool result that repeats the words of a
prompt is not that prompt.

*A withdrawal after a block.* A blocked chat is never read again, and its evidence can
still be withdrawn. Every run looks at the blocked chats again: one that carries a
withdrawal this rule did not record blocks the history owner of every thread it was ever
found to hold or wrap (``codex_thread_wraps``), exactly as a withdrawal it carried when it
was blocked does. A block this rule recorded as a precaution is taken over by a
withdrawal of the same range (:func:`aitopsy.board.suppressions.record_evidence`), so
such a withdrawal is never lost behind it.

A chat that is read is bound to the one indexed workspace, and its prompts get their
author from the thread's origin: the adapter emits a prompt as ``human_pasted`` and
pending; a ``subagent`` thread's prompt came from its parent agent and a headless
``exec`` run's from a script; a thread a person drives only loses the pending cap, and
the usual authorship rules decide. With no resolved origin the prompt stays
``human_pasted``. Rollout sessions are not reclassified.

**Receipts.** ``codex_thread_receipts`` keeps, per chat this rule decides on, how a frozen
run last settled it (read, empty, withheld, failed), the fingerprint of the facts that
decided it and the store's digest of its items. A receipt proves nothing by itself: it
is written with the run's freeze, and an incremental run settles the chat again when the
receipt is missing, when either value differs, or when a ``read`` receipt has no matching
evidence (:func:`aitopsy.pipeline.delta.codex_dependents`). Thread-history workspaces
never enter the pool the ``history.jsonl`` rule above draws on.

**Undoing a write that never froze.** A run replaces a chat's recorded conversation before
it freezes, and it may die in between. So right before a thread-history chat is written,
what the board and the projection record for it is kept (``codex_thread_undo``, with the
projected turns in the projection store: :func:`remember`), and the record is removed in
the transaction that freezes the run. A record that is still there when another run starts
is the trace of a run that never froze: before anything is decided, the recorded state is
put back on both sides, the frozen conversation with its project, its events and its
projection, or nothing at all when nothing had been settled. Withdrawals made in the
meantime are anchored again in the turns that come back
(:class:`~aitopsy.pipeline.withdrawal_refresh.RefreshGuard`). A run that may still be
running is left alone unless this run stages the same store. Evidence is therefore never
judged by a digest: what the board holds for a thread-history chat when a run decides on
it is what a run froze.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import posixpath
import re
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.domain.source import NativeChatRef, Snapshot, SnapshotMethod
from aitopsy.evidence.authorship import MessageEnvelope, classify, sha256_text
from aitopsy.evidence.normalization_types import RawConversation, RawTurn
from aitopsy.evidence.projection import TURN_COLUMNS, open_projection, put_turn_rows, turn_rows
from aitopsy.evidence.provenance import normalize_workspace_path, project_key_for_path
from aitopsy.policy.pii import sanitize
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.snapshot._common import content_matches
from aitopsy.sources._util import conv_id_for
from aitopsy.sources.codex_history import ITEMS, PENDING_ORIGIN
from aitopsy.sources.codex_state import INTERACTIVE_ORIGINS

CODEX = "codex"
HISTORY_PREFIX = "history:"
THREAD_PREFIX = "thread:"
INTERACTIVE = "interactive"
HISTORY_LOCATOR = f"{ITEMS}/"  # how every thread-history chat's locator starts
CLAIMS, BLOCKS, RECEIPTS = "codex_thread_claims", "codex_thread_blocks", "codex_thread_receipts"
PROMPTS, STATE = "codex_prompt_claims", "codex_thread_state"
UNDO = "codex_thread_undo"  # on the board: what a chat recorded before a run replaced it
WRAPS = "codex_thread_wraps"  # every thread a blocked chat was found to hold or wrap
# How the turns a user wrote are recorded (a prompt of the prompt log or of a history chat).
_PROMPT_AUTHORS = ("human_typed", "human_pasted", "harness_injected", "peer_agent")
UNDO_TURNS = "codex_undo_turns"  # in the projection store: its projected turns
_UNDO_TABLES = ("events", "occurrences", "episodes", "redaction_events")  # in insert order
_UNDO_SCHEMA = (
    f"CREATE TABLE IF NOT EXISTS {UNDO_TURNS} (event_id TEXT NOT NULL, conv_id TEXT NOT NULL, "
    "turn_index INTEGER NOT NULL, author_kind TEXT NOT NULL, message_kind TEXT NOT NULL, "
    "span_ref TEXT NOT NULL, project_id TEXT NOT NULL, privacy_lane TEXT NOT NULL, "
    "source_revision TEXT NOT NULL, policy_version TEXT NOT NULL, text TEXT NOT NULL, "
    "PRIMARY KEY (conv_id, turn_index))")
_TURN_COLS = ", ".join(TURN_COLUMNS)
HISTORY, OTHER, PROMPT_LOG = "history", "other", "prompt_log"
# Why a chat is withheld (``withheld:<reason>`` in the ledger): a closed set.
MISSING, CONFLICTING, RESTRICTED = "missing_workspace", "conflicting_workspace", \
    "restricted_workspace"
MOVED, INCOMPLETE = "moved_project", "incomplete_information"
COMPETING, MULTI = "competing_ownership", "multi_session_conflict"
REASONS = frozenset({MISSING, CONFLICTING, RESTRICTED, MOVED, INCOMPLETE, COMPETING, MULTI})
READ, EMPTY, WITHHELD, FAILED = "read", "empty", "withheld", "failed"
# The withdrawal recorded on evidence of a blocked chat (readers and workers honour it).
BLOCK_REASON, BLOCK_COHORT = "TIER0_COMPLIANCE", "codex-thread-owner"
SHIELD_COHORT = "codex-links-unread"  # held while a store's bindings could not be read
UNDO_COHORT = "codex-undo"  # a recorded state that could not be put back in full
LINKS_DONE = "recorded_links"
LINKS_UNREAD = "links_unread:"  # + store id: its wrapper links could not be read yet
# Thread origin -> the transport origin authorship already understands (evidence.authorship).
_TRANSPORT_ORIGIN = {"exec": "harness", "subagent": "subagent"}
_FACT_ERRORS = (sqlite3.Error, OSError, ValueError, KeyError, TypeError, AttributeError)
_FILE_THREAD = re.compile(r"(?i)([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\.jsonl(?:\.zst)?$")


def is_history_ref(locator: Any) -> bool:
    """The manifest entry of a thread-history chat (told by its locator, never its id)."""
    return str(locator or "").startswith(HISTORY_LOCATOR)


def chat_kind(native_id: Any, locator: Any) -> str:
    """Which Codex store a chat is from: ``history``, ``index``, ``prompts`` or ``rollout``.

    Told by its locator, which the store's own reader wrote, so a rollout whose header id
    happens to start with ``thread:`` or ``history:`` is still a rollout. The shape of the
    id decides only for a board row that records no locator.
    """
    loc, native = str(locator or ""), str(native_id or "")
    if loc.startswith(HISTORY_LOCATOR):
        return "history"
    if loc.startswith("threads/id="):
        return "index"
    if loc:
        return "prompts" if posixpath.basename(loc) == "history.jsonl" else "rollout"
    if native.startswith(HISTORY_PREFIX):
        return "prompts"
    return "index" if native.startswith(THREAD_PREFIX) else "rollout"


def has_history_owner(conn: sqlite3.Connection) -> bool:
    """Does any thread-history chat own a thread on this board?"""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (CLAIMS,)).fetchone() is None:
        return False
    return conn.execute(f"SELECT 1 FROM {CLAIMS} WHERE owner = ? LIMIT 1",
                        (HISTORY,)).fetchone() is not None


def thread_key(native_id: Any) -> str:
    """The identity of a provider thread: its id, case-folded."""
    return str(native_id or "").strip().casefold()


def _base(conv_id: str) -> str:
    return conv_id.split("~", 1)[0]


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """What to do with one chat: read it as bound, or withhold it for ``withhold``."""

    withhold: str = ""  # empty: read it
    workspace: str | None = None
    origin: str | None = None

    @property
    def outcome(self) -> str:
        """A fingerprint of every fact that decided the verdict (text-free)."""
        body = json.dumps([self.withhold, self.workspace, self.origin], separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]


def may_hold_thread(adapter_id: str, adapter: Any) -> bool:
    """Can a store of this harness hold a Codex thread or a chat that wraps one?"""
    return adapter_id == CODEX or callable(getattr(adapter, "links", None))


def session_of(native_id: str | None) -> str | None:
    text = str(native_id or "")
    for prefix in (HISTORY_PREFIX, THREAD_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):] or None
    return text or None


class CodexWorkspaceBinder:
    def __init__(self, conn: sqlite3.Connection, matcher: RestrictedMatcher, *,
                 adapters: Mapping[str, Any] | None = None,
                 projection: Path | None = None) -> None:
        self.conn = conn
        self.matcher = matcher
        self.adapters = adapters
        self.projection = projection  # the projection store, for undoing an unfrozen write
        self.observed: dict[str, set[str]] = defaultdict(set)
        self.held: list[RawConversation] = []
        self.stats: dict[str, int] = defaultdict(int)
        # -- the thread-history rule: what this run stages --
        self.index_workspaces: dict[str, set[str]] = defaultdict(set)
        self.origins: dict[str, set[str]] = defaultdict(set)
        self.staged_stores: set[str] = set()
        self.by_native: dict[tuple[str, str], str] = {}  # (store, native id) -> conv id
        self.history: dict[str, list[str]] = defaultdict(list)  # thread -> history chats
        self.history_chats: dict[str, str] = {}  # history chat -> thread
        self.rollouts: set[str] = set()  # threads a staged rollout chat holds
        self.assoc: dict[str, set[str]] = defaultdict(set)  # chat -> threads it holds or wraps
        self.wrapped: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        self.named: set[str] = set()  # threads an unreadable rollout file is named after
        # every store this run's discovery saw, staged or not: store -> (adapter, path, status)
        self.discovered: dict[str, tuple[str, str, str]] = {}
        self.problems: set[str] = set()  # why this run's picture is incomplete
        self.links_read: set[str] = set()  # stores whose wrapper links this run read
        self.links_failed: set[str] = set()  # ... and those it could not read
        self.refresh: set[str] = set()  # raw chats to read again without a blocked source
        # -- ... and what the board records --
        self.enabled = conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                                    (CLAIMS,)).fetchone() is not None
        self._claims: dict[str, tuple[str, str | None]] = {}
        self._blocks: dict[str, tuple[str, str]] = {}
        self._carried: set[str] = set()  # blocked chats whose evidence carried a withdrawal
        self._wraps: dict[str, set[str]] = defaultdict(set)  # blocked chat -> its threads
        # digests of turns withdrawn from chats of a store whose bindings cannot be read
        self._shielded: set[str] = set()
        # ... and of every turn of the chats of such a store that this rule has closed
        self._shield_held: set[str] = set()
        self._unread: set[str] = set()  # stores whose links are outstanding
        self._known: dict[str, tuple[str, str, str]] = {}
        self._evidence: dict[str, list[tuple[str, str | None]]] = {}  # raw chat -> canonical
        self._sources: dict[str, set[str]] = {}
        self._bare: dict[str, set[str]] = {}  # session id -> conversations recorded for it
        self._history_convs: set[str] = set()  # thread-history chats holding evidence
        self._read_stores: set[str] = set()  # stores the board holds evidence from
        self._withdrawn_whole: set[str] = set()  # conversations withdrawn as a whole
        self._registry: Mapping[str, Any] | None = None
        self._prompt_convs: dict[str, list[str]] = defaultdict(list)
        # prompts claimed in this run, written with its freeze: (thread, prompt) -> side
        self._taken: dict[tuple[str, str], str] = {}
        self._loaded = False
        self._reasons: dict[str, str | None] = {}
        self._capable: dict[str, bool] = {}

    # -- the history.jsonl rule ------------------------------------------------------------
    def observe(self, adapter_id: str, native_id: str | None, workspace: str | None) -> None:
        """Record a session's workspace seen on a rollout or ``threads`` index row."""
        if adapter_id != CODEX or not workspace or str(native_id or "").startswith(
            HISTORY_PREFIX
        ):
            return
        session = session_of(native_id)
        norm = normalize_workspace_path(workspace)
        if session and norm:
            self.observed[session].add(norm)

    def wants(self, adapter_id: str, raw: RawConversation) -> bool:
        return (adapter_id == CODEX and not raw.cwd
                and str(raw.native_id or "").startswith(HISTORY_PREFIX))

    def hold(self, raw: RawConversation) -> None:
        self.held.append(raw)

    def _board_workspaces(self, session: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT json_extract(c.metadata_json, '$.workspace_dir') FROM conversations c "
            "JOIN source_stores s ON s.store_id = c.store_id WHERE s.adapter_id = ? "
            "AND c.native_id IN (?, ?) "
            # a thread-history chat's workspace is an index fact and lends nothing here
            "AND (c.locator IS NULL OR substr(c.locator, 1, ?) <> ?)",
            (CODEX, session, f"{THREAD_PREFIX}{session}", len(HISTORY_LOCATOR),
             HISTORY_LOCATOR),
        ).fetchall()
        return {str(r[0]) for r in rows if isinstance(r[0], str) and r[0]}

    def _known_conv(self, conv_id: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM conversations WHERE conv_id = ?", (conv_id,)
        ).fetchone() is not None

    def bind(self, raw: RawConversation) -> tuple[RawConversation, str | None]:
        """``(raw, workspace to record)``; ``raw`` gains ``cwd`` only when safe to bind."""
        session = session_of(raw.native_id)
        if session is None:
            return raw, None
        workspaces = self.observed.get(session, set()) | self._board_workspaces(session)
        restricted = sorted(w for w in workspaces
                            if self.matcher.workspace_reason(w) is not None)
        if restricted:
            self.stats["restricted"] += 1
            return raw, restricted[0]  # recorded for the T0e gate; never bound
        if len(workspaces) != 1:
            self.stats["conflicting" if workspaces else "unobserved"] += 1
            return raw, None
        workspace = next(iter(workspaces))
        if self._known_conv(raw.conv_id):
            self.stats["historical_kept"] += 1
            return raw, None  # never rewrite an existing conversation's project_key
        self.stats["bound"] += 1
        return dataclasses.replace(raw, cwd=workspace), workspace

    def release(self) -> list[tuple[RawConversation, str | None]]:
        out = [self.bind(raw) for raw in self.held]
        self.held = []
        return out

    # -- the thread-history rule: what a run stages ------------------------------------------
    def stage(self, store_id: str) -> None:
        """Note a store whose closed snapshot and manifest this run holds."""
        self.staged_stores.add(store_id)

    def discover(self, store_id: str, adapter_id: str, path: Any, status: Any) -> None:
        """Note a store this run's discovery saw, whether or not it is then staged."""
        self.discovered[str(store_id)] = (str(adapter_id), str(path), str(status))

    def incomplete(self, why: str) -> None:
        """Note that this run cannot see everything (a failed snapshot, links, discovery)."""
        self.problems.add(why)

    def linked(self, store_id: str, ok: bool) -> None:
        """Note whether the wrapper links of a store could be read in this run."""
        (self.links_read if ok else self.links_failed).add(str(store_id))

    def learn(self, adapter_id: str, adapter: Any, snapshot: Any) -> None:
        """Workspace and origin of every thread row a staged state index lists."""
        facts_fn = getattr(adapter, "thread_facts", None)
        if adapter_id != CODEX or not callable(facts_fn):
            return
        try:
            facts = list(facts_fn(snapshot))
        except _FACT_ERRORS:
            self.stats["index_unreadable"] += 1
            self.problems.add("index")
            return
        for session, cwd, origin in facts:
            thread = thread_key(session)
            norm = normalize_workspace_path(cwd) if cwd else None
            if norm:
                self.index_workspaces[thread].add(norm)
            # a row whose origin cannot be read still counts: it makes the origin unresolved
            self.origins[thread].add(origin or "")

    def register(self, adapter_id: str, store_id: str, conv_id: str,
                 native_id: str | None, locator: Any) -> None:
        """Note one staged chat, so every copy of a thread in this run is known."""
        native = str(native_id or "")
        if not native:
            return
        self.by_native[(store_id, native)] = conv_id
        if adapter_id != CODEX:
            return
        kind = chat_kind(native, locator)
        if kind == "history":
            self.history[thread_key(native)].append(conv_id)
            self.history_chats[conv_id] = thread_key(native)
        elif kind == "rollout":  # a rollout session, in any Codex store, whatever its id
            self.rollouts.add(thread_key(native))
            self.assoc[conv_id].add(thread_key(native))

    def unreadable(self, adapter_id: str, item: Any) -> None:
        """Note a Codex file the manifest could not read: a rollout file still names its
        thread, and a thread with a rollout file is never read from the history database."""
        found = _FILE_THREAD.search(str(item or "")) if adapter_id == CODEX else None
        if found:
            self.named.add(thread_key(found[1]))

    def link(self, adapter_id: str, store_id: str, src_native: Any, dst_native: Any,
             kind: Any) -> None:
        """Note a ``wrapper`` link another harness declares (the state index wraps nothing)."""
        if adapter_id == CODEX or str(kind) != "wrapper" or not thread_key(dst_native):
            return
        self.wrapped[(adapter_id, store_id, str(src_native or ""))].add(thread_key(dst_native))

    def _raw_id(self, adapter_id: str, store_id: str, native: str) -> str:
        """The raw conversation id of a chat this run does not list (its binding is all
        the store still holds of it): what the board recorded its evidence under."""
        fn = getattr(self._adapter(adapter_id), "conv_id", None)
        if callable(fn):
            try:
                return str(fn(NativeChatRef(store_id, "", native, native)))
            except _FACT_ERRORS:
                pass
        return conv_id_for(adapter_id, native, store_id)

    # -- ... and what the board records ---------------------------------------------------
    def _load(self) -> None:
        """Claims, blocks, known stores and what the board holds evidence for (one pass)."""
        self._claims = {str(t): (str(o), None if c is None else str(c)) for t, o, c in
                        self.conn.execute(f"SELECT thread_id, owner, owner_conv_id FROM {CLAIMS}")}
        self._blocks, self._carried = {}, set()
        for conv, thread, reason, carried in self.conn.execute(
                f"SELECT conv_id, thread_id, reason, withdrawn FROM {BLOCKS}"):
            self._blocks[str(conv)] = (str(thread), str(reason))
            if carried:
                self._carried.add(str(conv))
        self._wraps = defaultdict(set)
        for conv, thread in self.conn.execute(f"SELECT conv_id, thread_id FROM {WRAPS}"):
            self._wraps[str(conv)].add(str(thread))
        self._unread = {str(r[0])[len(LINKS_UNREAD):] for r in self.conn.execute(
            f"SELECT key FROM {STATE} WHERE substr(key, 1, ?) = ?",
            (len(LINKS_UNREAD), LINKS_UNREAD))}
        self._known = {str(s): (str(a), str(p), str(st)) for s, a, p, st in self.conn.execute(
            "SELECT store_id, adapter_id, root_path, status FROM source_stores")}
        for store, seen in self.discovered.items():  # also one no run has recorded yet
            self._known.setdefault(store, seen)
        self._evidence, self._sources = {}, {}
        self._bare, self._history_convs, self._read_stores = {}, set(), set()
        self._withdrawn_whole = {str(r[0]) for r in self.conn.execute(
            "SELECT conv_id FROM evidence_suppressions WHERE turn_start = ?",
            (sup.WHOLE_CONVERSATION,))} if sup.has_suppressions(self.conn) else set()
        self._prompt_convs = defaultdict(list)
        for conv_id, store, native, locator, project, meta in self.conn.execute(
            "SELECT conv_id, store_id, native_id, locator, project_key, metadata_json "
            "FROM conversations WHERE turn_count > 0 ORDER BY conv_id"
        ):
            conv_id, native = str(conv_id), str(native or "")
            self._read_stores.add(str(store))
            try:
                found = json.loads(meta or "{}").get("source_conv_ids") or []
            except (ValueError, AttributeError):
                found = []
            sources = {str(x) for x in found if isinstance(x, str)} or {conv_id}
            self._sources[conv_id] = sources
            canonical = (conv_id, None if project is None else str(project))
            for raw in {conv_id, _base(conv_id), *sources}:
                self._evidence.setdefault(raw, []).append(canonical)
            codex = self._known.get(str(store), ("",))[0] == CODEX
            kind = chat_kind(native, locator) if codex else ""
            if kind == "history":
                self._history_convs.add(conv_id)
                continue  # a thread-history chat is never another copy of its own thread
            if kind == "prompts":
                self._prompt_convs[thread_key(session_of(native))].append(conv_id)
                continue
            if kind == "index":
                continue  # an index row is metadata
            # a session recorded under its own id, or a rollout chat under its native id
            for key in {thread_key(_base(conv_id)), *([thread_key(native)] if codex else [])}:
                self._bare.setdefault(key, set()).add(conv_id)
        self._loaded = True

    def _state(self, key: str) -> str | None:
        row = self.conn.execute(f"SELECT value FROM {STATE} WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def _adapter(self, adapter_id: str) -> Any:
        if self.adapters is not None and adapter_id in self.adapters:
            return self.adapters[adapter_id]
        if self._registry is None:
            from aitopsy.sources import discover_all  # local: the registry loads plugins

            try:
                self._registry = discover_all()
            except Exception:
                self._registry = {}
        return self._registry.get(adapter_id)

    def _links_of(self, adapter_id: str) -> bool:
        """Can chats of this harness declare a wrapper link to a Codex thread?"""
        if adapter_id not in self._capable:
            self._capable[adapter_id] = adapter_id != CODEX and callable(
                getattr(self._adapter(adapter_id), "links", None))
        return self._capable[adapter_id]

    def _missing(self, *, every: bool) -> bool:
        """Is a store that still exists absent from this run? (``every``: also the stores
        of harnesses that can wrap a Codex thread, as a first admission needs.)

        Only what this run's own discovery saw excuses a store: one it found empty, or one
        of another harness it found in a state no reader supports and that the board never
        read anything from. A status an earlier run recorded excuses nothing: the store may
        hold a rollout or a binding since.
        """
        for store, (adapter_id, path, _recorded) in self._known.items():
            if store in self.staged_stores:
                continue
            now = self.discovered.get(store, ("", "", ""))[2]
            if now == "EMPTY":
                continue
            if adapter_id != CODEX:
                if not (every and self._links_of(adapter_id)):
                    continue
                if now not in ("", "READY") and store not in self._read_stores:
                    continue  # never read, and unreadable now: nothing of it was evidence
            if os.path.exists(path):
                return True
        return False

    def _claim_other(self, thread: str) -> tuple[str, str | None]:
        if thread not in self._claims:
            self.conn.execute(
                f"INSERT OR IGNORE INTO {CLAIMS} (thread_id, owner, claimed_at) VALUES (?, ?, ?)",
                (thread, OTHER, utc_now_iso()))
            owner, conv = self.conn.execute(
                f"SELECT owner, owner_conv_id FROM {CLAIMS} WHERE thread_id = ?",
                (thread,)).fetchone()
            self._claims[thread] = (str(owner), None if conv is None else str(conv))
        return self._claims[thread]

    def _recorded_links(self) -> None:
        """Once per board: the wrapper links of every snapshot an older board recorded.

        A wrapper whose provider chat was absent recorded no edge, so its binding is only
        in a snapshot it was read from, and a later snapshot may no longer hold it. Until
        every recorded snapshot of every such store could be read, no thread-history chat
        is admitted for the first time. A store the board holds evidence from without the
        snapshot that evidence was read from can never be read in full: it keeps every
        first admission closed.
        """
        if self._state(LINKS_DONE) is not None:
            return
        complete = True
        for store, (adapter_id, _path, _status) in sorted(self._known.items()):
            if not self._links_of(adapter_id):
                continue
            if self.conn.execute(
                    "SELECT 1 FROM conversations c WHERE c.store_id = ? AND c.turn_count > 0 "
                    "AND NOT EXISTS (SELECT 1 FROM snapshots s WHERE s.snapshot_id = "
                    "c.snapshot_id AND s.store_id = c.store_id) LIMIT 1", (store,)).fetchone():
                # Evidence read from a snapshot the board no longer records: what that
                # snapshot bound cannot be read again, so nothing can say which thread
                # the chat wrapped.
                complete = False
                self.stats["recorded_links_unrecoverable"] += 1
            edges, whole = self._snapshot_links(store, adapter_id)
            complete = complete and whole
            for _src, thread in edges:
                self._claim_other(thread)
        if complete:
            self.conn.execute(f"INSERT OR IGNORE INTO {STATE} (key, value) VALUES (?, ?)",
                              (LINKS_DONE, utc_now_iso()))
        else:
            self.problems.add("recorded_links")

    def _snapshot_links(self, store: str, adapter_id: str
                        ) -> tuple[list[tuple[str, str]], bool]:
        """``(wrapper links, every snapshot read?)`` of all snapshots the board records for
        one store, each link as ``(native id of the wrapping chat, thread)``. A snapshot
        that is gone, or is not the file that was recorded, is not read."""
        adapter = self._adapter(adapter_id)
        rows = self.conn.execute(
            "SELECT snapshot_id, method, path, digest, size_bytes, created_at, "
            "quick_check_ok, watermark_json FROM snapshots WHERE store_id = ? "
            "ORDER BY created_at, snapshot_id", (store,)).fetchall()
        found: list[tuple[str, str]] = []
        whole = True
        for sid, method, path, digest, size, created, quick, mark in rows:
            try:
                if not os.path.exists(str(path)):
                    raise OSError("recorded snapshot is gone")
                if os.path.isfile(str(path)) and not content_matches(
                        str(path), int(size or 0), str(digest)):
                    # truncated or replaced, same size or not: it would read as other
                    # bindings than the ones that were recorded, or as none
                    raise OSError("recorded snapshot is not the file that was recorded")
                snap = Snapshot(str(sid), store, SnapshotMethod(str(method)), str(path),
                                str(digest), int(size or 0), str(created),
                                None if quick is None else bool(quick),
                                json.loads(mark or "{}"))
                links = list(adapter.links(snap) or [])
            except _FACT_ERRORS:
                whole = False
                self.stats["recorded_links_unreadable"] += 1
                continue
            for edge in links:
                if isinstance(edge, Mapping) and str(edge.get("kind")) == "wrapper":
                    thread = thread_key(edge.get("dst_native_id"))
                    if thread:
                        found.append((str(edge.get("src_native_id") or ""), thread))
        return found, whole

    def _other_evidence(self, thread: str, spellings: Iterable[str] = ()) -> bool:
        """Does the board hold evidence for ``thread`` read from anything but a blocked chat
        or a thread-history chat? (A session id it is recorded under, a rollout chat.)"""
        blocked = set(self._blocks)

        def live(canonical: str) -> bool:
            return not self._sources.get(canonical, {canonical}) <= blocked

        if any(live(c) for c in self._bare.get(thread, ())):
            return True
        for spelling in {thread, thread.upper(), *spellings}:
            for store, (adapter_id, _path, _status) in self._known.items():
                raw = conv_id_for(CODEX, spelling, store)
                if (adapter_id != CODEX or raw in self.history_chats
                        or raw in self._history_convs or raw in blocked):
                    continue
                if any(live(c) for c, _project in self._evidence.get(raw, ())):
                    return True
        return False

    def _block(self, conv_id: str, thread: str, reason: str, carried: bool = False) -> bool:
        if conv_id in self._blocks:
            return False
        self.conn.execute(
            f"INSERT OR IGNORE INTO {BLOCKS} (conv_id, thread_id, reason, blocked_at, "
            "withdrawn) VALUES (?, ?, ?, ?, ?)",
            (conv_id, thread, reason, utc_now_iso(), int(carried)))
        self._blocks[conv_id] = (thread, reason)
        if carried:
            self._carried.add(conv_id)
        self.stats["blocked"] += 1
        return True

    def _withdrawn(self, conv_id: str) -> bool:
        """Does any evidence recorded for this raw chat carry a withdrawal that this rule
        did not record itself?"""
        return any(self._own_withdrawals(canonical)
                   for canonical, _project in self._evidence.get(conv_id, ()))

    def _late(self) -> list[str]:
        """Blocked chats, other than thread-history owners, that carry a withdrawal now and
        did not when they were blocked."""
        owners = {conv for owner, conv in self._claims.values() if owner == HISTORY and conv}
        return [conv for conv in sorted(self._blocks)
                if conv not in self._carried and conv not in owners and self._withdrawn(conv)]

    def _late_withdrawals(self) -> None:
        """A withdrawal recorded on a chat after it was blocked reaches the history owner
        of every thread the chat was ever found to hold or wrap (module doc)."""
        for conv_id in self._late():
            self.conn.execute(f"UPDATE {BLOCKS} SET withdrawn = 1 WHERE conv_id = ?", (conv_id,))
            self._carried.add(conv_id)
            for thread in sorted({self._blocks[conv_id][0], *self._wraps.get(conv_id, ())}):
                owner, held = self._claims.get(thread) or ("", None)
                if owner == HISTORY and held and held != conv_id:
                    self._block(held, thread, COMPETING)

    def _associate(self, conv_id: str, threads: Iterable[str]) -> bool:
        """Record that ``conv_id`` holds or wraps ``threads``; ``True`` when it is blocked."""
        threads = {t for t in threads if t}
        owned = []
        for thread in sorted(threads):
            claim = self._claims.get(thread) or self._claim_other(thread)
            if claim[0] == HISTORY and claim[1] != conv_id:
                owned.append(thread)
        if not owned:
            return conv_id in self._blocks
        self.conn.executemany(  # kept for good: a binding may go away, a withdrawal come later
            f"INSERT OR IGNORE INTO {WRAPS} (conv_id, thread_id) VALUES (?, ?)",
            [(conv_id, thread) for thread in owned])
        self._wraps[conv_id].update(owned)
        # two declared destinations: a wrapper of several sessions
        reason = MULTI if len(threads) > 1 else COMPETING
        if conv_id not in self._blocks:  # (asked before this block withdraws its evidence)
            self._block(conv_id, owned[0], reason, self._withdrawn(conv_id))
        elif reason == MULTI and self._blocks[conv_id][1] != MULTI:
            # blocked for one thread, and now found to wrap another as well
            self.conn.execute(f"UPDATE {BLOCKS} SET reason = ? WHERE conv_id = ?",
                              (MULTI, conv_id))
            self._blocks[conv_id] = (self._blocks[conv_id][0], MULTI)
        for thread in owned if conv_id in self._carried else ():
            # Neither copy may offer what the other withdrew, now or when the owner grows:
            # which of its turns the withdrawal meant cannot be told for good, so the owner
            # of every thread the chat is found to wrap, now or later, is blocked with it.
            owner = self._claims[thread][1]
            if owner:
                self._block(owner, thread, COMPETING)
        return True

    def _quarantine(self) -> None:
        """Take evidence the board holds for a blocked chat away from readers and workers."""
        staged = set(self.by_native.values())
        done = {str(r[0]) for r in self.conn.execute(  # withdrawn by an earlier pass
            "SELECT conv_id FROM evidence_suppressions WHERE turn_start = ? AND cohort = ?",
            (sup.WHOLE_CONVERSATION, BLOCK_COHORT))} if sup.has_suppressions(self.conn) else set()
        for conv_id in sorted(self._blocks):
            for canonical, _project in self._evidence.get(conv_id, ()):
                if canonical in done:
                    continue  # its own withdrawal is no block to carry onto another copy
                others = self._sources.get(canonical, {canonical}) - set(self._blocks)
                elsewhere = others and all(
                    any(c != canonical and not self._sources.get(c, set()) & set(self._blocks)
                        for c, _p in self._evidence.get(o, ())) for o in others)
                if others and not elsewhere and others <= staged:
                    self.refresh.update(others)  # rewritten without the blocked chat
                    continue
                if elsewhere:  # its other sources live under another identity now
                    from aitopsy.pipeline.persist import carry_suppressions  # local: cycle

                    for other in others:
                        for target, _p in self._evidence.get(other, ()):
                            if target != canonical:
                                carry_suppressions(self.conn, canonical, target)
                if sup.record_evidence(self.conn, canonical, reason=BLOCK_REASON,
                                       cohort=BLOCK_COHORT):
                    self.stats["evidence_withdrawn"] += 1

    def settle(self) -> None:
        """Make the ownership facts of this run durable, before any chat is read.

        One writer transaction: what a run that never froze wrote for a thread-history
        chat is undone first (:meth:`_undo`), then recorded wrapper links (once), an
        ``other`` claim for every thread a staged rollout holds or a staged chat wraps and
        for every staged history thread the board already holds otherwise, a block for
        every late arrival, and the withdrawal of blocked evidence. Idempotent; a claim
        never changes.
        """
        if not self.enabled:
            return
        for (adapter_id, store, src), threads in sorted(self.wrapped.items()):
            # a binding of a chat this run does not list still names the chat the board
            # may hold evidence for
            conv_id = self.by_native.get((store, src)) or self._raw_id(adapter_id, store, src)
            self.assoc[conv_id].update(threads)
        self.wrapped.clear()
        self._load()
        if self._unread - self.links_read or self.links_failed:
            self.problems.add("links")  # a binding may exist that nobody could read
        if not self._owes_writes():
            return  # an unchanged run takes no writer lock
        with immediate(self.conn):
            self._undo()  # before anything is decided on what the board holds
            self._load()  # again, under the lock
            self._recorded_links()
            self._outstanding_links()
            for conv_id, threads in sorted(self.assoc.items()):
                self._associate(conv_id, threads)
            for thread in sorted(self.named):
                if thread not in self._claims:
                    self._claim_other(thread)
            for thread in sorted(self.history):
                if thread not in self._claims and self._other_evidence(thread):
                    self._claim_other(thread)
            self._late_withdrawals()
            self._quarantine()

    def _outstanding_links(self) -> None:
        """Keep a store whose wrapper links could not be read on record until they are.

        While it is, no thread-history chat is admitted for the first time, and a run
        reads the store's links again even when its snapshot is the one already proven.
        """
        for store in sorted(self.links_failed - self._unread):
            self.conn.execute(f"INSERT OR IGNORE INTO {STATE} (key, value) VALUES (?, ?)",
                              (LINKS_UNREAD + store, utc_now_iso()))
        back: set[str] = set()
        for store in sorted((self._unread & self.links_read) - self.links_failed):
            # Readable again. What the store bound while it could not be read is only in
            # the snapshots taken then, and the binding may be gone from the store since:
            # every recorded snapshot is read now, and until all of them could be, the
            # store stays outstanding.
            adapter_id = self._known.get(store, ("",))[0]
            edges, whole = self._snapshot_links(store, adapter_id)
            for src, thread in edges:
                conv_id = self.by_native.get((store, src)) or self._raw_id(adapter_id, store, src)
                self.assoc[conv_id].add(thread)
            if whole:
                self.conn.execute(f"DELETE FROM {STATE} WHERE key = ?", (LINKS_UNREAD + store,))
                back.add(store)
        self._unread = (self._unread | self.links_failed) - back
        if self._unread:
            self.problems.add("links")
        for store in sorted(self._unread):  # also one this run does not stage
            self._shield(store)

    def _turn_forms(self, conv_id: str, *, prompts: bool = False) -> dict[int, set[str]]:
        """Per recorded turn of a conversation, the digests it is known under: its text
        as recorded and, where the projection holds the turn, its words (module doc: *The
        same turn*). ``prompts``: only the turns a user wrote."""
        only = f" AND author_kind IN ({', '.join('?' * len(_PROMPT_AUTHORS))})" if prompts else ""
        args = (conv_id, *(_PROMPT_AUTHORS if prompts else ()))
        out: dict[int, set[str]] = {int(turn): {str(digest)} for turn, digest in self.conn.execute(
            f"SELECT turn_index, text_hash FROM events WHERE conv_id = ?{only}", args)}
        if out and self.projection is not None and os.path.exists(self.projection):
            with contextlib.suppress(sqlite3.Error), contextlib.closing(
                    sqlite3.connect(f"file:{self.projection}?mode=ro", uri=True)) as proj:
                for turn, words in proj.execute(
                        f"SELECT turn_index, text FROM projection_turns WHERE conv_id = ?{only}",
                        args):
                    if int(turn) in out:
                        out[int(turn)].add(sha256_text(_canon(str(words))))
        return out

    def _withdrawn_texts(self, conv_id: str) -> set[str]:
        """The digests of the turns withdrawn from one recorded conversation (all of its
        turns when it is withdrawn whole)."""
        from aitopsy.pipeline import withdrawal  # local: withdrawal reads policy modules

        held = withdrawal.for_conversation(self.conn, conv_id)
        if held.empty:
            return set()
        return {form for turn, forms in self._turn_forms(conv_id).items()
                if held.whole or held.covers(turn) for form in forms}

    def _own_withdrawals(self, conv_id: str) -> set[str]:
        """The digests of the turns withdrawn from a conversation by anything but this
        rule. A block this rule recorded closes a chat as a precaution and says nothing
        about which turns somebody withdrew; every other block of the same conversation
        still does, recorded or carried from a proven copy."""
        from aitopsy.pipeline import withdrawal  # local: withdrawal reads policy modules

        ours = {(int(a), int(b)) for a, b in self.conn.execute(
            "SELECT turn_start, turn_end FROM evidence_suppressions WHERE conv_id = ? AND "
            f"cohort IN ({', '.join('?' * len(sup.PRECAUTION_COHORTS))})",
            (conv_id, *sorted(sup.PRECAUTION_COHORTS)))
        } if sup.has_suppressions(self.conn) else set()
        if not ours:
            return self._withdrawn_texts(conv_id)
        spans = [(b.start, b.end) for b in withdrawal.for_conversation(self.conn, conv_id).blocks
                 if b.copy or (b.start, b.end) not in ours]
        # behind a whole-conversation block the carried ones are not listed: read them here
        spans += [(int(c.start), int(c.end))
                  for c in copied.view(self.conn).of(self.conn, conv_id)]
        whole = any(start == sup.WHOLE_CONVERSATION for start, _end in spans)
        return {form for turn, forms in self._turn_forms(conv_id).items()
                if whole or any(a <= turn <= b for a, b in spans) for form in forms}

    def _shield(self, store: str) -> None:
        """A store's bindings cannot be read, so which of its recorded chats wrap a thread
        a thread-history chat owns is unknown. Until they can be, what a hidden binding
        could do is closed. A recorded chat of the store that holds a turn withdrawn from
        a history owner is closed: every turn it has is withdrawn (as the range of its
        turns, so that a later withdrawal of the whole chat is still recorded as its
        own). A history owner that holds a turn withdrawn from a chat of the store is
        blocked. And no history owner may gain a turn that a chat closed here holds
        (:meth:`shielded`): what was withdrawn from that chat since can no longer be told
        apart in every case. Nothing else of the store is touched."""
        if not any(owner == HISTORY for owner, _conv in self._claims.values()):
            return
        owners = {conv: thread for thread, (owner, conv) in self._claims.items()
                  if owner == HISTORY and conv and conv in self._evidence}
        chats = [str(r[0]) for r in self.conn.execute(
            "SELECT conv_id FROM conversations WHERE store_id = ? AND turn_count > 0", (store,))]
        gone: set[str] = set()
        for conv in owners:
            if conv not in self._blocks:  # a blocked owner offers nothing anyway
                gone |= self._withdrawn_texts(conv)
        theirs: set[str] = set()
        closed = {str(r[0]) for r in self.conn.execute(
            "SELECT DISTINCT conv_id FROM evidence_suppressions WHERE cohort = ?",
            (SHIELD_COHORT,))} if sup.has_suppressions(self.conn) else set()
        for conv in chats:
            theirs |= self._own_withdrawals(conv)
            turns = self._turn_forms(conv)
            if gone and conv not in closed and any(f & gone for f in turns.values()):
                if sup.record_evidence(self.conn, conv, 0, max(turns),
                                       reason=BLOCK_REASON, cohort=SHIELD_COHORT):
                    self.stats["evidence_withdrawn"] += 1
                closed.add(conv)
            if conv in closed:
                self._shield_held |= {form for forms in turns.values() for form in forms}
        self._shielded |= theirs  # ... and what a history chat is about to record
        for conv, thread in sorted(owners.items()) if theirs else ():
            if any(forms & theirs for forms in self._turn_forms(conv).values()):
                self._block(conv, thread, COMPETING)

    def shielded(self, conv_id: str, native_id: Any, raw: RawConversation) -> bool:
        """Is this thread-history chat about to record a turn withdrawn from a chat of a
        store whose bindings cannot be read, or to gain a turn that a chat closed by
        :meth:`_shield` holds? Then it is blocked instead (:meth:`_shield` looked at
        recorded evidence only; this looks at the turns as they arrive)."""
        if not self._shielded and not self._shield_held:
            return False
        have: set[str] | None = None
        for turn in raw.turns:
            forms = _recorded_forms(turn)
            if self._shielded & forms:
                break
            if self._shield_held & forms:
                if have is None:  # what the chat already holds is not gained
                    have = {form for held in self._turn_forms(conv_id).values() for form in held}
                if not have & forms:
                    break
        else:
            return False
        with immediate(self.conn):
            self._block(conv_id, thread_key(native_id), COMPETING)
        return True

    def confirm(self) -> int:
        """After the chats of the run are flushed: close what a rewrite did not close.

        A conversation that was to be read again without its blocked source and still
        lists it (its other source was empty, failed or reused) is withdrawn whole.
        Returns the conversations withdrawn.
        """
        if not self.enabled or not self.refresh:
            return 0
        closed = 0
        with immediate(self.conn):
            self._load()
            for conv_id in sorted(self._blocks):
                for canonical, _project in self._evidence.get(conv_id, ()):
                    closed += int(sup.record_evidence(self.conn, canonical, reason=BLOCK_REASON,
                                                      cohort=BLOCK_COHORT))
        self.refresh.clear()
        self.stats["evidence_withdrawn"] += closed
        return closed

    def _unsettled(self) -> list[tuple[str, int, str]]:
        """``(chat, projected turns, recorded rows)`` of every undo record to act on: each
        one of a store this run stages (it decides on those chats), and of any other
        store unless the run that wrote it may still be running."""
        rows = self.conn.execute(
            f"SELECT u.conv_id, u.store_id, u.turns, u.body, r.status, r.created_at FROM {UNDO} "
            "u LEFT JOIN runs r ON r.run_id = u.run_id ORDER BY u.conv_id").fetchall()
        return [(str(conv), int(turns), str(body)) for conv, store, turns, body, status, made
                in rows if str(store) in self.staged_stores or not _in_flight(status, made)]

    def _undo(self) -> None:
        """Put back what the board and the projection recorded for a thread-history chat
        before a run that never froze replaced it (module doc). The projection first: a
        crash in between leaves the record in place, and the next run does both again."""
        todo = self._unsettled()
        if not todo:
            return
        proj = None if self.projection is None else open_projection(self.projection)
        try:
            for conv_id, turns, body in todo:
                shown = [] if proj is None else _kept_turns(proj, conv_id)
                # from the unfrozen write, while the projection still holds its turns
                withdrawn = sorted(self._withdrawn_texts(conv_id))
                if proj is not None:
                    put_turn_rows(proj, conv_id, shown)
                    proj.commit()
                # kept turns that are gone (another projection file): nothing of it is shown
                _put_back(self.conn, conv_id, json.loads(body), lost=len(shown) != turns)
                # What was withdrawn from the write that is undone stays the history
                # chat's: the prompt log never offers it instead (module doc).
                now = utc_now_iso()
                self.conn.executemany(
                    f"INSERT OR IGNORE INTO {PROMPTS} (thread_id, prompt_hash, owner, "
                    f"claimed_at) SELECT thread_id, ?, ?, ? FROM {CLAIMS} WHERE "
                    "owner_conv_id = ?", [(digest, HISTORY, now, conv_id) for digest in withdrawn])
                self.stats["undone"] += 1
        finally:
            if proj is not None:
                proj.close()

    def _owes_writes(self) -> bool:
        """Does this run have an ownership fact to record that the board does not hold?"""
        if self._state(LINKS_DONE) is None or self._unsettled() or self._late():
            return True
        if self.links_failed or self._unread:
            # a store's links are unreadable or readable again, or still outstanding: what
            # its unread bindings could let through is closed in every run (:meth:`_shield`)
            return True
        for conv_id, threads in self.assoc.items():
            for thread in threads:
                claim = self._claims.get(thread)
                if claim is None:
                    return True
                if claim[0] != HISTORY or claim[1] == conv_id:
                    continue
                if conv_id not in self._blocks or (
                        len(threads) > 1 and self._blocks[conv_id][1] != MULTI) or (
                        conv_id in self._carried and claim[1] not in self._blocks):
                    return True  # a late arrival, or one now found to wrap more
        if any(t not in self._claims for t in self.named):
            return True
        if any(t not in self._claims and self._other_evidence(t) for t in self.history):
            return True
        # evidence of a blocked chat that is still on offer
        return any(canonical not in self._withdrawn_whole
                   for conv_id in self._blocks
                   for canonical, _project in self._evidence.get(conv_id, ()))

    def session(self, adapter_id: str, conv_id: str, session_id: Any) -> bool:
        """A chat read from another harness names its provider session.

        ``True`` when the chat is thereby a late arrival and must be withheld. A session
        with no claim is claimed here only when a thread-history chat of it is staged in
        this run (it is read after every other chat): at any later time the evidence this
        chat leaves, recorded under the session id, is what the board check finds.
        """
        thread = thread_key(session_id)
        if not self.enabled or adapter_id == CODEX or not thread or not self._loaded:
            return False
        if conv_id in self._blocks:
            return True
        claim = self._claims.get(thread)
        if (claim is None and thread not in self.history) or (claim or ("",))[0] == OTHER:
            return False
        with immediate(self.conn):
            blocked = self._associate(conv_id, {thread})
            if blocked:
                self._quarantine()
        return blocked

    def blocked(self, conv_id: str) -> str | None:
        """The reason a chat may never be read again (``None``: it is not blocked)."""
        found = self._blocks.get(conv_id)
        return None if found is None else found[1]

    def origin(self, session: str | None) -> str | None:
        """``exec``, ``subagent``, :data:`INTERACTIVE` or ``None`` (unresolved).

        When index rows disagree the most restrictive reading wins: a script, then an
        agent. A row with an unreadable origin leaves an otherwise interactive thread
        unresolved.
        """
        seen = self.origins.get(thread_key(session), set())
        for strict in ("exec", "subagent"):
            if strict in seen:
                return strict
        return INTERACTIVE if seen and seen <= INTERACTIVE_ORIGINS else None

    def _restricted(self, workspace: str) -> bool:
        if workspace not in self._reasons:
            self._reasons[workspace] = self.matcher.workspace_reason(workspace)
        return self._reasons[workspace] is not None

    def verdict(self, adapter_id: str, conv_id: str, native_id: str | None,
                locator: Any) -> Verdict | None:
        """The verdict on one staged chat (``None``: not a chat this rule covers).

        A blocked chat of any harness and every thread-history chat get one. It depends
        on the claims, the blocks, the stores and index facts staged in this run and the
        board's evidence, never on the chat's own items. :meth:`settle` must have run.
        """
        if not self.enabled:
            return None
        if not self._loaded:
            self.settle()
        block = self._blocks.get(conv_id)
        if block is not None:
            return Verdict(withhold=block[1])
        if adapter_id != CODEX or not is_history_ref(locator):
            return None
        thread = thread_key(native_id)
        origin = self.origin(thread)
        claim = self._claims.get(thread)
        if claim is not None and claim != (HISTORY, conv_id):
            return Verdict(withhold=COMPETING)
        if claim is None and conv_id != min(self.history.get(thread) or [conv_id]):
            return Verdict(withhold=COMPETING)  # another history database lists it too
        if claim is not None and self._other_evidence(thread, (str(native_id or ""),)):
            return Verdict(withhold=COMPETING)  # contradicting records: nothing takes over
        if "index" in self.problems or self._missing(every=False):
            return Verdict(withhold=INCOMPLETE)
        if claim is None and (self.problems or self._missing(every=True)):
            return Verdict(withhold=INCOMPLETE)  # a first admission needs the whole picture
        claims = sorted(self.index_workspaces.get(thread, set()))
        if any(self._restricted(w) for w in claims):
            return Verdict(withhold=RESTRICTED, origin=origin)
        if len(claims) != 1:
            return Verdict(withhold=CONFLICTING if claims else MISSING, origin=origin)
        project = project_key_for_path(claims[0])
        if {p for _cid, p in self._evidence.get(conv_id, ())} - {project}:
            return Verdict(withhold=MOVED, origin=origin)  # recorded evidence is never moved
        return Verdict(workspace=claims[0], origin=origin)

    def claim(self, conv_id: str, native_id: Any) -> bool:
        """Make ``conv_id`` the owner of its thread unless it already has one.

        Called right before the chat is read: the row is written under the writer lock and
        read back, so of two writers the second sees the first and reads nothing.
        """
        thread = thread_key(native_id)
        with immediate(self.conn):
            self.conn.execute(
                f"INSERT OR IGNORE INTO {CLAIMS} (thread_id, owner, owner_conv_id, claimed_at) "
                "VALUES (?, ?, ?, ?)", (thread, HISTORY, conv_id, utc_now_iso()))
            owner, held = self.conn.execute(
                f"SELECT owner, owner_conv_id FROM {CLAIMS} WHERE thread_id = ?",
                (thread,)).fetchone()
        self._claims[thread] = (str(owner), None if held is None else str(held))
        return self._claims[thread] == (HISTORY, conv_id)

    def bound(self, raw: RawConversation, verdict: Verdict) -> RawConversation:
        """``raw`` as an island: the indexed workspace, the origin's authors, and nothing
        that could join it to another conversation."""
        turns: list[RawTurn] = []
        for turn in raw.turns:
            if verdict.origin is None or not turn.meta.get(PENDING_ORIGIN):
                turns.append(turn)  # unresolved: a pending prompt stays human_pasted
                continue
            transport = {k: v for k, v in turn.transport.items() if k != "author_kind"}
            if verdict.origin in _TRANSPORT_ORIGIN:
                transport["origin"] = _TRANSPORT_ORIGIN[verdict.origin]
            turns.append(dataclasses.replace(turn, transport=transport))
        self.stats["bound"] += 1
        return dataclasses.replace(raw, turns=tuple(turns), cwd=verdict.workspace,
                                   native_id=None, provider_session_id=None,
                                   delegation_id=None, links=())

    # -- prompts the prompt log and the thread-history database both hold -----------------------
    def _history_texts(self, thread: str) -> set[str]:
        """Digests of the prompts the board holds from the thread's history owner, whether
        a run froze them or not: the turns a user wrote, never an answer or a tool result
        that happens to repeat a prompt's words."""
        claim = self._claims.get(thread)
        if claim is None or claim[0] != HISTORY or not claim[1]:
            return set()
        return {form for forms in self._turn_forms(claim[1], prompts=True).values()
                for form in forms}

    def _recorded_prompts(self, thread: str) -> set[str]:
        """Digests of the turns the board holds from this session's prompt log."""
        return {form for conv_id in self._prompt_convs.get(thread, ())
                for forms in self._turn_forms(conv_id).values() for form in forms}

    def own_prompts(self, raw: RawConversation, session_id: Any, side: str
                    ) -> tuple[RawConversation, list[str]]:
        """``raw`` without the prompts the other store of its session recorded first, and
        the prompts it brings that nobody owns yet.

        ``side`` is :data:`HISTORY` or :data:`PROMPT_LOG`. Nothing is claimed here: the
        caller claims the unowned prompts with :meth:`record_prompts` once the chat's
        evidence is on the board, so a chat that could not be recorded owns none. Only a
        prompt the board already holds from the prompt log is claimed for it at once (a
        board older than this rule records such a prompt as its text digest, plain or
        parameterized). Claims of this run count like recorded ones. A prompt is also the
        other store's while the board holds it from there under any digest it may have
        been recorded as, and a claim is found under those digests too: that is how a
        turn withdrawn from an undone write stays with the history chat.
        """
        thread = thread_key(session_id)
        prompts = [(i, prompt_key(t)) for i, t in enumerate(raw.turns)
                   if str(t.role).lower() == "user"]
        if not self.enabled or not thread or not prompts:
            return raw, []
        if not self._loaded:
            self.settle()
        owners = {h: o for (t, h), o in self._taken.items() if t == thread}
        owners.update({str(h): str(o) for h, o in self.conn.execute(  # a recorded claim stands
            f"SELECT prompt_hash, owner FROM {PROMPTS} WHERE thread_id = ?", (thread,))})
        # what the board holds from the other store of the session, claimed or not
        other = PROMPT_LOG if side == HISTORY else HISTORY
        theirs = (self._recorded_prompts(thread) if side == HISTORY
                  else self._history_texts(thread))
        fresh: set[str] = set()
        held: set[str] = set()
        drop: set[int] = set()
        for i, key in prompts:
            owner = owners.get(key)
            if owner is None and (owners or theirs):
                # ... or under any digest the board may have recorded the prompt as
                forms = _recorded_forms(raw.turns[i])
                owner = next((owners[f] for f in sorted(forms) if f in owners), None)
                if owner is None and theirs & forms:
                    owner = other
                    if side == HISTORY:  # the log recorded it: that is its claim
                        held.add(key)
            if owner is None:
                fresh.add(key)
            elif owner != side:
                drop.add(i)
        if held:
            self.record_prompts(session_id, PROMPT_LOG, held)
        if not drop:
            return raw, sorted(fresh)
        self.stats["shared_prompts"] += len(drop)
        return dataclasses.replace(
            raw, turns=tuple(t for i, t in enumerate(raw.turns) if i not in drop)), sorted(fresh)

    def record_prompts(self, session_id: Any, side: str, prompts: Iterable[str]) -> None:
        """Claim ``prompts`` of one session for ``side``: its chat holds them on the board
        now. The first claim of a prompt stands; it is written when the run freezes
        (:meth:`prompt_rows`, :func:`record_receipts`)."""
        thread = thread_key(session_id)
        for digest in sorted(set(prompts)) if self.enabled and thread else ():
            self._taken.setdefault((thread, digest), side)

    def prompt_rows(self) -> list[tuple[str, str, str]]:
        """``(thread, prompt, side)`` of every prompt claimed in this run."""
        return [(thread, digest, side) for (thread, digest), side in sorted(self._taken.items())]

    # -- receipts ------------------------------------------------------------------------------
    def receipts(self, store_id: str | None = None) -> dict[str, tuple[str, str, str, str]]:
        """``conv id -> (settlement, outcome, chat digest, evidence digest)`` (of one store,
        or of all).

        Only receipts of a run that froze and was not abandoned or failed: one written by
        a run that never completed its freeze, or was given up, settles nothing.
        """
        if not self.enabled:
            return {}
        sql = ("SELECT r.conv_id, r.settlement, r.outcome, r.chat_digest, r.evidence "
               f"FROM {RECEIPTS} r JOIN runs u ON u.run_id = r.run_id "
               "WHERE u.status IN ('FROZEN', 'RUNNING', 'COMPLETED')")
        if store_id is not None:
            sql += " AND r.store_id = ?"
        rows = self.conn.execute(sql + " ORDER BY r.rowid",  # the latest such run wins
                                 () if store_id is None else (store_id,))
        return {str(r[0]): (str(r[1]), str(r[2]), str(r[3] or ""), str(r[4] or ""))
                for r in rows}


def _visible(turn: RawTurn) -> str:
    """The prompt as evidence shows it: injected context and request tags removed."""
    try:
        return classify(MessageEnvelope(str(turn.role), turn.text, turn.transport)
                        ).visible_text(turn.text)
    except (ValueError, TypeError, AttributeError):
        return turn.text


def _canon(text: str) -> str:
    """The words of a text, for telling whether two stores hold the same turn: Unicode
    compatibility forms folded together, format and control marks dropped, case folded,
    every run of blanks one space and none at the ends."""
    folded = unicodedata.normalize("NFKC", text)
    kept = "".join(" " if ch.isspace() else ch for ch in folded
                   if ch.isspace() or unicodedata.category(ch) not in ("Cf", "Cc"))
    return " ".join(kept.casefold().split())


def prompt_key(turn: RawTurn) -> str:
    """What makes two prompts of one session the same prompt: the visible words.

    The prompt log and the thread-history database may wrap the same prompt differently
    (request tags, injected context, a trailing newline, other blanks), and they are the
    same words for both. A prompt with no visible words keeps its raw text as its key.
    """
    words = _canon(_visible(turn))
    return sha256_text(words or turn.text)


def _recorded_forms(turn: RawTurn) -> set[str]:
    """The text digests under which the board may have recorded this prompt: as written,
    parameterized, and with injected context and request tags removed."""
    visible = _visible(turn)
    forms = {turn.text, visible, visible.strip()}
    # a board may have parameterized hosts, secrets, both or neither (its privacy lane)
    forms |= {sanitize(form, hosts=hosts, secrets=secrets).text for form in tuple(forms)
              for hosts, secrets in ((True, True), (False, True), (True, False))}
    forms |= {_canon(form) for form in tuple(forms)}  # ... and by its words alone
    return {sha256_text(form) for form in forms}


def record_receipts(conn: sqlite3.Connection, run_id: str,
                    rows: Iterable[tuple[str, str, str, str, str]],
                    prompts: Iterable[tuple[str, str, str]] = ()) -> None:
    """Store ``(conv id, store id, settlement, outcome, chat digest)`` as settled by the
    run ``run_id`` (caller's transaction: the one that freezes the run), and the prompts
    its chats claimed as ``(thread, prompt, side)``: a claim an earlier run froze stands.

    Every receipt also keeps the digest of the conversation the board records for the
    chat now (:func:`evidence_digest`, empty when it records none): the evidence this run
    froze, and no later one. The undo records of the run and of the chats it settles go
    with the freeze: what they kept is no longer what to go back to.
    """
    now, settled = utc_now_iso(), list(rows)
    conn.executemany(
        f"INSERT OR REPLACE INTO {RECEIPTS} (conv_id, store_id, settlement, outcome, "
        "chat_digest, evidence, run_id, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(*row, evidence_digest(conn, row[0]), run_id, now) for row in settled])
    conn.executemany(
        f"INSERT OR IGNORE INTO {PROMPTS} (thread_id, prompt_hash, owner, claimed_at) "
        "VALUES (?, ?, ?, ?)", [(*claim, now) for claim in prompts])
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (UNDO,)).fetchone():
        conn.execute(f"DELETE FROM {UNDO} WHERE run_id = ?", (run_id,))
        conn.executemany(f"DELETE FROM {UNDO} WHERE conv_id = ?", [(r[0],) for r in settled])


def evidence_digest(conn: sqlite3.Connection, conv_id: str) -> str:
    """The digest of the raw chat a recorded conversation was last written from (its
    turns, authors and workspace as they were bound): empty when the board records no
    turn for it."""
    row = conn.execute("SELECT turn_count, json_extract(metadata_json, '$.raw_digest') FROM "
                       "conversations WHERE conv_id = ?", (conv_id,)).fetchone()
    if row is None or int(row[0] or 0) <= 0:
        return ""
    return str(row[1]) if isinstance(row[1], str) and row[1] else "unrecorded"


def _in_flight(status: Any, created_at: Any) -> bool:
    """May the run that wrote an undo record still be running? A planned run younger than
    a stale reservation may; an age that cannot be read is taken for young."""
    if status != "PLANNED":
        return False
    from aitopsy.pipeline.delta import STALE_RESERVATION_S  # local: delta imports this module

    try:
        made = datetime.strptime(str(created_at), "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    except ValueError:
        return True
    return datetime.now(UTC) - made <= timedelta(seconds=STALE_RESERVATION_S)


def _rows(conn: sqlite3.Connection, table: str, where: str, conv_id: str
          ) -> list[dict[str, Any]]:
    found = conn.execute(f"SELECT * FROM {table} WHERE {where}", (conv_id,))
    names = [str(d[0]) for d in found.description]
    return [dict(zip(names, tuple(row), strict=True)) for row in found.fetchall()]


def _kept_turns(proj: sqlite3.Connection, conv_id: str) -> list[tuple[Any, ...]]:
    if proj.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                    (UNDO_TURNS,)).fetchone() is None:
        return []
    return [tuple(r) for r in proj.execute(
        f"SELECT {_TURN_COLS} FROM {UNDO_TURNS} WHERE conv_id = ? ORDER BY turn_index",
        (conv_id,))]


def remember(conn: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str, store_id: str,
             run_id: str | None) -> None:
    """Keep what the board and the projection record for a thread-history chat, right
    before ``run_id`` replaces it (module doc: *Undoing a write that never froze*).

    The projected turns are kept first, in the projection store, and the board's rows
    then: a record on the board always has its turns. A chat that already has a record
    keeps it, because the state before the first unfrozen write is the one to go back to.
    """
    if conn.execute(f"SELECT 1 FROM {UNDO} WHERE conv_id = ?", (conv_id,)).fetchone():
        return
    shown = turn_rows(proj, conv_id)
    proj.execute(_UNDO_SCHEMA)
    proj.execute(f"DELETE FROM {UNDO_TURNS} WHERE conv_id = ?", (conv_id,))
    proj.executemany(f"INSERT INTO {UNDO_TURNS} ({_TURN_COLS}) VALUES "
                     f"({', '.join('?' * len(TURN_COLUMNS))})", shown)
    proj.commit()
    events = "event_id IN (SELECT event_id FROM events WHERE conv_id = ?)"
    body = {"conversation": next(iter(_rows(conn, "conversations", "conv_id = ?", conv_id)), None),
            **{table: _rows(conn, table, events if table == "redaction_events"
                            else "conv_id = ?", conv_id) for table in _UNDO_TABLES}}
    with immediate(conn):
        conn.execute(
            f"INSERT OR IGNORE INTO {UNDO} (conv_id, store_id, run_id, turns, body, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (conv_id, store_id, run_id, len(shown),
             json.dumps(body, sort_keys=True, separators=(",", ":")), utc_now_iso()))


def _put_back(conn: sqlite3.Connection, conv_id: str, body: Mapping[str, Any], *,
              lost: bool) -> None:
    """Make the board's rows of ``conv_id`` the kept ones again and drop its undo record
    (caller's writer transaction). ``lost``: its projected turns could not be put back,
    so the conversation is withdrawn whole."""
    from aitopsy.pipeline.withdrawal_refresh import RefreshGuard  # local: reads policy modules

    guard = RefreshGuard(conn, [conv_id])
    held = guard.capture(conv_id)  # withdrawals made on the unfrozen write, by their text
    conn.execute("DELETE FROM redaction_events WHERE event_id IN "
                 "(SELECT event_id FROM events WHERE conv_id = ?)", (conv_id,))
    for table in ("occurrences", "episodes", "events"):
        conn.execute(f"DELETE FROM {table} WHERE conv_id = ?", (conv_id,))

    present: dict[str, set[str]] = {}

    def known(table: str, row: Mapping[str, Any]) -> list[str]:
        if table not in present:  # only columns the board has now (a later schema)
            present[table] = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}
        return [c for c in row if c in present[table]]

    before = body.get("conversation")
    if isinstance(before, Mapping):
        cols = [c for c in known("conversations", before) if c != "conv_id"]
        conn.execute(f"UPDATE conversations SET {', '.join(f'{c} = ?' for c in cols)} "
                     "WHERE conv_id = ?", (*(before[c] for c in cols), conv_id))
    else:  # the board recorded nothing for it: it records nothing again
        conn.execute("UPDATE conversations SET turn_count = 0, project_key = NULL, "
                     "title = NULL, metadata_json = '{}' WHERE conv_id = ?", (conv_id,))
    for table in _UNDO_TABLES:
        for row in body.get(table) or ():
            cols = known(table, row)
            conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES "
                         f"({', '.join('?' * len(cols))})", [row[c] for c in cols])
    guard.apply(held)
    guard.finish()
    if lost:
        sup.record_evidence(conn, conv_id, reason=BLOCK_REASON, cohort=UNDO_COHORT)
    conn.execute(f"DELETE FROM {UNDO} WHERE conv_id = ?", (conv_id,))


def forget_kept_turns(conn: sqlite3.Connection, proj: sqlite3.Connection) -> None:
    """Drop the projected turns kept for chats that have no undo record any more (their
    run froze, or they were put back)."""
    if proj.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                    (UNDO_TURNS,)).fetchone() is None:
        return
    pending = {str(r[0]) for r in conn.execute(f"SELECT conv_id FROM {UNDO}")}
    done = [str(r[0]) for r in proj.execute(f"SELECT DISTINCT conv_id FROM {UNDO_TURNS}")
            if str(r[0]) not in pending]
    if done:
        proj.executemany(f"DELETE FROM {UNDO_TURNS} WHERE conv_id = ?", [(c,) for c in done])
        proj.commit()


def unread_link_stores(conn: sqlite3.Connection) -> set[str]:
    """The stores whose wrapper links are outstanding (to be read again by every run)."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (STATE,)).fetchone() is None:
        return set()
    return {str(r[0])[len(LINKS_UNREAD):] for r in conn.execute(
        f"SELECT key FROM {STATE} WHERE substr(key, 1, ?) = ?",
        (len(LINKS_UNREAD), LINKS_UNREAD))}


__all__ = [
    "BLOCKS",
    "CLAIMS",
    "COMPETING",
    "CONFLICTING",
    "EMPTY",
    "FAILED",
    "HISTORY",
    "HISTORY_LOCATOR",
    "INCOMPLETE",
    "INTERACTIVE",
    "MISSING",
    "MOVED",
    "MULTI",
    "OTHER",
    "PROMPTS",
    "PROMPT_LOG",
    "READ",
    "REASONS",
    "RECEIPTS",
    "RESTRICTED",
    "WITHHELD",
    "CodexWorkspaceBinder",
    "Verdict",
    "chat_kind",
    "evidence_digest",
    "forget_kept_turns",
    "has_history_owner",
    "is_history_ref",
    "may_hold_thread",
    "prompt_key",
    "record_receipts",
    "remember",
    "session_of",
    "thread_key",
    "unread_link_stores",
]
