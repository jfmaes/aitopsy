"""Read-only, board-proven local knowledge for project-scoped search (CLI and MCP).

**Discovery never walks a store.** Chat knowledge is found in the board itself: the
current title and body of every ``VERIFIED``/``PUBLISHED`` artifact of the bound project
and a permitted lane that was ever delivered (one streaming SQL pass over the
content-addressed object store, prefiltered on whole query words). Canonical documents
are found through their ``canonical_docs`` rows (exact project compartment, owner-verified
store). Nothing is truncated by position: every eligible document can match, bounded only
by :data:`MAX_ELIGIBLE` documents examined and :data:`MAX_RANKED` matches ranked, both
reported when reached.

**Verification is on demand and bounded.** Ranked documents are verified in order, at
most :data:`MAX_VERIFY` per query, until a page is full. A chat answer is served only
when

* the latest outbox entry of one of its routes is a ``COMMITTED`` upsert whose receipt
  hash equals the hash the local copy records, and the copy is in a configured local
  store;
* the copy shows exactly the board's content: a SQLite row's document hashes to the
  receipt and holds the current title, kind, body and version; a Markdown note's
  frontmatter (delivery key, artifact, receipt hash, kind, title, lane) and body equal the
  delivered envelope (re-hashed from its immutable payload when the board holds it) and
  the board's current artifact -- an edited note or frontmatter, a rewritten index, a
  note copied over another or a lost index never turns altered text into synced truth;
* the artifact is in scope, fully and verifiably evidenced, not retracted, drifted,
  suppressed or resting on suppressed or restricted evidence (including a same-chat
  repeat of withdrawn text, live or in the version its run pinned), its body still
  passes the delivery support review, and it is not *historical* (its evidence cited
  only by superseded decisions);
* its displayed tier is honest: a label stronger than the shared grading
  (:func:`~aitopsy.evidence.grounding.artifact_tier`) is regraded in the title, the
  provenance lines and ``authority``, never shown as a verified literal.

:meth:`BoardCheck.admits` is the part of that proof that opens no local copy (evidence,
lane, scope, withdrawals, expiry, supersession and a current receipted delivery). The CLI
browser (:mod:`aitopsy.mcp.browse`) and the evidence-backed project list
(:mod:`aitopsy.mcp.project_menu`) count only admitted notes.

A canonical document is served from a SQLite copy whose document hashes to the synced
receipt, or from a Markdown note whose title and body equal a fresh rendering of the
committed source blob (re-read and hash-checked against ``canonical_docs``).

The text served is always the board's (or the re-rendered committed source's); a local
copy only proves that it was delivered unchanged. Nothing here writes.

A served chat answer also names, per citation, the run whose pinned version proves it
(``citation_runs``): the artifact's run, else the run that minted that exact SpanRef in
this project -- only when the pin is intact, of this project and holds the cited text, so
``aitopsy show SPAN --run RUN --project KEY`` reopens it after the source changed.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import fold
from aitopsy.errors import AitopsyError
from aitopsy.evidence.withdrawn_repeats import Repeats
from aitopsy.mcp.guard import HISTORICAL, DecisionLedger, EvidenceGuard, parse_ref
from aitopsy.paths import AppPaths
from aitopsy.pipeline import classification
from aitopsy.sinks.canonical import (
    destination_fingerprint,
    local_destination,
    local_key,
    sink_family,
)
from aitopsy.sinks.registry import delivery_key_for, doc_body, document_hash
from aitopsy.sinks.sqlite_kb import SqliteKbSink, permitted_lanes
from aitopsy.sinks.vault_index import OBSERVED, RECEIPT
from aitopsy.sinks.vault_index import safe_rel as _safe_rel

MAX_SCAN = 500  # raw chat rows examined per query (projection search)
MAX_ELIGIBLE = 200_000  # board documents examined per query
MAX_RANKED = 5_000  # matching documents ranked per query (best whole-word coverage kept)
MAX_VERIFY = 200  # on-demand verifications per query beyond the requested window
MAX_CANONICAL = 1_000  # canonical documents of one project read per query
MAX_VAULT_INDEX = 64 * 1024 * 1024
MAX_VAULT_FILE = 2 * 1024 * 1024
MAX_CITATIONS = 5
_UNREAD = object()  # an artifact's run id not read yet
_LANES = {lane.value: lane for lane in PrivacyLane}
_EVIDENCE_ROLES = ("support", "pullback")
_CHAT_TIERS = ("canonical_doc", "human_verified", "chat_extract", "assistant_uncorroborated")
_TITLE_TIER = re.compile(
    r"^\s*\[(canonical_doc|human_verified|chat_extract|assistant_uncorroborated)"
    r"((?:\s+(?:\d{4}-\d{2}|undated))?)\]")
_HEADER_TIER = re.compile(r"^(\[Provenance: source_type=)([a-z_]+)(\s*\|.*\]\s*)$", re.MULTILINE)
_HEADING_TIER = re.compile(
    r"^(#{1,6} +)\[(canonical_doc|human_verified|chat_extract|assistant_uncorroborated)"
    r"((?:\s+(?:\d{4}-\d{2}|undated))?)\]", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class LocalStore:
    """One configured local store: ``sqlite`` file or ``markdown_vault`` root."""

    kind: str
    path: Path

    def fingerprint(self, paths: AppPaths) -> str:
        return destination_fingerprint(self.kind, str(self.path), {}, paths)


@dataclass(slots=True)
class Candidate:
    """A verified answer."""

    source: str
    id: str
    title: str
    text: str
    lane: PrivacyLane
    kind: str
    authority: str
    store: str
    citations: list[str] = field(default_factory=list)
    citation: dict[str, Any] | None = None
    regraded: bool = False
    runs: dict[str, str] = field(default_factory=dict)  # citation -> run whose pin proves it
    bucket: str | None = None  # the verified artifact's own bucket (absent on older notes)


@dataclass(slots=True)
class Doc:
    """A discovered answer: board (or committed-source) text, not yet verified."""

    source: str  # "kb" | "canonical"
    id: str
    kind: str
    title: str
    text: str
    present: int  # distinct query words found as whole words (pre-score)
    seq: int  # stable discovery order
    ref: Any = None  # canonical: (row, store, copy)


@dataclass(slots=True)
class Discovery:
    docs: list[Doc] = field(default_factory=list)
    examined: int = 0
    matched: int = 0
    truncated: list[str] = field(default_factory=list)


def local_stores(paths: AppPaths, config: AitopsyConfig) -> tuple[LocalStore, ...]:
    """The default ``[sink]`` and every route that is a built-in local store (deduplicated)."""
    found: list[LocalStore] = []
    for entry in (config.sink, *config.sink_routes):
        family = sink_family(entry.kind)
        if family not in ("sqlite", "markdown_vault"):
            continue
        resolved = local_destination(entry.kind, entry.destination, paths)
        store = LocalStore(family, Path(str(resolved)))
        if store not in found:
            found.append(store)
    return tuple(found)


def _lane(value: Any) -> PrivacyLane | None:
    return _LANES.get(str(value)) if value is not None else None


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {str(r[0]) for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def word_matcher(terms: list[str]) -> re.Pattern[str] | None:
    """Whole-word occurrences of any folded query word inside folded text."""
    if not terms:
        return None
    alts = "|".join(re.escape(t) for t in sorted(set(terms), key=lambda t: (-len(t), t)))
    return re.compile(rf"(?<![^\W_])(?:{alts})(?![^\W_])")


# -- Markdown notes ---------------------------------------------------------------------------
def parse_note(data: bytes) -> tuple[dict[str, Any], str]:
    """Parse LF and CRLF notes. File integrity is checked on the original bytes."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    front: dict[str, Any] = {}
    if not text.startswith("---\n"):
        return front, text
    head, sep, rest = text[4:].partition("\n---\n")
    if not sep:
        return front, text
    for line in head.splitlines():
        key, colon, value = line.partition(": ")
        if colon:
            try:
                front[key.strip()] = json.loads(value)
            except ValueError:
                front[key.strip()] = None  # unparseable: never equal to a board value
    return front, rest


def note_body(rest: str, title: str) -> str:
    """The delivered body inside a note: the renderer's own ``# title`` heading removed."""
    body = rest.lstrip("\n")
    heading = f"# {title}"
    first, nl, tail = body.partition("\n")
    if first.strip() == heading:
        body = tail.lstrip("\n") if nl else ""
    return body.rstrip()


def same_body(rest: str, title: str, body: str) -> bool:
    """A note body equals ``body`` (the renderer adds ``# title`` only when missing)."""
    want = body.rstrip()
    got = rest.lstrip("\n").rstrip()
    if got == want:
        return True
    return want.partition("\n")[0].strip() != f"# {title}" and note_body(rest, title) == want


def _index_agrees(data: bytes, entry: dict[str, Any]) -> bool:
    """A recovered path has no digest. Its contents still need independent proof.

    Only the sink's two recovery states use this fallback. A missing digest
    on an ordinary index entry still withholds the note.
    """
    if "file_hash" in entry and entry["file_hash"] is None:
        return entry.get("proof") in (OBSERVED, RECEIPT)
    return hashlib.sha256(data).hexdigest() == entry.get("file_hash")


def read_note(root: Path, rel: str) -> bytes | None:
    """Bytes of a regular, non-symlinked, size-capped note inside ``root``, else ``None``."""
    safe = _safe_rel(rel)
    if safe is None:
        return None
    path = root / safe
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_VAULT_FILE:
            return None
        path.resolve().relative_to(root.resolve())
        return path.read_bytes()
    except (OSError, ValueError):
        return None


def default_note_path(delivery_key: str, kind: str, title: str) -> str:
    """Where the vault sink places a note (used only when the index lost its entry)."""
    from aitopsy.sinks.markdown_vault import slugify

    return f"{slugify(kind or 'knowledge_doc', 40)}/{slugify(title)}-{delivery_key[:10]}.md"


class BoardCheck:
    """Board-side proof that a stored copy is current, in scope and servable."""

    def __init__(self, board: sqlite3.Connection, guard: EvidenceGuard, ledger: DecisionLedger,
                 project_key: str, max_lane: PrivacyLane, paths: AppPaths, *,
                 projection: sqlite3.Connection | None = None,
                 config: AitopsyConfig | None = None,
                 stores: tuple[LocalStore, ...] = ()) -> None:
        self.board, self.guard, self.ledger = board, guard, ledger
        self.project_key, self.max_lane, self.paths = project_key, max_lane, paths
        self.projection, self.config, self.stores = projection, config, stores
        self._policy = config or AitopsyConfig()
        self._claims = classification.EvidenceIndex(board)
        self.tables = _tables(board)
        self.canonical_cols = (_cols(board, "canonical_docs")
                               if "canonical_docs" in self.tables else set())
        self.withheld: dict[str, int] = {}
        self.notes: dict[str, int] = {}
        self.attempts = 0
        self._kb: dict[Path, sqlite3.Connection | None] = {}
        self._kb_sinks: list[SqliteKbSink] = []
        self._index: dict[Path, dict[str, Any] | None] = {}
        # frozen versions compared with this request's withdrawals: (conversation, pin)
        self._versions: dict[tuple[str, str], Repeats] = {}

    # -- bookkeeping ---------------------------------------------------------------------
    def close(self) -> None:
        for sink in self._kb_sinks:
            sink.close()
        self._kb_sinks.clear()
        self._kb.clear()

    def _permitted(self, value: Any) -> PrivacyLane | None:
        lane = _lane(value)
        return lane if lane is not None and lane.rank <= self.max_lane.rank else None

    def _withhold(self, reason: str) -> None:
        self.withheld[reason] = self.withheld.get(reason, 0) + 1

    def _note(self, key: str) -> None:
        self.notes[key] = self.notes.get(key, 0) + 1

    # -- local stores --------------------------------------------------------------------
    def _kb_conn(self, store: LocalStore) -> sqlite3.Connection | None:
        if store.path not in self._kb:
            conn = None
            if store.path.is_file():
                sink = SqliteKbSink(store.path, readonly=True)
                try:
                    conn = sink.conn  # AccessError when not a current knowledge base
                    self._kb_sinks.append(sink)
                except (AitopsyError, sqlite3.Error):
                    sink.close()
                    conn = None
            self._kb[store.path] = conn
        return self._kb[store.path]

    def _vault_index(self, store: LocalStore) -> dict[str, Any] | None:
        """Every index entry (no positional cap); ``None`` when missing or unreadable."""
        if store.path not in self._index:
            entries: dict[str, Any] | None = None
            index = store.path / ".aitopsy" / "index.json"
            try:
                if (not index.parent.is_symlink() and not index.is_symlink() and index.is_file()
                        and index.resolve().is_relative_to(store.path.resolve())
                        and index.stat().st_size <= MAX_VAULT_INDEX):
                    data = json.loads(index.read_text(encoding="utf-8"))
                    found = data.get("entries") if isinstance(data, dict) else None
                    entries = found if isinstance(found, dict) else None
            except (OSError, ValueError, RuntimeError):
                entries = None
            if entries is None and store.path.is_dir():
                self._note("vault_index_unavailable")
            self._index[store.path] = entries
        return self._index[store.path]

    def _note_copy(self, store: LocalStore, key: str, kind: str, title: str
                   ) -> tuple[dict[str, Any], str] | bool | None:
        """``(frontmatter, body)`` of the note holding ``key``; ``False`` when it was edited."""
        if not store.path.is_dir():
            return None
        index = self._vault_index(store)
        entry = index.get(key) if index is not None else None
        rel = entry.get("path") if isinstance(entry, dict) else None
        data = read_note(store.path, rel) if _safe_rel(rel) else None
        if data is not None and isinstance(entry, dict) and not _index_agrees(data, entry):
            return False  # edited since the sink wrote it: never the synced copy
        if data is None:
            fallback = default_note_path(key, kind, title)
            if fallback == rel:
                return None
            data = read_note(store.path, fallback)
            if data is None:
                return None
        return parse_note(data)

    # -- chat knowledge ------------------------------------------------------------------
    def _routes(self, artifact_id: str) -> list[sqlite3.Row]:
        """Latest outbox entry per ``(sink, route)`` of one artifact, newest first."""
        cols = _cols(self.board, "sink_outbox")
        route = "o.route_id" if "route_id" in cols else "NULL AS route_id"
        match = "AND x.route_id IS o.route_id" if "route_id" in cols else ""
        return self.board.execute(
            f"SELECT o.outbox_id, o.sink_id, {route}, o.op, o.state, o.privacy_lane, "
            "o.payload_hash FROM sink_outbox o WHERE o.artifact_id = ? AND o.outbox_id = ("
            "SELECT MAX(x.outbox_id) FROM sink_outbox x WHERE x.artifact_id = o.artifact_id "
            f"AND x.sink_id = o.sink_id {match}) ORDER BY o.outbox_id DESC",
            (artifact_id,)).fetchall()

    def _receipt(self, outbox_id: int) -> str | None:
        row = self.board.execute(
            "SELECT content_hash FROM sink_receipts WHERE outbox_id = ? AND status = 'COMMITTED' "
            "ORDER BY receipt_id DESC LIMIT 1", (outbox_id,)).fetchone()
        return str(row[0]) if row is not None and row[0] else None

    def _delivered(self, route: sqlite3.Row, receipt: str) -> dict[str, Any] | None:
        """The exact delivered envelope when its immutable payload re-hashes to ``receipt``.

        ``None`` when the board holds no resolvable payload (older or synthetic boards):
        the copy is then compared with the current artifact only.
        """
        from aitopsy.board import outbox
        from aitopsy.sinks.envelope import load_envelope

        try:
            env = load_envelope(self.board, self.paths, outbox.get(self.board, int(
                route["outbox_id"])))
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error, OSError):
            return None
        if document_hash(env) == receipt:
            return env
        for lane in _LANES:  # delivered before the artifact's lane was raised
            if document_hash({**env, "lane": lane}) == receipt:
                return {**env, "lane": lane}
        return {}  # resolvable but different: the receipt names another document

    def _sqlite_copy(self, store: LocalStore, key: str, aid: str, row: sqlite3.Row,
                     body: str, receipt: str) -> PrivacyLane | bool | None:
        conn = self._kb_conn(store)
        if conn is None:
            return None
        cols = _cols(conn, "documents")
        version = "version" if "version" in cols else "NULL AS version"
        doc = conn.execute(
            f"SELECT artifact_id, title, kind, lane, body, content_hash, document_json, "
            f"project_key, {version} FROM documents WHERE delivery_key = ?", (key,)).fetchone()
        if doc is None:
            return None
        if not _row_intact(doc) or str(doc["artifact_id"] or "") != aid:
            return False
        if doc["content_hash"] != receipt:
            self._withhold("outdated")
            return None
        if doc["project_key"] != self.project_key:
            return None
        lane = self._permitted(doc["lane"])
        if lane is None:
            return None
        if (str(doc["title"]) != str(row["title"]) or str(doc["body"]) != body
                or str(doc["kind"] or "") != str(row["kind"])
                or (doc["version"] not in (None, "") and str(doc["version"]) != str(
                    row["version"]))):
            self._withhold("outdated")
            return None
        return lane

    def _vault_copy(self, store: LocalStore, key: str, aid: str, row: sqlite3.Row,
                    body: str, receipt: str, delivered: dict[str, Any] | None
                    ) -> PrivacyLane | bool | None:
        title, kind = str(row["title"]), str(row["kind"])
        found = self._note_copy(store, key, kind, title)
        if found is None:
            return None
        if found is False:
            return False
        front, rest = found
        if front.get("aitopsy_delivery_key") != key or front.get("artifact_id") != aid:
            return False  # another document copied into place
        if front.get("content_hash") != receipt:
            self._withhold("outdated")
            return None
        if delivered == {}:
            self._withhold("outdated")
            return None
        if delivered and (str(delivered.get("title") or "Untitled") != title
                          or doc_body(delivered) != body or delivered.get("kind") != kind):
            self._withhold("outdated")  # the receipt proves an older version
            return None
        lane = self._permitted(front.get("lane"))
        if (front.get("kind") != kind or front.get("title") != title or lane is None
                or (delivered and front.get("lane") != delivered.get("lane"))
                or not same_body(rest, title, body)):
            return False
        return lane

    def _local_copy(self, aid: str, row: sqlite3.Row, body: str
                    ) -> tuple[LocalStore, PrivacyLane] | None:
        """A configured local store holding the current, unedited, receipted copy."""
        edited = False
        for route in self._routes(aid):
            key = delivery_key_for(str(route["sink_id"]), aid, route["route_id"])
            current = route["op"] == "UPSERT" and route["state"] == "COMMITTED"
            receipt = self._receipt(int(route["outbox_id"])) if current else None
            proof: list[dict[str, Any] | None] = []  # the delivered envelope, loaded once
            for store in self.stores:
                if not current or receipt is None:
                    if self._holds(store, key):
                        self._withhold("outdated")  # a newer version or a withdrawal waits
                    continue
                if store.kind == "sqlite":
                    got = self._sqlite_copy(store, key, aid, row, body, receipt)
                else:
                    if not proof:
                        proof.append(self._delivered(route, receipt))
                    got = self._vault_copy(store, key, aid, row, body, receipt, proof[0])
                if got is False:
                    edited = True
                    continue
                if got is None:
                    continue
                sent = self._permitted(route["privacy_lane"])
                if sent is None:
                    continue
                return store, PrivacyLane.strictest(got, sent)
        if edited:
            self._withhold("edited")
        return None

    def local_ids(self) -> set[str] | None:
        """Artifacts some configured local store holds a copy of (``None``: unknowable).

        Only narrows discovery so that knowledge delivered to remote destinations alone
        never spends the verification budget; every copy is still proven on the board.
        """
        ids: set[str] = set()
        for store in self.stores:
            if store.kind == "sqlite":
                conn = self._kb_conn(store)
                if conn is not None:
                    ids.update(str(r[0]) for r in conn.execute(
                        "SELECT artifact_id FROM documents WHERE project_key = ? "
                        "AND artifact_id IS NOT NULL", (self.project_key,)))
            elif store.path.is_dir():
                index = self._vault_index(store)
                if index is None:
                    return None  # a lost index: verify by board paths instead
                ids.update(str(e["artifact_id"]) for e in index.values()
                           if isinstance(e, dict) and e.get("artifact_id"))
        return ids

    def _holds(self, store: LocalStore, key: str) -> bool:
        """The store has some copy under ``key`` (for an honest ``outdated`` count)."""
        if store.kind == "sqlite":
            conn = self._kb_conn(store)
            return conn is not None and conn.execute(
                "SELECT 1 FROM documents WHERE delivery_key = ?", (key,)).fetchone() is not None
        index = self._vault_index(store) if store.path.is_dir() else None
        return bool(index and key in index)

    def _live(self, artifact_id: str) -> bool:
        if "liveness_retractions" in self.tables and self.board.execute(
            "SELECT 1 FROM liveness_retractions WHERE target_kind = 'artifact' AND target_id = ?",
            (artifact_id,)).fetchone():
            return False
        if "liveness_checks" in self.tables:
            chk = self.board.execute(
                "SELECT status FROM liveness_checks WHERE project_key = ? AND "
                "target_kind = 'artifact' AND target_id = ? ORDER BY checked_at DESC, "
                "check_id DESC LIMIT 1", (self.project_key, artifact_id)).fetchone()
            if chk is not None and chk[0] == "STALE_DRIFT":
                return False
        return True

    def in_scope(self, artifact_id: str) -> bool:
        """Check today's restrictions before letting a copy enter the ranking."""
        if not artifact_id or not {"artifacts", "artifact_evidence"} <= self.tables:
            return False
        row = self.board.execute("SELECT project_key, privacy_lane, bucket FROM artifacts "
                                 "WHERE artifact_id = ?", (artifact_id,)).fetchone()
        if row is None or row["project_key"] != self.project_key:
            return False
        stored = self._permitted(row["privacy_lane"])
        if stored is None:
            return False
        refs = [str(x[0]) for x in self.board.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id=?", (artifact_id,))]
        return bool(refs) and self._current_lane(stored, row["bucket"], refs) is not None

    def _current_lane(self, stored: PrivacyLane, bucket: str | None,
                      refs: list[str]) -> PrivacyLane | None:
        return self._permitted(classification.current_lane(
            self.board, self._policy, refs, self.project_key, stored, bucket, index=self._claims
        ))

    def rebind(self, project_key: str, guard: EvidenceGuard, ledger: DecisionLedger) -> None:
        """Check another project for the same reader, keeping the store and claim caches."""
        self.project_key, self.guard, self.ledger = project_key, guard, ledger
        self._versions.clear()  # compared with the previous guard's withdrawals

    def _proof(self, conv_id: str) -> Repeats:
        """Same-chat repeats of the conversation's withdrawn text, proven once per guard."""
        return self.guard.repeats(self.board, conv_id, self.projection)

    def _frozen_repeat(self, artifact_id: str, refs: list[str], run_id: Any = _UNREAD) -> bool:
        """A citation repeats withdrawn text in the version the artifact's run pinned.

        :meth:`EvidenceGuard.refs_blocked` judges current positions only; a note cites
        its run's frozen version, which can still repeat a withdrawn turn after a later
        import edited the live copy. Each cited turn's pinned digest is compared as the
        delivery review compares it
        (:meth:`~aitopsy.evidence.withdrawn_repeats.Repeats.withholds_cited`). Nothing is
        read for a conversation without a withdrawal (the run id only when one has); each
        ``(conversation, pin)`` is compared once per request. A pin that cannot be read
        withholds the note, before anything about it is counted.
        """
        run = run_id
        for raw in refs:
            span = parse_ref(raw)
            if span is None:
                return True
            held = self._proof(span.conv_id)
            if held.empty:
                continue
            if run is _UNREAD:
                found = self.board.execute("SELECT run_id FROM artifacts WHERE artifact_id = ?",
                                           (artifact_id,)).fetchone()
                run = found[0] if found is not None else None
            try:
                if held.withholds_cited(self.board, self.projection, str(run) if run else None,
                                        span, versions=self._versions):
                    return True
            except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
                return True
        return False

    def admits(self, artifact_id: str, stored: Any, bucket: str | None) -> bool:
        """The board-side part of :meth:`verify` for one chat answer; no copy is opened.

        For a ``VERIFIED``/``PUBLISHED`` artifact of the bound project that the caller read
        (``stored`` lane and ``bucket`` from that row): fully verified evidence; no
        suppression (a same-chat repeat of withdrawn text included, at current positions or
        in the version the artifact's run pinned), restriction, expiry or supersession; a
        latest delivery on some route that is a receipted ``COMMITTED`` upsert at a
        permitted lane; and today's lane
        (configured bucket floors and overlapping claims, :func:`classification.current_lane`)
        within the reader's. :meth:`verify` repeats all of this before serving a copy.
        """
        lane = self._permitted(stored)
        need = {"artifact_evidence", "sink_outbox", "sink_receipts"}
        if lane is None or not need <= self.tables:
            return False
        if self.guard.target_blocked("artifact", artifact_id):
            return False
        evidence = self.board.execute(
            "SELECT span_ref, role, verified FROM artifact_evidence WHERE artifact_id = ?",
            (artifact_id,)).fetchall()
        if not evidence or any(int(e["verified"]) != 1 for e in evidence):
            return False
        refs = [str(e["span_ref"]) for e in evidence]
        if self.guard.refs_blocked(self.board, refs) or self._frozen_repeat(artifact_id, refs):
            return False
        for e in evidence:
            span = parse_ref(e["span_ref"]) if e["role"] in _EVIDENCE_ROLES else None
            if span is not None and self.ledger.status(
                span.conv_id, span.turn_start, span.turn_end
            ) == HISTORICAL:
                return False
        if not self._live(artifact_id) or not any(
            route["op"] == "UPSERT" and route["state"] == "COMMITTED"
            and self._permitted(route["privacy_lane"]) is not None
            and self._receipt(int(route["outbox_id"])) is not None
            for route in self._routes(artifact_id)
        ):
            return False
        # a private reader may read every lane: as in discovery, skip the claim lookups
        return (self.max_lane is PrivacyLane.PRIVATE
                or self._current_lane(lane, bucket, refs) is not None)

    def _body(self, body_hash: str) -> str | None:
        from aitopsy.board.objects import ObjectStore

        try:
            return ObjectStore(self.board, self.paths.objects_dir).get_text(body_hash)
        except (AitopsyError, ValueError, UnicodeDecodeError, OSError, sqlite3.Error):
            return None

    def verify(self, doc: Doc) -> Candidate | None:
        self.attempts += 1
        if doc.source == "canonical":
            return self._verify_canonical(doc)
        return self._verify_chat(doc)

    def _verify_chat(self, doc: Doc) -> Candidate | None:
        """Lane, kind, honest tier and citations of a current, servable copy, else ``None``.

        Suppressed or restricted subjects are rejected before anything is counted, so the
        ``withheld`` tallies never reveal that withdrawn evidence matched a query.
        """
        aid = doc.id
        if not aid or "artifacts" not in self.tables:
            return None
        row = self.board.execute(
            "SELECT project_key,privacy_lane,status,version,kind,title,body_hash,run_id,bucket "
            "FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
        if row is None or row["project_key"] != self.project_key:
            return None
        art_lane = self._permitted(row["privacy_lane"])
        if art_lane is None or row["status"] not in ("VERIFIED", "PUBLISHED"):
            return None
        evidence = self.board.execute(
            "SELECT span_ref, role, verified FROM artifact_evidence WHERE artifact_id = ? "
            "ORDER BY role, span_ref", (aid,)).fetchall()
        if not evidence or any(int(e["verified"]) != 1 for e in evidence):
            return None
        refs = [str(e["span_ref"]) for e in evidence]
        art_lane = self._current_lane(art_lane, row["bucket"], refs)
        if art_lane is None:
            return None
        if self.guard.target_blocked("artifact", aid) or self.guard.refs_blocked(
            self.board, refs
        ) or self._frozen_repeat(aid, refs, row["run_id"]):
            return None
        body = self._body(str(row["body_hash"]))
        if body is None:
            return None
        found = self._local_copy(aid, row, body)
        if found is None or not self._live(aid):
            return None
        store, copy_lane = found
        title = str(row["title"])
        spans = self._review(aid, title, body, art_lane)
        if spans is None:
            return None
        support = [str(e["span_ref"]) for e in evidence if e["role"] in _EVIDENCE_ROLES]
        for raw in support:
            span = parse_ref(raw)
            if span is not None and self.ledger.status(
                span.conv_id, span.turn_start, span.turn_end
            ) == HISTORICAL:
                self._withhold("historical")
                return None
        authority, title, body, regraded = grade(aid, title, body, spans)
        if regraded:
            self._note("regraded")
        shown = support[:MAX_CITATIONS]
        return Candidate("kb", aid, title, body, PrivacyLane.strictest(art_lane, copy_lane),
                         str(row["kind"]), authority, store.kind, shown,
                         regraded=regraded, runs=self.citation_runs(row["run_id"], shown),
                         bucket=str(row["bucket"]) if row["bucket"] else None)

    # -- frozen citations ------------------------------------------------------------------
    def citation_runs(self, run_id: Any, refs: list[str]) -> dict[str, str]:
        """``ref -> run`` whose pinned version proves the citation (``show --run`` opens it).

        The artifact's own run first (its grounding resolved every citation there), else the
        most recent run whose map candidate minted that exact SpanRef in this project. A run
        is named only when its pin of the cited conversation is intact, records this project
        and holds the cited text under its digest -- never a run that merely exists.
        """
        out: dict[str, str] = {}
        if self.projection is None or "run_evidence_pins" not in self.tables:
            return out
        for raw in refs:
            span = parse_ref(raw)
            if span is None:
                continue
            if run_id and self._pins(str(run_id), span):
                out[raw] = str(run_id)
                continue
            for rid in self._minting_runs(raw):
                if rid != run_id and self._pins(rid, span):
                    out[raw] = rid
                    break
        return out

    def _minting_runs(self, ref: str) -> list[str]:
        if not {"candidates", "runs"} <= self.tables:
            return []
        return [str(r[0]) for r in self.board.execute(
            "SELECT c.run_id FROM candidates c JOIN runs r ON r.run_id = c.run_id "
            "WHERE c.project_key = ? AND c.span_ref = ? GROUP BY c.run_id "
            "ORDER BY MAX(r.created_at) DESC, c.run_id DESC LIMIT 8", (self.project_key, ref))]

    def _pins(self, run_id: str, span: Any) -> bool:
        from aitopsy.evidence.projection_history import pin_row, pinned_turn_range

        try:
            pin = pin_row(self.board, run_id, span.conv_id)
            if pin is None or (pin["project_key"] or None) != self.project_key:
                return False
            turns = pinned_turn_range(self.projection, str(pin["pin_hash"]), span.turn_start,
                                      span.turn_end, binding=(pin, span.conv_id))
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            return False
        return (len(turns) == span.turn_end - span.turn_start + 1
                and span.verify("\n".join(str(t["text"]) for t in turns)))

    def _review(self, artifact_id: str, title: str, body: str, lane: PrivacyLane
                ) -> list[Any] | None:
        """The verified spans when the current body still passes the delivery review."""
        from aitopsy.evidence.grounding import review_artifact

        try:
            return list(review_artifact(self.board, self.projection, artifact_id, title, body,
                                        lane, config=self.config, suppressed=self.guard.index,
                                        repeats=self._proof))
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            return None

    # -- canonical documents -------------------------------------------------------------
    def canonical_rows(self) -> list[sqlite3.Row]:
        """Synced canonical rows of the bound project with exact scope and a local owner."""
        need = {"project_key", "destination_fp", "content_hash", "workspace"}
        if not need <= self.canonical_cols:
            return []
        lanes = permitted_lanes(self.max_lane)
        return self.board.execute(
            "SELECT * FROM canonical_docs WHERE project_key = ? AND status = 'SYNCED' AND "
            f"lane IN ({','.join('?' for _ in lanes)}) AND content_hash IS NOT NULL "
            "ORDER BY doc_key LIMIT ?", (self.project_key, *lanes, MAX_CANONICAL + 1)).fetchall()

    def canonical_copy(self, row: sqlite3.Row, store: LocalStore
                       ) -> tuple[str, str, dict[str, Any]] | None:
        """``(title, body, extra)`` of the owner's copy of a synced canonical row."""
        if self.guard.matcher.match_path(f"{row['repo_slug']}/{row['rel_path']}"):
            return None
        if row["destination_fp"] != store.fingerprint(self.paths):
            return None
        source_key = str(row["source_key"])
        key = local_key(source_key)
        if store.kind == "sqlite":
            conn = self._kb_conn(store)
            if conn is None:
                return None
            doc = conn.execute(
                "SELECT artifact_id, title, kind, body, content_hash, document_json, "
                "project_key FROM documents WHERE delivery_key = ?", (key,)).fetchone()
            if (doc is None or not _row_intact(doc) or doc["artifact_id"] != source_key
                    or doc["kind"] != "canonical_doc" or doc["content_hash"] != row[
                        "content_hash"]):
                return None
            return str(doc["title"]), str(doc["body"]), {"exact": True}
        index = self._vault_index(store) if store.path.is_dir() else None
        entry = index.get(key) if index is not None else None
        rel = entry.get("path") if isinstance(entry, dict) else None
        data = read_note(store.path, rel) if _safe_rel(rel) else None
        if data is None or not isinstance(entry, dict):
            return None
        front, rest = parse_note(data)
        title = front.get("title") if isinstance(front.get("title"), str) else ""
        edited = (not _index_agrees(data, entry)
                  or front.get("aitopsy_delivery_key") != key
                  or front.get("artifact_id") != source_key
                  or front.get("kind") != "canonical_doc" or not title
                  or front.get("content_hash") != row["content_hash"])
        return title, note_body(rest, title), {"exact": False, "front": front, "edited": edited}

    def _verify_canonical(self, doc: Doc) -> Candidate | None:
        row, store, extra = doc.ref
        lane = self._permitted(row["lane"])
        if lane is None:
            return None
        if self.guard.matcher.match_key(self.project_key) or self.guard.matcher.match_path(
            f"{row['repo_slug']}/{row['rel_path']}"
        ):
            return None
        if not extra.get("exact") and not self._canonical_rendering(row, doc, extra):
            self._withhold("canonical_unverified")
            return None
        blob = str(row["blob_hash"])
        citation = {"ref": f"canonical:{row['doc_key']}@{blob[:16]}", "repo": row["repo_slug"],
                    "path": row["rel_path"], "commit": row["git_commit"], "blob_sha256": blob}
        return Candidate("canonical", str(row["doc_key"]), doc.title, doc.text, lane,
                         "canonical_doc", "canonical_doc", store.kind, [citation["ref"]],
                         citation)

    def _canonical_rendering(self, row: sqlite3.Row, doc: Doc, extra: dict[str, Any]) -> bool:
        """The note's title and body equal a fresh rendering of the committed source."""
        from aitopsy.mcp.canonical_proof import rendered_matches

        try:
            return rendered_matches(row, doc.title, doc.text, extra.get("front") or {},
                                    self.config or AitopsyConfig())
        except (AitopsyError, ValueError, KeyError, TypeError, OSError, UnicodeDecodeError):
            return False

    def legacy_canonical(self) -> int:
        """Synced canonical rows that predate exact scope (need ``federate-specs``)."""
        if "canonical_docs" not in self.tables:
            return 0
        if "project_key" not in self.canonical_cols:
            sql = "SELECT COUNT(*) FROM canonical_docs WHERE status = 'SYNCED'"
        else:
            sql = ("SELECT COUNT(*) FROM canonical_docs WHERE status = 'SYNCED' "
                   "AND (destination_fp IS NULL OR content_hash IS NULL)")
        return int(self.board.execute(sql).fetchone()[0])


def _row_intact(row: sqlite3.Row) -> bool:
    """The searchable columns still match the stored document and its recorded hash."""
    try:
        document = json.loads(row["document_json"])
    except (TypeError, ValueError):
        return False
    return (isinstance(document, dict) and document_hash(document) == row["content_hash"]
            and doc_body(document) == row["body"]
            and str(document.get("title") or "Untitled") == row["title"])


# -- honest tiers -----------------------------------------------------------------------------
def shown_tiers(title: str, body: str) -> list[str]:
    """Every tier a reader would see: title and heading stamps and each provenance line."""
    found = [m.group(1) for m in [_TITLE_TIER.match(title)] if m]
    found += [m.group(2) for m in _HEADING_TIER.finditer(body)]
    found += [m.group(2) for m in _HEADER_TIER.finditer(body)]
    return [t for t in found if t]


def grade(aid: str, title: str, body: str, spans: list[Any]) -> tuple[str, str, str, bool]:
    """``(authority, title, body, regraded)`` under the shared grading of the artifact.

    A stronger label than the honest tier (an older release's paraphrase stamped
    ``human_verified``) is rewritten to the honest one everywhere it is displayed; an
    understated label is honest and kept; an unlabeled document takes the honest tier.
    """
    from aitopsy.evidence.grounding import artifact_tier
    from aitopsy.pipeline.provenance import tier_rank

    honest = artifact_tier(aid, title, body, spans)
    shown = shown_tiers(title, body)
    if not shown:
        return honest, title, body, False
    strongest = min(shown, key=tier_rank)
    if tier_rank(strongest) >= tier_rank(honest):
        weakest = max(shown, key=tier_rank)
        return weakest, title, body, False
    def honest_of(tier: str) -> str:
        return honest if tier_rank(tier) < tier_rank(honest) else tier

    title = _TITLE_TIER.sub(lambda m: f"[{honest_of(m.group(1))}{m.group(2)}]", title, count=1)
    body = _HEADING_TIER.sub(
        lambda m: f"{m.group(1)}[{honest_of(m.group(2))}{m.group(3)}]", body)
    body = _HEADER_TIER.sub(lambda m: m.group(1) + honest_of(m.group(2)) + m.group(3), body)
    return honest, title, body, True


# -- discovery ---------------------------------------------------------------------------------
def _chat_rows(check: BoardCheck) -> Iterator[sqlite3.Row]:
    need = {"artifacts", "objects", "sink_outbox", "artifact_evidence"}
    if not need <= check.tables or "project_key" not in _cols(check.board, "artifacts"):
        return iter(())
    lanes = permitted_lanes(check.max_lane)
    obj_cols = _cols(check.board, "objects")
    external = "o.external_path" if "external_path" in obj_cols else "NULL AS external_path"
    rows = check.board.execute(
        f"SELECT a.artifact_id, a.kind, a.title, a.body_hash, o.body, {external} "
        "FROM artifacts a JOIN objects o ON o.hash = a.body_hash "
        "WHERE a.project_key = ? AND a.status IN ('VERIFIED', 'PUBLISHED') AND "
        f"a.privacy_lane IN ({','.join('?' for _ in lanes)}) AND EXISTS ("
        "SELECT 1 FROM sink_outbox x WHERE x.artifact_id = a.artifact_id AND x.op = 'UPSERT' "
        "AND x.state = 'COMMITTED') ORDER BY a.artifact_id", (check.project_key, *lanes))
    if check.max_lane is PrivacyLane.PRIVATE:
        return rows
    return (row for row in rows if check.in_scope(str(row["artifact_id"])))


def _decode(check: BoardCheck, row: sqlite3.Row) -> str | None:
    raw = row["body"]
    if raw is None:
        return check._body(str(row["body_hash"]))  # an overflowed (external) object
    try:
        return bytes(raw).decode("utf-8") if not isinstance(raw, str) else raw
    except UnicodeDecodeError:
        return None


def discover(check: BoardCheck, terms: list[str]) -> Discovery:
    """Every eligible board document and owned canonical copy containing a query word."""
    out = Discovery()
    matcher = word_matcher(terms)
    if matcher is None:
        return out
    heap: list[tuple[int, int, Doc]] = []
    seq = 0
    local = check.local_ids()

    def offer(doc: Doc) -> None:
        out.matched += 1
        item = (doc.present, -doc.seq, doc)
        if len(heap) < MAX_RANKED:
            heapq.heappush(heap, item)
        elif item[:2] > heap[0][:2]:
            heapq.heapreplace(heap, item)

    for row in _chat_rows(check):
        out.examined += 1
        if out.examined > MAX_ELIGIBLE:
            out.truncated.append("eligible")
            break
        if local is not None and str(row["artifact_id"]) not in local:
            continue
        body = _decode(check, row)
        if body is None:
            continue
        title = str(row["title"] or "")
        present = {m.group() for m in matcher.finditer(fold(f"{title}\n{body}"))}
        seq += 1
        if present:
            offer(Doc("kb", str(row["artifact_id"]), str(row["kind"] or ""), title, body,
                      len(present), seq))
    rows = check.canonical_rows()
    if len(rows) > MAX_CANONICAL:
        out.truncated.append("canonical")
        rows = rows[:MAX_CANONICAL]
    for row in rows:
        for store in check.stores:
            copy = check.canonical_copy(row, store)
            if copy is None:
                continue
            title, body, extra = copy
            present = {m.group() for m in matcher.finditer(fold(f"{title}\n{body}"))}
            seq += 1
            if present and extra.get("edited"):
                check._withhold("edited")  # matched, but never served as the synced copy
            elif present:
                offer(Doc("canonical", str(row["doc_key"]), "canonical_doc", title, body,
                          len(present), seq, (row, store, extra)))
            break  # one owner per synced row
    if out.matched > len(heap):
        out.truncated.append("ranked")
    out.docs = [item[2] for item in sorted(heap, key=lambda i: (-i[0], -i[1]))]
    return out


__all__ = [
    "MAX_CITATIONS",
    "MAX_ELIGIBLE",
    "MAX_RANKED",
    "MAX_SCAN",
    "MAX_VERIFY",
    "BoardCheck",
    "Candidate",
    "Discovery",
    "Doc",
    "LocalStore",
    "default_note_path",
    "discover",
    "grade",
    "local_stores",
    "parse_note",
    "read_note",
    "same_body",
    "shown_tiers",
    "word_matcher",
]
