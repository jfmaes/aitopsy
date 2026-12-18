"""Per-request evidence guard shared by the MCP tools and the CLI readers.

A guard is loaded fresh for every request, so a long-running reader (an MCP server that
opened its read-only connections before an operator ran ``aitopsy suppress``) honors
every suppression recorded since on its very next call. Nothing here writes.

* **suppressions** -- whole conversations, any *overlapping* turn range, the exact
  SpanRefs and evidence digests of suppressed decisions/artifacts, and target
  tombstones (:class:`~aitopsy.board.suppressions.SuppressionIndex`);
* **restrictions** -- the current restricted matcher: a restricted project key or a
  conversation whose recorded workspace is restricted is never served. Every recorded
  workspace field (:data:`WORKSPACE_KEYS`, the fields the report reads) is judged by its
  path tokens; a workspace a trusted local store recorded (never a web export, a relative,
  ``file://`` host or UNC path) is also judged by the linked worktree and git remotes its
  local ``.git`` metadata names -- the same bounded metadata reads the restriction policy
  makes for real workspaces, read afresh for each request (a cache per guard, bounded), so
  a long-running reader never keeps a stale identity. Metadata that cannot be read is
  withheld (fail closed); an older board that recorded none is judged by its key alone;
* **decision ledger** -- the bound project's decision evidence, used to tell a
  ``current`` statement (cited by an active decision) from a ``historical`` one (cited
  only by superseded decisions) and from ``unreviewed`` raw chat, and to give a raw turn
  its *effective* lane: the strictest of the turn's own lane and the floor of every
  decision citing it (its folded floor lane and configured bucket floors), so a turn
  behind private knowledge is never shown to a less private reader.
* **raw visibility** (:func:`hidden_turn`, :func:`personal_turn`) -- one rule for every
  raw reader (search, ``open_span`` centre and context, ``aitopsy show``), applied before
  any excerpt is cut: reasoning, ``meta``, hidden, unresolved truncated or otherwise
  unknown content is never shown, and a personal statement or denial (the shared
  :func:`~aitopsy.policy.identity.identity_claim` policy over the *complete* turn) needs a
  ``private`` reader even before any decision cites it. A personal assertion made by an
  assistant is never offered to an agent as context at all.
* **live identity** (:func:`projected_turn_ok`) -- a live projected turn is judged by the
  board's labels and withdrawals only while the board records the same event (id and full
  text digest) at its position; read both through one board snapshot per request
  (:func:`aitopsy.evidence.projection_identity.board_snapshot`). A turn left behind or ahead
  of the board by an interrupted import is withheld, and a projected row is read at the
  strictest of its own lane and its conversation's recorded lane
  (:meth:`EvidenceGuard.projected_lane`), as ``aitopsy_open_span`` already requires.
* **same-chat repeats** (:meth:`EvidenceGuard.repeats`) -- a turn holding the complete text
  of a withdrawn turn of its own conversation is withheld as well, and a conversation whose
  withdrawn text cannot be proven is withheld whole
  (:mod:`aitopsy.evidence.withdrawn_repeats`). :meth:`EvidenceGuard.ref_blocked` applies it
  at current positions; with a ``projection`` the withdrawn text is proven against the live
  projection, without one its stored digest must at least be a full digest. Frozen readers
  compare their own digests through the same answer.
* **withdrawn passages** (:meth:`EvidenceGuard.passages`) -- a suppressed citation of part of
  a message is also withheld from a larger or overlapping span, the full message and every
  whole-turn repeat of it in the conversation, while a separate excerpt of the same message
  still opens (:mod:`aitopsy.evidence.withdrawn_passages`). Raw readers apply it after the
  rules above; :meth:`EvidenceGuard.ref_blocked` is unchanged.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from aitopsy.board.outbox import decision_artifact_id
from aitopsy.board.suppressions import WHOLE_CONVERSATION, SuppressionIndex
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.evidence.projection_identity import matches
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.evidence.withdrawn_passages import REFUSED, Passages, live_texts, locate
from aitopsy.evidence.withdrawn_repeats import EMPTY, Repeats, cited_by, prove
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.restricted import RestrictedMatcher, git_identity, matcher_for
from aitopsy.policy.taint import lane_of

CURRENT = "current"
HISTORICAL = "historical"
UNREVIEWED = "unreviewed"

# Workspace fields a conversation's metadata may record (the report reads the same fields).
WORKSPACE_KEYS = ("workspace_dir", "cwd", "workspace", "workspace_root", "project_root")
CONVERSATIONS_CACHED = 8192  # conversation verdicts one guard keeps (bounded)
WORKSPACES_CACHED = 16384  # workspace verdicts one guard keeps (bounded: each is one path)
_KEY_SPLIT = re.compile(r"[^\w.-]+")
_HASH8 = frozenset("0123456789abcdef")
_LABEL_RE = re.compile(r"\[([^\[\]\s]{1,160})\]")  # ``[scope]`` labels in proposal titles

# Raw turn kinds a reader may see. Everything else -- ``thinking``, ``meta``, tool I/O and
# any kind this build does not know -- stays inside the kernel.
VISIBLE_KINDS = frozenset({"text", "code", "diff"})
_KNOWN_KINDS = frozenset({"text", "thinking", "code", "command", "diff", "error", "tool_io",
                          "attachment", "meta"})
_CONCEALED_KINDS = frozenset({"thinking", "meta"})
_HIDDEN_FLAGS = ("hidden", "truncated", "is_meta")
HUMAN_AUTHORS = frozenset({"human_typed", "human_pasted"})

Range = tuple[int, int]


def _meta(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"unreadable": True}
    return value if isinstance(value, Mapping) else {"unreadable": True}


def hidden_turn(kind: Any, meta: Any = None, *, operator_result: bool = False) -> bool:
    """Reasoning, ``meta``, hidden, unresolved truncated or unknown content.

    ``kind`` is the projection/board ``message_kind`` (a missing value is a legacy
    projection row, which only ever held prose); ``meta`` the event's typed status.
    An operator opening a cited tool result can read that result explicitly.
    Agent context and raw discovery keep the narrower prose-only view.
    """
    if str(kind if kind is not None else "text") not in VISIBLE_KINDS and not (
        operator_result and kind in ("error", "tool_io")
    ):
        return True
    flags = _meta(meta)
    return bool(flags.get("unreadable")) or any(flags.get(f) is True for f in _HIDDEN_FLAGS)


def concealed_turn(kind: Any, meta: Any = None) -> bool:
    """Reasoning, ``meta``, hidden, unresolved truncated or unknown-kind content.

    Narrower than :func:`hidden_turn`: tool output is untrusted but not concealed, so
    text derived from it (a proposal title) may still be offered.
    """
    value = str(kind if kind is not None else "text")
    if value in _CONCEALED_KINDS or value not in _KNOWN_KINDS:
        return True
    flags = _meta(meta)
    return bool(flags.get("unreadable")) or any(flags.get(f) is True for f in _HIDDEN_FLAGS)


def personal_turn(text: str) -> bool:
    """The complete turn states or denies something personal (shared identity policy)."""
    try:
        return identity_claim(str(text or ""))
    except Exception:  # an unparseable statement is treated as personal: fail closed
        return True


def board_turn(board: sqlite3.Connection | None, conv_id: str, turn: int
               ) -> sqlite3.Row | None:
    """The board event of one turn (id, author, trust, kind, typed status and text digest).

    ``None`` when the board records no event there. A live projected turn is only judged
    by this row while it is the same event (:func:`projected_turn_ok`).
    """
    if board is None:
        return None
    cols = {str(r[1]) for r in board.execute("PRAGMA table_info(events)")}
    meta = "meta_json" if "meta_json" in cols else "'{}' AS meta_json"
    kind = "message_kind" if "message_kind" in cols else "'text' AS message_kind"
    digest = "text_hash" if "text_hash" in cols else "NULL AS text_hash"
    return board.execute(
        f"SELECT event_id, author_kind, trust_tier, {kind}, {meta}, {digest} FROM events "
        "WHERE conv_id = ? AND turn_index = ?", (conv_id, int(turn))).fetchone()


def projected_turn_ok(event: sqlite3.Row | None, event_id: Any, text: Any) -> bool:
    """The live projected turn ``(event_id, text)`` is the board ``event`` at its position.

    Same event id and, unless the board has no digest column at all, the same SHA-256 digest
    of the full text (:func:`aitopsy.evidence.projection_identity.matches`). Anything else --
    no event, another event, other text, as after an interrupted or crashed import, or a
    stored digest that cannot be read -- is withheld.
    """
    return matches(event, event_id, text)


def recorded_lane(board: sqlite3.Connection | None, conv_id: str) -> PrivacyLane | None:
    """The lane the board records for a conversation (``None``: none recorded).

    A live projected turn is read at the strictest of its own lane and this one: the board
    commits a refresh before the projection does, so a conversation an import already made
    more private is never served at the laxer lane its projected rows still carry. A board
    without the column (a minimal legacy table) records none; any other read error raises.
    """
    if board is None or not _has(board, "conversations") or "privacy_lane" not in {
        str(r[1]) for r in board.execute("PRAGMA table_info(conversations)")
    }:
        return None
    row = board.execute("SELECT privacy_lane FROM conversations WHERE conv_id = ?",
                        (conv_id,)).fetchone()
    return None if row is None or row[0] is None else lane_of(row[0])


def parse_ref(raw: object) -> SpanRef | None:
    try:
        return raw if isinstance(raw, SpanRef) else SpanRef.parse(str(raw))
    except Exception:  # malformed refs are never servable
        return None


def _has(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() \
        is not None


def _overlaps(start: int, end: int, ranges: Iterable[Range]) -> bool:
    return any(a == WHOLE_CONVERSATION or (start <= b and end >= a) for a, b in ranges)


def _remember(cache: dict[Any, Any], key: Any, value: Any, limit: int) -> None:
    """Keep ``value`` under ``key`` in a cache of at most ``limit`` entries (oldest out)."""
    if key not in cache and len(cache) >= limit:
        del cache[next(iter(cache))]
    cache[key] = value


def metadata_workspaces(raw: Any) -> tuple[str, ...] | None:
    """The workspace paths a conversation's ``metadata_json`` records (``None``: unreadable).

    No metadata (SQL ``NULL``, blank text, JSON ``null`` or ``{}``) records none. Anything
    else that is not a JSON object, or a workspace field holding anything but a string,
    cannot be judged: ``None`` tells the caller to fail closed.
    """
    if raw is None:
        return ()
    if isinstance(raw, bytes | bytearray):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return ()
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if value is None:
        return ()
    if not isinstance(value, dict):
        return None
    found: list[str] = []
    for key in WORKSPACE_KEYS:
        item = value.get(key)
        if item is None:
            continue
        if not isinstance(item, str):
            return None
        if item.strip():
            found.append(item.strip())
    return tuple(dict.fromkeys(found))


def local_workspace(raw: str) -> str | None:
    """``raw`` as an absolute local directory path whose ``.git`` metadata may be read.

    Never a relative path (it would resolve against the reader's working directory), a
    ``file://`` host or a UNC path (``\\\\host\\share``: a network read).
    """
    norm = normalize_workspace_path(raw)
    if not norm or not norm.startswith("/") or norm.startswith("//"):
        return None
    return norm


def _key_tokens(text: str) -> Iterator[str]:
    """Tokens shaped like a project key (``<slug>-<hash8>``), found in linear time."""
    for token in _KEY_SPLIT.split(text):
        if len(token) > 9 and token[-9] == "-" and set(token[-8:]) <= _HASH8:
            yield token


def names_restricted(matcher: RestrictedMatcher, text: Any,
                     key: Callable[[str], bool] | None = None) -> bool:
    """Text naming a confidential term, a restricted path or a restricted project key.

    ``key`` judges one project-key-shaped token or ``[scope]`` label (default
    :meth:`~aitopsy.policy.restricted.RestrictedMatcher.match_key`; a caller may pass a
    cached one). Nothing is echoed: the answer is a boolean.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    restricted = key or matcher.match_key
    return bool(
        matcher.confidential_hit(text)
        or matcher.restricted_paths(text)[1]
        or any(restricted(k) for k in _key_tokens(text))
        or any(restricted(k) for k in _LABEL_RE.findall(text))
        or (("/" in text or "\\" in text) and not any(c.isspace() for c in text)
            and matcher.match_path(text))
    )


def config_floors(config: object) -> tuple[dict[str, str], set[str] | None]:
    """Today's ``(bucket floors, known buckets)`` of ``config`` (``None``: no taxonomy)."""
    privacy = getattr(config, "privacy", None)
    known = getattr(privacy, "buckets", None)
    return (dict(getattr(privacy, "bucket_floors", None) or {}),
            set(known) if known is not None else None)


def bucket_lanes(buckets: Any, floors: Mapping[str, str],
                 known: set[str] | None) -> list[PrivacyLane]:
    """Floors a fold op's ``buckets`` impose today: each configured bucket floor, and
    ``private`` for a bucket the configured taxonomy (``known``) does not hold."""
    items = buckets if isinstance(buckets, list) else []
    lanes: list[PrivacyLane] = []
    if known is not None and any(not isinstance(b, str) or b not in known for b in items if b):
        lanes.append(PrivacyLane.PRIVATE)
    lanes += [lane_of(floors[b]) for b in items if isinstance(b, str) and floors.get(b)]
    return lanes


Entry = tuple[int, int, bool, PrivacyLane | None]


def _decision_floors(board: sqlite3.Connection, project_key: str,
                     bucket_floors: dict[str, str],
                     known: set[str] | None = None) -> dict[str, PrivacyLane]:
    """Strictest folded floor lane (plus configured bucket floors) per decision."""
    floors: dict[str, PrivacyLane] = {}
    if not _has(board, "project_folds"):
        return floors
    for op_kind, target, new, raw in board.execute(
        "SELECT op_kind, target_id, new_id, payload_json FROM project_folds "
        "WHERE project_key = ?", (project_key,),
    ):
        did = new if op_kind in ("ADD_DECISION", "SUPERSEDE") else (
            target if op_kind == "NOOP" else None)
        if not did:
            continue
        try:
            payload = json.loads(raw or "{}")
        except ValueError:
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        lanes = [lane_of(payload["floor_lane"])] if payload.get("floor_lane") else []
        lanes += bucket_lanes(payload.get("buckets"), bucket_floors, known)
        if lanes:
            prior = floors.get(str(did))
            floors[str(did)] = PrivacyLane.strictest(*lanes, *((prior,) if prior else ()))
    return floors


def superseded_maps(board: sqlite3.Connection, project: str) -> set[str]:
    """Maps explicitly retired because a decision they summarized was replaced.

    An authored summary can have a distinct decision ID. Its fold record still exists
    for replay, but it can no longer make an obsolete value current. Ignore route-only
    retractions and maps retained while a replacement is held for quality.
    """
    if not _has(board, "outbox_successors"):
        return set()
    return {str(r[0]) for r in board.execute(
        "SELECT a.artifact_id FROM outbox_successors s "
        "JOIN sink_outbox o ON o.outbox_id = s.outbox_id "
        "JOIN artifacts a ON a.artifact_id = o.artifact_id "
        "WHERE s.project_key = ? AND a.project_key = s.project_key AND o.op = 'RETRACT' "
        "AND a.kind = 'memory_map' AND a.status = 'RETRACTED'", (project,))}


def _restriction_lanes(board: sqlite3.Connection, project_key: str, config: object
                       ) -> dict[str, list[tuple[SpanRef, PrivacyLane]]]:
    """``conv -> [(span, lane)]`` of the project's pruned candidates' restriction records.

    One read per ledger (never per turn). The lane joins the record's explicit lane, the
    bucket floor recorded at commit and today's configured floor (``private`` for a bucket
    that has left the configured list), as compile folds them
    (:func:`aitopsy.pipeline.classification.restriction_lanes`). A board without the table
    (before schema 014) has none.
    """
    from aitopsy.config import AitopsyConfig
    from aitopsy.pipeline import classification

    if not classification.has_restrictions(board):
        return {}
    floors, known = config_floors(config)
    found: dict[str, list[tuple[SpanRef, PrivacyLane]]] = defaultdict(list)
    sql = classification.RESTRICTION_SQL + "WHERE r.project_key = ?"
    for row in classification.rows_of(board.execute(sql, (project_key,))):
        span = classification.parse_span(row["span_ref"])
        if span is None or span.conv_id != row["conv_id"]:
            continue
        if isinstance(config, AitopsyConfig):
            lanes = classification.restriction_lanes(config, row)
        else:  # no full configuration (a verifier or stand-in): the floors it carries
            lanes = [lane_of(row[k]) for k in ("recommended_lane", "floor_lane") if row.get(k)]
            lanes += bucket_lanes([row["bucket"]] if row.get("bucket") else [], floors, known)
        if lanes:
            found[span.conv_id].append((span, PrivacyLane.strictest(*lanes)))
    return dict(found)


@dataclass(slots=True)
class DecisionLedger:
    """Decision evidence of one project, by conversation: ``(start, end, active, floor)``.

    ``restricted`` holds the project's restriction records (``evidence_restrictions``, a
    pruned candidate's lane on the excerpt it located): they raise the lane of every
    reader showing overlapping words, but are never a decision, so :meth:`status` and
    :meth:`superseded` ignore them.
    """

    by_conv: dict[str, list[Entry]] = field(default_factory=dict)
    restricted: dict[str, list[tuple[SpanRef, PrivacyLane]]] = field(default_factory=dict)

    @classmethod
    def load(cls, board: sqlite3.Connection | None, project_key: str,
             config: object = None) -> DecisionLedger:
        if board is None:
            return cls()
        restricted = _restriction_lanes(board, project_key, config)
        if not _has(board, "decision_records"):
            return cls(restricted=restricted)
        active: set[str] = set()
        if _has(board, "active_decisions"):
            active = {str(r[0]) for r in board.execute(
                "SELECT decision_id FROM active_decisions WHERE project_key = ?",
                (project_key,))}
        floors = _decision_floors(board, project_key, *config_floors(config))
        retired = superseded_maps(board, project_key)
        found: dict[str, list[Entry]] = defaultdict(list)
        for did, status, raw in board.execute(
            "SELECT decision_id, status, span_refs_json FROM decision_records "
            "WHERE project_key = ?", (project_key,),
        ):
            live = status == "ACTIVE" and (not active or str(did) in active)
            if live and retired and decision_artifact_id(project_key, str(did)) in retired:
                live = False
            try:
                refs = json.loads(raw or "[]")
            except ValueError:
                continue
            for ref in refs if isinstance(refs, list) else ():
                span = parse_ref(ref)
                if span is not None:
                    found[span.conv_id].append(
                        (span.turn_start, span.turn_end, live, floors.get(str(did))))
        return cls(dict(found), restricted)

    def _hits(self, conv_id: str, start: int, end: int) -> list[bool]:
        return [live for a, b, live, _lane in self.by_conv.get(conv_id, ())
                if start <= b and end >= a]

    def lane(self, conv_id: str, start: int, end: int, *, ref: SpanRef | None = None,
             context: str | None = None) -> PrivacyLane | None:
        """Strictest floor of every decision citing an overlapping turn and of every
        restriction record covering the text shown (``None``: none).

        A reader showing whole turns passes only the range: a record on any of their
        characters counts. A reader showing an excerpt passes its ``ref`` (and the cited
        revision's turn text as ``context``): a record counts only where its characters
        intersect the excerpt's and, given ``context``, its digest verifies against it
        (:func:`aitopsy.pipeline.classification.overlaps`).
        """
        lanes = [lane for a, b, _live, lane in self.by_conv.get(conv_id, ())
                 if start <= b and end >= a and lane is not None]
        records = self.restricted.get(conv_id, ()) if self.restricted else ()
        if records:
            from aitopsy.pipeline.classification import overlaps

            if ref is not None and ref.conv_id == conv_id:
                text = context if ref.turn_start == ref.turn_end else None
                lanes += [lane for span, lane in records if overlaps(ref, span, text)]
            else:
                lanes += [lane for span, lane in records
                          if start <= span.turn_end and end >= span.turn_start]
        return PrivacyLane.strictest(*lanes) if lanes else None

    def effective(self, conv_id: str, start: int, end: int, own: PrivacyLane, *,
                  ref: SpanRef | None = None, context: str | None = None) -> PrivacyLane:
        floor = self.lane(conv_id, start, end, ref=ref, context=context)
        return own if floor is None else PrivacyLane.strictest(own, floor)

    def status(self, conv_id: str, start: int, end: int) -> str:
        """``current`` / ``historical`` / ``unreviewed`` for a raw chat range."""
        hits = self._hits(conv_id, start, end)
        if any(hits):
            return CURRENT
        return HISTORICAL if hits else UNREVIEWED

    def superseded(self, conv_id: str, start: int, end: int) -> bool:
        """True when a superseded (or withdrawn) decision cites any overlapping turn."""
        return any(not live for live in self._hits(conv_id, start, end))


_STORE = "(SELECT s.adapter_id FROM source_stores s WHERE s.store_id = c.store_id)"
_LOOKUP = (f"SELECT c.project_key, c.metadata_json, {_STORE} FROM conversations c "
           "WHERE c.conv_id = ?")


def _probe_lookup(board: sqlite3.Connection, *, scan: bool = False) -> str:
    """The conversation query an older board's schema allows (``""``: no table)."""
    if not _has(board, "conversations"):
        return ""
    cols = {str(r[1]) for r in board.execute("PRAGMA table_info(conversations)")}
    meta = "c.metadata_json" if "metadata_json" in cols else "NULL"
    store = "NULL"
    if "store_id" in cols and _has(board, "source_stores") and "adapter_id" in {
        str(r[1]) for r in board.execute("PRAGMA table_info(source_stores)")
    }:
        store = _STORE
    project = "c.project_key" if "project_key" in cols else "NULL"
    if scan:
        return f"SELECT c.conv_id, {project}, {meta}, {store} FROM conversations c"
    return f"SELECT {project}, {meta}, {store} FROM conversations c WHERE c.conv_id = ?"


def trusted_store(adapter: Any) -> bool:
    return isinstance(adapter, str) and bool(adapter.strip()) and not is_untrusted_store(adapter)


def conversation_sources(
    board: sqlite3.Connection,
) -> Iterator[tuple[str, str | None, Any, bool]]:
    """Read project, metadata and source trust together for whole-board reports only."""
    sql = _probe_lookup(board, scan=True)
    if sql:
        for conv, project, raw, adapter in board.execute(sql):
            yield str(conv), str(project) if project else None, raw, trusted_store(adapter)


@dataclass(slots=True)
class EvidenceGuard:
    """Suppressions + restrictions snapshot for one request of one bound project."""

    project_key: str
    index: SuppressionIndex
    matcher: RestrictedMatcher
    # conversation -> (project, recorded workspaces or None if unreadable, trusted store)
    _convs: dict[str, tuple[str | None, tuple[str, ...] | None, bool]] = field(
        default_factory=dict)
    _blocked: dict[str, bool] = field(default_factory=dict)
    _spaces: dict[tuple[str, bool], bool] = field(default_factory=dict)
    _lookup: str | None = None  # the per-conversation query this board's schema allows
    _lanes: dict[str, PrivacyLane | None] = field(default_factory=dict)
    # the live projection that proves withdrawn text (``None``: board-only, see repeats)
    projection: sqlite3.Connection | None = None
    _repeats: dict[tuple[str, int], Repeats] = field(default_factory=dict)
    _passages: dict[tuple[str, int], Passages] = field(default_factory=dict)

    @classmethod
    def load(cls, board: sqlite3.Connection | None, config: object,
             project_key: str, *, projection: sqlite3.Connection | None = None
             ) -> EvidenceGuard:
        index = SuppressionIndex.load(board) if board is not None else SuppressionIndex()
        return cls(project_key, index, matcher_for(config), projection=projection)

    # -- project / conversation ----------------------------------------------------------
    def project_blocked(self) -> bool:
        return bool(self.matcher.match_key(self.project_key))

    def conversation_blocked(self, board: sqlite3.Connection | None, conv_id: str) -> bool:
        """Whole-conversation suppression, or a restricted project or recorded workspace.

        Metadata that cannot be read (not a JSON object, a workspace field that is not a
        string) blocks the conversation: nothing is raised and nothing of it is shown.
        """
        if any(a == WHOLE_CONVERSATION for a, _ in self.index.ranges.get(conv_id, ())):
            return True
        if board is None:
            return False
        known = self._blocked.get(conv_id)
        if known is None:
            project, spaces, trusted = self._conversation(board, conv_id)
            known = (bool(project and self.matcher.match_key(project)) or spaces is None
                     or any(self.workspace_blocked(s, trusted) for s in spaces))
            _remember(self._blocked, conv_id, known, CONVERSATIONS_CACHED)
        return known

    def conversation_project(self, board: sqlite3.Connection | None,
                             conv_id: str) -> str | None:
        """The project a conversation recorded (``None``: unknown). One point lookup; its
        workspaces are not judged (no ``.git`` metadata is read) until they are needed."""
        return None if board is None else self._conversation(board, conv_id)[0]

    def _conversation(self, board: sqlite3.Connection, conv_id: str
                      ) -> tuple[str | None, tuple[str, ...] | None, bool]:
        """``(project, recorded workspaces, trusted store)``, read once per guard (bounded)."""
        known = self._convs.get(conv_id)
        if known is None:
            row = self._row(board, conv_id)
            if row is None:
                known = (None, (), False)
            else:
                known = (str(row[0]) if row[0] else None, metadata_workspaces(row[1]),
                         trusted_store(row[2]))
            _remember(self._convs, conv_id, known, CONVERSATIONS_CACHED)
        return known

    def _row(self, board: sqlite3.Connection, conv_id: str) -> Any:
        """``(project_key, metadata_json, store adapter)`` of one conversation, or ``None``.

        The current schema is read directly; only when that fails is the board's schema
        probed (once per guard): an older board without ``metadata_json`` records no
        workspace, and one without a store table no trusted store, so no ``.git``
        metadata is read for it.
        """
        sql = self._lookup if self._lookup is not None else _LOOKUP
        try:
            return board.execute(sql, (conv_id,)).fetchone() if sql else None
        except sqlite3.OperationalError:
            if self._lookup is not None:
                raise
        self._lookup = _probe_lookup(board)
        return board.execute(self._lookup, (conv_id,)).fetchone() if self._lookup else None

    def trusted_conversation(self, board: sqlite3.Connection, conv_id: str) -> bool:
        return self._conversation(board, conv_id)[2]

    def projected_lane(self, board: sqlite3.Connection | None, conv_id: str,
                       own: PrivacyLane) -> PrivacyLane:
        """``own`` (a live projected row's lane) joined with the lane the board records
        for its conversation (:func:`recorded_lane`, read once per guard, bounded)."""
        if board is None:
            return own
        if conv_id not in self._lanes:
            _remember(self._lanes, conv_id, recorded_lane(board, conv_id), CONVERSATIONS_CACHED)
        recorded = self._lanes.get(conv_id)
        return own if recorded is None else PrivacyLane.strictest(own, recorded)

    def workspace_blocked(self, path: str, trusted: bool) -> bool:
        """A recorded workspace names a restricted workspace (judged once per guard).

        Path tokens always; the linked worktree and git remotes only for an absolute local
        path a trusted store recorded (:func:`local_workspace`), read afresh rather than
        from the process-wide identity cache, and only when some restricted term could
        match a path at all. An identity that cannot be read is withheld.
        """
        key = (path, trusted)
        known = self._spaces.get(key)
        if known is None:
            matcher = self.matcher
            try:
                known = matcher.match_path(path)
                local = local_workspace(path) if trusted and not known and (
                    matcher.segments or matcher.grams_ or matcher.prefixes) else None
                if local is not None:
                    main, remotes = git_identity.__wrapped__(local)
                    known = bool(main is not None and matcher.match_path(main)) or any(
                        matcher.match_remote(url) for url in remotes)
            except (OSError, ValueError, RuntimeError):
                known = True  # an unreadable workspace identity is never served
            _remember(self._spaces, key, known, WORKSPACES_CACHED)
        return known

    # -- turns and refs -------------------------------------------------------------------
    def turns_blocked(self, conv_id: str, start: int, end: int) -> bool:
        return _overlaps(start, end, self.index.ranges.get(conv_id, ()))

    def ref_blocked(self, board: sqlite3.Connection | None, raw: object, *,
                    repeats: bool = True) -> bool:
        """Malformed, suppressed (exact ref, digest or range), restricted evidence, or (unless
        ``repeats`` is false: a caller that applies :meth:`repeats` itself, later) a same-chat
        repeat of withdrawn text at current positions."""
        span = parse_ref(raw)
        if span is None:
            return True
        return (self.index.blocks_ref(span.format())
                or self.turns_blocked(span.conv_id, span.turn_start, span.turn_end)
                or self.conversation_blocked(board, span.conv_id)
                or (repeats and board is not None
                    and self.repeats(board, span.conv_id).blocks(span)))

    def repeats(self, board: sqlite3.Connection, conv_id: str,
                projection: sqlite3.Connection | None = None) -> Repeats:
        """Full-turn verbatim repeats of the conversation's withdrawn turns
        (:mod:`aitopsy.evidence.withdrawn_repeats`), proven with ``projection`` (default: the
        guard's own) and kept for this guard only. Nothing is read for a conversation
        without a withdrawal."""
        ranges = self.index.ranges.get(conv_id, ())
        cited = self.index.span_refs
        refs = cited_by(cited if isinstance(cited, frozenset) else frozenset(cited)).get(
            conv_id, ()) if cited else ()
        if not ranges and not refs:
            return EMPTY
        proj = projection if projection is not None else self.projection
        key = (conv_id, 0 if proj is None else id(proj))
        known = self._repeats.get(key)
        if known is None:
            known = prove(board, proj, conv_id, ranges, refs)
            _remember(self._repeats, key, known, CONVERSATIONS_CACHED)
        return known

    def passages(self, board: sqlite3.Connection, conv_id: str,
                 projection: sqlite3.Connection | None = None) -> Passages:
        """Where the live projection holds the passages the conversation's suppressed
        citations withdraw (:mod:`aitopsy.evidence.withdrawn_passages`), so a larger,
        overlapping or repeated read of a withdrawn excerpt is withheld with it.

        Read through ``projection`` (default: the guard's own) and kept for this guard only;
        nothing is read for a conversation without a suppressed citation. The cited text as
        the conversation's pins froze it counts too (a verbatim copy of an edited or moved
        cited message). A refused :meth:`repeats` proof, an unreadable projection or pin, or
        a projected row at a cited position that is not the board's event withholds every
        span of the conversation; without a projection every cited position is withheld
        whole.
        """
        held = self.repeats(board, conv_id, projection)
        if held.refused or not held.refs:
            return locate(held, None)
        proj = projection if projection is not None else self.projection
        key = (conv_id, 0 if proj is None else id(proj))
        known = self._passages.get(key)
        if known is None:
            if proj is None:
                known = locate(held, None)
            else:
                try:
                    texts = live_texts(board, proj, conv_id, held.refs)
                    known = REFUSED if texts is None else locate(held, texts)
                except sqlite3.Error:
                    known = REFUSED
            _remember(self._passages, key, known, CONVERSATIONS_CACHED)
        return known

    def refs_blocked(self, board: sqlite3.Connection | None, refs: list[str], *,
                     repeats: bool = True) -> bool:
        if refs and self.index.blocks_evidence(refs):
            return True
        return any(self.ref_blocked(board, r, repeats=repeats) for r in refs)

    def target_blocked(self, kind: str, target_id: str) -> bool:
        return self.index.blocks_target(kind, target_id)

    def refs_hidden(self, board: sqlite3.Connection | None, refs: list[str]) -> bool:
        """Some cited turn is reasoning, ``meta``, hidden, truncated or unknown.

        Text derived from such a turn (a briefing question or proposal title) is not
        offered to a reader. Missing board events count as unknown.
        """
        for raw in refs:
            span = parse_ref(raw)
            if span is None:
                return True
            for turn in range(span.turn_start, span.turn_end + 1):
                ev = board_turn(board, span.conv_id, turn)
                if ev is None or concealed_turn(ev["message_kind"], ev["meta_json"]):
                    return True
        return False


__all__ = [
    "CONVERSATIONS_CACHED",
    "CURRENT",
    "HISTORICAL",
    "HUMAN_AUTHORS",
    "UNREVIEWED",
    "VISIBLE_KINDS",
    "WORKSPACES_CACHED",
    "WORKSPACE_KEYS",
    "DecisionLedger",
    "EvidenceGuard",
    "board_turn",
    "bucket_lanes",
    "concealed_turn",
    "config_floors",
    "conversation_sources",
    "hidden_turn",
    "local_workspace",
    "metadata_workspaces",
    "names_restricted",
    "parse_ref",
    "personal_turn",
    "projected_turn_ok",
    "recorded_lane",
    "superseded_maps",
    "trusted_store",
]
