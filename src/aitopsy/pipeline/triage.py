"""Deterministic denominator seeding, unit views, and Stage-0 signal triage.

Triage only *orders* work: every frozen segment stays in ``segment_ledger`` and must
still reach a terminal state, so low-signal units are scheduled later, never dropped.
Signals (turn volume, human corrections, errors, commands, git/rule-file edits) also
serve as the positional prior for the lazy-tail detector.

Seeding applies the ``T0e`` restricted-workspace class before any unit can be packed:
a chat whose project key, recorded workspace (path tokens, linked-worktree main
checkout, or ``.git`` remote) names a restricted workspace, or whose path-bearing
``tool_call`` turns touch restricted paths at a share ``>= 0.5``, is excluded
(``EXCLUDED_USER``, reason ``T0e:restricted_<signal>``) -- it is never mapped, folded,
compiled or delivered (:mod:`aitopsy.policy.restricted`).

Seeding also accounts for material no worker could use: a segment with only tool
traffic is ``EXCLUDED_EMPTY`` with reason ``tool_only: ...``, one with only private
reasoning or hidden rows ``hidden_only: ...``, and one with nothing at all keeps
``no human/assistant content``. A kept fork's segments that lie wholly inside the
prefix it provably shares with another chat of this run are ``EXCLUDED_DUPLICATE_PREFIX``
(``lineage_of`` the owner) only while that owner's same segment is still eligible here,
so the shared turns are mapped once and the only eligible copy is never suppressed.

Signals, priorities and the lazy-tail prior are computed on the material a worker can
actually see (:func:`aitopsy.pipeline.map_view.visible_slices`), never on private
reasoning or text withheld from the view's reader. :func:`load_view` binds typed tool
status (``exit_code`` / ``is_error`` / ``truncated`` / ``hidden`` / bounded call ids) from
``events.meta_json`` only when the conversation still sits on the unit's pinned source
revision; otherwise the status stays unknown rather than borrowed from another version.

:func:`load_view` also re-reads the active evidence suppressions on every call
(:mod:`aitopsy.pipeline.withdrawal`): withdrawn turns and their verbatim echoes are dropped
before any text, kind or status is bound, the remaining turns keep their true indexes, and
a unit with nothing usable left raises :class:`~aitopsy.pipeline.withdrawal.WithdrawnUnit`.

Projected text is served only while the board records it. After the pinned-revision check,
:func:`load_view` binds every projected row of the unit's *conversation* to the board's
event at its position (:mod:`aitopsy.evidence.projection_identity`): the same event id, full
text digest, author and message kind, no row on one side only, and the project the board
records. Any disagreement -- text changed under a kept event, revision and position by an
inconsistent restore or an interrupted reclassification, a changed id, a missing or extra
row, a relabelled turn -- raises :class:`UnprovenUnit` for every unit of that conversation,
including where the disagreeing turn is a withdrawn one in another segment that echo
detection would read. Callers withhold such a unit alone (``EXCLUDED_PRIVATE_DEFERRED``,
:data:`MISMATCH_REASON`); its packed neighbours are still served. Board, withdrawals and
projection are each read through one snapshot. Nothing is repaired on read. A hand-built
board with no ``events`` table at all, or a conversation it records neither a snapshot nor
any event for, is judged as before (ingest always records a snapshot).
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.config import AitopsyConfig
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvalidTransitionError, PolicyBlockedError, UsageError
from aitopsy.evidence import projection_identity as identity
from aitopsy.evidence.compaction import status_fields
from aitopsy.evidence.normalize import NormalizedConversation
from aitopsy.pipeline import codex_binding, withdrawal
from aitopsy.pipeline.ingest import IngestResult
from aitopsy.policy.restricted import TOOL_PATH_SHARE, RestrictedMatcher, matcher_for
from aitopsy.policy.taint import lane_of
from aitopsy.utilization.features import classify_correction

Turn = tuple[int, str, str]  # (turn_index, author_kind, approved projected text)
HUMAN_AUTHORS = frozenset({"human_typed", "human_pasted"})
_EMPTY_AUTHORS = ("harness_injected", "system", "tool_call", "tool_result")
_TOOL_AUTHORS = ("tool_call", "tool_result")
_HIDDEN_KINDS = ("thinking", "meta")
READER_PRIVATE = PrivacyLane.PRIVATE.value
_LABEL_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_STATUS_LABEL_RE = re.compile(r"[a-z][a-z0-9_ -]{0,31}")
_META_TEXT_MAX = 200
MISMATCH_RULE = "projection_mismatch"
MISMATCH_REASON = f"airlock: {MISMATCH_RULE}"


class UnprovenUnit(PolicyBlockedError):
    """The board no longer records the projected text of this unit's conversation.

    Raised by :func:`load_view` after the pinned-revision check passed: some projected row of
    the conversation is not the board's event at its position (see the module doc). Unlike a
    drifted projection, which defers its whole pack, it is settled per unit: the unit is
    deferred visibly with :data:`MISMATCH_REASON` and its healthy neighbours are served. The
    message and details name no unit and no text; ``unit`` and ``tail`` (a lazy-tail view)
    stay on the instance for the caller that dispositions it.
    """

    def __init__(self, unit: str, *, disputed: int, tail: bool = False) -> None:
        super().__init__("unit evidence is not the board's recorded event",
                         details={"rule": MISMATCH_RULE, "disputed_turns": int(disputed)})
        self.unit = unit
        self.reason = MISMATCH_REASON
        self.tail = tail

ERROR_RE = re.compile(
    r"(Traceback \(most recent call last\)|\b\w+(?:Error|Exception)\b|\berror(?:\[|:)|\bFAILED\b"
    r"|exit (?:code|status) [1-9]|command not found|No such file or directory|panicked at|fatal:)"
)
CORRECTION_RE = re.compile(
    r"(?i)^\s*(?:no[,.!]|nope\b|wrong\b|that'?s (?:wrong|incorrect|not it)|undo\b|stop\b"
    r"|still (?:fails|failing|broken)|you (?:forgot|missed|broke))"
)
GIT_RULE_RE = re.compile(
    r"(\bgit (?:commit|push|rebase|revert|reset|merge|cherry-pick)\b|\b(?:AGENTS|CLAUDE|GEMINI"
    r"|SKILL)\.md\b|\.cursorrules\b|\bpre-commit\b|\bsettings\.json\b)"
)
COMMAND_RE = re.compile(
    r"(?m)(^\s*\$ |\b(?:uv|pip|npm|pnpm|yarn|cargo|go|make|docker|kubectl|pytest|ruff|git"
    r"|python3?)\s+[a-z][\w-]*)"
)
REASONING_RE = re.compile(
    r"(?i)\b(?:trade-?off|root cause|hypothesis|rejected|invariant|deadlock|"
    r"race condition|bottleneck|regression|constraint|instead of|threat model|architecture)\b"
)
TERM_RE = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_./-]{3,}|\b[A-Z][A-Z0-9]{1,5}\b|\b\d{3,5}\b)"
)
STOPWORDS = frozenset(
    re.findall(
        r"\S+",
        "this that with from have will would could should there their about which what when "
        "where your into just like then than them they were been being also only some more most "
        "such here make made does done doing thing things please thanks okay sure need want "
        "using used file files code line lines work works working because after before while "
        "other these those very well each every same over under again still onto upon yeah",
    )
)


@dataclass(frozen=True, slots=True)
class UnitView:
    """One leased coverage unit as the worker sees it (approved projected text only).

    ``reader_lane`` is the lane of the inference worker the view is rendered for. Only an
    explicitly private reader (``reader_lane = "private"``, or a ``PRIVATE`` unit, which no
    other reader can receive) is shown profile-like turns; ``None`` means an ordinary
    reader. ``memo`` caches the deterministic rendering of this immutable view.
    ``withheld`` lists the unit's turns dropped because evidence was withdrawn (never
    rendered, never sent; kept only so receipts can drop references to them).
    """

    conv_id: str
    segment_idx: int
    turn_start: int
    turn_end: int  # exclusive
    turns: tuple[Turn, ...]
    project_key: str | None = None
    lane: str = PrivacyLane.LOCAL_ONLY.value
    tail_only: bool = False
    turn_kinds: dict[int, str] = field(default_factory=dict)
    turn_meta: dict[int, dict[str, Any]] = field(default_factory=dict)
    reader_lane: str | None = None
    withheld: frozenset[int] = frozenset()
    memo: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def unit_id(self) -> str:
        return f"{self.conv_id}/{self.segment_idx}"

    @property
    def private_reader(self) -> bool:
        """The reader is explicitly trusted with private (profile) material."""
        if self.reader_lane is not None:
            return self.reader_lane == READER_PRIVATE
        return self.lane == READER_PRIVATE

    @property
    def text(self) -> str:
        return "\n".join(t[2] for t in self.turns)

    def texts_by_turn(self) -> dict[int, str]:
        return {t[0]: t[2] for t in self.turns}

    def human_turns(self) -> list[int]:
        return [t[0] for t in self.turns if t[1] in HUMAN_AUTHORS]

    def third_of(self, turn_index: int) -> int:
        """Positional third (0, 1, 2) of ``turn_index`` inside the unit."""
        span = max(1, self.turn_end - self.turn_start)
        return min(2, max(0, (turn_index - self.turn_start) * 3 // span))


def unit_turns(proj: sqlite3.Connection, conv_id: str, start: int, end: int) -> list[Turn]:
    """Projected ``(turn, author, text)`` rows of the half-open turn range ``[start, end)``."""
    rows = proj.execute(
        "SELECT turn_index, author_kind, text FROM projection_turns WHERE conv_id = ? "
        "AND turn_index >= ? AND turn_index < ? ORDER BY turn_index",
        (conv_id, start, end),
    ).fetchall()
    return [(int(r[0]), str(r[1]), str(r[2])) for r in rows]


def tail_start(turn_start: int, turn_end: int) -> int:
    """First turn of the final third (the re-queued lazy-tail slice)."""
    return turn_start + (2 * (turn_end - turn_start)) // 3


def reader_value(value: Any) -> str | None:
    """Exact reader lane (an unknown value is an *ordinary* reader, never private)."""
    if value is None:
        return None
    raw = value.value if isinstance(value, PrivacyLane) else str(value).strip().lower()
    known = {lane.value for lane in PrivacyLane}
    return raw if raw in known else PrivacyLane.LOCAL_ONLY.value


def safe_turn_meta(raw: Any) -> dict[str, Any]:
    """Allowlisted, typed tool metadata of one event (never raw adapter payloads).

    Keeps the G/H status convention (``exit_code`` int with ``0`` kept, ``is_error`` /
    ``truncated`` / ``hidden`` booleans, bounded ``tool_use_id`` / ``call_id`` /
    ``tool_call_id``), a bounded ``tool_status`` label, a bounded ``tool`` name, and the
    already-sanitized ``command`` / ``path`` (only ever shown inside non-quotable call
    stubs). Anything else, including ``0`` vs absent ambiguity, is dropped.
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = dict(status_fields(raw))
    label = raw.get("tool_status")
    if isinstance(label, str) and _STATUS_LABEL_RE.fullmatch(label.strip().lower()):
        out["tool_status"] = label.strip().lower()
    tool = raw.get("tool")
    if isinstance(tool, str) and _LABEL_RE.fullmatch(tool):
        out["tool"] = tool
    for key in ("command", "path"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = " ".join(value.split())[:_META_TEXT_MAX]
    return out


def _bound_meta(
    conn: sqlite3.Connection, conv_id: str, rows: Sequence[Any], *, bound: bool
) -> dict[int, dict[str, Any]]:
    """``turn -> safe meta`` for projection rows whose event row matches exactly."""
    if not bound or not rows:
        return {}
    by_event = {str(r[7]): int(r[0]) for r in rows if r[7]}
    out: dict[int, dict[str, Any]] = {}
    ids = list(by_event)
    for lo in range(0, len(ids), 400):
        chunk = ids[lo:lo + 400]
        marks = ",".join("?" * len(chunk))
        for event_id, ev_conv, turn, meta_json in conn.execute(
            f"SELECT event_id, conv_id, turn_index, meta_json FROM events "
            f"WHERE event_id IN ({marks})", chunk,
        ):
            idx = by_event.get(str(event_id))
            if idx is None or ev_conv != conv_id or int(turn) != idx:
                continue  # ambiguous or re-numbered: no status is better than a wrong one
            try:
                meta = safe_turn_meta(json.loads(meta_json or "{}"))
            except (TypeError, ValueError):
                continue
            if meta:
                out[idx] = meta
    return out


def load_view(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    conv_id: str,
    segment_idx: int,
    *,
    tail_only: bool = False,
    reader_lane: str | None = None,
) -> UnitView:
    """Load a unit's approved projected turns, pinned to its frozen revision/lane/project.

    Segments frozen with a ``source_rev`` are verified against the projection: a
    concurrent re-ingest that changed the revision or project raises
    :class:`PolicyBlockedError` (callers defer the unit visibly), and the view lane is
    the strictest of the pinned lane, the live conversation lane and every row lane,
    so stale text can never travel under a looser label. Typed tool status is bound only
    while the conversation's current snapshot is still the pinned revision (events and
    snapshot are replaced together); a legacy unit without a pin carries no status.
    ``reader_lane`` names the worker lane the view is rendered for (see :class:`UnitView`).

    Evidence withdrawn *now* is never part of a view: suppressed turns, turns cited by a
    suppressed decision or artifact and verbatim echoes of withdrawn words in the same
    conversation are dropped (other turns keep their indexes), and a unit left with
    nothing usable raises :class:`~aitopsy.pipeline.withdrawal.WithdrawnUnit` (a
    :class:`PolicyBlockedError`). The lane still joins every row, so withholding a turn
    can never loosen where the rest may travel.

    Projected rows are then bound to the board's events of the whole conversation, and a
    disagreement raises :class:`UnprovenUnit` (module doc). The board (segment, events,
    withdrawals) and the projection are each read through one snapshot, so the withdrawals
    and the events they are checked against come from one commit. Echo fingerprints are keyed
    by the exact withdrawn text (:func:`aitopsy.evidence.projection_identity.text_key`).
    """
    # SQLite's change counters stay the same when a transaction rolls back.
    # Only a read snapshot opened here can safely populate a reusable verdict.
    reusable = not conn.in_transaction and not proj.in_transaction
    if not conn.in_transaction:
        # Withdrawals carried onto proven copies are cached per connection only outside a
        # transaction: fill that cache before the snapshot instead of rebuilding it per unit.
        withdrawal.for_conversation(conn, conv_id)
    with identity.board_snapshot(conn), identity.board_snapshot(proj):
        return _load_view(conn, proj, run_id, conv_id, segment_idx, tail_only=tail_only,
                          reader_lane=reader_lane, reusable=reusable)


def _disputed(
    conn: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str, project: str | None,
    snapshot: Any,
) -> int:
    """Turns of the conversation at which its projection and the board disagree.

    Nothing is bound on a hand-built board: one without an events table, or a conversation
    the board records neither a snapshot nor any event for (every ingested conversation has
    a snapshot, so a real board never takes this exemption).
    """
    recorded = identity.recorded_events(conn, conv_id)
    if recorded is None or (not recorded and snapshot is None):
        return 0  # a hand-built board: nothing to bind to
    chat = proj.execute(
        "SELECT turn_index, event_id, text, author_kind, message_kind, project_id "
        "FROM projection_turns WHERE conv_id = ?", (conv_id,)).fetchall()
    disputed = set(identity.disputed_turns(
        recorded, {int(r[0]): (r[1], r[2], r[3], r[4]) for r in chat}))
    disputed |= {int(r[0]) for r in chat if (r[5] or None) != (project or None)}
    return len(disputed)


def _bind(
    conn: sqlite3.Connection, proj: sqlite3.Connection, conv_id: str, unit: str,
    project: str | None, snapshot: Any, *, tail: bool, reusable: bool,
) -> None:
    """Raise :class:`UnprovenUnit` unless the board records every projected row of the chat.

    The verdict is kept for the exact state both stores are read in
    (:func:`aitopsy.evidence.projection_identity.store_stamp`): the units of one long
    conversation are proven once per pass, and any write or commit proves them again.
    """
    if reusable:
        key = ("unproven", conv_id, project, snapshot, identity.store_stamp(conn),
               identity.store_stamp(proj))
        disputed = identity.remembered(
            key, lambda: _disputed(conn, proj, conv_id, project, snapshot))
    else:
        disputed = _disputed(conn, proj, conv_id, project, snapshot)
    if disputed:
        raise UnprovenUnit(unit, disputed=disputed, tail=tail)


def _echo_key(proj: sqlite3.Connection, w: withdrawal.ConvWithdrawal) -> str | None:
    """Fingerprint cache key of ``w``'s withdrawn turns: their exact current text."""
    spans = [s for s in w.spans() if s[0] >= 0] if not (w.empty or w.whole) else []
    if not spans:
        return None
    rows: dict[int, tuple[Any, Any, Any]] = {}
    for start, end in spans:
        for r in proj.execute(
            "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? "
            "AND turn_index BETWEEN ? AND ?", (w.conv_id, start, end),
        ):
            rows[int(r[0])] = (int(r[0]), r[1], r[2])
    return identity.text_key(rows.values())


def _withheld_segment(conn: sqlite3.Connection, run_id: str, conv_id: str,
                      segment_idx: int) -> bool:
    """Was this segment frozen for a chat the run deliberately did not read?"""
    try:
        row = conn.execute(
            "SELECT reason FROM segment_ledger WHERE run_id = ? AND conv_id = ? AND "
            "segment_idx = ?", (run_id, conv_id, segment_idx)).fetchone()
    except sqlite3.OperationalError:
        return False  # a hand-built board without the column never froze such a chat
    return row is not None and str(row[0] or "").startswith(f"{WITHHELD_REASON}:")


def _load_view(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    conv_id: str,
    segment_idx: int,
    *,
    tail_only: bool,
    reader_lane: str | None,
    reusable: bool,
) -> UnitView:
    row = conn.execute(
        "SELECT s.turn_start, s.turn_end, s.pinned_lane, s.pinned_project, s.source_rev, "
        "c.project_key, c.privacy_lane, c.snapshot_id FROM segment_ledger s "
        "JOIN conversations c ON c.conv_id = s.conv_id "
        "WHERE s.run_id = ? AND s.conv_id = ? AND s.segment_idx = ?",
        (run_id, conv_id, segment_idx),
    ).fetchone()
    if row is None:
        raise UsageError(f"unknown unit {conv_id}/{segment_idx} in run {run_id}")
    if _withheld_segment(conn, run_id, conv_id, segment_idx):
        # A chat this run deliberately did not read: its placeholder is no permission to
        # read whatever an earlier run recorded and projected for the conversation.
        raise PolicyBlockedError(
            f"unit {conv_id}/{segment_idx} was withheld from this run",
            details={"rule": "withheld_chat", "unit": f"{conv_id}/{segment_idx}"},
        )
    start, end = int(row[0]), int(row[1])
    if tail_only and end - start >= 3:
        start = tail_start(start, end)
    rows = proj.execute(
        "SELECT turn_index, author_kind, text, source_revision, project_id, privacy_lane, "
        "message_kind, event_id FROM projection_turns WHERE conv_id = ? AND turn_index >= ? "
        "AND turn_index < ? ORDER BY turn_index",
        (conv_id, start, end),
    ).fetchall()
    rev, pinned_project = row[4], row[3]
    if rev is not None:
        drift = [r for r in rows if r[3] != rev or (r[4] or None) != (pinned_project or None)]
        if drift:
            raise PolicyBlockedError(
                f"unit {conv_id}/{segment_idx} projection drifted from its frozen revision",
                details={"rule": "pinned_revision", "unit": f"{conv_id}/{segment_idx}",
                         "drifted_turns": len(drift)},
            )
    _bind(conn, proj, conv_id, f"{conv_id}/{segment_idx}", row[5], row[7], tail=tail_only,
          reusable=reusable)
    lanes = [lane_of(row[6]), *(lane_of(r[5]) for r in rows)]
    if row[2]:
        lanes.append(lane_of(row[2]))
    w = withdrawal.for_conversation(conn, conv_id)
    withheld = withdrawal.withheld_turns(
        conn, proj, conv_id,
        [(int(r[0]), str(r[1]), str(r[2]), str(r[6] or "text")) for r in rows],
        revision=_echo_key(proj, w), withdrawal=w,
    )
    if withheld.whole:
        raise withdrawal.WithdrawnUnit(f"{conv_id}/{segment_idx}", str(withheld.reason),
                                       tail=tail_only)
    if withheld.turns:
        rows = [r for r in rows if int(r[0]) not in withheld.turns]
    project = (pinned_project or None) if rev is not None else row[5]
    turns = tuple((int(r[0]), str(r[1]), str(r[2])) for r in rows)
    turn_kinds = {int(r[0]): str(r[6] or "text") for r in rows}
    lane = PrivacyLane.strictest(*lanes).value
    meta = _bound_meta(conn, conv_id, rows, bound=rev is not None and row[7] == rev)
    return UnitView(conv_id, segment_idx, start, end, turns, project, lane, tail_only,
                    turn_kinds, meta, reader_value(reader_lane), withheld.turns)


def turn_signals(author: str, text: str) -> Counter[str]:
    found: Counter[str] = Counter()
    if author != "assistant" and ERROR_RE.search(text):
        found["errors"] += 1
    if author in HUMAN_AUTHORS and (classify_correction(text) or CORRECTION_RE.search(text)):
        found["corrections"] += 1
    if GIT_RULE_RE.search(text):
        found["git_rule"] += 1
    found["commands"] += min(5, len(COMMAND_RE.findall(text)))
    return found


def view_signals(view: UnitView, *, third: int | None = None) -> Counter[str]:
    """Stage-0 signals over what the view's reader is shown (rendered rows only).

    Private reasoning, hidden rows and text withheld from the reader never count: a
    priority or a lazy-tail expectation must not rest on material no worker can quote.
    """
    from aitopsy.pipeline.map_view import (  # map_view imports triage
        failed_tool_turns,
        rendered_signal_texts,
    )

    authors = {idx: author for idx, author, _text in view.turns}
    failed = failed_tool_turns(view)
    total: Counter[str] = Counter()
    for idx, text in rendered_signal_texts(view).items():
        if third is not None and view.third_of(idx) != third:
            continue
        author = authors.get(idx, "system")
        found = turn_signals(author, text)
        if idx in failed and not found["errors"]:
            found["errors"] += 1  # a typed failure counts even without an error keyword
        total.update(found)
        if author in HUMAN_AUTHORS and len(text.split()) >= 12:
            total["human_prose"] += 1
    return total


def score_view(view: UnitView) -> float:
    """Stage-0 priority of a unit from the material its reader is shown."""
    from aitopsy.pipeline.map_view import rendered_signal_texts  # map_view imports triage

    sig = view_signals(view)
    return round(
        1.0
        + 0.02 * len(rendered_signal_texts(view))
        + 3.0 * sig["corrections"]
        + 2.0 * sig["errors"]
        + 2.0 * sig["git_rule"]
        + 1.2 * min(sig["human_prose"], 4)
        + 0.5 * min(sig["commands"], 10),
        4,
    )


def tail_has_signal(view: UnitView) -> bool:
    """True when the visible final third carries error/correction signal (lazy-tail prior)."""
    sig = view_signals(view, third=2)
    return bool(sig["errors"] or sig["corrections"])


def _terms(text: str) -> list[str]:
    out = []
    for raw in TERM_RE.findall(text):
        term = raw.strip("./-").lower()
        if not term or term in STOPWORDS:
            continue
        if len(term) >= 4 or raw.isupper() or term.isdigit():
            out.append(term)
    return out


def top_terms(view: UnitView, k: int = 20) -> list[str]:
    """Top-``k`` TF-IDF terms of the quotable text a worker is shown (turns are documents)."""
    from aitopsy.pipeline.map_view import visible_slices  # map_view imports triage

    docs = [_terms("\n".join(part.text for part in parts))
            for parts in visible_slices(view).values()]
    tf: Counter[str] = Counter(term for doc in docs for term in doc)
    df: Counter[str] = Counter(term for doc in docs for term in set(doc))
    n = max(1, len(docs))
    scored = {t: tf[t] * (math.log((1 + n) / (1 + df[t])) + 1.0) for t in tf}
    return [t for t, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def score_pending(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str
) -> dict[tuple[str, int], float]:
    rows = conn.execute(
        "SELECT conv_id, segment_idx FROM segment_ledger WHERE run_id = ? "
        "AND state IN ('PENDING', 'RETRY_PENDING') AND pack_id IS NULL "
        "ORDER BY conv_id, segment_idx",
        (run_id,),
    ).fetchall()
    out: dict[tuple[str, int], float] = {}
    for r in rows:
        try:
            out[(r[0], int(r[1]))] = score_view(load_view(conn, proj, run_id, r[0], int(r[1])))
        except (withdrawal.WithdrawnUnit, UnprovenUnit):
            continue  # nothing a worker may see: never ranked
    return out


# -- denominator seeding ----------------------------------------------------------
def _is_path_pattern(pattern: str) -> bool:
    return any(ch in pattern for ch in "/\\") or pattern.startswith("~")


def _chat_excluded_by_user(conv: NormalizedConversation, patterns: Sequence[str]) -> bool:
    keys = (conv.conv_id, conv.label.project_id or "", *conv.source_conv_ids)
    return any(fnmatch.fnmatchcase(k, p) for p in patterns for k in keys)


EMPTY_REASON = "no human/assistant content"
TOOL_ONLY_REASON = "tool_only: no human/assistant content"
HIDDEN_ONLY_REASON = "hidden_only: only private reasoning or hidden rows"


def segment_content_reason(
    conn: sqlite3.Connection, conv_id: str, start: int, end: int
) -> str | None:
    """``None`` when a worker could see human/assistant text, else why not (stable code).

    A segment of only tool traffic (``tool_only``) and one whose only prose is private
    reasoning or hidden rows (``hidden_only``) are told apart from a truly empty one, yet
    all three stay excluded: none can yield a quotable human or assistant statement.
    """
    rows = conn.execute(
        "SELECT author_kind, message_kind FROM events WHERE conv_id = ? AND turn_index >= ? "
        "AND turn_index < ? AND char_len > 0",
        (conv_id, start, end),
    ).fetchall()
    prose = [r for r in rows if r[0] not in _EMPTY_AUTHORS]
    if any(str(r[1] or "text") not in _HIDDEN_KINDS for r in prose):
        return None
    if prose:
        return HIDDEN_ONLY_REASON
    if any(r[0] in _TOOL_AUTHORS for r in rows):
        return TOOL_ONLY_REASON
    return EMPTY_REASON


def _empty_segment(conn: sqlite3.Connection, conv_id: str, start: int, end: int) -> bool:
    return segment_content_reason(conn, conv_id, start, end) is not None


def _pin_segments(conn: sqlite3.Connection, run_id: str, result: IngestResult) -> None:
    """Pin size, lane, project and source revision on every frozen segment."""
    with immediate(conn):
        for conv in result.conversations:
            conn.execute(
                "UPDATE segment_ledger SET char_count = (SELECT COALESCE(SUM(e.char_len), 0) "
                "FROM events e WHERE e.conv_id = segment_ledger.conv_id "
                "AND e.turn_index >= segment_ledger.turn_start "
                "AND e.turn_index < segment_ledger.turn_end), pinned_lane = ?, "
                "pinned_project = ?, source_rev = (SELECT snapshot_id FROM conversations v "
                "WHERE v.conv_id = segment_ledger.conv_id) WHERE run_id = ? AND conv_id = ?",
                (conv.label.lane.value, conv.label.project_id, run_id, conv.conv_id),
            )


def restricted_reason(
    conn: sqlite3.Connection, conv: NormalizedConversation, matcher: RestrictedMatcher
) -> str | None:
    """``T0e`` signal (``project_key``/``workspace_*``/``tool_paths``) or ``None``."""
    project = conv.label.project_id
    if project and matcher.match_key(project):
        return "project_key"
    row = conn.execute(
        "SELECT json_extract(metadata_json, '$.workspace_dir') FROM conversations "
        "WHERE conv_id = ?", (conv.conv_id,),
    ).fetchone()
    workspace = row[0] if row and isinstance(row[0], str) else None
    if workspace:
        reason = matcher.workspace_reason(workspace)
        if reason is not None:
            return f"workspace_{reason}"
    calls = [e.text for e in conv.events if e.author is AuthorKind.TOOL_CALL]
    if calls and matcher.tool_path_share(calls) >= TOOL_PATH_SHARE:
        return "tool_paths"
    return None


def private_extraction_allowed(config: AitopsyConfig) -> bool:
    """May ``PRIVATE`` chats be offered to this run's inference path for extraction?

    Only two explicit configurations qualify: a declared ``privacy.private_backend``
    (unchanged behavior; the egress airlock still decides per pack), or a pull-queue
    worker the operator explicitly trusts with private text (``inference.mode =
    work_pull`` with ``inference.worker_lane = private``). A loopback endpoint or a local
    command is never assumed private: either may forward text to a remote model. This
    grants *extraction* only -- delivery of the resulting ``PRIVATE`` artifacts still
    needs ``private_backend`` or an explicitly opted-in local private destination.
    """
    if config.privacy.private_backend:
        return True
    inference = config.inference
    # Exact literal match: a typo or an unknown value never widens extraction.
    return inference.mode == "work_pull" and inference.worker_lane == PrivacyLane.PRIVATE.value


def _link_duplicate(
    conn: sqlite3.Connection, run_id: str, conv_id: str, links: dict[str, str]
) -> bool:
    """Collapse an adapter ``links()`` wrapper onto its canonical chat (cycles are skipped)."""
    try:
        ledger.exclude_chat(conn, run_id, conv_id, LedgerState.EXCLUDED_DUPLICATE_LINEAGE,
                            lineage_of=links[conv_id], reason="adapter link: wrapper")
    except (InvalidTransitionError, UsageError):
        return False
    return True


WITHHELD_REASON = "withheld"


def _seed_withheld(conn: sqlite3.Connection, run_id: str, conv_id: str, why: str) -> LedgerState:
    """Account for a chat ingest deliberately did not read (it holds no evidence).

    No turn sequence of it was compared with another conversation, so it is no duplicate
    of anything: it is excluded by policy, with one accounting segment, the reason
    ``withheld:<reason>`` (:data:`aitopsy.pipeline.codex_binding.REASONS`) and no lineage
    pointer.
    """
    if why not in codex_binding.REASONS:
        raise UsageError(f"unknown withholding reason for {conv_id}")
    ledger.exclude_chat(conn, run_id, conv_id, LedgerState.EXCLUDED_USER,
                        reason=f"{WITHHELD_REASON}:{why}")
    return LedgerState.EXCLUDED_USER


def freeze_and_seed(
    conn: sqlite3.Connection,
    run_id: str,
    result: IngestResult,
    config: AitopsyConfig,
    *,
    exclusions: Sequence[str] = (),
) -> dict[str, int]:
    """Freeze the denominator and seed every deterministic terminal disposition.

    Chat-level ``exclusions`` (patterns without a path separator) match the canonical
    conversation id, its project key, or any source conversation id.
    """
    chats: dict[str, int] = {c.conv_id: len(c.events) for c in result.conversations}
    chats.update({cid: 0 for cid in result.empty})
    chats.update({cid: 1 for cid, _ in result.unparseable})
    withheld = list(getattr(result, "withheld", ()) or ())
    chats.update({cid: 1 for cid, _reason in withheld})  # one accounting segment each
    seeded: Counter[str] = Counter()
    with immediate(conn):
        ledger.freeze_run(conn, run_id, sorted(chats.items()))
        # One transaction with the freeze: a chat that was deliberately not read is never
        # frozen without its disposition (it would be pending work with a view), and a
        # Codex receipt is never written for a run that did not freeze.
        for cid, why in withheld:
            seeded[_seed_withheld(conn, run_id, cid, why).value] += 1
            seeded["withheld"] += 1
        codex_binding.record_receipts(conn, run_id,
                                      getattr(result, "codex_settlements", ()) or (),
                                      getattr(result, "codex_prompts", ()) or ())
    _pin_segments(conn, run_id, result)
    for cid, reason in result.unparseable:
        ledger.transition_segment(conn, run_id, cid, 0, LedgerState.UNPARSEABLE, reason=reason)
        seeded[LedgerState.UNPARSEABLE.value] += 1
    seeded[LedgerState.EXCLUDED_EMPTY.value] += len(result.empty)
    patterns = [p for p in exclusions if not _is_path_pattern(p)]
    matcher = matcher_for(config)
    links: dict[str, str] = dict(getattr(result, "link_duplicates", {}) or {})
    eligible: list[NormalizedConversation] = []
    for conv in sorted(result.conversations, key=lambda c: c.conv_id):
        dup = conv.duplicate
        target: LedgerState | None = None
        if dup is not None and dup.state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE and (
            dup.lineage_of in chats
        ):
            target = dup.state
            ledger.exclude_chat(
                conn, run_id, conv.conv_id, target, lineage_of=dup.lineage_of, reason=dup.reason
            )
        elif dup is not None:  # prefix dup, or a delta wrapper of an earlier run's root
            historical = dup.state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE
            target = LedgerState.EXCLUDED_DUPLICATE_PREFIX if historical else dup.state
            for seg in conv.segments:
                ledger.transition_segment(
                    conn, run_id, conv.conv_id, seg.segment_idx, target, lineage_of=dup.lineage_of,
                    reason=f"historical root: {dup.reason}" if historical else dup.reason,
                )
        elif conv.conv_id in links and _link_duplicate(conn, run_id, conv.conv_id, links):
            target = LedgerState.EXCLUDED_DUPLICATE_LINEAGE
        elif patterns and _chat_excluded_by_user(conv, patterns):
            target = LedgerState.EXCLUDED_USER
            ledger.exclude_chat(conn, run_id, conv.conv_id, target, reason="user exclusion")
        elif (restricted := restricted_reason(conn, conv, matcher)) is not None:
            target = LedgerState.EXCLUDED_USER
            ledger.exclude_chat(conn, run_id, conv.conv_id, target,
                                reason=f"T0e:restricted_{restricted}")
            seeded["T0e:restricted"] += 1
        elif conv.label.lane is PrivacyLane.PRIVATE and not private_extraction_allowed(config):
            target = LedgerState.EXCLUDED_PRIVATE_DEFERRED
            ledger.exclude_chat(
                conn, run_id, conv.conv_id, target,
                reason="private lane, no private backend or explicitly private pull worker",
            )
        if target is not None:
            seeded[target.value] += len(conv.segments)
            continue
        eligible.append(conv)
    for conv in eligible:
        for seg in conv.segments:
            reason = segment_content_reason(conn, conv.conv_id, seg.turn_start, seg.turn_end)
            if reason is not None:
                ledger.transition_segment(
                    conn, run_id, conv.conv_id, seg.segment_idx, LedgerState.EXCLUDED_EMPTY,
                    reason=reason,
                )
                seeded[LedgerState.EXCLUDED_EMPTY.value] += 1
                if reason != EMPTY_REASON:
                    seeded[reason.split(":", 1)[0]] += 1
    forks = _seed_fork_prefixes(conn, run_id, eligible)
    if forks:
        seeded[LedgerState.EXCLUDED_DUPLICATE_PREFIX.value] += forks
        seeded["fork_prefix"] += forks
    return dict(seeded)


FORK_PREFIX_REASON = "fork_prefix: turns shared with lineage_of are mapped once there"


def _seed_fork_prefixes(
    conn: sqlite3.Connection, run_id: str, eligible: Sequence[NormalizedConversation]
) -> int:
    """Exclude fork segments wholly inside a prefix that an eligible owner maps here.

    Only a proven prefix overlap (``conv.lineage``, same compartment, lane and trust class)
    qualifies, and only for a segment whose exact turn range the owner (or, along a fork
    chain, the owner's own owner) still maps in this run as ``PENDING``. Divergent and
    straddling segments, owners excluded by policy, and owners outside this run keep the
    fork's own copy, so no eligible text is ever left unmapped.
    """
    by_id = {c.conv_id: c for c in eligible}
    ranges = {c.conv_id: {(s.turn_start, s.turn_end): s.segment_idx for s in c.segments}
              for c in eligible}
    states = {(str(r[0]), int(r[1])): str(r[2]) for r in conn.execute(
        "SELECT conv_id, segment_idx, state FROM segment_ledger WHERE run_id = ?", (run_id,))}

    def shares(conv: NormalizedConversation, rng: tuple[int, int]) -> str | None:
        overlap = getattr(conv, "lineage", None)
        owner = by_id.get(overlap.of) if overlap is not None else None
        if (owner is None or owner.conv_id == conv.conv_id or rng[1] > overlap.shared_turns
                or owner.label.lane is not conv.label.lane
                or (owner.label.project_id or None) != (conv.label.project_id or None)):
            return None
        return owner.conv_id

    def mapper_of(conv_id: str, rng: tuple[int, int], seen: frozenset[str]) -> str | None:
        idx = ranges.get(conv_id, {}).get(rng)
        if conv_id in seen or idx is None:
            return None
        parent = shares(by_id[conv_id], rng)
        if parent is not None:
            root = mapper_of(parent, rng, seen | {conv_id})
            if root is not None:
                return root
        return conv_id if states.get((conv_id, idx)) == LedgerState.PENDING.value else None

    excluded = 0
    for conv in sorted(eligible, key=lambda c: c.conv_id):
        for seg in conv.segments:
            rng = (seg.turn_start, seg.turn_end)
            parent = shares(conv, rng)
            if parent is None or states.get((conv.conv_id, seg.segment_idx)) != "PENDING":
                continue
            root = mapper_of(parent, rng, frozenset({conv.conv_id}))
            if root is None:
                continue
            ledger.transition_segment(
                conn, run_id, conv.conv_id, seg.segment_idx,
                LedgerState.EXCLUDED_DUPLICATE_PREFIX, lineage_of=root, reason=FORK_PREFIX_REASON,
            )
            states[(conv.conv_id, seg.segment_idx)] = LedgerState.EXCLUDED_DUPLICATE_PREFIX.value
            excluded += 1
    return excluded


__all__ = [
    "EMPTY_REASON",
    "FORK_PREFIX_REASON",
    "HIDDEN_ONLY_REASON",
    "HUMAN_AUTHORS",
    "MISMATCH_REASON",
    "MISMATCH_RULE",
    "READER_PRIVATE",
    "STOPWORDS",
    "TOOL_ONLY_REASON",
    "Turn",
    "UnitView",
    "UnprovenUnit",
    "freeze_and_seed",
    "load_view",
    "private_extraction_allowed",
    "reader_value",
    "restricted_reason",
    "safe_turn_meta",
    "score_pending",
    "score_view",
    "segment_content_reason",
    "tail_has_signal",
    "tail_start",
    "top_terms",
    "turn_signals",
    "unit_turns",
    "view_signals",
]
