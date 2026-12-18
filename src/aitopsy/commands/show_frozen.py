"""``aitopsy show SPAN --run RUN --project KEY [--lane LANE]``: reopen a frozen citation.

A citation issued by a run keeps verifying after its source changes (``search`` serves it
from the run's pinned evidence), so the operator needs the same proof: this reader opens a
``SpanRef`` exactly as ``RUN`` froze it, strictly read-only (board and projection are opened
``mode=ro``; nothing is created, migrated, pinned or written). Everything is bound:

* **run and version** -- ``RUN`` must exist and its frozen denominator must hold the span's
  conversation; the run's pin (:mod:`aitopsy.evidence.projection_history`) is re-hashed and
  its board binding checked. A run without a pin opens the span only while the live
  projection and the board still sit on the exact revision the run froze; otherwise
  ``historical_evidence_unavailable`` (exit 4). There is no fallback to a later version or
  to current text: another run, a moved or edited source, or a wrong digest is refused;
* **project** -- ``--project`` is required and must equal the project the pin records; a
  span whose live rows belong to another compartment is refused (exit 6);
* **lane** -- the effective lane is the strictest of the pinned lane, the current live
  lane, the current decision floors and the personal-statement rule, so a source that is
  more private today stays private for its history; the reader lane defaults to
  ``private`` (a local terminal), ``--lane`` narrows it;
* **visibility** -- judged on the pinned turns (author, kind, typed status) and, where the
  current board still holds the same event, on its record too: reasoning, ``meta``,
  hidden, truncated or unknown content and tool calls (commands) are never shown; the one
  operator exception of ``aitopsy show`` stays: a single visible ``tool_result`` turn whose
  status is known to be neither hidden nor truncated;
* **withdrawal** -- current suppressions (exact ref, digest, overlapping range or
  whole conversation) and workspace restrictions apply to history. The reader
  also checks for full-turn repeats in both the current and the pinned version, and
  for a span that contains or overlaps the passage a suppressed decision or artifact
  cites, in the version it opens (:mod:`aitopsy.evidence.withdrawn_passages`); a
  separate excerpt of the same message still opens.

Canonical citations (``canonical:<doc>@<blob>``) already pin a committed blob and take no
``--run``. The MCP server has no such reader: frozen text, commands and raw tool output are
for the operator's terminal only.

**Many citations** (:func:`frozen_reader`, for a local caller such as a review page): each
call is the whole proof above -- :func:`show_run` is one call of it -- with its own run,
project, lane, pin, turns, events, live lanes, restricted terms and workspace identities.
Between calls a reader keeps only its two read-only connections (no transaction or half-read
statement stays open), the verified pin versions of its projection connection, the
withdrawal index of the board state it read and the decision ledgers of a few projects:
references, ranges and lanes, never text. Before and after every proof both connections
must still read the files at their paths (:func:`aitopsy.board.readonly.is_current`) at
the same ``PRAGMA data_version``. Any change -- a new withdrawal, a relabel, a removed pin,
an edited turn, a replaced file or a change to a sealed copy -- discards saved checks
and proves the citation again. A changed bucket floor reloads the ledgers. A live
SQLite connection continues to read the WAL if the directory becomes read-only.
Evidence that keeps
changing during :data:`ATTEMPTS` proofs is refused as busy (exit 5).
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.board.readonly import is_current
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, BoardBusyError, PolicyBlockedError, UsageError
from aitopsy.evidence.projection import ResolvedSpan, resolve_span_ref
from aitopsy.evidence.projection_history import (
    HistoricalEvidenceUnavailable,
    clear_memo,
    historical_status,
    pin_row,
    pinned_turn_range,
    resolve_run_span,
)

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext
    from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard

USAGE = "aitopsy show SPAN_REF --run RUN_ID --project KEY [--lane {cloud,local_only,private}]"
ATTEMPTS = 3  # proofs of one citation whose evidence keeps changing, then refused as busy
LEDGERS = 8  # projects whose decision ledger one reader keeps for the current board state
_OPERATOR_KINDS = frozenset({"error", "tool_io"})
_FLAGS = ("hidden", "truncated", "is_meta")

OpenRef = Callable[[argparse.Namespace], dict[str, Any]]


def _refuse(rule: str, message: str, **details: Any) -> PolicyBlockedError:
    return PolicyBlockedError(message, details={"rule": rule, **details})


@dataclass(frozen=True, slots=True)
class _Request:
    """One validated citation to reopen, with its own run, project and reader lane."""

    ref: SpanRef
    run_id: str
    project: str
    reader: PrivacyLane
    explicit_lane: bool


def _request(args: argparse.Namespace) -> _Request:
    """The arguments of ``show --run``, refused in the order the command always used."""
    citation = str(args.span_ref).strip()
    run_id = str(args.run_id or "").strip()
    if citation.startswith("canonical:"):
        raise UsageError("a canonical citation already pins a committed blob; open it "
                         "without --run", details={"usage": USAGE})
    project = getattr(args, "project", None)
    if not project:
        raise UsageError("`aitopsy show --run` needs --project KEY: a frozen version opens "
                         "only in its exact project", details={"usage": USAGE})
    if not run_id:
        raise UsageError("--run needs a run id", details={"usage": USAGE})
    try:
        ref = SpanRef.parse(citation)
    except Exception as exc:
        raise UsageError(f"malformed span ref {citation!r}", details={"usage": USAGE}) from exc
    raw_lane = getattr(args, "lane", None)
    reader = PrivacyLane(raw_lane) if raw_lane else PrivacyLane.PRIVATE
    return _Request(ref, run_id, str(project), reader, bool(raw_lane))


def show_run(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Open ``args.span_ref`` as run ``args.run_id`` froze it (see the module docstring)."""
    with frozen_reader(ctx) as open_ref:
        return open_ref(args)


@contextmanager
def frozen_reader(ctx: CommandContext) -> Iterator[OpenRef]:
    """``with frozen_reader(ctx) as open_ref: open_ref(args)`` -- many ``show --run`` proofs.

    ``args`` carries ``span_ref``, ``run_id``, ``project`` and ``lane`` as for
    :func:`show_run`; each call returns exactly what ``show_run(args, ctx)`` returns and
    raises what it raises, for any sequence of projects, runs and lanes (see the module
    docstring for what is kept between calls). The files are opened by the first call and
    reopened after a change; a missing or unreadable file fails that call as ``show_run``
    does and leaves nothing open. After the block every call is refused.
    """
    reader = _FrozenReader(ctx)
    try:
        yield reader.open
    finally:
        reader.close()


class _FrozenReader:
    """What one :func:`frozen_reader` keeps between calls, and the checks guarding it."""

    def __init__(self, ctx: CommandContext) -> None:
        self.ctx = ctx
        self.closed = False
        self.board: sqlite3.Connection | None = None
        self.proj: sqlite3.Connection | None = None
        self.files: tuple[Path, Path] | None = None  # the paths both connections read
        self.stamp: tuple[int, int] | None = None  # data versions the kept state was read at
        self.index: SuppressionIndex | None = None
        self.ledgers: OrderedDict[str, DecisionLedger] = OrderedDict()
        self.floors: Any = None  # the configured bucket floors the ledgers were read with

    def open(self, args: argparse.Namespace) -> dict[str, Any]:
        if self.closed:
            raise UsageError("this frozen citation reader is closed; reopen citations inside "
                             "`with frozen_reader(ctx)`", details={"rule": "reader.closed"})
        request = _request(args)
        try:
            return self._open(request)
        except AitopsyError:
            raise
        except BaseException:
            self._drop()  # a damaged file or an interruption: nothing read stays trusted
            raise

    def close(self) -> None:
        self.closed = True
        self._drop()

    def _open(self, request: _Request) -> dict[str, Any]:
        """Prove ``request`` on one unchanged state of both files (or refuse as busy)."""
        for _attempt in range(ATTEMPTS):
            before = self._prepare()
            shown: dict[str, Any] = {}
            refusal: AitopsyError | None = None
            try:
                shown = self._prove(request)
            except AitopsyError as exc:
                refusal = _detached(exc)
            if self._state() == before:  # nothing changed while it was proven
                if refusal is None:
                    return shown
                try:
                    raise refusal
                finally:
                    refusal = None  # no reference cycle through this frame
            self._forget()  # a refusal or an answer read across a change is never given
        raise BoardBusyError(
            f"the evidence of span {request.ref.format()} kept changing while it was checked; "
            "retry", details={"rule": "evidence.changed", "span_ref": request.ref.format()})

    def _prepare(self) -> tuple[int, int]:
        """Current connections and kept state, or the refusal ``show_run`` gives."""
        from aitopsy.mcp.guard import config_floors

        board_path = self.ctx.paths.board_path
        proj_path = self.ctx.paths.state_dir / "projection.sqlite"
        if not board_path.is_file() or not proj_path.is_file():
            self._drop()
            raise UsageError("no evidence exists yet; run `aitopsy plan-run` and `aitopsy run` "
                             "first")
        stamp = self._state() if self.files == (board_path, proj_path) else None
        if stamp is None:  # first use, or a replaced, removed, sealed or unsealed file
            self._drop()
            self._connect(board_path, proj_path)
            stamp = self._state()
            if stamp is None:
                self._drop()
                raise BoardBusyError("the evidence files changed while they were opened; "
                                     "retry", details={"rule": "evidence.changed"})
        if stamp != self.stamp:  # another connection committed: nothing kept counts
            self._forget()
            self.stamp = stamp
        floors = config_floors(self.ctx.config)
        if floors != self.floors:  # the configured floors behind every ledger changed
            self.ledgers.clear()
            self.floors = floors
        return stamp

    def _state(self) -> tuple[int, int] | None:
        """Both data versions while both connections still read the files at their paths."""
        board, proj = self.board, self.proj
        if board is None or proj is None or not (is_current(board) and is_current(proj)):
            return None
        return _data_version(board), _data_version(proj)

    def _connect(self, board_path: Path, proj_path: Path) -> None:
        """Open both files read-only, or neither."""
        board = connect(board_path, readonly=True)
        try:
            if not proj_path.is_file():  # removed since the check above
                raise UsageError("no evidence projection exists")
            proj = connect(proj_path, readonly=True)
        except BaseException:
            board.close()
            raise
        self.board, self.proj, self.files = board, proj, (board_path, proj_path)

    def _drop(self) -> None:
        """Close both connections and forget everything kept with them."""
        board, proj = self.board, self.proj
        self.board = self.proj = None
        self.files = None
        self._forget()
        try:
            if proj is not None:
                clear_memo(proj)
                proj.close()
        finally:
            if board is not None:
                board.close()

    def _forget(self) -> None:
        self.stamp = None
        self.index = None
        self.ledgers.clear()

    def _guard(self, project: str) -> EvidenceGuard:
        """A fresh guard for one call: the index of the current board, today's matcher."""
        from aitopsy.mcp.guard import EvidenceGuard
        from aitopsy.policy.restricted import matcher_for

        if self.index is None:
            self.index = SuppressionIndex.load(self.board)
        return EvidenceGuard(project, self.index, matcher_for(self.ctx.config))

    def _ledger(self, project: str) -> DecisionLedger:
        """The project's decision ledger of the current board (the newest few are kept)."""
        from aitopsy.mcp.guard import DecisionLedger

        ledger = self.ledgers.pop(project, None)
        if ledger is None:
            ledger = DecisionLedger.load(self.board, project, self.ctx.config)
        self.ledgers[project] = ledger
        while len(self.ledgers) > LEDGERS:
            self.ledgers.popitem(last=False)
        return ledger

    def _prove(self, request: _Request) -> dict[str, Any]:
        """The whole ``show --run`` proof of one citation on the current connections."""
        board, proj = self.board, self.proj
        assert board is not None and proj is not None  # _prepare opened both or raised
        ref, project, reader = request.ref, request.project, request.reader
        resolved, turns, evidence, revision = _frozen(board, proj, request, self._guard)
        lane, personal = _effective(self._ledger(project), project, resolved, turns)
        if lane.rank > reader.rank:
            raise _refuse(
                "lane.personal" if personal else "lane.effective",
                f"span {ref.format()} "
                f"{'is a personal statement' if personal else f'backs {lane.value} evidence'}; "
                f"the reader lane is {reader.value}", lane=lane.value, reader_lane=reader.value)
        return {
            "span_ref": ref.format(), "text": resolved.text, "project_id": project,
            "project_source": "explicit", "privacy_lane": lane.value,
            "reader_lane": reader.value,
            "lane_source": "explicit" if request.explicit_lane else "default",
            "author_kinds": [k.value for k in resolved.author_kinds], "verified": True,
            "run_id": request.run_id, "evidence": evidence, "source_revision": revision,
        }


def _data_version(conn: sqlite3.Connection) -> int:
    """Moves whenever another connection commits to the file (a read-only one never does)."""
    return int(conn.execute("PRAGMA data_version").fetchone()[0])


def _detached(exc: AitopsyError) -> AitopsyError:
    """``exc`` without the frames of the proof that raised it.

    A frame may still hold a half-read cursor, which keeps its reused connection inside one
    read snapshot: the data version would stop moving and later proofs would read the past.
    """
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if item is not None and id(item) not in seen:
            seen.add(id(item))
            item.__traceback__ = None
            pending += [item.__cause__, item.__context__]
    return exc


def _frozen(
    board: sqlite3.Connection, proj: sqlite3.Connection, request: _Request,
    guard_for: Callable[[str], EvidenceGuard],
) -> tuple[ResolvedSpan, list[Mapping[str, Any]], str, str]:
    """Resolve and vet the span inside the run's frozen version (fail closed throughout)."""
    run_id, ref, project, reader = request.run_id, request.ref, request.project, request.reader
    if board.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        raise UsageError(f"unknown run {run_id!r}", details={"rule": "unknown_run"})
    if board.execute("SELECT 1 FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
                     (run_id, ref.conv_id)).fetchone() is None:
        raise _refuse("evidence.unlinked", f"run {run_id} did not freeze the conversation of "
                      f"span {ref.format()}", span_ref=ref.format(), run_id=run_id)
    guard = guard_for(project)  # same-chat repeats: by digest, in _not_suppressed_elsewhere
    if guard.project_blocked() or guard.refs_blocked(board, [ref.format()], repeats=False):
        raise _refuse("evidence.withdrawn", f"span {ref.format()} is withdrawn: its evidence "
                      "is suppressed or restricted", span_ref=ref.format())
    try:
        pin = pin_row(board, run_id, ref.conv_id)
    except sqlite3.OperationalError:  # a board from before frozen pins: none can exist
        pin = None
    if pin is None:
        resolved, revision = _unpinned(board, proj, run_id, ref, project, reader)
        turns = [{"author_kind": a.value, "message_kind": k, "turn_index": i, "event_id": None,
                  "text": None}
                 for i, a, k in zip(range(ref.turn_start, ref.turn_end + 1),
                                    resolved.author_kinds, resolved.message_kinds, strict=True)]
        _visible(board, ref, turns, status=None, live_revision=True)
        _not_suppressed_elsewhere(board, guard, ref, _live_hashes(board, ref), proj)
        return resolved, turns, "frozen_live", revision
    if (pin["project_key"] or None) != project:
        raise _refuse("projection.compartment_conflict",
                      f"span {ref.format()} was frozen in another project compartment",
                      span_ref=ref.format(), requested=project)
    resolved = resolve_run_span(board, proj, run_id, ref, project_key=project, lane=reader)
    turns = pinned_turn_range(proj, str(pin["pin_hash"]), ref.turn_start, ref.turn_end,
                              binding=(pin, ref.conv_id))
    status = historical_status(board, proj, run_id, ref.conv_id, suppressed=guard.index) or {}
    live = board.execute("SELECT snapshot_id FROM conversations WHERE conv_id = ?",
                         (ref.conv_id,)).fetchone()
    same = live is not None and str(live[0]) == str(pin["source_revision"])
    _visible(board, ref, turns, status=status, live_revision=same)

    _not_suppressed_elsewhere(board, guard, ref,
                              [str(t.get("text_hash") or "") for t in turns], proj, pin,
                              [str(t.get("text") or "") for t in turns])
    return resolved, turns, "pinned", str(pin["source_revision"])


def _unpinned(board: sqlite3.Connection, proj: sqlite3.Connection, run_id: str,
              ref: SpanRef, project: str, reader: PrivacyLane) -> tuple[ResolvedSpan, str]:
    """A pre-pin run: only the exact revision it froze, still live on board and projection."""
    revs = board.execute(
        "SELECT MIN(source_rev), MAX(source_rev) FROM segment_ledger WHERE run_id = ? "
        "AND conv_id = ?", (run_id, ref.conv_id)).fetchone()
    frozen = str(revs[0]) if revs and revs[0] is not None and revs[0] == revs[1] else None
    live = {str(r[0]) for r in proj.execute(
        "SELECT source_revision FROM projection_turns WHERE conv_id = ? AND turn_index "
        "BETWEEN ? AND ?", (ref.conv_id, ref.turn_start, ref.turn_end))}
    conv = board.execute("SELECT snapshot_id, project_key FROM conversations WHERE conv_id = ?",
                         (ref.conv_id,)).fetchone()
    if (frozen is None or live != {frozen} or conv is None or str(conv[0]) != frozen
            or (conv[1] or None) != project):
        raise HistoricalEvidenceUnavailable(
            f"span {ref.format()} of run {run_id} has no pinned version and its source moved "
            "on since the run froze it",
            details={"rule": "historical_evidence_unavailable", "span_ref": ref.format(),
                     "run_id": run_id})
    from aitopsy.mcp.guard import board_turn, projected_turn_ok

    rows = proj.execute(  # the live text must still be the board's event at each position
        "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? AND "
        "turn_index BETWEEN ? AND ?", (ref.conv_id, ref.turn_start, ref.turn_end)).fetchall()
    if len(rows) != ref.turn_end - ref.turn_start + 1 or not all(
            projected_turn_ok(board_turn(board, ref.conv_id, int(i)), e, t) for i, e, t in rows):
        raise HistoricalEvidenceUnavailable(
            f"span {ref.format()} of run {run_id} has no pinned version and its live text no "
            "longer agrees with the board",
            details={"rule": "historical_evidence_unavailable", "span_ref": ref.format(),
                     "run_id": run_id})
    return resolve_span_ref(proj, ref, project_id=project, lane=reader), frozen


def _visible(board: sqlite3.Connection, ref: SpanRef, turns: Sequence[Mapping[str, Any]], *,
             status: Mapping[int, Mapping[str, Any]] | None, live_revision: bool) -> None:
    """Pinned (and, for the same event, current) visibility of every turn of the span."""
    from aitopsy.mcp.guard import VISIBLE_KINDS, board_turn, hidden_turn

    if len(turns) != ref.turn_end - ref.turn_start + 1:
        raise _refuse("evidence.hidden", f"span {ref.format()} is incomplete",
                      span_ref=ref.format())
    single = len(turns) == 1
    known = status is None or bool(status)  # a pin with no status at all knows none of them
    for turn in turns:
        idx = int(turn["turn_index"])
        author, kind = str(turn["author_kind"]), str(turn["message_kind"] or "text")
        output = single and author == "tool_result" and kind in _OPERATOR_KINDS
        flags = dict((status or {}).get(idx) or {})
        ev = board_turn(board, ref.conv_id, idx)
        same_event = ev is not None and (turn.get("event_id") is None
                                         or ev["event_id"] == turn.get("event_id"))
        hidden = (author == "tool_call" or (author == "tool_result" and not output)
                  or (kind not in VISIBLE_KINDS and not output)
                  or any(flags.get(f) is True for f in _FLAGS))
        if not hidden and same_event:  # the current record of the same event: fail closed
            hidden = hidden_turn(ev["message_kind"], ev["meta_json"], operator_result=output)
        if not hidden and output and not known and not (same_event and live_revision):
            hidden = True  # a tool output whose frozen status is unknown is never shown
        if hidden:
            raise _refuse("evidence.hidden", f"span {ref.format()} is reasoning, meta, hidden, "
                          "truncated, unknown or command content", span_ref=ref.format())


def _live_hashes(board: sqlite3.Connection, ref: SpanRef) -> list[str]:
    return [str(r[0]) for r in board.execute(
        "SELECT text_hash FROM events WHERE conv_id = ? AND turn_index BETWEEN ? AND ?",
        (ref.conv_id, ref.turn_start, ref.turn_end))]


def _not_suppressed_elsewhere(
    board: sqlite3.Connection, guard: Any, ref: SpanRef, hashes: Sequence[str],
    proj: sqlite3.Connection, pin: sqlite3.Row | None = None,
    texts: Sequence[str] | None = None,
) -> None:
    """A withdrawn turn of the same conversation holding the same full text (the current
    one, proven against the live projection, or the pinned one at a withdrawn position)
    withdraws the frozen turn too; so does withdrawn text that cannot be proven
    (:mod:`aitopsy.evidence.withdrawn_repeats`).

    A span that contains or overlaps the passage a suppressed citation withdraws -- in the
    version served (``texts``: the pinned turns' full text; without a pin the live text,
    read here, of the revision the run froze), at its position or in a whole-turn repeat of
    its message -- is withdrawn as well (:mod:`aitopsy.evidence.withdrawn_passages`). Only
    the cited positions of that version are read, and only for a conversation with a
    suppressed citation.
    """
    from aitopsy.evidence.withdrawn_passages import live_texts, locate, pinned_texts

    held = guard.repeats(board, ref.conv_id, proj)
    if held.empty:
        return
    if pin is not None:
        held = held.at_pin(proj, pin, ref.conv_id)
    if held.withholds_span(ref, list(hashes)):
        raise _refuse("evidence.withdrawn", f"span {ref.format()} is withdrawn: a "
                      "current suppression covers the same text", span_ref=ref.format())
    if not held.refs:
        return
    if pin is not None:  # as this pin holds the cited turns, and as any other pin froze them
        found = locate(held, pinned_texts(proj, pin, ref.conv_id, held.refs))
    else:
        found = guard.passages(board, ref.conv_id, proj)
        shown = live_texts(board, proj, ref.conv_id, [ref])
        texts = None if shown is None else [
            shown[t] for t in range(ref.turn_start, ref.turn_end + 1) if t in shown]
    if texts is None or found.overlaps(ref, list(texts)):
        raise _refuse("evidence.withdrawn", f"span {ref.format()} is withdrawn: it holds the "
                      "text of a suppressed citation", span_ref=ref.format())


def _effective(ledger: DecisionLedger, project: str, resolved: ResolvedSpan,
               turns: Sequence[Mapping[str, Any]]) -> tuple[PrivacyLane, bool]:
    """Strictest of the frozen/live lane, the current decision floors and the personal rule."""
    from aitopsy.mcp.guard import personal_turn
    from aitopsy.policy.taint import is_unknown_compartment

    ref = resolved.span_ref
    lane = ledger.effective(ref.conv_id, ref.turn_start, ref.turn_end, resolved.privacy_lane,
                            ref=ref, context=resolved.context or None)
    texts = [str(t["text"]) for t in turns if t.get("text") is not None] or [resolved.context]
    personal = any(personal_turn(text) for text in texts)
    return (PrivacyLane.PRIVATE if personal or is_unknown_compartment(project) else lane), personal


__all__ = ["ATTEMPTS", "LEDGERS", "USAGE", "OpenRef", "frozen_reader", "show_run"]
