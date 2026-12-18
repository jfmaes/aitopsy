"""``aitopsy_open_span``: one verified, trusted-user span of the bound project.

Central turns must all be: in the bound project (positive, exact equality), in a
permitted lane, contiguous, one source revision, backed by a board event with the
same identity, and effectively ``TRUSTED_USER`` / ``human_typed`` -- a mixed or
untrusted central span is refused. Live refs are resolved with
:func:`~aitopsy.evidence.projection.resolve_span_single_compartment`; a ref whose
live digest no longer matches is served only from an unambiguous, intact run pin
(``run_evidence_pins``) under current authorization. Context grows outward by at
most ``context_turns`` and stops at the first gap, untrusted turn, revision change,
or scope boundary. Text is sanitized before truncation.

Suppressions and restrictions are re-read for every call
(:class:`~aitopsy.mcp.guard.EvidenceGuard`): a span overlapping any suppressed range,
a suppressed conversation or a restricted workspace is unavailable -- live or pinned, as is
a turn repeating the full text of a withdrawn turn of its conversation, or any turn of a
conversation whose withdrawn text cannot be proven (:mod:`aitopsy.evidence.withdrawn_repeats`).
A span that contains or overlaps the passage a suppressed decision or artifact cites -- the
full message, a larger span, or any range of a whole-turn repeat of that message -- is
unavailable too, in the version served (:mod:`aitopsy.evidence.withdrawn_passages`).
In a partially suppressed conversation (a turn range, or a citation of part of a message) no
surrounding context is added at all: a neighbouring turn can echo withdrawn text, so only
the requested span is served. Where a citation is withdrawn, a central turn is also cut to the
requested excerpt (and marked ``truncated``): the rest of its message may hold the withdrawn
passage, so a separate excerpt of the same message opens without it. Every
turn is judged at its effective lane (its own lane joined with the floors of the
decisions citing it), so evidence behind private knowledge needs a private reader.

Raw visibility (:func:`~aitopsy.mcp.guard.hidden_turn`,
:func:`~aitopsy.mcp.guard.personal_turn`) applies to the centre and to every context turn,
live or pinned, judged on the *complete* turn before any excerpt is cut: reasoning,
``meta``, hidden, unresolved truncated or unknown content is never served (the centre is
refused, context stops there); a typed personal statement or denial needs a ``private``
binding (and makes the response ``private``); an assistant's or peer's personal assertion
is never offered as context.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, InvariantError, UsageError
from aitopsy.evidence.projection import resolve_span_single_compartment
from aitopsy.evidence.projection_identity import board_snapshot, matches, text_digest
from aitopsy.evidence.withdrawn_passages import cut, locate
from aitopsy.mcp.guard import (
    HUMAN_AUTHORS,
    DecisionLedger,
    EvidenceGuard,
    hidden_turn,
    personal_turn,
)
from aitopsy.mcp.tools import ToolContext, ToolUnavailable
from aitopsy.policy.pii import sanitize

MAX_SPAN_TURNS = 32
CONTEXT_CHARS = 1024
QUOTE_CHARS = 4096
_CONTEXT_AUTHORS = frozenset({"human_typed", "assistant", "peer_agent"})
_CONTEXT_TRUST = frozenset({"TRUSTED_USER", "PEER_AGENT"})
_LANES = {lane.value: lane for lane in PrivacyLane}

Turn = dict[str, Any]


def clip(text: str, limit: int) -> tuple[str, bool]:
    """Sanitize (hosts + secrets, every lane) *before* truncating."""
    clean = sanitize(text, hosts=True, secrets=True).text
    return (clean, False) if len(clean) <= limit else (clean[:limit], True)


def _lane_ok(ctx: ToolContext, value: Any) -> bool:
    lane = _LANES.get(str(value)) if value is not None else None
    return lane is not None and lane.rank <= ctx.binding.max_lane.rank


def _event(board: sqlite3.Connection, event_id: Any) -> sqlite3.Row | None:
    cols = {str(r[1]) for r in board.execute("PRAGMA table_info(events)")}
    kind = "message_kind" if "message_kind" in cols else "'text' AS message_kind"
    meta = "meta_json" if "meta_json" in cols else "'{}' AS meta_json"
    digest = "text_hash" if "text_hash" in cols else "NULL AS text_hash"
    return board.execute(
        f"SELECT event_id, conv_id, turn_index, author_kind, trust_tier, {kind}, {meta}, "
        f"{digest} FROM events "
        "WHERE event_id = ?", (str(event_id),),
    ).fetchone()


def _hidden(board: sqlite3.Connection, turn: Turn) -> bool:
    """Hidden by its own (live or frozen) kind/status or by its current board event."""
    if hidden_turn(turn.get("kind"), turn.get("meta")):
        return True
    ev = _event(board, turn.get("event_id"))
    return ev is None or hidden_turn(ev["message_kind"], ev["meta_json"])


def _personal_ok(ctx: ToolContext, turn: Turn, *, central: bool) -> bool:
    """A personal statement needs a ``private`` binding; an agent's one is never context."""
    if not personal_turn(turn["text"]):
        return True
    if not central and turn["author_kind"] not in HUMAN_AUTHORS:
        return False
    if ctx.binding.max_lane is not PrivacyLane.PRIVATE:
        return False
    turn["personal"] = True
    return True


def _identity_ok(board: sqlite3.Connection, turn: Turn, conv_id: str) -> bool:
    ev = _event(board, turn.get("event_id"))
    return ev is not None and ev["conv_id"] == conv_id and int(ev["turn_index"]) == int(
        turn["turn"]
    ) and ev["author_kind"] == turn["author_kind"] and ev["trust_tier"] == turn["trust"]


def _in_scope(ctx: ToolContext, turn: Turn, revision: str) -> bool:
    return (turn["project"] == ctx.binding.project_key and _lane_ok(ctx, turn["lane"])
            and turn["revision"] == revision)


def _central_ok(ctx: ToolContext, board: sqlite3.Connection, turn: Turn, conv: str,
                revision: str) -> bool:
    return (_in_scope(ctx, turn, revision) and turn["author_kind"] == "human_typed"
            and turn["trust"] == "TRUSTED_USER" and _identity_ok(board, turn, conv)
            and not _hidden(board, turn) and _personal_ok(ctx, turn, central=True))


def _context_ok(ctx: ToolContext, board: sqlite3.Connection, turn: Turn, conv: str,
                revision: str) -> bool:
    return (_in_scope(ctx, turn, revision) and turn["author_kind"] in _CONTEXT_AUTHORS
            and turn["trust"] in _CONTEXT_TRUST and _identity_ok(board, turn, conv)
            and not _hidden(board, turn) and _personal_ok(ctx, turn, central=False))


def _live_turns(board: sqlite3.Connection, proj: sqlite3.Connection, conv: str
                ) -> dict[int, Turn]:
    out: dict[int, Turn] = {}
    cols = {str(r[1]) for r in proj.execute("PRAGMA table_info(projection_turns)")}
    kind = "message_kind" if "message_kind" in cols else "'text' AS message_kind"
    for r in proj.execute(
        f"SELECT event_id, turn_index, author_kind, {kind}, project_id, privacy_lane, "
        "source_revision, text FROM projection_turns WHERE conv_id = ?", (conv,)
    ):
        ev = _event(board, r["event_id"])
        # A stale live row may retain the same event id, position and revision. It
        # cannot borrow that event's trust for the quote or for adjacent context.
        # Historical turns have their own digest proof in _pinned_turns.
        if not matches(ev, r["event_id"], r["text"]):
            ev = None
        out[int(r["turn_index"])] = {
            "turn": int(r["turn_index"]), "event_id": r["event_id"],
            "author_kind": str(r["author_kind"]), "project": r["project_id"] or None,
            "lane": r["privacy_lane"], "revision": str(r["source_revision"]),
            "text": str(r["text"]), "trust": ev["trust_tier"] if ev is not None else None,
            "kind": r["message_kind"], "meta": ev["meta_json"] if ev is not None else None,
        }
    return out


def _pinned_turns(ctx: ToolContext, board: sqlite3.Connection, proj: sqlite3.Connection,
                  ref: SpanRef) -> dict[int, Turn]:
    """Turns of the one intact run pin whose text verifies ``ref`` (else unavailable)."""
    from aitopsy.pipeline.replay import has_table, load_pin, span_text

    if not has_table(board, "run_evidence_pins"):
        raise ToolUnavailable
    matches: dict[str, dict[int, Turn]] = {}
    for (pin,) in board.execute(
        "SELECT DISTINCT pin_hash FROM run_evidence_pins WHERE conv_id = ? ORDER BY pin_hash",
        (ref.conv_id,),
    ):
        loaded = load_pin(proj, str(pin))
        if loaded is None:
            continue
        header, raw = loaded
        if header.get("conv_id") != ref.conv_id:
            continue
        text = span_text({t: str(v.get("text", "")) for t, v in raw.items()}, ref)
        if text is None or not ref.verify(text):
            continue
        turns = {t: {
            "turn": t, "event_id": v.get("event_id"), "author_kind": str(v.get("author_kind")),
            "project": header.get("project_key"), "lane": header.get("privacy_lane"),
            "revision": str(header.get("source_revision")), "text": str(v.get("text", "")),
            "trust": v.get("trust_tier"), "kind": v.get("message_kind") or "text",
            "meta": v.get("meta") if isinstance(v.get("meta"), dict) else None,
        } for t, v in raw.items()}
        matches[text[ref.char_start:ref.char_end]] = turns
    if len(matches) != 1:
        raise ToolUnavailable  # no verified pin, or several conflicting historical texts
    return next(iter(matches.values()))


def _conversation_ok(ctx: ToolContext, board: sqlite3.Connection, conv: str) -> None:
    row = board.execute(
        "SELECT project_key, privacy_lane FROM conversations WHERE conv_id = ?", (conv,)
    ).fetchone()
    if row is None or row["project_key"] != ctx.binding.project_key or not _lane_ok(
        ctx, row["privacy_lane"]
    ):
        raise ToolUnavailable


def _resolve(ctx: ToolContext, board: sqlite3.Connection, proj: sqlite3.Connection,
             ref: SpanRef) -> tuple[dict[int, Turn], str]:
    live = _live_turns(board, proj, ref.conv_id)
    wanted = range(ref.turn_start, ref.turn_end + 1)
    try:
        if any(t not in live for t in wanted):
            raise InvariantError("span turns are not live")
        resolved = resolve_span_single_compartment(
            proj, ref, explicit_project=ctx.binding.project_key,
            explicit_lane=ctx.binding.max_lane,
        )
        return live, resolved.text
    except InvariantError:
        for t in wanted:  # current authorization still applies to any live row
            if t in live and not (live[t]["project"] == ctx.binding.project_key
                                  and _lane_ok(ctx, live[t]["lane"])):
                raise ToolUnavailable from None
        turns = _pinned_turns(ctx, board, proj, ref)
        joined = "\n".join(turns[t]["text"] for t in wanted)
        return turns, joined[ref.char_start:ref.char_end]


def _effective(ctx: ToolContext, ledger: DecisionLedger, conv: str, turn: Turn) -> bool:
    """The turn's lane joined with the floors of the decisions citing it is permitted.

    A personal statement is ``private`` whatever its conversation's lane.
    """
    own = _LANES.get(str(turn["lane"]))
    if own is None:
        return False
    lane = ledger.effective(conv, int(turn["turn"]), int(turn["turn"]), own)
    if turn.get("personal"):
        lane = PrivacyLane.PRIVATE
    turn["lane"] = lane.value
    return lane.rank <= ctx.binding.max_lane.rank


def _extend(ctx: ToolContext, board: sqlite3.Connection, turns: dict[int, Turn],
            ref: SpanRef, revision: str, count: int, guard: EvidenceGuard,
            ledger: DecisionLedger) -> list[Turn]:
    picked: list[Turn] = []
    for step, edge in ((-1, ref.turn_start), (1, ref.turn_end)):
        for k in range(1, count + 1):
            index = edge + step * k
            turn = turns.get(index)
            if (turn is None or guard.turns_blocked(ref.conv_id, index, index)
                    or not _context_ok(ctx, board, turn, ref.conv_id, revision)
                    or not _effective(ctx, ledger, ref.conv_id, turn)):
                break
            picked.append(turn)
    return picked


def open_span(ctx: ToolContext, span_ref: str, context_turns: int
              ) -> tuple[dict[str, Any], PrivacyLane]:
    try:
        ref = SpanRef.parse(span_ref)
    except UsageError as exc:
        raise ToolUnavailable from exc
    if ref.turn_end - ref.turn_start + 1 > MAX_SPAN_TURNS:
        raise ToolUnavailable
    board, proj = ctx.require_board(), ctx.require_projection()
    guard = EvidenceGuard.load(board, ctx.config, ctx.binding.project_key)
    guard.projection = proj  # proves withdrawn text for same-chat repeats
    if guard.project_blocked() or guard.ref_blocked(board, ref):
        raise ToolUnavailable  # suppressed and missing evidence look identical
    _conversation_ok(ctx, board, ref.conv_id)
    try:
        # The turn lookup and the rendered quote must see one projection revision.
        with board_snapshot(proj):
            turns, quote = _resolve(ctx, board, proj, ref)
    except AitopsyError as exc:
        raise ToolUnavailable from exc
    central = [turns[t] for t in range(ref.turn_start, ref.turn_end + 1)]
    held = guard.repeats(board, ref.conv_id)
    if not held.empty:  # the served version (live or pinned) repeats withdrawn text
        version = held.version({i: text_digest(t["text"]) for i, t in turns.items()
                                if held.withdrawn(i) or held.cites(i)})
        if version.withholds_span(ref, [text_digest(t["text"]) for t in central]):
            raise ToolUnavailable
        # a span containing or overlapping a suppressed citation's passage, here or in a
        # whole-turn repeat of its message (as any pinned version held it), in the version
        # served
        if version.refs and locate(
            version,
            {i: str(t["text"]) for i, t in turns.items()},
        ).overlaps(ref, [str(t["text"]) for t in central]):
            raise ToolUnavailable
    revision = central[0]["revision"]
    ledger = DecisionLedger.load(board, ctx.binding.project_key, ctx.config)
    if not all(_central_ok(ctx, board, t, ref.conv_id, revision)
               and _effective(ctx, ledger, ref.conv_id, t) for t in central):
        raise ToolUnavailable
    excerpt_only = bool(held.refs)  # part of a message of this conversation is withdrawn
    if guard.index.ranges.get(ref.conv_id) or excerpt_only:
        context_turns = 0  # partial suppression: neighbours may echo withdrawn text
    shown = sorted([*central, *_extend(ctx, board, turns, ref, revision, context_turns,
                                       guard, ledger)],
                   key=lambda t: t["turn"])
    lane = PrivacyLane.strictest(*(_LANES[str(t["lane"])] for t in shown))
    text, _cut = clip(quote, QUOTE_CHARS)
    # only the verified excerpt of a central turn: the rest of the message may hold the
    # withdrawn passage (a turn cut to its excerpt is reported as truncated)
    parts = cut(ref, [len(str(t["text"])) for t in central]) if excerpt_only else None
    out_turns = []
    for t in shown:
        full, limited = str(t["text"]), False
        if parts is not None and ref.turn_start <= t["turn"] <= ref.turn_end:
            lo, hi = parts.get(t["turn"], (0, 0))
            full, limited = full[lo:hi], (lo, hi) != (0, len(full))
        body, clipped = clip(full, CONTEXT_CHARS)
        out_turns.append({"turn": t["turn"], "author_kind": t["author_kind"], "text": body,
                          "truncated": clipped or limited})
    return {
        "span_ref": ref.format(), "verified": True, "project_key": ctx.binding.project_key,
        "privacy_lane": lane.value, "text": text, "turns": out_turns,
    }, lane


__all__ = ["CONTEXT_CHARS", "MAX_SPAN_TURNS", "QUOTE_CHARS", "clip", "open_span"]
