"""Notes citing the reply recorded right after an exact question (``"match": "next_reply"``).

An owner who once asked an assistant a question in a project chat may ask the very same
question again in ``aitopsy search`` or ``aitopsy_search_local``. The reply often shares no
word with the question, so word matching finds only the question itself. This module finds
the verified notes that cite the assistant reply recorded *immediately after* that exact
question. It is a short exact lookup, not a semantic search: no similarity, stemming,
subsets, case or punctuation changes. A reply is only a recorded association; it may be
unrelated or wrong, so every such note is labeled as the matched reply and keeps its own
authority and citations.

**Reader and query.** Only an explicitly ``private`` binding, and only a whole question:
the query trimmed of surrounding whitespace ends in a question mark and is one eligible
``question`` under the shared review rules (:func:`aitopsy.utilization.signal_text.judge`:
at least three words or the equivalent; no command, code, markup, tool call, placeholder,
secret, personal statement, unsafe operation or restricted term). Every other query costs
one string test (:func:`question_text`).

**Question turns.** One bounded full-text phrase lookup over the bound project's visible
typed text turns (:data:`MAX_QUESTION_ROWS`, shortest first), each compared exactly:

* a *complete prompt* -- the whole turn, trimmed, equals the query -- comes first;
* a *sentence* of a longer typed turn counts only when the kernel's sentence cut
  (:func:`~aitopsy.utilization.signal_text.read`) holds the query as one unit that is the
  turn's only question, the turn has no code, markup or layout line, every other unit is
  plain prose (only ``short``, ``filler`` or ``status`` skips, nothing withheld), and the
  question is specific on its own: a literal anchor or :data:`SPECIFIC_WORDS` informative
  words.

Newer questions come first. A question turn must be trusted typed text with its board event
(``human_typed``, ``TRUSTED_USER``, visible ``text``, nothing hidden) and not personal. Its
conversation must be in the bound project on one live revision (board and projection
agree), from first-party local harness stores only (no web export, plugin, or mixed
member), not a proven duplicate, not a subagent or derived transcript, and outside a fork's
copied prefix. It must hold no withdrawal at all (a neighbour may echo withdrawn text), no
suppressed citation of either turn, no turn repeating the full text of a suppressed citation's
turn (:mod:`aitopsy.evidence.withdrawn_repeats`) and no superseded decision citing either turn.

**Reply.** The very next turn of the same conversation and revision: one visible assistant
text turn (``assistant``, ``PEER_AGENT``) with the same identity on the board. A tool turn,
reasoning, hidden content, another typed turn or a peer in between means there is no reply.

**Notes.** Only notes whose every evidence row cites that reply turn alone, verified exactly
as search verifies any answer (:meth:`~aitopsy.mcp.knowledge.BoardCheck.verify`: current
receipted local copy, honest grade, citations, suppressions, retractions, supersession).
Then frozen history must agree at the live revision: every run that froze that revision
must hold the conversation in its ledger without excluding it, and the newest frozen
version plus the one each citation's run froze must be intact, bound to its board
row and hold the same two turns -- event, author, trust, kind and text -- with a frozen
reply that verifies every citation. Several notes of one reply are all offered, in reply
order. The question is never copied into a result, a note is never derived from it and a
raw assistant turn is never served.

**Cost.** One phrase lookup, then point reads per question turn. Migration 013 indexes
the frozen versions by conversation and source revision. Older boards can require
a scan of the pins. At most :data:`MAX_REPLY_VERIFY` verifications and
:data:`MAX_REPLY_HITS` notes per query. A reached bound is reported
(:attr:`Lookup.truncated`). Any unknown schema or unreadable state ends the lookup with
nothing (fail closed). Nothing here writes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import word_spans
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.mcp.guard import hidden_turn, parse_ref, personal_turn
from aitopsy.mcp.knowledge import BoardCheck, Candidate, Doc

MATCH = "next_reply"
LABEL = "recorded reply to this exact question, relevance unconfirmed"
QUESTION_MARKS = ("?", "\uff1f", "\u061f")  # Latin, full-width and Arabic question marks
MAX_QUESTION_ROWS = 32  # typed turns holding the question's words in order, examined
MAX_TURN_CHARS = 4000  # longest typed turn searched for a question sentence
MAX_REPLY_ROWS = 64  # evidence rows citing one reply that are read
MAX_PINS = 6  # frozen versions of the live revision read per note (newest + citation runs)
MAX_REPLY_VERIFY = 8  # note verifications per query on this path
MAX_REPLY_HITS = 4  # notes offered per query ("a few")
SPECIFIC_WORDS = 4  # informative words a question sentence of a longer turn needs
_LANES = {lane.value: lane for lane in PrivacyLane}
_PLAIN_SKIPS = frozenset({"short", "filler", "status"})  # prose a typed turn may also hold
_COPIED = frozenset({"fork", "resume", "prefix_of", "lineage"})  # edges from copied context
_EXCLUDED = frozenset({"EXCLUDED_DUPLICATE_LINEAGE", "EXCLUDED_DUPLICATE_PREFIX",
                       "EXCLUDED_USER", "UNPARSEABLE"})
_BOARD = {"conversations": {"project_key", "snapshot_id", "store_id", "metadata_json"},
          "events": {"event_id", "conv_id", "turn_index", "author_kind", "trust_tier",
                     "message_kind", "meta_json", "ts"},
          "source_stores": {"store_id", "adapter_id"}, "edges": {"src_id", "kind"},
          "artifact_evidence": {"artifact_id", "span_ref", "role", "verified"},
          "artifacts": {"artifact_id", "project_key", "kind", "title", "status"},
          "run_evidence_pins": {"run_id", "conv_id", "pin_hash", "source_revision",
                                "project_key", "privacy_lane", "turn_count"},
          "chat_ledger": {"run_id", "conv_id", "state"}}
_PROJECTION = {"projection_turns": {"conv_id", "turn_index", "event_id", "author_kind",
                                    "message_kind", "span_ref", "project_id", "privacy_lane",
                                    "source_revision", "text"},
               "projection_fts": set(), "projection_evidence_versions": set(),
               "projection_evidence_turns": set()}
_ERRORS = (AitopsyError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError,
           AttributeError, RecursionError)


@dataclass(frozen=True, slots=True)
class ReplyNote:
    """A verified note citing the recorded reply, at the lane of the note and question."""

    candidate: Candidate
    lane: PrivacyLane


@dataclass(slots=True)
class Lookup:
    """Notes in offer order; ``truncated`` when a bound stopped the lookup early."""

    notes: list[ReplyNote] = field(default_factory=list)
    truncated: bool = False
    verified: int = 0  # verifications this lookup spent


@dataclass(frozen=True, slots=True)
class _Pair:
    """An exact question turn and the assistant reply recorded right after it."""

    conv: str
    question: int
    revision: str
    question_event: str
    reply_event: str
    question_text: str
    reply_text: str
    lane: PrivacyLane


def question_text(query: str, max_lane: PrivacyLane) -> str | None:
    """The trimmed query when this lookup may run at all (no I/O): a private reader and a
    query ending in a question mark."""
    if max_lane is not PrivacyLane.PRIVATE:
        return None
    text = query.strip()
    return text if text.endswith(QUESTION_MARKS) else None


def lookup(check: BoardCheck, question: str, *, informative_words: int,
           skip: frozenset[str] = frozenset()) -> Lookup:
    """Verified notes citing the reply recorded right after ``question`` (see the module).

    ``informative_words`` counts the question's non-stop words (its specificity inside a
    longer turn); notes in ``skip`` are already listed as ordinary matches and are left
    there. Fails closed: any error or unknown state yields an empty lookup.
    """
    if check.max_lane is not PrivacyLane.PRIVATE or check.projection is None:
        return Lookup()
    try:
        return _lookup(check, question, informative_words, skip)
    except _ERRORS:
        return Lookup()


def _lookup(check: BoardCheck, question: str, informative_words: int,
            skip: frozenset[str]) -> Lookup:
    from aitopsy.utilization import signal_text

    out = Lookup()
    matcher = check.guard.matcher
    if signal_text.judge(question, author="human_typed", matcher=matcher).category != "question":
        return out
    board, proj = check.board, check.projection
    assert proj is not None
    if not (_schema(board, _BOARD) and _schema(proj, _PROJECTION)):
        return out
    rows = _question_rows(proj, check.project_key, question)
    if len(rows) > MAX_QUESTION_ROWS:
        out.truncated, rows = True, rows[:MAX_QUESTION_ROWS]
    specific = informative_words >= SPECIFIC_WORDS or signal_text.anchored(question)
    pairs: list[tuple[int, _Pair]] = []  # (0: complete prompt | 1: sentence, pair)
    for row in rows:
        text = str(row["text"])
        if text.strip() == question:
            rank = 0
        elif specific and len(text) <= MAX_TURN_CHARS and _sole_question(
                signal_text, text, question, matcher):
            rank = 1
        else:
            continue
        pair = _bind(check, row)
        if pair is not None:
            pairs.append((rank, pair))
    stamps = _stamps(board, [pair for _rank, pair in pairs])
    pairs.sort(key=lambda item: (item[1].conv, item[1].question))
    pairs.sort(key=lambda item: stamps.get((item[1].conv, item[1].question), ""),
               reverse=True)  # newest question first (stable; undated last)
    pairs.sort(key=lambda item: item[0])  # complete prompts before sentences
    seen: set[str] = set(skip)
    for index, (_rank, pair) in enumerate(pairs):
        for position, (aid, kind, title) in enumerate(_reply_notes(check, pair, out)):
            if aid in seen:
                continue
            if len(out.notes) >= MAX_REPLY_HITS or out.verified >= MAX_REPLY_VERIFY:
                out.truncated = True
                return out
            seen.add(aid)
            out.verified += 1
            note = _verified(check, pair, Doc("kb", aid, kind, title, "", 0, position))
            if note is not None:
                out.notes.append(note)
        if len(out.notes) >= MAX_REPLY_HITS and index + 1 < len(pairs):
            out.truncated = True  # later questions were not examined
            break
    return out


# -- schema --------------------------------------------------------------------------------
def _schema(conn: sqlite3.Connection, need: Mapping[str, set[str]]) -> bool:
    """Every table (or view) and column this lookup reads exists (else: fail closed)."""
    names = {str(r[0]) for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
    for table, cols in need.items():
        if table not in names:
            return False
        if cols and not cols <= {str(r[1]) for r in conn.execute(
                f"PRAGMA table_info({table})")}:
            return False
    return True


# -- question turns ----------------------------------------------------------------------
def _question_rows(proj: sqlite3.Connection, project: str, question: str) -> list[sqlite3.Row]:
    """Typed text turns of ``project`` holding the question's words in order, shortest first.

    FTS5 folds case and diacritics; the caller compares every row exactly.
    """
    words = [question[a:b].lower() for a, b, _folded in word_spans(question)]
    if not words:
        return []
    phrase = '"' + " ".join(words) + '"'  # words hold letters, digits and marks only
    return proj.execute(
        "SELECT t.conv_id, t.turn_index, t.event_id, t.span_ref, t.privacy_lane, "
        "t.source_revision, t.text FROM projection_fts JOIN projection_turns t "
        "ON t.rowid = projection_fts.rowid WHERE projection_fts MATCH ? AND t.project_id = ? "
        "AND t.author_kind = 'human_typed' AND t.message_kind = 'text' "
        "ORDER BY length(t.text), t.conv_id, t.turn_index LIMIT ?",
        (phrase, project, MAX_QUESTION_ROWS + 1)).fetchall()


def _sole_question(rules: Any, text: str, question: str, matcher: Any) -> bool:
    """``question`` is one sentence of ``text`` (the kernel's cut) and its only question.

    The rest of the turn must be plain prose: no code, markup or layout line, nothing
    withheld, no command, code, tool call or markup unit, and no other question.
    """
    reading = rules.read(text)
    if not reading.outside or any(reading.skipped.values()):
        return False
    exact = questions = 0
    for unit in reading.units:
        piece = text[unit.start:unit.end]
        verdict = rules.judge(piece, author="human_typed", matcher=matcher)
        if verdict.withhold is not None or (
                verdict.skip is not None and verdict.skip not in _PLAIN_SKIPS):
            return False
        questions += verdict.category == "question"
        exact += piece == question
    return exact == 1 and questions == 1


def _stamps(board: sqlite3.Connection, pairs: list[_Pair]) -> dict[tuple[str, int], str]:
    """Question timestamps as sortable instants (``None``-free; missing ones are absent)."""
    from aitopsy.domain.evidence import timestamp_key

    out: dict[tuple[str, int], str] = {}
    for pair in pairs:
        row = board.execute("SELECT ts FROM events WHERE event_id = ?",
                            (pair.question_event,)).fetchone()
        key = timestamp_key(row[0]) if row is not None and isinstance(row[0], str) else None
        if key is not None:
            out[(pair.conv, pair.question)] = key
    return out


# -- one question and its reply ----------------------------------------------------------------
def _bind(check: BoardCheck, row: sqlite3.Row) -> _Pair | None:
    """The question turn ``row`` and the assistant reply right after it, else ``None``."""
    board, proj, guard, key = check.board, check.projection, check.guard, check.project_key
    assert proj is not None
    conv, turn = str(row["conv_id"]), int(row["turn_index"])
    revision, ref = str(row["source_revision"]), str(row["span_ref"])
    lane = _LANES.get(str(row["privacy_lane"]))
    if lane is None or guard.index.ranges.get(conv) or guard.index.blocks_ref(ref) \
            or guard.index.blocks_evidence([ref]) or guard.conversation_blocked(board, conv):
        return None  # any withdrawal in the conversation: a neighbour may echo it
    if _cited_by_withdrawn(check, conv, turn, turn + 1):
        return None
    conv_row = board.execute(
        "SELECT project_key, snapshot_id, store_id, metadata_json FROM conversations "
        "WHERE conv_id = ?", (conv,)).fetchone()
    if (conv_row is None or conv_row["project_key"] != key
            or str(conv_row["snapshot_id"]) != revision):
        return None
    meta = _metadata(conv_row["metadata_json"])
    copied = _copied_turns(meta) if meta is not None else None
    if meta is None or copied is None or "duplicate" in meta or turn < copied:
        return None
    if not _first_party(board, conv, conv_row["store_id"]) or _derived(board, conv, meta):
        return None
    live = proj.execute(
        "SELECT COUNT(*), MIN(source_revision), MAX(source_revision), "
        "COALESCE(SUM(project_id <> ?), 0) FROM projection_turns WHERE conv_id = ?",
        (key, conv)).fetchone()
    if live is None or int(live[3]) or live[1] != live[2] or str(live[1]) != revision:
        return None  # rows of another project or revision: an ambiguous binding
    reply = proj.execute(
        "SELECT event_id, author_kind, message_kind, project_id, privacy_lane, "
        "source_revision, text FROM projection_turns WHERE conv_id = ? AND turn_index = ?",
        (conv, turn + 1)).fetchone()
    if (reply is None or reply["author_kind"] != "assistant" or reply["message_kind"] != "text"
            or reply["project_id"] != key or str(reply["source_revision"]) != revision
            or _LANES.get(str(reply["privacy_lane"])) is None):
        return None
    q_text, r_text = str(row["text"]), str(reply["text"])
    if not (_event_ok(board, conv, turn, row["event_id"], "human_typed", "TRUSTED_USER")
            and _event_ok(board, conv, turn + 1, reply["event_id"], "assistant", "PEER_AGENT")):
        return None
    if personal_turn(q_text) or personal_turn(r_text):
        return None
    held = guard.repeats(board, conv)  # either turn repeats a withdrawn or cited turn whole
    if held.withholds_turn(text_digest(q_text)) or held.withholds_turn(text_digest(r_text)):
        return None
    if check.ledger.superseded(conv, turn, turn + 1):
        return None  # a superseded decision cites the question or the reply: obsolete
    return _Pair(conv, turn, revision, str(row["event_id"]), str(reply["event_id"]),
                 q_text, r_text, check.ledger.effective(conv, turn, turn, lane))


def _event_ok(board: sqlite3.Connection, conv: str, turn: int, event_id: Any, author: str,
              trust: str) -> bool:
    """The board event of the turn has this identity, author, trust and visible text."""
    ev = board.execute(
        "SELECT event_id, author_kind, trust_tier, message_kind, meta_json FROM events "
        "WHERE conv_id = ? AND turn_index = ?", (conv, int(turn))).fetchone()
    return (ev is not None and event_id is not None and str(ev["event_id"]) == str(event_id)
            and ev["author_kind"] == author and ev["trust_tier"] == trust
            and ev["message_kind"] == "text"
            and not hidden_turn(ev["message_kind"], ev["meta_json"]))


def _cited_by_withdrawn(check: BoardCheck, conv: str, start: int, end: int) -> bool:
    """A suppressed decision or artifact cites any of the turns ``start..end``."""
    head = f"{conv}:"
    for raw in check.guard.index.span_refs:
        if raw.startswith(head):
            span = parse_ref(raw)
            if span is None or (span.conv_id == conv and span.turn_start <= end
                                and span.turn_end >= start):
                return True
    return False


def _metadata(raw: Any) -> dict[str, Any] | None:
    """The conversation's metadata object (``{}``: none; ``None``: unreadable, fail closed).

    The same reading as :func:`~aitopsy.mcp.guard.metadata_workspaces`.
    """
    if raw is None:
        return {}
    if isinstance(raw, bytes | bytearray):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    if not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if value is None:
        return {}
    return value if isinstance(value, dict) else None


def _copied_turns(meta: Mapping[str, Any]) -> int | None:
    """Leading turns a kept fork copied from its owner (0: none; ``None``: unreadable)."""
    raw = meta.get("lineage")
    if raw is None:
        return 0
    if not isinstance(raw, Mapping):
        return None
    owner, shared = raw.get("of"), raw.get("shared_turns")
    if not isinstance(owner, str) or not owner or isinstance(shared, bool) \
            or not isinstance(shared, int) or shared < 0:
        return None
    return shared


def _first_party(board: sqlite3.Connection, conv: str, store_id: Any) -> bool:
    """Every store behind the conversation is a built-in local harness (no web export,
    plugin or unknown adapter, including stores merged into it)."""
    from aitopsy.evidence.lineage_links import is_untrusted_store
    from aitopsy.sources.registry import BUILTIN_ADAPTERS

    row = board.execute("SELECT adapter_id FROM source_stores WHERE store_id = ?",
                        (store_id,)).fetchone()
    if row is None:
        return False
    adapters = {str(row[0])}
    if board.execute("SELECT 1 FROM sqlite_master WHERE name = 'source_chat_members'"
                     ).fetchone() is not None:
        adapters.update(str(r[0]) for r in board.execute(
            "SELECT DISTINCT s.adapter_id FROM source_chat_members m JOIN source_stores s "
            "ON s.store_id = m.store_id WHERE m.conv_id = ?", (conv,)))
    return all(a in BUILTIN_ADAPTERS and not is_untrusted_store(a) for a in adapters)


def _derived(board: sqlite3.Connection, conv: str, meta: Mapping[str, Any]) -> bool:
    """A subagent or derived transcript, or copied context of unknown extent."""
    kinds = {str(r[0]) for r in board.execute("SELECT kind FROM edges WHERE src_id = ?",
                                              (conv,))}
    if "derived_from" in kinds:
        return True
    return bool(kinds & _COPIED) and meta.get("lineage") is None


# -- notes of one reply ------------------------------------------------------------------
def _reply_notes(check: BoardCheck, pair: _Pair, out: Lookup) -> list[tuple[str, str, str]]:
    """``(artifact, kind, title)`` of every note of this project whose evidence cites the
    reply turn alone, in reply order (where its citation starts, then id).

    One indexed range read over the reply's single-turn citations (``conv:r-r#...``); more
    than :data:`MAX_REPLY_ROWS` of them marks ``out`` truncated.
    """
    reply = pair.question + 1
    head = f"{pair.conv}:{reply}-{reply}#"
    rows = check.board.execute(
        "SELECT artifact_id, span_ref FROM artifact_evidence WHERE span_ref >= ? AND "
        "span_ref < ? ORDER BY span_ref, artifact_id LIMIT ?",
        (head, head[:-1] + "$", MAX_REPLY_ROWS + 1)).fetchall()  # '$' follows '#'
    if len(rows) > MAX_REPLY_ROWS:
        out.truncated, rows = True, rows[:MAX_REPLY_ROWS]
    found: dict[str, int] = {}
    for aid, raw in rows:
        span = parse_ref(raw)
        if span is not None and _on_reply(span, pair):
            found[str(aid)] = min(found.get(str(aid), span.char_start), span.char_start)
    out: list[tuple[int, str, str, str]] = []
    for aid, start in found.items():
        art = check.board.execute(
            "SELECT project_key, kind, title, status FROM artifacts WHERE artifact_id = ?",
            (aid,)).fetchone()
        if (art is None or art["project_key"] != check.project_key
                or art["status"] not in ("VERIFIED", "PUBLISHED")):
            continue
        evidence = check.board.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (aid,)).fetchall()
        spans = [parse_ref(e[0]) for e in evidence]
        if spans and all(s is not None and _on_reply(s, pair) for s in spans):
            out.append((start, aid, str(art["kind"] or ""), str(art["title"] or "")))
    return [(aid, kind, title) for _start, aid, kind, title in sorted(out)]


def _on_reply(span: Any, pair: _Pair) -> bool:
    reply = pair.question + 1
    return span.conv_id == pair.conv and span.turn_start == reply and span.turn_end == reply


def _verified(check: BoardCheck, pair: _Pair, doc: Doc) -> ReplyNote | None:
    """The note verified as search verifies any answer, then bound to frozen history."""
    cand = check.verify(doc)
    if cand is None or cand.source != "kb" or not cand.citations:
        return None
    spans = [parse_ref(ref) for ref in cand.citations]
    if any(s is None or not _on_reply(s, pair) for s in spans):
        return None
    if any(ref not in cand.runs for ref in cand.citations):
        return None  # every citation must reopen through ``show --run``
    lanes = _frozen(check, pair, spans, [cand.runs[ref] for ref in cand.citations])
    if lanes is None:
        return None
    return ReplyNote(cand, PrivacyLane.strictest(cand.lane, pair.lane, *lanes))


def _frozen(check: BoardCheck, pair: _Pair, spans: list[Any],
            runs: list[str]) -> list[PrivacyLane] | None:
    """Lanes of the live revision and the cited revisions when each pin is intact,
    bound to its board row, holds the same question and reply, and its reply verifies every
    citation; ``None`` when any does not or none exists.

    Every run that froze this revision must hold the conversation in its ledger without
    excluding it. Each run re-freezes a version (its header lists the episodes known so
    far). Compare the newest pin with the pins of all cited runs, even across revisions.
    Appending a later exchange preserves the pair. Editing just the question must never
    associate a different question with an unchanged, previously cited reply.
    """
    from aitopsy.evidence.projection_history import pin_row, pinned_turn_range

    board, proj = check.board, check.projection
    assert proj is not None
    marks = ",".join("?" for _ in _EXCLUDED)
    frozen, refused = board.execute(
        "SELECT COUNT(*), COALESCE(SUM(l.state IS NULL OR l.state IN "
        f"({marks})), 0) FROM run_evidence_pins p LEFT JOIN chat_ledger l "
        "ON l.run_id = p.run_id AND l.conv_id = p.conv_id WHERE p.conv_id = ? AND "
        "p.source_revision = ?", (*sorted(_EXCLUDED), pair.conv, pair.revision)).fetchone()
    if not int(frozen) or int(refused):
        return None  # never frozen at this revision, or a run excluded or lost the chat
    newest = board.execute(
        "SELECT p.run_id FROM run_evidence_pins p JOIN runs r ON r.run_id = p.run_id "
        "WHERE p.conv_id = ? AND p.source_revision = ? ORDER BY r.created_at DESC, "
        "p.run_id DESC LIMIT 1", (pair.conv, pair.revision)).fetchone()
    if newest is None:
        return None
    picked: dict[str, sqlite3.Row] = {}
    for run in dict.fromkeys([str(newest[0]), *runs]):
        pin = pin_row(board, run, pair.conv)
        if pin is None:
            return None
        picked.setdefault(str(pin["pin_hash"]), pin)
    if not picked or len(picked) > MAX_PINS:
        return None
    lanes: list[PrivacyLane] = []
    for pin in picked.values():
        lane = _LANES.get(str(pin["privacy_lane"]))
        if lane is None or (pin["project_key"] or None) != check.project_key:
            return None
        lanes.append(lane)
        turns = {int(t["turn_index"]): t for t in pinned_turn_range(
            proj, str(pin["pin_hash"]), pair.question, pair.question + 1,
            binding=(pin, pair.conv))}
        asked, reply = turns.get(pair.question), turns.get(pair.question + 1)
        if not (_frozen_turn(asked, pair.question_event, "human_typed", "TRUSTED_USER",
                             pair.question_text)
                and _frozen_turn(reply, pair.reply_event, "assistant", "PEER_AGENT",
                                 pair.reply_text)):
            return None
        assert reply is not None
        if not all(span.verify(str(reply["text"])) for span in spans):
            return None
    return lanes


def _frozen_turn(turn: Mapping[str, Any] | None, event: str, author: str, trust: str,
                 text: str) -> bool:
    return (turn is not None and turn.get("event_id") == event
            and turn.get("author_kind") == author and turn.get("trust_tier") == trust
            and (turn.get("message_kind") or "text") == "text" and turn.get("text") == text
            and not hidden_turn(turn.get("message_kind") or "text",
                                turn.get("meta") if isinstance(turn.get("meta"), dict)
                                else None))


__all__ = [
    "LABEL",
    "MATCH",
    "MAX_PINS",
    "MAX_QUESTION_ROWS",
    "MAX_REPLY_HITS",
    "MAX_REPLY_VERIFY",
    "SPECIFIC_WORDS",
    "Lookup",
    "ReplyNote",
    "lookup",
    "question_text",
]
