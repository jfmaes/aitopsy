"""Project-scoped local search shared by ``aitopsy search`` and ``aitopsy_search_local``.

One read-only query engine, bound to one project compartment and a maximum lane:

* **canonical** -- synced, reviewed canonical documents of the bound project (exact
  compartment, owner-verified local copy) with a ``path``/``commit`` citation;
* **kb** -- compiled chat knowledge whose local copy the board proves is the current,
  delivered version, at its honest tier (see :mod:`aitopsy.mcp.knowledge`), cited by its
  SpanRefs, with ``citation_runs`` naming the run whose pinned version proves each one
  (``aitopsy show SPAN --run RUN --project KEY`` reopens it after its source changed);
* **projection** -- raw trusted (``human_typed``, visible prose) chat turns at their
  effective lane (a turn behind private knowledge, or a personal statement, is private),
  always ranked after answers and labeled ``current`` (cited by an active decision),
  ``unreviewed`` or ``historical`` (cited only by superseded decisions; ranked last, never
  above a known correction). A raw turn is listed only while the board records the same
  event -- id and full text digest -- at its position (one board snapshot per call), so a
  turn an interrupted import moved is never judged by another turn's labels or withdrawals,
  and never when it repeats the full text of a withdrawn turn of its conversation (or that
  conversation's withdrawn text cannot be proven: :mod:`aitopsy.evidence.withdrawn_repeats`).
  A raw hit is a whole turn, so a turn holding any part of the passage a suppressed decision
  or artifact cites -- the cited message itself or a whole-turn repeat of it -- is not
  listed either (:mod:`aitopsy.evidence.withdrawn_passages`); a separate excerpt of that
  message still reopens through its own citation with ``show``.

**Matching** uses search words (:func:`~aitopsy.embedding.fts5_bm25.search_terms`):
letters, digits and combining marks, so path and identifier components match on their
own ("item rollover" finds ``src/item_rollover.py``), non-ASCII words match on both
backends, and case and Latin diacritics are folded.

**Ranking.** Answers covering at least half as many informative query words as the best
one stay in the first band; within a band, reviewed canonical documents come first (a
canonical document keeps its precedence over chat when about as relevant), then
documents covering more query words, then those holding more of them on one line (an
exact set of terms on one line beats matches scattered over a broad summary), then an
adjacent run of them, then atomic documents before ``memory_map`` summaries, then the
stronger displayed tier, then BM25 over the ranked set. Ties break on source and id.

**Recorded replies.** For an explicitly ``private`` reader whose query is a whole question
the owner typed in this project, :mod:`aitopsy.mcp.next_reply` also finds the verified
notes citing the assistant reply recorded right after it (an exact lookup, never a
similarity search). They are listed after the leading answers that cover at least half of
the informative query words, and before any weaker answer and every raw turn (including the
question itself). Each carries ``"match": "next_reply"`` and says so in its snippet; it
keeps its own authority, status and citations. A note already among those leading answers
stays an ordinary match. Every other query is unchanged and does no extra work.

**Pages.** ``limit`` results start at ``offset``; ``next_offset`` is set when more exist.
Every bound (documents examined, matches ranked, verifications, raw rows scanned, recorded
replies examined) is reported in ``truncated`` instead of silently dropping answers.
Snippets start at the line holding the most query words and carry the answer's tier or the
raw turn's status. Suppressions, restrictions, policy and decision status are re-read on
every call; nothing is written.

**Evidence first.** Every result carries ``presentation`` and ``view`` (the primary reader
text). A canonical document or raw turn is itself the original (``"original"``; ``view`` is
its snippet). A compiled chat answer is ``"evidence_first"``: ``original`` holds the cited
characters of one of its own citations, a live typed turn judged by the rules ``show``
applies to it (:func:`_excerpt`; clipped visibly at :data:`EXCERPT_CHARS`), or, when none
can be shown safely here,
``text: null`` and the ``show`` command to open; ``review_aid`` marks its title, snippet
and categories as generated (and flags uncorroborated assistant output). ``view`` and
``snippet`` both put that original line first and the generated summary after
:data:`REVIEW_AID`; ``snippet`` keeps its exact opening tier label (and a recorded-reply
label), and ``snippet_truncated`` still describes the generated part (the excerpt's own
cut is ``original.truncated``). ``view``, ``original`` and ``presentation`` come first in
each result, so output printed in key order shows the original before the generated title.
Every other legacy field keeps its exact value.
"""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from typing import Any

from aitopsy.domain.artifact import MAX_VERBATIM_CHARS
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import fts5_match, search_terms
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_identity import board_snapshot
from aitopsy.mcp import next_reply
from aitopsy.mcp.guard import (
    HISTORICAL,
    DecisionLedger,
    EvidenceGuard,
    board_turn,
    hidden_turn,
    parse_ref,
    personal_turn,
    projected_turn_ok,
)
from aitopsy.mcp.knowledge import (
    MAX_SCAN,
    MAX_VERIFY,
    BoardCheck,
    Candidate,
    Doc,
    LocalStore,
    discover,
    local_stores,
    shown_tiers,
)
from aitopsy.mcp.spans import clip
from aitopsy.mcp.tools import MAX_OFFSET, ToolContext
from aitopsy.sinks.sqlite_kb import like_escape, permitted_lanes

SNIPPET_CHARS = 280
EXCERPT_CHARS = MAX_VERBATIM_CHARS
REVIEW_AID = "[review aid: generated summary, not the original words] "
TITLE_CHARS = 160
PAGE = 50
_LANES = {lane.value: lane for lane in PrivacyLane}
_TIER = {"canonical": 0, "kb": 1}
_SUMMARY_KINDS = frozenset({"memory_map"})
_TIER_ORDER = ("canonical_doc", "human_verified", "chat_extract", "assistant_uncorroborated")
_K1, _B = 1.2, 0.75
STOPWORDS = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "should", "that", "the", "this", "to",
    "use", "was", "we", "what", "when", "where", "which", "who", "why", "will", "with", "you",
))

Hit = dict[str, Any]


def informative(query: str) -> list[str]:
    """Distinct folded query words without stop words (all words if only those)."""
    terms = list(dict.fromkeys(search_terms(query)))
    kept = [t for t in terms if t not in STOPWORDS and len(t) > 1]
    return kept or terms


def _content_lines(text: str) -> list[str]:
    """Readable lines: no fences, provenance stamps, rules, headings or ref bullets."""
    out: list[str] = []
    fenced = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if (not line or line.startswith(("[Provenance:", "#")) or line == "---"
                or (line.startswith("- `") and line.endswith("`"))):
            continue
        if line not in out:
            out.append(line)
    return out


def _rank_lines(title: str, text: str) -> list[str]:
    """Lines that carry meaning for ranking: the title, headings and content (no stamps)."""
    out = [title] if title else []
    fenced = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if (not line or line.startswith("[Provenance:") or line == "---"
                or (line.startswith("- `") and line.endswith("`"))):
            continue
        out.append(line)
    return out


def snippet(title: str, text: str, terms: list[str] | set[str],
            width: int = SNIPPET_CHARS) -> str:
    """The content line holding the most query words, plus what follows (bounded)."""
    wanted = set(terms)
    lines = _content_lines(text) or [title]
    best, start = 0, 0
    for i, line in enumerate(lines):
        found = len(wanted & set(search_terms(line)))
        if found > best:
            best, start = found, i
    picked, size = [], 0
    for line in lines[start:]:
        picked.append(line)
        size += len(line) + 1
        if size > width + 1:
            break
    return " ".join(picked)


def _adjacent(tokens: list[str], order: list[str]) -> bool:
    n = len(order)
    if n < 2:
        return False
    return any(tokens[i:i + n] == order for i in range(len(tokens) - n + 1))


def _tier_rank(title: str, text: str) -> int:
    shown = shown_tiers(title, text)
    return min((_TIER_ORDER.index(t) for t in shown if t in _TIER_ORDER),
               default=len(_TIER_ORDER))


def rank_docs(docs: list[Doc], query: str) -> list[Doc]:
    """Discovered answers in ranking order (see the module documentation)."""
    if not docs:
        return []
    order = informative(query)
    terms = set(order)
    feats: list[tuple[int, int, int, Counter[str], int]] = []
    df: Counter[str] = Counter()
    for doc in docs:
        tokens: list[str] = []
        line_best, adjacent = 0, 0
        for line in _rank_lines(doc.title, doc.text):
            words = search_terms(line)
            tokens.extend(words)
            hit = len(terms & set(words))
            line_best = max(line_best, hit)
            if not adjacent and hit == len(terms) and _adjacent(words, order):
                adjacent = 1
        tf = Counter(t for t in tokens if t in terms)
        df.update(tf.keys())
        feats.append((len(tf), line_best, adjacent, tf, len(tokens)))
    n = len(docs)
    avgdl = (sum(f[4] for f in feats) / n) or 1.0
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms}
    best = max(f[0] for f in feats) or 1

    def bm25(i: int) -> float:
        _cover, _line, _adj, tf, dl = feats[i]
        norm = _K1 * (1 - _B + _B * dl / avgdl)
        return sum(idf[t] * c * (_K1 + 1) / (c + norm) for t, c in tf.items())

    def key(i: int) -> tuple[Any, ...]:
        doc = docs[i]
        cover, line_best, adjacent, _tf, _dl = feats[i]
        return (cover * 2 < best, _TIER.get(doc.source, 9), -cover, -line_best, -adjacent,
                doc.kind in _SUMMARY_KINDS, _tier_rank(doc.title, doc.text),
                -round(bm25(i), 9), doc.source, doc.id)

    return [docs[i] for i in sorted(range(len(docs)), key=key)]


def projection_hits(ctx: ToolContext, guard: EvidenceGuard, ledger: DecisionLedger,
                    query: str, want: int, info: dict[str, Any] | None = None) -> list[Hit]:
    """Visible trusted raw turns of the bound project and lane (bounded, paged past blocks).

    Raw visibility is judged on the complete turn: only human-typed prose with no hidden,
    ``meta`` or truncated status is searched, and a personal statement or denial needs a
    ``private`` reader. ``current``/``unreviewed`` turns come first, ``historical`` last.
    """
    proj, board = ctx.projection, ctx.board
    if proj is None:
        return []
    lanes = permitted_lanes(ctx.binding.max_lane)
    pcols = {str(r[1]) for r in proj.execute("PRAGMA table_info(projection_turns)")}
    kind = "t.message_kind" if "message_kind" in pcols else "'text'"
    scope = (f"t.project_id = ? AND t.privacy_lane IN ({','.join('?' for _ in lanes)}) "
             f"AND t.author_kind = 'human_typed' AND {kind} IN ('text', 'code', 'diff')")
    cols = (f"t.conv_id, t.turn_index, t.span_ref, t.privacy_lane, t.text, {kind} AS kind, "
            "t.event_id")
    match = fts5_match(query)
    if not match:
        return []
    sql = (f"SELECT {cols} FROM projection_fts JOIN projection_turns t ON t.rowid = "
           f"projection_fts.rowid WHERE projection_fts MATCH ? AND {scope} ORDER BY "
           "bm25(projection_fts), t.conv_id, t.turn_index LIMIT ? OFFSET ?")
    head: tuple[Any, ...] = (match, ctx.binding.project_key, *lanes)
    try:
        proj.execute(sql, (*head, 1, 0)).fetchall()
    except sqlite3.OperationalError:  # no FTS5 in this build: escaped LIKE per term
        terms = informative(query)
        likes = " OR ".join("t.text LIKE ? ESCAPE '\\'" for _ in terms)
        sql = (f"SELECT {cols} FROM projection_turns t WHERE ({likes}) AND {scope} "
               "ORDER BY t.conv_id, t.turn_index LIMIT ? OFFSET ?")
        head = (*[f"%{like_escape(t)}%" for t in terms], ctx.binding.project_key, *lanes)
    current: list[Hit] = []
    historical: list[Hit] = []
    private_reader = ctx.binding.max_lane is PrivacyLane.PRIVATE
    scanned = 0
    for offset in range(0, MAX_SCAN, PAGE):
        try:
            rows = proj.execute(sql, (*head, PAGE, offset)).fetchall()
        except sqlite3.Error:
            break
        for r in rows:
            scanned += 1
            conv, turn, ref = str(r["conv_id"]), int(r["turn_index"]), str(r["span_ref"])
            lane = _LANES.get(str(r["privacy_lane"]))
            if lane is None or guard.index.blocks_ref(ref) or guard.turns_blocked(
                conv, turn, turn
            ) or guard.conversation_blocked(board, conv) or guard.ref_blocked(board, ref):
                continue  # ref_blocked: also a same-chat repeat of withdrawn text
            ev = board_turn(board, conv, turn)
            if (ev is None or not projected_turn_ok(ev, r["event_id"], r["text"])  # same event
                    or ev["author_kind"] != "human_typed"
                    or ev["trust_tier"] != "TRUSTED_USER"
                    or hidden_turn(r["kind"]) or hidden_turn(ev["message_kind"], ev["meta_json"])):
                continue
            text = str(r["text"])
            if board is not None and guard.passages(board, conv).holds(turn, text):
                continue  # the whole turn holds (part of) a suppressed citation's passage
            lane = guard.projected_lane(board, conv, lane)  # never laxer than the board's
            lane = ledger.effective(conv, turn, turn, lane)  # private knowledge stays private
            if personal_turn(text):
                if not private_reader:
                    continue
                lane = PrivacyLane.PRIVATE
            if lane.rank > ctx.binding.max_lane.rank:
                continue
            status = ledger.status(conv, turn, turn)
            hit = {"source": "projection", "id": ref, "title": f"turn {turn}", "text": text,
                   "span_ref": ref, "lane": lane, "status": status, "authority": "raw_chat",
                   "kind": "chat_turn", "citations": [ref]}
            (historical if status == HISTORICAL else current).append(hit)
            if len(current) >= want:
                return current
        if len(rows) < PAGE:
            return current + historical
    if info is not None and scanned >= MAX_SCAN:
        info.setdefault("truncated", []).append("raw_chat")
    return current + historical


def answer_hit(c: Candidate) -> Hit:
    """The internal hit of one verified answer (shared by search and ``--browse``)."""
    hit: Hit = {"source": c.source, "id": c.id, "title": c.title, "text": c.text,
                "span_ref": c.citations[0] if c.source == "kb" and c.citations else None,
                "lane": c.lane, "status": "current", "authority": c.authority,
                "kind": c.kind, "citations": list(c.citations)}
    if c.citation is not None:
        hit["citation"] = dict(c.citation)
    if c.regraded:
        hit["label_regraded"] = True
    if c.runs:  # the run whose pinned version proves each citation (``show --run``)
        hit["citation_runs"] = {ref: run for ref, run in c.runs.items() if ref in c.citations}
    return hit


def stores_of(ctx: ToolContext) -> tuple[LocalStore, ...]:
    """The configured local stores a request may read (never a remote destination)."""
    if ctx.stores:
        return ctx.stores
    if ctx.kb_paths:  # embedding callers that only name SQLite files
        return tuple(LocalStore("sqlite", p) for p in ctx.kb_paths)
    return local_stores(ctx.paths, ctx.config)


def run_search(ctx: ToolContext, query: str, limit: int, offset: int = 0
               ) -> tuple[list[Hit], dict[str, Any]]:
    """One page of ranked hits (internal shape) plus diagnostics for the CLI.

    The board is read through one snapshot: the withdrawals loaded first and every event a
    raw turn is checked against later come from the same commit, even while an import runs.
    """
    board = ctx.board
    info: dict[str, Any] = {"withheld": {}, "notes": {}, "legacy_canonical": 0,
                            "truncated": [], "next_offset": None}
    offset = max(0, min(int(offset), MAX_OFFSET))
    if board is None:
        return [], info  # without the board no suppression can be honored: serve nothing
    with board_snapshot(board):
        return _page(ctx, board, query, limit, offset, info)


def _page(ctx: ToolContext, board: sqlite3.Connection, query: str, limit: int, offset: int,
          info: dict[str, Any]) -> tuple[list[Hit], dict[str, Any]]:
    guard = EvidenceGuard.load(board, ctx.config, ctx.binding.project_key)
    guard.projection = ctx.projection  # proves withdrawn text for same-chat repeats
    if guard.project_blocked():
        return [], info
    ledger = DecisionLedger.load(board, ctx.binding.project_key, ctx.config)
    check = BoardCheck(board, guard, ledger, ctx.binding.project_key, ctx.binding.max_lane,
                       ctx.paths, projection=ctx.projection, config=ctx.config,
                       stores=stores_of(ctx))
    want = offset + limit + 1
    question = next_reply.question_text(query, ctx.binding.max_lane)  # no I/O
    answers: list[Hit] = []
    try:
        found = discover(check, informative(query))
        info["truncated"].extend(found.truncated)
        budget = want + MAX_VERIFY
        for doc in rank_docs(found.docs, query):
            if len(answers) >= want:
                break
            if check.attempts >= budget:
                info["truncated"].append("verify")
                break
            cand = check.verify(doc)
            if cand is not None:
                answers.append(answer_hit(cand))
        info["withheld"] = dict(sorted(check.withheld.items()))
        info["notes"] = dict(sorted(check.notes.items()))
        info["legacy_canonical"] = check.legacy_canonical()
        if question is not None:  # the counts above stay those of ordinary search
            answers = _with_replies(check, question, query, answers, info)
    finally:
        check.close()
    raw: list[Hit] = []
    if len(answers) < want:
        raw = projection_hits(ctx, guard, ledger, query, want - len(answers), info)
    combined = [*answers, *raw]
    if len(combined) > offset + limit:
        info["next_offset"] = offset + limit
    page = combined[offset:offset + limit]
    attach_originals(ctx, guard, ledger, page, query)  # inside the same board snapshot
    return page, info


def _covers_half(hit: Hit, terms: set[str]) -> bool:
    """The answer holds at least half of the informative query words (the ranking's lines)."""
    words: set[str] = set()
    for line in _rank_lines(hit["title"], hit["text"]):
        words.update(search_terms(line))
    return len(terms & words) * 2 >= len(terms)


def _with_replies(check: BoardCheck, question: str, query: str, answers: list[Hit],
                  info: dict[str, Any]) -> list[Hit]:
    """``answers`` with the notes citing the reply recorded after ``question`` placed after
    the leading answers covering half of the informative words, before every other one.

    The split is a prefix of the ranked answers, so it is the same on every page. A note
    among those leading answers stays an ordinary match; a later ordinary copy of a
    recorded-reply note is dropped (no id is listed twice).
    """
    terms = set(informative(query))
    lead = 0
    while lead < len(answers) and _covers_half(answers[lead], terms):
        lead += 1
    words = sum(1 for t in terms if t not in STOPWORDS and len(t) > 1)
    found = next_reply.lookup(check, question, informative_words=words,
                              skip=frozenset(str(h["id"]) for h in answers[:lead]))
    if found.truncated:
        info["truncated"].append(next_reply.MATCH)
    replies: list[Hit] = []
    for note in found.notes:
        hit = answer_hit(note.candidate)
        hit["lane"] = note.lane  # the note's lane joined with the question turn's
        hit["match"] = next_reply.MATCH
        replies.append(hit)
    moved = {h["id"] for h in replies}
    return [*answers[:lead], *replies, *(h for h in answers[lead:] if h["id"] not in moved)]


def attach_originals(ctx: ToolContext, guard: EvidenceGuard, ledger: DecisionLedger,
                     hits: list[Hit], query: str) -> None:
    """Give each verified chat answer on a page one original excerpt (in place).

    Judged with the request's own ``guard`` and ``ledger`` (one suppression snapshot and
    one withdrawn-repeat proof per conversation per request) by :func:`_excerpt`. The
    citation holding the most query words wins; with none, :func:`present` names the
    citation to open instead.
    """
    terms = set(informative(query)) if query.strip() else set()
    for hit in hits:
        if hit["source"] != "kb":
            continue
        best: tuple[int, str, str] | None = None
        for ref in hit["citations"]:
            try:
                text = _excerpt(ctx, guard, ledger, ref, hit["lane"])
            except (AitopsyError, sqlite3.Error, ValueError, KeyError, TypeError):
                text = None
            if text is None:
                continue
            found = len(terms & set(search_terms(text)))
            if best is None or found > best[0]:
                best = (found, ref, text)
            if found == len(terms):
                break
        hit["original"] = ({"span_ref": best[1], "text": best[2], "author_kind": "human_typed"}
                           if best is not None else
                           {"text": None, "project_key": ctx.binding.project_key})


def _excerpt(ctx: ToolContext, guard: EvidenceGuard, ledger: DecisionLedger, ref: str,
             lane: PrivacyLane) -> str | None:
    """The cited characters of one live, trusted, typed turn this answer may show, else
    ``None``.

    The rules ``aitopsy show`` applies to a central turn, judged on the complete turn:
    the bound project's own conversation, not suppressed, restricted or a same-chat repeat
    of withdrawn text, overlapping no suppressed citation's passage; the live projected row
    is the board's event at its position and still holds the cited text (a version only a
    run pin keeps is not shown here); ``human_typed`` and ``TRUSTED_USER``, visible prose;
    a personal statement only for a ``private`` reader. Its effective lane (own, the
    board's record and the decisions citing it) must be no stricter than the answer's
    ``lane``, so an excerpt never widens a result. Single-turn citations only.
    """
    board, proj, key = ctx.board, ctx.projection, ctx.binding.project_key
    span = parse_ref(ref)
    if (span is None or board is None or proj is None or span.turn_start != span.turn_end
            or guard.project_blocked() or guard.ref_blocked(board, ref)
            or guard.conversation_project(board, span.conv_id) != key):
        return None
    conv, turn = span.conv_id, span.turn_start
    pcols = {str(r[1]) for r in proj.execute("PRAGMA table_info(projection_turns)")}
    kind = "message_kind" if "message_kind" in pcols else "'text'"
    row = proj.execute(
        f"SELECT event_id, project_id, privacy_lane, author_kind, text, {kind} AS kind "
        "FROM projection_turns WHERE conv_id = ? AND turn_index = ?", (conv, turn)).fetchone()
    if row is None or (row["project_id"] or None) != key:
        return None
    text = str(row["text"])
    ev = board_turn(board, conv, turn)
    if (not span.verify(text) or ev is None or not projected_turn_ok(ev, row["event_id"], text)
            or row["author_kind"] != "human_typed" or ev["author_kind"] != "human_typed"
            or ev["trust_tier"] != "TRUSTED_USER" or hidden_turn(row["kind"])
            or hidden_turn(ev["message_kind"], ev["meta_json"])
            or guard.passages(board, conv).overlaps(span, [text])):
        return None
    own = _LANES.get(str(row["privacy_lane"]))
    if own is None:
        return None
    shown = ledger.effective(conv, turn, turn, guard.projected_lane(board, conv, own), ref=span)
    if personal_turn(text):
        if ctx.binding.max_lane is not PrivacyLane.PRIVATE:
            return None
        shown = PrivacyLane.PRIVATE
    if shown.rank > lane.rank or shown.rank > ctx.binding.max_lane.rank:
        return None
    excerpt = text[span.char_start:span.char_end]
    return excerpt if excerpt.strip() else None


def _original(h: Hit) -> dict[str, Any]:
    """The answer's original excerpt (clipped visibly), else the citation to open."""
    found = h.get("original")
    if found is not None and isinstance(found.get("text"), str):
        text, clipped = clip(found["text"], EXCERPT_CHARS)
        if clipped:
            text = text[:-1].rstrip() + "…"
        return {"span_ref": found["span_ref"], "text": text, "truncated": clipped,
                "author_kind": found.get("author_kind", "human_typed")}
    ref = h["citations"][0] if h["citations"] else None
    out: dict[str, Any] = {"span_ref": ref, "text": None,
                           "open": f"aitopsy show {ref}" if ref else None}
    run = (h.get("citation_runs") or {}).get(ref)
    project = (found or {}).get("project_key")
    if run and project:  # the version that run froze (``show --run``)
        out["open_run"] = f"aitopsy show {ref} --run {run} --project {project}"
    return out


def _review_aid(h: Hit) -> dict[str, Any]:
    """Machine label: the note's title, summary and categories were generated."""
    assistant = h["authority"] == "assistant_uncorroborated"
    label = ("generated title, summary and categories: a review aid, not the original words"
             + ("; uncorroborated assistant output" if assistant else ""))
    fields = ["title", "snippet", "kind", *(["bucket"] if "bucket" in h else [])]
    return {"generated": True, "label": label, "fields": fields,
            "authority": h["authority"], "assistant_uncorroborated": assistant}


def _label(h: Hit) -> str:
    if h["source"] == "projection":
        return f"[{h['status']} raw chat] "
    if h.get("match") == next_reply.MATCH:
        return f"[{h['authority']}] [{next_reply.LABEL}] "
    return f"[{h['authority']}] "


def present(hits: list[Hit], query: str) -> list[dict[str, Any]]:
    terms = informative(query)
    out = []
    for h in hits:
        # A supported sentence can end with an essential condition. Give a
        # verified note room for the whole sentence in addition to the label.
        label = _label(h)
        width = MAX_VERBATIM_CHARS if h["source"] == "kb" else SNIPPET_CHARS - len(label)
        text = label + snippet(h["title"], h["text"], terms, width)
        summary, clipped = clip(text, width + len(label))
        if clipped:
            if h["source"] != "kb":
                summary = summary[:-1]
            summary = summary.rstrip() + "…"
        item: dict[str, Any] = {}
        if h["source"] == "kb":  # evidence first: the original excerpt, then the aid
            original = _original(h)
            if original["text"] is not None:
                head = f"[original excerpt {original['span_ref']}] {original['text']}"
            elif original["open"] is not None:
                head = f"[original not shown here: open citation] {original['open']}"
            else:
                head = "[original not shown here: no citation]"
            # inserted first, so a renderer in insertion order shows the original first
            item.update(view=f"{head}\n{REVIEW_AID}{summary}", original=original,
                        presentation="evidence_first")
            if original["span_ref"] is not None:  # the opening tier label stays first
                summary = f"{label}{head}\n{REVIEW_AID}{summary[len(label):]}"
        item.update({"source": h["source"], "id": h["id"],
                     "title": clip(h["title"], TITLE_CHARS)[0],
                     "snippet": summary,
                     "span_ref": h["span_ref"], "status": h["status"],
                     "authority": h["authority"], "kind": h["kind"],
                     "citations": list(h["citations"]), "privacy_lane": h["lane"].value})
        if clipped:
            item["snippet_truncated"] = True
        if "citation" in h:
            item["citation"] = h["citation"]
        if h.get("label_regraded"):
            item["label_regraded"] = True
        if h.get("citation_runs"):
            item["citation_runs"] = dict(h["citation_runs"])
        if h.get("match"):  # a note found through the reply recorded after the question
            item["match"] = h["match"]
        if "bucket" in h:  # browse results only: query search and MCP output are unchanged
            item["bucket"] = h["bucket"]
        if h["source"] == "kb":  # generated title, summary and categories: a review aid
            item["review_aid"] = _review_aid(h)
        else:  # a canonical document or a raw turn is itself the original
            item.update(presentation="original", view=summary)
        out.append(item)
    return out


def search_local(ctx: ToolContext, query: str, limit: int, offset: int = 0
                 ) -> tuple[dict[str, Any], PrivacyLane]:
    hits, info = run_search(ctx, query, limit, offset)
    results = present(hits, query)
    lane = PrivacyLane.strictest(*(h["lane"] for h in hits)) if hits else PrivacyLane.CLOUD
    payload: dict[str, Any] = {"results": results, "count": len(results)}
    if info.get("next_offset") is not None:
        payload["next_offset"] = info["next_offset"]
    if info.get("truncated"):
        payload["truncated"] = sorted(set(info["truncated"]))
    return payload, lane


__all__ = ["MAX_OFFSET", "REVIEW_AID", "SNIPPET_CHARS", "answer_hit", "attach_originals",
           "informative", "present",
           "projection_hits", "rank_docs", "run_search", "search_local", "snippet", "stores_of"]
