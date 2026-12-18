"""Bind a reported fix to the open problem it resolves (``R1`` Project Fold).

A fix closes a mystery only when it is grounded on the *same problem*, never because both
statements share a source file, a weak anchor or a target id a model chose:

* **subject** -- the problem words of the fix (the text before its resolution cue: "the
  cache rebuild in src/cache.py" of "... was fixed by sorting rows") and of the mystery
  (before its open cue: "... is flaky") must share content words beyond paths and
  identifiers (Jaccard of the stemmed words ``>= 0.5``); when both name files or other
  anchors, they must share one (another file is another problem); the rest of both
  statements only ranks otherwise equal problems;
* **chronology** -- the fix's evidence may not be older than the evidence that opened the
  problem (a backfilled past fix never closes a more recent problem); with an unknown
  timestamp inside one conversation, the turn order decides;
* **scope** -- one project (the Fold is per project); unknown provenance only within the
  conversation that opened the problem;
* **confidence** -- the best binding must be unique: another open problem scoring within
  :data:`MARGIN` that is not the same issue makes the fix ambiguous, and the problem stays
  open (the fix is still folded as a decision);
* **reading** -- a statement that leaves the problem open ("not fixed by", "still flaky",
  "the root cause is unclear") or reports an outcome without a cause or fix ("turned out
  fine after the tests passed", "resolved by itself") is never a resolution.

Open mysteries carry their opening evidence in memory (:data:`OPENED_TS`,
:data:`OPENED_AT`, :data:`CONVS`), loaded by :func:`annotate` and kept by the Fold as it
opens new ones. Mysteries without these keys (older callers) are bound on subject only.
Everything here is pure except :func:`annotate`, which only reads the board.
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError
from aitopsy.pipeline.anchors import claim_anchors, norm
from aitopsy.pipeline.fold_index import norm_ts
from aitopsy.pipeline.fold_semantics import stem
from aitopsy.policy.injection import content_words

OPENED_TS = "opened_ts"  # earliest evidence timestamp of the problem
OPENED_AT = "opened_at"  # (conv_id, turn) of the evidence that opened it
CONVS = "convs"  # conversations of its evidence
MARGIN = 0.1
SAME_SUBJECT = 0.5
SAME_ISSUE = 0.8
RESOLVE_CUE = re.compile(
    r"(?i)\b(root cause|fixed by|resolved by|turned out|was caused by)\b")
OPEN_CUE = re.compile(
    r"(?i)(\?\s*$|\b(unclear|unknown cause|unexplained|mystery|not sure why|needs investigation"
    r"|flaky|intermittent(?:ly)?)\b)")
STILL_OPEN = re.compile(
    r"(?i)(\?\s*$|\b(?:unclear|unknown|unexplained|not sure why|needs? (?:more )?investigation"
    r"|still (?:flaky|failing|broken|happening|occurring|open|unresolved)"
    r"|(?:not|never|wasn't|isn't|was not|is not|hasn't been|has not been) (?:yet )?"
    r"(?:been )?(?:fixed|resolved|caused)|remains? (?:open|unresolved|flaky|unclear))\b)")
# An outcome without a cause or fix ("turned out fine after the tests passed", "resolved by
# itself") never binds a resolution: an adjacent pass is not a causal fix.
NO_CAUSE = re.compile(
    r"(?i)\b(?:turned out (?:to be )?(?:fine|ok|okay|alright|all right|well|good|"
    r"harmless|unrelated|a false alarm)|(?:fixed|resolved) (?:by )?itself|went away|"
    r"(?:fixed|resolved) by (?:a |the )?(?:retry|re-?run|re-?running|restart(?:ing)?)"
    r"(?: alone)?\b(?! (?:with|after|using|by)))")
# Problem/fix vocabulary that names no subject of its own.
_GENERIC = frozenset(stem(w) for w in (
    "was were is are be been being has have had during using used use out turned turn "  # noqa: SIM905
    "caused cause causes fixed fix fixes fixing resolved resolve resolves root flaky "
    "flakey intermittent intermittently unclear unknown unexplained mystery issue issues "
    "problem problems bug bugs error errors failure failures fail fails failing failed "
    "investigation needs need sure why by after before when while now still again "
    "sometimes occasionally randomly".split()))
_PATHISH = re.compile(r"[/\\.:`]|^-")


def _subject_text(text: str, cue: re.Pattern[str]) -> str:
    match = cue.search(text)
    return text[:match.start()] if match and match.start() > 0 else text


def _words(text: str) -> frozenset[str]:
    return frozenset(stem(w) for w in content_words(text) if not _PATHISH.search(w)) - _GENERIC


def _anchors(text: str) -> frozenset[str]:
    return frozenset(norm(a.strip("`")).rstrip(".,;:") for a in claim_anchors(text, ()))


@functools.lru_cache(maxsize=65536)
def subject(text: str, cue: re.Pattern[str]) -> tuple[frozenset[str], frozenset[str]]:
    """``(subject words, anchors)`` of the problem a statement is about."""
    head = _subject_text(text, cue)
    words = _words(head) or _words(text)
    return words, _anchors(head) or _anchors(text)


@functools.lru_cache(maxsize=65536)
def _whole(text: str) -> frozenset[str]:
    """Every content word of a statement (its conditions included), without paths."""
    return _words(text)


def is_resolution(claim: str) -> bool:
    """``claim`` reports a cause or fix (and does not leave the problem open)."""
    return (bool(RESOLVE_CUE.search(claim)) and not STILL_OPEN.search(claim)
            and not NO_CAUSE.search(claim))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def _where(row: Any) -> tuple[str, int] | None:
    try:
        ref = SpanRef.parse(str(_get(row, "span_ref") or ""))
    except AitopsyError:
        return None
    return ref.conv_id, ref.turn_start


def _in_time(cand: Any, mystery: Mapping[str, Any]) -> bool:
    """The fix's evidence is not older than the problem's (turn order in one chat)."""
    mine, opened = norm_ts(_get(cand, "ts")), _get(mystery, OPENED_TS)
    if mine and opened:
        return mine >= opened
    here, there = _where(cand), _get(mystery, OPENED_AT)
    if here and there and here[0] == there[0]:
        return here[1] >= int(there[1])
    return True  # nothing to compare: an unknown time never blocks on its own


def _in_scope(cand: Any, mystery: Mapping[str, Any], unknown: bool) -> bool:
    convs = _get(mystery, CONVS)
    return not (unknown and convs and _get(cand, "conv_id") not in convs)


def _score(fix: tuple[frozenset[str], frozenset[str]],
           problem: tuple[frozenset[str], frozenset[str]], fix_text: str,
           question: str) -> float | None:
    (words, anchors), (other_words, other_anchors) = fix, problem
    if anchors and other_anchors and not anchors & other_anchors:
        return None  # another file or location is another problem
    shared = words & other_words
    overlap = _jaccard(words, other_words)
    if not shared or overlap < SAME_SUBJECT:
        return None  # a common file or weak anchor alone binds nothing
    detail = _jaccard(_whole(fix_text), _whole(question))
    return overlap + 0.25 * detail + (0.05 if anchors & other_anchors else 0.0)


def same_issue(a: str, b: str) -> bool:
    """Two open questions describe the same problem (a repeated report, conditions too)."""
    _wa, aa = subject(a, OPEN_CUE)
    _wb, ab = subject(b, OPEN_CUE)
    return _jaccard(_whole(a), _whole(b)) >= SAME_ISSUE and not (aa and ab and not aa & ab)


def resolution_targets(cand: Any, mysteries: Sequence[Mapping[str, Any]], *,
                       unknown: bool = False) -> list[str]:
    """Open mysteries ``cand`` resolves: the unique best problem and its repeats, else ``[]``.

    ``unknown``: the project is an unknown-provenance compartment (one conversation).
    """
    claim = str(_get(cand, "claim") or "")
    if not is_resolution(claim):
        return []
    fix = subject(claim, RESOLVE_CUE)
    scored: list[tuple[float, int, Mapping[str, Any]]] = []
    for pos, mystery in enumerate(mysteries):
        if not _in_scope(cand, mystery, unknown) or not _in_time(cand, mystery):
            continue
        question = str(_get(mystery, "question") or "")
        got = _score(fix, subject(question, OPEN_CUE), claim, question)
        if got is not None:
            scored.append((got, pos, mystery))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], -item[1]))
    best = scored[0]
    best_q = str(_get(best[2], "question") or "")
    group = [best[2]]
    for score, _pos, mystery in scored[1:]:
        question = str(_get(mystery, "question") or "")
        if same_issue(best_q, question):
            group.append(mystery)
        elif score >= best[0] - MARGIN:
            return []  # two different problems fit about equally well: ambiguous
    return [str(m["mystery_id"]) for m in group]


def opened(rows: Iterable[Any]) -> dict[str, Any]:
    """The opening-evidence keys of a mystery minted from candidate ``rows``."""
    rows = list(rows)
    stamps = sorted(t for t in (norm_ts(_get(r, "ts")) for r in rows) if t)
    places = sorted(w for w in (_where(r) for r in rows) if w)
    convs = {str(_get(r, "conv_id")) for r in rows if _get(r, "conv_id")}
    return {OPENED_TS: stamps[0] if stamps else None,
            OPENED_AT: places[0] if places else None, CONVS: frozenset(convs)}


def annotate(conn: sqlite3.Connection, project: str, mysteries: list[dict[str, Any]]) -> None:
    """Attach the opening evidence of each open mystery (read-only, batched)."""
    wanted = {str(m["mystery_id"]) for m in mysteries}
    if not wanted:
        return
    feeds: dict[str, list[str]] = {}
    ids = sorted(wanted)
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        marks = ",".join("?" * len(chunk))
        for new_id, raw in conn.execute(
            f"SELECT new_id, payload_json FROM project_folds WHERE project_key = ? "
            f"AND op_kind = 'OPEN_MYSTERY' AND new_id IN ({marks})", (project, *chunk),
        ):
            try:
                cids = json.loads(raw or "{}").get("candidate_ids") or []
            except (ValueError, AttributeError):
                cids = []
            feeds[str(new_id)] = [str(c) for c in cids if c]
    rows: dict[str, Mapping[str, Any]] = {}
    cids = sorted({c for got in feeds.values() for c in got})
    for start in range(0, len(cids), 400):
        chunk = cids[start:start + 400]
        marks = ",".join("?" * len(chunk))
        for cid, conv, ts, ref in conn.execute(
            f"SELECT candidate_id, conv_id, ts, span_ref FROM candidates "
            f"WHERE candidate_id IN ({marks})", chunk,
        ):
            rows[str(cid)] = {"conv_id": conv, "ts": ts, "span_ref": ref}
    for mystery in mysteries:
        found = [rows[c] for c in feeds.get(str(mystery["mystery_id"]), []) if c in rows]
        if found:
            mystery.update(opened(found))
        else:
            mystery.setdefault(CONVS, _span_convs(mystery.get("span_refs_json")))


def _span_convs(raw: Any) -> frozenset[str]:
    try:
        refs = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return frozenset()
    out: set[str] = set()
    for ref in refs if isinstance(refs, list) else ():
        try:
            out.add(SpanRef.parse(str(ref)).conv_id)
        except AitopsyError:
            continue
    return frozenset(out)


__all__ = [
    "CONVS",
    "MARGIN",
    "OPENED_AT",
    "OPENED_TS",
    "annotate",
    "is_resolution",
    "opened",
    "resolution_targets",
    "same_issue",
    "subject",
]
