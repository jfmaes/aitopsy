"""In-memory active-decision index and compartment metadata for R1 Project Fold.

:class:`FoldIndex` keeps the active decisions of one project in recency order with their
cached :class:`~aitopsy.pipeline.fold_semantics.Signature` (one per bullet of a legacy
multi-bullet statement). :meth:`FoldIndex.related` returns, most recent first, every
decision that *could* be ``SAME``/``UPDATE`` related to a candidate, without looking at
unrelated decisions. Its lookup follows the exact contract of
:func:`~aitopsy.pipeline.fold_semantics.relation`: a related pair names the same subject,
so neither frame owns a non-glue word the other lacks (one *subject set*, the frame minus
every inflection of a generic verb in :data:`~aitopsy.pipeline.fold_semantics.GLUE`,
contains the other; ``relation`` is stricter still, as it reads a generic word used as a
noun or a lone new form as a subject word) and the frames' Jaccard, counting a generic verb
that stands in for another as one shared word, is at least
:data:`~aitopsy.pipeline.fold_semantics.SUBJECT_FLOOR`. Hence a bullet with the candidate's
subject set ``Q`` is

* found by exact lookup when its subject set equals ``Q``;
* a smaller subject set ``E`` (a strict subset of ``Q``) is posted under one of its own
  words (the rarest when it was added), so scanning the postings of ``Q``'s words finds
  it, and the Jaccard floor bounds ``|E|`` from below;
* a larger subject set (a strict superset of ``Q``) contains every word of ``Q``, so the
  postings of ``Q``'s rarest word hold it, and the Jaccard floor bounds its size;
* a glue-only candidate can only relate to bullets of a few subject words, which are
  looked up by size.

The bounds are exact (rational arithmetic, no cut-off): nothing that :func:`relation`
could match is skipped, and a project of many near-identical template statements that
differ in one identifier costs a few postings per candidate instead of a scan of every
decision. Explicit replacement cues also search shared anchors, and ``everything``
returns all decisions. Postings are copy-on-write, so :meth:`FoldIndex.clone` is cheap.

:class:`DecMeta` carries what compartment checks need: kind group, buckets, the decision's
floor lane, its source conversations (unknown-provenance compartments only relate within one
conversation), the latest evidence timestamp (an older restatement never supersedes a
newer decision) and whether a human typed any of its evidence (an assistant-only
statement never supersedes the operator's own instruction). Authorship is read from the
evidence each run froze (:class:`~aitopsy.pipeline.fold_checks.AuthorityReader`), never
from a later re-import alone; ``drift`` marks evidence whose authorship can no longer be
classified because its source changed, which is handled conservatively.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from aitopsy.domain.evidence import timestamp_key
from aitopsy.domain.policy import PrivacyLane
from aitopsy.pipeline.fold_semantics import GLUE, SUBJECT_FLOOR, Signature, bullets, signature
from aitopsy.policy.identity import identity_claim as _identity_claim
from aitopsy.policy.taint import is_unknown_compartment, lane_of

_FLOOR = SUBJECT_FLOOR
_EMPTY: frozenset[str] = frozenset()


@functools.lru_cache(maxsize=65536)
def identity_claim(text: str) -> bool:
    """Cached :func:`aitopsy.policy.identity.identity_claim` (pure on its text)."""
    return _identity_claim(text)


class DecMeta(NamedTuple):
    kind_group: str
    buckets: frozenset[str]
    floor: str | None = None
    convs: frozenset[str] = frozenset()
    last_ts: str | None = None
    human: bool | None = None  # evidence includes a human-typed turn (None: unknown)
    drift: bool = False  # some evidence's source changed and its author is unclassifiable


def as_meta(value: Any) -> DecMeta | None:
    """Normalize a legacy ``(kind_group, buckets)`` tuple or a :class:`DecMeta`."""
    if value is None:
        return None
    if isinstance(value, DecMeta):
        return value
    try:
        grp, buckets = value[0], value[1]
    except (TypeError, IndexError, KeyError):
        return None
    extra = tuple(value[2:7]) if len(value) > 2 else ()
    return DecMeta(str(grp or "synthesis"), frozenset(buckets or ()), *extra)


def norm_ts(value: Any) -> str | None:
    return timestamp_key(value)


def lane_rank(value: Any) -> int:
    return lane_of(value).rank if value else PrivacyLane.PRIVATE.rank


def subject_set(sig: Signature) -> frozenset[str]:
    """The non-glue frame words a related statement must include or be included in.

    Every form of a generic verb is set aside here, whether the statement uses it as a
    verb or not: the key only has to be implied by ``relation``, never to imply it.
    """
    return sig.frame - GLUE


def _bounds(subject: int, glue: int) -> tuple[int, int]:
    """Subject-set sizes a related bullet may have (strict subsets / strict supersets).

    With ``q`` subject words and ``g`` glue words in the candidate's frame, a bullet whose
    subject set ``E`` is a subset has ``|E| >= floor*q - (1-floor)*g``; a superset has
    ``|E| <= q/floor + g*(1/floor - 1)``, else the frames' Jaccard is below the floor.
    A swapped generic verb moves one word from each side's difference into the shared
    part, at most ``min(g, g')`` of them, so the Jaccard stays at most
    ``(|E| + g) / (q + g)`` (subsets) or ``(q + g) / (|E| + g)`` (supersets) and the
    bounds still hold.
    """
    low = math.ceil(_FLOOR * subject - (1 - _FLOOR) * glue)
    high = math.floor(subject / _FLOOR + glue * (1 / _FLOOR - 1))
    return low, high


class _Postings:
    """``key -> set of decision ids`` with copy-on-write sets (cheap :meth:`clone`)."""

    __slots__ = ("_map", "_own")

    def __init__(self) -> None:
        self._map: dict[Hashable, set[str]] = {}
        self._own: set[Hashable] = set()

    def get(self, key: Hashable) -> set[str] | frozenset[str]:
        """The decisions posted under ``key`` (read only)."""
        return self._map.get(key, _EMPTY)

    def size(self, key: Hashable) -> int:
        got = self._map.get(key)
        return len(got) if got is not None else 0

    def add(self, key: Hashable, did: str) -> None:
        got = self._map.get(key)
        if got is None:
            self._map[key] = {did}
            self._own.add(key)
        elif key in self._own:
            got.add(did)
        elif did not in got:
            self._map[key] = {*got, did}
            self._own.add(key)

    def discard(self, key: Hashable, did: str) -> None:
        got = self._map.get(key)
        if got is None or did not in got:
            return
        if len(got) == 1:
            del self._map[key]
            self._own.discard(key)
        elif key in self._own:
            got.discard(did)
        else:
            self._map[key] = got - {did}
            self._own.add(key)

    def clone(self) -> _Postings:
        twin = _Postings()
        twin._map = dict(self._map)
        self._own = set()  # the sets are shared now: both sides copy before writing
        return twin


class _Entry:
    __slots__ = ("canon", "did", "identity", "keys", "pos", "spans", "statement", "subs",
                 "tokens")

    def __init__(self, did: str, statement: str, pos: int, spans: Sequence[str]) -> None:
        self.did, self.statement, self.pos = did, statement, pos
        self.identity = identity_claim(statement)
        parts = bullets(statement)
        self.subs: tuple[Signature, ...] = tuple(signature(p) for p in parts)
        self.tokens: frozenset[str] = frozenset(
            t for s in self.subs for t in s.tokens)
        self.keys: tuple[frozenset[str], ...] = tuple(subject_set(s) for s in self.subs)
        self.canon: tuple[str | None, ...] = ()  # the word each subject set is posted under
        self.spans = tuple(spans) if len(self.subs) > 1 else ()

    def respanned(self, spans: tuple[str, ...]) -> _Entry:
        twin = object.__new__(_Entry)
        for name in _Entry.__slots__:
            setattr(twin, name, getattr(self, name))
        twin.spans = spans
        return twin


class FoldIndex:
    """Active decisions in recency order with a subject index (see the module docstring)."""

    def __init__(self, decisions: Iterable[Any] = ()) -> None:
        self._entries: dict[str, _Entry] = {}
        self._tokens = _Postings()  # frame word or anchor -> decisions (cues, supersets)
        self._exact = _Postings()  # subject set -> decisions
        self._canon = _Postings()  # one word of each subject set -> decisions (subsets)
        self._sizes = _Postings()  # subject-set size -> decisions (glue-only candidates)
        self._frameless: set[str] = set()
        self._next = 0
        for dec in decisions:
            self.add(str(_get(dec, "decision_id")), str(_get(dec, "statement") or ""),
                     _spans_of(dec))

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, did: object) -> bool:
        return did in self._entries

    def entry(self, did: str) -> _Entry | None:
        return self._entries.get(did)

    def add(self, did: str, statement: str, spans: Sequence[str] = ()) -> None:
        if did in self._entries:
            self.remove(did)
        entry = _Entry(did, statement, self._next, spans)
        self._next += 1
        canon: list[str | None] = []
        for key in entry.keys:
            word = min(key, key=lambda t: (self._tokens.size(t), t)) if key else None
            canon.append(word)
            if word is not None:
                self._canon.add(word, did)
            self._exact.add(key, did)
            self._sizes.add(len(key), did)
        entry.canon = tuple(canon)
        for tok in entry.tokens:
            self._tokens.add(tok, did)
        if any(not sub.frame for sub in entry.subs):
            self._frameless.add(did)
        self._entries[did] = entry

    def remove(self, did: str) -> None:
        entry = self._entries.pop(did, None)
        if entry is None:
            return
        self._frameless.discard(did)
        for key, word in zip(entry.keys, entry.canon, strict=True):
            self._exact.discard(key, did)
            self._sizes.discard(len(key), did)
            if word is not None:
                self._canon.discard(word, did)
        for tok in entry.tokens:
            self._tokens.discard(tok, did)

    def merge_spans(self, did: str, spans: Iterable[str]) -> None:
        """Record evidence a ``NOOP`` merged into ``did`` (copy-on-write: clones stay intact)."""
        entry = self._entries.get(did)
        if entry is None or len(entry.subs) < 2:
            return  # only a multi-fact rewrite carries its record's evidence forward
        merged = tuple(sorted({*entry.spans, *spans}))
        if merged != entry.spans:
            self._entries[did] = entry.respanned(merged)

    def clone(self) -> FoldIndex:
        twin = FoldIndex()
        twin._entries = dict(self._entries)
        twin._tokens = self._tokens.clone()
        twin._exact = self._exact.clone()
        twin._canon = self._canon.clone()
        twin._sizes = self._sizes.clone()
        twin._frameless = set(self._frameless)
        twin._next = self._next
        return twin

    def related(self, sig: Signature, *, cue: bool = False,
                cue_anchors: Iterable[str] = (), everything: bool = False) -> list[_Entry]:
        """Most-recent-first decisions that may be ``SAME``/``UPDATE`` (or cue) related.

        ``everything`` returns every decision (profile claims compare exactly, not by
        subject). ``cue`` adds decisions sharing an anchor of ``sig`` or ``cue_anchors``.
        """
        if everything:
            found = set(self._entries)
        else:
            found = self._subject_matches(sig)
            if cue:
                for tok in {*sig.anchors, *cue_anchors}:
                    found.update(self._tokens.get(tok))
        entries = [self._entries[d] for d in found if d in self._entries]
        entries.sort(key=lambda e: e.pos, reverse=True)
        return entries

    def _subject_matches(self, sig: Signature) -> set[str]:
        """Decisions with a bullet whose subject set may relate to ``sig`` (no others)."""
        if not sig.frame:
            return set(self._frameless)  # an empty frame relates only to empty frames
        subject = subject_set(sig)
        size = len(subject)
        low, high = _bounds(size, len(sig.frame) - size)
        found = set(self._exact.get(subject))
        if low <= 0:
            found.update(self._sizes.get(0))
        for word in subject:  # strict subsets, each posted under one of its own words
            for did in self._canon.get(word):
                if did not in found and any(
                        max(low, 1) <= len(key) < size and key < subject
                        for key in self._entries[did].keys):
                    found.add(did)
        if subject:  # strict supersets contain the rarest word of the subject set
            rare = min(subject, key=lambda t: (self._tokens.size(t), t))
            for did in self._tokens.get(rare):
                if did not in found and any(size < len(key) <= high and subject < key
                                            for key in self._entries[did].keys):
                    found.add(did)
        else:  # a glue-only frame relates only to bullets of a few subject words
            for count in range(1, high + 1):
                found.update(self._sizes.get(count))
        return found


def _get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def _spans_of(row: Any) -> list[str]:
    raw = _get(row, "span_refs_json")
    if isinstance(raw, str):
        try:
            got = json.loads(raw)
        except ValueError:
            return []
        return [str(s) for s in got] if isinstance(got, list) else []
    spans = _get(row, "span_refs")
    return [str(s) for s in spans] if isinstance(spans, list) else []


def compatible(meta: DecMeta | None, kind_group: str, bucket: str | None, project: str | None,
               conv: str | None) -> bool:
    """Same kind group and bucket; unknown provenance relates only within a conversation."""
    if meta is None:
        return True
    if meta.kind_group != kind_group:
        return False
    if bucket and meta.buckets and bucket not in meta.buckets:
        return False
    return not (is_unknown_compartment(project) and meta.convs and conv not in meta.convs)


__all__ = ["DecMeta", "FoldIndex", "as_meta", "compatible", "identity_claim", "lane_rank",
           "norm_ts", "subject_set"]
