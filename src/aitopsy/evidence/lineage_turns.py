"""Message-level identity: one ``CanonicalEvent`` per *proven* physical turn.

Observations of one planned session (:mod:`.lineage_links`) are joined only when they are
proven copies of the same turn. The *copy identity* of an observation is

* its author class -- humans share one class (typed vs pasted is a trust label, not an
  identity), tool calls and tool results never share one, reasoning is its own class;
* its visibility -- a hidden / metadata copy never joins visible prose, so hidden material
  can neither obscure an eligible visible copy nor taint its authorship;
* its *case-sensitive* text up to formatting (Unicode NFC, line endings and whitespace
  runs only), so a renamed ``Cache.py``, a changed number or an added negation is a
  different turn;
* the real command of a tool call (on a tool result the bound command must not conflict).

Equal identities pair by their ``nth`` repetition inside each source, so repeated turns of
one source (``continue`` ... ``continue``) keep their own positions. A native message id
pairs copies only when their identities agree -- a reused id with other content is
distinct evidence, never an identity-only alias. Inside one identity, copies whose typed
status conflicts (an explicit ``exit_code``/``is_error``/``truncated``/``tool_status``
value differs) stay apart, and two tool uses with different call/result ids join only
when their status is identical, so one use never inherits another use's outcome. Unstable
transport ids alone never split an otherwise identical record.

Sessions joined by an explicit ``wrapper`` link additionally fold a drifted wrapper turn
onto the native turn at the same per-class ordinal, but only when the drift is proven
harmless: formatting only, a short constant tag the wrapper adds to every one of its turns
(proven by at least two of its pairs, see :func:`decoration`), or a shorter mirror (a
proper prefix of at least :data:`MIRROR_MIN_CHARS` characters, so nothing the wrapper
says is lost).

A merged event takes the preferred store's text and ids, but is never more trusted than
its least trusted human copy and keeps any explicit failure (``error`` kind). Event ids
keep the historical derivation (session, coarse bucket, case-folded text key, ordinal)
whenever no stricter split happened; split copies get deterministic, distinct ids.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    MessageKind,
    Occurrence,
    timestamp_key,
)
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.evidence.lineage_proof import STORE_PRECEDENCE

MIRROR_MIN_CHARS = 16  # shortest wrapper text accepted as a truncated mirror of a turn
DECORATION_MAX_CHARS = 64  # longest constant wrapper tag treated as presentation
_Identity = tuple[str, str, str, str]


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def text_key(text: str) -> str:
    """Historical case-folded text key (event id derivation only, never a copy proof)."""
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()[:32]


def copy_text(text: str) -> str:
    """Formatting-insensitive but case- and content-sensitive text of one turn."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def author_bucket(author: AuthorKind) -> str:
    """Historical coarse author bucket (event id derivation only)."""
    if author.is_human:
        return "human"
    if author in (AuthorKind.TOOL_CALL, AuthorKind.TOOL_RESULT):
        return "tool"
    return author.value


def copy_class(author: AuthorKind, kind: MessageKind) -> str:
    """Author class of the copy identity: tool calls and tool results never pair."""
    if kind is MessageKind.THINKING:
        return "assistant_thinking"
    return "human" if author.is_human else author.value


@dataclass(frozen=True, slots=True)
class ObservedTurn:
    """One adapter observation of a turn plus its cross-store join keys."""

    occurrence: Occurrence
    store_kind: str
    author: AuthorKind
    text: str
    position: int
    kind: MessageKind = MessageKind.TEXT
    ts: str | None = None
    provider_session_id: str | None = None
    native_message_id: str | None = None
    delegation_id: str | None = None
    parent_message_id: str | None = None
    link_key: str | None = None  # planned session (explicit links / trusted shared ids)
    command: str | None = None  # real command bound to a tool call (sanitized)
    status: tuple[tuple[str, Any], ...] = ()  # typed material status, sorted items
    tool_ids: tuple[tuple[str, str], ...] = ()  # call/result transport ids, sorted items

    @property
    def session_key(self) -> str:
        if self.link_key:
            return self.link_key
        if is_untrusted_store(self.store_kind):
            return self.occurrence.conv_id  # exports never join on claimed session ids
        return self.provider_session_id or self.delegation_id or self.occurrence.conv_id


@dataclass(frozen=True, slots=True)
class Edge:
    src_id: str
    dst_id: str
    kind: str  # one of the ``edges.kind`` CHECK values


@dataclass(slots=True)
class LineageResult:
    events: dict[str, list[CanonicalEvent]] = field(default_factory=dict)
    conv_map: dict[str, str] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    primary: dict[str, str] = field(default_factory=dict)  # event id -> preferred occurrence

    def all_events(self) -> list[CanonicalEvent]:
        return [e for conv in sorted(self.events) for e in self.events[conv]]


def obs_bucket(obs: ObservedTurn) -> str:
    return "assistant_thinking" if obs.kind is MessageKind.THINKING else author_bucket(obs.author)


def precedence(obs: ObservedTurn) -> tuple[int, str, int]:
    return (STORE_PRECEDENCE.get(obs.store_kind, 2), obs.occurrence.occurrence_id, obs.position)


def _texts(text: str) -> tuple[str, str]:
    """``(copy text, historical text key)`` from one whitespace split of ``text``."""
    flat = " ".join(text.split())
    copy = flat if flat.isascii() else unicodedata.normalize("NFC", flat)
    legacy = hashlib.sha256(flat.lower().encode("utf-8")).hexdigest()[:32]
    return copy, legacy


def _identity(obs: ObservedTurn, copy: str) -> _Identity:
    visibility = "meta" if obs.kind is MessageKind.META else "visible"
    digest = hashlib.blake2b(copy.encode("utf-8"), digest_size=16).hexdigest()
    cls = copy_class(obs.author, obs.kind)
    # A call *is* its command; on any other turn the command is bound metadata (below).
    return (cls, visibility, digest, (obs.command or "") if cls == "tool_call" else "")


def identity(obs: ObservedTurn) -> _Identity:
    return _identity(obs, copy_text(obs.text))


def compatible(a: ObservedTurn, b: ObservedTurn) -> bool:
    """No conflicting command or typed status; other tool ids only for an identical status."""
    if a.command and b.command and a.command != b.command:
        return False  # a result bound to another command is another tool use
    sa, sb = dict(a.status), dict(b.status)
    if any(sa[k] != sb[k] for k in sa.keys() & sb.keys()):
        return False
    ia, ib = dict(a.tool_ids), dict(b.tool_ids)
    return sa == sb or not any(ia[k] != ib[k] for k in ia.keys() & ib.keys())


def decoration(pairs: list[tuple[str, str]], texts: list[str]) -> tuple[str, str]:
    """A wrapper decoration proven by its own pairs: ``(prefix, suffix)`` or empty.

    ``pairs`` are ``(wrapper copy text, reference copy text)`` drift candidates, ``texts``
    every copy text the wrapper holds in the session. A prefix (suffix) qualifies only
    when at least two pairs differ from the reference by exactly that added prefix
    (suffix), every one of the wrapper's turns carries it, and it is at most
    :data:`DECORATION_MAX_CHARS` long -- a constant presentation tag, never content.
    """
    heads: dict[str, int] = defaultdict(int)
    tails: dict[str, int] = defaultdict(int)
    for alias, ref in pairs:
        if len(alias) > len(ref) and alias.endswith(ref):
            heads[alias[: len(alias) - len(ref)]] += 1
        elif len(alias) > len(ref) and alias.startswith(ref):
            tails[alias[len(ref):]] += 1

    def pick(found: dict[str, int], holds: Any) -> str:
        for cand, seen in sorted(found.items(), key=lambda kv: (-kv[1], kv[0])):
            if seen >= 2 and len(cand) <= DECORATION_MAX_CHARS and all(holds(t, cand)
                                                                         for t in texts):
                return cand
        return ""

    return (pick(heads, lambda t, c: t.startswith(c) and len(t) > len(c)),
            pick(tails, lambda t, c: t.endswith(c) and len(t) > len(c)))


def mirrors(alias: str, ref: str, deco: tuple[str, str] = ("", "")) -> bool:
    """``alias`` (copy text) is a proven harmless drift of ``ref`` (copy text)."""
    if alias == ref:
        return True
    prefix, suffix = deco
    if (prefix or suffix) and alias.startswith(prefix) and alias.endswith(suffix):
        alias = alias[len(prefix): len(alias) - len(suffix)]
        if alias == ref:
            return True
    return MIRROR_MIN_CHARS <= len(alias) < len(ref) and ref.startswith(alias)


class _Collapse:
    """Index-based grouping state for one :func:`collapse_occurrences` call."""

    def __init__(self, observations: Iterable[ObservedTurn]) -> None:
        self.obs = sorted(observations,
                          key=lambda o: (o.session_key, o.occurrence.conv_id, o.position))
        self.copies: list[str] = []
        self.tkeys: list[str] = []
        self.ident: list[_Identity] = []
        for o in self.obs:
            copy, tkey = _texts(o.text)
            self.copies.append(copy)
            self.tkeys.append(tkey)
            self.ident.append(_identity(o, copy))
        self.legacy: list[str] = []
        self.groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        self.founder: dict[tuple[Any, ...], int] = {}  # first observation of each group

    def conv(self, idx: int) -> str:
        return self.obs[idx].occurrence.conv_id

    def group(self) -> None:
        legacy_nth: dict[tuple[str, str, str, str], int] = defaultdict(int)
        strict_nth: dict[tuple[str, str, _Identity], int] = defaultdict(int)
        native_nth: dict[tuple[str, str, str], int] = defaultdict(int)
        by_native: dict[tuple[str, str, int], tuple[Any, ...]] = {}
        for idx, o in enumerate(self.obs):
            session, conv, ident = o.session_key, o.occurrence.conv_id, self.ident[idx]
            bucket, tkey = obs_bucket(o), self.tkeys[idx]
            nth = legacy_nth[(session, conv, bucket, tkey)]
            legacy_nth[(session, conv, bucket, tkey)] += 1
            self.legacy.append(f"{session}\x00{bucket}\x00{tkey}\x00{nth}")
            nth = strict_nth[(session, conv, ident)]
            strict_nth[(session, conv, ident)] += 1
            key: tuple[Any, ...] = (session, ident, nth)
            if o.native_message_id:
                # A native id repeated inside one source (split records of one message)
                # never merges those records; mirrors pair by ordinal *and* identity.
                nat = (session, conv, o.native_message_id)
                slot = (session, o.native_message_id, native_nth[nat])
                native_nth[nat] += 1
                registered = by_native.setdefault(slot, key)
                if registered[1] == ident and all(
                    self.conv(j) != conv for j in self.groups.get(registered, ())
                ):
                    key = registered
            self.founder.setdefault(key, idx)
            self.groups[key].append(idx)

    def align_drift(self, drift_sessions: Iterable[str]) -> None:
        sessions = set(drift_sessions)
        by_session: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for key in self.groups:
            if key[0] in sessions:
                by_session[key[0]].append(key)
        for keys in by_session.values():
            self._align_session(keys)

    def _align_session(self, keys: list[tuple[Any, ...]]) -> None:
        counts: dict[str, int] = defaultdict(int)
        best: dict[str, tuple[int, str, int]] = {}
        texts: dict[str, list[str]] = defaultdict(list)
        for key in keys:
            for j in self.groups[key]:
                conv, rank = self.conv(j), precedence(self.obs[j])
                counts[conv] += 1
                best[conv] = min(best.get(conv, rank), rank)
                texts[conv].append(self.copies[j])
        reference = min(counts, key=lambda c: (best[c][0], -counts[c], c))
        ref_keys = [k for k in keys if any(self.conv(j) == reference for j in self.groups[k])]
        ref_set = set(ref_keys)
        orphan_keys = [k for k in keys if k not in ref_set]
        for conv in sorted(c for c in counts if c != reference):
            spare: dict[tuple[str, str], list[tuple[int, tuple[Any, ...], int]]] = (
                defaultdict(list))
            for k in ref_keys:
                if any(self.conv(j) == conv for j in self.groups[k]):
                    continue
                ref = min((j for j in self.groups[k] if self.conv(j) == reference),
                          key=lambda j: self.obs[j].position)
                spare[self.ident[ref][:2]].append((self.obs[ref].position, k, ref))
            mine: dict[tuple[str, str], list[tuple[int, tuple[Any, ...], int]]] = (
                defaultdict(list))
            for k in orphan_keys:
                for j in self.groups.get(k, ()):
                    if self.conv(j) == conv:
                        mine[self.ident[j][:2]].append((self.obs[j].position, k, j))
            pairs = [(src, j, dst, ref) for cls, items in sorted(mine.items())
                     for (_p, src, j), (_rp, dst, ref) in zip(
                         sorted(items), sorted(spare.get(cls, ())), strict=False)]
            deco = decoration([(self.copies[j], self.copies[ref]) for _s, j, _d, ref in pairs],
                              texts[conv])
            for src, j, dst, ref in pairs:
                if self._drift_proven(j, ref, deco, dst):
                    self.groups[src].remove(j)
                    self.groups[dst].append(j)
                    if not self.groups[src]:
                        del self.groups[src]

    def _drift_proven(self, j: int, ref: int, deco: tuple[str, str],
                      dst: tuple[Any, ...]) -> bool:
        if self.ident[j][3] != self.ident[ref][3]:
            return False  # another command is another tool call
        if not all(compatible(self.obs[j], self.obs[m]) for m in self.groups[dst]):
            return False
        return mirrors(self.copies[j], self.copies[ref], deco)

    def split(self) -> list[tuple[list[int], int]]:
        """Compatible sub-groups (one observation per source chat each) with their id seed.

        The seed is the group's founding observation for the sub-group that holds it (the
        historical event id), else the sub-group's first observation.
        """
        out: list[tuple[list[int], int]] = []
        for key, members in self.groups.items():
            if len(members) == 1:
                out.append((members, members[0]))
                continue
            subs: list[list[int]] = []
            for j in sorted(members, key=lambda m: precedence(self.obs[m])):
                for sub in subs:
                    if all(self.conv(m) != self.conv(j) and compatible(self.obs[m], self.obs[j])
                           for m in sub):
                        sub.append(j)
                        break
                else:
                    subs.append([j])
            founder = self.founder.get(key, min(members))
            out.extend((sub, founder if founder in sub else min(sub)) for sub in subs)
        return out


def _status_sig(obs: ObservedTurn) -> str:
    return repr((obs.status, obs.tool_ids))


def _event_ids(c: _Collapse, subgroups: list[tuple[list[int], int]]) -> list[str]:
    """Historical ids where unchanged; deterministic distinct ids for split copies."""
    firsts = [seed for _sub, seed in subgroups]
    by_legacy: dict[str, list[int]] = defaultdict(list)
    for pos, first in enumerate(firsts):
        by_legacy[c.legacy[first]].append(pos)
    ids = [""] * len(subgroups)
    for legacy, positions in by_legacy.items():
        for rank, pos in enumerate(sorted(positions, key=lambda p: firsts[p])):
            key = legacy
            if rank:
                first = firsts[pos]
                o = c.obs[first]
                key = (f"{legacy}\x00{'|'.join(c.ident[first])}\x00{_status_sig(o)}\x00"
                       f"{o.occurrence.conv_id}:{o.position}")
            ids[pos] = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return ids


def _merged(c: _Collapse, members: list[int]) -> tuple[ObservedTurn, AuthorKind, MessageKind]:
    if len(members) == 1:
        only = c.obs[members[0]]
        return only, only.author, only.kind
    primary = c.obs[min(members, key=lambda j: precedence(c.obs[j]))]
    author, kind = primary.author, primary.kind
    if author.is_human and any(c.obs[j].author is AuthorKind.HUMAN_PASTED for j in members):
        author = AuthorKind.HUMAN_PASTED  # never more trusted than the weakest copy
    if author is AuthorKind.TOOL_RESULT and any(
        c.obs[j].kind is MessageKind.ERROR for j in members
    ):
        kind = MessageKind.ERROR  # an explicit failure always survives a merge
    return primary, author, kind


def collapse_occurrences(
    observations: Iterable[ObservedTurn], *, drift_sessions: Iterable[str] = ()
) -> LineageResult:
    """Merge proven copies into one canonical event per physical turn (see module doc).

    Turn order inside a canonical session follows timestamps when every event has one
    and the session is not an untrusted export; otherwise the position within the
    preferred (reference) source.
    """
    c = _Collapse(observations)
    c.group()
    c.align_drift(drift_sessions)
    subgroups = c.split()
    result = LineageResult()
    staged: dict[str, list[tuple[CanonicalEvent, list[ObservedTurn]]]] = defaultdict(list)
    for event_id, (members, _seed) in zip(_event_ids(c, subgroups), subgroups, strict=True):
        primary, author, kind = _merged(c, members)
        observed = [c.obs[j] for j in members]
        event = CanonicalEvent(
            event_id=event_id,
            conv_id=primary.session_key,
            turn_index=-1,
            author=author,
            kind=kind,
            blocks=(ContentBlock(kind, primary.text),),
            ts=min((m.ts for m in observed if m.ts), default=None,
                   key=lambda s: (timestamp_key(s) or "~", s)),
            occurrence_ids=tuple(sorted({m.occurrence.occurrence_id for m in observed})),
        )
        result.primary[event_id] = primary.occurrence.occurrence_id
        staged[primary.session_key].append((event, observed))
        for m in observed:
            result.conv_map.setdefault(m.occurrence.conv_id, primary.session_key)
    for session, items in staged.items():
        result.events[session] = [
            _renumber(ev, idx) for idx, ev in enumerate(_order_session(items))
        ]
    for src_conv, session in sorted(result.conv_map.items()):
        if src_conv != session:
            result.edges.append(Edge(src_conv, session, "wrapper"))
    return result


def _order_session(
    items: list[tuple[CanonicalEvent, list[ObservedTurn]]],
) -> list[CanonicalEvent]:
    counts: dict[str, int] = defaultdict(int)
    best: dict[str, tuple[int, str, int]] = {}
    for _, members in items:
        for m in members:
            conv = m.occurrence.conv_id
            counts[conv] += 1
            best[conv] = min(best.get(conv, precedence(m)), precedence(m))
    reference = min(counts, key=lambda c: (best[c][0], -counts[c], c))

    def ref_pos(members: list[ObservedTurn]) -> int:
        in_ref = [m.position for m in members if m.occurrence.conv_id == reference]
        return min(in_ref) if in_ref else min(m.position for m in members)

    # Untrusted (export) timestamps never reorder the export's own structure.
    untrusted = all(is_untrusted_store(m.store_kind) for _, ms in items for m in ms)
    instants = [] if untrusted else [timestamp_key(ev.ts) for ev, _ in items]
    ordered = bool(instants) and all(instants)
    keyed = [((instants[i] if ordered else "", ref_pos(ms), ev.event_id), ev)
             for i, (ev, ms) in enumerate(items)]
    return [ev for _, ev in sorted(keyed, key=lambda kv: kv[0])]


def _renumber(event: CanonicalEvent, turn_index: int) -> CanonicalEvent:
    return CanonicalEvent(
        event_id=event.event_id,
        conv_id=event.conv_id,
        turn_index=turn_index,
        author=event.author,
        kind=event.kind,
        blocks=event.blocks,
        ts=event.ts,
        occurrence_ids=event.occurrence_ids,
    )


__all__ = [
    "DECORATION_MAX_CHARS",
    "MIRROR_MIN_CHARS",
    "Edge",
    "LineageResult",
    "ObservedTurn",
    "author_bucket",
    "collapse_occurrences",
    "compatible",
    "copy_class",
    "copy_text",
    "decoration",
    "identity",
    "mirrors",
    "norm_text",
    "obs_bucket",
    "precedence",
    "text_key",
]
