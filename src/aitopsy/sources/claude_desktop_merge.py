"""Merge a Claude Desktop session's audit log with its nested Claude Code log.

Both logs of one session are decoded by the Claude Code transport decoder into *entries*
(one per source line: its records, ``uuid``, timestamp and whether it belongs to a child
conversation). Neither log is assumed complete, so the merge keeps every distinct
visible message and collapses only proven mirrors:

* a **mirror** is an audit entry and a native entry with the same ``uuid`` (unique in the
  audit log, matched in order) whose records agree on role, kind, visible text, block
  boundaries, tool ids and visibility. It becomes one entry carrying the native records
  and locators; the author is the *more conservative* of the two (the wrapper never
  raises the trust of a native message) and downgrade flags from either side are kept;
* a **divergence** (same ``uuid``, different visible content) keeps both entries; the
  audit copy then reaches review as at most ``human_pasted`` and never above the native
  copy (a correction or an edited prompt is preserved, not trusted more);
* entries without a ``uuid`` and entries found on one side only are kept as they are; a
  repeat inside one log (same ``uuid`` and visible records) is one message that keeps
  the most conservative author of its copies.

Order: native entries are placed between the mirrors that bracket them. Between two
mirrors, audit-only and native-only entries are interleaved by timestamp when every one
of them carries a parsable time; otherwise the audit entries keep their (chronological)
log order and the native ones follow. Each side's own order is never changed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.domain.evidence import AuthorKind
from aitopsy.sources import _session_snapshot as css

# Human-side authors from most to least trusted (assistant and tool authors never mix).
_HUMAN_RANK = {
    AuthorKind.HUMAN_TYPED.value: 0,
    AuthorKind.HUMAN_PASTED.value: 1,
    AuthorKind.PEER_AGENT.value: 2,
    AuthorKind.HARNESS_INJECTED.value: 3,
    AuthorKind.SYSTEM.value: 4,
}
# Flags that only ever lower trust or visibility: kept from either side of a mirror.
DOWNGRADE_FLAGS = ("isMeta", "isCompactSummary", "isSidechain", "is_sidechain",
                   "pasted_contents", "peer_thread_id", "hidden", "thinking")


@dataclass(slots=True)
class Entry:
    side: str  # "audit" or "native"
    uuid: str | None
    ts: str | None
    records: list[dict[str, Any]]
    suffixes: list[str] = field(default_factory=list)  # block suffix of each record

    @property
    def signature(self) -> tuple[Any, ...]:
        return tuple(
            (r.get("role"), r.get("kind"), r.get("text"), suffix,
             bool(r["meta"].get("hidden")), bool(r["meta"].get("thinking")),
             r["meta"].get("tool_use_id"))
            for r, suffix in zip(self.records, self.suffixes, strict=True)
        )


def _rank(author: Any) -> int | None:
    return _HUMAN_RANK.get(str(author))


def _set_author(record: dict[str, Any], author: str) -> None:
    record["author"] = author
    if author != AuthorKind.HUMAN_TYPED.value:
        record["meta"].pop("author_unverified", None)


def _conservative(base: Entry, other: Entry, note: str) -> Entry:
    """``base``'s records and locators with, per record, the more conservative author of
    the two and every downgrade flag of either (``note`` records ``other``'s locator)."""
    out: list[dict[str, Any]] = []
    for b_rec, o_rec in zip(base.records, other.records, strict=True):
        rec = {**b_rec, "meta": dict(b_rec["meta"])}
        for flag in DOWNGRADE_FLAGS:
            if o_rec["meta"].get(flag) and not rec["meta"].get(flag):
                rec["meta"][flag] = o_rec["meta"][flag]
        o_rank, b_rank = _rank(o_rec.get("author")), _rank(b_rec.get("author"))
        if o_rank is not None and b_rank is not None and o_rank > b_rank:
            _set_author(rec, str(o_rec["author"]))
        if rec.get("ts") is None and o_rec.get("ts") is not None:
            rec["ts"] = o_rec["ts"]
        rec["meta"][note] = o_rec["locator"]
        out.append(rec)
    return Entry(base.side, base.uuid, base.ts or other.ts, out, list(base.suffixes))


def _mirror(audit: Entry, native: Entry) -> Entry:
    """One entry for a proven mirror: native records, the more conservative author."""
    return _conservative(native, audit, "mirror_locator")


def _cap_divergent(audit: Entry, native: Entry) -> None:
    """The audit copy of a diverging message: at most ``human_pasted``, never above the
    most trusted human-side author of its native counterpart."""
    native_ranks = [r for rec in native.records if (r := _rank(rec.get("author"))) is not None]
    floor = max(_HUMAN_RANK[AuthorKind.HUMAN_PASTED.value], min(native_ranks, default=0))
    names = {rank: name for name, rank in _HUMAN_RANK.items()}
    for rec in audit.records:
        rec["meta"]["divergent_mirror"] = True
        rank = _rank(rec.get("author"))
        if rank is not None and rank < floor:
            _set_author(rec, names[floor])


def _ordered(a: Sequence[Entry], n: Sequence[Entry]) -> list[Entry]:
    """Audit-only and native-only entries between two mirrors (see the module doc)."""
    if not a or not n:
        return [*a, *n]
    times_a = [css.time_order(e.ts) for e in a]
    times_n = [css.time_order(e.ts) for e in n]
    if any(t is None for t in (*times_a, *times_n)):
        return [*a, *n]
    out: list[Entry] = []
    i = j = 0
    while i < len(a) and j < len(n):
        if times_n[j] < times_a[i]:  # type: ignore[operator]
            out.append(n[j])
            j += 1
        else:
            out.append(a[i])
            i += 1
    return [*out, *a[i:], *n[j:]]


def _unique(entries: Sequence[Entry]) -> list[Entry]:
    """A repeat inside one log (same ``uuid`` and visible records) is one message: it keeps
    its first position and the most conservative author of its copies."""
    first: dict[tuple[Any, ...], int] = {}
    out: list[Entry] = []
    for entry in entries:
        key = (entry.uuid, entry.signature) if entry.uuid else None
        if key is not None and key in first:
            out[first[key]] = _conservative(out[first[key]], entry, "repeat_locator")
            continue
        if key is not None:
            first[key] = len(out)
        out.append(entry)
    return out


def merge(audit: Sequence[Entry], native: Sequence[Entry]) -> list[Entry]:
    """Every distinct entry of both logs, proven mirrors once (see the module doc)."""
    audit, native = _unique(audit), _unique(native)
    positions: dict[str, list[int]] = {}
    for idx, entry in enumerate(audit):
        if entry.uuid:
            positions.setdefault(entry.uuid, []).append(idx)
    pairs: dict[int, int] = {}  # native index -> audit index
    last = -1
    for j, entry in enumerate(native):
        found = positions.get(entry.uuid or "", [])
        if len(found) == 1 and found[0] > last:
            pairs[j] = found[0]
            last = found[0]
    out: list[Entry] = []
    start = 0
    pending: list[Entry] = []
    for j, entry in enumerate(native):
        if j not in pairs:
            pending.append(entry)
            continue
        i = pairs[j]
        out.extend(_ordered(audit[start:i], pending))
        pending = []
        start = i + 1
        if audit[i].signature == entry.signature:
            out.append(_mirror(audit[i], entry))
        else:
            _cap_divergent(audit[i], entry)
            out.extend((audit[i], entry))
    out.extend(_ordered(audit[start:], pending))
    return out


__all__ = ["DOWNGRADE_FLAGS", "Entry", "merge"]
