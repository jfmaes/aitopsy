"""Work-pack construction (``<= 4`` units per pack) and seeded tail-receipt challenges.

Packs never mix privacy compartments (lane + project), so every pack can pass the
egress airlock as one payload. High-signal units are packed first (claim order is
``priority DESC``) but every pending unit gets a pack.

The anti-lazy tail challenge is a pure function of ``(pack_id, unit)``: a seed picks
one turn that overlaps the final 15% of the unit's rendered text (every exact part of a
long turn counts) and the worker must echo the first 8 words of that turn's *first*
rendered part, the row the payload marks ``is_tail_challenge``. Recomputing it at submit
time needs no extra schema columns and cannot be forged by the worker. Pack token
estimates use the same rendered size the worker receives.

Withdrawals (:mod:`aitopsy.pipeline.withdrawal`) are re-read whenever a pack is built,
claimed or submitted, including packs prepared before the suppression. A wholly withdrawn
or newly restricted unit leaves its pack with the visible disposition ``EXCLUDED_USER``
(stable reason, no identifiers or text); its healthy siblings go to a fresh pack of the
same kind and priority without losing the attempt the withdrawal interrupted
(:func:`settle_withdrawn`), so a withdrawal never becomes a quarantine or a stalled run.
A unit whose conversation the board no longer records as projected
(:class:`~aitopsy.pipeline.triage.UnprovenUnit`) is settled the same way, per unit, but
deferred (``EXCLUDED_PRIVATE_DEFERRED``) rather than excluded: nothing was withdrawn.

Packs are ranked and sized as rendered for the reader that will receive them (the
``reader_lane`` given, else the reader the run's plan was estimated for), reusing the
planning step's :class:`~aitopsy.pipeline.budget.PlanMeasures` while they are current.
A stored estimate is only a forecast: each claim binds the estimate of the views it just
rendered for the actual worker (:func:`bind_estimate`) before any prompt exists.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.board import jobs
from aitopsy.board.connection import epoch_now, immediate, utc_now_iso
from aitopsy.board.ledger import transition_segment
from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState, WorkUnit
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.pipeline import withdrawal
from aitopsy.pipeline.budget import PlanMeasures, measure_units, planned_reader
from aitopsy.pipeline.map_view import (
    map_char_len,
    rendered_texts_by_turn,
    top_terms_filtered,
    visible_slices,
)
from aitopsy.pipeline.triage import UnitView, UnprovenUnit, load_view
from aitopsy.policy.restricted import RestrictedMatcher

TAIL_FRACTION = 0.15
RECEIPT_WORDS = 8
MAP_KIND = "map"
TAIL_KIND = "map_tail"
ESCALATED_KIND = "map_escalated"
MAP_KINDS = (MAP_KIND, TAIL_KIND, ESCALATED_KIND)
PROMPT_OVERHEAD_TOKENS = 700
OUTPUT_TOKENS_PER_UNIT = 600


@dataclass(frozen=True, slots=True)
class PackPreset:
    name: str
    max_units: int
    max_chars: int
    audit_rate: float


PRESETS: dict[str, PackPreset] = {
    "fast": PackPreset("fast", 4, 48_000, 0.05),
    "balanced": PackPreset("balanced", 4, 80_000, 0.05),
    "deep": PackPreset("deep", 4, 140_000, 0.10),
}


def preset_for(name: str) -> PackPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise UsageError(
            f"unknown preset {name!r}", details={"allowed": sorted(PRESETS)}
        ) from exc


@dataclass(frozen=True, slots=True)
class TailChallenge:
    unit: str
    seed: str
    tail_slice: tuple[int, int]
    turn: int
    keywords: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """What the worker sees: the turn to echo, never the expected words."""
        return {
            "unit": self.unit,
            "seed": self.seed,
            "tail_slice": list(self.tail_slice),
            "turn": self.turn,
            "keywords": list(self.keywords),
        }


def first_words(text: str, n: int = RECEIPT_WORDS) -> str:
    return " ".join(text.split()[:n])


def challenge_for(pack_id: str, view: UnitView) -> TailChallenge:
    """Deterministic seeded tail challenge over the final 15% of ``view``'s rendered text."""
    rendered = rendered_texts_by_turn(view)
    parts = visible_slices(view)
    authors = {idx: author for idx, author, _text in view.turns}
    live = [
        (idx, sum(len(p.text) + 1 for p in parts[idx]))
        for idx, _author, _text in view.turns
        if idx in rendered and rendered[idx].split()
    ]
    seed = hashlib.sha256(f"{pack_id}:{view.unit_id}".encode()).hexdigest()[:16]
    if not live:
        return TailChallenge(view.unit_id, seed, (view.turn_start, view.turn_start), -1, ())
    total = sum(size for _, size in live)
    threshold = total * (1.0 - TAIL_FRACTION)
    offset = 0
    tail: list[int] = []
    tail40: list[int] = []
    for idx, size in live:
        offset += size
        if offset > total * 0.60:
            tail40.append(idx)
        if offset > threshold:
            tail.append(idx)
    tail = tail or [live[-1][0]]
    prose_tail = (
        [idx for idx in tail if authors.get(idx) != "tool_result"]
        or [idx for idx in tail40 if authors.get(idx) != "tool_result"]
        or tail
    )
    turn = prose_tail[int(seed, 16) % len(prose_tail)]
    kws = tuple(top_terms_filtered(view, 8))
    return TailChallenge(view.unit_id, seed, (tail[0], tail[-1]), turn, kws)


def expected_receipt(view: UnitView, turn: int) -> str | None:
    """First words of ``turn``'s first rendered part (never a hidden or withheld turn)."""
    text = rendered_texts_by_turn(view).get(turn)
    return None if text is None else first_words(text)


Member = tuple[float, WorkUnit, int, tuple[str, str]]


def _ranked_members(
    conn: sqlite3.Connection, proj: sqlite3.Connection, measures: PlanMeasures
) -> list[Member]:
    """Every unassigned pending unit, ranked globally by Stage-0 signal score.

    A wholly withdrawn unit is ``EXCLUDED_USER`` (never packed) and a drifted one is
    deferred visibly, as each is measured (:func:`aitopsy.pipeline.budget.measure_units`).
    """
    members: list[Member] = [
        (m.score, m.unit, max(1, m.chars), m.compartment)
        for m in measure_units(conn, proj, measures, packed=False)
    ]
    members.sort(key=lambda m: (-m[0], m[1].conv_id, m[1].segment_idx))
    return members


def build_packs(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    *,
    preset: str = "balanced",
    kind: str = MAP_KIND,
    priority_boost: int = 0,
    reader_lane: str | None = None,
    measures: PlanMeasures | None = None,
) -> list[str]:
    """Pack every unassigned pending unit; returns the created (or existing) pack ids.

    Units are ranked globally (highest signal first) and appended to one open chunk
    per privacy compartment (lane + project), so packs never mix compartments while
    pack priorities follow the global ranking rather than the compartment order.
    Units are measured as rendered for ``reader_lane`` (default: the reader the run's plan
    was estimated for), or taken from ``measures`` (which carries its reader) while current.
    """
    plan = preset_for(preset)
    if measures is None or measures.run_id != run_id:
        reader = reader_lane if reader_lane is not None else planned_reader(conn, run_id)
        measures = PlanMeasures(run_id, reader)
    open_chunks: dict[tuple[str, str], list[Member]] = {}
    pack_ids: list[str] = []

    def flush(key: tuple[str, str]) -> None:
        chunk = open_chunks.pop(key)
        priority = round(max(m[0] for m in chunk) * 10) + priority_boost
        pack_id = jobs.create_pack(conn, run_id, kind, [m[1] for m in chunk], priority=priority)
        est = PROMPT_OVERHEAD_TOKENS + sum(m[2] // 4 + OUTPUT_TOKENS_PER_UNIT for m in chunk)
        with immediate(conn):
            conn.execute("UPDATE work_packs SET est_tokens = ? WHERE pack_id = ? "
                         "AND est_tokens = 0", (est, pack_id))
        pack_ids.append(pack_id)

    for member in _ranked_members(conn, proj, measures):
        key = member[3]
        chunk = open_chunks.get(key)
        if chunk and (len(chunk) >= plan.max_units
                      or sum(m[2] for m in chunk) + member[2] > plan.max_chars):
            flush(key)
        open_chunks.setdefault(key, []).append(member)
    for key in list(open_chunks):
        flush(key)
    return pack_ids


def requeue_tail(conn: sqlite3.Connection, run_id: str, unit: WorkUnit) -> str:
    """Create the high-priority child pack that maps only the final third of ``unit``."""
    return jobs.create_pack(conn, run_id, TAIL_KIND, [unit], priority=10_000)


def pack_row(conn: sqlite3.Connection, *, pack_id: str | None = None, token: str | None = None):
    if token is not None:
        row = conn.execute("SELECT * FROM work_packs WHERE lease_token = ?", (token,)).fetchone()
    else:
        row = conn.execute("SELECT * FROM work_packs WHERE pack_id = ?", (pack_id,)).fetchone()
    return row


def pack_views(
    conn: sqlite3.Connection, proj: sqlite3.Connection, row: sqlite3.Row,
    *, reader_lane: str | None = None,
) -> list[UnitView]:
    """The pack's unit views as rendered for a worker of ``reader_lane``."""
    tail_only = row["kind"] == TAIL_KIND
    return [
        load_view(conn, proj, row["run_id"], conv_id, int(idx), tail_only=tail_only,
                  reader_lane=reader_lane)
        for conv_id, idx in json.loads(row["units_json"])
    ]


def unit_est_tokens(view: UnitView) -> int:
    """Token estimate of one unit as rendered (plus its prompt and output overhead)."""
    return PROMPT_OVERHEAD_TOKENS + map_char_len(view) // 4 + OUTPUT_TOKENS_PER_UNIT


def pack_est_tokens(views: Sequence[UnitView]) -> int:
    """Token estimate of a pack of ``views`` (same formula as :func:`build_packs`)."""
    return PROMPT_OVERHEAD_TOKENS + sum(
        max(1, map_char_len(v)) // 4 + OUTPUT_TOKENS_PER_UNIT for v in views)


# -- withdrawals after a pack was built ----------------------------------------------
@dataclass(slots=True)
class PackCheck:
    """A pack re-rendered under the current suppressions and restricted policy.

    ``views`` are the workable units (rendered for the reader), ``blocked`` maps each
    wholly withdrawn or restricted unit to its disposition reason, and ``tail_done`` holds
    lazy-tail units whose final third alone was emptied (their head pass stands).
    ``deferred`` marks the blocked units whose evidence the board no longer records
    (deferred, not excluded).
    """

    views: list[UnitView] = field(default_factory=list)
    blocked: dict[str, str] = field(default_factory=dict)
    tail_done: set[str] = field(default_factory=set)
    deferred: set[str] = field(default_factory=set)


def checked_views(
    conn: sqlite3.Connection, proj: sqlite3.Connection, row: sqlite3.Row, *,
    reader_lane: str | None = None, matcher: RestrictedMatcher | None = None,
    planned: str | None = None,
) -> PackCheck:
    """Render the pack again and sort its units into workable and withdrawn ones.

    A unit whose projected evidence the board no longer records is blocked and ``deferred``
    on its own. Raises :class:`PolicyBlockedError` only for a drifted projection (as before).
    """
    tail_only = row["kind"] == TAIL_KIND
    check = PackCheck()
    restricted: dict[str, str | None] = {}
    for conv_id, idx in json.loads(row["units_json"]):
        unit = f"{conv_id}/{int(idx)}"
        if matcher is not None:
            if conv_id not in restricted:
                restricted[conv_id] = withdrawal.restricted_now(
                    conn, proj, conv_id, matcher, planned=planned)
            reason = restricted[conv_id]
            if reason:
                check.blocked[unit] = reason
                continue
        try:
            check.views.append(load_view(conn, proj, row["run_id"], conv_id, int(idx),
                                         tail_only=tail_only, reader_lane=reader_lane))
        except withdrawal.WithdrawnUnit as exc:
            check.blocked[unit] = exc.reason
            if exc.tail and withdrawal.for_conversation(conn, conv_id).whole is False:
                check.tail_done.add(unit)
        except UnprovenUnit as exc:
            check.blocked[unit] = exc.reason
            check.deferred.add(unit)
            if exc.tail:  # a head pass is only ever accepted from a view the board proved
                check.tail_done.add(unit)
    return check


def _has_candidates(conn: sqlite3.Connection, run_id: str, conv_id: str, idx: int) -> bool:
    return conn.execute(
        "SELECT 1 FROM candidates WHERE run_id = ? AND conv_id = ? AND segment_idx = ? LIMIT 1",
        (run_id, conv_id, idx),
    ).fetchone() is not None


def _owned(conn: sqlite3.Connection, row: sqlite3.Row, held: bool) -> bool:
    live = conn.execute("SELECT * FROM work_packs WHERE pack_id = ?",
                        (row["pack_id"],)).fetchone()
    if live is None:
        return False
    if not held:
        return live["state"] == "PENDING"
    return (live["state"] == "LEASED" and live["lease_token"] == row["lease_token"]
            and int(live["fence"]) == int(row["fence"]))


def settle_withdrawn(
    conn: sqlite3.Connection, row: sqlite3.Row, check: PackCheck, *, held: bool,
) -> dict[str, Any]:
    """Retire the pack ``row`` after a withdrawal (``check`` from :func:`checked_views`).

    * a blocked unit becomes ``EXCLUDED_USER`` with its stable reason (``deferred`` ones:
      ``EXCLUDED_PRIVATE_DEFERRED``), except a lazy-tail unit whose head pass committed
      candidates, which keeps ``MAPPED_SIGNAL``;
    * every ``check.views`` unit is unbound and goes to one fresh pack of the same kind and
      priority whose attempt count does not include the attempt the withdrawal interrupted
      (``held``: a claimed lease; otherwise a still ``PENDING`` pack);
    * the pack ends ``FAILED`` (``DONE`` when a unit kept its mapping).

    Returns ``{"stale": True}`` when the pack is no longer owned, else counts and the new
    pack id. Call inside or outside a transaction; the whole change is atomic.
    """
    run_id, pack_id = row["run_id"], row["pack_id"]
    keep_views = list(check.views)
    keep_ids = {v.unit_id for v in keep_views}
    out: dict[str, Any] = {"stale": False, "excluded": 0, "deferred": 0, "kept_mapping": 0,
                           "repacked": 0, "pack": None}
    with immediate(conn):
        if not _owned(conn, row, held):
            return {**out, "stale": True}
        expected = LedgerState.LEASED if held else None
        for conv_id, idx in _units(row):
            unit = f"{conv_id}/{idx}"
            if unit in check.blocked:
                if unit in check.tail_done and _has_candidates(conn, run_id, conv_id, idx):
                    transition_segment(conn, run_id, conv_id, idx, LedgerState.MAPPED_SIGNAL,
                                       expected=expected, verdict=KnowledgeVerdict.SIGNAL,
                                       pack_id=pack_id,
                                       reason="lazy tail withheld" if unit in check.deferred
                                       else "lazy tail withdrawn")
                    out["kept_mapping"] += 1
                elif unit in check.deferred:
                    transition_segment(conn, run_id, conv_id, idx,
                                       LedgerState.EXCLUDED_PRIVATE_DEFERRED,
                                       expected=expected, reason=check.blocked[unit])
                    out["deferred"] += 1
                else:
                    transition_segment(conn, run_id, conv_id, idx, LedgerState.EXCLUDED_USER,
                                       expected=expected, reason=check.blocked[unit])
                    out["excluded"] += 1
            elif unit in keep_ids:
                if held:
                    transition_segment(conn, run_id, conv_id, idx, LedgerState.PENDING,
                                       expected=LedgerState.LEASED,
                                       reason="re-packed after a withdrawal")
                else:
                    conn.execute(
                        "UPDATE segment_ledger SET pack_id = NULL, version = version + 1, "
                        "updated_at = ? WHERE run_id = ? AND conv_id = ? AND segment_idx = ? "
                        "AND pack_id = ?", (utc_now_iso(), run_id, conv_id, idx, pack_id))
        conn.execute(
            "UPDATE work_packs SET state = ?, lease_token = NULL, lease_owner = NULL, "
            "lease_until = NULL, updated_at = ? WHERE pack_id = ?",
            ("DONE" if out["kept_mapping"] else "FAILED", utc_now_iso(), pack_id))
        if keep_views:
            new = jobs.create_pack(conn, run_id, row["kind"],
                                   [WorkUnit(v.conv_id, v.segment_idx) for v in keep_views],
                                   priority=int(row["priority"]))
            attempts = max(0, int(row["attempts"] or 0) - (1 if held else 0))
            conn.execute("UPDATE work_packs SET attempts = ?, est_tokens = ? WHERE pack_id = ?",
                         (attempts, pack_est_tokens(keep_views), new))
            out.update(repacked=len(keep_views), pack=new)
    return out


def stale_units(
    conn: sqlite3.Connection, proj: sqlite3.Connection, row: sqlite3.Row,
    views: Sequence[UnitView],
) -> set[str]:
    """Units whose visible turns changed after the lease was rendered (claimed).

    A worker answering such a unit saw now-withdrawn words: none of its output for that
    unit may be kept, and the unit is reissued from a clean view.
    """
    claimed_at = str(row["updated_at"] or "")
    out: set[str] = set()
    cache: dict[str, withdrawal.ConvWithdrawal] = {}
    for view in views:
        w = cache.get(view.conv_id)
        if w is None:
            w = cache[view.conv_id] = withdrawal.for_conversation(conn, view.conv_id)
        if not w.changed_since(claimed_at):
            continue
        rows = withdrawal.projection_rows(proj, view.conv_id, view.turn_start,
                                          view.turn_end - 1)
        then = withdrawal.withheld_turns(conn, proj, view.conv_id, rows, as_of=claimed_at,
                                         withdrawal=w,
                                         revision=withdrawal.revision_of(conn, view.conv_id))
        before = set() if then.whole else {r[0] for r in rows} - then.turns
        if before != {t[0] for t in view.turns}:
            out.add(view.unit_id)
    return out


def sweep_withdrawn(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, *,
    matcher: RestrictedMatcher | None = None, planned: str | None = None,
    reader_lane: str | None = None,
) -> dict[str, int]:
    """Disposition every unleased unit of ``run_id`` that was withdrawn or restricted.

    Only conversations with a withdrawal (or, given ``matcher``, restricted under the
    current policy) are rendered, so the cost follows the suppressions, not the corpus.
    Units held by a lease are settled when their worker claims or submits. Re-packed
    siblings are estimated as rendered for ``reader_lane`` (the reader the work is for).
    """
    rows = conn.execute(
        "SELECT s.conv_id, s.segment_idx, s.pack_id FROM segment_ledger s "
        "LEFT JOIN work_packs p ON p.pack_id = s.pack_id WHERE s.run_id = ? "
        "AND s.state IN ('PENDING', 'RETRY_PENDING') "
        "AND (s.pack_id IS NULL OR p.state = 'PENDING') ORDER BY s.conv_id, s.segment_idx",
        (run_id,),
    ).fetchall()
    convs = {str(r[0]) for r in rows}
    targets = withdrawal.conversations_with_blocks(conn, convs)
    restricted: dict[str, str] = {}
    if matcher is not None:
        for conv in sorted(convs):
            reason = withdrawal.restricted_now(conn, proj, conv, matcher, planned=planned)
            if reason:
                restricted[conv] = reason
    targets |= set(restricted)
    stats = {"withdrawn_units": 0, "repacked_units": 0, "deferred_units": 0}
    packs_seen: set[str] = set()
    for conv_id, idx, pack_id in rows:
        if str(conv_id) not in targets:
            continue
        if pack_id is None:
            reason = restricted.get(str(conv_id))
            if reason is None:
                try:
                    load_view(conn, proj, run_id, conv_id, int(idx))
                    continue
                except withdrawal.WithdrawnUnit as exc:
                    reason = exc.reason
                except PolicyBlockedError:
                    continue  # drift: deferred visibly when it is packed
            transition_segment(conn, run_id, conv_id, int(idx), LedgerState.EXCLUDED_USER,
                               reason=reason)
            stats["withdrawn_units"] += 1
            continue
        if pack_id in packs_seen:
            continue
        packs_seen.add(pack_id)
        prow = pack_row(conn, pack_id=pack_id)
        try:
            check = checked_views(conn, proj, prow, reader_lane=reader_lane, matcher=matcher,
                                  planned=planned)
        except PolicyBlockedError:
            continue
        if check.blocked:
            done = settle_withdrawn(conn, prow, check, held=False)
            stats["withdrawn_units"] += int(done.get("excluded", 0))
            stats["repacked_units"] += int(done.get("repacked", 0))
            stats["deferred_units"] += int(done.get("deferred", 0))
    return {k: v for k, v in stats.items() if v}


def withdrawn_summary(blocked: Mapping[str, str], reissued: Sequence[str],
                      deferred: int = 0) -> dict[str, int]:
    """Counts only: what a withdrawal took out of one submission (no ids, no text).

    ``deferred`` of the ``blocked`` units were deferred because the board no longer records
    their evidence; they are counted apart (``deferred_units``) only when there are any.
    """
    out = {"excluded_units": len(blocked) - deferred, "reissued_units": len(reissued)}
    if deferred:
        out["deferred_units"] = deferred
    return out


# -- lease lifecycle ----------------------------------------------------------------
def _units(row: sqlite3.Row) -> list[tuple[str, int]]:
    return [(c, int(i)) for c, i in json.loads(row["units_json"])]


def release_to(
    conn: sqlite3.Connection, row: sqlite3.Row, target: LedgerState, *, reason: str
) -> int:
    """Fenced release of a held lease to ``target``; returns units moved (0 if stale)."""
    ok = jobs.release_lease(conn, row["pack_id"], lease_token=row["lease_token"],
                            fence=int(row["fence"]), target_state=target, reason=reason[:240])
    return len(_units(row)) if ok else 0


def release_lease(
    conn: sqlite3.Connection, row: sqlite3.Row, *, reason: str,
    max_attempts: int = jobs.DEFAULT_MAX_ATTEMPTS, refund: bool = False,
) -> str:
    """Return a leased pack for retry (or quarantine it once attempts are exhausted).

    ``refund`` (transient backend failures) gives the claim's attempt back so a flaky
    backend can never burn a unit into permanent quarantine.
    """
    exhausted = not refund and int(row["attempts"]) >= max_attempts
    target = LedgerState.QUARANTINED if exhausted else LedgerState.RETRY_PENDING
    if not release_to(conn, row, target, reason=reason):
        return "STALE"
    if refund:
        with immediate(conn):
            conn.execute("UPDATE work_packs SET attempts = MAX(0, attempts - 1) "
                         "WHERE pack_id = ?", (row["pack_id"],))
    return target.value


def defer_lease(conn: sqlite3.Connection, row: sqlite3.Row, *, reason: str) -> int:
    """Airlock refused the pack for this destination: defer its units visibly."""
    return release_to(conn, row, LedgerState.EXCLUDED_PRIVATE_DEFERRED,
                      reason=f"airlock: {reason}")


def bind_estimate(conn: sqlite3.Connection, row: sqlite3.Row, est_tokens: int) -> bool:
    """Record on a held lease the estimate of the views it was just rendered from.

    A worker is told, and charged by default, this estimate, never the forecast a plan
    made for another reader. Nothing is written when the stored forecast already equals
    it (the common case). A changed estimate is fenced like every lease mutation:
    ``False`` when ``row``'s lease no longer holds the pack.
    """
    est = max(0, int(est_tokens))
    if int(row["est_tokens"] or 0) == est:
        return True
    with immediate(conn):
        cur = conn.execute(
            "UPDATE work_packs SET est_tokens = ? WHERE pack_id = ? AND state = 'LEASED' "
            "AND lease_token = ? AND fence = ?",
            (est, row["pack_id"], row["lease_token"], int(row["fence"])))
    return cur.rowcount == 1


def requeue_for_budget(
    conn: sqlite3.Connection, row: sqlite3.Row, est_tokens: int, *, reason: str
) -> bool:
    """Give a held lease back unpenalized, keeping its corrected estimate.

    Used when a pack re-estimated for its actual reader no longer fits beside the packs
    already in flight: the pack stays claimable (units ``RETRY_PENDING``, attempt
    refunded) and the next headroom check sees its true size. ``False`` when stale.
    """
    with immediate(conn):
        if not jobs.release_lease(conn, row["pack_id"], lease_token=row["lease_token"],
                                  fence=int(row["fence"]),
                                  target_state=LedgerState.RETRY_PENDING, reason=reason[:240]):
            return False
        conn.execute("UPDATE work_packs SET attempts = MAX(0, attempts - 1), est_tokens = ? "
                     "WHERE pack_id = ?", (max(0, int(est_tokens)), row["pack_id"]))
    return True


def expire_worker_leases(conn: sqlite3.Connection, run_id: str, worker: str) -> int:
    """Expire leases on ``run_id`` owned by ``worker`` (or any ``worker*`` id when the
    prefix ends with ``:``) for crash resume, and sweep them back."""
    escaped = worker.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
    pattern = escaped + ("%" if worker.endswith(":") else "")
    with immediate(conn):
        conn.execute(
            "UPDATE work_packs SET lease_until = 0 WHERE run_id = ? AND state = 'LEASED' "
            "AND lease_owner LIKE ? ESCAPE '\\'",
            (run_id, pattern),
        )
    return jobs.sweep_stale(conn, now=epoch_now())


__all__ = [
    "ESCALATED_KIND",
    "MAP_KIND",
    "MAP_KINDS",
    "PRESETS",
    "RECEIPT_WORDS",
    "TAIL_KIND",
    "PackCheck",
    "PackPreset",
    "TailChallenge",
    "bind_estimate",
    "build_packs",
    "challenge_for",
    "checked_views",
    "defer_lease",
    "expected_receipt",
    "expire_worker_leases",
    "first_words",
    "pack_est_tokens",
    "pack_row",
    "pack_views",
    "preset_for",
    "release_lease",
    "release_to",
    "requeue_for_budget",
    "requeue_tail",
    "settle_withdrawn",
    "stale_units",
    "sweep_withdrawn",
    "unit_est_tokens",
    "withdrawn_summary",
]
