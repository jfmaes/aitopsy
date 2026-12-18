"""Token/USD budgets, pilot sampling, oversize-unit splitting, and metered spend.

Budgets never drop work silently: units that do not fit the plan (or fall outside a
pilot sample) move visibly to ``EXCLUDED_BUDGET_DEFERRED`` and can be re-admitted by
a raised budget or ``--preset deep``. Plan-time admission ranks every pending unit
globally by Stage-0 signal and fills only ``(1 - HEADROOM)`` of the token cap, so the
reserve pays for lazy-tail reslices and false-negative audit escalations. Runtime
admission checks each pack's estimate against the full cap before any backend call
and defers the over-budget tail; real spend from :class:`InferenceResponse` is
metered into ``runs`` and an overrun of a hard cap raises
:class:`~aitopsy.errors.BudgetExceededError` (exit code 6). Every estimate uses the
rendered size a worker actually receives (:func:`aitopsy.pipeline.map_view.map_char_len`),
not the raw projected text, so private reasoning and bounded-away tool output never
consume budget while what is sent always does.

Estimates are lane-aware: a unit is measured as rendered for the reader that will
receive it (:func:`aitopsy.pipeline.worker.reader_for`), so profile-like turns count for an
explicitly private worker and cost nothing for an ordinary one, who never sees them. The
plan records that reader with its estimates, and every claim renders the pack again for
the worker that actually takes it and admits that estimate (a plan made for another
reader, an older plan, a retry or a tail pack never leases over the cap).

Admission, packing and the plan estimates share one short-lived :class:`PlanMeasures`
per planning step: each claimable unit is rendered once, and only its rank, rendered size
and compartment (ids and numbers, never text) are kept. The summaries are reused only
while neither the board nor the projection changed under another connection since they
were taken (``PRAGMA data_version``); otherwise they are dropped and units render again.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from aitopsy.board import jobs, ledger
from aitopsy.board.connection import immediate
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend, InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import LedgerState, WorkUnit
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import BudgetExceededError, PolicyBlockedError, UsageError
from aitopsy.pipeline import withdrawal
from aitopsy.pipeline.map_view import map_char_len
from aitopsy.pipeline.triage import _EMPTY_AUTHORS, load_view, reader_value, score_view

DEFAULT_FAST_CAP_TOKENS = 250_000
METERED_MODES = ("work_pull", "cloud")
HEADROOM = 0.15
CHARS_PER_TOKEN = 4
PROMPT_OVERHEAD_TOKENS = 700
OUTPUT_TOKENS_PER_UNIT = 600
UNITS_PER_PACK = 4
_CLAIMABLE = ("PENDING", "RETRY_PENDING")


@dataclass(frozen=True, slots=True)
class BudgetCaps:
    max_tokens: int = 0  # 0 = uncapped
    budget_usd: float = 0.0  # 0 = uncapped
    pilot: bool = False
    pilot_fraction: float = 0.03

    @property
    def capped(self) -> bool:
        return bool(self.max_tokens or self.budget_usd)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "max_tokens_per_run": self.max_tokens}


def resolve_caps(
    config: AitopsyConfig, preset: str, *, max_tokens_per_run: int | None = None,
    budget_usd: float | None = None, pilot: bool = False,
) -> BudgetCaps:
    """Explicit overrides win over ``[inference]``; ``fast`` on metered modes gets a cap."""
    tokens = config.inference.max_tokens_per_run if max_tokens_per_run is None else (
        max_tokens_per_run)
    usd = config.inference.budget_usd if budget_usd is None else budget_usd
    if int(tokens) < 0 or float(usd) < 0:
        raise UsageError("token and USD budgets must be non-negative")
    tokens = int(tokens)
    if tokens == 0 and preset == "fast" and config.inference.mode in METERED_MODES:
        tokens = DEFAULT_FAST_CAP_TOKENS
    return BudgetCaps(tokens, float(usd), bool(pilot), float(config.onboarding.pilot_fraction))


def caps_from_run(run: sqlite3.Row, config: AitopsyConfig, *, pilot: bool = False) -> BudgetCaps:
    raw = json.loads(run["budget_json"] or "{}")
    base = resolve_caps(config, run["preset"] or "balanced")
    return BudgetCaps(
        int(raw.get("max_tokens", raw.get("max_tokens_per_run", base.max_tokens)) or 0),
        float(raw.get("budget_usd", base.budget_usd) or 0.0),
        bool(pilot or raw.get("pilot", False)),
        float(raw.get("pilot_fraction", base.pilot_fraction)),
    )


def unit_tokens(chars: int, *, opens_pack: bool = False) -> int:
    """Estimated tokens for one unit (+ the prompt overhead when it opens a new pack)."""
    overhead = PROMPT_OVERHEAD_TOKENS if opens_pack else 0
    return max(0, int(chars)) // CHARS_PER_TOKEN + OUTPUT_TOKENS_PER_UNIT + overhead


def pack_tokens(unit_chars: list[int]) -> int:
    return PROMPT_OVERHEAD_TOKENS + sum(
        c // CHARS_PER_TOKEN + OUTPUT_TOKENS_PER_UNIT for c in unit_chars)


def spent(conn: sqlite3.Connection, run_id: str) -> tuple[int, float]:
    row = conn.execute(
        "SELECT tokens_spent, cost_spent_usd FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    return (0, 0.0) if row is None else (int(row[0]), float(row[1]))


# -- oversized units -------------------------------------------------------------------
def _split(start: int, end: int, sizes: dict[int, int], cap: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    lo, acc = start, 0
    for turn in range(start, end):
        size = sizes.get(turn, 0)
        if turn > lo and acc + size > cap:
            out.append((lo, turn))
            lo, acc = turn, 0
        acc += size
    out.append((lo, end))
    return out


def split_oversized(conn: sqlite3.Connection, run_id: str, max_unit_chars: int) -> int:
    """Re-segment (at freeze time) pending units larger than ``max_unit_chars``.

    Only chats whose segments are all unleased and unpacked are touched; the new
    segments keep the pins and stay ``PENDING``. Returns the number of segments added.
    """
    if max_unit_chars <= 0:
        return 0
    convs = [r[0] for r in conn.execute(
        "SELECT DISTINCT conv_id FROM segment_ledger WHERE run_id = ? AND state = 'PENDING' "
        "AND pack_id IS NULL AND char_count > ? ORDER BY conv_id", (run_id, max_unit_chars))]
    added = 0
    for conv_id in convs:
        with immediate(conn):
            segs = conn.execute(
                "SELECT * FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
                "ORDER BY segment_idx", (run_id, conv_id)).fetchall()
            if any(s["pack_id"] or s["state"] in ("LEASED", "RETRY_PENDING") for s in segs):
                continue
            ev_rows = conn.execute(
                "SELECT turn_index, char_len, author_kind FROM events WHERE conv_id = ?",
                (conv_id,),
            ).fetchall()
            sizes = {int(r[0]): int(r[1]) for r in ev_rows}
            authors = {int(r[0]): str(r[2]) for r in ev_rows}
            rows: list[dict[str, Any]] = []
            for seg in segs:
                parts = [(int(seg["turn_start"]), int(seg["turn_end"]))]
                if seg["state"] == "PENDING" and int(seg["char_count"]) > max_unit_chars:
                    parts = _split(parts[0][0], parts[0][1], sizes, max_unit_chars)
                for lo, hi in parts:
                    chars = sum(sizes.get(t, 0) for t in range(lo, hi))
                    row_dict = {
                        **dict(seg), "turn_start": lo, "turn_end": hi,
                        "char_count": chars if len(parts) > 1 else seg["char_count"],
                    }
                    if len(parts) > 1 and seg["state"] == "PENDING" and not any(
                        sizes.get(t, 0) > 0 and authors.get(t, "") not in _EMPTY_AUTHORS
                        for t in range(lo, hi)
                    ):
                        row_dict["state"] = LedgerState.EXCLUDED_EMPTY.value
                        row_dict["reason"] = "no human/assistant content"
                    rows.append(row_dict)
            if len(rows) == len(segs):
                continue
            conn.execute("DELETE FROM segment_ledger WHERE run_id = ? AND conv_id = ?",
                         (run_id, conv_id))
            cols = list(rows[0])
            conn.executemany(
                f"INSERT INTO segment_ledger ({', '.join(cols)}) "
                f"VALUES ({', '.join('?' * len(cols))})",
                [tuple({**r, "segment_idx": i}[c] for c in cols) for i, r in enumerate(rows)])
            conn.execute("UPDATE chat_ledger SET segment_count = ? WHERE run_id = ? "
                         "AND conv_id = ?", (len(rows), run_id, conv_id))
            ledger.rollup_chat(conn, run_id, conv_id)
            added += len(rows) - len(segs)
    return added


# -- reader-aware measurement -------------------------------------------------------------
READER_LABELS = {PrivacyLane.PRIVATE.value: "private"}  # anything else reads as "ordinary"


def reader_label(reader_lane: str | None) -> str:
    """``private`` for an explicitly private reader, else ``ordinary`` (plan estimates)."""
    return READER_LABELS.get(str(reader_value(reader_lane)), "ordinary")


def planned_reader(conn: sqlite3.Connection, run_id: str) -> str | None:
    """Reader lane ``run_id``'s plan estimates were made for (``None``: older plans)."""
    row = conn.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    try:
        label = (json.loads(row[0] or "{}").get("estimates") or {}).get("reader") if row else None
    except (TypeError, ValueError, AttributeError):
        return None
    if label == "private":
        return PrivacyLane.PRIVATE.value
    return PrivacyLane.LOCAL_ONLY.value if label == "ordinary" else None


@dataclass(frozen=True, slots=True)
class UnitMeasure:
    """One claimable unit as its reader receives it: identity, rank and size, no text."""

    unit: WorkUnit
    score: float
    chars: int  # rendered characters (``map_char_len``) for the measured reader
    compartment: tuple[str, str]  # (lane, project key): what one pack may never mix


def _store_stamp(conn: sqlite3.Connection, proj: sqlite3.Connection) -> tuple[int, ...] | None:
    """Change evidence for both stores: ``PRAGMA data_version`` (+ projection write count).

    ``data_version`` changes whenever *another* connection commits to that database, so an
    unchanged stamp proves no concurrent re-ingest, suppression, revision or pin change
    happened. This connection's own board writes while planning only move ledger states
    and packs, which never change how a unit renders.
    """
    try:
        board = conn.execute("PRAGMA data_version").fetchone()
        view = proj.execute("PRAGMA data_version").fetchone()
        return int(board[0]), int(view[0]), int(proj.total_changes)
    except (sqlite3.Error, TypeError, ValueError, IndexError):
        return None


class PlanMeasures:
    """Short-lived summaries of claimable units, each rendered once for one reader.

    Admission, packing and the plan estimates of one planning step pass this object along
    instead of loading and rendering every unit again. It holds :class:`UnitMeasure` s
    (ids, scores and sizes; never text) and is bounded by the plan's own claimable units,
    like the rankings it replaces. Before each use the summaries are dropped unless both
    stores are provably unchanged since they were taken (:func:`_store_stamp`); a dropped
    unit simply renders again, so a summary is never served for drifted or newly withdrawn
    evidence. Every independent check (withdrawal, drift, claim, submit, G0, egress) still
    renders for itself.
    """

    __slots__ = ("_stamp", "deferred_drift", "dropped", "reader", "rendered", "reused",
                 "run_id", "units", "withdrawn")

    def __init__(self, run_id: str, reader_lane: str | None = None) -> None:
        self.run_id = run_id
        self.reader = reader_value(reader_lane)
        self.units: dict[tuple[str, int], UnitMeasure] = {}
        self.deferred_drift = 0  # units deferred while measuring (projection drifted)
        self.withdrawn = 0  # unpacked units found wholly withdrawn while measuring
        self.rendered = 0
        self.reused = 0
        self.dropped = 0
        self._stamp: tuple[int, ...] | None = None

    def refresh(self, conn: sqlite3.Connection, proj: sqlite3.Connection) -> None:
        """Keep the summaries only while both stores are unchanged since they were taken."""
        stamp = _store_stamp(conn, proj)
        if stamp is None or stamp != self._stamp:
            self.dropped += len(self.units)
            self.units.clear()
            self._stamp = stamp

    def stats(self) -> dict[str, int]:
        return {"rendered": self.rendered, "reused": self.reused, "dropped": self.dropped}


def _measure_one(
    conn: sqlite3.Connection, proj: sqlite3.Connection, measures: PlanMeasures,
    conv_id: str, idx: int, pack_id: str | None,
) -> UnitMeasure | None:
    """Render one unit for the measured reader, or disposition it visibly (``None``).

    A wholly withdrawn unpacked unit is ``EXCLUDED_USER`` with its stable reason; a drifted
    projection (or a withdrawn unit still bound to a pending pack) is deferred
    ``EXCLUDED_PRIVATE_DEFERRED`` (``airlock: <rule>``), exactly as before.
    """
    run_id = measures.run_id
    try:
        view = load_view(conn, proj, run_id, conv_id, idx, reader_lane=measures.reader)
    except PolicyBlockedError as exc:
        if isinstance(exc, withdrawal.WithdrawnUnit) and pack_id is None:
            ledger.transition_segment(conn, run_id, conv_id, idx, LedgerState.EXCLUDED_USER,
                                      reason=exc.reason)
            measures.withdrawn += 1
        else:
            measures.deferred_drift += int(jobs.defer_unit(
                conn, run_id, conv_id, idx, state=LedgerState.EXCLUDED_PRIVATE_DEFERRED,
                reason=f"airlock: {exc.details.get('rule', exc.message)}"[:240]))
        return None
    measures.rendered += 1
    measure = UnitMeasure(WorkUnit(view.conv_id, view.segment_idx), score_view(view),
                          map_char_len(view), (view.lane, view.project_key or ""))
    measures.units[(conv_id, idx)] = measure
    return measure


def measure_units(
    conn: sqlite3.Connection, proj: sqlite3.Connection, measures: PlanMeasures, *,
    packed: bool = True,
) -> list[UnitMeasure]:
    """Summaries of ``measures.run_id``'s claimable units, rendering only what is missing.

    ``packed`` includes units bound to a still ``PENDING`` pack (admission); otherwise only
    unassigned units are returned (packing). Order: conversation, then segment.
    """
    measures.refresh(conn, proj)
    bound = "(p.pack_id IS NULL OR p.state = 'PENDING')" if packed else "s.pack_id IS NULL"
    rows = conn.execute(
        "SELECT s.conv_id, s.segment_idx, s.pack_id FROM segment_ledger s LEFT JOIN "
        "work_packs p ON p.pack_id = s.pack_id WHERE s.run_id = ? AND s.state IN "
        f"('PENDING', 'RETRY_PENDING') AND {bound} ORDER BY s.conv_id, s.segment_idx",
        (measures.run_id,)).fetchall()
    out: list[UnitMeasure] = []
    for conv_id, idx, pack_id in rows:
        measure = measures.units.get((str(conv_id), int(idx)))
        if measure is None:
            measure = _measure_one(conn, proj, measures, str(conv_id), int(idx), pack_id)
            if measure is None:
                continue
        else:
            measures.reused += 1
        out.append(measure)
    return out


# -- plan-time admission ---------------------------------------------------------------
def admit_plan(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, caps: BudgetCaps, *,
    reader_lane: str | None = None, measures: PlanMeasures | None = None,
) -> dict[str, Any]:
    """Rank claimable units globally; defer the pilot remainder and the over-budget tail.

    Units are ranked and sized as rendered for ``reader_lane`` (``measures`` carries its own
    reader and is filled for the packing and estimate steps that follow).
    """
    if measures is None or measures.run_id != run_id:
        measures = PlanMeasures(run_id, reader_lane)
    ranked = sorted(measure_units(conn, proj, measures, packed=True),
                    key=lambda m: (-m.score, m.unit.conv_id, m.unit.segment_idx))
    out = {"admitted": 0, "deferred_budget": 0, "deferred_pilot": 0, "deferred_drift": 0,
           "est_tokens": 0}
    keep = len(ranked)
    if caps.pilot and ranked:
        keep = max(1, math.ceil(caps.pilot_fraction * len(ranked)))
    usable = None
    if caps.max_tokens:
        usable = int(caps.max_tokens * (1.0 - HEADROOM)) - spent(conn, run_id)[0]
    total = 0
    per_pack: dict[tuple[str, str], int] = {}
    for pos, measure in enumerate(ranked):
        compartment = measure.compartment
        cost = unit_tokens(measure.chars,
                           opens_pack=per_pack.get(compartment, 0) % UNITS_PER_PACK == 0)
        if pos >= keep:
            reason, key = "pilot: outside the high-signal sample", "deferred_pilot"
        elif usable is not None and total + cost > usable:
            reason, key = "budget: over max_tokens_per_run (15% headroom reserved)", (
                "deferred_budget")
        else:
            total += cost
            per_pack[compartment] = per_pack.get(compartment, 0) + 1
            out["admitted"] += 1
            continue
        out[key] += int(jobs.defer_unit(conn, run_id, measure.unit.conv_id,
                                        measure.unit.segment_idx, reason=reason))
    out["est_tokens"] = total
    out["deferred_drift"] = measures.deferred_drift
    if measures.withdrawn:
        out["withdrawn"] = measures.withdrawn
    return out


# -- runtime admission + metering -------------------------------------------------------
def admit_pack(conn: sqlite3.Connection, run_id: str, caps: BudgetCaps, est_tokens: int) -> bool:
    """True when a pack's estimate still fits the run's hard token/USD caps."""
    tokens, usd = spent(conn, run_id)
    if caps.max_tokens and tokens + max(0, int(est_tokens)) > caps.max_tokens:
        return False
    return not (caps.budget_usd and usd >= caps.budget_usd)


def enforce(conn: sqlite3.Connection, run_id: str, caps: BudgetCaps) -> None:
    """Raise :class:`BudgetExceededError` once metered spend overruns a hard cap."""
    tokens, usd = spent(conn, run_id)
    over_tokens = bool(caps.max_tokens) and tokens > caps.max_tokens
    over_usd = bool(caps.budget_usd) and usd > caps.budget_usd
    if over_tokens or over_usd:
        raise BudgetExceededError(
            f"run {run_id} exceeded its hard budget cap",
            details={"rule": "budget_cap", "run_id": run_id, "tokens_spent": tokens,
                     "max_tokens_per_run": caps.max_tokens, "cost_spent_usd": round(usd, 6),
                     "budget_usd": caps.budget_usd},
        )


def charge(
    conn: sqlite3.Connection, run_id: str, *, tokens: int, cost_usd: float = 0.0
) -> dict[str, Any]:
    return jobs.record_run_usage(conn, run_id, tokens=max(0, int(tokens)),
                                 cost_usd=max(0.0, float(cost_usd)))


def reported_usage(submission: Any, est_tokens: int) -> tuple[int, float]:
    """Pull-worker spend: the submission's ``usage`` block, else the pack estimate."""
    usage = submission.get("usage") if isinstance(submission, dict) else None
    if isinstance(usage, dict):
        tok = sum(v for k in ("input_tokens", "output_tokens")
                  if isinstance(v := usage.get(k), int) and not isinstance(v, bool) and v >= 0)
        cost = usage.get("cost_usd")
        ok_cost = isinstance(cost, int | float) and not isinstance(cost, bool) and cost >= 0
        if tok or ok_cost:
            return tok, float(cost) if ok_cost else 0.0
    return max(0, int(est_tokens)), 0.0


class MeteredBackend:
    """Backend proxy that refuses calls once a hard cap is spent and meters real usage."""

    def __init__(self, backend: InferenceBackend, conn: sqlite3.Connection, run_id: str,
                 caps: BudgetCaps) -> None:
        self.inner, self.conn, self.run_id, self.caps = backend, conn, run_id, caps
        self.backend_id = backend.backend_id
        self.lane = backend.lane
        self.context_window = backend.context_window

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if not admit_pack(self.conn, self.run_id, self.caps, 0) or (
            self.caps.max_tokens and spent(self.conn, self.run_id)[0] >= self.caps.max_tokens
        ):
            raise BudgetExceededError(
                "run budget exhausted; refusing a further backend call",
                details={"rule": "budget_cap", "run_id": self.run_id})
        response = self.inner.complete(request)
        charge(self.conn, self.run_id,
               tokens=int(getattr(response, "input_tokens", 0) or 0)
               + int(getattr(response, "output_tokens", 0) or 0),
               cost_usd=float(getattr(response, "cost_usd", 0.0) or 0.0))
        return response


def pending_chars(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str, *,
    reader_lane: str | None = None, measures: PlanMeasures | None = None,
) -> tuple[int, int]:
    """``(claimable units, rendered characters)`` a worker would receive for them.

    Characters are counted as rendered for ``reader_lane`` (``measures``' reader when given),
    reusing current summaries. Read-only: a drifted unit is skipped here and deferred
    visibly when it is packed or claimed.
    """
    known: dict[tuple[str, int], UnitMeasure] = {}
    reader = reader_lane
    if measures is not None and measures.run_id == run_id:
        measures.refresh(conn, proj)
        known, reader = measures.units, measures.reader
    units = chars = 0
    for conv_id, idx in conn.execute(
        "SELECT conv_id, segment_idx FROM segment_ledger WHERE run_id = ? "
        f"AND state IN {_CLAIMABLE}", (run_id,)
    ).fetchall():
        units += 1
        measure = known.get((str(conv_id), int(idx)))
        if measure is not None and measures is not None:
            measures.reused += 1
            chars += measure.chars
            continue
        try:
            chars += map_char_len(load_view(conn, proj, run_id, conv_id, int(idx),
                                            reader_lane=reader))
        except PolicyBlockedError:
            continue  # drifted: deferred when it is packed, it costs nothing here
    return units, chars


__all__ = [
    "DEFAULT_FAST_CAP_TOKENS",
    "HEADROOM",
    "BudgetCaps",
    "MeteredBackend",
    "PlanMeasures",
    "UnitMeasure",
    "admit_pack",
    "admit_plan",
    "caps_from_run",
    "charge",
    "enforce",
    "measure_units",
    "pack_tokens",
    "pending_chars",
    "planned_reader",
    "reader_label",
    "reported_usage",
    "resolve_caps",
    "spent",
    "split_oversized",
    "unit_tokens",
]
