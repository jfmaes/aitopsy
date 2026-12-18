"""5% stratified false-negative audit (``I5``) over ``MAPPED_NO_SIGNAL`` units.

Sampling and verdict recording go through :mod:`aitopsy.board.audit` (seed-stable,
one sample minimum per ``store x length`` stratum). A miss re-queues the unit
(``MAPPED_NO_SIGNAL -> PENDING``). Strata whose Wilson upper miss bound exceeds the
threshold are escalated: their sampling rate is multiplied and the extra samples are
audited too, and re-queued misses are packed as ``map_escalated`` (one tier higher).

The auditor is pluggable: an explicit ``judge`` callable, else a backend (LLM assumes
signal was missed), else a deterministic Stage-0 signal heuristic. The auditor's
``reason`` travels with a re-queued unit into its escalated re-map (``auditor_hint``).

:func:`precision_audit` is the mirror check: a seed-stable stratified sample of the run's
*accepted* candidates (``kind | bucket | evidence tier``, at least one per stratum) is
judged for false positives (deterministic heuristic, or a ``precision.v1`` backend
judge), reporting per-stratum precision with a Wilson lower bound. The heuristic applies
the shared claim-support check (:mod:`aitopsy.policy.support`) and reports its stable
reason code (``unsupported_<reason>``), reading the cited turn when the unit is loaded.

Withdrawn evidence (:mod:`aitopsy.pipeline.withdrawal`) never reaches an auditor: audit
views drop withdrawn turns, a sampled unit with nothing left is recorded as audited by the
kernel (``reason: withdrawn``; nothing may be recovered from it, so it is not re-queued),
and a candidate whose cited turns are withdrawn is left out of the precision sample.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aitopsy.board import jobs
from aitopsy.board.audit import wilson_upper
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import InferenceBackend, InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import AuditSample, AuditState
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError, UsageError
from aitopsy.evidence.projection_history import historical_authors, thinking_turns
from aitopsy.pipeline import budget, withdrawal
from aitopsy.pipeline.pack_builder import ESCALATED_KIND, build_packs
from aitopsy.pipeline.prompts import (
    build_audit_request,
    build_precision_request,
    complete_cached,
    model_id_for,
)
from aitopsy.pipeline.provenance import chat_tier
from aitopsy.pipeline.triage import UnitView, load_view, view_signals
from aitopsy.policy.identity import direct_self_report, identity_claim, safe_synthesis
from aitopsy.policy.support import Evidence, check_support

Judge = Callable[[UnitView], tuple[bool, dict[str, Any]]]
ESCALATION_FACTOR = 4.0
MISS_THRESHOLD = 0.10
WITHDRAWN_DETAIL = {"auditor": "kernel", "reason": "withdrawn"}


def heuristic_judge(view: UnitView) -> tuple[bool, dict[str, Any]]:
    """Deterministic auditor: a unit with errors+corrections or rule edits was likely signal."""
    sig = view_signals(view)
    missed = bool(sig["git_rule"]) or (sig["errors"] > 0 and sig["corrections"] > 0)
    return missed, {"auditor": "stage0-heuristic", "signals": dict(sig)}


def backend_judge(
    config: AitopsyConfig, backend: InferenceBackend, cache_dir: Path | None = None
) -> Judge:
    def make_req(view: UnitView) -> InferenceRequest:
        return build_audit_request(
            config, view, destination=f"audit:{backend.backend_id}",
            lane=PrivacyLane(backend.lane), model_id=model_id_for(config, backend),
        )

    def judge(view: UnitView) -> tuple[bool, dict[str, Any]]:
        payload = complete_cached(backend, make_req(view), cache_dir).payload
        missed = payload.get("missed") is True
        return missed, {"auditor": backend.backend_id, "reason": str(payload.get("reason", ""))}

    judge._audit_meta = (backend, cache_dir, make_req)  # type: ignore[attr-defined]
    return judge


def _length_bucket(turns: int) -> str:
    return "short" if turns <= 20 else "medium" if turns <= 100 else "long"


def _digest(*parts: object, length: int = 32) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:length]


def sample_strata(
    conn: sqlite3.Connection, run_id: str, strata: set[str], *, rate: float, seed: str
) -> list[AuditSample]:
    """Escalated sampling restricted to ``strata`` (same ids/ordering as the board sampler)."""
    rows = conn.execute(
        "SELECT s.conv_id, s.segment_idx, cv.store_id, cl.turn_count FROM segment_ledger s "
        "JOIN chat_ledger cl ON cl.run_id = s.run_id AND cl.conv_id = s.conv_id "
        "JOIN conversations cv ON cv.conv_id = s.conv_id "
        "WHERE s.run_id = ? AND s.state = 'MAPPED_NO_SIGNAL'",
        (run_id,),
    ).fetchall()
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for row in rows:
        stratum = f"{row['store_id']}|{_length_bucket(int(row['turn_count']))}"
        if stratum in strata:
            grouped[stratum].append((row["conv_id"], int(row["segment_idx"])))
    samples: list[AuditSample] = []
    with immediate(conn):
        for stratum in sorted(grouped):
            members = sorted(grouped[stratum], key=lambda u: _digest(seed, u[0], u[1], length=64))
            for conv_id, idx in members[: max(1, math.ceil(rate * len(members)))]:
                audit_id = "au_" + _digest(run_id, conv_id, idx, length=20)
                conn.execute(
                    "INSERT OR IGNORE INTO false_neg_audit (audit_id, run_id, conv_id, "
                    "segment_idx, stratum, seed, sampled_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (audit_id, run_id, conv_id, idx, stratum, f"{seed}:escalated", utc_now_iso()),
                )
                samples.append(AuditSample(audit_id, run_id, conv_id, idx, stratum))
    return samples


def _record_audit_outcome(
    conn: sqlite3.Connection, sample: AuditSample, auditor: str,
    missed: bool, detail: dict[str, Any],
) -> tuple[int, str | None]:
    state = jobs.record_audit(
        conn, sample.audit_id, missed=missed, auditor=auditor,
        result=json.loads(json.dumps(detail, default=str)),
    )
    if state is AuditState.AUDITED_MISS:
        return 1, f"{sample.conv_id}/{sample.segment_idx}"
    return 0, None


def _audit_parallel(
    conn: sqlite3.Connection, proj: sqlite3.Connection, samples: list[AuditSample],
    judge: Judge, auditor: str, workers: int,
) -> tuple[int, int, list[str]]:
    backend, cache_dir, make_req = judge._audit_meta  # type: ignore[attr-defined]
    metered = isinstance(backend, budget.MeteredBackend)
    raw = backend.inner if metered else backend
    pending: list[tuple[AuditSample, UnitView, InferenceRequest]] = []
    audited = misses = 0
    requeued: list[str] = []
    for sample in samples:
        row = conn.execute(
            "SELECT state FROM false_neg_audit WHERE audit_id = ?", (sample.audit_id,)
        ).fetchone()
        if row is None or row[0] != AuditState.SAMPLED.value:
            continue
        try:
            view = load_view(conn, proj, sample.run_id, sample.conv_id, sample.segment_idx)
            req = make_req(view)
        except withdrawal.WithdrawnUnit:
            _record_audit_outcome(conn, sample, auditor, False, dict(WITHDRAWN_DETAIL))
            audited += 1
            continue
        except PolicyBlockedError as exc:
            det = {"auditor": "kernel", "reason": exc.details.get("rule")}
            miss, req_id = _record_audit_outcome(conn, sample, auditor, True, det)
            audited += 1
            misses += miss
            if req_id:
                requeued.append(req_id)
            continue
        pending.append((sample, view, req))
    if not pending:
        return audited, misses, requeued

    def _cap(sample: AuditSample, view: UnitView, reason: str) -> None:
        nonlocal audited, misses
        missed, detail = heuristic_judge(view)
        miss, req_id = _record_audit_outcome(
            conn, sample, auditor, missed, {**detail, "budget_capped": True, "capped_by": reason},
        )
        audited += 1
        misses += miss
        if req_id:
            requeued.append(req_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs: dict[concurrent.futures.Future[InferenceResponse], tuple[AuditSample, UnitView]] = {}
        pending_iter = iter(pending)

        def _refill() -> None:
            while len(futs) < workers:
                nxt = next(pending_iter, None)
                if nxt is None:
                    return
                sample, view, req = nxt
                if metered and (
                    not budget.admit_pack(backend.conn, backend.run_id, backend.caps, 0)
                    or (
                        backend.caps.max_tokens
                        and budget.spent(backend.conn, backend.run_id)[0]
                        >= backend.caps.max_tokens
                    )
                ):
                    _cap(sample, view, "budget_exceeded")
                    continue
                futs[pool.submit(complete_cached, raw, req, cache_dir)] = (sample, view)

        _refill()
        while futs:
            with contextlib.closing(concurrent.futures.as_completed(futs)) as it:
                fut = next(it)
            sample, view = futs.pop(fut)
            try:
                resp = fut.result()
            except PolicyBlockedError as exc:
                _cap(sample, view, exc.code)
            except AitopsyError:
                _refill()
                continue
            else:
                if metered:
                    tok = int(getattr(resp, "input_tokens", 0) or 0) + int(
                        getattr(resp, "output_tokens", 0) or 0
                    )
                    usd = float(getattr(resp, "cost_usd", 0.0) or 0.0)
                    if tok or usd:
                        budget.charge(backend.conn, backend.run_id, tokens=tok, cost_usd=usd)
                missed = resp.payload.get("missed") is True
                detail = {"auditor": raw.backend_id, "reason": str(resp.payload.get("reason", ""))}
                miss, req_id = _record_audit_outcome(conn, sample, auditor, missed, detail)
                audited += 1
                misses += miss
                if req_id:
                    requeued.append(req_id)
            _refill()
    return audited, misses, requeued


def _audit(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    samples: list[AuditSample],
    judge: Judge,
    auditor: str,
    workers: int = 1,
) -> tuple[int, int, list[str]]:
    if workers > 1 and hasattr(judge, "_audit_meta"):
        return _audit_parallel(conn, proj, samples, judge, auditor, workers)
    audited = misses = 0
    requeued: list[str] = []
    for sample in samples:
        row = conn.execute(
            "SELECT state FROM false_neg_audit WHERE audit_id = ?", (sample.audit_id,)
        ).fetchone()
        if row is None or row[0] != AuditState.SAMPLED.value:
            continue
        try:
            view = load_view(conn, proj, sample.run_id, sample.conv_id, sample.segment_idx)
        except withdrawal.WithdrawnUnit:  # nothing may be recovered: never sent, not re-queued
            missed, detail = False, dict(WITHDRAWN_DETAIL)
        except PolicyBlockedError as exc:  # drifted projection: re-queue so it is re-packed
            missed, detail = True, {"auditor": "kernel", "reason": exc.details.get("rule")}
        else:
            try:
                missed, detail = judge(view)
            except PolicyBlockedError as exc:  # budget/airlock capped: zero-cost fallback
                missed, detail = heuristic_judge(view)
                detail = {**detail, "budget_capped": True, "capped_by": exc.code}
            except AitopsyError:  # an unavailable auditor leaves the sample SAMPLED
                continue
        miss, req_id = _record_audit_outcome(conn, sample, auditor, missed, detail)
        audited += 1
        misses += miss
        if req_id:
            requeued.append(req_id)
    return audited, misses, requeued


def _filter_escalated_strata(
    conn: sqlite3.Connection, run_id: str, escalated: dict[str, float]
) -> dict[str, float]:
    """Require ``misses >= 2`` or ``audited >= 3`` so a single 1/1 miss won't escalate."""
    if not escalated:
        return {}
    counts = {
        str(stratum): (int(misses or 0), int(audited or 0))
        for stratum, misses, audited in conn.execute(
            "SELECT stratum, SUM(state = 'AUDITED_MISS'), SUM(state <> 'SAMPLED') "
            "FROM false_neg_audit WHERE run_id = ? GROUP BY stratum",
            (run_id,),
        )
    }
    return {
        stratum: bound
        for stratum, bound in escalated.items()
        if (c := counts.get(stratum, (0, 0)))[0] >= 2 or c[1] >= 3
    }


def run_false_negative_audit(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    *,
    rate: float = 0.05,
    seed: str = "0",
    judge: Judge | None = None,
    auditor: str = "stage0-heuristic",
    threshold: float = MISS_THRESHOLD,
    escalation_factor: float = ESCALATION_FACTOR,
    workers: int = 1,
) -> dict[str, Any]:
    """Sample, audit, re-queue misses, and escalate strata breaching the miss bound."""
    judge = judge or heuristic_judge
    samples = jobs.sample_false_negatives(conn, run_id, rate=rate, seed=seed)
    audited, misses, requeued = _audit(conn, proj, samples, judge, auditor, workers=workers)
    escalated = _filter_escalated_strata(
        conn, run_id, jobs.strata_to_escalate(conn, run_id, threshold=threshold)
    )
    escalated_rate = min(1.0, rate * escalation_factor)
    extra: list[AuditSample] = []
    if escalated:
        extra = sample_strata(conn, run_id, set(escalated), rate=escalated_rate, seed=seed)
        more_audited, more_misses, more_requeued = _audit(
            conn, proj, extra, judge, auditor, workers=workers
        )
        audited += more_audited
        misses += more_misses
        requeued += more_requeued
    return {
        "rate": rate,
        "sampled": len({s.audit_id for s in [*samples, *extra]}),
        "audited": audited,
        "misses": misses,
        "requeued": requeued,
        "escalated_strata": {
            s: {"upper_bound": round(b, 4), "rate": escalated_rate} for s, b in escalated.items()
        },
        "escalation_samples": len(extra),
    }


def audit_pull_run(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    *,
    rate: float = 0.05,
    preset: str = "balanced",
    judge: Judge | None = None,
) -> dict[str, Any]:
    """Pull-mode (``work_pull``) audit before finalize; misses are re-packed for workers.

    Audit ids are stable per unit, so re-running after workers re-map a miss never
    re-audits it (no re-queue loop).
    """
    audit = run_false_negative_audit(
        conn, proj, run_id, rate=rate, seed=f"{run_id}:pull", judge=judge
    )
    if audit["requeued"]:
        audit["packs"] = build_packs(
            conn, proj, run_id, preset=preset, kind=ESCALATED_KIND,
            priority_boost=1000,
        )
    return audit


# -- false-positive (precision) audit -------------------------------------------------
PrecisionJudge = Callable[[UnitView | None, sqlite3.Row], tuple[bool, dict[str, Any]]]
_TRANSIENT_RE = re.compile(
    r"(?i)\b(?:pid \d+|port \d{2,5} (?:is )?(?:in use|busy)|right now|currently running|"
    r"just now|this session|temporar(?:y|ily)|/tmp/|\b[0-9a-f]{12,40}\b)"
)
_NON_EVIDENCE_AUTHORS = frozenset({"tool_call", "tool_result", "system", "harness_injected"})
def _cited_authors(
    conn: sqlite3.Connection, cand: sqlite3.Row, proj: sqlite3.Connection | None = None,
) -> tuple[list[str], bool]:
    try:
        span = SpanRef.parse(str(cand["span_ref"]))
    except (UsageError, ValueError):
        return [], False
    if proj is not None:
        run = str(cand["run_id"])
        frozen = historical_authors(conn, proj, run, span.conv_id)
        if frozen is not None:
            cited = [author for turn, author in frozen.items()
                     if span.turn_start <= turn <= span.turn_end]
            hidden = thinking_turns(conn, proj, run, span.conv_id)
            return cited, any(span.turn_start <= t <= span.turn_end for t in hidden)
    rows = conn.execute(
        "SELECT author_kind,message_kind FROM events WHERE conv_id=? "
        "AND turn_index BETWEEN ? AND ?",
        (span.conv_id, span.turn_start, span.turn_end)).fetchall()
    return [str(r[0]) for r in rows], any(r[1] == "thinking" for r in rows)


def precision_stratum(
    conn: sqlite3.Connection, cand: sqlite3.Row, proj: sqlite3.Connection | None = None,
) -> str:
    authors, hidden = _cited_authors(conn, cand, proj)
    tier = "thinking" if hidden else chat_tier(authors)
    return f"{cand['kind']}|{cand['bucket'] or 'none'}|{tier}"


def sample_precision(
    conn: sqlite3.Connection, run_id: str, *, rate: float = 0.05, seed: str = "0",
    proj: sqlite3.Connection | None = None, withdrawn: list[str] | None = None,
) -> list[tuple[str, sqlite3.Row]]:
    """Seed-stable stratified sample ``(stratum, candidate)`` (>= 1 per stratum).

    Candidates citing withdrawn evidence are never sampled (no judge may read them); their
    ids are appended to ``withdrawn`` when a list is given.
    """
    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    affected = withdrawal.conversations_with_blocks(conn, (str(r[0]) for r in conn.execute(
        "SELECT DISTINCT conv_id FROM candidates WHERE run_id = ?", (run_id,))))
    for cand in conn.execute(
        "SELECT * FROM candidates WHERE run_id = ? ORDER BY candidate_id", (run_id,)
    ):
        if str(cand["conv_id"]) in affected and withdrawal.refs_withheld(
                conn, proj, [str(cand["span_ref"])]):
            if withdrawn is not None:
                withdrawn.append(str(cand["candidate_id"]))
            continue
        grouped[precision_stratum(conn, cand, proj)].append(cand)
    picked: list[tuple[str, sqlite3.Row]] = []
    for stratum in sorted(grouped):
        members = sorted(grouped[stratum],
                         key=lambda c: _digest(seed, "precision", c["candidate_id"], length=64))
        picked += [(stratum, c) for c in members[: max(1, math.ceil(rate * len(members)))]]
    return picked


def _quote_evidence(view: UnitView | None, cand: sqlite3.Row, quote: str) -> Evidence:
    """The candidate's quote with its cited turn as context when the unit is loaded."""
    try:
        span = SpanRef.parse(str(cand["span_ref"]))
    except (UsageError, ValueError):
        return Evidence(quote)
    turn = view.texts_by_turn().get(span.turn_start) if view is not None else None
    if turn is not None and turn[span.char_start:span.char_end] == quote:
        return Evidence(quote, context=turn, offset=span.char_start)
    return Evidence(quote)


def heuristic_precision_judge(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None = None,
) -> PrecisionJudge:
    """Deterministic false-positive screen over the candidate and its cited turns."""
    from aitopsy.pipeline.anchors import FILLER_RE, norm

    def judge(view: UnitView | None, cand: sqlite3.Row) -> tuple[bool, dict[str, Any]]:
        authors, hidden = _cited_authors(conn, cand, proj)
        claim = str(cand["claim"] or "")
        reasons: list[str] = []
        if hidden:
            reasons.append("thinking_evidence")
        if authors and set(authors) <= _NON_EVIDENCE_AUTHORS:
            reasons.append("evidence_is_tool_or_harness")
        if FILLER_RE.search(claim):
            reasons.append("filler_claim")
        if _TRANSIENT_RE.search(claim):
            reasons.append("transient_value")
        anchors = [a for a in json.loads(cand["anchors_json"] or "[]") if isinstance(a, str)]
        quote = norm(str(cand["quote"] or ""))
        if anchors and not any(norm(a.strip("`")) in quote for a in anchors) and view is None:
            reasons.append("anchor_outside_quote")
        if view is not None and quote and quote not in norm(view.text):
            reasons.append("quote_not_in_unit")
        tier = chat_tier(authors)
        raw_quote = str(cand["quote"] or "")
        if identity_claim(claim) or identity_claim(raw_quote):
            if (tier != "human_verified" or len(authors) != 1
                    or not direct_self_report(claim, raw_quote, raw_quote)):
                reasons.append("uncorroborated_identity_claim")
        elif not safe_synthesis(claim, [raw_quote]):
            reasons.append("unquoted_domain")
        elif tier == "assistant_uncorroborated" and cand["kind"] == "preference":
            reasons.append("uncorroborated_identity_claim")
        if raw_quote.strip() and not identity_claim(claim) and not identity_claim(raw_quote):
            support = check_support(claim, [_quote_evidence(view, cand, raw_quote)])
            if not support:
                reasons.append(f"unsupported_{support.reason}")
        return bool(reasons), {"auditor": "precision-heuristic", "reasons": reasons}

    return judge


def backend_precision_judge(
    config: AitopsyConfig, backend: InferenceBackend, cache_dir: Path | None = None
) -> PrecisionJudge:
    def judge(view: UnitView | None, cand: sqlite3.Row) -> tuple[bool, dict[str, Any]]:
        if view is None:
            return False, {"auditor": backend.backend_id, "skipped": "no_view"}
        req = build_precision_request(
            config, view, dict(cand), destination=f"audit:{backend.backend_id}",
            lane=PrivacyLane(backend.lane), model_id=model_id_for(config, backend),
        )
        payload = complete_cached(backend, req, cache_dir).payload
        return payload.get("false_positive") is True, {
            "auditor": backend.backend_id, "reason": str(payload.get("reason", ""))[:300]}

    return judge


def precision_audit(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection | None,
    run_id: str,
    *,
    rate: float = 0.05,
    seed: str = "0",
    judge: PrecisionJudge | None = None,
) -> dict[str, Any]:
    """Stratified false-positive audit of accepted candidates (read-only report)."""
    judge = judge or heuristic_precision_judge(conn, proj)
    strata: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []
    withdrawn: list[str] = []
    for stratum, cand in sample_precision(conn, run_id, rate=rate, seed=seed, proj=proj,
                                          withdrawn=withdrawn):
        view: UnitView | None = None
        if proj is not None:
            try:
                view = load_view(conn, proj, run_id, str(cand["conv_id"]),
                                 int(cand["segment_idx"]))
            except (AitopsyError, sqlite3.Error):
                view = None
        false_positive, detail = judge(view, cand)
        entry = strata.setdefault(stratum, {"sampled": 0, "false_positives": 0})
        entry["sampled"] += 1
        entry["false_positives"] += int(false_positive)
        if false_positive and len(flagged) < 100:
            flagged.append({"candidate_id": cand["candidate_id"], "stratum": stratum, **detail})
    sampled = sum(s["sampled"] for s in strata.values())
    fps = sum(s["false_positives"] for s in strata.values())
    for entry in strata.values():
        n, fp = entry["sampled"], entry["false_positives"]
        entry["precision"] = round(1 - fp / n, 4) if n else None
        entry["precision_lower"] = round(1 - wilson_upper(fp, n), 4) if n else None
    out = {
        "run_id": run_id, "rate": rate, "sampled": sampled, "false_positives": fps,
        "precision": round(1 - fps / sampled, 4) if sampled else None,
        "precision_lower": round(1 - wilson_upper(fps, sampled), 4) if sampled else None,
        "strata": dict(sorted(strata.items())), "flagged": flagged,
    }
    if withdrawn:
        out["withdrawn_skipped"] = len(withdrawn)  # a count: never ids or text
    return out


def audit_status(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    """Audit coverage for ``I5``: NO_SIGNAL strata without any audited sample."""
    rows = conn.execute(
        "SELECT stratum, state, COUNT(*) FROM false_neg_audit WHERE run_id = ? "
        "GROUP BY stratum, state",
        (run_id,),
    ).fetchall()
    by_stratum: dict[str, dict[str, int]] = defaultdict(dict)
    for stratum, state, count in rows:
        by_stratum[stratum][state] = int(count)
    no_signal = conn.execute(
        "SELECT COUNT(*) FROM segment_ledger WHERE run_id = ? AND state = 'MAPPED_NO_SIGNAL'",
        (run_id,),
    ).fetchone()[0]
    pending = sum(v.get(AuditState.SAMPLED.value, 0) for v in by_stratum.values())
    capped = conn.execute(
        "SELECT COUNT(*) FROM false_neg_audit WHERE run_id = ? "
        "AND json_extract(result_json, '$.budget_capped') = 1", (run_id,)).fetchone()[0]
    return {"no_signal_units": int(no_signal), "strata": dict(by_stratum), "unaudited": pending,
            "budget_capped": int(capped)}


__all__ = [
    "ESCALATION_FACTOR",
    "MISS_THRESHOLD",
    "Judge",
    "PrecisionJudge",
    "audit_pull_run",
    "audit_status",
    "backend_judge",
    "backend_precision_judge",
    "heuristic_judge",
    "heuristic_precision_judge",
    "precision_audit",
    "precision_stratum",
    "run_false_negative_audit",
    "sample_precision",
    "sample_strata",
]
