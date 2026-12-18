"""Idempotent ``observational.v1`` catch-up over completed runs, plus advisory evaluation.

:func:`observe_completed_run` replays every session of the completed runs up to and
including ``run_id`` against each active intervention's frozen observation spec and
records at most one Bernoulli trial per ``(intervention, conv_id)``. Sessions already
covered by legacy unkeyed aggregate observations (ending at or before the latest
``conv_id IS NULL`` observation) are skipped, so nothing is double counted.
:func:`evaluate_interventions` only *recommends*: it never applies, promotes or
reverts anything.

A session is replayed from what it may still supply now (the same rule as
:func:`~aitopsy.utilization.board_sessions.load_board_sessions`): a conversation withdrawn
whole or in a restricted project is skipped (judged without reading workspace metadata), a
withdrawn turn, an echo of withdrawn words or (when text is read) a turn whose projected row
is not the board's event gives no text, author or tool metadata, and an annotation or
friction pattern built on such a turn is ignored. Kept events carry their true
``turn_index``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections import Counter
from typing import Any

from aitopsy.board import interventions as iv
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import InterventionState
from aitopsy.errors import UsageError
from aitopsy.evidence.projection_identity import board_snapshot
from aitopsy.paths import AppPaths
from aitopsy.utilization.board_sessions import TurnProof, event_meta, prove_turns
from aitopsy.utilization.evaluator import ACTIVE_STATES, LoopPolicy, decide
from aitopsy.utilization.observation_match import (
    explain_session,
    parse_ts,
    pattern_hash,
    payload_pattern,
    spec_status,
)

_EXCLUDED = ("EXCLUDED_DUPLICATE_LINEAGE", "EXCLUDED_DUPLICATE_PREFIX", "EXCLUDED_USER")
_REGIME_STATES = sorted(s.value for s in ACTIVE_STATES)


def _run(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise UsageError(f"unknown run {run_id}", details={"run_id": run_id})
    return row


def _spec(conn: sqlite3.Connection, row: sqlite3.Row) -> Any:
    """Frozen regime spec, else the proposal's preregistered spec (never guessed)."""
    for raw in (row["regime_json"],):
        with contextlib.suppress(TypeError, ValueError):
            data = json.loads(raw or "{}")
            if isinstance(data, dict) and data.get("schema"):
                return data
    if "observation_spec_json" not in iv.columns(conn, "utilization_proposals"):
        return None
    hit = conn.execute(
        "SELECT observation_spec_json FROM utilization_proposals WHERE proposal_id = ?",
        (row["proposal_id"],),
    ).fetchone()
    with contextlib.suppress(TypeError, ValueError):
        return json.loads(hit[0]) if hit is not None and hit[0] else None
    return None


def _session_convs(conn: sqlite3.Connection, run: sqlite3.Row) -> list[str]:
    marks = ",".join("?" for _ in _EXCLUDED)
    rows = conn.execute(
        "SELECT DISTINCT l.conv_id FROM chat_ledger l JOIN runs r ON r.run_id = l.run_id "
        f"WHERE r.status = 'COMPLETED' AND l.state NOT IN ({marks}) AND "
        "(r.run_id = ? OR COALESCE(r.completed_at, '') <= COALESCE(?, '')) ORDER BY l.conv_id",
        (*_EXCLUDED, run["run_id"], run["completed_at"]),
    ).fetchall()
    return [str(r[0]) for r in rows]


def _guard(conn: sqlite3.Connection, config: Any = None) -> Any:
    from aitopsy.mcp.guard import EvidenceGuard  # mcp imports utilization

    return EvidenceGuard.load(conn, config, "")


def _cites_withheld(raw: Any, conv_id: str, proof: TurnProof, guard: Any) -> bool:
    """A friction event's SpanRef points at a withheld turn (unreadable: assume it does).

    A pointer into another conversation is judged by the suppression index alone, so no
    workspace metadata is read for it.
    """
    if raw is None:
        return False
    try:
        span = SpanRef.parse(str(raw))
    except Exception:  # a malformed pointer cannot be cleared
        return True
    if span.conv_id != conv_id:
        return guard.index.blocks_ref(span.format())
    return proof.touches(span.turn_start, span.turn_end)


def _load_session(
    conn: sqlite3.Connection, conv_id: str, proj: sqlite3.Connection | None, *,
    guard: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """One session's observation inputs, from what it may still supply (module doc).

    ``None`` for an unknown conversation, one withdrawn whole or one in a restricted project
    (judged by its key: no workspace metadata is read here). ``guard`` (an
    :class:`~aitopsy.mcp.guard.EvidenceGuard`) is loaded when not given; the board and the
    projection are each read through one snapshot.
    """
    from aitopsy.pipeline import withdrawal  # pipeline imports utilization

    if guard is None:
        guard = _guard(conn)
    if not conn.in_transaction:  # fill the per-connection copy cache outside the snapshot
        withdrawal.for_conversation(conn, conv_id)
    with board_snapshot(conn), (board_snapshot(proj) if proj is not None
                                else contextlib.nullcontext()):
        return _read_session(conn, conv_id, proj, guard)


def _read_session(
    conn: sqlite3.Connection, conv_id: str, proj: sqlite3.Connection | None, guard: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    cols = iv.columns(conn, "conversations")
    model = ", model" if "model" in cols else ""
    conv = conn.execute(
        f"SELECT conv_id, project_key, started_at, ended_at{model} FROM conversations "
        "WHERE conv_id = ?",
        (conv_id,),
    ).fetchone()
    if conv is None or (conv["project_key"] and guard.matcher.match_key(str(conv["project_key"]))):
        return None
    rows = conn.execute(
        "SELECT * FROM events WHERE conv_id = ? ORDER BY turn_index", (conv_id,)
    ).fetchall()
    try:
        proof = prove_turns(conn, proj, conv_id, rows, guard)
    except sqlite3.Error:
        if proj is None:
            raise
        proof = prove_turns(conn, None, conv_id, rows, guard)  # unreadable: no text, as before
    if proof.whole:
        return None  # withdrawn whole since the run completed: never observed
    outcome, task_class = "unknown", None
    if iv.has_table(conn, "episode_annotations"):
        notes = [n for n in conn.execute(
            "SELECT outcome, task_class, turn_start, turn_end FROM episode_annotations "
            "WHERE conv_id = ? ORDER BY turn_end DESC, turn_start DESC",
            (conv_id,),
        ).fetchall() if not proof.touches(n["turn_start"], n["turn_end"])]
        if notes:
            outcome = str(notes[0]["outcome"] or "unknown")
            task_class = next((n["task_class"] for n in notes if n["task_class"]), None)
    patterns = []
    for det, raw, ref in conn.execute(
        "SELECT detector_id, payload_json, span_ref FROM friction_events WHERE conv_id = ?",
        (conv_id,),
    ):
        if _cites_withheld(ref, conv_id, proof, guard):
            continue  # derived from a turn this session may no longer supply
        with contextlib.suppress(TypeError, ValueError):
            payload = json.loads(raw or "{}")
            if isinstance(payload, dict):
                patterns.append(pattern_hash(str(det), payload_pattern(payload)))
    has_meta = "meta_json" in iv.columns(conn, "events")
    events = [
        {
            "turn_index": int(e["turn_index"]),
            "author_kind": e["author_kind"],
            "text": proof.texts.get(int(e["turn_index"]), ""),
            "meta": event_meta(e["meta_json"]) if has_meta else {},
        }
        for e in rows if proof.usable(e["turn_index"])
    ]
    session = {
        "conv_id": conv_id,
        "project_key": conv["project_key"],
        "model": conv["model"] if model else None,
        "task_class": task_class,
        "outcome": outcome,
        "friction_patterns": patterns,
        "started_at": conv["started_at"],
        "ended_at": conv["ended_at"],
    }
    return session, events


def _legacy_boundary(conn: sqlite3.Connection, intervention_id: str) -> Any:
    row = conn.execute(
        "SELECT MAX(observed_at) FROM intervention_observations "
        "WHERE intervention_id = ? AND conv_id IS NULL",
        (intervention_id,),
    ).fetchone()
    return parse_ts(row[0])[0] if row is not None and row[0] else None


def _open_projection(paths: AppPaths) -> sqlite3.Connection | None:
    from aitopsy.pipeline.ingest import open_run_projection

    try:
        return open_run_projection(paths)
    except (OSError, sqlite3.Error):
        return None


def observe_completed_run(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, run_id: str
) -> dict[str, int]:
    """Record per-session trials for every active intervention (idempotent catch-up)."""
    run = _run(conn, run_id)
    counts: Counter[str] = Counter(
        {
            k: 0
            for k in (
                "interventions",
                "sessions",
                "observed",
                "duplicates",
                "conflicts",
                "excluded",
                "unmeasurable",
                "legacy_boundary",
            )
        }
    )
    if run["status"] != "COMPLETED":
        counts["run_not_completed"] = 1
        return dict(counts)
    if "conv_id" not in iv.columns(conn, "intervention_observations"):
        counts["unsupported_board"] = 1
        return dict(counts)
    marks = ",".join("?" for _ in _REGIME_STATES)
    ivs = conn.execute(
        f"SELECT * FROM interventions WHERE state IN ({marks}) AND applied_at IS NOT NULL "
        "ORDER BY intervention_id",
        _REGIME_STATES,
    ).fetchall()
    counts["interventions"] = len(ivs)
    plans = []
    for row in ivs:
        spec = _spec(conn, row)
        status = spec_status(spec)
        if status is not None:
            counts["unmeasurable" if status == "unmeasurable" else f"excluded:{status}"] += 1
            continue
        plans.append((row, spec, _legacy_boundary(conn, row["intervention_id"])))
    if not plans:
        return dict(counts)
    needs_text = any(p[1]["predicates"].get("prompt_signatures") for p in plans)
    proj = _open_projection(paths) if needs_text else None
    guard = _guard(conn, config)
    try:
        for conv_id in _session_convs(conn, run):
            loaded = _load_session(conn, conv_id, proj, guard=guard)
            if loaded is None:
                continue
            session, events = loaded
            counts["sessions"] += 1
            for row, spec, boundary in plans:
                ended = parse_ts(session["ended_at"])[0]
                if boundary is not None and ended is not None and ended <= boundary:
                    counts["legacy_boundary"] += 1
                    continue
                obs, reason = explain_session(
                    spec,
                    session,
                    activated_at=row["applied_at"],
                    started_at=session["started_at"],
                    ended_at=session["ended_at"],
                    events=events,
                )
                if obs is None:
                    counts["excluded"] += 1
                    counts[f"excluded:{reason}"] += 1
                    continue
                _stats, outcome = iv.observe_session(
                    conn,
                    row["intervention_id"],
                    successes=obs.successes,
                    failures=obs.failures,
                    arm=obs.arm,
                    note=obs.reason,
                    conv_id=obs.conv_id,
                )
                key = {"recorded": "observed", "duplicate": "duplicates"}.get(outcome, "conflicts")
                counts[key] += 1
    finally:
        if proj is not None:
            proj.close()
    return dict(counts)


def _item(conn: sqlite3.Connection, intervention_id: str, policy: LoopPolicy) -> dict[str, Any]:
    dec = decide(conn, intervention_id, policy)
    rep, rates = dec.report, dec.rates
    return {
        "intervention_id": intervention_id,
        "state": dec.state.value,
        "recommended": dec.recommended.value if dec.recommended else None,
        "rollback_recommended": dec.rollback_recommended,
        "reason": dec.reason,
        "verdict": rep.verdict.value,
        "p_gain": round(rep.p_gain, 6),
        "p_worse": round(rep.p_worse, 6),
        "guardrail_ok": rep.guardrail_ok,
        "causal_label": rep.label.value,
        "treated_n": rates.treated_n,
        "baseline_n": rates.baseline_n,
        "treated_rate": round(rates.treated_rate, 6),
        "baseline_rate": round(rates.baseline_rate, 6),
        "min_observations": policy.min_observations,
    }


def evaluate_interventions(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    *,
    intervention_id: str | None = None,
) -> dict[str, Any]:
    """Advisory recommendations (never applied) for one or every live intervention."""
    del paths
    policy = LoopPolicy.from_config(config.utilization)
    if intervention_id is not None:
        if (
            conn.execute(
                "SELECT 1 FROM interventions WHERE intervention_id = ?", (intervention_id,)
            ).fetchone()
            is None
        ):
            raise UsageError(
                f"unknown intervention {intervention_id}",
                details={"intervention_id": intervention_id},
            )
        ids = [intervention_id]
    else:
        states = sorted({*_REGIME_STATES, InterventionState.REGRESSED.value})
        marks = ",".join("?" for _ in states)
        ids = [
            str(r[0])
            for r in conn.execute(
                f"SELECT intervention_id FROM interventions WHERE state IN ({marks}) "
                "ORDER BY intervention_id",
                states,
            )
        ]
    items = [_item(conn, i, policy) for i in ids]
    return {"evaluated": len(items), "advisory": True, "items": items}


__all__ = ["evaluate_interventions", "observe_completed_run"]
