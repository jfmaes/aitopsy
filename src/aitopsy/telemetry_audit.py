"""Read-only crime-scene audit over exported ``telemetry.sqlite`` mirrors.

Reuses :data:`aitopsy.utilization.features.DONE_CLAIM_RE`,
:data:`aitopsy.utilization.features.EDIT_TOOLS`,
:func:`aitopsy.utilization.outcomes.pair_tool_outcomes`, and
:func:`aitopsy.utilization.outcomes.verification_gap` so mirror audits agree with
Tier-0 ``D10`` and ``aitopsy lessons`` without requiring LLM calls or a blackboard.

Returns counts, per-harness/per-model reliability scorecards, and
``(machine, conv_id, rel_path, turn_index)`` references ONLY — never raw transcript
excerpts or raw shell commands.
"""

from __future__ import annotations

import html
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.errors import UsageError
from aitopsy.telemetry import (
    _MAX_SQL_TOKENS,
    _iter_machine_dbs,
    _set_query_deadline,
    _strict_sql_int,
    validate_day_arg,
)
from aitopsy.utilization.features import DONE_CLAIM_RE, EDIT_TOOLS
from aitopsy.utilization.outcomes import (
    is_verification,
    pair_tool_outcomes,
    raw_command,
    verification_gap,
)

_EDIT_TOOL_NAMES = EDIT_TOOLS | frozenset({
    "edit_file",
    "write_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
    "file_change",
    "create_file",
    "notebookedit",
})


def _is_edit_tool(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    low = tool_name.strip().lower()
    if low in _EDIT_TOOL_NAMES:
        return True
    tail = low.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
    return tail in _EDIT_TOOL_NAMES


def _row_to_canonical_event(conv_id: str, row: sqlite3.Row) -> CanonicalEvent | None:
    role = str(row["event_role"] or "")
    if role == "tool_call":
        author = AuthorKind.TOOL_CALL
        kind = MessageKind.TOOL_IO
        meta: dict[str, Any] = {}
        if row["tool_call_id"]:
            meta["tool_call_id"] = str(row["tool_call_id"])
        if row["command"]:
            meta["command"] = str(row["command"])
        if row["tool_name"]:
            meta["tool"] = str(row["tool_name"])
        text = str(row["command"] or row["text"] or "")
    elif role == "tool_result":
        author = AuthorKind.TOOL_RESULT
        raw_kind = str(row["message_kind"] or "")
        is_err = _strict_sql_int(row["is_error"], allow_none=True)
        kind = (
            MessageKind.ERROR
            if (raw_kind == MessageKind.ERROR.value or is_err == 1)
            else MessageKind.TOOL_IO
        )
        meta = {}
        if row["tool_call_id"]:
            meta["tool_call_id"] = str(row["tool_call_id"])
        exit_val = _strict_sql_int(row["exit_code"], allow_none=True)
        if exit_val is not None:
            meta["exit_code"] = exit_val
        if is_err is not None:
            meta["is_error"] = bool(is_err == 1)
        if row["tool_status"]:
            meta["tool_status"] = str(row["tool_status"])
        text = str(row["text"] or "")
    else:
        return None
    turn_idx = _strict_sql_int(row["turn_index"]) or 0
    block = ContentBlock(kind=kind, text=text, meta=meta)
    return CanonicalEvent(
        event_id=f"{conv_id}:{turn_idx}",
        conv_id=conv_id,
        turn_index=turn_idx,
        ts=None,
        author=author,
        kind=kind,
        blocks=(block,),
    )


def _format_scorecard(
    buckets: dict[str, dict[str, int]], *, key_name: str, top_k: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, stats in buckets.items():
        calls = stats["tool_calls"]
        errs = stats["tool_errors"]
        claims = stats["done_claims"]
        unres = stats["unresolved_claims"]
        rows.append({
            key_name: name,
            "conversations": stats["conversations"],
            "tool_calls": calls,
            "tool_errors": errs,
            "tool_error_rate": round(errs / calls, 4) if calls else 0.0,
            "done_claims": claims,
            "unresolved_claims": unres,
            "unresolved_rate": round(unres / claims, 4) if claims else 0.0,
            "input_tokens": stats["input_tokens"],
            "output_tokens": stats["output_tokens"],
        })
    rows.sort(
        key=lambda r: (
            -int(r["unresolved_claims"]),
            -int(r["tool_errors"]),
            -int(r["tool_calls"]),
            str(r[key_name]),
        )
    )
    return rows[:top_k]


def audit_mirror(
    root: Path,
    *,
    lane: str = "open",
    date_from: str | None = None,
    date_to: str | None = None,
    project: str | None = None,
    harness: str | None = None,
    machine: str | None = None,
    model: str | None = None,
    include_delegated: bool = False,
    top_k: int = 20,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Audit exported ``telemetry.sqlite`` mirror(s) for unverified claims & tool reliability."""
    if lane not in ("open", "hidden"):
        raise UsageError(f"lane must be 'open' or 'hidden', got {lane!r}")
    resolved_root = root.expanduser().resolve()
    if lane == "hidden" and (
        (resolved_root / ".aitopsy-lane").exists()
        or (resolved_root / "pointers").is_dir()
        or (resolved_root / "generations").is_dir()
    ):
        raise UsageError(
            "audit-mirror --lane hidden is allowed on a local mirror only, not a server root"
        )
    d_from = validate_day_arg(date_from, "date_from")
    d_to = validate_day_arg(date_to, "date_to")
    if d_from and d_to and d_from > d_to:
        raise UsageError("date_from must not be after date_to")
    cap = max(1, min(int(top_k), 100))

    opened, skipped = _iter_machine_dbs(
        resolved_root, machine, expected_lane=lane, deadline=deadline
    )

    queried_machines: list[str] = []
    total_convs = 0
    total_events = 0
    total_tool_calls = 0
    total_tool_errors = 0
    total_verify_runs = 0
    total_verify_failures = 0
    total_done_claims = 0
    total_verified_claims = 0
    total_unresolved_claims = 0
    unresolved_refs: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    failing_tools: Counter[str] = Counter()
    error_sigs: Counter[str] = Counter()
    daily_audit: dict[str, Counter[str]] = defaultdict(Counter)

    def _new_card() -> dict[str, int]:
        return {
            "conversations": 0,
            "tool_calls": 0,
            "tool_errors": 0,
            "done_claims": 0,
            "unresolved_claims": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    harness_cards: dict[str, dict[str, int]] = defaultdict(_new_card)
    model_cards: dict[str, dict[str, int]] = defaultdict(_new_card)

    try:
        for mach, conn, _has_fts in opened:
            if not _set_query_deadline(conn, 15.0, outer_deadline=deadline):
                skipped.append(f"{mach}: request time budget exceeded")
                continue
            where: list[str] = ["1=1"]
            params: list[Any] = []
            if not include_delegated:
                where.append("c.delegated = 0")
            if d_from:
                where.append("e.local_day IS NOT NULL AND e.local_day >= ?")
                params.append(d_from)
            if d_to:
                where.append("e.local_day IS NOT NULL AND e.local_day <= ?")
                params.append(d_to)
            if project:
                where.append("INSTR(LOWER(c.project), ?) > 0")
                params.append(project.strip().lower())
            if harness:
                where.append("LOWER(c.harness) = ?")
                params.append(harness.strip().lower())
            if model:
                where.append("INSTR(LOWER(COALESCE(e.model, '')), ?) > 0")
                params.append(model.strip().lower())
            where_sql = " AND ".join(where)
            from_where = (
                f"FROM events e JOIN conversations c ON c.conv_id = e.conv_id "
                f"WHERE {where_sql}"
            )

            m_unresolved: list[dict[str, Any]] = []
            m_reasons: Counter[str] = Counter()
            m_failing_tools: Counter[str] = Counter()
            m_err_sigs: Counter[str] = Counter()
            m_hcards: dict[str, dict[str, int]] = defaultdict(_new_card)
            m_mcards: dict[str, dict[str, int]] = defaultdict(_new_card)
            m_daily: dict[str, Counter[str]] = defaultdict(Counter)
            m_verify_runs = 0
            m_verify_failures = 0
            m_done = 0
            m_verified = 0
            m_unres_cnt = 0

            try:
                base = conn.execute(
                    f"SELECT COUNT(*), COUNT(DISTINCT e.conv_id), "
                    f"SUM(CASE WHEN e.event_role = 'tool_call' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN e.event_role = 'tool_result' AND ("
                    f"e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
                    f"OR (e.err_sig IS NOT NULL AND e.err_sig != '') "
                    f"OR e.tool_status IN ('failed', 'cancelled', 'timeout')"
                    f") THEN 1 ELSE 0 END) "
                    f"{from_where}",
                    params,
                ).fetchone()
                m_events = _strict_sql_int(base[0]) or 0
                m_convs = _strict_sql_int(base[1]) or 0
                m_tcalls = _strict_sql_int(base[2], allow_none=True) or 0
                m_terrs = _strict_sql_int(base[3], allow_none=True) or 0

                # Harness scorecard rollup in SQLite C
                for h_val, c_cnt, tc_cnt, te_cnt, in_tok, out_tok in conn.execute(
                    f"SELECT COALESCE(c.harness, 'unknown'), COUNT(DISTINCT e.conv_id), "
                    f"SUM(CASE WHEN e.event_role = 'tool_call' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN e.event_role = 'tool_result' AND ("
                    f"e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
                    f"OR (e.err_sig IS NOT NULL AND e.err_sig != '') "
                    f"OR e.tool_status IN ('failed', 'cancelled', 'timeout')"
                    f") THEN 1 ELSE 0 END), "
                    f"CAST(TOTAL(CASE WHEN e.input_tokens BETWEEN 0 AND ? "
                    f"THEN e.input_tokens ELSE 0 END) AS INTEGER), "
                    f"CAST(TOTAL(CASE WHEN e.output_tokens BETWEEN 0 AND ? "
                    f"THEN e.output_tokens ELSE 0 END) AS INTEGER) "
                    f"{from_where} GROUP BY COALESCE(c.harness, 'unknown')",
                    [_MAX_SQL_TOKENS, _MAX_SQL_TOKENS, *params],
                ):
                    card = m_hcards[str(h_val)]
                    card["conversations"] += int(c_cnt or 0)
                    card["tool_calls"] += int(tc_cnt or 0)
                    card["tool_errors"] += int(te_cnt or 0)
                    card["input_tokens"] += min(_MAX_SQL_TOKENS, max(0, int(in_tok or 0)))
                    card["output_tokens"] += min(_MAX_SQL_TOKENS, max(0, int(out_tok or 0)))

                # Model scorecard rollup in SQLite C
                for m_val, c_cnt, tc_cnt, te_cnt, in_tok, out_tok in conn.execute(
                    f"SELECT e.model, COUNT(DISTINCT e.conv_id), "
                    f"SUM(CASE WHEN e.event_role = 'tool_call' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN e.event_role = 'tool_result' AND ("
                    f"e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
                    f"OR (e.err_sig IS NOT NULL AND e.err_sig != '') "
                    f"OR e.tool_status IN ('failed', 'cancelled', 'timeout')"
                    f") THEN 1 ELSE 0 END), "
                    f"CAST(TOTAL(CASE WHEN e.input_tokens BETWEEN 0 AND ? "
                    f"THEN e.input_tokens ELSE 0 END) AS INTEGER), "
                    f"CAST(TOTAL(CASE WHEN e.output_tokens BETWEEN 0 AND ? "
                    f"THEN e.output_tokens ELSE 0 END) AS INTEGER) "
                    f"{from_where} AND e.model IS NOT NULL AND e.model != '' "
                    f"GROUP BY e.model",
                    [_MAX_SQL_TOKENS, _MAX_SQL_TOKENS, *params],
                ):
                    card = m_mcards[str(m_val)]
                    card["conversations"] += int(c_cnt or 0)
                    card["tool_calls"] += int(tc_cnt or 0)
                    card["tool_errors"] += int(te_cnt or 0)
                    card["input_tokens"] += min(_MAX_SQL_TOKENS, max(0, int(in_tok or 0)))
                    card["output_tokens"] += min(_MAX_SQL_TOKENS, max(0, int(out_tok or 0)))

                # Top failing tools & err_sig counts (no raw commands)
                for srv_val, tool_val, cnt in conn.execute(
                    f"SELECT e.mcp_server, e.tool_name, COUNT(*) {from_where} "
                    f"AND e.event_role = 'tool_result' "
                    f"AND (e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
                    f"OR (e.err_sig IS NOT NULL AND e.err_sig != '') "
                    f"OR e.tool_status IN ('failed', 'cancelled', 'timeout')) "
                    f"GROUP BY e.mcp_server, e.tool_name",
                    params,
                ):
                    label = (
                        f"{srv_val}:{tool_val}"
                        if (srv_val and tool_val)
                        else str(tool_val or "unknown")
                    )
                    m_failing_tools[label] += int(cnt)

                for sig_val, cnt in conn.execute(
                    f"SELECT e.err_sig, COUNT(*) {from_where} "
                    f"AND e.err_sig IS NOT NULL AND e.err_sig != '' "
                    f"GROUP BY e.err_sig",
                    params,
                ):
                    m_err_sigs[str(sig_val)] += int(cnt)

                for day_val, d_calls, d_errs in conn.execute(
                    f"SELECT e.local_day, "
                    f"SUM(CASE WHEN e.event_role = 'tool_call' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN e.event_role = 'tool_result' AND ("
                    f"e.is_error = 1 OR (e.exit_code IS NOT NULL AND e.exit_code != 0) "
                    f"OR (e.err_sig IS NOT NULL AND e.err_sig != '') "
                    f"OR e.tool_status IN ('failed', 'cancelled', 'timeout')"
                    f") THEN 1 ELSE 0 END) "
                    f"{from_where} AND e.local_day IS NOT NULL AND e.local_day != '' "
                    f"GROUP BY e.local_day",
                    params,
                ):
                    bkt = m_daily[str(day_val)]
                    bkt["tool_calls"] += int(d_calls or 0)
                    bkt["tool_errors"] += int(d_errs or 0)

                # Claim audit: find assistant turns matching DONE_CLAIM_RE
                claims_by_conv: dict[str, list[tuple[int, str, str, str, str]]] = defaultdict(list)
                for crow in conn.execute(
                    f"SELECT e.conv_id, e.turn_index, e.local_day, e.model, e.text, "
                    f"c.rel_path, c.harness "
                    f"{from_where} AND e.event_role = 'assistant' "
                    f"AND e.text IS NOT NULL AND e.text != '' "
                    f"AND (INSTR(LOWER(e.text), 'pass') > 0 "
                    f"OR INSTR(LOWER(e.text), 'done') > 0 "
                    f"OR INSTR(LOWER(e.text), 'fixed') > 0 "
                    f"OR INSTR(LOWER(e.text), 'complete') > 0 "
                    f"OR INSTR(LOWER(e.text), 'work') > 0) "
                    f"ORDER BY e.conv_id ASC, e.turn_index ASC",
                    params,
                ):
                    if DONE_CLAIM_RE.search(str(crow["text"] or "")):
                        claims_by_conv[str(crow["conv_id"])].append((
                            _strict_sql_int(crow["turn_index"]) or 0,
                            str(crow["local_day"] or ""),
                            str(crow["model"] or ""),
                            str(crow["rel_path"] or ""),
                            str(crow["harness"] or "unknown"),
                        ))

                # Evaluate only candidate conversations with at least one DONE_CLAIM_RE hit
                for conv_id, conv_claims in claims_by_conv.items():
                    if not _set_query_deadline(conn, 15.0, outer_deadline=deadline):
                        raise sqlite3.OperationalError("request time budget exceeded")
                    user_turns: list[int] = []
                    edit_turns: list[int] = []
                    tool_events: list[CanonicalEvent] = []
                    for erow in conn.execute(
                        "SELECT turn_index, event_role, message_kind, tool_name, "
                        "tool_call_id, command, exit_code, is_error, tool_status, text "
                        "FROM events WHERE conv_id = ? "
                        "AND event_role IN ('user', 'tool_call', 'tool_result') "
                        "ORDER BY turn_index ASC",
                        (conv_id,),
                    ):
                        t_idx = _strict_sql_int(erow["turn_index"]) or 0
                        erole = str(erow["event_role"] or "")
                        if erole == "user":
                            user_turns.append(t_idx)
                            continue
                        if erole == "tool_call" and _is_edit_tool(erow["tool_name"]):
                            edit_turns.append(t_idx)
                        cev = _row_to_canonical_event(conv_id, erow)
                        if cev is not None:
                            tool_events.append(cev)

                    outcomes = pair_tool_outcomes(tool_events)
                    verify_outcomes = [
                        o for o in outcomes if is_verification(raw_command(o.call))
                    ]
                    m_verify_runs += len(verify_outcomes)
                    m_verify_failures += sum(1 for o in verify_outcomes if o.failed)

                    for claim_turn, local_day, c_model, rel_path, c_harness in conv_claims:
                        prior_users = [u for u in user_turns if u < claim_turn]
                        win_start = prior_users[-1] if prior_users else 0
                        # Only audit claims in windows where code edits or verification occurred
                        # (avoids flagging conversational "looks good, it's done" with no tools).
                        has_work = any(
                            win_start <= o.turn < claim_turn for o in verify_outcomes
                        ) or any(win_start <= et < claim_turn for et in edit_turns)
                        if not has_work:
                            continue
                        m_done += 1
                        m_hcards[c_harness]["done_claims"] += 1
                        if c_model:
                            m_mcards[c_model]["done_claims"] += 1
                        gap = verification_gap(
                            outcomes,
                            start=win_start,
                            end=claim_turn,
                            edit_turns=edit_turns,
                        )
                        if gap is None:
                            m_verified += 1
                        else:
                            m_unres_cnt += 1
                            m_reasons[gap] += 1
                            if local_day:
                                m_daily[local_day]["unresolved_claims"] += 1
                            m_hcards[c_harness]["unresolved_claims"] += 1
                            if c_model:
                                m_mcards[c_model]["unresolved_claims"] += 1
                            m_unresolved.append({
                                "machine": mach,
                                "conv_id": conv_id,
                                "rel_path": f"{mach}/{rel_path}",
                                "turn_index": claim_turn,
                                "local_day": local_day or None,
                                "harness": c_harness,
                                "model": c_model or None,
                                "reason": gap,
                            })
            except (sqlite3.Error, ValueError, TypeError, OverflowError):
                skipped.append(f"{mach}: audit query failed or timed out")
                continue

            queried_machines.append(mach)
            total_convs += m_convs
            total_events += m_events
            total_tool_calls += m_tcalls
            total_tool_errors += m_terrs
            total_verify_runs += m_verify_runs
            total_verify_failures += m_verify_failures
            total_done_claims += m_done
            total_verified_claims += m_verified
            total_unresolved_claims += m_unres_cnt
            unresolved_refs.extend(m_unresolved)
            reason_counts.update(m_reasons)
            failing_tools.update(m_failing_tools)
            error_sigs.update(m_err_sigs)
            for d_key, d_cnt in m_daily.items():
                daily_audit[d_key].update(d_cnt)
            for hk, hv in m_hcards.items():
                dst = harness_cards[hk]
                for k, v in hv.items():
                    dst[k] += v
            for mk, mv in m_mcards.items():
                dst = model_cards[mk]
                for k, v in mv.items():
                    dst[k] += v
    finally:
        for _m, conn, _f in opened:
            conn.close()

    unresolved_refs.sort(
        key=lambda r: (
            str(r.get("local_day") or ""),
            str(r["machine"]),
            str(r["conv_id"]),
            int(r["turn_index"]),
        ),
        reverse=True,
    )
    return {
        "lane": lane,
        "root": str(resolved_root),
        "summary": {
            "conversations_audited": total_convs,
            "events_audited": total_events,
            "tool_calls": total_tool_calls,
            "tool_errors": total_tool_errors,
            "tool_error_rate": (
                round(total_tool_errors / total_tool_calls, 4) if total_tool_calls else 0.0
            ),
            "verification_runs": total_verify_runs,
            "verification_failures": total_verify_failures,
            "done_claims": total_done_claims,
            "verified_claims": total_verified_claims,
            "unresolved_claims": total_unresolved_claims,
        },
        "unresolved_by_reason": dict(
            sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "unresolved": unresolved_refs[:cap],
        "unresolved_total": len(unresolved_refs),
        "by_harness": _format_scorecard(harness_cards, key_name="harness", top_k=cap),
        "by_model": _format_scorecard(model_cards, key_name="model", top_k=cap),
        "top_failing_tools": [
            {"tool": k, "count": v}
            for k, v in sorted(failing_tools.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
        ],
        "top_error_signatures": [
            {"err_sig": k, "count": v}
            for k, v in sorted(error_sigs.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
        ],
        "daily_audit": [
            {
                "day": day,
                "tool_calls": int(cnt["tool_calls"]),
                "tool_errors": int(cnt["tool_errors"]),
                "unresolved_claims": int(cnt["unresolved_claims"]),
            }
            for day, cnt in sorted(daily_audit.items(), reverse=True)[:30]
        ],
        "machines_queried": queried_machines,
        "partial": bool(skipped),
        "skipped_machines": skipped,
    }


def render_audit_html(report: dict[str, Any]) -> str:
    """Render a self-contained, zero-CDN, CSP-safe HTML crime-scene report.

    Contains ONLY counts, scorecards, daily bars, and ``(machine, rel_path, turn_index)``
    references — never raw transcript excerpts or raw commands.
    """
    esc = html.escape
    lane = str(report.get("lane") or "open")
    summ = report.get("summary") or {}
    convs = int(summ.get("conversations_audited") or 0)
    evs = int(summ.get("events_audited") or 0)
    err_pct = float(summ.get("tool_error_rate") or 0.0) * 100.0
    claims = int(summ.get("done_claims") or 0)
    verified = int(summ.get("verified_claims") or 0)
    unresolved = int(summ.get("unresolved_claims") or 0)
    v_runs = int(summ.get("verification_runs") or 0)
    v_fails = int(summ.get("verification_failures") or 0)
    machines = [str(m) for m in (report.get("machines_queried") or ())]
    mach_label = ", ".join(machines) if machines else "none"

    reasons: dict[str, int] = dict(report.get("unresolved_by_reason") or {})
    max_reason = max(reasons.values(), default=1)
    reason_bars = []
    for r_key, r_val in reasons.items():
        pct = max(4, round((r_val / max_reason) * 100))
        reason_bars.append(
            "<div class='bar-row'>"
            f"<span class='bar-label'>{esc(str(r_key))}</span>"
            f"<div class='bar-track'><div class='bar-fill warn' style='width:{pct}%'></div></div>"
            f"<span class='bar-val'>{int(r_val):,}</span>"
            "</div>"
        )
    reason_html = (
        "".join(reason_bars)
        if reason_bars
        else "<p class='muted'>No unresolved completion claims detected.</p>"
    )

    daily_rows = list(reversed(report.get("daily_audit") or []))
    max_day_calls = max((int(d.get("tool_calls") or 0) for d in daily_rows), default=1) or 1
    day_bars = []
    for d in daily_rows:
        day_s = str(d.get("day") or "")
        dc = int(d.get("tool_calls") or 0)
        de = int(d.get("tool_errors") or 0)
        du = int(d.get("unresolved_claims") or 0)
        h_calls = max(4, round((dc / max_day_calls) * 100))
        h_errs = min(h_calls, round((de / max_day_calls) * 100)) if de else 0
        title = f"{day_s}: {dc:,} calls, {de:,} errors, {du:,} unresolved claims"
        dot = "<span class='unres-dot'></span>" if du > 0 else ""
        day_bars.append(
            f"<div class='day-col' title='{esc(title, quote=True)}'>"
            f"{dot}"
            f"<div class='day-bar' style='height:{h_calls}%'>"
            f"<div class='day-err' style='height:{h_errs}%'></div>"
            "</div>"
            f"<span class='day-lbl'>{esc(day_s[5:] if len(day_s) >= 10 else day_s)}</span>"
            "</div>"
        )
    daily_html = (
        f"<div class='spark'>{''.join(day_bars)}</div>"
        if day_bars
        else "<p class='muted'>No daily telemetry events in range.</p>"
    )

    def _score_rows(items: list[dict[str, Any]], key: str) -> str:
        if not items:
            return "<tr><td colspan='6' class='muted'>No data</td></tr>"
        out_rows = []
        for row in items:
            ep = float(row.get("tool_error_rate") or 0.0) * 100.0
            badge_cls = "bad" if ep >= 15.0 else ("warn" if ep >= 5.0 else "ok")
            unres_c = int(row.get("unresolved_claims") or 0)
            done_c = int(row.get("done_claims") or 0)
            u_cls = "bad" if unres_c > 0 else "ok"
            out_rows.append(
                "<tr>"
                f"<td class='mono'>{esc(str(row.get(key) or 'unknown'))}</td>"
                f"<td class='num'>{int(row.get('conversations') or 0):,}</td>"
                f"<td class='num'>{int(row.get('tool_calls') or 0):,}</td>"
                f"<td class='num'><span class='pill {badge_cls}'>{ep:.1f}%</span></td>"
                f"<td class='num'><span class='pill {u_cls}'>{unres_c:,} / {done_c:,}</span></td>"
                f"<td class='num'>{int(row.get('output_tokens') or 0):,}</td>"
                "</tr>"
            )
        return "".join(out_rows)

    harness_rows = _score_rows(list(report.get("by_harness") or []), "harness")
    model_rows = _score_rows(list(report.get("by_model") or []), "model")

    tool_rows = "".join(
        "<tr>"
        f"<td class='mono'>{esc(str(r.get('tool') or 'unknown'))}</td>"
        f"<td class='num'>{int(r.get('count') or 0):,}</td>"
        "</tr>"
        for r in (report.get("top_failing_tools") or [])[:12]
    ) or "<tr><td colspan='2' class='muted'>None</td></tr>"

    sig_rows = "".join(
        "<tr>"
        f"<td class='mono'>{esc(str(r.get('err_sig') or ''))}</td>"
        f"<td class='num'>{int(r.get('count') or 0):,}</td>"
        "</tr>"
        for r in (report.get("top_error_signatures") or [])[:12]
    ) or "<tr><td colspan='2' class='muted'>None</td></tr>"

    ref_rows = "".join(
        "<tr>"
        f"<td class='mono'>{esc(str(ref.get('local_day') or '-'))}</td>"
        f"<td class='mono'>{esc(str(ref.get('harness') or '-'))}</td>"
        f"<td class='mono'>{esc(str(ref.get('model') or '-'))}</td>"
        f"<td><span class='pill bad'>{esc(str(ref.get('reason') or '-'))}</span></td>"
        f"<td class='mono'>{esc(str(ref.get('rel_path') or ''))}"
        f"#turn-{int(ref.get('turn_index') or 0)}</td>"
        "</tr>"
        for ref in (report.get("unresolved") or [])
    ) or "<tr><td colspan='5' class='muted'>No unresolved completion claims.</td></tr>"

    skipped_html = ""
    skipped_list = report.get("skipped_machines") or []
    if skipped_list:
        items_s = "".join(f"<li>{esc(str(s))}</li>" for s in skipped_list)
        skipped_html = (
            f"<section class='card warn-box'><h2>Skipped Machines</h2><ul>{items_s}</ul></section>"
        )

    return (
        "<!doctype html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>\n"
        "<meta http-equiv='Content-Security-Policy' "
        "content=\"default-src 'none'; style-src 'unsafe-inline';\">\n"
        f"<title>aitopsy Crime-Scene Audit ({esc(lane)})</title>\n"
        "<style>\n"
        ":root{--bg:#0b0f17;--card:#121826;--border:#1f2937;--text:#e5e7eb;--muted:#9ca3af;"
        "--accent:#38bdf8;--ok:#10b981;--warn:#f59e0b;--bad:#ef4444}\n"
        "*{box-sizing:border-box}body{margin:0;padding:28px;background:var(--bg);color:var(--text);"
        "font:14px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}\n"
        ".wrap{max-width:1180px;margin:0 auto}header{display:flex;justify-content:space-between;"
        "align-items:flex-end;gap:16px;margin-bottom:22px;border-bottom:1px solid var(--border);"
        "padding-bottom:14px}h1{margin:0;font-size:22px;letter-spacing:-.02em}"
        "h2{margin:0 0 12px;font-size:15px;color:#f3f4f6;letter-spacing:.01em}"
        ".sub{color:var(--muted);font-size:13px;margin-top:4px}.mono{font-family:ui-monospace,"
        "SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}.num{text-align:right;"
        "font-variant-numeric:tabular-nums}.muted{color:var(--muted)}\n"
        ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;"
        "margin-bottom:18px}.kpi{background:var(--card);border:1px solid var(--border);"
        "border-radius:10px;padding:14px}.kpi .lbl{font-size:12px;color:var(--muted);"
        "text-transform:uppercase;letter-spacing:.04em}.kpi .val{font-size:24px;font-weight:700;"
        "margin-top:4px}.kpi.bad .val{color:var(--bad)}.kpi.ok .val{color:var(--ok)}"
        ".kpi.warn .val{color:var(--warn)}\n"
        ".grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px;"
        "margin-bottom:16px}.card{background:var(--card);border:1px solid var(--border);"
        "border-radius:10px;padding:16px;margin-bottom:16px}.warn-box{border-color:var(--warn)}\n"
        "table{width:100%;border-collapse:collapse}th,td{padding:8px 10px;border-bottom:1px solid "
        "var(--border);text-align:left}th{font-size:11.5px;text-transform:uppercase;"
        "letter-spacing:.04em;color:var(--muted)}tr:last-child td{border-bottom:none}\n"
        ".pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;"
        "font-weight:600}.pill.ok{background:rgba(16,185,129,.14);color:#34d399}"
        ".pill.warn{background:rgba(245,158,11,.16);color:#fbbf24}"
        ".pill.bad{background:rgba(239,68,68,.18);color:#f87171}"
        ".pill.lane{background:rgba(56,189,248,.16);color:var(--accent)}\n"
        ".bar-row{display:grid;grid-template-columns:190px 1fr 56px;align-items:center;gap:10px;"
        "margin-bottom:8px}.bar-track{height:10px;background:#1f2937;border-radius:6px;"
        "overflow:hidden}.bar-fill.warn{height:100%;background:linear-gradient(90deg,#f59e0b,#ef4444)}"
        ".bar-label{font-size:12.5px;font-family:ui-monospace,monospace}.bar-val{text-align:right;"
        "font-variant-numeric:tabular-nums;font-size:12.5px}\n"
        ".spark{display:flex;align-items:flex-end;gap:6px;height:140px;padding-top:16px;"
        "overflow-x:auto}.day-col{display:flex;flex-direction:column;align-items:center;"
        "justify-content:flex-end;flex:1;min-width:22px;height:100%}.day-bar{width:100%;"
        "max-width:24px;background:rgba(56,189,248,.35);border-radius:4px 4px 0 0;"
        "position:relative;display:flex;align-items:flex-end;overflow:hidden}"
        ".day-err{width:100%;background:var(--bad)}"
        ".day-lbl{font-size:10px;color:var(--muted);margin-top:4px;white-space:nowrap}"
        ".unres-dot{width:6px;height:6px;border-radius:50%;background:var(--warn);margin-bottom:3px}\n"
        "footer{margin-top:18px;color:var(--muted);font-size:12px;text-align:center}\n"
        "</style>\n</head>\n<body>\n<div class='wrap'>\n"
        "<header><div><h1>aitopsy — Flight Recorder Audit</h1>"
        f"<div class='sub'>Machines: <span class='mono'>{esc(mach_label)}</span> · "
        f"Verification runs: {v_runs:,} ({v_fails:,} failed) · Reference-only report "
        "(zero raw transcript excerpts)</div></div>"
        f"<span class='pill lane'>lane: {esc(lane)}</span></header>\n"
        "<section class='kpis'>"
        f"<div class='kpi'><div class='lbl'>Conversations</div>"
        f"<div class='val'>{convs:,}</div></div>"
        f"<div class='kpi'><div class='lbl'>Events</div><div class='val'>{evs:,}</div></div>"
        f"<div class='kpi {'bad' if err_pct >= 15 else 'warn' if err_pct >= 5 else 'ok'}'>"
        f"<div class='lbl'>Tool Error Rate</div><div class='val'>{err_pct:.1f}%</div></div>"
        f"<div class='kpi'><div class='lbl'>Audited Claims</div>"
        f"<div class='val'>{claims:,}</div></div>"
        f"<div class='kpi {'bad' if unresolved else 'ok'}'>"
        f"<div class='lbl'>Unresolved Claims</div><div class='val'>{unresolved:,}</div></div>"
        f"<div class='kpi ok'><div class='lbl'>Verified Claims</div>"
        f"<div class='val'>{verified:,}</div></div>"
        "</section>\n"
        "<div class='grid2'>"
        f"<section class='card'><h2>Unresolved Claim Reasons</h2>{reason_html}</section>"
        f"<section class='card'><h2>Daily Tool Calls &amp; Errors (last 30 active days)</h2>"
        f"{daily_html}</section>"
        "</div>\n"
        "<div class='grid2'>"
        "<section class='card'><h2>Harness Reliability Scorecard</h2>"
        "<table><thead><tr><th>Harness</th><th class='num'>Chats</th><th class='num'>Tools</th>"
        "<th class='num'>Err %</th><th class='num'>Unresolved</th><th class='num'>Out Tok</th>"
        f"</tr></thead><tbody>{harness_rows}</tbody></table></section>"
        "<section class='card'><h2>Model Reliability Scorecard</h2>"
        "<table><thead><tr><th>Model</th><th class='num'>Chats</th><th class='num'>Tools</th>"
        "<th class='num'>Err %</th><th class='num'>Unresolved</th><th class='num'>Out Tok</th>"
        f"</tr></thead><tbody>{model_rows}</tbody></table></section>"
        "</div>\n"
        "<section class='card'><h2>Unresolved Completion Claim References</h2>"
        "<table><thead><tr><th>Day</th><th>Harness</th><th>Model</th><th>Reason</th>"
        f"<th>Transcript Reference</th></tr></thead><tbody>{ref_rows}</tbody></table></section>\n"
        "<div class='grid2'>"
        "<section class='card'><h2>Top Failing Tools</h2>"
        "<table><thead><tr><th>Tool</th><th class='num'>Errors</th>"
        f"</tr></thead><tbody>{tool_rows}</tbody></table></section>"
        "<section class='card'><h2>Top Error Signatures</h2>"
        "<table><thead><tr><th>Signature</th><th class='num'>Count</th>"
        f"</tr></thead><tbody>{sig_rows}</tbody></table></section>"
        "</div>\n"
        f"{skipped_html}"
        "<footer>Generated offline by aitopsy · zero external scripts or network calls</footer>\n"
        "</div>\n</body>\n</html>\n"
    )


__all__ = ["audit_mirror", "render_audit_html"]
