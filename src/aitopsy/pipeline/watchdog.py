"""Self-policing quality engine: G0 Stage-0 gate, G1 32-pack canary, G2 rolling breaker.

G0 (zero tokens, at plan time) samples up to 120 pending units round-robin across
projects and renders them exactly as an ordinary worker would see them. It halts only on
real invariant violations of this run:

* ``W0_system_zero`` -- a system or harness-injected turn reached worker input;
* ``W0_hidden_egress`` -- private reasoning or a hidden / unresolved row was rendered;
* ``W0_profile_egress`` -- a profile-like turn reached an ordinary reader;
* ``W0_render_integrity`` -- a quotable excerpt is not the exact text at its offsets;
* ``W0_tool_compaction`` -- one tool turn rendered beyond the per-turn bound, i.e.
  unbounded tool data would flood the mapper;
* ``W0_corpus_health`` -- more than 3% of this run's chats failed to decode.

Missing optional signals are monitored, not fatal: a provider that *can* record
private reasoning does not guarantee that an archive holds any, so zero ``thinking``
events among this run's own chats is a ``W0_thinking_absent`` warning, and a high share
of compact, bounded tool excerpts is a ``W0_tool_share`` warning (``status = WARNED``).
G1 and G2 warn about category skew and individual quarantines. They still halt a
failed window with no mapped units, suspect sources, abnormal signal or echo clusters.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.errors import PolicyBlockedError, VerificationError
from aitopsy.pipeline.map_receipts import repeated_failures
from aitopsy.pipeline.map_view import render_map_turns
from aitopsy.pipeline.triage import load_view
from aitopsy.pipeline.withdrawal import WithdrawnUnit
from aitopsy.policy.identity import identity_claim

G0_SAMPLE_UNITS = 120
TOOL_TURN_RENDER_CAP = 1600  # bounded excerpts per tool turn (renderer cap 1,400 + slack)
_THINK_HARNESSES = ("claude_code", "codex", "t3_code", "opencode", "antigravity")

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
CANARY_BOOST = 50_000


def _log_watchdog(
    conn: sqlite3.Connection, run_id: str, gate: str, status: str, metrics: dict[str, Any]
) -> None:
    with immediate(conn):
        conn.execute(
            "INSERT INTO watchdog_events (run_id, gate, status, metrics_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, gate, status, json.dumps(metrics, sort_keys=True), utc_now_iso()),
        )
        if status == "HALTED":
            conn.execute("UPDATE runs SET status = 'FAILED' WHERE run_id = ?", (run_id,))


def _halt(conn: sqlite3.Connection, run_id: str, gate: str, metrics: dict[str, Any], msgs: list[str]
          ) -> None:
    metrics = {**metrics, "violations": msgs}
    _log_watchdog(conn, run_id, gate, "HALTED", metrics)
    raise VerificationError(
        f"watchdog {gate} halted run {run_id}: {'; '.join(msgs)}",
        details={"gate": gate, "run_id": run_id, **metrics},
    )


def _shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.casefold())
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _boilerplate_cluster_share(rows: list[tuple[str, str]], *, min_chats: int) -> float:
    if len(rows) < 12:
        return 0.0
    by_shingle: dict[tuple[str, ...], set[str]] = defaultdict(set)
    per_row: list[tuple[str, set[tuple[str, ...]]]] = []
    for conv_id, claim in rows:
        sh = _shingles(claim, 5)
        per_row.append((conv_id, sh))
        for gram in sh:
            by_shingle[gram].add(conv_id)
    hot = {g for g, convs in by_shingle.items() if len(convs) >= min_chats}
    if not hot:
        return 0.0
    flagged = sum(1 for _cid, sh in per_row if sh and (len(sh & hot) / len(sh)) >= 0.6)
    return round(flagged / len(rows), 4)


def _shannon_bits(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return round(-sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0), 4)


def _g0_sample(conn: sqlite3.Connection, run_id: str) -> list[tuple[str, int, str]]:
    """Pending units round-robin across projects (deterministic, at most 120)."""
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for conv_id, seg, project in conn.execute(
        "SELECT conv_id, segment_idx, COALESCE(pinned_project, '') FROM segment_ledger "
        "WHERE run_id = ? AND state IN ('PENDING', 'RETRY_PENDING') ORDER BY conv_id, "
        "segment_idx", (run_id,),
    ):
        groups[str(project)].append((str(conv_id), int(seg)))
    out: list[tuple[str, int, str]] = []
    queues = {k: list(v) for k, v in sorted(groups.items())}
    while queues and len(out) < G0_SAMPLE_UNITS:
        for key in list(queues):
            out.append((*queues[key].pop(0), key))
            if not queues[key]:
                del queues[key]
            if len(out) >= G0_SAMPLE_UNITS:
                break
    return out


def _run_scalar(conn: sqlite3.Connection, sql: str, run_id: str) -> int:
    return int(conn.execute(sql, (run_id,)).fetchone()[0] or 0)


def check_ingest_health(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str
) -> dict[str, Any]:
    """G0: zero-token Stage-0 pre-map gate over this run's own rendered worker input."""
    total_chats = _run_scalar(conn, "SELECT COUNT(*) FROM chat_ledger WHERE run_id = ?", run_id)
    sample = _g0_sample(conn, run_id)
    if total_chats < 25 or len(sample) < 20:
        metrics = {"skipped_small_corpus": True, "total_chats": total_chats}
        _log_watchdog(conn, run_id, "G0", "PASSED", metrics)
        return metrics

    system_leak = hidden_leak = profile_leak = integrity = oversized = drifted = 0
    tool_chars = prose_chars = tool_raw = withdrawn = 0
    for conv_id, seg_idx, _project in sample:
        try:
            view = load_view(conn, proj, run_id, conv_id, seg_idx)
        except WithdrawnUnit:
            withdrawn += 1  # settled as EXCLUDED_USER before any claim; nothing rendered
            continue
        except PolicyBlockedError:
            drifted += 1  # deferred visibly at pack time; never silently mapped
            continue
        texts = view.texts_by_turn()
        authors = {i: a for i, a, _t in view.turns}
        per_tool: dict[int, int] = defaultdict(int)
        for row in render_map_turns(view):
            turn = int(row.get("turn", -1))
            author = row.get("author")
            system_leak += int(author in ("system", "harness_injected"))
            hidden_leak += int(view.turn_kinds.get(turn, "text") in ("thinking", "meta"))
            text = str(row.get("text") if row.get("quotable") else (row.get("summary") or ""))
            profile_leak += int(not view.private_reader and identity_claim(text))
            if row.get("quotable"):
                start = int(row.get("char_start", 0))
                source = texts.get(turn, "")
                if source[start:start + len(text)] != text or authors.get(turn) != author:
                    integrity += 1
            if author in ("tool_call", "tool_result"):
                tool_chars += len(text)
                per_tool[turn] += len(text)
            else:
                prose_chars += len(text)
        oversized += sum(1 for n in per_tool.values() if n > TOOL_TURN_RENDER_CAP)
        tool_raw += sum(len(t) for _i, a, t in view.turns if a in ("tool_call", "tool_result"))

    unparseable = _run_scalar(
        conn, "SELECT COUNT(*) FROM chat_ledger WHERE run_id = ? AND state = 'UNPARSEABLE'",
        run_id)
    thinking_ev = _run_scalar(
        conn, "SELECT COUNT(*) FROM events e JOIN chat_ledger l ON l.conv_id = e.conv_id "
        "WHERE l.run_id = ? AND e.message_kind = 'thinking'", run_id)
    marks = ",".join("?" * len(_THINK_HARNESSES))
    think_capable = int(conn.execute(
        "SELECT COUNT(*) FROM events e JOIN chat_ledger l ON l.conv_id = e.conv_id "
        "JOIN conversations c ON c.conv_id = e.conv_id "
        f"WHERE l.run_id = ? AND c.harness IN ({marks})", (run_id, *_THINK_HARNESSES),
    ).fetchone()[0] or 0)
    total_rendered = max(1, tool_chars + prose_chars)
    tool_share = round(tool_chars / total_rendered, 4)
    unparse_share = round(unparseable / max(1, total_chats), 4)
    metrics = {
        "sampled_units": len(sample), "sampled_projects": len({p for _c, _s, p in sample}),
        "system_turns_in_map": system_leak, "hidden_rows_in_map": hidden_leak,
        "profile_rows_in_map": profile_leak, "render_integrity_failures": integrity,
        "oversized_tool_turns": oversized, "drifted_units": drifted,
        "tool_char_share": tool_share,
        "tool_compaction_ratio": round(tool_chars / tool_raw, 4) if tool_raw else None,
        "unparseable_share": unparse_share, "thinking_events": thinking_ev,
        "thinking_capable_events": think_capable,
    }
    if withdrawn:
        metrics["withdrawn_units"] = withdrawn
    msgs: list[str] = []
    if system_leak > 0:
        msgs.append(f"W0_system_zero: {system_leak} system/harness turns leaked into map_payload")
    if hidden_leak > 0:
        msgs.append(f"W0_hidden_egress: {hidden_leak} private or hidden rows reached map input")
    if profile_leak > 0:
        msgs.append(f"W0_profile_egress: {profile_leak} profile-like turns reached an "
                    "ordinary reader")
    if integrity > 0:
        msgs.append(f"W0_render_integrity: {integrity} excerpts differ from their source")
    if oversized > 0:
        msgs.append(f"W0_tool_compaction: {oversized} tool turns rendered beyond "
                    f"{TOOL_TURN_RENDER_CAP} chars")
    if unparse_share > 0.03:
        msgs.append(f"W0_corpus_health: unparseable share {unparse_share:.1%} > 3%")
    warnings: list[str] = []
    if think_capable >= 200 and thinking_ev == 0:
        warnings.append("W0_thinking_absent: no private reasoning recorded in this run "
                        "(optional; nothing to withhold)")
    if tool_share > 0.35:
        warnings.append(f"W0_tool_share: bounded tool excerpts are {tool_share:.1%} of "
                        "worker input")
    if msgs:
        _halt(conn, run_id, "G0", {**metrics, "warnings": warnings}, msgs)
    if warnings:
        metrics["warnings"] = warnings
    _log_watchdog(conn, run_id, "G0", "WARNED" if warnings else "PASSED", metrics)
    return metrics


def seed_canary_priorities(
    conn: sqlite3.Connection, run_id: str, *, n_canary: int = 32
) -> list[str]:
    """Stratify N=32 packs across active harnesses x score terciles and boost priority."""
    rows = conn.execute(
        "SELECT pack_id, priority, units_json FROM work_packs WHERE run_id = ? AND kind = 'map' "
        "AND state IN ('PENDING', 'RETRY_PENDING') ORDER BY priority DESC, pack_id",
        (run_id,),
    ).fetchall()
    if len(rows) < 64:
        return []
    harnesses: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
    all_items: list[tuple[int, str, float, str]] = []
    for idx, row in enumerate(rows):
        units = json.loads(row["units_json"] or "[]")
        h = "unknown"
        if units:
            hrow = conn.execute(
                "SELECT harness FROM conversations WHERE conv_id = ?", (units[0][0],)
            ).fetchone()
            h = str(hrow[0] or "unknown") if hrow else "unknown"
        harnesses[h].append((idx, str(row["pack_id"]), float(row["priority"])))
        all_items.append((idx, str(row["pack_id"]), float(row["priority"]), h))

    chosen: dict[str, str] = {}
    for h in sorted(harnesses):
        pool = harnesses[h]
        for pick in (pool[0], pool[-1]):
            chosen[pick[1]] = h
            if len(chosen) >= n_canary:
                break
        if len(chosen) >= n_canary:
            break
    n = len(all_items)
    terciles = (all_items[: n // 3], all_items[n // 3 : (2 * n) // 3], all_items[(2 * n) // 3 :])
    ti = 0
    while len(chosen) < min(n_canary, len(all_items)):
        bucket = terciles[ti % 3]
        picked = False
        for item in bucket:
            if item[1] not in chosen:
                chosen[item[1]] = item[3]
                picked = True
                break
        if not picked:
            rem = next((x for x in all_items if x[1] not in chosen), None)
            if rem is None:
                break
            chosen[rem[1]] = rem[3]
        ti += 1

    canary_ids = sorted(chosen)
    with immediate(conn):
        conn.executemany(
            "UPDATE work_packs SET priority = priority + ? WHERE pack_id = ?",
            [(CANARY_BOOST, pid) for pid in canary_ids],
        )
    return canary_ids


def canary_pack_ids_for_run(conn: sqlite3.Connection, run_id: str) -> list[str]:
    row = conn.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    plan = json.loads(row[0] or "{}") if row and row[0] else {}
    return [str(p) for p in (plan.get("canary_packs") or []) if p]


def canary_gate_passed(conn: sqlite3.Connection, run_id: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM watchdog_events WHERE run_id = ? AND gate = 'G1' "
        "AND status IN ('PASSED', 'WARNED')",
        (run_id,),
    ).fetchone() is not None


def canary_segments(
    conn: sqlite3.Connection, run_id: str, pack_ids: list[str],
) -> list[sqlite3.Row]:
    """Follow the frozen sample by unit, even when a mixed pack splits for retry."""
    if not pack_ids:
        return []
    return conn.execute(
        """WITH sample AS (
               SELECT DISTINCT json_extract(u.value, '$[0]') AS conv_id,
                               json_extract(u.value, '$[1]') AS segment_idx
               FROM work_packs w JOIN json_each(w.units_json) u
               WHERE w.run_id=? AND w.pack_id IN (SELECT value FROM json_each(?))
           )
           SELECT s.conv_id, s.segment_idx, s.state, s.pack_id, p.state AS pack_state
           FROM sample JOIN segment_ledger s USING (conv_id,segment_idx)
           LEFT JOIN work_packs p ON p.run_id=s.run_id AND p.pack_id=s.pack_id
           WHERE s.run_id=?""", (run_id, json.dumps(pack_ids), run_id),
    ).fetchall()


def next_claimable_is_canary(conn: sqlite3.Connection, run_id: str, canary_ids: list[str]
                             ) -> bool:
    return not canary_ids or any(
        s["pack_state"] in ("PENDING", "RETRY_PENDING")
        for s in canary_segments(conn, run_id, canary_ids)
    )


def _eval_unit_window(
    conn: sqlite3.Connection, run_id: str, pack_ids: list[str], gate: str, *, min_dup_chats: int
) -> tuple[dict[str, Any], list[str]]:
    marks = ",".join("?" * len(pack_ids))
    segs = canary_segments(conn, run_id, pack_ids) if gate == "G1" else conn.execute(
        "SELECT conv_id, segment_idx, state FROM segment_ledger "
        f"WHERE run_id = ? AND pack_id IN ({marks})",
        (run_id, *pack_ids),
    ).fetchall()
    st_counts = Counter(str(r["state"]) for r in segs)
    sig_n = st_counts["MAPPED_SIGNAL"]
    nosig_n = st_counts["MAPPED_NO_SIGNAL"]
    quar_n = st_counts["QUARANTINED"]
    mapped = sig_n + nosig_n
    signal_share = round(sig_n / max(1, mapped), 4)
    quar_share = round(quar_n / max(1, len(segs)), 4)

    unit_pairs = [(r["conv_id"], int(r["segment_idx"])) for r in segs]
    cand_rows = []
    if unit_pairs:
        cands_all = conn.execute(
            "SELECT c.conv_id, c.segment_idx, c.kind, c.bucket, c.claim, c.span_ref "
            "FROM candidates c WHERE c.run_id = ?", (run_id,),
        ).fetchall()
        pset = set(unit_pairs)
        cand_rows = [r for r in cands_all if (r["conv_id"], int(r["segment_idx"])) in pset]
    kind_counts = Counter(str(r["kind"]) for r in cand_rows)
    top_kind_share = round(max(kind_counts.values()) / len(cand_rows), 4) if cand_rows else 0.0
    buckets = {r["bucket"] for r in cand_rows if r["bucket"]}
    ep_rows = conn.execute(
        "SELECT conv_id, segment_idx, bucket FROM episode_annotations "
        "WHERE run_id = ? AND bucket IS NOT NULL", (run_id,),
    ).fetchall()
    if unit_pairs:
        pset = set(unit_pairs)
        buckets |= {r["bucket"] for r in ep_rows if (r["conv_id"], int(r["segment_idx"])) in pset}
    dup_share = _boilerplate_cluster_share(
        [(str(r["conv_id"]), str(r["claim"])) for r in cand_rows], min_chats=min_dup_chats
    )
    bad_src = 0
    for r in cand_rows:
        turn = int(str(r["span_ref"]).split(":", 1)[1].split("-", 1)[0])
        ev = conn.execute(
            "SELECT author_kind FROM events WHERE conv_id = ? AND turn_index = ?",
            (r["conv_id"], turn),
        ).fetchone()
        if ev and ev[0] in ("system", "harness_injected", "tool_call"):
            bad_src += 1
    metrics = {
        "packs": len(pack_ids), "units": len(segs), "signal": sig_n, "no_signal": nosig_n,
        "quarantined": quar_n, "signal_share": signal_share, "quarantine_share": quar_share,
        "candidates": len(cand_rows), "kinds": dict(kind_counts),
        "top_kind_share": top_kind_share, "kind_entropy_bits": _shannon_bits(kind_counts),
        "distinct_buckets": sorted(buckets), "boilerplate_dup_share": dup_share,
        "non_quotable_sources": bad_src,
    }
    failures = _check_thresholds(gate, metrics)
    failures.extend(_systemic_failures(conn, run_id, gate, mapped, quar_n, set(unit_pairs)))
    return metrics, failures


def _systemic_failures(
    conn: sqlite3.Connection, run_id: str, gate: str, mapped: int, failed: int,
    members: set[tuple[str, int]] | None = None,
) -> list[str]:
    """A shared failure must outnumber all other outcomes, not just other failures."""
    if not mapped or failed <= mapped:
        return []
    total = mapped + failed
    counts = repeated_failures(conn, run_id, members)
    return [f"{gate}_repeated_failure: {code} affected {count} of {total} units"
            for code, count in sorted(counts.items()) if count * 2 > total]


def _check_thresholds(gate: str, m: dict[str, Any]) -> list[str]:
    msgs: list[str] = []
    mapped = int(m["signal"]) + int(m["no_signal"])
    if m["non_quotable_sources"] > 0:
        msgs.append(f"{gate}_boilerplate_src: {m['non_quotable_sources']} non-quotable quotes")
    if not mapped and m["quarantined"]:
        msgs.append(f"{gate}_all_quarantined: no mapped units in this window")
    if gate == "G1" and mapped >= 16 and not (0.08 <= m["signal_share"] <= 0.94):
        msgs.append(f"G1_signal_rate: {m['signal_share']:.1%} outside [8%, 94%]")
    if m["boilerplate_dup_share"] >= (0.15 if gate == "G1" else 0.45):
        msgs.append(f"{gate}_echo_cluster: dup_share={m['boilerplate_dup_share']:.1%}")
    return msgs


def _distribution(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    k_cnt = Counter(dict(conn.execute(
        "SELECT kind, COUNT(*) FROM candidates WHERE run_id = ? GROUP BY kind", (run_id,),
    ).fetchall()))
    cc, ch = sum(k_cnt.values()), _shannon_bits(k_cnt)
    ctop = round(max(k_cnt.values()) / cc, 4) if cc else 0.0
    cbkts = sorted(r[0] for r in conn.execute(
        "SELECT DISTINCT bucket FROM (SELECT bucket FROM candidates WHERE run_id=? AND bucket "
        "IS NOT NULL UNION SELECT bucket FROM episode_annotations WHERE run_id=? AND bucket IS "
        "NOT NULL)", (run_id, run_id)))
    return {"candidates": cc, "top_kind_share": ctop, "kind_entropy_bits": ch,
            "distinct_buckets": cbkts}


def _check_g2_cumulative(
    conn: sqlite3.Connection, run_id: str, m: dict[str, Any], msgs: list[str]
) -> None:
    seg_s = Counter(dict(conn.execute(
        "SELECT state, COUNT(*) FROM segment_ledger WHERE run_id = ? AND state IN "
        "('MAPPED_SIGNAL', 'MAPPED_NO_SIGNAL', 'QUARANTINED') GROUP BY state", (run_id,),
    ).fetchall()))
    cm = seg_s["MAPPED_SIGNAL"] + seg_s["MAPPED_NO_SIGNAL"]
    cq = seg_s["QUARANTINED"]
    cqs = round(cq / max(1, cm + cq), 4)
    csig = round(seg_s["MAPPED_SIGNAL"] / max(1, cm), 4)
    m.update({"cum_" + k: v for k, v in _distribution(conn, run_id).items()})
    cdup = _boilerplate_cluster_share([(str(r[0]), str(r[1])) for r in conn.execute(
        "SELECT conv_id, claim FROM candidates WHERE run_id = ?", (run_id,))], min_chats=6)
    m.update({"cum_mapped": cm, "cum_signal_share": csig, "cum_quarantine_share": cqs,
              "cum_quarantined": cq, "cum_boilerplate_dup_share": cdup})
    if cm + cq >= 100:
        msgs.extend(_systemic_failures(conn, run_id, "G2_cum", cm, cq))
    if cm >= 100 and not (0.08 <= csig <= 0.96):
        msgs.append(f"G2_cum_signal_rate: {csig:.1%} outside [8%, 96%]")
    if m["cum_candidates"] >= 100 and cdup >= 0.12:
        msgs.append(f"G2_cum_echo_cluster: dup_share={cdup:.1%}")


def _category_warnings(label: str, m: dict[str, Any]) -> list[str]:
    prefix, minimum, share = ("cum_", 100, 0.91) if label == "G2_cum" else ("", 20, 0.85)
    warnings = []
    if m[prefix + "candidates"] >= minimum:
        if m[prefix + "top_kind_share"] > share or m[prefix + "kind_entropy_bits"] < 0.45:
            warnings.append(f"{label}_kind_diversity")
        if len(m[prefix + "distinct_buckets"]) < 3:
            warnings.append(f"{label}_bucket_diversity")
    return warnings


def _finish_gate(conn: sqlite3.Connection, run_id: str, gate: str,
                 m: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    """The distributions are observations. Store reason codes beside the measurements."""
    warnings = []
    if m["quarantine_share"] > (0.12 if gate == "G1" else 0.20):
        warnings.append(f"{gate}_quarantine_rate")
    if (gate == "G2" and m["cum_mapped"] + m["cum_quarantined"] >= 100
            and m["cum_quarantine_share"] > 0.08):
        warnings.append("G2_cum_quarantine_rate")
    warnings.extend(_category_warnings("G1" if gate == "G1" else "G2_cum", m))
    if warnings:
        m["warnings"] = warnings
    if failures:
        _halt(conn, run_id, gate, m, failures)
    _log_watchdog(conn, run_id, gate, "WARNED" if warnings else "PASSED", m)
    return m


def check_map_completion(conn: sqlite3.Connection, run_id: str) -> list[str]:
    """Include resumed windows in the run summary. Small runs may never reach G1."""
    counts = dict(conn.execute(
        "SELECT state, COUNT(*) FROM segment_ledger WHERE run_id=? GROUP BY state", (run_id,),
    ))
    failed = counts.get("QUARANTINED", 0)
    mapped = counts.get("MAPPED_SIGNAL", 0) + counts.get("MAPPED_NO_SIGNAL", 0)
    if failed and not mapped:
        _halt(conn, run_id, "Map", {"quarantined": failed},
              ["Map_all_quarantined: no mapped units in this run"])
    systemic = _systemic_failures(conn, run_id, "Map", mapped, failed)
    if systemic:
        _halt(conn, run_id, "Map", {"quarantined": failed, "mapped": mapped}, systemic)
    warnings = {"Map_quarantined"} if failed else set()
    if not canary_gate_passed(conn, run_id):
        warnings.update(_category_warnings("Map", _distribution(conn, run_id)))
    for (metrics,) in conn.execute(
        "SELECT metrics_json FROM watchdog_events WHERE run_id=? AND gate IN ('G1','G2') "
        "AND status='WARNED'", (run_id,),
    ):
        warnings.update(json.loads(metrics).get("warnings", []))
    return sorted(warnings)


def evaluate_canary_gate(conn: sqlite3.Connection, run_id: str, canary_ids: list[str]
                         ) -> dict[str, Any]:
    metrics, msgs = _eval_unit_window(conn, run_id, canary_ids, "G1", min_dup_chats=3)
    return _finish_gate(conn, run_id, "G1", metrics, msgs)


def evaluate_rolling_window(conn: sqlite3.Connection, run_id: str, *, window_packs: int = 100
                            ) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT pack_id FROM work_packs WHERE run_id = ? AND kind = 'map' "
        "AND state IN ('DONE', 'FAILED') ORDER BY updated_at DESC LIMIT ?",
        (run_id, window_packs),
    ).fetchall()
    pids = [str(r[0]) for r in rows]
    if len(pids) < 60:
        return {"skipped": True, "packs": len(pids)}
    metrics, msgs = _eval_unit_window(conn, run_id, pids, "G2", min_dup_chats=4)
    _check_g2_cumulative(conn, run_id, metrics, msgs)
    return _finish_gate(conn, run_id, "G2", metrics, msgs)


def claim_allowed(conn: sqlite3.Connection, run_id: str, canary_ids: list[str], canary_done: bool
                  ) -> bool:
    """Gate bulk pack claims behind completion of the N=32 stratified canary batch."""
    return canary_done or not canary_ids or next_claimable_is_canary(conn, run_id, canary_ids)


def watchdog_step(
    conn: sqlite3.Connection, run_id: str, stats: Counter[str], canary_ids: list[str],
    canary_done: bool, in_flight_count: int, next_rolling: int,
) -> tuple[bool, int]:
    """Evaluate G1 once all canary packs finish, then G2 every 25 packs from pack 100."""
    if canary_ids and not canary_done and in_flight_count == 0 and not next_claimable_is_canary(
        conn, run_id, canary_ids
    ):
        evaluate_canary_gate(conn, run_id, canary_ids)
        canary_done = True
        stats["watchdog_g1_passed"] += 1
    if canary_done or not canary_ids:
        done_packs = int(conn.execute(
            "SELECT COUNT(*) FROM work_packs WHERE run_id = ? AND kind = 'map' "
            "AND state IN ('DONE', 'FAILED')", (run_id,),
        ).fetchone()[0])
        if done_packs >= next_rolling:
            evaluate_rolling_window(conn, run_id)
            stats["watchdog_g2_checks"] += 1
            while next_rolling <= done_packs:
                next_rolling += 25
    return canary_done, next_rolling


__all__ = [
    "CANARY_BOOST", "canary_gate_passed", "canary_pack_ids_for_run", "canary_segments",
    "check_ingest_health", "check_map_completion",
    "claim_allowed", "evaluate_canary_gate", "evaluate_rolling_window",
    "next_claimable_is_canary", "seed_canary_priorities", "watchdog_step",
]
