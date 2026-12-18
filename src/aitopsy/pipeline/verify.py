"""Independent recomputation of accounting and safety invariants ``I1``-``I18``.

Levels: ``quick`` (I1, I2, I12 — cheap ledger/lease checks) and ``all`` (every
invariant, including span re-resolution and secret rescans). The report never
mutates state; ``raise_on_failure`` turns a failed report into
:class:`~aitopsy.errors.VerificationError` (exit code 4). Span checks resolve evidence
as the run froze it (``run_evidence_pins``), so a later append/edit of the same chat
never breaks a completed run's verification; pre-v7 runs fall back to the live
projection only while it provably still matches.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from typing import Any

from aitopsy.board import outbox
from aitopsy.board.connection import epoch_now
from aitopsy.board.ledger import accounting
from aitopsy.board.objects import ObjectStore
from aitopsy.domain.artifact import MAX_SYNTHESIZED_CODE_SHARE
from aitopsy.domain.coverage import TERMINAL_STATES
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, UsageError, VerificationError
from aitopsy.pipeline.audit import audit_status
from aitopsy.pipeline.codex_binding import REASONS
from aitopsy.pipeline.validators import norm
from aitopsy.pipeline.verify_outcomes import check_i17
from aitopsy.pipeline.verify_quality import (
    check_claim_support,
    check_i14,
    check_i15,
    check_i16,
)
from aitopsy.pipeline.verify_wave9 import (
    pinned_count,
    pinned_episode_violations,
    private_ok,
    resolve_text,
)
from aitopsy.policy.pii import residual_findings
from aitopsy.policy.taint import join_lanes, lane_of

LEVELS = {"quick": ("I1", "I2", "I12"), "all": tuple(f"I{i}" for i in range(1, 19))}
SPAN_PATTERN = re.compile(r"^[^#@\n]+:[0-9]+-[0-9]+#[0-9]+-[0-9]+@[0-9a-f]{8}$")
_TERMINAL = {s.value for s in TERMINAL_STATES}
_ART_KINDS = {"knowledge_doc", "skill", "workflow", "hook", "rule", "prompt_template",
              "memory_map", "config_patch"}
_DETECTORS = {f"D{i}" for i in range(1, 17)}
_ACTUATORS = {f"A{i}" for i in range(1, 11)}


class _Ctx:
    def __init__(
        self,
        conn: sqlite3.Connection,
        proj: sqlite3.Connection | None,
        run_id: str,
        objects: ObjectStore,
        private_backend: bool,
        *,
        parameterize_hosts: bool = True,
        parameterize_secrets: bool = True,
        config: Any = None,
        paths: Any = None,
    ) -> None:
        self.conn, self.proj, self.run_id = conn, proj, run_id
        self.objects, self.private_backend = objects, private_backend
        self.parameterize_hosts = parameterize_hosts
        self.parameterize_secrets = parameterize_secrets
        self.config, self.paths = config, paths


def _i1(ctx: _Ctx) -> list[str]:
    rep = accounting(ctx.conn, ctx.run_id)
    out = [] if rep.unaccounted == 0 else [f"UNACCOUNTED={rep.unaccounted}"]
    out += [f"chat {c} terminal with non-terminal segments" for c in rep.inconsistent_chats]
    out += [f"dangling lineage {c}" for c in rep.dangling_lineage]
    return out


def _i2(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute(
        "SELECT pack_id, units_json, state FROM work_packs WHERE run_id = ? ORDER BY pack_id",
        (ctx.run_id,),
    ):
        if row["state"] != "DONE":
            continue
        for conv_id, idx in json.loads(row["units_json"]):
            seg = ctx.conn.execute(
                "SELECT state, pack_id FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
                "AND segment_idx = ?",
                (ctx.run_id, conv_id, idx),
            ).fetchone()
            if seg is None or (seg[0] not in _TERMINAL and seg[1] == row["pack_id"]):
                out.append(f"pack {row['pack_id']} unit {conv_id}/{idx} not dispositioned")
    for row in ctx.conn.execute(
        "SELECT s.conv_id, s.segment_idx FROM segment_ledger s LEFT JOIN work_packs p "
        "ON p.pack_id = s.pack_id WHERE s.run_id = ? AND s.state IN "
        "('MAPPED_SIGNAL', 'MAPPED_NO_SIGNAL') AND (p.pack_id IS NULL OR p.state <> 'DONE')",
        (ctx.run_id,),
    ):
        out.append(f"mapped unit {row[0]}/{row[1]} has no DONE pack receipt")
    return out


def _resolve(ctx: _Ctx, ref: str, project: str | None) -> str | None:
    return resolve_text(ctx, ref, project)


def _i3(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute(
        "SELECT c.candidate_id, c.quote, c.span_ref, v.project_key FROM candidates c "
        "JOIN conversations v ON v.conv_id = c.conv_id WHERE c.run_id = ? ORDER BY 1",
        (ctx.run_id,),
    ):
        try:
            text = _resolve(ctx, row["span_ref"], row["project_key"])
        except AitopsyError as exc:
            out.append(f"candidate {row[0]} span unresolved: {exc.code}")
            continue
        if text is not None and norm(row["quote"]) not in norm(text):
            out.append(f"candidate {row[0]} quote not inside its span")
    return out


def _i4(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute("SELECT * FROM artifacts WHERE run_id = ?", (ctx.run_id,)):
        if float(row["synthesized_code_share"]) > MAX_SYNTHESIZED_CODE_SHARE:
            out.append(f"artifact {row['artifact_id']} exceeds synthesized code cap")
        verified = ctx.conn.execute(
            "SELECT COUNT(*) FROM artifact_evidence WHERE artifact_id = ? AND verified = 1",
            (row["artifact_id"],),
        ).fetchone()[0]
        if row["status"] in ("VERIFIED", "PUBLISHED") and not verified:
            out.append(f"artifact {row['artifact_id']} has no verified pullback evidence")
    return out


def _i5(ctx: _Ctx) -> list[str]:
    status = audit_status(ctx.conn, ctx.run_id)
    out = []
    if status["no_signal_units"] and not status["strata"]:
        out.append("MAPPED_NO_SIGNAL units exist but no false-negative audit was sampled")
    if status["unaudited"]:
        capped = " (budget-capped run: re-run the audit with a raised budget)" if (
            _budget_spent(ctx)) else ""
        out.append(f"{status['unaudited']} audit sample(s) still unaudited{capped}")
    return out


def _budget_spent(ctx: _Ctx) -> bool:
    """True when the run's metered spend has reached a configured hard cap."""
    row = ctx.conn.execute("SELECT budget_json, tokens_spent, cost_spent_usd FROM runs "
                           "WHERE run_id = ?", (ctx.run_id,)).fetchone()
    try:
        caps = json.loads(row["budget_json"] or "{}") if row is not None else {}
    except ValueError:
        return False
    tokens, usd = int(caps.get("max_tokens") or 0), float(caps.get("budget_usd") or 0.0)
    return bool(row is not None and ((tokens and int(row["tokens_spent"]) >= tokens)
                                     or (usd and float(row["cost_spent_usd"]) >= usd)))


def _i6(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute(
        "SELECT o.*, a.privacy_lane AS art_lane, a.status AS art_status FROM sink_outbox o "
        "LEFT JOIN artifacts a ON a.artifact_id = o.artifact_id ORDER BY o.outbox_id"
    ):
        key = outbox.idempotency_key(row["sink_id"], row["artifact_id"], row["op"],
                                     row["payload_hash"], route_id=row["route_id"])
        if key != row["idempotency_key"]:
            out.append(f"outbox {row['outbox_id']} idempotency key mismatch")
        if row["art_lane"] is None:
            out.append(f"outbox {row['outbox_id']} references unknown artifact")
            continue
        if row["op"] == "RETRACT" or row["state"] == "RETRACTED":
            # The former only transmits an opaque key. A retired UPSERT remains
            # immutable evidence of its original lane when the artifact changes.
            continue
        if row["privacy_lane"] != row["art_lane"]:
            out.append(f"outbox {row['outbox_id']} lane differs from its artifact")
        if row["privacy_lane"] == "private" and not ctx.private_backend and not (
                private_ok(ctx, row)):
            out.append(f"outbox {row['outbox_id']} leaks a private-lane artifact")
        if row["op"] == "UPSERT" and row["art_status"] not in ("VERIFIED", "PUBLISHED",
                                                               "RETRACTED"):
            out.append(f"outbox {row['outbox_id']} upserts an unverified artifact")
    return out


def _lane_policy(ctx: _Ctx, lane: PrivacyLane) -> tuple[bool, bool]:
    if lane is PrivacyLane.CLOUD:
        return True, True
    if lane is PrivacyLane.LOCAL_ONLY:
        return ctx.parameterize_hosts, True
    return ctx.parameterize_hosts, ctx.parameterize_secrets


def _i7(ctx: _Ctx) -> list[str]:
    out = []
    art_sql = "SELECT artifact_id, body_hash, privacy_lane FROM artifacts ORDER BY 1"
    for row in ctx.conn.execute(art_sql):
        try:
            body = ctx.objects.get_text(row["body_hash"])
        except AitopsyError:
            out.append(f"artifact {row[0]} body unreadable")
            continue
        lane = lane_of(row["privacy_lane"]) if row["privacy_lane"] else PrivacyLane.CLOUD
        hosts, secrets = _lane_policy(ctx, lane)
        if (hosts or secrets) and residual_findings(body, hosts=hosts, secrets=secrets):
            out.append(f"artifact {row[0]} contains an unparameterized secret/PII literal")
    cand_sql = (
        "SELECT c.candidate_id, c.claim, c.quote, c.recommended_lane, "
        "COALESCE(s.pinned_lane, v.privacy_lane) AS src_lane, v.privacy_lane AS conv_lane "
        "FROM candidates c "
        "LEFT JOIN segment_ledger s ON s.run_id = c.run_id AND s.conv_id = c.conv_id "
        "AND s.segment_idx = c.segment_idx "
        "LEFT JOIN conversations v ON v.conv_id = c.conv_id "
        "WHERE c.run_id = ?"
    )
    for row in ctx.conn.execute(cand_sql, (ctx.run_id,)):
        lanes = [
            lane_of(val)
            for val in (row["conv_lane"], row["src_lane"], row["recommended_lane"])
            if val
        ]
        lane = join_lanes(*lanes) if lanes else PrivacyLane.CLOUD
        hosts, secrets = _lane_policy(ctx, lane)
        if not hosts and not secrets:
            continue
        if residual_findings(row["claim"], hosts=hosts, secrets=secrets) or residual_findings(
            row["quote"], hosts=hosts, secrets=secrets
        ):
            out.append(f"candidate {row[0]} contains an unparameterized secret/PII literal")
    return out


def _i8(ctx: _Ctx) -> list[str]:
    nxt = {r[0]: r[1] for r in ctx.conn.execute(
        "SELECT decision_id, superseded_by FROM decision_records")}
    out = []
    for start in sorted(nxt):
        seen, cur = {start}, nxt[start]
        while cur is not None:
            if cur in seen:
                out.append(f"supersession cycle through {start}")
                break
            seen.add(cur)
            cur = nxt.get(cur)
    return out


def _i9(ctx: _Ctx) -> list[str]:
    out = []
    for project, n, top in ctx.conn.execute(
        "SELECT project_key, COUNT(*), MAX(seq) FROM project_folds GROUP BY project_key"
    ):
        if int(top) != int(n) - 1:
            out.append(f"project {project} fold log has gaps ({n} ops, max seq {top})")
    return out


def _i10(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute("SELECT * FROM artifacts WHERE run_id = ?", (ctx.run_id,)):
        refs = [r[0] for r in ctx.conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ?", (row["artifact_id"],))]
        bad = (row["kind"] not in _ART_KINDS or not re.fullmatch(r"[0-9a-f]{64}", row["body_hash"])
               or int(row["version"]) < 1 or not refs
               or any(not SPAN_PATTERN.match(r) for r in refs))
        if bad:
            out.append(f"artifact {row['artifact_id']} violates artifact.v1")
    for row in ctx.conn.execute("SELECT * FROM utilization_proposals"):
        spans = json.loads(row["evidence_json"])
        bad = (row["detector_id"] not in _DETECTORS or row["actuator_id"] not in _ACTUATORS
               or not all(str(row[k]).strip() for k in ("opportunity_predicate", "target_metric",
                                                         "guardrail_metric"))
               or not spans or any(not SPAN_PATTERN.match(s) for s in spans))
        if bad:
            out.append(f"proposal {row['proposal_id']} violates proposal.v1")
    return out


def _i11(ctx: _Ctx) -> list[str]:
    out = []
    for row in ctx.conn.execute(
        "SELECT e.episode_id, e.turn_start, e.turn_end, c.turn_count FROM episodes e "
        "JOIN chat_ledger c ON c.conv_id = e.conv_id AND c.run_id = ? "
        "WHERE e.run_id = ? OR e.run_id IS NULL",
        (ctx.run_id, ctx.run_id),
    ):
        if int(row["turn_end"]) >= max(1, int(row["turn_count"])):
            out.append(f"episode {row['episode_id']} exceeds its conversation bounds")
    return out + pinned_episode_violations(ctx)


def _i12(ctx: _Ctx) -> list[str]:
    out = []
    now = epoch_now()
    for row in ctx.conn.execute(
        "SELECT pack_id, units_json, lease_until FROM work_packs WHERE run_id = ? "
        "AND state = 'LEASED'",
        (ctx.run_id,),
    ):
        if row["lease_until"] is not None and float(row["lease_until"]) < now:
            out.append(f"pack {row['pack_id']} holds an expired lease")
    return out


def withheld_placeholders(conn: sqlite3.Connection, run_id: str) -> set[str]:
    """Chats a run froze as deliberately unread, in exactly the shape triage seeds them.

    ``EXCLUDED_USER`` on the chat and on its one segment of one accounting turn, the same
    recognized ``withheld:<reason>`` on both, no lineage pointer and no pinned evidence.
    Anything else that merely carries the prefix is an ordinary chat.
    """
    reasons = {f"withheld:{r}" for r in REASONS}
    return {str(conv_id) for conv_id, reason in conn.execute(
        "SELECT c.conv_id, c.reason FROM chat_ledger c WHERE c.run_id = ? AND "
        "c.state = 'EXCLUDED_USER' AND c.turn_count = 1 AND c.segment_count = 1 AND "
        "c.lineage_of IS NULL AND (SELECT COUNT(*) FROM segment_ledger s WHERE "
        "s.run_id = c.run_id AND s.conv_id = c.conv_id) = 1 AND EXISTS (SELECT 1 FROM "
        "segment_ledger s WHERE s.run_id = c.run_id AND s.conv_id = c.conv_id AND "
        "s.segment_idx = 0 AND s.state = 'EXCLUDED_USER' AND s.reason = c.reason AND "
        "s.lineage_of IS NULL AND s.source_rev IS NULL AND s.turn_start = 0 AND s.turn_end = 1)",
        (run_id,)) if reason in reasons}


def _i13(ctx: _Ctx) -> list[str]:
    out = [f"object {h} failed digest verification" for h in ctx.objects.verify_all()]
    if ctx.proj is None:
        return out
    # A chat ingest deliberately did not read has one accounting segment and, by
    # definition, no projected turn. Only that exact shape is exempt.
    unread = withheld_placeholders(ctx.conn, ctx.run_id)
    for conv_id, turns in ctx.conn.execute(
        "SELECT conv_id, turn_count FROM chat_ledger WHERE run_id = ? AND state NOT IN "
        "('EXCLUDED_DUPLICATE_LINEAGE', 'EXCLUDED_DUPLICATE_PREFIX', 'UNPARSEABLE', "
        "'EXCLUDED_EMPTY')",
        (ctx.run_id,),
    ):
        if conv_id in unread:
            continue
        pinned, got = pinned_count(ctx, conv_id)
        if pinned and got is None:
            out.append(f"conversation {conv_id} pinned evidence is corrupt or missing")
            continue
        if not pinned:
            got = ctx.proj.execute(
                "SELECT COUNT(*) FROM projection_turns WHERE conv_id = ?", (conv_id,)
            ).fetchone()[0]
        if int(got or 0) != int(turns):
            out.append(f"conversation {conv_id} projected {got}/{turns} turns")
    return out


CHECKS: dict[str, tuple[str, Callable[[_Ctx], list[str]]]] = {
    "I1": ("UNACCOUNTED == 0 and ledgers consistent", _i1),
    "I2": ("manifest bijection: DONE packs fully dispositioned", _i2),
    "I3": ("candidate SpanRefs resolve and contain their quotes", _i3),
    "I4": ("artifacts traceable to verified pullback (synthesized <= 20%)", _i4),
    "I5": ("false-negative audit sampled and completed", _i5),
    "I6": ("outbox idempotency and lane consistency", _i6),
    "I7": ("zero raw secrets in artifacts and candidates", _i7),
    "I8": ("acyclic supersession", _i8),
    "I9": ("contiguous project fold sequences", _i9),
    "I10": ("artifact.v1 / proposal.v1 schema conformity", _i10),
    "I11": ("episodes within conversation bounds", _i11),
    "I12": ("no expired leases", _i12),
    "I13": ("object digests + projection completeness", _i13),
    "I14": ("zero system/tool_call quotes and secret-free rationales", check_i14),
    "I15": ("Tier-A human corroboration and zero watchdog halts", check_i15),
    "I16": ("project episode gist memory_map compilation", check_i16),
    "I17": ("active decisions have a durable delivery outcome", check_i17),
    "I18": ("generated claims restate their verified evidence at an honest tier",
            check_claim_support),
}


def verify_invariants(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection | None,
    run_id: str,
    *,
    objects: ObjectStore,
    level: str = "quick",
    private_backend: bool = False,
    parameterize_hosts: bool = True,
    parameterize_secrets: bool = True,
    raise_on_failure: bool = False,
    config: Any = None,
    paths: Any = None,
) -> dict[str, Any]:
    if level not in LEVELS:
        raise UsageError(f"unknown verify level {level!r}", details={"allowed": sorted(LEVELS)})
    if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        raise UsageError(f"unknown run {run_id}")
    ctx = _Ctx(
        conn, proj, run_id, objects, private_backend,
        parameterize_hosts=parameterize_hosts, parameterize_secrets=parameterize_secrets,
        config=config, paths=paths,
    )
    invariants: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, str]] = []
    for inv in LEVELS[level]:
        title, check = CHECKS[inv]
        found = check(ctx)
        invariants[inv] = {"title": title, "ok": not found, "violations": found}
        violations += [{"invariant": inv, "message": m} for m in found]
    report = {
        "ok": not violations,
        "run_id": run_id,
        "level": level,
        "invariants": invariants,
        "violations": violations,
        "accounting": accounting(conn, run_id).to_dict(),
    }
    if raise_on_failure and violations:
        raise VerificationError(
            f"{len(violations)} invariant violation(s) in run {run_id}", details=report
        )
    return report


__all__ = ["CHECKS", "LEVELS", "verify_invariants"]
