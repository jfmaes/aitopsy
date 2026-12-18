"""Quality & provenance invariants I14-I16 and claim support (kept apart from accounting).

Author checks read the run's pinned evidence when present (a later re-ingest rewrites
``events``). I16 plans the run's rollup groups with the compiler's own
:func:`~aitopsy.pipeline.gist_rollup.plan_rollup_groups` (same NO_SIGNAL / suppression
filters and ``(project, period, bucket, lane)`` scoping), so it demands a memory map
exactly when the compiler would have produced one, and it accepts a memory map that was
legitimately retracted for ``STALE_DRIFT``, tombstoned by an operator suppression, or
withdrawn with a supersession that made its summary stale (each on exact proof).
Because the compiler and I16 share :func:`~aitopsy.pipeline.gist_rollup.episode_support`
(with the same superseded-evidence exclusion), a group the compiler cannot ground (an
arbitrary citation, or only replaced facts) is never demanded either.

:func:`check_claim_support` re-reads every candidate and every live artifact of a run
planned under the ``claim-support.v1`` evidence policy: each candidate claim (and kept
rationale) must still be supported by its own cited quote exactly as Map validated it,
each synthesized line must restate its verified evidence, and the stamped tier may not
exceed the evidence tier. Older runs keep the invariants they were planned under, so
historical verification and replay stay stable.
"""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from aitopsy.board.suppressions import SuppressionIndex, artifact_evidence_refs
from aitopsy.config import DEFAULT_BUCKETS
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.grounding import (
    artifact_tier,
    body_support,
    cited_span,
    profile_render_issue,
    span_evidence,
)
from aitopsy.evidence.projection_history import thinking_turns
from aitopsy.evidence.withdrawn_repeats import Repeats, proofs
from aitopsy.pipeline.delivery import bucket_floor
from aitopsy.pipeline.gist_rollup import (
    RollupGroup,
    StaleEvidence,
    episode_support,
    plan_rollup_groups,
    rollup_id_for,
)
from aitopsy.pipeline.provenance import TIERS, tier_rank
from aitopsy.pipeline.verify_wave9 import authors, retracted_memory_map
from aitopsy.policy.identity import direct_self_report, hosts, identity_claim
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.support import Evidence, check_support

_NON_QUOTABLE_EVENT_AUTHORS = frozenset({"system", "harness_injected", "tool_call"})
_TIER_A_STRICT = frozenset({"rule", "hook", "config_patch"})
VISIBLE_TURN_POLICY = "single-visible-turn.v1"
# Implies the single-visible-turn policy and adds the claim-support invariant.
CLAIM_SUPPORT_POLICY = "claim-support.v1"
_STAMP_RE = re.compile(r"^\[(" + "|".join(TIERS) + r")[ \]]")


def _evidence_policy(ctx: Any) -> str | None:
    row = ctx.conn.execute("SELECT plan_json FROM runs WHERE run_id=?", (ctx.run_id,)).fetchone()
    try:
        policy = json.loads(row[0] or "{}").get("evidence_policy") if row else None
    except (ValueError, AttributeError):
        return None
    return policy if isinstance(policy, str) else None


def _visible_turn_policy(ctx: Any) -> bool:
    # Old receipts are still replayable. All deliveries obey current policy regardless
    # of plan version. New runs must also pass the stronger invariant at verification.
    return _evidence_policy(ctx) in (VISIBLE_TURN_POLICY, CLAIM_SUPPORT_POLICY)


def check_i14(ctx: Any) -> list[str]:
    """I14: zero candidates grounded in system/harness/tool_call turns; rationales secret-free."""
    out: list[str] = []
    res_kw: dict[str, Any] = {"hosts": ctx.parameterize_hosts}
    if "secrets" in inspect.signature(residual_findings).parameters:
        res_kw["secrets"] = ctx.parameterize_secrets
    cols = {r[1] for r in ctx.conn.execute("PRAGMA table_info(candidates)")}
    strict = _visible_turn_policy(ctx)
    sel_rat = ", c.rationale" if "rationale" in cols else ""
    for row in ctx.conn.execute(
        f"SELECT c.candidate_id, c.conv_id, c.span_ref{sel_rat} FROM candidates c "
        "WHERE c.run_id = ? ORDER BY 1",
        (ctx.run_id,),
    ):
        cid, conv_id, ref = str(row[0]), str(row[1]), str(row[2])
        try:
            span = SpanRef.parse(ref)
            if span.conv_id != conv_id or (strict and span.turn_start != span.turn_end):
                out.append(f"candidate {cid} spans invalid turns")
                continue
            hist = authors(ctx, conv_id)
            if hist is None:
                rows = ctx.conn.execute(
                    "SELECT author_kind FROM events WHERE conv_id=? AND turn_index BETWEEN ? AND ?",
                    (conv_id, span.turn_start, span.turn_end))
                kinds = {r[0] for r in rows}
            elif span.turn_start == span.turn_end:
                kinds = {hist.get(span.turn_start)}
            else:
                kinds = {author for t, author in hist.items()
                         if span.turn_start <= t <= span.turn_end}
            for kind in sorted(kinds & _NON_QUOTABLE_EVENT_AUTHORS):
                out.append(f"candidate {cid} grounded in non-quotable {kind} turn")
            if strict and ctx.proj is not None and span.turn_start in thinking_turns(
                ctx.conn, ctx.proj, ctx.run_id, conv_id
            ):
                out.append(f"candidate {cid} grounded in a thinking turn")
        except AitopsyError:
            out.append(f"candidate {cid} has invalid evidence")
        if sel_rat and isinstance(row[3], str) and row[3]:
            slane = ctx.conn.execute(
                "SELECT privacy_lane FROM conversations WHERE conv_id = ?", (conv_id,)
            ).fetchone()
            is_priv = bool(slane and slane[0] == "private")
            kw = {"hosts": res_kw["hosts"] and not is_priv,
                  **({"secrets": res_kw.get("secrets", True)} if "secrets" in res_kw else {})}
            if residual_findings(row[3], **kw):
                out.append(f"candidate {cid} rationale has unredacted secret/PII")
    return out


def check_i15(ctx: Any) -> list[str]:
    """I15: Tier-A strict directives have TRUSTED_USER context and watchdog did not halt."""
    out: list[str] = []
    for row in ctx.conn.execute(
        "SELECT candidate_id, conv_id, segment_idx, kind FROM candidates "
        "WHERE run_id = ? AND kind IN ('rule', 'hook', 'config_patch') ORDER BY 1",
        (ctx.run_id,),
    ):
        cid, conv_id, seg_idx, kind = str(row[0]), str(row[1]), int(row[2]), str(row[3])
        seg = ctx.conn.execute(
            "SELECT turn_start, turn_end FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
            "AND segment_idx = ?",
            (ctx.run_id, conv_id, seg_idx),
        ).fetchone()
        lo, hi = (int(seg[0]), int(seg[1])) if seg else (0, 10**9)
        hist = authors(ctx, conv_id)
        has_human = (
            (True if any(lo <= i < hi and a == "human_typed" for i, a in hist.items()) else None)
            if hist is not None else ctx.conn.execute(
                "SELECT 1 FROM events WHERE conv_id = ? AND turn_index >= ? AND turn_index < ? "
                "AND author_kind = 'human_typed' LIMIT 1",
                (conv_id, lo, hi),
            ).fetchone()
        )
        if has_human is None:
            out.append(f"{kind} candidate {cid} lacks human_typed turn in unit")
    if ctx.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='watchdog_events'"
    ).fetchone():
        halted = ctx.conn.execute(
            "SELECT gate, metrics_json FROM watchdog_events "
            "WHERE run_id = ? AND status = 'HALTED' ORDER BY event_id DESC LIMIT 1",
            (ctx.run_id,),
        ).fetchone()
        if halted is not None:
            info = json.loads(halted[1] or "{}")
            out.append(f"watchdog {halted[0]} halted: {info.get('violations', [])[:2]}")
    return out


def _ctx_buckets(ctx: Any) -> tuple[list[str], dict[str, str]]:
    """Configured buckets/floors, else the run's own declared buckets (bare test contexts)."""
    config = getattr(ctx, "config", None)
    privacy = getattr(config, "privacy", None)
    if privacy is not None:
        return list(privacy.buckets), dict(privacy.bucket_floors)
    seen = [str(r[0]) for r in ctx.conn.execute(
        "SELECT DISTINCT bucket FROM episode_annotations WHERE run_id = ? AND bucket IS NOT NULL "
        "ORDER BY bucket", (ctx.run_id,))]
    return (seen or list(DEFAULT_BUCKETS)), {}


def _group_exempt(ctx: Any, group: RollupGroup, sidx: SuppressionIndex,
                  stale: StaleEvidence | None = None, *,
                  repeats: Callable[[str], Repeats] | None = None) -> bool:
    """Groups the compiler holds (private without a backend) or cannot evidence."""
    rows = group.rows
    personal = group.bucket == "personal" or bucket_floor_safe(group.bucket) == "private"
    if not ctx.private_backend and (
        group.lane == "private" or personal or any(r["privacy_lane"] == "private" for r in rows)
    ):
        return True
    if ctx.proj is None:
        return False
    supported = []
    for row in rows:
        if episode_support(ctx.conn, ctx.proj, row, group.project_key, sidx,
                           stale=stale, repeats=repeats):
            supported.append(row)
            if RollupGroup(group.project_key, group.period, group.bucket,
                           group.lane, tuple(supported)).qualifies:
                return False
    return True


def check_i16(ctx: Any) -> list[str]:
    """I16: every qualifying rollup group of a named project yields a VERIFIED memory_map."""
    out: list[str] = []
    cols = {r[1] for r in ctx.conn.execute("PRAGMA table_info(episode_annotations)")}
    if "gist" not in cols:
        return out
    has_artifacts = ctx.conn.execute(
        "SELECT 1 FROM artifacts WHERE run_id = ? LIMIT 1", (ctx.run_id,)
    ).fetchone() is not None
    if not has_artifacts:
        return out
    buckets, floors = _ctx_buckets(ctx)
    sidx = SuppressionIndex.load(ctx.conn)
    repeats = proofs(ctx.conn, ctx.proj, sidx.ranges, sidx.span_refs)
    strict = _visible_turn_policy(ctx)
    needed: dict[str, int] = Counter()
    stale: dict[str, StaleEvidence] = {}
    for group in plan_rollup_groups(ctx.conn, ctx.run_id, buckets=buckets, bucket_floors=floors,
                                    suppressed=sidx):
        if group.unknown or not group.qualifies:
            continue
        if group.project_key not in stale:
            stale[group.project_key] = StaleEvidence.load(ctx.conn, group.project_key)
        if _group_exempt(ctx, group, sidx, stale[group.project_key], repeats=repeats):
            continue
        if strict:
            aid = rollup_id_for(ctx.run_id, group.project_key, group.period,
                                group.bucket, group.lane)
            mm = ctx.conn.execute(
                "SELECT 1 FROM artifacts WHERE run_id=? AND artifact_id=? AND kind='memory_map' "
                "AND project_key=? AND bucket=? AND status IN ('VERIFIED','PUBLISHED')",
                (ctx.run_id, aid, group.project_key, group.bucket),
            ).fetchone()
            if mm is None and not retracted_memory_map(ctx, group.project_key, aid):
                out.append(f"project {group.project_key} missing VERIFIED memory_map {aid}")
        else:
            needed[group.project_key] += group.gists
    for pk, gists in sorted(needed.items()):
        if gists < 2:
            continue  # gist-less rollups are optional (intent-only bullets)
        mm = ctx.conn.execute(
            "SELECT 1 FROM artifacts WHERE run_id = ? AND kind = 'memory_map' "
            "AND project_key = ? AND status IN ('VERIFIED','PUBLISHED') LIMIT 1",
            (ctx.run_id, pk),
        ).fetchone()
        if mm is None and not retracted_memory_map(ctx, pk):
            out.append(f"project {pk} missing VERIFIED memory_map for {gists} episode gists")
    return out


def check_claim_support(ctx: Any) -> list[str]:
    """Live artifacts of a claim-support run restate their evidence at an honest tier.

    Applies only to runs planned under ``claim-support.v1`` (see the module docstring).
    Each ``VERIFIED``/``PUBLISHED`` artifact of the run must resolve its evidence, keep
    every synthesized line supported (:func:`~aitopsy.evidence.grounding.body_support`;
    a profile document must stay a verbatim typed self-report) and carry a title stamp
    no stronger than :func:`~aitopsy.evidence.grounding.artifact_tier`.
    """
    if _evidence_policy(ctx) != CLAIM_SUPPORT_POLICY or ctx.proj is None:
        return []
    out = _candidate_support(ctx)
    for row in ctx.conn.execute(
        "SELECT artifact_id, title, body_hash, project_key, privacy_lane, bucket FROM artifacts "
        "WHERE run_id = ? "
        "AND status IN ('VERIFIED','PUBLISHED') ORDER BY artifact_id", (ctx.run_id,),
    ).fetchall():
        aid, title = str(row[0]), str(row[1] or "")
        refs = artifact_evidence_refs(ctx.conn, aid)
        if not refs:
            continue
        try:
            spans = [cited_span(ctx.conn, ctx.proj, ctx.run_id, ref, row[3]) for ref in refs]
            body = ctx.objects.get_text(str(row[2]))
        except (AitopsyError, ValueError, KeyError, OSError):
            out.append(f"artifact {aid} evidence or body does not resolve")
            continue
        if identity_claim(title + "\n" + body) or any(identity_claim(s.text) for s in spans):
            # A later withdrawal can block all or part of a genuine claim. The
            # original heading, body, evidence and lane still have to match.
            try:
                issue = profile_render_issue(
                    ctx.conn, row[3], refs, spans, title, body, PrivacyLane(row[4]),
                    config=getattr(ctx, "config", None),
                )
            except (AitopsyError, ValueError):
                issue = "unverified"
            if issue:
                out.append(f"artifact {aid} profile is not a verbatim typed self-report")
            continue
        verdict = body_support(body, spans, memory_map=aid.startswith("ar_mm_"), bucket=row[5])
        if not verdict:
            out.append(f"artifact {aid} states an unsupported claim ({verdict.reason})")
        stamp = _STAMP_RE.match(title)
        honest = artifact_tier(aid, title, body, spans)
        if stamp and tier_rank(stamp.group(1)) < tier_rank(honest):
            out.append(f"artifact {aid} is stamped {stamp.group(1)} above its evidence ({honest})")
    return out


def _candidate_support(ctx: Any) -> list[str]:
    """Each candidate still says what its own cited quote says (the Map C10 check).

    The stored claim is re-checked against the frozen quote and its turn as validation
    accepted it. Claims are stored parameterized (secrets and hosts replaced), so the
    evidence counts in its raw or its equally parameterized form; a profile claim must
    remain a direct self-report of that turn. A later edit of a stored claim (with any
    rehash) is therefore detected. A kept rationale is re-checked when it was stored
    whole. Spans that no longer resolve are reported by I3/I14.
    """
    out: list[str] = []
    cols = {r[1] for r in ctx.conn.execute("PRAGMA table_info(candidates)")}
    rationale = "c.rationale" if "rationale" in cols else "NULL"
    for cid, claim, ref, bucket, project, rat in ctx.conn.execute(
        f"SELECT c.candidate_id, c.claim, c.span_ref, c.bucket, v.project_key, {rationale} "
        "FROM candidates c JOIN conversations v ON v.conv_id = c.conv_id "
        "WHERE c.run_id = ? ORDER BY c.candidate_id", (ctx.run_id,),
    ).fetchall():
        try:
            span = cited_span(ctx.conn, ctx.proj, ctx.run_id, str(ref), project)
        except (AitopsyError, ValueError):
            continue  # I3/I14 report unresolvable or non-quotable evidence
        claim = str(claim or "")
        forms = _evidence_forms(span)
        if identity_claim(claim) or identity_claim(span.text) or (
                bucket == "personal" and bool(hosts(claim) or hosts(span.text))):
            if not any(direct_self_report(claim, text, context) for text, context, _ in forms):
                out.append(f"candidate {cid} profile claim is not its typed self-report")
            continue
        verdict = check_support(claim, [forms[0][2]])
        if not verdict and not check_support(claim, [forms[1][2]]):
            out.append(f"candidate {cid} claim is not supported by its quote ({verdict.reason})")
        if (isinstance(rat, str) and rat.strip() and len(rat) < _RATIONALE_STORED
                and not any(check_support(rat, [item]) for _, _, item in forms)):
            out.append(f"candidate {cid} rationale is not supported by its quote")
    return out


_RATIONALE_STORED = 400  # Map commit keeps at most this many rationale characters


def _evidence_forms(span: Any) -> list[tuple[str, str, Any]]:
    """``(text, context, Evidence)`` of a cited span: raw, then parameterized like a claim."""
    raw = span_evidence(span)
    context = span.context or span.text
    text, ctx = sanitize(span.text).text, sanitize(context).text
    offset = ctx.find(text)
    clean = Evidence(text, context=ctx if offset >= 0 else None,
                     offset=offset if offset >= 0 else None, author=raw.author)
    return [(span.text, context, raw), (text, ctx, clean)]


def bucket_floor_safe(bucket: str) -> str:
    return "private" if bucket == "personal" else "local_only"


__all__ = [
    "CLAIM_SUPPORT_POLICY", "VISIBLE_TURN_POLICY", "bucket_floor", "check_claim_support",
    "check_i14", "check_i15", "check_i16",
]
