"""``I17``: every active decision of a new run has a durable, consistent delivery outcome.

Runs planned with ``outcome_policy = decision-outcomes.v1`` (schema v10) must leave, for
each decision their Fold created that is still active, a ``decision_outcomes`` row of the
same run: ``DELIVERABLE`` (its artifact is live and has an outbox delivery), or an explicit
``HELD``/``SUPPRESSED`` reason. The decision's statement must also still equal the text of
the Fold op that created it, and a delivered artifact must still represent it: the title
row equals the body heading, and the body statement states no value and no polarity the
decision does not. Historical runs and boards that predate the ledger are not checked and
never altered; a read-only verifier on a v9 board simply finds no table.

A delivered artifact must also be classified by its own decision
(:mod:`aitopsy.pipeline.classification`, given the configured buckets): its kind is the
kind of the decision's own claims, its bucket one its own or merged claims declared, and
its lane no looser than the strictest restriction of its members, its Fold floors, its
cited spans and every claim of the project citing an overlapping excerpt of the same
revision -- so a note that borrowed another note's category, or lost the floor of words
it shares, fails here instead of passing silently.
"""

from __future__ import annotations

import json
from typing import Any

from aitopsy.board.liveness_store import active_source, has_object
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.pipeline import classification
from aitopsy.pipeline.fold_semantics import signature
from aitopsy.pipeline.verify_wave9 import delivery_body
from aitopsy.policy.identity import identity_claim
from aitopsy.policy.taint import lane_of

OUTCOME_POLICY = "decision-outcomes.v1"
_LIVE = ("VERIFIED", "PUBLISHED")


def run_has_outcome_policy(conn: Any, run_id: str) -> bool:
    row = conn.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    try:
        plan = json.loads(row[0] or "{}") if row is not None else {}
    except ValueError:
        return False
    return isinstance(plan, dict) and plan.get("outcome_policy") == OUTCOME_POLICY


def _tombstoned(conn: Any, artifact_id: str) -> bool:
    for table in ("artifact_suppressions", "liveness_retractions"):
        if has_object(conn, table) and conn.execute(
            f"SELECT 1 FROM {table} WHERE target_kind = 'artifact' AND target_id = ? LIMIT 1",
            (artifact_id,),
        ).fetchone():
            return True
    return False


def body_statement(body: str) -> str:
    """The statement paragraph of a compiled body (after the H1 and its stamp)."""
    out: list[str] = []
    started = False
    for line in body.splitlines():
        if not started:
            started = line.startswith("# ")
            continue
        if line.startswith("## "):
            break
        if line.startswith("[Provenance: ") and line.rstrip().endswith("]") and not any(out):
            continue  # the provenance stamp
        out.append(line)
    return "\n".join(out).strip()


def _represents(ctx: Any, aid: str, statement: str) -> str | None:
    row = ctx.conn.execute("SELECT title, body_hash, version FROM artifacts WHERE artifact_id = ?",
                           (aid,)).fetchone()
    try:
        body = ctx.objects.get_text(row[1])
    except (AitopsyError, OSError, TypeError):
        return "body is unreadable"
    first = body.splitlines()[0] if body else ""
    if first != f"# {row[0]}":
        return "title differs from its body heading"
    # An earlier version or a rehashed edit to the heading, evidence or citation
    # must not pass on the strength of the original delivery.
    payloads = ctx.conn.execute(
        "SELECT payload_hash FROM sink_outbox WHERE artifact_id = ? AND op = 'UPSERT' "
        "ORDER BY outbox_id DESC", (aid,))
    if not any(delivery_body(ctx, payload, aid, row[2], row[1]) == body for payload, in payloads):
        return "has no outbox delivery for this version and body"
    shown, want = signature(body_statement(body)), signature(statement)
    if not set(shown.values) <= set(want.values) or shown.polarity != want.polarity:
        return "body statement differs from its decision"
    return None


class _Span:
    """A decision ref for the classification check (resolved when the projection allows)."""

    __slots__ = ("context", "privacy_lane", "span_ref")

    def __init__(self, span_ref: Any, privacy_lane: PrivacyLane | None, context: str) -> None:
        self.span_ref, self.privacy_lane, self.context = span_ref, privacy_lane, context


def _spans(ctx: Any, refs: list[str], project: str) -> list[Any]:
    from aitopsy.evidence.projection_history import resolve_run_span

    out: list[Any] = []
    for raw in refs:
        span = classification.parse_span(raw)
        if span is None:
            continue
        resolved = None
        if getattr(ctx, "proj", None) is not None:
            try:
                resolved = resolve_run_span(ctx.conn, ctx.proj, ctx.run_id, span,
                                            project_key=project, lane=PrivacyLane.PRIVATE)
            except (AitopsyError, ValueError):
                resolved = None
        out.append(resolved if resolved is not None else _Span(span, None, ""))
    return out


def _classified(ctx: Any, did: str, statement: str, aid: str,
                member: classification.Membership,
                index: classification.EvidenceIndex) -> str | None:
    """Why the live artifact ``aid`` is not classified by decision ``did`` (else ``None``)."""
    art = ctx.conn.execute("SELECT kind, bucket, privacy_lane, project_key FROM artifacts "
                           "WHERE artifact_id = ?", (aid,)).fetchone()
    if art is None:
        return None
    project = str(art[3] or "")
    try:
        refs = [str(r) for r in json.loads(ctx.conn.execute(
            "SELECT span_refs_json FROM decision_records WHERE decision_id = ?",
            (did,)).fetchone()[0] or "[]")]
    except (TypeError, ValueError):
        return None
    known = [PrivacyLane.PRIVATE] if identity_claim(statement) else []
    found = classification.classify(
        ctx.config, statement=statement, membership=member, spans=_spans(ctx, refs, project),
        project=project, index=index, extra_lanes=known)
    if art[0] != found.kind:
        return f"kind {art[0]} is not the kind of its own claims ({found.kind})"
    declared = {str(r.get("bucket")) for r in (*found.own, *member.merged) if r.get("bucket")}
    declared |= set(member.buckets)
    if art[1] is not None and str(art[1]) not in declared:
        return f"bucket {art[1]} is borrowed from claims that are not its own"
    if lane_of(art[2]).rank < found.lane.rank:
        return (f"lane {art[2]} is below the {found.lane.value} restriction of its own "
                "claims and the words it shares")
    return None


def check_i17(ctx: Any) -> list[str]:
    conn = ctx.conn
    if not has_object(conn, "decision_outcomes") or not run_has_outcome_policy(conn, ctx.run_id):
        return []
    outcomes = {
        str(r[0]): (str(r[1]), str(r[2]), r[3])
        for r in conn.execute(
            "SELECT decision_id, outcome, reason, artifact_id FROM decision_outcomes "
            "WHERE run_id = ?", (ctx.run_id,))
    }
    out: list[str] = []
    rows = conn.execute(
        f"SELECT d.decision_id, d.statement, f.payload_json, f.project_key FROM project_folds f "
        f"JOIN {active_source(conn)} d ON d.decision_id = f.new_id "
        "WHERE f.run_id = ? AND f.op_kind IN ('ADD_DECISION', 'SUPERSEDE') "
        "AND d.status = 'ACTIVE' ORDER BY f.project_key, f.seq",
        (ctx.run_id,),
    ).fetchall()
    classify = getattr(getattr(ctx, "config", None), "privacy", None) is not None
    members = classification.load_memberships(conn, [
        (str(r[3]), str(r[0]), classification.payload_of(r[2])) for r in rows]) if classify else {}
    index = classification.EvidenceIndex(conn)
    for did, statement, raw, _project in rows:
        try:
            text = json.loads(raw or "{}").get("text")
        except (ValueError, AttributeError):
            text = None
        if isinstance(text, str) and text != statement:
            out.append(f"decision {did} statement differs from the Fold op that created it")
        found = outcomes.get(str(did))
        if found is None:
            out.append(f"active decision {did} has no recorded delivery outcome")
            continue
        outcome, reason, aid = found
        if outcome != "DELIVERABLE":
            continue
        art = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                           (aid,)).fetchone() if aid else None
        if art is None:
            out.append(f"decision {did} is DELIVERABLE ({reason}) without an artifact")
        elif art[0] not in _LIVE and not _tombstoned(conn, str(aid)):
            out.append(f"decision {did} is DELIVERABLE but artifact {aid} is {art[0]}")
        elif art[0] in _LIVE:
            problem = _represents(ctx, str(aid), str(statement))
            if problem is None and classify and str(did) in members:
                problem = _classified(ctx, str(did), str(statement), str(aid),
                                      members[str(did)], index)
            if problem:
                out.append(f"decision {did} artifact {aid}: {problem}")
    return out


__all__ = ["OUTCOME_POLICY", "body_statement", "check_i17", "run_has_outcome_policy"]
