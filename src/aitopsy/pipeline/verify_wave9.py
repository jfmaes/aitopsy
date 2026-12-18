"""Wave 9 verifier helpers: pinned historical evidence, private delivery, retractions.

Shared by :mod:`aitopsy.pipeline.verify` and :mod:`aitopsy.pipeline.verify_quality`.
Every helper takes the verifier ``_Ctx`` (``conn``, ``proj``, ``run_id``, ``objects``,
optional ``config``/``paths``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError
from aitopsy.evidence.projection_history import (
    check_binding,
    historical_authors,
    pin_row,
    resolve_run_span,
    verify_pin,
)


def resolve_text(ctx: Any, ref: str, project: str | None) -> str | None:
    """Span text exactly as ``ctx.run_id`` froze it (pinned, or provably-live legacy)."""
    if ctx.proj is None:
        return None
    return resolve_run_span(ctx.conn, ctx.proj, ctx.run_id, ref, project_key=project,
                            lane=PrivacyLane.PRIVATE).text


def authors(ctx: Any, conv_id: str) -> dict[int, str] | None:
    """Pinned ``turn -> author_kind`` for the run, or ``None`` (fall back to ``events``)."""
    return historical_authors(ctx.conn, ctx.proj, ctx.run_id, conv_id)


def pinned_count(ctx: Any, conv_id: str) -> tuple[bool, int | None]:
    """``(pinned, turn_count)``; ``(True, None)`` flags a corrupt or missing version."""
    row = pin_row(ctx.conn, ctx.run_id, conv_id)
    if row is None or ctx.proj is None:
        return False, None
    header = verify_pin(ctx.proj, str(row[0]))
    if header is None:
        return True, None
    try:
        check_binding(header, row, conv_id)
    except AitopsyError:
        return True, None
    return True, int(row[4])


def pinned_episode_violations(ctx: Any) -> list[str]:
    """Frozen episode bounds of every pinned chat stay inside its pinned turn count."""
    out: list[str] = []
    if ctx.proj is None:
        return out
    for row in ctx.conn.execute(
        "SELECT * FROM run_evidence_pins WHERE run_id = ? "
        "ORDER BY conv_id", (ctx.run_id,),
    ):
        conv_id, turns = row["conv_id"], row["turn_count"]
        header = verify_pin(ctx.proj, str(row["pin_hash"]))
        try:
            if header is None:
                out.append(f"pinned evidence {conv_id} missing or corrupt")
                continue
            check_binding(header, row, conv_id)
        except AitopsyError:
            out.append(f"pinned evidence {conv_id} metadata mismatch")
            continue
        for bounds in header.get("episodes") or ():
            if int(bounds[1]) >= max(1, int(turns)):
                out.append(f"pinned episode {conv_id}:{bounds[0]}-{bounds[1]} exceeds bounds")
    return out


def private_ok(ctx: Any, row: Any) -> bool:
    """True when a PRIVATE outbox row is eligible for a local private sink."""
    config, paths = getattr(ctx, "config", None), getattr(ctx, "paths", None)
    if config is None or paths is None:
        return False
    try:
        from aitopsy.sinks.private_delivery import can_deliver_private
    except ImportError:
        return False
    try:
        document = json.loads(ctx.objects.get_text(row["payload_hash"]))
    except (AitopsyError, ValueError, TypeError, KeyError, OSError):
        return False
    if not isinstance(document, dict):
        return False
    return bool(can_deliver_private(
        config, paths, sink_id=row["sink_id"], route_id=row["route_id"], document=document,
    ))


def evidence_digest(conn: Any, artifact_id: str) -> str:
    """Digest of an artifact's sorted evidence rows (matches the liveness retractor)."""
    try:
        from aitopsy.pipeline.liveness_retract import evidence_hash
    except ImportError:
        rows = sorted(
            (str(r[0]), str(r[1]), int(r[2])) for r in conn.execute(
                "SELECT span_ref, role, verified FROM artifact_evidence WHERE artifact_id = ?",
                (artifact_id,))
        )
        material = json.dumps(rows, separators=(",", ":"))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()
    return str(evidence_hash(conn, artifact_id))


def retracted_memory_map(ctx: Any, project: str, expected: str | None = None) -> bool:
    """A legitimately retracted memory_map stands in for a VERIFIED one.

    Accepted tombstones are a ``STALE_DRIFT`` liveness retraction, an operator
    suppression (``artifact_suppressions``), or a withdrawal with a supersession that
    made the map's summary stale (:func:`_withdrawn_map`). Each must prove the exact prior
    verified version of *this run's* artifact (``version`` and unchanged ``body_hash``)
    and that every verified evidence span still resolves for this run independently of
    the live projection; the first two also prove the same sorted evidence digest.
    """
    return (_liveness_retracted_map(ctx, project, expected)
            or _suppressed_map(ctx, project, expected)
            or _withdrawn_map(ctx, project, expected))


def _withdrawn_map(ctx: Any, project: str, expected: str | None = None) -> bool:
    """A map withdrawn together with the decision whose replaced fact it summarized.

    Proof: a ``RETRACT`` of this run's map is linked (``outbox_successors``) to a decision
    of the project that is ``SUPERSEDED``; the withdrawn ``delivery.v1`` envelope is
    exactly the artifact's current version and body; the map depends on that decision
    (:func:`~aitopsy.pipeline.gist_rollup.stale_dependency`: a shared cited turn or a
    restated fact); and every verified evidence span still resolves for this run.
    """
    if not _has_table(ctx, "outbox_successors") or getattr(ctx, "objects", None) is None:
        return False
    from aitopsy.pipeline.gist_rollup import stale_dependency

    rows = ctx.conn.execute(
        "SELECT artifact_id, version, body_hash FROM artifacts WHERE run_id = ? "
        "AND kind = 'memory_map' AND project_key = ? AND status = 'RETRACTED' "
        "ORDER BY artifact_id", (ctx.run_id, project),
    ).fetchall()
    for aid, version, body_hash in rows:
        if expected is not None and aid != expected:
            continue
        refs = [str(r[0]) for r in ctx.conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1 "
            "ORDER BY span_ref", (aid,))]
        if not refs or not all(_resolves(ctx, ref, project) for ref in refs):
            continue
        for payload, cause in ctx.conn.execute(
            "SELECT o.payload_hash, s.decision_id FROM sink_outbox o JOIN outbox_successors s "
            "ON s.outbox_id = o.outbox_id WHERE o.artifact_id = ? AND o.op = 'RETRACT' "
            "AND s.project_key = ? ORDER BY o.outbox_id", (aid, project),
        ).fetchall():
            body = delivery_body(ctx, str(payload), str(aid), int(version), str(body_hash))
            dec = ctx.conn.execute(
                "SELECT statement, span_refs_json FROM decision_records WHERE decision_id = ? "
                "AND project_key = ? AND status = 'SUPERSEDED'", (cause, project),
            ).fetchone()
            if body is None or dec is None:
                continue
            try:
                cause_refs = [str(r) for r in json.loads(dec[1] or "[]") if isinstance(r, str)]
            except (TypeError, ValueError):
                continue
            if stale_dependency(refs, body, cause_refs, str(dec[0] or "")):
                return True
    return False


def delivery_body(ctx: Any, payload: str, aid: str, version: int, body_hash: str) -> str | None:
    """Resolve the exact version and body from a delivery or withdrawal envelope."""
    try:
        env = json.loads(ctx.objects.get_text(payload))
    except (AitopsyError, OSError, ValueError, TypeError):
        return None
    if not isinstance(env, dict) or env.get("schema") != "delivery.v1":
        return None
    body = env.get("body")
    if (str(env.get("artifact_id")) != aid or not isinstance(body, str)
            or not isinstance(env.get("version"), int) or env["version"] != version
            or hashlib.sha256(body.encode("utf-8")).hexdigest() != body_hash):
        return None
    return body


def _has_table(ctx: Any, name: str) -> bool:
    return ctx.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def _suppressed_map(ctx: Any, project: str, expected: str | None = None) -> bool:
    if not _has_table(ctx, "artifact_suppressions"):
        return False
    rows = ctx.conn.execute(
        "SELECT a.artifact_id, a.version, a.body_hash, s.artifact_version, s.body_hash, "
        "s.evidence_hash, s.prior_status FROM artifacts a JOIN artifact_suppressions s "
        "ON s.project_key = a.project_key AND s.target_kind = 'artifact' "
        "AND s.target_id = a.artifact_id WHERE a.run_id = ? AND a.kind = 'memory_map' "
        "AND a.project_key = ? AND a.status = 'RETRACTED' ORDER BY a.artifact_id",
        (ctx.run_id, project),
    ).fetchall()
    for row in rows:
        aid = str(row[0])
        if expected is not None and aid != expected:
            continue
        if (int(row[1]) != int(row[3] or 0) or row[2] != row[4]
                or row[6] not in ("VERIFIED", "PUBLISHED")
                or evidence_digest(ctx.conn, aid) != row[5]):
            continue
        refs = [str(r[0]) for r in ctx.conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1 "
            "ORDER BY span_ref", (aid,))]
        if refs and all(_resolves(ctx, ref, project) for ref in refs):
            return True
    return False


def _liveness_retracted_map(ctx: Any, project: str, expected: str | None = None) -> bool:
    if not _has_table(ctx, "liveness_retractions"):
        return False
    rows = ctx.conn.execute(
        "SELECT a.artifact_id, a.version, a.body_hash, r.artifact_version, r.body_hash, "
        "r.evidence_hash, r.prior_status, c.status, c.project_key, c.target_kind, c.target_id "
        "FROM artifacts a JOIN liveness_retractions r ON r.project_key = a.project_key "
        "AND r.target_kind = 'artifact' AND r.target_id = a.artifact_id "
        "JOIN liveness_checks c ON c.check_id = r.check_id "
        "WHERE a.run_id = ? AND a.kind = 'memory_map' AND a.project_key = ? "
        "AND a.status = 'RETRACTED' AND r.reason = 'STALE_DRIFT' ORDER BY a.artifact_id",
        (ctx.run_id, project),
    ).fetchall()
    for row in rows:
        aid = str(row[0])
        if expected is not None and aid != expected:
            continue
        if (int(row[1]) != int(row[3] or 0) or row[2] != row[4]
                or row[6] not in ("VERIFIED", "PUBLISHED") or row[7] != "STALE_DRIFT"
                or row[8] != project or row[9] != "artifact" or row[10] != aid
                or evidence_digest(ctx.conn, aid) != row[5]):
            continue
        refs = [str(r[0]) for r in ctx.conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1 "
            "ORDER BY span_ref", (aid,))]
        if refs and all(_resolves(ctx, ref, project) for ref in refs):
            return True
    return False


def _resolves(ctx: Any, ref: str, project: str) -> bool:
    try:
        return resolve_text(ctx, ref, project) is not None
    except AitopsyError:
        return False


__all__ = [
    "authors",
    "delivery_body",
    "evidence_digest",
    "pinned_count",
    "pinned_episode_violations",
    "private_ok",
    "resolve_text",
    "retracted_memory_map",
]
