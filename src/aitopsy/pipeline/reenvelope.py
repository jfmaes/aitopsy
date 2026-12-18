"""Re-stamp already compiled artifacts with 4-tier provenance (``aitopsy re-envelope``).

Artifacts compiled before provenance stamping carry no tier, no ``[Provenance: ...]``
header and a hardcoded ``synthesized_code_share``. Re-enveloping rewrites each surviving
(``VERIFIED``/``PUBLISHED``, never suppressed or retracted) artifact *in place*:

* the tier is derived from its verified evidence (authorship caps it, and only a
  complete plainly asserted typed sentence stays ``human_verified``; a paraphrase is
  ``chat_extract``, see :func:`aitopsy.evidence.grounding.artifact_tier`), the evidence
  date and harness from the board; the title gets the ``[<tier> <YYYY-MM>]`` stamp and the
  body the header under the H1 and every H2 (earlier stamps are replaced, untrusted text
  is neutralized, untraceable code is demoted past the ``I4`` cap);
* the artifact row keeps its id, ``run_id``, lane, bucket, project and evidence rows and
  bumps ``version`` with the new ``body_hash`` / title / code share (``--rekind`` also
  re-derives the kind from the contributing candidates, e.g. preference -> memory_map);
* a fresh ``delivery.v1`` envelope (with ``provenance``) is enqueued as a new UPSERT on
  the artifact's current route -- the same delivery key, so a remote sink
  versions the same document in place instead of minting (or tombstoning) a new one.

Nothing existing is mutated or deleted in the outbox, so ``replay --verify``
(``check_outbox`` / ``check_objects``) and ``verify`` (``I4``, ``I6``, ``I7``, ``I10``)
hold; a body that would still carry a residual secret/PII finding is skipped.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any

from aitopsy.board import liveness_store as lstore
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.board.suppressions import SuppressionIndex, artifact_evidence_refs
from aitopsy.config import AitopsyConfig
from aitopsy.domain.artifact import MAX_SYNTHESIZED_CODE_SHARE
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.grounding import artifact_tier, review_artifact
from aitopsy.evidence.projection_history import projection_reader
from aitopsy.paths import AppPaths
from aitopsy.pipeline import delivery
from aitopsy.pipeline import provenance as prov_mod
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.taint import lane_of


def _decision_kinds(conn: sqlite3.Connection) -> dict[str, str]:
    """Rebuild kinds from the creating claims, independent of shared quotations."""
    from aitopsy.pipeline.classification import load_memberships, payload_of
    from aitopsy.pipeline.compile import artifact_id_for

    out: dict[str, str] = {}
    decisions = conn.execute(
        "SELECT d.project_key,d.decision_id,f.payload_json FROM decision_records d "
        "JOIN project_folds f ON f.project_key=d.project_key AND f.new_id=d.decision_id "
        "WHERE f.op_kind IN ('ADD_DECISION','SUPERSEDE') ORDER BY d.project_key,f.seq"
    )
    while batch := decisions.fetchmany(512):
        inputs = [(p, d, payload_of(raw)) for p, d, raw in batch]
        members = load_memberships(conn, inputs)
        for project, did, _ in inputs:
            if own := members[did].own:
                out[artifact_id_for(project, did)] = delivery.artifact_kind(c["kind"] for c in own)
    return out


def _candidates(conn: sqlite3.Connection, run_id: str | None,
                artifact_ids: list[str] | None) -> list[sqlite3.Row]:
    sql = "SELECT * FROM artifacts WHERE status IN ('VERIFIED', 'PUBLISHED')"
    params: list[Any] = []
    if run_id is not None:
        sql += " AND run_id = ?"
        params.append(run_id)
    if artifact_ids:
        sql += f" AND artifact_id IN ({','.join('?' * len(artifact_ids))})"
        params.extend(artifact_ids)
    return conn.execute(sql + " ORDER BY artifact_id", params).fetchall()


def reenvelope(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    *,
    run_id: str | None = None,
    artifact_ids: list[str] | None = None,
    rekind: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-stamp every surviving artifact in scope; see the module docstring."""
    store = ObjectStore(conn, paths.objects_dir)
    sidx = SuppressionIndex.load(conn)
    kinds = _decision_kinds(conn) if rekind else {}
    stats: Counter[str] = Counter()
    holds: Counter[str] = Counter()
    changed_ids: list[str] = []
    path = paths.state_dir / "projection.sqlite"
    with projection_reader(path) as proj:
        for art in _candidates(conn, run_id, artifact_ids):
            aid = str(art["artifact_id"])
            refs = artifact_evidence_refs(conn, aid)
            if (sidx.blocks_target("artifact", aid) or sidx.blocks_evidence(refs)
                    or lstore.is_retracted(conn, art["project_key"], "artifact", aid)):
                stats["suppressed"] += 1
                continue
            outcome = _restamp_one(conn, store, config, paths, art, kinds.get(aid), stats,
                                   dry_run=dry_run, proj=proj, refs=refs, suppressed=sidx,
                                   holds=holds)
            stats[outcome] += 1
            if outcome in ("restamped", "would_restamp"):
                changed_ids.append(aid)
    return {"dry_run": dry_run, "scope": {"run_id": run_id, "artifact_ids": artifact_ids,
                                          "rekind": rekind},
            "stats": dict(sorted(stats.items())), "hold_reasons": dict(sorted(holds.items())),
            "artifacts": changed_ids[:200]}


def _restamp_one(
    conn: sqlite3.Connection, store: ObjectStore, config: AitopsyConfig, paths: AppPaths,
    art: sqlite3.Row, new_kind: str | None, stats: Counter[str], *, dry_run: bool,
    proj: sqlite3.Connection | None, refs: list[str], suppressed: SuppressionIndex,
    holds: Counter[str],
) -> str:
    aid = str(art["artifact_id"])
    if not refs:
        return "no_evidence"
    try:
        old_body = store.get_text(str(art["body_hash"]))
    except Exception:  # an unreadable object is reported, never rewritten blindly
        return "body_unreadable"
    lane = lane_of(art["privacy_lane"])
    san_kw, res_kw = delivery.scrub_kwargs(config, lane)
    try:
        spans = review_artifact(conn, proj, aid, art["title"], old_body, lane,
                                config=config, suppressed=suppressed, restamping=True)
    except PolicyBlockedError as exc:
        holds[str(exc.details.get("rule") or "grounding.unsupported")] += 1
        return "held_grounding"
    date, harness = prov_mod.evidence_context(conn, refs, spans=spans)
    tier = artifact_tier(aid, str(art["title"] or ""), old_body, spans)
    prov = prov_mod.Provenance(tier, art["project_key"], date, harness)
    title = prov_mod.stamp_title(str(art["title"] or aid), prov)
    header = sanitize(prov.header(), **san_kw).text
    _synth, evidence = prov_mod.split_body(old_body)
    body = prov_mod.restamp_body(old_body, title, header, evidence=evidence)
    synth, _ = prov_mod.split_body(body)
    share = prov_mod.synthesized_code_share(["\n".join(synth)], evidence)
    kind = new_kind if new_kind and new_kind != art["kind"] else str(art["kind"])
    if body == old_body and title == art["title"] and kind == art["kind"]:
        return "unchanged"
    if share > MAX_SYNTHESIZED_CODE_SHARE:
        return "synthesized_code_cap"
    if residual_findings(title, **res_kw) or residual_findings(body, **res_kw):
        return "blocked_secret"
    if dry_run:
        return "would_restamp"
    body_hash = store.put_text(body, kind="artifact")
    with immediate(conn):
        if lstore.is_retracted(conn, art["project_key"], "artifact", aid):
            return "suppressed"
        cur = conn.execute(
            "UPDATE artifacts SET title = ?, body_hash = ?, kind = ?, synthesized_code_share = ?, "
            "version = version + 1, updated_at = ? WHERE artifact_id = ? AND body_hash = ? "
            "AND status IN ('VERIFIED', 'PUBLISHED')",
            (title, body_hash, kind, share, utc_now_iso(), aid, art["body_hash"]),
        )
        if cur.rowcount != 1:
            return "changed_concurrently"
        version = int(conn.execute("SELECT version FROM artifacts WHERE artifact_id = ?",
                                   (aid,)).fetchone()[0])
    if kind != art["kind"]:
        stats["rekinded"] += 1
    doc = {"artifact_id": aid, "version": version, "kind": kind,
           "project_key": art["project_key"], "lane": lane.value, "bucket": art["bucket"],
           "title": title, "body": body, "provenance": prov.as_dict()}
    delivery.enqueue_delivery(conn, store, config, paths, doc, lane, stats)
    return "restamped"


__all__ = ["reenvelope"]
