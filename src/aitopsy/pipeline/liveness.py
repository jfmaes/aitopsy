"""Git-HEAD codebase liveness of active decisions and compiled artifacts.

``check_liveness`` binds a workspace to its project compartment
(:func:`~aitopsy.evidence.provenance.project_key_for_path`), resolves the trusted
Git HEAD once (:mod:`aitopsy.pipeline.git_anchors`) and classifies every in-scope
subject by its deduplicated, *relevant* anchors:

* ``LIVE``          -- at least one anchor and every relevant anchor is live;
* ``STALE_DRIFT``   -- at least one anchor and every relevant anchor is missing;
* ``PARTIAL_DRIFT`` -- any mix of live/missing/unknown (including missing+unknown);
* ``UNBOUND``       -- no relevant anchor, or every relevant anchor is unknown.

Anchors come from the subject's own provenance: declared ``candidates.anchors_json``
of every contributing Fold input (by candidate id and by ``SpanRef``), the verified
``artifact_evidence`` pullbacks of artifacts plus their owning decision; only when no
anchor was declared are repo-shaped literals extracted from the approved statement
and the verified pullback text. A ``SpanRef`` string is never treated as a path.

Each result is upserted into ``liveness_checks`` keyed by a canonical
``subject_hash`` and the exact HEAD OID. With ``retract_stale`` every fresh
``STALE_DRIFT`` subject is retracted atomically by
:func:`~aitopsy.pipeline.liveness_retract.retract_checked`, which re-verifies HEAD,
the subject hash, the active status and the status under the publication lock.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board import liveness_store as store
from aitopsy.board.connection import immediate
from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import AppPaths
from aitopsy.pipeline import git_anchors

_SPANREF_RE = re.compile(r"^[^\s:]+:\d+-\d+#\d+-\d+@[0-9a-f]{8}$")
_SPANREF_ANY = re.compile(r"[^\s:`'\"]+:\d+-\d+#\d+-\d+@[0-9a-f]{8}")
STATUS_ORDER = ("LIVE", "PARTIAL_DRIFT", "STALE_DRIFT", "UNBOUND")


@dataclass(slots=True)
class Subject:
    kind: str
    target_id: str
    project: str
    digest: str
    refs: list[str]
    anchors: list[str]
    fallback_lane: str = PrivacyLane.PRIVATE.value
    identities: list[str] = field(default_factory=list)


def _is_spanref(token: str) -> bool:
    return bool(_SPANREF_RE.match(token.strip().strip("`'\"")))


def _clean(tokens: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for tok in tokens:
        if not isinstance(tok, str):
            continue
        text = tok.strip().strip("`'\"").strip()
        if text and not _is_spanref(text) and text not in out:
            out.append(text)
    return out


def _literals(texts: Iterable[str]) -> list[str]:
    found: list[str] = []
    for text in texts:
        found.extend(git_anchors.repo_literals(_SPANREF_ANY.sub(" ", text or "")))
    return _clean(found)


def _declared(conn: sqlite3.Connection, refs: list[str], cids: list[str]) -> list[str]:
    tokens: list[Any] = []
    for col, values in (("candidate_id", sorted(set(cids))), ("span_ref", sorted(set(refs)))):
        for start in range(0, len(values), 500):
            chunk = values[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for (raw,) in conn.execute(
                f"SELECT anchors_json FROM candidates WHERE {col} IN ({marks})", chunk
            ):
                try:
                    data = json.loads(raw or "[]")
                except ValueError:
                    continue
                if isinstance(data, list):
                    tokens.extend(data)
    return _clean(tokens)


def _pullback_texts(proj: sqlite3.Connection | None, refs: list[str], project: str) -> list[str]:
    if proj is None:
        return []
    from aitopsy.evidence.projection import resolve_span_ref

    texts: list[str] = []
    for ref in refs:
        try:
            texts.append(resolve_span_ref(proj, ref, project_id=project,
                                          lane=PrivacyLane.PRIVATE).text)
        except (AitopsyError, sqlite3.Error, ValueError):
            continue
    return texts


def _fold_cids(conn: sqlite3.Connection, project: str, did: str) -> list[str]:
    cids: list[str] = []
    for (raw,) in conn.execute(
        "SELECT payload_json FROM project_folds WHERE project_key = ? AND ("
        "(new_id = ? AND op_kind IN ('ADD_DECISION', 'SUPERSEDE')) OR "
        "(target_id = ? AND op_kind = 'NOOP'))", (project, did, did),
    ):
        try:
            cids.extend(str(c) for c in json.loads(raw or "{}").get("candidate_ids") or [])
        except (ValueError, AttributeError):
            continue
    return cids


def decision_subject(conn: sqlite3.Connection, proj: sqlite3.Connection | None,
                     project: str, did: str) -> Subject | None:
    row = conn.execute(
        "SELECT statement, span_refs_json FROM decision_records WHERE decision_id = ? "
        "AND project_key = ?", (did, project),
    ).fetchone()
    if row is None:
        return None
    refs = sorted({str(r) for r in json.loads(row[1] or "[]") if r})
    anchors = _declared(conn, refs, _fold_cids(conn, project, did))
    if not anchors:
        anchors = _literals([str(row[0]), *_pullback_texts(proj, refs, project)])
    digest = hashlib.sha256(str(row[0]).encode("utf-8")).hexdigest()
    return Subject("decision", did, project, digest, refs, anchors)


def _owner(conn: sqlite3.Connection, project: str, aid: str) -> str | None:
    from aitopsy.pipeline.compile import artifact_id_for

    for (did,) in conn.execute(
        "SELECT decision_id FROM decision_records WHERE project_key = ?", (project,)
    ):
        if artifact_id_for(project, str(did)) == aid:
            return str(did)
    return None


def artifact_subject(conn: sqlite3.Connection, proj: sqlite3.Connection | None,
                     project: str, aid: str) -> Subject | None:
    row = conn.execute(
        "SELECT version, body_hash, privacy_lane FROM artifacts WHERE artifact_id = ? "
        "AND project_key = ?", (aid, project),
    ).fetchone()
    if row is None:
        return None
    refs = sorted({str(r[0]) for r in conn.execute(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1",
        (aid,))})
    owner = _owner(conn, project, aid)
    owner_sub = decision_subject(conn, proj, project, owner) if owner else None
    anchors = _declared(conn, refs, [])
    if owner_sub is not None:
        cids = _fold_cids(conn, project, owner_sub.target_id)
        anchors = _clean([*anchors, *_declared(conn, owner_sub.refs, cids)])
    if not anchors:
        texts = _pullback_texts(proj, refs, project)
        if owner_sub is not None:
            texts.insert(0, str(conn.execute(
                "SELECT statement FROM decision_records WHERE decision_id = ?",
                (owner_sub.target_id,)).fetchone()[0]))
        anchors = _literals(texts)
    digest = f"{int(row[0])}:{row[1]}"
    return Subject("artifact", aid, project, digest, refs, anchors,
                   fallback_lane=str(row[2] or PrivacyLane.PRIVATE.value))


def subject_hash(sub: Subject) -> str:
    identities = sorted({i for i in (git_anchors.anchor_identity(a) for a in sub.anchors) if i})
    sub.identities = identities
    material = json.dumps(
        [sub.project, sub.kind, sub.target_id, sub.digest, sorted(sub.refs), identities,
         git_anchors.CHECKER_VERSION],
        separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_subject(conn: sqlite3.Connection, proj: sqlite3.Connection | None, project: str,
                 kind: str, target_id: str) -> Subject | None:
    if kind == "decision":
        return decision_subject(conn, proj, project, target_id)
    if kind == "artifact":
        return artifact_subject(conn, proj, project, target_id)
    return None


def classify(statuses: Iterable[str]) -> tuple[str, int, int, int]:
    rel = [s for s in statuses if s != "irrelevant"]
    live, missing = rel.count("live"), rel.count("missing")
    unknown = len(rel) - live - missing
    if not rel or unknown == len(rel):
        status = "UNBOUND"
    elif live == len(rel):
        status = "LIVE"
    elif missing == len(rel):
        status = "STALE_DRIFT"
    else:
        status = "PARTIAL_DRIFT"
    return status, live, missing, unknown


def evaluate_subject(head: git_anchors.GitHead, sub: Subject) -> tuple[str, int, int, int]:
    seen: dict[str, str] = {}
    for token in sub.anchors:
        ident = git_anchors.anchor_identity(token)
        if ident is None or ident in seen:
            continue
        seen[ident] = git_anchors.check_anchor(head, token)
    return classify(seen.values())


def _targets(conn: sqlite3.Connection, project: str, run_id: str | None
             ) -> list[tuple[str, str]]:
    from aitopsy.pipeline.compile import artifact_id_for

    active = store.active_decision_ids(conn, project)
    run_decs: set[str] | None = None
    if run_id is not None:
        run_decs = set()
        for new_id, target_id, op in conn.execute(
            "SELECT new_id, target_id, op_kind FROM project_folds WHERE run_id = ? "
            "AND project_key = ?", (run_id, project),
        ):
            if op in ("ADD_DECISION", "SUPERSEDE") and new_id:
                run_decs.add(str(new_id))
            elif op == "NOOP" and target_id:
                run_decs.add(str(target_id))
        active &= run_decs
    out = [("decision", d) for d in sorted(active)]
    owned = {artifact_id_for(project, d) for d in (run_decs if run_decs is not None else ())}
    for aid, art_run in conn.execute(
        "SELECT artifact_id, run_id FROM artifacts WHERE project_key = ? "
        "AND status IN ('VERIFIED', 'PUBLISHED') ORDER BY artifact_id", (project,),
    ):
        if run_id is None or art_run == run_id or aid in owned:
            out.append(("artifact", str(aid)))
    return sorted(out)


def _open_projection(paths: AppPaths) -> sqlite3.Connection | None:
    from aitopsy.pipeline.ingest import open_run_projection, projection_path

    if not projection_path(paths).exists():
        return None
    try:
        return open_run_projection(paths)
    except (AitopsyError, sqlite3.Error, OSError):
        return None


def _lane(conn: sqlite3.Connection, proj: sqlite3.Connection | None, config: AitopsyConfig,
          sub: Subject) -> str:
    from aitopsy.evidence.subject_scope import subject_label

    label = subject_label(conn, proj, config, sub.kind, sub.target_id)
    return label.lane.value if label is not None else sub.fallback_lane


def _empty(project: str, run_id: str | None, head: str | None, **extra: Any) -> dict[str, Any]:
    return {"project_key": project, "git_head": head, "run_id": run_id,
            "counts": {s: 0 for s in STATUS_ORDER}, "items": [], "retracted": 0,
            "retractions_enqueued": 0, **extra}


def check_liveness(
    conn: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    *,
    workspace: Path,
    run_id: str | None = None,
    retract_stale: bool = False,
) -> dict[str, Any]:
    """Classify (and optionally retract) this workspace project's subjects at Git HEAD."""
    ws = Path(workspace).expanduser().absolute()
    project = project_key_for_path(str(ws))
    if project is None:
        raise UsageError("workspace does not name a project", details={"workspace": str(ws)})
    if run_id is not None and conn.execute(
        "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone() is None:
        raise UsageError(f"unknown run {run_id}", details={"run_id": run_id})
    if not store.has_liveness(conn):
        return _empty(project, run_id, None, diagnostic="liveness_schema_missing")
    head = git_anchors.open_head(ws)
    if not head.available or not head.oid:
        return _empty(project, run_id, None, diagnostic=head.error or "head_unavailable")
    proj = _open_projection(paths)
    items: list[dict[str, Any]] = []
    checks: list[tuple[int, int]] = []
    try:
        evaluated = []
        for kind, target in _targets(conn, project, run_id):
            sub = load_subject(conn, proj, project, kind, target)
            if sub is None:
                continue
            shash = subject_hash(sub)
            evaluated.append((sub, shash, evaluate_subject(head, sub),
                              _lane(conn, proj, config, sub)))
        with immediate(conn):
            for sub, shash, (status, live, missing, unknown), lane in evaluated:
                cid = store.record_check(
                    conn, project_key=project, target_kind=sub.kind, target_id=sub.target_id,
                    subject_hash=shash, git_head=head.oid, privacy_lane=lane, status=status,
                    live_n=live, missing_n=missing, unknown_n=unknown,
                )
                if status == "STALE_DRIFT":  # decisions first: owned artifacts follow them
                    checks.append((0 if sub.kind == "decision" else 1, cid))
                items.append({"kind": sub.kind, "id": sub.target_id, "status": status,
                              "live": live, "missing": missing, "unknown": unknown})
    finally:
        if proj is not None:
            proj.close()
    retracted = queued = 0
    if retract_stale:
        from aitopsy.pipeline.liveness_retract import retract_checked

        for _order, cid in sorted(checks):
            n_subj, n_queued = retract_checked(conn, cid, workspace=ws, paths=paths)
            retracted += n_subj
            queued += n_queued
    items.sort(key=lambda i: (i["kind"], i["id"]))
    counts = {s: sum(1 for i in items if i["status"] == s) for s in STATUS_ORDER}
    return {"project_key": project, "git_head": head.oid, "run_id": run_id, "counts": counts,
            "items": items, "retracted": retracted, "retractions_enqueued": queued}


__all__ = [
    "STATUS_ORDER",
    "Subject",
    "artifact_subject",
    "check_liveness",
    "classify",
    "decision_subject",
    "evaluate_subject",
    "load_subject",
    "subject_hash",
]
