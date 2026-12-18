"""Tier-0 + Tier-1 semantic utilization fusion.

Tier-0 detectors read mechanical telemetry; the Tier-1 Map reads meaning. This bridge
turns the Map's persisted outputs into typed :class:`FrictionEvent` s (``payload
['source'] == 'tier1'``) that rank alongside Tier-0 detections:

* actionable ``candidates`` (``rule``, ``preference``, ``hook``, ``config_patch``) become
  proposals for the matching actuator, keyed by a stable hash of the claim so the same
  instruction seen in several sessions corroborates itself;
* procedures (``skill`` / ``workflow`` / ``knowledge_doc`` candidates) only ever become a
  ``D2 -> A4`` skill proposal through an anchor cluster spanning ``>= 3`` distinct episodes
  of one *canonical* project (:mod:`.project_scope`: worktrees and path-hash twins of a
  repository pool together, restricted / throwaway scopes never cluster) -- a single
  episode's ``skill`` or ``workflow`` claim is never a ``D2 -> A4`` / ``D6 -> A9`` proposal;
* ``episode_annotations`` contribute typed corrections (``FALSE_DONE`` -> ``D10`` ...)
  and abandoned episodes (``D14``), cited against the session's own turns.

Eligibility (:mod:`.eligibility`): a candidate only becomes an instruction, a hook, a
config change or skill support when the user *typed* its cited evidence (known from the
board's events) and it is neither personal (identity claim, private biography, the
``personal`` bucket) nor machine boilerplate. Assistant echoes, tool output, reasoning and
``meta`` turns are descriptive output, never instructions. Candidates and annotations whose
evidence is suppressed or restricted are never read (the shared
:class:`~aitopsy.mcp.guard.EvidenceGuard`), and a fork's copied prefix counts as its owner's
episode, never as another occurrence. Read from a board, a record is used only while every
turn it cites (a candidate's span, an annotation's range) is one its reconstructed session
still holds (:func:`~aitopsy.utilization.board_sessions.load_board_sessions`): a withdrawn
turn, an echo of withdrawn words or a turn whose projected text the board no longer records
supplies no intent, correction, outcome or claim.

Inputs are either a blackboard connection or plain record dicts (``record`` =
``candidate`` | ``annotation``; inferred from keys when absent). Output is
deterministic: de-duplicated by ``friction_id`` and ordered by detector id.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, SpanRef
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.utilization.board_sessions import annotations_by_conv, load_board_sessions
from aitopsy.utilization.detector_kit import (
    FrictionKind,
    canonical_anchors,
    clean_skill_slug,
    cluster_by_anchors,
    observed_checks,
    workflow_window,
)
from aitopsy.utilization.eligibility import ineligible_reason
from aitopsy.utilization.features import Session, cite
from aitopsy.utilization.project_scope import DROPPED_SCOPES, canonical_scope
from aitopsy.utilization.rule_sources import (
    load_workspace_rule_predicates,
    normalize_intent,
    predicates_from_text,
    rule_id_for,
)

D, A, K = DetectorId, ActuatorId, FrictionKind

# candidate kind -> (detector, friction kind, actuator, escalation rung)
CANDIDATE_MAP: dict[str, tuple[DetectorId, FrictionKind, ActuatorId, str]] = {
    # A standing instruction the user had to state in-chat was missing from context
    # (D4 spec gap -> A2 rule). Only a typed RULE_VIOLATION correction means it was
    # covered *and* violated (D12); store-diff owns that escalation for known rules.
    "rule": (D.D4, K.SPEC_GAP, A.A2, "prose_rule"),
    "preference": (D.D4, K.SPEC_GAP, A.A2, "prose_rule"),
    "hook": (D.D12, K.UNSAFE_OR_BYPASS_IMPULSE, A.A5, "hook"),
    "skill": (D.D2, K.REPEATED_WORKFLOW_MANUAL, A.A4, "checklist_skill"),
    "workflow": (D.D6, K.SPEC_GAP, A.A9, "workflow_gate"),
    "config_patch": (D.D1, K.APPROVAL_FRICTION, A.A1, "config"),
}
ACTIONABLE_KINDS = tuple(CANDIDATE_MAP)

# correction type -> (detector, friction kind)
CORRECTION_MAP: dict[str, tuple[DetectorId, FrictionKind]] = {
    "FALSE_DONE": (D.D10, K.VERIFICATION_MISSING),
    "WRONG_ENV_ASSUMPTION": (D.D4, K.ENVIRONMENT_GUESSING),
    "MISREAD_INTENT": (D.D4, K.SPEC_GAP),
    "SCOPE_CREEP": (D.D6, K.SCOPE_DRIFT),
    "STYLE_VIOLATION": (D.D14, K.OUTPUT_FORMAT_MISMATCH),
    "RULE_VIOLATION": (D.D12, K.RULE_VIOLATION),
    "TOOL_MISUSE": (D.D11, K.TOOL_THRASHING),
    "HALLUCINATED_API": (D.D9, K.MODEL_TIER_MISMATCH),
}
_DETECTOR_ORDER = {d: i for i, d in enumerate(DetectorId)}
_PROC_KINDS = frozenset({"skill", "workflow", "knowledge_doc"})
_PROC_PRIORITY = {"skill": 0, "workflow": 1, "knowledge_doc": 2}
CLUSTER_ONLY_KINDS = frozenset({"skill", "workflow"})  # never 1-episode proposals
MIN_CLUSTER_EPISODES = 3


def _fid(*parts: object) -> str:
    raw = "\x1f".join(str(p) for p in parts)
    return "fx-" + hashlib.sha256(f"tier1|{raw}".encode()).hexdigest()[:16]


def _span(value: Any) -> SpanRef | None:
    if isinstance(value, SpanRef):
        return value
    try:
        return SpanRef.parse(str(value)) if value else None
    except Exception:  # malformed refs are dropped, never fatal
        return None


class _SessionIndex:
    def __init__(self, sessions: Sequence[Session]) -> None:
        self.by_conv = {s.conv_id: s for s in sessions}
        self._turns: dict[str, frozenset[int]] = {}

    def session(self, conv_id: str) -> Session | None:
        return self.by_conv.get(conv_id)

    def holds(self, conv_id: str, start: int, end: int) -> bool:
        """The session of ``conv_id`` kept every turn of ``[start, end]``."""
        s = self.by_conv.get(conv_id)
        if s is None or end < start:
            return False
        kept = self._turns.get(conv_id)
        if kept is None:
            kept = self._turns[conv_id] = frozenset(e.turn_index for e in s.events)
        return end - start < len(kept) and all(t in kept for t in range(start, end + 1))

    def episode_id(self, conv_id: str, turn: int) -> str | None:
        s = self.by_conv.get(conv_id)
        if s is None:
            return None
        hit = next((e for e in s.episodes if e.turn_start <= turn <= e.turn_end), None)
        return None if hit is None else hit.episode_id

    def root(self, conv_id: str, turn: int) -> tuple[str, int]:
        """Independent owner of ``conv_id``/``turn`` (a fork's copied prefix collapses)."""
        s = self.by_conv.get(conv_id)
        return s.support_root(turn) if s is not None else (conv_id, turn)

    def human_turn(self, conv_id: str, start: int, end: int) -> CanonicalEvent | None:
        s = self.by_conv.get(conv_id)
        if s is None:
            return None
        inside = [e for e in s.events if start <= e.turn_index <= end]
        typed = [e for e in inside if e.author is AuthorKind.HUMAN_TYPED]
        humans = typed or [e for e in inside if e.author.is_human]
        if humans:
            return humans[-1]  # the turn that closes the episode carries the correction
        return inside[0] if inside else None


def _ineligible(rec: Mapping[str, Any], claim: str) -> str | None:
    """Why this candidate may not become an instruction or skill support (``None``: may)."""
    authors = rec.get("evidence_authors")
    return ineligible_reason(
        f"{claim} {rec.get('quote') or ''}", bucket=rec.get("bucket"),
        authors=authors if isinstance(authors, list | tuple) else None,
        kinds=rec.get("evidence_kinds") if isinstance(rec.get("evidence_kinds"),
                                                      list | tuple) else None,
        flags=rec.get("evidence_flags") if isinstance(rec.get("evidence_flags"),
                                                      list | tuple) else None,
    )


def _kind_of(record: Mapping[str, Any]) -> str:
    explicit = record.get("record")
    if explicit in ("candidate", "annotation"):
        return str(explicit)
    return "candidate" if "claim" in record else "annotation"


def _held(rec: Mapping[str, Any], index: _SessionIndex) -> bool:
    """Every turn a board record cites is still held by its reconstructed session."""
    if _kind_of(rec) == "candidate":
        span = _span(rec.get("span_ref"))
        return span is not None and index.holds(span.conv_id, span.turn_start, span.turn_end)
    try:
        start, end = int(rec.get("turn_start") or 0), int(rec.get("turn_end") or 0)
    except (TypeError, ValueError):
        return False
    return index.holds(str(rec.get("conv_id") or ""), start, end)


def candidate_event(
    rec: Mapping[str, Any], index: _SessionIndex, *, run_id: str | None = None
) -> FrictionEvent | None:
    kind = str(rec.get("kind") or "")
    if kind not in CANDIDATE_MAP or kind in CLUSTER_ONLY_KINDS:
        return None
    claim = " ".join(str(rec.get("claim") or "").split())
    if not claim or _ineligible(rec, claim) is not None:
        return None  # personal, boilerplate or not typed by the user: never an instruction
    detector, fkind, actuator, rung = CANDIDATE_MAP[kind]
    correction = rec.get("correction")
    ctype = str(correction or "").upper()
    if kind in ("rule", "preference") and ctype == "RULE_VIOLATION":
        detector, fkind = D.D12, K.RULE_VIOLATION
    elif kind in ("rule", "preference") and ctype == "WRONG_ENV_ASSUMPTION":
        fkind = K.ENVIRONMENT_GUESSING
    span = _span(rec.get("span_ref"))
    conv_id = str(rec.get("conv_id") or (span.conv_id if span else ""))
    if not conv_id:
        return None
    session = index.session(conv_id)
    project = rec.get("project_key") or (session.project_key if session else None)
    turn = span.turn_start if span else -1
    payload: dict[str, object] = {
        "source": "tier1",
        "record": "candidate",
        "kind": fkind.value,
        "candidate_kind": kind,
        "actuator": actuator.value,
        "escalation": rung,
        "rule_id": rule_id_for(claim, prefix="t1"),
        "claim": claim[:300],
        "intent": normalize_intent(claim)[:200],
    }
    for name in ("candidate_id", "quote", "bucket"):
        if rec.get(name):
            payload[name] = str(rec[name])[:300]
    if correction:
        payload["correction"] = str(correction)
    if project:
        payload["project_key"] = str(project)
    if span is not None:
        payload["span_ref"] = span.format()
    return FrictionEvent(
        friction_id=_fid("cand", rec.get("candidate_id") or claim, span.format() if span else ""),
        detector=detector,
        conv_id=conv_id,
        severity=0.8 if correction else 0.6,
        episode_id=index.episode_id(conv_id, turn) if span else None,
        task_class=rec.get("task_class") or (session.task_class if session else None),
        span_ref=span,
        ts=rec.get("ts"),
        payload=payload,
    )


def _corrections(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = [raw]
    items: list[dict[str, Any]] = []
    for item in raw or ():
        if isinstance(item, str):
            items.append({"type": item})
        elif isinstance(item, Mapping):
            ctype = item.get("type") or item.get("kind") or item.get("correction")
            if ctype:
                items.append({**item, "type": ctype})
    return items


def annotation_events(
    rec: Mapping[str, Any], index: _SessionIndex, *, run_id: str | None = None
) -> list[FrictionEvent]:
    conv_id = str(rec.get("conv_id") or "")
    if not conv_id:
        return []
    start, end = int(rec.get("turn_start") or 0), int(rec.get("turn_end") or 0)
    task_class = rec.get("task_class")
    session = index.session(conv_id)
    project = session.project_key if session else rec.get("project_key")
    anchor = index.human_turn(conv_id, start, end)
    default_span = cite(anchor) if anchor is not None else None
    found: list[tuple[str, DetectorId, FrictionKind, SpanRef | None]] = []
    for item in _corrections(rec.get("corrections_json", rec.get("corrections"))):
        ctype = str(item["type"]).upper()
        if ctype in CORRECTION_MAP:
            det, fkind = CORRECTION_MAP[ctype]
            found.append((ctype, det, fkind, _span(item.get("span_ref")) or default_span))
    if str(rec.get("outcome")) == "abandoned":
        found.append(("ABANDONED", D.D14, K.PREMATURE_STOP, default_span))
    out = []
    for n, (ctype, det, fkind, span) in enumerate(found):
        payload: dict[str, object] = {
            "source": "tier1",
            "record": "annotation",
            "kind": fkind.value,
            "correction": ctype,
            "cluster": f"{ctype.lower()}:{task_class or 'any'}",
            "intent": " ".join(str(rec.get("intent") or "").split())[:200],
        }
        if project:
            payload["project_key"] = str(project)
        if span is not None:
            payload["span_ref"] = span.format()
        out.append(
            FrictionEvent(
                friction_id=_fid("ann", run_id or rec.get("run_id"), conv_id,
                                 rec.get("segment_idx"), start, ctype, n),
                detector=det,
                conv_id=conv_id,
                severity=0.7 if ctype != "ABANDONED" else 0.5,
                episode_id=index.episode_id(conv_id, start),
                task_class=task_class or (session.task_class if session else None),
                span_ref=span,
                payload=payload,
            )
        )  # fmt: skip
    return out


def _declared_anchors(rec: Mapping[str, Any]) -> list[str]:
    raw = rec.get("anchors")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = []
    elif raw is None and isinstance(rec.get("anchors_json"), str):
        try:
            raw = json.loads(rec["anchors_json"])
        except ValueError:
            raw = []
    return [str(a) for a in (raw or ()) if isinstance(a, str)]


def _procedural_clusters(
    records: Sequence[Mapping[str, Any]], index: _SessionIndex, scope_resolver: Any = None,
) -> tuple[list[FrictionEvent], set[int]]:
    """Cluster repeated procedures across ``skill``/``workflow``/``knowledge_doc`` candidates."""
    entries: dict[str, tuple[Any, ...]] = {}
    by_proj: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
    for idx, rec in enumerate(records):
        if _kind_of(rec) != "candidate":
            continue
        kind = str(rec.get("kind") or "")
        claim = " ".join(str(rec.get("claim") or "").split())
        if kind not in _PROC_KINDS or not claim or _ineligible(rec, claim) is not None:
            continue  # an agent echo or a personal statement is never procedure support
        span = _span(rec.get("span_ref"))
        conv_id = str(rec.get("conv_id") or (span.conv_id if span else ""))
        if not conv_id:
            continue
        session = index.session(conv_id)
        project = str(rec.get("project_key") or (session.project_key if session else "") or "")
        canon = scope_resolver(project) if scope_resolver else canonical_scope(project)
        if canon in DROPPED_SCOPES:
            continue
        turn = span.turn_start if span else -1
        root_conv, root_turn = index.root(conv_id, turn) if span else (conv_id, turn)
        ep_id = rec.get("episode_id") or (index.episode_id(conv_id, turn) if span else None)
        if root_conv != conv_id:  # a fork's copied prefix is its owner's episode
            ep_id = index.episode_id(root_conv, root_turn) or f"{root_conv}:{root_turn}"
        ep_key = str(ep_id or f"{conv_id}:{span.format() if span else idx}")
        anchors = canonical_anchors(f"{claim} {rec.get('quote') or ''}", _declared_anchors(rec))
        if len(anchors) >= 2:
            key = f"{_PROC_PRIORITY.get(kind, 9)}:{idx:06d}"
            entries[key] = (
                idx, rec, project, conv_id, span, str(ep_id) if ep_id else None, ep_key, anchors)
            by_proj[canon or ""][key] = anchors

    events, used_indices = [], set()
    for project, pool in sorted(by_proj.items()):
        for shared, picked in cluster_by_anchors(
            pool, group_of=lambda k: entries[k][6], min_members=MIN_CLUSTER_EPISODES,
            min_anchors=2,
        ):
            members = [entries[k] for k in picked if entries[k][0] not in used_indices]
            if len({m[6] for m in members}) < MIN_CLUSTER_EPISODES:
                continue
            digest = hashlib.sha256(
                f"{project}|{'|'.join(sorted(shared))}".encode()
            ).hexdigest()[:10]
            rule_id = f"proc-{digest}"
            cslug = clean_skill_slug(sorted(shared))
            for idx, rec, member_project, conv_id, span, ep_id, ep_key, _anchors in members:
                used_indices.add(idx)
                claim = " ".join(str(rec["claim"]).split())
                session = index.session(conv_id)
                tclass = rec.get("task_class") or (session.task_class if session else None)
                payload: dict[str, object] = {
                    "source": "tier1", "record": "candidate",
                    "kind": K.REPEATED_WORKFLOW_MANUAL.value,
                    "candidate_kind": str(rec.get("kind") or "skill"),
                    "actuator": A.A4.value, "escalation": "checklist_skill",
                    "rule_id": rule_id, "claim": claim[:300],
                    "intent": normalize_intent(claim)[:200], "anchors": sorted(shared),
                    # Only this member's own claim: no text of another conversation is
                    # copied into its evidence (a later suppression must not linger here).
                    "steps": [claim[:200]], "skill_name": cslug,
                    "support_episode": ep_key,
                }
                if span is not None and session is not None:
                    root = index.root(conv_id, span.turn_start)[0]
                    if root != conv_id:
                        payload["support_conv"] = root
                    start, end = workflow_window(session, span.turn_start)
                    checks = observed_checks(session, start=start, end=end)
                    if checks:
                        payload["verified_commands"] = checks
                    if session.workspace:
                        payload["target_root"] = session.workspace
                for name in ("candidate_id", "quote", "bucket"):
                    if rec.get(name):
                        payload[name] = str(rec[name])[:300]
                if member_project:
                    payload["project_key"] = member_project
                if span is not None:
                    payload["span_ref"] = span.format()
                events.append(
                    FrictionEvent(
                        friction_id=_fid(
                            "proc", rule_id, rec.get("candidate_id") or claim,
                            span.format() if span else idx,
                        ),
                        detector=D.D2, conv_id=conv_id, severity=0.75, episode_id=ep_id,
                        task_class=tclass, span_ref=span, ts=rec.get("ts"), payload=payload,
                    )
                )
    return events, used_indices


def _evidence(conn: sqlite3.Connection, ref: SpanRef | None, meta: str = "meta_json"
              ) -> dict[str, list[Any]]:
    """Author kinds, message kinds and typed flags of the cited turns (board events)."""
    if ref is None:
        return {"evidence_authors": []}
    rows = conn.execute(
        f"SELECT author_kind, message_kind, {meta} FROM events WHERE conv_id = ? "
        "AND turn_index BETWEEN ? AND ? ORDER BY turn_index",
        (ref.conv_id, ref.turn_start, ref.turn_end),
    ).fetchall()
    if len(rows) != ref.turn_end - ref.turn_start + 1:
        return {"evidence_authors": []}  # a missing turn is unknown evidence
    flags = []
    for row in rows:
        try:
            data = json.loads(row[2] or "{}")
        except ValueError:
            data = {"unparseable": True}
        flags.append(data if isinstance(data, dict) else {"unparseable": True})
    return {"evidence_authors": [str(r[0]) for r in rows],
            "evidence_kinds": [str(r[1]) for r in rows], "evidence_flags": flags}


def tier1_records(conn: sqlite3.Connection, *, run_id: str | None = None,
                  config: Any = None) -> list[dict]:
    """Actionable candidates (+ ``knowledge_doc``) + annotations from the board.

    Withdrawn evidence is never read: a candidate whose span (or an annotation whose turn
    range) is suppressed, or whose conversation is restricted, is skipped. Each candidate
    carries its cited turns' authorship, kinds and typed flags for the eligibility gate.
    """
    from aitopsy.mcp.guard import EvidenceGuard

    guard = EvidenceGuard.load(conn, config, "")
    kinds = (*ACTIONABLE_KINDS, "knowledge_doc")
    marks = ", ".join("?" for _ in kinds)
    sql = f"SELECT * FROM candidates WHERE kind IN ({marks})"
    params: tuple[Any, ...] = kinds
    if run_id is not None:
        sql += " AND run_id = ?"
        params = (*params, run_id)
    records: list[dict] = []
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(events)")}
    meta = "meta_json" if "meta_json" in cols else "'{}'"
    for r in conn.execute(sql + " ORDER BY candidate_id", params).fetchall():
        span = _span(r["span_ref"])
        if span is None or guard.ref_blocked(conn, span.format()):
            continue
        records.append({**dict(r), "record": "candidate", **_evidence(conn, span, meta)})
    for conv_id, notes in annotations_by_conv(conn, run_id).items():
        if guard.conversation_blocked(conn, conv_id):
            continue
        records.extend(
            {**n, "record": "annotation"} for n in notes
            if not guard.turns_blocked(conv_id, int(n.get("turn_start") or 0),
                                       int(n.get("turn_end") or 0))
        )
    return records


def fuse_tier1_events(
    conn_or_records: sqlite3.Connection | Iterable[Mapping[str, Any]],
    sessions: Sequence[Session] = (),
    *,
    tier0: Iterable[FrictionEvent] = (),
    run_id: str | None = None,
    scope_resolver: Any = None,
    config: Any = None,
) -> list[FrictionEvent]:
    """Tier-0 events plus Tier-1 semantic friction, de-duplicated and detector-ordered.

    Records read from a board must cite only turns that ``sessions`` (as
    :func:`~aitopsy.utilization.board_sessions.load_board_sessions` rebuilt them) still hold.
    """
    index = _SessionIndex(sessions)
    if isinstance(conn_or_records, sqlite3.Connection):
        records: list[Mapping[str, Any]] = [
            r for r in tier1_records(conn_or_records, run_id=run_id, config=config)
            if _held(r, index)]
        if scope_resolver is None:
            from aitopsy.utilization.project_scope import ScopeResolver

            scope_resolver = ScopeResolver.from_board(conn_or_records)
    else:
        records = list(conn_or_records)
    proc_events, clustered = _procedural_clusters(records, index, scope_resolver)
    tier1: list[FrictionEvent] = list(proc_events)
    for idx, rec in enumerate(records):
        if idx in clustered:
            continue
        if _kind_of(rec) == "candidate":
            event = candidate_event(rec, index, run_id=run_id)
            if event is not None:
                tier1.append(event)
        else:
            tier1.extend(annotation_events(rec, index, run_id=run_id))
    seen, fused = set(), []
    for event in (*tier0, *sorted(tier1, key=lambda e: e.friction_id)):
        if event.friction_id not in seen:
            seen.add(event.friction_id)
            fused.append(event)
    fused.sort(key=lambda e: _DETECTOR_ORDER[e.detector])  # stable: emission order kept
    return fused


__all__ = [
    "ACTIONABLE_KINDS", "CANDIDATE_MAP", "CORRECTION_MAP", "annotation_events",
    "candidate_event", "fuse_tier1_events", "load_board_sessions",
    "load_workspace_rule_predicates", "predicates_from_text", "tier1_records",
]
