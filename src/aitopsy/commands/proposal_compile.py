"""Lazy proposal compilation for ``aitopsy apply`` (proposals ranked without a stored patch).

The proposal's friction evidence is rebuilt from ``friction_events`` (matched on the
proposal's cited ``SpanRef`` s), hook block examples are resolved from the evidence
projection inside the CLI (never shown to the agent), and the registry compiles the
patch against the *current* target bytes. The resulting ``aitopsy.patchset.v1``
document is stored content-addressed and linked via ``utilization_proposals.patch_hash``;
it records the evidence it was compiled from (``evidence``) so a later suppression
withdraws the cached patch too (:mod:`aitopsy.utilization.proposal_guard`). Skills and
commands default to the workspace their evidence was recorded in, never the home directory.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.actuators.compiler_registry import compile_proposal
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.domain.change import PatchSet
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.utilization.project_scope import ScopeResolver
from aitopsy.utilization.scoring import (
    actuator_for,
    pattern_key,
    proposal_id_for,
    proposal_id_for_event,
    scope_of,
)

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

PATCH_DOC_FORMAT = "aitopsy.patchset.v1"
USER_SCOPED = frozenset({ActuatorId.A1, ActuatorId.A6, ActuatorId.A7, ActuatorId.A10})


def patch_set_to_doc(patch_set: PatchSet, *, root: str | None = None,
                     evidence: list[str] | None = None) -> dict[str, Any]:
    return {
        "format": PATCH_DOC_FORMAT,
        "patch_set_id": patch_set.patch_set_id,
        "proposal_id": patch_set.proposal_id,
        "context_token_delta": patch_set.context_token_delta,
        "root": root,
        "evidence": sorted(set(evidence or ())),
        "patches": [
            {
                "target": p.target,
                "op": p.op.value,
                "base_hash": p.base_hash,
                "new_hash": p.new_hash,
                "unified_diff": p.unified_diff,
            }
            for p in patch_set.patches
        ],
    }


def _parse_span(raw: str | None) -> SpanRef | None:
    try:
        return SpanRef.parse(raw) if raw else None
    except Exception:  # legacy rows may hold unparsable refs
        return None


def evidence_events(conn: sqlite3.Connection, row: sqlite3.Row,
                    resolver: ScopeResolver | None = None) -> list[FrictionEvent]:
    """Friction events behind a proposal (same detector, cited span in its evidence).

    Pass ``resolver`` when resolving many proposals: building one from the board scans every
    conversation's workspace metadata, which per proposal made backlog compaction quadratic.
    """
    refs = [str(r) for r in json.loads(row["evidence_json"] or "[]")]
    if not refs:
        return []
    marks = ", ".join("?" for _ in refs)
    rows = conn.execute(
        f"SELECT * FROM friction_events WHERE detector_id = ? AND span_ref IN ({marks}) "
        "ORDER BY friction_id",
        (row["detector_id"], *refs),
    ).fetchall()
    events = [
        FrictionEvent(
            str(r["friction_id"]), DetectorId(r["detector_id"]), str(r["conv_id"]),
            float(r["severity"]), r["episode_id"], r["task_class"], _parse_span(r["span_ref"]),
            r["ts"], json.loads(r["payload_json"] or "{}"),
        )
        for r in rows
    ]  # fmt: skip
    pid = str(row["proposal_id"])
    resolver = resolver or ScopeResolver.from_board(conn)
    exact = [  # canonical-scope ids (current) or raw-scope ids (proposals ranked earlier)
        e for e in events
        if proposal_id_for_event(e, resolver) == pid
        or proposal_id_for(scope_of(e), e.detector, actuator_for(e), pattern_key(e)) == pid
    ]
    if exact:
        return exact
    act = ActuatorId(row["actuator_id"])
    return [e for e in events if actuator_for(e) is act] or events


def resolve_examples(ctx: CommandContext, events: list[FrictionEvent]) -> list[str]:
    """Verbatim cited needles (e.g. the violating command) for hook block examples."""
    from aitopsy.evidence.projection import open_projection, resolve_span_ref

    path = ctx.paths.state_dir / "projection.sqlite"
    if not path.is_file():
        return []
    out: list[str] = []
    proj = open_projection(path)
    try:
        for event in events:
            if event.span_ref is None:
                continue
            project = event.payload.get("project_key")
            try:
                span = resolve_span_ref(
                    proj, event.span_ref, project_id=str(project) if project else None,
                    lane=PrivacyLane.PRIVATE,
                )  # fmt: skip
            except Exception:  # unresolvable evidence is simply skipped
                continue
            if span.text.strip():
                out.append(span.text.strip()[:400])
    finally:
        proj.close()
    return list(dict.fromkeys(out))[:5]


def default_root(actuator: ActuatorId, arg_root: str | None) -> Path:
    if arg_root:
        return Path(arg_root).expanduser()
    return Path.home() if actuator in USER_SCOPED else Path.cwd()


def compile_and_store(
    ctx: CommandContext, conn: sqlite3.Connection, row: sqlite3.Row, arg_root: str | None
) -> tuple[PatchSet, str, str]:
    """Compile ``row`` now, store its patch document, link ``patch_hash``; return all three."""
    actuator = ActuatorId(row["actuator_id"])
    events = evidence_events(conn, row)
    ev_root = next(
        (str(e.payload["target_root"]) for e in events if e.payload.get("target_root")), None
    )
    root = (
        Path(arg_root).expanduser()
        if arg_root
        else (Path(ev_root).expanduser() if ev_root and Path(ev_root).expanduser().is_dir()
              else default_root(actuator, None))
    )
    spec: dict[str, Any] = {}
    if actuator is ActuatorId.A5 or any(e.payload.get("pattern") for e in events):
        examples = resolve_examples(ctx, events)
        if examples:
            spec["block_examples"] = examples
    target = next((
        str(e.payload[k]) for k in ("mcp_target", "plugin_target")
        for e in events if e.payload.get(k)
    ), None)
    if target:
        spec["target"] = target
    for key in ("disable_mcp_servers", "disable_plugins"):
        vals = list(dict.fromkeys(
            str(s) for e in events for s in (e.payload.get(key) or ()) if isinstance(s, str) and s
        ))
        if vals:
            spec[key] = vals
    del_target = next(
        (str(e.payload["delete_target"]) for e in events if e.payload.get("delete_target")), None
    )
    if del_target:
        spec["delete_target"] = del_target
    compiled = compile_proposal(dict(row), evidence=events, target_root=root, spec=spec)
    store = ObjectStore(conn, overflow_dir=ctx.paths.objects_dir)
    used = [e.span_ref.format() for e in events if e.span_ref is not None]
    used += [str(c["span_ref"]) for e in events for c in e.payload.get("verified_commands") or ()
             if isinstance(c, dict) and c.get("span_ref")]  # checks a skill gate cites
    digest = store.put_json(
        patch_set_to_doc(compiled.patch_set, root=str(root.resolve()), evidence=used),
        kind="patchset",
    )
    with immediate(conn):
        conn.execute(
            "UPDATE utilization_proposals SET patch_hash = ?, updated_at = ? "
            "WHERE proposal_id = ? AND (patch_hash IS NULL OR patch_hash = '')",
            (digest, utc_now_iso(), row["proposal_id"]),
        )
    return compiled.patch_set, str(root.resolve()), digest


__all__ = [
    "PATCH_DOC_FORMAT",
    "compile_and_store",
    "default_root",
    "evidence_events",
    "patch_set_to_doc",
    "resolve_examples",
]
