"""``proposals list|show|compact``, ``apply --proposal <id> [--preview|--commit]``, ``revert``.

Patches are stored content-addressed in the blackboard object store: a proposal's
``patch_hash`` names a JSON *patch document* (see :func:`patch_set_to_doc`). Proposals
ranked without a patch are compiled lazily (per-actuator registry, current target
bytes) on first ``apply`` and the patch hash is stored. ``apply`` is a dry-run preview
unless ``--commit`` is passed, and only the journaled
:mod:`aitopsy.actuators.apply_engine` ever writes to target files. The journal's
``cli_meta.json`` is written *before* any board mutation so a failed board step can
always be reverted.

A proposal resting on suppressed, restricted, concealed or personal evidence
(:mod:`aitopsy.utilization.proposal_guard`) is withdrawn: ``list`` leaves it out, ``show``
and ``apply`` (preview and commit) refuse it before any cached patch is loaded or compiled
(``proposal.withdrawn`` details name the journal to revert when it was applied), and
``revert`` keeps working from its journal alone.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.actuators import apply_engine
from aitopsy.board import interventions
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import ObjectStore
from aitopsy.commands._common import atomic_write_text, board
from aitopsy.commands.proposal_compile import PATCH_DOC_FORMAT, compile_and_store, patch_set_to_doc
from aitopsy.domain.change import ApplyReceipt, FilePatch, PatchOp, PatchSet
from aitopsy.domain.utilization import INTERVENTION_TRANSITIONS, InterventionState
from aitopsy.errors import AitopsyError, UsageError, VerificationError
from aitopsy.utilization.proposal_guard import ProposalGuard

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

JOURNAL_META = "cli_meta.json"


def patch_set_from_doc(doc: dict[str, Any]) -> tuple[PatchSet, str | None]:
    if not isinstance(doc, dict) or doc.get("format") != PATCH_DOC_FORMAT:
        raise UsageError("stored patch is not an aitopsy.patchset.v1 document")
    patches = tuple(
        FilePatch(
            p["target"], PatchOp(p["op"]), p.get("base_hash"), p.get("new_hash"), p["unified_diff"]
        )
        for p in doc["patches"]
    )
    patch_set = PatchSet(
        doc["patch_set_id"], doc["proposal_id"], patches, int(doc.get("context_token_delta", 0))
    )
    return patch_set, doc.get("root")


def journal_root(ctx: CommandContext) -> Path:
    return ctx.paths.state_dir / "journal"


def _proposal(conn: sqlite3.Connection, proposal_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM utilization_proposals WHERE proposal_id = ?", (proposal_id,)
    ).fetchone()
    if row is None:
        raise UsageError(f"unknown proposal {proposal_id}", details={"proposal_id": proposal_id})
    return row


def _summary(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["evidence"] = json.loads(data.pop("evidence_json") or "[]")
    return data


def _load_patch(ctx: CommandContext, conn: sqlite3.Connection, row: sqlite3.Row):
    if not row["patch_hash"]:
        raise UsageError(f"proposal {row['proposal_id']} has no compiled patch to apply")
    store = ObjectStore(conn, overflow_dir=ctx.paths.objects_dir)
    return patch_set_from_doc(store.get_json(row["patch_hash"]))


def _target_root(arg_root: str | None, doc_root: str | None) -> Path:
    chosen = arg_root or doc_root or "~"
    return Path(chosen).expanduser()


def run_proposals(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if args.action == "compact":
        from aitopsy.commands.proposals_compact import run_compact

        return run_compact(args, ctx)
    with board(ctx) as conn:
        guard = ProposalGuard.load(conn, ctx.config, ctx.paths.objects_dir)
        if args.action == "show":
            if not args.proposal_id:
                raise UsageError("usage: aitopsy proposals show <proposal_id>")
            row = _proposal(conn, args.proposal_id)
            if not guard.visible(row):
                raise guard.refusal(row)
            data = _summary(row)
            if row["patch_hash"]:
                patch_set, doc_root = _load_patch(ctx, conn, row)
                data["targets"] = list(patch_set.targets)
                data["diff"] = "".join(p.unified_diff for p in patch_set.patches)
                data["default_root"] = doc_root
            data["preview_hint"] = f"aitopsy apply --proposal {row['proposal_id']} --preview"
            return data
        limit = int(getattr(args, "limit", None) or 20)
        status = getattr(args, "status", None)
        sql = "SELECT * FROM utilization_proposals"
        params: list[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        order = "rank_score DESC, proposal_id" if args.ranked else "created_at, proposal_id"
        rows: list[sqlite3.Row] = []
        for row in conn.execute(f"{sql} ORDER BY {order}", params):
            if guard.visible(row):  # selection never rests on withdrawn evidence
                rows.append(row)
                if len(rows) >= limit:
                    break
        items = [_summary(r) for r in rows]
        for rank, item in enumerate(items, start=1):
            item["rank"] = rank if args.ranked else None
        return {"proposals": items, "count": len(items), "ranked": bool(args.ranked)}


def _set_status(conn: sqlite3.Connection, proposal_id: str, status: str) -> None:
    with immediate(conn):
        conn.execute(
            "UPDATE utilization_proposals SET status = ?, updated_at = ? WHERE proposal_id = ?",
            (status, utc_now_iso(), proposal_id),
        )


def _preview_payload(pv: apply_engine.PreviewResult, proposal_id: str, root: Path) -> dict:
    return {
        "mode": "preview",
        "proposal_id": proposal_id,
        "root": str(root),
        "ok": pv.ok,
        "conflicts": list(pv.conflicts),
        "files": [
            {"target": f.target, "op": f.op.value, "base_ok": f.base_ok, "conflict": f.conflict}
            for f in pv.files
        ],
        "diff": pv.diff,
        "writes": 0,
        "commit_hint": f"aitopsy apply --proposal {proposal_id} --commit",
    }


def _record_applied(conn: sqlite3.Connection, row: sqlite3.Row, intervention_id: str, jid: str):
    interventions.start_intervention(
        conn,
        intervention_id,
        row["proposal_id"],
        opportunity_signature=row["opportunity_predicate"],
        revert_bundle_hash=jid,
    )
    # Freeze the preregistered observational.v1 spec before activation stamps applied_at.
    interventions.freeze_regime(conn, intervention_id)
    interventions.transition(conn, intervention_id, InterventionState.SHADOW_ACTIVE)
    _set_status(conn, row["proposal_id"], "APPLIED")


def run_apply(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if args.preview and args.commit:
        raise UsageError("choose one of --preview or --commit")
    arg_root = getattr(args, "root", None)
    with board(ctx) as conn:
        row = _proposal(conn, args.proposal_id)
        guard = ProposalGuard.load(conn, ctx.config, ctx.paths.objects_dir)
        if not guard.visible(row):
            raise guard.refusal(row)  # before any cached patch is loaded or compiled
        compiled_now = not row["patch_hash"]
        if compiled_now:
            if args.commit and row["status"] not in ("OPEN", "ACCEPTED"):
                raise UsageError(f"proposal {row['proposal_id']} is {row['status']}; cannot apply")
            patch_set, doc_root, _digest = compile_and_store(ctx, conn, row, arg_root)
        else:
            patch_set, doc_root = _load_patch(ctx, conn, row)
        root = _target_root(arg_root, doc_root)
        if not args.commit:
            payload = _preview_payload(
                apply_engine.preview(patch_set, root=root), row["proposal_id"], root
            )
            payload.update({"compiled": compiled_now, "noop": not patch_set.patches})
            return payload
        if row["status"] not in ("OPEN", "ACCEPTED"):
            raise UsageError(f"proposal {row['proposal_id']} is {row['status']}; cannot apply")
        if not patch_set.patches:
            raise UsageError(
                f"proposal {row['proposal_id']} compiles to no changes (already in place)"
            )
        receipt = apply_engine.apply(patch_set, journal_root(ctx), commit=True, root=root)
        assert isinstance(receipt, ApplyReceipt)
        intervention_id = f"iv-{receipt.journal_id}"
        meta = {
            "root": str(root),
            "proposal_id": row["proposal_id"],
            "intervention_id": intervention_id,
        }
        atomic_write_text(  # before any board mutation: `aitopsy revert` always has its meta
            journal_root(ctx) / receipt.journal_id / JOURNAL_META,
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
        )
        try:
            _record_applied(conn, row, intervention_id, receipt.journal_id)
        except (AitopsyError, sqlite3.Error) as exc:
            restored = _undo_files(ctx, receipt.journal_id, root)
            if restored:
                _retire_orphan(conn, intervention_id)
            jid = receipt.journal_id
            state = "restored" if restored else f"still applied: aitopsy revert {jid}"
            raise VerificationError(
                f"board update failed after apply ({exc}); files {state}",
                details={"journal_id": receipt.journal_id, "files_restored": restored},
            ) from exc
    return {
        "mode": "commit",
        "proposal_id": row["proposal_id"],
        "journal_id": receipt.journal_id,
        "applied_at": receipt.applied_at,
        "intervention_id": intervention_id,
        "targets": list(patch_set.targets),
        "root": str(root),
        "compiled": compiled_now,
        "revert_hint": f"aitopsy revert {receipt.journal_id}",
    }


def _retire_orphan(conn: sqlite3.Connection, intervention_id: str) -> None:
    """Best effort: an intervention row created before the failure must not stay active."""
    try:
        row = conn.execute(
            "SELECT state FROM interventions WHERE intervention_id = ?", (intervention_id,)
        ).fetchone()
        if row is not None and row["state"] != InterventionState.RETIRED.value:
            interventions.transition(conn, intervention_id, InterventionState.RETIRED)
    except (AitopsyError, sqlite3.Error):
        pass


def _undo_files(ctx: CommandContext, jid: str, root: Path) -> bool:
    try:
        receipt = apply_engine.revert(jid, journal_root(ctx), root=root)
    except AitopsyError:
        return False
    return not receipt.skipped_user_edited


def run_revert(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    jid = args.journal_id
    if not jid or any(sep in jid for sep in ("/", "\\")) or jid in (".", ".."):
        raise UsageError(f"invalid journal id {jid!r}")
    meta_path = journal_root(ctx) / jid / JOURNAL_META
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    root = _target_root(getattr(args, "root", None), meta.get("root"))
    receipt = apply_engine.revert(
        jid, journal_root(ctx), root=root, force=bool(getattr(args, "force", False))
    )
    proposal_id = meta.get("proposal_id")
    intervention_id = meta.get("intervention_id")
    with board(ctx) as conn:
        if proposal_id and not receipt.skipped_user_edited:
            _set_status(conn, proposal_id, "REVERTED")
        if intervention_id and not receipt.skipped_user_edited:
            current = conn.execute(
                "SELECT state FROM interventions WHERE intervention_id = ?", (intervention_id,)
            ).fetchone()
            if current is not None:
                state = InterventionState(current["state"])
                if InterventionState.RETIRED in INTERVENTION_TRANSITIONS.get(state, frozenset()):
                    interventions.transition(conn, intervention_id, InterventionState.RETIRED)
    return {
        "journal_id": receipt.journal_id,
        "reverted_at": receipt.reverted_at,
        "restored": list(receipt.restored),
        "skipped_user_edited": list(receipt.skipped_user_edited),
        "proposal_id": proposal_id,
        "root": str(root),
    }


__all__ = [
    "PATCH_DOC_FORMAT",
    "journal_root",
    "patch_set_from_doc",
    "patch_set_to_doc",
    "run_apply",
    "run_proposals",
    "run_revert",
]
