"""``aitopsy show <span_ref|canonical:...>`` and ``aitopsy report --tier0|--full``.

``show`` resolves through ``resolve_span_single_compartment``: the span's unique
project compartment is inferred when ``--project`` is omitted (zero or several
compartments are refused), and an explicit ``--project``/``--lane`` that conflicts
with the span's provenance raises ``PolicyBlockedError`` (exit 6). Evidence that an
operator suppressed (any overlapping turn range or the whole conversation), or that the
current restricted matcher names, is refused the same way; there is no bypass. So is a span
that contains or overlaps the passage a suppressed decision or artifact cites, including a
whole-turn repeat of its message read with another range; a separate excerpt of the same
message still opens (:mod:`aitopsy.evidence.withdrawn_passages`). The board is
read through one snapshot, and a live turn is shown only while the board records the same
event (id and full text digest) at its position: a span that an interrupted or still
running import left out of step is refused (``evidence.unverified``, exit 4) until an import
completes.
Reasoning, ``meta``, hidden, unresolved truncated or unknown content is never shown
(``evidence.hidden``), and a personal statement or denial -- judged on the complete
turn(s) by the shared identity policy -- is shown only to a ``private`` reader
(``lane.personal``; the reader lane defaults to ``private`` when ``--lane`` is omitted).

``show SPAN --run RUN --project KEY`` reopens the version run ``RUN`` froze (its pinned
evidence) after the source changed, read-only and bound to that exact run, version,
project, lane and digest, with the same visibility and withdrawal rules
(:mod:`aitopsy.commands.show_frozen`); it never falls back to current text.

``show canonical:<doc_key>@<blob>`` opens a citation returned by ``aitopsy search``: the
synced ``canonical_docs`` row of that document, in its exact project compartment, is
re-read from its committed blob (``git cat-file``; a working-tree copy only for a
document federated from the working tree) and must still hash to the synced blob, so a
changed working tree is never shown under a committed citation (exit 4 otherwise).
``report --tier0`` runs the zero-LLM detector sweep on demand when no friction has been
recorded yet. Both report tiers are filtered before rendering against the operator's
current restrictions and withdrawals, and list a decision or open question only while its
cited evidence proves it (:mod:`aitopsy.commands.report_scope`); withheld rows are counted
by reason code, never shown.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board import ledger
from aitopsy.board.connection import connect, utc_now_iso
from aitopsy.commands._common import atomic_write_text, board, latest_run_id, optional_module
from aitopsy.commands.project_insights import collect_insights
from aitopsy.commands.report_scope import ReportView
from aitopsy.commands.tier0_sweep import sweep
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.utilization import DetectorId
from aitopsy.errors import InvariantError, PolicyBlockedError, UsageError
from aitopsy.evidence.projection import ResolvedSpan, resolve_span_ref

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

PROJECTION_FILENAME = "projection.sqlite"


def projection_path(ctx: CommandContext) -> Path:
    return ctx.paths.state_dir / PROJECTION_FILENAME


def single_compartment(
    conn: sqlite3.Connection,
    span_ref: str | SpanRef,
    *,
    explicit_project: str | None = None,
    explicit_lane: PrivacyLane | None = None,
) -> ResolvedSpan:
    """Fallback with the exact contract of
    ``aitopsy.evidence.projection.resolve_span_single_compartment`` (older builds)."""
    try:
        ref = span_ref if isinstance(span_ref, SpanRef) else SpanRef.parse(span_ref)
    except Exception as exc:
        raise UsageError(
            f"malformed span ref {span_ref!r}", details={"span_ref": str(span_ref)}
        ) from exc
    found = sorted(
        {
            str(r[0])
            for r in conn.execute(
                "SELECT DISTINCT project_id FROM projection_turns WHERE conv_id = ? "
                "AND turn_index BETWEEN ? AND ?",
                (ref.conv_id, ref.turn_start, ref.turn_end),
            )
            if r[0]
        }
    )
    details: dict[str, Any] = {"span_ref": ref.format(), "compartments": found}
    if explicit_project is None:
        if len(found) != 1:
            raise PolicyBlockedError(
                f"span {ref.format()} has {len(found)} compartments; name one explicitly",
                details={"rule": "projection.compartment_ambiguous", **details},
            )
        project = found[0]
    else:
        if found and found != [explicit_project]:
            raise PolicyBlockedError(
                f"span {ref.format()} provenance conflicts with the requested compartment",
                details={"rule": "projection.compartment_conflict",
                         "requested": explicit_project, **details},
            )  # fmt: skip
        project = explicit_project
    lane = explicit_lane if explicit_lane is not None else PrivacyLane.PRIVATE
    return resolve_span_ref(conn, ref, project_id=project, lane=lane)


def _resolver() -> Any:
    module = optional_module("aitopsy.evidence.projection")
    native = getattr(module, "resolve_span_single_compartment", None)
    return native if callable(native) else single_compartment


CANONICAL_PREFIX = "canonical:"
_PIN = re.compile(r"^[0-9a-f]{8,64}$")


def _effective_lane(board: sqlite3.Connection | None, ctx: CommandContext,
                    resolved: ResolvedSpan) -> PrivacyLane:
    """The span's lane joined with its conversation's recorded lane and the floors of the
    decisions citing it."""
    from aitopsy.mcp.guard import DecisionLedger, recorded_lane
    from aitopsy.policy.taint import is_unknown_compartment

    if is_unknown_compartment(resolved.project_id):
        return PrivacyLane.PRIVATE
    if board is None:
        return resolved.privacy_lane
    ref = resolved.span_ref
    own, recorded = resolved.privacy_lane, recorded_lane(board, ref.conv_id)
    if recorded is not None:  # never laxer than the board's record of the conversation
        own = PrivacyLane.strictest(own, recorded)
    ledger = DecisionLedger.load(board, resolved.project_id, ctx.config)
    return ledger.effective(ref.conv_id, ref.turn_start, ref.turn_end, own, ref=ref,
                            context=resolved.context or None)


def _refuse(span_ref: str) -> PolicyBlockedError:
    return PolicyBlockedError(
        f"span {span_ref} is withdrawn: its evidence is suppressed or restricted",
        details={"rule": "evidence.withdrawn", "span_ref": span_ref},
    )


def _span_turns(conn: sqlite3.Connection, ref: SpanRef) -> list[sqlite3.Row]:
    """The complete projected turns of a span (identity and visibility read whole turns)."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(projection_turns)")}
    kind = "message_kind" if "message_kind" in cols else "'text' AS message_kind"
    return conn.execute(
        f"SELECT turn_index, author_kind, {kind}, text, event_id FROM projection_turns "
        "WHERE conv_id = ? AND turn_index BETWEEN ? AND ? ORDER BY turn_index",
        (ref.conv_id, ref.turn_start, ref.turn_end)).fetchall()


def _unverified(board: sqlite3.Connection | None, ref: SpanRef,
                turns: list[sqlite3.Row]) -> bool:
    """A cited live turn is not the event the board records at its position.

    An import that was interrupted, crashed between its two commits or is still running
    can leave the projection and the board on different versions of a conversation; the
    board's labels and withdrawals then name other turns (see
    :mod:`aitopsy.evidence.projection_identity`). Without a board nothing can be paired.
    """
    from aitopsy.mcp.guard import board_turn, projected_turn_ok

    if board is None:
        return False
    return any(
        not projected_turn_ok(board_turn(board, ref.conv_id, int(t["turn_index"])),
                              t["event_id"], t["text"])
        for t in turns
    )


def _hidden_span(board: sqlite3.Connection | None, ref: SpanRef,
                 turns: list[sqlite3.Row]) -> bool:
    """Reasoning, ``meta``, hidden, unresolved truncated or unknown content in the span."""
    from aitopsy.mcp.guard import board_turn, hidden_turn

    if len(turns) != ref.turn_end - ref.turn_start + 1 or any(
        hidden_turn(t["message_kind"], operator_result=t["author_kind"] == "tool_result")
        for t in turns
    ):
        return True
    if board is None:
        return any(t["author_kind"] == "tool_result" for t in turns)
    for t in turns:
        ev = board_turn(board, ref.conv_id, int(t["turn_index"]))
        output = t["author_kind"] == "tool_result"
        if output and (ev is None or ev["author_kind"] != "tool_result"):
            return True
        if ev is not None and hidden_turn(
            ev["message_kind"], ev["meta_json"], operator_result=output,
        ):
            return True
    return False


def _canonical_row(ctx: CommandContext, doc_key: str) -> sqlite3.Row:
    board_path = ctx.paths.board_path
    if not board_path.is_file():
        raise UsageError("no board exists yet; run `aitopsy federate-specs` first")
    conn = connect(board_path, readonly=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'canonical_docs'").fetchone() \
                is None:
            raise UsageError("no canonical documents have been federated on this board")
        row = conn.execute("SELECT * FROM canonical_docs WHERE doc_key = ?",
                           (doc_key,)).fetchone()
    finally:
        conn.close()
    if row is None or row["status"] != "SYNCED":
        raise UsageError(f"canonical document {doc_key!r} is not synced",
                         details={"doc_key": doc_key})
    if "workspace" not in row.keys() or not row["project_key"] or not row["workspace"]:  # noqa: SIM118
        raise UsageError(
            f"canonical document {doc_key!r} was synced before its exact project scope was "
            "recorded; run `aitopsy federate-specs` to refresh it",
            details={"doc_key": doc_key, "hint": "aitopsy federate-specs"},
        )
    return row


def show_canonical(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Re-open a ``canonical:<doc_key>@<blob prefix>`` citation and verify it."""
    from aitopsy.federation.sources import read_committed, read_worktree_file
    from aitopsy.policy.restricted import matcher_for

    citation = str(args.span_ref)
    doc_key, sep, pin = citation[len(CANONICAL_PREFIX):].rpartition("@")
    if not sep or not doc_key or not _PIN.match(pin):
        raise UsageError(f"malformed canonical citation {citation!r}",
                         details={"usage": "aitopsy show canonical:<doc_key>@<blob prefix>"})
    row = _canonical_row(ctx, doc_key)
    project, lane = str(row["project_key"]), PrivacyLane(str(row["lane"]))
    explicit_project = getattr(args, "project", None)
    raw_lane = getattr(args, "lane", None)
    reader = PrivacyLane(raw_lane) if raw_lane else PrivacyLane.PRIVATE
    if explicit_project is not None and explicit_project != project:
        raise PolicyBlockedError(
            "the canonical document belongs to another project compartment",
            details={"rule": "projection.compartment_conflict", "requested": explicit_project})
    if lane.rank > reader.rank:
        raise PolicyBlockedError("the canonical document's lane exceeds the reader lane",
                                 details={"rule": "lane.reader", "lane": lane.value})
    matcher = matcher_for(ctx.config)
    if matcher.match_key(project) or matcher.match_path(f"{row['repo_slug']}/{row['rel_path']}"):
        raise PolicyBlockedError("the canonical document is restricted",
                                 details={"rule": "restricted"})
    blob = str(row["blob_hash"])
    if not blob.startswith(pin):
        raise InvariantError(
            "citation is outdated: the canonical document changed since it was cited",
            details={"doc_key": doc_key, "hint": "run `aitopsy search` again"})
    commit = row["git_commit"]
    data = (read_committed(str(row["workspace"]), str(commit), str(row["rel_path"])) if commit
            else read_worktree_file(str(row["workspace"]), str(row["rel_path"])))
    if data is None or hashlib.sha256(data).hexdigest() != blob:
        raise InvariantError(
            "the canonical source no longer matches its synced blob",
            details={"doc_key": doc_key, "hint": "run `aitopsy federate-specs`"})
    return {
        "span_ref": f"{CANONICAL_PREFIX}{doc_key}@{blob[:16]}",
        "source": "canonical", "doc_key": doc_key, "text": data.decode("utf-8", "replace"),
        "project_id": project, "privacy_lane": lane.value, "reader_lane": reader.value,
        "repo": row["repo_slug"], "path": row["rel_path"], "commit": commit,
        "blob_sha256": blob, "origin": "git" if commit else "file", "verified": True,
    }


def run_show(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if getattr(args, "run_id", None) is not None:  # a frozen version of one run (read-only)
        from aitopsy.commands.show_frozen import show_run

        return show_run(args, ctx)
    if str(args.span_ref).startswith(CANONICAL_PREFIX):
        return show_canonical(args, ctx)
    path = projection_path(ctx)
    if not path.is_file():
        raise UsageError(
            "no evidence projection exists yet; run `aitopsy plan-run` and `aitopsy run` first",
            details={"projection": str(path)},
        )
    from aitopsy.evidence.projection_identity import board_snapshot

    board_path = ctx.paths.board_path
    board = connect(board_path, readonly=True) if board_path.is_file() else None
    try:
        with board_snapshot(board):  # withdrawals, labels and events from one commit
            return _show_live(args, ctx, path, board)
    finally:
        if board is not None:
            board.close()


def _show_live(args: argparse.Namespace, ctx: CommandContext, path: Path,
               board: sqlite3.Connection | None) -> dict[str, Any]:
    """``show SPAN`` against the live projection, judged by one snapshot of ``board``."""
    from aitopsy.evidence.projection_identity import board_snapshot
    from aitopsy.mcp.guard import EvidenceGuard, personal_turn

    raw_lane = getattr(args, "lane", None)
    explicit_lane = PrivacyLane(raw_lane) if raw_lane else None
    explicit_project = getattr(args, "project", None)
    guard = EvidenceGuard.load(board, ctx.config, explicit_project or "")

    def blocked(raw: str, project: str | None) -> bool:
        return board is not None and (
            (bool(project) and guard.matcher.match_key(project))
            or guard.ref_blocked(board, raw, repeats=False)
        )

    if blocked(str(args.span_ref), explicit_project):
        raise _refuse(str(args.span_ref))
    conn = connect(path, readonly=True)
    try:
        with board_snapshot(conn):  # the span and the withdrawn positions must agree
            resolved = _resolver()(
                conn, args.span_ref, explicit_project=explicit_project, explicit_lane=explicit_lane
            )
            ref = resolved.span_ref
            turns = _span_turns(conn, ref)
            if blocked(ref.format(), resolved.project_id):
                raise _refuse(ref.format())
            repeated = board is not None and (
                guard.repeats(board, ref.conv_id, conn).blocks(ref)
                # contains or overlaps a suppressed citation's passage (or a repeat of it)
                or guard.passages(board, ref.conv_id, conn).overlaps(
                    ref, [str(t["text"]) for t in turns]))
    finally:
        conn.close()
    if _unverified(board, resolved.span_ref, turns):
        raise InvariantError(
            f"span {resolved.span_ref.format()} is not the turn the board records at that "
            "position (an import was interrupted or is still running); run `aitopsy "
            "plan-run` again",
            details={"rule": "evidence.unverified", "span_ref": resolved.span_ref.format(),
                     "hint": "aitopsy plan-run"},
        )
    if repeated:  # withdrawn text of this conversation, repeated or inside a larger span
        raise _refuse(resolved.span_ref.format())
    if _hidden_span(board, resolved.span_ref, turns) or any(
        kind not in ("text", "code", "diff") and not (
            kind in ("error", "tool_io") and len(turns) == 1
            and turns[0]["message_kind"] == kind and turns[0]["author_kind"] == "tool_result"
            and resolved.author_kinds == ("tool_result",)
        )
        for kind in resolved.message_kinds
    ):
        raise PolicyBlockedError(
            f"span {resolved.span_ref.format()} is reasoning, meta, hidden or truncated content",
            details={"rule": "evidence.hidden", "span_ref": resolved.span_ref.format()},
        )
    effective = _effective_lane(board, ctx, resolved)
    personal = any(personal_turn(str(t["text"])) for t in turns)
    if personal:
        effective = PrivacyLane.PRIVATE  # a personal statement or denial, typed or not
    reader = explicit_lane or PrivacyLane.PRIVATE
    if effective.rank > reader.rank:
        rule = "lane.personal" if personal else "lane.effective"
        what = "is a personal statement" if personal else f"backs {effective.value} knowledge"
        raise PolicyBlockedError(
            f"span {resolved.span_ref.format()} {what}; the reader lane is {reader.value}",
            details={"rule": rule, "lane": effective.value, "reader_lane": reader.value},
        )
    return {
        "span_ref": resolved.span_ref.format(),
        "text": resolved.text,
        "project_id": resolved.project_id,
        "project_source": "explicit" if explicit_project else "inferred",
        "privacy_lane": effective.value,
        "reader_lane": (explicit_lane or PrivacyLane.PRIVATE).value,
        "lane_source": "explicit" if explicit_lane else "default",
        "author_kinds": [k.value for k in resolved.author_kinds],
        "verified": True,
    }


# -- report -----------------------------------------------------------------------------
def detector_metrics(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    rows = {
        str(r["detector_id"]): r
        for r in conn.execute(
            "SELECT detector_id, COUNT(*) AS events, COUNT(DISTINCT conv_id) AS conversations, "
            "AVG(severity) AS mean_severity FROM friction_events GROUP BY detector_id"
        )
    }
    out: dict[str, dict[str, Any]] = {}
    for det in DetectorId:
        row = rows.get(det.value)
        out[det.value] = {
            "events": int(row["events"]) if row else 0,
            "conversations": int(row["conversations"]) if row else 0,
            "mean_severity": round(float(row["mean_severity"]), 4) if row else 0.0,
        }
    return out


def coverage(conn: sqlite3.Connection, view: ReportView | None = None) -> dict[str, Any]:
    """Store and run accounting; with ``view``, no withdrawn or restricted conversation id."""
    stores = {
        str(r["status"]): int(r["n"])
        for r in conn.execute("SELECT status, COUNT(*) AS n FROM source_stores GROUP BY status")
    }
    run_id = latest_run_id(conn)
    accounting = ledger.accounting(conn, run_id).to_dict() if run_id else None
    if accounting is not None and view is not None:
        for key in ("inconsistent_chats", "dangling_lineage"):
            ids = accounting.get(key)
            if isinstance(ids, list | tuple):
                kept = [c for c in ids if not view.conversation_hidden(str(c))]
                view.drop(len(ids) - len(kept))  # counts stay exact; the ids are withheld
                accounting[key] = kept
    return {"stores_by_status": stores, "latest_run": run_id, "accounting": accounting}


def _telemetry(conn: sqlite3.Connection, view: ReportView | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in conn.execute(
        "SELECT metric, scope, day, value, sample_size FROM telemetry_metrics "
        "ORDER BY metric, scope, day"
    ):
        key = f"{r['metric']}@{r['scope']}"
        if view is not None and (view.project_hidden(r["scope"]) or view.text_hit(key)):
            view.drop()
            continue
        out[key] = {
            "day": r["day"],
            "value": r["value"],
            "sample_size": r["sample_size"],
        }
    return out


def _proposals(conn: sqlite3.Connection, limit: int, ctx: CommandContext | None = None,
               view: ReportView | None = None) -> list[dict[str, Any]]:
    """Top live proposals; a withdrawn one (suppressed, restricted, concealed or personal
    evidence: :mod:`aitopsy.utilization.proposal_guard`) is never selected or shown, nor
    (with ``view``) one about a restricted workspace: its project, title, a member
    conversation or payload, or its cached patch's root and targets."""
    from aitopsy.utilization.proposal_guard import ProposalGuard

    fields = ("proposal_id", "detector_id", "actuator_id", "title", "target_metric",
              "guardrail_metric", "context_token_cost", "rank_score", "status")
    guard = ProposalGuard.load(conn, ctx.config if ctx else None,
                               ctx.paths.objects_dir if ctx else None)
    out: list[dict[str, Any]] = []
    for row in conn.execute(
        "SELECT * FROM utilization_proposals WHERE status IN ('OPEN', 'ACCEPTED') "
        "ORDER BY rank_score DESC, proposal_id"
    ):
        if guard.visible(row) if view is None else not view.proposal_hidden(row, guard):
            out.append({k: row[k] for k in fields})
            if len(out) >= limit:
                break
    return out


def _full_sections(conn: sqlite3.Connection) -> dict[str, Any]:
    def grouped(sql: str) -> dict[str, int]:
        return {str(r[0]): int(r[1]) for r in conn.execute(sql)}

    return {
        "interventions": grouped("SELECT state, COUNT(*) FROM interventions GROUP BY state"),
        "outbox": grouped("SELECT state, COUNT(*) FROM sink_outbox GROUP BY state"),
        "artifacts": grouped("SELECT kind, COUNT(*) FROM artifacts GROUP BY kind"),
    }


_WITHHELD_LABELS = (("active_decisions", "decisions"), ("open_mysteries", "questions"))


def _digest(items: list[dict[str, Any]], key: str) -> str:
    """Up to three entries, whole (a cut sentence can drop a condition), tier-labelled."""
    return "; ".join(
        (f"[{x['tier']}] " if x.get("tier") else "") + str(x[key]) for x in items[:3]) or "0"


def _withheld_cell(withheld: Any) -> str:
    """Counts and fixed reason codes only, never the withheld text."""
    parts = []
    for key, label in _WITHHELD_LABELS:
        reasons = (withheld or {}).get(key) or {}
        if reasons:
            parts.append(f"{label}: " + ", ".join(f"{r} {n}" for r, n in sorted(reasons.items())))
    return "; ".join(parts) or "0"


def _render_full_html(report: dict[str, Any]) -> str:
    if "ai_usage" not in report:
        return ""
    esc = html.escape
    usage, projs = report["ai_usage"], report["projects"]
    reuse, custom = report["reuse_and_skills"], report["customization_hygiene"]
    h_rows = "".join(
        f"<tr><td>{esc(h)}</td><td>{d['sessions']}</td><td>{d['turns']}</td></tr>"
        for h, d in usage["by_harness"].items()
    ) or "<tr><td colspan='3'>No harnesses recorded.</td></tr>"
    m_rows = "".join(
        f"<tr><td>{esc(m)}</td><td>{d['sessions']}</td><td>{d['turns']}</td>"
        f"<td>{d['d8']}</td><td>{d['d9']}</td></tr>"
        for m, d in usage["by_model"].items()
    ) or "<tr><td colspan='5'>No models recorded.</td></tr>"
    t_rows = "".join(
        f"<tr><td>{esc(t)}</td><td>{d['episodes']}</td><td>{d['resolved']}</td>"
        f"<td>{d['partial']}</td><td>{d['abandoned']}</td></tr>"
        for t, d in usage["by_task_class"].items()
    ) or "<tr><td colspan='5'>No episodes recorded.</td></tr>"
    p_rows = "".join(
        f"<tr><td>{esc(p)}</td><td>{d['sessions']}</td>"
        f"<td>{esc(_digest(d['active_decisions'], 'statement'))}</td>"
        f"<td>{esc(_digest(d['open_mysteries'], 'question'))}</td>"
        f"<td>{d['artifacts_count']}</td><td>{esc(_withheld_cell(d.get('withheld')))}</td></tr>"
        for p, d in projs.items()
    ) or "<tr><td colspan='6'>No projects recorded.</td></tr>"
    s_rows = "".join(
        f"<tr><td><code>{esc(s['proposal_id'])}</code></td><td>{esc(s['title'])}</td>"
        f"<td>{s['episodes']}</td><td>{esc(s['status'])}</td></tr>"
        for s in reuse["skill_proposals"]
    ) or "<tr><td colspan='4'>No skill proposals.</td></tr>"
    c_rows = "".join(
        f"<tr><td>{esc(r['action'])}</td><td>{esc(r['target_type'])}</td>"
        f"<td>{esc(', '.join(r['targets']))}</td><td>{esc(r['reason'])}</td></tr>"
        for r in custom["recommendations"]
    ) or "<tr><td colspan='4'>No customization recommendations.</td></tr>"
    return (
        "<h2>AI Usage</h2><table><tr><th>Harness</th><th>Sessions</th><th>Turns</th></tr>"
        f"{h_rows}</table><table><tr><th>Model</th><th>Sessions</th><th>Turns</th>"
        f"<th>D8</th><th>D9</th></tr>{m_rows}</table>"
        "<table><tr><th>Task Class</th><th>Episodes</th><th>Resolved</th>"
        f"<th>Partial</th><th>Abandoned</th></tr>{t_rows}</table>"
        "<h2>Projects Digest</h2>"
        "<p>Use <code>aitopsy search --browse --project KEY</code> to read original "
        "excerpts from delivered notes. Treat summaries and categories as review aids. "
        "An active record can describe an earlier decision.</p>"
        "<table><tr><th>Project</th><th>Sessions</th>"
        "<th>Active records</th><th>Open questions</th><th>Artifacts</th>"
        f"<th>Withheld</th></tr>{p_rows}</table>"
        "<h2>Reuse &amp; Skills</h2><table><tr><th>Proposal</th><th>Title</th>"
        f"<th>Episodes</th><th>Status</th></tr>{s_rows}</table>"
        "<h2>Customization Hygiene</h2><table><tr><th>Action</th><th>Type</th>"
        f"<th>Targets</th><th>Reason</th></tr>{c_rows}</table>"
    )


def render_html(report: dict[str, Any]) -> str:
    esc = html.escape
    rows = "".join(
        f"<tr><td>{esc(k)}</td><td>{v['events']}</td><td>{v['conversations']}</td>"
        f"<td>{v['mean_severity']}</td></tr>"
        for k, v in report["metrics"].items()
    )
    props = (
        "".join(
            f"<li><code>{esc(p['proposal_id'])}</code> {esc(p['title'])} "
            f"({esc(p['detector_id'])}&rarr;{esc(p['actuator_id'])})</li>"
            for p in report["proposals"]
        )
        or "<li>No proposals yet.</li>"
    )
    extra = _render_full_html(report)
    data = esc(json.dumps(report["coverage"], indent=2, sort_keys=True, default=str))
    held = report.get("withheld") or {}
    note = (
        f"<p>Withheld under current restrictions: {int(held['restricted_projects'])} "
        f"project(s), {int(held['restricted_entries'])} other entr(y/ies).</p>"
        if held.get("restricted_projects") or held.get("restricted_entries") else ""
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>aitopsy {esc(report['tier'])} report</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:60rem}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.25rem .5rem}"
        "</style></head><body>"
        f"<h1>aitopsy {esc(report['tier'])} utilization report</h1>"
        f"<p>Generated {esc(report['generated_at'])}; LLM calls: {report['llm_calls']}.</p>"
        f"{note}"
        "<h2>Detectors D1&ndash;D16</h2><table><tr><th>Detector</th><th>Events</th>"
        f"<th>Conversations</th><th>Mean severity</th></tr>{rows}</table>"
        f"<h2>Top proposals</h2><ul>{props}</ul>{extra}"
        f"<h2>Coverage</h2><pre>{data}</pre></body></html>\n"
    )


def build_report(
    conn: sqlite3.Connection, *, full: bool, limit: int, ctx: CommandContext | None = None
) -> dict[str, Any]:
    """Both tiers, every branch filtered before rendering (:mod:`.report_scope`).

    One :class:`ReportView` per report carries the operator's current restrictions and
    every recorded withdrawal; :meth:`ReportView.scrub` is the last line of defence, and
    ``withheld`` reports what was left out as counts only.
    """
    from aitopsy.utilization.proposal_guard import live_friction_metrics

    config = ctx.config if ctx else None
    view = ReportView.load(conn, config, ctx.paths.objects_dir if ctx else None)
    report: dict[str, Any] = {
        "tier": "full" if full else "tier0",
        "generated_at": utc_now_iso(),
        "llm_calls": 0,
        "metrics": live_friction_metrics(conn, config),
        "telemetry": _telemetry(conn, view),
        "coverage": coverage(conn, view),
        "proposals": _proposals(conn, limit, ctx, view),
    }
    if full:
        report.update(_full_sections(conn))
        report.update(collect_insights(conn, ctx=ctx, view=view))
    report = view.scrub(report)
    report["withheld"] = view.summary()
    return report


def run_report(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    if args.tier0 and args.full:
        raise UsageError("choose one of --tier0 or --full")
    limit = int(getattr(args, "limit", None) or 5)
    if limit < 1:
        raise UsageError("--limit must be >= 1")
    with board(ctx) as conn:
        swept = sweep(ctx, conn) if not args.full else None
        report = build_report(conn, full=bool(args.full), limit=limit, ctx=ctx)
    if swept is not None:
        report["sweep"] = swept
    out_dir = ctx.paths.state_dir / "reports"
    json_path = out_dir / f"{report['tier']}.json"
    html_path = out_dir / f"{report['tier']}.html"
    atomic_write_text(json_path, json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    atomic_write_text(html_path, render_html(report))
    report["files"] = {"json": str(json_path), "html": str(html_path)}
    return report


__all__ = [
    "CANONICAL_PREFIX",
    "PROJECTION_FILENAME",
    "build_report",
    "coverage",
    "detector_metrics",
    "projection_path",
    "render_html",
    "run_report",
    "run_show",
    "show_canonical",
    "single_compartment",
]
