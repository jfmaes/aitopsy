"""``aitopsy review-loss`` and ``aitopsy lessons``: read-only reviews that need no worker.

Neither command calls a model, contacts a service, runs a command taken from evidence or
writes anything: the board and the projection are opened read-only (older boards are read
in place, never migrated). Both work on a fresh profile right after ``aitopsy plan-run``.

``review-loss`` (:mod:`aitopsy.pipeline.loss_review`) explains what a frozen run did not
turn into deliverable knowledge::

    aitopsy review-loss --run RUN --limit 0     # fixed integer counters only
    aitopsy review-loss --run RUN --limit 20    # + opaque examples and exact next commands
    aitopsy review-loss --run RUN --limit 20 --offset 20   # the next page (see next_offset)

``lessons`` (:mod:`aitopsy.utilization.lessons`, :mod:`aitopsy.utilization.lesson_view`)
lists observed failure -> change -> re-run sequences of one project, bound exactly like
``aitopsy search``. One call reads one scan window of the pinned conversations; page the
matches of a window with ``--offset``, then move to the next window with
``--scan-offset`` (and ``--offset 0``)::

    aitopsy lessons --workspace ~/projects/catalog
    aitopsy lessons "catalog" --project catalog-27d18200 --status confirmed
    aitopsy lessons --project catalog-27d18200 --run RUN --scan-offset 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.commands._common import board, latest_run_id
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError, UsageError
from aitopsy.evidence.projection_history import projection_reader

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

LESSON_USAGE = ("aitopsy lessons [QUERY] (--project KEY | --workspace DIR) "
                "[--max-lane {cloud,local_only,private}] [--run ID] [--status STATUS] "
                "[--limit N] [--offset N] [--scan-offset N] | aitopsy lessons --list-projects")
DEFAULT_LANE = PrivacyLane.LOCAL_ONLY.value


def _limit(value: Any, default: int, maximum: int, *, minimum: int = 0) -> int:
    limit = default if value is None else int(value)
    if not minimum <= limit <= maximum:
        raise UsageError(f"--limit must be between {minimum} and {maximum}")
    return limit


def run_review_loss(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.pipeline.loss_review import DEFAULT_LIMIT, MAX_LIMIT, MAX_OFFSET, review_loss

    limit = _limit(getattr(args, "limit", None), DEFAULT_LIMIT, MAX_LIMIT)
    offset = int(getattr(args, "offset", None) or 0)
    if not 0 <= offset <= MAX_OFFSET:
        raise UsageError(f"--offset must be between 0 and {MAX_OFFSET}")
    if not ctx.paths.board_path.is_file():
        raise UsageError("no board exists yet; run `aitopsy plan-run` first")
    with board(ctx, readonly=True) as conn:
        if getattr(args, "quarantine", False):
            if offset or getattr(args, "limit", None) not in (None, 0):
                raise UsageError("--quarantine returns counts only, without pagination")
            conn.execute("BEGIN")
        run_id = getattr(args, "run_id", None) or latest_run_id(conn)
        if run_id is None:
            raise UsageError("no run exists yet; run `aitopsy plan-run` first")
        if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise UsageError("unknown run; list runs with `aitopsy verify` or `aitopsy next`",
                             details={"rule": "unknown_run"})
        if getattr(args, "quarantine", False):
            from aitopsy.pipeline.map_receipts import quarantine_report
            from aitopsy.pipeline.watchdog import canary_pack_ids_for_run, canary_segments

            packs = canary_pack_ids_for_run(conn, run_id)
            return quarantine_report(conn, run_id, packs, canary_segments(conn, run_id, packs))
        with projection_reader(ctx.paths.state_dir / "projection.sqlite") as proj:
            return review_loss(conn, proj, ctx.paths, ctx.config, str(run_id), limit=limit,
                               offset=offset)


def _scan_hints(counts: dict[str, int], result: dict[str, Any], fixed: bool) -> list[str]:
    """How to reach every lesson: pages of this window first, then the next window."""
    start, pinned = int(result.get("scan_offset") or 0), counts.get("conversations_pinned", 0)
    nxt, page = result.get("next_scan_offset"), result.get("next_offset")
    hints: list[str] = []
    if pinned and start >= pinned:
        hints.append(f"--scan-offset {start} is past the last pinned conversation "
                     f"({pinned}); start again with --scan-offset 0")
    if page is not None:
        hints.append(f"more lessons in this scan window: repeat with --offset {page}"
                     + (f" --scan-offset {start}" if start else ""))
    if nxt is not None:
        hints.append(f"this call read pinned conversations {start}-{nxt - 1} of {pinned} "
                     "(a per-call budget); counts and occurrences cover only that window. "
                     + ("After its last page, " if page is not None else "")
                     + f"continue with --scan-offset {nxt} --offset 0")
        if not fixed:
            hints.append("add --run <run_id> while paging so a new run cannot change "
                         "which versions the windows read")
    elif start:
        hints.append(f"this window read pinned conversations {start}-{max(start, pinned) - 1} "
                     f"of {pinned}; counts and occurrences cover only that window")
    return hints


def _hints(counts: dict[str, int], key: str, lane: str, result: dict[str, Any],
           fixed: bool = False) -> list[str]:
    hints: list[str] = []
    if not counts.get("conversations_pinned"):
        hints.append("no pinned conversations for this project; check the key with "
                     "`aitopsy lessons --list-projects` or plan a run with `aitopsy plan-run`")
    elif not counts.get("conversations_with_failures"):
        hints.append("no check with a typed failure was observed in this scan window"
                     if result.get("scan_offset") or result.get("next_scan_offset") is not None
                     else "no check with a typed failure was observed in this project")
    if counts.get("versions_without_status"):
        hints.append(f"{counts['versions_without_status']} conversation version(s) were pinned "
                     "before tool status was frozen: their checks stay unknown (plan a new run "
                     "while the sources are still on disk to capture typed status)")
    if counts.get("withheld_lane"):
        hints.append(f"{counts['withheld_lane']} lesson(s) need a more private reader "
                     "(--max-lane private)")
    if counts.get("withheld_personal"):
        hints.append(f"{counts['withheld_personal']} lesson(s) touch a personal statement and "
                     "are not listed")
    if counts.get("withheld_suppressed"):
        hints.append(f"{counts['withheld_suppressed']} lesson(s) or conversation(s) are "
                     "suppressed or restricted and are not listed")
    if counts.get("historical"):
        hints.append(f"{counts['historical']} lesson(s) cite a frozen version whose source "
                     "changed since: reopen them with "
                     f"`aitopsy show <span_ref> --run <run_id> --project {key} --lane {lane}`")
    if counts.get("unverifiable_versions"):
        hints.append(f"{counts['unverifiable_versions']} pinned version(s) failed digest "
                     "verification and were skipped (`aitopsy replay --verify`)")
    return hints + _scan_hints(counts, result, fixed)


def run_lessons(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.commands.search_cmd import list_projects
    from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard, personal_turn
    from aitopsy.mcp.scope import bind
    from aitopsy.mcp.server import open_context
    from aitopsy.mcp.tools import ToolUnavailable, guard_output
    from aitopsy.utilization.lesson_view import (
        DEFAULT_LIMIT,
        MAX_LIMIT,
        MAX_SCAN_OFFSET,
        SCHEMA,
        collect,
    )
    from aitopsy.utilization.lessons import OUTCOMES

    if getattr(args, "list_projects", False):
        listed = list_projects(ctx)
        listed["hint"] = "pass one key to `aitopsy lessons --project KEY`, or use " \
                         "`--workspace DIR` inside a checkout"
        return listed
    limit = _limit(getattr(args, "limit", None), DEFAULT_LIMIT, MAX_LIMIT, minimum=1)
    offset = int(getattr(args, "offset", None) or 0)
    if not 0 <= offset <= 100_000:
        raise UsageError("--offset must be between 0 and 100000")
    scan_offset = int(getattr(args, "scan_offset", None) or 0)
    if not 0 <= scan_offset <= MAX_SCAN_OFFSET:
        raise UsageError(f"--scan-offset must be between 0 and {MAX_SCAN_OFFSET}")
    status = getattr(args, "status", None) or "all"
    statuses = OUTCOMES if status == "all" else (status,)
    query = str(getattr(args, "query", None) or "").strip()
    if len(query) > 256:
        raise UsageError("the query is longer than 256 characters")
    workspace = getattr(args, "workspace", None)
    if getattr(args, "project", None) is None and workspace is None:
        raise UsageError("`aitopsy lessons` needs --project KEY or --workspace DIR",
                         details={"usage": LESSON_USAGE})
    binding = bind(ctx.config, project=getattr(args, "project", None),
                   max_lane=getattr(args, "max_lane", None) or DEFAULT_LANE,
                   workspace=Path(workspace).expanduser() if workspace else None)
    key, lane = binding.project_key, binding.max_lane.value
    run_id = getattr(args, "run_id", None)
    tool = open_context(binding, ctx.paths, ctx.config)
    try:
        if tool.board is None or tool.projection is None:
            raise UsageError("no evidence exists yet; run `aitopsy plan-run` first")
        if run_id is not None and tool.board.execute(
                "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise UsageError("unknown run", details={"rule": "unknown_run"})
        guard = EvidenceGuard.load(tool.board, ctx.config, key)
        if guard.project_blocked():
            raise PolicyBlockedError("the project compartment is restricted",
                                     details={"rule": "restricted"})
        ledger = DecisionLedger.load(tool.board, key, ctx.config)
        result = collect(tool.board, tool.projection, project_key=key, reader=binding.max_lane,
                         guard=guard, ledger=ledger, personal=personal_turn, run_id=run_id,
                         query=query or None, statuses=statuses, limit=limit, offset=offset,
                         scan_offset=scan_offset)
        for lesson in result["lessons"]:
            ref = next((s["span_ref"] for s in reversed(lesson["steps"])
                        if s.get("span_ref") and s["role"] in ("outcome", "result",
                                                               "rerun_result", "failure")),
                       None)
            if ref is not None:
                lesson["open"] = (
                    f"aitopsy show {ref} --project {key} --lane {lane}"
                    if lesson["revision"] == "current" else
                    f"aitopsy show {ref} --run {lesson['run_id']} --project {key} --lane {lane}")
        shown = [PrivacyLane(lesson["lane"]) for lesson in result["lessons"]]
        try:
            cleaned = guard_output(tool, {"lessons": result["lessons"]},
                                   PrivacyLane.strictest(*shown) if shown else PrivacyLane.CLOUD)
        except ToolUnavailable as exc:
            raise PolicyBlockedError(
                "these lessons may not be shown under the current lane policy",
                details={"rule": "airlock", "max_lane": lane}) from exc
    finally:
        for conn in (tool.board, tool.projection):
            if conn is not None:
                conn.close()
    out: dict[str, Any] = {  # the query itself is not echoed (it may name withheld content)
        "schema": SCHEMA, "project_key": key, "max_lane": lane,
        "counts": result["counts"], "lessons": cleaned["lessons"], "count": result["count"],
        "matched": result["matched"], "offset": offset, "scan_offset": scan_offset,
        "hints": _hints(result["counts"], key, lane, result, fixed=run_id is not None),
        "open": "aitopsy show <span_ref> --project PROJECT --lane LANE (current versions); "
                "add --run <run_id> for a frozen version whose source changed",
        "notes": [
            "a lesson is what one conversation shows: a check failed with a typed status, a "
            "change was demonstrated (an edit with its own successful result, or an "
            "assistant's report of one) and the same check passed with a typed status and "
            "its own passing summary; it does not prove the change caused it",
            "an assistant_report is what the assistant said, not an observed edit "
            "(change_reported_only)",
            "one observation never becomes an automatic proposal; proposals keep their own "
            "recurrence threshold",
            "commands are shown as evidence only; aitopsy never runs them. command_ref is "
            "a digest of the shown command; show does not open tool calls",
            "counts and occurrences describe this scan window only",
        ],
    }
    for name in ("next_offset", "next_scan_offset", "truncated"):
        if result.get(name) is not None:
            out[name] = result[name]
    return out


__all__ = ["LESSON_USAGE", "run_lessons", "run_review_loss"]
