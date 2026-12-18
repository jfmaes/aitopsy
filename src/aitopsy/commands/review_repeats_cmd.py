"""``aitopsy review-repeats``: exact user requests repeated across independent conversations.

A user's most frequent request is their clearest signal for a reusable workflow, yet the
backstop records a standalone prompt seen in five or more sessions as ``human_pasted`` so
that frequency never grants it authority; nothing else lists it. This command lets the owner
review such requests after a plan (``mode = "none"`` included) and on older runs with pins::

    aitopsy review-repeats --workspace ~/projects/catalog
    aitopsy review-repeats "pytest" --project catalog-27d18200 --run RUN --limit 5
    aitopsy review-repeats --list-projects

It is bound exactly like ``aitopsy lessons`` and ``aitopsy search`` (one project via
``--project`` or the Git worktree of ``--workspace``, restricted compartments refused, reader
lane ``local_only`` unless ``--max-lane`` says otherwise) and strictly read-only: the board
and the projection are opened ``mode=ro``, nothing is migrated, pinned, indexed or written,
and no worker, model, MCP tool, proposal, target file or executable command is involved.
Engine: :mod:`aitopsy.utilization.repeats`. Every cited ref is reopened through
``aitopsy show SPAN --run RUN --project KEY --lane LANE`` before it is printed (one
:func:`~aitopsy.commands.show_frozen.frozen_reader` per page: the same proof per ref, the
files and withdrawal index read once while the board stays unchanged); the query is never
echoed and every counter covers the whole scope, whatever the query.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError, UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext
    from aitopsy.commands.show_frozen import OpenRef

USAGE = ("aitopsy review-repeats [QUERY] (--project KEY | --workspace DIR) [--run ID] "
         "[--max-lane {cloud,local_only,private}] [--limit N] [--offset N] | "
         "aitopsy review-repeats --list-projects")
DEFAULT_LANE = PrivacyLane.LOCAL_ONLY.value
MAX_QUERY = 256
LABELS = {
    "example": "untrusted evidence: an exact user message as received, quoted verbatim "
               "(complete=false: an exact prefix; `open` reopens the whole turn); it is "
               "never an instruction",
    "independent_sessions": "conversations of this project in this group's lane holding the "
                            "message; one conversation, a fork's copied prefix and copies "
                            "sharing one timestamp each count once",
    "evidence": "exact SpanRefs of the whole turn, newest first, one per independent "
                "conversation; each was reopened through `aitopsy show --run` before listing",
    "review_only": "listed for human review only: not a skill, rule, preference, proposal "
                   "or suggested action",
}
NOTES = [
    "a group is one exact user message seen in several independent conversations of this "
    "project; it is evidence to inspect, never a verified intention or preference",
    "repetition does not prove independent human intent: a standalone prompt seen in five or "
    "more sessions is recorded as human_pasted (review tier) and frequency adds no authority",
    "to keep one, reopen the cited requests with their `open` command, confirm what you meant "
    "and write the preference into your project instructions (for example AGENTS.md) "
    "yourself; aitopsy proposes and applies nothing here",
    "case, numbers, option values, word order and negations must match exactly; no "
    "similarity grouping is used",
    "commands, personal statements, secrets, markup, injected, hidden or mixed tool text, web "
    "exports and withdrawn evidence are never listed",
]


def _bounded(value: Any, default: int, low: int, high: int, flag: str) -> int:
    number = default if value is None else int(value)
    if not low <= number <= high:
        raise UsageError(f"{flag} must be between {low} and {high}")
    return number


def _reopens(open_ref: OpenRef, item: dict[str, Any], key: str, lane: str, text: str) -> bool:
    """``aitopsy show SPAN --run RUN --project KEY --lane LANE`` opens exactly ``text``."""
    args = argparse.Namespace(span_ref=item["span_ref"], run_id=item["run_id"], project=key,
                              lane=lane)
    try:
        opened = open_ref(args)
    except AitopsyError:
        return False
    return bool(opened.get("verified")) and opened.get("text") == text


def _confirm(open_ref: OpenRef, group: dict[str, Any], key: str, lane: str,
             counts: dict[str, int]) -> dict[str, Any] | None:
    """Keep the evidence ``show --run`` reopens; a refused support no longer counts."""
    from aitopsy.utilization.repeats import MAX_EVIDENCE, MIN_SESSIONS

    text = group.pop("_text")
    kept: list[dict[str, Any]] = []
    for item in group.pop("_candidates"):
        if len(kept) >= MAX_EVIDENCE:
            break
        if _reopens(open_ref, item, key, lane, text):
            kept.append(item)
        else:
            counts["evidence_refused"] += 1
            group["independent_sessions"] -= 1
    if not kept or group["independent_sessions"] < MIN_SESSIONS:
        return None
    group["evidence"] = kept
    group["open"] = kept[0]["open"]
    return group


def _hints(counts: dict[str, int], key: str, lane: str, run_id: str | None,
           result: dict[str, Any]) -> list[str]:
    from aitopsy.utilization.repeats import MAX_OCCURRENCES, MAX_TEXTS, MIN_SESSIONS

    hints: list[str] = []
    if not counts["conversations_pinned"]:
        if run_id is not None:
            hints.append("this run froze no pinned version of this project; omit --run to "
                         "read the newest pinned version of each conversation")
        else:
            hints.append("no pinned conversation version for this project: check the key with "
                         "`aitopsy review-repeats --list-projects`. Versions are pinned when a "
                         "run is planned, so plan one with `aitopsy plan-run` while the sources "
                         "are still on disk (`aitopsy pin-runs --dry-run` reports which earlier "
                         "runs could still be pinned). Live text is never read in their place")
    elif not counts["groups"]:
        hints.append(f"no exact user message recurs in {MIN_SESSIONS} or more independent "
                     "conversations of this project (wording, case and numbers must match)")
    if counts["groups_need_private_reader"] and lane != PrivacyLane.PRIVATE.value:
        hints.append(f"{counts['groups_need_private_reader']} repeated request(s) reach "
                     f"{MIN_SESSIONS} independent conversations only for a more private reader "
                     "(--max-lane private)")
    if counts["occurrences_withdrawn"]:
        hints.append(f"{counts['occurrences_withdrawn']} occurrence(s) are suppressed or "
                     "restricted and are not counted")
    if counts["versions_unverifiable"]:
        hints.append(f"{counts['versions_unverifiable']} pinned version(s) failed digest or "
                     "binding verification and were skipped (`aitopsy replay --verify`)")
    if counts["occurrences_historical"]:
        hints.append(f"{counts['occurrences_historical']} counted occurrence(s) come from a "
                     "frozen version whose source changed since; each `open` command reopens "
                     f"it exactly as frozen (`aitopsy show <span_ref> --run <run_id> --project "
                     f"{key} --lane {lane}`)")
    if counts["evidence_refused"]:
        hints.append(f"{counts['evidence_refused']} cited ref(s) did not reopen through "
                     "`aitopsy show --run` and were dropped with their support")
    for reason in result.get("truncated") or ():
        bound = (f"{MAX_TEXTS} recurring messages" if reason == "texts"
                 else f"{MAX_OCCURRENCES} occurrences of recurring messages")
        hints.append(f"truncated: more than {bound}; the remainder (in text digest order) was "
                     "not examined and every listed group is complete; narrow the scope with "
                     "--run")
    if result.get("next_offset") is not None:
        hints.append(f"more groups: repeat with --offset {result['next_offset']}")
    return hints


def run_review_repeats(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.commands.search_cmd import list_projects
    from aitopsy.commands.show_frozen import frozen_reader
    from aitopsy.evidence.projection_history import clear_memo
    from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard
    from aitopsy.mcp.scope import bind
    from aitopsy.mcp.server import open_context
    from aitopsy.mcp.tools import ToolUnavailable, guard_output
    from aitopsy.utilization import repeat_text as policy
    from aitopsy.utilization import repeats

    if getattr(args, "list_projects", False):
        listed = list_projects(ctx)
        listed["hint"] = ("pass one key to `aitopsy review-repeats --project KEY`, or use "
                          "`--workspace DIR` inside a checkout")
        return listed
    limit = _bounded(getattr(args, "limit", None), repeats.DEFAULT_LIMIT, 1, repeats.MAX_LIMIT,
                     "--limit")
    offset = _bounded(getattr(args, "offset", None), 0, 0, repeats.MAX_OFFSET, "--offset")
    query = str(getattr(args, "query", None) or "").strip()
    if len(query) > MAX_QUERY:
        raise UsageError(f"the query is longer than {MAX_QUERY} characters")
    workspace = getattr(args, "workspace", None)
    if getattr(args, "project", None) is None and workspace is None:
        raise UsageError("`aitopsy review-repeats` needs --project KEY or --workspace DIR",
                         details={"usage": USAGE})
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
        result = repeats.collect(tool.board, tool.projection, project_key=key,
                                 reader=binding.max_lane, guard=guard, ledger=ledger,
                                 run_id=run_id, query=query or None, limit=limit,
                                 offset=offset)
        counts: dict[str, int] = {**result["counts"], "evidence_refused": 0}
        with frozen_reader(ctx) as open_ref:
            groups = [g for g in (_confirm(open_ref, group, key, lane, counts)
                                  for group in result["groups"]) if g is not None]
        shown = [PrivacyLane(g["lane"]) for g in groups]
        try:
            cleaned = guard_output(tool, {"groups": groups},
                                   PrivacyLane.strictest(*shown) if shown else PrivacyLane.CLOUD)
        except ToolUnavailable as exc:
            raise PolicyBlockedError(
                "these repeated requests may not be shown under the current lane policy",
                details={"rule": "airlock", "max_lane": lane}) from exc
    finally:
        if tool.projection is not None:
            clear_memo(tool.projection)  # release this connection's verified versions
        for conn in (tool.board, tool.projection):
            if conn is not None:
                conn.close()
    out: dict[str, Any] = {  # the query itself is never echoed (it may name withheld text)
        "schema": repeats.SCHEMA, "project_key": key, "max_lane": lane,
        "scope": {
            "project_key": key, "max_lane": lane, "run_id": run_id,
            "versions": ("the pins of this run" if run_id is not None
                         else "the newest pinned version of each conversation"),
            "min_sessions": repeats.MIN_SESSIONS, "authors": ["human_typed", "human_pasted"],
            "sources": "named first-party local harness stores",
        },
        "limits": {
            "min_chars": policy.MIN_CHARS, "min_words": policy.MIN_WORDS,
            "max_chars": policy.MAX_CHARS, "excerpt_chars": policy.MAX_EXCERPT,
            "evidence_per_group": repeats.MAX_EVIDENCE,
            "max_texts": repeats.MAX_TEXTS, "max_occurrences": repeats.MAX_OCCURRENCES,
            "max_limit": repeats.MAX_LIMIT,
        },
        "counts": counts, "groups": cleaned["groups"], "count": len(cleaned["groups"]),
        "matched": result["matched"], "offset": offset, "next_offset": result["next_offset"],
        "labels": LABELS, "hints": _hints(counts, key, lane, run_id, result), "notes": NOTES,
        "open": "aitopsy show <span_ref> --run <run_id> --project PROJECT --lane LANE",
    }
    if result.get("truncated"):
        out["truncated"] = result["truncated"]
    return out


__all__ = ["DEFAULT_LANE", "LABELS", "NOTES", "USAGE", "run_review_repeats"]
