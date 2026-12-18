"""``aitopsy search``: project-scoped, read-only search with verifiable citations.

The CLI runs the exact engine behind the MCP tool ``aitopsy_search_local``
(:mod:`aitopsy.mcp.search`) under the exact MCP binding rules::

    aitopsy search "pool timeout" --workspace ~/projects/alpha
    aitopsy search "pool timeout" --project alpha-2107c5b8 --max-lane private --limit 5
    aitopsy search "pool timeout" --project alpha-2107c5b8 --offset 10
    aitopsy search --browse --workspace ~/projects/alpha --kind workflow
    aitopsy search --browse --project alpha-2107c5b8 --bucket infra_ops --limit 0
    aitopsy search --list-projects
    aitopsy search --list-projects --with-evidence --max-lane private

* ``--workspace DIR`` derives the project key from the Git worktree that contains DIR (the
  same key chat sessions started in that checkout carry); ``--project KEY`` names it
  directly; when both are given they must agree. ``--list-projects`` prints the keys this
  board knows, without any content; ``--with-evidence`` keeps only the projects in which
  this reader can open a conversation, a current note or a canonical document
  (:mod:`aitopsy.mcp.project_menu`).
* ``--browse`` lists the bound project's current, verified chat knowledge without a query,
  most recent first, optionally of one compiled ``--kind`` and/or one configured
  ``--bucket`` (:mod:`aitopsy.mcp.browse`). Its ``--offset`` counts browse *positions*,
  not results; ``--limit 0`` prints aggregate counts by kind and bucket only.
* The reader lane defaults to ``local_only`` (a terminal on this machine); ``private`` must
  be asked for explicitly, and ``cloud`` results are gated by
  ``[privacy].allow_cloud_egress`` exactly as over MCP. Output is sanitized like MCP output.
* Every database is opened read-only. Nothing is created, migrated or written.
* Results come in pages: ``--offset N`` continues where ``next_offset`` says. A bound that
  was reached (documents examined, matches ranked, answers verified, raw rows scanned) is
  named in ``hints`` instead of silently hiding answers.

Open a citation with ``aitopsy show <span_ref>`` (chat evidence) or
``aitopsy show canonical:<doc_key>@<blob>`` (a reviewed canonical document). A knowledge
answer lists ``citation_runs``: ``aitopsy show <span_ref> --run <run> --project <key>``
reopens exactly the version that run froze, even after the chat itself changed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.domain.artifact import ArtifactKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError, UsageError
from aitopsy.mcp.browse import MAX_POSITION, Page, browse_counts, browse_page
from aitopsy.mcp.knowledge import local_stores
from aitopsy.mcp.project_menu import COUNTED, evidence_projects
from aitopsy.mcp.scope import Binding, bind
from aitopsy.mcp.search import present
from aitopsy.mcp.search import run_search as engine
from aitopsy.mcp.server import open_context
from aitopsy.mcp.tools import (
    MAX_LIMIT,
    MAX_OFFSET,
    MAX_QUERY,
    ToolContext,
    ToolUnavailable,
    guard_output,
)
from aitopsy.policy.restricted import matcher_for
from aitopsy.policy.taint import is_unknown_compartment

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

DEFAULT_LANE = PrivacyLane.LOCAL_ONLY.value
KINDS = tuple(kind.value for kind in ArtifactKind)
_LANES = "{cloud,local_only,private}"
USAGE = (f"aitopsy search QUERY (--project KEY | --workspace DIR) [--max-lane {_LANES}] "
         "[--limit N] [--offset N] | "
         "aitopsy search --browse (--project KEY | --workspace DIR) [--kind KIND] "
         f"[--bucket BUCKET] [--max-lane {_LANES}] [--limit N] [--offset N] | "
         f"aitopsy search --list-projects [--with-evidence [--max-lane {_LANES}]]")
COUNTS = ("verified current notes this reader can open with --browse (the same lane, scope, "
          "withdrawals and local-copy proof, and the same --kind/--bucket filters), by compiled "
          "kind and recorded bucket; unlabeled counts notes stored without a bucket")
_TRUNCATED = {
    "eligible": "more knowledge documents exist than one query examines; narrow the query",
    "ranked": "more documents matched than one query ranks; add a more specific word",
    "verify": "the per-query verification budget was reached; narrow the query",
    "canonical": "more canonical documents exist than one query reads",
    "raw_chat": "raw chat beyond the first matching rows was not scanned",
    "next_reply": "the lookup reached its limit for recorded replies to this question",
}


def list_projects(ctx: CommandContext) -> dict[str, Any]:
    """Project keys known to the board with evidence/knowledge counts (no content)."""
    path = ctx.paths.board_path
    if not path.is_file():
        raise UsageError("no board exists yet; run `aitopsy plan-run` and `aitopsy run` first")
    matcher = matcher_for(ctx.config)
    conn = connect(path, readonly=True)
    try:
        def table(name: str) -> bool:
            return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                                (name,)).fetchone() is not None

        projects: dict[str, dict[str, int]] = {}

        def add(sql: str, field: str) -> None:
            for key, count in conn.execute(sql):
                if not key or is_unknown_compartment(str(key)) or matcher.match_key(str(key)):
                    continue
                projects.setdefault(str(key), {"conversations": 0, "knowledge": 0,
                                               "canonical_docs": 0})[field] = int(count)

        add("SELECT project_key, COUNT(*) FROM conversations GROUP BY project_key",
            "conversations")
        add("SELECT project_key, COUNT(*) FROM artifacts WHERE status IN ('VERIFIED', "
            "'PUBLISHED') GROUP BY project_key", "knowledge")
        if table("canonical_docs") and any(
            r[1] == "project_key" for r in conn.execute("PRAGMA table_info(canonical_docs)")
        ):
            add("SELECT project_key, COUNT(*) FROM canonical_docs WHERE status = 'SYNCED' "
                "GROUP BY project_key", "canonical_docs")
    finally:
        conn.close()
    rows = [{"project_key": k, **v} for k, v in sorted(projects.items())]
    return {"projects": rows, "count": len(rows),
            "hint": "pass one key to `aitopsy search QUERY --project KEY`, or use "
                    "`--workspace DIR` inside a checkout"}


def _hints(info: dict[str, Any], stores: tuple[Any, ...], count: int) -> list[str]:
    hints: list[str] = []
    if info.get("legacy_canonical"):
        hints.append(f"{info['legacy_canonical']} canonical document(s) were synced before "
                     "exact project scope was recorded; run `aitopsy federate-specs` once to "
                     "refresh them")
    if not any(Path(s.path).exists() for s in stores):
        hints.append("no local knowledge base exists yet; complete a run and `aitopsy sync` "
                     "(default: the Markdown vault under the state directory)")
    withheld = info.get("withheld") or {}
    if withheld:
        parts = ", ".join(f"{n} {reason}" for reason, n in withheld.items())
        hints.append(f"withheld from answers: {parts} (outdated copies await `aitopsy sync`; "
                     "historical knowledge was superseded by a later decision; an edited local "
                     "copy is never served as synced knowledge; an unverified canonical copy "
                     "needs `aitopsy federate-specs`)")
    notes = info.get("notes") or {}
    if notes.get("regraded"):
        hints.append(f"{notes['regraded']} answer label(s) from an older release claimed more "
                     "than the evidence shows and are shown at their verified tier; "
                     "`aitopsy re-envelope` refreshes the stored copies")
    if notes.get("vault_index_unavailable"):
        hints.append("the Markdown vault index is missing or unreadable; notes were checked "
                     "against the board at their default paths")
    for reason in dict.fromkeys(info.get("truncated") or ()):
        hints.append(f"truncated: {_TRUNCATED.get(reason, reason)}")
    if info.get("next_offset") is not None:
        hints.append(f"more results: repeat with --offset {info['next_offset']}")
    if not count:
        hints.append("no results; check the project key with `aitopsy search --list-projects`")
    return hints


def _given(args: argparse.Namespace, name: str) -> bool:
    return getattr(args, name, None) is not None


def _mode(args: argparse.Namespace) -> str:
    """``query``, ``browse``, ``list`` or ``menu``; every incompatible combination is refused."""
    browse = bool(getattr(args, "browse", False))
    listing = bool(getattr(args, "list_projects", False))
    menu = bool(getattr(args, "with_evidence", False))
    filters = [f"--{name}" for name in ("kind", "bucket") if _given(args, name)]
    usage = {"usage": USAGE}
    if menu and not listing:
        raise UsageError("--with-evidence only applies to --list-projects", details=usage)
    if filters and not browse:
        raise UsageError(f"{' and '.join(filters)} only apply to --browse", details=usage)
    if browse and listing:
        raise UsageError("--browse and --list-projects cannot be combined", details=usage)
    if menu:
        extra = [flag for flag, name in (("QUERY", "query"), ("--project", "project"),
                                         ("--workspace", "workspace")) if _given(args, name)]
        if extra:
            raise UsageError("--list-projects --with-evidence lists every project; drop "
                             + ", ".join(extra), details=usage)
        return "menu"
    if listing:
        return "list"  # unchanged: any other argument is ignored, as before
    if browse:
        if _given(args, "query"):
            raise UsageError("--browse takes no QUERY: it lists the current notes of one "
                             "project (narrow them with --kind and --bucket)", details=usage)
        return "browse"
    return "query"


def _kind(value: str | None) -> str | None:
    if value is None:
        return None
    kind = value.strip()
    if kind not in KINDS:
        hint = " (a preference is compiled as memory_map)" if kind == "preference" else ""
        raise UsageError(f"--kind must be one of {', '.join(KINDS)}{hint}",
                         details={"kinds": list(KINDS)})
    return kind


def _bucket(ctx: CommandContext, value: str | None) -> str | None:
    if value is None:
        return None
    bucket = value.strip()
    configured = [str(b) for b in ctx.config.privacy.buckets]
    if bucket not in configured:
        raise UsageError("--bucket must name a configured bucket ([privacy].buckets)",
                         details={"buckets": configured})
    return bucket


def _close(tool: ToolContext) -> None:
    for conn in (tool.board, tool.projection):
        if conn is not None:
            conn.close()


def _guarded(tool: ToolContext, payload: dict[str, Any], lane: PrivacyLane,
             binding: Binding) -> dict[str, Any]:
    try:
        return guard_output(tool, payload, lane)
    except ToolUnavailable as exc:
        raise PolicyBlockedError(
            "these results may not be shown under the current lane policy",
            details={"rule": "airlock", "max_lane": binding.max_lane.value},
        ) from exc


def _browse_hints(page: Page, stores: tuple[Any, ...], count: int, offset: int) -> list[str]:
    hints: list[str] = []
    if page.unverifiable:
        hints.append("the evidence projection (projection.sqlite) is missing or unreadable, so "
                     "no answer can be proven; run `aitopsy doctor`")
    if not any(Path(s.path).exists() for s in stores):
        hints.append("no local knowledge base exists yet; complete a run and `aitopsy sync` "
                     "(default: the Markdown vault under the state directory)")
    if page.withheld:
        parts = ", ".join(f"{n} {reason}" for reason, n in page.withheld.items())
        hints.append(f"skipped on this page: {parts} (an outdated copy awaits `aitopsy sync`; "
                     "an edited local copy is never served as synced knowledge)")
    if page.notes.get("regraded"):
        hints.append(f"{page.notes['regraded']} answer label(s) from an older release claimed "
                     "more than the evidence shows and are shown at their verified tier; "
                     "`aitopsy re-envelope` refreshes the stored copies")
    if page.notes.get("vault_index_unavailable"):
        hints.append("the Markdown vault index is missing or unreadable; notes were checked "
                     "against the board at their default paths")
    if "verify" in page.truncated:
        hints.append("this page reached its verification budget before it was full; continue "
                     f"with --offset {page.next_offset}")
    elif page.next_offset is not None:
        hints.append(f"more notes: repeat with --offset {page.next_offset} (a browse position, "
                     "not a count of results)")
    if not count and page.next_offset is None and offset:
        hints.append(f"no current notes at or after position {offset}; start again from "
                     "--offset 0")
    elif not count and page.next_offset is None:
        hints.append("no current notes for this project, lane and filters; "
                     "`aitopsy search --list-projects --with-evidence` lists projects with "
                     "something to open")
    return hints


def _counts(tool: ToolContext, binding: Binding, kind: str | None,
            bucket: str | None) -> dict[str, Any]:
    """``--limit 0``: aggregate counts only (no project key, ids, names or excerpts)."""
    counts = browse_counts(tool, kind=kind, bucket=bucket)
    kinds: Counter[str] = Counter()
    buckets: Counter[str] = Counter()
    for (k, b), n in counts.groups.items():
        kinds[k] += n
        if b is not None:
            buckets[b] += n
    groups = sorted(counts.groups.items(), key=lambda i: (i[0][0], i[0][1] is not None,
                                                          i[0][1] or ""))
    payload = {"limit": 0, "max_lane": binding.max_lane.value, "total": counts.total,
               "kinds": dict(sorted(kinds.items())), "buckets": dict(sorted(buckets.items())),
               "unlabeled": counts.total - sum(buckets.values()),
               "groups": [{"kind": k, "bucket": b, "count": n} for (k, b), n in groups],
               "counted": COUNTS}
    return _guarded(tool, payload, counts.lane or PrivacyLane.CLOUD, binding)


def run_browse(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """``search --browse``: one page of current verified notes, or ``--limit 0`` counts."""
    kind, bucket = _kind(getattr(args, "kind", None)), _bucket(ctx, getattr(args, "bucket", None))
    limit = int(args.limit) if _given(args, "limit") else 10
    if not 0 <= limit <= MAX_LIMIT:
        raise UsageError(f"--limit must be between 0 and {MAX_LIMIT} with --browse "
                         "(0 prints counts only)")
    offset = int(getattr(args, "offset", None) or 0)
    if not 0 <= offset <= MAX_POSITION:
        raise UsageError(f"--offset must be between 0 and {MAX_POSITION}")
    if limit == 0 and offset:
        raise UsageError("--limit 0 counts every note; it takes no --offset")
    if not _given(args, "project") and not _given(args, "workspace"):
        raise UsageError("--browse needs --project KEY or --workspace DIR (see `aitopsy search "
                         "--list-projects --with-evidence`)", details={"usage": USAGE})
    workspace = getattr(args, "workspace", None)
    binding = bind(ctx.config, project=getattr(args, "project", None),
                   max_lane=getattr(args, "max_lane", None) or DEFAULT_LANE,
                   workspace=Path(workspace).expanduser() if workspace else None)
    tool = open_context(binding, ctx.paths, ctx.config)
    try:
        if tool.board is None:
            raise UsageError("no evidence exists yet; run `aitopsy plan-run` and "
                             "`aitopsy run` first")
        if limit == 0:
            return _counts(tool, binding, kind, bucket)
        page = browse_page(tool, kind=kind, bucket=bucket, limit=limit, offset=offset)
        results = present(page.hits, "")
        lane = (PrivacyLane.strictest(*(h["lane"] for h in page.hits)) if page.hits
                else PrivacyLane.CLOUD)
        cleaned = _guarded(tool, {"results": results}, lane, binding)
    finally:
        _close(tool)
    out: dict[str, Any] = {
        "project_key": binding.project_key, "max_lane": binding.max_lane.value,
        "results": cleaned["results"], "count": len(cleaned["results"]), "offset": offset,
        "hints": _browse_hints(page, tool.stores, len(results), offset),
        "open": "aitopsy show <span_ref or a citation>; a citation listed in citation_runs "
                "reopens the version its run froze: aitopsy show <citation> --run "
                f"<citation_runs[citation]> --project {binding.project_key}",
    }
    if page.next_offset is not None:
        out["next_offset"] = page.next_offset
    if page.truncated:
        out["truncated"] = sorted(set(page.truncated))
    return out


def run_project_menu(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """``search --list-projects --with-evidence``: projects this reader can open something in."""
    lane = PrivacyLane(getattr(args, "max_lane", None) or DEFAULT_LANE)
    if lane is PrivacyLane.CLOUD and not ctx.config.privacy.allow_cloud_egress:
        raise PolicyBlockedError("a cloud reader needs [privacy].allow_cloud_egress = true",
                                 details={"rule": "airlock.cloud_disabled", "max_lane": "cloud"})
    path = ctx.paths.board_path
    if not path.is_file():
        raise UsageError("no board exists yet; run `aitopsy plan-run` and `aitopsy run` first")
    board = connect(path, readonly=True)
    projection = None
    try:
        source = ctx.paths.state_dir / "projection.sqlite"
        if source.is_file():
            try:
                projection = connect(source, readonly=True)
            except AitopsyError:
                projection = None  # unreadable: no conversation can be proven visible
        rows = evidence_projects(board, projection, ctx.config, ctx.paths,
                                 local_stores(ctx.paths, ctx.config), lane)
    finally:
        board.close()
        if projection is not None:
            projection.close()
    return {"projects": rows, "count": len(rows), "max_lane": lane.value,
            "with_evidence": True, "counted": COUNTED,
            "hint": "pass one key to `aitopsy search --browse --project KEY` or `aitopsy search "
                    "QUERY --project KEY` with the same --max-lane"}


def run_search(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    mode = _mode(args)
    if mode == "list":
        return list_projects(ctx)
    if mode == "menu":
        return run_project_menu(args, ctx)
    if mode == "browse":
        return run_browse(args, ctx)
    query = str(getattr(args, "query", None) or "").strip()
    if not query:
        raise UsageError("`aitopsy search` needs a QUERY (or --list-projects)",
                         details={"usage": USAGE})
    if len(query) > MAX_QUERY:
        raise UsageError(f"the query is longer than {MAX_QUERY} characters")
    limit = int(getattr(args, "limit", None) or 10)
    if not 1 <= limit <= MAX_LIMIT:
        raise UsageError(f"--limit must be between 1 and {MAX_LIMIT}")
    offset = int(getattr(args, "offset", None) or 0)
    if not 0 <= offset <= MAX_OFFSET:
        raise UsageError(f"--offset must be between 0 and {MAX_OFFSET}")
    workspace = getattr(args, "workspace", None)
    binding = bind(ctx.config, project=getattr(args, "project", None),
                   max_lane=getattr(args, "max_lane", None) or DEFAULT_LANE,
                   workspace=Path(workspace).expanduser() if workspace else None)
    tool = open_context(binding, ctx.paths, ctx.config)
    try:
        if tool.board is None and tool.projection is None:
            raise UsageError("no evidence exists yet; run `aitopsy plan-run` and "
                             "`aitopsy run` first")
        hits, info = engine(tool, query, limit, offset)
        results = present(hits, query)
        lane = PrivacyLane.strictest(*(h["lane"] for h in hits)) if hits else PrivacyLane.CLOUD
        try:
            cleaned = guard_output(tool, {"results": results}, lane)
        except ToolUnavailable as exc:
            raise PolicyBlockedError(
                "these results may not be shown under the current lane policy",
                details={"rule": "airlock", "max_lane": binding.max_lane.value},
            ) from exc
    finally:
        for conn in (tool.board, tool.projection):
            if conn is not None:
                conn.close()
    out = {  # the query itself is not echoed: it may name what a reader may not see
        "project_key": binding.project_key,
        "max_lane": binding.max_lane.value, "results": cleaned["results"],
        "count": len(cleaned["results"]), "offset": offset,
        "hints": _hints(info, tool.stores, len(results)),
        "open": "aitopsy show <span_ref or canonical citation>; for a citation listed in "
                "citation_runs (its source may have changed since): aitopsy show <span_ref> "
                f"--run <citation_runs[span_ref]> --project {binding.project_key}",
    }
    if info.get("next_offset") is not None:
        out["next_offset"] = info["next_offset"]
    if info.get("truncated"):
        out["truncated"] = sorted(set(info["truncated"]))
    return out


__all__ = ["DEFAULT_LANE", "KINDS", "list_projects", "run_browse", "run_project_menu",
           "run_search"]
