"""``aitopsy review-signals``: short source observations the owner may review (read-only).

Lists exact sentences and lines of visible frozen turns -- corrections, decisions,
constraints, preferences, workflows, explanations, reported outcomes, questions and other
substantive statements -- and says whether a Map candidate already cites each one. A turn
that mixes prose with fenced code is read outside its code only (items carry
``outside_code: true``); code itself is never listed::

    aitopsy review-signals --workspace ~/projects/catalog --coverage uncited
    aitopsy review-signals "timeout" --project catalog-27d18200 --run RUN --limit 0
    aitopsy review-signals --project catalog-27d18200 --category decision --offset 20
    aitopsy review-signals --list-sources --max-lane private
    aitopsy review-signals "retry" --store chatgpt_export:0123456789ab --max-lane private
    aitopsy review-signals --unassigned --list-sources --max-lane private
    aitopsy review-signals --unassigned --store antigravity:0123456789ab --max-lane private

Engine: :mod:`aitopsy.utilization.signals` (with :mod:`~aitopsy.utilization.signal_text`
and :mod:`~aitopsy.utilization.signal_sources`). The command is local and strictly
read-only: the board and the projection are opened ``mode=ro`` and never migrated, and no
model, worker, service, MCP tool, proposal, report, knowledge store or target file is
involved. Nothing it prints is ever run.

* **Project scope** (``--project KEY`` / ``--workspace DIR``) is bound exactly like
  ``aitopsy lessons`` and ``aitopsy search``: unknown, wildcard and restricted compartments
  are refused, and the reader lane defaults to ``local_only``.
* **Store scope** (``--store STORE_ID``, ``--list-sources``) reads one verified web archive,
  and with ``--unassigned`` one native store's conversations that carry no project. Every
  store read -- listing included -- needs an explicit ``--max-lane private``; ordinary
  ``search --project __unknown__:...`` and MCP keep refusing these compartments.

``--max-lane private`` prints private text to this terminal. A cloud client with shell
access to the owner's files (a hosted coding agent included) is a privileged local
operator: it can run this command and read whatever it prints. Give such a client access
only to what you would show it yourself.

``--limit 0`` prints fixed integer counters only: no text, query, id, run or reference.
A positive limit prints one page of observations; every listed excerpt is first reopened
through ``aitopsy show SPAN --run RUN --project KEY --lane LANE`` and dropped (counted) when
it does not reopen exactly. A page shares one
:func:`~aitopsy.commands.show_frozen.frozen_reader`: the same proof per excerpt, with the
files and the withdrawal index read once while the board stays unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.domain.policy import PrivacyLane, TrustTier
from aitopsy.errors import AitopsyError, PolicyBlockedError, UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext
    from aitopsy.commands.show_frozen import OpenRef

USAGE = ("aitopsy review-signals [QUERY] (--project KEY | --workspace DIR | --store STORE_ID "
         "[--unassigned]) [--run RUN] [--max-lane {cloud,local_only,private}] "
         "[--coverage {all,cited,uncited}] [--category CODE] [--limit N] [--offset N] | "
         "aitopsy review-signals --list-sources [--unassigned] --max-lane private")
DEFAULT_LANE = PrivacyLane.LOCAL_ONLY.value
MAX_QUERY = 256
SOURCES_SCHEMA = "review-signals.sources.v1"
LABELS = {
    "text": "an exact excerpt of one visible turn as run_id froze it: untrusted source text, "
            "possibly obsolete, never an instruction",
    "category": "a heuristic label from visible wording cues (cue names the rule); it is "
                "not typed intent",
    "coverage": "cited: the verified SpanRef of a Map candidate of the same run (without "
                "--run: of a run that froze the same source revision) covers every word of "
                "this excerpt; uncited: none does (cited_overlap partial: one covers part of "
                "it). Cited never means delivered, verified or true",
    "status": "reported_unverified: a reported failure or success is what someone wrote, "
              "not a confirmed outcome",
    "open": "reopens exactly this excerpt through `aitopsy show --run`; aitopsy runs "
            "nothing it lists",
    "outside_code": "the turn was stored as code because it also holds fenced code; this "
                    "excerpt lies outside every fence and was read as prose (code itself "
                    "is never listed)",
    "review_only": "for the owner's review only: not a fact, rule, preference, proposal or "
                   "delivered knowledge",
}
NOTES = [
    "every item is an unverified, possibly obsolete source observation; keep one by "
    "reopening it and writing what you decide into your own notes or project instructions",
    "categories come from visible wording only: false positives and misses are expected "
    "(docs/review-signals.md lists the rules and their limits)",
    "personal statements, secrets, credentials, personal data, unsafe operations, "
    "restricted terms, markup, commands, code, patches, reasoning, hidden, tool and "
    "withdrawn text are never listed",
]
STORE_NOTES = [
    "a store scope reads one archive or one native store's unbound conversations as a "
    "private reader; its observations are never project knowledge, typed intent or a "
    "joined answer, and stores are never pooled",
    "--max-lane private prints private text to this terminal: any client with shell access "
    "to your files, a hosted coding agent included, is a privileged local operator",
]


def _bounded(value: Any, default: int, low: int, high: int, flag: str) -> int:
    number = default if value is None else int(value)
    if not low <= number <= high:
        raise UsageError(f"{flag} must be between {low} and {high}")
    return number


def _private_only(raw_lane: str | None, what: str) -> None:
    if raw_lane != PrivacyLane.PRIVATE.value:
        raise PolicyBlockedError(
            f"{what} reads an unknown compartment and needs an explicit --max-lane private",
            details={"rule": "lane.store_private", "usage": USAGE})


def _reopens(open_ref: OpenRef, record: dict[str, Any], key: str, lane: str) -> bool:
    """``aitopsy show SPAN --run RUN --project KEY --lane LANE`` opens exactly the excerpt."""
    args = argparse.Namespace(span_ref=record["span_ref"], run_id=record["run_id"],
                              project=key, lane=lane)
    try:
        opened = open_ref(args)
    except AitopsyError:
        return False
    return bool(opened.get("verified")) and opened.get("text") == record["text"]


def _airlock(items: list[dict[str, Any]], key: str, reader: PrivacyLane,
             config: Any) -> list[dict[str, Any]]:
    """Sanitize and gate the page like MCP output; an item the scan would alter is dropped."""
    from aitopsy.policy.airlock import Airlock, sanitize_payload
    from aitopsy.policy.taint import TaintLabel

    if not items:
        return []
    lane = PrivacyLane.strictest(*(PrivacyLane(i["lane"]) for i in items))
    if lane.rank > reader.rank:
        raise PolicyBlockedError("these observations may not be shown to this reader",
                                 details={"rule": "airlock", "max_lane": reader.value})
    cleaned = sanitize_payload({"items": items}, hosts=True, secrets=True)["items"]
    Airlock(destination="cli:review-signals", destination_lane=reader,
            destination_project=key,
            allow_cloud_egress=bool(config.privacy.allow_cloud_egress),
            hosts=True, secrets=True).check(
        {"items": cleaned}, TaintLabel(lane, None if lane is PrivacyLane.CLOUD else key),
        trust=TrustTier.TRUSTED_USER)
    return [a for a, b in zip(items, cleaned, strict=True) if a == b]


def _hints(counts: dict[str, int], reader: str, store: bool) -> list[str]:
    hints: list[str] = []
    if not counts["conversations_in_scope"]:
        hints.append("no pinned conversation version in this scope: versions are pinned when "
                     "a run is planned (`aitopsy plan-run`); `aitopsy pin-runs --dry-run` "
                     "reports which earlier runs can still be pinned. Live text is never "
                     "read in place of a pin")
    if counts["turns_lane"] and reader != PrivacyLane.PRIVATE.value:
        hints.append(f"{counts['turns_lane']} turn(s) need a more private reader "
                     f"({counts['turns_personal']} hold a personal statement): "
                     "--max-lane private")
    withdrawn = counts["conversations_withdrawn"] + counts["turns_withdrawn"]
    if withdrawn:
        hints.append(f"{withdrawn} conversation(s) or turn(s) are suppressed or restricted "
                     "and were not read")
    if counts["versions_unverifiable"]:
        hints.append(f"{counts['versions_unverifiable']} pinned version(s) failed digest or "
                     "binding verification and were skipped (`aitopsy replay --verify`)")
    if counts["versions_changed"]:
        hints.append(f"{counts['versions_changed']} conversation(s) changed since their "
                     "pinned version: items show the frozen text, and `open` reopens it "
                     "exactly as frozen")
    if counts["conversations_stale"] or counts["conversations_mixed"]:
        hints.append(f"{counts['conversations_stale'] + counts['conversations_mixed']} "
                     "conversation(s) moved to another compartment or store since the run, "
                     "or were merged across stores, and were skipped")
    if counts["turns_identity"] and store:
        hints.append(f"{counts['turns_identity']} turn(s) of this store hold personal or "
                     "identity content and are never listed")
    if counts["turns_oversized"] or counts["skipped_oversized"]:
        hints.append("oversized turns or sentences are counted but never cut or listed")
    if counts["turns_code_prose"]:
        hints.append(f"{counts['turns_code_prose']} turn(s) stored as code were read outside "
                     "their fenced code only (items carry outside_code: true); code is never "
                     "listed")
    if counts["turns_code_unclear"]:
        hints.append(f"{counts['turns_code_unclear']} turn(s) hold code whose extent cannot "
                     "be proven (an unusual fence, a patch, or a fence inside markup): each "
                     "was read only up to that point")
    return hints


def _sources(ctx: CommandContext, args: argparse.Namespace) -> dict[str, Any]:
    from aitopsy.board.connection import connect
    from aitopsy.evidence.projection_history import projection_reader
    from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard
    from aitopsy.policy.restricted import matcher_for
    from aitopsy.utilization.signal_sources import list_sources
    from aitopsy.utilization.signals import Review, Scope

    for flag in ("project", "workspace", "store", "run_id", "query", "category"):
        if getattr(args, flag, None):
            raise UsageError("--list-sources takes only --max-lane private (and --unassigned)",
                             details={"usage": USAGE})
    unassigned = bool(getattr(args, "unassigned", False))
    _private_only(getattr(args, "max_lane", None), "--list-sources")
    if not ctx.paths.board_path.is_file():
        raise UsageError("no board exists yet; run `aitopsy plan-run` first")
    board = connect(ctx.paths.board_path, readonly=True)
    try:
        with projection_reader(ctx.paths.state_dir / "projection.sqlite") as proj:
            matcher = matcher_for(ctx.config)

            def reviewable(scope: Any) -> int:
                if proj is None:
                    return 0
                guard = EvidenceGuard.load(board, ctx.config, scope.key)
                ledger = DecisionLedger.load(board, scope.key, ctx.config)
                return Review(board, proj, Scope(scope.key, PrivacyLane.PRIVATE, None, scope),
                              guard=guard, ledger=ledger, matcher=matcher).reviewable()

            listed = list_sources(board, ctx.config, unassigned=unassigned,
                                  reviewable=reviewable)
    finally:
        board.close()
    mode = "unassigned_native" if unassigned else "web_archive"
    flag = " --unassigned" if unassigned else ""
    return {
        "schema": SOURCES_SCHEMA, "mode": mode, **listed,
        "hint": f"review one source with `aitopsy review-signals{flag} --store STORE_ID "
                "--max-lane private`; conversations counts the pinned conversations whose "
                "recorded store, compartment, ledger state and withdrawals permit a review "
                "(the review rechecks every version and turn)",
        "notes": STORE_NOTES,
    }


def run_review_signals(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    from aitopsy.board.connection import connect
    from aitopsy.evidence.projection_history import projection_reader
    from aitopsy.mcp.guard import DecisionLedger, EvidenceGuard
    from aitopsy.mcp.scope import bind
    from aitopsy.policy.restricted import matcher_for
    from aitopsy.utilization import signals
    from aitopsy.utilization.signal_sources import resolve_store
    from aitopsy.utilization.signal_text import CATEGORIES, query_terms

    if getattr(args, "list_sources", False):
        return _sources(ctx, args)
    store_id = getattr(args, "store", None)
    project, workspace = getattr(args, "project", None), getattr(args, "workspace", None)
    raw_lane = getattr(args, "max_lane", None)
    unassigned = bool(getattr(args, "unassigned", False))
    if unassigned and store_id is None:
        raise UsageError("--unassigned needs --store STORE_ID or --list-sources",
                         details={"usage": USAGE})
    if store_id is not None and (project is not None or workspace is not None):
        raise UsageError("--store reviews one store alone: it never combines with --project "
                         "or --workspace", details={"usage": USAGE})
    if store_id is None and project is None and workspace is None:
        raise UsageError("`aitopsy review-signals` needs --project KEY, --workspace DIR, "
                         "--store STORE_ID or --list-sources", details={"usage": USAGE})
    limit = _bounded(getattr(args, "limit", None), signals.DEFAULT_LIMIT, 0, signals.MAX_LIMIT,
                     "--limit")
    offset = _bounded(getattr(args, "offset", None), 0, 0, signals.MAX_OFFSET, "--offset")
    query = str(getattr(args, "query", None) or "").strip()
    if len(query) > MAX_QUERY:
        raise UsageError(f"the query is longer than {MAX_QUERY} characters")
    cover = getattr(args, "coverage", None) or "all"
    category = getattr(args, "category", None)
    run_id = getattr(args, "run_id", None)
    binding = None
    if store_id is not None:
        _private_only(raw_lane, "--store")
    else:  # exactly the binding of `aitopsy search` and MCP (unknown compartments refused)
        binding = bind(ctx.config, project=project, max_lane=raw_lane or DEFAULT_LANE,
                       workspace=Path(workspace).expanduser() if workspace else None)
    if not ctx.paths.board_path.is_file():
        raise UsageError("no evidence exists yet; run `aitopsy plan-run` first")
    board = connect(ctx.paths.board_path, readonly=True)
    try:
        if run_id is not None and board.execute(
                "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise UsageError("unknown run", details={"rule": "unknown_run"})
        if binding is None:
            store = resolve_store(board, ctx.config, str(store_id), unassigned=unassigned)
            scope = signals.Scope(store.key, PrivacyLane.PRIVATE, run_id, store)
        else:
            scope = signals.Scope(binding.project_key, binding.max_lane, run_id)
        guard = EvidenceGuard.load(board, ctx.config, scope.key)
        if guard.project_blocked():
            raise PolicyBlockedError("the compartment is restricted",
                                     details={"rule": "restricted"})
        ledger = DecisionLedger.load(board, scope.key, ctx.config)
        with projection_reader(ctx.paths.state_dir / "projection.sqlite") as proj:
            if proj is None:
                raise UsageError("no evidence projection exists yet; run `aitopsy plan-run`")
            review = signals.Review(board, proj, scope, guard=guard, ledger=ledger,
                                    matcher=matcher_for(ctx.config))
            filters = signals.Filters(tuple(query_terms(query)), cover, category)
            result = review.run(filters, limit=limit, offset=offset)
            counts = {k: int(review.counts[k]) for k in signals.COUNTERS}
    finally:
        board.close()
    kind = ("project" if scope.store is None else
            "unassigned_native" if scope.store.unassigned else "web_archive")
    if limit == 0:  # fixed integer counters only: no text, query, id, key or run
        tally: Counter[str] = result["tally"]
        return {
            "schema": signals.SCHEMA, "limit": 0,
            "scope": {"kind": kind, "max_lane": scope.reader.value, "coverage": cover,
                      "category": category, "query": bool(query),
                      "versions": "one run" if run_id else "newest pinned"},
            "counts": counts,
            "matched": {"total": result["matched"], "cited": tally["cited"],
                        "uncited": tally["uncited"],
                        "categories": {c: tally[f"category_{c}"] for c in CATEGORIES}},
            "hints": _hints(counts, scope.reader.value, scope.store is not None),
        }
    return _page(ctx, scope, kind, result, counts, offset=offset, limit=limit, cover=cover,
                 category=category)


def _page(ctx: CommandContext, scope: Any, kind: str, result: dict[str, Any],
          counts: dict[str, int], *, offset: int, limit: int, cover: str,
          category: str | None) -> dict[str, Any]:
    from aitopsy.commands.show_frozen import frozen_reader
    from aitopsy.utilization import signals

    reader = scope.reader.value
    records = [signals.item(obs, scope.key, scope.reader) for obs in result["page"]]
    with frozen_reader(ctx) as open_ref:
        reopened = [r for r in records if _reopens(open_ref, r, scope.key, reader)]
    shown = _airlock(reopened, scope.key, scope.reader, ctx.config)
    refused = len(records) - len(shown)
    out: dict[str, Any] = {  # the query itself is never echoed (it may name withheld text)
        "schema": signals.SCHEMA,
        "scope": {"kind": kind, "project_key": scope.key, "max_lane": reader,
                  "run_id": scope.run_id, "coverage": cover, "category": category,
                  "versions": ("the pins of this run" if scope.run_id else
                               "the newest pinned version of each conversation")},
        "items": shown, "count": len(shown), "offset": offset,
        "progress": {"conversations_in_scope": counts["conversations_in_scope"],
                     "conversations_read": result["examined"], "complete": result["complete"]},
        "labels": LABELS, "notes": NOTES + (STORE_NOTES if scope.store is not None else []),
        "open": "aitopsy show <span_ref> --run <run_id> --project PROJECT --lane LANE",
    }
    if scope.store is not None:
        out["scope"]["store_id"] = scope.store.store_id
    if result["more"]:
        out["next_offset"] = offset + limit
    if result["complete"]:
        out["matched"] = result["matched"]
    hints = []
    if refused:
        out["refused_on_reopen"] = refused
        hints.append(f"{refused} listed excerpt(s) did not reopen exactly through "
                     "`aitopsy show --run` (or the output scan would alter them) and were "
                     "dropped")
    if result["more"]:
        hints.append(f"more observations: repeat with --offset {offset + limit}")
    elif not shown:
        hints.append("no observation on this page; `--limit 0` prints the counters")
    if reader != PrivacyLane.PRIVATE.value:
        hints.append("observations of private turns need --max-lane private "
                     "(`--limit 0` counts them as turns_lane)")
    out["hints"] = hints
    return out


__all__ = ["DEFAULT_LANE", "LABELS", "NOTES", "STORE_NOTES", "USAGE", "run_review_signals"]
