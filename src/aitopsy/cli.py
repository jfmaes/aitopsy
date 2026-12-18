"""``aitopsy`` command-line spine.

Responsibilities:
* parse global flags (``--json``, ``--config``, ``--state-dir``), accepted both
  before and after the subcommand (``aitopsy next --json`` is the agent contract);
* load real command implementations from ``aitopsy.commands.register_commands``
  when present, and register structured placeholders for every planned command
  that is not implemented yet;
* map every :class:`AitopsyError` onto the frozen exit codes (0, 2, 3, 4, 5, 6);
* hand protocol commands (``mcp serve``) a raw stdio dispatch: they return their own
  exit code and never get a ``--json`` envelope on stdout (``--json`` is exit 2).

Handlers are registered with ``parser.set_defaults(handler=fn)`` where
``fn(args, ctx) -> dict`` and ``ctx`` is a :class:`CommandContext`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn, TextIO

from aitopsy import __version__
from aitopsy.config import AitopsyConfig, load_config
from aitopsy.errors import (
    AitopsyError,
    CommandNotImplementedError,
    ConfigError,
    ExitCode,
    UsageError,
    exit_code_for,
)
from aitopsy.paths import AppPaths, resolve_paths

Handler = Callable[[argparse.Namespace, "CommandContext"], dict[str, Any]]
ArgSpec = tuple[tuple[str, ...], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class CommandContext:
    paths: AppPaths
    config: AitopsyConfig
    json: bool


def _opt(*flags: str, **kwargs: Any) -> ArgSpec:
    return flags, kwargs


# Mirrors aitopsy.board.suppressions.REASONS (the spine must not import the board).
SUPPRESSION_REASONS = (
    "TIER0_COMPLIANCE", "PROJECT_STOPPED", "BIO_CORRECTION", "NOISE_COHORT", "OPERATOR_RETRACT",
)
# Mirrors aitopsy.utilization.signal_text.CATEGORIES (same reason).
SIGNAL_CATEGORIES = (
    "correction", "decision", "constraint", "preference", "workflow", "explanation",
    "reported_failure", "reported_success", "question", "technical_context", "other",
)


# Planned command surface (docs/SOFTWARE_PLAN.md section 2). Argument shapes are
# part of the contract so ``--help`` is accurate before implementations land.
PLANNED_COMMANDS: dict[str, tuple[str, tuple[ArgSpec, ...]]] = {
    "next": ("Show the current onboarding state and the next blocking decision.", ()),
    "answer": (
        "Record the user's answer to an onboarding question.",
        (_opt("question_id"), _opt("value")),
    ),
    "probe": ("Discover chat stores, hardware, and reachable model endpoints.", ()),
    "doctor": ("Diagnose environment, WAL safety, permissions, and sink health.", ()),
    "import-export": (
        "Stage and register an official web-app export archive.",
        (_opt("path"),),
    ),
    "plan-run": (
        "Copy chat sources into local snapshots and estimate work. Without --root, "
        "discovery includes your home and may include the Windows profile under WSL. "
        "Planning also reads the selected state's export inbox.",
        (
            _opt("--preset", choices=("fast", "balanced", "deep"), default="balanced"),
            _opt(
                "--budget",
                type=int,
                default=None,
                metavar="TOKENS",
                help="token budget; overflow units are deferred (EXCLUDED_BUDGET_DEFERRED)",
            ),
        ),
    ),
    "run": (
        "Execute a frozen plan or check for new and changed conversations.",
        (
            _opt("--plan", dest="plan_id"),
            _opt("--resume", action="store_true",
                 help="resume a run. With no --plan after completion, run an incremental check"),
            _opt("--pilot", action="store_true", help="map a small stratified pilot sample only"),
            _opt("--incremental", action="store_true",
                 help="process changes since the last committed scan. Without a prior "
                      "scope this can snapshot home profiles. Delivery requires sync"),
            _opt("--store", dest="store", default=None, metavar="ID",
                 help="limit an --incremental run to one store"),
        ),
    ),
    "work": (
        "Pull-queue interface for external workers (claim / submit / release).",
        (
            _opt("action", choices=("claim", "submit", "release")),
            _opt("lease_id", nargs="?"),
            _opt("file", nargs="?"),
            _opt("--run", dest="run_id", default=None, help="claim only from this run"),
            _opt(
                "--out",
                default=None,
                metavar="PATH",
                help="write the claimed pack to PATH (0600); stdout gets lease metadata only",
            ),
        ),
    ),
    "show": (
        "Resolve a SpanRef (or a canonical:<doc>@<blob> citation) to verified source text; "
        "--run ID --project KEY reopens the version a run froze after its source changed.",
        (_opt("span_ref"),),
    ),
    "search": (
        "Search one project's synced knowledge, canonical docs and chat evidence, or browse "
        "its current verified notes without a query (read-only).",
        (
            _opt("query", nargs="?", default=None),
            _opt("--project", default=None, metavar="KEY",
                 help="exact project key (see --list-projects)"),
            _opt("--workspace", default=None, metavar="DIR",
                 help="derive the project key from the Git worktree containing DIR"),
            _opt("--max-lane", choices=("cloud", "local_only", "private"), default=None,
                 help="widest lane to show (default: local_only)"),
            _opt("--limit", type=int, default=10,
                 help="maximum results (1-25); with --browse, 0 prints counts only"),
            _opt("--offset", type=int, default=0,
                 help="skip this many results (see next_offset); with --browse, a position"),
            _opt("--list-projects", action="store_true",
                 help="list the project keys this board knows (no content)"),
            _opt("--with-evidence", action="store_true",
                 help="with --list-projects: only projects in which this reader (--max-lane) "
                      "can open a conversation, a current note or a canonical document"),
            _opt("--browse", action="store_true",
                 help="list the project's current verified notes, most recent first (no QUERY)"),
            _opt("--kind", default=None, metavar="KIND",
                 help="with --browse: only notes compiled as KIND (knowledge_doc, skill, "
                      "workflow, hook, rule, prompt_template, memory_map, config_patch)"),
            _opt("--bucket", default=None, metavar="BUCKET",
                 help="with --browse: only notes labeled with this configured bucket"),
        ),
    ),
    "audit-claims": (
        "Review chat evidence and literal mentions locally, without returning transcript text.",
        (
            _opt("--run", dest="run_id", help="run id (default: latest)"),
            _opt("--harness", help="inspect only this source harness"),
            _opt("--antigravity-root", action="append", metavar="BRAIN",
                 help="inspect current Antigravity transcripts instead of the board (repeatable)"),
            _opt("--before", metavar="TIME",
                 help="only native transcript events before an ISO timestamp with timezone"),
            _opt("--term", action="append", default=[], help="literal to count (repeatable)"),
            _opt("--limit", type=int, default=10, help="maximum active artifact ids per term"),
        ),
    ),
    "review-loss": (
        "Explain what a frozen run did not deliver, with verified visible leads and "
        "review-only paraphrase leads (read-only).",
        (
            _opt("--run", dest="run_id", default=None, metavar="ID",
                 help="run id (default: latest)"),
            _opt("--quarantine", action="store_true",
                 help="only count quarantined segments by failure and check, including the "
                      "initial sample (no examples or transcript access)"),
            _opt("--limit", type=int, default=None, metavar="N",
                 help="examples to list (default 20, max 200); 0 prints fixed counters only"),
            _opt("--offset", type=int, default=0, metavar="N",
                 help="skip this many examples (see next_offset)"),
        ),
    ),
    "lessons": (
        "List observed failure, change and re-run sequences of one project (read-only).",
        (
            _opt("query", nargs="?", default=None,
                 help="optional words every listed lesson must show"),
            _opt("--project", default=None, metavar="KEY",
                 help="exact project key (see --list-projects)"),
            _opt("--workspace", default=None, metavar="DIR",
                 help="derive the project key from the Git worktree containing DIR"),
            _opt("--max-lane", choices=("cloud", "local_only", "private"), default=None,
                 help="widest lane to show (default: local_only)"),
            _opt("--run", dest="run_id", default=None, metavar="ID",
                 help="only this run's pinned versions (default: newest per conversation)"),
            _opt("--status", default=None,
                 choices=("all", "confirmed", "regressed", "failed_attempt", "unverified",
                          "pass_without_change", "unresolved"),
                 help="only lessons with this outcome (default: all, confirmed first)"),
            _opt("--limit", type=int, default=None, metavar="N",
                 help="lessons per page (default 10, max 50)"),
            _opt("--offset", type=int, default=0, metavar="N",
                 help="skip this many lessons of the scan window (see next_offset)"),
            _opt("--scan-offset", type=int, default=0, metavar="N",
                 help="start the scan window at the N-th pinned conversation (see "
                      "next_scan_offset; exhaust next_offset first, then reset --offset to 0)"),
            _opt("--list-projects", action="store_true",
                 help="list the project keys this board knows (no content)"),
        ),
    ),
    "review-repeats": (
        "List exact user requests repeated across independent conversations of one project, "
        "for review only (read-only).",
        (
            _opt("query", nargs="?", default=None,
                 help="optional words every listed request must contain"),
            _opt("--project", default=None, metavar="KEY",
                 help="exact project key (see --list-projects)"),
            _opt("--workspace", default=None, metavar="DIR",
                 help="derive the project key from the Git worktree containing DIR"),
            _opt("--run", dest="run_id", default=None, metavar="ID",
                 help="only this run's pinned versions (default: newest per conversation)"),
            _opt("--max-lane", choices=("cloud", "local_only", "private"), default=None,
                 help="widest lane to show (default: local_only)"),
            _opt("--limit", type=int, default=None, metavar="N",
                 help="groups per page (default 10, max 50)"),
            _opt("--offset", type=int, default=0, help="skip this many groups (see next_offset)"),
            _opt("--list-projects", action="store_true",
                 help="list the project keys this board knows (no content)"),
        ),
    ),
    "review-signals": (
        "List short source observations of one project, one web archive or one native "
        "store's unbound chats, cited by the mapper or not, for owner review only (read-only).",
        (
            _opt("query", nargs="?", default=None,
                 help="optional words every listed observation must contain"),
            _opt("--project", default=None, metavar="KEY",
                 help="exact project key (see aitopsy search --list-projects)"),
            _opt("--workspace", default=None, metavar="DIR",
                 help="derive the project key from the Git worktree containing DIR"),
            _opt("--store", default=None, metavar="STORE_ID",
                 help="one web archive store from --list-sources (needs --max-lane private)"),
            _opt("--unassigned", action="store_true",
                 help="with --store or --list-sources: a native store's conversations that "
                      "carry no project (needs --max-lane private)"),
            _opt("--run", dest="run_id", default=None, metavar="ID",
                 help="only this run's pinned versions (default: newest per conversation)"),
            _opt("--max-lane", choices=("cloud", "local_only", "private"), default=None,
                 help="widest lane to show (default: local_only; stores need private)"),
            _opt("--coverage", choices=("all", "cited", "uncited"), default="all",
                 help="cited: a Map candidate covers the excerpt; uncited: none does"),
            _opt("--category", default=None, choices=SIGNAL_CATEGORIES,
                 help="only observations with this wording category"),
            _opt("--limit", type=int, default=None, metavar="N",
                 help="observations per page (default 20, max 100); 0 prints counters only"),
            _opt("--offset", type=int, default=0,
                 help="skip this many observations (see next_offset)"),
            _opt("--list-sources", action="store_true",
                 help="list eligible stores with opaque ids and counts (needs --max-lane "
                      "private)"),
        ),
    ),
    "report": (
        "Generate the utilization forensics report.",
        (_opt("--tier0", action="store_true"), _opt("--full", action="store_true")),
    ),
    "bench": (
        "Benchmark an inference backend and assign a capability tier.",
        (_opt("--canary", action="store_true"),),
    ),
    "proposals": (
        "List, show, or compact ranked QoL, skill, workflow, hook, and rule proposals.",
        (
            _opt("action", choices=("list", "show", "compact")),
            _opt("proposal_id", nargs="?"),
            _opt("--ranked", action="store_true"),
        ),
    ),
    "apply": (
        "Preview or journal-apply one consented proposal.",
        (
            _opt("--proposal", dest="proposal_id", required=True),
            _opt("--preview", action="store_true"),
            _opt("--commit", action="store_true"),
        ),
    ),
    "revert": ("Restore files changed by an applied proposal.", (_opt("journal_id"),)),
    "verify": (
        "Recompute coverage and safety invariants I1-I18.",
        (_opt("--level", choices=("quick", "all"), default="quick"),),
    ),
    "sync": (
        "Deliver verified documents from the outbox to configured sinks.",
        (_opt("--run", dest="run_id"), _opt("--retry", action="store_true")),
    ),
    "schedule": (
        "Generate or inspect schedule files. Host activation is separate.",
        (_opt("action", choices=("install", "uninstall", "status")),),
    ),
    "hook": (
        "Harness lifecycle hooks (session-end runs one incremental delta).",
        (
            _opt("action", choices=("session-end",)),
            _opt("--store", default=None, metavar="ID", help="limit the delta to one store"),
            _opt("--harness", default=None, metavar="ID", help="limit the delta to one harness"),
        ),
    ),
    "liveness": (
        "Check decisions/artifacts against the workspace git HEAD; retract stale ones.",
        (
            _opt("--workspace", default=None, metavar="DIR"),
            _opt("--run", dest="run_id", default=None, metavar="ID"),
            _opt("--retract-stale", action="store_true"),
        ),
    ),
    "interventions": (
        "List or evaluate applied interventions against observed sessions.",
        (
            _opt("action", choices=("list", "evaluate")),
            _opt("--intervention", dest="intervention_id", default=None, metavar="ID"),
        ),
    ),
    "mcp": (
        "Serve scoped knowledge to coding agents over MCP stdio (no --json).",
        (
            _opt("action", choices=("serve",)),
            _opt("--project", default=None, metavar="KEY"),
            _opt("--max-lane", choices=("cloud", "local_only", "private"), default=None),
            _opt("--workspace", default=None, metavar="DIR"),
        ),
    ),
    "replay": (
        "Re-verify (--verify) or re-fold (--refold) a completed run from frozen evidence.",
        (
            _opt("--verify", action="store_true"),
            _opt("--refold", action="store_true"),
            _opt("--run", dest="run_id", default=None, metavar="ID"),
        ),
    ),
    "suppress": (
        "Durably suppress decisions/artifacts/evidence and retract their deliveries.",
        (
            _opt("--ids", action="append", default=None, metavar="ID[,ID...]",
                 help="artifact or decision ids (repeatable, comma/space separated)"),
            _opt("--ids-file", default=None, metavar="PATH", help="one id per line (# comments)"),
            _opt("--conv-ids", action="append", default=None, metavar="CONV[,CONV...]",
                 help="suppress whole conversations as evidence"),
            _opt("--sql-conv-ids", default=None, metavar="SQL",
                 help="one read-only SELECT whose first column lists conversation ids"),
            _opt("--evidence", action="append", default=None, metavar="CONV:START-END",
                 help="suppress an inclusive turn range of one conversation"),
            _opt("--cohort", default="", metavar="NAME", help="free-form batch label"),
            _opt("--reason", default="OPERATOR_RETRACT", choices=SUPPRESSION_REASONS),
            _opt("--backfill-retracted", action="store_true",
                 help="tombstone RETRACTED artifacts that have no tombstone yet"),
            _opt("--no-cascade", action="store_true",
                 help="do not also suppress memory maps that cite suppressed evidence"),
            _opt("--re-envelope", action="store_true",
                 help="re-stamp every surviving artifact with provenance afterwards"),
            _opt("--rekind", action="store_true",
                 help="with --re-envelope: re-derive kinds (preference -> memory_map)"),
            _opt("--dry-run", action="store_true"),
        ),
    ),
    "re-envelope": (
        "Re-stamp compiled artifacts with 4-tier provenance and enqueue in-place updates.",
        (
            _opt("--run", dest="run_id", default=None, metavar="ID"),
            _opt("--ids", action="append", default=None, metavar="ID[,ID...]"),
            _opt("--rekind", action="store_true",
                 help="re-derive kinds from contributing candidates (preference -> memory_map)"),
            _opt("--dry-run", action="store_true"),
        ),
    ),
    "pin-runs": (
        "Freeze evidence pins for every run's unpinned conversations (before re-ingest).",
        (
            _opt("--run", dest="run_id", action="append", default=None, metavar="ID"),
            _opt("--dry-run", action="store_true"),
        ),
    ),
    "federate-specs": (
        "Federate committed canonical specs/brand docs into knowledge spaces (manifest-driven).",
        (
            _opt("--manifest", default=None, metavar="PATH",
                 help="federation manifest TOML (default: <config dir>/federation.toml)"),
            _opt("--only", action="append", default=None, metavar="DOC_KEY",
                 help="limit to these doc keys (repeatable)"),
            _opt("--dry-run", action="store_true",
                 help="plan + airlock only; never contacts a sink or writes the board"),
            _opt("--purge-missing", action="store_true",
                 help="purge synced docs that left the manifest or their repo"),
        ),
    ),
    "carry-withdrawals": (
        "Carry an older profile's withdrawals into a fresh planned profile before any work "
        "claim (preview unless --commit; prints counters only).",
        (
            _opt("--from-state", dest="from_state", required=True, metavar="DIR",
                 help="older state directory; only its blackboard.sqlite is read, sealed "
                      "read-only"),
            _opt("--commit", action="store_true",
                 help="record the previewed blocks in the target (needs an explicit "
                      "--state-dir)"),
        ),
    ),
    "transcripts": (
        "Write every admitted conversation as one Markdown file, open or hidden, and "
        "remove files that are no longer eligible. Reads the chat stores, never the board.",
        (
            _opt("--out", required=True, metavar="DIR",
                 help="output folder; open/ and hidden/ are created below it"),
            _opt("--hide-list", default=None, metavar="FILE",
                 help="what stays in hidden/: patterns of conversations, projects or "
                      "workspaces, and 'model: PATTERN' lines for models you run yourself "
                      "(default: DIR/hide.txt when it exists)"),
            _opt("--root", dest="roots", action="append", default=None, metavar="DIR",
                 help="read chat stores below DIR instead of your home (repeatable)"),
            _opt("--tz", dest="time_zone", default=None, metavar="ZONE",
                 help="time zone of the day files, e.g. Europe/Brussels (default: local)"),
            _opt("--machine", default=None, metavar="NAME",
                 help="name written into each file (default: this host's name)"),
            _opt("--source", dest="sources", action="append", default=None, metavar="NAME",
                 help="limit export to these source adapters (repeatable; default: all harnesses)"),
            _opt("--isolated", choices=("skip", "hidden", "open"), default=None,
                 help="conversations of excluded or restricted workspaces: not written "
                      "(default: [transcripts].isolated or skip), kept in hidden/, or "
                      "placed in open/ unless hidden by model, /private, or hide rules"),
            _opt("--unknown-workspace", dest="unknown_workspace",
                 choices=("skip", "hidden", "open"), default=None,
                 help="conversations with no workspace on record (e.g. web exports): "
                      "skip, hidden, or open (default: [transcripts].unknown_workspace "
                      "or --isolated)"),
            _opt("--tool-paths", dest="tool_paths",
                 choices=("skip", "hidden", "open"), default=None,
                 help="ordinary-workspace conversations whose tool calls touched an "
                      "excluded or restricted path: skip, hidden, or open (default: "
                      "[transcripts].tool_paths or --isolated)"),
            _opt("--detail", choices=("prose", "full"), default=None,
                 help="export detail: prose (default: [transcripts].detail or prose) or "
                      "full (also export sanitized reasoning traces and tool I/O)"),
        ),
    ),
    "transcripts-mcp": (
        "Serve an exported transcript lane (e.g. open/) over read-only Streamable HTTP "
        "or stdio MCP (list_days, search_transcripts, read_transcript, query_events, "
        "summarize_telemetry).",
        (
            _opt("--root", required=True, metavar="DIR",
                 help="lane directory to serve (typically <out>/open; never point at hidden/)"),
            _opt("--host", default="127.0.0.1",
                 help="HTTP bind host (default: 127.0.0.1)"),
            _opt("--port", type=int, default=8110,
                 help="HTTP bind port (default: 8110)"),
            _opt("--cf-access-config", default=None, metavar="FILE",
                 help="Cloudflare Access JSON (team_domain, audience, email, hostname; "
                      "default: ~/.config/aitopsy/cf-access.json)"),
            _opt("--allowed-host", dest="allowed_hosts", action="append", default=None,
                 metavar="HOST",
                 help="additional Host/Origin hostname accepted beyond loopback (repeatable)"),
            _opt("--stdio", action="store_true",
                 help="speak newline-delimited JSON-RPC over stdio instead of HTTP"),
            _opt("--allow-unauthenticated-loopback", action="store_true",
                 help="allow HTTP without Cloudflare Access JWT on loopback only (for local dev)"),
        ),
    ),
    "adapter": (
        "List, scaffold (init NAME --kind), or verify third-party adapters.",
        (
            _opt("action", choices=("list", "init", "verify")),
            _opt("target", nargs="?", default=None, metavar="NAME|ADAPTER_ID"),
            _opt("--kind", choices=("source", "sink"), default=None),
            _opt("--dir", dest="dir", default=None, metavar="DIR"),
            _opt("--roots", dest="roots", action="append", default=None, metavar="DIR"),
        ),
    ),
}


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that raises :class:`UsageError` instead of exiting."""

    def error(self, message: str) -> NoReturn:
        raise UsageError(message, details={"usage": self.format_usage().strip()})


def _add_common(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS keeps subcommand-level flags from clobbering root-level values.
    existing = parser._option_string_actions  # stable argparse attribute
    if "--json" not in existing:
        parser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="emit machine-readable JSON on stdout",
        )
    if "--config" not in existing:
        parser.add_argument("--config", default=argparse.SUPPRESS, help="path to config.toml")
    if "--state-dir" not in existing:
        parser.add_argument("--state-dir", default=argparse.SUPPRESS,
                            help="local state directory (plan-run --root selects sources)")


def _placeholder(name: str) -> Handler:
    def handler(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
        raise CommandNotImplementedError(
            f"`aitopsy {name}` is planned but not implemented in this build",
            details={"command": name, "version": __version__, "status": "planned"},
        )

    return handler


def _register_placeholders(subparsers: Any, skip: set[str]) -> None:
    for name, (help_text, specs) in PLANNED_COMMANDS.items():
        if name in skip:
            continue
        parser = subparsers.add_parser(name, help=help_text, description=help_text)
        for flags, kwargs in specs:
            parser.add_argument(*flags, **kwargs)
        parser.set_defaults(handler=_placeholder(name))


def _register_external(subparsers: Any) -> None:
    try:
        module = importlib.import_module("aitopsy.commands")
    except ModuleNotFoundError as exc:
        if exc.name == "aitopsy.commands":
            return
        raise
    register = getattr(module, "register_commands", None)
    if callable(register):
        register(subparsers)


def build_parser() -> argparse.ArgumentParser:
    root = _Parser(
        prog="aitopsy",
        description="Accounted forensic extraction of AI chat history into knowledge and QoL "
        "upgrades.",
    )
    root.add_argument("--version", action="version", version=f"aitopsy {__version__}")
    root.add_argument("--json", action="store_true", default=False, help="emit JSON on stdout")
    root.add_argument("--config", default=None, help="path to config.toml")
    root.add_argument("--state-dir", default=None, help="state directory override")
    subparsers = root.add_subparsers(dest="command", metavar="<command>", parser_class=_Parser)
    _register_external(subparsers)
    _register_placeholders(subparsers, skip=set(subparsers.choices))
    for parser in subparsers.choices.values():
        _add_common(parser)
    return root


def _emit(payload: dict[str, Any], stream: TextIO) -> None:
    stream.write(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _emit_success(command: str, result: dict[str, Any], as_json: bool, out: TextIO) -> None:
    if as_json:
        _emit({"ok": True, "command": command, "data": result}, out)
        return
    message = result.get("message")
    if message:
        out.write(f"{message}\n")
    for key, value in result.items():
        if key != "message":
            out.write(f"{key}: {value}\n")


def _emit_error(
    command: str | None, error: dict[str, Any], as_json: bool, out: TextIO, err: TextIO
) -> None:
    if as_json:
        _emit({"ok": False, "command": command, "error": error}, out)
    else:
        err.write(f"aitopsy: error: {error['message']}\n")
        usage = error.get("details", {}).get("usage")
        if usage:
            err.write(f"{usage}\n")


def run(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    """Parse, dispatch, and return the deterministic exit code (never raises AitopsyError)."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    arg_list = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in arg_list
    command: str | None = None
    try:
        args = build_parser().parse_args(arg_list)
        as_json = bool(getattr(args, "json", as_json))
        command = args.command
        stdio = getattr(args, "stdio_handler", None)
        if stdio is not None and (as_json or "--json" in arg_list):
            hint = (
                "aitopsy mcp serve [...]"
                if command == "mcp"
                else f"aitopsy {command} --root DIR [...]"
            )
            raise UsageError(
                f"`aitopsy {command}` speaks its own protocol; --json is not accepted",
                details={"command": command, "usage": hint},
            )
        if command is None:
            raise UsageError(
                "a command is required",
                details={"commands": sorted(PLANNED_COMMANDS), "usage": "aitopsy <command> [...]"},
            )
        if args.config and not Path(args.config).expanduser().is_file():
            raise ConfigError(
                f"config file not found: {args.config}", details={"path": args.config}
            )
        paths = resolve_paths(args.state_dir, args.config)
        ctx = CommandContext(paths=paths, config=load_config(paths.config_file), json=as_json)
        if stdio is not None:  # protocol mode: no envelope on stdout, own exit code
            return int(stdio(args, ctx, err=err))
        handler: Handler | None = getattr(args, "handler", None)
        if handler is None:
            raise CommandNotImplementedError(f"`aitopsy {command}` has no handler")
        result = handler(args, ctx) or {}
        _emit_success(command, result, as_json, out)
        return int(ExitCode.OK)
    except AitopsyError as exc:
        _emit_error(command, exc.to_dict(), as_json, out, err)
        return exit_code_for(exc)
    except Exception as exc:  # unexpected bug: report structurally, exit 1
        error = {
            "code": "internal_error",
            "message": f"{type(exc).__name__}: {exc}",
            "exit_code": int(ExitCode.INTERNAL),
            "details": {"traceback": traceback.format_exc(limit=5)},
        }
        _emit_error(command, error, as_json, out, err)
        return int(ExitCode.INTERNAL)


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point; returns the process exit code."""
    return run(argv)


__all__ = [
    "PLANNED_COMMANDS",
    "SIGNAL_CATEGORIES",
    "SUPPRESSION_REASONS",
    "CommandContext",
    "build_parser",
    "main",
    "run",
]
