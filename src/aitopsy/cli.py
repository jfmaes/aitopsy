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
import re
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
        "Stage one official web-app export or scan profile drop folders.",
        (
            _opt("path", nargs="?", help="export archive or JSON file (unless --scan-drops)"),
            _opt("--scan-drops", action="store_true",
                 help="stage completed official exports from Downloads and Desktop across "
                      "discovered profiles (cannot be combined with path or --provider)"),
        ),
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
        "Harness lifecycle hooks (session-end, mirror, recall, status, install, uninstall).",
        (
            _opt(
                "action",
                choices=("session-end", "mirror", "recall", "status", "install", "uninstall"),
            ),
            _opt("--store", default=None, metavar="ID", help="limit delta to one store"),
            _opt("--harness", default=None, metavar="ID", help="limit hook to one harness"),
            _opt(
                "--out",
                default=None,
                metavar="DIR",
                help="mirror/recall/install: output dir (default: [transcripts].out)",
            ),
            _opt("--machine", default=None, metavar="NAME",
                 help="mirror/install: machine name override"),
            _opt("--push", action="store_true",
                 help="mirror/install: push lane after refresh if generation changed"),
            _opt("--lane", choices=("open", "private"), default="open",
                 help="mirror/install: lane to push when --push is set (default: open)"),
            _opt("--detach", action="store_true",
                 help="mirror: launch one-shot detached refresh and return immediately"),
            _opt(
                "--protocol",
                choices=("default", "antigravity", "cursor"),
                default="default",
                help="mirror: emit harness-native Stop hook JSON stdout (antigravity/cursor)",
            ),
            _opt(
                "--target",
                choices=("claude", "codex", "antigravity", "cursor", "grok", "all"),
                default="claude",
                help="install/uninstall: target harness config (default: claude)",
            ),
            _opt("--recall", action="store_true",
                 help="install: also wire prompt/startup automagic recall hook"),
            _opt("--endpoint", default=None, metavar="URL",
                 help="recall/install: optional remote aitopsy server URL"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="recall/install: env var holding remote bearer token"),
            _opt("--project-only", dest="project_only", action="store_true",
                 help="recall/install: restrict recall hits to current workspace project"),
            _opt("--commit", action="store_true",
                 help="install/uninstall: write changes (preview-only unless --commit is set)"),
            _opt("--dir", dest="dir", default=None, metavar="DIR",
                 help="install/uninstall/status: base home/project dir override (default: ~)"),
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
            _opt("--unknown-model", choices=("hidden", "open"), default=None,
                 help="replies without model metadata in local-capable stores "
                      "(default: [transcripts].unknown_model or the effective isolation "
                      "mode, with skip treated as hidden). Other privacy rules still apply"),
            _opt("--recover-codex-gap", dest="recover_codex_gaps", action="append",
                 metavar="SHA256", help="accept a specific interrupted Codex response from "
                 "--explain (repeatable, replaces [transcripts].recover_codex_gaps)"),
            _opt("--tool-paths", dest="tool_paths",
                 choices=("skip", "hidden", "open"), default=None,
                 help="ordinary-workspace conversations whose tool calls touched an "
                      "excluded or restricted path: skip, hidden, or open (default: "
                      "[transcripts].tool_paths or --isolated)"),
            _opt("--detail", choices=("prose", "full"), default=None,
                 help="export detail: prose (default: [transcripts].detail or prose) or "
                      "full (also export sanitized reasoning traces and tool I/O)"),
            _opt("--explain", action="store_true",
                 help="include a redacted per-conversation placement breakdown (open/hidden/skip)"),
            _opt("--force", action="store_true",
                 help="bypass the incremental stat fast-path and re-scan every store"),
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
    "server": (
        "Run a single-lane central aitopsy sync + MCP server (--lane open or private).",
        (
            _opt("--lane", choices=("open", "private"), default=None,
                 help="single lane served by this process (default: [server].lane or open)"),
            _opt("--root", default=None, metavar="DIR",
                 help="isolated server storage directory for this lane (default: [server].root)"),
            _opt("--host", default=None,
                 help="HTTP bind host (default: [server].host or 127.0.0.1)"),
            _opt("--port", type=int, default=None,
                 help="HTTP bind port (default: [server].port or 8120)"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="environment variable holding the lane bearer token "
                      "(default: [server].token_env)"),
            _opt("--cf-access-config", default=None, metavar="FILE",
                 help="Cloudflare Access JSON for --lane open /mcp (optional)"),
            _opt("--allowed-host", dest="allowed_hosts", action="append", default=None,
                 metavar="HOST",
                 help="additional Host/Origin hostname accepted beyond loopback (repeatable)"),
            _opt("--allow-mcp-ingest", dest="allow_mcp_ingest", action="store_true",
                 help="opt in to MCP write tool log_conversation for bearer tokens "
                      "(default: read-only /mcp)"),
            _opt("--allow-cf-mcp-ingest", dest="allow_cf_mcp_ingest", action="store_true",
                 help="also allow verified Cloudflare Access JWTs on --lane open to call "
                      "log_conversation (requires --allow-mcp-ingest)"),
            _opt("--allow-unauthenticated-loopback", action="store_true",
                 help="allow HTTP without auth on loopback only (for local dev/tests)"),
        ),
    ),
    "push": (
        "Push a local exported transcript lane (open or private) to a server, S3, or Azure Blob.",
        (
            _opt("--root", required=True, metavar="DIR",
                 help="local transcript mirror root containing open/ and/or hidden/"),
            _opt("--lane", choices=("open", "private"), default="open",
                 help="lane to push (default: open)"),
            _opt("--backend", choices=("aitopsy_server", "s3", "azure_blob"), default=None,
                 help="remote backend (default: [sync].backend or aitopsy_server)"),
            _opt("--endpoint", default=None, metavar="URL",
                 help="target server or store URL (default: [sync].endpoint/private_endpoint)"),
            _opt("--bucket", default=None, metavar="NAME",
                 help="S3 bucket or Azure Blob container name (default: [sync].bucket)"),
            _opt("--prefix", default=None, metavar="PREFIX",
                 help="object key prefix for S3/Azure (default: [sync].prefix or aitopsy)"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="environment variable holding the bearer token or Azure credential"),
            _opt("--machine", default=None, metavar="NAME",
                 help="limit push (or authenticated withdrawal tombstone) to this machine name"),
            _opt("--withdraw", dest="withdraw", action="store_true",
                 help="explicitly withdraw and erase --machine on the remote when absent locally"),
            _opt("--allow-isolated-open", dest="allow_isolated_open", action="store_true",
                 help="override refusal when pushing open/ while any isolation mode is 'open'"),
            _opt("--dry-run", action="store_true",
                 help="report what would be pushed or withdrawn without uploading"),
        ),
    ),
    "pull": (
        "Pull committed generations (and withdrawals) from a server, S3, or Azure Blob.",
        (
            _opt("--out", required=True, metavar="DIR",
                 help="dedicated local cache root where open/ or hidden/ will be materialized"),
            _opt("--lane", choices=("open", "private"), default="open",
                 help="lane to pull (default: open)"),
            _opt("--backend", choices=("aitopsy_server", "s3", "azure_blob"), default=None,
                 help="remote backend (default: [sync].backend or aitopsy_server)"),
            _opt("--endpoint", default=None, metavar="URL",
                 help="source server or store URL (default: [sync].endpoint/private_endpoint)"),
            _opt("--bucket", default=None, metavar="NAME",
                 help="S3 bucket or Azure Blob container name (default: [sync].bucket)"),
            _opt("--prefix", default=None, metavar="PREFIX",
                 help="object key prefix for S3/Azure (default: [sync].prefix or aitopsy)"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="environment variable holding the bearer token or Azure credential"),
            _opt("--machine", default=None, metavar="NAME",
                 help="limit pull to this machine name"),
            _opt("--dry-run", action="store_true",
                 help="report what would be pulled or purged without writing"),
        ),
    ),
    "init": (
        "Guided first-run setup: detect local harnesses and create starter config.toml & hide.txt.",
        (
            _opt("--mirror-dir", dest="mirror_dir", default=None, metavar="DIR",
                 help="transcript mirror directory (default: ~/aitopsy-transcripts)"),
            _opt("--config-out", dest="config_out", default=None, metavar="FILE",
                 help="where to write starter config.toml (default: active config path)"),
            _opt("--root", dest="roots", action="append", default=None, metavar="DIR",
                 help="discover chat stores below DIR instead of ~ (repeatable)"),
            _opt("--detail", choices=("prose", "full"), default=None,
                 help="default mirror detail: prose (fast, skips raw shell stdout) or full "
                      "(also captures command execution traces & reasoning)"),
            _opt("--force", action="store_true",
                 help="overwrite existing config.toml and hide.txt"),
        ),
    ),
    "status": (
        "Show a 1-command dashboard of mirror lanes, privacy config, sync, and skill.",
        (
            _opt("--out", default=None, metavar="DIR",
                 help="transcript mirror directory to inspect (default: ~/aitopsy-transcripts)"),
            _opt("--scan", action="store_true",
                 help="probe live local harness stores (slower; off by default)"),
            _opt("--root", dest="roots", action="append", default=None, metavar="DIR",
                 help="discover chat stores below DIR instead of ~ (repeatable; implies --scan)"),
        ),
    ),
    "find": (
        "Search exported transcript mirrors (FTS5 events, Markdown files, summary, or days).",
        (
            _opt(
                "query",
                nargs="?",
                default=None,
                help="search terms (all must match; optional with filters/--summary/--days)",
            ),
            _opt("--out", default=None, metavar="DIR",
                 help="transcript mirror root (default: ~/aitopsy-transcripts)"),
            _opt("--lane", choices=("open", "hidden"), default="open",
                 help="local mirror lane to query (default: open)"),
            _opt("--files", action="store_true",
                 help="search Markdown transcript files directly instead of telemetry.sqlite"),
            _opt(
                "--summary",
                action="store_true",
                help="show aggregated telemetry rollup (harnesses, models, tools, errors)",
            ),
            _opt("--days", action="store_true",
                 help="list recent active daily index files"),
            _opt("--project", default=None, metavar="TEXT",
                 help="case-insensitive project substring filter"),
            _opt("--harness", default=None, metavar="NAME",
                 help="exact harness filter (e.g. codex, claude_code, antigravity)"),
            _opt("--machine", default=None, metavar="NAME",
                 help="exact machine name filter"),
            _opt("--from", dest="date_from", default=None, metavar="YYYY-MM-DD",
                 help="inclusive start date (YYYY-MM-DD)"),
            _opt("--to", dest="date_to", default=None, metavar="YYYY-MM-DD",
                 help="inclusive end date (YYYY-MM-DD)"),
            _opt(
                "--role",
                default=None,
                metavar="ROLE",
                help="event role filter (user, assistant, reasoning, tool_call, tool_result, ...)",
            ),
            _opt("--tool", default=None, metavar="NAME",
                 help="exact tool name filter (e.g. Bash, Read)"),
            _opt("--skill", default=None, metavar="NAME",
                 help="exact skill name filter"),
            _opt("--mcp-server", dest="mcp_server", default=None, metavar="NAME",
                 help="exact MCP server filter"),
            _opt("--model", default=None, metavar="TEXT",
                 help="case-insensitive model substring filter"),
            _opt("--errors", action="store_true",
                 help="only show tool error events"),
            _opt("--include-delegated", dest="include_delegated", action="store_true",
                 help="include sub-agent/delegated transcripts (default: excluded)"),
            _opt("--no-dedupe", dest="no_dedupe", action="store_true",
                 help="disable collapsing of same-day/near-simultaneous duplicate prose echoes"),
            _opt("--limit", type=int, default=15,
                 help="maximum results to return (1-50; default: 15)"),
            _opt("--offset", type=int, default=0,
                 help="skip this many event hits (0-2000; default: 0)"),
        ),
    ),
    "audit-mirror": (
        "Audit exported transcript mirrors for unverified completion claims and tool errors.",
        (
            _opt("--out", default=None, metavar="DIR",
                 help="transcript mirror root (default: ~/aitopsy-transcripts)"),
            _opt("--lane", choices=("open", "hidden"), default="open",
                 help="local mirror lane to audit (default: open)"),
            _opt("--project", default=None, metavar="TEXT",
                 help="case-insensitive project substring filter"),
            _opt("--harness", default=None, metavar="NAME",
                 help="exact harness filter (e.g. codex, claude_code)"),
            _opt("--machine", default=None, metavar="NAME",
                 help="exact machine name filter"),
            _opt("--model", default=None, metavar="TEXT",
                 help="case-insensitive model substring filter"),
            _opt("--from", dest="date_from", default=None, metavar="YYYY-MM-DD",
                 help="inclusive start date (YYYY-MM-DD)"),
            _opt("--to", dest="date_to", default=None, metavar="YYYY-MM-DD",
                 help="inclusive end date (YYYY-MM-DD)"),
            _opt("--include-delegated", dest="include_delegated", action="store_true",
                 help="include sub-agent/delegated transcripts (default: excluded)"),
            _opt("--limit", type=int, default=20,
                 help="maximum unresolved refs / scorecard rows (1-100; default: 20)"),
            _opt("--html", dest="html", default=None, metavar="FILE",
                 help="write a self-contained single-file HTML crime-scene report to FILE"),
        ),
    ),
    "recall": (
        "Fast direct-FTS5 episodic recall across local mirrors or remote aitopsy server.",
        (
            _opt("query", help="topic or prompt to recall relevant past conversations for"),
            _opt("--out", default=None, metavar="DIR",
                 help="local transcript mirror root (default: ~/aitopsy-transcripts)"),
            _opt("--lane", choices=("open", "private"), default="open",
                 help="lane to query (default: open)"),
            _opt("--endpoint", default=None, metavar="URL",
                 help="query remote aitopsy server POST /v1/recall instead of local disk"),
            _opt("--remote", action="store_true",
                 help="use configured [sync].endpoint (or private_endpoint for --lane private)"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="env var holding remote bearer token"),
            _opt("--project", default=None, metavar="NAME",
                 help="project name boost/filter"),
            _opt("--project-only", dest="project_only", action="store_true",
                 help="restrict hits strictly to --project"),
            _opt("--limit", type=int, default=2, help="maximum hits to return (1-5; default: 2)"),
            _opt("--max-chars", dest="max_chars", type=int, default=1600,
                 help="maximum characters in formatted context block (default: 1600)"),
            _opt("--exclude-conv", dest="exclude_conv", action="append", default=None,
                 metavar="ID", help="exclude conv_id (repeatable)"),
            _opt("--exclude-session", dest="exclude_session", action="append", default=None,
                 metavar="ID", help="exclude native harness session_id (repeatable)"),
            _opt("--force", action="store_true",
                 help="disable trivial-prompt and score abstention thresholds"),
            _opt("--explain", action="store_true",
                 help="include extracted terms and per-hit score breakdown"),
        ),
    ),
    "changes": (
        "Incremental deduplicated upsert/withdraw change feed for external RAG consumers.",
        (
            _opt("--out", default=None, metavar="DIR",
                 help="local transcript mirror root (default: ~/aitopsy-transcripts)"),
            _opt("--lane", choices=("open", "private"), default="open",
                 help="lane to read (default: open)"),
            _opt("--endpoint", default=None, metavar="URL",
                 help="fetch GET /v1/changes from remote aitopsy server"),
            _opt("--remote", action="store_true",
                 help="use configured [sync].endpoint (or private_endpoint for --lane private)"),
            _opt("--token-env", dest="token_env", default=None, metavar="ENV",
                 help="env var holding remote bearer token"),
            _opt("--since", type=int, default=0,
                 help="remote cursor sequence to read changes after (default: 0)"),
            _opt("--cursor-file", dest="cursor_file", default=None, metavar="FILE",
                 help="local snapshot cursor file path override"),
            _opt("--limit", type=int, default=100,
                 help="maximum change records per page (1-500; default: 100)"),
            _opt("--include-text", dest="include_text", action="store_true",
                 help="include bounded sanitized Markdown text for live upsert records"),
            _opt("--commit", action="store_true",
                 help="local mode: advance the saved cursor snapshot for emitted records"),
        ),
    ),
    "skill": (
        "Inspect or install the bundled AI Agent Skill (SKILL.md) for Claude, Codex, Cursor, etc.",
        (
            _opt("action", choices=("show", "install")),
            _opt("--target", choices=("agents", "claude", "codex", "cursor"), default="agents",
                 help="skill directory target (default: agents -> ~/.agents/skills/aitopsy)"),
            _opt("--dir", dest="dir", default=None, metavar="DIR",
                 help="install into custom skills parent directory DIR/aitopsy/SKILL.md"),
            _opt("--force", action="store_true",
                 help="overwrite an existing installed SKILL.md"),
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


def _register_external(subparsers: Any, only: str | None = None) -> None:
    try:
        module = importlib.import_module("aitopsy.commands")
    except ModuleNotFoundError as exc:
        if exc.name == "aitopsy.commands":
            return
        raise
    register = getattr(module, "register_commands", None)
    if callable(register):
        register(subparsers, only=only)


_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Quickstart & Local Mirror",
        ("init", "status", "transcripts", "find", "audit-mirror", "transcripts-mcp", "skill"),
    ),
    (
        "Multi-Machine Sync",
        ("server", "push", "pull"),
    ),
    (
        "Forensic Audit & Review",
        (
            "lessons",
            "search",
            "show",
            "audit-claims",
            "review-loss",
            "review-repeats",
            "review-signals",
            "report",
            "mcp",
        ),
    ),
    (
        "Extraction Pipeline & Maintenance",
        (
            "next",
            "answer",
            "probe",
            "doctor",
            "import-export",
            "plan-run",
            "run",
            "work",
            "verify",
            "sync",
            "bench",
            "proposals",
            "apply",
            "revert",
            "schedule",
            "hook",
            "liveness",
            "interventions",
            "replay",
            "suppress",
            "re-envelope",
            "pin-runs",
            "federate-specs",
            "carry-withdrawals",
            "adapter",
        ),
    ),
)


def _format_grouped_epilog() -> str:
    lines = ["command groups:"]
    grouped: set[str] = set()
    for title, names in _COMMAND_GROUPS:
        present = [n for n in names if n in PLANNED_COMMANDS]
        if not present:
            continue
        grouped.update(present)
        lines.append(f"  {title}: {', '.join(present)}")
    extras = sorted(set(PLANNED_COMMANDS) - grouped)
    if extras:
        lines.append(f"  Other: {', '.join(extras)}")
    lines.append("")
    lines.append("Run `aitopsy <command> --help` for flags and examples.")
    return "\n".join(lines)


def build_parser(*, only: str | None = None) -> argparse.ArgumentParser:
    """Build the full public parser or a single already identified command."""
    root = _Parser(
        prog="aitopsy",
        description=(
            "Local flight recorder and cross-harness transcript mirror for AI coding agents."
        ),
        epilog=_format_grouped_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root.add_argument("--version", action="version", version=f"aitopsy {__version__}")
    root.add_argument("--json", action="store_true", default=False, help="emit JSON on stdout")
    root.add_argument("--config", default=None, help="path to config.toml")
    root.add_argument("--state-dir", default=None, help="state directory override")
    subparsers = root.add_subparsers(dest="command", metavar="<command>", parser_class=_Parser)
    _register_external(subparsers, only)
    if only is None or only not in subparsers.choices:
        _register_placeholders(subparsers, skip=set(subparsers.choices))
    for parser in subparsers.choices.values():
        _add_common(parser)
    return root


def _emit(payload: dict[str, Any], stream: TextIO) -> None:
    stream.write(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


_ANSI_ESC_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _safe_term_text(value: Any, *, max_len: int = 160) -> str:
    raw = str(value or "")
    cleaned = _CTRL_CHAR_RE.sub(" ", _ANSI_ESC_RE.sub("", raw))
    return " ".join(cleaned.split())[:max_len]


def _fmt_bytes(num: int) -> str:
    size = float(max(0, num))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _render_status(result: dict[str, Any], out: TextIO) -> None:
    cfg = str(result.get("config_file", ""))
    src = str(result.get("config_source", "default"))
    exists = bool(result.get("config_exists"))
    link_target = result.get("config_symlink_target")
    status_tag = "ok" if exists else "missing"
    link_note = f" -> {link_target}" if link_target else ""
    out.write(f"Config:   {cfg}{link_note} ({src}, {status_tag})\n")

    priv = result.get("privacy") or {}
    out.write(
        "Privacy:  "
        f"egress={'on' if priv.get('allow_cloud_egress') else 'off'} | "
        f"detail={priv.get('detail', 'prose')} | "
        f"isolated={priv.get('isolated', 'skip')} | "
        f"unknown_workspace={priv.get('unknown_workspace', 'skip')} | "
        f"unknown_model={priv.get('unknown_model', 'inherit')} | "
        f"tool_paths={priv.get('tool_paths', 'hidden')} | "
        f"scrub_hidden={'on' if priv.get('scrub_hidden', True) else 'off'}\n"
    )

    sync = result.get("sync") or {}
    lanes = ", ".join(sync.get("lanes") or ()) or "none"
    out.write(f"Sync:     backend={sync.get('backend', 'none')} | lanes={lanes}\n")

    schedule = result.get("schedule") or {}
    active = {True: "active", False: "inactive", None: "unknown"}[schedule.get("host_active")]
    units = ", ".join(_safe_term_text(u) for u in schedule.get("host_units", ()))
    spec = "installed" if schedule.get("installed") else "absent"
    unit_note = f" ({units})" if units else ""
    out.write(f"Schedule: local spec={spec} | host={active}{unit_note}\n")

    skills = result.get("agent_skill_installed") or []
    skill_line = ", ".join(skills) if skills else "not installed (`aitopsy skill install`)"
    out.write(f"Skill:    {skill_line}\n")

    mirror = result.get("mirror") or {}
    out.write(f"\nMirror ({mirror.get('dir', '')}):\n")
    for lane_name in ("open", "hidden"):
        rows = mirror.get(lane_name) or []
        if not rows:
            out.write(f"  {lane_name:<6}  (empty)\n")
            continue
        for row in rows:
            detail_val = row.get("detail") or "-"
            out.write(
                f"  {lane_name:<6}  {row.get('machine', '?'):<18} "
                f"{int(row.get('conversations') or 0):>7,} chats  "
                f"{int(row.get('events') or 0):>10,} events  "
                f"{detail_val!s:<5}  "
                f"{_fmt_bytes(int(row.get('db_bytes') or 0))}\n"
            )
            for name, stats in sorted(row.get("harnesses", {}).items()):
                latest = stats["latest_activity"] or "unknown"
                out.write(f"           {name:<20} {stats['conversations']:>6,} chats  "
                          f"newest={latest}\n")

    if result.get("harnesses_scanned"):
        detected = result.get("harnesses_detected") or []
        out.write("\nLive harnesses:\n")
        if not detected:
            out.write("  (none detected)\n")
        else:
            for item in detected:
                out.write(
                    f"  {item.get('harness', '?'):<16} ready={item.get('ready', 0)} "
                    f"empty={item.get('empty', 0)} other={item.get('other', 0)}\n"
                )
    else:
        last_exports = result.get("last_exports") or []
        if last_exports:
            out.write("\nLast export cache (pass --scan to probe live harnesses):\n")
            for le in last_exports:
                by_h = le.get("stores_by_harness") or {}
                summary = ", ".join(f"{k}={v}" for k, v in by_h.items()) or "none"
                label = " (previous export)" if le.get("stale") else ""
                out.write(f"  {le.get('machine', '?')}{label}: {summary}\n")
                resolved = le.get("resolved_history_workspaces", 0)
                recovered = le.get("recovered_codex_gaps", 0)
                pending = le.get("pending_codex_gaps", 0)
                if resolved or recovered or pending:
                    out.write(f"    Codex history workspaces resolved={resolved}, "
                              f"gaps recovered={recovered}, pending review={pending}\n")
                totals = le.get("conversations")
                if totals:
                    out.write(f"    open candidates={totals.get('open', 0)}, "
                              f"hidden={totals.get('hidden', 0)}\n")
                unassigned = le.get("open_unknown_workspaces")
                if unassigned is not None:
                    by_source = ", ".join(f"{k}={v}" for k, v in unassigned.items())
                    out.write(f"    open without workspace={sum(unassigned.values())}"
                              + (f" ({by_source})" if by_source else "") + "\n")
                for category in ("hidden", "not_written"):
                    reasons = le.get(category) or {}
                    if reasons:
                        counts = ", ".join(f"{k}={v}" for k, v in reasons.items())
                        out.write(f"    {category}: {counts}\n")
        else:
            out.write("\nHarnesses: not scanned (pass --scan to probe live local stores)\n")

    warnings = result.get("warnings") or []
    if warnings:
        out.write("\nWarnings:\n")
        for w in warnings:
            out.write(f"  ! {w}\n")


def _render_init(result: dict[str, Any], out: TextIO) -> None:
    cfg_act = result.get("config_action")
    det = result.get("detail")
    out.write(f"Config:   {result.get('config_file')} ({cfg_act}, detail={det})\n")
    out.write(f"Hide:     {result.get('hide_file')} ({result.get('hide_action')})\n")
    out.write(f"Mirror:   {result.get('mirror_dir')}\n")
    detected = result.get("harnesses_detected") or []
    if detected:
        summary = ", ".join(f"{h.get('harness')}({h.get('ready', 0)})" for h in detected)
        out.write(f"Detected: {summary}\n")
    else:
        out.write("Detected: (none)\n")
    steps = result.get("next_steps") or []
    if steps:
        out.write("\nNext steps:\n")
        for idx, step in enumerate(steps, 1):
            out.write(f"  {idx}. {step}\n")


def _render_find(result: dict[str, Any], out: TextIO) -> None:
    mode = result.get("mode")
    lane = result.get("lane", "open")
    warnings = result.get("warnings") or ()
    if mode == "days":
        days = result.get("days") or []
        out.write(f"[{lane}] {len(days)} of {result.get('total', len(days))} day(s):\n")
        for row in days:
            out.write(f"  {row.get('day')}  {row.get('machine'):<18}  {row.get('path')}\n")
        for warn in warnings:
            out.write(f"  ! {_safe_term_text(warn, max_len=1024)}\n")
        return
    if mode == "summary":
        convs = int(result.get("conversations_matched") or 0)
        evs = int(result.get("events_matched") or 0)
        out.write(f"[{lane}] {convs:,} conversations, {evs:,} events\n")
        by_harness = result.get("by_harness") or {}
        if isinstance(by_harness, dict) and by_harness:
            h_line = ", ".join(f"{k}={int(v):,}" for k, v in list(by_harness.items())[:8])
            out.write(f"  {'Harnesses':<10} {h_line}\n")
        for label, key, name_key in (
            ("Models", "top_models", "model"),
            ("Tools", "top_tools", "tool"),
            ("Errors", "tool_error_breakdown", "tool"),
            ("Skills", "top_skills", "skill"),
        ):
            rows = result.get(key) or []
            if rows:
                items = [f"{r.get(name_key)}={int(r.get('count') or 0):,}" for r in rows[:8]]
                out.write(f"  {label:<10} {', '.join(items)}\n")
        for sk in result.get("skipped_machines") or ():
            out.write(f"  ! skipped: {sk}\n")
        for warn in warnings:
            out.write(f"  ! {_safe_term_text(warn, max_len=1024)}\n")
        return
    if mode == "files":
        matches = result.get("matches") or []
        total_m = result.get("total", len(matches))
        out.write(f"[{lane}] {len(matches)} of {total_m} transcript(s):\n")
        for m in matches:
            out.write(
                f"  {_safe_term_text(m.get('path'), max_len=120)}  "
                f"[{_safe_term_text(m.get('harness'), max_len=32)} | "
                f"{_safe_term_text(m.get('project'), max_len=64)}]  "
                f"{_safe_term_text(m.get('title'), max_len=80)}\n"
            )
            for sn in (m.get("snippets") or [])[:2]:
                line_no = sn.get("line", "?")
                text = _safe_term_text(sn.get("text"), max_len=160)
                out.write(f"    L{line_no}: {text}\n")
        for warn in warnings:
            out.write(f"  ! {_safe_term_text(warn, max_len=1024)}\n")
        return
    events = result.get("events") or []
    plus = "+" if result.get("total_matches_exact") is False else ""
    collapsed = int(result.get("duplicates_collapsed") or 0)
    dedupe_note = f" ({collapsed} duplicate echo(es) collapsed)" if collapsed > 0 else ""
    out.write(
        f"[{lane}] {len(events)} of {int(result.get('total_matches') or 0):,}{plus} "
        f"matching event(s){dedupe_note}:\n"
    )
    for ev in events:
        day = _safe_term_text(ev.get("local_day") or "?", max_len=16)
        role = _safe_term_text(ev.get("event_role") or "?", max_len=24)
        harness = _safe_term_text(ev.get("harness") or "?", max_len=32)
        proj = _safe_term_text(ev.get("project") or "?", max_len=64)
        path = _safe_term_text(ev.get("path") or "", max_len=140)
        snippet = _safe_term_text(ev.get("text"), max_len=160)
        failed = ev.get("is_error")
        if ev.get("event_role") == "tool_result":
            from aitopsy.domain.evidence import is_non_success

            failed = is_non_success(ev)
        err_tag = " [ERR]" if failed else ""
        if (not err_tag and ev.get("event_role") == "tool_result" and ev.get("err_sig")
                and ev.get("is_error") is None and ev.get("exit_code") is None
                and ev.get("tool_status") != "succeeded"):
            err_tag = " [signature only]"
        echo_n = int(ev.get("echo_count") or 1)
        echo_tag = ""
        if echo_n > 1:
            extra = echo_n - 1
            word = "duplicate" if extra == 1 else "duplicates"
            eh = ev.get("echo_harnesses") or ()
            h_note = ""
            if len(eh) > 1:
                h_note = f": {', '.join(_safe_term_text(h, max_len=24) for h in eh)}"
            echo_tag = f" (+{extra} {word}{h_note})"
        out.write(f"  {day}  [{harness} | {proj} | {role}{err_tag}]{echo_tag}  {path}\n")
        if snippet:
            out.write(f"    {snippet}\n")
    for sk in result.get("skipped_machines") or ():
        out.write(f"  ! skipped: {sk}\n")
    for warn in warnings:
        out.write(f"  ! {_safe_term_text(warn, max_len=1024)}\n")


def _render_audit_mirror(result: dict[str, Any], out: TextIO) -> None:
    lane = result.get("lane", "open")
    summ = result.get("summary") or {}
    convs = int(summ.get("conversations_audited") or 0)
    evs = int(summ.get("events_audited") or 0)
    claims = int(summ.get("done_claims") or 0)
    unres = int(summ.get("unresolved_claims") or 0)
    tcalls = int(summ.get("tool_calls") or 0)
    terrs = int(summ.get("tool_errors") or 0)
    err_pct = float(summ.get("tool_error_rate") or 0.0) * 100.0
    out.write(
        f"[{lane}] Audited {convs:,} conversations ({evs:,} events)\n"
        f"  Tool errors:       {terrs:,} / {tcalls:,} ({err_pct:.1f}%)\n"
        f"  Completion claims: {claims:,} audited | {unres:,} unresolved\n"
    )
    reasons = result.get("unresolved_by_reason") or {}
    if reasons:
        r_str = ", ".join(f"{k}={int(v):,}" for k, v in reasons.items())
        out.write(f"  Unresolved types:  {r_str}\n")
    h_cards = result.get("by_harness") or []
    if h_cards:
        out.write("\nBy harness:\n")
        for hc in h_cards[:8]:
            u_cnt = int(hc.get("unresolved_claims") or 0)
            d_cnt = int(hc.get("done_claims") or 0)
            out.write(
                f"  {_safe_term_text(hc.get('harness'), max_len=18):<18} "
                f"unresolved={u_cnt:>4}/{d_cnt:<4} "
                f"tool_err={float(hc.get('tool_error_rate') or 0.0) * 100:>5.1f}% "
                f"({int(hc.get('tool_errors') or 0):,}/{int(hc.get('tool_calls') or 0):,})\n"
            )
    refs = result.get("unresolved") or []
    if refs:
        tot_u = result.get("unresolved_total", len(refs))
        out.write(f"\nRecent unresolved claims ({len(refs)} of {tot_u}):\n")
        for ref in refs[:10]:
            day = _safe_term_text(ref.get("local_day") or "?", max_len=12)
            reason = _safe_term_text(ref.get("reason") or "?", max_len=28)
            harn = _safe_term_text(ref.get("harness") or "?", max_len=16)
            rel = _safe_term_text(ref.get("rel_path") or "", max_len=120)
            turn = int(ref.get("turn_index") or 0)
            out.write(f"  {day}  [{harn} | {reason}]  {rel}#turn-{turn}\n")
    for sk in result.get("skipped_machines") or ():
        out.write(f"  ! skipped: {_safe_term_text(sk, max_len=120)}\n")
    for warn in result.get("warnings") or ():
        out.write(f"  ! {_safe_term_text(warn, max_len=1024)}\n")
    html_path = result.get("html_report")
    if html_path:
        out.write(f"\nHTML report: {html_path}\n")


def _render_hook_install(result: dict[str, Any], out: TextIO) -> None:
    action = result.get("hook", "install")
    mode = result.get("mode", "preview")
    tgt = result.get("target")
    writes = result.get("writes", 0)
    out.write(f"Hook {action} ({mode}, target={tgt}, writes={writes}):\n")
    if result.get("command"):
        out.write(f"  Command: {result['command']}\n")
    for item in result.get("files") or ():
        out.write(f"  - [{item.get('target')}] {item.get('path')} ({item.get('op')})\n")
        diff = item.get("diff")
        if diff:
            for line in str(diff).splitlines():
                out.write(f"      {line}\n")
    if result.get("commit_hint"):
        out.write(f"\nPreview only. Apply with: {result['commit_hint']}\n")
    elif result.get("revert_hint"):
        out.write(f"\nRevert with: {result['revert_hint']}\n")


def _emit_success(command: str, result: dict[str, Any], as_json: bool, out: TextIO) -> None:
    if as_json:
        _emit({"ok": True, "command": command, "data": result}, out)
        return
    if command == "status":
        _render_status(result, out)
        return
    if command == "init":
        _render_init(result, out)
        return
    if command == "find":
        _render_find(result, out)
        return
    if command == "audit-mirror":
        _render_audit_mirror(result, out)
        return
    if command == "hook" and result.get("hook") in ("install", "uninstall"):
        _render_hook_install(result, out)
        return
    if command == "skill" and "content" in result and "action" not in result:
        out.write(str(result["content"]))
        if not str(result["content"]).endswith("\n"):
            out.write("\n")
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


def _extract_fast_hook_recall_argv(arg_list: list[str]) -> list[str] | None:
    """Detect ``aitopsy [global-flags] hook recall ...`` without importing heavy CLI modules."""
    idx = 0
    prefix_flags: list[str] = []
    n = len(arg_list)
    while idx < n:
        tok = arg_list[idx]
        if tok == "--json":
            prefix_flags.append("--json")
            idx += 1
        elif tok in ("--config", "--state-dir") and idx + 1 < n:
            prefix_flags.extend([tok, arg_list[idx + 1]])
            idx += 2
        elif tok.startswith(("--config=", "--state-dir=")):
            prefix_flags.append(tok)
            idx += 1
        else:
            break
    if idx + 1 < n and arg_list[idx] == "hook" and arg_list[idx + 1] == "recall":
        return [*prefix_flags, *arg_list[idx + 2 :]]
    return None


def run(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    """Parse, dispatch, and return the deterministic exit code (never raises AitopsyError)."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    arg_list = list(sys.argv[1:] if argv is None else argv)
    fast_recall = _extract_fast_hook_recall_argv(arg_list)
    if fast_recall is not None:
        from aitopsy.recall_hook import run_hook_recall_cli

        return run_hook_recall_cli(fast_recall, stdout=out)
    as_json = "--json" in arg_list
    command: str | None = None
    try:
        # Global flags, help and invalid commands keep the complete parser.
        only = arg_list[0] if arg_list and arg_list[0] in PLANNED_COMMANDS else None
        args = build_parser(only=only).parse_args(arg_list)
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
        config = load_config(paths.config_file, activate_source_plugins=command != "find")
        ctx = CommandContext(paths=paths, config=config, json=as_json)
        if stdio is not None:  # protocol mode: no envelope on stdout, own exit code
            return int(stdio(args, ctx, err=err))
        handler: Handler | None = getattr(args, "handler", None)
        if handler is None:
            raise CommandNotImplementedError(f"`aitopsy {command}` has no handler")
        result = handler(args, ctx) or {}
        protocol = getattr(args, "protocol", "default")
        if (
            command == "hook"
            and getattr(args, "action", None) == "mirror"
            and protocol != "default"
        ):
            # Harness-native strict JSON stdout contract for Antigravity / Cursor Stop hooks
            if protocol == "antigravity":
                out.write('{"decision": ""}\n')
            else:
                out.write("{}\n")
            return int(ExitCode.OK)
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
