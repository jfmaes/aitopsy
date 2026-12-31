"""Real command handlers for the ``aitopsy`` CLI spine.

:func:`register_commands` is discovered by :func:`aitopsy.cli._register_external`.
It registers every command in :data:`aitopsy.cli.PLANNED_COMMANDS` with the frozen
argument contract from the spine plus non-breaking optional extras (``--root``,
``--backend``, ``--limit``...). Global ``--json`` / ``--config`` / ``--state-dir``
flags are attached by the spine itself after registration.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from aitopsy.commands.curation_args import CURATION_HANDLERS
from aitopsy.commands.wave9_args import STDIO_HANDLERS, WAVE9_HANDLERS
from aitopsy.config import InferenceConfig

ArgSpec = tuple[tuple[str, ...], dict[str, Any]]


def _opt(*flags: str, **kwargs: Any) -> ArgSpec:
    return flags, kwargs


def _lazy(module: str, name: str) -> Callable[..., dict[str, Any]]:
    """Only import the selected command's implementation after parsing its arguments."""
    def dispatch(args: Any, ctx: Any) -> dict[str, Any]:
        return getattr(import_module(f"aitopsy.commands.{module}"), name)(args, ctx)

    dispatch.__name__ = name
    return dispatch


def run_search(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy search`` (imported lazily: the read-only engine lives in aitopsy.mcp)."""
    from aitopsy.commands.search_cmd import run_search as impl

    return impl(args, ctx)


def run_review_loss(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy review-loss`` (lazy: the read-only review modules load only when run)."""
    from aitopsy.commands.review_cmd import run_review_loss as impl

    return impl(args, ctx)


def run_lessons(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy lessons`` (lazy: shares the read-only engine of ``aitopsy search``)."""
    from aitopsy.commands.review_cmd import run_lessons as impl

    return impl(args, ctx)


def run_review_repeats(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy review-repeats`` (lazy: shares the read-only engine of ``aitopsy lessons``)."""
    from aitopsy.commands.review_repeats_cmd import run_review_repeats as impl

    return impl(args, ctx)


def run_review_signals(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy review-signals`` (lazy: the read-only review engine loads only when run)."""
    from aitopsy.commands.review_signals_cmd import run_review_signals as impl

    return impl(args, ctx)


def run_carry_withdrawals(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy carry-withdrawals`` (lazy: the sealed reader loads only when it runs)."""
    from aitopsy.commands.carry_cmd import run_carry_withdrawals as impl

    return impl(args, ctx)


def run_transcripts_mcp(args: Any, ctx: Any, *, err: Any = None) -> int:
    """``aitopsy transcripts-mcp`` (protocol command; bypasses the JSON envelope)."""
    from aitopsy.transcripts_mcp import run_transcripts_mcp as impl

    return impl(args, ctx, err=err)


def run_server(args: Any, ctx: Any, *, err: Any = None) -> int:
    """``aitopsy server`` (protocol command; bypasses the JSON envelope)."""
    from aitopsy.remote.server import run_server as impl

    return impl(args, ctx, err=err)


def run_push(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy push`` (lazy: loads stdlib sync client only when run)."""
    from aitopsy.remote.client import run_push as impl

    return impl(args, ctx)


def run_pull(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy pull`` (lazy: loads stdlib sync client only when run)."""
    from aitopsy.remote.client import run_pull as impl

    return impl(args, ctx)


def run_init(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy init`` (guided first-run setup)."""
    from aitopsy.commands.ux_cmd import run_init as impl

    return impl(args, ctx)


def run_status(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy status`` (1-command dashboard)."""
    from aitopsy.commands.ux_cmd import run_status as impl

    return impl(args, ctx)


def run_skill(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy skill`` (show or install bundled AI Agent Skill)."""
    from aitopsy.commands.ux_cmd import run_skill as impl

    return impl(args, ctx)


def run_find(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy find`` (fast local search & telemetry summary over exported mirrors)."""
    from aitopsy.commands.find_cmd import run_find as impl

    return impl(args, ctx)


def run_audit_mirror(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy audit-mirror`` (crime-scene audit over exported telemetry.sqlite)."""
    from aitopsy.commands.mirror_audit_cmd import run_audit_mirror as impl

    return impl(args, ctx)


def run_recall(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy recall`` (fast direct-FTS5 episodic recall)."""
    from aitopsy.commands.recall_cmd import run_recall as impl

    return impl(args, ctx)


def run_changes(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy changes`` (incremental RAG consumer change feed)."""
    from aitopsy.commands.changes_cmd import run_changes as impl

    return impl(args, ctx)


def run_transcripts(args: Any, ctx: Any) -> dict[str, Any]:
    """``aitopsy transcripts`` (lazy: the source readers load only when it runs)."""
    from dataclasses import replace
    from pathlib import Path

    from aitopsy.commands.ux_cmd import prompt_detail_mode
    from aitopsy.config import validate_codex_gaps
    from aitopsy.transcripts import SOURCES, export_transcripts

    config = ctx.config
    gaps = getattr(args, "recover_codex_gaps", None)
    if gaps is not None:
        validate_codex_gaps(gaps)
        config = replace(config, transcripts=replace(config.transcripts, recover_codex_gaps=gaps))
    roots = getattr(args, "roots", None)
    hide = getattr(args, "hide_list", None)
    srcs = getattr(args, "sources", None)
    detail = getattr(args, "detail", None)
    if detail is None and ctx.config.source_path is None:
        detail = prompt_detail_mode(
            json_mode=bool(getattr(args, "json", False)),
            default=ctx.config.transcripts.detail,
        )
    return export_transcripts(
        config, Path(args.out), roots=[Path(r) for r in roots] if roots else None,
        hide_list=Path(hide) if hide else None,
        time_zone=getattr(args, "time_zone", None), machine=getattr(args, "machine", None),
        sources=tuple(srcs) if srcs else SOURCES,
        isolated=getattr(args, "isolated", None),
        unknown_workspace=getattr(args, "unknown_workspace", None),
        unknown_model=getattr(args, "unknown_model", None),
        tool_paths=getattr(args, "tool_paths", None),
        detail=detail,
        explain=bool(getattr(args, "explain", False)),
        force=bool(getattr(args, "force", False)),
        cache_dir=ctx.paths.cache_dir,
    )


_ROOTS = _opt(
    "--root",
    dest="roots",
    action="append",
    metavar="DIR",
    help="replace automatic profile discovery with these directories "
         "(repeatable, first directory acts as home)",
)
_BACKEND = _opt(
    "--backend",
    choices=InferenceConfig.CHOICES["mode"],
    default=None,
    help="override [inference].mode for this invocation",
)
_TARGET_ROOT = _opt(
    "--root", default=None, metavar="DIR", help="root that patch targets resolve against"
)

EXTRA_ARGS: dict[str, tuple[ArgSpec, ...]] = {
    "probe": (
        _ROOTS,
        _opt("--offline", action="store_true", help="skip local endpoint probing"),
        _opt("--no-record", action="store_true", help="do not register stores on the board"),
    ),
    "doctor": (_opt("--strict", action="store_true", help="exit 4 when any check fails"),),
    "import-export": (
        _opt(
            "--provider",
            choices=("chatgpt", "claude", "grok", "gemini", "perplexity"),
            default=None,
            help="override provider auto-detection",
        ),
    ),
    "plan-run": (
        _ROOTS,
        _opt("--exclude", action="append", metavar="GLOB", help="exclude matching paths"),
    ),
    "run": (_BACKEND,),
    "hook": (_BACKEND,),
    "work": (_opt("--worker", default=None, help="stable worker id for claims"),),
    "show": (
        _opt(
            "--project",
            default=None,
            help="requesting project compartment (default: inferred from the span)",
        ),
        _opt(
            "--lane",
            choices=("cloud", "local_only", "private"),
            default=None,
            help="destination privacy lane of the reader (default: private, local terminal)",
        ),
        _opt(
            "--run",
            dest="run_id",
            default=None,
            metavar="ID",
            help="open the version this run froze (its pinned evidence), read-only; "
                 "needs --project",
        ),
    ),
    "report": (_opt("--limit", type=int, default=5, help="top-N proposals to include"),),
    "bench": (_BACKEND,),
    "proposals": (
        _opt("--limit", type=int, default=20, help="maximum proposals to list"),
        _opt(
            "--status",
            default=None,
            choices=("OPEN", "ACCEPTED", "REJECTED", "APPLIED", "REVERTED", "SUPERSEDED"),
        ),
        _opt("--dry-run", action="store_true", help="compact: report without writing"),
        _opt("--no-preview-check", action="store_true",
             help="compact: skip the apply --preview check of the surviving OPEN proposals"),
    ),
    "apply": (_TARGET_ROOT,),
    "revert": (
        _TARGET_ROOT,
        _opt("--force", action="store_true", help="restore even user-edited targets"),
    ),
    "verify": (_opt("--run", dest="run_id", default=None, help="run id (default: latest)"),),
    "schedule": (
        _opt("--cadence", choices=("nightly", "weekly"), default=None),
        _opt(
            "--flavor",
            choices=("systemd", "launchd", "windows", "cron"),
            default=None,
            help="scheduler format (default: this platform's native scheduler)",
        ),
    ),
}

HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "next": _lazy("next_cmd", "run_next"),
    "answer": _lazy("next_cmd", "run_answer"),
    "probe": _lazy("probe_doctor", "run_probe"),
    "doctor": _lazy("probe_doctor", "run_doctor"),
    "import-export": _lazy("import_cmd", "run_import"),
    "plan-run": _lazy("run_work", "run_plan"),
    "run": _lazy("run_work", "run_execute"),
    "work": _lazy("run_work", "run_work"),
    "show": _lazy("show_report", "run_show"),
    "search": run_search,
    "review-loss": run_review_loss,
    "lessons": run_lessons,
    "review-repeats": run_review_repeats,
    "review-signals": run_review_signals,
    "audit-claims": _lazy("claim_audit", "run_claim_audit"),
    "report": _lazy("show_report", "run_report"),
    "bench": _lazy("bench_schedule", "run_bench"),
    "proposals": _lazy("proposals_apply", "run_proposals"),
    "apply": _lazy("proposals_apply", "run_apply"),
    "revert": _lazy("proposals_apply", "run_revert"),
    "verify": _lazy("verify_sync", "run_verify"),
    "sync": _lazy("verify_sync", "run_sync"),
    "schedule": _lazy("bench_schedule", "run_schedule"),
    "carry-withdrawals": run_carry_withdrawals,
    "transcripts": run_transcripts,
    "transcripts-mcp": run_transcripts_mcp,
    "server": run_server,
    "push": run_push,
    "pull": run_pull,
    "init": run_init,
    "status": run_status,
    "skill": run_skill,
    "find": run_find,
    "audit-mirror": run_audit_mirror,
    "recall": run_recall,
    "changes": run_changes,
    **WAVE9_HANDLERS,
    **CURATION_HANDLERS,
}

_PROTOCOL_HANDLERS: dict[str, Callable[..., int]] = {
    "transcripts-mcp": run_transcripts_mcp,
    "server": run_server,
}


def register_commands(subparsers: Any, *, only: str | None = None) -> None:
    """Register every planned command with its real handler (called by the CLI spine)."""
    from aitopsy.cli import PLANNED_COMMANDS  # local: the spine imports us lazily

    missing = set(PLANNED_COMMANDS) - set(HANDLERS)
    if missing:  # pragma: no cover - guarded by tests
        raise RuntimeError(f"commands without handlers: {sorted(missing)}")
    for name, (help_text, specs) in PLANNED_COMMANDS.items():
        if only is not None and name != only:
            continue
        parser = subparsers.add_parser(name, help=help_text, description=help_text)
        for flags, kwargs in (*specs, *EXTRA_ARGS.get(name, ())):
            parser.add_argument(*flags, **kwargs)
        parser.set_defaults(handler=HANDLERS[name])
        if name in STDIO_HANDLERS or name in _PROTOCOL_HANDLERS:
            parser.set_defaults(
                stdio_handler=STDIO_HANDLERS.get(name) or _PROTOCOL_HANDLERS[name]
            )


__all__ = ["EXTRA_ARGS", "HANDLERS", "register_commands"]
