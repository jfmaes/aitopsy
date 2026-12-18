"""The four MCP tools: strict schemas, argument validation, dispatch, and the egress gate.

Every tool result is sanitized (``hosts=True, secrets=True`` regardless of lane) and
then gated by the :class:`~aitopsy.policy.airlock.Airlock` bound to the server's
``(project_key, max_lane)``; any failure collapses into the single safe domain error
code ``unavailable`` (missing and unauthorized subjects are indistinguishable).

A long-running reader keeps its launch binding but not a stale policy: before every call
:func:`refresh_policy` re-reads a changed config file (restricted terms and workspaces,
bucket floors, cloud egress, configured local stores) and opens a board or projection
that appeared since launch. An unreadable new config fails closed until it is fixed.
It also drops and reopens a held board or projection whose file changed (a sealed
``immutable`` read never notices on its own); a result read while one changed is never
served, and one that exists but can no longer be read honestly fails every call closed.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane, TrustTier
from aitopsy.mcp.knowledge import MAX_RANKED, MAX_SCAN
from aitopsy.mcp.scope import Binding
from aitopsy.paths import AppPaths
from aitopsy.policy.airlock import Airlock, sanitize_payload
from aitopsy.policy.taint import TaintLabel

UNAVAILABLE = "unavailable"
MAX_SPAN_REF = 512
MAX_CONTEXT_TURNS = 10
MAX_QUERY = 256
MAX_LIMIT = 25
# Every next_offset returned by search must work on the next request.
MAX_OFFSET = MAX_RANKED + MAX_SCAN
MAX_NOTE = 512
VERDICTS = ("stale", "helpful", "harmful")


class ToolUnavailable(Exception):
    """Domain failure surfaced to the client only as ``{"code": "unavailable"}``."""


class InvalidArguments(Exception):
    """Arguments violate the tool's input schema (JSON-RPC ``-32602``)."""


@dataclass(slots=True)
class ToolContext:
    binding: Binding
    paths: AppPaths
    config: AitopsyConfig
    board: sqlite3.Connection | None = None
    projection: sqlite3.Connection | None = None
    open_board_rw: Callable[[], sqlite3.Connection | None] = lambda: None
    kb_paths: tuple[Path, ...] = ()
    clock: Callable[[], str] | None = None
    stores: tuple[Any, ...] = ()  # aitopsy.mcp.knowledge.LocalStore (configured local KBs)
    extras: dict[str, Any] = field(default_factory=dict)

    def require_board(self) -> sqlite3.Connection:
        if self.board is None:
            raise ToolUnavailable
        return self.board

    def require_projection(self) -> sqlite3.Connection:
        if self.projection is None:
            raise ToolUnavailable
        return self.projection


def _obj(props: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required),
            "additionalProperties": False}


_SCHEMAS: dict[str, tuple[str, dict[str, Any]]] = {
    "aitopsy_open_span": (
        "Open one verified, trusted-user SpanRef of the bound project with bounded context.",
        _obj({
            "span_ref": {"type": "string", "minLength": 1, "maxLength": MAX_SPAN_REF},
            "context_turns": {"type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_TURNS,
                              "default": 3},
        }, ("span_ref",)),
    ),
    "aitopsy_repo_briefing": (
        "Briefing for the bound project: open mysteries, stale alerts, proposals, violations.",
        _obj({}),
    ),
    "aitopsy_record_feedback": (
        "Record agent feedback on one in-scope intervention, decision, or artifact.",
        _obj({
            "target_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "note": {"type": "string", "maxLength": MAX_NOTE, "default": ""},
        }, ("target_id", "verdict")),
    ),
    "aitopsy_search_local": (
        "Search the bound project's synced canonical docs and knowledge (current answers "
        "first, with citations), then trusted raw chat turns labeled current, unreviewed "
        "or historical. With a private binding, an exact question can also find notes "
        "citing the next recorded reply. A next_reply match indicates adjacency only. "
        "Pass the returned next_offset as offset for the next page.",
        _obj({
            "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": 10},
            "offset": {"type": "integer", "minimum": 0, "maximum": MAX_OFFSET, "default": 0},
        }, ("query",)),
    ),
}


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {"name": name, "description": desc, "inputSchema": schema}
        for name, (desc, schema) in _SCHEMAS.items()
    ]


def _check_value(spec: dict[str, Any], value: Any) -> None:
    kind = spec.get("type")
    if kind == "string":
        if not isinstance(value, str):
            raise InvalidArguments
        if len(value) < spec.get("minLength", 0) or len(value) > spec.get("maxLength", 1 << 20):
            raise InvalidArguments
        if "enum" in spec and value not in spec["enum"]:
            raise InvalidArguments
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidArguments
        if not spec.get("minimum", value) <= value <= spec.get("maximum", value):
            raise InvalidArguments
    else:  # pragma: no cover - schemas above only use string/integer
        raise InvalidArguments


def validate_arguments(name: str, arguments: Any) -> dict[str, Any]:
    """Strict schema check (unknown keys, wrong types, bools-as-ints all rejected)."""
    if name not in _SCHEMAS:
        raise InvalidArguments
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise InvalidArguments
    schema = _SCHEMAS[name][1]
    props: dict[str, Any] = schema["properties"]
    if set(arguments) - set(props) or set(schema["required"]) - set(arguments):
        raise InvalidArguments
    out: dict[str, Any] = {}
    for key, spec in props.items():
        if key in arguments:
            _check_value(spec, arguments[key])
            out[key] = arguments[key]
        elif "default" in spec:
            out[key] = spec["default"]
    return out


def guard_output(
    ctx: ToolContext, payload: dict[str, Any], lane: PrivacyLane
) -> dict[str, Any]:
    """Sanitize every string, then gate through the airlock bound to the server scope."""
    if lane.rank > ctx.binding.max_lane.rank:
        raise ToolUnavailable
    cleaned = sanitize_payload(payload, hosts=True, secrets=True)
    airlock = Airlock(
        destination="mcp:stdio",
        destination_lane=ctx.binding.max_lane,
        destination_project=ctx.binding.project_key,
        allow_cloud_egress=bool(ctx.config.privacy.allow_cloud_egress),
        hosts=True,
        secrets=True,
    )
    label = TaintLabel(lane, None if lane is PrivacyLane.CLOUD else ctx.binding.project_key)
    airlock.check(cleaned, label, trust=TrustTier.TRUSTED_USER)
    return cleaned


def config_stamp(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` of the config file, ``None`` when it does not exist."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def refresh_policy(ctx: ToolContext) -> None:
    """Re-read a changed config and open stores that appeared (contexts from ``open_context``).

    The binding (project, maximum lane) never changes. A config that no longer loads
    makes every call ``unavailable`` until it loads again.
    """
    if "config_stamp" not in ctx.extras:
        return
    stamp = config_stamp(ctx.paths.config_file)
    if stamp != ctx.extras["config_stamp"]:
        from aitopsy.config import load_config
        from aitopsy.mcp.knowledge import local_stores
        from aitopsy.mcp.server import kb_paths

        try:
            config = load_config(ctx.paths.config_file)
        except Exception as exc:  # fail closed until the operator fixes the file
            ctx.extras["config_failed"] = True
            raise ToolUnavailable from exc
        ctx.config = config
        ctx.stores = local_stores(ctx.paths, config)
        ctx.kb_paths = kb_paths(ctx.paths, config)
        ctx.extras["config_stamp"] = stamp
        ctx.extras.pop("config_failed", None)
    if ctx.extras.get("config_failed"):
        raise ToolUnavailable
    refresh_databases(ctx)
    if ctx.extras.get("unreadable"):  # exists but cannot be read honestly: fail closed
        raise ToolUnavailable


def _dispose(conn: sqlite3.Connection) -> None:
    from aitopsy.evidence.projection_history import clear_memo

    clear_memo(conn)
    with contextlib.suppress(sqlite3.Error):
        conn.close()


def refresh_databases(ctx: ToolContext) -> None:
    """Keep the held read connections true to the files at their paths.

    A connection whose file was replaced or removed, or whose sealed (``immutable``) read
    no longer matches the file, a sidecar or the directory's sealed state, is closed; a
    board or projection that exists is then (re)opened, which re-classifies it. One that
    can no longer be read honestly stays closed and its fixed guidance is kept in
    ``extras["unreadable"]`` (for the server's stderr); :func:`refresh_policy` then answers
    every call ``unavailable`` until it is readable again.
    """
    from aitopsy.board.connection import connect
    from aitopsy.board.readonly import ReadRefusedError, is_current
    from aitopsy.errors import AitopsyError

    unreadable: dict[str, str] = ctx.extras.setdefault("unreadable", {})
    for attr, path in (("board", ctx.paths.board_path),
                       ("projection", ctx.paths.state_dir / "projection.sqlite")):
        held = getattr(ctx, attr)
        if held is not None and not is_current(held):
            setattr(ctx, attr, None)
            _dispose(held)
        if getattr(ctx, attr) is not None:
            continue
        if not path.is_file():
            unreadable.pop(path.name, None)
            continue
        try:
            setattr(ctx, attr, connect(path, readonly=True))
            unreadable.pop(path.name, None)
        except ReadRefusedError as exc:
            unreadable[path.name] = str(exc.details.get("guidance") or exc.reason)
        except (AitopsyError, sqlite3.Error):
            pass  # still unavailable: the tools answer ``unavailable`` as before


def held_current(ctx: ToolContext) -> bool:
    """Every held read connection still reads the file at its path (``stat`` only)."""
    from aitopsy.board.readonly import is_current

    return all(conn is None or is_current(conn) for conn in (ctx.board, ctx.projection))


def call_tool(name: str, arguments: Any, context: ToolContext) -> dict[str, Any]:
    """Validate and run one tool; returns the gated structured result.

    Raises :class:`InvalidArguments` (protocol error) or :class:`ToolUnavailable`. A
    result read while a held database changed underneath is never served: the next call
    reopens it. The held board is read through one snapshot per call, so the withdrawals
    a tool loads and the events it checks live turns against come from the same commit.
    """
    from aitopsy.evidence.projection_identity import board_snapshot

    args = validate_arguments(name, arguments)
    refresh_policy(context)
    try:
        with board_snapshot(context.board):
            payload, lane = _dispatch(name, args, context)
        if not held_current(context):
            raise ToolUnavailable
        return guard_output(context, payload, lane)
    except (ToolUnavailable, InvalidArguments):
        raise
    except Exception as exc:  # every domain failure is one opaque code
        raise ToolUnavailable from exc


def _dispatch(
    name: str, args: dict[str, Any], ctx: ToolContext
) -> tuple[dict[str, Any], PrivacyLane]:
    if name == "aitopsy_open_span":
        from aitopsy.mcp.spans import open_span

        return open_span(ctx, args["span_ref"], args["context_turns"])
    if name == "aitopsy_repo_briefing":
        from aitopsy.mcp.briefing import repo_briefing

        return repo_briefing(ctx)
    if name == "aitopsy_record_feedback":
        from aitopsy.mcp.briefing import record_feedback

        return record_feedback(ctx, args["target_id"], args["verdict"], args["note"])
    from aitopsy.mcp.search import search_local

    return search_local(ctx, args["query"], args["limit"], args["offset"])


__all__ = [
    "MAX_CONTEXT_TURNS",
    "MAX_LIMIT",
    "MAX_NOTE",
    "MAX_OFFSET",
    "MAX_QUERY",
    "MAX_SPAN_REF",
    "UNAVAILABLE",
    "VERDICTS",
    "InvalidArguments",
    "ToolContext",
    "ToolUnavailable",
    "call_tool",
    "config_stamp",
    "guard_output",
    "held_current",
    "refresh_databases",
    "refresh_policy",
    "tool_definitions",
    "validate_arguments",
]
