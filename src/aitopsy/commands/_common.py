"""Shared helpers for command handlers: board access, JSON shaping, lazy modules, config writes."""

from __future__ import annotations

import dataclasses
import enum
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePath
from types import ModuleType
from typing import TYPE_CHECKING, Any

from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.errors import ConfigError, MissingDependencyError, UsageError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aitopsy.cli import CommandContext


@contextmanager
def board(ctx: CommandContext, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Diagnostics and previews never create or migrate the operator's state."""
    if readonly:
        conn = connect(ctx.paths.board_path, readonly=True)
    else:
        ctx.paths.ensure()
        conn = open_board(ctx.paths.board_path)
    try:
        yield conn
    finally:
        conn.close()


def jsonable(value: Any) -> Any:
    """Recursively convert dataclasses, enums, paths, and tuples into JSON-safe values."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, PurePath):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return jsonable(to_dict())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        items = [jsonable(v) for v in value]
        return sorted(items, key=str) if isinstance(value, set | frozenset) else items
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def as_result(value: Any, key: str = "result") -> dict[str, Any]:
    shaped = jsonable(value)
    return shaped if isinstance(shaped, dict) else {key: shaped}


def optional_module(name: str) -> ModuleType | None:
    """Import ``name`` or return ``None`` when that module (not a dependency of it) is absent."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == name or name.startswith(exc.name + ".")):
            return None
        raise


def require(module_name: str, attr: str, *, command: str) -> Any:
    """Return ``module.attr`` or raise :class:`MissingDependencyError` (exit 3)."""
    module = optional_module(module_name)
    target = getattr(module, attr, None) if module is not None else None
    if not callable(target):
        raise MissingDependencyError(
            f"`aitopsy {command}` needs {module_name}.{attr}, which this build does not provide",
            details={"module": module_name, "attribute": attr, "command": command},
        )
    return target


def read_json_input(source: str) -> Any:
    """Read a JSON document from a file path, or from stdin when ``source == '-'``."""
    try:
        if source == "-":
            text = sys.stdin.read()
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise UsageError(f"input file not found: {source}", details={"path": source})
            text = path.read_text(encoding="utf-8")
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"input is not valid JSON: {exc}", details={"source": source}) from exc


def scalar_count(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> int:
    row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def latest_run_id(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT run_id FROM runs ORDER BY created_at DESC, run_id DESC").fetchone()
    return None if row is None else str(row["run_id"])


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".aitopsy-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# -- minimal TOML writer for config.toml updates ----------------------------------------
def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{json.dumps(str(k))} = {_toml_value(v)}" for k, v in value.items())
        return "{" + inner + "}" if inner else "{}"
    raise ConfigError(f"cannot serialize {type(value).__name__} to TOML")


def dump_toml(data: Mapping[str, Mapping[str, Any]]) -> str:
    """Serialize ``{section: {key: value}}`` (scalars, string lists, inline tables)."""
    lines: list[str] = ["# Managed by `aitopsy answer`; edit freely (validated on load).", ""]
    for section in sorted(data):
        values = {k: v for k, v in data[section].items() if v is not None}
        if not values:
            continue
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {_toml_value(values[key])}" for key in sorted(values))
        lines.append("")
    return "\n".join(lines)


def update_config(config_file: Path, updates: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Merge ``updates`` into ``config_file`` after full validation; return the merged mapping."""
    current: dict[str, Any] = {}
    if config_file.is_file():
        try:
            current = tomllib.loads(config_file.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {config_file}: {exc}") from exc
    merged = {k: dict(v) if isinstance(v, dict) else v for k, v in current.items()}
    for section, values in updates.items():
        table = merged.setdefault(section, {})
        if not isinstance(table, dict):
            raise ConfigError(f"[{section}] must be a table")
        table.update(values)
    config_from_mapping(merged, source_path=str(config_file))  # validate before writing
    atomic_write_text(config_file, dump_toml(merged))
    return merged


__all__ = [
    "as_result",
    "atomic_write_text",
    "board",
    "dump_toml",
    "jsonable",
    "latest_run_id",
    "optional_module",
    "read_json_input",
    "require",
    "scalar_count",
    "update_config",
]
