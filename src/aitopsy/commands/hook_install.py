"""Preview-first, reversible ``aitopsy hook install`` / ``uninstall`` for coding harnesses.

Wires ``aitopsy hook mirror --detach ...`` into Claude Code (``~/.claude/settings.json``)
and/or Codex (``~/.codex/hooks.json``) under ``hooks.Stop`` without overwriting any
existing user settings or hooks. Preview-only unless ``--commit`` is explicitly passed.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.errors import UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

HOOK_TARGETS: tuple[str, ...] = ("claude", "codex", "all")
_STOP_EVENT = "Stop"


def _reject_control_chars(value: str, label: str) -> str:
    if any(ch in value for ch in ("\x00", "\n", "\r")):
        raise UsageError(f"{label} must not contain control characters or newlines")
    return value


def build_mirror_hook_command(
    *,
    out_dir: Path | None = None,
    push: bool = False,
    lane: str = "open",
    machine: str | None = None,
    config_path: str | None = None,
    state_dir: str | None = None,
) -> str:
    """Build a shell-escaped one-shot ``aitopsy hook mirror --detach`` command string."""
    argv = ["aitopsy", "hook", "mirror", "--detach"]
    if out_dir is not None:
        raw_out = _reject_control_chars(str(out_dir.expanduser().resolve()), "--out")
        argv.append(f"--out={raw_out}")
    if machine is not None:
        raw_mach = _reject_control_chars(machine, "--machine")
        argv.append(f"--machine={raw_mach}")
    if config_path is not None:
        raw_cfg = _reject_control_chars(
            str(Path(config_path).expanduser().resolve()), "--config"
        )
        argv.append(f"--config={raw_cfg}")
    if state_dir is not None:
        raw_state = _reject_control_chars(
            str(Path(state_dir).expanduser().resolve()), "--state-dir"
        )
        argv.append(f"--state-dir={raw_state}")
    if push:
        argv.append("--push")
        if lane != "open":
            argv.append(f"--lane={_reject_control_chars(lane, '--lane')}")
    return shlex.join(argv)


def _is_aitopsy_mirror_cmd(command: Any) -> bool:
    if not isinstance(command, str) or not command.strip():
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if len(tokens) < 3:
        return False
    prog = Path(tokens[0]).name.lower()
    if prog not in ("aitopsy", "aitopsy.exe"):
        return False
    return tokens[1] == "hook" and tokens[2] == "mirror"


def _resolve_target_files(target: str, base_dir: Path | None) -> list[tuple[str, Path]]:
    if target not in HOOK_TARGETS:
        raise UsageError(f"--target must be one of: {', '.join(HOOK_TARGETS)}")
    root = base_dir.expanduser() if base_dir is not None else Path.home()
    mapping = {
        "claude": root / ".claude" / "settings.json",
        "codex": root / ".codex" / "hooks.json",
    }
    if target == "all":
        return [("claude", mapping["claude"]), ("codex", mapping["codex"])]
    return [(target, mapping[target])]


def _check_no_symlink(path: Path, *, stop_at: Path) -> None:
    if path.is_symlink():
        raise UsageError(f"refusing to modify symlinked hook config: {path}")
    cur = path.parent
    while True:
        if cur.is_symlink():
            raise UsageError(f"refusing to write through symlinked directory: {cur}")
        if cur == stop_at or cur == cur.parent:
            break
        cur = cur.parent


def _atomic_write_json_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    existing_mode: int | None = None
    if existed and os.name == "posix":
        with contextlib.suppress(OSError):
            existing_mode = path.stat().st_mode & 0o777
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp, existing_mode if existing_mode is not None else 0o600)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _apply_install_dict(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if hooks is None:
        hooks = {}
        updated["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise UsageError("existing config has non-object 'hooks' field; edit manually")

    stop_list = hooks.get(_STOP_EVENT)
    if stop_list is None:
        stop_list = []
        hooks[_STOP_EVENT] = stop_list
    elif not isinstance(stop_list, list):
        raise UsageError("existing config has non-list 'hooks.Stop' field; edit manually")

    # Update existing aitopsy hook mirror entry in place if present (idempotent)
    for group in stop_list:
        if not isinstance(group, dict):
            continue
        inner = group.get("hooks")
        if not isinstance(inner, list):
            continue
        for item in inner:
            if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
                if item.get("command") == command and item.get("type") == "command":
                    return updated, "unchanged"
                item["type"] = "command"
                item["command"] = command
                return updated, "updated"

    stop_list.append({
        "matcher": "",
        "hooks": [{"type": "command", "command": command}],
    })
    return updated, "added"


def _apply_uninstall_dict(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if not isinstance(hooks, dict):
        return updated, "unchanged"
    stop_list = hooks.get(_STOP_EVENT)
    if not isinstance(stop_list, list):
        return updated, "unchanged"

    removed = False
    new_stop: list[Any] = []
    for group in stop_list:
        if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
            new_stop.append(group)
            continue
        kept_inner = [
            item
            for item in group["hooks"]
            if not (isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")))
        ]
        if len(kept_inner) != len(group["hooks"]):
            removed = True
        if kept_inner:
            new_group = dict(group)
            new_group["hooks"] = kept_inner
            new_stop.append(new_group)
    if not removed:
        return updated, "unchanged"
    if new_stop:
        hooks[_STOP_EVENT] = new_stop
    else:
        hooks.pop(_STOP_EVENT, None)
    if not hooks:
        updated.pop("hooks", None)
    return updated, "removed"


def plan_hook_file(
    target_name: str,
    target_path: Path,
    *,
    action: str,
    command: str | None = None,
    stop_symlink_at: Path,
) -> dict[str, Any]:
    """Compute the exact before/after JSON and unified diff without writing to disk."""
    _check_no_symlink(target_path, stop_at=stop_symlink_at)
    if target_path.exists() and target_path.is_dir():
        raise UsageError(f"hook config path is a directory, expected a file: {target_path}")
    existed = target_path.is_file()
    if existed:
        before_text = target_path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(before_text) if before_text.strip() else {}
        except ValueError as exc:
            raise UsageError(
                f"cannot parse existing JSON in {target_path}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise UsageError(f"expected top-level JSON object in {target_path}")
    else:
        before_text = ""
        parsed = {}

    if action == "install":
        assert command is not None
        after_dict, op = _apply_install_dict(parsed, command)
        if op == "unchanged" and existed:
            after_text = before_text
        else:
            after_text = json.dumps(after_dict, indent=2, ensure_ascii=False) + "\n"
    elif action == "uninstall":
        if not existed:
            op = "unchanged"
            after_text = ""
        else:
            after_dict, op = _apply_uninstall_dict(parsed)
            if op == "unchanged":
                after_text = before_text
            else:
                after_text = json.dumps(after_dict, indent=2, ensure_ascii=False) + "\n"
    else:
        raise UsageError(f"unsupported hook action: {action!r}")

    diff = "".join(
        difflib.unified_diff(
            before_text.splitlines(keepends=True),
            after_text.splitlines(keepends=True),
            fromfile=f"a/{target_path.name}",
            tofile=f"b/{target_path.name}",
        )
    )
    return {
        "target": target_name,
        "path": str(target_path),
        "existed": existed,
        "op": op,
        "changed": op != "unchanged",
        "diff": diff,
        "_after_text": after_text,
    }


def _run_hook_mutation(
    args: argparse.Namespace, ctx: CommandContext, *, action: str
) -> dict[str, Any]:
    target = str(getattr(args, "target", None) or "claude")
    commit = bool(getattr(args, "commit", False))
    raw_dir = getattr(args, "dir", None)
    base_dir = Path(raw_dir).expanduser() if raw_dir else Path.home()
    if base_dir.is_symlink():
        raise UsageError(f"refusing to write through symlinked base directory: {base_dir}")

    command: str | None = None
    resolved_out: Path | None = None
    explicit_machine: str | None = None
    push_flag = bool(getattr(args, "push", False))
    lane_val = str(getattr(args, "lane", None) or "open")
    raw_cfg_arg = getattr(args, "config", None)
    raw_state_arg = getattr(args, "state_dir", None)
    if action == "install":
        raw_out = getattr(args, "out", None) or ctx.config.transcripts.out
        if raw_out is not None:
            _reject_control_chars(str(raw_out), "--out")
            resolved_out = Path(str(raw_out)).expanduser().resolve()
        explicit_machine = getattr(args, "machine", None)
        if explicit_machine is not None:
            from aitopsy.transcripts import resolve_machine_label

            explicit_machine = resolve_machine_label(explicit_machine)
        command = build_mirror_hook_command(
            out_dir=resolved_out,
            push=push_flag,
            lane=lane_val,
            machine=explicit_machine,
            config_path=str(raw_cfg_arg) if raw_cfg_arg else None,
            state_dir=str(raw_state_arg) if raw_state_arg else None,
        )

    plans = [
        plan_hook_file(
            name,
            path,
            action=action,
            command=command,
            stop_symlink_at=base_dir,
        )
        for name, path in _resolve_target_files(target, base_dir)
    ]

    writes = 0
    if commit:
        for plan in plans:
            if plan["changed"]:
                _atomic_write_json_file(Path(plan["path"]), str(plan["_after_text"]))
                writes += 1

    def _hint_cmd(hint_action: str) -> str:
        parts = ["aitopsy"]
        if raw_cfg_arg:
            parts.append(f"--config={Path(str(raw_cfg_arg)).expanduser().resolve()}")
        if raw_state_arg:
            parts.append(f"--state-dir={Path(str(raw_state_arg)).expanduser().resolve()}")
        parts.extend(["hook", hint_action, f"--target={target}"])
        if raw_dir:
            parts.append(f"--dir={base_dir.resolve()}")
        if hint_action == "install":
            if resolved_out is not None:
                parts.append(f"--out={resolved_out}")
            if explicit_machine is not None:
                parts.append(f"--machine={explicit_machine}")
            if push_flag:
                parts.append("--push")
                if lane_val != "open":
                    parts.append(f"--lane={lane_val}")
        parts.append("--commit")
        return shlex.join(parts)

    public_files = [{k: v for k, v in p.items() if k != "_after_text"} for p in plans]
    result: dict[str, Any] = {
        "hook": action,
        "mode": "commit" if commit else "preview",
        "target": target,
        "writes": writes,
        "files": public_files,
    }
    if command is not None:
        result["command"] = command
    if not commit:
        result["commit_hint"] = _hint_cmd(action)
    elif action == "install":
        result["revert_hint"] = _hint_cmd("uninstall")
    return result


def run_hook_install(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Preview or commit ``aitopsy hook mirror --detach`` into harness hook config(s)."""
    return _run_hook_mutation(args, ctx, action="install")


def run_hook_uninstall(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Preview or remove ``aitopsy hook mirror`` from harness hook config(s)."""
    return _run_hook_mutation(args, ctx, action="uninstall")


__all__ = [
    "HOOK_TARGETS",
    "build_mirror_hook_command",
    "plan_hook_file",
    "run_hook_install",
    "run_hook_uninstall",
]
