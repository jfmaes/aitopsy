"""Preview-first, reversible ``aitopsy hook install`` / ``uninstall`` for coding harnesses.

Wires ``aitopsy hook mirror --detach ...`` into:

* **Claude Code:** ``~/.claude/settings.json`` (``hooks.Stop`` grouped array)
* **Codex:** ``~/.codex/hooks.json`` (``hooks.Stop`` grouped array)
* **Antigravity:** ``~/.gemini/config/hooks.json`` (top-level ``"aitopsy-mirror"`` with flat
  ``Stop`` list; passes ``--protocol=antigravity`` so stdout emits strict ``{"decision": ""}``)
* **Cursor:** ``~/.cursor/hooks.json`` (``{"version": 1, "hooks": {"stop": [...]}}``;
  passes ``--protocol=cursor`` so stdout emits strict ``{}``)
* **Grok Build:** ``~/.grok/hooks/aitopsy-mirror.json`` (standalone grouped ``hooks.Stop`` file)

Preview-only unless ``--commit`` is explicitly passed. Preserves all unrelated user settings
and hooks, resolves relative paths to absolute paths, and uses platform-appropriate shell
quoting (``shlex.join`` on POSIX, ``subprocess.list2cmdline`` on Windows ``cmd /c``).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import json
import ntpath
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aitopsy.errors import UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

SINGLE_HOOK_TARGETS: tuple[str, ...] = ("claude", "codex", "antigravity", "cursor", "grok")
HOOK_TARGETS: tuple[str, ...] = (*SINGLE_HOOK_TARGETS, "all")
_STOP_EVENT = "Stop"
_PROMPT_EVENT = "UserPromptSubmit"
_AGY_HOOK_NAME = "aitopsy-mirror"
_AGY_RECALL_HOOK_NAME = "aitopsy-recall"
_AGY_PREINV_EVENT = "PreInvocation"
_CURSOR_SESSION_START = "sessionStart"


def _reject_control_chars(value: str, label: str) -> str:
    if any(ch in value for ch in ("\x00", "\n", "\r")):
        raise UsageError(f"{label} must not contain control characters or newlines")
    return value


def _join_shell_command(argv: list[str], *, shell_style: str | None = None) -> str:
    style = shell_style or ("windows" if os.name == "nt" else "posix")
    if style == "windows":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def build_mirror_hook_command(
    *,
    out_dir: Path | None = None,
    push: bool = False,
    lane: str = "open",
    machine: str | None = None,
    config_path: str | None = None,
    state_dir: str | None = None,
    protocol: str = "default",
    shell_style: str | None = None,
) -> str:
    """Build a shell-escaped one-shot ``aitopsy hook mirror --detach`` command string."""
    argv = ["aitopsy", "hook", "mirror", "--detach"]
    if protocol in ("antigravity", "cursor"):
        argv.append(f"--protocol={protocol}")
    elif protocol != "default":
        raise UsageError(f"unsupported hook protocol: {protocol!r}")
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
    return _join_shell_command(argv, shell_style=shell_style)


def _is_aitopsy_hook_action_cmd(command: Any, action: str) -> bool:
    if not isinstance(command, str) or not command.strip():
        return False
    for posix_mode in (True, False):
        try:
            tokens = shlex.split(command, posix=posix_mode)
        except ValueError:
            continue
        # A Windows client may invoke the WSL installation directly. Never
        # interpret a shell string or look for a command inside arbitrary args.
        if (len(tokens) >= 4 and tokens[0].lower() == "wsl.exe"
                and tokens[1] == "--distribution" and tokens[3] == "--exec"):
            tokens = tokens[4:]
        if len(tokens) < 3:
            continue
        first = tokens[0].strip('"').strip("'")
        progs = (Path(first).name.lower(), ntpath.basename(first).lower())
        if (
            any(p in ("aitopsy", "aitopsy.exe") for p in progs)
            and tokens[1] == "hook"
            and tokens[2] == action
        ):
            return True
    return False


def _is_aitopsy_mirror_cmd(command: Any) -> bool:
    return _is_aitopsy_hook_action_cmd(command, "mirror")


def _is_aitopsy_recall_cmd(command: Any) -> bool:
    return _is_aitopsy_hook_action_cmd(command, "recall")


def build_recall_hook_command(
    *,
    harness: str,
    out_dir: Path | None = None,
    endpoint: str | None = None,
    token_env: str | None = None,
    project_only: bool = False,
    config_path: str | None = None,
    state_dir: str | None = None,
    shell_style: str | None = None,
) -> str:
    """Build a fast ``aitopsy hook recall`` command string for prompt/startup hooks."""
    argv = ["aitopsy", "hook", "recall", f"--harness={_reject_control_chars(harness, '--harness')}"]
    if endpoint:
        argv.append(f"--endpoint={_reject_control_chars(endpoint, '--endpoint')}")
        if token_env:
            argv.append(f"--token-env={_reject_control_chars(token_env, '--token-env')}")
    if out_dir is not None:
        raw_out = _reject_control_chars(str(out_dir.expanduser().resolve()), "--out")
        argv.append(f"--out={raw_out}")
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
    if project_only:
        argv.append("--project-only")
    return _join_shell_command(argv, shell_style=shell_style)


def _target_protocol(target_name: str) -> str:
    if target_name == "antigravity":
        return "antigravity"
    if target_name == "cursor":
        return "cursor"
    return "default"


def _target_file_map(root: Path) -> dict[str, Path]:
    return {
        "claude": root / ".claude" / "settings.json",
        "codex": root / ".codex" / "hooks.json",
        "antigravity": root / ".gemini" / "config" / "hooks.json",
        "cursor": root / ".cursor" / "hooks.json",
        "grok": root / ".grok" / "hooks" / "aitopsy-mirror.json",
    }


def _harness_dir_exists(root: Path, target_name: str) -> bool:
    probes = {
        "claude": (root / ".claude",),
        "codex": (root / ".codex",),
        "antigravity": (root / ".gemini" / "config", root / ".gemini"),
        "cursor": (root / ".cursor",),
        "grok": (root / ".grok",),
    }
    return any(p.is_dir() and not p.is_symlink() for p in probes[target_name])


def _resolve_target_files(target: str, base_dir: Path | None) -> list[tuple[str, Path]]:
    if target not in HOOK_TARGETS:
        raise UsageError(f"--target must be one of: {', '.join(HOOK_TARGETS)}")
    root = base_dir.expanduser() if base_dir is not None else Path.home()
    mapping = _target_file_map(root)
    if target == "all":
        present = [name for name in SINGLE_HOOK_TARGETS if _harness_dir_exists(root, name)]
        chosen = present if present else ["claude", "codex"]
        return [(name, mapping[name]) for name in chosen]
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


# -- Per-harness schema mergers -------------------------------------------------------------


def _install_grouped_stop(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    """Claude Code, Codex, and Grok Build grouped ``hooks.Stop`` schema."""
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


def _uninstall_grouped_stop(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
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


def _install_antigravity(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    """Antigravity ``~/.gemini/config/hooks.json`` named top-level entry with flat ``Stop``."""
    updated = copy.deepcopy(data)
    desired_handler = {"type": "command", "command": command}
    existing = updated.get(_AGY_HOOK_NAME)
    if existing is None:
        # Also check if an aitopsy mirror command was already placed under another top-level name
        for val in updated.values():
            if not isinstance(val, dict) or not isinstance(val.get(_STOP_EVENT), list):
                continue
            for item in val[_STOP_EVENT]:
                if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
                    if item.get("command") == command and item.get("type", "command") == "command":
                        return updated, "unchanged"
                    item["type"] = "command"
                    item["command"] = command
                    return updated, "updated"
        updated[_AGY_HOOK_NAME] = {_STOP_EVENT: [desired_handler]}
        return updated, "added"
    if not isinstance(existing, dict):
        raise UsageError(
            f"existing Antigravity hooks.json has non-object {_AGY_HOOK_NAME!r}; edit manually"
        )
    stop_list = existing.get(_STOP_EVENT)
    if stop_list is None:
        existing[_STOP_EVENT] = [desired_handler]
        return updated, "added"
    if not isinstance(stop_list, list):
        raise UsageError(
            f"existing Antigravity hooks.json has non-list {_AGY_HOOK_NAME}.Stop; edit manually"
        )
    for item in stop_list:
        if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
            if item.get("command") == command and item.get("type", "command") == "command":
                return updated, "unchanged"
            item["type"] = "command"
            item["command"] = command
            return updated, "updated"
    stop_list.append(desired_handler)
    return updated, "added"


def _uninstall_antigravity(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    removed = False
    for name in list(updated.keys()):
        spec = updated.get(name)
        if not isinstance(spec, dict):
            continue
        stop_list = spec.get(_STOP_EVENT)
        if not isinstance(stop_list, list):
            continue
        kept = [
            item
            for item in stop_list
            if not (isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")))
        ]
        if len(kept) != len(stop_list):
            removed = True
            if kept:
                spec[_STOP_EVENT] = kept
            else:
                spec.pop(_STOP_EVENT, None)
            if not spec or (name == _AGY_HOOK_NAME and set(spec) <= {"enabled"}):
                updated.pop(name, None)
    return updated, ("removed" if removed else "unchanged")


def _install_cursor(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    """Cursor ``~/.cursor/hooks.json`` (``version: 1``, flat ``hooks.stop`` list)."""
    updated = copy.deepcopy(data)
    if "version" not in updated:
        updated["version"] = 1
    hooks = updated.get("hooks")
    if hooks is None:
        hooks = {}
        updated["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise UsageError("existing Cursor hooks.json has non-object 'hooks'; edit manually")
    stop_list = hooks.get("stop")
    if stop_list is None:
        stop_list = []
        hooks["stop"] = stop_list
    elif not isinstance(stop_list, list):
        raise UsageError("existing Cursor hooks.json has non-list 'hooks.stop'; edit manually")
    for item in stop_list:
        if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
            if item.get("command") == command:
                return updated, "unchanged"
            item["command"] = command
            return updated, "updated"
    stop_list.append({"command": command})
    return updated, "added"


def _uninstall_cursor(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if not isinstance(hooks, dict):
        return updated, "unchanged"
    stop_list = hooks.get("stop")
    if not isinstance(stop_list, list):
        return updated, "unchanged"
    kept = [
        item
        for item in stop_list
        if not (isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")))
    ]
    if len(kept) == len(stop_list):
        return updated, "unchanged"
    if kept:
        hooks["stop"] = kept
    else:
        hooks.pop("stop", None)
    return updated, "removed"


def _install_grouped_event(
    data: dict[str, Any], event_name: str, command: str, matcher_fn: Any
) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if hooks is None:
        hooks = {}
        updated["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise UsageError("existing config has non-object 'hooks' field; edit manually")

    ev_list = hooks.get(event_name)
    if ev_list is None:
        ev_list = []
        hooks[event_name] = ev_list
    elif not isinstance(ev_list, list):
        raise UsageError(f"existing config has non-list 'hooks.{event_name}' field; edit manually")

    for group in ev_list:
        if not isinstance(group, dict):
            continue
        inner = group.get("hooks")
        if not isinstance(inner, list):
            continue
        for item in inner:
            if isinstance(item, dict) and matcher_fn(item.get("command")):
                if item.get("command") == command and item.get("type") == "command":
                    return updated, "unchanged"
                item["type"] = "command"
                item["command"] = command
                return updated, "updated"

    ev_list.append({
        "matcher": "",
        "hooks": [{"type": "command", "command": command}],
    })
    return updated, "added"


def _uninstall_grouped_event(
    data: dict[str, Any], event_name: str, matcher_fn: Any
) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if not isinstance(hooks, dict):
        return updated, "unchanged"
    ev_list = hooks.get(event_name)
    if not isinstance(ev_list, list):
        return updated, "unchanged"

    removed = False
    new_list: list[Any] = []
    for group in ev_list:
        if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
            new_list.append(group)
            continue
        kept_inner = [
            item
            for item in group["hooks"]
            if not (isinstance(item, dict) and matcher_fn(item.get("command")))
        ]
        if len(kept_inner) != len(group["hooks"]):
            removed = True
        if kept_inner:
            new_group = dict(group)
            new_group["hooks"] = kept_inner
            new_list.append(new_group)
    if not removed:
        return updated, "unchanged"
    if new_list:
        hooks[event_name] = new_list
    else:
        hooks.pop(event_name, None)
    if not hooks:
        updated.pop("hooks", None)
    return updated, "removed"


def _install_antigravity_recall(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    desired = {"type": "command", "command": command}
    existing = updated.get(_AGY_RECALL_HOOK_NAME)
    if existing is None:
        for val in updated.values():
            if not isinstance(val, dict) or not isinstance(val.get(_AGY_PREINV_EVENT), list):
                continue
            for item in val[_AGY_PREINV_EVENT]:
                if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
                    if item.get("command") == command and item.get("type", "command") == "command":
                        return updated, "unchanged"
                    item["type"] = "command"
                    item["command"] = command
                    return updated, "updated"
        updated[_AGY_RECALL_HOOK_NAME] = {_AGY_PREINV_EVENT: [desired]}
        return updated, "added"
    if not isinstance(existing, dict):
        raise UsageError(
            f"existing Antigravity hooks.json has non-object {_AGY_RECALL_HOOK_NAME!r}"
        )
    ev_list = existing.get(_AGY_PREINV_EVENT)
    if ev_list is None:
        existing[_AGY_PREINV_EVENT] = [desired]
        return updated, "added"
    if not isinstance(ev_list, list):
        raise UsageError(
            f"existing Antigravity hooks.json has non-list {_AGY_RECALL_HOOK_NAME}.PreInvocation"
        )
    for item in ev_list:
        if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
            if item.get("command") == command and item.get("type", "command") == "command":
                return updated, "unchanged"
            item["type"] = "command"
            item["command"] = command
            return updated, "updated"
    ev_list.append(desired)
    return updated, "added"


def _uninstall_antigravity_recall(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    removed = False
    for name in list(updated.keys()):
        spec = updated.get(name)
        if not isinstance(spec, dict):
            continue
        ev_list = spec.get(_AGY_PREINV_EVENT)
        if not isinstance(ev_list, list):
            continue
        kept = [
            item
            for item in ev_list
            if not (isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")))
        ]
        if len(kept) != len(ev_list):
            removed = True
            if kept:
                spec[_AGY_PREINV_EVENT] = kept
            else:
                spec.pop(_AGY_PREINV_EVENT, None)
            if not spec or (name == _AGY_RECALL_HOOK_NAME and set(spec) <= {"enabled"}):
                updated.pop(name, None)
    return updated, ("removed" if removed else "unchanged")


def _install_cursor_recall(data: dict[str, Any], command: str) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    if "version" not in updated:
        updated["version"] = 1
    hooks = updated.get("hooks")
    if hooks is None:
        hooks = {}
        updated["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise UsageError("existing Cursor hooks.json has non-object 'hooks'; edit manually")
    ev_list = hooks.get(_CURSOR_SESSION_START)
    if ev_list is None:
        ev_list = []
        hooks[_CURSOR_SESSION_START] = ev_list
    elif not isinstance(ev_list, list):
        raise UsageError("existing Cursor hooks.json has non-list 'hooks.sessionStart'")
    for item in ev_list:
        if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
            if item.get("command") == command:
                return updated, "unchanged"
            item["command"] = command
            return updated, "updated"
    ev_list.append({"command": command})
    return updated, "added"


def _uninstall_cursor_recall(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(data)
    hooks = updated.get("hooks")
    if not isinstance(hooks, dict):
        return updated, "unchanged"
    ev_list = hooks.get(_CURSOR_SESSION_START)
    if not isinstance(ev_list, list):
        return updated, "unchanged"
    kept = [
        item
        for item in ev_list
        if not (isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")))
    ]
    if len(kept) == len(ev_list):
        return updated, "unchanged"
    if kept:
        hooks[_CURSOR_SESSION_START] = kept
    else:
        hooks.pop(_CURSOR_SESSION_START, None)
    return updated, "removed"


def _apply_for_target(
    target_name: str,
    data: dict[str, Any],
    *,
    action: str,
    command: str | None,
    recall_command: str | None = None,
) -> tuple[dict[str, Any], str]:
    if target_name == "antigravity":
        if action == "install":
            assert command is not None
            out, op = _install_antigravity(data, command)
            if recall_command:
                out, op2 = _install_antigravity_recall(out, recall_command)
                op = op if op != "unchanged" else op2
            return out, op
        out, op = _uninstall_antigravity(data)
        out, op2 = _uninstall_antigravity_recall(out)
        return out, (op if op != "unchanged" else op2)
    if target_name == "cursor":
        if action == "install":
            assert command is not None
            out, op = _install_cursor(data, command)
            if recall_command:
                out, op2 = _install_cursor_recall(out, recall_command)
                op = op if op != "unchanged" else op2
            return out, op
        out, op = _uninstall_cursor(data)
        out, op2 = _uninstall_cursor_recall(out)
        return out, (op if op != "unchanged" else op2)
    if action == "install":
        assert command is not None
        out, op = _install_grouped_stop(data, command)
        if recall_command and target_name in ("claude", "codex"):
            out, op2 = _install_grouped_event(
                out, _PROMPT_EVENT, recall_command, _is_aitopsy_recall_cmd
            )
            op = op if op != "unchanged" else op2
        return out, op
    out, op = _uninstall_grouped_stop(data)
    if target_name in ("claude", "codex"):
        out, op2 = _uninstall_grouped_event(out, _PROMPT_EVENT, _is_aitopsy_recall_cmd)
        op = op if op != "unchanged" else op2
    return out, op


def plan_hook_file(
    target_name: str,
    target_path: Path,
    *,
    action: str,
    command: str | None = None,
    recall_command: str | None = None,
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

    delete_file = False
    if action == "install":
        assert command is not None
        after_dict, op = _apply_for_target(
            target_name,
            parsed,
            action="install",
            command=command,
            recall_command=recall_command,
        )
        if op == "unchanged" and existed:
            after_text = before_text
        else:
            after_text = json.dumps(after_dict, indent=2, ensure_ascii=False) + "\n"
    elif action == "uninstall":
        if not existed:
            op = "unchanged"
            after_text = ""
        else:
            after_dict, op = _apply_for_target(
                target_name, parsed, action="uninstall", command=None
            )
            if op == "unchanged":
                after_text = before_text
            elif target_name == "grok" and not after_dict:
                # Dedicated aitopsy-mirror.json file in ~/.grok/hooks/ can be deleted cleanly
                delete_file = True
                after_text = ""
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
    entry: dict[str, Any] = {
        "target": target_name,
        "path": str(target_path),
        "existed": existed,
        "op": op,
        "changed": op != "unchanged",
        "diff": diff,
        "_after_text": after_text,
        "_delete_file": delete_file,
    }
    if command is not None:
        entry["command"] = command
    if recall_command is not None:
        entry["recall_command"] = recall_command
    return entry


def _run_hook_mutation(
    args: argparse.Namespace, ctx: CommandContext, *, action: str
) -> dict[str, Any]:
    target = str(getattr(args, "target", None) or "claude")
    commit = bool(getattr(args, "commit", False))
    raw_dir = getattr(args, "dir", None)
    base_dir = Path(raw_dir).expanduser() if raw_dir else Path.home()
    if base_dir.is_symlink():
        raise UsageError(f"refusing to write through symlinked base directory: {base_dir}")

    resolved_out: Path | None = None
    explicit_machine: str | None = None
    push_flag = bool(getattr(args, "push", False))
    recall_flag = bool(getattr(args, "recall", False))
    endpoint_arg = getattr(args, "endpoint", None) or (
        ctx.config.sync.endpoint if recall_flag else None
    )
    token_env_arg = getattr(args, "token_env", None) or (
        ctx.config.sync.token_env if recall_flag else None
    )
    project_only_flag = bool(getattr(args, "project_only", False))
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
        if recall_flag and endpoint_arg:
            from aitopsy.remote.client import authorize_sync_endpoint

            endpoint_arg = authorize_sync_endpoint(str(endpoint_arg), lane="open", cfg=ctx.config)

    plans: list[dict[str, Any]] = []
    for name, path in _resolve_target_files(target, base_dir):
        cmd_for_target: str | None = None
        recall_cmd_for_target: str | None = None
        if action == "install":
            cmd_for_target = build_mirror_hook_command(
                out_dir=resolved_out,
                push=push_flag,
                lane=lane_val,
                machine=explicit_machine,
                config_path=str(raw_cfg_arg) if raw_cfg_arg else None,
                state_dir=str(raw_state_arg) if raw_state_arg else None,
                protocol=_target_protocol(name),
            )
            if recall_flag and name in ("claude", "codex", "antigravity", "cursor"):
                recall_cmd_for_target = build_recall_hook_command(
                    harness=name,
                    out_dir=resolved_out,
                    endpoint=str(endpoint_arg) if endpoint_arg else None,
                    token_env=str(token_env_arg) if token_env_arg else None,
                    project_only=project_only_flag,
                    config_path=str(raw_cfg_arg) if raw_cfg_arg else None,
                    state_dir=str(raw_state_arg) if raw_state_arg else None,
                )
        plans.append(
            plan_hook_file(
                name,
                path,
                action=action,
                command=cmd_for_target,
                recall_command=recall_cmd_for_target,
                stop_symlink_at=base_dir,
            )
        )

    writes = 0
    if commit:
        for plan in plans:
            if not plan["changed"]:
                continue
            p = Path(plan["path"])
            if plan.get("_delete_file"):
                try:
                    p.unlink()
                except OSError:
                    continue
                writes += 1
            else:
                _atomic_write_json_file(p, str(plan["_after_text"]))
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
            if recall_flag:
                parts.append("--recall")
                if endpoint_arg:
                    parts.append(f"--endpoint={endpoint_arg}")
                if token_env_arg:
                    parts.append(f"--token-env={token_env_arg}")
                if project_only_flag:
                    parts.append("--project-only")
        parts.append("--commit")
        return _join_shell_command(parts)

    public_files = [
        {k: v for k, v in p.items() if not k.startswith("_")}
        for p in plans
    ]
    result: dict[str, Any] = {
        "hook": action,
        "mode": "commit" if commit else "preview",
        "target": target,
        "writes": writes,
        "files": public_files,
    }
    if action == "install" and public_files:
        result["command"] = public_files[0].get("command")
    if not commit:
        result["commit_hint"] = _hint_cmd(action)
    elif action == "install":
        result["revert_hint"] = _hint_cmd("uninstall")
    return result


def run_hook_install(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Preview or commit ``aitopsy hook mirror --detach`` into harness hook config(s)."""
    return _run_hook_mutation(args, ctx, action="install")


def run_hook_uninstall(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Preview or remove ``aitopsy hook mirror`` and ``hook recall`` from harness config(s)."""
    return _run_hook_mutation(args, ctx, action="uninstall")


def _detect_hooks_in_doc(target_name: str, data: dict[str, Any]) -> tuple[bool, bool]:
    """Return ``(mirror_installed, recall_installed)`` for a parsed harness hook file."""
    mirror = False
    recall = False
    if target_name == "antigravity":
        for val in data.values():
            if not isinstance(val, dict):
                continue
            for item in val.get(_STOP_EVENT) or []:
                if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
                    mirror = True
            for item in val.get(_AGY_PREINV_EVENT) or []:
                if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
                    recall = True
        return mirror, recall
    if target_name == "cursor":
        hooks = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
        for item in hooks.get("stop") or []:
            if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
                mirror = True
        for item in hooks.get(_CURSOR_SESSION_START) or []:
            if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
                recall = True
        return mirror, recall
    hooks = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
    for grp in hooks.get(_STOP_EVENT) or []:
        if isinstance(grp, dict):
            for item in grp.get("hooks") or []:
                if isinstance(item, dict) and _is_aitopsy_mirror_cmd(item.get("command")):
                    mirror = True
    for grp in hooks.get(_PROMPT_EVENT) or []:
        if isinstance(grp, dict):
            for item in grp.get("hooks") or []:
                if isinstance(item, dict) and _is_aitopsy_recall_cmd(item.get("command")):
                    recall = True
    return mirror, recall


def run_hook_status(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    """Inspect installed Stop/Recall hooks across all 5 harnesses + sync ack state."""
    from aitopsy.commands.hook_cmd import read_hook_sync_state

    raw_dir = getattr(args, "dir", None)
    base_dir = Path(raw_dir).expanduser() if raw_dir else Path.home()
    mapping = _target_file_map(base_dir)
    harnesses: list[dict[str, Any]] = []
    for name in SINGLE_HOOK_TARGETS:
        path = mapping[name]
        exists = path.is_file() and not path.is_symlink()
        mirror_on = False
        recall_on = False
        parse_err: str | None = None
        if exists:
            try:
                raw = path.read_text(encoding="utf-8")
                doc = json.loads(raw) if raw.strip() else {}
                if isinstance(doc, dict):
                    mirror_on, recall_on = _detect_hooks_in_doc(name, doc)
            except (OSError, ValueError) as exc:
                parse_err = str(exc)
        row: dict[str, Any] = {
            "target": name,
            "path": str(path),
            "config_exists": exists,
            "mirror_installed": mirror_on,
            "recall_installed": recall_on,
            "recall_supported": name in ("claude", "codex", "antigravity", "cursor"),
        }
        if parse_err:
            row["error"] = parse_err
        harnesses.append(row)

    sync_state = read_hook_sync_state(ctx.paths.cache_dir)
    return {
        "hook": "status",
        "dir": str(base_dir),
        "harnesses": harnesses,
        "last_mirror": sync_state.get("last_mirror"),
        "sync": list(sync_state.get("entries", {}).values()),
    }


__all__ = [
    "HOOK_TARGETS",
    "SINGLE_HOOK_TARGETS",
    "build_mirror_hook_command",
    "plan_hook_file",
    "run_hook_install",
    "run_hook_uninstall",
]
