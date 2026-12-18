"""Targeted harness config and workflow/memory patches (``A1``, ``A6``-``A10``).

JSON patches preserve existing key order and only touch the addressed key path;
lists are merged as order-preserving unions so user entries are never dropped.
Markdown patches live inside aitopsy-managed blocks so user prose is untouched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from aitopsy.actuators.diffing import (
    CompiledPatch,
    build_patch_set,
    estimate_tokens,
    file_patch,
    read_managed_block,
    upsert_managed_block,
)
from aitopsy.domain.utilization import ActuatorId
from aitopsy.errors import UsageError

MAX_ACTIVE_HABIT_CARDS = 2
_CARD_RE = re.compile(r"^- \[(?P<id>[A-Za-z0-9_.:-]+)\] (?P<text>.+)$")


def _compiled(
    actuator: ActuatorId,
    target: str,
    old: str | None,
    new: str,
    proposal_id: str,
    notes: Sequence[str] = (),
    *,
    counts_context: bool = False,
) -> CompiledPatch:
    patches = () if old == new else (file_patch(target, old, new),)
    delta = estimate_tokens(new) - estimate_tokens(old or "") if counts_context else 0
    return CompiledPatch(actuator, build_patch_set(proposal_id, patches, delta), tuple(notes))


def _load_json(current_text: str | None, target: str) -> dict[str, Any]:
    if current_text is None or not current_text.strip():
        return {}
    try:
        data = json.loads(current_text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"{target} is not strict JSON ({exc}); refusing to patch") from exc
    if not isinstance(data, dict):
        raise UsageError(f"{target} must contain a JSON object at the top level")
    return data


def _set_path(
    data: dict[str, Any], key_path: Sequence[str], value: Any, *, union: bool, target: str
) -> None:
    if not key_path:
        raise UsageError("key_path must not be empty")
    node = data
    for key in key_path[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise UsageError(f"{target}: {'.'.join(key_path)} crosses a non-object value")
        node = child
    leaf = key_path[-1]
    if union:
        existing = node.get(leaf, [])
        if not isinstance(existing, list) or not isinstance(value, list):
            raise UsageError(f"{target}: union requires list values at {'.'.join(key_path)}")
        node[leaf] = list(dict.fromkeys([*existing, *value]))
    else:
        node[leaf] = value


def _dump(current_text: str | None, data: dict[str, Any]) -> str:
    if current_text is not None and current_text.strip() and json.loads(current_text) == data:
        return current_text  # semantic no-op: keep the user's formatting byte-for-byte
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def json_set_patch(
    target: str,
    current_text: str | None,
    key_path: Sequence[str],
    value: Any,
    *,
    proposal_id: str,
    actuator: ActuatorId,
    union: bool = False,
) -> CompiledPatch:
    """Set (or list-union) ``value`` at ``key_path`` inside a JSON config file."""
    data = _load_json(current_text, target)
    _set_path(data, key_path, value, union=union, target=target)
    new = _dump(current_text, data)
    return _compiled(
        actuator, target, current_text, new, proposal_id, [f"set {'.'.join(key_path)}"]
    )


def permission_allowlist_patch(
    target: str,
    current_text: str | None,
    families: Sequence[str],
    *,
    proposal_id: str,
    key_path: Sequence[str] = ("permissions", "allow"),
    entry_format: str = "Bash({family}:*)",
) -> CompiledPatch:
    """``A1``: allowlist read-only command families confirmed by ``D1``."""
    entries = [entry_format.format(family=f) for f in sorted(dict.fromkeys(families))]
    return json_set_patch(
        target, current_text, key_path, entries,
        proposal_id=proposal_id, actuator=ActuatorId.A1, union=True,
    )  # fmt: skip


def routing_defaults_patch(
    target: str,
    current_text: str | None,
    routing: Mapping[str, Mapping[str, str]],
    *,
    proposal_id: str,
    key_path: Sequence[str] = ("aitopsy", "routing"),
) -> CompiledPatch:
    """``A6``: empirical per-task-class model/effort defaults (``D8``/``D9``)."""
    value = {cls: dict(sorted(v.items())) for cls, v in sorted(routing.items())}
    return json_set_patch(
        target, current_text, key_path, value, proposal_id=proposal_id, actuator=ActuatorId.A6
    )


_SKILL_PATH_RE = re.compile(r"(?:\.claude/skills|\.agents/skills|skills)/[^/\\]+/SKILL\.md")


def delete_skill_patch(
    target: str,
    current_text: str | None,
    *,
    proposal_id: str,
    actuator: ActuatorId = ActuatorId.A4,
) -> CompiledPatch:
    """Retire an unused skill by emitting a ``PatchOp.DELETE`` on its ``SKILL.md``."""
    if not _SKILL_PATH_RE.fullmatch(target):
        raise UsageError(f"refusing non-skill delete target: {target!r}")
    if current_text is None:
        return CompiledPatch(actuator, build_patch_set(proposal_id, (), 0), ("already absent",))
    patches = (file_patch(target, current_text, None),)
    notes = (f"delete {target}",)
    pset = build_patch_set(proposal_id, patches, -estimate_tokens(current_text))
    return CompiledPatch(actuator, pset, notes)


def _disable_plugin(data: dict[str, Any], plugin: str, target: str) -> None:
    ep = data.get("enabledPlugins")
    if isinstance(ep, dict) and plugin in ep:
        if isinstance(ep[plugin], dict):
            ep[plugin]["enabled"] = False
        else:
            ep[plugin] = False
        return
    for key in ("plugins", "plugin"):
        raw = data.get(key)
        if isinstance(raw, dict) and plugin in raw:
            if isinstance(raw[plugin], dict):
                raw[plugin]["enabled"] = False
            else:
                raw[plugin] = False
            return
        if isinstance(raw, list):
            changed = False
            kept = []
            for item in raw:
                if isinstance(item, str) and item == plugin:
                    changed = True
                    continue
                if isinstance(item, dict) and item.get("name") == plugin:
                    item["enabled"] = False
                    changed = True
                kept.append(item)
            if changed:
                data[key] = kept
                return
    raise UsageError(f"{target}: unknown plugin {plugin!r}")


def context_hygiene_patch(
    target: str,
    current_text: str | None,
    *,
    proposal_id: str,
    split_after_turns: int | None = None,
    disable_mcp_servers: Sequence[str] = (),
    disable_plugins: Sequence[str] = (),
) -> CompiledPatch:
    """``A7``: session-split nudge threshold and disabling unused MCP servers/plugins."""
    if split_after_turns is None and not disable_mcp_servers and not disable_plugins:
        raise UsageError(
            "context_hygiene_patch needs split_after_turns, disable_mcp_servers, or disable_plugins"
        )
    if split_after_turns is not None and split_after_turns < 1:
        raise UsageError("split_after_turns must be >= 1")
    data = _load_json(current_text, target)
    notes: list[str] = []
    if split_after_turns is not None:
        _set_path(
            data, ("aitopsy", "context", "split_after_turns"),
            split_after_turns, union=False, target=target,
        )
        notes.append(f"split_after_turns={split_after_turns}")
    servers = data.get("mcpServers")
    opencode_mcp = data.get("mcp")
    for server in sorted(set(disable_mcp_servers)):
        if isinstance(servers, dict) and isinstance(servers.get(server), dict):
            servers[server]["disabled"] = True
        elif isinstance(opencode_mcp, dict) and isinstance(opencode_mcp.get(server), dict):
            opencode_mcp[server]["enabled"] = False
        else:
            raise UsageError(f"{target}: unknown MCP server {server!r}")
        notes.append(f"disable MCP server {server}")
    for plugin in sorted(set(disable_plugins)):
        _disable_plugin(data, plugin, target)
        notes.append(f"disable plugin {plugin}")
    new = _dump(current_text, data)
    return _compiled(ActuatorId.A7, target, current_text, new, proposal_id, notes)


def subagent_policy_patch(
    target: str,
    current_text: str | None,
    *,
    proposal_id: str,
    max_fanout: int,
    skip_for_classes: Sequence[str] = ("trivial_qa",),
) -> CompiledPatch:
    """``A9``: fan-out ceiling and ceremony gate removal for low-value classes (``D7``)."""
    value = {"max_fanout": max_fanout, "skip_for_classes": sorted(set(skip_for_classes))}
    return json_set_patch(
        target, current_text, ("aitopsy", "subagents"), value,
        proposal_id=proposal_id, actuator=ActuatorId.A9,
    )  # fmt: skip


def memory_map_patch(
    target: str,
    current_text: str | None,
    entries: Sequence[tuple[str, str]],
    *,
    proposal_id: str,
) -> CompiledPatch:
    """``A8``: repo architecture/memory map of repeatedly rediscovered files (``D3``)."""
    lines = ["## Repo map (aitopsy)", ""] + [
        f"- `{path}` — {' '.join(purpose.split())}"
        for path, purpose in sorted(dict(entries).items())
    ]
    new = upsert_managed_block(current_text or "", "memory-map", "\n".join(lines))
    return _compiled(
        ActuatorId.A8, target, current_text, new, proposal_id,
        [f"{len(entries)} map entries"], counts_context=True,
    )  # fmt: skip


def workflow_gate_patch(
    target: str,
    current_text: str | None,
    task_class: str,
    steps: Sequence[str],
    *,
    proposal_id: str,
) -> CompiledPatch:
    """``A9``: per-task-class plan-first workflow gate (``D6``)."""
    if not re.fullmatch(r"[a-z_]{2,32}", task_class) or not steps:
        raise UsageError("workflow gate needs a snake_case task class and >= 1 step")
    lines = [f"## Plan-first gate: {task_class}", ""]
    lines += [f"{i}. {' '.join(s.split())}" for i, s in enumerate(steps, start=1)]
    new = upsert_managed_block(current_text or "", f"workflow-{task_class}", "\n".join(lines))
    return _compiled(
        ActuatorId.A9, target, current_text, new, proposal_id,
        [f"gate {task_class}"], counts_context=True,
    )  # fmt: skip


def habit_card_patch(
    target: str,
    current_text: str | None,
    card_id: str,
    text: str,
    *,
    proposal_id: str,
    max_active: int = MAX_ACTIVE_HABIT_CARDS,
) -> CompiledPatch:
    """``A10``: activate a habit card, retiring the oldest beyond ``max_active``."""
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", card_id) or not text.strip():
        raise UsageError("habit card needs a valid id and text")
    body = read_managed_block(current_text or "", "habit-cards") or ""
    cards = [(m["id"], m["text"]) for ln in body.splitlines() if (m := _CARD_RE.match(ln))]
    cards = [c for c in cards if c[0] != card_id] + [(card_id, " ".join(text.split()))]
    retired = [cid for cid, _ in cards[: max(0, len(cards) - max_active)]]
    cards = cards[-max_active:]
    rendered = "\n".join(f"- [{cid}] {ctext}" for cid, ctext in cards)
    new = upsert_managed_block(current_text or "", "habit-cards", rendered)
    notes = [f"active cards: {', '.join(c for c, _ in cards)}"]
    notes += [f"retired card {cid}" for cid in retired]
    return _compiled(
        ActuatorId.A10, target, current_text, new, proposal_id, notes, counts_context=True
    )


__all__ = [
    "MAX_ACTIVE_HABIT_CARDS",
    "context_hygiene_patch",
    "delete_skill_patch",
    "habit_card_patch",
    "json_set_patch",
    "memory_map_patch",
    "permission_allowlist_patch",
    "routing_defaults_patch",
    "subagent_policy_patch",
    "workflow_gate_patch",
]
