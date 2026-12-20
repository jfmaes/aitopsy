"""Ultra-lightweight fail-open prompt-time recall hook (100% stdlib + ``aitopsy.recall``).

Designed for early dispatch BEFORE heavy ``aitopsy.cli`` command registration so
``aitopsy hook recall`` runs in tens of milliseconds.

* **Fail-open for the harness:** Always exits ``0`` and prints valid JSON for the
  target harness so slow networks or missing mirrors never block a chat turn.
* **Fail-closed for privacy:** Refuses recall inside ``.aitopsy-private`` or
  restricted workspaces, defaults strictly to the ``open/`` lane, never logs
  raw prompts, and wraps recalled pointers in ``<aitopsy-recalled-context>``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, TextIO

from aitopsy.recall import (
    DEFAULT_MAX_CHARS,
    DEFAULT_RECALL_LIMIT,
    discover_lane_machine_dirs,
    format_recall_context,
    is_restricted_cwd,
    recall_conversations,
    recall_remote,
)

HARNESS_PROTOCOLS = ("claude", "codex", "antigravity", "cursor", "raw")
_UNSCOPED_NAMES = frozenset({"jenkins", "projects", "tmp", "scratch", "workspace", "home", "users"})


def _read_stdin_event(stream: TextIO) -> dict[str, Any]:
    try:
        if stream.isatty():
            return {}
        raw = stream.read(256 * 1024).strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_project_from_cwd(cwd: str | None) -> str | None:
    if not cwd:
        return None
    p = Path(cwd).expanduser()
    if not p.exists():
        return None
    if ".t3/scratch" in p.as_posix().lower():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(p), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=0.3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            root_name = Path(proc.stdout.strip()).name.lower()
            slug = re.sub(r"[^a-z0-9._-]+", "-", root_name).strip("-")
            if slug and slug not in _UNSCOPED_NAMES:
                return slug
    except Exception:
        pass
    name = re.sub(r"[^a-z0-9._-]+", "-", p.name.lower()).strip("-")
    return name if (name and name not in _UNSCOPED_NAMES) else None


def _extract_event_fields(
    harness: str, event: dict[str, Any]
) -> tuple[str, str | None, list[str], bool]:
    """Return ``(prompt, cwd, session_ids, should_skip)`` for a harness hook event."""
    cwd: str | None = None
    raw_cwd = event.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        cwd = raw_cwd.strip()
    elif isinstance(event.get("workspacePaths"), list) and event["workspacePaths"]:
        first = event["workspacePaths"][0]
        if isinstance(first, str) and first.strip():
            cwd = first.strip()
    elif isinstance(event.get("workspace_roots"), list) and event["workspace_roots"]:
        first = event["workspace_roots"][0]
        if isinstance(first, str) and first.strip():
            cwd = first.strip()

    sids: list[str] = []
    for key in ("session_id", "conversationId", "rootConversationId", "conversation_id"):
        val = event.get(key)
        if isinstance(val, str) and val.strip():
            sids.append(val.strip())

    if harness == "antigravity":
        # PreInvocation fires before EVERY model call in a turn; only recall on invocationNum == 0
        inv = event.get("invocationNum")
        if isinstance(inv, int) and inv != 0:
            return "", cwd, sids, True
        prompt = str(event.get("lastUserInput") or "")
        return prompt, cwd, sids, False

    if harness == "cursor":
        # Cursor sessionStart has no user prompt; build a project-scoped startup query if available
        prompt = str(event.get("prompt") or "")
        return prompt, cwd, sids, False

    # Claude Code / Codex UserPromptSubmit (or raw)
    prompt = str(event.get("prompt") or event.get("lastUserInput") or "")
    return prompt, cwd, sids, False


def _format_harness_output(harness: str, context: str, result: dict[str, Any]) -> dict[str, Any]:
    if harness == "raw":
        return result
    if not context:
        if harness == "antigravity":
            return {}
        return {}
    if harness in ("claude", "codex"):
        return {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": context,
            }
        }
    if harness == "antigravity":
        return {
            "injectSteps": [{"systemMessage": {"systemMessage": context}}],
            "terminationBehavior": "",
        }
    if harness == "cursor":
        return {"additional_context": context}
    return {}


def _load_injected_conv_ids(dedup_path: Path | None, session_key: str | None) -> set[str]:
    if dedup_path is None or not session_key or dedup_path.is_symlink() or not dedup_path.is_file():
        return set()
    try:
        data = json.loads(dedup_path.read_text(encoding="utf-8"))
        entries = data.get("sessions") if isinstance(data, dict) else None
        if isinstance(entries, dict) and isinstance(entries.get(session_key), list):
            return {str(c) for c in entries[session_key] if isinstance(c, str)}
    except Exception:
        pass
    return set()


def _record_injected_conv_ids(
    dedup_path: Path | None, session_key: str | None, new_ids: list[str]
) -> None:
    if dedup_path is None or not session_key or not new_ids or dedup_path.is_symlink():
        return
    try:
        data: dict[str, Any] = {"sessions": {}}
        if dedup_path.is_file():
            loaded = json.loads(dedup_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("sessions"), dict):
                data["sessions"] = dict(loaded["sessions"])
        sessions: dict[str, list[str]] = data["sessions"]
        cur = list(sessions.get(session_key) or [])
        for cid in new_ids:
            if cid not in cur:
                cur.append(cid)
        sessions[session_key] = cur[-32:]
        # Keep state file bounded to most recent 64 sessions
        if len(sessions) > 64:
            for k in list(sessions.keys())[:-64]:
                sessions.pop(k, None)
        dedup_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".recall-dedup.", suffix=".tmp", dir=str(dedup_path.parent)
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(data, separators=(",", ":")) + "\n")
                fh.flush()
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(tmp, 0o600)
            os.replace(tmp, dedup_path)
        finally:
            if tmp.exists():
                with contextlib.suppress(OSError):
                    tmp.unlink()
    except Exception:
        pass


def _default_dedup_path(state_dir: str | None) -> Path:
    if state_dir:
        return Path(state_dir).expanduser() / "cache" / "recall-dedup.json"
    from aitopsy.paths import resolve_paths

    return resolve_paths().cache_dir / "recall-dedup.json"


def _build_light_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aitopsy hook recall", add_help=True)
    p.add_argument("--harness", choices=HARNESS_PROTOCOLS, default="claude")
    p.add_argument("--out", default=None, help="Local transcript mirror root (reads open/)")
    p.add_argument("--endpoint", default=None, help="Optional remote aitopsy server URL")
    p.add_argument("--token-env", default=None, help="Env var holding remote bearer token")
    p.add_argument("--project", default=None, help="Explicit project scope override")
    p.add_argument("--project-only", action="store_true", help="Restrict hits to current project")
    p.add_argument("--limit", type=int, default=DEFAULT_RECALL_LIMIT)
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("--timeout", type=float, default=1.2)
    p.add_argument("--query", default=None, help="Override prompt (for testing/CLI)")
    p.add_argument("--cwd", default=None, help="Override working directory")
    p.add_argument("--state-dir", default=None, help="State dir for per-session dedup cache")
    p.add_argument("--config", default=None, help="Optional config path (ignored if absent)")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def _load_hook_config(
    config_arg: str | None, *, state_dir: str | None = None
) -> tuple[Any | None, str | None]:
    """Load aitopsy config fail-closed via ``resolve_paths`` (matching CLI defaults)."""
    from aitopsy.config import AitopsyConfig, load_config
    from aitopsy.paths import ENV_CONFIG, resolve_paths

    explicit = config_arg or os.environ.get(ENV_CONFIG)
    paths = resolve_paths(state_dir=state_dir, config=config_arg)
    if explicit:
        if not paths.config_file.is_file():
            return None, "missing_config"
        try:
            return load_config(paths.config_file), None
        except Exception:
            return None, "invalid_config"
    if paths.config_file.is_file():
        try:
            return load_config(paths.config_file), None
        except Exception:
            return None, "invalid_config"
    legacy_cfg = Path.home() / ".aitopsy" / "config.toml"
    if legacy_cfg.is_file():
        try:
            return load_config(legacy_cfg), None
        except Exception:
            return None, "invalid_config"
    return AitopsyConfig(), None


def run_hook_recall_cli(
    argv: list[str],
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Fast entry point for ``aitopsy hook recall ...``. Fail-open (always returns 0)."""
    in_s = stdin if stdin is not None else sys.stdin
    out_s = stdout if stdout is not None else sys.stdout
    try:
        args = _build_light_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    harness = "raw" if args.json else str(args.harness)
    try:
        event = _read_stdin_event(in_s) if args.query is None else {}
        prompt, ev_cwd, sids, skip_inv = _extract_event_fields(str(args.harness), event)
        if args.query is not None:
            prompt = str(args.query)
        cwd = str(args.cwd) if args.cwd else (ev_cwd or os.getcwd())

        if skip_inv:
            skip_res = {"abstained": True, "reason": "non_zero_invocation"}
            out_s.write(json.dumps(_format_harness_output(harness, "", skip_res)) + "\n")
            return 0

        cfg, cfg_err = _load_hook_config(args.config, state_dir=args.state_dir)
        if cfg is None:
            out_s.write(
                json.dumps(
                    _format_harness_output(
                        harness, "", {"abstained": True, "reason": cfg_err or "invalid_config"}
                    )
                )
                + "\n"
            )
            return 0

        restricted, reason = is_restricted_cwd(
            cwd, restricted_terms=tuple(cfg.privacy.restricted_terms)
        )
        if restricted:
            out_s.write(
                json.dumps(
                    _format_harness_output(
                        harness, "", {"abstained": True, "reason": reason or "restricted_cwd"}
                    )
                )
                + "\n"
            )
            return 0

        project = args.project or _resolve_project_from_cwd(cwd)
        if str(args.harness) == "cursor" and not prompt.strip() and project:
            prompt = project

        dedup_path = _default_dedup_path(args.state_dir)
        session_key = sids[0] if sids else None
        already_injected = _load_injected_conv_ids(dedup_path, session_key)

        result: dict[str, Any] | None = None
        if args.endpoint:
            from aitopsy.remote.client import authorize_sync_endpoint

            try:
                auth_ep = authorize_sync_endpoint(str(args.endpoint), lane="open", cfg=cfg)
            except Exception:
                # Fail-closed on egress/URL policy violations: never send prompts off-box
                out_s.write(
                    json.dumps(
                        _format_harness_output(
                            harness, "", {"abstained": True, "reason": "endpoint_policy_blocked"}
                        )
                    )
                    + "\n"
                )
                return 0
            token = os.environ.get(args.token_env, "").strip() if args.token_env else None
            with contextlib.suppress(Exception):
                result = recall_remote(
                    auth_ep,
                    prompt,
                    token=token or None,
                    project=project,
                    project_only=bool(args.project_only),
                    limit=int(args.limit),
                    max_chars=int(args.max_chars),
                    exclude_conv_ids=sorted(already_injected),
                    exclude_session_ids=sids,
                    explain=bool(args.explain),
                    timeout_s=float(args.timeout),
                )

        if result is None:
            raw_out = args.out or cfg.transcripts.out or "~/aitopsy-transcripts"
            lane_root = Path(raw_out).expanduser() / "open"
            machine_dirs = discover_lane_machine_dirs(lane_root)
            result = recall_conversations(
                machine_dirs,
                prompt,
                allowed_lane="open",
                project=project,
                project_only=bool(args.project_only),
                limit=int(args.limit),
                max_chars=int(args.max_chars),
                exclude_conv_ids=already_injected,
                exclude_session_ids=set(sids),
                explain=bool(args.explain),
            )

        raw_hits = result.get("hits") if isinstance(result, dict) else []
        hits = [h for h in raw_hits if isinstance(h, dict)] if isinstance(raw_hits, list) else []
        if hits and session_key:
            _record_injected_conv_ids(
                dedup_path,
                session_key,
                [str(h["conv_id"]) for h in hits if h.get("conv_id")],
            )
        # Always rebuild & escape context locally from hit fields; never trust raw server framing
        context = format_recall_context(hits, max_chars=int(args.max_chars))
        res_dict = dict(result) if isinstance(result, dict) else {}
        res_dict["context"] = context
        payload = _format_harness_output(harness, context, res_dict)
        out_s.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        # Fail-open for harness safety: never break a user's prompt on unexpected error
        out_s.write("{}\n")
    return 0


__all__ = ["HARNESS_PROTOCOLS", "run_hook_recall_cli"]
